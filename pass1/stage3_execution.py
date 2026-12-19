"""Read the authoritative execution head and transfer the exact controller boundary to Stage 3."""
import hashlib
import os
from pathlib import Path

import numpy as np

from .diagnostic_primitives import committed_start, restore_start
from .files import require
from .stage3_local import _atomic_write_json, draft_on_branch, load_active_stage3_local, stage3_local_covers_time


def _ledger_progress_metrics(state, ref_s: float) -> dict:
    """Compute honest separated progress accounting from the authoritative repair ledger."""
    peak_s = float(ref_s)
    history = state.get('repair_execution_history') or {}
    if isinstance(history, dict):
        for row in history.values():
            if not isinstance(row, dict):
                continue
            actual_end = row.get('actual_end')
            if isinstance(actual_end, dict):
                t = actual_end.get('reference_time_s')
                if isinstance(t, (int, float)) and not isinstance(t, bool) and np.isfinite(float(t)):
                    if float(t) > peak_s:
                        peak_s = float(t)
    rewinds = state.get('repair_rewinds') or {}
    rewind_count = 0
    rewound_steps_total = 0
    rewound_reference_s_total = 0.0
    if isinstance(rewinds, dict):
        for rec in rewinds.values():
            if not isinstance(rec, dict):
                continue
            rewind_count += 1
            from_sr = ((rec.get('from_head') or {}).get('start_ref')) or {}
            to_sr = ((rec.get('to_head') or {}).get('start_ref')) or {}
            from_t = from_sr.get('reference_time_s', 0.0 if from_sr.get('kind') == 'formal_reset' else None)
            to_t = to_sr.get('reference_time_s', 0.0 if to_sr.get('kind') == 'formal_reset' else None)
            if isinstance(from_t, (int, float)) and not isinstance(from_t, bool) and np.isfinite(float(from_t)):
                if float(from_t) > peak_s:
                    peak_s = float(from_t)
                if isinstance(to_t, (int, float)) and not isinstance(to_t, bool) and np.isfinite(float(to_t)):
                    rewound_reference_s_total += max(0.0, float(from_t) - float(to_t))
            from_step = from_sr.get('native_step', 0 if from_sr.get('kind') == 'formal_reset' else None)
            to_step = to_sr.get('native_step', 0 if to_sr.get('kind') == 'formal_reset' else None)
            if isinstance(from_step, int) and isinstance(to_step, int):
                rewound_steps_total += max(0, from_step - to_step)
    return dict(
        peak_committed_reference_s=float(peak_s),
        final_committed_reference_s=float(ref_s),
        independent_replay_end_s=None,
        rewind_count=int(rewind_count),
        rewound_steps_total=int(rewound_steps_total),
        rewound_reference_s_total=float(rewound_reference_s_total),
    )


def _qualified_committed_reference_s(service, head: dict, ref_s: float) -> float:
    """Return the continuous qualified committed prefix horizon (never overstates bounded_recovery prefixes)."""
    from library.common import read_json
    prefixes = head.get('prefixes') or []
    if not prefixes:
        return 0.0
    qualified_s = 0.0
    for idx, entry in enumerate(prefixes):
        if not isinstance(entry, dict):
            break
        rec_ref = entry.get('receipt_ref')
        rec_aid = rec_ref.get('artifact_id') if isinstance(rec_ref, dict) else None
        if not rec_aid:
            break
        try:
            receipt = read_json(service.tools.resolve(rec_aid))
        except Exception:
            break
        tracked = receipt.get('reference_tracking') or {}
        if tracked.get('status') != 'available':
            break
        start_step = int(receipt.get('native_start_step', 0))
        end_step = int(receipt.get('native_end_step', start_step))
        bad = (tracked.get('metrics') or {}).get('first_deviation_local_step')
        if bad is not None and int(bad) <= (end_step - start_step):
            break
        seg_end_s = None
        end_ref_t = receipt.get('end_reference_time_s')
        if isinstance(end_ref_t, (int, float)) and not isinstance(end_ref_t, bool) and np.isfinite(float(end_ref_t)):
            seg_end_s = float(end_ref_t)
        elif entry.get('end_artifact_id'):
            try:
                end_doc = read_json(service.tools.resolve(entry['end_artifact_id']))
                et = end_doc.get('reference_time_s')
                if isinstance(et, (int, float)) and not isinstance(et, bool) and np.isfinite(float(et)):
                    seg_end_s = float(et)
            except Exception:
                pass
        if seg_end_s is None and idx == len(prefixes) - 1:
            seg_end_s = float(ref_s)
        if seg_end_s is not None:
            qualified_s = max(qualified_s, seg_end_s)
    return float(qualified_s)


def head_info(service):
    from .protocol import authority
    auth = authority(service)
    state = service.ledger.snapshot()
    head = service.ledger.head(state)
    ref = head['start_ref']
    reset = ref['kind'] == 'formal_reset'
    require(reset or ref['kind'] == 'executed_checkpoint', 'binding_mismatch', 'Unknown execution origin')
    end_s = float(auth['evaluation']['task_end']['reference_end_s'])
    ref_s = 0.0 if reset else float(ref['reference_time_s'])
    progress = _ledger_progress_metrics(state, ref_s)
    qualified_ref_s = 0.0 if reset else _qualified_committed_reference_s(service, head, ref_s)
    return dict(revision=head['revision'], pending_execution=head.get('pending_execution'),
                kind=ref['kind'], branch_id=head.get('branch_id'), native_step=0 if reset else ref['native_step'],
                state_sha256=auth['sources']['initial_state_sha256'] if reset else ref['state_sha256'],
                reference_time_s=ref_s, actual_time_s=0.0 if reset else ref['actual_time_s'],
                qualified_committed_reference_time_s=qualified_ref_s,
                prefix_count=len(head.get('prefixes') or []),
                task_end_s=end_s, reached_task_end=ref_s >= end_s - 1e-9,
                budget_stopped=any(a.get('stopped') for a in state.get('repair_budget_accounts', {}).values()),
                **progress)


def independent_prefix_replay(service, output_dir, *, target_stop_reference_s=None):
    """Run independent open-loop replay from formal_reset to current committed head without weakening task_end."""
    from library.bimanual_replay import replay
    from repair.scheduler import source_inputs
    from .protocol import authority

    info = head_info(service)
    require(not info['pending_execution'], 'binding_mismatch', 'Cannot replay while an execution is pending')
    state = service.ledger.snapshot()
    head = service.ledger.head(state)
    require(head['revision'] == info['revision'] and not head.get('pending_execution'),
            'stale_head', 'Execution head changed before independent prefix replay')
    prefixes_meta = head.get('prefixes') or []
    out_dir = Path(output_dir).resolve()
    target_stop = float(target_stop_reference_s) if target_stop_reference_s is not None else None
    if not prefixes_meta:
        report = dict(
            schema='trajectory.independent_prefix_replay_report.v1',
            head_revision=int(info['revision']),
            local_state_consistency=dict(
                all_states_identical=True,
                replayed_steps=0,
                expected_native_step=int(info['native_step']),
                final_state_sha256=info['state_sha256'],
                head_state_sha256=info['state_sha256'],
                matches_committed_head=(int(info['native_step']) == 0),
            ),
            prefix_qualified_range=dict(
                reference_start_s=0.0,
                reference_end_s=0.0,
                actual_end_s=0.0,
                native_start_step=0,
                native_end_step=0,
                reference_tracking_chain_qualified=False,
                reference_tracking_prefixes=[],
                target_stop_reference_s=target_stop,
                reached_stop_target=(0.0 >= target_stop - 1e-9) if target_stop is not None else None,
            ),
            uncovered=dict(
                frozen_task_end_s=float(info['task_end_s']),
                reference_timeline_complete=False,
                uncovered_reference_start_s=0.0,
                uncovered_reference_end_s=float(info['task_end_s']),
                uncovered_reference_s=float(info['task_end_s']),
                full_clip_passed=False,
                uncovered_requirements=['no_committed_prefixes', 'remaining_reference_timeline_to_frozen_task_end', 'full_final_review_and_delivery'],
            ),
            human_review=dict(
                status='pending',
                note='Human visual review is tracked separately and never overrides physical failures or uncovered ranges.',
            ),
            progress_ledger=dict(
                peak_committed_reference_s=float(info['peak_committed_reference_s']),
                final_committed_reference_s=float(info['final_committed_reference_s']),
                independent_replay_end_s=0.0,
                rewind_count=int(info['rewind_count']),
                rewound_steps_total=int(info['rewound_steps_total']),
                rewound_reference_s_total=float(info['rewound_reference_s_total']),
                head_revision=int(info['revision']),
            ),
            replay_output_dir=str(out_dir),
            replay_result_status='no_committed_prefixes',
            replay_trace_sha256=None,
            replay_transitions_sha256=None,
            review_triptych=dict(
                status='skipped',
                reason='no_committed_prefixes',
                video_path=None,
                report_path=None,
            ),
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_dir / 'PREFIX_REPLAY_REPORT.json', report)
        return report

    auth = authority(service)
    request = service.resolve_ref(auth['target']['published_request_ref'])
    clip, config, reference = source_inputs(dict(request_path=str(service.tools.resolve(request['artifact_id']))))
    prefix_dirs = [Path(service.tools.resolve(entry['receipt_ref']['artifact_id'])).parent for entry in prefixes_meta]
    replay_res = replay(clip, config, reference, prefix_dirs, out_dir)
    replay_end_s = float(replay_res['retained_range']['reference_end_s'])
    replayed_steps = int(replay_res['replayed_steps'])
    matches_head = (
        replay_res['final_state_sha256'] == info['state_sha256']
        and replayed_steps == int(info['native_step'])
    )
    complete = bool(replay_res['reference_timeline_complete'])
    uncovered_reqs = [] if complete else ['remaining_reference_timeline_to_frozen_task_end', 'full_final_review_and_delivery']
    if complete:
        uncovered_reqs = ['full_final_review_and_delivery']

    from library.review_triptych import generate_review_triptych
    triptych_res = generate_review_triptych(clip, config, reference, out_dir, out_dir, fps=30)
    review_triptych_summary = dict(
        status='generated' if triptych_res.get('video_status') == 'generated' else 'report_only',
        video_status=triptych_res.get('video_status'),
        video_error=triptych_res.get('video_error'),
        video_path=triptych_res.get('video_path'),
        video_sha256=triptych_res.get('video_sha256'),
        preview_path=triptych_res.get('preview_path'),
        report_path=triptych_res.get('report_path'),
        report_sha256=triptych_res.get('report_sha256'),
        fps=triptych_res.get('fps'),
        frame_count=triptych_res.get('frame_count'),
    )
    report = dict(
        schema='trajectory.independent_prefix_replay_report.v1',
        head_revision=int(info['revision']),
        local_state_consistency=dict(
            all_states_identical=bool(replay_res['all_states_identical']),
            replayed_steps=replayed_steps,
            expected_native_step=int(info['native_step']),
            final_state_sha256=replay_res['final_state_sha256'],
            head_state_sha256=info['state_sha256'],
            matches_committed_head=bool(matches_head),
        ),
        prefix_qualified_range=dict(
            reference_start_s=0.0,
            reference_end_s=replay_end_s,
            actual_end_s=float(info['actual_time_s']),
            native_start_step=0,
            native_end_step=replayed_steps,
            reference_tracking_chain_qualified=bool(replay_res['reference_tracking_chain_qualified']),
            reference_tracking_prefixes=list(replay_res['reference_tracking_prefixes']),
            target_stop_reference_s=target_stop,
            reached_stop_target=(replay_end_s >= target_stop - 1e-9) if target_stop is not None else None,
        ),
        uncovered=dict(
            frozen_task_end_s=float(info['task_end_s']),
            reference_timeline_complete=complete,
            uncovered_reference_start_s=replay_end_s,
            uncovered_reference_end_s=float(info['task_end_s']),
            uncovered_reference_s=max(0.0, float(info['task_end_s']) - replay_end_s),
            full_clip_passed=False,
            uncovered_requirements=uncovered_reqs,
        ),
        human_review=dict(
            status='pending',
            note='Human visual review is tracked separately and never overrides physical failures or uncovered ranges.',
        ),
        progress_ledger=dict(
            peak_committed_reference_s=float(info['peak_committed_reference_s']),
            final_committed_reference_s=float(info['final_committed_reference_s']),
            independent_replay_end_s=replay_end_s,
            rewind_count=int(info['rewind_count']),
            rewound_steps_total=int(info['rewound_steps_total']),
            rewound_reference_s_total=float(info['rewound_reference_s_total']),
            head_revision=int(info['revision']),
        ),
        replay_output_dir=str(out_dir),
        replay_result_status=replay_res['status'],
        replay_trace_sha256=replay_res['trace_sha256'],
        replay_transitions_sha256=replay_res['transitions_sha256'],
        review_triptych=review_triptych_summary,
    )
    _atomic_write_json(out_dir / 'PREFIX_REPLAY_REPORT.json', report)
    return report


def _continuation(service, head, end=None, *, scene=None, controls=None):
    """Optionally export the exact, admitted [k,h) controls. The h-th state closes both clocks."""
    from .verified_commit import resolve_qualified_suffix_for_checkpoint
    aid = head['start_ref']['artifact_ref']['artifact_id']
    if end is None:
        end = committed_start(service, aid)
    suffix, folder = resolve_qualified_suffix_for_checkpoint(service, end=end, end_artifact_id=aid,
        end_path=str(service.tools.resolve(aid)), head=head)
    clocks = suffix.get('clock_endpoints') or {}
    if controls is not None and suffix['status'] == 'available':
        from .verified_commit import load_verified_parent_plan_for_suffix
        require(scene is not None and (suffix.get('native_admission_ref') or {}).get('sha256')
                and suffix['end_clock_sha256'] == end['clock_sha256'],
                'binding_mismatch', 'Retained controls require Native evidence and the END clock')
        plan = load_verified_parent_plan_for_suffix(suffix, folder, service=service, scene=scene)
        k, h = suffix['k'], suffix['h']
        require(plan.manifest['actual_start_step'] + k == end['native_step']
                and all(abs(plan.arrays[name][k] - end[name]) <= 1e-7
                        and abs(plan.arrays[name][h] - clocks['h_' + name]) <= 1e-7
                        for name in ('actual_time_s', 'reference_time_s')),
                'binding_mismatch', 'Retained controls differ from the END or qualified horizon')
        controls['metadata'] = dict(status='reference_only', parent_compiled_digest=plan.digest,
            native_admission_sha256=suffix['native_admission_ref']['sha256'], start_native_step=end['native_step'],
            hand_order=plan.manifest['hand_order'], actuator_names=plan.manifest['actuator_names'], steps=h-k)
        controls['arrays'] = {
            'retained_' + name: v[k:h+1] if name in ('actual_time_s', 'reference_time_s') else v[k:h]
            for name, v in plan.arrays.items()}
    return dict(retained_status=suffix.get('status'), verified_through_s=clocks.get('h_reference_time_s'),
                verified_continuation_actual_s=clocks.get('remaining_actual_s'))


def _previous_window(root, head, model_sha, reset_sha):
    """Expose only the mounted ancestor draft. Never change the current command or its admission."""
    active = load_active_stage3_local(root, expected_model_sha256=model_sha, include_frozen_digest=True)
    if not active or not stage3_local_covers_time(active, head['start_ref']['reference_time_s']):
        return None, {}
    meta = active['meta']
    if not meta.get('frozen_input_sha256') or not meta['real_end_state_sha256']:
        return dict(status='unavailable', reason='missing_origin_or_frozen_inputs'), {}
    if not draft_on_branch(meta, head, reset_sha):
        return dict(status='unavailable', reason='different_execution_branch'), {}
    summary = {k: meta[k] for k in ('draft_sha256', 'window_index', 'verification_status',
                                   'frozen_input_sha256', 'hands', 'joint_names')}
    return dict(summary, status='reference_only'), {
        'previous_' + k: active[k] for k in ('source_frames', 'time_s', 'wrist', 'q')}


def export_end(service, path):
    from library.bimanual import Scene, state_hash
    from repair.scheduler import source_inputs
    from .protocol import authority

    info = head_info(service)
    require(not info['pending_execution'], 'binding_mismatch', 'Cannot export a pending execution')
    auth = authority(service)
    request = service.resolve_ref(auth['target']['published_request_ref'])
    scene = Scene(*source_inputs(dict(request_path=str(service.tools.resolve(request['artifact_id'])))))
    require(scene.identity == auth['sources']['scene_identity'] == auth['sources']['physics_identity']
            and state_hash(scene.reset) == auth['sources']['initial_state_sha256'],
            'binding_mismatch', 'Published scene or formal reset differs from frozen authority')
    head = service.ledger.head(service.ledger.snapshot())
    require(head['revision'] == info['revision'] and not head.get('pending_execution'),
            'stale_head', 'Execution changed during END export')
    reset = info['kind'] == 'formal_reset'
    end = None if reset else committed_start(service, head['start_ref']['artifact_ref']['artifact_id'])
    integ, step, ref = restore_start(scene, end)
    require(state_hash(integ) == info['state_sha256'] and step == info['native_step']
            and ref == info['reference_time_s'] and abs(float(scene.d.time) - info['actual_time_s']) < 1e-7
            and (reset or end['clock_sha256'] == head['start_ref']['clock_sha256']),
            'binding_mismatch', 'Execution state or clock differs from head')
    obs = None
    previous, tracks, continuation, controls = None, {}, None, {}
    if not reset:
        from .verified_commit import load_committed_end_observation_for_checkpoint
        obs = load_committed_end_observation_for_checkpoint(
            service, end=end, end_artifact_id=head['start_ref']['artifact_ref']['artifact_id'], head=head)
        require(not head.get('committed_end_observation_ref') or obs is not None,
                'binding_mismatch', 'Committed observation differs from END')
        continuation = _continuation(service, head, end, scene=scene, controls=controls)
        previous, tracks = _previous_window(service.tools.root, head, scene.b.model_hash, state_hash(scene.reset))
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = path.with_suffix('.npz')
    tmp = arrays.with_name(f'.{arrays.stem}.{os.getpid()}.npz')
    data = scene.d
    np.savez_compressed(tmp, integration_state=integ, formal_reset_integration_state=scene.reset,
                        qpos=data.qpos, qvel=data.qvel, act=data.act, prev_ctrl=data.ctrl,
                        qacc_warmstart=data.qacc_warmstart, mocap_pos=data.mocap_pos, mocap_quat=data.mocap_quat,
                        **tracks, **controls.get('arrays', {}))
    os.replace(tmp, arrays)
    wrist = {h['side']: dict(pos=data.mocap_pos[h['mocap_id']].tolist(),
                              quat_wxyz=data.mocap_quat[h['mocap_id']].tolist()) for h in scene.b.hands}
    summary = dict(state_sha256=info['state_sha256'], reference_time_s=ref, actual_time_s=info['actual_time_s'],
                   native_step=step, head_revision=head['revision'], is_formal_reset=reset,
                   compiled_model_sha256=scene.b.model_hash, formal_reset_state_sha256=state_hash(scene.reset))
    _atomic_write_json(path, dict(summary, schema='pass2.real_end_context.v1', committed_end_observation=obs,
                                  previous_window=previous, continuation=continuation, retained_controls=controls.get('metadata'),
                                  prev_wrist_cmds=wrist, arrays=dict(path=arrays.name,
                                  sha256=hashlib.sha256(arrays.read_bytes()).hexdigest())))
    return dict(summary, real_end_context_path=str(path), arrays_path=str(arrays))
