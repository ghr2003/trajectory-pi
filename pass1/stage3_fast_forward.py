"""A single unchanged Native trial, then a ledger-bound commit or an explicit handoff."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from trajectory_protocol.adoption import (
    CAUSAL_LOOP_DEFAULTS, commit_boundary_steps, continuation_horizon, physical_onset_time,
)
from trajectory_protocol.bindings import digest

from .files import read, require
from .stage3_execution import _continuation, head_info
from .stage3_local import _atomic_write_json, draft_on_branch, load_active_stage3_local

_TRIAL = """import json
batch = ctx.eval_native(ctx.zero_baseline[None], top_k_materialize=1)
print('STAGE3_NATIVE', json.dumps([batch.batch_ref, batch.rows[0].cid]))
"""


def select_prefix(data, options, *, info, end_s, policy, dt, stop_s=None, autopsy=None):
    """Use the existing adoption policy for runway, progress and failure lead time."""
    refs, actual, qual = (data.get(k) for k in ('reference_time_s', 'actual_time_s', 'qualification'))
    unknown = dict(observation='unknown', checkpoint=None, failure=None)
    if (data.get('backend') != 'native' or data.get('sampling') != 'every_step'
            or any(not isinstance(seq, list) for seq in (refs, actual, qual))
            or type(data.get('native_steps')) is not int
            or not len(qual) == len(refs) == len(actual) == data['native_steps'] + 1
            or any(type(t) not in (float, int) for ts in (refs, actual) for t in ts)
            or not refs or not np.isfinite(refs).all() or not np.isfinite(actual).all()
            or abs(refs[0] - info['reference_time_s']) > 1e-9 or abs(actual[0] - info['actual_time_s']) > 1e-7
            or not np.allclose(np.diff(actual), dt, rtol=0, atol=1e-9)
            or np.any(np.diff(refs) < 0) or refs[-1] < end_s - 1e-9):
        return unknown
    bad = next((i for i, q in enumerate(qual) if q is not True), None)
    if bad is not None and qual[bad] is not False:
        return unknown
    failure = None
    if bad is not None:
        reasons = [c['condition_id'] for c in data.get('conditions', []) if c.get('condition_enforced', True)
                   and c.get('condition_id') and len(c.get('known', [])) > bad and len(c.get('ok', [])) > bad
                   and c['known'][bad] is True and c['ok'][bad] is False]
        if not reasons:
            return unknown
        failure = dict(native_step=info['native_step'] + bad, actual_time_s=actual[bad],
                       reference_time_s=refs[bad], conditions=reasons)
    attempt = dict(formal=dict(full_window_qualified=bad is None), physical_autopsy=autopsy)
    allowed = commit_boundary_steps(attempt, data, policy, info['task_end_s'], dt)
    horizon = continuation_horizon(policy)
    onset = physical_onset_time(attempt) if failure else None
    lead = policy.get('pre_onset_lead_s', CAUSAL_LOOP_DEFAULTS['pre_onset_lead_s'])
    last_ok = bad - 1 if bad is not None else len(refs) - 1
    eligible, excluded = [], {}
    for cp in options:
        k = cp['steps']
        if k not in allowed:
            reason = 'outside_commit_boundaries'
        elif cp.get('handoff_margin_clean') is not True or cp.get('handoff_risk') is not None:
            reason = 'handoff_risk_or_margin'
        elif (cp.get('runway_end') not in ('window_end', 'observed_failure', 'task_end')
              or not cp.get('checkpoint_sha256') or cp['reference_time_s'] != refs[k]):
            reason = 'missing_or_conflicting_evidence'
        elif refs[k] > end_s + 1e-9 or (stop_s is not None and refs[k] > stop_s + 1e-9):
            reason = 'outside_requested_range'
        elif refs[k] < info['task_end_s'] - 1e-9 and min(
                actual[last_ok] - actual[k], refs[last_ok] - refs[k]) < horizon - 1e-9:
            reason = 'short_continuation'
        elif onset is not None and refs[k] > onset - lead + 1e-9:
            reason = 'insufficient_pre_onset_lead'
        else:
            eligible.append(cp)
            continue
        excluded[reason] = excluded.get(reason, 0) + 1
    return dict(observation='observed_failure' if failure else 'complete', failure=failure,
                checkpoint=max(eligible, key=lambda cp: cp['steps'], default=None),
                eligible_steps=[c['steps'] for c in eligible], excluded_counts=excluded,
                verified_through_s=refs[last_ok] if last_ok >= 0 else None,
                continuation_horizon_s=horizon, observed_onset_s=onset, pre_onset_lead_s=lead,
                minimum_advance_s=policy.get('min_partial_advance_s', CAUSAL_LOOP_DEFAULTS['min_partial_advance_s']))


def _trial(service, info, end_s, key, stop_s):
    from library.command_plan import load_plan
    from ..pi_tools import window_workbench as workbench
    from ..pi_tools.wb_compile import _native_checkpoint_options
    from .protocol import authority

    tools = service.tools
    params = dict(code=_TRIAL, window_s=[info['reference_time_s'], end_s], base_source='stage3_local')
    result = tools.call('python', params, 'stage3-native-' + key)
    text = result['content'][0]['text']
    require(not result.get('isError') and result['details']['status'] == 'ok', 'invalid_argument', text)
    batch, cid = json.loads(next(line.split(' ', 1)[1] for line in text.splitlines() if line.startswith('STAGE3_NATIVE ')))
    nb = workbench.notebook_path_for(tools, tools.root / 'repair', params)
    handle = tools._find_workbench_batch_handle_path(workbench, nb, batch)
    require(handle is not None, 'binding_mismatch', 'Missing Native batch')
    entry = tools._load_evidence_npz_direct(workbench, handle.parent / f'{cid}_EVIDENCE.npz', cid)
    trial = dict(batch_ref=batch, candidate_id=cid, observation='unknown', checkpoint=None, failure=None,
                 attempted_end_s=end_s)
    if not entry or (entry.get('formal') or {}).get('verification_completed') is not True:
        return dict(trial, reason='incomplete_native_evidence')
    admission = entry['native_admission_ref']
    data = read(admission['path'])
    plan = load_plan(entry['command_plan_ref'], expected_start=info['native_step'])
    meta = read(handle.parent / 'BATCH_META.json')
    if data.get('native_steps') != len(plan) or any(len(data.get(k, [])) != len(plan) + 1
            for k in ('actual_time_s', 'reference_time_s', 'qualification')):
        return dict(trial, reason='truncated_native_evidence')
    require(meta['resolved_base_source'] == 'stage3_local' and data['candidate_id'] == cid
            and data['binding']['start_state_digest'] == info['state_sha256'] == entry['start_state_digest']
            and plan.digest == data['compiled_digest'] == entry['compiled_digest'] == meta['base_plan_digest']
            and data['command_plan_ref'] == entry['command_plan_ref']
            and all(np.allclose(plan.arrays[k][:len(data[k])], data[k], atol=1e-9, rtol=0)
                    for k in ('actual_time_s', 'reference_time_s')),
            'binding_mismatch', 'Trial controls, clocks or Native admission differ from zero baseline')
    if entry['formal'].get('full_window_qualified') is not all(q is True for q in data['qualification']):
        return dict(trial, reason='conflicting_native_qualification')
    auth = authority(service)
    evaluation = dict(auth['evaluation'], legacy_reference_tracking=auth['native'])
    dt = plan.manifest['dt_s']
    policy = tools.config['repair'].get('loop_policy') or {}
    verified = entry['verified_checkpoint_refs']
    options = _native_checkpoint_options(verified, data, dt, policy, evaluation, service.budget(),
        compiled_digest=plan.digest, start_state_digest=info['state_sha256'])
    trial.update(native_admission_ref=admission, compiled_digest=plan.digest,
                 **select_prefix(data, options, info=info, end_s=end_s, policy=policy, dt=dt, stop_s=stop_s,
                                 autopsy=entry.get('physical_autopsy')))
    return trial


def advance(service, *, stop_s=None, refresh=False):
    """Persist the decision before commit. Resume only against the same origin or its exact END."""
    from .protocol import authority

    info = head_info(service)
    tools = service.tools
    root = tools.root / 'repair' / 'stage3_local'
    path = root / 'ACTIVE_BREAKPOINT.json'
    prior = read(path) if path.is_file() else {}
    head = service.ledger.head(service.ledger.snapshot())

    def report(phase, reason, **fields):
        return dict(phase=phase, reason=reason, head=info, **fields)

    if info['budget_stopped']:
        return report('stop', 'budget_stopped')
    if info['pending_execution']:
        return report('pass2', 'blocked_pending_execution')
    if info['reached_task_end']:
        return report('finish', 'reached_task_end')
    if stop_s is not None and info['reference_time_s'] >= stop_s - 1e-9:
        return report('stop', 'alternating_stop_cap_reached')
    active = load_active_stage3_local(tools.root)
    if not active or refresh:
        return report('stage3', 'requested_refresh' if refresh else 'initial_window')
    meta = active['meta']
    lo, hi = meta['coverage_reference_s']
    start = info['reference_time_s']
    if not draft_on_branch(meta, head, authority(service)['sources']['initial_state_sha256']):
        return report('stage3', 'outside_draft_or_branch')
    identity = digest({k: meta[k] for k in ('draft_sha256', 'window_index', 'state_ref', 'real_end_state_sha256')})
    if prior.get('draft_identity') != identity:
        prior = {}
    if prior.get('phase') == 'pass2':
        failure = prior['trial']['failure']
        if info['revision'] != prior['head']['revision'] and info['native_step'] <= prior['head']['native_step']:
            return report('stage3', 'rewound_or_changed_origin')
        if failure and start > failure['reference_time_s'] + 1e-9:
            return report('stage3', 'breakpoint_crossed', crossed=failure,
                          continuation=_continuation(service, head))
        if not failure and info['revision'] != prior['head']['revision']:
            return report('stage3', 'new_head_after_incomplete_trial')
        if lo - 1e-9 <= start < hi - 1e-9:
            return dict(prior, head=info)
    if prior.get('phase') != 'committing' and not lo - 1e-9 <= start < hi - 1e-9:
        return report('stage3', 'outside_draft_or_branch')
    if prior.get('phase') == 'stage3':
        if info != prior['head']:
            return report('stage3', 'new_execution_origin')
        return prior

    key = digest([identity, info, stop_s])[:24]
    if prior.get('phase') == 'committing':
        require(prior['key'] == digest([identity, prior['head'], stop_s])[:24],
                'binding_mismatch', 'Interrupted Native decision has a different origin or stop cap')
        trial = prior['trial']
        key = prior['key']
    else:
        trial = _trial(service, info, min(hi, info['task_end_s']), key, stop_s)
        prior = report('committing', 'native_trial', key=key, draft_identity=identity, trial=trial)
        _atomic_write_json(path, prior)
    cp = trial['checkpoint']
    if cp:
        before = prior['head']
        if info == before:
            params = dict(batch_ref=trial['batch_ref'], candidate_id=trial['candidate_id'],
                          checkpoint_id=cp['checkpoint_id'], expected_head_revision=info['revision'], commit=True)
            receipt = tools.call('commit', params, 'stage3-commit-' + key)
            require(not receipt.get('isError') and json.loads(receipt['content'][0]['text']).get('committed') is True,
                    'binding_mismatch', receipt['content'][0]['text'])
            info = head_info(service)
        from .diagnostic_primitives import committed_start
        current = service.ledger.head(service.ledger.snapshot())
        end = committed_start(service, current['start_ref']['artifact_ref']['artifact_id'])
        require(info['revision'] == before['revision'] + 1 and info['native_step'] == before['native_step'] + cp['steps']
                and end['command_compiled_digest'] == trial['compiled_digest']
                and abs(info['reference_time_s'] - cp['reference_time_s']) <= 1e-9,
                'stale_head', 'Pending automatic commit resolved to a different execution')
    if info['reached_task_end']:
        phase = 'finish'
    elif stop_s is not None and info['reference_time_s'] >= stop_s - 1e-9:
        phase = 'stop'
    else:
        phase = 'stage3' if cp and trial['observation'] == 'complete' else 'pass2'
    result = report(phase, trial['observation'], trial=trial, draft_identity=identity,
                    draft_sha256=meta['draft_sha256'], coverage_reference_s=[lo, hi], auto_committed=bool(cp))
    _atomic_write_json(path, result)
    if phase == 'pass2':
        _atomic_write_json(root / 'BREAKPOINT_BRIEF.json', result)
    return result
