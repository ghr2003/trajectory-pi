"""SHA-256-bound Stage 3 window draft storage and Pass-2 `stage3_local` base plan builder.

Keeps frozen Pass-1 evaluation/drift contracts 100% untouched: Stage 3 window drafts
are mounted ONLY as an explicit local control base (`base_source='stage3_local'`)
stored inside `repair/stage3_local/` with immutable SHA-256 verification.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from trajectory_protocol.commands import STAGE3_DRAFT_FIELDS, STAGE3_DRAFT_SCHEMA
from trajectory_protocol.validation import validate
from .files import file_digest, read, require


ACTIVE_STAGE3_LOCAL_SCHEMA = 'pass2.stage3_local_active.v1'
STAGE3_LOCAL_DIRNAME = 'stage3_local'
ACTIVE_STAGE3_LOCAL_FILENAME = 'ACTIVE_STAGE3_LOCAL.json'


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    raw = (json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def _stage3_local_root(run_root: str | Path) -> Path:
    root = Path(run_root).resolve()
    if root.name == 'repair':
        return root / STAGE3_LOCAL_DIRNAME
    return root / 'repair' / STAGE3_LOCAL_DIRNAME


def _draft_contents(doc, path, sha):
    """Derive the same closed receipt from the bound files at publication and read."""
    if doc.get('schema') not in ('pass1_window_draft.v1', 'pass1.stage3_window_draft.v1'):
        raise ValueError('Unsupported WINDOW_DRAFT schema')
    if (doc.get('window_tracks') or {}).get('sha256') != sha or file_digest(path) != sha:
        raise ValueError('WINDOW_TRACKS.npz SHA-256 mismatch')
    with np.load(path, allow_pickle=False) as z:
        frames = z['source_frames']
        times = z['time_s'].astype(float)
        hands = z['hands'].tolist()
        joints = z['joint_names'].tolist()
        wrist, q = z['wrist'].astype(float), z['q'].astype(float)
        model = str(z['compiled_model_sha256'].item())
        if not model or doc.get('compiled_model_sha256') not in (None, model):
            raise ValueError('WINDOW_DRAFT compiled_model_sha256 mismatch')
        for key in ('state_ref', 'frozen_object_state_ref'):
            if key in z and z[key].item() != doc.get(key):
                raise ValueError(f'WINDOW_TRACKS {key} mismatch')
        if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
                or not np.all(np.diff(times) > 0) or frames.shape != times.shape
                or frames.dtype.kind not in 'iu' or not np.all(frames[1:] > frames[:-1])):
            raise ValueError('Invalid Stage 3 time or frame sequence')
        if (not hands or not joints or wrist.shape != (len(times), len(hands), 4, 4)
                or q.shape != (len(times), len(joints)) or not np.isfinite(wrist).all()
                or not np.isfinite(q).all()):
            raise ValueError('Invalid Stage 3 wrist or joint array')
        rotations = wrist[..., :3, :3]
        if (not np.allclose(wrist[..., 3, :], [0., 0., 0., 1.], atol=1e-7, rtol=0)
                or not np.allclose(rotations.swapaxes(-1,-2) @ rotations, np.eye(3), atol=1e-5, rtol=0)
                or np.any(np.linalg.det(rotations) <= 0)):
            raise ValueError('Stage 3 wrist poses must be rigid transforms')
        win = doc['window']
        lo, hi = int(frames[0]), int(frames[-1])
        core = [win.get('core_start_frame', lo), win.get('core_end_frame', hi)]
        if ([win.get('start_frame', lo), win.get('end_frame', hi)] != [lo, hi]
                or not lo <= core[0] <= core[1] <= hi or not np.isin(core, frames).all()
                or ('window_frames' in z and z['window_frames'].tolist() != [lo, hi])
                or ('core_window_frames' in z and z['core_window_frames'].tolist() != core)):
            raise ValueError('WINDOW_DRAFT coverage differs from tracks')
    origin = doc.get('real_end_context') or {}
    if origin and (not origin.get('state_sha256') or origin.get('reference_time_s') is None
                   or origin.get('actual_time_s') is None or origin.get('compiled_model_sha256') not in (None, model)):
        raise ValueError('Incomplete or mismatched Stage 3 real END')
    if origin and not times[0] - 1e-9 <= origin['reference_time_s'] < times[-1]:
        raise ValueError('Stage 3 draft does not cover its real END')
    audit = dict(
        draft_id=sha[:16], draft_sha256=sha, window_index=win['window_index'],
        window_frames=[lo, hi], core_window_frames=core,
        coverage_reference_s=[float(times[0]), float(times[-1])],
        core_coverage_reference_s=times[np.searchsorted(frames, core)].tolist(),
        verification_status=doc.get('verification_status'), state_ref=doc.get('state_ref'),
        frozen_object_state_ref=doc.get('frozen_object_state_ref'),
        real_end_state_sha256=origin.get('state_sha256'),
        real_end_reference_time_s=origin.get('reference_time_s'),
        real_end_actual_time_s=origin.get('actual_time_s'))
    validate(audit, STAGE3_DRAFT_SCHEMA)
    meta = dict(audit, compiled_model_sha256=model, hands=hands, joint_count=len(joints), frame_count=len(times))
    return meta, dict(source_frames=frames, time_s=times, wrist=wrist, q=q, hands=hands, joint_names=joints)


def install_stage3_local_draft(
    run_root: str | Path, window_draft_path: str | Path, *, window_index: int | None = None,
    real_end_state_sha256: str | None = None, real_end_reference_time_s: float | None = None,
    real_end_actual_time_s: float | None = None,
) -> dict[str, Any]:
    src = Path(window_draft_path).resolve(strict=True)
    draft_sha = file_digest(src)
    doc = read(src)
    tracks = (src.parent / doc['window_tracks']['path']).resolve(strict=True)
    meta, _ = _draft_contents(doc, tracks, doc['window_tracks']['sha256'])
    for key, value in dict(window_index=window_index, real_end_state_sha256=real_end_state_sha256,
                           real_end_reference_time_s=real_end_reference_time_s,
                           real_end_actual_time_s=real_end_actual_time_s).items():
        if value is not None and value != meta[key]:
            raise ValueError(f'WINDOW_DRAFT conflicts with {key}')
    root = _stage3_local_root(run_root)
    folder = root / 'drafts' / f"win_{meta['window_index']:03d}_{draft_sha}"
    folder.mkdir(parents=True, exist_ok=True)

    def install(source, name, sha):
        dest = folder / name
        if not dest.exists():
            temp = folder / f'.{name}.{os.getpid()}.tmp'
            shutil.copyfile(source, temp)
            if file_digest(temp) != sha:
                raise ValueError(f'{name} changed during install')
            os.replace(temp, dest)
        if file_digest(dest) != sha:
            raise ValueError(f'{name} SHA-256 mismatch')
        return dict(path=str(dest.relative_to(root)), sha256=sha)

    active = dict(meta, schema=ACTIVE_STAGE3_LOCAL_SCHEMA,
                  window_draft_ref=install(src, 'WINDOW_DRAFT.json', draft_sha),
                  window_tracks_ref=install(tracks, 'WINDOW_TRACKS.npz', meta['draft_sha256']),
                  summary=str(doc.get('summary') or ''), installed_at=_now_iso())
    path = root / ACTIVE_STAGE3_LOCAL_FILENAME
    return dict(active, active_path=str(path), active_sha256=_atomic_write_json(path, active))


def frozen_input_digest(state):
    """Session IDs and hand edits change across windows. All upstream inputs must match."""
    from trajectory_protocol.bindings import digest
    return digest(dict(source=state['scope']['source'], frontend=state['scope']['frontend'],
                       spec=dict(state['spec'], hand_edits={})))


def load_active_stage3_local(run_root: str | Path, *, expected_model_sha256: str | None = None,
                             include_frozen_digest=False):
    root = _stage3_local_root(run_root)
    active = root / ACTIVE_STAGE3_LOCAL_FILENAME
    if not active.is_file():
        return None
    doc = read(active)
    if doc.get('schema') != ACTIVE_STAGE3_LOCAL_SCHEMA:
        raise ValueError('Unsupported ACTIVE_STAGE3_LOCAL schema')
    draft = (root / doc['window_draft_ref']['path']).resolve(strict=True)
    tracks = (root / doc['window_tracks_ref']['path']).resolve(strict=True)
    if not draft.is_relative_to(root) or tracks.parent != draft.parent or file_digest(draft) != doc['window_draft_ref']['sha256']:
        raise ValueError('WINDOW_DRAFT.json location or SHA-256 mismatch')
    bound = read(draft)
    meta, arrays = _draft_contents(bound, tracks, doc['window_tracks_ref']['sha256'])
    if any(doc.get(k) != v for k, v in meta.items()):
        raise ValueError('ACTIVE_STAGE3_LOCAL conflicts with bound draft')
    if expected_model_sha256 and expected_model_sha256 != meta['compiled_model_sha256']:
        raise ValueError('stage3_local compiled_model_sha256 mismatch')
    if include_frozen_digest and bound.get('authoring_state'):
        meta['frozen_input_sha256'] = frozen_input_digest(bound['authoring_state'])
    return dict(arrays, meta=dict(meta, schema=ACTIVE_STAGE3_LOCAL_SCHEMA, joint_names=arrays['joint_names'],
                                  tracks_path=str(tracks), active_path=str(active)))


def draft_on_branch(meta, head, initial_digest):
    """A refreshed draft must start at this END or a retained ancestor, including both clocks."""
    sha = meta['real_end_state_sha256']
    if sha is None:
        return meta['coverage_reference_s'][0] == 0
    origins = [head['start_ref'], *(row['start_ref'] for row in head['prefixes'])]
    for ref in origins:
        reset = ref['kind'] == 'formal_reset'
        if (sha == (initial_digest if reset else ref['state_sha256'])
                and meta['real_end_reference_time_s'] == (0.0 if reset else ref['reference_time_s'])
                and meta['real_end_actual_time_s'] == (0.0 if reset else ref['actual_time_s'])):
            return True
    return False


def stage3_local_covers_time(
    active_stage3: dict[str, Any] | None,
    start_reference_s: float,
    *,
    min_forward_s: float = 0.0,
) -> bool:
    """Return True iff the active Stage 3 local window covers start_reference_s with forward headroom."""
    if not isinstance(active_stage3, dict):
        return False
    meta = active_stage3.get('meta') if isinstance(active_stage3.get('meta'), dict) else active_stage3
    cov = meta.get('coverage_reference_s')
    if not isinstance(cov, (list, tuple)) or len(cov) != 2:
        return False
    lo, hi = float(cov[0]), float(cov[1])
    t0 = float(start_reference_s)
    return bool(math.isfinite(lo) and math.isfinite(hi) and (lo - 1e-9) <= t0 < hi - 1e-9 and t0 <= (hi - max(0.0, float(min_forward_s)) + 1e-9))


def build_stage3_local_plan(
    *,
    service: Any,
    request_artifact_id: str,
    protocol: dict[str, Any],
    scene: Any,
    end: dict[str, Any] | None,
    start: int,
    state_digest: str,
    active_stage3: dict[str, Any],
) -> Any:
    """Compile only the available draft. No command is spliced to the global tail.

    NEVER mutates `scene`, frozen object targets, EvaluationContract, or drift reference.
    """
    from library.bimanual_clock import ClockPlan, ReferenceClock
    from library.command_plan import VERSION, from_legacy
    from library.model import PoseSampler

    meta = active_stage3['meta']
    scene_hands = [h['side'] for h in scene.b.hands]
    scene_joints = [scene.m.joint(int(j)).name for j in scene.b.jids]
    require(
        list(active_stage3['hands']) == scene_hands,
        'binding_mismatch',
        f"stage3_local hands {active_stage3['hands']} differ from scene hands {scene_hands}",
    )
    require(
        list(active_stage3['joint_names']) == scene_joints,
        'binding_mismatch',
        'stage3_local joint_names differ from scene joint order',
    )

    start_time = float(end['reference_time_s']) if end is not None else 0.0
    limit = min(meta['coverage_reference_s'][1], protocol['evaluation']['task_end']['reference_end_s'])
    require(stage3_local_covers_time(active_stage3, start_time) and limit > start_time,
            'insufficient_observation', 'Stage 3 draft does not cover this start')
    duration = limit - start_time
    if end is not None:
        clock = scene.checkpoint_clock(end, scene.snapshot())
        if limit <= clock.duration:
            duration = clock.actual_at_reference(limit, 'latest') - scene.d.time
        else:
            duration = clock.end_s - scene.d.time + (limit - clock.duration)
    count = min(scene.step_budget - start, math.ceil(duration / scene.dt - 1e-9))
    require(count > 0, 'insufficient_observation', 'No Stage 3 native steps available')
    refs = protocol['refs']
    initial_prior = refs['initial_motion_prior_ref']
    ledger = service.ledger.snapshot()
    episodes = [
        ep for ep in ledger.get('repair_episodes', {}).values()
        if ep['request_artifact_id'] == request_artifact_id
        and ep['binding']['start_ref'].get('state_sha256') == state_digest
    ]
    latest = max(episodes, key=lambda ep: ep['ledger_revision'], default=None)
    prior_ref = latest['binding']['reference_intent_ref'] if latest else initial_prior
    prior_ref = service.resolve_ref(prior_ref)
    prior = read(service.tools.resolve(prior_ref['artifact_id']))
    validate(prior, 'trajectory.reference_intent.v2')
    require(
        prior['timing_policy'] == protocol['evaluation']['timing_policy'],
        'binding_mismatch',
        'Stage3 local prior changes the frozen clock policy',
    )
    require(
        protocol['sources']['scene_identity'] == scene.identity == protocol['sources']['physics_identity'],
        'binding_mismatch',
        'Stage3 local scene differs from the frozen physics identity',
    )

    # Sample directly at the draft timestamps. Source frames may straddle a fractional END.
    local_scene = copy.copy(scene)
    local_scene.t = active_stage3['time_s']
    local_scene.q = active_stage3['q']
    local_scene.roots = [PoseSampler(local_scene.t, active_stage3['wrist'][:, i]) for i in range(len(scene_hands))]
    require(bool(np.all((local_scene.q >= scene.lower) & (local_scene.q <= scene.upper))),
            'binding_mismatch', 'Stage 3 control outside frozen joint limits')

    if end is not None:
        start_ref = dict(
            kind='executed_checkpoint',
            native_step=start,
            actual_time_s=end['actual_time_s'],
            reference_time_s=end['reference_time_s'],
            state_sha256=state_digest,
            clock_sha256=end['clock_sha256'],
            scene_identity=end['identity'],
        )
        required_end = (start + count) * scene.dt
        if required_end > clock.end_s + 1e-9:
            timing = prior['timing_policy']
            duration = required_end - clock.end_s
            extension = min(duration * min(1.0, timing['max_rate']), float(scene.t[-1]) - clock.duration)
            require(
                required_end <= timing['duration_max_s'] + 1e-9
                and extension >= duration * timing['min_rate'] - 1e-9
                and extension > 0.0,
                'insufficient_observation',
                'Requested probe extends past the authorized source clock',
            )
            clock = clock.extend(
                [dict(
                    actual_start_s=clock.end_s,
                    actual_end_s=required_end,
                    reference_start_s=clock.duration,
                    reference_end_s=clock.duration + extension,
                )],
                duration_bounds=dict(min_s=required_end - clock.begin_s, max_s=required_end - clock.begin_s),
            )
        local_scene.start_clock = clock
    else:
        clock = None
        require(
            protocol['sources']['initial_state_sha256'] == state_digest,
            'binding_mismatch',
            'Stage3 local formal reset differs from the frozen initial state',
        )
        start_ref = dict(
            kind='formal_reset',
            native_step=0,
            actual_time_s=0.0,
            reference_time_s=0.0,
            state_sha256=state_digest,
        )
        start_clk = local_scene.start_clock
        if (
            start == 0
            and isinstance(start_clk, ReferenceClock)
            and not start_clk.segments
            and callable(getattr(local_scene, 'offsets', None))
        ):
            actual_end = float(count) * float(scene.dt)
            ref_dur = float(start_clk.duration)
            if actual_end <= ref_dur + 1e-12:
                ref_end = min(ref_dur, actual_end)
                clock = ClockPlan([dict(actual_start_s=0.0, actual_end_s=actual_end, reference_start_s=0.0, reference_end_s=ref_end)])
            elif ref_dur <= 0.0:
                clock = ClockPlan([dict(actual_start_s=0.0, actual_end_s=actual_end, reference_start_s=0.0, reference_end_s=0.0)])
            else:
                clock = ClockPlan([
                    dict(actual_start_s=0.0, actual_end_s=ref_dur, reference_start_s=0.0, reference_end_s=ref_dur),
                    dict(actual_start_s=ref_dur, actual_end_s=actual_end, reference_start_s=ref_dur, reference_end_s=ref_dur),
                ])

    require(
        start + count <= scene.clock_limit(local_scene.start_clock),
        'insufficient_observation',
        'Requested probe exceeds the available source clock',
    )
    binding = dict(
        task_id=service.tools.task_id,
        run_id=service.run_id,
        release_id=service.release_id,
        scene_identity=scene.identity,
        physics_identity=protocol['sources']['physics_identity'],
        experiment_protocol_ref=protocol['protocol_ref'],
        task_target_ref=refs['task_target_ref'],
        budget_account_id=protocol['budget_policy']['account_id'],
        reference_intent_ref=prior_ref,
        evaluation_contract_ref=refs['evaluation_contract_ref'],
        start_ref=start_ref,
        base_command_ref=None,
        command_compiler_version=VERSION,
        observer_version='trajectory.repair.observer.v1',
        dependency_manifest_ref=prior['dependency_manifest_ref'],
    )
    provenance = dict(
        source='stage3_local_window_draft', not_actual_state=True,
        stage3_local_draft={k: meta[k] for k in STAGE3_DRAFT_FIELDS},
    )
    plan = from_legacy(
        local_scene,
        {'offsets': []},
        start,
        count,
        binding=binding,
        clock_plan=clock,
        provenance=provenance,
    )
    require(plan.arrays['reference_time_s'][-2] <= limit + 1e-9,
            'binding_mismatch', 'Control starts beyond Stage 3 coverage')
    # Attach explicit geometric_base so ctx.retarget(preload_mode='preserve_base_delta') works cleanly.
    ref_t = np.asarray(plan.arrays['reference_time_s'], dtype=np.float64)
    gb_wrists = {}
    gb_q = {}
    j_cursor = 0
    for hi_idx, h_rec in enumerate(scene.b.hands):
        side = str(h_rec['side']).strip().lower()
        sampler = local_scene.roots[hi_idx]
        gb_wrists[side] = np.stack([sampler.at(float(t)) for t in ref_t], axis=0)
        h_slice = h_rec.get('slice')
        jids = h_rec.get('jids')
        if isinstance(h_slice, slice):
            q_cols = local_scene.q[:, h_slice]
            n_j = int(q_cols.shape[1])
        else:
            n_j = int(len(jids)) if jids is not None else 0
            if n_j <= 0:
                n_j = local_scene.q.shape[1] // max(1, len(scene.b.hands))
            q_cols = local_scene.q[:, j_cursor:j_cursor + n_j]
        gb_q[side] = (
            np.column_stack([np.interp(ref_t, local_scene.t, q_cols[:, c]) for c in range(n_j)])
            if n_j > 0 else np.zeros((len(ref_t), 0), dtype=np.float64)
        )
        j_cursor += n_j
    plan.geometric_base = dict(
        reference_time_s=ref_t.copy(),
        wrists=gb_wrists,
        q=gb_q,
        source='stage3_local_window_draft',
        draft_sha256=meta['draft_sha256'],
    )
    return plan
