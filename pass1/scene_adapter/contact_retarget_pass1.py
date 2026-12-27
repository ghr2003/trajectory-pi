"""Native first-class Pass 1 bridge for 28-DoF object- & contact-aware hand retargeting.

Runs inside ``scene_adapter.adapter.assemble()`` directly against the compiled MuJoCo
``MjModel`` (with exact CoACD hulls, support surfaces, and hardware-agnostic robot hands)
AFTER Stage 2 ``mesh_edits`` / ``object_edits`` / T=0 settling sync have produced the
authoritative object trajectories ``E*(t)``, and BEFORE Stage 3 ``hand_edits`` are applied.

Design invariants:
  - Zero hardware hardcoding: resolves robot fingers, pad normals, and limits from ``MjModel``
    and ``RobotEmbodimentSpec`` dynamically.
  - Strict immutability of Stage 1 RGB observations: ``q_video``, ``wrist_video``,
    ``wrist_raw_video``, and ``keypoints_world`` are never mutated.
  - Content-addressed on-disk + in-process caching under ``<model_cache>/retarget_28dof/``
    so repeated Stage 3 probes (``inspect_state``), windowed merges, and final ``convert()``
    share bit-for-bit identical 28-DoF base tracks in <5 ms after the initial solve.
  - Clean deterministic mode resolution (explicit kwarg > declared document field >
    default ``'auto'``; never reads environment variables so frozen experiments remain
    strictly reproducible) that activates automatically on real articulated multi-finger
    scenes while cleanly skipping minimal 1-finger / all-zero synthetic unit-test fixtures.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import copy
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

VALID_RETARGET_MODES: tuple[str, ...] = ('auto', 'contact_28dof', 'legacy_video')
RETARGET_PASS1_SCHEMA = 'scene_adapter.contact_retarget_28dof.v1'
SYNCED_HUMAN_INPUTS_SCHEMA = 'scene_adapter.synced_human_inputs.v1'
VALID_SYNC_STATUSES: tuple[str, ...] = ('synced', 'verified_identity', 'missing_semantic_evidence')
SYNC_TRANSFORM_RULE = 'grasp_phase_co_transport_raw_to_final_once.v1'
_CACHE_FORMAT_VERSION = 'v3'
_MEM_CACHE_MAX_ENTRIES = 16
_MEM_CACHE: OrderedDict[str, tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]] = OrderedDict()
_SOLVER_FILE_SHA_CACHE: tuple[Any, str] | None = None


def compute_synced_inputs_metadata_digest(meta: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 of synced_human_inputs metadata (excluding the digest field itself)."""
    payload = {k: v for k, v in meta.items() if k != 'synced_inputs_digest'}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()


def _canonical_array_sha256(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.shape).encode('utf-8'))
    h.update(c.dtype.str.encode('utf-8'))
    h.update(c.tobytes())
    return h.hexdigest()


def _validate_rigid_se3_track(
    track: np.ndarray,
    *,
    expected_frames: int,
    label: str,
) -> tuple[bool, str | None]:
    """Validate finite proper rigid SE(3) track (shape, orthogonality, unit det=+1, bottom row)."""
    arr = np.asarray(track, dtype=np.float64)
    if arr.ndim != 3 or arr.shape != (expected_frames, 4, 4):
        return False, f'{label}:invalid_se3_shape:{tuple(arr.shape)}'
    if not np.isfinite(arr).all():
        return False, f'{label}:nonfinite_se3'
    bottom_err = float(np.max(np.abs(arr[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))))
    if bottom_err > 1e-4:
        return False, f'{label}:invalid_homogeneous_row:{bottom_err:.3e}'
    rot = arr[:, :3, :3]
    rtr = np.einsum('nji,njk->nik', rot, rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3, dtype=np.float64)[None, :, :])))
    if ortho_err > 1e-3:
        return False, f'{label}:non_orthonormal_rotation:{ortho_err:.3e}'
    dets = np.linalg.det(rot)
    if float(np.min(dets)) <= 0.0 or float(np.max(np.abs(dets - 1.0))) > 1e-3:
        return False, f'{label}:invalid_rotation_determinant:min={float(np.min(dets)):.4f},max={float(np.max(dets)):.4f}'
    return True, None


def _ensure_op_lib_on_path() -> None:
    import pass1  # noqa: F401
    op_lib = Path(__file__).resolve().parents[2] / 'operation_library_v1'
    if op_lib.is_dir() and str(op_lib) not in sys.path:
        sys.path.insert(0, str(op_lib))


def _solver_implementation_digest() -> str:
    global _SOLVER_FILE_SHA_CACHE
    internal_dir = Path(__file__).resolve().parents[1] / '_internal'
    internal_solver = internal_dir / 'retarget_pass1_min.py'
    op_solver = Path(__file__).resolve().parents[2] / 'operation_library_v1' / 'library' / 'contact_retarget_28dof.py'
    solver_path = internal_solver if internal_solver.is_file() else op_solver
    tracked_paths = [solver_path]
    for helper_name in ('wrist_constraints.py', 'opposing_clamp_escape.py', 'retarget_topology_guard.py', 'demo2skill_finger_first.py'):
        hp = internal_dir / helper_name
        if hp.is_file():
            tracked_paths.append(hp)
    cache_id = tuple((str(p), int(p.stat().st_mtime_ns), int(p.stat().st_size)) for p in tracked_paths)
    if _SOLVER_FILE_SHA_CACHE is None or _SOLVER_FILE_SHA_CACHE[0] != cache_id:
        h = hashlib.sha256()
        for p in tracked_paths:
            raw = p.read_bytes()
            h.update(f'{p.name}:{len(raw)}\0'.encode('utf-8'))
            h.update(raw)
            h.update(b'\0')
        _SOLVER_FILE_SHA_CACHE = (cache_id, h.hexdigest())
    return _SOLVER_FILE_SHA_CACHE[1]


def _normalize_mode_token(raw: Any, *, source: str) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return 'contact_28dof' if raw else 'legacy_video'
    tok = str(raw).strip().lower()
    if not tok:
        return None
    if tok in ('1', 'true', 'yes', 'on', 'contact_28dof', '28dof', 'enabled'):
        return 'contact_28dof'
    if tok in ('0', 'false', 'no', 'off', 'legacy', 'legacy_video', 'disabled'):
        return 'legacy_video'
    if tok == 'auto':
        return 'auto'
    raise ValueError(
        f'Invalid Pass 1 retarget mode from {source}: {raw!r}; '
        f'expected one of {VALID_RETARGET_MODES} (or bool / 0 / 1)'
    )


def resolve_pass1_retarget_mode(
    document: Mapping[str, Any] | None = None,
    explicit_mode: Any = None,
) -> str:
    """Resolve effective Pass 1 hand retargeting mode with strict deterministic precedence.

    Precedence: explicit argument > ``document.hand_retarget_mode`` >
    ``document.reference_refinement.hand_retarget_mode`` > default ``'auto'``.
    Environment variables are intentionally ignored so frozen experiment semantics cannot be
    implicitly altered out-of-band.
    """
    if explicit_mode is not None:
        resolved = _normalize_mode_token(explicit_mode, source='explicit_mode')
        if resolved is not None:
            return resolved
    if isinstance(document, Mapping):
        if document.get('hand_retarget_mode') is not None:
            resolved = _normalize_mode_token(document['hand_retarget_mode'], source='document.hand_retarget_mode')
            if resolved is not None:
                return resolved
        ref_pol = document.get('reference_refinement')
        if isinstance(ref_pol, Mapping) and ref_pol.get('hand_retarget_mode') is not None:
            resolved = _normalize_mode_token(
                ref_pol['hand_retarget_mode'],
                source='document.reference_refinement.hand_retarget_mode',
            )
            if resolved is not None:
                return resolved
    return 'auto'


def resolve_pass1_retarget_constraints_profile(
    document: Mapping[str, Any] | None = None,
    explicit_profile: Any = None,
    spec: Mapping[str, Any] | None = None,
) -> str:
    """Resolve effective ``retarget_constraints_profile`` (default ``'baseline_v1'``)."""
    _ensure_op_lib_on_path()
    from _internal.wrist_constraints import normalize_retarget_constraints_profile

    if explicit_profile is not None:
        return normalize_retarget_constraints_profile(explicit_profile)
    if isinstance(document, Mapping):
        if document.get('retarget_constraints_profile') is not None:
            return normalize_retarget_constraints_profile(document['retarget_constraints_profile'])
        ref_pol = document.get('reference_refinement')
        if isinstance(ref_pol, Mapping) and ref_pol.get('retarget_constraints_profile') is not None:
            return normalize_retarget_constraints_profile(ref_pol['retarget_constraints_profile'])
    if isinstance(spec, Mapping):
        if spec.get('retarget_constraints_profile') is not None:
            return normalize_retarget_constraints_profile(spec['retarget_constraints_profile'])
        sem_spec = spec.get('semantic_spec')
        if isinstance(sem_spec, Mapping) and sem_spec.get('retarget_constraints_profile') is not None:
            return normalize_retarget_constraints_profile(sem_spec['retarget_constraints_profile'])
    return normalize_retarget_constraints_profile(None)


def _resolve_side_position_limits(
    model: Any,
    side: str,
    records: Mapping[str, Mapping[str, Any]],
    native_joint_limits: Mapping[str, np.ndarray] | None,
) -> np.ndarray | None:
    """Resolve per-joint [lo, hi] intersection from native_joint_limits and compiled MjModel."""
    import mujoco

    rec = records.get(side) if isinstance(records, Mapping) else None
    joint_names = list(rec.get('joint_names') or ()) if isinstance(rec, Mapping) else []

    native_arr: np.ndarray | None = None
    if native_joint_limits is not None and side in native_joint_limits and native_joint_limits[side] is not None:
        cand = np.asarray(native_joint_limits[side], dtype=np.float64)
        if cand.ndim == 2 and cand.shape[1] == 2:
            native_arr = cand

    n_joints = len(joint_names) if joint_names else (int(native_arr.shape[0]) if native_arr is not None else 0)
    if n_joints == 0:
        return None
    if native_arr is not None and native_arr.shape[0] != n_joints:
        native_arr = None

    lo_mod = np.full(n_joints, -np.inf, dtype=np.float64)
    hi_mod = np.full(n_joints, np.inf, dtype=np.float64)

    def _merge_interval(idx: int, raw_lo: float, raw_hi: float) -> None:
        v_lo = math.isfinite(raw_lo)
        v_hi = math.isfinite(raw_hi)
        if v_lo and v_hi and raw_lo > raw_hi:
            return
        if v_lo:
            lo_mod[idx] = max(lo_mod[idx], float(raw_lo))
        if v_hi:
            hi_mod[idx] = min(hi_mod[idx], float(raw_hi))

    if model is not None and joint_names:
        jids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(jn))) for jn in joint_names]
        if all(j >= 0 for j in jids):
            for idx, jid in enumerate(jids):
                if bool(model.jnt_limited[jid]):
                    _merge_interval(idx, float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
            act_names = list(rec.get('actuator_names') or ()) if isinstance(rec, Mapping) else []
            if len(act_names) == len(jids):
                aids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(an))) for an in act_names]
                for idx, (jid, aid) in enumerate(zip(jids, aids, strict=True)):
                    if aid >= 0 and int(model.actuator_trnid[aid, 0]) == jid and bool(model.actuator_ctrllimited[aid]):
                        _merge_interval(idx, float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1]))
            else:
                jid_to_idx = {jid: idx for idx, jid in enumerate(jids)}
                for aid in range(int(model.nu)):
                    if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                        continue
                    idx = jid_to_idx.get(int(model.actuator_trnid[aid, 0]))
                    if idx is not None and bool(model.actuator_ctrllimited[aid]):
                        _merge_interval(idx, float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1]))

    out = np.column_stack((np.full(n_joints, -np.inf, dtype=np.float64), np.full(n_joints, np.inf, dtype=np.float64)))
    any_bounded = False
    for j in range(n_joints):
        valid_los: list[float] = []
        valid_his: list[float] = []
        m_lo = float(lo_mod[j])
        m_hi = float(hi_mod[j])
        m_valid = not (math.isfinite(m_lo) and math.isfinite(m_hi) and m_lo > m_hi)
        if m_valid:
            if math.isfinite(m_lo):
                valid_los.append(m_lo)
            if math.isfinite(m_hi):
                valid_his.append(m_hi)

        if native_arr is not None:
            n_lo = float(native_arr[j, 0])
            n_hi = float(native_arr[j, 1])
            n_lo_ok = math.isfinite(n_lo)
            n_hi_ok = math.isfinite(n_hi)
            # Ignore native column only if native itself is inverted (n_lo > n_hi) or bad infinity.
            bad_n_inf = (not math.isnan(n_lo) and n_lo == math.inf) or (not math.isnan(n_hi) and n_hi == -math.inf)
            if not bad_n_inf and not (n_lo_ok and n_hi_ok and n_lo > n_hi):
                if n_lo_ok:
                    valid_los.append(n_lo)
                if n_hi_ok:
                    valid_his.append(n_hi)

        lo_j = max(valid_los) if valid_los else -np.inf
        hi_j = min(valid_his) if valid_his else np.inf
        # If native & model intervals are disjoint (lo_j > hi_j), fall back strictly to MjModel bounds.
        if math.isfinite(lo_j) and math.isfinite(hi_j) and lo_j > hi_j:
            if m_valid and (math.isfinite(m_lo) or math.isfinite(m_hi)):
                lo_j = m_lo
                hi_j = m_hi
            else:
                lo_j = -np.inf
                hi_j = np.inf

        out[j, 0] = lo_j
        out[j, 1] = hi_j
        if math.isfinite(lo_j) or math.isfinite(hi_j):
            any_bounded = True

    return out if any_bounded else None


def _build_hand_bindings(
    model: Any,
    sides: list[str],
    records: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    import mujoco

    bindings: list[dict[str, Any]] = []
    for side in sides:
        rec = records[side]
        root_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(rec['root_body'])))
        free_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(rec['free_joint'])))
        jids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(jn))) for jn in rec['joint_names']]
        bindings.append(dict(
            side=side,
            body_id=root_bid,
            free_jid=free_jid,
            jids=jids,
            joint_names=list(rec['joint_names']),
        ))
    return bindings


def is_scene_eligible_for_28dof(
    model: Any,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
    *,
    embodiment: Any | None = None,
) -> tuple[bool, str]:
    """Check hardware-agnostically whether this scene supports full 28-DoF contact retargeting.

    Returns ``(eligible, reason)``. Real multi-finger articulated hands (Sharpa, Allegro, Shadow,
    Inspire, etc.) with non-degenerate 3D 21-point keypoints qualify automatically; minimal
    1-finger / all-zero synthetic unit-test fixtures cleanly report ineligible in ``auto`` mode.
    """
    _ensure_op_lib_on_path()
    from library.contact_retarget_28dof import resolve_hand_kinematic_model

    sides = list(document.get('hands') or ())
    hands = products.get('hands') or {}
    if not sides or not all(s in hands and s in records for s in sides):
        return False, 'missing_participating_hands'
    frames = products.get('frames')
    if frames is None or len(frames) < 2:
        return False, 'insufficient_frames'

    hand_bindings = _build_hand_bindings(model, sides, records)
    for side, hb in zip(sides, hand_bindings, strict=True):
        hand = hands[side]
        kp = hand.get('keypoints_world')
        if kp is None:
            return False, f'{side}:missing_keypoints_world'
        kp_arr = np.asarray(kp, dtype=np.float64)
        if kp_arr.ndim != 3 or kp_arr.shape[1:] != (21, 3) or not np.isfinite(kp_arr).all():
            return False, f'{side}:invalid_keypoints_shape'
        valid = np.asarray(hand.get('valid', np.ones(len(kp_arr), dtype=bool)), dtype=bool)
        if not np.any(valid):
            return False, f'{side}:no_valid_frames'
        # Reject degenerate all-zero / collapsed synthetic test keypoints (real human hands span > 8 cm).
        span_m = float(np.max(np.ptp(kp_arr[valid], axis=1)))
        if not np.isfinite(span_m) or span_m < 0.025:
            return False, f'{side}:degenerate_keypoints_span_{span_m:.4f}m'
        if hb['body_id'] < 0 or hb['free_jid'] < 0:
            return False, f'{side}:missing_floating_hand_root'
        try:
            hm = resolve_hand_kinematic_model(
                model,
                side,
                hand_binding=hb,
                embodiment=embodiment,
            )
        except Exception as exc:
            return False, f'{side}:hand_resolution_failed:{exc}'
        if len(hm.fingers) < 2 or len(hm.joint_ids) < 6:
            return False, f'{side}:minimal_non_multifinger_fixture(fingers={len(hm.fingers)},joints={len(hm.joint_ids)})'

    return True, 'eligible'


def compute_synced_human_inputs(
    spec: Mapping[str, Any] | None,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    originals: Mapping[str, np.ndarray] | None = None,
    *,
    mapping: Mapping[str, Mapping[str, Any]] | None = None,
    retarget_constraints_profile: Any = None,
) -> dict[str, Any]:
    """Compute canonical Stage-2 synced human 21-keypoints & wrists from immutable raw inputs -> final E*(t).

    Always transforms ONCE from immutable raw Stage 1 inputs (``keypoints_world``,
    ``wrist_raw_video``, and raw object poses ``originals`` / ``T_world_object_raw``) to
    the current target object poses ``fit['T_world_object']`` — never mutating any array in
    ``products`` and never chaining transforms on top of already-transported points.

    Explicitly distinguishes:
      - ``'synced'``: verified non-identity rigid co-transport applied once from raw -> target.
      - ``'verified_identity'``: semantic + raw/target evidence verified; active grasp transforms
        were exact identity (or no free-entity grasp spans required transport).
      - ``'missing_semantic_evidence'``: semantic spec, raw/target tracks, frame bindings, SE(3)
        validity, or unambiguous grasp spans are absent/invalid. Never masquerades as synced.
    """
    from authoring_adapter.trajectory_edits import CO_TRANSPORT_BLEND_FRAMES, blend_window, frame_index
    _ensure_op_lib_on_path()
    from _internal.wrist_constraints import gate_co_transport_object_delta, is_kinematic_bounded_profile

    constraints_profile = resolve_pass1_retarget_constraints_profile(
        document,
        explicit_profile=retarget_constraints_profile,
        spec=spec,
    )

    sides = list(document.get('hands') or ())
    hands_prod = products.get('hands') or {}
    frames = np.asarray(products.get('frames', ()))
    timestamps = np.asarray(products.get('time_s', ()), dtype=np.float64)
    n_f = int(len(frames))

    entity_ids: list[str] = []
    if isinstance(mapping, Mapping):
        for ent, ent_spec in mapping.items():
            if isinstance(ent_spec, Mapping) and ent_spec.get('kind') != 'robot':
                entity_ids.append(str(ent))
    if not entity_ids and isinstance(document.get('entities'), Mapping):
        entity_ids = [str(k) for k in document['entities'].keys()]

    def _build_missing(reason: str, details: Mapping[str, Any] | None = None,
                       *, kp_by_side=None, wrist_by_side=None, hand_valid_arr=None) -> dict[str, Any]:
        kp_map = kp_by_side if isinstance(kp_by_side, dict) else {}
        w_map = wrist_by_side if isinstance(wrist_by_side, dict) else {}
        kp_stack = (
            np.stack([kp_map[s] for s in sides], axis=1)
            if sides and all(s in kp_map for s in sides)
            else None
        )
        w_stack = (
            np.stack([w_map[s] for s in sides], axis=1)
            if sides and all(s in w_map for s in sides)
            else None
        )
        sf_arr = frames.astype(np.int64, copy=True) if frames.ndim == 1 and frames.dtype.kind in 'iu' else None
        ts_arr = timestamps.copy() if timestamps.ndim == 1 else None
        meta = dict(
            schema=SYNCED_HUMAN_INPUTS_SCHEMA,
            sync_status='missing_semantic_evidence',
            keypoints_synced_verified=False,
            reason=str(reason),
            missing_evidence_details=dict(details or {}),
            hand_sides=list(sides),
            entity_ids=list(entity_ids),
            frame_count=n_f,
            coordinate_frame='world_right_handed_z_up',
            units='m',
            transform_rule=SYNC_TRANSFORM_RULE,
            transform_application_count=0,
            max_translation_delta_m=0.0,
            max_rotation_delta_rad=0.0,
            grasp_span_count=0,
            applied_spans=[],
            array_sha256={},
            verification=dict(
                shape_ok=False,
                finite_ok=False,
                se3_ok=False,
                direction_ok=False,
                scale_ok=False,
                verified=False,
                reason=str(reason),
            ),
        )
        meta['synced_inputs_digest'] = compute_synced_inputs_metadata_digest(meta)
        return dict(
            sync_status='missing_semantic_evidence',
            keypoints_synced_verified=False,
            keypoints_by_side=kp_map,
            wrist_by_side=w_map,
            keypoints_synced=kp_stack,
            wrist_synced=w_stack,
            hand_valid=hand_valid_arr,
            source_frames=sf_arr,
            timestamps=ts_arr,
            metadata=meta,
        )

    if (
        not sides
        or not all(s in hands_prod for s in sides)
        or frames.ndim != 1
        or n_f < 2
        or frames.dtype.kind not in 'iu'
        or not np.all(np.diff(frames.astype(np.int64)) > 0)
        or timestamps.shape != (n_f,)
        or not np.isfinite(timestamps).all()
        or not np.all(np.diff(timestamps) > 0)
    ):
        return _build_missing('invalid_hands_or_shared_clock')

    frames_i64 = frames.astype(np.int64, copy=True)
    kp_raw_by_side: dict[str, np.ndarray] = {}
    wrist_raw_by_side: dict[str, np.ndarray] = {}
    valid_by_side: dict[str, np.ndarray] = {}
    for side in sides:
        hand = hands_prod[side]
        kp_val = hand.get('keypoints_world')
        w_val = hand.get('wrist_raw_video')
        if w_val is None:
            w_val = hand.get('wrist_video')
        if w_val is None:
            w_val = hand.get('wrist')
        if kp_val is None or w_val is None:
            return _build_missing(f'{side}:missing_raw_hand_arrays')
        kp_arr = np.asarray(kp_val, dtype=np.float64).copy()
        w_arr = np.asarray(w_val, dtype=np.float64).copy()
        v_arr = np.asarray(hand.get('valid', np.ones(n_f, dtype=bool)), dtype=bool).copy()
        if kp_arr.shape != (n_f, 21, 3) or not np.isfinite(kp_arr).all():
            return _build_missing(f'{side}:invalid_raw_keypoints')
        w_ok, w_err = _validate_rigid_se3_track(w_arr, expected_frames=n_f, label=f'{side}:wrist_raw')
        if not w_ok:
            return _build_missing(w_err or f'{side}:invalid_raw_wrist')
        if v_arr.shape != (n_f,):
            return _build_missing(f'{side}:invalid_hand_valid_mask')
        kp_raw_by_side[side] = kp_arr
        wrist_raw_by_side[side] = w_arr
        valid_by_side[side] = v_arr

    kp_out = {side: arr.copy() for side, arr in kp_raw_by_side.items()}
    wrist_out = {side: arr.copy() for side, arr in wrist_raw_by_side.items()}
    hand_valid = np.column_stack([valid_by_side[s] for s in sides]).astype(bool, copy=False)

    if not isinstance(spec, Mapping):
        return _build_missing(
            'missing_authoring_spec',
            kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
        )
    semantic_spec = spec.get('semantic_spec')
    semantic_entities = semantic_spec.get('entities') if isinstance(semantic_spec, Mapping) else None
    if not isinstance(semantic_entities, Mapping) or not semantic_entities:
        return _build_missing(
            'missing_or_empty_semantic_spec',
            kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
        )

    fit = products.get('fit')
    if not isinstance(fit, Mapping) or fit.get('T_world_object') is None or fit.get('object_ids') is None:
        return _build_missing(
            'missing_target_object_tracks',
            kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
        )

    ids = list(map(str, fit['object_ids']))
    doc_entities = document.get('entities') or {}
    targets = {
        entity: np.asarray(fit['T_world_object'][ids.index(entity_spec['asset_id'])], dtype=np.float64)
        for entity, entity_spec in doc_entities.items()
        if isinstance(entity_spec, Mapping) and entity_spec.get('asset_id') in ids
    }
    if originals is None:
        raw_obj = fit.get('T_world_object_raw')
        if raw_obj is None:
            return _build_missing(
                'missing_raw_object_tracks',
                kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
            )
        orig_map = {
            entity: np.asarray(raw_obj[ids.index(entity_spec['asset_id'])], dtype=np.float64)
            for entity, entity_spec in doc_entities.items()
            if isinstance(entity_spec, Mapping) and entity_spec.get('asset_id') in ids
        }
    else:
        orig_map = {k: np.asarray(v, dtype=np.float64) for k, v in originals.items()}

    # Validate SE(3) rigidity on every free entity's raw & target object tracks.
    for entity in sorted(set(targets) & set(orig_map)):
        if (doc_entities.get(entity) or {}).get('kind') != 'free':
            continue
        ok_b, err_b = _validate_rigid_se3_track(orig_map[entity], expected_frames=n_f, label=f'{entity}:raw')
        if not ok_b:
            return _build_missing(
                err_b or f'{entity}:invalid_raw_object_se3',
                kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
            )
        ok_a, err_a = _validate_rigid_se3_track(targets[entity], expected_frames=n_f, label=f'{entity}:target')
        if not ok_a:
            return _build_missing(
                err_a or f'{entity}:invalid_target_object_se3',
                kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
            )

    by_hand: dict[str, list[tuple[int, int, str]]] = {}
    grasp_span_count = 0
    for entity, body in sorted(semantic_entities.items()):
        if (doc_entities.get(entity) or {}).get('kind') != 'free':
            continue
        if not isinstance(body, Mapping):
            return _build_missing(
                f'{entity}:invalid_semantic_entity_body',
                kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
            )
        if entity not in targets or entity not in orig_map:
            return _build_missing(
                f'{entity}:missing_free_entity_raw_or_target_track',
                dict(entity=entity),
                kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
            )
        for phase in body.get('phases', ()):
            if not isinstance(phase, Mapping):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                return _build_missing(
                    f'{entity}:invalid_phase_source_frames',
                    dict(entity=entity, source_frames=bounds),
                    kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
                )
            try:
                start = frame_index(frames_i64, int(bounds[0]))
                end = frame_index(frames_i64, int(bounds[1]))
            except Exception as exc:
                return _build_missing(
                    'grasp_span_frame_not_in_source_frames',
                    dict(entity=entity, source_frames=list(bounds), error=str(exc)),
                    kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
                )
            if start > end:
                return _build_missing(
                    'invalid_nonincreasing_phase_bounds',
                    dict(entity=entity, source_frames=list(bounds)),
                    kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
                )
            for interaction in phase.get('hand_interactions', ()):
                if not isinstance(interaction, Mapping) or interaction.get('role') != 'grasp':
                    continue
                hand_name = interaction.get('hand')
                if hand_name in kp_out:
                    by_hand.setdefault(hand_name, []).append((start, end, entity))
                    grasp_span_count += 1

    any_nonzero_transform = False
    max_translation_delta_m = 0.0
    max_rotation_delta_rad = 0.0
    applied_spans: list[dict[str, Any]] = []
    gated_spans: list[dict[str, Any]] = []
    gated_glitch_frame_count = 0
    active_checks: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def _asymmetric_cosine_window(
        frames_arr: np.ndarray,
        start_idx: int,
        end_idx: int,
        left_blend: int,
        right_blend: int,
    ) -> np.ndarray:
        """Cosine taper with independent left/right widths; zero outside [start-left, end+right]."""
        w = np.zeros(len(frames_arr), dtype=np.float64)
        f_start = frames_arr[start_idx]
        f_end = frames_arr[end_idx]
        in_core = (frames_arr >= f_start) & (frames_arr <= f_end)
        w[in_core] = 1.0
        if left_blend > 0:
            left_mask = frames_arr < f_start
            if np.any(left_mask):
                d_left = f_start - frames_arr[left_mask]
                in_left = d_left < left_blend
                vals = np.zeros(int(np.sum(left_mask)), dtype=np.float64)
                if np.any(in_left):
                    vals[in_left] = 0.5 * (1.0 + np.cos(np.pi * (d_left[in_left] / float(left_blend))))
                w[left_mask] = vals
        if right_blend > 0:
            right_mask = frames_arr > f_end
            if np.any(right_mask):
                d_right = frames_arr[right_mask] - f_end
                in_right = d_right < right_blend
                vals = np.zeros(int(np.sum(right_mask)), dtype=np.float64)
                if np.any(in_right):
                    vals[in_right] = 0.5 * (1.0 + np.cos(np.pi * (d_right[in_right] / float(right_blend))))
                w[right_mask] = vals
        return w

    for hand_name in sides:
        spans = by_hand.get(hand_name)
        if not spans:
            continue
        ordered_spans = sorted(spans)
        # Unified half-open handoff ownership: when entity A ends at frame `end` where another
        # entity B begins (and no span of A strictly crosses `end`), A owns [start, end) -> closed [start, end - 1].
        # Overlap checking and weight construction operate on this EXACT same effective interval set.
        occupied: dict[int, str] = {}
        valid_spans: list[tuple[int, int, str]] = []
        for start, end, entity in ordered_spans:
            has_other_starting_at_end = any(
                other_ent != entity and other_start == end
                for other_start, _other_end, other_ent in ordered_spans
            )
            same_crosses_end = any(
                same_ent == entity and same_start <= end < same_end
                for same_start, same_end, same_ent in ordered_spans
            )
            eff_end = end - 1 if (has_other_starting_at_end and not same_crosses_end and start < end) else end
            for idx in range(start, eff_end + 1):
                prev = occupied.get(idx)
                if prev is not None and prev != entity:
                    return _build_missing(
                        'overlapping_grasp_spans',
                        dict(hand=hand_name, frame=int(frames_i64[idx]), entities=[prev, entity]),
                        kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
                    )
                occupied[idx] = entity
            valid_spans.append((start, eff_end, entity))

        merged: list[tuple[int, int, str]] = []
        for start, end, entity in valid_spans:
            if merged and merged[-1][2] == entity and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end), entity)
            else:
                merged.append((start, end, entity))

        entity_weights: dict[str, np.ndarray] = {}
        for i_m, (start, end, entity) in enumerate(merged):
            left_blend = CO_TRANSPORT_BLEND_FRAMES
            right_blend = CO_TRANSPORT_BLEND_FRAMES
            if i_m > 0 and merged[i_m - 1][2] != entity:
                frame_gap_left = int(frames_i64[start] - frames_i64[merged[i_m - 1][1]])
                left_blend = min(left_blend, max(0, frame_gap_left) // 2)
            if i_m + 1 < len(merged) and merged[i_m + 1][2] != entity:
                frame_gap_right = int(frames_i64[merged[i_m + 1][0]] - frames_i64[end])
                right_blend = min(right_blend, max(0, frame_gap_right) // 2)
            weight = _asymmetric_cosine_window(frames_i64, start, end, left_blend, right_blend)
            entity_weights[entity] = (
                np.maximum(entity_weights[entity], weight) if entity in entity_weights else weight
            )
            applied_spans.append(dict(
                hand=hand_name,
                entity=entity,
                source_frames=[int(frames_i64[start]), int(frames_i64[end])],
                blend_frames=int(min(left_blend, right_blend)),
                left_blend_frames=int(left_blend),
                right_blend_frames=int(right_blend),
            ))

        # Hard invariant: a single hand can belong to at most ONE entity on every frame (zero double-stacking).
        if len(entity_weights) > 1:
            active_counts = np.sum([w > 0.0 for w in entity_weights.values()], axis=0)
            bad_idx = np.flatnonzero(active_counts > 1)
            if len(bad_idx) > 0:
                f_idx = int(bad_idx[0])
                active_ents = [ent for ent, w in sorted(entity_weights.items()) if w[f_idx] > 0.0]
                return _build_missing(
                    'overlapping_grasp_blend_weights',
                    dict(hand=hand_name, frame=int(frames_i64[f_idx]), entities=active_ents),
                    kp_by_side=kp_out, wrist_by_side=wrist_out, hand_valid_arr=hand_valid,
                )

        wrist = wrist_out[hand_name]
        kp_h = kp_out[hand_name]
        for entity, weight in entity_weights.items():
            before = orig_map[entity]
            after = targets[entity]
            active = weight > 0.0
            if not np.any(active):
                continue
            r_before = before[:, :3, :3]
            r_after = after[:, :3, :3]
            t_before = before[:, :3, 3]
            t_after = after[:, :3, 3]
            delta_r = r_after @ r_before.transpose(0, 2, 1)
            trans_diff = t_after - t_before
            gated_mask = np.zeros(n_f, dtype=bool)
            if is_kinematic_bounded_profile(constraints_profile):
                delta_r, trans_diff, gated_mask, gate_info = gate_co_transport_object_delta(
                    delta_r,
                    trans_diff,
                    wrist_raw_by_side[hand_name],
                    timestamps,
                    active,
                    blend_frames=CO_TRANSPORT_BLEND_FRAMES,
                )
                if int(gate_info.get('gated_frame_count', 0)) > 0:
                    gated_glitch_frame_count += int(gate_info['gated_frame_count'])
                    gated_spans.append(dict(hand=hand_name, entity=entity, **gate_info))
            delta_rotvec = Rotation.from_matrix(delta_r).as_rotvec()
            rot_mag = float(np.max(np.linalg.norm(delta_rotvec[active], axis=1)))
            trans_mag = float(np.max(np.linalg.norm(trans_diff[active], axis=1)))
            max_rotation_delta_rad = max(max_rotation_delta_rad, rot_mag)
            max_translation_delta_m = max(max_translation_delta_m, trans_mag)
            if rot_mag < 1e-9 and trans_mag < 1e-9:
                continue
            any_nonzero_transform = True

            # Construct ONE exact rigid SE(3) transform per active frame:
            #   R_w = exp(w * delta_rotvec) in SO(3)
            #   t_target_w = t_before + w * (t_after - t_before)
            # Apply the EXACT same rigid transform to both the wrist pose and all 21 keypoints
            # so bone lengths and hand-frame geometry are strictly preserved even at 90° / 180° blends.
            r_w_act = Rotation.from_rotvec(weight[active, None] * delta_rotvec[active]).as_matrix()
            t_before_act = t_before[active]
            t_target_w_act = t_before_act + weight[active, None] * trans_diff[active]

            p_w_act = wrist[active, :3, 3]
            wrist[active, :3, 3] = np.einsum('nij,nj->ni', r_w_act, p_w_act - t_before_act) + t_target_w_act
            wrist[active, :3, :3] = r_w_act @ wrist[active, :3, :3]

            rel_kp_act = kp_h[active] - t_before_act[:, None, :]
            kp_h[active] = np.einsum('nij,nkj->nki', r_w_act, rel_kp_act) + t_target_w_act[:, None, :]

            full_mask = (weight >= (1.0 - 1e-12)) & (~gated_mask)
            active_checks.append((hand_name, entity, active, full_mask, r_w_act, before, after))

    kp_synced = np.stack([kp_out[s] for s in sides], axis=1)
    wrist_synced = np.stack([wrist_out[s] for s in sides], axis=1)

    # Independent verification of shape, finiteness, SE(3), transform direction, and rigid scale
    # across ALL active frames (both transition frames 0 < w < 1 and full-weight frames w == 1).
    shape_ok = bool(
        kp_synced.shape == (n_f, len(sides), 21, 3)
        and wrist_synced.shape == (n_f, len(sides), 4, 4)
        and hand_valid.shape == (n_f, len(sides))
        and hand_valid.dtype == np.bool_
        and frames_i64.shape == (n_f,)
        and timestamps.shape == (n_f,)
    )
    finite_ok = bool(
        np.isfinite(kp_synced).all()
        and np.isfinite(wrist_synced).all()
        and np.isfinite(timestamps).all()
    )
    se3_ok = True
    se3_err = None
    for hi, side in enumerate(sides):
        ok_w, err_w = _validate_rigid_se3_track(wrist_synced[:, hi], expected_frames=n_f, label=f'{side}:wrist_synced')
        if not ok_w:
            se3_ok = False
            se3_err = err_w
            break

    max_local_residual_m = 0.0
    max_scale_err_m = 0.0
    max_hand_frame_residual_m = 0.0
    max_transition_se3_ortho_err = 0.0
    checked_active_frame_count = 0
    checked_transition_frame_count = 0
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    for hand_name, entity, active_mask, full_mask, r_w_act, before, after in active_checks:
        n_act = int(np.sum(active_mask))
        n_trans = int(np.sum(active_mask & (~full_mask)))
        checked_active_frame_count += n_act
        checked_transition_frame_count += n_trans

        # Transition SE(3) orthogonality & proper rotation determinant on ALL active frames.
        rtr = np.einsum('nji,njk->nik', r_w_act, r_w_act)
        ortho_err = float(np.max(np.abs(rtr - eye3)))
        dets = np.linalg.det(r_w_act)
        det_err = float(np.max(np.abs(dets - 1.0)))
        max_transition_se3_ortho_err = max(max_transition_se3_ortho_err, ortho_err, det_err)
        if ortho_err > 1e-3 or float(np.min(dets)) <= 0.0 or det_err > 1e-3:
            se3_ok = False
            se3_err = f'{hand_name}:{entity}:transition_se3_non_orthonormal(ortho={ortho_err:.3e},det_err={det_err:.3e})'

        # Rigid pairwise bone-length invariance across ALL 21x21 keypoint pairs on ALL active frames (w > 0).
        kp_r_act = kp_raw_by_side[hand_name][active_mask]
        kp_s_act = kp_out[hand_name][active_mask]
        raw_pair_d = np.linalg.norm(kp_r_act[:, :, None, :] - kp_r_act[:, None, :, :], axis=-1)
        syn_pair_d = np.linalg.norm(kp_s_act[:, :, None, :] - kp_s_act[:, None, :, :], axis=-1)
        max_scale_err_m = max(max_scale_err_m, float(np.max(np.abs(syn_pair_d - raw_pair_d))))

        # Wrist-to-keypoint rigid hand-frame invariance across ALL active frames (w > 0).
        wr_r_act = wrist_raw_by_side[hand_name][active_mask]
        wr_s_act = wrist_out[hand_name][active_mask]
        kp_in_wr_raw = np.einsum('nji,nkj->nki', wr_r_act[:, :3, :3], kp_r_act - wr_r_act[:, None, :3, 3])
        kp_in_wr_syn = np.einsum('nji,nkj->nki', wr_s_act[:, :3, :3], kp_s_act - wr_s_act[:, None, :3, 3])
        max_hand_frame_residual_m = max(
            max_hand_frame_residual_m,
            float(np.max(np.linalg.norm(kp_in_wr_syn - kp_in_wr_raw, axis=2))),
        )

        # Object-local direction invariant on full-weight grasp frames (w == 1).
        if np.any(full_mask):
            kp_r = kp_raw_by_side[hand_name][full_mask]
            kp_s = kp_out[hand_name][full_mask]
            loc_before = np.einsum('nji,nkj->nki', before[full_mask, :3, :3], kp_r - before[full_mask, None, :3, 3])
            loc_after = np.einsum('nji,nkj->nki', after[full_mask, :3, :3], kp_s - after[full_mask, None, :3, 3])
            max_local_residual_m = max(
                max_local_residual_m,
                float(np.max(np.linalg.norm(loc_after - loc_before, axis=2))),
            )

    direction_ok = bool(max_local_residual_m <= 1e-6 and max_hand_frame_residual_m <= 1e-6)
    scale_ok = bool(max_scale_err_m <= 1e-6)
    sync_status = 'synced' if any_nonzero_transform else 'verified_identity'
    verified = bool(shape_ok and finite_ok and se3_ok and direction_ok and scale_ok and sync_status in ('synced', 'verified_identity'))

    raw_kp_stack = np.stack([kp_raw_by_side[s] for s in sides], axis=1)
    raw_wrist_stack = np.stack([wrist_raw_by_side[s] for s in sides], axis=1)
    raw_obj_keys = sorted(orig_map.keys())
    tgt_obj_keys = sorted(targets.keys())
    raw_obj_sha = hashlib.sha256(
        b''.join(
            k.encode('utf-8') + _canonical_array_sha256(orig_map[k]).encode('utf-8')
            for k in raw_obj_keys
        )
    ).hexdigest()
    tgt_obj_sha = hashlib.sha256(
        b''.join(
            k.encode('utf-8') + _canonical_array_sha256(targets[k]).encode('utf-8')
            for k in tgt_obj_keys
        )
    ).hexdigest()
    array_sha256 = dict(
        keypoints_synced=_canonical_array_sha256(kp_synced),
        wrist_synced=_canonical_array_sha256(wrist_synced),
        hand_valid=_canonical_array_sha256(hand_valid),
        source_frames=_canonical_array_sha256(frames_i64),
        timestamps=_canonical_array_sha256(timestamps),
    )
    meta = dict(
        schema=SYNCED_HUMAN_INPUTS_SCHEMA,
        sync_status=sync_status,
        keypoints_synced_verified=verified,
        reason=(
            'co_transported_from_raw_to_settled_once'
            if sync_status == 'synced'
            else ('no_grasp_spans_identity' if grasp_span_count == 0 else 'zero_object_delta_verified_identity')
        ),
        hand_sides=list(sides),
        entity_ids=list(entity_ids),
        frame_count=n_f,
        coordinate_frame='world_right_handed_z_up',
        units='m',
        transform_rule=SYNC_TRANSFORM_RULE,
        transform_application_count=1 if any_nonzero_transform else 0,
        max_translation_delta_m=float(max_translation_delta_m),
        max_rotation_delta_rad=float(max_rotation_delta_rad),
        grasp_span_count=int(grasp_span_count),
        applied_spans=applied_spans,
        retarget_constraints_profile=constraints_profile,
        gated_glitch_frame_count=int(gated_glitch_frame_count),
        gated_spans=gated_spans,
        array_sha256=array_sha256,
        raw_keypoints_sha256=_canonical_array_sha256(raw_kp_stack),
        raw_wrist_sha256=_canonical_array_sha256(raw_wrist_stack),
        raw_object_tracks_sha256=raw_obj_sha,
        target_object_tracks_sha256=tgt_obj_sha,
        verification=dict(
            shape_ok=shape_ok,
            finite_ok=finite_ok,
            se3_ok=se3_ok,
            se3_error=se3_err,
            direction_ok=direction_ok,
            scale_ok=scale_ok,
            max_local_frame_residual_m=float(max_local_residual_m),
            max_hand_frame_residual_m=float(max_hand_frame_residual_m),
            max_scale_error_m=float(max_scale_err_m),
            max_bone_length_error_m=float(max_scale_err_m),
            max_transition_se3_ortho_error=float(max_transition_se3_ortho_err),
            checked_active_frame_count=int(checked_active_frame_count),
            checked_transition_frame_count=int(checked_transition_frame_count),
            verified=verified,
        ),
    )
    meta['synced_inputs_digest'] = compute_synced_inputs_metadata_digest(meta)
    return dict(
        sync_status=sync_status,
        keypoints_synced_verified=verified,
        keypoints_by_side=kp_out,
        wrist_by_side=wrist_out,
        keypoints_synced=kp_synced,
        wrist_synced=wrist_synced,
        hand_valid=hand_valid,
        source_frames=frames_i64,
        timestamps=timestamps.copy(),
        metadata=meta,
    )


def _co_transport_human_inputs_to_settled_objects(
    spec: Mapping[str, Any] | None,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    originals: Mapping[str, np.ndarray] | None,
    *,
    retarget_constraints_profile: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Rigidly co-transport human 21-keypoints & initial wrists from raw E_raw(t) to settled E*(t).

    Follows the exact grasp-phase blend schedule of ``authoring_adapter.trajectory_edits``
    without mutating any array in ``products``.
    """
    synced = compute_synced_human_inputs(
        spec,
        document,
        products,
        originals,
        retarget_constraints_profile=retarget_constraints_profile,
    )
    return synced['keypoints_by_side'], synced['wrist_by_side']


def _surface_geometry_digest(surf: Any, source_kind: str, extra_meta: Mapping[str, Any]) -> dict[str, Any]:
    """Build a deterministic content digest for the exact surface geometry used by the solver."""
    h = hashlib.sha256()
    h.update(str(source_kind).encode('utf-8'))
    h.update(type(surf).__name__.encode('utf-8'))
    h.update(json.dumps(dict(extra_meta), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    if hasattr(surf, 'vertices') and hasattr(surf, 'faces'):
        for arr in (surf.vertices, surf.faces):
            c = np.ascontiguousarray(arr)
            h.update(str(c.shape).encode('utf-8'))
            h.update(c.dtype.str.encode('utf-8'))
            h.update(c.tobytes())
        h.update(b'closed:1' if getattr(surf, 'is_closed', False) else b'closed:0')
    else:
        for gtype, sz, r_g, t_g in getattr(surf, '_primitives', ()):
            h.update(f'prim:{int(gtype)}'.encode('utf-8'))
            for arr in (sz, r_g, t_g):
                c = np.ascontiguousarray(arr, dtype=np.float64)
                h.update(c.tobytes())
        for sub_idx, r_g, t_g in getattr(surf, '_mesh_indices', ()):
            for arr in (sub_idx.vertices, sub_idx.faces, r_g, t_g):
                c = np.ascontiguousarray(arr)
                h.update(str(c.shape).encode('utf-8'))
                h.update(c.dtype.str.encode('utf-8'))
                h.update(c.tobytes())
    return dict(
        source=source_kind,
        surface_type=type(surf).__name__,
        sha256=h.hexdigest(),
        **dict(extra_meta),
    )


def _static_geom_specs(model: Any, static_geom_ids: list[int]) -> list[dict[str, Any]]:
    import mujoco

    specs: list[dict[str, Any]] = []
    for gid in static_geom_ids:
        specs.append(dict(
            geom_id=int(gid),
            name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)) or f'geom:{int(gid)}',
            body_id=int(model.geom_bodyid[gid]),
            geom_type=int(model.geom_type[gid]),
            size=[round(float(x), 9) for x in model.geom_size[gid]],
            pos=[round(float(x), 9) for x in model.geom_pos[gid]],
            quat=[round(float(x), 9) for x in model.geom_quat[gid]],
            contype=int(model.geom_contype[gid]),
            conaffinity=int(model.geom_conaffinity[gid]),
        ))
    return specs


def _compute_result_digest(wrists: np.ndarray, q: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in (wrists, q):
        c = np.ascontiguousarray(arr, dtype=np.float64)
        h.update(str(c.shape).encode('utf-8'))
        h.update(c.dtype.str.encode('utf-8'))
        h.update(c.tobytes())
    return h.hexdigest()


def _extract_scene_object_and_static_inputs(
    model: Any,
    inputs: Any,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    mapping: Mapping[str, Mapping[str, Any]],
    *,
    k_neighbors: int,
) -> tuple[list[str], list[int], np.ndarray, np.ndarray, list[Any], list[dict[str, Any]], list[int]]:
    import mujoco
    from library.contact_retarget_28dof import TriangleSurfaceIndex

    fit = products['fit']
    fit_ids = list(map(str, fit['object_ids']))
    n_f = len(products['frames'])
    assets_by_id = {a['id']: a for a in (products.get('assets') or {}).get('objects', ())}

    obj_ids: list[str] = []
    obj_body_ids: list[int] = []
    obj_tracks: list[np.ndarray] = []
    obj_valid_list: list[np.ndarray] = []
    obj_surfaces: list[Any] = []
    obj_surface_digests: list[dict[str, Any]] = []
    static_geom_ids: list[int] = []

    for entity, spec in mapping.items():
        if spec.get('kind') == 'robot':
            continue
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(spec['body_name'])))
        if bid < 0:
            continue
        if spec.get('kind') == 'static':
            for gname in spec.get('collision_geoms') or ():
                gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(gname)))
                if gid >= 0:
                    static_geom_ids.append(gid)
            continue

        # Dynamic entity: track comes from settled fit['T_world_object'].
        asset_id = spec.get('asset_id')
        if asset_id in fit_ids:
            idx = fit_ids.index(asset_id)
            track = np.asarray(fit['T_world_object'][idx], dtype=np.float64)
            mask = np.asarray(fit['object_observed_mask'][idx], dtype=bool)
        else:
            d_tmp = mujoco.MjData(model)
            mujoco.mj_kinematics(model, d_tmp)
            pose0 = np.eye(4, dtype=np.float64)
            pose0[:3, :3] = d_tmp.xmat[bid].reshape(3, 3)
            pose0[:3, 3] = d_tmp.xpos[bid]
            track = np.repeat(pose0[None], n_f, axis=0)
            mask = np.ones(n_f, dtype=bool)

        col_gids = [
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(gname)))
            for gname in (spec.get('collision_geoms') or ())
        ]
        col_gids = [g for g in col_gids if g >= 0]

        surf = None
        surf_digest: dict[str, Any] | None = None
        if asset_id in assets_by_id:
            a_rec = assets_by_id[asset_id]
            try:
                vis_path = Path(a_rec['path'])
                if not vis_path.is_file() and inputs is not None:
                    vis_path = inputs.artifact({'path': a_rec['path'], 'sha256': a_rec['sha256']})
                if vis_path.is_file() and vis_path.suffix.lower() == '.obj':
                    surf = TriangleSurfaceIndex.from_obj(vis_path, k_neighbors=k_neighbors)
                    # Hash parsed geometry (vertices, faces, is_closed, k_neighbors) via _surface_geometry_digest;
                    # do NOT hash raw OBJ file bytes because authored trimesh OBJ exports vary by 1 ULP in `vn`
                    # vertex normals (which TriangleSurfaceIndex.from_obj ignores), causing 100% cache misses.
                    surf_digest = _surface_geometry_digest(
                        surf,
                        'visual_obj',
                        dict(entity=str(entity), k_neighbors=int(k_neighbors)),
                    )
            except Exception:
                surf = None
                surf_digest = None
        if surf is None:
            surf = TriangleSurfaceIndex.from_model_body(
                model,
                bid,
                geom_ids=col_gids or None,
                k_neighbors=k_neighbors,
            )
            surf_digest = _surface_geometry_digest(
                surf,
                'compiled_model_body',
                dict(entity=str(entity), body_id=int(bid), geom_ids=list(col_gids), k_neighbors=int(k_neighbors)),
            )

        obj_ids.append(str(entity))
        obj_body_ids.append(bid)
        obj_tracks.append(track)
        obj_valid_list.append(mask)
        obj_surfaces.append(surf)
        obj_surface_digests.append(surf_digest)

    if obj_tracks:
        obj_poses = np.stack(obj_tracks, axis=1)
        obj_valid = np.column_stack(obj_valid_list)
    else:
        obj_poses = np.empty((n_f, 0, 4, 4), dtype=np.float64)
        obj_valid = np.empty((n_f, 0), dtype=bool)

    # Deduplicate static geoms while preserving order.
    static_unique = list(dict.fromkeys(static_geom_ids))
    return obj_ids, obj_body_ids, obj_poses, obj_valid, obj_surfaces, obj_surface_digests, static_unique


def _retarget_cache_phases(declared, contract, sides, objects, frames, times):
    """Share a key only for an exact compilation with identical solver contact masks."""
    if contract is None:
        return declared, 'source_frames'
    from library.phase_interactions import PHASE_SCHEMA, compile_phases
    if (not isinstance(declared, Mapping) or not isinstance(declared.get('entities'), Mapping)
            or not isinstance(contract, Mapping)
            or contract.get('schema') != PHASE_SCHEMA
            or compile_phases(declared, frames, times) != contract):
        return contract, 'independent_contract'
    from library.contact_retarget_28dof import _build_semantic_contact_gate
    for side in sides:
        args = side, objects, len(frames), frames, times
        if not np.array_equal(_build_semantic_contact_gate(declared, *args),
                              _build_semantic_contact_gate(contract, *args)):
            return contract, 'different_contact_mask'
    return declared, 'verified_frame_time_equivalence'


def _compute_retarget_cache_key(
    *,
    model_sha: str,
    solver_version: str,
    solver_sha256: str,
    sides: list[str],
    joint_names: list[str],
    keypoints: np.ndarray,
    init_wrists: np.ndarray,
    init_q: np.ndarray,
    hand_valid: np.ndarray,
    obj_ids: list[str],
    obj_poses: np.ndarray,
    obj_valid: np.ndarray,
    surface_digests: list[dict[str, Any]],
    static_geom_specs: list[dict[str, Any]],
    timestamps: np.ndarray,
    source_frames: np.ndarray,
    semantic_phases: Any,
    config_dict: Mapping[str, Any],
    sync_status: str | None = None,
    synced_inputs_digest: str | None = None,
) -> str:
    h = hashlib.sha256()
    meta = dict(
        schema=RETARGET_PASS1_SCHEMA,
        version=_CACHE_FORMAT_VERSION,
        model_sha=model_sha,
        solver_version=solver_version,
        solver_sha256=solver_sha256,
        sides=sides,
        joint_names=joint_names,
        obj_ids=obj_ids,
        surface_digests=surface_digests,
        static_geom_specs=static_geom_specs,
        semantic_phases=semantic_phases,
        config=dict(config_dict),
        sync_status=sync_status,
        synced_inputs_digest=synced_inputs_digest,
    )
    h.update(json.dumps(meta, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    for arr in (keypoints, init_wrists, init_q, hand_valid, obj_poses, obj_valid, timestamps, source_frames):
        c = np.ascontiguousarray(arr)
        h.update(str(c.shape).encode('utf-8'))
        h.update(c.dtype.str.encode('utf-8'))
        h.update(c.tobytes())
    return h.hexdigest()


def seed_retarget_cache(cache_dir, metadata_path, metadata_sha256, arrays_sha256):
    """Import one explicit, complete solve. The regular solver still derives its key from live inputs."""
    source = Path(metadata_path)
    key = source.stem
    if (not source.is_absolute() or source.suffix != '.json' or len(key) != 64
            or any(c not in '0123456789abcdef' for c in key)):
        raise ValueError('Expected an absolute retarget cache metadata path with its key')
    raw, arrays = source.read_bytes(), source.with_suffix('.npz').read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata_sha256 or hashlib.sha256(arrays).hexdigest() != arrays_sha256:
        raise ValueError('Retarget seed SHA-256 mismatch')
    meta = json.loads(raw)
    summary = meta['summary']
    counts = summary.get('completed_frames_by_hand')
    if (meta.get('schema') != RETARGET_PASS1_SCHEMA or meta.get('version') != _CACHE_FORMAT_VERSION
            or meta.get('cache_key') != key or summary.get('timed_out') is not False
            or not counts or any(n != summary.get('n_frames') or n <= 0 for n in counts.values())):
        raise ValueError('Invalid or incomplete retarget seed')
    dest = Path(cache_dir) / 'retarget_28dof'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / f'{key}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for suffix, data in [('.npz', arrays), ('.json', raw)]:
            target = dest / (key + suffix)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError('Existing cache differs from pinned retarget seed')
            else:
                with target.open('xb') as out:
                    out.write(data)
    return dict(key=key, source=str(source), metadata_sha256=metadata_sha256, arrays_sha256=arrays_sha256)


def _load_cached_retarget(
    cache_dir: Path | None,
    key: str,
    *,
    expected_synced_meta: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]] | None:
    expected_digest = (
        expected_synced_meta.get('synced_inputs_digest')
        if isinstance(expected_synced_meta, Mapping)
        else None
    )
    if key in _MEM_CACHE:
        wrists, q, summary, synced_meta = _MEM_CACHE[key]
        if expected_digest is not None and synced_meta.get('synced_inputs_digest') != expected_digest:
            return None
        _MEM_CACHE.move_to_end(key)
        return wrists.copy(), q.copy(), copy.deepcopy(summary), copy.deepcopy(synced_meta)
    if cache_dir is None:
        return None
    entry_dir = Path(cache_dir) / 'retarget_28dof'
    npz_path = entry_dir / f'{key}.npz'
    json_path = entry_dir / f'{key}.json'
    if not (npz_path.is_file() and json_path.is_file()):
        return None
    try:
        meta = json.loads(json_path.read_text(encoding='utf-8'))
        if meta.get('cache_key') != key or meta.get('version') != _CACHE_FORMAT_VERSION:
            return None
        synced_meta = dict(meta.get('synced_human_inputs_metadata') or {})
        if expected_digest is not None and synced_meta.get('synced_inputs_digest') != expected_digest:
            return None
        with np.load(npz_path, allow_pickle=False) as z:
            wrists = np.asarray(z['wrists'], dtype=np.float64).copy()
            q = np.asarray(z['q'], dtype=np.float64).copy()
            if 'keypoints_synced' in z and isinstance(synced_meta.get('array_sha256'), Mapping):
                for arr_key in ('keypoints_synced', 'wrist_synced', 'hand_valid', 'source_frames', 'timestamps'):
                    if arr_key in z and arr_key in synced_meta['array_sha256']:
                        if _canonical_array_sha256(z[arr_key]) != synced_meta['array_sha256'][arr_key]:
                            return None
        summary = dict(meta.get('summary') or {})
        _store_mem_cache(key, wrists, q, summary, synced_meta)
        return wrists.copy(), q.copy(), copy.deepcopy(summary), copy.deepcopy(synced_meta)
    except Exception:
        return None


def _store_mem_cache(
    key: str,
    wrists: np.ndarray,
    q: np.ndarray,
    summary: Mapping[str, Any],
    synced_meta: Mapping[str, Any] | None = None,
) -> None:
    _MEM_CACHE[key] = (
        wrists.copy(),
        q.copy(),
        copy.deepcopy(dict(summary)),
        copy.deepcopy(dict(synced_meta or {})),
    )
    _MEM_CACHE.move_to_end(key)
    while len(_MEM_CACHE) > _MEM_CACHE_MAX_ENTRIES:
        _MEM_CACHE.popitem(last=False)


def _save_cached_retarget(
    cache_dir: Path | None,
    key: str,
    wrists: np.ndarray,
    q: np.ndarray,
    summary: Mapping[str, Any],
    *,
    synced_res: Mapping[str, Any] | None = None,
) -> None:
    synced_meta = dict((synced_res or {}).get('metadata') or {})
    _store_mem_cache(key, wrists, q, summary, synced_meta)
    if cache_dir is None:
        return
    entry_dir = Path(cache_dir) / 'retarget_28dof'
    entry_dir.mkdir(parents=True, exist_ok=True)
    lock_path = entry_dir / f'{key}.lock'
    with lock_path.open('a') as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        npz_path = entry_dir / f'{key}.npz'
        json_path = entry_dir / f'{key}.json'
        if npz_path.is_file() and json_path.is_file():
            return
        with tempfile.TemporaryDirectory(prefix='.rt28-', dir=entry_dir) as tmp_dir:
            tmp_npz = Path(tmp_dir) / 'data.npz'
            tmp_json = Path(tmp_dir) / 'meta.json'
            npz_payload: dict[str, Any] = dict(wrists=wrists, q=q)
            if isinstance(synced_res, Mapping):
                for k in ('keypoints_synced', 'wrist_synced', 'hand_valid', 'source_frames', 'timestamps'):
                    if synced_res.get(k) is not None:
                        npz_payload[k] = synced_res[k]
            np.savez_compressed(tmp_npz, **npz_payload)
            payload = dict(
                schema=RETARGET_PASS1_SCHEMA,
                version=_CACHE_FORMAT_VERSION,
                cache_key=key,
                summary=dict(summary),
                synced_human_inputs_metadata=synced_meta,
            )
            tmp_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            os.replace(tmp_npz, npz_path)
            os.replace(tmp_json, json_path)


def apply_contact_retarget_28dof_to_products(
    inputs: Any,
    products: dict[str, Any],
    model: Any,
    records: Mapping[str, Mapping[str, Any]],
    mapping: Mapping[str, Mapping[str, Any]],
    *,
    spec: Mapping[str, Any] | None = None,
    originals: Mapping[str, np.ndarray] | None = None,
    model_cache: str | Path | None = None,
    native_joint_limits: Mapping[str, np.ndarray] | None = None,
    retarget_mode: Any = None,
    retarget_constraints_profile: Any = None,
    stage3_mode: str = 'privileged_rehearsal',
    config: Any | None = None,
) -> dict[str, Any]:
    """Run native 28-DoF contact-aware retargeting in-place on Pass 1 ``products['hands']``.

    Preserves ``q_video``, ``wrist_video``, ``wrist_raw_video``, and ``keypoints_world``
    strictly untouched while replacing the pre-hand-edit base ``wrist`` and ``q`` tracks
    (and caching ``wrist_base_retarget`` / ``q_base_retarget`` for Stage 3 pre-edit controls
    and windowed merges).
    """
    _ensure_op_lib_on_path()
    from authoring_adapter.trajectory_edits import clamp_hand_joints_to_limits
    from library.contact_retarget_28dof import (
        CONTACT_RETARGET_SOLVER_VERSION,
        ContactRetargetConfig,
        retarget_bimanual_scene_28dof,
    )
    from library.model import hash_compiled_model
    from scene_adapter.embodiment import RobotEmbodimentSpec

    document = inputs.document
    mode = resolve_pass1_retarget_mode(document, explicit_mode=retarget_mode)
    explicit_prof = retarget_constraints_profile
    if explicit_prof is None and isinstance(config, ContactRetargetConfig):
        if getattr(config, 'retarget_constraints_profile', 'baseline_v1') != 'baseline_v1':
            explicit_prof = config.retarget_constraints_profile
    constraints_profile = resolve_pass1_retarget_constraints_profile(
        document,
        explicit_profile=explicit_prof,
        spec=spec,
    )
    # Compute canonical synced human inputs ONCE from immutable raw inputs -> current E*(t),
    # independent of retarget_mode or cache hit/miss so every path records identical synced inputs.
    synced_res = compute_synced_human_inputs(
        spec,
        document,
        products,
        originals,
        mapping=mapping,
        retarget_constraints_profile=constraints_profile,
    )
    products['synced_human_inputs'] = synced_res
    synced_meta = synced_res['metadata']
    sides_all = list(document.get('hands') or ())
    resolved_limits: dict[str, np.ndarray] = {}
    for s in sides_all:
        lim_s = _resolve_side_position_limits(model, s, records, native_joint_limits)
        if lim_s is not None:
            resolved_limits[s] = lim_s

    def _clamp_products_hands_q() -> None:
        hands_map = products.get('hands')
        if not isinstance(hands_map, Mapping):
            return
        for s in sides_all:
            lim_s = resolved_limits.get(s)
            hand_row = hands_map.get(s)
            if lim_s is None or not isinstance(hand_row, Mapping):
                continue
            q_arr = hand_row.get('q')
            if isinstance(q_arr, np.ndarray) and q_arr.ndim == 2 and q_arr.shape[1] == lim_s.shape[0]:
                clamp_hand_joints_to_limits(q_arr, lim_s)

    if mode == 'legacy_video':
        _clamp_products_hands_q()
        report = dict(
            schema=RETARGET_PASS1_SCHEMA,
            mode=mode,
            applied=False,
            reason='disabled_legacy_mode',
            sync_status=synced_res['sync_status'],
            keypoints_synced_verified=synced_res['keypoints_synced_verified'],
            synced_human_inputs_metadata=copy.deepcopy(synced_meta),
        )
        products['contact_retarget_28dof'] = report
        return report

    embodiment = None
    if isinstance(document.get('robot_embodiment'), Mapping):
        try:
            embodiment = RobotEmbodimentSpec.from_dict(document['robot_embodiment'])
        except Exception:
            embodiment = None

    eligible, reason = is_scene_eligible_for_28dof(
        model, document, products, records, embodiment=embodiment,
    )
    if not eligible:
        if mode == 'contact_28dof':
            raise ValueError(f'Explicit contact_28dof retargeting requested but scene is ineligible: {reason}')
        _clamp_products_hands_q()
        report = dict(
            schema=RETARGET_PASS1_SCHEMA,
            mode=mode,
            applied=False,
            reason=f'auto_skipped:{reason}',
            sync_status=synced_res['sync_status'],
            keypoints_synced_verified=synced_res['keypoints_synced_verified'],
            synced_human_inputs_metadata=copy.deepcopy(synced_meta),
        )
        products['contact_retarget_28dof'] = report
        return report

    cfg = config if isinstance(config, ContactRetargetConfig) else ContactRetargetConfig()
    if getattr(cfg, 'retarget_constraints_profile', None) != constraints_profile:
        cfg = replace(cfg, retarget_constraints_profile=constraints_profile)
    if str(stage3_mode) == 'geometric_init_v1' and not bool(getattr(cfg, 't0_zero_penetration', False)):
        cfg = replace(cfg, t0_zero_penetration=True)
    sides = list(document['hands'])
    hand_bindings = _build_hand_bindings(model, sides, records)

    # Use the exact canonical synced human keypoints & initial wrists computed above.
    keypoints = synced_res['keypoints_synced'].copy()
    init_wrists = synced_res['wrist_synced'].copy()
    init_q_parts: list[np.ndarray] = []
    for s in sides:
        q_seed = np.asarray(products['hands'][s].get('q_raw_retarget', products['hands'][s]['q']), dtype=np.float64).copy()
        lim_s = resolved_limits.get(s)
        if lim_s is not None and q_seed.ndim == 2 and q_seed.shape[1] == lim_s.shape[0]:
            clamp_hand_joints_to_limits(q_seed, lim_s, margin_rad=0.0)
        init_q_parts.append(q_seed)
    init_q = np.concatenate(init_q_parts, axis=1)
    hand_valid = synced_res['hand_valid'].copy()
    timestamps = synced_res['timestamps'].copy()
    source_frames = synced_res['source_frames'].copy()

    obj_ids, obj_body_ids, obj_poses, obj_valid, obj_surfaces, surface_digests, static_geom_ids = (
        _extract_scene_object_and_static_inputs(
            model, inputs, document, products, mapping, k_neighbors=cfg.surface_k_neighbors,
        )
    )
    static_specs = _static_geom_specs(model, static_geom_ids)

    declared = spec.get('semantic_spec') if isinstance(spec, Mapping) else None
    contract = products.get('phase_interaction_contract')
    semantic_phases = declared if contract is None else contract
    cache_phases, phase_binding = _retarget_cache_phases(
        declared, contract, sides, obj_ids, source_frames, timestamps)

    joint_names_all = [jn for s in sides for jn in records[s]['joint_names']]
    model_sha = (
        products['cached_native_model']['sha256']
        if isinstance(products.get('cached_native_model'), Mapping) and products['cached_native_model'].get('sha256')
        else hash_compiled_model(model)
    )
    eff_solver_version = (
        'demo2skill_finger_first_v1'
        if constraints_profile == 'demo2skill_finger_first_v1'
        else str(CONTACT_RETARGET_SOLVER_VERSION)
    )
    pj_names = list(products.get('passive_joint_names') or ())
    pj_positions = products.get('passive_joint_positions')
    pj_qadrs: list[int] = []
    pj_pos_arr: np.ndarray | None = None
    if pj_names and pj_positions is not None:
        pj_pos_arr = np.asarray(pj_positions, dtype=np.float64)
        if pj_pos_arr.shape != (len(timestamps), len(pj_names)) or not np.isfinite(pj_pos_arr).all():
            raise ValueError(
                f'passive_joint_positions shape/finiteness invalid: expected {(len(timestamps), len(pj_names))}, got {pj_pos_arr.shape}'
            )
        pj_qadrs = [int(model.jnt_qposadr[model.joint(jn).id]) for jn in pj_names]

    eff_config_dict = asdict(cfg)
    if not eff_config_dict.get('t0_zero_penetration'):
        # Keep Track-1 Mocap / default cache key bit-identical with legacy configs!
        eff_config_dict.pop('t0_zero_penetration', None)
    if pj_names and pj_pos_arr is not None:
        eff_config_dict = dict(
            eff_config_dict,
            passive_joint_names=list(pj_names),
            passive_joint_positions_sha256=hashlib.sha256(np.ascontiguousarray(pj_pos_arr, dtype=np.float64).tobytes()).hexdigest(),
        )
    if constraints_profile == 'demo2skill_finger_first_v1':
        try:
            from pass1._internal.demo2skill_finger_first import Demo2SkillFingerFirstConfig
        except ImportError:
            from _internal.demo2skill_finger_first import Demo2SkillFingerFirstConfig
        eff_config_dict = dict(eff_config_dict, demo2skill_config=asdict(Demo2SkillFingerFirstConfig()))
    solver_sha = _solver_implementation_digest()
    cache_key = _compute_retarget_cache_key(
        model_sha=str(model_sha),
        solver_version=eff_solver_version,
        solver_sha256=solver_sha,
        sides=sides,
        joint_names=joint_names_all,
        keypoints=keypoints,
        init_wrists=init_wrists,
        init_q=init_q,
        hand_valid=hand_valid,
        obj_ids=obj_ids,
        obj_poses=obj_poses,
        obj_valid=obj_valid,
        surface_digests=surface_digests,
        static_geom_specs=static_specs,
        timestamps=timestamps,
        source_frames=source_frames,
        semantic_phases=cache_phases,
        config_dict=eff_config_dict,
        sync_status=synced_res['sync_status'],
        synced_inputs_digest=synced_meta['synced_inputs_digest'],
    )

    cache_root = Path(model_cache).resolve() if model_cache is not None else None
    cached = _load_cached_retarget(cache_root, cache_key, expected_synced_meta=synced_meta)
    if cached is not None:
        solved_wrists, solved_q_concat, summary, _cached_synced_meta = cached
        cache_hit = True
    else:
        if constraints_profile == 'demo2skill_finger_first_v1':
            try:
                from pass1._internal.demo2skill_finger_first import retarget_bimanual_demo2skill_finger_first
            except ImportError:
                from _internal.demo2skill_finger_first import retarget_bimanual_demo2skill_finger_first
            res = retarget_bimanual_demo2skill_finger_first(
                model=model,
                hand_sides=sides,
                init_wrists=init_wrists,
                init_q=init_q,
                hand_bindings=hand_bindings,
                object_poses=obj_poses,
                object_body_ids=obj_body_ids,
                object_valid=obj_valid,
                hand_valid=hand_valid,
                static_geom_ids=static_geom_ids,
                embodiment=embodiment,
                passive_joint_qadrs=pj_qadrs or None,
                passive_joint_positions=pj_pos_arr,
            )
        else:
            res = retarget_bimanual_scene_28dof(
                model=model,
                hand_sides=sides,
                keypoints=keypoints,
                object_poses=obj_poses,
                object_body_ids=obj_body_ids,
                object_surfaces=obj_surfaces,
                object_valid=obj_valid,
                init_wrists=init_wrists,
                init_q=init_q,
                timestamps=timestamps,
                hand_valid=hand_valid,
                hand_bindings=hand_bindings,
                static_geom_ids=static_geom_ids,
                embodiment=embodiment,
                semantic_phases=semantic_phases,
                object_ids=obj_ids,
                source_frames=source_frames,
                passive_joint_qadrs=pj_qadrs or None,
                passive_joint_positions=pj_pos_arr,
                config=cfg,
            )
        solved_wrists = np.asarray(res.wrists, dtype=np.float64)
        solved_q_concat = np.asarray(res.q, dtype=np.float64)
        summary = dict(res.summary)
        _save_cached_retarget(
            cache_root, cache_key, solved_wrists, solved_q_concat, summary,
            synced_res=synced_res,
        )
        cache_hit = False

    # Write 28-DoF base tracks into products['hands'] without ever mutating q_video / wrist_video.
    cursor = 0
    clamped_wrists: list[np.ndarray] = []
    clamped_qs: list[np.ndarray] = []
    for hi, side in enumerate(sides):
        hand = products['hands'][side]
        nj = len(records[side]['joint_names'])
        w_h = solved_wrists[:, hi].copy()
        q_h = solved_q_concat[:, cursor:cursor + nj].copy()
        cursor += nj
        lim_s = resolved_limits.get(side)
        if lim_s is not None and q_h.ndim == 2 and q_h.shape[1] == lim_s.shape[0]:
            clamp_hand_joints_to_limits(q_h, lim_s)
        hand['wrist'] = w_h
        hand['q'] = q_h
        hand['wrist_base_retarget'] = w_h.copy()
        hand['q_base_retarget'] = q_h.copy()
        clamped_wrists.append(w_h)
        clamped_qs.append(q_h)

    result_digest = _compute_result_digest(
        np.stack(clamped_wrists, axis=1),
        np.concatenate(clamped_qs, axis=1) if clamped_qs else np.zeros((len(products['frames']), 0), dtype=np.float64),
    )
    products['hands_retargeted_to_settled_objects'] = True
    report = dict(
        schema=RETARGET_PASS1_SCHEMA,
        mode=mode,
        applied=True,
        cache_hit=cache_hit,
        cache_key=cache_key,
        semantic_cache_binding=phase_binding,
        solver_version=eff_solver_version,
        solver_sha256=solver_sha,
        result_digest=result_digest,
        surface_sources=[dict(entity=d['entity'], source=d['source'], sha256=d['sha256']) for d in surface_digests],
        static_geom_count=len(static_specs),
        hand_sides=sides,
        object_ids=obj_ids,
        sync_status=synced_res['sync_status'],
        keypoints_synced_verified=synced_res['keypoints_synced_verified'],
        synced_human_inputs_metadata=copy.deepcopy(synced_meta),
        summary=summary,
    )
    products['contact_retarget_28dof'] = report
    return report
