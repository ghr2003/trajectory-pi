"""Pass 1 Stage-3 windowed hand planning, seam auditing, and contact-preserving merge.

Core invariants:
- Same global reference, windowed editing ("同一份全局参考，分窗编辑"):
  Every window draft MUST share the exact same frozen Stage-1/Stage-2
  ``mesh_edits``, ``object_edits``, ``semantic_spec``, global ``source_frames`` /
  ``source_clock_s``, and compiled MuJoCo model. Any mutation fails closed with
  ``ValueError``.
- Per-hand independence:
  Left and right hands are audited and stitched independently.
- Contact-preserving stitching (never naive world-space SLERP across active grasps):
  Priority 1 (``keep_intact_switch``): choose a clean zero-blend switch frame inside
  the overlap where pose, object-local grasp pose, joint deltas, and hard-switch
  boundary kinematics all pass.
  Priority 2 (``object_local_c2_blend`` / ``world_c2_blend``): when blending is
  genuinely needed across an in-grasp cutpoint, blend in the grasped object's local
  frame (``T_obj^-1 @ T_wrist``) using a C^2-continuous quintic smoothstep
  ``w(u) = 6u^5 - 15u^4 + 10u^3`` (zero 1st and 2nd derivatives at both endpoints)
  and reconstruct world poses via ``T_obj @ T_rel_blended``. Fall back to
  world-frame C^2 quintic blend only when the hand is free/unloaded.
- Mandatory post-merge verification:
  Re-encode merged trajectories into standard ``hand_edits`` (``wrist_offsets`` +
  ``finger_offsets``), verify ``validate_spec`` and exact ``apply_edits`` round-trip,
  then verify (1) ``authored_kinematics``, (2) scoped MuJoCo penetration across
  every seam overlap +/- 5 frames, (3) hand-object grasp continuity & surface gap
  against parent drafts, and (4) ``measure_near_field_interactions``.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .inspection import measure_near_field_interactions
from .native_scene import NativeScene, authored_kinematics, native_clock
from .proposals import _sparse_indices
from .state import canonical, validate_spec
from .trajectory_edits import (
    apply_hand_edits,
    clamp_hand_joints_to_limits,
    clone_pre_edit_hand_row,
    frame_index,
    get_pre_edit_hand_baseline,
    resolve_hand_edit_list,
)


WINDOWED_SEAM_AUDIT_SCHEMA = 'windowed_pass1_seam_audit.v1'
WINDOWED_MERGE_SCHEMA = 'windowed_pass1_merge.v1'

# Interaction role priority: grasp / bimanual_grasp > regrasp > support > contact.
_INTERACTION_ROLE_PRIORITY = {
    'grasp': 4,
    'bimanual_grasp': 4,
    'regrasp': 3,
    'support': 2,
    'contact': 1,
}

DEFAULT_SEAM_THRESHOLDS = {
    # Priority 1 (keep_intact_switch) pose & joint tolerances
    'max_switch_world_pos_delta_mm': 2.5,
    'max_switch_grasp_rel_pos_delta_mm': 2.0,
    'max_switch_world_rot_delta_rad': 0.04,
    'max_switch_grasp_rel_rot_delta_rad': 0.04,
    'max_switch_joint_delta_rad': 0.04,
    # Thin-wall drift warning threshold on grasped hands
    'thin_wall_drift_warn_mm': 3.0,
    # Post-merge grasp continuity limits
    'max_grasp_gap_worsen_mm': 3.0,
    'max_grasp_off_geodesic_pos_mm': 2.0,
    'max_grasp_off_geodesic_rot_rad': 0.05,
    # Scoped MuJoCo seam penetration margin around each overlap
    'seam_margin_frames': 5,
    # Minimum frames to prefer an unloaded sub-interval for blending
    'min_free_blend_frames': 6,
    # Encoding round-trip tolerances
    'encode_pos_tol_m': 1e-4,
    'encode_rot_tol_rad': 1e-3,
    'encode_q_tol_rad': 1e-3,
}


# =============================================================================
# SE(3) & C^2 Quintic Smoothstep Math
# =============================================================================


def _se3_inv(transforms: np.ndarray) -> np.ndarray:
    """Exact rigid SE(3) inverse for shape (..., 4, 4)."""
    arr = np.asarray(transforms, dtype=np.float64)
    rot = arr[..., :3, :3]
    trans = arr[..., :3, 3]
    rot_t = np.swapaxes(rot, -1, -2)
    out = np.zeros_like(arr, dtype=np.float64)
    out[..., :3, :3] = rot_t
    out[..., :3, 3] = -np.einsum('...ij,...j->...i', rot_t, trans)
    out[..., 3, 3] = 1.0
    return out


def _quintic_smoothstep(u: np.ndarray) -> np.ndarray:
    """C^2-continuous quintic smoothstep w(u) = 6u^5 - 15u^4 + 10u^3."""
    x = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def _blend_se3_with_weights(T_left: np.ndarray, T_right: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Intrinsic SE(3) blend: t = (1-w) t_L + w t_R, R = R_L @ exp(w * log(R_L^T R_R))."""
    tl = np.asarray(T_left, dtype=np.float64)
    tr = np.asarray(T_right, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    out = np.zeros_like(tl, dtype=np.float64)
    out[:, 3, 3] = 1.0
    out[:, :3, 3] = (1.0 - w[:, None]) * tl[:, :3, 3] + w[:, None] * tr[:, :3, 3]
    r_l = tl[:, :3, :3]
    r_r = tr[:, :3, :3]
    rel = np.swapaxes(r_l, -1, -2) @ r_r
    rotvec = Rotation.from_matrix(rel).as_rotvec()
    out[:, :3, :3] = r_l @ Rotation.from_rotvec(rotvec * w[:, None]).as_matrix()
    return out


def _rotation_distance_rad(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Geodesic angle ||log(R_a^T R_b)|| in radians."""
    return float(Rotation.from_matrix(np.asarray(r_a, dtype=np.float64).T @ np.asarray(r_b, dtype=np.float64)).magnitude())


def _unwrap_rotvecs(rotvecs: np.ndarray) -> np.ndarray:
    """Prevent discontinuous pi-antipodal sign flips in a rotation-vector sequence."""
    arr = np.asarray(rotvecs, dtype=np.float64).copy()
    if len(arr) < 2:
        return arr
    for k in range(1, len(arr)):
        norm = float(np.linalg.norm(arr[k]))
        if norm > 2.5 and float(np.dot(arr[k], arr[k - 1])) < 0.0:
            axis = arr[k] / norm
            alt = axis * (norm - 2.0 * math.pi)
            if float(np.linalg.norm(alt - arr[k - 1])) < float(np.linalg.norm(arr[k] - arr[k - 1])):
                arr[k] = alt
    return arr


# =============================================================================
# Timeline & Document Extraction Helpers
# =============================================================================


def _resolve_thresholds(overrides: dict | None) -> dict:
    cfg = dict(DEFAULT_SEAM_THRESHOLDS)
    if overrides:
        if not isinstance(overrides, dict):
            raise ValueError('thresholds must be a dict when provided')
        cfg.update(overrides)
    return cfg


def _extract_clock_and_semantics(document: dict) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Extract (source_frames, source_clock_s, hands, semantic_spec) from a full manifest or lightweight dict."""
    if not isinstance(document, dict):
        raise ValueError('document must be a dict')

    frames = document.get('source_frames')
    if frames is None:
        frames = document.get('frames')
    clock = document.get('source_clock_s')
    if clock is None:
        clock = document.get('time_s')
    hands = document.get('hands')

    # Full manifest fallback: read source_frame_id & pts_s from bound joint_result / frontend_manifest.
    if frames is None or clock is None or hands is None:
        npz_path = None
        if isinstance(document.get('joint_result'), dict) and document['joint_result'].get('path'):
            jr_path = Path(document['joint_result']['path'])
            if jr_path.is_file():
                cand = jr_path.parent / 'JOINT_SCENE.npz'
                if cand.is_file():
                    npz_path = cand
        if npz_path is None and isinstance(document.get('frontend_manifest'), dict) and document['frontend_manifest'].get('path'):
            fm_path = Path(document['frontend_manifest']['path'])
            if fm_path.is_file():
                front = json.loads(fm_path.read_text())
                js_ref = (front.get('artifacts') or {}).get('joint_scene') or {}
                if js_ref.get('path') and Path(js_ref['path']).is_file():
                    npz_path = Path(js_ref['path'])
        if npz_path is not None:
            with np.load(npz_path, allow_pickle=False) as fit:
                if frames is None and 'source_frame_id' in fit.files:
                    frames = fit['source_frame_id']
                if clock is None and 'pts_s' in fit.files:
                    pts = np.asarray(fit['pts_s'], dtype=np.float64)
                    clock = pts - pts[0]
                if hands is None and 'hand_sides' in fit.files:
                    hands = [str(s) for s in fit['hand_sides'].tolist()]

    if frames is None or clock is None:
        raise ValueError(
            'document must supply source_frames/frames and source_clock_s/time_s '
            '(or bind a readable joint_result/frontend_manifest)'
        )

    frames_arr = np.asarray(frames, dtype=int)
    clock_arr = np.asarray(clock, dtype=np.float64)
    if (frames_arr.ndim != 1 or clock_arr.ndim != 1 or len(frames_arr) != len(clock_arr)
            or len(frames_arr) < 2 or not np.all(np.isfinite(clock_arr))
            or np.any(np.diff(frames_arr) <= 0) or np.any(np.diff(clock_arr) <= 0.0)):
        raise ValueError('source_frames and source_clock_s must be strictly increasing 1D arrays of equal length >= 2')

    semantic_spec = document.get('semantic_spec')
    if not isinstance(semantic_spec, dict) or 'entities' not in semantic_spec:
        semantic_spec = (
            document.get('authoring_state', {})
            .get('spec', {})
            .get('semantic_spec', {'entities': {}})
        )
    if not isinstance(semantic_spec, dict):
        semantic_spec = {'entities': {}}

    if hands is None:
        if isinstance(document.get('robots_by_hand'), dict) and document['robots_by_hand']:
            hands = sorted(str(k) for k in document['robots_by_hand'].keys())
        else:
            inferred = set()
            for body in (semantic_spec.get('entities') or {}).values():
                if not isinstance(body, dict):
                    continue
                for phase in body.get('phases') or ():
                    if not isinstance(phase, dict):
                        continue
                    for inter in phase.get('hand_interactions') or ():
                        if isinstance(inter, dict) and inter.get('hand'):
                            inferred.add(str(inter['hand']))
            hands = sorted(inferred)
    else:
        hands = [str(h) for h in hands]

    return frames_arr, clock_arr, hands, semantic_spec


def _active_hand_grasp_timeline(semantic_spec: dict, hands, source_frames) -> dict[str, list[dict | None]]:
    """Build per-hand, per-frame active interaction timeline from ``semantic_spec``.

    Role precedence: ``grasp`` / ``bimanual_grasp`` > ``regrasp`` > ``support`` > ``contact``.
    Returns ``{side: [{'entity': str, 'role': str} | None, ...]}`` of length ``len(source_frames)``.
    """
    frames = np.asarray(source_frames, dtype=int)
    n = len(frames)
    hand_list = [str(h) for h in hands]
    timeline: dict[str, list[dict | None]] = {side: [None] * n for side in hand_list}
    priorities: dict[str, list[int]] = {side: [0] * n for side in hand_list}

    if n == 0 or not isinstance(semantic_spec, dict):
        return timeline
    entities = semantic_spec.get('entities')
    if not isinstance(entities, dict):
        return timeline

    for entity in sorted(entities):
        body = entities[entity]
        if not isinstance(body, dict):
            continue
        for phase in body.get('phases') or ():
            if not isinstance(phase, dict):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            f_lo, f_hi = int(bounds[0]), int(bounds[1])
            if f_lo > f_hi:
                continue
            s_idx = int(np.searchsorted(frames, f_lo, side='left'))
            e_idx = int(np.searchsorted(frames, f_hi, side='right')) - 1
            s_idx = max(0, s_idx)
            e_idx = min(n - 1, e_idx)
            if s_idx > e_idx:
                continue
            for inter in phase.get('hand_interactions') or ():
                if not isinstance(inter, dict):
                    continue
                side = inter.get('hand')
                role = inter.get('role')
                if side not in timeline or role not in _INTERACTION_ROLE_PRIORITY:
                    continue
                prio = _INTERACTION_ROLE_PRIORITY[role]
                side_tl = timeline[side]
                side_pr = priorities[side]
                for k in range(s_idx, e_idx + 1):
                    if prio > side_pr[k]:
                        side_pr[k] = prio
                        side_tl[k] = {'entity': str(entity), 'role': str(role)}
    return timeline


def _phase_boundary_indices(semantic_spec: dict, frames: np.ndarray) -> set[int]:
    """Return all interior source-frame indices corresponding to declared phase start/end boundaries."""
    n = len(frames)
    boundaries: set[int] = set()
    entities = (semantic_spec or {}).get('entities') if isinstance(semantic_spec, dict) else None
    if not isinstance(entities, dict) or n < 2:
        return boundaries
    for body in entities.values():
        if not isinstance(body, dict):
            continue
        for phase in body.get('phases') or ():
            if not isinstance(phase, dict):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            for fid in (int(bounds[0]), int(bounds[1])):
                slot = int(np.searchsorted(frames, fid))
                if 0 < slot < n - 1 and int(frames[slot]) == fid:
                    boundaries.add(slot)
    return boundaries


# =============================================================================
# 1. Stage-3 Window Planner
# =============================================================================


def plan_stage3_windows(
    document: dict,
    *,
    window_s: float = 15.0,
    overlap_s: float = 1.0,
    min_window_s: float = 6.0,
    cut_search_s: float = 2.0,
) -> list[dict]:
    """Partition a clip into overlapping Stage-3 hand-authoring windows on the global clock.

    Prefers cutpoints where both hands are free (score 0), else 1 hand free (score 1),
    else a semantic phase boundary (score 2), else the nominal target cutpoint (score 3),
    while strictly respecting ``min_window_s`` and non-empty overlaps.
    """
    if not (math.isfinite(window_s) and window_s > 0.0):
        raise ValueError('window_s must be positive and finite')
    if not (math.isfinite(min_window_s) and min_window_s > 0.0):
        raise ValueError('min_window_s must be positive and finite')
    if not (math.isfinite(overlap_s) and overlap_s >= 0.0):
        raise ValueError('overlap_s must be nonnegative and finite')
    if not (math.isfinite(cut_search_s) and cut_search_s >= 0.0):
        raise ValueError('cut_search_s must be nonnegative and finite')

    frames, clock_s, hands, semantic_spec = _extract_clock_and_semantics(document)
    n = len(frames)
    duration = float(clock_s[-1] - clock_s[0])
    grasp_tl = _active_hand_grasp_timeline(semantic_spec, hands, frames)

    def _hand_load_at(idx: int) -> dict[str, dict]:
        load = {}
        for side in hands:
            entry = grasp_tl[side][idx]
            if entry is None:
                load[side] = {'in_grasp': False, 'entity': None, 'role': None}
            else:
                load[side] = {'in_grasp': True, 'entity': entry['entity'], 'role': entry['role']}
        return load

    # Short clip -> single full-clip window.
    if duration <= float(window_s) + 0.5 * float(min_window_s) or duration < 2.0 * float(min_window_s) or n < 6:
        return [{
            'window_index': 0,
            'start_frame': int(frames[0]),
            'end_frame': int(frames[-1]),
            'core_start_frame': int(frames[0]),
            'core_end_frame': int(frames[-1]),
            'start_time_s': float(clock_s[0]),
            'end_time_s': float(clock_s[-1]),
            'overlap_with_prev_frames': None,
            'overlap_with_next_frames': None,
            'entry_hand_load': _hand_load_at(0),
            'exit_hand_load': _hand_load_at(n - 1),
            'in_grasp_cutpoint_entry': False,
            'in_grasp_cutpoint_exit': False,
        }]

    dt_med = float(np.median(np.diff(clock_s)))
    overlap_frames = max(2, int(round(float(overlap_s) / dt_med))) if overlap_s > 0.0 else 2
    half_ov = max(1, overlap_frames // 2)

    num_windows = max(2, int(math.ceil(duration / float(window_s))))
    max_feasible_windows = max(2, int(math.floor(duration / float(min_window_s))))
    num_windows = min(num_windows, max_feasible_windows)

    # Ensure consecutive overlaps stay disjoint even on short/coarse clips.
    min_core_frames = max(4, int(math.floor(float(min_window_s) / dt_med)))
    half_ov = max(1, min(half_ov, max(1, (min_core_frames - 2) // 2)))

    phase_bounds = _phase_boundary_indices(semantic_spec, frames)
    loaded_per_frame = np.zeros(n, dtype=int)
    for side in hands:
        for k in range(n):
            if grasp_tl[side][k] is not None:
                loaded_per_frame[k] += 1
    n_hands = len(hands)

    # Prefix sum for O(1) overlap load queries.
    loaded_prefix = np.concatenate(([0], np.cumsum(loaded_per_frame)))

    cut_indices: list[int] = []
    prev_cut = 0
    t0 = float(clock_s[0])
    t_end = float(clock_s[-1])

    for i in range(1, num_windows):
        t_target = t0 + duration * (float(i) / float(num_windows))
        rem_windows = num_windows - i
        lo_t_hard = float(clock_s[prev_cut]) + float(min_window_s)
        hi_t_hard = t_end - float(rem_windows) * float(min_window_s)
        lo_t = max(t_target - float(cut_search_s), lo_t_hard)
        hi_t = min(t_target + float(cut_search_s), hi_t_hard)
        if lo_t > hi_t:
            mid_t = 0.5 * (lo_t_hard + hi_t_hard)
            lo_t = hi_t = mid_t

        lo_idx = int(np.searchsorted(clock_s, lo_t, side='left'))
        hi_idx = int(np.searchsorted(clock_s, hi_t, side='right')) - 1

        min_idx_hard = prev_cut + max(2, 2 * half_ov + 1)
        max_idx_hard = (n - 1) - rem_windows * max(2, 2 * half_ov + 1)
        lo_idx = max(lo_idx, min_idx_hard)
        hi_idx = min(hi_idx, max_idx_hard)
        if lo_idx > hi_idx:
            fallback = int(np.clip(int(np.searchsorted(clock_s, t_target)), min_idx_hard, max(min_idx_hard, max_idx_hard)))
            lo_idx = hi_idx = fallback

        best_idx = lo_idx
        best_key = None
        for idx in range(lo_idx, hi_idx + 1):
            n_loaded = int(loaded_per_frame[idx])
            if n_loaded == 0:
                score = 0
            elif n_hands >= 2 and n_loaded < n_hands:
                score = 1
            elif idx in phase_bounds:
                score = 2
            else:
                score = 3
            ov_lo = max(0, idx - half_ov)
            ov_hi = min(n - 1, idx + half_ov)
            ov_loaded = int(loaded_prefix[ov_hi + 1] - loaded_prefix[ov_lo]) if score in (0, 1) else 0
            key = (score, ov_loaded, abs(float(clock_s[idx]) - t_target), idx)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx

        cut_indices.append(int(best_idx))
        prev_cut = int(best_idx)

    windows: list[dict] = []
    for k in range(num_windows):
        core_s = 0 if k == 0 else cut_indices[k - 1]
        core_e = (n - 1) if k == num_windows - 1 else cut_indices[k]

        if k == 0:
            s_idx = 0
            ov_prev = None
        else:
            prev_c = cut_indices[k - 1]
            ov_s_prev = max(0, prev_c - half_ov)
            ov_e_prev = min(n - 1, prev_c + half_ov)
            s_idx = ov_s_prev
            ov_prev = [int(frames[ov_s_prev]), int(frames[ov_e_prev])]

        if k == num_windows - 1:
            e_idx = n - 1
            ov_next = None
        else:
            next_c = cut_indices[k]
            ov_s_next = max(0, next_c - half_ov)
            ov_e_next = min(n - 1, next_c + half_ov)
            e_idx = ov_e_next
            ov_next = [int(frames[ov_s_next]), int(frames[ov_e_next])]

        entry_load = _hand_load_at(core_s)
        exit_load = _hand_load_at(core_e)
        windows.append({
            'window_index': int(k),
            'start_frame': int(frames[s_idx]),
            'end_frame': int(frames[e_idx]),
            'core_start_frame': int(frames[core_s]),
            'core_end_frame': int(frames[core_e]),
            'start_time_s': float(clock_s[s_idx]),
            'end_time_s': float(clock_s[e_idx]),
            'overlap_with_prev_frames': ov_prev,
            'overlap_with_next_frames': ov_next,
            'entry_hand_load': entry_load,
            'exit_hand_load': exit_load,
            'in_grasp_cutpoint_entry': bool(ov_prev is not None and any(v['in_grasp'] for v in entry_load.values())),
            'in_grasp_cutpoint_exit': bool(ov_next is not None and any(v['in_grasp'] for v in exit_load.values())),
        })
    return windows


# =============================================================================
# Frozen Reference Validation & Shared Global Scene Compilation
# =============================================================================


def _extract_state_spec(state: dict, label: str) -> dict:
    if not isinstance(state, dict) or not isinstance(state.get('spec'), dict):
        raise ValueError(f'{label}: authoring_state must be a dict containing a spec dict')
    return state['spec']


def _json_values_equal(a, b) -> bool:
    """Exact JSON semantic equality treating int/float (e.g. JS `0` vs Python `0.0`) as equal while keeping bool distinct."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _validate_shared_frozen_reference(
    base_document: dict,
    states: list[dict],
    *,
    labels: list[str] | None = None,
) -> tuple[dict, dict]:
    """Fail closed if any draft mutates frozen Stage-1/Stage-2 mesh_edits, object_edits, or semantic_spec."""
    if not states:
        raise ValueError('At least one authoring_state is required')
    if not isinstance(base_document, dict):
        raise ValueError('base_document must be a dict')

    entities = base_document.get('entities')
    hands = base_document.get('hands')
    tag_list = labels if labels is not None else [f'draft[{i}]' for i in range(len(states))]

    specs = []
    for state, tag in zip(states, tag_list, strict=True):
        spec = _extract_state_spec(state, tag)
        validate_spec(spec, entities=entities, hands=hands)
        specs.append(spec)

    frozen_fields = ('mesh_edits', 'object_edits', 'semantic_spec')
    ref_spec = specs[0]

    # Check scope consistency when present on drafts.
    ref_scope = states[0].get('scope')
    for idx in range(1, len(states)):
        s_scope = states[idx].get('scope')
        if ref_scope is not None and s_scope is not None and canonical(ref_scope) != canonical(s_scope):
            raise ValueError(
                f'Frozen scope mismatch between {tag_list[0]} and {tag_list[idx]}: '
                'every window draft must belong to the same authoring session'
            )
        mismatched = [ch for ch in frozen_fields if not _json_values_equal(specs[idx][ch], ref_spec[ch])]
        if mismatched:
            raise ValueError(
                f'Frozen Stage-1/Stage-2 reference mismatch between {tag_list[0]} and {tag_list[idx]} '
                f'on {", ".join(mismatched)}: all window drafts must share the exact same global reference'
            )

    # Also fail closed if base_document itself already carries non-empty frozen Stage-1/Stage-2 fields
    # that were mutated by the drafts.
    base_spec = (base_document.get('authoring_state') or {}).get('spec')
    if isinstance(base_spec, dict) and set(frozen_fields) <= set(base_spec):
        for ch in frozen_fields:
            base_val = base_spec[ch]
            is_non_empty = (
                bool(base_val.get('entities'))
                if ch == 'semantic_spec' and isinstance(base_val, dict)
                else bool(base_val)
            )
            if is_non_empty and not _json_values_equal(base_val, ref_spec[ch]):
                raise ValueError(
                    f'Drafts mutated frozen base_document field {ch!r}: '
                    'Stage-3 window drafts must not alter frozen Stage-1/Stage-2 state'
                )

    scope = deepcopy(ref_scope if ref_scope is not None else (base_document.get('authoring_state') or {}).get('scope', {}))
    frozen_base_spec = {
        'schema': ref_spec['schema'],
        'mesh_edits': deepcopy(ref_spec['mesh_edits']),
        'object_edits': deepcopy(ref_spec['object_edits']),
        'hand_edits': {},
        'semantic_spec': deepcopy(ref_spec['semantic_spec']),
    }
    return scope, frozen_base_spec


def _build_shared_context(
    base_document: dict,
    scope: dict,
    frozen_base_spec: dict,
    tmp_dir: Path,
    *,
    model_cache=None,
    sync_settled_objects: bool = True,
) -> dict:
    """Assemble the shared global MuJoCo model and Stage-2 object tracks exactly ONCE."""
    import mujoco
    import scene_adapter.adapter as _scene_adapter

    base_manifest = deepcopy(base_document)
    base_manifest['authoring_state'] = {
        'scope': deepcopy(scope),
        'spec': deepcopy(frozen_base_spec),
    }
    asm_out = Path(tmp_dir) / 'shared_base'
    inputs, products, model, model_path, records, mapping, dynamics, collisions = _scene_adapter.assemble(
        base_manifest,
        asm_out,
        model_cache=model_cache,
        sync_settled_objects=sync_settled_objects,
    )

    doc = inputs.document
    frames = np.asarray(products['frames'], dtype=int)
    clock = np.asarray(products['time_s'], dtype=np.float64)
    n = len(frames)

    native_joint_limits: dict[str, np.ndarray] = {}
    for side, rec in records.items():
        if side not in products.get('hands', {}):
            continue
        hand_names = list(products['hands'][side]['joint_names'])
        if not hand_names:
            native_joint_limits[side] = np.empty((0, 2), dtype=np.float64)
            continue
        act_names = [rec['actuator_names'][rec['joint_names'].index(jn)] for jn in hand_names]
        native_joint_limits[side] = _scene_adapter.position_control_limits(model, hand_names, act_names)

    # Extract pre-hand-edits hand arrays via the Single Source of Truth helper so every draft
    # compiles identically via apply_hand_edits without ever mutating immutable q_video/wrist_raw_video.
    raw_hands: dict[str, dict] = {}
    for side, hand in products.get('hands', {}).items():
        base_w, base_q = get_pre_edit_hand_baseline(hand)
        raw_w = np.asarray(hand.get('wrist_raw_video', hand.get('wrist_video', base_w)), dtype=np.float64).copy()
        rh_entry: dict = {
            'wrist': base_w,
            'q': base_q,
            'wrist_raw_video': raw_w,
            'joint_names': list(hand['joint_names']),
            'retarget_joint_limits': (
                np.asarray(hand['retarget_joint_limits'], dtype=np.float64).copy()
                if hand.get('retarget_joint_limits') is not None
                else None
            ),
        }
        for imm_key in ('wrist_video', 'q_video', 'q_raw_retarget', 'wrist_base_retarget', 'q_base_retarget'):
            if hand.get(imm_key) is not None:
                rh_entry[imm_key] = np.asarray(hand[imm_key]).copy()
        raw_hands[side] = rh_entry

    # Build complete global object_tracks (free objects from settled fit + static bodies from MuJoCo).
    fit = products['fit']
    fit_ids = list(map(str, fit['object_ids']))
    object_tracks: dict[str, np.ndarray] = {}
    data_tmp = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data_tmp)
    for ent_name, ent_spec in doc.get('entities', {}).items():
        asset_id = str(ent_spec.get('asset_id', ent_name))
        if ent_spec.get('kind') == 'free' and asset_id in fit_ids:
            object_tracks[ent_name] = np.asarray(fit['T_world_object'][fit_ids.index(asset_id)], dtype=np.float64).copy()
        elif ent_name in mapping and mapping[ent_name].get('body_name'):
            bid = int(model.body(mapping[ent_name]['body_name']).id)
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = np.asarray(data_tmp.xmat[bid], dtype=np.float64).reshape(3, 3)
            pose[:3, 3] = np.asarray(data_tmp.xpos[bid], dtype=np.float64)
            object_tracks[ent_name] = np.repeat(pose[None], n, axis=0)
        elif asset_id in fit_ids:
            object_tracks[ent_name] = np.asarray(fit['T_world_object'][fit_ids.index(asset_id)], dtype=np.float64).copy()

    ctx = {
        'inputs': inputs,
        'document': doc,
        'base_products': products,
        'model': model,
        'model_path': model_path,
        'records': records,
        'mapping': mapping,
        'dynamics': dynamics,
        'collisions': collisions,
        'frames': frames,
        'clock': clock,
        'hands': sorted(products.get('hands', {}).keys()),
        'native_joint_limits': native_joint_limits,
        'raw_hands': raw_hands,
        'object_tracks': object_tracks,
        'semantic_spec': deepcopy(frozen_base_spec['semantic_spec']),
        'frozen_base_spec': deepcopy(frozen_base_spec),
        'scope': deepcopy(scope),
    }

    # Compile zero-hand-edits Stage-2 base tracks through the exact same hand_edits pipeline.
    base_compiled = _compile_hand_tracks_from_context(ctx, frozen_base_spec)
    ctx['base_hand_tracks'] = {
        side: {
            'wrist': base_compiled['hands'][side]['wrist'].copy(),
            'q': base_compiled['hands'][side]['q'].copy(),
        }
        for side in ctx['hands']
    }
    return ctx


def _compile_hand_tracks_from_context(ctx: dict, spec: dict) -> dict:
    """Compile exact global hand tracks for ``spec`` on the shared Stage-2 context via ``apply_hand_edits``."""
    base_products = ctx['base_products']
    fit_src = base_products['fit']
    fit_copy = {
        'object_ids': list(fit_src['object_ids']),
        'T_world_camera': fit_src['T_world_camera'],
        'T_world_object': fit_src['T_world_object'].copy(),
    }
    if fit_src.get('T_world_object_raw') is not None:
        fit_copy['T_world_object_raw'] = fit_src['T_world_object_raw'].copy()
    if fit_src.get('object_observed_mask') is not None:
        fit_copy['object_observed_mask'] = fit_src['object_observed_mask']

    hands_copy = {
        side: clone_pre_edit_hand_row(ctx['raw_hands'][side])
        for side in ctx['hands']
    }

    products_copy = {
        'frames': ctx['frames'],
        'time_s': ctx['clock'],
        'fit': fit_copy,
        'hands': hands_copy,
    }
    if base_products.get('hands_retargeted_to_settled_objects'):
        products_copy['hands_retargeted_to_settled_objects'] = True
    if 'semantic_vertices' in base_products:
        products_copy['semantic_vertices'] = base_products['semantic_vertices']

    apply_hand_edits(
        spec,
        ctx['document'],
        products_copy,
        joint_limits=ctx['native_joint_limits'],
    )
    return products_copy


# =============================================================================
# Local Hard-Switch Kinematics Check
# =============================================================================


def _hand_kinematic_limits(ctx: dict, side: str) -> dict:
    policy = ctx['document'].get('reference_refinement', {})
    names = ctx['raw_hands'][side]['joint_names']
    rob_lim = (ctx['document'].get('robots_by_hand', {}).get(side) or {}).get('limits') or {}
    vel_lim = np.array([float(rob_lim.get('velocity_rad_s', {}).get(n, np.inf)) for n in names], dtype=np.float64)
    acc_lim = np.array([float(rob_lim.get('acceleration_rad_s2', {}).get(n, np.inf)) for n in names], dtype=np.float64)
    return {
        'max_wrist_speed_m_s': max(float(policy.get('max_wrist_speed_m_s', 2.0)), 1e-6),
        'max_wrist_acceleration_m_s2': max(float(policy.get('max_wrist_acceleration_m_s2', 35.0)), 1e-6),
        'max_wrist_angular_speed_rad_s': max(float(policy.get('max_wrist_angular_speed_rad_s', 6.0)), 1e-6),
        'max_wrist_angular_acceleration_rad_s2': max(float(policy.get('max_wrist_angular_acceleration_rad_s2', 100.0)), 1e-6),
        'vel_lim': vel_lim,
        'acc_lim': acc_lim,
        'pos_lim': ctx['native_joint_limits'].get(side),
    }


def _evaluate_local_kinematics(
    wrist: np.ndarray,
    q: np.ndarray,
    clock: np.ndarray,
    limits: dict,
) -> dict:
    """Evaluate wrist & joint velocity/accel/position limits on a contiguous local slice."""
    n = len(clock)
    dt = np.diff(clock)
    if n < 2 or np.any(dt <= 0.0):
        return {
            'passed': True,
            'max_ratio': 0.0,
            'max_wrist_speed_m_s': 0.0,
            'max_wrist_acceleration_m_s2': 0.0,
            'max_wrist_angular_speed_rad_s': 0.0,
            'max_wrist_angular_acceleration_rad_s2': 0.0,
            'max_joint_velocity_ratio': 0.0,
            'max_joint_acceleration_ratio': 0.0,
            'joint_position_ok': True,
        }

    wv_vec = np.diff(wrist[:, :3, 3], axis=0) / dt[:, None]
    wv = np.linalg.norm(wv_vec, axis=1)
    ori = Rotation.from_matrix(wrist[:, :3, :3])
    ang_v_vec = (ori[1:] * ori[:-1].inv()).as_rotvec() / dt[:, None]
    ang_v = np.linalg.norm(ang_v_vec, axis=1)

    has_joints = q.ndim == 2 and q.shape[1] > 0
    if has_joints:
        jv = np.diff(q, axis=0) / dt[:, None]
        jv_ratio = np.abs(jv) / limits['vel_lim'][None, :]
        max_jv_ratio = float(np.max(jv_ratio, initial=0.0))
    else:
        jv = np.empty((len(dt), 0), dtype=np.float64)
        max_jv_ratio = 0.0

    max_ws = float(np.max(wv, initial=0.0))
    max_was = float(np.max(ang_v, initial=0.0))
    if len(dt) >= 2:
        dt_mid = (0.5 * (dt[1:] + dt[:-1]))[:, None]
        max_wa = float(np.max(np.linalg.norm(np.diff(wv_vec, axis=0) / dt_mid, axis=1), initial=0.0))
        max_waa = float(np.max(np.linalg.norm(np.diff(ang_v_vec, axis=0) / dt_mid, axis=1), initial=0.0))
        if has_joints:
            ja = np.diff(jv, axis=0) / dt_mid
            max_ja_ratio = float(np.max(np.abs(ja) / limits['acc_lim'][None, :], initial=0.0))
        else:
            max_ja_ratio = 0.0
    else:
        max_wa = 0.0
        max_waa = 0.0
        max_ja_ratio = 0.0

    pos_lim = limits.get('pos_lim')
    pos_ok = True
    if has_joints and pos_lim is not None and pos_lim.shape == (q.shape[1], 2) and np.isfinite(pos_lim).all():
        pos_ok = bool(np.all((q >= pos_lim[:, 0][None, :]) & (q <= pos_lim[:, 1][None, :])))

    ratios = [
        max_ws / limits['max_wrist_speed_m_s'],
        max_wa / limits['max_wrist_acceleration_m_s2'],
        max_was / limits['max_wrist_angular_speed_rad_s'],
        max_waa / limits['max_wrist_angular_acceleration_rad_s2'],
        max_jv_ratio,
        max_ja_ratio,
    ]
    max_ratio = float(max(ratios))
    passed = bool(max_ratio <= 1.0 and pos_ok)
    return {
        'passed': passed,
        'max_ratio': max_ratio,
        'max_wrist_speed_m_s': max_ws,
        'max_wrist_acceleration_m_s2': max_wa,
        'max_wrist_angular_speed_rad_s': max_was,
        'max_wrist_angular_acceleration_rad_s2': max_waa,
        'max_joint_velocity_ratio': max_jv_ratio,
        'max_joint_acceleration_ratio': max_ja_ratio,
        'joint_position_ok': pos_ok,
    }


def _check_hard_switch_at(
    W_L: np.ndarray,
    Q_L: np.ndarray,
    W_R: np.ndarray,
    Q_R: np.ndarray,
    clock: np.ndarray,
    switch_idx: int,
    limits: dict,
) -> dict:
    """Evaluate local kinematics of hard switch L[:switch_idx] + R[switch_idx:] around switch_idx."""
    n = len(clock)
    lo = max(0, switch_idx - 3)
    hi = min(n - 1, switch_idx + 3)
    k_split = switch_idx - lo
    w_loc = np.concatenate((W_L[lo:switch_idx], W_R[switch_idx:hi + 1]), axis=0)
    q_loc = np.concatenate((Q_L[lo:switch_idx], Q_R[switch_idx:hi + 1]), axis=0)
    assert len(w_loc) == hi - lo + 1 and k_split >= 0
    return _evaluate_local_kinematics(w_loc, q_loc, clock[lo:hi + 1], limits)


# =============================================================================
# 2. Window Seam Audit (Internal + Public API)
# =============================================================================


def _longest_contiguous_subinterval(flags: list) -> tuple[int, int] | None:
    """Return (start_local, end_local) of the longest True run in boolean flags."""
    best = None
    cur_s = None
    for i, val in enumerate(flags):
        if val:
            if cur_s is None:
                cur_s = i
        else:
            if cur_s is not None:
                span = (cur_s, i - 1)
                if best is None or (span[1] - span[0]) > (best[1] - best[0]):
                    best = span
                cur_s = None
    if cur_s is not None:
        span = (cur_s, len(flags) - 1)
        if best is None or (span[1] - span[0]) > (best[1] - best[0]):
            best = span
    return best


def _audit_compiled_seam(
    ctx: dict,
    left_hands: dict[str, dict],
    right_hands: dict[str, dict],
    overlap_frames,
    *,
    grasp_timeline: dict[str, list[dict | None]] | None = None,
    thresholds: dict | None = None,
) -> dict:
    """Audit one seam overlap independently per hand on pre-compiled shared-reference tracks."""
    cfg = _resolve_thresholds(thresholds)
    frames = ctx['frames']
    clock = ctx['clock']
    object_tracks = ctx['object_tracks']
    hands = ctx['hands']

    if not isinstance(overlap_frames, (list, tuple)) or len(overlap_frames) != 2:
        raise ValueError('overlap_frames must be a 2-element [start_frame, end_frame] sequence')
    s_idx = frame_index(frames, int(overlap_frames[0]))
    e_idx = frame_index(frames, int(overlap_frames[1]))
    if s_idx > e_idx:
        raise ValueError('overlap_frames must have start_frame <= end_frame')

    if grasp_timeline is None:
        grasp_timeline = _active_hand_grasp_timeline(ctx['semantic_spec'], hands, frames)

    ov_indices = list(range(s_idx, e_idx + 1))
    m = len(ov_indices)
    mid_local = 0.5 * (m - 1)

    per_hand_reports: dict[str, dict] = {}
    for side in hands:
        W_L = left_hands[side]['wrist']
        Q_L = left_hands[side]['q']
        W_R = right_hands[side]['wrist']
        Q_R = right_hands[side]['q']
        kin_limits = _hand_kinematic_limits(ctx, side)
        side_tl = grasp_timeline[side]

        per_frame = []
        world_pos_deltas = []
        world_rot_deltas = []
        joint_max_deltas = []
        grasp_rel_pos_deltas = []
        grasp_rel_rot_deltas = []
        grasp_entities_seq: list[str | None] = []
        grasp_roles_seq: list[str | None] = []
        active_entities_set: set[str] = set()

        feasible_switch_candidates = []
        all_switch_candidates = []

        for loc_k, idx in enumerate(ov_indices):
            wp_mm = float(np.linalg.norm(W_L[idx, :3, 3] - W_R[idx, :3, 3]) * 1000.0)
            wr_rad = _rotation_distance_rad(W_L[idx, :3, :3], W_R[idx, :3, :3])
            jm_rad = float(np.max(np.abs(Q_L[idx] - Q_R[idx]))) if Q_L.shape[1] > 0 else 0.0

            g_entry = side_tl[idx]
            g_ent = g_entry['entity'] if g_entry is not None else None
            g_role = g_entry['role'] if g_entry is not None else None
            grasp_entities_seq.append(g_ent)
            grasp_roles_seq.append(g_role)

            grp_mm = None
            grr_rad = None
            if g_ent is not None:
                active_entities_set.add(g_ent)
                if g_ent in object_tracks:
                    T_obj_inv = _se3_inv(object_tracks[g_ent][idx])
                    T_rel_L = T_obj_inv @ W_L[idx]
                    T_rel_R = T_obj_inv @ W_R[idx]
                    grp_mm = float(np.linalg.norm(T_rel_L[:3, 3] - T_rel_R[:3, 3]) * 1000.0)
                    grr_rad = _rotation_distance_rad(T_rel_L[:3, :3], T_rel_R[:3, :3])
                else:
                    grp_mm = wp_mm
                    grr_rad = wr_rad
                grasp_rel_pos_deltas.append(grp_mm)
                grasp_rel_rot_deltas.append(grr_rad)

            world_pos_deltas.append(wp_mm)
            world_rot_deltas.append(wr_rad)
            joint_max_deltas.append(jm_rad)

            sw_kin = _check_hard_switch_at(W_L, Q_L, W_R, Q_R, clock, idx, kin_limits)

            if g_ent is not None:
                pos_ok = grp_mm is not None and grp_mm <= float(cfg['max_switch_grasp_rel_pos_delta_mm'])
                rot_ok = grr_rad is not None and grr_rad <= float(cfg['max_switch_grasp_rel_rot_delta_rad'])
                norm_pos = (grp_mm if grp_mm is not None else wp_mm) / max(float(cfg['max_switch_grasp_rel_pos_delta_mm']), 1e-6)
                norm_rot = (grr_rad if grr_rad is not None else wr_rad) / max(float(cfg['max_switch_grasp_rel_rot_delta_rad']), 1e-6)
            else:
                pos_ok = wp_mm <= float(cfg['max_switch_world_pos_delta_mm'])
                rot_ok = wr_rad <= float(cfg['max_switch_world_rot_delta_rad'])
                norm_pos = wp_mm / max(float(cfg['max_switch_world_pos_delta_mm']), 1e-6)
                norm_rot = wr_rad / max(float(cfg['max_switch_world_rot_delta_rad']), 1e-6)
            joint_ok = jm_rad <= float(cfg['max_switch_joint_delta_rad'])
            norm_joint = jm_rad / max(float(cfg['max_switch_joint_delta_rad']), 1e-6)

            sw_ok = bool(pos_ok and rot_ok and joint_ok and sw_kin['passed'])
            is_loaded = 1 if g_ent is not None else 0
            disc_cost = float(sw_kin['max_ratio']) + 0.5 * (norm_pos + norm_rot + norm_joint)
            rank_key = (is_loaded, disc_cost, abs(loc_k - mid_local), loc_k)
            cand = (rank_key, idx, sw_kin)
            all_switch_candidates.append(cand)
            if sw_ok:
                feasible_switch_candidates.append(cand)

            per_frame.append({
                'source_frame': int(frames[idx]),
                'world_pos_delta_mm': wp_mm,
                'world_rot_delta_rad': wr_rad,
                'joint_max_delta_rad': jm_rad,
                'grasp_entity': g_ent,
                'grasp_role': g_role,
                'grasp_rel_pos_delta_mm': grp_mm,
                'grasp_rel_rot_delta_rad': grr_rad,
                'hard_switch_kinematics_passed': bool(sw_kin['passed']),
                'hard_switch_max_kin_ratio': float(sw_kin['max_ratio']),
            })

        max_wp_mm = float(max(world_pos_deltas, default=0.0))
        max_wr_rad = float(max(world_rot_deltas, default=0.0))
        max_jm_rad = float(max(joint_max_deltas, default=0.0))
        max_grp_mm = float(max(grasp_rel_pos_deltas)) if grasp_rel_pos_deltas else None
        max_grr_rad = float(max(grasp_rel_rot_deltas)) if grasp_rel_rot_deltas else None
        thin_wall_warn = bool(max_grp_mm is not None and max_grp_mm >= float(cfg['thin_wall_drift_warn_mm']))

        # Determine dominant grasp entity & best contiguous single-entity sub-interval.
        dominant_entity = None
        best_entity_span = None
        if active_entities_set:
            best_ent_score = None
            for ent in sorted(active_entities_set):
                run = _longest_contiguous_subinterval([e == ent for e in grasp_entities_seq])
                if run is None:
                    continue
                run_len = run[1] - run[0] + 1
                max_role_prio = max(
                    _INTERACTION_ROLE_PRIORITY.get(grasp_roles_seq[k] or '', 0)
                    for k in range(run[0], run[1] + 1)
                )
                ent_score = (run_len, max_role_prio)
                if best_ent_score is None or ent_score > best_ent_score:
                    best_ent_score = ent_score
                    dominant_entity = ent
                    best_entity_span = run

        # Priority 1: keep_intact_switch
        if feasible_switch_candidates:
            feasible_switch_candidates.sort(key=lambda item: item[0])
            _, best_sw_idx, best_sw_kin = feasible_switch_candidates[0]
            strategy = 'keep_intact_switch'
            rec_blend_frames = None
            switch_feasible = True
        else:
            all_switch_candidates.sort(key=lambda item: item[0])
            _, best_sw_idx, best_sw_kin = all_switch_candidates[0]
            switch_feasible = False

            if m < 2:
                strategy = 'keep_intact_switch'
                rec_blend_frames = None
            elif not active_entities_set:
                strategy = 'world_c2_blend'
                rec_blend_frames = [int(frames[s_idx]), int(frames[e_idx])]
            else:
                # Check if a sufficiently wide free sub-interval exists inside the overlap
                # where world C^2 blend leaves the grasped portion 100% untouched AND passes kinematics.
                free_run = _longest_contiguous_subinterval([e is None for e in grasp_entities_seq])
                use_free_sub = False
                if free_run is not None:
                    f_s_loc, f_e_loc = free_run
                    f_len = f_e_loc - f_s_loc + 1
                    min_free = max(int(cfg['min_free_blend_frames']), m // 3)
                    if f_len >= min_free and f_len >= 2:
                        fs_g = ov_indices[f_s_loc]
                        fe_g = ov_indices[f_e_loc]
                        u_f = (clock[fs_g:fe_g + 1] - clock[fs_g]) / max(float(clock[fe_g] - clock[fs_g]), 1e-9)
                        w_f = _quintic_smoothstep(u_f)
                        lo_c = max(0, fs_g - 2)
                        hi_c = min(len(clock) - 1, fe_g + 2)
                        w_test = np.concatenate((
                            W_L[lo_c:fs_g],
                            _blend_se3_with_weights(W_L[fs_g:fe_g + 1], W_R[fs_g:fe_g + 1], w_f),
                            W_R[fe_g + 1:hi_c + 1],
                        ), axis=0)
                        q_test = np.concatenate((
                            Q_L[lo_c:fs_g],
                            (1.0 - w_f[:, None]) * Q_L[fs_g:fe_g + 1] + w_f[:, None] * Q_R[fs_g:fe_g + 1],
                            Q_R[fe_g + 1:hi_c + 1],
                        ), axis=0)
                        if _evaluate_local_kinematics(w_test, q_test, clock[lo_c:hi_c + 1], kin_limits)['passed']:
                            use_free_sub = True
                            strategy = 'world_c2_blend'
                            rec_blend_frames = [int(frames[fs_g]), int(frames[fe_g])]

                if not use_free_sub:
                    if (dominant_entity is not None
                            and dominant_entity in object_tracks
                            and best_entity_span is not None
                            and (best_entity_span[1] - best_entity_span[0] + 1) >= 2):
                        bs_g = ov_indices[best_entity_span[0]]
                        be_g = ov_indices[best_entity_span[1]]
                        strategy = 'object_local_c2_blend'
                        rec_blend_frames = [int(frames[bs_g]), int(frames[be_g])]
                    else:
                        strategy = 'world_c2_blend'
                        rec_blend_frames = [int(frames[s_idx]), int(frames[e_idx])]

        per_hand_reports[side] = {
            'active_grasp_entities': sorted(active_entities_set),
            'dominant_grasp_entity': dominant_entity,
            'max_world_pos_delta_mm': max_wp_mm,
            'max_grasp_rel_pos_delta_mm': max_grp_mm,
            'max_world_rot_delta_rad': max_wr_rad,
            'max_grasp_rel_rot_delta_rad': max_grr_rad,
            'max_joint_max_delta_rad': max_jm_rad,
            'recommended_strategy': strategy,
            'recommended_switch_frame': int(frames[best_sw_idx]),
            'recommended_blend_frames': rec_blend_frames,
            'thin_wall_drift_warning': thin_wall_warn,
            'switch_feasible': switch_feasible,
            'best_switch_kinematics': best_sw_kin,
            'per_frame': per_frame,
        }

    return {
        'schema': WINDOWED_SEAM_AUDIT_SCHEMA,
        'overlap_frames': [int(frames[s_idx]), int(frames[e_idx])],
        'overlap_length': int(m),
        'hands': per_hand_reports,
        'any_thin_wall_drift_warning': any(r['thin_wall_drift_warning'] for r in per_hand_reports.values()),
        'all_intact_switch': all(r['recommended_strategy'] == 'keep_intact_switch' for r in per_hand_reports.values()),
    }


def audit_window_seam(
    base_document: dict,
    left_state: dict,
    right_state: dict,
    overlap_frames,
    *,
    model_cache=None,
    sync_settled_objects: bool = True,
    thresholds: dict | None = None,
) -> dict:
    """Audit the seam overlap between two adjacent Stage-3 window drafts on one shared global reference."""
    scope, frozen_base_spec = _validate_shared_frozen_reference(
        base_document,
        [left_state, right_state],
        labels=['left_state', 'right_state'],
    )
    with tempfile.TemporaryDirectory(prefix='windowed_seam_audit_') as tmp_dir:
        ctx = _build_shared_context(
            base_document,
            scope,
            frozen_base_spec,
            Path(tmp_dir),
            model_cache=model_cache,
            sync_settled_objects=sync_settled_objects,
        )
        left_prod = _compile_hand_tracks_from_context(ctx, left_state['spec'])
        right_prod = _compile_hand_tracks_from_context(ctx, right_state['spec'])
        return _audit_compiled_seam(
            ctx,
            left_prod['hands'],
            right_prod['hands'],
            overlap_frames,
            thresholds=thresholds,
        )


# =============================================================================
# Encoding Merged Hand Trajectories into Standard Valid hand_edits
# =============================================================================


def _contiguous_changed_spans(mask: np.ndarray, *, gap_merge: int = 4) -> list[tuple[int, int]]:
    """Extract contiguous True spans from a 1D boolean mask, bridging gaps <= gap_merge frames."""
    n = len(mask)
    if n == 0 or not np.any(mask):
        return []
    raw_spans = []
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        raw_spans.append([i, j - 1])
        i = j
    merged = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        if s - merged[-1][1] - 1 <= gap_merge:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(int(s), int(e)) for s, e in merged]


def _encode_hand_deltas_to_ops(
    ctx: dict,
    side: str,
    target_w: np.ndarray,
    target_q: np.ndarray,
    *,
    pos_tol_m: float = 4e-5,
    rot_tol_rad: float = 4e-4,
    q_tol_rad: float = 4e-4,
    round_digits: int = 6,
) -> list[dict]:
    """Encode dense (target_w, target_q) delta from the shared Stage-2 base into standard wrist_offsets + finger_offsets."""
    frames = ctx['frames']
    clock = ctx['clock']
    n = len(frames)
    base_w = ctx['base_hand_tracks'][side]['wrist']
    base_q_clamped = ctx['base_hand_tracks'][side]['q']
    _, base_q_raw = get_pre_edit_hand_baseline(ctx['raw_hands'][side])
    joint_names = ctx['raw_hands'][side]['joint_names']

    ops: list[dict] = []

    # 1. Wrist offsets in world frame relative to Stage-2 co-transported base_w.
    d_trans = target_w[:, :3, 3] - base_w[:, :3, 3]
    d_rot_mat = target_w[:, :3, :3] @ np.swapaxes(base_w[:, :3, :3], -1, -2)
    d_rotvec = _unwrap_rotvecs(Rotation.from_matrix(d_rot_mat).as_rotvec())

    wrist_changed_mask = (
        (np.max(np.abs(d_trans), axis=1) > 1e-6)
        | (np.max(np.abs(d_rotvec), axis=1) > 1e-6)
    )
    for s_i, e_i in _contiguous_changed_spans(wrist_changed_mask, gap_merge=4):
        # Pad interior boundaries by 1 zero-delta frame so blend_frames=0 has zero bleed outside the span.
        s_pad = max(0, s_i - 1) if s_i > 0 else 0
        e_pad = min(n - 1, e_i + 1) if e_i < n - 1 else (n - 1)
        sub_t = d_trans[s_pad:e_pad + 1].copy()
        sub_r = d_rotvec[s_pad:e_pad + 1].copy()
        if s_i > 0:
            sub_t[0] = 0.0
            sub_r[0] = 0.0
        if e_i < n - 1:
            sub_t[-1] = 0.0
            sub_r[-1] = 0.0

        values = np.hstack((sub_t, sub_r))
        pose_tol = np.array([float(pos_tol_m)] * 3 + [float(rot_tol_rad)] * 3, dtype=np.float64)
        keys = _sparse_indices(clock[s_pad:e_pad + 1], values, pose_tol)
        knots = [
            {
                'frame': int(frames[s_pad + int(k)]),
                'translation_m': [round(float(v), round_digits) for v in sub_t[int(k)]],
                'rotvec_rad': [round(float(v), round_digits) for v in sub_r[int(k)]],
            }
            for k in keys
        ]
        ops.append({
            'op': 'wrist_offsets',
            'start_frame': int(frames[s_pad]),
            'end_frame': int(frames[e_pad]),
            'frame': 'world',
            'edge': 'zero',
            'blend_frames': 0,
            'knots': knots,
        })

    # 2. Finger offsets relative to base_q_raw on joints/frames that actually differ from base_q_clamped.
    if target_q.ndim == 2 and target_q.shape[1] > 0:
        effective_diff = np.abs(target_q - base_q_clamped)
        edited_cols = np.flatnonzero(np.any(effective_diff > 1e-6, axis=0))
        if len(edited_cols) > 0:
            dq_full = target_q[:, edited_cols] - base_q_raw[:, edited_cols]
            q_changed_mask = np.any(effective_diff[:, edited_cols] > 1e-6, axis=1)
            for s_i, e_i in _contiguous_changed_spans(q_changed_mask, gap_merge=4):
                s_pad = max(0, s_i - 1) if s_i > 0 else 0
                e_pad = min(n - 1, e_i + 1) if e_i < n - 1 else (n - 1)
                sub_dq = dq_full[s_pad:e_pad + 1].copy()
                if s_i > 0:
                    sub_dq[0] = 0.0
                if e_i < n - 1:
                    sub_dq[-1] = 0.0
                keys = _sparse_indices(clock[s_pad:e_pad + 1], sub_dq, float(q_tol_rad))
                knots = [
                    {
                        'frame': int(frames[s_pad + int(k)]),
                        'delta_rad': [round(float(v), round_digits) for v in sub_dq[int(k)]],
                    }
                    for k in keys
                ]
                ops.append({
                    'op': 'finger_offsets',
                    'joints': [joint_names[int(c)] for c in edited_cols],
                    'start_frame': int(frames[s_pad]),
                    'end_frame': int(frames[e_pad]),
                    'edge': 'zero',
                    'blend_frames': 0,
                    'knots': knots,
                })

    return ops


def _measure_encoding_error(
    ctx: dict,
    target_hands: dict[str, dict],
    replayed_products: dict,
) -> tuple[float, float, float]:
    """Measure max (pos_err_m, rot_err_rad, q_err_rad) between target stitched tracks and replayed hand_edits."""
    max_pos = 0.0
    max_rot = 0.0
    max_q = 0.0
    for side in ctx['hands']:
        tw = target_hands[side]['wrist']
        tq = target_hands[side]['q']
        rw = replayed_products['hands'][side]['wrist']
        rq = replayed_products['hands'][side]['q']
        pos_err = float(np.max(np.linalg.norm(rw[:, :3, 3] - tw[:, :3, 3], axis=1), initial=0.0))
        rot_err = float(np.max(
            Rotation.from_matrix(rw[:, :3, :3] @ np.swapaxes(tw[:, :3, :3], -1, -2)).magnitude(),
            initial=0.0,
        ))
        q_err = float(np.max(np.abs(rq - tq), initial=0.0)) if tq.shape[1] > 0 else 0.0
        max_pos = max(max_pos, pos_err)
        max_rot = max(max_rot, rot_err)
        max_q = max(max_q, q_err)
    return max_pos, max_rot, max_q


# =============================================================================
# Post-Merge Verification (Penetration + Grasp Continuity + Near-Field + Kinematics)
# =============================================================================


def _verify_seam_penetrations(
    native: NativeScene,
    seam_overlaps_idx: list[tuple[int, int]],
    *,
    margin_frames: int = 5,
) -> tuple[bool, list[dict]]:
    """Run exact MuJoCo collision checks across every seam overlap +/- margin_frames."""
    if not seam_overlaps_idx:
        return True, []

    clock = native.clock
    frames = np.asarray(native.products['frames'], dtype=int)
    n = len(clock)
    dt_sim = float(native.model.opt.timestep)
    full_native_clock = native_clock(clock, dt_sim)

    failures_by_key: dict[tuple, dict] = {}
    for seam_idx, (s_ov, e_ov) in enumerate(seam_overlaps_idx):
        lo = max(0, int(s_ov) - int(margin_frames))
        hi = min(n - 1, int(e_ov) + int(margin_frames))
        t_lo, t_hi = float(clock[lo]), float(clock[hi])

        # Evaluate both native substeps AND exact source frames inside [t_lo, t_hi].
        sub_mask = (full_native_clock >= t_lo - 1e-12) & (full_native_clock <= t_hi + 1e-12)
        eval_times = np.unique(np.concatenate((full_native_clock[sub_mask], clock[lo:hi + 1])))
        tracks = native.sample(eval_times)

        for step_i, t_val in enumerate(eval_times):
            native.pose(step_i, tracks)
            src_frame = int(frames[int(np.argmin(np.abs(clock - float(t_val))))])
            for contact in native.data.contact[:native.data.ncon]:
                if contact.dist >= 0.0:
                    continue
                g1, g2 = int(contact.geom[0]), int(contact.geom[1])
                a, b = (g1, g2) if g1 <= g2 else (g2, g1)
                if a not in native.owners or b not in native.owners:
                    continue
                owner_a, owner_b = native.owners[a], native.owners[b]
                kind_a = native.mapping.get(owner_a, {}).get('kind')
                kind_b = native.mapping.get(owner_b, {}).get('kind')
                if kind_a != 'robot' and kind_b != 'robot':
                    continue
                limit = native.penetration_limit(a, b)
                if limit is None:
                    continue
                excess = -float(contact.dist) - float(limit)
                if excess <= 0.0:
                    continue

                if kind_a == 'robot' and kind_b == 'robot':
                    category = 'hand_self'
                elif owner_a in native.static or owner_b in native.static:
                    category = 'hand_worktop'
                else:
                    category = 'hand_object'

                actor_a = native.actor_label(a)
                actor_b = native.actor_label(b)
                actors = sorted((actor_a, actor_b))
                key = (seam_idx, actors[0], actors[1])
                row = failures_by_key.get(key)
                if row is None or excess > row['excess_m']:
                    failures_by_key[key] = {
                        'seam_index': int(seam_idx),
                        'category': category,
                        'actors': actors,
                        'entities': sorted((owner_a, owner_b)),
                        'geoms': [native.model.geom(a).name, native.model.geom(b).name],
                        'worst_frame': src_frame,
                        'reference_time_s': float(t_val),
                        'signed_gap_m': float(contact.dist),
                        'limit_m': float(limit),
                        'excess_m': float(excess),
                    }

    failures = sorted(failures_by_key.values(), key=lambda r: (-r['excess_m'], r['seam_index'], tuple(r['actors'])))
    return len(failures) == 0, failures


def _verify_grasp_continuity(
    ctx: dict,
    native: NativeScene,
    seam_records: list[dict],
    grasp_timeline: dict[str, list[dict | None]],
    thresholds: dict,
) -> tuple[bool, list[dict], list[dict]]:
    """Verify hand-object grasp pose & MuJoCo signed surface distance continuity across every seam."""
    if not seam_records:
        return True, [], []

    frames = ctx['frames']
    object_tracks = ctx['object_tracks']
    merged_hands = native.products['hands']
    max_gap_worsen_mm = float(thresholds['max_grasp_gap_worsen_mm'])
    max_off_geo_pos_mm = float(thresholds['max_grasp_off_geodesic_pos_mm'])
    max_off_geo_rot_rad = float(thresholds['max_grasp_off_geodesic_rot_rad'])

    failures: list[dict] = []
    summaries: list[dict] = []
    saved_qpos = native.data.qpos.copy()

    def _hand_object_gap_at(side: str, entity: str, k_idx: int, wrist_pose: np.ndarray, q_vec: np.ndarray) -> float | None:
        hand_key = 'hand_' + side
        if hand_key not in native.by_entity or entity not in native.by_entity:
            return None
        # Pose native scene at frame k_idx with specified hand pose and global object poses.
        hands_arg = {}
        for h_side in ctx['hands']:
            if h_side == side:
                hands_arg[h_side] = (wrist_pose[None], q_vec[None])
            else:
                hands_arg[h_side] = (merged_hands[h_side]['wrist'][k_idx:k_idx + 1], merged_hands[h_side]['q'][k_idx:k_idx + 1])
        objs_arg = {name: native.object_tracks[name][k_idx:k_idx + 1] for name in native.object_joints}
        native.pose(0, (hands_arg, objs_arg))
        contacts = native.collision_witnesses()
        witness = native.pair_gap(native.by_entity[hand_key], native.by_entity[entity], contacts, {})
        if witness is None:
            return None
        return float(witness['min_signed_distance_m'])

    try:
        for rec in seam_records:
            seam_idx = rec['seam_index']
            s_ov, e_ov = rec['overlap_idx']
            left_hands = rec['left_hands']
            right_hands = rec['right_hands']

            for side in ctx['hands']:
                side_tl = grasp_timeline[side]
                entity_stats: dict[str, dict] = {}
                for k in range(s_ov, e_ov + 1):
                    entry = side_tl[k]
                    if entry is None:
                        continue
                    ent = entry['entity']
                    if ent not in object_tracks:
                        continue

                    T_obj_inv = _se3_inv(object_tracks[ent][k])
                    T_rel_M = T_obj_inv @ merged_hands[side]['wrist'][k]
                    T_rel_L = T_obj_inv @ left_hands[side]['wrist'][k]
                    T_rel_R = T_obj_inv @ right_hands[side]['wrist'][k]

                    pos_to_L = float(np.linalg.norm(T_rel_M[:3, 3] - T_rel_L[:3, 3]) * 1000.0)
                    pos_to_R = float(np.linalg.norm(T_rel_M[:3, 3] - T_rel_R[:3, 3]) * 1000.0)
                    d_LR = float(np.linalg.norm(T_rel_R[:3, 3] - T_rel_L[:3, 3]) * 1000.0)
                    dev_pos_mm = min(pos_to_L, pos_to_R)
                    off_geo_pos_mm = max(0.0, pos_to_L + pos_to_R - d_LR)

                    rot_to_L = _rotation_distance_rad(T_rel_M[:3, :3], T_rel_L[:3, :3])
                    rot_to_R = _rotation_distance_rad(T_rel_M[:3, :3], T_rel_R[:3, :3])
                    rot_LR = _rotation_distance_rad(T_rel_L[:3, :3], T_rel_R[:3, :3])
                    dev_rot_rad = min(rot_to_L, rot_to_R)
                    off_geo_rot_rad = max(0.0, rot_to_L + rot_to_R - rot_LR)

                    gap_M = _hand_object_gap_at(side, ent, k, merged_hands[side]['wrist'][k], merged_hands[side]['q'][k])
                    gap_L = _hand_object_gap_at(side, ent, k, left_hands[side]['wrist'][k], left_hands[side]['q'][k])
                    gap_R = _hand_object_gap_at(side, ent, k, right_hands[side]['wrist'][k], right_hands[side]['q'][k])
                    gap_worsen_mm = None
                    if gap_M is not None and gap_L is not None and gap_R is not None:
                        gap_worsen_mm = (gap_M - max(gap_L, gap_R)) * 1000.0

                    st = entity_stats.setdefault(ent, {
                        'seam_index': int(seam_idx),
                        'hand': side,
                        'entity': ent,
                        'grasp_frames': 0,
                        'max_grasp_rel_pos_dev_mm': 0.0,
                        'max_grasp_rel_rot_dev_rad': 0.0,
                        'max_off_geodesic_pos_mm': 0.0,
                        'max_off_geodesic_rot_rad': 0.0,
                        'max_gap_worsen_mm': -np.inf,
                        'worst_gap_worsen_frame': None,
                        'worst_off_geo_frame': None,
                    })
                    st['grasp_frames'] += 1
                    if dev_pos_mm > st['max_grasp_rel_pos_dev_mm']:
                        st['max_grasp_rel_pos_dev_mm'] = dev_pos_mm
                    if dev_rot_rad > st['max_grasp_rel_rot_dev_rad']:
                        st['max_grasp_rel_rot_dev_rad'] = dev_rot_rad
                    if off_geo_pos_mm > st['max_off_geodesic_pos_mm']:
                        st['max_off_geodesic_pos_mm'] = off_geo_pos_mm
                        st['worst_off_geo_frame'] = int(frames[k])
                    if off_geo_rot_rad > st['max_off_geodesic_rot_rad']:
                        st['max_off_geodesic_rot_rad'] = off_geo_rot_rad
                    if gap_worsen_mm is not None and gap_worsen_mm > st['max_gap_worsen_mm']:
                        st['max_gap_worsen_mm'] = gap_worsen_mm
                        st['worst_gap_worsen_frame'] = int(frames[k])

                for ent, st in sorted(entity_stats.items()):
                    if not math.isfinite(st['max_gap_worsen_mm']):
                        st['max_gap_worsen_mm'] = None
                    summaries.append(st)
                    if st['max_gap_worsen_mm'] is not None and st['max_gap_worsen_mm'] > max_gap_worsen_mm:
                        failures.append({
                            'seam_index': int(seam_idx),
                            'hand': side,
                            'entity': ent,
                            'reason': 'grasp_detachment_gap_worsened',
                            'measured_gap_worsen_mm': float(st['max_gap_worsen_mm']),
                            'limit_mm': max_gap_worsen_mm,
                            'worst_frame': st['worst_gap_worsen_frame'],
                        })
                    if st['max_off_geodesic_pos_mm'] > max_off_geo_pos_mm:
                        failures.append({
                            'seam_index': int(seam_idx),
                            'hand': side,
                            'entity': ent,
                            'reason': 'grasp_rel_pos_off_geodesic',
                            'measured_mm': float(st['max_off_geodesic_pos_mm']),
                            'limit_mm': max_off_geo_pos_mm,
                            'worst_frame': st['worst_off_geo_frame'],
                        })
                    if st['max_off_geodesic_rot_rad'] > max_off_geo_rot_rad:
                        failures.append({
                            'seam_index': int(seam_idx),
                            'hand': side,
                            'entity': ent,
                            'reason': 'grasp_rel_rot_off_geodesic',
                            'measured_rad': float(st['max_off_geodesic_rot_rad']),
                            'limit_rad': max_off_geo_rot_rad,
                            'worst_frame': st['worst_off_geo_frame'],
                        })
    finally:
        native.data.qpos[:] = saved_qpos

    return len(failures) == 0, failures, summaries


# =============================================================================
# 3. Contact-Preserving Multi-Window Merge & Mandatory Post-Merge Verification
# =============================================================================


def _resolve_seam_overlap_frames(left_win: dict, right_win: dict) -> list[int]:
    """Resolve [s_ov, e_ov] between adjacent window metadata dicts."""
    ov_l = left_win.get('overlap_with_next_frames') if isinstance(left_win, dict) else None
    ov_r = right_win.get('overlap_with_prev_frames') if isinstance(right_win, dict) else None
    if ov_l is not None and ov_r is not None:
        if [int(ov_l[0]), int(ov_l[1])] != [int(ov_r[0]), int(ov_r[1])]:
            raise ValueError(f'Adjacent windows disagree on overlap bounds: {ov_l} vs {ov_r}')
        return [int(ov_l[0]), int(ov_l[1])]
    if ov_l is not None:
        return [int(ov_l[0]), int(ov_l[1])]
    if ov_r is not None:
        return [int(ov_r[0]), int(ov_r[1])]
    if isinstance(left_win, dict) and isinstance(right_win, dict):
        if 'end_frame' in left_win and 'start_frame' in right_win:
            s_ov, e_ov = int(right_win['start_frame']), int(left_win['end_frame'])
            if s_ov <= e_ov:
                return [s_ov, e_ov]
    raise ValueError('Adjacent window drafts must define a non-empty overlap interval')


def merge_window_hand_drafts(
    base_document: dict,
    window_drafts: list[dict],
    *,
    model_cache=None,
    sync_settled_objects: bool = True,
    thresholds: dict | None = None,
    run_near_field_check: bool = True,
) -> dict:
    """Stitch ordered Stage-3 window hand drafts into one globally verified authoring_state."""
    if not isinstance(window_drafts, (list, tuple)) or len(window_drafts) < 1:
        raise ValueError('window_drafts must be a non-empty ordered list of {window, authoring_state} dicts')

    cfg = _resolve_thresholds(thresholds)
    states = []
    windows_meta = []
    for idx, item in enumerate(window_drafts):
        if not isinstance(item, dict) or 'authoring_state' not in item or 'window' not in item:
            raise ValueError(f'window_drafts[{idx}] must contain both "window" and "authoring_state"')
        windows_meta.append(item['window'])
        states.append(item['authoring_state'])

    scope, frozen_base_spec = _validate_shared_frozen_reference(
        base_document,
        states,
        labels=[f'window_drafts[{i}]' for i in range(len(states))],
    )

    with tempfile.TemporaryDirectory(prefix='windowed_pass1_merge_') as tmp_dir:
        ctx = _build_shared_context(
            base_document,
            scope,
            frozen_base_spec,
            Path(tmp_dir),
            model_cache=model_cache,
            sync_settled_objects=sync_settled_objects,
        )
        frames = ctx['frames']
        clock = ctx['clock']
        hands = ctx['hands']
        object_tracks = ctx['object_tracks']
        grasp_tl = _active_hand_grasp_timeline(ctx['semantic_spec'], hands, frames)

        # Compile each window draft on the single shared global reference.
        draft_compiled = [
            _compile_hand_tracks_from_context(ctx, st['spec'])['hands']
            for st in states
        ]

        # Initialize merged tracks with window 0.
        cur_hands = {
            side: {
                'wrist': draft_compiled[0][side]['wrist'].copy(),
                'q': draft_compiled[0][side]['q'].copy(),
            }
            for side in hands
        }

        seam_reports: list[dict] = []
        seam_records: list[dict] = []
        seam_overlaps_idx: list[tuple[int, int]] = []
        prev_seam_end_by_hand: dict[str, int] = {side: -1 for side in hands}

        for seam_idx in range(len(draft_compiled) - 1):
            ov_frames = _resolve_seam_overlap_frames(windows_meta[seam_idx], windows_meta[seam_idx + 1])
            s_ov = frame_index(frames, ov_frames[0])
            e_ov = frame_index(frames, ov_frames[1])
            next_hands = draft_compiled[seam_idx + 1]

            # Save parent snapshots before mutating cur_hands for post-merge grasp continuity verification.
            left_snapshot = {
                side: {
                    'wrist': cur_hands[side]['wrist'].copy(),
                    'q': cur_hands[side]['q'].copy(),
                }
                for side in hands
            }

            audit = _audit_compiled_seam(
                ctx,
                cur_hands,
                next_hands,
                ov_frames,
                grasp_timeline=grasp_tl,
                thresholds=cfg,
            )
            audit['seam_index'] = int(seam_idx)
            audit['left_window_index'] = int(windows_meta[seam_idx].get('window_index', seam_idx))
            audit['right_window_index'] = int(windows_meta[seam_idx + 1].get('window_index', seam_idx + 1))

            for side in hands:
                h_rep = audit['hands'][side]
                strategy = h_rep['recommended_strategy']
                W_L, Q_L = left_snapshot[side]['wrist'], left_snapshot[side]['q']
                W_R, Q_R = next_hands[side]['wrist'], next_hands[side]['q']

                if strategy == 'keep_intact_switch':
                    sw_idx = frame_index(frames, int(h_rep['recommended_switch_frame']))
                    if sw_idx <= prev_seam_end_by_hand[side]:
                        raise ValueError(
                            f'Seam {seam_idx} ({side}) overlaps prior seam transition at index {prev_seam_end_by_hand[side]}'
                        )
                    cur_hands[side]['wrist'][sw_idx:] = W_R[sw_idx:]
                    cur_hands[side]['q'][sw_idx:] = Q_R[sw_idx:]
                    prev_seam_end_by_hand[side] = sw_idx
                    h_rep['applied_strategy'] = 'keep_intact_switch'
                    h_rep['applied_switch_frame'] = int(frames[sw_idx])
                    h_rep['applied_blend_frames'] = None
                else:
                    b_frames = h_rep['recommended_blend_frames']
                    b_s = frame_index(frames, int(b_frames[0]))
                    b_e = frame_index(frames, int(b_frames[1]))
                    if b_s <= prev_seam_end_by_hand[side]:
                        raise ValueError(
                            f'Seam {seam_idx} ({side}) blend start {b_s} overlaps prior seam end {prev_seam_end_by_hand[side]}'
                        )
                    span_dt = max(float(clock[b_e] - clock[b_s]), 1e-9)
                    u = (clock[b_s:b_e + 1] - clock[b_s]) / span_dt
                    w = _quintic_smoothstep(u)
                    w[0] = 0.0
                    w[-1] = 1.0

                    if strategy == 'object_local_c2_blend':
                        dom_ent = h_rep['dominant_grasp_entity']
                        T_obj_seg = object_tracks[dom_ent][b_s:b_e + 1]
                        T_obj_inv = _se3_inv(T_obj_seg)
                        T_rel_L = T_obj_inv @ W_L[b_s:b_e + 1]
                        T_rel_R = T_obj_inv @ W_R[b_s:b_e + 1]
                        T_rel_blend = _blend_se3_with_weights(T_rel_L, T_rel_R, w)
                        cur_hands[side]['wrist'][b_s:b_e + 1] = T_obj_seg @ T_rel_blend
                    else:
                        cur_hands[side]['wrist'][b_s:b_e + 1] = _blend_se3_with_weights(
                            W_L[b_s:b_e + 1], W_R[b_s:b_e + 1], w
                        )

                    cur_hands[side]['q'][b_s:b_e + 1] = (
                        (1.0 - w[:, None]) * Q_L[b_s:b_e + 1] + w[:, None] * Q_R[b_s:b_e + 1]
                    )
                    cur_hands[side]['wrist'][b_e + 1:] = W_R[b_e + 1:]
                    cur_hands[side]['q'][b_e + 1:] = Q_R[b_e + 1:]
                    prev_seam_end_by_hand[side] = b_e
                    h_rep['applied_strategy'] = strategy
                    h_rep['applied_switch_frame'] = None
                    h_rep['applied_blend_frames'] = [int(frames[b_s]), int(frames[b_e])]

            seam_reports.append(audit)
            seam_overlaps_idx.append((s_ov, e_ov))
            seam_records.append({
                'seam_index': int(seam_idx),
                'overlap_idx': (s_ov, e_ov),
                'left_hands': left_snapshot,
                'right_hands': next_hands,
            })

        # Deterministically clamp merged finger joints to native limits.
        for side in hands:
            lim = ctx['native_joint_limits'].get(side)
            if lim is not None and len(lim) > 0:
                clamp_hand_joints_to_limits(cur_hands[side]['q'], lim)

        # Encode merged trajectories into standard valid hand_edits ops & verify exact replay.
        merged_spec = deepcopy(frozen_base_spec)
        if len(states) == 1:
            merged_spec['hand_edits'] = {
                side: resolve_hand_edit_list(states[0]['spec'].get('hand_edits', {}).get(side, ()))
                for side in sorted(states[0]['spec'].get('hand_edits', {}))
                if states[0]['spec'].get('hand_edits', {}).get(side)
            }
            validate_spec(merged_spec, entities=ctx['document'].get('entities'), hands=ctx['document'].get('hands'))
            replayed_products = _compile_hand_tracks_from_context(ctx, merged_spec)
            enc_pos_err, enc_rot_err, enc_q_err = _measure_encoding_error(ctx, cur_hands, replayed_products)
        else:
            pos_tol_req = float(cfg['encode_pos_tol_m'])
            rot_tol_req = float(cfg['encode_rot_tol_rad'])
            q_tol_req = float(cfg['encode_q_tol_rad'])
            replayed_products = None
            enc_pos_err = enc_rot_err = enc_q_err = float('inf')

            for scale, digits in ((0.4, 6), (0.15, 7), (0.01, 8)):
                hand_edits_out = {}
                for side in hands:
                    ops = _encode_hand_deltas_to_ops(
                        ctx,
                        side,
                        cur_hands[side]['wrist'],
                        cur_hands[side]['q'],
                        pos_tol_m=pos_tol_req * scale,
                        rot_tol_rad=rot_tol_req * scale,
                        q_tol_rad=q_tol_req * scale,
                        round_digits=digits,
                    )
                    if ops:
                        hand_edits_out[side] = ops
                merged_spec['hand_edits'] = hand_edits_out
                validate_spec(merged_spec, entities=ctx['document'].get('entities'), hands=ctx['document'].get('hands'))
                replayed_products = _compile_hand_tracks_from_context(ctx, merged_spec)
                enc_pos_err, enc_rot_err, enc_q_err = _measure_encoding_error(ctx, cur_hands, replayed_products)
                if enc_pos_err <= pos_tol_req and enc_rot_err <= rot_tol_req and enc_q_err <= q_tol_req:
                    break

        encoding_passed = bool(
            enc_pos_err <= float(cfg['encode_pos_tol_m'])
            and enc_rot_err <= float(cfg['encode_rot_tol_rad'])
            and enc_q_err <= float(cfg['encode_q_tol_rad'])
        )

        merged_authoring_state = {
            'scope': deepcopy(scope),
            'spec': merged_spec,
        }
        merged_doc = deepcopy(ctx['document'])
        merged_doc['authoring_state'] = deepcopy(merged_authoring_state)

        # Mandatory Post-Merge Verification on the EXACT replayed tracks!
        violations: list[dict] = []

        # 1. Kinematics (authored_kinematics)
        kin_report = authored_kinematics(ctx['model'], merged_doc, replayed_products, ctx['records'])
        kinematics_passed = bool(kin_report['passed'])
        kinematics_failures: list[dict] = []
        for side, h_kin in sorted(kin_report.get('hands', {}).items()):
            for fail in h_kin.get('failures') or ():
                kinematics_failures.append({'hand': side, **fail})
        for pfail in kin_report.get('joint_position_failures') or ():
            kinematics_failures.append({'metric': 'joint_position_limit', **pfail})
        if not kinematics_passed:
            violations.append({
                'check': 'kinematics',
                'count': len(kinematics_failures),
                'details': kinematics_failures[:10],
            })

        # Build NativeScene on the exact replayed merged_products.
        merged_native = NativeScene(ctx['model'], merged_doc, replayed_products, ctx['mapping'], ctx['records'])

        # 2. Scoped MuJoCo exact penetration across every seam overlap +/- margin
        seam_pen_passed, seam_pen_failures = _verify_seam_penetrations(
            merged_native,
            seam_overlaps_idx,
            margin_frames=int(cfg['seam_margin_frames']),
        )
        if not seam_pen_passed:
            violations.append({
                'check': 'seam_penetration',
                'count': len(seam_pen_failures),
                'details': seam_pen_failures[:10],
            })

        # 3. Hand-object contact & grasp continuity across every seam overlap
        grasp_cont_passed, grasp_cont_failures, grasp_cont_summary = _verify_grasp_continuity(
            ctx,
            merged_native,
            seam_records,
            grasp_tl,
            cfg,
        )
        if not grasp_cont_passed:
            violations.append({
                'check': 'grasp_continuity',
                'count': len(grasp_cont_failures),
                'details': grasp_cont_failures[:10],
            })

        # 4. Near-field working-point stroke check (M1 same-ruler metric)
        if run_near_field_check:
            nf_report = measure_near_field_interactions(merged_native)
            degraded_pairs = [
                p for p in nf_report.get('pairs', ())
                if p.get('status') != 'preserved'
            ]
            near_field_passed = len(degraded_pairs) == 0
        else:
            degraded_pairs = []
            near_field_passed = True
        if not near_field_passed:
            violations.append({
                'check': 'near_field_interactions',
                'count': len(degraded_pairs),
                'details': degraded_pairs[:6],
            })

        if not encoding_passed:
            violations.append({
                'check': 'encoding_round_trip',
                'max_pos_err_m': float(enc_pos_err),
                'max_rot_err_rad': float(enc_rot_err),
                'max_q_err_rad': float(enc_q_err),
            })

        all_passed = bool(
            kinematics_passed
            and seam_pen_passed
            and grasp_cont_passed
            and near_field_passed
            and encoding_passed
        )

        return {
            'schema': WINDOWED_MERGE_SCHEMA,
            'status': 'merged_ok' if all_passed else 'seam_violations',
            'window_count': len(window_drafts),
            'merged_authoring_state': merged_authoring_state,
            'merged_spec': merged_spec,
            'encoding_max_pos_err_m': float(enc_pos_err),
            'encoding_max_rot_err_rad': float(enc_rot_err),
            'encoding_max_q_err_rad': float(enc_q_err),
            'seam_reports': seam_reports,
            'post_merge_verification': {
                'passed': all_passed,
                'kinematics_passed': kinematics_passed,
                'kinematics_failures': kinematics_failures,
                'seam_penetration_passed': seam_pen_passed,
                'seam_penetration_failures': seam_pen_failures,
                'grasp_continuity_passed': grasp_cont_passed,
                'grasp_continuity_failures': grasp_cont_failures,
                'grasp_continuity_summary': grasp_cont_summary,
                'near_field_passed': near_field_passed,
                'degraded_pairs': degraded_pairs,
                'encoding_passed': encoding_passed,
                'violations': violations,
            },
        }
