"""Embodiment-agnostic axial-rotation stroke detection and multi-stroke pad-space gait planning.

Design invariants (strictly white-box & red-line compliant):
- Zero hardcoded digit names, joint/actuator name suffixes, object IDs, or task/axis templates:
  contacting geoms, kinematic chains, free-root wrists, and rotation axes are discovered
  dynamically from ``ctx.meta``, ``ctx.model``, ``ctx.contact_frame``, and ``object_reference_track``.
- Zero ``ctx.data`` mutation and zero hidden ``mj_step``: runs strictly on a private
  ``mujoco.MjData(model)`` using SSOT ``orient_geom_pair_distance``,
  ``resolve_affine_position_servo_map``, and ``ctx.kin.force_to_ctrl_delta``.
- Every physical tolerance, force, clearance, and smoothing parameter is explicitly exposed
  with clear physical units.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ._kin_comotion import _clip_f4_safe_1d, _interp_pose_track
from ._kin_contact_ik import (
    _extract_cand_and_dense,
    _quat_wxyz_to_rot,
    _quintic_ramp,
    _require_bool,
    _require_finite_float_not_bool,
    _require_float_sequence,
    _require_int_not_bool,
    _resolve_hand_contact_geom_id,
    _rot_to_quat_wxyz,
)
from ._kin_hand_geom import (
    _as_float_array,
    _resolve_hand_kinematics,
    get_static_meta_fast,
    orient_geom_pair_distance,
    resolve_affine_position_servo_map,
)
from .candidate import Candidate, _copy_mutable_dense
from .kinematics_math import quat_hemisphere_align, quat_normalize_wxyz

# Explicit physically grounded defaults (all exposed as keyword parameters):
# - _DEFAULT_MIN_SPEED_DEG_S: 30 deg/s angular speed threshold isolating active rotation bursts
# - _DEFAULT_MIN_ARC_DEG: 8 deg minimum integrated arc per burst (filters noise)
# - _DEFAULT_MERGE_GAP_S: 0.18 s minimum inter-burst pause permitting release/reposition
# - _DEFAULT_STROKE_SMOOTH_S: 0.032 s (~8 steps at 250 Hz) angular-speed smoothing kernel
# - _DEFAULT_AUTO_CONTACT_TOL_M: 2.0 mm proximity fallback when start checkpoint is pre-contact
# - _DEFAULT_PRIOR_SCALE: (15 mm pos, 0.14 rad ~8 deg rot, 0.24 rad ~14 deg joint) matches _kin_contact_ik
# - _DEFAULT_PAD_SIGMA_M: 0.4 mm pad-position tracking standard deviation (matches _kin_polish pin_sigma)
# - _DEFAULT_SELF_CLEAR_SIGMA_M: 0.1 mm one-sided inter-chain self-clearance barrier sigma (0.25x pad_sigma)
# - _DEFAULT_ORIENT_SIGMA_RAD: 0.15 rad (~8.6 deg) pad-body orientation tracking standard deviation
# - _DEFAULT_NORMAL_FORCE_N: 4.0 N nominal inward normal preload per contact geom
# - _DEFAULT_OPEN_MARGIN_M: 4.0 mm radial clearance opening during inter-stroke reposition
# - _DEFAULT_RAMP_S: 0.10 s smooth onset/preload blend duration
# - _DEFAULT_SMOOTH_S: 0.030 s command smoothing (matches _kin_contact_ik)
# - _DEFAULT_LIMIT_BARRIER_W: 1e6 active-set quadratic projection weight for joint bounds
_DEFAULT_MIN_SPEED_DEG_S: float = 30.0
_DEFAULT_MIN_ARC_DEG: float = 8.0
_DEFAULT_MERGE_GAP_S: float = 0.18
_DEFAULT_STROKE_SMOOTH_S: float = 0.032
_DEFAULT_AUTO_CONTACT_TOL_M: float = 0.002
_DEFAULT_PRIOR_SCALE: tuple[float, float, float] = (0.015, 0.14, 0.24)
_DEFAULT_PAD_SIGMA_M: float = 0.0004
_DEFAULT_SELF_CLEAR_SIGMA_M: float = 0.0001
_DEFAULT_ORIENT_SIGMA_RAD: float = 0.15
_DEFAULT_NORMAL_FORCE_N: float = 4.0
_DEFAULT_OPEN_MARGIN_M: float = 0.004
_DEFAULT_RAMP_S: float = 0.10
_DEFAULT_SMOOTH_S: float = 0.030
_DEFAULT_LIMIT_BARRIER_W: float = 1e6


def _unit_axis3(name: str, raw: Any) -> np.ndarray:
    arr = _as_float_array(name, raw).reshape(-1)
    if arr.size != 3 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f'{name} must be a finite 3D vector, got shape {arr.shape}')
    nrm = float(np.linalg.norm(arr))
    if nrm < 1e-8:
        raise ValueError(f'{name} must have non-zero norm')
    return (arr / nrm).astype(np.float64)


def _infer_dominant_rotation_axis(drot_vecs: np.ndarray) -> np.ndarray:
    """Infer unit principal rotation axis from incremental world rotation vectors ``[M, 3]``."""
    if drot_vecs.ndim != 2 or drot_vecs.shape[1] != 3 or drot_vecs.shape[0] == 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    net = np.sum(drot_vecs, axis=0)
    net_nrm = float(np.linalg.norm(net))
    if net_nrm >= math.radians(2.0):
        return (net / net_nrm).astype(np.float64)
    # Near-zero net rotation (e.g., reciprocating twist): use dominant SVD direction of active steps.
    mags = np.linalg.norm(drot_vecs, axis=1)
    active = drot_vecs[mags > 1e-5]
    if active.shape[0] == 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    _, _, vt = np.linalg.svd(active, full_matrices=False)
    axis = vt[0].astype(np.float64)
    # Orient consistently with the largest-magnitude increment.
    peak_v = active[int(np.argmax(np.linalg.norm(active, axis=1)))]
    if float(np.dot(axis, peak_v)) < 0.0:
        axis = -axis
    nrm = float(np.linalg.norm(axis))
    return (axis / nrm) if nrm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _phase_interaction_windows(ctx: Any, obj_id: str, side: str | None) -> list[tuple[float, float, str]]:
    """Extract sorted ``(lo_s, hi_s, role)`` intervals for ``side`` on ``obj_id`` from ``phase_contract``."""
    if not side:
        return []
    pc = (getattr(ctx, 'meta', None) or {}).get('phase_contract')
    if not isinstance(pc, Mapping):
        return []
    ents = pc.get('entities')
    if not isinstance(ents, Mapping):
        return []
    phases = ents.get(str(obj_id))
    if not isinstance(phases, Sequence):
        return []
    raw: list[tuple[float, float, str]] = []
    for p in phases:
        if not isinstance(p, Mapping):
            continue
        ts = p.get('reference_times_s')
        if not isinstance(ts, Sequence) or len(ts) != 2:
            continue
        lo, hi = float(ts[0]), float(ts[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            continue
        for h in p.get('hand_interactions') or ():
            if not isinstance(h, Mapping):
                continue
            if str(h.get('hand') or '') != str(side):
                continue
            role = str(h.get('role') or 'contact').strip().lower()
            raw.append((lo, hi, role))
    raw.sort(key=lambda x: (x[0], x[1]))
    merged: list[tuple[float, float, str]] = []
    for lo, hi, role in raw:
        if merged and merged[-1][2] == role and abs(lo - merged[-1][1]) <= 1e-4:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi), role)
        else:
            merged.append((lo, hi, role))
    return merged


def detect_rotation_strokes(
    ctx: Any,
    kin_api: Any,
    obj_id: Any,
    *,
    t_range: Sequence[float] | None = None,
    axis_world: Sequence[float] | np.ndarray | None = None,
    min_speed_deg_s: float = _DEFAULT_MIN_SPEED_DEG_S,
    min_arc_deg: float = _DEFAULT_MIN_ARC_DEG,
    merge_gap_s: float = _DEFAULT_MERGE_GAP_S,
    smooth_s: float = _DEFAULT_STROKE_SMOOTH_S,
    side: str | None = None,
) -> dict[str, Any]:
    """Segment active axial-rotation bursts and inter-stroke reset windows from ``object_reference_track``.

    Works for any 3D rotation axis and both positive/negative rotation directions (signed ``arc_deg``).
    Zero hardware/anatomy hardcoding and strictly read-only.
    """
    oid = str(obj_id)
    min_spd = _require_finite_float_not_bool('min_speed_deg_s', min_speed_deg_s, min_val=0.0, strict_min=True)
    min_arc = _require_finite_float_not_bool('min_arc_deg', min_arc_deg, min_val=0.0, strict_min=True)
    m_gap = _require_finite_float_not_bool('merge_gap_s', merge_gap_s, min_val=0.0)
    sm_s = _require_finite_float_not_bool('smooth_s', smooth_s, min_val=0.0)

    t0_req: float | None = None
    t1_req: float | None = None
    if t_range is not None:
        tr_arr = _require_float_sequence('t_range', t_range)
        if tr_arr.size != 2 or float(tr_arr[1]) <= float(tr_arr[0]):
            raise ValueError(f't_range must be finite (t0, t1) with t1 > t0, got {t_range!r}')
        t0_req, t1_req = float(tr_arr[0]), float(tr_arr[1])

    tr = kin_api.object_reference_track(oid, t0=t0_req, t1=t1_req)
    t = np.asarray(tr['times_s'], dtype=np.float64).reshape(-1)
    q = np.asarray(tr['quat_wxyz'], dtype=np.float64)
    if t.size < 3:
        ax = _unit_axis3('axis_world', axis_world) if axis_world is not None else np.array([0.0, 0.0, 1.0])
        return {
            'obj_id': oid,
            'axis_world': ax.tolist(),
            'net_arc_deg': 0.0,
            'total_abs_arc_deg': 0.0,
            'strokes': [],
            'interaction_windows_s': [],
        }

    dt_arr = np.diff(t)
    if bool(np.any(dt_arr <= 0.0)):
        raise ValueError(f'Non-increasing object reference track timestamps for {oid!r}')
    dt_med = float(np.median(dt_arr))
    rots = _quat_wxyz_to_rot(q)
    # World-frame incremental rotation vectors R[k+1] * R[k]^T
    drot = (rots[1:] * rots[:-1].inv()).as_rotvec()

    ax = _unit_axis3('axis_world', axis_world) if axis_world is not None else _infer_dominant_rotation_axis(drot)
    d_ang_deg = np.degrees(drot @ ax)
    cum_deg = np.concatenate([[0.0], np.cumsum(d_ang_deg)])
    if sm_s > 0.0 and dt_med > 0.0:
        sigma_steps = sm_s / dt_med
        cum_sm = gaussian_filter1d(cum_deg, sigma=sigma_steps)
    else:
        cum_sm = cum_deg
    speed_deg_s = np.gradient(cum_sm, t)

    # Segment positive and negative rotation bursts separately so immediate sign reversals never merge or cancel!
    raw_bursts: list[dict[str, Any]] = []
    for sgn, mask in ((1.0, speed_deg_s >= min_spd), (-1.0, speed_deg_s <= -min_spd)):
        edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]])))
        for i_raw, j_raw in edges.reshape(-1, 2):
            i0 = int(i_raw)
            i1 = int(min(len(t) - 1, j_raw))
            if i1 <= i0:
                continue
            arc_raw = float(cum_deg[i1] - cum_deg[i0])
            if abs(arc_raw) < min_arc or (arc_raw * sgn) <= 0.0:
                continue
            peak_spd = float(np.max(np.abs(speed_deg_s[i0 : i1 + 1]))) * sgn
            raw_bursts.append({
                'i0': i0,
                'i1': i1,
                'start_s': float(t[i0]),
                'end_s': float(t[i1]),
                'arc_deg': arc_raw,
                'sign': sgn,
                'peak_speed_deg_s': peak_spd,
            })
    raw_bursts.sort(key=lambda b: (b['i0'], b['i1']))

    # Merge closely spaced same-sign bursts within merge_gap_s
    merged_bursts: list[dict[str, Any]] = []
    for b in raw_bursts:
        if (
            merged_bursts
            and merged_bursts[-1]['sign'] == b['sign']
            and (b['start_s'] - merged_bursts[-1]['end_s']) < m_gap
        ):
            prev = merged_bursts[-1]
            prev['i1'] = b['i1']
            prev['end_s'] = b['end_s']
            prev['arc_deg'] = float(cum_deg[prev['i1']] - cum_deg[prev['i0']])
            if abs(b['peak_speed_deg_s']) > abs(prev['peak_speed_deg_s']):
                prev['peak_speed_deg_s'] = b['peak_speed_deg_s']
        else:
            merged_bursts.append(dict(b))

    phase_wins = _phase_interaction_windows(ctx, oid, side)
    grasp_wins = [(lo, hi) for lo, hi, role in phase_wins if role == 'grasp']

    strokes_out: list[dict[str, Any]] = []
    for idx, b in enumerate(merged_bursts):
        reset_win: list[float] | None = None
        reset_kind = 'none'
        if idx > 0:
            prev_end = float(merged_bursts[idx - 1]['end_s'])
            cur_start = float(b['start_s'])
            gap_s = max(0.0, cur_start - prev_end)
            # Check whether phase contract contains an explicit release gap between prev_end and cur_start.
            rel_candidates = [hi for lo, hi in grasp_wins if prev_end - 0.08 <= hi <= cur_start + 0.02]
            next_grasp = [lo for lo, hi in grasp_wins if hi >= cur_start and lo >= prev_end - 0.02]
            if rel_candidates and next_grasp and next_grasp[0] > rel_candidates[-1] + 0.01:
                r0 = max(float(t[0]), float(rel_candidates[-1]))
                r1 = min(cur_start, float(next_grasp[0]))
                if r1 > r0 + 0.01:
                    reset_win = [round(r0, 4), round(r1, 4)]
                    reset_kind = 'phase_release'
            if reset_win is None and gap_s > 0.02:
                pad = min(0.02, 0.1 * gap_s)
                reset_win = [round(prev_end + pad, 4), round(cur_start - pad, 4)]
                reset_kind = 'continuous_reposition'

        strokes_out.append({
            'stroke_index': idx,
            'start_s': round(float(b['start_s']), 4),
            'end_s': round(float(b['end_s']), 4),
            'arc_deg': round(float(b['arc_deg']), 3),
            'peak_speed_deg_s': round(float(b['peak_speed_deg_s']), 2),
            'reset_window_s': reset_win,
            'reset_kind': reset_kind,
        })

    return {
        'obj_id': oid,
        'axis_world': [round(float(x), 6) for x in ax.tolist()],
        'net_arc_deg': round(float(cum_deg[-1] - cum_deg[0]), 3),
        'total_abs_arc_deg': round(float(np.sum(np.abs(d_ang_deg))), 3),
        'strokes': strokes_out,
        'interaction_windows_s': [[round(lo, 4), round(hi, 4), role] for lo, hi, role in phase_wins],
    }


def _discover_contact_geoms_for_side(
    ctx: Any,
    kin_api: Any,
    side: str,
    obj_id: str,
    start_pos: np.ndarray,
    start_quat: np.ndarray,
    start_ctrl: np.ndarray,
    obj_pose_start: np.ndarray,
    *,
    contact_geoms: Sequence[int | str] | None,
    auto_contact_tol_m: float,
) -> list[int]:
    """Dynamically resolve >=2 collision geoms on ``side`` contacting ``obj_id`` (zero anatomy hardcoding)."""
    # Map collision geom_id -> chain_id for side so we validate explicit inputs and pick at most one best geom per chain.
    geom_to_chain: dict[int, str] = {}
    side_geoms: set[int] = set()
    for ch in kin_api.chains:
        if str(ch.get('side')) != str(side):
            continue
        cid = str(ch['chain_id'])
        for g in ch.get('geom_ids') or ():
            gi = int(g)
            geom_to_chain[gi] = cid
            side_geoms.add(gi)

    if contact_geoms is not None:
        if isinstance(contact_geoms, (str, bytes)):
            raise TypeError('contact_geoms must be a sequence of >=2 geom_ids / chain_ids, not a single str/bytes')
        resolved: list[int] = []
        for item in contact_geoms:
            gid = _resolve_hand_contact_geom_id(
                ctx.model,
                kin_api.chains,
                side,
                item,
                side_geoms,
                label='contact_geoms',
            )
            if gid not in resolved:
                resolved.append(int(gid))
        if len(resolved) < 2:
            raise ValueError(f'plan_axial_gait requires at least 2 distinct contact_geoms on side {side!r}, got {resolved}')
        return resolved

    # 1) Prefer live contacts from ctx.contact_frame(ref='start')
    best_by_chain: dict[str, tuple[float, int]] = {}
    try:
        cf = ctx.contact_frame(ref='start')
        obj_tag = f'object:{obj_id}'
        for c in cf.get('contacts') or ():
            oa = str(c.get('owner_a') or '')
            ob = str(c.get('owner_b') or '')
            if obj_tag not in (oa, ob):
                continue
            ga = int(c.get('geom_id_a', -1))
            gb = int(c.get('geom_id_b', -1))
            hg = ga if ga in side_geoms else (gb if gb in side_geoms else -1)
            if hg < 0:
                continue
            nf = float(c.get('normal_force_n') or 0.0)
            cid = geom_to_chain.get(hg, f'geom_{hg}')
            prev = best_by_chain.get(cid)
            if prev is None or nf > prev[0]:
                best_by_chain[cid] = (nf, hg)
    except Exception:
        pass

    if len(best_by_chain) >= 2:
        ordered = sorted(best_by_chain.values(), key=lambda pair: (-pair[0], pair[1]))
        return [g for _, g in ordered]

    # 2) Proximity fallback via SSOT kin_api.hand_gaps at start pose (or direct pair distance for non-free objects)
    prox_by_chain: dict[str, tuple[float, int]] = {}
    try:
        gaps_res = kin_api.hand_gaps(side, start_pos, start_quat, start_ctrl, obj_id, obj_pose_start)
        gids = np.asarray(gaps_res['geom_ids'], dtype=np.int64).reshape(-1)
        gvals = np.asarray(gaps_res['gap'], dtype=np.float64).reshape(-1)
        for gi, gv in zip(gids.tolist(), gvals.tolist()):
            if not math.isfinite(gv) or gv > auto_contact_tol_m:
                continue
            cid = geom_to_chain.get(int(gi), f'geom_{gi}')
            prev = prox_by_chain.get(cid)
            if prev is None or gv < prev[0]:
                prox_by_chain[cid] = (gv, int(gi))
    except ValueError:
        # Non-free (hinge/weld) object bodies cannot be placed by hand_gaps; fall back to private start-state geometry.
        obj_entry = next((o for o in (get_static_meta_fast(ctx).get('objects') or ()) if str(o['id']) == str(obj_id)), None)
        if obj_entry is not None:
            o_bids = {int(b) for b in (obj_entry.get('body_ids') or [obj_entry['body_id']])}
            m = ctx.model
            o_gids = [
                int(g)
                for g in range(int(m.ngeom))
                if int(m.geom_bodyid[g]) in o_bids and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
            ]
            d_tmp = mujoco.MjData(m)
            init_st = getattr(ctx, '_initial_state', None)
            if init_st is not None:
                arr_st = np.asarray(init_st, dtype=np.float64).reshape(-1)
                if arr_st.size == int(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)):
                    mujoco.mj_setState(m, d_tmp, arr_st, mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_kinematics(m, d_tmp)
            for hg in sorted(side_geoms):
                best_d = math.inf
                for og in o_gids:
                    pair = orient_geom_pair_distance(m, d_tmp, int(hg), int(og), distmax=max(0.05, auto_contact_tol_m * 2.0))
                    if pair is not None and pair[0] < best_d:
                        best_d = float(pair[0])
                if math.isfinite(best_d) and best_d <= auto_contact_tol_m:
                    cid = geom_to_chain.get(int(hg), f'geom_{hg}')
                    prev = prox_by_chain.get(cid)
                    if prev is None or best_d < prev[0]:
                        prox_by_chain[cid] = (best_d, int(hg))
    if len(prox_by_chain) >= 2:
        ordered = sorted(prox_by_chain.values(), key=lambda pair: (pair[0], pair[1]))
        return [g for _, g in ordered]

    raise ValueError(
        f'Auto-discovery found fewer than 2 geoms on side {side!r} in contact with {obj_id!r} '
        f'(contact_frame={len(best_by_chain)}, within {auto_contact_tol_m * 1000:.1f}mm={len(prox_by_chain)}); '
        'pass explicit contact_geoms=[chain_id_or_geom_id, ...] or start from an engaged contact state.'
    )


def _solve_pad_ik_knot(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    root_qadr: int,
    root_vadr: int,
    qpos_idx: np.ndarray,
    dof_idx: np.ndarray,
    aids: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    dq_du: np.ndarray,
    q_offset: np.ndarray,
    contact_bodies: np.ndarray,
    local_offsets: np.ndarray,
    target_pts: np.ndarray,
    target_rots: list[Rotation],
    prior_p: np.ndarray,
    prior_r: Rotation,
    prior_q: np.ndarray,
    init_p: np.ndarray,
    init_r: Rotation,
    init_q: np.ndarray,
    prior_scale: tuple[float, float, float],
    pad_sigma_m: float,
    orient_sigma_rad: float,
    max_iters: int,
    step_damping: float = 0.8,
    self_pairs: tuple[Any, ...] | None = None,
) -> tuple[np.ndarray, Rotation, np.ndarray, np.ndarray]:
    """Damped least-squares whole-hand pad-space IK on private ``MjData`` with active-set limit projection."""
    n_k = int(contact_bodies.size)
    n_q = int(qpos_idx.size)
    n_var = 6 + n_q
    v_cols = np.concatenate([np.arange(root_vadr, root_vadr + 6, dtype=np.int64), dof_idx])

    p = init_p.copy()
    r = init_r
    q = np.clip(init_q.copy(), q_lo, q_hi)

    w_p = 1.0 / (float(prior_scale[0]) ** 2)
    w_r = 1.0 / (float(prior_scale[1]) ** 2)
    w_q = 1.0 / (float(prior_scale[2]) ** 2)
    w_pad = 1.0 / (float(pad_sigma_m) ** 2)
    w_ori = 1.0 / (float(orient_sigma_rad) ** 2)

    H_prior = np.zeros((n_var, n_var), dtype=np.float64)
    H_prior[0:3, 0:3] = np.eye(3) * w_p
    H_prior[3:6, 3:6] = np.eye(3) * w_r
    H_prior[6:, 6:] = np.eye(n_q) * w_q

    jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
    J_pts = np.zeros((n_k, 3, n_var), dtype=np.float64)

    for _ in range(max_iters):
        data.qpos[root_qadr : root_qadr + 3] = p
        data.qpos[root_qadr + 3 : root_qadr + 7] = _rot_to_quat_wxyz(r)
        data.qpos[qpos_idx] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

        H = H_prior.copy()
        b = np.zeros((n_var,), dtype=np.float64)
        b[0:3] = w_p * (prior_p - p)
        # MuJoCo mjJNT_FREE angular velocity columns (root_vadr+3:root_vadr+6) are BODY-LOCAL omega_body;
        # prior rotation residual must match body-local tangent coordinates: log(R^T * R_prior).
        b[3:6] = w_r * (r.inv() * prior_r).as_rotvec()
        b[6:] = w_q * (prior_q - q)

        for i in range(n_k):
            bid = int(contact_bodies[i])
            R_b = data.xmat[bid].reshape(3, 3)
            p_world = data.xpos[bid] + R_b @ local_offsets[i]
            mujoco.mj_jac(model, data, jacp, jacr, p_world, bid)
            Jp = jacp[:, v_cols]
            Jr = jacr[:, v_cols]
            J_pts[i] = Jp

            e_pos = target_pts[i] - p_world
            H += w_pad * (Jp.T @ Jp)
            b += w_pad * (Jp.T @ e_pos)

            e_ori = (target_rots[i] * Rotation.from_matrix(R_b).inv()).as_rotvec()
            H += w_ori * (Jr.T @ Jr)
            b += w_ori * (Jr.T @ e_ori)

        # Optional one-sided inter-chain self-clearance barrier using SSOT oriented geom-pair witnesses.
        # Strict inequality: activates ONLY when signed gap < clearance (never pulls separated chains closer).
        if self_pairs is not None:
            ga, gb, near, clr_m, sc_sig, gids, bids, gm, hull_cache = self_pairs
            br = data.xmat[bids].reshape(-1, 3, 3)
            data.geom_xpos[gids] = data.xpos[bids] + (br @ model.geom_pos[gids, :, None])[..., 0]
            data.geom_xmat[gids] = (br @ gm).reshape(-1, 9)
            mask = np.linalg.norm(data.geom_xpos[ga] - data.geom_xpos[gb], axis=1) < near
            w_clr = 1.0 / (float(sc_sig) ** 2)
            for ia, ib in zip(ga[mask], gb[mask]):
                pair = orient_geom_pair_distance(
                    model,
                    data,
                    int(ia),
                    int(ib),
                    float(clr_m) + 0.001,
                    hull_cache=hull_cache,
                )
                if pair is None or pair[3] is None:
                    continue
                gap, pt_a, pt_b, normal = pair
                if not math.isfinite(float(gap)) or float(gap) >= float(clr_m):
                    continue
                # orient_geom_pair_distance guarantees d(gap)/d(pt_a) = +normal, d(gap)/d(pt_b) = -normal.
                mujoco.mj_jac(model, data, jacp, None, pt_a, int(model.geom_bodyid[ia]))
                mujoco.mj_jac(model, data, jacr, None, pt_b, int(model.geom_bodyid[ib]))
                jgap = normal @ (jacp - jacr)[:, v_cols]
                H += w_clr * np.outer(jgap, jgap)
                b += w_clr * (float(clr_m) - float(gap)) * jgap

        # Solve with active-set bound enforcement so other DOFs compensate cleanly.
        du = np.linalg.solve(H, b)
        lo_step = q_lo - q
        hi_step = q_hi - q
        for _rep in range(4):
            dq = du[6:]
            viol = np.flatnonzero((dq < lo_step - 1e-12) | (dq > hi_step + 1e-12))
            if viol.size == 0:
                break
            H_c = H.copy()
            b_c = b.copy()
            clamped = np.clip(dq[viol], lo_step[viol], hi_step[viol])
            H_c[6 + viol, 6 + viol] += _DEFAULT_LIMIT_BARRIER_W
            b_c[6 + viol] += _DEFAULT_LIMIT_BARRIER_W * clamped
            du = np.linalg.solve(H_c, b_c)

        p = p + step_damping * du[0:3]
        # Body-local angular increment -> RIGHT-multiply on SO(3): R <- R * exp([dtheta_body]_x).
        r = r * Rotation.from_rotvec(step_damping * du[3:6])
        q = np.clip(q + step_damping * du[6:], q_lo, q_hi)
        if float(np.linalg.norm(du[0:3])) < 1e-5 and float(np.linalg.norm(du[3:])) < 1e-4:
            break

    # Final kinematics refresh so returned Jacobian matches solved (p, r, q)
    data.qpos[root_qadr : root_qadr + 3] = p
    data.qpos[root_qadr + 3 : root_qadr + 7] = _rot_to_quat_wxyz(r)
    data.qpos[qpos_idx] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    for i in range(n_k):
        bid = int(contact_bodies[i])
        R_b = data.xmat[bid].reshape(3, 3)
        p_world = data.xpos[bid] + R_b @ local_offsets[i]
        mujoco.mj_jac(model, data, jacp, jacr, p_world, bid)
        J_pts[i] = jacp[:, v_cols]

    # Convert solved joint angles q back to exact actuator targets via SSOT affine map
    u_ctrl = (q - q_offset) / dq_du
    return p, r, u_ctrl, J_pts


def plan_axial_gait(
    ctx: Any,
    kin_api: Any,
    cand: Any,
    side: str,
    obj_id: Any,
    strokes: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    axis_world: Sequence[float] | np.ndarray | None = None,
    contact_geoms: Sequence[int | str] | None = None,
    counter_side: str | None = None,
    counter_angle_gain: float = 0.0,
    normal_force_n: float = _DEFAULT_NORMAL_FORCE_N,
    tangential_force_n: float = 0.0,
    reset_normal_force_n: float = 0.0,
    open_margin_m: float = _DEFAULT_OPEN_MARGIN_M,
    axial_lift_m: float = 0.0,
    stroke_axial_relief_m: float = 0.0,
    unwind_fraction: float = 1.0,
    stroke_scale: float = 1.0,
    stroke_overrides: Mapping[int, Mapping[str, float]] | None = None,
    knot_stride: int = 4,
    ramp_s: float = _DEFAULT_RAMP_S,
    smooth_s: float = _DEFAULT_SMOOTH_S,
    lead_s: float = 0.0,
    compensate_damping: bool = True,
    prior_scale: Sequence[float] = _DEFAULT_PRIOR_SCALE,
    pad_sigma_m: float = _DEFAULT_PAD_SIGMA_M,
    orient_sigma_rad: float = _DEFAULT_ORIENT_SIGMA_RAD,
    auto_contact_tol_m: float = _DEFAULT_AUTO_CONTACT_TOL_M,
    max_iters: int = 6,
    exit_window_s: Sequence[float] | None = None,
    exit_open_m: float = 0.010,
    exit_lift_m: float = 0.012,
    pad_schedule: Mapping[str, Any] | None = None,
    self_clear_m: float | None = None,
    self_clear_sigma_m: float = _DEFAULT_SELF_CLEAR_SIGMA_M,
) -> Candidate:
    """Synthesize a multi-stroke axial-rotation + release/reposition gait Candidate (zero hidden rollouts).

    - Accepts either the dict returned by ``detect_rotation_strokes`` or a list of stroke dicts
      ``[{'start_s', 'end_s', 'arc_deg', 'reset_window_s'?}, ...]``.
    - Automatically discovers active contacting geoms on ``side`` touching ``obj_id`` when
      ``contact_geoms=None``, solves pad-space whole-hand IK on a private ``MjData`` with active-set
      joint-limit projection, applies exact ``J^T F`` normal + tangential preload, and optionally
      adds opposing counter-rotation on ``counter_side`` about ``axis_world``.
    - Optional ``self_clear_m`` adds a one-sided oriented-witness self-clearance IK barrier between
      collidable geoms on different chains of ``side`` (weighted by ``self_clear_sigma_m``).
    - Optional ``pad_schedule`` overrides any dense control-row channel (length ``N``):
      ``angle_deg``, ``open_m``, ``lift_m``, ``normal_n`` (>=0), ``tangent_n``, and/or ``offset_m``
      (shape ``(N, 3)`` world displacement from start contact centroid). Applied before optional
      ``exit_window_s`` so custom multi-stroke schedules compose cleanly with smooth end release.
    """
    oid = str(obj_id)
    side_s = str(side)
    cand_obj, dense = _extract_cand_and_dense(cand)
    m = ctx.model

    # Validate scalar params
    nf_default = _require_finite_float_not_bool('normal_force_n', normal_force_n, min_val=0.0)
    tf_default = _require_finite_float_not_bool('tangential_force_n', tangential_force_n, min_val=0.0)
    rnf_default = _require_finite_float_not_bool('reset_normal_force_n', reset_normal_force_n, min_val=0.0)
    open_m_def = _require_finite_float_not_bool('open_margin_m', open_margin_m, min_val=0.0)
    lift_m_def = _require_finite_float_not_bool('axial_lift_m', axial_lift_m)
    relief_m_def = _require_finite_float_not_bool('stroke_axial_relief_m', stroke_axial_relief_m)
    unwind_frac = _require_finite_float_not_bool('unwind_fraction', unwind_fraction, min_val=0.0, max_val=1.5)
    s_scale = _require_finite_float_not_bool('stroke_scale', stroke_scale, min_val=0.0)
    c_gain = _require_finite_float_not_bool('counter_angle_gain', counter_angle_gain)
    k_stride = _require_int_not_bool('knot_stride', knot_stride, min_val=1)
    r_s = _require_finite_float_not_bool('ramp_s', ramp_s, min_val=0.0)
    sm_s = _require_finite_float_not_bool('smooth_s', smooth_s, min_val=0.0)
    l_s = _require_finite_float_not_bool('lead_s', lead_s, min_val=0.0)
    comp_damp = _require_bool('compensate_damping', compensate_damping)
    ps_arr = _require_float_sequence('prior_scale', prior_scale)
    if ps_arr.size != 3 or bool(np.any(ps_arr <= 0.0)):
        raise ValueError(f'prior_scale must be 3 positive floats (pos_m, rot_rad, joint_rad), got {prior_scale!r}')
    ps_tuple = (float(ps_arr[0]), float(ps_arr[1]), float(ps_arr[2]))
    p_sig = _require_finite_float_not_bool('pad_sigma_m', pad_sigma_m, min_val=0.0, strict_min=True)
    o_sig = _require_finite_float_not_bool('orient_sigma_rad', orient_sigma_rad, min_val=0.0, strict_min=True)
    tol_m = _require_finite_float_not_bool('auto_contact_tol_m', auto_contact_tol_m, min_val=0.0)
    n_iters = _require_int_not_bool('max_iters', max_iters, min_val=1)

    # Parse strokes & axis_world
    inferred_axis = None
    if isinstance(strokes, Mapping):
        if strokes.get('axis_world') is not None:
            inferred_axis = strokes['axis_world']
        stroke_list = list(strokes.get('strokes') or ())
    else:
        stroke_list = list(strokes)
    if not stroke_list:
        raise ValueError('plan_axial_gait requires at least one stroke')

    if axis_world is not None:
        ax = _unit_axis3('axis_world', axis_world)
    elif inferred_axis is not None:
        ax = _unit_axis3('strokes.axis_world', inferred_axis)
    else:
        det = detect_rotation_strokes(ctx, kin_api, oid)
        ax = _unit_axis3('inferred_axis_world', det['axis_world'])

    hand_order = [str(x) for x in dense['hand_order']]
    if side_s not in hand_order:
        raise ValueError(f'Unknown side {side_s!r}; available={hand_order}')
    h_idx = hand_order.index(side_s)

    c_idx: int | None = None
    if counter_side is not None:
        cs = str(counter_side)
        if cs == side_s:
            raise ValueError('counter_side must differ from side')
        if cs not in hand_order:
            raise ValueError(f'Unknown counter_side {cs!r}; available={hand_order}')
        c_idx = hand_order.index(cs)

    T_ref = np.asarray(dense['reference_time_s'][:-1], dtype=np.float64)
    n_ctrl = int(T_ref.size)
    if n_ctrl < 2:
        raise ValueError(f'Candidate control horizon too short ({n_ctrl} steps)')
    dt_med = float(np.median(np.diff(T_ref)))
    # Physical simulation clock for velocity-damping differentiation (honors 2x/non-uniform retimed candidates; R3-P1-1)
    T_act_raw = dense.get('actual_time_s')
    if T_act_raw is not None:
        T_act_arr = np.asarray(T_act_raw[:-1], dtype=np.float64)
        if T_act_arr.shape == (n_ctrl,) and bool(np.all(np.isfinite(T_act_arr))) and bool(np.all(np.diff(T_act_arr) > 0.0)):
            T_act = T_act_arr
        else:
            T_act = T_ref
    else:
        T_act = T_ref

    P_base = np.asarray(dense['wrist_position_world_m'], dtype=np.float64)
    Q_base = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64)
    U_base = np.asarray(dense['actuator_target'], dtype=np.float64)

    # Resolve hand kinematics & affine servo map (SSOT)
    root_bid, root_jnt, _all_gids, aids, joints = _resolve_hand_kinematics(m, kin_api.chains, side_s, None)
    root_qadr = int(m.jnt_qposadr[root_jnt])
    root_vadr = int(m.jnt_dofadr[root_jnt])
    qpos_idx = np.asarray(m.jnt_qposadr[joints], dtype=np.int64)
    dof_idx = np.asarray(m.jnt_dofadr[joints], dtype=np.int64)
    smap = resolve_affine_position_servo_map(m, aids, joints, 'plan_axial_gait')
    dq_du = np.asarray(smap['dq_du'], dtype=np.float64)
    q_offset = np.asarray(smap['q_offset'], dtype=np.float64)
    kp = np.asarray(smap['kp'], dtype=np.float64)
    b0 = np.asarray(smap['b0'], dtype=np.float64)
    b1 = np.asarray(smap['b1'], dtype=np.float64)
    b2 = np.asarray(m.actuator_biasprm[aids, 2], dtype=np.float64)
    gear = np.asarray(smap['gear'], dtype=np.float64)
    f_lim = np.asarray(m.actuator_forcelimited[aids], dtype=bool)
    f_lo = np.asarray(m.actuator_forcerange[aids, 0], dtype=np.float64)
    f_hi = np.asarray(m.actuator_forcerange[aids, 1], dtype=np.float64)
    if bool(np.any(kp <= 0.0)):
        raise ValueError(f'Non-positive actuator stiffness kp encountered on side {side_s!r}')

    # Exact joint angle bounds from jnt_range intersected with actuator_ctrlrange
    q_lo = np.full(joints.size, -math.inf, dtype=np.float64)
    q_hi = np.full(joints.size, math.inf, dtype=np.float64)
    for k_i, (jid, aid) in enumerate(zip(joints.tolist(), aids.tolist())):
        if bool(m.jnt_limited[jid]):
            q_lo[k_i] = max(q_lo[k_i], float(m.jnt_range[jid, 0]))
            q_hi[k_i] = min(q_hi[k_i], float(m.jnt_range[jid, 1]))
        if bool(m.actuator_ctrllimited[aid]):
            u0_lim, u1_lim = float(m.actuator_ctrlrange[aid, 0]), float(m.actuator_ctrlrange[aid, 1])
            qa, qb = dq_du[k_i] * u0_lim + q_offset[k_i], dq_du[k_i] * u1_lim + q_offset[k_i]
            q_lo[k_i] = max(q_lo[k_i], min(qa, qb))
            q_hi[k_i] = min(q_hi[k_i], max(qa, qb))
    q_lo = np.where(np.isfinite(q_lo), q_lo, -2.0 * math.pi)
    q_hi = np.where(np.isfinite(q_hi), q_hi, 2.0 * math.pi)

    # Resolve object body(ies) & reference track (including time-varying object translation!)
    obj_entry = next((o for o in (get_static_meta_fast(ctx).get('objects') or ()) if str(o['id']) == oid), None)
    if obj_entry is None:
        raise ValueError(f'Unknown obj_id {oid!r}')
    obj_bid = int(obj_entry['body_id'])
    obj_body_ids = {int(b) for b in (obj_entry.get('body_ids') or [obj_bid])}
    obj_tr = kin_api.object_reference_track(oid)
    tr_times = np.asarray(obj_tr['times_s'], dtype=np.float64).reshape(-1)
    tr_pos = np.asarray(obj_tr['pos_world_m'], dtype=np.float64)
    tr_quat = np.asarray(obj_tr['quat_wxyz'], dtype=np.float64)
    i0_ref = int(np.argmin(np.abs(tr_times - float(T_ref[0]))))
    obj_pose_start = np.concatenate([
        np.asarray(tr_pos[i0_ref], dtype=np.float64),
        np.asarray(tr_quat[i0_ref], dtype=np.float64),
    ])
    obj_pos_full, obj_quat_full = _interp_pose_track(tr_times, tr_pos, tr_quat, T_ref)
    obj_rot_full = _quat_wxyz_to_rot(obj_quat_full)
    obj_pos0 = obj_pos_full[0].copy()
    obj_rot0 = obj_rot_full[0]

    # Seed private MjData from ctx's start state (read-only) BEFORE contact discovery so proximity
    # fallback queries the actual physical start pose (init_p0, init_r0, init_q0) rather than a jumped P_base[0].
    d_priv = mujoco.MjData(m)
    has_init_state = False
    init_state = getattr(ctx, '_initial_state', None)
    if init_state is not None:
        int_sz = int(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
        arr_st = np.asarray(init_state, dtype=np.float64).reshape(-1)
        if arr_st.size == int_sz:
            mujoco.mj_setState(m, d_priv, arr_st, mujoco.mjtState.mjSTATE_INTEGRATION)
            has_init_state = True
    if not has_init_state:
        # Place free object and hand from start command
        obj_jnt = int(m.body_jntadr[obj_bid])
        if obj_jnt >= 0 and int(m.jnt_type[obj_jnt]) == int(mujoco.mjtJoint.mjJNT_FREE):
            oq = int(m.jnt_qposadr[obj_jnt])
            d_priv.qpos[oq : oq + 3] = obj_pose_start[:3]
            d_priv.qpos[oq + 3 : oq + 7] = obj_pose_start[3:7]
        d_priv.qpos[root_qadr : root_qadr + 3] = P_base[0, h_idx]
        d_priv.qpos[root_qadr + 3 : root_qadr + 7] = quat_normalize_wxyz(Q_base[0, h_idx])
        d_priv.qpos[qpos_idx] = np.clip(U_base[0, aids] * dq_du + q_offset, q_lo, q_hi)
    if pad_schedule is not None or self_clear_m is not None:
        # Refresh explicit geom transforms for witness-driven self-clearance / schedule mode.
        mujoco.mj_fwdPosition(m, d_priv)
    else:
        mujoco.mj_kinematics(m, d_priv)
        mujoco.mj_comPos(m, d_priv)
    # Exact physical start pose matching p0_world / local_offsets on d_priv
    init_p0 = np.asarray(d_priv.xpos[root_bid], dtype=np.float64).copy()
    init_r0 = Rotation.from_matrix(d_priv.xmat[root_bid].reshape(3, 3))
    init_q0 = np.clip(np.asarray(d_priv.qpos[qpos_idx], dtype=np.float64).copy(), q_lo, q_hi)
    init_u0_full = U_base[0].copy()
    init_u0_full[aids] = (init_q0 - q_offset) / dq_du
    # Keep hand and object in the exact same d_priv physical coordinate frame during contact discovery (R3-P1-3).
    if has_init_state:
        init_obj_pose0 = np.concatenate([
            np.asarray(d_priv.xpos[obj_bid], dtype=np.float64),
            quat_normalize_wxyz(np.asarray(d_priv.xquat[obj_bid], dtype=np.float64).reshape(1, 4))[0],
        ])
    else:
        init_obj_pose0 = obj_pose_start

    # Discover >=2 contacting geoms on side touching obj_id at the true physical start pose
    sel_gids = _discover_contact_geoms_for_side(
        ctx,
        kin_api,
        side_s,
        oid,
        init_p0,
        _rot_to_quat_wxyz(init_r0),
        init_u0_full,
        init_obj_pose0,
        contact_geoms=contact_geoms,
        auto_contact_tol_m=tol_m,
    )
    n_k = len(sel_gids)

    obj_gids = [
        int(g)
        for g in range(int(m.ngeom))
        if int(m.geom_bodyid[g]) in obj_body_ids and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
    ]
    if not obj_gids:
        raise ValueError(f'Object {oid!r} has no collision geoms')

    contact_bodies = np.asarray([int(m.geom_bodyid[g]) for g in sel_gids], dtype=np.int64)
    p0_world = np.zeros((n_k, 3), dtype=np.float64)
    n0_inward = np.zeros((n_k, 3), dtype=np.float64)
    local_offsets = np.zeros((n_k, 3), dtype=np.float64)
    body_rots_0: list[Rotation] = []

    for i, hg in enumerate(sel_gids):
        best_dist = math.inf
        best_p_hand = None
        best_n_in = None
        for og in obj_gids:
            pair = orient_geom_pair_distance(m, d_priv, int(hg), int(og), distmax=1.0)
            if pair is None:
                continue
            dist, p_h, p_o, n_obj_to_hand = pair
            if dist < best_dist:
                best_dist = dist
                best_p_hand = p_h
                if n_obj_to_hand is not None and bool(np.all(np.isfinite(n_obj_to_hand))):
                    # orient_geom_pair_distance returns unit normal from obj (gb) -> hand (ga);
                    # inward force applied BY hand ON object points in the opposite direction.
                    best_n_in = -np.asarray(n_obj_to_hand, dtype=np.float64)
                else:
                    diff = p_o - p_h
                    dn = float(np.linalg.norm(diff))
                    if dn > 1e-8:
                        best_n_in = (diff / dn) if dist >= 0.0 else (-diff / dn)
                    else:
                        # Fallback toward object body center
                        c_dir = d_priv.xpos[obj_bid] - p_h
                        cn = float(np.linalg.norm(c_dir))
                        best_n_in = (c_dir / cn) if cn > 1e-8 else np.zeros(3)
        if best_p_hand is None or best_n_in is None or not bool(np.all(np.isfinite(best_p_hand))):
            raise ValueError(f'Failed to compute initial contact geometry for geom {hg} against {oid!r}')
        bid = int(contact_bodies[i])
        R_b0 = d_priv.xmat[bid].reshape(3, 3)
        p0_world[i] = best_p_hand
        n0_inward[i] = best_n_in
        local_offsets[i] = R_b0.T @ (best_p_hand - d_priv.xpos[bid])
        body_rots_0.append(Rotation.from_matrix(R_b0))

    # Build centroid and per-contact radial/axial geometry relative to axis_world
    centroid0 = np.mean(p0_world, axis=0)
    rel0 = p0_world - centroid0[None, :]
    axial0 = rel0 @ ax  # [n_k]
    rad_vec0 = rel0 - np.outer(axial0, ax)  # [n_k, 3]
    rad_len0 = np.linalg.norm(rad_vec0, axis=1)  # [n_k]
    rad_unit0 = np.zeros_like(rad_vec0)
    for i in range(n_k):
        if rad_len0[i] > 1e-6:
            rad_unit0[i] = rad_vec0[i] / rad_len0[i]
        else:
            # Degenerate zero-radius contact: use negative inward normal projected perpendicular to axis
            perp = -n0_inward[i] + float(np.dot(n0_inward[i], ax)) * ax
            pn = float(np.linalg.norm(perp))
            rad_unit0[i] = (perp / pn) if pn > 1e-6 else np.array([1.0, 0.0, 0.0])

    # Exact SE(3) rigid-body tracking of contact centroid: cancels arbitrary body-origin lever-arm orbit
    # on off-axis meshes while preserving 100% of true object translation.
    c_local = obj_rot0.inv().apply(centroid0 - obj_pos0)
    centroid_full = obj_pos_full + obj_rot_full.apply(c_local)

    # Build decimated knot grid (always includes first and last control step)
    knot_ids = np.arange(0, n_ctrl, k_stride, dtype=np.int64)
    if knot_ids[-1] != n_ctrl - 1:
        knot_ids = np.append(knot_ids, n_ctrl - 1)
    t_k = T_ref[knot_ids]
    centroid_k = centroid_full[knot_ids]
    n_knots = int(t_k.size)

    # Time-varying gait parameters across knots (construct un-ramped non-negative load first, then multiply by ramp_on!)
    ramp_on = _quintic_ramp((t_k - float(T_ref[0])) / max(r_s, 1e-4)) if r_s > 0.0 else np.ones(n_knots)
    angle_deg_k = np.zeros(n_knots, dtype=np.float64)
    open_m_k = np.zeros(n_knots, dtype=np.float64)
    lift_m_k = np.zeros(n_knots, dtype=np.float64)
    raw_force_n_k = np.full(n_knots, nf_default, dtype=np.float64)
    tang_n_k = np.zeros(n_knots, dtype=np.float64)
    counter_deg_full = np.zeros(n_ctrl, dtype=np.float64)

    heading_deg = 0.0
    cur_load = nf_default
    if stroke_overrides is not None and not isinstance(stroke_overrides, Mapping):
        raise TypeError(f'stroke_overrides must be a mapping or None, got {type(stroke_overrides).__name__}')
    ov_map = stroke_overrides if isinstance(stroke_overrides, Mapping) else {}
    _valid_ov_keys = frozenset({
        'arc_deg', 'normal_force_n', 'tangential_force_n',
        'open_margin_m', 'axial_lift_m', 'stroke_axial_relief_m',
        'unwind_deg', 'counter_angle_deg',
    })
    # Validate ALL keys of stroke_overrides upfront so string/out-of-range keys are never silently ignored (R2-P2-4).
    for raw_k, raw_v in ov_map.items():
        if isinstance(raw_k, (bool, np.bool_)) or not isinstance(raw_k, (int, np.integer)):
            raise ValueError(f'stroke_overrides keys must be integer stroke indices, got {raw_k!r}')
        ik = int(raw_k)
        if ik < 0 or ik >= len(stroke_list):
            raise ValueError(f'stroke_overrides slot {ik} out of range [0, {len(stroke_list) - 1}]')
        if not isinstance(raw_v, Mapping):
            raise TypeError(f'stroke_overrides[{ik}] must be a mapping, got {type(raw_v).__name__}')
        unk = set(raw_v.keys()) - _valid_ov_keys
        if unk:
            raise ValueError(f'stroke_overrides[{ik}] contains unsupported keys {sorted(unk)}')

    for s_idx, st in enumerate(stroke_list):
        if not isinstance(st, Mapping):
            raise ValueError(f'strokes[{s_idx}] must be a mapping')
        st_start = _require_finite_float_not_bool(f'strokes[{s_idx}].start_s', st['start_s'])
        st_end = _require_finite_float_not_bool(f'strokes[{s_idx}].end_s', st['end_s'])
        if st_end <= st_start:
            raise ValueError(f'strokes[{s_idx}] must satisfy end_s > start_s, got ({st_start}, {st_end})')
        st_arc = _require_finite_float_not_bool(f'strokes[{s_idx}].arc_deg', st['arc_deg'])

        ov = ov_map.get(s_idx) or {}
        eff_arc = (
            _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].arc_deg', ov['arc_deg'])
            if 'arc_deg' in ov
            else (s_scale * st_arc)
        )
        eff_nf = (
            _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].normal_force_n', ov['normal_force_n'], min_val=0.0)
            if 'normal_force_n' in ov
            else nf_default
        )
        eff_tf = (
            _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].tangential_force_n', ov['tangential_force_n'], min_val=0.0)
            if 'tangential_force_n' in ov
            else tf_default
        )
        eff_open = (
            _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].open_margin_m', ov['open_margin_m'], min_val=0.0)
            if 'open_margin_m' in ov
            else open_m_def
        )
        eff_lift = (
            _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].axial_lift_m', ov['axial_lift_m'])
            if 'axial_lift_m' in ov
            else lift_m_def
        )
        eff_relief = (
            _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].stroke_axial_relief_m', ov['stroke_axial_relief_m'])
            if 'stroke_axial_relief_m' in ov
            else relief_m_def
        )

        # Optional inter-stroke reset / reposition window before strokes[s_idx]
        rw = st.get('reset_window_s')
        if s_idx > 0 and rw is not None:
            rw_arr = _require_float_sequence(f'strokes[{s_idx}].reset_window_s', rw)
            if rw_arr.size != 2 or float(rw_arr[1]) <= float(rw_arr[0]):
                raise ValueError(f'Invalid reset_window_s on stroke {s_idx}: {rw!r}')
            r0_raw = float(rw_arr[0]) - l_s
            r1_raw = float(rw_arr[1]) - l_s
            r0 = max(float(T_ref[0]), r0_raw)
            if r1_raw <= r0 + 1e-3:
                raise ValueError(
                    f'lead_s={l_s:.4f}s collapses reset_window_s {rw!r} on stroke {s_idx} past horizon start {float(T_ref[0]):.4f}s'
                )
            r1 = r1_raw
            r_span = r1 - r0
            u_r = (t_k - r0) / r_span
            # Open over first 30%, unwind over central 60%, close over last 30%
            op = _quintic_ramp(u_r / 0.30)
            cl = _quintic_ramp((u_r - 0.70) / 0.30)
            gap_w = op - cl
            undo_w = _quintic_ramp((u_r - 0.15) / 0.70)
            unwind_deg = (
                _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].unwind_deg', ov['unwind_deg'])
                if 'unwind_deg' in ov
                else (-unwind_frac * heading_deg)
            )
            heading_deg += unwind_deg
            angle_deg_k += unwind_deg * undo_w
            open_m_k += eff_open * gap_w
            lift_m_k += eff_lift * gap_w
            raw_force_n_k += (rnf_default - cur_load) * gap_w + (eff_nf - cur_load) * cl
            cur_load = eff_nf
        elif s_idx == 0:
            raw_force_n_k[:] = eff_nf
            cur_load = eff_nf
        elif eff_nf != cur_load:
            # Smoothly transition normal_force_n at stroke onset even when reset_window_s is omitted (P1-2).
            eff_st_pre = max(float(T_ref[0]), st_start - l_s)
            tr_w = _quintic_ramp((t_k - (eff_st_pre - 0.04)) / 0.08)
            raw_force_n_k += (eff_nf - cur_load) * tr_w
            cur_load = eff_nf

        # Active rotation stroke (shifted forward by optional phase lead_s while rejecting collapsed windows; R3-P2-2)
        eff_st_start = max(float(T_ref[0]), st_start - l_s)
        eff_st_end = st_end - l_s
        if eff_st_end <= eff_st_start + 1e-3:
            raise ValueError(
                f'lead_s={l_s:.4f}s collapses stroke {s_idx} ({st_start:.4f}, {st_end:.4f}) past horizon start {float(T_ref[0]):.4f}s'
            )
        st_dur = eff_st_end - eff_st_start
        turn_k = _quintic_ramp((t_k - eff_st_start) / st_dur)
        heading_deg += eff_arc
        angle_deg_k += eff_arc * turn_k
        bell_k = 4.0 * turn_k * (1.0 - turn_k)
        sgn_dir = 1.0 if eff_arc >= 0.0 else -1.0
        tang_n_k += sgn_dir * eff_tf * bell_k
        if eff_relief != 0.0:
            lift_m_k += eff_relief * bell_k

        if c_idx is not None and (c_gain != 0.0 or 'counter_angle_deg' in ov):
            c_deg = (
                _require_finite_float_not_bool(f'stroke_overrides[{s_idx}].counter_angle_deg', ov['counter_angle_deg'])
                if 'counter_angle_deg' in ov
                else (-c_gain * eff_arc)
            )
            turn_full = _quintic_ramp((T_ref - eff_st_start) / st_dur)
            counter_deg_full += c_deg * turn_full

    force_n_k = np.maximum(0.0, raw_force_n_k) * ramp_on

    # Optional terminal exit / release window (opens, lifts, and unloads smoothly through the end without snapping back!)
    # Validate & apply optional dense pad_schedule BEFORE exit_window_s so explicit end-release composes cleanly.
    if pad_schedule is not None:
        if not isinstance(pad_schedule, Mapping):
            raise TypeError(f'pad_schedule must be a mapping of channel names to dense arrays, got {type(pad_schedule).__name__}')
        chan_targets = {
            'angle_deg': angle_deg_k,
            'open_m': open_m_k,
            'lift_m': lift_m_k,
            'normal_n': force_n_k,
            'tangent_n': tang_n_k,
        }
        for channel, raw_arr in pad_schedule.items():
            seq = _as_float_array(f'pad_schedule[{channel!r}]', raw_arr)
            if not bool(np.all(np.isfinite(seq))):
                raise ValueError(f'pad_schedule[{channel!r}] contains non-finite values')
            if channel == 'normal_n' and bool(np.any(seq < 0.0)):
                raise ValueError('pad_schedule["normal_n"] must be non-negative')
            if channel == 'offset_m':
                if seq.ndim != 2 or seq.shape != (n_ctrl, 3):
                    raise ValueError(
                        f'pad_schedule["offset_m"] must have shape ({n_ctrl}, 3), got {seq.shape}'
                    )
                centroid_full = centroid0[None, :] + seq
                centroid_k = centroid_full[knot_ids]
            elif channel in chan_targets:
                if seq.ndim != 1 or seq.shape != (n_ctrl,):
                    raise ValueError(
                        f'pad_schedule[{channel!r}] must have 1D shape ({n_ctrl},), got {seq.shape}'
                    )
                chan_targets[channel][:] = seq[knot_ids]
            else:
                raise ValueError(
                    f'Unknown pad_schedule channel {channel!r}; expected one of '
                    f'{sorted((*chan_targets.keys(), "offset_m"))}'
                )

    if exit_window_s is not None:
        ew = _require_float_sequence('exit_window_s', exit_window_s)
        if ew.size != 2 or float(ew[1]) <= float(ew[0]):
            raise ValueError(f'exit_window_s must be (t0, t1) with t1 > t0, got {exit_window_s!r}')
        e0 = max(float(T_ref[0]), float(ew[0]) - l_s)
        e1 = float(ew[1]) - l_s
        if e1 <= e0 + 1e-3:
            raise ValueError(
                f'lead_s={l_s:.4f}s collapses exit_window_s {exit_window_s!r} past horizon start {float(T_ref[0]):.4f}s'
            )
        e_dur = e1 - e0
        e_open = _require_finite_float_not_bool('exit_open_m', exit_open_m, min_val=0.0)
        e_lift = _require_finite_float_not_bool('exit_lift_m', exit_lift_m)
        ek = _quintic_ramp((t_k - e0) / e_dur)
        open_m_k += e_open * ek
        lift_m_k += e_lift * ek
        force_n_k *= 1.0 - ek
        tang_n_k *= 1.0 - ek

    # Always validate self_clear_sigma_m (fail closed even if self_clear_m is None).
    sc_sig = _require_finite_float_not_bool('self_clear_sigma_m', self_clear_sigma_m, min_val=0.0, strict_min=True)
    # Precompute deduplicated inter-chain collidable geom pairs for optional one-sided self-clearance IK barrier.
    self_pairs_spec: tuple[Any, ...] | None = None
    if self_clear_m is not None:
        clr_val = _require_finite_float_not_bool('self_clear_m', self_clear_m, min_val=0.0)
        chain_geom_sets = [
            [int(g) for g in ch['geom_ids']]
            for ch in kin_api.chains
            if ch['side'] == side_s and len(ch['geom_ids']) > 0
        ]
        seen_pairs: set[tuple[int, int]] = set()
        pair_ij: list[tuple[int, int]] = []
        for i_c, gset_a in enumerate(chain_geom_sets):
            for gset_b in chain_geom_sets[:i_c]:
                for a in gset_a:
                    for b in gset_b:
                        if a == b or int(m.geom_bodyid[a]) == int(m.geom_bodyid[b]):
                            continue
                        if not (
                            (int(m.geom_contype[a]) & int(m.geom_conaffinity[b]))
                            or (int(m.geom_contype[b]) & int(m.geom_conaffinity[a]))
                        ):
                            continue
                        pk = (a, b) if a < b else (b, a)
                        if pk not in seen_pairs:
                            seen_pairs.add(pk)
                            pair_ij.append(pk)
        if pair_ij:
            ga_arr, gb_arr = np.asarray(pair_ij, dtype=np.int64).T
            uniq_gids = np.unique(np.asarray(pair_ij, dtype=np.int64))
            self_pairs_spec = (
                ga_arr,
                gb_arr,
                m.geom_rbound[ga_arr] + m.geom_rbound[gb_arr] + clr_val + 0.001,
                clr_val,
                sc_sig,
                uniq_gids,
                np.asarray(m.geom_bodyid[uniq_gids], dtype=np.int64),
                _quat_wxyz_to_rot(m.geom_quat[uniq_gids]).as_matrix(),
                getattr(kin_api, '_hull_cache', None),
            )

    # Solve whole-hand pad IK sequentially across knots (warm-started from physical start pose on d_priv)
    p_solved = np.zeros((n_knots, 3), dtype=np.float64)
    q_solved_rot = np.zeros((n_knots, 4), dtype=np.float64)
    q_joint_solved = np.zeros((n_knots, aids.size), dtype=np.float64)
    du_preload_k = np.zeros((n_knots, aids.size), dtype=np.float64)

    cur_p = init_p0.copy()
    cur_r = init_r0
    cur_q = init_q0.copy()

    for ki in range(n_knots):
        row_i = int(knot_ids[ki])
        ang_rad = math.radians(float(angle_deg_k[ki]))
        R_twist = Rotation.from_rotvec(ang_rad * ax)

        # Target contact points & body orientations in world frame
        tgt_pts = np.zeros((n_k, 3), dtype=np.float64)
        tgt_rots: list[Rotation] = []
        f_world = np.zeros((n_k, 3), dtype=np.float64)
        for i in range(n_k):
            r_rot = R_twist.apply(rad_unit0[i])
            rad_cur = rad_len0[i] + float(open_m_k[ki])
            tgt_pts[i] = centroid_k[ki] + rad_cur * r_rot + (axial0[i] + float(lift_m_k[ki])) * ax
            tgt_rots.append(R_twist * body_rots_0[i])
            # Pure radial inward clamping force perpendicular to axis_world (prevents spurious axial jamming on beveled rims)
            # plus right-hand tangential torque drive along ax x r_rot.
            n_in_cur = -r_rot
            t_cur = np.cross(ax, r_rot)
            tn = float(np.linalg.norm(t_cur))
            t_cur = (t_cur / tn) if tn > 1e-8 else np.zeros(3)
            f_world[i] = float(force_n_k[ki]) * n_in_cur + float(tang_n_k[ki]) * t_cur

        r_base_i = _quat_wxyz_to_rot(Q_base[row_i, h_idx])
        q_base_i = np.clip(U_base[row_i, aids] * dq_du + q_offset, q_lo, q_hi)
        w_pr = float(ramp_on[ki])
        prior_p = init_p0 + w_pr * (P_base[row_i, h_idx] - init_p0)
        prior_r = init_r0 * Rotation.from_rotvec(w_pr * (init_r0.inv() * r_base_i).as_rotvec())
        prior_q = init_q0 + w_pr * (q_base_i - init_q0)

        sol_p, sol_r, sol_u, J_pts = _solve_pad_ik_knot(
            m,
            d_priv,
            root_qadr=root_qadr,
            root_vadr=root_vadr,
            qpos_idx=qpos_idx,
            dof_idx=dof_idx,
            aids=aids,
            q_lo=q_lo,
            q_hi=q_hi,
            dq_du=dq_du,
            q_offset=q_offset,
            contact_bodies=contact_bodies,
            local_offsets=local_offsets,
            target_pts=tgt_pts,
            target_rots=tgt_rots,
            prior_p=prior_p,
            prior_r=prior_r,
            prior_q=prior_q,
            init_p=cur_p,
            init_r=cur_r,
            init_q=cur_q,
            prior_scale=ps_tuple,
            pad_sigma_m=p_sig,
            orient_sigma_rad=o_sig,
            max_iters=n_iters,
            self_pairs=self_pairs_spec,
        )
        # Apply exact J_q^T F_world preload via SSOT affine position-servo equation (matches _kin_hand_geom.py):
        # kp * u_cmd + b0 + b1 * (gear * q_sol) + b2 * (gear * qdot_sol) = clamp(tau_q / gear, actuator_forcerange)
        q_sol = np.clip(sol_u * dq_du + q_offset, q_lo, q_hi)
        tau_q = np.zeros(aids.size, dtype=np.float64)
        for i in range(n_k):
            tau_q += J_pts[i, :, 6:].T @ f_world[i]
        f_act_req = tau_q / gear
        f_act_eff = np.where(f_lim, np.clip(f_act_req, f_lo, f_hi), f_act_req)
        du_preload = f_act_eff / kp

        p_solved[ki] = sol_p
        q_solved_rot[ki] = _rot_to_quat_wxyz(sol_r)
        q_joint_solved[ki] = q_sol
        du_preload_k[ki] = du_preload

        cur_p = sol_p
        cur_r = sol_r
        cur_q = q_sol

    # Interpolate knot trajectory onto full control grid T_ref
    q_solved_rot = quat_hemisphere_align(q_solved_rot)
    if n_knots >= 2:
        P_full_h = CubicSpline(t_k, p_solved, axis=0, bc_type='clamped')(T_ref)
        Q_joint_full_a = CubicSpline(t_k, q_joint_solved, axis=0, bc_type='clamped')(T_ref)
        du_preload_full = np.column_stack([np.interp(T_ref, t_k, du_preload_k[:, j]) for j in range(aids.size)])
        # Geodesic SLERP across knot intervals
        rot_k = _quat_wxyz_to_rot(q_solved_rot)
        Q_full_h = np.zeros((n_ctrl, 4), dtype=np.float64)
        seg_idx = np.clip(np.searchsorted(t_k, T_ref, side='right') - 1, 0, n_knots - 2)
        for s_i in range(n_knots - 1):
            mask = seg_idx == s_i
            if not bool(np.any(mask)):
                continue
            denom = max(float(t_k[s_i + 1] - t_k[s_i]), 1e-9)
            alpha = np.clip((T_ref[mask] - float(t_k[s_i])) / denom, 0.0, 1.0)
            rv = (rot_k[s_i].inv() * rot_k[s_i + 1]).as_rotvec()
            rots_interp = rot_k[s_i] * Rotation.from_rotvec(alpha[:, None] * rv[None, :])
            Q_full_h[mask] = _rot_to_quat_wxyz(rots_interp)
    else:
        P_full_h = np.repeat(p_solved, n_ctrl, axis=0)
        Q_joint_full_a = np.repeat(q_joint_solved, n_ctrl, axis=0)
        du_preload_full = np.repeat(du_preload_k, n_ctrl, axis=0)
        Q_full_h = np.repeat(q_solved_rot, n_ctrl, axis=0)

    # Optional temporal smoothing on kinematic trajectory (before analytical damping differentiation)
    if sm_s > 0.0 and dt_med > 0.0 and n_ctrl >= 3:
        sig = sm_s / dt_med
        P_full_h = gaussian_filter1d(P_full_h, sigma=sig, axis=0, mode='nearest')
        Q_joint_full_a = gaussian_filter1d(Q_joint_full_a, sigma=sig, axis=0, mode='nearest')
        du_preload_full = gaussian_filter1d(du_preload_full, sigma=sig, axis=0, mode='nearest')

    Q_joint_full_a = np.clip(Q_joint_full_a, q_lo[None, :], q_hi[None, :])
    u_kin_full = (-b0[None, :] - b1[None, :] * (gear[None, :] * Q_joint_full_a)) / kp[None, :]
    if comp_damp and bool(np.any(b2 != 0.0)) and n_ctrl >= 2:
        # Differentiate strictly with respect to physical simulation clock actual_time_s (R3-P1-1).
        qdot_full = np.gradient(Q_joint_full_a, T_act, axis=0)
        du_damp_full = -(b2[None, :] * gear[None, :] * qdot_full) / kp[None, :]
    else:
        du_damp_full = 0.0
    U_full_a = u_kin_full + du_damp_full + du_preload_full
    for k_i, aid in enumerate(aids.tolist()):
        if bool(m.actuator_ctrllimited[aid]):
            U_full_a[:, k_i] = np.clip(
                U_full_a[:, k_i],
                float(m.actuator_ctrlrange[aid, 0]),
                float(m.actuator_ctrlrange[aid, 1]),
            )

    # Assemble mutated dense commands with smooth entry blend.
    # Independently validate P, Q, and U start anchors against physical start pose (init_p0, init_r0, init_u0)
    # so an uninitialized mocap_quat or zero ctrl on t=0 scenes can NEVER slam orientation/fingers (R3-P1-2).
    mut = _copy_mutable_dense(dense)
    P_out = mut['wrist_position_world_m'].astype(np.float64, copy=True)
    Q_out = mut['wrist_quaternion_wxyz'].astype(np.float64, copy=True)
    U_out = mut['actuator_target'].astype(np.float64, copy=True)

    entry_w = _quintic_ramp((T_ref - float(T_ref[0])) / max(r_s, 1e-4)) if r_s > 0.0 else np.ones(n_ctrl)
    blend_w = entry_w

    P_entry_ref = P_base[:, h_idx]
    Q_entry_ref = Q_base[:, h_idx]
    U_entry_ref = U_base[:, aids]
    if has_init_state:
        if int(m.nmocap) > 0:
            mocap_ids = ctx._hand_mocap_ids(hand_order) if hasattr(ctx, '_hand_mocap_ids') else list(range(len(hand_order)))
            mid = int(mocap_ids[h_idx]) if h_idx < len(mocap_ids) else -1
            if 0 <= mid < int(m.nmocap):
                st_mp = np.asarray(d_priv.mocap_pos[mid], dtype=np.float64)
                if bool(np.all(np.isfinite(st_mp))):
                    d_st = float(np.linalg.norm(st_mp - init_p0))
                    d_base = float(np.linalg.norm(P_base[0, h_idx] - init_p0))
                    if d_st < 0.05 and d_st + 1e-3 < d_base:
                        P_entry_ref = np.broadcast_to(st_mp[None, :], (n_ctrl, 3))
                st_mq = np.asarray(d_priv.mocap_quat[mid], dtype=np.float64)
                if bool(np.all(np.isfinite(st_mq))) and float(np.linalg.norm(st_mq)) > 1e-6:
                    st_mq_n = quat_normalize_wxyz(st_mq.reshape(1, 4))[0]
                    r_st_mq = _quat_wxyz_to_rot(st_mq_n)
                    r_base0 = _quat_wxyz_to_rot(Q_base[0, h_idx])
                    ang_st = float(np.linalg.norm((init_r0.inv() * r_st_mq).as_rotvec()))
                    ang_base = float(np.linalg.norm((init_r0.inv() * r_base0).as_rotvec()))
                    if ang_st < 0.5 and ang_st + 1e-3 < ang_base:
                        Q_entry_ref = np.broadcast_to(st_mq_n[None, :], (n_ctrl, 4))
        st_u = np.asarray(d_priv.ctrl[aids], dtype=np.float64)
        if bool(np.all(np.isfinite(st_u))):
            u_in_bounds = True
            for k_i, aid in enumerate(aids.tolist()):
                if bool(m.actuator_ctrllimited[aid]):
                    lo_u, hi_u = float(m.actuator_ctrlrange[aid, 0]), float(m.actuator_ctrlrange[aid, 1])
                    if st_u[k_i] < lo_u - 1e-6 or st_u[k_i] > hi_u + 1e-6:
                        u_in_bounds = False
                        break
            if u_in_bounds:
                u_eq0 = init_u0_full[aids]
                du_st = float(np.max(np.abs(st_u - u_eq0))) if st_u.size else 0.0
                du_base = float(np.max(np.abs(U_base[0, aids] - u_eq0))) if st_u.size else 0.0
                if du_st < 0.5 and du_st + 1e-3 < du_base:
                    U_entry_ref = np.broadcast_to(st_u[None, :], (n_ctrl, aids.size))

    P_out[:, h_idx] = P_entry_ref + blend_w[:, None] * (P_full_h - P_entry_ref)
    U_out[:, aids] = U_entry_ref + blend_w[:, None] * (U_full_a - U_entry_ref)
    r_base_h = _quat_wxyz_to_rot(Q_entry_ref)
    r_tgt_h = _quat_wxyz_to_rot(Q_full_h)
    r_blend_h = r_base_h * Rotation.from_rotvec(blend_w[:, None] * (r_base_h.inv() * r_tgt_h).as_rotvec())
    Q_out[:, h_idx] = _rot_to_quat_wxyz(r_blend_h)

    # Optional opposing bimanual counter-rotation on counter_side about axis_world pivoted around SE(3) centroid_full(t)
    if c_idx is not None and bool(np.any(np.abs(counter_deg_full) > 1e-9)):
        c_rot = Rotation.from_rotvec(np.radians(counter_deg_full)[:, None] * ax[None, :])
        rel_c = P_out[:, c_idx] - centroid_full
        P_out[:, c_idx] = centroid_full + c_rot.apply(rel_c)
        Q_out[:, c_idx] = _rot_to_quat_wxyz(c_rot * _quat_wxyz_to_rot(Q_out[:, c_idx]))

    # Clamp actuator targets strictly inside fp32-safe bounds
    for aid in aids.tolist():
        if bool(m.actuator_ctrllimited[aid]):
            U_out[:, aid] = _clip_f4_safe_1d(
                U_out[:, aid],
                float(m.actuator_ctrlrange[aid, 0]),
                float(m.actuator_ctrlrange[aid, 1]),
            )

    return ctx.from_dense(
        P_out,
        Q_out,
        U_out,
        dense['actual_time_s'],
        dense['reference_time_s'],
        clip_to_bounds=True,
    )
