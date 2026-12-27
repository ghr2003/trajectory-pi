"""Contact-pinned banded-Cholesky trajectory polishing, executed contact load sampling, and rollout review.

Design invariants (strictly embodiment-agnostic & white-box):
- Zero hardcoded digit names, actuator names, or object templates: every chain, region tag,
  free-root wrist, and collision pair is resolved dynamically from ``ctx.meta`` and ``ctx.model``.
- Zero ``ctx.data`` mutation and zero hidden ``mj_step``: reads strictly materialized native
  ``STEP_SERIES`` / ``STATES.npz`` via ``ctx._load_observed_rollout_states(row)`` onto a single
  private ``mujoco.MjData(model)``.
- Uses SSOT ``orient_geom_pair_distance`` (immune to MuJoCo 3.3.7 swapped endpoints on mixed geom types)
  and ``resolve_affine_position_servo_map`` (exact positive/negative/non-unit gear mapping).
- Every solver weight, tolerance, and regularization constant is explicitly exposed and physically
  grounded (zero hidden magic numbers).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

from ._kin_comotion import _clip_f4_safe_1d, _interp_pose_track
from ._kin_contact_ik import (
    _quat_wxyz_to_rot,
    _quintic_ramp,
    _require_bool,
    _require_finite_float_not_bool,
    _require_float_sequence,
    _require_int_not_bool,
    _require_rollout_result,
    _rot_to_quat_wxyz,
)
from ._kin_hand_geom import (
    _as_float_array,
    get_chains_fast,
    get_static_meta_fast,
    orient_geom_pair_distance,
    resolve_affine_position_servo_map,
)
from .candidate import Candidate, RolloutResult, _copy_mutable_dense
from .kinematics_math import quat_normalize_wxyz

# Physically grounded public solver defaults (overridable via function arguments):
# - _DEFAULT_POLISH_STRENGTHS: multi-scale line search fractions from a single banded solve
# - _DEFAULT_KNOT_STEP_S: 0.050 s (~6x nominal 8 ms step) knot spacing for banded trajectory delta
# - _DEFAULT_SMOOTH_S: 0.105 s temporal curvature regularization horizon
# - _DEFAULT_RAMP_S: 0.350 s C^2 edge blend duration
# - _DEFAULT_PRIOR_SCALE: (14 mm pos, 0.135 rad ~7.7 deg rot, 0.35 rad ~20 deg joint)
# - _DEFAULT_PIN_SIGMA_M: 0.4 mm soft material-point contact pin standard deviation
# - _DEFAULT_CLEAR_M: 4.0 mm external clearance target; _DEFAULT_SELF_CLEAR_M: 0.8 mm (= POS_TOL_M) inter-chain target
# - _DEFAULT_CLEAR_SIGMA_M: 0.65 mm clearance barrier hinge scale
# - _BOUND_PENALTY_WEIGHT: 500.0 quadratic active-set barrier weight (in unitless normalized coordinates)
# - _GUARD_CONTACT_PAD_S: 0.055 s (~7 control steps) clearance buffer around observed contact instants
# - _DEFAULT_INNER_ITERS: 4 active-set Cholesky inner iterations per outer linearization step
# - _DEFAULT_STEP_LIMIT_SCALE: 0.56 outer Gauss-Newton step trust-region ceiling
# - _DEFAULT_MAX_STEP_FRACTION: 0.62 outer under-relaxation cap preventing active-set barrier oscillation
# - _DEFAULT_CLEAR_SCAN_MARGIN_M: 0.012 m broad-phase proximity buffer beyond clear_m
# - _DEFAULT_LOAD_ACTIVE_N: 0.05 N SSOT contact-load activation threshold (matches frozen coupling_contract contact_force_n)
_DEFAULT_POLISH_STRENGTHS: tuple[float, ...] = (0.2, 0.45, 0.8)
_DEFAULT_KNOT_STEP_S: float = 0.05
_DEFAULT_SMOOTH_S: float = 0.105
_DEFAULT_RAMP_S: float = 0.35
_DEFAULT_PRIOR_SCALE: tuple[float, float, float] = (0.014, 0.135, 0.35)
_DEFAULT_PIN_SIGMA_M: float = 0.0004
_DEFAULT_CLEAR_M: float = 0.004
_DEFAULT_SELF_CLEAR_M: float = 0.0008
_DEFAULT_CLEAR_SIGMA_M: float = 0.00065
_BOUND_PENALTY_WEIGHT: float = 500.0
_GUARD_CONTACT_PAD_S: float = 0.055
_DEFAULT_INNER_ITERS: int = 4
_DEFAULT_STEP_LIMIT_SCALE: float = 0.56
_DEFAULT_MAX_STEP_FRACTION: float = 0.62
_DEFAULT_CLEAR_SCAN_MARGIN_M: float = 0.012
_DEFAULT_LOAD_ACTIVE_N: float = 0.05


def _collision_pairs_for_hand(ctx: Any, hand_meta: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build dynamic (hand_geom, other_geom) collision pairs (external + inter-chain self pairs)."""
    m = ctx.model
    mine = np.isin(m.geom_bodyid, hand_meta['body_ids'])
    h_geoms = np.flatnonzero(mine & ((m.geom_contype | m.geom_conaffinity) != 0))
    pairs = (m.geom_contype[h_geoms, None] & m.geom_conaffinity) | (
        m.geom_conaffinity[h_geoms, None] & m.geom_contype
    )
    pairs[:, h_geoms] = 0

    side = str(hand_meta['side'])
    chains = [np.asarray(c['geom_ids'], dtype=np.int64) for c in get_chains_fast(ctx) if str(c.get('side')) == side]
    for i, ch_a in enumerate(chains):
        for ch_b in chains[:i]:
            ai = np.flatnonzero(np.isin(h_geoms, ch_a))
            if ai.size and ch_b.size:
                ix = np.ix_(ai, ch_b)
                pairs[ix] = (m.geom_contype[h_geoms[ai], None] & m.geom_conaffinity[ch_b]) | (
                    m.geom_conaffinity[h_geoms[ai], None] & m.geom_contype[ch_b]
                )
    ii, g_b = np.nonzero(pairs)
    g_a = h_geoms[ii]
    plane_type = int(mujoco.mjtGeom.mjGEOM_PLANE)
    radii = np.where(m.geom_type == plane_type, 1e6, m.geom_rbound)
    return mine, g_a.astype(np.int64), g_b.astype(np.int64), (radii[g_a] + radii[g_b]).astype(np.float64)


def _solve_banded_smooth(mat: np.ndarray, rhs: np.ndarray, smooth_w: float) -> np.ndarray:
    """Solve block-diagonal normal equations coupled by ``||smooth_w * D2 x||^2`` via banded Cholesky."""
    n, dim = rhs.shape
    ab = np.zeros((2 * dim + 1, n * dim), dtype=np.float64)
    iu, ju = np.triu_indices(dim)
    ab[(ju - iu)[:, None], iu[:, None] + dim * np.arange(n)] = mat[:, iu, ju].T
    w2 = float(smooth_w) * float(smooth_w)
    for k, coeff in enumerate((1.0, 4.0, 1.0)):
        ab[0, k * dim : (k + n - 2) * dim] += coeff * w2
    for k in range(2):
        ab[dim, k * dim : (k + n - 2) * dim] -= 2.0 * w2
    ab[2 * dim, : (n - 2) * dim] = w2
    return solveh_banded(ab, rhs.ravel(), lower=True, overwrite_ab=True).reshape(n, dim)


def _select_chain_actuators(ctx: Any, side: str, chains_filter: Sequence[str]) -> list[int]:
    """Dynamically resolve requested chain IDs or region tags on ``side`` into actuator IDs."""
    want = {str(x).strip().lower() for x in chains_filter if str(x).strip()}
    if not want:
        raise ValueError('chains filter must be non-empty when specified')
    all_chains = get_chains_fast(ctx)
    matched: list[int] = []
    for ch in all_chains:
        if str(ch.get('side')) != str(side):
            continue
        cid = str(ch.get('chain_id') or '').strip().lower()
        tags = {str(t).strip().lower() for t in (ch.get('region_tags') or ())}
        if cid in want or bool(tags & want):
            matched.extend(int(a) for a in ch['actuator_ids'])
    if not matched:
        avail = [(c.get('chain_id'), list(c.get('region_tags') or ())) for c in all_chains if str(c.get('side')) == str(side)]
        raise ValueError(f'chains={list(chains_filter)!r} matched no chains on side {side!r}; available={avail}')
    return sorted(set(matched))


def polish_trajectory(
    ctx: Any,
    kin_api: Any,
    row: RolloutResult,
    side: str,
    t_range: Sequence[float],
    *,
    strengths: Sequence[float] = _DEFAULT_POLISH_STRENGTHS,
    chains: Sequence[str] | None = None,
    step_s: float = _DEFAULT_KNOT_STEP_S,
    smooth_s: float = _DEFAULT_SMOOTH_S,
    ramp_s: float = _DEFAULT_RAMP_S,
    prior_scale: Sequence[float] = _DEFAULT_PRIOR_SCALE,
    pin_sigma_m: float = _DEFAULT_PIN_SIGMA_M,
    clear_m: float = _DEFAULT_CLEAR_M,
    self_clear_m: float = _DEFAULT_SELF_CLEAR_M,
    clear_sigma_m: float = _DEFAULT_CLEAR_SIGMA_M,
    anchor_m: float = 0.0,
    joint_weight: float = 1.0,
    guard_s: float = 0.0,
    hold_end: bool = False,
    max_iters: int = 6,
    bound_penalty_weight: float = _BOUND_PENALTY_WEIGHT,
    guard_pad_s: float = _GUARD_CONTACT_PAD_S,
    inner_iters: int = _DEFAULT_INNER_ITERS,
    step_limit_scale: float = _DEFAULT_STEP_LIMIT_SCALE,
    max_step_fraction: float = _DEFAULT_MAX_STEP_FRACTION,
    clear_scan_margin_m: float = _DEFAULT_CLEAR_SCAN_MARGIN_M,
) -> list[Candidate]:
    """Contact-pinned banded-Cholesky trajectory polish pulling toward raw video tracks (zero rollouts).

    Discovers active hand-external contacts directly from materialized executed states on a private
    ``MjData`` (zero ``ctx.data`` mutation, zero hidden ``mj_step``), pins contacting link material
    points, enforces clearance barriers and actuator limits, and outputs ``list[Candidate]`` for all
    requested ``strengths`` from a single shared solve.
    """
    tr_arr = _as_float_array('t_range', t_range).reshape(-1)
    if tr_arr.size != 2 or not bool(np.isfinite(tr_arr).all()) or float(tr_arr[1]) <= float(tr_arr[0]):
        raise ValueError(f't_range must be finite (t0, t1) with t1 > t0, got {t_range!r}')
    t0, t1 = float(tr_arr[0]), float(tr_arr[1])
    hold_end_b = _require_bool('hold_end', hold_end)
    step_s_f = _require_finite_float_not_bool('step_s', step_s, min_val=0.0, strict_min=True)
    pin_sig_f = _require_finite_float_not_bool('pin_sigma_m', pin_sigma_m, min_val=0.0, strict_min=True)
    clear_sig_f = _require_finite_float_not_bool('clear_sigma_m', clear_sigma_m, min_val=0.0, strict_min=True)
    ramp_s_f = _require_finite_float_not_bool('ramp_s', ramp_s, min_val=0.0, strict_min=True)
    bound_w_f = _require_finite_float_not_bool('bound_penalty_weight', bound_penalty_weight, min_val=0.0, strict_min=True)
    step_lim_f = _require_finite_float_not_bool('step_limit_scale', step_limit_scale, min_val=0.0, strict_min=True)
    max_step_frac_f = _require_finite_float_not_bool('max_step_fraction', max_step_fraction, min_val=0.0, strict_min=True)
    if max_step_frac_f > 1.0:
        raise ValueError(f'max_step_fraction must be <= 1.0, got {max_step_frac_f}')
    smooth_s_f = _require_finite_float_not_bool('smooth_s', smooth_s, min_val=0.0)
    clear_m_f = _require_finite_float_not_bool('clear_m', clear_m, min_val=0.0)
    self_clear_f = _require_finite_float_not_bool('self_clear_m', self_clear_m, min_val=0.0)
    anchor_m_f = _require_finite_float_not_bool('anchor_m', anchor_m, min_val=0.0)
    guard_s_f = _require_finite_float_not_bool('guard_s', guard_s, min_val=0.0)
    guard_pad_f = _require_finite_float_not_bool('guard_pad_s', guard_pad_s, min_val=0.0)
    scan_margin_f = _require_finite_float_not_bool('clear_scan_margin_m', clear_scan_margin_m, min_val=0.0)
    joint_w_f = _require_finite_float_not_bool('joint_weight', joint_weight, min_val=0.0)
    max_iters_i = _require_int_not_bool('max_iters', max_iters, min_val=1)
    inner_iters_i = _require_int_not_bool('inner_iters', inner_iters, min_val=1)
    ps_arr = _as_float_array('prior_scale', prior_scale).reshape(-1)
    if ps_arr.size != 3 or not bool(np.isfinite(ps_arr).all()) or bool(np.any(ps_arr <= 0.0)):
        raise ValueError('prior_scale must be 3 positive floats (pos_m, rot_rad, joint_rad)')
    str_arr = _require_float_sequence('strengths', strengths)

    row = _require_rollout_result(row, 'polish_trajectory')
    obs = ctx._load_observed_rollout_states(row)
    rt_obs = obs['reference_times_s']
    si_obs = obs['state_integration']
    sc_obs = obs['state_ctrl']
    dt_tol = float(get_static_meta_fast(ctx).get('dt_s') or 0.01) + 1e-6
    if t0 < float(rt_obs[0]) - dt_tol or t1 > float(rt_obs[-1]) + dt_tol:
        raise ValueError(
            f't_range [{t0:.4f}, {t1:.4f}]s exceeds observed rollout times [{float(rt_obs[0]):.4f}, {float(rt_obs[-1]):.4f}]s'
        )

    cand = row.as_candidate()
    dense = _copy_mutable_dense(cand.dense_commands)
    hand_order = list(dense.get('hand_order') or ())
    hand_slots = {str(s): i for i, s in enumerate(hand_order)}
    if str(side) not in hand_slots:
        raise ValueError(f'Unknown hand side {side!r}; available: {hand_order}')
    h_slot = hand_slots[str(side)]

    ref_t = np.asarray(dense['reference_time_s'], dtype=np.float64)[:-1]
    act_t = np.asarray(dense['actual_time_s'], dtype=np.float64)[:-1]
    ix = np.flatnonzero((ref_t >= t0 - 1e-9) & (ref_t <= t1 + 1e-9))
    if ix.size < 4:
        raise ValueError(f'Edit interval [{t0}, {t1}] covers fewer than 4 commands')
    if hold_end_b and int(ix[-1]) != int(len(ref_t) - 1):
        raise ValueError('hold_end=True requires t_range[1] to reach the final command')
    t_sub = ref_t[ix]
    sec = act_t[ix]
    if bool(np.any(np.diff(sec) <= 0.0)) or bool(np.any(np.diff(t_sub) <= 0.0)):
        raise ValueError('polish_trajectory requires strictly advancing timestamps without pauses')

    n_req = max(5, int(float(np.ptp(sec)) / step_s_f) + 1)
    k_idx = np.unique(np.rint(np.linspace(0, len(sec) - 1, n_req)).astype(np.int64))
    if k_idx.size < 4:
        raise ValueError('Window too short for banded trajectory polish (need >= 4 knots)')
    frame_sec = sec[k_idx]
    n_knots = int(k_idx.size)

    m = ctx.model
    hand_meta = next((h for h in (get_static_meta_fast(ctx).get('hands') or ()) if str(h.get('side')) == str(side)), None)
    if hand_meta is None:
        raise ValueError(f'Hand side {side!r} not found in ctx.meta["hands"]')
    root_bid = int(hand_meta['body_id'])
    root_jnt = int(m.body_jntadr[root_bid])
    if root_jnt < 0 or int(m.jnt_type[root_jnt]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError(f'Hand root on side {side!r} requires a free joint')
    root_qadr = int(m.jnt_qposadr[root_jnt])

    aids = np.asarray(hand_meta['actuator_ids'], dtype=np.int64)
    jids = np.asarray(m.actuator_trnid[aids, 0], dtype=np.int64)
    if jids.tolist() != [int(j) for j in hand_meta['joint_ids']]:
        raise ValueError(f'Actuated finger joints on side {side!r} must match hand joint order')
    dof_ids = np.asarray(m.jnt_dofadr[jids], dtype=np.int64)
    q_adrs = np.asarray(m.jnt_qposadr[jids], dtype=np.int64)
    dim = int(aids.size) + 6

    servo = resolve_affine_position_servo_map(m, aids, jids, side)
    dq_du = servo['dq_du']
    b_lo = servo['eff_lo']
    b_hi = servo['eff_hi']

    # Target raw video track (strictly fail-closed if absent)
    vid_blend = cand.blend_window('video', t_range=(t0, t1), alpha=1.0, ramp_s=0.0, scope=str(side))
    vid_dense = vid_blend.cand.dense_commands
    p_base = np.asarray(dense['wrist_position_world_m'][ix, h_slot], dtype=np.float64)
    q_base = quat_normalize_wxyz(np.asarray(dense['wrist_quaternion_wxyz'][ix, h_slot], dtype=np.float64))
    r_base = _quat_wxyz_to_rot(q_base)
    p_vid = np.asarray(vid_dense['wrist_position_world_m'][ix, h_slot], dtype=np.float64)
    q_vid = quat_normalize_wxyz(np.asarray(vid_dense['wrist_quaternion_wxyz'][ix, h_slot], dtype=np.float64))
    r_vid = _quat_wxyz_to_rot(q_vid)

    # Scale actuator control variables so |x_j| = 1 always equals prior_scale[2] in physical joint radians.
    sig = np.concatenate((np.repeat(ps_arr[:2], 3), ps_arr[2] / np.abs(dq_du)))
    cmd_k = np.asarray(dense['actuator_target'][np.ix_(ix[k_idx], aids)], dtype=np.float64)
    vid_cmd_k = np.asarray(vid_dense['actuator_target'][np.ix_(ix[k_idx], aids)], dtype=np.float64)

    lo_n = np.where(np.isfinite(b_lo), (b_lo[None, :] - cmd_k) / sig[6:], -1e6)
    hi_n = np.where(np.isfinite(b_hi), (b_hi[None, :] - cmd_k) / sig[6:], 1e6)

    goal = np.column_stack((
        p_vid[k_idx] - p_base[k_idx],
        (r_vid[k_idx] * r_base[k_idx].inv()).as_rotvec(),
        joint_w_f * (vid_cmd_k - cmd_k),
    )) / sig

    if chains is not None:
        sel_aids = _select_chain_actuators(ctx, side, chains)
        sel_mask = np.isin(aids, sel_aids)
        fixed = np.concatenate((np.ones(6, dtype=bool), ~sel_mask))
        goal[:, fixed] = 0.0
        sig[fixed] = 0.0

    mine, pair_a, pair_b, pair_radii = _collision_pairs_for_hand(ctx, hand_meta)
    d_priv = mujoco.MjData(m)
    g_body = m.geom_bodyid
    hull_cache = getattr(kin_api, '_hull_cache', None)

    def _nearby_pairs(d_cur: mujoco.MjData, margin_m: float):
        if pair_a.size == 0:
            return
        delta = d_cur.geom_xpos[pair_a] - d_cur.geom_xpos[pair_b]
        sq = np.einsum('ij,ij->i', delta, delta)
        cand_idx = np.flatnonzero(sq < (pair_radii + float(margin_m)) ** 2)
        for z in cand_idx.tolist():
            res_pair = orient_geom_pair_distance(
                m, d_cur, int(pair_a[z]), int(pair_b[z]), float(margin_m) + 1e-3, hull_cache=hull_cache
            )
            if res_pair is None:
                continue
            dist, pt_a, pt_b, nrm = res_pair
            if nrm is None or dist >= float(margin_m):
                continue
            yield z, dist, nrm.copy(), pt_a.copy(), pt_b.copy()

    q_obs_list: list[np.ndarray] = []
    pins_by_knot: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    init_clear_by_knot: list[dict[int, float]] = []

    for tk in t_sub[k_idx]:
        o_idx = int(np.argmin(np.abs(rt_obs - float(tk))))
        mujoco.mj_resetData(m, d_priv)
        mujoco.mj_setState(m, d_priv, si_obs[o_idx], mujoco.mjtState.mjSTATE_INTEGRATION)
        if sc_obs is not None and o_idx < len(sc_obs) and int(m.nu) > 0 and sc_obs.shape[1] == int(m.nu):
            d_priv.ctrl[:] = sc_obs[o_idx]
        mujoco.mj_forward(m, d_priv)
        q_obs_list.append(d_priv.qpos.copy())
        knot_pins: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for ci in range(int(d_priv.ncon)):
            con = d_priv.contact[ci]
            ge, gf = int(con.geom1), int(con.geom2)
            if bool(mine[ge]) == bool(mine[gf]):
                continue
            if not bool(mine[ge]):
                ge, gf = gf, ge
            hb = int(g_body[ge])
            xmat_h = d_priv.xmat[hb].reshape(3, 3)
            rel_p = (con.pos - d_priv.xpos[hb]) @ xmat_h
            knot_pins.append((hb, con.pos.copy(), rel_p.copy(), con.frame[:3].copy(), xmat_h.copy()))
        pins_by_knot.append(knot_pins)
        init_clear_by_knot.append({
            z: dist for z, dist, _n, _pa, _pb in _nearby_pairs(d_priv, clear_m_f + scan_margin_f)
        })

    q_obs = np.asarray(q_obs_list, dtype=np.float64)
    r_obs = _quat_wxyz_to_rot(q_obs[:, root_qadr + 3 : root_qadr + 7])
    x = np.zeros_like(goal)
    eye_dim = np.eye(dim, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    zero3 = np.zeros((3, 3), dtype=np.float64)
    jac_buf = np.zeros((3, int(m.nv)), dtype=np.float64)
    mean_dt_frame = float(np.mean(np.diff(frame_sec)))
    smooth_w = (smooth_s_f / mean_dt_frame) ** 2 if mean_dt_frame > 0.0 else 0.0
    d_kin = mujoco.MjData(m)

    def _jac_pos(body_id: int, pt_w: np.ndarray) -> np.ndarray:
        jac_buf.fill(0.0)
        mujoco.mj_jac(m, d_kin, jac_buf, None, pt_w, body_id)
        return np.column_stack((eye3, np.cross(eye3, pt_w - d_kin.xpos[root_bid]).T, jac_buf[:, dof_ids] * dq_du[None, :])) * sig

    for _it in range(max_iters_i):
        mat = np.tile(eye_dim, (n_knots, 1, 1))
        rhs = goal.copy()
        delta = x * sig
        q_cur = _rot_to_quat_wxyz(Rotation.from_rotvec(delta[:, 3:6]) * r_obs)
        bars: list[tuple[np.ndarray, np.ndarray]] = []

        for j in range(n_knots):
            d_kin.qpos[:] = q_obs[j]
            d_kin.qpos[root_qadr : root_qadr + 3] += delta[j, :3]
            d_kin.qpos[root_qadr + 3 : root_qadr + 7] = q_cur[j]
            d_kin.qpos[q_adrs] += delta[j, 6:] * dq_du
            mujoco.mj_kinematics(m, d_kin)
            mujoco.mj_comPos(m, d_kin)

            for hb, y_ref, rel_p, normal_c, frame0 in pins_by_knot[j]:
                xmat_cur = d_kin.xmat[hb].reshape(3, 3)
                pt_cur = d_kin.xpos[hb] + xmat_cur @ rel_p
                a_w = (eye3 + np.outer(normal_c, normal_c)) / pin_sig_f
                m_pin = a_w @ _jac_pos(hb, pt_cur)
                mat[j] += m_pin.T @ m_pin
                rhs[j] += m_pin.T @ (a_w @ (y_ref - pt_cur) + m_pin @ x[j])
                if anchor_m_f > 0.0:
                    a_rot = anchor_m_f / pin_sig_f
                    jac_buf.fill(0.0)
                    mujoco.mj_jac(m, d_kin, None, jac_buf, pt_cur, hb)
                    k_rot = np.column_stack((zero3, eye3, jac_buf[:, dof_ids] * dq_du[None, :])) * sig * a_rot
                    err_rot = Rotation.from_matrix(xmat_cur @ frame0.T).as_rotvec() * a_rot
                    mat[j] += k_rot.T @ k_rot
                    rhs[j] += k_rot.T @ (k_rot @ x[j] - err_rot)

            g_rows: list[np.ndarray] = []
            b_mins: list[float] = []
            for z, dist, nrm, p_a, p_b in _nearby_pairs(d_kin, clear_m_f + scan_margin_f):
                is_self = bool(mine[pair_b[z]])
                base_tgt = self_clear_f if is_self else clear_m_f
                target = min(base_tgt, init_clear_by_knot[j].get(z, 1.0) - 1e-4)
                v_row = nrm @ _jac_pos(int(g_body[pair_a[z]]), p_a)
                if is_self:
                    v_row = v_row - (nrm @ _jac_pos(int(g_body[pair_b[z]]), p_b))
                g_rows.append(v_row / clear_sig_f)
                b_mins.append((target - dist + float(v_row @ x[j])) / clear_sig_f)
            bars.append((
                np.asarray(g_rows, dtype=np.float64).reshape(-1, dim),
                np.asarray(b_mins, dtype=np.float64),
            ))

        y = x.copy()
        j_diag = np.arange(6, dim)
        for _inner in range(inner_iters_i):
            h_mat = mat.copy()
            b_rhs = rhs.copy()
            for j, (g_mat, z_min) in enumerate(bars):
                if g_mat.shape[0] == 0:
                    continue
                hit = (g_mat @ y[j]) < z_min
                if bool(hit.any()):
                    v_hit = g_mat[hit]
                    h_mat[j] += v_hit.T @ v_hit
                    b_rhs[j] += v_hit.T @ z_min[hit]
            val_j = y[:, 6:]
            active_j = sig[6:] > 0.0
            active_b = ((val_j < lo_n) | (val_j > hi_n)) & active_j[None, :]
            active_w = active_b.astype(np.float64) * bound_w_f
            h_mat[:, j_diag, j_diag] += active_w
            b_rhs[:, 6:] += active_w * np.clip(val_j, lo_n, hi_n)
            y = _solve_banded_smooth(h_mat, b_rhs, smooth_w)

        diff = y - x
        max_d = float(np.max(np.abs(diff))) if diff.size else 0.0
        step_scale = min(max_step_frac_f, step_lim_f / max(1e-12, max_d))
        x = x + step_scale * diff
        x[:, 6:] = np.clip(x[:, 6:], lo_n, hi_n)

    delta_knots = x * sig
    ramp_arg = (sec - sec[0]) if hold_end_b else np.minimum(sec - sec[0], sec[-1] - sec)
    curve = CubicSpline(frame_sec, delta_knots, axis=0)(sec) * _quintic_ramp(ramp_arg / ramp_s_f)[:, None]

    loaded_frames = frame_sec[[bool(ps) for ps in pins_by_knot]]
    if loaded_frames.size > 0 and guard_s_f > 0.0:
        dist_t = np.min(np.abs(sec[:, None] - loaded_frames[None, :]), axis=1)
        curve *= _quintic_ramp((dist_t - guard_pad_f) / guard_s_f)[:, None]

    edge_idx = [0] if hold_end_b else [0, -1]
    out_cands: list[Candidate] = []
    for w_s in str_arr.tolist():
        dx = float(w_s) * curve
        d_new = _copy_mutable_dense(dense)
        pos_out = np.asarray(d_new['wrist_position_world_m'], dtype=np.float64).copy()
        quat_out = np.asarray(d_new['wrist_quaternion_wxyz'], dtype=np.float64).copy()
        ctrl_out = np.asarray(d_new['actuator_target'], dtype=np.float64).copy()

        if chains is None:
            pos_out[ix, h_slot] = p_base + dx[:, :3]
            q_ed = _rot_to_quat_wxyz(Rotation.from_rotvec(dx[:, 3:6]) * r_base)
            q_ed[np.sum(q_ed * q_base, axis=1) < 0.0] *= -1.0
            quat_out[ix, h_slot] = q_ed

        u_ed = ctrl_out[np.ix_(ix, aids)].copy()
        for k_i in range(len(aids)):
            if float(sig[6 + k_i]) <= 0.0:
                continue
            col_v = u_ed[:, k_i] + dx[:, 6 + k_i]
            if math.isfinite(float(b_lo[k_i])) or math.isfinite(float(b_hi[k_i])):
                col_v = _clip_f4_safe_1d(col_v, float(b_lo[k_i]), float(b_hi[k_i]))
            u_ed[:, k_i] = col_v
        ctrl_out[np.ix_(ix, aids)] = u_ed
        ctrl_out[ix[edge_idx]] = np.asarray(dense['actuator_target'], dtype=np.float64)[ix[edge_idx]]

        d_new['wrist_position_world_m'] = pos_out
        d_new['wrist_quaternion_wxyz'] = quat_out
        d_new['actuator_target'] = ctrl_out
        rec = {
            'op': 'polish_trajectory',
            'side': str(side),
            'strength': round(float(w_s), 4),
            't_range_s': [round(t0, 6), round(t1, 6)],
            'chains': list(chains) if chains is not None else None,
        }
        out_cands.append(cand.with_dense(d_new, edit_record=rec))
    return out_cands


def sample_contact_loads(
    ctx: Any,
    row: RolloutResult,
    side: str,
    obj_id: Any,
    t_range: Sequence[float],
    *,
    n_samples: int = 101,
    force_threshold_n: float = _DEFAULT_LOAD_ACTIVE_N,
) -> dict[str, Any]:
    """Sample actual executed normal forces (N) by dynamic region/chain & geom on a private ``MjData``.

    Always supplements any active hand chains or ``hand_base`` collision geoms not already covered
    by static ``ctx.meta['regions']`` so partial region maps never silently drop fingertip loads.
    Requires a materialized native ``RolloutResult`` covering ``t_range``. Never mutates ``ctx.data``
    and never runs hidden simulation steps.
    """
    n_samp_i = _require_int_not_bool('n_samples', n_samples, min_val=1)
    thr = _require_finite_float_not_bool('force_threshold_n', force_threshold_n, min_val=0.0)
    tr_arr = _as_float_array('t_range', t_range).reshape(-1)
    if tr_arr.size != 2 or not bool(np.isfinite(tr_arr).all()) or float(tr_arr[1]) < float(tr_arr[0]):
        raise ValueError(f't_range must be finite (t0, t1) with t1 >= t0, got {t_range!r}')
    t0, t1 = float(tr_arr[0]), float(tr_arr[1])

    row = _require_rollout_result(row, 'sample_contact_loads')
    obs = ctx._load_observed_rollout_states(row)
    rt = obs['reference_times_s']
    si = obs['state_integration']
    sc = obs['state_ctrl']
    dt_tol = float(get_static_meta_fast(ctx).get('dt_s') or 0.01) + 1e-6
    if t0 < float(rt[0]) - dt_tol or t1 > float(rt[-1]) + dt_tol:
        raise ValueError(
            f't_range [{t0:.4f}, {t1:.4f}]s exceeds observed rollout times [{float(rt[0]):.4f}, {float(rt[-1]):.4f}]s'
        )

    static_meta = get_static_meta_fast(ctx)
    hand_meta = next((h for h in (static_meta.get('hands') or ()) if str(h.get('side')) == str(side)), None)
    if hand_meta is None:
        raise ValueError(f'Hand side {side!r} not found in ctx.meta["hands"]')

    prefix = f'{side}:'
    region_geoms: dict[str, list[int]] = {
        str(k)[len(prefix):]: sorted(set(int(g) for g in v['geom_ids']))
        for k, v in (static_meta.get('regions') or {}).items()
        if str(k).startswith(prefix) and v.get('geom_ids')
    }
    covered_gids: set[int] = {g for gids in region_geoms.values() for g in gids}
    # Always append any uncovered active chain or hand-base collision geoms so partial static regions
    # (e.g. palm-only) never silently drop distal chain contact loads.
    for ch in get_chains_fast(ctx):
        if str(ch.get('side')) != str(side):
            continue
        gids = sorted(set(int(g) for g in (ch.get('geom_ids') or ())))
        uncovered = [g for g in gids if g not in covered_gids]
        if not uncovered:
            continue
        lbl = '+'.join(str(t) for t in ch['region_tags']) if ch.get('region_tags') else str(ch['chain_id'])
        if lbl in region_geoms:
            lbl = f"{lbl}#{ch['chain_id']}"
        region_geoms[lbl] = uncovered
        covered_gids.update(uncovered)

    hand_bodies = {int(b) for b in (hand_meta.get('body_ids') or ())}
    base_gids = [
        int(g) for g in range(int(ctx.model.ngeom))
        if int(ctx.model.geom_bodyid[g]) in hand_bodies
        and int(g) not in covered_gids
        and (int(ctx.model.geom_contype[g]) | int(ctx.model.geom_conaffinity[g])) != 0
    ]
    if base_gids:
        base_lbl = 'hand_base' if 'hand_base' not in region_geoms else 'hand_base_extra'
        region_geoms[base_lbl] = base_gids
        covered_gids.update(base_gids)

    if not region_geoms:
        raise ValueError(f'No collision regions or chains found for hand side {side!r}')
    all_hand_gids = sorted(covered_gids)
    obj_meta = next((o for o in (static_meta.get('objects') or ()) if str(o.get('id')) == str(obj_id)), None)
    if obj_meta is not None:
        obj_bodies = {int(b) for b in obj_meta['body_ids']}
    else:
        tr_tmp = kin_api.object_reference_track(obj_id)
        obj_bodies = {int(tr_tmp['body_id'])}

    m = ctx.model
    d_priv = mujoco.MjData(m)
    times = np.linspace(t0, t1, n_samp_i)
    forces = np.zeros((times.size, int(m.ngeom)), dtype=np.float64)
    wrench = np.zeros(6, dtype=np.float64)

    for i, tv in enumerate(times):
        idx = int(np.argmin(np.abs(rt - float(tv))))
        mujoco.mj_resetData(m, d_priv)
        mujoco.mj_setState(m, d_priv, si[idx], mujoco.mjtState.mjSTATE_INTEGRATION)
        if sc is not None and idx < len(sc) and int(m.nu) > 0 and sc.shape[1] == int(m.nu):
            d_priv.ctrl[:] = sc[idx]
        mujoco.mj_forward(m, d_priv)
        for ci in range(int(d_priv.ncon)):
            con = d_priv.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if (b1 in obj_bodies) == (b2 in obj_bodies):
                continue
            wrench.fill(0.0)
            mujoco.mj_contactForce(m, d_priv, ci, wrench)
            hand_g = g2 if b1 in obj_bodies else g1
            forces[i, hand_g] += max(0.0, float(wrench[0]))

    def _stats(vec: np.ndarray) -> dict[str, float]:
        return {
            'mean_n': round(float(np.mean(vec)), 3),
            'fraction': round(float(np.mean(vec > thr)), 3),
            'peak_n': round(float(np.max(vec)), 3),
        }

    return {
        'side': str(side),
        'obj_id': str(obj_id),
        't_range_s': [round(t0, 6), round(t1, 6)],
        'n_samples': n_samp_i,
        'region': {rname: _stats(forces[:, gids].sum(axis=1)) for rname, gids in sorted(region_geoms.items())},
        'geom': {
            int(g): _stats(forces[:, g])
            for g in all_hand_gids
            if bool(np.any(forces[:, g] > 0.0))
        },
    }


def review_rollout(
    ctx: Any,
    kin_api: Any,
    row: RolloutResult,
    side: str,
    t_range: Sequence[float],
    *,
    obj_id: Any = None,
    n_samples: int = 61,
    include_trace: bool = False,
    force_threshold_n: float = _DEFAULT_LOAD_ACTIVE_N,
    onset_fraction: float = 1.0 / 3.0,
    pre_onset_window_s: float = _DEFAULT_KNOT_STEP_S,
) -> dict[str, Any]:
    """Compare executed rollout against raw video track on a private ``MjData`` (zero ``ctx.data`` mutation).

    Returns mean / peak / peak_t_s triples for wrist pos/rot, signed wrist height bias, joint RMS,
    wrist-frame-subtracted chain-tip posture discrepancy (``posture_mm``), world tip discrepancy,
    per-chain counterfactual ``reset_cost_mm``, and (when ``obj_id`` given) per-chain contact loads,
    load span, and object pos/rot/gravity-tilt.
    """
    n_samp_i = _require_int_not_bool('n_samples', n_samples, min_val=2)
    include_trace_b = _require_bool('include_trace', include_trace)
    force_thr_f = _require_finite_float_not_bool('force_threshold_n', force_threshold_n, min_val=0.0)
    onset_frac_f = _require_finite_float_not_bool('onset_fraction', onset_fraction, min_val=0.0, strict_min=True)
    pre_win_f = _require_finite_float_not_bool('pre_onset_window_s', pre_onset_window_s, min_val=0.0)
    if onset_frac_f >= 1.0:
        raise ValueError(f'onset_fraction must lie in (0, 1), got {onset_fraction!r}')
    tr_arr = _as_float_array('t_range', t_range).reshape(-1)
    if tr_arr.size != 2 or not bool(np.isfinite(tr_arr).all()) or float(tr_arr[1]) <= float(tr_arr[0]):
        raise ValueError(f't_range must be finite (t0, t1) with t1 > t0, got {t_range!r}')
    t0, t1 = float(tr_arr[0]), float(tr_arr[1])

    row = _require_rollout_result(row, 'review_rollout')
    obs = ctx._load_observed_rollout_states(row)
    rt_obs = obs['reference_times_s']
    si_obs = obs['state_integration']
    sc_obs = obs['state_ctrl']
    dt_tol = float(get_static_meta_fast(ctx).get('dt_s') or 0.01) + 1e-6
    if t0 < float(rt_obs[0]) - dt_tol or t1 > float(rt_obs[-1]) + dt_tol:
        raise ValueError(
            f't_range [{t0:.4f}, {t1:.4f}]s exceeds observed rollout times [{float(rt_obs[0]):.4f}, {float(rt_obs[-1]):.4f}]s'
        )

    m = ctx.model
    hand_meta = next((h for h in (get_static_meta_fast(ctx).get('hands') or ()) if str(h.get('side')) == str(side)), None)
    if hand_meta is None:
        raise ValueError(f'Hand side {side!r} not found in ctx.meta["hands"]')
    root_bid = int(hand_meta['body_id'])
    chains = [c for c in get_chains_fast(ctx, kin_api) if str(c.get('side')) == str(side)]
    if not chains:
        raise ValueError(f'No active chains found on side {side!r}')
    tip_gids = [int(c['geom_ids'][-1]) for c in chains]
    chain_labels = [
        '+'.join(str(t) for t in c['region_tags']) if c.get('region_tags') else str(c['chain_id'])
        for c in chains
    ]
    n_chains = len(tip_gids)

    intent = ctx.intent(t0, t1, num_samples=n_samp_i)
    if not intent.get('has_raw_video_track'):
        raise ValueError('review_rollout requires a raw video hand track on ctx')
    v_trk = intent['hand_tracks'].get(str(side))
    if v_trk is None:
        raise ValueError(f'Raw video track missing hand side {side!r}')
    ts = np.asarray(v_trk.times_s, dtype=np.float64)
    aids = [int(a) for a in hand_meta['actuator_ids']]
    jids = [int(j) for j in hand_meta['joint_ids']]
    if list(m.actuator_trnid[aids, 0]) != jids or v_trk.joints_rad is None or v_trk.joints_rad.shape != (len(ts), len(aids)):
        raise ValueError(f'Raw video joint track shape/order mismatch for hand side {side!r}')

    aids_arr = np.asarray(aids, dtype=np.int64)
    jids_arr = np.asarray(jids, dtype=np.int64)
    servo = resolve_affine_position_servo_map(m, aids_arr, jids_arr, side)
    ctrl_vid = np.zeros((len(ts), int(m.nu)), dtype=np.float64)
    ctrl_vid[:, aids_arr] = (np.asarray(v_trk.joints_rad, dtype=np.float64) - servo['q_offset'][None, :]) / servo['dq_du'][None, :]
    fk_vid = kin_api.hand_fk(side, v_trk.pos_world_m, v_trk.quat_wxyz, ctrl_vid, tip_gids, jac=False)

    obj_bid: int | None = None
    obj_bodies: set[int] = set()
    obj_ref_pos: np.ndarray | None = None
    obj_ref_rot: Rotation | None = None
    static_meta_rev = get_static_meta_fast(ctx)
    all_obj_bodies: set[int] = {
        int(b)
        for o in (static_meta_rev.get('objects') or ())
        for b in (o.get('body_ids') or ())
        if 0 < int(b) < int(m.nbody)
    }
    if obj_id is not None:
        tr_o = kin_api.object_reference_track(obj_id)
        obj_bid = int(tr_o['body_id'])
        om = next((o for o in (static_meta_rev.get('objects') or ()) if str(o.get('id')) == str(obj_id)), None)
        obj_bodies = {int(b) for b in om['body_ids']} if om is not None else {obj_bid}
        obj_ref_pos, obj_ref_quat = _interp_pose_track(tr_o['times_s'], tr_o['pos_world_m'], tr_o['quat_wxyz'], ts)
        obj_ref_rot = _quat_wxyz_to_rot(obj_ref_quat)

    # Discover relevant passive articulated joints (hinge/slide) on obj_id (or whole scene when obj_id is None)
    passive_specs: list[dict[str, Any]] = []
    try:
        all_passive = kin_api.discover_passive_mechanisms() or ()
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        all_passive = ()
    for pm in all_passive:
        if not isinstance(pm, Mapping):
            continue
        if obj_id is not None:
            r_ent = str(pm.get('root_entity_id') or '')
            pm_bid = pm.get('body_id')
            if r_ent != str(obj_id) and (pm_bid is None or int(pm_bid) not in obj_bodies):
                continue
        jname = str(pm.get('joint_name') or '')
        jid_p = pm.get('joint_id')
        if not jname or jid_p is None:
            continue
        ref_pj = None
        try:
            ref_pj = kin_api.passive_joint_reference_track(jname, t0=t0, t1=t1)
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
            ref_pj = None
        if not (isinstance(ref_pj, Mapping) and ref_pj.get('times_s') is not None and ref_pj.get('qpos') is not None):
            continue
        ref_t_pj = np.asarray(ref_pj['times_s'], dtype=np.float64).reshape(-1)
        ref_q_pj = np.asarray(ref_pj['qpos'], dtype=np.float64).reshape(-1)
        if ref_t_pj.size < 2 or ref_q_pj.size != ref_t_pj.size:
            continue
        passive_specs.append({
            'joint_name': jname,
            'joint_id': int(jid_p),
            'joint_type': str(pm.get('joint_type') or ''),
            'qadr': int(m.jnt_qposadr[int(jid_p)]),
            'q_ref': np.interp(ts, ref_t_pj, ref_q_pj),
            'q_act': np.empty((len(ts),), dtype=np.float64),
        })

    geom_to_chain = {int(g): ci for ci, ch in enumerate(chains) for g in ch['geom_ids']}
    hand_bodies = {int(b) for b in (hand_meta.get('body_ids') or ())}
    d_priv = mujoco.MjData(m)
    wrench = np.zeros(6, dtype=np.float64)
    q_adrs = np.asarray(m.jnt_qposadr[jids], dtype=np.int64)

    act_pos = np.empty((len(ts), 3), dtype=np.float64)
    act_rot = np.empty((len(ts), 3, 3), dtype=np.float64)
    act_tips = np.empty((len(ts), n_chains, 3), dtype=np.float64)
    act_q = np.empty((len(ts), len(jids)), dtype=np.float64)
    obj_pos_err = np.empty((len(ts),), dtype=np.float64)
    obj_rot_err = np.empty((len(ts),), dtype=np.float64)
    obj_tilt_err = np.empty((len(ts),), dtype=np.float64)
    chain_forces = np.zeros((len(ts), n_chains), dtype=np.float64)
    base_forces = np.zeros((len(ts),), dtype=np.float64)
    any_obj_forces = np.zeros((len(ts),), dtype=np.float64)

    for i, tv in enumerate(ts):
        o_idx = int(np.argmin(np.abs(rt_obs - float(tv))))
        if not bool(np.isfinite(si_obs[o_idx]).all()):
            raise ValueError('Non-finite observed state_integration encountered in review_rollout')
        mujoco.mj_resetData(m, d_priv)
        mujoco.mj_setState(m, d_priv, si_obs[o_idx], mujoco.mjtState.mjSTATE_INTEGRATION)
        if sc_obs is not None and o_idx < len(sc_obs) and int(m.nu) > 0 and sc_obs.shape[1] == int(m.nu):
            d_priv.ctrl[:] = sc_obs[o_idx]
        mujoco.mj_forward(m, d_priv)

        act_pos[i] = d_priv.xpos[root_bid]
        act_rot[i] = d_priv.xmat[root_bid].reshape(3, 3)
        act_tips[i] = d_priv.geom_xpos[tip_gids]
        act_q[i] = d_priv.qpos[q_adrs]
        for ps in passive_specs:
            ps['q_act'][i] = float(d_priv.qpos[ps['qadr']])

        if obj_bid is not None and obj_ref_pos is not None and obj_ref_rot is not None:
            r_act = Rotation.from_matrix(d_priv.xmat[obj_bid].reshape(3, 3))
            r_ref = obj_ref_rot[i]
            obj_pos_err[i] = float(np.linalg.norm(d_priv.xpos[obj_bid] - obj_ref_pos[i])) * 1e3
            obj_rot_err[i] = float(np.degrees(np.linalg.norm((r_act * r_ref.inv()).as_rotvec())))
            # Body-Z axis orientation discrepancy (ignoring spin around body Z)
            z_act = d_priv.xmat[obj_bid].reshape(3, 3)[:, 2]
            z_ref = r_ref.as_matrix()[:, 2]
            obj_tilt_err[i] = float(np.degrees(math.acos(float(np.clip(np.dot(z_act, z_ref), -1.0, 1.0)))))

        if obj_bodies or all_obj_bodies:
            for ci in range(int(d_priv.ncon)):
                con = d_priv.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                in_target = bool(obj_bodies) and ((b1 in obj_bodies) != (b2 in obj_bodies))
                in_any = bool(all_obj_bodies) and ((b1 in all_obj_bodies) != (b2 in all_obj_bodies))
                if not in_target and not in_any:
                    continue
                if in_target:
                    hg = g2 if b1 in obj_bodies else g1
                else:
                    hg = g2 if b1 in all_obj_bodies else g1
                c_idx = geom_to_chain.get(hg)
                is_hand_base = (c_idx is None) and (int(m.geom_bodyid[hg]) in hand_bodies)
                if c_idx is None and not is_hand_base:
                    continue
                wrench.fill(0.0)
                mujoco.mj_contactForce(m, d_priv, ci, wrench)
                fn = max(0.0, float(wrench[0]))
                if in_any:
                    any_obj_forces[i] += fn
                if in_target:
                    if c_idx is not None:
                        chain_forces[i, c_idx] += fn
                    else:
                        base_forces[i] += fn

    vid_pos = np.asarray(v_trk.pos_world_m, dtype=np.float64)
    vid_rot_mat = _quat_wxyz_to_rot(v_trk.quat_wxyz).as_matrix()
    vid_tips = np.asarray(fk_vid['xyz'], dtype=np.float64)

    wrist_pos_mm = np.linalg.norm(act_pos - vid_pos, axis=1) * 1e3
    wrist_dz_mm = (act_pos[:, 2] - vid_pos[:, 2]) * 1e3
    wrist_rot_deg = np.degrees(np.linalg.norm(Rotation.from_matrix(act_rot @ np.swapaxes(vid_rot_mat, 1, 2)).as_rotvec(), axis=1))
    joint_rms_deg = np.degrees(np.sqrt(np.mean((act_q - np.asarray(v_trk.joints_rad, dtype=np.float64)) ** 2, axis=1)))
    tips_world_mm = np.mean(np.linalg.norm(act_tips - vid_tips, axis=2), axis=1) * 1e3

    # Wrist-frame-subtracted pure chain posture error: p_local = R_world_from_wrist.T @ (p_world - pos_world)
    act_tips_local = np.einsum('tji,tkj->tki', act_rot, act_tips - act_pos[:, None, :])
    vid_tips_local = np.einsum('tji,tkj->tki', vid_rot_mat, vid_tips - vid_pos[:, None, :])
    posture_mm = np.mean(np.linalg.norm(act_tips_local - vid_tips_local, axis=2), axis=1) * 1e3

    review_decimals = 2  # existing summary precision

    def _triple(vec: np.ndarray) -> dict[str, float]:
        pk_i = int(np.argmax(vec))
        return {
            'mean': round(float(np.mean(vec)), review_decimals),
            'peak': round(float(vec[pk_i]), review_decimals),
            'peak_t_s': round(float(ts[pk_i]), 4),
        }

    out: dict[str, Any] = {
        'side': str(side),
        't_range_s': [round(t0, 6), round(t1, 6)],
        'n_samples': int(len(ts)),
        'wrist_pos_mm': _triple(wrist_pos_mm),
        'wrist_dz_mean_mm': round(float(np.mean(wrist_dz_mm)), 2),
        'wrist_rot_deg': _triple(wrist_rot_deg),
        'joint_rms_deg': _triple(joint_rms_deg),
        'posture_mm': _triple(posture_mm),
        'tips_world_mm': _triple(tips_world_mm),
    }

    # Per-chain endpoint comparison avoids hiding an isolated chain discrepancy behind the multi-chain mean.
    # reach_delta_at_local_peak_mm compares direct wrist-to-endpoint radial distance (negative = closer to wrist).
    if not (
        bool(np.isfinite(act_pos).all())
        and bool(np.isfinite(act_rot).all())
        and bool(np.isfinite(act_tips).all())
        and bool(np.isfinite(act_q).all())
        and bool(np.isfinite(vid_pos).all())
        and bool(np.isfinite(vid_rot_mat).all())
        and bool(np.isfinite(vid_tips).all())
        and bool(np.isfinite(posture_mm).all())
    ):
        raise ValueError('Non-finite observed or reference kinematic state encountered in review_rollout')

    local_delta = np.linalg.norm(act_tips_local - vid_tips_local, axis=2) * 1e3
    world_delta = np.linalg.norm(act_tips - vid_tips, axis=2) * 1e3
    reach_delta = (np.linalg.norm(act_tips_local, axis=2) - np.linalg.norm(vid_tips_local, axis=2)) * 1e3
    review_labels = (
        chain_labels
        if len(set(chain_labels)) == len(chain_labels)
        else [str(c['chain_id']) for c in chains]
    )
    out['chain_tip_review'] = {
        label: {
            'local_mm': _triple(local_delta[:, ci]),
            'world_mm': _triple(world_delta[:, ci]),
            'reach_delta_at_local_peak_mm': round(float(reach_delta[int(np.argmax(local_delta[:, ci])), ci]), 2),
        }
        for ci, label in enumerate(review_labels)
    }

    # Phase-stratified posture & wrist hotspots (pre_contact / contact / post_release) so non-contact
    # defects (curled chains before contact or stiff retract after release) are never masked by contact peaks.
    def _triple_sub(vec: np.ndarray, idxs: np.ndarray) -> dict[str, float]:
        sub = vec[idxs]
        rel_pk = int(np.argmax(sub))
        abs_pk = int(idxs[rel_pk])
        return {
            'mean': round(float(np.mean(sub)), 2),
            'peak': round(float(sub[rel_pk]), 2),
            'peak_t_s': round(float(ts[abs_pk]), 4),
        }

    def _summarize_phase(idxs: np.ndarray) -> dict[str, Any]:
        sub_local = local_delta[idxs, :]
        # Worst chain in this phase by peak local tip discrepancy
        per_ch_peak = np.max(sub_local, axis=0)
        w_ci = int(np.argmax(per_ch_peak))
        rel_t = int(np.argmax(sub_local[:, w_ci]))
        abs_t = int(idxs[rel_t])
        return {
            't_span_s': [round(float(ts[int(idxs[0])]), 4), round(float(ts[int(idxs[-1])]), 4)],
            'n_samples': int(idxs.size),
            'wrist_pos_mm': _triple_sub(wrist_pos_mm, idxs),
            'wrist_rot_deg': _triple_sub(wrist_rot_deg, idxs),
            'posture_mm': _triple_sub(posture_mm, idxs),
            'worst_chain': {
                'chain': review_labels[w_ci],
                'local_peak_mm': round(float(sub_local[rel_t, w_ci]), 2),
                'peak_t_s': round(float(ts[abs_t]), 4),
                'reach_delta_mm': round(float(reach_delta[abs_t, w_ci]), 2),
            },
        }

    phase_force_signal = (chain_forces.sum(axis=1) + base_forces) if obj_bid is not None else any_obj_forces
    phase_active_idx = np.flatnonzero(phase_force_signal > force_thr_f)
    phase_review: dict[str, Any] = {}
    if phase_active_idx.size > 0:
        first_c = int(phase_active_idx[0])
        last_c = int(phase_active_idx[-1])
        if first_c > 0:
            phase_review['pre_contact'] = _summarize_phase(np.arange(0, first_c, dtype=np.int64))
        phase_review['contact'] = _summarize_phase(np.arange(first_c, last_c + 1, dtype=np.int64))
        if last_c + 1 < len(ts):
            phase_review['post_release'] = _summarize_phase(np.arange(last_c + 1, len(ts), dtype=np.int64))
    else:
        phase_review['no_contact'] = _summarize_phase(np.arange(0, len(ts), dtype=np.int64))
    out['phase_review'] = phase_review

    timing_diag: dict[str, Any] = {
        'contact_onset_s': round(float(ts[int(phase_active_idx[0])]), 4) if phase_active_idx.size > 0 else None,
        'contact_end_s': round(float(ts[int(phase_active_idx[-1])]), 4) if phase_active_idx.size > 0 else None,
    }

    if obj_bid is not None:
        if not (
            bool(np.isfinite(obj_pos_err).all())
            and bool(np.isfinite(obj_rot_err).all())
            and bool(np.isfinite(obj_tilt_err).all())
            and bool(np.isfinite(chain_forces).all())
            and bool(np.isfinite(base_forces).all())
        ):
            raise ValueError('Non-finite object or contact-force state encountered in review_rollout')
        total_f = chain_forces.sum(axis=1) + base_forces
        active_idx = np.flatnonzero(total_f > force_thr_f)
        out['obj_id'] = str(obj_id)
        out['obj_pos_mm'] = _triple(obj_pos_err)
        out['obj_rot_deg'] = _triple(obj_rot_err)
        out['obj_tilt_deg'] = _triple(obj_tilt_err)
        chain_load_map = {
            lbl: round(float(np.mean(chain_forces[:, ci])), 3)
            for ci, lbl in enumerate(review_labels)
        }
        if float(np.max(base_forces)) > 0.0:
            chain_load_map['hand_base'] = round(float(np.mean(base_forces)), 3)
        out['chain_mean_load_n'] = chain_load_map
        out['load_span_s'] = (
            [round(float(ts[active_idx[0]]), 4), round(float(ts[active_idx[-1]]), 4)]
            if active_idx.size > 0
            else None
        )
        # Backtrace earliest drift onset before peak object error using dimensionally unified
        # surface-equivalent displacement (translation + compiled subtree bounding-radius * rotation).
        obj_rbound = max(
            (
                float(ctx.model.geom_rbound[g])
                for g in range(int(ctx.model.ngeom))
                if int(ctx.model.geom_bodyid[g]) in obj_bodies
            ),
            default=0.0,
        )
        if obj_rbound > 0.0:
            rot_surf_mm = obj_rbound * np.deg2rad(obj_rot_err) * 1e3
            combined = np.hypot(obj_pos_err, rot_surf_mm)
        else:
            combined = obj_pos_err if float(np.max(obj_pos_err)) > 0.0 else obj_rot_err
        pk_i = int(np.argmax(combined))
        pk_val = float(combined[pk_i])
        if pk_val > 0.0:
            onset_hits = np.flatnonzero(combined[: pk_i + 1] >= (pk_val * onset_frac_f))
            onset_i = int(onset_hits[0]) if onset_hits.size > 0 else 0
        else:
            onset_i = 0
        pre_start = int(np.searchsorted(ts, float(ts[onset_i]) - pre_win_f, side='left'))
        pre_sl = slice(min(pre_start, onset_i), onset_i + 1)
        post_sl = slice(onset_i, min(len(ts), pk_i + 1))
        out['onset_backtrace'] = {
            'onset_t_s': round(float(ts[onset_i]), 4),
            'peak_t_s': round(float(ts[pk_i]), 4),
            'lead_s': round(float(ts[pk_i] - ts[onset_i]), 4),
            'onset_fraction': round(onset_frac_f, 4),
            'pre_onset_window_s': round(pre_win_f, 4),
            'onset_obj_pos_mm': round(float(obj_pos_err[onset_i]), 2),
            'onset_obj_rot_deg': round(float(obj_rot_err[onset_i]), 2),
            'pre_onset_mean_load_n': round(float(np.mean(total_f[pre_sl])), 3),
            'post_onset_mean_load_n': round(float(np.mean(total_f[post_sl])), 3),
        }

        # Reference object motion onset & premature-contact diagnosis (SSOT DEFAULT_MIN_OBJECT_MOTION_M;
        # compare unrounded raw timestamps/indices BEFORE rounding so same-sample onset never false-triggers!)
        if obj_ref_pos is not None and obj_ref_rot is not None:
            from core.sim.passive_joints import DEFAULT_MIN_OBJECT_MOTION_M

            ref_pos_d = np.linalg.norm(obj_ref_pos - obj_ref_pos[0:1, :], axis=1)
            r0_inv = obj_ref_rot[0].inv()
            ref_rot_rad = np.linalg.norm((obj_ref_rot * r0_inv).as_rotvec(), axis=1)
            ref_surf_m = np.hypot(ref_pos_d, obj_rbound * ref_rot_rad) if obj_rbound > 0.0 else ref_pos_d
            ref_move_hits = np.flatnonzero(ref_surf_m >= float(DEFAULT_MIN_OBJECT_MOTION_M))
            ref_move_idx = int(ref_move_hits[0]) if ref_move_hits.size > 0 else None
            ref_move_raw_s = float(ts[ref_move_idx]) if ref_move_idx is not None else None
            timing_diag['ref_obj_motion_onset_s'] = round(ref_move_raw_s, 4) if ref_move_raw_s is not None else None
            if active_idx.size > 0 and ref_move_idx is not None and ref_move_raw_s is not None:
                c_on_idx = int(active_idx[0])
                c_on_raw_s = float(ts[c_on_idx])
                lead_s = round(c_on_raw_s - ref_move_raw_s, 4)
                timing_diag['contact_vs_ref_motion_lead_s'] = lead_s
                if c_on_idx < ref_move_idx and c_on_raw_s < ref_move_raw_s - 1e-9:
                    pre_slice = total_f[c_on_idx:ref_move_idx]
                    if pre_slice.size > 0:
                        timing_diag['premature_contact_before_ref_motion'] = {
                            'span_s': [round(c_on_raw_s, 4), round(ref_move_raw_s, 4)],
                            'early_by_s': round(ref_move_raw_s - c_on_raw_s, 4),
                            'mean_force_n': round(float(np.mean(pre_slice)), 3),
                            'peak_force_n': round(float(np.max(pre_slice)), 3),
                        }

    # Passive articulated joint timing offsets (q_actual vs q_ref milestone crossings, zero hardcoded joint names)
    if passive_specs:
        pj_timing: dict[str, Any] = {}
        for ps in passive_specs:
            q_r = ps['q_ref']
            q_a = ps['q_act']
            if not (bool(np.isfinite(q_r).all()) and bool(np.isfinite(q_a).all())):
                continue
            q_err = np.abs(q_a - q_r)
            pk_q_i = int(np.argmax(q_err))
            q0 = float(q_r[0])
            # Measure primary excursion direction from initial q0 to peak signed deviation in q_ref
            delta_r = q_r - q0
            pk_ex_i = int(np.argmax(np.abs(delta_r)))
            max_ex = float(delta_r[pk_ex_i])
            entry_pj: dict[str, Any] = {
                'joint_type': ps['joint_type'],
                'q_ref_span': [round(float(np.min(q_r)), 4), round(float(np.max(q_r)), 4)],
                'q_act_span': [round(float(np.min(q_a)), 4), round(float(np.max(q_a)), 4)],
                'q_err_max_abs': round(float(q_err[pk_q_i]), 4),
                'q_err_peak_t_s': round(float(ts[pk_q_i]), 4),
                'q_err_terminal': round(float(q_a[-1] - q_r[-1]), 4),
            }
            if abs(max_ex) > 1e-3:
                sgn = 1.0 if max_ex > 0.0 else -1.0
                prog_r = (q_r - q0) * sgn / abs(max_ex)
                prog_a = (q_a - q0) * sgn / abs(max_ex)

                def _first_cross(prog: np.ndarray, frac: float) -> float | None:
                    hits = np.flatnonzero(prog >= frac)
                    if hits.size == 0:
                        return None
                    hi = int(hits[0])
                    if hi == 0:
                        return float(ts[0])
                    p0, p1 = float(prog[hi - 1]), float(prog[hi])
                    if p1 > p0 + 1e-12:
                        u = (frac - p0) / (p1 - p0)
                        return float(ts[hi - 1] + u * (ts[hi] - ts[hi - 1]))
                    return float(ts[hi])

                for label_m, frac_m in (('onset_10pct', 0.10), ('mid_50pct', 0.50), ('late_80pct', 0.80)):
                    t_rm = _first_cross(prog_r, frac_m)
                    t_am = _first_cross(prog_a, frac_m)
                    if t_rm is not None:
                        entry_pj[f'ref_{label_m}_t_s'] = round(t_rm, 4)
                    if t_am is not None:
                        entry_pj[f'act_{label_m}_t_s'] = round(t_am, 4)
                    if t_rm is not None and t_am is not None:
                        # Negative = actual mechanism moves EARLY relative to demo; Positive = DELAYED
                        entry_pj[f'{label_m}_offset_s'] = round(t_am - t_rm, 4)
            pj_timing[ps['joint_name']] = entry_pj
        if pj_timing:
            timing_diag['passive_joints'] = pj_timing

    out['timing_diagnostics'] = timing_diag

    from ._kin_posture_free import reset_cost_mm

    cost = reset_cost_mm(
        act_pos - vid_pos,
        act_rot - vid_rot_mat,
        vid_tips_local,
        world_delta,
        review_decimals,
    )
    out['reset_cost_mm'] = {
        str(ch['chain_id']): _triple(cost[:, i]) for i, ch in enumerate(chains)
    }

    if include_trace_b:
        tr_dict: dict[str, list[float]] = {
            'times_s': [round(float(v), 4) for v in ts],
            'wrist_pos_mm': [round(float(v), 2) for v in wrist_pos_mm],
            'wrist_rot_deg': [round(float(v), 2) for v in wrist_rot_deg],
            'posture_mm': [round(float(v), 2) for v in posture_mm],
        }
        if obj_bid is not None:
            tr_dict['obj_tilt_deg'] = [round(float(v), 2) for v in obj_tilt_err]
            tr_dict['total_load_n'] = [round(float(v), 2) for v in (chain_forces.sum(axis=1) + base_forces)]
        out['trace'] = tr_dict
    return out


__all__ = [
    'polish_trajectory',
    'review_rollout',
    'sample_contact_loads',
]
