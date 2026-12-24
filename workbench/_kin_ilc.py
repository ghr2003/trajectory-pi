"""Iterative learning control (ILC) carry-pose trimming, single-hand retiming, and object-pivoted swings.

Design invariants (strictly embodiment-agnostic & white-box):
- Zero hardcoded digit names, actuator names, or object templates.
- Zero ``ctx.data`` mutation and zero hidden ``mj_step``: ``trim_carry_pose`` restores materialized
  native ``STEP_SERIES`` / ``STATES.npz`` states onto a single private ``mujoco.MjData(model)``
  and fails closed if ``t_range`` exceeds the observed rollout horizon.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import mujoco
import numpy as np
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
    _require_rollout_result,
    _rot_to_quat_wxyz,
)
from ._kin_hand_geom import _as_float_array
from .candidate import Candidate, RolloutResult, _copy_mutable_dense
from .kinematics_math import quat_hemisphere_align, quat_normalize_wxyz

# Physically grounded public defaults (all overridable via explicit keyword arguments):
# - _DEFAULT_TRIM_GAINS: conservative-to-strong proportional ILC update fractions
# - _DEFAULT_TRIM_RAMP_S: 0.22 s C^2 edge blend
# - _DEFAULT_TRIM_BLUR_S: 0.095 s low-pass filter on measured object pose error
# - _DEFAULT_TRIM_LEAD_S: 0.020 s (~2.5x nominal 8 ms control step) servo phase-lead compensation
# - _DEFAULT_LIMIT_M / _DEFAULT_LIMIT_DEG: bounded per-iteration step trust region (24 mm, 19 deg)
# - _DEFAULT_MAX_ERROR_DEG: 90 deg guard refusing ILC when the object has tumbled / lost grasp
# - _TRIM_SAMPLE_DT_S: 0.012 s (~1.5x 8 ms step) error sampling grid resolution
_DEFAULT_TRIM_GAINS: tuple[float, ...] = (0.35, 0.65, 0.95)
_DEFAULT_TRIM_RAMP_S: float = 0.22
_DEFAULT_TRIM_BLUR_S: float = 0.095
_DEFAULT_TRIM_LEAD_S: float = 0.02
_DEFAULT_LIMIT_M: float = 0.024
_DEFAULT_LIMIT_DEG: float = 19.0
_DEFAULT_MAX_ERROR_DEG: float = 90.0
_TRIM_SAMPLE_DT_S: float = 0.012


def trim_carry_pose(
    ctx: Any,
    kin_api: Any,
    row: RolloutResult,
    side: str,
    obj_id: Any,
    t_range: Sequence[float],
    *,
    gains: Sequence[float] = _DEFAULT_TRIM_GAINS,
    ramp_s: float = _DEFAULT_TRIM_RAMP_S,
    blur_s: float = _DEFAULT_TRIM_BLUR_S,
    lead_s: float = _DEFAULT_TRIM_LEAD_S,
    limit_m: float = _DEFAULT_LIMIT_M,
    limit_deg: float = _DEFAULT_LIMIT_DEG,
    position_weight: float = 1.0,
    rotation_weight: float = 1.0,
    pivot_weight: float = 1.0,
    max_error_deg: float = _DEFAULT_MAX_ERROR_DEG,
    hold_end: bool = False,
    sample_dt_s: float = _TRIM_SAMPLE_DT_S,
    relative_to: Any = None,
) -> list[Candidate]:
    """Smooth bounded inverse ILC update for 6D object/link pose drift (zero rollouts).

    Measures executed pose against ``ctx.kin.object_reference_track(obj_id)`` (or, when
    ``relative_to`` is given, aligns ``obj_id``'s pose relative to ``relative_to``'s live
    executed pose) on a private ``MjData``, smooths and phase-leads the error, bounds each
    update to ``(limit_m, limit_deg)``, and applies inverse wrist corrections pivoted about
    the object center while keeping chain commands unchanged.
    """
    tr_arr = _as_float_array('t_range', t_range).reshape(-1)
    if tr_arr.size != 2 or not bool(np.isfinite(tr_arr).all()) or float(tr_arr[1]) <= float(tr_arr[0]):
        raise ValueError(f't_range must be finite (t0, t1) with t1 > t0, got {t_range!r}')
    t0, t1 = float(tr_arr[0]), float(tr_arr[1])
    hold_end_b = _require_bool('hold_end', hold_end)
    gains_arr = _require_float_sequence('gains', gains)
    limit_m_f = _require_finite_float_not_bool('limit_m', limit_m, min_val=0.0, strict_min=True)
    limit_deg_f = _require_finite_float_not_bool('limit_deg', limit_deg, min_val=0.0, strict_min=True)
    max_err_deg_f = _require_finite_float_not_bool('max_error_deg', max_error_deg, min_val=0.0, strict_min=True)
    sample_dt_f = _require_finite_float_not_bool('sample_dt_s', sample_dt_s, min_val=0.0, strict_min=True)
    ramp_s_f = _require_finite_float_not_bool('ramp_s', ramp_s, min_val=0.0)
    blur_s_f = _require_finite_float_not_bool('blur_s', blur_s, min_val=0.0)
    pos_w_f = _require_finite_float_not_bool('position_weight', position_weight, min_val=0.0)
    rot_w_f = _require_finite_float_not_bool('rotation_weight', rotation_weight, min_val=0.0)
    piv_w_f = _require_finite_float_not_bool('pivot_weight', pivot_weight, min_val=0.0)
    lead_s_f = _require_finite_float_not_bool('lead_s', lead_s)

    row = _require_rollout_result(row, 'trim_carry_pose')
    obs = ctx._load_observed_rollout_states(row)
    rt_obs = obs['reference_times_s']
    si_obs = obs['state_integration']
    sc_obs = obs['state_ctrl']
    dt_tol = float(ctx.meta.get('dt_s') or 0.01) + 1e-6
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
    ix = np.flatnonzero((ref_t >= t0 - 1e-9) & (ref_t <= t1 + 1e-9))
    if ix.size < 6 or bool(np.any(np.diff(ref_t[ix]) <= 0.0)):
        raise ValueError('trim_carry_pose requires >= 6 strictly advancing reference steps without pauses')
    if hold_end_b and int(ix[-1]) != int(len(ref_t) - 1):
        raise ValueError('hold_end=True requires t_range[1] to reach the final command')
    t_sub = ref_t[ix]

    tr_o = kin_api.object_reference_track(obj_id)
    obj_bid = int(tr_o['body_id'])
    rel_bid: int | None = None
    tr_rel: dict[str, Any] | None = None
    if relative_to is not None:
        tr_rel = kin_api.object_reference_track(relative_to)
        rel_bid = int(tr_rel['body_id'])

    n_grid = max(6, int(float(np.ptp(t_sub)) / sample_dt_f) + 1)
    ts = np.linspace(float(t_sub[0]), float(t_sub[-1]), n_grid)
    m = ctx.model
    d_priv = mujoco.MjData(m)
    act_pos = np.empty((n_grid, 3), dtype=np.float64)
    act_quat = np.empty((n_grid, 4), dtype=np.float64)
    rel_act_pos = np.empty((n_grid, 3), dtype=np.float64) if rel_bid is not None else None
    rel_act_quat = np.empty((n_grid, 4), dtype=np.float64) if rel_bid is not None else None

    for k, tv in enumerate(ts):
        o_idx = int(np.argmin(np.abs(rt_obs - float(tv))))
        mujoco.mj_resetData(m, d_priv)
        mujoco.mj_setState(m, d_priv, si_obs[o_idx], mujoco.mjtState.mjSTATE_INTEGRATION)
        if sc_obs is not None and o_idx < len(sc_obs) and int(m.nu) > 0 and sc_obs.shape[1] == int(m.nu):
            d_priv.ctrl[:] = sc_obs[o_idx]
        mujoco.mj_forward(m, d_priv)
        act_pos[k] = d_priv.xpos[obj_bid]
        act_quat[k] = d_priv.xquat[obj_bid]
        if rel_bid is not None and rel_act_pos is not None and rel_act_quat is not None:
            rel_act_pos[k] = d_priv.xpos[rel_bid]
            rel_act_quat[k] = d_priv.xquat[rel_bid]

    ref_pos, ref_quat = _interp_pose_track(tr_o['times_s'], tr_o['pos_world_m'], tr_o['quat_wxyz'], ts)
    if tr_rel is not None and rel_act_pos is not None and rel_act_quat is not None:
        rel_ref_pos, rel_ref_quat = _interp_pose_track(tr_rel['times_s'], tr_rel['pos_world_m'], tr_rel['quat_wxyz'], ts)
        r_b_ref = _quat_wxyz_to_rot(rel_ref_quat)
        r_b_act = _quat_wxyz_to_rot(rel_act_quat)
        r_a_ref = _quat_wxyz_to_rot(ref_quat)
        r_rel_ref = r_b_ref.inv() * r_a_ref
        p_rel_ref = r_b_ref.inv().apply(ref_pos - rel_ref_pos)
        target_pos = rel_act_pos + r_b_act.apply(p_rel_ref)
        target_rot = r_b_act * r_rel_ref
        dp = target_pos - act_pos
        dr = (target_rot * _quat_wxyz_to_rot(act_quat).inv()).as_rotvec()
    else:
        dp = ref_pos - act_pos
        dr = (_quat_wxyz_to_rot(ref_quat) * _quat_wxyz_to_rot(act_quat).inv()).as_rotvec()
    max_ang_deg = float(np.degrees(np.max(np.linalg.norm(dr, axis=1))))
    if max_ang_deg > max_err_deg_f:
        raise ValueError(
            f'Object orientation error ({max_ang_deg:.1f} deg) exceeds max_error_deg={max_err_deg_f:.1f} deg; '
            'fix grasp acquisition or slip before ILC carry trimming'
        )

    dt_grid = float(np.mean(np.diff(ts)))

    def _smooth_and_bound(vec: np.ndarray, lim: float) -> np.ndarray:
        smoothed = gaussian_filter1d(vec, blur_s_f / dt_grid, axis=0, mode='nearest') if blur_s_f > 0.0 else vec
        t_lead = np.clip(t_sub + lead_s_f, float(ts[0]), float(ts[-1]))
        interp = np.column_stack([np.interp(t_lead, ts, smoothed[:, d]) for d in range(3)])
        norms = np.linalg.norm(interp, axis=1, keepdims=True)
        return interp * (float(lim) / np.maximum(float(lim), norms))

    if ramp_s_f > 0.0:
        r_arg = (t_sub - t_sub[0]) if hold_end_b else np.minimum(t_sub - t_sub[0], t_sub[-1] - t_sub)
        w = _quintic_ramp(r_arg / ramp_s_f)[:, None]
    else:
        w = np.ones((ix.size, 1), dtype=np.float64)

    trans = pos_w_f * w * _smooth_and_bound(dp, limit_m_f)
    turn = rot_w_f * w * _smooth_and_bound(dr, math.radians(limit_deg_f))

    p_orig = np.asarray(dense['wrist_position_world_m'][ix, h_slot], dtype=np.float64)
    q_orig = quat_normalize_wxyz(np.asarray(dense['wrist_quaternion_wxyz'][ix, h_slot], dtype=np.float64))
    r_orig = _quat_wxyz_to_rot(q_orig)
    obj_at_t = np.column_stack([np.interp(t_sub, ts, act_pos[:, d]) for d in range(3)])
    offset = p_orig - obj_at_t

    out_cands: list[Candidate] = []
    for g in gains_arr.tolist():
        rot_g = Rotation.from_rotvec(float(g) * turn)
        p_new = p_orig + float(g) * trans + piv_w_f * (rot_g.apply(offset) - offset)
        q_new = _rot_to_quat_wxyz(rot_g * r_orig)
        q_new[np.sum(q_new * q_orig, axis=1) < 0.0] *= -1.0

        d_new = _copy_mutable_dense(dense)
        pos_out = np.asarray(d_new['wrist_position_world_m'], dtype=np.float64).copy()
        quat_out = np.asarray(d_new['wrist_quaternion_wxyz'], dtype=np.float64).copy()
        pos_out[ix, h_slot] = p_new
        quat_out[ix, h_slot] = q_new
        d_new['wrist_position_world_m'] = pos_out
        d_new['wrist_quaternion_wxyz'] = quat_out
        rec = {
            'op': 'trim_carry_pose',
            'side': str(side),
            'obj_id': str(obj_id),
            'gain': round(float(g), 4),
            't_range_s': [round(t0, 6), round(t1, 6)],
        }
        if relative_to is not None:
            rec['relative_to'] = str(relative_to)
        out_cands.append(cand.with_dense(d_new, edit_record=rec))
    return out_cands


def retime_hand_window(
    ctx: Any,
    cand: Any,
    side: str,
    times_s: Sequence[float],
    delay_s: float,
) -> Candidate:
    """Smoothly delay (``delay_s > 0``) or advance (``delay_s < 0``) one hand over 4-knot envelope ``(on, full, fade, off)``."""
    if isinstance(delay_s, (bool, np.bool_)) or not math.isfinite(float(delay_s)):
        raise ValueError(f'delay_s must be finite float, got {delay_s!r}')
    t_env = _as_float_array('times_s', times_s).reshape(-1)
    if t_env.size != 4 or not bool(np.isfinite(t_env).all()):
        raise ValueError('times_s must be 4 finite floats (on, full, fade, off)')
    t_on, t_full, t_fade, t_off = [float(v) for v in t_env]
    if not (t_on < t_full <= t_fade < t_off):
        raise ValueError(f'Expected ordered 4-knot envelope on < full <= fade < off, got {times_s!r}')

    base_cand, dense_ro = _extract_cand_and_dense(cand)
    dense = _copy_mutable_dense(dense_ro)
    hand_order = list(dense.get('hand_order') or ())
    hand_slots = {str(s): i for i, s in enumerate(hand_order)}
    if str(side) not in hand_slots:
        raise ValueError(f'Unknown hand side {side!r}; available: {hand_order}')
    h_slot = hand_slots[str(side)]
    hand_meta = next((h for h in ctx.meta['hands'] if str(h.get('side')) == str(side)), None)
    if hand_meta is None:
        raise ValueError(f'Hand side {side!r} not found in ctx.meta["hands"]')
    aids = np.asarray(hand_meta['actuator_ids'], dtype=np.int64)

    t_ref = np.asarray(dense['reference_time_s'], dtype=np.float64)[:-1]
    if t_ref.size < 2 or bool(np.any(np.diff(t_ref) < 0.0)):
        raise ValueError('Candidate reference_time_s must be non-decreasing')
    w = _quintic_ramp((t_ref - t_on) / (t_full - t_on)) * _quintic_ramp((t_off - t_ref) / (t_off - t_fade))
    ix = np.flatnonzero(w > 0.0)
    if ix.size == 0:
        raise ValueError(f'No commands fall inside envelope [{t_on}, {t_off}]s')

    t_warped = t_ref[ix] - float(delay_s) * w[ix]
    if ix.size > 1 and bool(np.any(np.diff(t_warped) < 0.0)):
        min_ramp = min(t_full - t_on, t_off - t_fade)
        max_mono = min_ramp / 1.875
        raise ValueError(
            f'Retimed hand clock reversed (delay_s={float(delay_s):.4f}s vs min ramp {min_ramp:.4f}s; '
            f'max monotonic |delay_s| < ~{max_mono:.4f}s); lengthen ramp intervals or reduce |delay_s|'
        )

    def _interp_cols(arr: np.ndarray) -> np.ndarray:
        t_c = np.clip(t_warped, float(t_ref[0]), float(t_ref[-1]))
        return np.column_stack([np.interp(t_c, t_ref, arr[:, d]) for d in range(arr.shape[1])])

    p_all = np.asarray(dense['wrist_position_world_m'][:, h_slot], dtype=np.float64)
    q_all = quat_hemisphere_align(quat_normalize_wxyz(np.asarray(dense['wrist_quaternion_wxyz'][:, h_slot], dtype=np.float64)))
    a_all = np.asarray(dense['actuator_target'][:, aids], dtype=np.float64)

    p_new = _interp_cols(p_all)
    q_new = quat_normalize_wxyz(_interp_cols(q_all))
    q_orig = q_all[ix]
    q_new[np.sum(q_new * q_orig, axis=1) < 0.0] *= -1.0
    a_new = _interp_cols(a_all)

    m = ctx.model
    for j, aid in enumerate(aids.tolist()):
        if bool(m.actuator_ctrllimited[aid]):
            a_new[:, j] = _clip_f4_safe_1d(
                a_new[:, j], float(m.actuator_ctrlrange[aid, 0]), float(m.actuator_ctrlrange[aid, 1])
            )

    pos_out = np.asarray(dense['wrist_position_world_m'], dtype=np.float64).copy()
    quat_out = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64).copy()
    ctrl_out = np.asarray(dense['actuator_target'], dtype=np.float64).copy()
    pos_out[ix, h_slot] = p_new
    quat_out[ix, h_slot] = q_new
    ctrl_out[np.ix_(ix, aids)] = a_new
    dense['wrist_position_world_m'] = pos_out
    dense['wrist_quaternion_wxyz'] = quat_out
    dense['actuator_target'] = ctrl_out

    rec = {
        'op': 'retime_hand_window',
        'side': str(side),
        'times_s': [round(t_on, 6), round(t_full, 6), round(t_fade, 6), round(t_off, 6)],
        'delay_s': round(float(delay_s), 6),
    }
    return base_cand.with_dense(dense, edit_record=rec)


def swing_about_object(
    ctx: Any,
    kin_api: Any,
    cand: Any,
    side: str,
    obj_id: Any,
    times_s: Sequence[float],
    rotvec_deg: Sequence[float] | np.ndarray,
    *,
    translate_m: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> Candidate:
    """Apply smooth 4-knot world rotation (``rotvec_deg``) about ``obj_id``'s reference center plus ``translate_m``."""
    t_env = _as_float_array('times_s', times_s).reshape(-1)
    if t_env.size != 4 or not bool(np.isfinite(t_env).all()):
        raise ValueError('times_s must be 4 finite floats (on, full, fade, off)')
    t_on, t_full, t_fade, t_off = [float(v) for v in t_env]
    if not (t_on < t_full <= t_fade < t_off):
        raise ValueError(f'Expected ordered 4-knot envelope on < full <= fade < off, got {times_s!r}')
    rv_deg = _as_float_array('rotvec_deg', rotvec_deg).reshape(-1)
    tr_m = _as_float_array('translate_m', translate_m).reshape(-1)
    if rv_deg.size != 3 or tr_m.size != 3 or not (bool(np.isfinite(rv_deg).all()) and bool(np.isfinite(tr_m).all())):
        raise ValueError('rotvec_deg and translate_m must each be finite 3-vectors')

    base_cand, dense_ro = _extract_cand_and_dense(cand)
    dense = _copy_mutable_dense(dense_ro)
    hand_order = list(dense.get('hand_order') or ())
    hand_slots = {str(s): i for i, s in enumerate(hand_order)}
    if str(side) not in hand_slots:
        raise ValueError(f'Unknown hand side {side!r}; available: {hand_order}')
    h_slot = hand_slots[str(side)]

    t_ref = np.asarray(dense['reference_time_s'], dtype=np.float64)[:-1]
    w = _quintic_ramp((t_ref - t_on) / (t_full - t_on)) * _quintic_ramp((t_off - t_ref) / (t_off - t_fade))
    ix = np.flatnonzero(w > 0.0)
    if ix.size == 0:
        raise ValueError(f'No commands fall inside envelope [{t_on}, {t_off}]s')

    tr_o = kin_api.object_reference_track(obj_id)
    obj_p, _ = _interp_pose_track(tr_o['times_s'], tr_o['pos_world_m'], tr_o['quat_wxyz'], t_ref[ix])
    w_col = w[ix, None]
    rot_w = Rotation.from_rotvec(w_col * np.deg2rad(rv_deg)[None, :])

    p_orig = np.asarray(dense['wrist_position_world_m'][ix, h_slot], dtype=np.float64)
    q_orig = quat_normalize_wxyz(np.asarray(dense['wrist_quaternion_wxyz'][ix, h_slot], dtype=np.float64))
    p_new = obj_p + rot_w.apply(p_orig - obj_p) + w_col * tr_m[None, :]
    q_new = _rot_to_quat_wxyz(rot_w * _quat_wxyz_to_rot(q_orig))
    q_new[np.sum(q_new * q_orig, axis=1) < 0.0] *= -1.0

    pos_out = np.asarray(dense['wrist_position_world_m'], dtype=np.float64).copy()
    quat_out = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64).copy()
    pos_out[ix, h_slot] = p_new
    quat_out[ix, h_slot] = q_new
    dense['wrist_position_world_m'] = pos_out
    dense['wrist_quaternion_wxyz'] = quat_out

    rec = {
        'op': 'swing_about_object',
        'side': str(side),
        'obj_id': str(obj_id),
        'times_s': [round(t_on, 6), round(t_full, 6), round(t_fade, 6), round(t_off, 6)],
        'rotvec_deg': [round(float(v), 4) for v in rv_deg],
        'translate_m': [round(float(v), 6) for v in tr_m],
    }
    return base_cand.with_dense(dense, edit_record=rec)


__all__ = [
    'retime_hand_window',
    'swing_about_object',
    'trim_carry_pose',
]
