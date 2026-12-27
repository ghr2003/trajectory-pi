"""White-box 1-DoF articulated mechanism drive solver, base stabilization, and multi-knot drive compiler.

Design invariants (strictly white-box, fail-closed, embodiment-agnostic, 5-red-line compliant):
- Uses exact constraint-free RNE generalized demand (``_kin_articulated_core.mechanism_generalized_demand``)
  including real finite-difference ``(qdot, qddot)`` and breakaway ``dof_frictionloss``.
- Handles gravity-opposed, zero-gravity, and gravity-assisted motion cleanly: never amplifies gravity
  during gravity-assisted motion (supports explicit ``assist_mode='brake'`` vs ``'coast'``).
- Verifies actual actuator-realizable contact forces via ``force_to_ctrl_delta`` (``clamped_torque_nm``)
  and optional 6-DoF ``mjTRN_SITE`` wrist compliance feedforward; fails closed on zero-Jacobian contacts
  or actuator saturation rather than falsely returning ``ok=True``.
- Never silently swallows missing reference tracks or infeasible drive knots.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from ._kin_articulated_core import (
    DEFAULT_CONE_SIDES,
    apply_free_base_pose,
    as_float_array,
    body_has_free_joint,
    collect_subtree_ids,
    effective_pair_friction,
    evaluate_planar_support,
    interp_pose_track_local,
    mechanism_generalized_demand,
    recover_passive_joint_q_track,
    require_bool,
    require_finite_float,
    require_float_seq,
    resolve_contact_geom_token,
    resolve_entity_support_params,
    resolve_mechanism_record,
    resolve_side_geoms,
    unpack_kf,
)
from ._kin_contact_ik import (
    fit_contact_keyframe,
    interpolate_hand_path,
    sample_hand_keyframe,
    transport_hand_keyframe,
)
from ._kin_hand_geom import (
    compute_wrist_compliance_feedforward,
    get_static_meta_fast,
    resolve_wrist_site_actuators,
)
from .candidate import Candidate
from .kinematics_math import Pose, quat_normalize_wxyz

# Publicly exposed, overridable solver defaults (zero hidden thresholds).
DEFAULT_SAFETY_FACTOR: float = 1.5
DEFAULT_CONTACT_DISTANCE_M: float = 0.015
DEFAULT_MAX_WRIST_FF_M: float = 0.03
DEFAULT_MAX_WRIST_FF_RAD: float = 0.25


def _quat_wxyz_to_rot(q_wxyz: Any) -> Rotation:
    q = quat_normalize_wxyz(np.asarray(q_wxyz, dtype=np.float64))
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def _rot_to_quat_wxyz(rot: Rotation) -> np.ndarray:
    xyzw = np.asarray(rot.as_quat(), dtype=np.float64)
    return quat_normalize_wxyz(np.roll(xyzw, 1))


def _resolve_hand_meta_entry(ctx: Any, side: str) -> Mapping[str, Any]:
    meta = get_static_meta_fast(ctx)
    for h in (meta.get('hands') or ()):
        if isinstance(h, Mapping) and str(h.get('side') or '') == str(side):
            return h
    return {}


def _hand_has_wrist_site_ff(ctx: Any, side: str, *, wrist_feedforward: bool) -> bool:
    if not wrist_feedforward:
        return False
    h_meta = _resolve_hand_meta_entry(ctx, side)
    root_bid = h_meta.get('body_id')
    if root_bid is None:
        return False
    return len(resolve_wrist_site_actuators(ctx.model, int(root_bid), h_meta)) == 6


def _contact_finger_controllability(
    ctx: Any,
    kin_api: Any,
    side: str,
    p_h: np.ndarray,
    q_h: np.ndarray,
    u_h: np.ndarray,
    gids: Sequence[int],
    pts_w: np.ndarray,
    test_dirs: np.ndarray,
) -> list[bool]:
    """Return per-contact boolean indicating whether finger servos have non-zero Jacobian along ``test_dirs[k]``."""
    m = ctx.model
    body_ids = [int(m.geom_bodyid[int(g)]) for g in gids]
    fc_probe = kin_api.force_to_ctrl_delta(
        side,
        p_h,
        q_h,
        u_h,
        body_ids,
        pts_w,
        test_dirs,
        clip_to_bounds=False,
    )
    norms = np.asarray(fc_probe['per_contact_torque_norm_nm'][0], dtype=np.float64)
    return [bool(float(norms[k]) > 1e-9) for k in range(len(gids))]


def _evaluate_hand_force_realization(
    ctx: Any,
    kin_api: Any,
    side: str,
    p_h: np.ndarray,
    q_h: np.ndarray,
    u_h: np.ndarray,
    body_ids: Sequence[int],
    pts_w: np.ndarray,
    forces_w: np.ndarray,
    *,
    clip_to_bounds: bool,
    wrist_feedforward: bool,
    max_wrist_ff_m: float,
    max_wrist_ff_rad: float,
) -> dict[str, Any]:
    """Map desired contact forces to finger ``ctrl`` + optional 6-DoF wrist FF and verify exact per-contact realizability."""
    m = ctx.model
    fc_res = kin_api.force_to_ctrl_delta(
        side,
        p_h,
        q_h,
        u_h,
        list(body_ids),
        pts_w,
        forces_w,
        clip_to_bounds=clip_to_bounds,
    )
    tau_req_f = np.asarray(fc_res['joint_torque_nm'][0], dtype=np.float64)
    tau_clamp_f = np.asarray(fc_res['clamped_torque_nm'][0], dtype=np.float64)
    per_c_tau_norm = np.asarray(fc_res['per_contact_torque_norm_nm'][0], dtype=np.float64)
    f_sat = bool(np.any(fc_res['force_saturated']))
    c_sat = bool(np.any(fc_res['ctrl_saturated']))
    ctrl_out = np.asarray(fc_res['ctrl_target'][0], dtype=np.float64).copy()

    wff: dict[str, Any] = {
        'applied': False,
        'dp_m': np.zeros(3, dtype=np.float64),
        'dr_rad': np.zeros(3, dtype=np.float64),
        'achieved_wrench_world': np.zeros(6, dtype=np.float64),
        'realization_ratio': 0.0,
        'force_saturated': False,
        'stroke_clamped': False,
    }
    p_out = p_h.copy()
    q_out = q_h.copy()
    force_norm_total = float(np.linalg.norm(forces_w))
    if wrist_feedforward and force_norm_total > 1e-12:
        h_meta = _resolve_hand_meta_entry(ctx, side)
        root_bid = h_meta.get('body_id')
        if root_bid is not None:
            root_jnt = body_has_free_joint(m, int(root_bid))
            if root_jnt is not None:
                f_net = np.sum(forces_w, axis=0)
                t_net = np.sum(np.cross(pts_w - p_h[None, :], forces_w), axis=0)
                wff = compute_wrist_compliance_feedforward(
                    m,
                    int(root_bid),
                    int(root_jnt),
                    p_h,
                    q_h,
                    np.concatenate([f_net, t_net]),
                    hand_meta=h_meta,
                    max_pos_m=max_wrist_ff_m,
                    max_rot_rad=max_wrist_ff_rad,
                )
                if wff['applied']:
                    p_out = p_h + np.asarray(wff['dp_m'], dtype=np.float64)
                    q_out = _rot_to_quat_wxyz(Rotation.from_rotvec(wff['dr_rad']) * _quat_wxyz_to_rot(q_h))

    if force_norm_total <= 1e-12:
        return {
            'alpha_total': 1.0,
            'unactuated': False,
            'unactuated_contact_indices': [],
            'forces_achieved': np.zeros_like(forces_w),
            'pos_m': p_out,
            'quat_wxyz': q_out,
            'ctrl': ctrl_out,
            'force_saturated': f_sat,
            'ctrl_saturated': c_sat,
            'wrist_ff_applied': bool(wff['applied']),
            'wrist_pos_ff_m': np.asarray(wff['dp_m'], dtype=np.float64),
            'wrist_rot_ff_rad': np.asarray(wff['dr_rad'], dtype=np.float64),
            'wrist_force_saturated': bool(wff['force_saturated']),
            'wrist_stroke_clamped': bool(wff['stroke_clamped']),
            'fc_res': fc_res,
        }

    loaded_j = [j for j in range(tau_req_f.size) if abs(float(tau_req_f[j])) > 1e-9]
    if loaded_j:
        alpha_finger = min(
            max(0.0, min(1.0, float(tau_clamp_f[j]) / float(tau_req_f[j])))
            for j in loaded_j
        )
    elif wff['applied']:
        alpha_finger = 1.0
    else:
        alpha_finger = 0.0

    # Per-contact controllability check: when 6-DoF wrist FF is absent, EVERY loaded contact k
    # must individually load at least one chain actuator (||J_k^T f_k|| > 1e-9); otherwise that
    # contact exerts ZERO physical preload (never mask an unactuated root/locked pad behind another pad!).
    n_contacts = int(forces_w.shape[0])
    unactuated_indices: list[int] = []
    actuated_mask = np.ones(n_contacts, dtype=bool)
    if not wff['applied']:
        for k in range(n_contacts):
            if float(np.linalg.norm(forces_w[k])) > 1e-12 and float(per_c_tau_norm[k]) <= 1e-9:
                unactuated_indices.append(k)
                actuated_mask[k] = False

    alpha_act = min(alpha_finger, float(wff['realization_ratio'])) if wff['applied'] else alpha_finger
    forces_ach = np.where(actuated_mask[:, None], float(alpha_act) * forces_w, 0.0)
    req_mag_sum = float(np.sum(np.linalg.norm(forces_w, axis=1)))
    ach_mag_sum = float(np.sum(np.linalg.norm(forces_ach, axis=1)))
    alpha_eff = (ach_mag_sum / req_mag_sum) if req_mag_sum > 1e-12 else 1.0
    return {
        'alpha_total': float(alpha_eff),
        'unactuated': bool(len(unactuated_indices) > 0),
        'unactuated_contact_indices': unactuated_indices,
        'forces_achieved': forces_ach,
        'pos_m': p_out,
        'quat_wxyz': q_out,
        'ctrl': ctrl_out,
        'force_saturated': f_sat,
        'ctrl_saturated': c_sat,
        'wrist_ff_applied': bool(wff['applied']),
        'wrist_pos_ff_m': np.asarray(wff['dp_m'], dtype=np.float64),
        'wrist_rot_ff_rad': np.asarray(wff['dr_rad'], dtype=np.float64),
        'wrist_force_saturated': bool(wff['force_saturated']),
        'wrist_stroke_clamped': bool(wff['stroke_clamped']),
        'fc_res': fc_res,
    }


def solve_mechanism_drive(
    ctx: Any,
    kin_api: Any,
    side: str,
    joint_or_part: Any,
    keyframe: Mapping[str, Any],
    *,
    target_tau_q: float | None = None,
    target_q_delta: float | None = None,
    q_current: float | None = None,
    qdot: float = 0.0,
    qddot: float = 0.0,
    base_pose: Any = None,
    contact_geoms: Sequence[int | str] | None = None,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    min_drive_effort: float = 0.0,
    contact_distance_m: float = DEFAULT_CONTACT_DISTANCE_M,
    assist_mode: str = 'brake',
    wrist_feedforward: bool = True,
    max_wrist_ff_m: float = DEFAULT_MAX_WRIST_FF_M,
    max_wrist_ff_rad: float = DEFAULT_MAX_WRIST_FF_RAD,
    clip_to_bounds: bool = True,
) -> dict[str, Any]:
    """Compute unilateral 1-DoF contact forces and verified actuator preload to drive a passive hinge/slide."""
    m = ctx.model
    nu = int(m.nu)
    sf = require_finite_float('safety_factor', safety_factor, min_val=0.0, strict_min=True)
    min_eff = require_finite_float('min_drive_effort', min_drive_effort, min_val=0.0)
    dist_thr = require_finite_float('contact_distance_m', contact_distance_m, min_val=0.0)
    max_dp = require_finite_float('max_wrist_ff_m', max_wrist_ff_m, min_val=0.0, strict_min=True)
    max_dr = require_finite_float('max_wrist_ff_rad', max_wrist_ff_rad, min_val=0.0, strict_min=True)
    do_clip = require_bool('clip_to_bounds', clip_to_bounds)
    do_wff = require_bool('wrist_feedforward', wrist_feedforward)
    mode_s = str(assist_mode).strip().lower()
    if mode_s not in ('brake', 'coast'):
        raise ValueError(f"assist_mode must be 'brake' or 'coast', got {assist_mode!r}")

    rec = resolve_mechanism_record(ctx, joint_or_part)
    jid = int(rec['joint_id'])
    dof = int(m.jnt_dofadr[jid])
    qadr = int(m.jnt_qposadr[jid])
    child_bid = int(rec['body_id'])
    root_bid = int(rec['root_body_id'])
    p_h, q_h, u_h, t_s = unpack_kf(keyframe, nu)

    sign_dir = 0.0
    if target_tau_q is not None:
        tau_explicit = require_finite_float('target_tau_q', target_tau_q)
        sign_dir = 1.0 if tau_explicit > 1e-12 else (-1.0 if tau_explicit < -1e-12 else 0.0)
    elif target_q_delta is not None:
        dq_val = require_finite_float('target_q_delta', target_q_delta)
        sign_dir = 1.0 if dq_val > 0.0 else (-1.0 if dq_val < 0.0 else 0.0)

    demand_doc = mechanism_generalized_demand(
        ctx,
        rec['joint_id'],
        q_target=q_current,
        qdot=qdot,
        qddot=qddot,
        motion_dir=sign_dir if sign_dir != 0.0 else None,
        base_pose=base_pose,
    )
    tau_dyn = float(demand_doc['tau_required'])
    gravity_assisted = False
    if target_tau_q is not None:
        tau_req = float(tau_explicit)
    elif sign_dir == 0.0:
        tau_req = tau_dyn * sf
    elif sign_dir * tau_dyn >= 0.0:
        # Gravity-opposed or zero-gravity mechanism: scale resistive dynamic demand cleanly with sf.
        tau_req = sign_dir * max(abs(tau_dyn) * sf, min_eff)
    else:
        # Gravity/spring already assists motion along sign_dir (sign_dir * tau_dyn < 0):
        # NEVER amplify assisting gravity downward. Either brake at exact tau_dyn or coast at min_drive_effort.
        gravity_assisted = True
        tau_req = tau_dyn if mode_s == 'brake' else (sign_dir * min_eff)

    has_wrist_ff = _hand_has_wrist_site_ff(ctx, side, wrist_feedforward=do_wff)
    all_side_gids = resolve_side_geoms(m, kin_api.chains, side, include_root_geoms=True)
    valid_gset = set(all_side_gids)
    if contact_geoms is not None:
        gids = [resolve_contact_geom_token(m, kin_api.chains, side, g, valid_gset) for g in contact_geoms]
    else:
        # Without 6-DoF wrist compliance, exclude unactuated palm/root geoms from default auto-selection.
        gids = resolve_side_geoms(m, kin_api.chains, side, include_root_geoms=has_wrist_ff)

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    apply_free_base_pose(m, d, root_bid, base_pose)
    if q_current is not None:
        d.qpos[qadr] = require_finite_float('q_current', q_current)
    mujoco.mj_kinematics(m, d)
    child_pose7 = np.concatenate([
        np.asarray(d.xpos[child_bid], dtype=np.float64),
        quat_normalize_wxyz(np.asarray(d.xquat[child_bid], dtype=np.float64)),
    ])
    g_res = kin_api.hand_gaps(side, p_h, q_h, u_h, child_bid, child_pose7, gids)
    gaps_v = np.asarray(g_res['gap'][0], dtype=np.float64)
    pts_w = np.asarray(g_res['point'][0], dtype=np.float64)
    n_out = np.asarray(g_res['gradient'][0, :, :3], dtype=np.float64)
    obj_hits = [int(x) for x in np.asarray(g_res['obj_geom'][0]).reshape(-1).tolist()]

    valid_idx = [
        i for i in range(len(gids))
        if math.isfinite(float(gaps_v[i])) and bool(np.isfinite(pts_w[i]).all()) and bool(np.isfinite(n_out[i]).all())
    ]
    if not valid_idx:
        return {
            'ok': False,
            'reason': 'no_valid_surface_witness',
            'joint_id': int(jid),
            'joint_name': rec['joint_name'],
            'tau_required': float(tau_req),
            'tau_achieved': 0.0,
            'gravity_assisted': bool(gravity_assisted),
            'counterexample': {'candidate_geoms': gids},
        }
    if contact_geoms is None:
        near = [i for i in valid_idx if float(gaps_v[i]) <= dist_thr]
        if not near:
            near = [min(valid_idx, key=lambda i: (float(gaps_v[i]), gids[i]))]
        else:
            near.sort(key=lambda i: (float(gaps_v[i]), gids[i]))
        if not has_wrist_ff and len(near) > 1:
            n_gids = [gids[i] for i in near]
            n_pts = pts_w[near]
            n_dirs = -n_out[near]
            ctrl_flags = _contact_finger_controllability(ctx, kin_api, side, p_h, q_h, u_h, n_gids, n_pts, n_dirs)
            act_near = [i for i, ok_c in zip(near, ctrl_flags) if ok_c]
            if act_near:
                near = act_near
        valid_idx = near

    sel_gids = [gids[i] for i in valid_idx]
    sel_pts = pts_w[valid_idx]
    sel_n_in = -n_out[valid_idx]
    sel_mus = [
        effective_pair_friction(m, gids[i], obj_hits[i])
        if obj_hits[i] >= 0
        else max(0.0, float(m.geom_friction[gids[i], 0]))
        for i in valid_idx
    ]

    mujoco.mj_comPos(m, d)
    jacp = np.zeros((3, int(m.nv)), dtype=np.float64)
    lever_diag: list[dict[str, Any]] = []
    kept_idx: list[int] = []
    kept_jq: list[np.ndarray] = []
    ray_vecs: list[np.ndarray] = []
    ray_tau: list[float] = []
    sides = DEFAULT_CONE_SIDES

    for idx_k, (gid, pt_k, n_in_k, mu_k) in enumerate(zip(sel_gids, sel_pts, sel_n_in, sel_mus)):
        n_norm = float(np.linalg.norm(n_in_k))
        if n_norm <= 1e-12:
            continue
        nu_k = n_in_k / n_norm
        jacp.fill(0.0)
        mujoco.mj_jac(m, d, jacp, None, pt_k, child_bid)
        jq_k = jacp[:, dof].copy()

        ref_ax = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(nu_k)))]
        t1 = np.cross(nu_k, ref_ax)
        t1 = t1 / max(float(np.linalg.norm(t1)), 1e-15)
        t2 = np.cross(nu_k, t1)
        normal_lev = float(np.dot(jq_k, nu_k))
        tang_lev = float(np.hypot(np.dot(jq_k, t1), np.dot(jq_k, t2)))
        kept_idx.append(idx_k)
        kept_jq.append(jq_k)
        lever_diag.append({
            'geom_id': int(gid),
            'gap_mm': round(float(gaps_v[valid_idx[idx_k]]) * 1e3, 3),
            'friction_mu': round(float(mu_k), 4),
            'normal_leverage': round(normal_lev, 6),
            'max_cone_leverage_pos': round(normal_lev + float(mu_k) * tang_lev, 6),
            'max_cone_leverage_neg': round(normal_lev - float(mu_k) * tang_lev, 6),
        })
        for s_i in range(sides):
            th = (2.0 * math.pi * s_i) / float(sides)
            ray_f = nu_k + float(mu_k) * (math.cos(th) * t1 + math.sin(th) * t2)
            ray_vecs.append(ray_f)
            ray_tau.append(float(np.dot(jq_k, ray_f)))

    if not ray_vecs:
        return {
            'ok': False,
            'reason': 'degenerate_contact_normals',
            'joint_id': int(jid),
            'joint_name': rec['joint_name'],
            'tau_required': float(tau_req),
            'tau_achieved': 0.0,
            'gravity_assisted': bool(gravity_assisted),
            'counterexample': {'contacts': lever_diag},
        }

    tau_row = np.asarray(ray_tau, dtype=np.float64).reshape(1, -1)
    req_dir = 1.0 if tau_req > 1e-12 else (-1.0 if tau_req < -1e-12 else sign_dir)
    if (req_dir > 0.0 and float(np.max(tau_row)) <= 1e-12) or (
        req_dir < 0.0 and float(np.min(tau_row)) >= -1e-12
    ):
        reason_s = (
            'gravity_assisted_cannot_brake_from_contact_side'
            if (gravity_assisted and mode_s == 'brake')
            else 'zero_leverage_or_cone_infeasible'
        )
        return {
            'ok': False,
            'reason': reason_s,
            'joint_id': int(jid),
            'joint_name': rec['joint_name'],
            'tau_required': float(tau_req),
            'tau_achieved': 0.0,
            'unit': demand_doc['unit'],
            'gravity_assisted': bool(gravity_assisted),
            'tau_dynamic_demand': float(tau_dyn),
            'counterexample': {
                'contacts': lever_diag,
                'max_ray_tau_per_n': float(np.max(tau_row)),
                'min_ray_tau_per_n': float(np.min(tau_row)),
            },
        }

    k_rays = int(tau_row.shape[1])
    lp = linprog(
        np.ones(k_rays, dtype=np.float64),
        A_eq=tau_row,
        b_eq=np.array([tau_req], dtype=np.float64),
        bounds=(0.0, None),
        method='highs',
    )
    if not lp.success or lp.x is None:
        return {
            'ok': False,
            'reason': 'zero_leverage_or_cone_infeasible',
            'joint_id': int(jid),
            'joint_name': rec['joint_name'],
            'tau_required': float(tau_req),
            'tau_achieved': 0.0,
            'unit': demand_doc['unit'],
            'gravity_assisted': bool(gravity_assisted),
            'tau_dynamic_demand': float(tau_dyn),
            'counterexample': {
                'contacts': lever_diag,
                'max_ray_tau_per_n': float(np.max(tau_row)),
                'min_ray_tau_per_n': float(np.min(tau_row)),
            },
        }

    x_sol = np.asarray(lp.x, dtype=np.float64)
    ray_mat = np.asarray(ray_vecs, dtype=np.float64)
    n_sel = len(kept_idx)
    kept_gids = [sel_gids[i] for i in kept_idx]
    kept_pts = sel_pts[kept_idx]
    kept_n_in = sel_n_in[kept_idx]
    forces_w = np.zeros((n_sel, 3), dtype=np.float64)
    for idx_k in range(n_sel):
        sl = slice(idx_k * sides, (idx_k + 1) * sides)
        forces_w[idx_k] = x_sol[sl] @ ray_mat[sl]

    body_ids = [int(m.geom_bodyid[gid]) for gid in kept_gids]
    real = _evaluate_hand_force_realization(
        ctx,
        kin_api,
        side,
        p_h,
        q_h,
        u_h,
        body_ids,
        kept_pts,
        forces_w,
        clip_to_bounds=do_clip,
        wrist_feedforward=do_wff,
        max_wrist_ff_m=max_dp,
        max_wrist_ff_rad=max_dr,
    )
    forces_ach = np.asarray(real['forces_achieved'], dtype=np.float64)
    tau_achieved = float(sum(float(np.dot(kept_jq[k], forces_ach[k])) for k in range(n_sel)))

    subtree = collect_subtree_ids(m, root_bid)
    sub_mass = float(np.sum(m.body_mass[subtree]))
    asm_com = (
        np.average(d.xipos[subtree], weights=m.body_mass[subtree], axis=0)
        if sub_mass > 0.0
        else np.asarray(d.xipos[root_bid], dtype=np.float64)
    )
    net_f = np.sum(forces_ach, axis=0)
    net_t = np.sum(np.cross(kept_pts - asm_com[None, :], forces_ach), axis=0)

    kf_out = {
        't_s': t_s,
        'pos_m': real['pos_m'].copy(),
        'quat_wxyz': real['quat_wxyz'].copy(),
        'ctrl': real['ctrl'].copy(),
        'obj_pose': child_pose7.copy(),
        'obj_pose_obj_id': rec['body_name'],
    }
    ok_flag = True
    reason_out = 'feasible'
    if abs(tau_req) > 1e-9:
        if real['unactuated']:
            ok_flag = False
            reason_out = 'unactuated_contact_zero_jacobian'
        elif real['alpha_total'] < 1.0 - 1e-6:
            ok_flag = False
            reason_out = 'actuator_saturated'

    out_doc: dict[str, Any] = {
        'ok': bool(ok_flag),
        'reason': reason_out,
        'joint_id': int(jid),
        'joint_name': rec['joint_name'],
        'joint_type': rec['joint_type'],
        'unit': demand_doc['unit'],
        'tau_required': float(tau_req),
        'tau_achieved': float(tau_achieved),
        'tau_dynamic_demand': float(tau_dyn),
        'gravity_assisted': bool(gravity_assisted),
        'assist_mode': mode_s,
        'realization_ratio': round(float(real['alpha_total']), 6),
        'keyframe': kf_out,
        'geom_ids': kept_gids,
        'contact_points_world_m': kept_pts.copy(),
        'contact_forces_world_n': forces_ach.copy(),
        'requested_contact_forces_world_n': forces_w.copy(),
        'normal_forces_n': [
            float(np.dot(forces_ach[k], kept_n_in[k] / max(float(np.linalg.norm(kept_n_in[k])), 1e-15)))
            for k in range(n_sel)
        ],
        'net_applied_wrench_on_assembly_world': np.concatenate([net_f, net_t]).tolist(),
        'force_saturated': bool(real['force_saturated']),
        'ctrl_saturated': bool(real['ctrl_saturated']),
        'wrist_ff_applied': bool(real['wrist_ff_applied']),
        'wrist_force_saturated': bool(real['wrist_force_saturated']),
        'wrist_stroke_clamped': bool(real['wrist_stroke_clamped']),
        'contacts': lever_diag,
    }
    if not ok_flag:
        out_doc['counterexample'] = {
            'reason': reason_out,
            'realization_ratio': float(real['alpha_total']),
            'tau_required': float(tau_req),
            'tau_achieved': float(tau_achieved),
            'contacts': lever_diag,
        }
    return out_doc


def solve_base_stabilization(
    ctx: Any,
    kin_api: Any,
    hold_side: str,
    root_entity: Any,
    hold_keyframe: Mapping[str, Any],
    applied_wrench_world: Any,
    *,
    base_pose: Any = None,
    passive_qpos: Mapping[int | str, float] | None = None,
    support_normal_world: Any = None,
    support_friction_mu: float | None = None,
    contact_geoms: Sequence[int | str] | None = None,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    contact_distance_m: float = DEFAULT_CONTACT_DISTANCE_M,
    wrist_feedforward: bool = True,
    max_wrist_ff_m: float = DEFAULT_MAX_WRIST_FF_M,
    max_wrist_ff_rad: float = DEFAULT_MAX_WRIST_FF_RAD,
    clip_to_bounds: bool = True,
) -> dict[str, Any]:
    """Compute minimal downward stabilizing preload and verify actual actuator-realizable no-slip margin."""
    m = ctx.model
    nu = int(m.nu)
    sf = require_finite_float('safety_factor', safety_factor, min_val=1.0)
    dist_thr = require_finite_float('contact_distance_m', contact_distance_m, min_val=0.0)
    max_dp = require_finite_float('max_wrist_ff_m', max_wrist_ff_m, min_val=0.0, strict_min=True)
    max_dr = require_finite_float('max_wrist_ff_rad', max_wrist_ff_rad, min_val=0.0, strict_min=True)
    do_clip = require_bool('clip_to_bounds', clip_to_bounds)
    do_wff = require_bool('wrist_feedforward', wrist_feedforward)
    w_app = as_float_array('applied_wrench_world', applied_wrench_world).reshape(-1)
    if w_app.size not in (3, 6):
        raise ValueError('applied_wrench_world must be a 3D force or 6D wrench')
    f_app = w_app[:3]

    root_bid, total_mass, com_w, g_vec, sup_n, sup_pt, mu_sup, root_pose7 = resolve_entity_support_params(
        ctx,
        root_entity,
        base_pose=base_pose,
        passive_qpos=passive_qpos,
        support_normal_world=support_normal_world,
        support_friction_mu=support_friction_mu,
    )
    before = evaluate_planar_support(
        total_mass,
        com_w,
        g_vec,
        support_normal_world=sup_n,
        support_point_world_m=sup_pt,
        support_friction_mu=mu_sup,
        applied_force_world_n=f_app,
    )

    p_h, q_h, u_h, t_s = unpack_kf(hold_keyframe, nu)
    tang_load = float(before['tangential_load_n'])
    if mu_sup <= 0.0:
        if tang_load > 1e-9:
            return {
                'ok': False,
                'reason': 'frictionless_support_cannot_prevent_slip',
                'root_entity': str(root_entity),
                'total_mass_kg': round(total_mass, 6),
                'support_friction_mu': 0.0,
                'required_hold_normal_n': math.inf,
                'achieved_hold_normal_n': 0.0,
                'realization_ratio': 0.0,
                'before_support': before,
                'after_support': before,
                'keyframe': {'t_s': t_s, 'pos_m': p_h.copy(), 'quat_wxyz': q_h.copy(), 'ctrl': u_h.copy()},
                'geom_ids': [],
                'force_saturated': False,
                'ctrl_saturated': False,
                'wrist_ff_applied': False,
            }
        f_hold_total = 0.0
    else:
        n_req = sf * tang_load / mu_sup
        f_hold_total = max(0.0, n_req - float(before['normal_load_n']))

    has_wrist_ff = _hand_has_wrist_site_ff(ctx, hold_side, wrist_feedforward=do_wff)
    all_side_gids = resolve_side_geoms(m, kin_api.chains, hold_side, include_root_geoms=True)
    valid_gset = set(all_side_gids)
    if contact_geoms is not None:
        gids = [resolve_contact_geom_token(m, kin_api.chains, hold_side, g, valid_gset) for g in contact_geoms]
    else:
        auto_side_gids = resolve_side_geoms(m, kin_api.chains, hold_side, include_root_geoms=has_wrist_ff)
        g_res = kin_api.hand_gaps(hold_side, p_h, q_h, u_h, root_bid, root_pose7, auto_side_gids)
        gv = np.asarray(g_res['gap'][0], dtype=np.float64)
        cand_idx = [i for i in range(len(auto_side_gids)) if math.isfinite(float(gv[i])) and float(gv[i]) <= dist_thr]
        if not cand_idx:
            if not bool(np.any(np.isfinite(gv))):
                raise ValueError(f'No finite surface gap witness for hold_side={hold_side!r} on {root_entity!r}')
            cand_idx = [int(np.nanargmin(gv))]
        else:
            cand_idx.sort(key=lambda i: (float(gv[i]), auto_side_gids[i]))
        gids = [auto_side_gids[i] for i in cand_idx]
        if not has_wrist_ff and len(gids) > 1:
            fk_probe = kin_api.hand_fk(hold_side, p_h, q_h, u_h, gids, jac=False)
            pts_probe = np.asarray(fk_probe['xyz'][0], dtype=np.float64)
            ctrl_flags = _contact_finger_controllability(
                ctx, kin_api, hold_side, p_h, q_h, u_h, gids, pts_probe,
                np.repeat((-sup_n)[None, :], len(gids), axis=0),
            )
            act_gids = [g for g, ok_c in zip(gids, ctrl_flags) if ok_c]
            if act_gids:
                gids = act_gids

    fk_h = kin_api.hand_fk(hold_side, p_h, q_h, u_h, gids, jac=False)
    pts_h = np.asarray(fk_h['xyz'][0], dtype=np.float64)
    per_pad = f_hold_total / float(len(gids))
    forces_w = np.repeat((-per_pad * sup_n)[None, :], len(gids), axis=0)
    body_ids = [int(m.geom_bodyid[g]) for g in gids]
    real = _evaluate_hand_force_realization(
        ctx,
        kin_api,
        hold_side,
        p_h,
        q_h,
        u_h,
        body_ids,
        pts_h,
        forces_w,
        clip_to_bounds=do_clip,
        wrist_feedforward=do_wff,
        max_wrist_ff_m=max_dp,
        max_wrist_ff_rad=max_dr,
    )
    forces_ach = np.asarray(real['forces_achieved'], dtype=np.float64)
    f_hold_achieved = float(-np.dot(np.sum(forces_ach, axis=0), sup_n))
    after = evaluate_planar_support(
        total_mass,
        com_w,
        g_vec,
        support_normal_world=sup_n,
        support_point_world_m=sup_pt,
        support_friction_mu=mu_sup,
        applied_force_world_n=f_app - f_hold_achieved * sup_n,
    )
    kf_out = {
        't_s': t_s,
        'pos_m': real['pos_m'].copy(),
        'quat_wxyz': real['quat_wxyz'].copy(),
        'ctrl': real['ctrl'].copy(),
    }
    if f_hold_total <= 1e-9:
        ok_flag = bool(after['no_slip'])
        reason_out = 'feasible' if ok_flag else 'insufficient_hold_margin'
    elif real['unactuated']:
        ok_flag = False
        reason_out = 'unactuated_contact_zero_jacobian'
    elif not bool(after['no_slip']):
        ok_flag = False
        reason_out = 'actuator_saturated' if real['alpha_total'] < 1.0 - 1e-6 else 'insufficient_hold_margin'
    else:
        ok_flag = True
        reason_out = 'feasible'

    return {
        'ok': bool(ok_flag),
        'reason': reason_out,
        'root_entity': str(root_entity),
        'total_mass_kg': round(total_mass, 6),
        'support_friction_mu': round(mu_sup, 4),
        'required_hold_normal_n': round(f_hold_total, 4),
        'achieved_hold_normal_n': round(f_hold_achieved, 4),
        'realization_ratio': round(float(real['alpha_total']), 6),
        'before_support': before,
        'after_support': after,
        'keyframe': kf_out,
        'geom_ids': gids,
        'force_saturated': bool(real['force_saturated']),
        'ctrl_saturated': bool(real['ctrl_saturated']),
        'wrist_ff_applied': bool(real['wrist_ff_applied']),
        'wrist_force_saturated': bool(real['wrist_force_saturated']),
        'wrist_stroke_clamped': bool(real['wrist_stroke_clamped']),
    }


def _resolve_init_kf_ref_pose7(
    init_kf: Mapping[str, Any],
    tr_track: Mapping[str, Any],
    fallback_pose7: np.ndarray,
    *,
    label: str,
) -> np.ndarray:
    """Resolve 7D reference object pose for ``init_keyframe`` / ``hold_init_keyframe`` cleanly without ``c0``."""
    raw_op = init_kf.get('obj_pose')
    if raw_op is not None:
        if isinstance(raw_op, Pose):
            arr = as_float_array(f'{label}.obj_pose', raw_op.as_pose7()).reshape(-1)
        elif isinstance(raw_op, Mapping):
            p_r = raw_op.get('pos_m', raw_op.get('pos_world_m', raw_op.get('pos')))
            q_r = raw_op.get('quat_wxyz', raw_op.get('quat'))
            if p_r is None or q_r is None:
                raise ValueError(f"{label}.obj_pose mapping must provide position and 'quat_wxyz'")
            p_a = as_float_array(f'{label}.obj_pose.pos', p_r).reshape(-1)
            q_a = as_float_array(f'{label}.obj_pose.quat_wxyz', q_r).reshape(-1)
            if p_a.size != 3 or q_a.size != 4:
                raise ValueError(f'{label}.obj_pose mapping must have 3D pos and 4D quat_wxyz')
            arr = np.concatenate([p_a, q_a])
        else:
            arr = as_float_array(f'{label}.obj_pose', raw_op).reshape(-1)
        if arr.size != 7:
            raise ValueError(f'{label}.obj_pose must be 7D xyz+wxyz, got shape {arr.shape}')
        qn = float(np.linalg.norm(arr[3:7]))
        if not math.isfinite(qn) or qn < 1e-8:
            raise ValueError(f'{label}.obj_pose quaternion has near-zero norm')
        out = arr.copy()
        out[3:7] /= qn
        return out

    raw_ts = init_kf.get('t_s')
    if raw_ts is not None:
        t_kf = require_finite_float(f'{label}.t_s', raw_ts)
        rt = np.asarray(tr_track['times_s'], dtype=np.float64).reshape(-1)
        if rt.size > 0:
            p_s, q_s = interp_pose_track_local(rt, tr_track['pos_world_m'], tr_track['quat_wxyz'], np.array([t_kf]))
            return np.concatenate([p_s[0], q_s[0]]).astype(np.float64)
    return np.asarray(fallback_pose7, dtype=np.float64).copy()


def _select_sorted_span_contact_geoms(
    ctx: Any,
    base_cand: Candidate,
    kin_api: Any,
    side: str,
    target_body_id: int,
    target_poses7: np.ndarray,
    knot_ts: np.ndarray,
    side_gids: Sequence[int],
    *,
    contact_distance_m: float,
    max_auto_contacts: int,
    filter_controllable: bool,
    fixed_test_dir: np.ndarray | None,
    label: str,
    prior_keyframes: Sequence[Mapping[str, Any]] | None = None,
) -> list[int]:
    """Select closest (and finger-controllable when wrist FF is absent) collision geoms across span knots."""
    n_g = len(side_gids)
    min_gaps = np.full(n_g, np.inf, dtype=np.float64)
    best_knot = [-1] * n_g
    best_pts = np.full((n_g, 3), np.nan, dtype=np.float64)
    best_n_out = np.full((n_g, 3), np.nan, dtype=np.float64)
    knot_kfs: list[dict[str, Any]] = []
    for idx_k, tk in enumerate(knot_ts.tolist()):
        kf_k = (
            dict(prior_keyframes[idx_k])
            if prior_keyframes is not None
            else sample_hand_keyframe(base_cand, side, float(tk))
        )
        knot_kfs.append(kf_k)
        gk = kin_api.hand_gaps(side, kf_k['pos_m'], kf_k['quat_wxyz'], kf_k['ctrl'], target_body_id, target_poses7[idx_k], list(side_gids))
        gv = np.asarray(gk['gap'][0], dtype=np.float64)
        gp = np.asarray(gk['point'][0], dtype=np.float64)
        gn = np.asarray(gk['gradient'][0, :, :3], dtype=np.float64)
        for i in range(n_g):
            g_val = float(gv[i])
            if math.isfinite(g_val) and g_val < float(min_gaps[i]):
                min_gaps[i] = g_val
                best_knot[i] = idx_k
                best_pts[i] = gp[i]
                best_n_out[i] = gn[i]
    finite_idx = [i for i in range(n_g) if math.isfinite(float(min_gaps[i]))]
    if not finite_idx:
        raise ValueError(f'No finite surface gap witness for side={side!r} on {label!r}')
    finite_idx.sort(key=lambda i: (float(min_gaps[i]), int(side_gids[i])))
    near = [i for i in finite_idx if float(min_gaps[i]) <= float(contact_distance_m)]
    pool = list(near) if near else list(finite_idx)

    if filter_controllable and len(pool) > 1:
        controllable: dict[int, bool] = {}
        by_knot: dict[int, list[int]] = {}
        for i in pool:
            by_knot.setdefault(best_knot[i], []).append(i)
        m_nu = int(ctx.model.nu)
        for k_idx, idxs in by_knot.items():
            p_k, q_k, u_k, _ = unpack_kf(knot_kfs[k_idx], m_nu)
            k_gids = [int(side_gids[i]) for i in idxs]
            if fixed_test_dir is not None:
                fk_p = kin_api.hand_fk(side, p_k, q_k, u_k, k_gids, jac=False)
                pts_k = np.asarray(fk_p['xyz'][0], dtype=np.float64)
                dirs_k = np.repeat(np.asarray(fixed_test_dir, dtype=np.float64).reshape(1, 3), len(idxs), axis=0)
                flags = _contact_finger_controllability(ctx, kin_api, side, p_k, q_k, u_k, k_gids, pts_k, dirs_k)
                for i_loc, fl in zip(idxs, flags):
                    controllable[i_loc] = bool(fl)
            else:
                ok_sub = [
                    i_loc for i_loc in idxs
                    if bool(np.isfinite(best_pts[i_loc]).all())
                    and bool(np.isfinite(best_n_out[i_loc]).all())
                    and float(np.linalg.norm(best_n_out[i_loc])) > 1e-9
                ]
                for i_loc in idxs:
                    controllable[i_loc] = False
                if ok_sub:
                    sub_gids = [int(side_gids[i_loc]) for i_loc in ok_sub]
                    pts_k = best_pts[ok_sub]
                    dirs_k = -best_n_out[ok_sub]
                    flags = _contact_finger_controllability(ctx, kin_api, side, p_k, q_k, u_k, sub_gids, pts_k, dirs_k)
                    for i_loc, fl in zip(ok_sub, flags):
                        controllable[i_loc] = bool(fl)
        act_pool = [i for i in pool if controllable.get(i, False)]
        if act_pool:
            pool = act_pool

    chosen_idx = pool[: max(1, int(max_auto_contacts))] if near else pool[:1]
    return [int(side_gids[i]) for i in chosen_idx]


def compile_mechanism_drive(
    ctx: Any,
    kin_api: Any,
    cand: Any = None,
    *,
    joint_or_part: Any,
    drive_side: str,
    t_span: Sequence[float],
    part_track_id: Any = None,
    hold_side: str | None = None,
    contact_geoms: Sequence[int | str] | None = None,
    hold_contact_geoms: Sequence[int | str] | None = None,
    force_scales: float | Sequence[float] = (1.0,),
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    min_drive_effort: float = 0.0,
    contact_distance_m: float = DEFAULT_CONTACT_DISTANCE_M,
    max_auto_contacts: int = 2,
    assist_mode: str = 'brake',
    wrist_feedforward: bool = True,
    n_knots: int = 5,
    smooth_s: float = 0.03,
    ramp_in_s: float = 0.15,
    ramp_out_s: float = 0.15,
    max_iters: int = 12,
    init_keyframe: Mapping[str, Any] | None = None,
    hold_init_keyframe: Mapping[str, Any] | None = None,
    prior_scale: Sequence[float] | None = None,
    return_report: bool = False,
) -> Candidate | list[Candidate] | dict[str, Any]:
    """White-box 1-DoF mechanism drive compiler sharing keyframe contact IK across ``force_scales``."""
    base_cand = ctx.base() if cand is None else cand
    if not isinstance(base_cand, Candidate):
        base_cand = base_cand.as_candidate()
    span_arr = require_float_seq('t_span', t_span)
    if span_arr.size != 2 or float(span_arr[1]) <= float(span_arr[0]):
        raise ValueError(f't_span must be finite (start_s, end_s) with end_s > start_s, got {t_span!r}')
    t0, t1 = float(span_arr[0]), float(span_arr[1])
    k_cnt = max(2, int(n_knots))
    sf_base = require_finite_float('safety_factor', safety_factor, min_val=0.0, strict_min=True)
    dist_thr = require_finite_float('contact_distance_m', contact_distance_m, min_val=0.0)
    max_c = max(1, int(max_auto_contacts))
    do_wff = require_bool('wrist_feedforward', wrist_feedforward)

    fit_extra_kwargs: dict[str, Any] = {}
    if prior_scale is not None:
        ps_arr = require_float_seq('prior_scale', prior_scale)
        if ps_arr.size != 3 or bool(np.any(ps_arr <= 0.0)):
            raise ValueError(f'prior_scale must be 3 positive finite floats, got {prior_scale!r}')
        fit_extra_kwargs['prior_scale'] = (float(ps_arr[0]), float(ps_arr[1]), float(ps_arr[2]))

    if hold_init_keyframe is not None and hold_side is None:
        raise ValueError('hold_init_keyframe requires hold_side to be specified')

    if isinstance(force_scales, (int, float)) and not isinstance(force_scales, bool):
        scales = [float(force_scales)]
        single_scale = True
    else:
        scales = [float(x) for x in require_float_seq('force_scales', force_scales).tolist()]
        single_scale = False
    if any(s < 0.0 for s in scales):
        raise ValueError(f'force_scales must be nonnegative, got {scales!r}')

    rec = resolve_mechanism_record(ctx, joint_or_part)
    if hold_side is not None:
        if str(hold_side) == str(drive_side):
            raise ValueError(f'hold_side ({hold_side!r}) must differ from drive_side ({drive_side!r})')
        if not bool(rec.get('root_is_free')):
            raise ValueError(
                f'hold_side={hold_side!r} is only applicable to free-base assemblies; '
                f'{rec["root_entity_id"]!r} is fixed-base'
            )
    track_key = rec['body_name'] if part_track_id is None else part_track_id
    tr_part = kin_api.object_reference_track(track_key)
    knot_ts = np.linspace(t0, t1, k_cnt)
    p_ref, q_ref = interp_pose_track_local(tr_part['times_s'], tr_part['pos_world_m'], tr_part['quat_wxyz'], knot_ts)
    poses7 = np.concatenate([p_ref, q_ref], axis=1)

    m = ctx.model
    tr_root: dict[str, Any] | None = None
    r_poses7: np.ndarray | None = None
    if bool(rec.get('root_is_free')) or hold_side is not None:
        # Strict fail-closed resolution for free-base mechanisms (never silently assume a stationary root).
        tr_root = kin_api.object_reference_track(rec['root_entity_id'])
        rp, rq = interp_pose_track_local(tr_root['times_s'], tr_root['pos_world_m'], tr_root['quat_wxyz'], knot_ts)
        r_poses7 = np.concatenate([rp, rq], axis=1)

    q_knots, q_source = recover_passive_joint_q_track(ctx, kin_api, rec, knot_ts, poses7, r_poses7)
    dq_est = float(q_knots[-1] - q_knots[0])
    qdot_knots = np.gradient(q_knots, knot_ts)
    qddot_knots = np.gradient(qdot_knots, knot_ts) if k_cnt >= 3 else np.zeros_like(q_knots)

    m_nu = int(m.nu)
    drive_prior_kfs: list[dict[str, Any]] | None = None
    if init_keyframe is not None:
        unpack_kf(init_keyframe, m_nu)
        drive_ref_pose7 = _resolve_init_kf_ref_pose7(init_keyframe, tr_part, poses7[0], label='init_keyframe')
        drive_prior_kfs = []
        for idx_k, tk in enumerate(knot_ts.tolist()):
            tr_kf = transport_hand_keyframe(init_keyframe, drive_ref_pose7, poses7[idx_k], nu=m_nu)
            tr_kf['t_s'] = float(tk)
            drive_prior_kfs.append(tr_kf)

    drive_has_wff = _hand_has_wrist_site_ff(ctx, drive_side, wrist_feedforward=do_wff)
    all_drive_gids = resolve_side_geoms(m, kin_api.chains, drive_side, include_root_geoms=True)
    valid_gset = set(all_drive_gids)
    if contact_geoms is not None:
        sel_gids = [resolve_contact_geom_token(m, kin_api.chains, drive_side, g, valid_gset) for g in contact_geoms]
    else:
        auto_drive_gids = resolve_side_geoms(m, kin_api.chains, drive_side, include_root_geoms=drive_has_wff)
        sel_gids = _select_sorted_span_contact_geoms(
            ctx,
            base_cand,
            kin_api,
            drive_side,
            int(rec['body_id']),
            poses7,
            knot_ts,
            auto_drive_gids,
            contact_distance_m=dist_thr,
            max_auto_contacts=max_c,
            filter_controllable=not drive_has_wff,
            fixed_test_dir=None,
            label=str(rec['body_name']),
            prior_keyframes=drive_prior_kfs,
        )

    gap_targets = {gid: 0.0 for gid in sel_gids}
    fitted_knots: list[dict[str, Any]] = []
    prev_kf: dict[str, Any] | None = None
    for idx_k, tk in enumerate(knot_ts.tolist()):
        if drive_prior_kfs is not None:
            prior_k = drive_prior_kfs[idx_k]
            init_k: dict[str, Any] | None = (
                prior_k
                if prev_kf is None
                else transport_hand_keyframe(prev_kf, poses7[idx_k - 1], poses7[idx_k], nu=m_nu)
            )
        else:
            prior_k = sample_hand_keyframe(base_cand, drive_side, tk)
            init_k = prev_kf
        fk = fit_contact_keyframe(
            ctx,
            kin_api,
            drive_side,
            rec['body_id'],
            poses7[idx_k],
            prior_k,
            gaps=gap_targets,
            init_key=init_k,
            max_iters=int(max_iters),
            **fit_extra_kwargs,
        )
        fitted_knots.append(fk)
        prev_kf = fk

    hold_fitted: list[dict[str, Any]] = []
    h_sel: list[int] = []
    if hold_side is not None:
        assert r_poses7 is not None and tr_root is not None
        hold_prior_kfs: list[dict[str, Any]] | None = None
        if hold_init_keyframe is not None:
            unpack_kf(hold_init_keyframe, m_nu)
            hold_ref_pose7 = _resolve_init_kf_ref_pose7(
                hold_init_keyframe, tr_root, r_poses7[0], label='hold_init_keyframe'
            )
            hold_prior_kfs = []
            for idx_k, tk in enumerate(knot_ts.tolist()):
                tr_hkf = transport_hand_keyframe(hold_init_keyframe, hold_ref_pose7, r_poses7[idx_k], nu=m_nu)
                tr_hkf['t_s'] = float(tk)
                hold_prior_kfs.append(tr_hkf)

        hold_has_wff = _hand_has_wrist_site_ff(ctx, hold_side, wrist_feedforward=do_wff)
        all_h_gids = resolve_side_geoms(m, kin_api.chains, hold_side, include_root_geoms=True)
        h_gset = set(all_h_gids)
        if hold_contact_geoms is not None:
            h_sel = [resolve_contact_geom_token(m, kin_api.chains, hold_side, g, h_gset) for g in hold_contact_geoms]
        else:
            auto_h_gids = resolve_side_geoms(m, kin_api.chains, hold_side, include_root_geoms=hold_has_wff)
            hold_test_dir: np.ndarray | None = None
            if not hold_has_wff:
                _, _, _, _, sup_n0, _, _, _ = resolve_entity_support_params(
                    ctx,
                    rec['root_entity_id'],
                    base_pose=r_poses7[0],
                    passive_qpos={int(rec['joint_id']): float(q_knots[0])},
                )
                hold_test_dir = -sup_n0
            h_sel = _select_sorted_span_contact_geoms(
                ctx,
                base_cand,
                kin_api,
                hold_side,
                int(rec['root_body_id']),
                r_poses7,
                knot_ts,
                auto_h_gids,
                contact_distance_m=dist_thr,
                max_auto_contacts=max_c,
                filter_controllable=not hold_has_wff,
                fixed_test_dir=hold_test_dir,
                label=str(rec['root_entity_id']),
                prior_keyframes=hold_prior_kfs,
            )
        h_gaps = {gid: 0.0 for gid in h_sel}
        prev_hk: dict[str, Any] | None = None
        for idx_k, tk in enumerate(knot_ts.tolist()):
            if hold_prior_kfs is not None:
                prior_hk = hold_prior_kfs[idx_k]
                init_hk: dict[str, Any] | None = (
                    prior_hk
                    if prev_hk is None
                    else transport_hand_keyframe(prev_hk, r_poses7[idx_k - 1], r_poses7[idx_k], nu=m_nu)
                )
            else:
                prior_hk = sample_hand_keyframe(base_cand, hold_side, tk)
                init_hk = prev_hk
            hfk = fit_contact_keyframe(
                ctx,
                kin_api,
                hold_side,
                rec['root_body_id'],
                r_poses7[idx_k],
                prior_hk,
                gaps=h_gaps,
                init_key=init_hk,
                max_iters=int(max_iters),
                **fit_extra_kwargs,
            )
            hold_fitted.append(hfk)
            prev_hk = hfk

    knot_drive_gids: list[list[int]] = [list(sel_gids) for _ in range(k_cnt)]
    if contact_geoms is None and not drive_has_wff and len(sel_gids) > 1:
        m_nu = int(m.nu)
        for idx_k in range(k_cnt):
            p_k, q_k, u_k, _ = unpack_kf(fitted_knots[idx_k], m_nu)
            gk = kin_api.hand_gaps(drive_side, p_k, q_k, u_k, int(rec['body_id']), poses7[idx_k], sel_gids)
            gp = np.asarray(gk['point'][0], dtype=np.float64)
            gn = np.asarray(gk['gradient'][0, :, :3], dtype=np.float64)
            ok_sub = [
                j for j in range(len(sel_gids))
                if bool(np.isfinite(gp[j]).all())
                and bool(np.isfinite(gn[j]).all())
                and float(np.linalg.norm(gn[j])) > 1e-9
            ]
            if ok_sub:
                sub_g = [sel_gids[j] for j in ok_sub]
                flags = _contact_finger_controllability(ctx, kin_api, drive_side, p_k, q_k, u_k, sub_g, gp[ok_sub], -gn[ok_sub])
                act = [g for g, fl in zip(sub_g, flags) if fl]
                if act:
                    knot_drive_gids[idx_k] = act

    knot_hold_gids: list[list[int]] = [list(h_sel) for _ in range(k_cnt)]
    if hold_side is not None and hold_contact_geoms is None and not hold_has_wff and len(h_sel) > 1:
        m_nu = int(m.nu)
        for idx_k in range(k_cnt):
            p_k, q_k, u_k, _ = unpack_kf(hold_fitted[idx_k], m_nu)
            fk_k = kin_api.hand_fk(hold_side, p_k, q_k, u_k, h_sel, jac=False)
            pts_k = np.asarray(fk_k['xyz'][0], dtype=np.float64)
            _, _, _, _, sup_nk, _, _, _ = resolve_entity_support_params(
                ctx,
                rec['root_entity_id'],
                base_pose=r_poses7[idx_k],
                passive_qpos={int(rec['joint_id']): float(q_knots[idx_k])},
            )
            dirs_k = np.repeat((-sup_nk).reshape(1, 3), len(h_sel), axis=0)
            flags = _contact_finger_controllability(ctx, kin_api, hold_side, p_k, q_k, u_k, h_sel, pts_k, dirs_k)
            act = [g for g, fl in zip(h_sel, flags) if fl]
            if act:
                knot_hold_gids[idx_k] = act

    out_cands: list[Candidate] = []
    reports: list[dict[str, Any]] = []
    infeasible_knots: list[dict[str, Any]] = []
    for scale in scales:
        drive_kfs: list[tuple[float, dict[str, Any]]] = []
        hold_kfs: list[tuple[float, dict[str, Any]]] = []
        scale_diags: list[dict[str, Any]] = []
        for idx_k, tk in enumerate(knot_ts.tolist()):
            q_k = float(q_knots[idx_k])
            qd_k = float(qdot_knots[idx_k])
            qdd_k = float(qddot_knots[idx_k])
            bp_k = r_poses7[idx_k] if (r_poses7 is not None and bool(rec.get('root_is_free'))) else None
            if idx_k + 1 < k_cnt:
                dq_local = float(q_knots[idx_k + 1] - q_k)
            elif idx_k > 0:
                dq_local = float(q_k - q_knots[idx_k - 1])
            else:
                dq_local = dq_est
            dq_knot = dq_local if abs(dq_local) > 1e-6 else dq_est

            if scale == 0.0:
                scale_diags.append({
                    't_s': round(tk, 4),
                    'q_current': round(q_k, 5),
                    'qdot': round(qd_k, 5),
                    'qddot': round(qdd_k, 5),
                    'ok': True,
                    'reason': 'kinematic_zero_scale',
                    'tau_required': 0.0,
                    'tau_achieved': 0.0,
                })
                drive_kfs.append((tk, fitted_knots[idx_k]))
                if hold_side is not None:
                    hold_kfs.append((tk, hold_fitted[idx_k]))
                continue

            drv = solve_mechanism_drive(
                ctx,
                kin_api,
                drive_side,
                rec['joint_id'],
                fitted_knots[idx_k],
                target_q_delta=dq_knot,
                q_current=q_k,
                qdot=qd_k,
                qddot=qdd_k,
                base_pose=bp_k,
                contact_geoms=knot_drive_gids[idx_k],
                safety_factor=sf_base * float(scale),
                min_drive_effort=float(min_drive_effort) * float(scale),
                contact_distance_m=dist_thr,
                assist_mode=assist_mode,
                wrist_feedforward=do_wff,
            )
            knot_diag = {
                't_s': round(tk, 4),
                'q_current': round(q_k, 5),
                'qdot': round(qd_k, 5),
                'qddot': round(qdd_k, 5),
                'ok': bool(drv['ok']),
                'reason': drv.get('reason'),
                'tau_required': drv.get('tau_required'),
                'tau_achieved': drv.get('tau_achieved'),
                'gravity_assisted': bool(drv.get('gravity_assisted', False)),
            }
            scale_diags.append(knot_diag)
            if not bool(drv['ok']):
                infeasible_knots.append({'force_scale': float(scale), 'stage': 'drive', **knot_diag})
                if not return_report:
                    raise ValueError(
                        f"compile_mechanism_drive infeasible on {rec['joint_name']!r} at t={tk:.4f}s "
                        f"(scale={scale}): reason={drv.get('reason')!r}, "
                        f"tau_required={drv.get('tau_required')}, tau_achieved={drv.get('tau_achieved')}"
                    )
                drive_kfs.append((tk, drv.get('keyframe', fitted_knots[idx_k])))
            else:
                drive_kfs.append((tk, drv['keyframe']))

            if hold_side is not None:
                w_app = drv.get('net_applied_wrench_on_assembly_world', [0.0] * 6)
                stab = solve_base_stabilization(
                    ctx,
                    kin_api,
                    hold_side,
                    rec['root_entity_id'],
                    hold_fitted[idx_k],
                    w_app,
                    base_pose=bp_k,
                    passive_qpos={int(rec['joint_id']): q_k},
                    contact_geoms=knot_hold_gids[idx_k],
                    safety_factor=max(1.0, sf_base * float(scale)),
                    contact_distance_m=dist_thr,
                    wrist_feedforward=do_wff,
                )
                knot_diag['hold_ok'] = bool(stab['ok'])
                knot_diag['hold_reason'] = stab.get('reason')
                if not bool(stab['ok']):
                    infeasible_knots.append({
                        'force_scale': float(scale),
                        'stage': 'base_stabilization',
                        't_s': round(tk, 4),
                        'reason': stab.get('reason'),
                        'required_hold_normal_n': stab.get('required_hold_normal_n'),
                        'achieved_hold_normal_n': stab.get('achieved_hold_normal_n'),
                    })
                    if not return_report:
                        raise ValueError(
                            f"compile_mechanism_drive base stabilization infeasible on {rec['root_entity_id']!r} "
                            f"at t={tk:.4f}s (scale={scale}): reason={stab.get('reason')!r}, "
                            f"required={stab.get('required_hold_normal_n')} N, achieved={stab.get('achieved_hold_normal_n')} N"
                        )
                hold_kfs.append((tk, stab['keyframe']))

        c_i = interpolate_hand_path(
            ctx,
            base_cand,
            drive_side,
            drive_kfs,
            obj_track=tr_part,
            smooth_s=float(smooth_s),
            ramp_in_s=float(ramp_in_s),
            end_s=t1,
            ramp_out_s=float(ramp_out_s),
        )
        if hold_side is not None and hold_kfs:
            c_i = interpolate_hand_path(
                ctx,
                c_i,
                hold_side,
                hold_kfs,
                obj_track=tr_root,
                smooth_s=float(smooth_s),
                ramp_in_s=float(ramp_in_s),
                end_s=t1,
                ramp_out_s=float(ramp_out_s),
            )
        out_cands.append(c_i)
        reports.append({'force_scale': float(scale), 'ok': all(bool(k['ok']) and bool(k.get('hold_ok', True)) for k in scale_diags), 'knots': scale_diags})

    c_ret: Candidate | list[Candidate] = out_cands[0] if single_scale else out_cands
    if return_report:
        return {
            'ok': len(infeasible_knots) == 0,
            'infeasible_knots': infeasible_knots,
            'candidates': out_cands,
            'candidate': out_cands[0],
            'mechanism': rec,
            'q_track_source': q_source,
            'estimated_q_delta': round(dq_est, 6),
            'drive_geoms': sel_gids,
            'hold_geoms': h_sel,
            'reports': reports,
        }
    return c_ret


__all__ = [
    'DEFAULT_CONTACT_DISTANCE_M',
    'DEFAULT_MAX_WRIST_FF_M',
    'DEFAULT_MAX_WRIST_FF_RAD',
    'DEFAULT_SAFETY_FACTOR',
    'compile_mechanism_drive',
    'solve_base_stabilization',
    'solve_mechanism_drive',
]
