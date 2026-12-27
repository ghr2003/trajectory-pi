"""White-box c0-free surface-aligned hand keyframe seeder (`ctx.kin.seed_surface_keyframe`).

Design invariants (strictly white-box, embodiment-agnostic, and 5-red-line compliant):
- Zero ``c0`` / video dependency: derives neutral controls solely from compiled ``ctx.model``
  (``qpos0``, ``actuator_ctrlrange``, ``jnt_range``) via SSOT ``resolve_affine_position_servo_map``.
- Zero hardcoded hardware/brand/anatomy/joint literals: discovers chain endpoint geometry and
  local hand basis dynamically via ``kin_api.hand_fk`` on a private ``MjData`` (zero ``ctx.data``
  mutation, zero physics stepping).
- Exact SE(2) equivariance under world yaw + XY translation and machine-precision endpoint
  centroid verification against ``anchor_world_m - standoff_m * unit(approach_dir_world)``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from ._kin_comotion import _clip_f4_safe_1d
from ._kin_contact_ik import (
    _chain_endpoint_collision_geom,
    _require_finite_float_not_bool,
    _resolve_obj_pose7,
)
from ._kin_hand_geom import (
    _as_float_array,
    _resolve_hand_kinematics,
    get_static_meta_fast,
    resolve_affine_position_servo_map,
)
from .kinematics_math import mat3_to_quat_wxyz, quat_normalize_wxyz

# Public overridable default standoff (m): matches DEFAULT_CONTACT_DISTANCE_M (15 mm contact-proximity band).
DEFAULT_STANDOFF_M: float = 0.015
# Verification tolerance (m) confirming FK endpoint centroid matches target centroid after SO(3) placement.
_FK_CENTROID_VERIFY_TOL_M: float = 1e-6


def _require_vec3(name: str, val: Any, *, require_nonzero: bool = False) -> np.ndarray:
    arr = _as_float_array(name, val)
    if arr.ndim != 1 or arr.shape != (3,) or not bool(np.isfinite(arr).all()):
        raise ValueError(f'{name} must be a finite 1D 3D vector, got shape {arr.shape}')
    if require_nonzero:
        nrm = float(np.linalg.norm(arr))
        if not math.isfinite(nrm) or nrm <= 1e-12:
            raise ValueError(f'{name} must be a non-zero finite 3D vector')
    return arr.copy()


def _discover_neutral_ctrl(
    model: mujoco.MjModel,
    aids: np.ndarray,
    joints: np.ndarray,
    side: str,
) -> np.ndarray:
    """Derive a c0-free, float32-safe neutral control vector strictly from compiled model ranges and ``qpos0``."""
    nu = int(model.nu)
    u = np.zeros((nu,), dtype=np.float64)
    for ai in range(nu):
        if bool(model.actuator_ctrllimited[ai]):
            lo_a = float(model.actuator_ctrlrange[ai, 0])
            hi_a = float(model.actuator_ctrlrange[ai, 1])
            if math.isfinite(lo_a) and math.isfinite(hi_a) and lo_a <= hi_a:
                u[ai] = float(_clip_f4_safe_1d(np.array([0.0], dtype=np.float64), lo_a, hi_a)[0])
            elif math.isfinite(lo_a):
                u[ai] = max(0.0, lo_a)
            elif math.isfinite(hi_a):
                u[ai] = min(0.0, hi_a)

    servo = resolve_affine_position_servo_map(model, aids, joints, side)
    dq_du = servo['dq_du']
    q_off = servo['q_offset']
    eff_lo = servo['eff_lo']
    eff_hi = servo['eff_hi']
    ctrl_lo = servo['ctrl_lo']
    ctrl_hi = servo['ctrl_hi']

    for j, ai in enumerate(aids.tolist()):
        jid = int(joints[j])
        q0_j = float(model.qpos0[int(model.jnt_qposadr[jid])])
        u_cand = (q0_j - float(q_off[j])) / float(dq_du[j]) if math.isfinite(q0_j) else 0.0
        lo_j = float(eff_lo[j])
        hi_j = float(eff_hi[j])
        if lo_j <= hi_j:
            if math.isfinite(lo_j) and math.isfinite(hi_j):
                u_cand = float(_clip_f4_safe_1d(np.array([u_cand], dtype=np.float64), lo_j, hi_j)[0])
            elif math.isfinite(lo_j):
                u_cand = max(u_cand, lo_j)
            elif math.isfinite(hi_j):
                u_cand = min(u_cand, hi_j)
        else:
            c_lo = float(ctrl_lo[j])
            c_hi = float(ctrl_hi[j])
            if math.isfinite(c_lo) and math.isfinite(c_hi) and c_lo <= c_hi:
                u_cand = float(_clip_f4_safe_1d(np.array([u_cand], dtype=np.float64), c_lo, c_hi)[0])
            elif math.isfinite(c_lo):
                u_cand = max(u_cand, c_lo)
            elif math.isfinite(c_hi):
                u_cand = min(u_cand, c_hi)
        u[int(ai)] = u_cand
    return u


def _discover_local_hand_basis(
    pts_loc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local endpoint centroid ``tips_local``, forward axis ``f_loc``, and orthogonal ``lateral_loc``."""
    tips_local = np.mean(pts_loc, axis=0)
    tips_norm = float(np.linalg.norm(tips_local))
    if tips_norm > 1e-9:
        f_loc = tips_local / tips_norm
    else:
        f_loc = None
        for pt in pts_loc:
            pn = float(np.linalg.norm(pt))
            if pn > 1e-9:
                f_loc = pt / pn
                break
        if f_loc is None:
            f_loc = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    lateral_loc: np.ndarray | None = None
    if pts_loc.shape[0] >= 2:
        centered = pts_loc - tips_local[None, :]
        proj = centered - np.outer(centered @ f_loc, f_loc)
        _u_svd, svals, vt = np.linalg.svd(proj, full_matrices=False)
        if svals.size > 0 and float(svals[0]) > 1e-9:
            v0 = np.asarray(vt[0], dtype=np.float64)
            # Deterministic sign convention in the hand-local root frame (world-transform invariant).
            span_vec = pts_loc[-1] - pts_loc[0]
            dot_span = float(np.dot(v0, span_vec))
            if abs(dot_span) > 1e-9:
                if dot_span < 0.0:
                    v0 = -v0
            else:
                dom_ax = int(np.argmax(np.abs(v0)))
                if float(v0[dom_ax]) < 0.0:
                    v0 = -v0
            v0 = v0 - float(np.dot(v0, f_loc)) * f_loc
            vn = float(np.linalg.norm(v0))
            if vn > 1e-9:
                lateral_loc = v0 / vn

    if lateral_loc is None:
        canon_axes = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
        )
        best_ax = min(canon_axes, key=lambda ax: abs(float(np.dot(ax, f_loc))))
        v_orth = best_ax - float(np.dot(best_ax, f_loc)) * f_loc
        lateral_loc = v_orth / float(np.linalg.norm(v_orth))

    return tips_local, f_loc, lateral_loc


def seed_surface_keyframe(
    ctx: Any,
    kin_api: Any,
    side: str,
    obj_id: Any,
    obj_pose: Any,
    anchor_world_m: Sequence[float] | np.ndarray,
    approach_dir_world: Sequence[float] | np.ndarray,
    *,
    tangent_dir_world: Sequence[float] | np.ndarray | None = None,
    standoff_m: float = DEFAULT_STANDOFF_M,
    t_s: float = 0.0,
    ctrl: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Construct a c0-free surface-aligned hand keyframe directly from compiled kinematics and target geometry.

    Aligns the hand's dynamically discovered endpoint direction ``f_loc`` to ``unit(approach_dir_world)``
    and its orthogonal lateral axis to ``tangent_dir_world`` (or world-up-aligned orthogonal axis when omitted),
    placing the chain endpoint centroid at ``anchor_world_m - standoff_m * unit(approach_dir_world)``.
    """
    if not isinstance(side, str) or not side.strip():
        raise ValueError(f'side must be a non-empty string, got {side!r}')
    side_s = side.strip()

    anchor_v = _require_vec3('anchor_world_m', anchor_world_m, require_nonzero=False)
    approach_v = _require_vec3('approach_dir_world', approach_dir_world, require_nonzero=True)
    approach_u = approach_v / float(np.linalg.norm(approach_v))
    standoff_val = _require_finite_float_not_bool('standoff_m', standoff_m, min_val=0.0)
    t_val = _require_finite_float_not_bool('t_s', t_s)

    model = ctx.model
    nu = int(model.nu)
    _root, _root_jnt, chain_gids, aids, joints = _resolve_hand_kinematics(model, kin_api.chains, side_s, None)

    from .kin_api import _resolve_body_or_geom

    _resolve_body_or_geom(model, obj_id, model_meta=get_static_meta_fast(ctx))
    o_pose = _resolve_obj_pose7(ctx, kin_api, obj_id, obj_pose, fallback_t_s=t_val)

    if tangent_dir_world is not None:
        tan_v = _require_vec3('tangent_dir_world', tangent_dir_world, require_nonzero=True)
        tan_proj = tan_v - float(np.dot(tan_v, approach_u)) * approach_u
        tan_norm = float(np.linalg.norm(tan_proj))
        if not math.isfinite(tan_norm) or tan_norm <= 1e-9:
            raise ValueError('tangent_dir_world must not be collinear with approach_dir_world')
        tangent_u = tan_proj / tan_norm
    else:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        tan_proj = world_up - float(np.dot(world_up, approach_u)) * approach_u
        tan_norm = float(np.linalg.norm(tan_proj))
        if tan_norm > 1e-6:
            tangent_u = tan_proj / tan_norm
        else:
            # Vertical / near-vertical direction: derive lateral axis from SE(2)-equivariant
            # object world rotation columns (never a fixed world X axis).
            # Because R_obj is orthonormal, if col 0 has transverse norm <= 0.5 then col 1
            # has transverse norm >= sqrt(0.75) > 0.866. Fixed priority avoids equal-tilt
            # argmax tie flips under 1-ULP floating-point noise while remaining SE(2)-equivariant.
            q_obj = quat_normalize_wxyz(np.asarray(o_pose[3:7], dtype=np.float64))
            R_obj = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_obj, q_obj)
            R_obj = R_obj.reshape(3, 3)
            tangent_u = None
            for col_idx in (0, 1, 2):
                axis_w = R_obj[:, col_idx]
                proj = axis_w - float(np.dot(axis_w, approach_u)) * approach_u
                pnorm = float(np.linalg.norm(proj))
                if pnorm > 0.5:
                    tangent_u = proj / pnorm
                    break
            if tangent_u is None:
                axis_w = R_obj[:, 0]
                proj = axis_w - float(np.dot(axis_w, approach_u)) * approach_u
                tangent_u = proj / max(float(np.linalg.norm(proj)), 1e-12)

    if ctrl is None:
        u_seed = _discover_neutral_ctrl(model, aids, joints, side_s)
    else:
        u_arr = _as_float_array('ctrl', ctrl)
        if u_arr.ndim != 1 or u_arr.shape != (nu,) or not bool(np.isfinite(u_arr).all()):
            raise ValueError(f'ctrl must be a finite 1D vector of length {nu}, got shape {u_arr.shape}')
        u_seed = u_arr.copy()

    chain_gid_set = set(chain_gids.tolist())
    side_chains = [c for c in kin_api.chains if str(c.get('side')) == side_s]
    endpoint_gids: list[int] = []
    for ch in side_chains:
        ep_g = _chain_endpoint_collision_geom(model, ch, allowed_gids=chain_gid_set)
        if ep_g is not None and ep_g not in endpoint_gids:
            endpoint_gids.append(int(ep_g))
    if not endpoint_gids:
        endpoint_gids = [int(g) for g in chain_gids.tolist()]

    ident_pos = np.zeros(3, dtype=np.float64)
    ident_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    fk_loc = kin_api.hand_fk(side_s, ident_pos, ident_quat, u_seed, endpoint_gids, jac=False)
    pts_loc = np.asarray(fk_loc['xyz'][0], dtype=np.float64)
    tips_local, f_loc, lateral_loc = _discover_local_hand_basis(pts_loc)

    binormal_loc = np.cross(f_loc, lateral_loc)
    binormal_loc = binormal_loc / float(np.linalg.norm(binormal_loc))
    rot_local = np.column_stack((f_loc, lateral_loc, binormal_loc))

    binormal_w = np.cross(approach_u, tangent_u)
    binormal_w = binormal_w / float(np.linalg.norm(binormal_w))
    rot_world = np.column_stack((approach_u, tangent_u, binormal_w))

    rot_world_hand = rot_world @ rot_local.T
    quat_wxyz = quat_normalize_wxyz(mat3_to_quat_wxyz(rot_world_hand)).reshape(4)
    if float(quat_wxyz[0]) < 0.0:
        quat_wxyz = -quat_wxyz

    target_centroid = anchor_v - standoff_val * approach_u
    pos_m = target_centroid - rot_world_hand @ tips_local

    fk_chk = kin_api.hand_fk(side_s, pos_m, quat_wxyz, u_seed, endpoint_gids, jac=False)
    achieved_centroid = np.mean(np.asarray(fk_chk['xyz'][0], dtype=np.float64), axis=0)
    centroid_err_m = float(np.linalg.norm(achieved_centroid - target_centroid))
    if not math.isfinite(centroid_err_m) or centroid_err_m > _FK_CENTROID_VERIFY_TOL_M:
        raise RuntimeError(
            f'seed_surface_keyframe FK verification failed: centroid error {centroid_err_m:.3e} m '
            f'exceeds {_FK_CENTROID_VERIFY_TOL_M:.1e} m'
        )

    return {
        't_s': float(t_val),
        'pos_m': np.asarray(pos_m, dtype=np.float64),
        'quat_wxyz': np.asarray(quat_wxyz, dtype=np.float64),
        'ctrl': np.asarray(u_seed, dtype=np.float64),
        'obj_pose': o_pose.copy(),
        'obj_pose_obj_id': str(obj_id),
        'seed_report': {
            'side': side_s,
            'obj_id': str(obj_id),
            'endpoint_geom_ids': list(endpoint_gids),
            'tips_local_m': [round(float(v), 6) for v in tips_local],
            'forward_local': [round(float(v), 6) for v in f_loc],
            'lateral_local': [round(float(v), 6) for v in lateral_loc],
            'target_centroid_world_m': [round(float(v), 6) for v in target_centroid],
            'achieved_centroid_world_m': [round(float(v), 6) for v in achieved_centroid],
            'centroid_error_m': float(centroid_err_m),
            'standoff_m': float(standoff_val),
            'ctrl_source': 'explicit' if ctrl is not None else 'model_neutral',
        },
    }


__all__ = [
    'DEFAULT_STANDOFF_M',
    'seed_surface_keyframe',
]
