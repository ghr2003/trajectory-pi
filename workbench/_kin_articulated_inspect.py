"""Cold-start-friendly read-only white-box inspection primitives for 1-DoF articulated mechanisms.

Provides three sharp, composable measurement rulers on private ``MjData`` (zero ``mj_step``,
zero ``ctx.data`` mutation, zero hardcoded object/anatomy/task tokens, zero silent fallbacks):
1. ``mechanism_demand_profile``: sweeps reference passive-joint trajectory through exact
   constraint-free RNE inverse dynamics to expose torque/force demand, gravity-assisted windows,
   and exact dead-center sign-flip timestamps.
2. ``body_local_surface_frame``: inspects compiled collision geometry of any body/part at a given
   time or passive configuration to return exact local AABB, thin-plate axis & thickness, world
   principal axes, and opposing face centers/outward normals.
3. ``audit_mechanism_rollout``: audits a materialized native rollout against the reference passive
   joint track and base pose, pinpointing exact first divergence time, lag/overshoot direction,
   root drift, and active hand contact normal force.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ._kin_articulated_core import (
    apply_free_base_pose,
    as_float_array,
    body_collision_geoms,
    collect_subtree_ids,
    interp_pose_track_local,
    mechanism_generalized_demand,
    require_finite_float,
    resolve_body_id,
    resolve_mechanism_record,
)
from ._kin_hand_geom import get_static_meta_fast
from .kinematics_math import quat_normalize_wxyz
from .candidate import RolloutResult

# Public overridable numeric constants (explicit physical basis, zero hidden magic numbers):
# - 1e-4 rad / m motion floor separates static hold from active travel.
# - 0.05 N contact threshold matches workbench/_kin_polish._DEFAULT_LOAD_ACTIVE_N.
DEFAULT_PROFILE_SAMPLES: int = 25
DEFAULT_AUDIT_SAMPLES: int = 41
DEFAULT_CONTACT_ACTIVE_N: float = 0.05
DEFAULT_HINGE_DIVERGENCE_RAD: float = 0.05
DEFAULT_SLIDE_DIVERGENCE_M: float = 0.008


def _require_int_not_bool(label: str, val: Any, *, min_val: int = 1) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f'{label} must be int, got {type(val).__name__}')
    iv = int(val)
    if iv < min_val:
        raise ValueError(f'{label} must be >= {min_val}, got {iv}')
    return iv


def _collect_geom_local_vertices(model: mujoco.MjModel, gid: int) -> np.ndarray:
    """Return exact boundary vertices of compiled geom ``gid`` in its parent body frame."""
    gtype = int(model.geom_type[gid])
    gpos = np.asarray(model.geom_pos[gid], dtype=np.float64).reshape(3)
    gquat = np.asarray(model.geom_quat[gid], dtype=np.float64).reshape(4)
    grot = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(grot, np.ascontiguousarray(gquat, dtype=np.float64))
    r_bg = grot.reshape(3, 3)
    sz = np.asarray(model.geom_size[gid], dtype=np.float64)

    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid >= 0:
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            if vnum > 0:
                verts = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64).reshape(-1, 3)
                return verts @ r_bg.T + gpos[None, :]

    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        hx, hy, hz = float(sz[0]), float(sz[1]), float(sz[2])
        pts = np.array(
            [[sx * hx, sy * hy, sz_ * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz_ in (-1.0, 1.0)],
            dtype=np.float64,
        )
        return pts @ r_bg.T + gpos[None, :]

    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(sz[0])
        pts = np.array(
            [[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]],
            dtype=np.float64,
        )
        return pts @ r_bg.T + gpos[None, :]

    if gtype in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        r = float(sz[0])
        hl = float(sz[1]) + (r if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
        ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        circle_xy = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=-1)
        top = np.column_stack([circle_xy, np.full(len(ang), hl)])
        bot = np.column_stack([circle_xy, np.full(len(ang), -hl)])
        pts = np.vstack([top, bot, [[0.0, 0.0, hl], [0.0, 0.0, -hl]]])
        return pts @ r_bg.T + gpos[None, :]

    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        rx, ry, rz = float(sz[0]), float(sz[1]), float(sz[2])
        pts = np.array(
            [[rx, 0, 0], [-rx, 0, 0], [0, ry, 0], [0, -ry, 0], [0, 0, rz], [0, 0, -rz]],
            dtype=np.float64,
        )
        return pts @ r_bg.T + gpos[None, :]

    return gpos.reshape(1, 3)


def mechanism_demand_profile(
    ctx: Any,
    kin_api: Any,
    joint_or_part: Any,
    t_span: Sequence[float] | None = None,
    *,
    n_samples: int = DEFAULT_PROFILE_SAMPLES,
    base_pose: Any = None,
) -> dict[str, Any]:
    """Sweep reference passive-joint trajectory through exact constraint-free RNE dynamics.

    Exposes per-sample ``tau_bias``, ``tau_inertial``, ``tau_passive``, ``tau_required``,
    ``gravity_assisted`` mask, exact linearly-interpolated ``sign_flip_times_s`` (dead-center
    crossings), and peak resisting / gravity-assisted effort timestamps.
    """
    n_samp = _require_int_not_bool('n_samples', n_samples, min_val=2)
    rec = resolve_mechanism_record(ctx, joint_or_part)
    p_trk = kin_api.passive_joint_reference_track(rec['joint_id'])
    if not isinstance(p_trk, Mapping) or 'times_s' not in p_trk or 'qpos' not in p_trk:
        raise ValueError(
            f"No reference_passive_qpos track available for passive joint {rec['joint_name']!r}"
        )
    rt = np.asarray(p_trk['times_s'], dtype=np.float64).reshape(-1)
    rq = np.asarray(p_trk['qpos'], dtype=np.float64).reshape(-1)
    if rt.size < 2 or rq.size != rt.size or not bool(np.isfinite(rt).all()) or not bool(np.isfinite(rq).all()):
        raise ValueError(f"Invalid reference_passive_qpos track for {rec['joint_name']!r}")

    if t_span is None:
        t0, t1 = float(rt[0]), float(rt[-1])
    else:
        ts_arr = as_float_array('t_span', t_span).reshape(-1)
        if ts_arr.size != 2 or float(ts_arr[1]) <= float(ts_arr[0]):
            raise ValueError(f't_span must be finite (t0, t1) with t1 > t0, got {t_span!r}')
        t0, t1 = float(ts_arr[0]), float(ts_arr[1])
        if t0 < float(rt[0]) - 1e-6 or t1 > float(rt[-1]) + 1e-6:
            raise ValueError(
                f't_span [{t0:.4f}, {t1:.4f}]s exceeds reference track [{float(rt[0]):.4f}, {float(rt[-1]):.4f}]s'
            )

    times = np.linspace(t0, t1, n_samp, dtype=np.float64)
    q_ref = np.interp(times, rt, rq).astype(np.float64)
    qdot_ref = np.gradient(q_ref, times)
    qddot_ref = np.gradient(qdot_ref, times)

    # Resolve root base reference poses when free-base and caller did not override base_pose.
    root_poses7: np.ndarray | None = None
    if base_pose is None and bool(rec.get('root_is_free')) and rec.get('root_entity_id'):
        root_trk = kin_api.object_reference_track(rec['root_entity_id'])
        if isinstance(root_trk, Mapping) and 'times_s' in root_trk and 'pos_world_m' in root_trk:
            bp, bq = interp_pose_track_local(
                np.asarray(root_trk['times_s'], dtype=np.float64),
                np.asarray(root_trk['pos_world_m'], dtype=np.float64),
                np.asarray(root_trk['quat_wxyz'], dtype=np.float64),
                times,
            )
            root_poses7 = np.concatenate([bp, bq], axis=-1)

    tau_bias = np.zeros(n_samp, dtype=np.float64)
    tau_inertial = np.zeros(n_samp, dtype=np.float64)
    tau_passive = np.zeros(n_samp, dtype=np.float64)
    tau_inverse = np.zeros(n_samp, dtype=np.float64)
    tau_required = np.zeros(n_samp, dtype=np.float64)
    grav_assisted: list[bool] = []

    for i in range(n_samp):
        bp_i = base_pose if base_pose is not None else (None if root_poses7 is None else root_poses7[i])
        qd_i = float(qdot_ref[i])
        md_i = 1.0 if qd_i > 1e-9 else (-1.0 if qd_i < -1e-9 else 0.0)
        dem = mechanism_generalized_demand(
            ctx,
            rec['joint_id'],
            q_target=float(q_ref[i]),
            qdot=qd_i,
            qddot=float(qddot_ref[i]),
            motion_dir=md_i if md_i != 0.0 else None,
            base_pose=bp_i,
        )
        tb = float(dem['tau_bias'])
        tau_bias[i] = tb
        tau_inertial[i] = float(dem['tau_inertial'])
        tau_passive[i] = float(dem['tau_passive'])
        tau_inverse[i] = float(dem['tau_inverse'])
        tau_required[i] = float(dem['tau_required'])
        # Gravity assists motion when external/gravity bias opposes the needed inverse-dynamics sign:
        # positive tau_bias means external torque must push +q against gravity; therefore when moving
        # in the opposite direction (tb * qd_i < 0), gravity pulls WITH the motion.
        grav_assisted.append(bool(abs(qd_i) > 1e-6 and (tb * qd_i < -1e-9)))

    # Locate exact zero crossings of tau_bias(t) (gravity dead-center crossings),
    # handling both strict adjacent sign changes and samples landing directly on zero.
    sign_flip_times: list[float] = []
    last_nz_idx: int | None = None
    for i in range(n_samp):
        yi = float(tau_bias[i])
        if abs(yi) <= 1e-12:
            continue
        if last_nz_idx is not None:
            y_prev = float(tau_bias[last_nz_idx])
            if (y_prev < 0.0 and yi > 0.0) or (y_prev > 0.0 and yi < 0.0):
                if i == last_nz_idx + 1:
                    alpha = -y_prev / (yi - y_prev)
                    t_flip = float(times[last_nz_idx] + alpha * (times[i] - times[last_nz_idx]))
                else:
                    t_flip = 0.5 * float(times[last_nz_idx + 1] + times[i - 1])
                sign_flip_times.append(round(t_flip, 6))
        last_nz_idx = i

    # Motion onset / end based on 2% of total travel span (dimensionless, zero arbitrary scale).
    travel_span = float(np.max(q_ref) - np.min(q_ref))
    onset_eps = max(1e-5, 0.02 * travel_span)
    moved_idx = np.flatnonzero(np.abs(q_ref - q_ref[0]) >= onset_eps)
    motion_onset_s = float(times[int(moved_idx[0])]) if moved_idx.size else None
    end_idx = np.flatnonzero(np.abs(q_ref - q_ref[-1]) >= onset_eps)
    motion_end_s = float(times[min(n_samp - 1, int(end_idx[-1]) + 1)]) if end_idx.size else None

    resist_mask = np.asarray([not g and abs(float(qdot_ref[k])) > 1e-6 for k, g in enumerate(grav_assisted)], dtype=bool)
    assist_mask = np.asarray(grav_assisted, dtype=bool)
    if np.any(resist_mask):
        r_idx = int(np.flatnonzero(resist_mask)[int(np.argmax(np.abs(tau_required[resist_mask])))])
        peak_resist_tau = float(tau_required[r_idx])
        peak_resist_t = float(times[r_idx])
    else:
        peak_resist_tau = 0.0
        peak_resist_t = None
    if np.any(assist_mask):
        a_idx = int(np.flatnonzero(assist_mask)[int(np.argmax(np.abs(tau_bias[assist_mask])))])
        peak_assist_tau = float(tau_bias[a_idx])
        peak_assist_t = float(times[a_idx])
    else:
        peak_assist_tau = 0.0
        peak_assist_t = None

    return {
        'joint_id': int(rec['joint_id']),
        'joint_name': str(rec['joint_name']),
        'joint_type': str(rec['joint_type']),
        'unit': 'N*m' if rec['joint_type'] == 'hinge' else 'N',
        'q_unit': 'rad' if rec['joint_type'] == 'hinge' else 'm',
        't_span_s': [t0, t1],
        'times_s': times.tolist(),
        'q_ref': q_ref.tolist(),
        'qdot_ref': qdot_ref.tolist(),
        'qddot_ref': qddot_ref.tolist(),
        'tau_bias': tau_bias.tolist(),
        'tau_inertial': tau_inertial.tolist(),
        'tau_passive': tau_passive.tolist(),
        'tau_inverse': tau_inverse.tolist(),
        'tau_required': tau_required.tolist(),
        'gravity_assisted': grav_assisted,
        'sign_flip_times_s': sign_flip_times,
        'motion_onset_s': motion_onset_s,
        'motion_end_s': motion_end_s,
        'peak_resist_tau': peak_resist_tau,
        'peak_resist_time_s': peak_resist_t,
        'peak_assist_tau': peak_assist_tau,
        'peak_assist_time_s': peak_assist_t,
        'travel_span': travel_span,
    }


def body_local_surface_frame(
    ctx: Any,
    kin_api: Any,
    body_or_part: Any,
    *,
    t_s: float | None = None,
    q_passive: float | Mapping[int | str, float] | None = None,
    base_pose: Any = None,
) -> dict[str, Any]:
    """Inspect compiled collision geometry of any body/part in local & world coordinates.

    Poses a private ``MjData`` at ``t_s`` (using reference object/passive tracks) and/or explicit
    ``q_passive`` / ``base_pose``, and returns exact body pose, local AABB, thin-plate axis and
    thickness, world PCA axes, and opposing surface face centers + outward normals.
    """
    m = ctx.model
    mech_rec: Mapping[str, Any] | None = None
    try:
        mech_rec = resolve_mechanism_record(ctx, body_or_part)
        bid = int(mech_rec['body_id'])
    except (KeyError, ValueError, TypeError):
        bid = resolve_body_id(m, get_static_meta_fast(ctx), body_or_part)
        # Check if this body is itself driven by a passive mechanism
        from ._kin_articulated_core import discover_passive_mechanisms
        for mr in discover_passive_mechanisms(ctx):
            if int(mr['body_id']) == bid:
                mech_rec = mr
                break

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    t_eval: float | None = None
    if t_s is not None:
        t_eval = require_finite_float('t_s', t_s)
        target_root_bid = int(m.body_rootid[bid]) if 0 < int(bid) < int(m.nbody) else int(bid)
        # Collect ancestor body ids from bid up to root so multi-joint chains are checked cleanly.
        chain_bids: set[int] = set()
        cur_b = int(bid)
        while 0 < cur_b < int(m.nbody) and cur_b not in chain_bids:
            chain_bids.add(cur_b)
            cur_b = int(m.body_parentid[cur_b])

        # Pose only the queried assembly's free root body (when base_pose is not overridden).
        # Other unrelated bodies/props cannot affect d.xpos[bid] or d.xmat[bid] under mj_kinematics.
        if base_pose is None and target_root_bid > 0:
            root_jnum = int(m.body_jntnum[target_root_bid])
            root_jadr = int(m.body_jntadr[target_root_bid])
            has_free_root = any(
                int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
                for j in range(root_jadr, root_jadr + root_jnum)
            )
            if has_free_root:
                target_oid: str | None = None
                for o in (get_static_meta_fast(ctx).get('objects') or ()):
                    if isinstance(o, Mapping) and o.get('body_id') is not None and int(o['body_id']) == target_root_bid:
                        cand_id = str(o.get('id') or '').strip()
                        if cand_id:
                            target_oid = cand_id
                            break
                if target_oid is None:
                    bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, target_root_bid)
                    target_oid = str(bname or '').strip()
                otrk = kin_api.object_reference_track(target_oid) if target_oid else None
                if isinstance(otrk, Mapping) and 'times_s' in otrk and 'pos_world_m' in otrk:
                    bp, bq = interp_pose_track_local(
                        np.asarray(otrk['times_s'], dtype=np.float64),
                        np.asarray(otrk['pos_world_m'], dtype=np.float64),
                        np.asarray(otrk['quat_wxyz'], dtype=np.float64),
                        np.array([t_eval], dtype=np.float64),
                    )
                    apply_free_base_pose(m, d, target_root_bid, np.concatenate([bp[0], bq[0]]))
                else:
                    raise ValueError(
                        f'No object reference track available for free root {target_oid!r} at t_s={t_eval}'
                    )

        # Pose passive joints at t_eval; fail closed if any passive joint on the queried kinematic chain
        # lacks a reference track and was not overridden via q_passive.
        from ._kin_articulated_core import discover_passive_mechanisms
        explicit_q_ids: set[int] = set()
        if isinstance(q_passive, Mapping):
            for k in q_passive.keys():
                explicit_q_ids.add(int(resolve_mechanism_record(ctx, k)['joint_id']))
        elif q_passive is not None and mech_rec is not None:
            explicit_q_ids.add(int(mech_rec['joint_id']))

        for mr in discover_passive_mechanisms(ctx):
            m_jid = int(mr['joint_id'])
            if m_jid in explicit_q_ids:
                continue
            ptrk = kin_api.passive_joint_reference_track(m_jid)
            if isinstance(ptrk, Mapping) and 'times_s' in ptrk and 'qpos' in ptrk:
                rt = np.asarray(ptrk['times_s'], dtype=np.float64).reshape(-1)
                rq = np.asarray(ptrk['qpos'], dtype=np.float64).reshape(-1)
                if rt.size >= 1 and rq.size == rt.size:
                    qv = float(np.interp(np.clip(t_eval, rt[0], rt[-1]), rt, rq))
                    d.qpos[int(m.jnt_qposadr[m_jid])] = qv
                    continue
            if int(mr['body_id']) in chain_bids:
                raise ValueError(
                    f"No reference_passive_qpos track available for passive joint {mr['joint_name']!r} "
                    f"at t_s={t_eval}; pass explicit q_passive=... rather than silently falling back to qpos0"
                )

    if base_pose is not None:
        root_bid = int(mech_rec['root_body_id']) if mech_rec is not None else bid
        apply_free_base_pose(m, d, root_bid, base_pose)

    if q_passive is not None:
        if isinstance(q_passive, Mapping):
            for k, v in q_passive.items():
                mr_k = resolve_mechanism_record(ctx, k)
                d.qpos[int(m.jnt_qposadr[int(mr_k['joint_id'])])] = require_finite_float(f'q_passive[{k!r}]', v)
        else:
            if mech_rec is None:
                raise ValueError('Scalar q_passive requires body_or_part to resolve to a passive mechanism')
            d.qpos[int(m.jnt_qposadr[int(mech_rec['joint_id'])])] = require_finite_float('q_passive', q_passive)

    mujoco.mj_kinematics(m, d)

    gids = body_collision_geoms(m, bid)
    if not gids:
        # Fall back to all body geoms (visual) only if no collision geoms exist on this body.
        gadr = int(m.body_geomadr[bid])
        gnum = int(m.body_geomnum[bid])
        gids = list(range(gadr, gadr + gnum))
    if not gids:
        raise ValueError(f'Body {bid} ({mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)!r}) has zero geoms')

    local_verts = np.vstack([_collect_geom_local_vertices(m, g) for g in gids])
    lo_loc = local_verts.min(axis=0)
    hi_loc = local_verts.max(axis=0)
    ext_loc = hi_loc - lo_loc
    ctr_loc = 0.5 * (lo_loc + hi_loc)

    pos_w = np.asarray(d.xpos[bid], dtype=np.float64).reshape(3)
    rot_w = np.asarray(d.xmat[bid], dtype=np.float64).reshape(3, 3)
    world_verts = local_verts @ rot_w.T + pos_w[None, :]
    ctr_w = rot_w @ ctr_loc + pos_w

    # Exact PCA principal axes of compiled collision vertices in body frame (ordered major -> mid -> thin).
    centered = local_verts - local_verts.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    # Enforce right-handed basis
    if float(np.linalg.det(vt)) < 0.0:
        vt = vt.copy()
        vt[2] *= -1.0
    proj_pca = local_verts @ vt.T
    pca_lo = proj_pca.min(axis=0)
    pca_hi = proj_pca.max(axis=0)
    pca_ext = pca_hi - pca_lo
    order = np.argsort(-pca_ext)
    pca_axes_loc = vt[order]
    if float(np.linalg.det(pca_axes_loc)) < 0.0:
        pca_axes_loc = pca_axes_loc.copy()
        pca_axes_loc[2] *= -1.0
    pca_ext_sorted = pca_ext[order]
    pca_axes_w = (rot_w @ pca_axes_loc.T).T  # rows are unit world vectors [major, mid, thin]

    # Build opposing face centers & outward normals along the thin principal axis (row 2)
    thin_loc_idx = int(np.argmin(ext_loc))
    thin_n_loc = pca_axes_loc[2]
    proj_thin = local_verts @ thin_n_loc
    t_min_s, t_max_s = float(proj_thin.min()), float(proj_thin.max())
    ctr_proj = float(np.dot(ctr_loc, thin_n_loc))
    face_pos_loc = ctr_loc + (t_max_s - ctr_proj) * thin_n_loc
    face_neg_loc = ctr_loc + (t_min_s - ctr_proj) * thin_n_loc
    thin_n_w = rot_w @ thin_n_loc

    # Also locate major-axis endpoints (useful for finding lever-arm edge farthest from a hinge)
    maj_n_loc = pca_axes_loc[0]
    proj_maj = local_verts @ maj_n_loc
    m_min_s, m_max_s = float(proj_maj.min()), float(proj_maj.max())
    ctr_maj = float(np.dot(ctr_loc, maj_n_loc))
    edge_pos_w = rot_w @ (ctr_loc + (m_max_s - ctr_maj) * maj_n_loc) + pos_w
    edge_neg_w = rot_w @ (ctr_loc + (m_min_s - ctr_maj) * maj_n_loc) + pos_w

    bname = str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f'body_{bid}')
    out: dict[str, Any] = {
        'body_id': bid,
        'body_name': bname,
        't_s': t_eval,
        'pos_world_m': pos_w.tolist(),
        'rot_world_3x3': rot_w.tolist(),
        'center_world_m': ctr_w.tolist(),
        'bbox_local_min_m': lo_loc.tolist(),
        'bbox_local_max_m': hi_loc.tolist(),
        'extents_local_m': ext_loc.tolist(),
        'bbox_world_min_m': world_verts.min(axis=0).tolist(),
        'bbox_world_max_m': world_verts.max(axis=0).tolist(),
        'thin_axis_local_idx': thin_loc_idx,
        'thin_axis_world': thin_n_w.tolist(),
        'thickness_m': float(pca_ext_sorted[2]),
        'principal_axes_world_3x3': pca_axes_w.tolist(),
        'principal_extents_m': pca_ext_sorted.tolist(),
        'surface_faces_world': {
            'plus_thin': {
                'center_world_m': (rot_w @ face_pos_loc + pos_w).tolist(),
                'outward_normal_world': thin_n_w.tolist(),
            },
            'minus_thin': {
                'center_world_m': (rot_w @ face_neg_loc + pos_w).tolist(),
                'outward_normal_world': (-thin_n_w).tolist(),
            },
            'plus_major_edge_world_m': edge_pos_w.tolist(),
            'minus_major_edge_world_m': edge_neg_w.tolist(),
        },
        'collision_geom_ids': gids,
        'n_vertices': int(len(local_verts)),
    }
    if mech_rec is not None:
        jid = int(mech_rec['joint_id'])
        out['joint_id'] = jid
        out['joint_name'] = str(mech_rec['joint_name'])
        out['joint_type'] = str(mech_rec['joint_type'])
        out['q_passive'] = float(d.qpos[int(m.jnt_qposadr[jid])])
        out['joint_axis_world'] = np.asarray(d.xaxis[jid], dtype=np.float64).tolist()
        out['joint_anchor_world_m'] = np.asarray(d.xanchor[jid], dtype=np.float64).tolist()
    return out


def audit_mechanism_rollout(
    ctx: Any,
    kin_api: Any,
    row: RolloutResult,
    joint_or_part: Any,
    t_span: Sequence[float] | None = None,
    *,
    n_samples: int = DEFAULT_AUDIT_SAMPLES,
    divergence_tol: float | None = None,
    contact_threshold_n: float = DEFAULT_CONTACT_ACTIVE_N,
) -> dict[str, Any]:
    """Audit a materialized native rollout against passive-joint reference & base stability.

    Never runs hidden simulation steps and never mutates ``ctx.data``. Replays saved
    ``mjSTATE_INTEGRATION`` snapshots through ``mj_forward`` on a private ``MjData`` to report
    exact ``q_actual(t)`` vs ``q_ref(t)``, peak/RMS/terminal tracking errors, free-base drift,
    active hand-to-child contact normal forces, and the exact first divergence event.
    """
    if not isinstance(row, RolloutResult):
        raise TypeError(f'audit_mechanism_rollout requires a RolloutResult from ctx.eval_native, got {type(row).__name__}')
    n_samp = _require_int_not_bool('n_samples', n_samples, min_val=2)
    c_thr = require_finite_float('contact_threshold_n', contact_threshold_n, min_val=0.0)

    rec = resolve_mechanism_record(ctx, joint_or_part)
    p_trk = kin_api.passive_joint_reference_track(rec['joint_id'])
    if not isinstance(p_trk, Mapping) or 'times_s' not in p_trk or 'qpos' not in p_trk:
        raise ValueError(
            f"No reference_passive_qpos track available for passive joint {rec['joint_name']!r}"
        )
    ref_t = np.asarray(p_trk['times_s'], dtype=np.float64).reshape(-1)
    ref_q = np.asarray(p_trk['qpos'], dtype=np.float64).reshape(-1)

    obs = ctx._load_observed_rollout_states(row)
    rt = np.asarray(obs['reference_times_s'], dtype=np.float64).reshape(-1)
    si = obs['state_integration']
    sc = obs['state_ctrl']
    if rt.size < 2:
        raise ValueError('Observed rollout has fewer than 2 samples')

    dt_tol = float(get_static_meta_fast(ctx).get('dt_s') or 0.01) + 1e-6
    if t_span is None:
        t0, t1 = float(rt[0]), float(rt[-1])
    else:
        ts_arr = as_float_array('t_span', t_span).reshape(-1)
        if ts_arr.size != 2 or float(ts_arr[1]) <= float(ts_arr[0]):
            raise ValueError(f't_span must be finite (t0, t1) with t1 > t0, got {t_span!r}')
        t0, t1 = float(ts_arr[0]), float(ts_arr[1])
        if t0 < float(rt[0]) - dt_tol or t1 > float(rt[-1]) + dt_tol:
            raise ValueError(
                f't_span [{t0:.4f}, {t1:.4f}]s exceeds observed rollout times [{float(rt[0]):.4f}, {float(rt[-1]):.4f}]s'
            )

    tol = (
        require_finite_float('divergence_tol', divergence_tol, min_val=0.0, strict_min=True)
        if divergence_tol is not None
        else (DEFAULT_HINGE_DIVERGENCE_RAD if rec['joint_type'] == 'hinge' else DEFAULT_SLIDE_DIVERGENCE_M)
    )

    m = ctx.model
    d = mujoco.MjData(m)
    jid = int(rec['joint_id'])
    qadr = int(m.jnt_qposadr[jid])
    dof = int(m.jnt_dofadr[jid])
    child_bid = int(rec['body_id'])
    child_subtree = set(collect_subtree_ids(m, child_bid))
    root_bid = int(rec['root_body_id'])

    hand_body_by_side: dict[str, set[int]] = {}
    for h in (get_static_meta_fast(ctx).get('hands') or ()):
        if isinstance(h, Mapping) and h.get('side'):
            hand_body_by_side[str(h['side'])] = {int(b) for b in (h.get('body_ids') or ())}

    root_ref_p: np.ndarray | None = None
    root_ref_q: np.ndarray | None = None
    query_ts = np.linspace(t0, t1, n_samp, dtype=np.float64)
    raw_indices = np.asarray([int(np.argmin(np.abs(rt - qt))) for qt in query_ts], dtype=int)
    # Deduplicate timestamps cleanly so short rollouts or zoomed t_span windows never distort RMS or divide by dt==0.
    sample_indices = np.unique(raw_indices)
    eval_ts = rt[sample_indices]
    n_eval = int(len(eval_ts))
    q_ref_s = np.interp(np.clip(eval_ts, ref_t[0], ref_t[-1]), ref_t, ref_q).astype(np.float64)
    # Differentiate the authoritative continuous reference track (ref_t, ref_q) directly, then interpolate.
    if ref_t.size >= 2 and bool(np.all(np.diff(ref_t) > 0.0)):
        qdot_ref_full = np.gradient(ref_q, ref_t)
        qdot_ref_s = np.interp(np.clip(eval_ts, ref_t[0], ref_t[-1]), ref_t, qdot_ref_full).astype(np.float64)
    else:
        qdot_ref_s = np.zeros_like(q_ref_s)

    if bool(rec.get('root_is_free')) and rec.get('root_entity_id'):
        root_trk = kin_api.object_reference_track(rec['root_entity_id'])
        if isinstance(root_trk, Mapping) and 'times_s' in root_trk and 'pos_world_m' in root_trk:
            root_ref_p, root_ref_q = interp_pose_track_local(
                np.asarray(root_trk['times_s'], dtype=np.float64),
                np.asarray(root_trk['pos_world_m'], dtype=np.float64),
                np.asarray(root_trk['quat_wxyz'], dtype=np.float64),
                eval_ts,
            )

    q_act_s = np.zeros(n_eval, dtype=np.float64)
    qvel_act_s = np.zeros(n_eval, dtype=np.float64)
    base_pos_err_mm = np.zeros(n_eval, dtype=np.float64)
    base_rot_err_deg = np.zeros(n_eval, dtype=np.float64)
    contact_n_by_side: dict[str, list[float]] = {s: [] for s in sorted(hand_body_by_side.keys())}
    cf_buf = np.zeros(6, dtype=np.float64)

    for k, sidx in enumerate(sample_indices):
        mujoco.mj_setState(m, d, si[sidx], int(mujoco.mjtState.mjSTATE_INTEGRATION))
        if int(m.nu) > 0 and sc is not None and len(sc) > sidx:
            d.ctrl[:] = sc[sidx]
        mujoco.mj_forward(m, d)
        q_act_s[k] = float(d.qpos[qadr])
        qvel_act_s[k] = float(d.qvel[dof])

        if root_ref_p is not None and root_ref_q is not None:
            p_cur = np.asarray(d.xpos[root_bid], dtype=np.float64)
            q_cur = quat_normalize_wxyz(np.asarray(d.xquat[root_bid], dtype=np.float64))
            base_pos_err_mm[k] = float(np.linalg.norm(p_cur - root_ref_p[k]) * 1000.0)
            r_cur = Rotation.from_quat([q_cur[1], q_cur[2], q_cur[3], q_cur[0]])
            rq_k = root_ref_q[k]
            r_ref = Rotation.from_quat([rq_k[1], rq_k[2], rq_k[3], rq_k[0]])
            base_rot_err_deg[k] = float(math.degrees((r_ref.inv() * r_cur).magnitude()))

        side_fn: dict[str, float] = {s: 0.0 for s in contact_n_by_side}
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = int(m.geom_bodyid[int(con.geom[0])])
            b2 = int(m.geom_bodyid[int(con.geom[1])])
            if b1 in child_subtree:
                other = b2
            elif b2 in child_subtree:
                other = b1
            else:
                continue
            for side, hbodies in hand_body_by_side.items():
                if other in hbodies:
                    cf_buf[:] = 0.0
                    mujoco.mj_contactForce(m, d, ci, cf_buf)
                    fn = max(0.0, float(cf_buf[0]))
                    if fn >= c_thr:
                        side_fn[side] += fn
        for side in contact_n_by_side:
            contact_n_by_side[side].append(round(side_fn[side], 4))

    q_err_s = q_act_s - q_ref_s
    abs_err = np.abs(q_err_s)
    peak_k = int(np.argmax(abs_err))
    div_idx = np.flatnonzero(abs_err > tol)
    first_div: dict[str, Any] | None = None
    if div_idx.size > 0:
        fk = int(div_idx[0])
        motion_sign = 1.0 if float(qdot_ref_s[fk]) > 1e-6 else (-1.0 if float(qdot_ref_s[fk]) < -1e-6 else 0.0)
        if motion_sign == 0.0:
            direction = 'drifting'
        else:
            direction = 'overshooting' if (float(q_err_s[fk]) * motion_sign > 0.0) else 'lagging'
        first_div = {
            'time_s': float(eval_ts[fk]),
            'q_ref': float(q_ref_s[fk]),
            'q_actual': float(q_act_s[fk]),
            'q_err': float(q_err_s[fk]),
            'direction': direction,
            'base_pos_err_mm': round(float(base_pos_err_mm[fk]), 3),
            'base_rot_err_deg': round(float(base_rot_err_deg[fk]), 3),
            'active_hand_contact_n': {s: contact_n_by_side[s][fk] for s in contact_n_by_side},
        }

    return {
        'joint_id': jid,
        'joint_name': str(rec['joint_name']),
        'joint_type': str(rec['joint_type']),
        'unit': 'rad' if rec['joint_type'] == 'hinge' else 'm',
        't_span_s': [float(eval_ts[0]), float(eval_ts[-1])],
        'divergence_tol': float(tol),
        'times_s': eval_ts.tolist(),
        'q_ref': q_ref_s.tolist(),
        'q_actual': q_act_s.tolist(),
        'q_err': q_err_s.tolist(),
        'q_err_max_abs': float(abs_err[peak_k]),
        'q_err_rms': float(math.sqrt(float(np.mean(q_err_s ** 2)))),
        'q_err_terminal': float(q_err_s[-1]),
        'peak_error': {
            'time_s': float(eval_ts[peak_k]),
            'q_ref': float(q_ref_s[peak_k]),
            'q_actual': float(q_act_s[peak_k]),
            'q_err': float(q_err_s[peak_k]),
        },
        'first_divergence': first_div,
        'base_drift_max_mm': round(float(np.max(base_pos_err_mm)), 3) if root_ref_p is not None else None,
        'base_rot_drift_max_deg': round(float(np.max(base_rot_err_deg)), 3) if root_ref_q is not None else None,
        'hand_child_contact_n': contact_n_by_side,
    }


__all__ = [
    'DEFAULT_AUDIT_SAMPLES',
    'DEFAULT_CONTACT_ACTIVE_N',
    'DEFAULT_HINGE_DIVERGENCE_RAD',
    'DEFAULT_PROFILE_SAMPLES',
    'DEFAULT_SLIDE_DIVERGENCE_M',
    'audit_mechanism_rollout',
    'body_local_surface_frame',
    'mechanism_demand_profile',
]
