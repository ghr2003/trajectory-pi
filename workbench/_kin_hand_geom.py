"""White-box batch command-pose hand kinematics, signed surface gaps, and damped landmark fitting.

All routines run strictly on private ``mujoco.MjData(model)`` instances: they never step
physics, never write ``ctx.data``, and never hardcode hardware morphology or joint counts.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ._mesh_witness import is_inconsistent_mesh_witness, recover_convex_mesh_pair_witness

# Upper search radius (m) passed to mj_geomDistance; well above any tabletop manipulation span.
_GAP_DISTMAX_M = 100.0
# Minimum witness separation |dist| (m) for normalizing (p_hand - p_obj) / dist into a unit gradient.
_GRAD_DIST_FLOOR_M = 1e-8
# Unit-norm tolerance verifying geometric consistency of normalized separation direction.
_GRAD_UNIT_TOL = 1e-3
# Surface SDF tie tolerance (m) when disambiguating MuJoCo 3.3.7 fromto endpoint ordering.
_SDF_ORDER_TIE_TOL_M = 1e-9
# Minimum interior clearance margin (rad) when clamping hinge targets inside actuator limits.
_JOINT_BOUND_MARGIN_RAD = 1e-6


def _contains_bool_element(val: Any) -> bool:
    """Recursively detect bool/np.bool_ inside nested Python sequences or bool/object ndarrays before float upcasting."""
    if isinstance(val, (bool, np.bool_)):
        return True
    if isinstance(val, np.ndarray):
        if val.dtype == np.bool_ or val.dtype.kind == 'b':
            return True
        if val.dtype == object:
            return any(_contains_bool_element(x) for x in val.flat)
        return False
    if isinstance(val, (list, tuple)):
        return any(_contains_bool_element(x) for x in val)
    return False


def _as_float_array(name: str, val: Any) -> np.ndarray:
    """Convert ``val`` to float64 ndarray while rejecting bool/np.bool_ scalars, mixed bool lists, and boolean arrays."""
    if _contains_bool_element(val):
        raise ValueError(f'{name} must be numeric, not bool')
    raw = np.asarray(val)
    if raw.dtype == np.bool_ or raw.dtype.kind == 'b':
        raise ValueError(f'{name} must be numeric, not boolean array')
    if raw.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in raw.flat):
        raise ValueError(f'{name} must be numeric, not bool')
    try:
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be numeric: {exc}') from exc


def _extract_candidate_dense(cand: Any) -> tuple[Any, Mapping[str, Any]]:
    """Resolve ``Candidate``, ``EditOutcome``, or ``RolloutResult`` to ``(Candidate, dense_commands)``."""
    from ._primitives import unwrap_candidate

    base = unwrap_candidate(cand)
    if not hasattr(base, 'as_dense') and hasattr(base, 'as_candidate'):
        base = base.as_candidate()
    if not hasattr(base, 'as_dense'):
        raise TypeError(f'Expected Candidate, EditOutcome, or RolloutResult, got {type(cand).__name__}')
    return base, base.as_dense().dense_commands


def _resolve_hand_kinematics(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    geom_ids: Sequence[int] | np.ndarray | None,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Validate hand free-root, collision geoms, and independent hinge actuators for ``side``."""
    sub = [c for c in chains if str(c.get('side')) == str(side)]
    roots = {int(c['root_body_id']) for c in sub}
    if len(roots) != 1:
        raise ValueError(f'Need exactly one free hand root on side {side!r}')
    root = roots.pop()
    root_jnt = int(model.body_jntadr[root])
    if root_jnt < 0 or int(model.jnt_type[root_jnt]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError(f'Hand root body {root} on side {side!r} must have a free joint')

    allowed = list(dict.fromkeys(int(g) for c in sub for g in c['geom_ids']))
    if geom_ids is None:
        gs = np.asarray(allowed, dtype=np.int64)
    else:
        raw_gs = np.asarray(geom_ids)
        if raw_gs.ndim != 1 or raw_gs.size == 0 or raw_gs.dtype.kind not in ('i', 'u'):
            raise ValueError('Expected a non-empty 1D sequence of integer collision geom IDs')
        gs = raw_gs.astype(np.int64, copy=True)
        if len(set(gs.tolist())) != len(gs):
            raise ValueError('Duplicate geom_ids are not allowed')
        if not set(gs.tolist()) <= set(allowed):
            raise ValueError(f'geom_ids must be a subset of chain collision geoms on side {side!r}')
    if gs.size == 0:
        raise ValueError(f'No collision geom IDs discovered on side {side!r}')

    aids = np.unique(np.asarray([int(a) for c in sub for a in c['actuator_ids']], dtype=np.int64))
    if aids.size == 0 or bool((aids < 0).any()) or not bool(
        np.all(model.actuator_trntype[aids] == int(mujoco.mjtTrn.mjTRN_JOINT))
    ):
        raise ValueError(f'Expected joint actuators for side {side!r}')
    joints = np.asarray(model.actuator_trnid[aids, 0], dtype=np.int64)
    if not bool(np.all(model.jnt_type[joints] == int(mujoco.mjtJoint.mjJNT_HINGE))) or len(set(joints.tolist())) != len(aids):
        raise ValueError(f'Expected independent hinge joints for side {side!r}')
    return root, root_jnt, gs, aids, joints


def _validate_hand_batch(
    model: mujoco.MjModel,
    pos: Any,
    quat: Any,
    ctrl: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalize batch ``(pos[N,3], quat[N,4], ctrl[N,nu])`` without silent length mismatches."""
    p_raw = _as_float_array('pos', pos)
    q_raw = _as_float_array('quat', quat)
    u_raw = _as_float_array('ctrl', ctrl)

    if p_raw.ndim == 1 and q_raw.ndim == 1 and u_raw.ndim == 1:
        p = p_raw[None, :]
        q = q_raw[None, :]
        u = u_raw[None, :]
    elif p_raw.ndim == 2 and q_raw.ndim == 2 and u_raw.ndim == 2:
        p, q, u = p_raw, q_raw, u_raw
    else:
        raise ValueError('pos, quat, ctrl must all be 1D (single pose) or all 2D (matching batch N)')

    n = int(p.shape[0])
    if (
        n <= 0
        or p.shape != (n, 3)
        or q.shape != (n, 4)
        or u.shape != (n, int(model.nu))
        or not (bool(np.isfinite(p).all()) and bool(np.isfinite(q).all()) and bool(np.isfinite(u).all()))
    ):
        raise ValueError(f'Need finite pos[N,3], quat[N,4] wxyz, ctrl[N,{int(model.nu)}]')
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    if bool((norms < 1e-8).any()) or not bool(np.isfinite(norms).all()):
        raise ValueError('Invalid near-zero or non-finite wrist quaternion')
    return p, q / norms, u


def _validate_obj_pose_batch(obj_pose: Any, n: int) -> np.ndarray:
    """Validate ``obj_pose`` as ``(7,)``, ``(1, 7)``, or ``(N, 7)`` world ``xyz + wxyz``."""
    raw = _as_float_array('obj_pose', obj_pose)
    if raw.ndim == 1:
        if raw.shape != (7,):
            raise ValueError(f'Expected 1D obj_pose of shape (7,), got {raw.shape}')
        obj = np.broadcast_to(raw[None, :], (n, 7)).copy()
    elif raw.ndim == 2:
        if raw.shape == (1, 7):
            obj = np.broadcast_to(raw, (n, 7)).copy()
        elif raw.shape == (n, 7):
            obj = raw.copy()
        else:
            raise ValueError(f'Expected 2D obj_pose of shape ({n}, 7) or (1, 7), got {raw.shape}')
    else:
        raise ValueError(f'Expected 1D or 2D obj_pose, got ndim={raw.ndim}')

    norms = np.linalg.norm(obj[:, 3:], axis=1, keepdims=True)
    if not bool(np.isfinite(obj).all()) or not bool(np.isfinite(norms).all()) or bool((norms < 1e-8).any()):
        raise ValueError('Need finite object xyz and valid non-zero wxyz quaternion')
    obj[:, 3:] /= norms
    return obj


def compute_hand_fk(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    pos: Any,
    quat: Any,
    ctrl: Any,
    geom_ids: Sequence[int] | np.ndarray | None = None,
    *,
    jac: bool = False,
) -> dict[str, np.ndarray]:
    """Batch command-pose FK of hand collision geom centers and frames on private ``MjData``."""
    _, root_jnt, gs, aids, joints = _resolve_hand_kinematics(model, chains, side, geom_ids)
    p, q, u = _validate_hand_batch(model, pos, quat, ctrl)

    n = int(p.shape[0])
    ng = int(gs.shape[0])
    k = int(model.jnt_qposadr[root_jnt])
    addr = np.asarray(model.jnt_qposadr[joints], dtype=np.int64)
    bodies = np.asarray(model.geom_bodyid[gs], dtype=np.int64)

    data = mujoco.MjData(model)
    xyz = np.empty((n, ng, 3), dtype=np.float64)
    rot = np.empty((n, ng, 3, 3), dtype=np.float64)
    out: dict[str, np.ndarray] = dict(geom_ids=gs.copy(), actuator_ids=aids.copy(), xyz=xyz, rot=rot)

    if jac:
        dof = np.asarray(model.jnt_dofadr[joints], dtype=np.int64)
        j_buf = np.empty((3, int(model.nv)), dtype=np.float64)
        axes = np.eye(3, dtype=np.float64)
        d_mat = np.empty((n, ng, 3, 6 + int(aids.size)), dtype=np.float64)
        d_mat[..., :3] = axes
        out['jac'] = d_mat

    for i in range(n):
        data.qpos[k : k + 3] = p[i]
        data.qpos[k + 3 : k + 7] = q[i]
        data.qpos[addr] = u[i, aids]
        mujoco.mj_kinematics(model, data)
        xyz[i] = data.geom_xpos[gs]
        rot[i] = data.geom_xmat[gs].reshape(ng, 3, 3)
        if jac:
            mujoco.mj_comPos(model, data)
            d_mat[i, :, :, 3:6] = np.cross(axes, (xyz[i] - p[i])[:, None, :]).swapaxes(1, 2)
            for h in range(ng):
                mujoco.mj_jac(model, data, j_buf, None, xyz[i, h], int(bodies[h]))
                d_mat[i, h, :, 6:] = j_buf[:, dof]
    return out


def compute_hand_gaps(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    pos: Any,
    quat: Any,
    ctrl: Any,
    obj_body_id: int,
    obj_geom_ids: Sequence[int],
    obj_pose: Any,
    geom_ids: Sequence[int] | np.ndarray | None = None,
    *,
    sdf_normal_fn: Callable[[mujoco.MjModel, mujoco.MjData, int, np.ndarray, dict[int, Any]], tuple[float, np.ndarray, np.ndarray]] | None = None,
    hull_cache: dict[int, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Batch signed geom-to-object gaps (m), surface witnesses, and local analytic gradients."""
    root, root_jnt, gs, aids, joints = _resolve_hand_kinematics(model, chains, side, geom_ids)
    p, q, u = _validate_hand_batch(model, pos, quat, ctrl)

    obj_b = int(obj_body_id)
    og = np.asarray(list(dict.fromkeys(int(g) for g in obj_geom_ids)), dtype=np.int64)
    obj_jnt = int(model.body_jntadr[obj_b]) if 0 <= obj_b < int(model.nbody) else -1
    if og.size == 0 or obj_jnt < 0 or int(model.jnt_type[obj_jnt]) != int(mujoco.mjtJoint.mjJNT_FREE) or obj_b == root:
        raise ValueError('Need a distinct free object body with collision geometry')

    n = int(p.shape[0])
    ng = int(gs.shape[0])
    obj = _validate_obj_pose_batch(obj_pose, n)

    allg = np.concatenate((gs, og))
    if bool(np.any(model.geom_rbound[allg] <= 0.0)):
        raise ValueError('Need bounded collision geometry (geom_rbound > 0)')

    k = int(model.jnt_qposadr[root_jnt])
    obj_qadr = int(model.jnt_qposadr[obj_jnt])
    addr = np.asarray(model.jnt_qposadr[joints], dtype=np.int64)
    dof = np.asarray(model.jnt_dofadr[joints], dtype=np.int64)
    hand_bodies = np.asarray(model.geom_bodyid[gs], dtype=np.int64)
    radii = model.geom_rbound[gs, None] + model.geom_rbound[og][None, :]

    data = mujoco.MjData(model)
    j_buf = np.empty((3, int(model.nv)), dtype=np.float64)
    seg = np.zeros(6, dtype=np.float64)
    cache = hull_cache if hull_cache is not None else {}

    gap = np.full((n, ng), np.nan, dtype=np.float64)
    hit = np.full((n, ng), -1, dtype=np.int64)
    point = np.full((n, ng, 3), np.nan, dtype=np.float64)
    other = np.full((n, ng, 3), np.nan, dtype=np.float64)
    grad = np.full((n, ng, 6 + int(aids.size)), np.nan, dtype=np.float64)

    for i in range(n):
        data.qpos[k : k + 3] = p[i]
        data.qpos[k + 3 : k + 7] = q[i]
        data.qpos[addr] = u[i, aids]
        data.qpos[obj_qadr : obj_qadr + 7] = obj[i]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

        delta = data.geom_xpos[gs, None] - data.geom_xpos[og][None, :]
        lower = np.linalg.norm(delta, axis=-1) - radii

        for h, order in enumerate(np.argsort(lower, axis=1)):
            g = int(gs[h])
            best = math.inf
            best_o = -1
            best_r = -1
            best_x: np.ndarray | None = None
            best_y: np.ndarray | None = None
            best_repaired = False

            for r_idx in order:
                r = int(r_idx)
                if float(lower[h, r]) > best + 1e-7:
                    break
                o = int(og[r])
                seg.fill(0.0)
                dist = float(mujoco.mj_geomDistance(model, data, g, o, _GAP_DISTMAX_M, seg))
                x_cand, y_cand = seg[:3].copy(), seg[3:].copy()
                repaired_flag = False
                # Detect & repair poisoned mesh witnesses BEFORE comparing against `best` (matches surface_alignment SSOT).
                if is_inconsistent_mesh_witness(model, data, g, o, dist, x_cand, y_cand, _GAP_DISTMAX_M):
                    repaired = recover_convex_mesh_pair_witness(model, data, g, o)
                    if repaired is None:
                        continue
                    dist = float(repaired[0])
                    x_cand = np.asarray(repaired[1], dtype=np.float64).copy()
                    y_cand = np.asarray(repaired[2], dtype=np.float64).copy()
                    repaired_flag = True
                if not math.isfinite(dist) or dist >= best or dist >= _GAP_DISTMAX_M:
                    continue
                best = dist
                best_o = o
                best_r = r
                best_x = x_cand
                best_y = y_cand
                best_repaired = repaired_flag

            if best_x is None or best_y is None or best_o < 0 or not math.isfinite(best):
                continue

            x_pt, y_pt = best_x, best_y
            if not best_repaired:
                # MuJoCo 3.3.7 can return swapped fromto endpoints when geom_type[g] > geom_type[o].
                # Disambiguate strictly by surface SDF membership (same SSOT as surface_alignment).
                oriented = False
                if sdf_normal_fn is not None:
                    d_x_g = abs(float(sdf_normal_fn(model, data, g, x_pt, cache)[0]))
                    d_y_o = abs(float(sdf_normal_fn(model, data, best_o, y_pt, cache)[0]))
                    d_y_g = abs(float(sdf_normal_fn(model, data, g, y_pt, cache)[0]))
                    d_x_o = abs(float(sdf_normal_fn(model, data, best_o, x_pt, cache)[0]))
                    err_keep = d_x_g + d_y_o
                    err_swap = d_y_g + d_x_o
                    if abs(err_keep - err_swap) > _SDF_ORDER_TIE_TOL_M:
                        if err_swap < err_keep:
                            x_pt, y_pt = y_pt, x_pt
                        oriented = True
                if not oriented and float(np.dot(x_pt - y_pt, delta[h, best_r])) * best < 0.0:
                    x_pt, y_pt = y_pt, x_pt

            hit[i, h] = best_o
            gap[i, h] = best
            point[i, h] = x_pt
            other[i, h] = y_pt

            if abs(best) < _GRAD_DIST_FLOOR_M:
                continue
            direction = (x_pt - y_pt) / best
            if abs(float(np.linalg.norm(direction)) - 1.0) > _GRAD_UNIT_TOL:
                continue
            mujoco.mj_jac(model, data, j_buf, None, x_pt, int(hand_bodies[h]))
            grad[i, h, :3] = direction
            grad[i, h, 3:6] = np.cross(x_pt - p[i], direction)
            grad[i, h, 6:] = direction @ j_buf[:, dof]

    return dict(
        geom_ids=gs.copy(),
        actuator_ids=aids.copy(),
        gap=gap,
        gradient=grad,
        point=point,
        other=other,
        obj_geom=hit,
    )


def _sample_candidate_hand_window(
    ctx: Any,
    kin_api: Any,
    cand: Any,
    side: str,
    geom_ids: Sequence[int] | np.ndarray | None,
    t_range: Sequence[float],
) -> dict[str, Any]:
    """Sample command-pose FK of ``cand`` on reference interval ``t_range``."""
    _, dense = _extract_candidate_dense(cand)
    hand_order = list(dense['hand_order'])
    if side not in hand_order:
        raise ValueError(f'Unknown hand side {side!r}; available: {hand_order}')
    h_idx = hand_order.index(side)

    if len(t_range) != 2:
        raise ValueError('t_range must be a 2-element (t0, t1) interval')
    t_arr = _as_float_array('t_range', t_range).reshape(-1)
    if t_arr.size != 2:
        raise ValueError('t_range must be a 2-element (t0, t1) interval')
    t0, t1 = float(t_arr[0]), float(t_arr[1])
    if not (math.isfinite(t0) and math.isfinite(t1)) or t1 < t0:
        raise ValueError(f'Invalid t_range {t_range!r}')

    ts = np.asarray(dense['reference_time_s'][:-1], dtype=np.float64)
    ix = np.flatnonzero((ts >= t0 - 1e-9) & (ts <= t1 + 1e-9))
    if ix.size == 0:
        raise ValueError(f'No commands in reference interval [{t0}, {t1}]')

    p = np.asarray(dense['wrist_position_world_m'][ix, h_idx], dtype=np.float64)
    q = np.asarray(dense['wrist_quaternion_wxyz'][ix, h_idx], dtype=np.float64)
    u = np.asarray(dense['actuator_target'][ix], dtype=np.float64)
    fk = kin_api.hand_fk(side, p, q, u, geom_ids)
    return dict(fk, t=ts[ix], ix=ix, h=h_idx, p=p, q=q, u=u, dense=dense)


def scan_hand_gaps_along_reference(
    ctx: Any,
    kin_api: Any,
    cand: Any,
    side: str,
    obj_id: Any,
    times_s: Sequence[float] | np.ndarray,
    geom_ids: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate command-pose signed gaps against ``obj_id``'s reference track at ``times_s``."""
    _, dense = _extract_candidate_dense(cand)
    hand_order = list(dense['hand_order'])
    if side not in hand_order:
        raise ValueError(f'Unknown hand side {side!r}; available: {hand_order}')
    h_idx = hand_order.index(side)

    ref_full = np.asarray(dense['reference_time_s'], dtype=np.float64)
    if ref_full.size < 2:
        raise ValueError('Candidate has no control commands')
    ts = ref_full[:-1]
    req_t = _as_float_array('times_s', times_s).reshape(-1)
    if (
        req_t.size == 0
        or not bool(np.isfinite(req_t).all())
        or float(req_t.min()) < float(ts[0]) - 1e-8
        or float(req_t.max()) > float(ref_full[-1]) + 1e-8
    ):
        raise ValueError('Expected finite times_s inside candidate reference range')

    ix = np.asarray([int(np.argmin(np.abs(ts - tv))) for tv in req_t], dtype=np.int64)
    t_sel = ts[ix]

    tr = kin_api.object_reference_track(obj_id)
    ot = np.asarray(tr['times_s'], dtype=np.float64)
    if (
        ot.size < 2
        or not bool(np.isfinite(ot).all())
        or bool(np.any(np.diff(ot) <= 0.0))
        or float(t_sel.min()) < float(ot[0]) - 1e-7
        or float(t_sel.max()) > float(ot[-1]) + 1e-7
    ):
        raise ValueError('Object reference track must strictly advance and cover requested times')

    obj_pos_track = np.asarray(tr['pos_world_m'], dtype=np.float64)
    obj_quat_track = np.asarray(tr['quat_wxyz'], dtype=np.float64).copy()
    obj_quat_track[1:] *= np.cumprod(
        np.where((obj_quat_track[:-1] * obj_quat_track[1:]).sum(axis=1) < 0.0, -1.0, 1.0)
    )[:, None]

    p_obj = np.stack([np.interp(t_sel, ot, col) for col in obj_pos_track.T], axis=1)
    q_obj = np.stack([np.interp(t_sel, ot, col) for col in obj_quat_track.T], axis=1)
    q_norms = np.linalg.norm(q_obj, axis=1, keepdims=True)
    if bool((q_norms < 1e-8).any()) or not bool(np.isfinite(q_norms).all()):
        raise ValueError('Degenerate interpolated object orientation')
    q_obj = q_obj / q_norms
    obj_pose = np.concatenate((p_obj, q_obj), axis=1)

    res = kin_api.hand_gaps(
        side,
        dense['wrist_position_world_m'][ix, h_idx],
        dense['wrist_quaternion_wxyz'][ix, h_idx],
        dense['actuator_target'][ix],
        obj_id,
        obj_pose,
        geom_ids,
    )
    rot_obj = Rotation.from_quat(q_obj[:, [1, 2, 3, 0]]).as_matrix()
    local_pts = (res['other'] - p_obj[:, None, :]) @ rot_obj
    dir_local = res['gradient'][..., :3] @ rot_obj
    return dict(
        res,
        t=t_sel,
        ix=ix,
        obj_pose=obj_pose,
        local=local_pts,
        direction_local=dir_local,
    )


def fit_hand_landmarks(
    ctx: Any,
    kin_api: Any,
    cand: Any,
    side: str,
    geom_ids: Sequence[int] | np.ndarray,
    t_range: Sequence[float],
    goal_world_m: Any,
    *,
    weight: Any = 1.0,
    sigma_m: float = 0.001,
    pos_m: Any = 0.004,
    rot_rad: Any = 0.035,
    joint_rad: Any = 0.12,
    iters: int = 6,
    smooth_s: float = 0.025,
    ramp_s: float = 0.1,
) -> tuple[Any, dict[str, Any]]:
    """Damped Gauss-Newton IK fitting selected collision-geom centers toward ``goal_world_m``."""
    if isinstance(iters, bool) or not isinstance(iters, (int, np.integer)) or int(iters) < 1:
        raise ValueError(f'iters must be an integer >= 1, got {iters!r}')
    if isinstance(sigma_m, bool) or not math.isfinite(float(sigma_m)) or float(sigma_m) <= 0.0:
        raise ValueError(f'sigma_m must be finite and > 0, got {sigma_m!r}')
    if isinstance(smooth_s, bool) or not math.isfinite(float(smooth_s)) or float(smooth_s) < 0.0:
        raise ValueError(f'smooth_s must be finite and >= 0, got {smooth_s!r}')
    if isinstance(ramp_s, bool) or not math.isfinite(float(ramp_s)) or float(ramp_s) < 0.0:
        raise ValueError(f'ramp_s must be finite and >= 0, got {ramp_s!r}')

    samp = _sample_candidate_hand_window(ctx, kin_api, cand, side, geom_ids, t_range)
    p, q, u, t, ix, h_idx, ids, dense = (
        samp['p'],
        samp['q'],
        samp['u'],
        samp['t'],
        samp['ix'],
        samp['h'],
        samp['actuator_ids'],
        samp['dense'],
    )
    n = int(len(ix))
    ng = int(samp['xyz'].shape[1])
    m_dim = int(len(ids)) + 6

    goal = np.broadcast_to(_as_float_array('goal_world_m', goal_world_m), samp['xyz'].shape).copy()
    w_raw = _as_float_array('weight', weight)
    if w_raw.ndim == 1 and w_raw.shape == (ng,) and ng != 3:
        w_raw = w_raw[None, :, None]
    elif w_raw.ndim == 2 and w_raw.shape == (n, ng):
        w_raw = w_raw[:, :, None]
    w = np.broadcast_to(w_raw, goal.shape) / float(sigma_m)
    if not bool(np.isfinite(goal).all()) or not bool(np.isfinite(w).all()) or bool(np.any(w < 0.0)):
        raise ValueError('Need finite goal_world_m and finite nonnegative weight')

    scales = np.concatenate((
        np.broadcast_to(_as_float_array('pos_m', pos_m), (3,)),
        np.broadcast_to(_as_float_array('rot_rad', rot_rad), (3,)),
        np.broadcast_to(_as_float_array('joint_rad', joint_rad), (len(ids),)),
    ))
    if not bool(np.isfinite(scales).all()) or bool(np.any(scales < 0.0)):
        raise ValueError('pos_m, rot_rad, joint_rad must be finite and >= 0')

    rot_base = Rotation.from_quat(q[:, [1, 2, 3, 0]])

    def _pose_from_delta(x_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_new = p + x_vec[:, :3]
        q_xyzw = (Rotation.from_rotvec(x_vec[:, 3:6]) * rot_base).as_quat()
        q_wxyz = np.roll(q_xyzw, 1, axis=1)
        q_wxyz[np.sum(q_wxyz * q, axis=1) < 0.0] *= -1.0
        u_new = u.copy()
        u_new[:, ids] += x_vec[:, 6:]
        return p_new, q_wxyz, u_new

    bounds: dict[int, tuple[float, float]] = {}
    for ch in kin_api.chains:
        if str(ch.get('side')) != str(side):
            continue
        for aid, lo_v, hi_v in zip(ch['actuator_ids'], ch['lower'], ch['upper']):
            bounds[int(aid)] = (float(lo_v), float(hi_v))
    lo_arr = np.asarray([bounds[int(aid)][0] for aid in ids], dtype=np.float64)
    hi_arr = np.asarray([bounds[int(aid)][1] for aid in ids], dtype=np.float64)
    margin = np.where((hi_arr - lo_arr) > (2.0 * _JOINT_BOUND_MARGIN_RAD), _JOINT_BOUND_MARGIN_RAD, 0.0)
    low = np.minimum(0.0, lo_arr + margin - u[:, ids])
    high = np.maximum(0.0, hi_arr - margin - u[:, ids])

    x = np.zeros((n, m_dim), dtype=np.float64)
    eye_m = np.eye(m_dim, dtype=np.float64)
    for _ in range(int(iters)):
        fk = kin_api.hand_fk(side, *_pose_from_delta(x), geom_ids, jac=True)
        a_mat = (fk['jac'] * w[..., None]).reshape(n, -1, m_dim)
        rhs = ((goal - fk['xyz']) * w).reshape(n, -1, 1) + a_mat @ x[..., None]
        b_mat = a_mat * scales
        bt = b_mat.swapaxes(1, 2)
        z = np.linalg.solve(bt @ b_mat + eye_m, bt @ rhs)[..., 0] * scales
        x += 0.75 * (z - x)
        x[:, 6:] = np.clip(x[:, 6:], low, high)

    if float(smooth_s) > 0.0 and n > 1:
        dt_act = float(np.median(np.diff(np.asarray(dense['actual_time_s'], dtype=np.float64)[ix])))
        if math.isfinite(dt_act) and dt_act > 0.0:
            x = gaussian_filter1d(x, float(smooth_s) / dt_act, axis=0, mode='nearest')

    t0, t1 = float(t_range[0]), float(t_range[1])
    if float(ramp_s) > 0.0:
        r = np.clip(np.minimum(t - t0, t1 - t) / float(ramp_s), 0.0, 1.0)
        x *= (r**3 * (10.0 + r * (-15.0 + 6.0 * r)))[:, None]
    x[:, 6:] = np.clip(x[:, 6:], low, high)

    p_out, q_out, u_out = _pose_from_delta(x)
    out_dense: dict[str, Any] = {
        k: np.array(dense[k], copy=True)
        for k in ('wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target', 'actual_time_s', 'reference_time_s')
    }
    out_dense['hand_order'] = list(dense['hand_order'])
    if 'control_valid' in dense and dense['control_valid'] is not None:
        out_dense['control_valid'] = np.array(dense['control_valid'], copy=True)
    out_dense['wrist_position_world_m'][ix, h_idx] = p_out
    turned = np.any(x[:, 3:6] != 0.0, axis=1)
    out_dense['wrist_quaternion_wxyz'][ix[turned], h_idx] = q_out[turned]
    out_dense['actuator_target'][ix] = u_out
    result = ctx.from_dense(out_dense)
    final_xyz = _sample_candidate_hand_window(ctx, kin_api, result, side, geom_ids, t_range)['xyz']
    return result, dict(
        t=t,
        initial=samp['xyz'],
        goal=goal,
        final=final_xyz,
        delta=x,
        actuator_ids=ids,
    )


def _collect_hand_subtree_bodies(model: mujoco.MjModel, root_bid: int) -> set[int]:
    """Collect all body IDs in the kinematic subtree rooted at ``root_bid``."""
    sel = {int(root_bid)}
    for b in range(int(root_bid) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in sel:
            sel.add(b)
    return sel


def _resolve_hand_body_ids(
    model: mujoco.MjModel,
    root_bid: int,
    side: str,
    body_ids: Any,
) -> tuple[np.ndarray, bool]:
    """Resolve a body ID/name or 1D sequence into hand-subtree int64 body IDs (duplicates allowed)."""
    subtree = _collect_hand_subtree_bodies(model, root_bid)
    if isinstance(body_ids, (bool, np.bool_)):
        raise ValueError('body_ids must be body IDs or names, not bool')
    if isinstance(body_ids, (int, np.integer, str)):
        raw_items: list[Any] = [body_ids]
        single_body = True
    elif isinstance(body_ids, (bytes, bytearray, Mapping)):
        raise ValueError('body_ids must be a body ID/name or a non-empty 1D sequence')
    else:
        if isinstance(body_ids, np.ndarray):
            if body_ids.ndim != 1 or body_ids.size == 0:
                raise ValueError('body_ids array must be non-empty and 1D')
            if body_ids.dtype == np.bool_ or body_ids.dtype.kind == 'b':
                raise ValueError('body_ids must be body IDs or names, not boolean array')
            raw_items = body_ids.tolist()
        elif isinstance(body_ids, Sequence):
            raw_items = list(body_ids)
        else:
            raise ValueError('body_ids must be a body ID/name or a non-empty 1D sequence')
        if not raw_items:
            raise ValueError('body_ids must be non-empty')
        single_body = False

    resolved: list[int] = []
    nbody = int(model.nbody)
    for elem in raw_items:
        if isinstance(elem, (bool, np.bool_)):
            raise ValueError('body_ids elements must be int body IDs or body names, not bool')
        if isinstance(elem, (int, np.integer)):
            bid = int(elem)
            if not (0 <= bid < nbody):
                raise ValueError(f'body_id {bid} out of range [0, {nbody})')
        elif isinstance(elem, str):
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, elem))
            if bid < 0:
                raise ValueError(f'Unknown MuJoCo body name: {elem!r}')
        else:
            raise ValueError(f'body_ids element must be int or str, got {type(elem).__name__}')
        if bid not in subtree:
            raise ValueError(f'Body {bid} does not belong to hand subtree on side {side!r}')
        resolved.append(bid)
    return np.asarray(resolved, dtype=np.int64), single_body


def _validate_contact_vec_batch(
    name: str,
    val: Any,
    n: int,
    nk: int,
    single_body: bool,
) -> np.ndarray:
    """Validate and broadcast world-frame contact points or force vectors to shape ``(N, K, 3)``."""
    arr = _as_float_array(name, val)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f'{name} must be finite')
    if arr.ndim == 1:
        if single_body and arr.shape == (3,):
            return np.broadcast_to(arr[None, None, :], (n, 1, 3)).copy()
        raise ValueError(f'1D {name} of shape {arr.shape} requires a single body and shape (3,)')
    if arr.ndim == 2:
        if single_body:
            if arr.shape == (1, 3):
                return np.broadcast_to(arr[:, None, :], (n, 1, 3)).copy()
            if arr.shape == (n, 3):
                return arr[:, None, :].copy()
            raise ValueError(f'2D {name} for single body must have shape ({n}, 3) or (1, 3), got {arr.shape}')
        if arr.shape == (nk, 3):
            return np.broadcast_to(arr[None, :, :], (n, nk, 3)).copy()
        raise ValueError(f'2D {name} must have shape ({nk}, 3), got {arr.shape}')
    if arr.ndim == 3:
        if arr.shape == (1, nk, 3):
            return np.broadcast_to(arr, (n, nk, 3)).copy()
        if arr.shape == (n, nk, 3):
            return arr.copy()
        raise ValueError(f'3D {name} must have shape ({n}, {nk}, 3) or (1, {nk}, 3), got {arr.shape}')
    raise ValueError(f'{name} must be 1D, 2D, or 3D, got ndim={arr.ndim}')


def compute_force_to_ctrl_delta(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    pos: Any,
    quat: Any,
    ctrl: Any,
    body_ids: Any,
    points_world_m: Any,
    forces_world_n: Any,
    *,
    clip_to_bounds: bool = True,
) -> dict[str, np.ndarray]:
    """Map desired world forces applied BY the hand ON the environment to exact position-servo ``delta_ctrl``.

    Pure stateless virtual work ``tau = sum_k J_k^T f_k`` evaluated on a private ``MjData`` at each
    command pose's zero-torque equilibrium configuration, respecting compiled ``actuator_gainprm``,
    ``actuator_biasprm``, ``actuator_gear``, ``actuator_forcerange``, and ``actuator_ctrlrange``.
    """
    from ._kin_comotion import _clip_f4_safe_1d
    from ._primitives import _position_servo_params

    if not isinstance(clip_to_bounds, (bool, np.bool_)):
        raise TypeError(f'clip_to_bounds must be bool, got {type(clip_to_bounds).__name__}')
    do_clip = bool(clip_to_bounds)

    root, root_jnt, _gs, aids, joints = _resolve_hand_kinematics(model, chains, side, None)
    p, q, u = _validate_hand_batch(model, pos, quat, ctrl)
    n = int(p.shape[0])
    n_act = int(aids.size)
    bids, single_body = _resolve_hand_body_ids(model, root, side, body_ids)
    nk = int(bids.size)

    pts = _validate_contact_vec_batch('points_world_m', points_world_m, n, nk, single_body)
    fcs = _validate_contact_vec_batch('forces_world_n', forces_world_n, n, nk, single_body)

    kp = np.empty(n_act, dtype=np.float64)
    b0 = np.empty(n_act, dtype=np.float64)
    b1 = np.empty(n_act, dtype=np.float64)
    gear = np.empty(n_act, dtype=np.float64)
    for j, ai in enumerate(aids.tolist()):
        is_pos, kp_i, b0_i, b1_i, g_i = _position_servo_params(model, int(ai))
        if not is_pos:
            raise ValueError(
                f'Actuator {int(ai)} on side {side!r} is not a stateless finite affine position servo '
                f'(requires mjDYN_NONE, mjGAIN_FIXED with kp>0, mjBIAS_AFFINE with b1<0, gear!=0)'
            )
        kp[j] = kp_i
        b0[j] = b0_i
        b1[j] = b1_i
        gear[j] = g_i

    f_lim = np.asarray(model.actuator_forcelimited[aids], dtype=bool)
    f_lo = np.asarray(model.actuator_forcerange[aids, 0], dtype=np.float64)
    f_hi = np.asarray(model.actuator_forcerange[aids, 1], dtype=np.float64)
    if bool(f_lim.any()):
        if not (bool(np.isfinite(f_lo[f_lim]).all()) and bool(np.isfinite(f_hi[f_lim]).all())):
            raise ValueError('Non-finite actuator_forcerange on force-limited hand actuator')
        if bool((f_lo[f_lim] > f_hi[f_lim]).any()):
            raise ValueError('Inverted actuator_forcerange (lo > hi) on hand actuator')

    c_lim = np.asarray(model.actuator_ctrllimited[aids], dtype=bool)
    c_lo = np.asarray(model.actuator_ctrlrange[aids, 0], dtype=np.float64)
    c_hi = np.asarray(model.actuator_ctrlrange[aids, 1], dtype=np.float64)
    if bool(c_lim.any()):
        if not (bool(np.isfinite(c_lo[c_lim]).all()) and bool(np.isfinite(c_hi[c_lim]).all())):
            raise ValueError('Non-finite actuator_ctrlrange on ctrl-limited hand actuator')
        if bool((c_lo[c_lim] > c_hi[c_lim]).any()):
            raise ValueError('Inverted actuator_ctrlrange (lo > hi) on hand actuator')

    k_root = int(model.jnt_qposadr[root_jnt])
    addr = np.asarray(model.jnt_qposadr[joints], dtype=np.int64)
    dof = np.asarray(model.jnt_dofadr[joints], dtype=np.int64)

    data = mujoco.MjData(model)
    j_buf = np.empty((3, int(model.nv)), dtype=np.float64)

    delta_ctrl = np.empty((n, n_act), dtype=np.float64)
    ctrl_target = u.copy()
    joint_torque_nm = np.empty((n, n_act), dtype=np.float64)
    clamped_torque_nm = np.empty((n, n_act), dtype=np.float64)
    force_saturated = np.zeros((n, n_act), dtype=bool)
    ctrl_saturated = np.zeros((n, n_act), dtype=bool)

    for i in range(n):
        u0_i = u[i, aids]
        # Respect MuJoCo's effective ctrlrange clamp when computing baseline static equilibrium configuration.
        u0_eff_i = np.where(c_lim, np.clip(u0_i, c_lo, c_hi), u0_i)
        # Exact zero-torque equilibrium angle for affine position servo: kp*u_eff + b0 + b1*(gear*q) = 0
        q_eq_i = -(kp * u0_eff_i + b0) / (b1 * gear)

        data.qpos[k_root : k_root + 3] = p[i]
        data.qpos[k_root + 3 : k_root + 7] = q[i]
        data.qpos[addr] = q_eq_i
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

        tau_i = np.zeros(n_act, dtype=np.float64)
        for h in range(nk):
            j_buf.fill(0.0)
            mujoco.mj_jac(model, data, j_buf, None, pts[i, h], int(bids[h]))
            tau_i += j_buf[:, dof].T @ fcs[i, h]
        joint_torque_nm[i] = tau_i

        f_act_req = tau_i / gear
        f_sat_i = f_lim & ((f_act_req < f_lo) | (f_act_req > f_hi))
        force_saturated[i] = f_sat_i
        f_act_eff = np.where(f_lim, np.clip(f_act_req, f_lo, f_hi), f_act_req) if do_clip else f_act_req

        # Exact affine equilibrium control: kp * u_raw + b0 + b1 * (gear * q_eq) = f_act_eff
        u_raw_i = (f_act_eff - b0 - b1 * (gear * q_eq_i)) / kp
        c_sat_i = c_lim & ((u_raw_i < c_lo) | (u_raw_i > c_hi))
        ctrl_saturated[i] = c_sat_i

        if do_clip:
            u_tgt_i = u_raw_i.copy()
            for j in range(n_act):
                if c_lim[j]:
                    lo_j, hi_j = float(c_lo[j]), float(c_hi[j])
                    if lo_j == hi_j:
                        u_tgt_i[j] = lo_j
                    else:
                        clipped = float(_clip_f4_safe_1d(np.array([u_raw_i[j]], dtype=np.float64), lo_j, hi_j)[0])
                        if lo_j <= clipped <= hi_j:
                            u_tgt_i[j] = clipped
                        else:
                            u_tgt_i[j] = float(np.clip(u_raw_i[j], lo_j, hi_j))
        else:
            u_tgt_i = u_raw_i

        delta_ctrl[i] = u_tgt_i - u0_i
        ctrl_target[i, aids] = u_tgt_i

        # Exact MuJoCo-achievable static torque under compiled actuator_ctrlrange and actuator_forcerange
        u_hw_i = np.where(c_lim, np.clip(u_tgt_i, c_lo, c_hi), u_tgt_i)
        f_ach_raw = kp * u_hw_i + b0 + b1 * (gear * q_eq_i)
        f_ach = np.where(f_lim, np.clip(f_ach_raw, f_lo, f_hi), f_ach_raw)
        clamped_torque_nm[i] = gear * f_ach

    return dict(
        body_ids=bids.copy(),
        actuator_ids=aids.copy(),
        delta_ctrl=delta_ctrl,
        ctrl_target=ctrl_target,
        joint_torque_nm=joint_torque_nm,
        clamped_torque_nm=clamped_torque_nm,
        force_saturated=force_saturated,
        ctrl_saturated=ctrl_saturated,
    )


__all__ = [
    'compute_force_to_ctrl_delta',
    'compute_hand_fk',
    'compute_hand_gaps',
    'fit_hand_landmarks',
    'scan_hand_gaps_along_reference',
]
