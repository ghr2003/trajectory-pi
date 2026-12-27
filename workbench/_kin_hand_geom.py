"""White-box batch command-pose hand kinematics, signed surface gaps, and exact force-to-control mapping.

All routines run strictly on private ``mujoco.MjData(model)`` instances: they never step
physics, never write ``ctx.data``, and never hardcode hardware morphology or joint counts.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ._mesh_witness import is_inconsistent_mesh_witness, recover_convex_mesh_pair_witness
from .kinematics_math import quat_wxyz_to_mat3

# Upper search radius (m) passed to mj_geomDistance; well above any tabletop manipulation span.
_GAP_DISTMAX_M = 100.0
# Minimum witness separation |dist| (m) for normalizing (p_hand - p_obj) / dist into a unit gradient.
_GRAD_DIST_FLOOR_M = 1e-8
# Unit-norm tolerance verifying geometric consistency of normalized separation direction.
_GRAD_UNIT_TOL = 1e-3
# Surface SDF tie tolerance (m) when disambiguating MuJoCo 3.3.7 fromto endpoint ordering.
_SDF_ORDER_TIE_TOL_M = 1e-9

_MJGEOM_PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)
_MJGEOM_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_MJGEOM_CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_MJGEOM_ELLIPSOID = int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
_MJGEOM_CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
_MJGEOM_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_MJGEOM_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
_SMOOTH_GEOM_TYPES = frozenset((_MJGEOM_SPHERE, _MJGEOM_CAPSULE, _MJGEOM_ELLIPSOID, _MJGEOM_PLANE))


def get_static_meta_fast(ctx: Any) -> Mapping[str, Any]:
    """Return static scene metadata without triggering ``ctx.meta`` disk reads or ``freeze_readonly``.

    Falls back to ``ctx.meta`` for lightweight test doubles that only expose ``.meta``.
    """
    static = getattr(ctx, '_static_meta', None)
    if isinstance(static, Mapping):
        return static
    meta = getattr(ctx, 'meta', None)
    return meta if isinstance(meta, Mapping) else {}


def get_chains_fast(ctx: Any, kin_api: Any = None) -> Sequence[Mapping[str, Any]]:
    """Return active kinematic chains without triggering ``ctx.meta``."""
    if kin_api is not None:
        ch = getattr(kin_api, 'chains', None)
        if ch is not None:
            return ch
    kin = getattr(ctx, '_kin', None)
    if kin is None:
        kin = getattr(ctx, 'kin', None)
    if kin is not None:
        ch = getattr(kin, 'chains', None)
        if ch is not None:
            return ch
    meta = getattr(ctx, 'meta', None)
    if isinstance(meta, Mapping):
        return meta.get('chains') or ()
    return ()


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
    """Convert ``val`` to float64 ndarray while rejecting bool, complex, string/bytes, and non-real arrays."""
    if _contains_bool_element(val):
        raise ValueError(f'{name} must be numeric, not bool')
    if isinstance(val, (complex, np.complexfloating, str, bytes, bytearray, memoryview)):
        raise ValueError(f'{name} must be real numeric, not {type(val).__name__}')
    raw = np.asarray(val)
    if raw.dtype == np.bool_ or raw.dtype.kind == 'b':
        raise ValueError(f'{name} must be numeric, not boolean array')
    if raw.dtype.kind == 'c' or np.iscomplexobj(raw):
        raise ValueError(f'{name} must be real numeric, not complex')
    if raw.dtype.kind not in ('i', 'u', 'f', 'O'):
        raise ValueError(f'{name} must be real numeric, not dtype {raw.dtype}')
    if raw.dtype == object:
        for x in raw.flat:
            if isinstance(x, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(x, (int, float, np.integer, np.floating)):
                raise ValueError(f'{name} must contain real numbers, not {type(x).__name__}')
    try:
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be numeric: {exc}') from exc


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
    root_col = [
        int(g)
        for g in range(int(model.body_geomadr[root]), int(model.body_geomadr[root]) + int(model.body_geomnum[root]))
        if int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0
    ]
    allowed_explicit = set(allowed) | set(root_col)
    if geom_ids is None:
        gs = np.asarray(allowed, dtype=np.int64)
    else:
        raw_gs = np.asarray(geom_ids)
        if raw_gs.ndim != 1 or raw_gs.size == 0 or raw_gs.dtype.kind not in ('i', 'u'):
            raise ValueError('Expected a non-empty 1D sequence of integer collision geom IDs')
        gs = raw_gs.astype(np.int64, copy=True)
        if len(set(gs.tolist())) != len(gs):
            raise ValueError('Duplicate geom_ids are not allowed')
        if not set(gs.tolist()) <= allowed_explicit:
            raise ValueError(f'geom_ids must be a subset of hand collision geoms on side {side!r}')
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


def resolve_affine_position_servo_map(
    model: mujoco.MjModel,
    aids: np.ndarray,
    joints: np.ndarray,
    side: str,
) -> dict[str, np.ndarray]:
    """Resolve exact stateless MuJoCo affine position-servo mapping ``q_eq(u) = dq_du * u + q_offset``.

    Matches ``_primitives._position_servo_params`` (SSOT) so positive/negative/non-unit ``actuator_gear``,
    ``biasprm[0]``, and ``biasprm[1]`` are honored consistently across FK, gaps, preload, IK, and polish.
    """
    from ._primitives import _position_servo_params

    n_act = int(aids.size)
    kp = np.empty(n_act, dtype=np.float64)
    b0 = np.empty(n_act, dtype=np.float64)
    b1 = np.empty(n_act, dtype=np.float64)
    gear = np.empty(n_act, dtype=np.float64)
    for j, ai in enumerate(aids.tolist()):
        is_pos, kp_i, b0_i, b1_i, g_i = _position_servo_params(model, int(ai))
        if not is_pos:
            raise ValueError(
                f'Actuator {int(ai)} on side {side!r} is not a stateless finite affine position servo '
                '(requires mjDYN_NONE, mjGAIN_FIXED with kp>0, mjBIAS_AFFINE with b1<0, gear!=0)'
            )
        kp[j] = kp_i
        b0[j] = b0_i
        b1[j] = b1_i
        gear[j] = g_i

    denom = b1 * gear
    dq_du = -kp / denom
    q_offset = -b0 / denom

    c_lim = np.asarray(model.actuator_ctrllimited[aids], dtype=bool)
    ctrl_lo = np.where(c_lim, np.asarray(model.actuator_ctrlrange[aids, 0], dtype=np.float64), -np.inf)
    ctrl_hi = np.where(c_lim, np.asarray(model.actuator_ctrlrange[aids, 1], dtype=np.float64), np.inf)
    j_lim = np.asarray(model.jnt_limited[joints], dtype=bool)
    eff_lo = ctrl_lo.copy()
    eff_hi = ctrl_hi.copy()
    for j in range(n_act):
        if bool(j_lim[j]):
            jlo = float(model.jnt_range[joints[j], 0])
            jhi = float(model.jnt_range[joints[j], 1])
            if math.isfinite(jlo) and math.isfinite(jhi):
                u_a = (jlo - float(q_offset[j])) / float(dq_du[j])
                u_b = (jhi - float(q_offset[j])) / float(dq_du[j])
                u_min, u_max = (u_a, u_b) if u_a <= u_b else (u_b, u_a)
                eff_lo[j] = max(float(eff_lo[j]), u_min)
                eff_hi[j] = min(float(eff_hi[j]), u_max)
    return {
        'kp': kp,
        'b0': b0,
        'b1': b1,
        'gear': gear,
        'dq_du': dq_du,
        'q_offset': q_offset,
        'ctrl_limited': c_lim,
        'ctrl_lo': ctrl_lo,
        'ctrl_hi': ctrl_hi,
        'eff_lo': eff_lo,
        'eff_hi': eff_hi,
    }


def _raw_geom_pair_distance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    g_a: int,
    g_b: int,
    distmax: float,
    seg: np.ndarray,
    *,
    geom_types: np.ndarray | None = None,
    cutoff: float = math.inf,
) -> tuple[float, np.ndarray, np.ndarray, bool] | None:
    """Raw C++ ``mj_geomDistance`` in canonical ``geom_type[a] <= geom_type[b]`` order plus witness repair.

    Calling ``mj_geomDistance`` with ``geom_type[first] <= geom_type[second]`` matches MuJoCo's
    upper-triangular collision dispatch table and avoids MuJoCo 3.3.7's swapped ``fromto`` output
    on mixed geom types before exact surface-membership orientation.
    """
    dmax = float(distmax)
    if math.isnan(dmax):
        return None
    gtypes = model.geom_type if geom_types is None else geom_types
    seg.fill(0.0)
    if int(gtypes[g_a]) <= int(gtypes[g_b]):
        dist = float(mujoco.mj_geomDistance(model, data, g_a, g_b, dmax, seg))
        pa_view, pb_view = seg[:3], seg[3:]
    else:
        dist = float(mujoco.mj_geomDistance(model, data, g_b, g_a, dmax, seg))
        pa_view, pb_view = seg[3:], seg[:3]
    if is_inconsistent_mesh_witness(model, data, g_a, g_b, dist, pa_view, pb_view, dmax):
        repaired = recover_convex_mesh_pair_witness(model, data, g_a, g_b)
        if repaired is None:
            return None
        dist = float(repaired[0])
        if not math.isfinite(dist) or not (dist < dmax) or dist >= cutoff:
            return None
        pt_a = np.asarray(repaired[1], dtype=np.float64).copy()
        pt_b = np.asarray(repaired[2], dtype=np.float64).copy()
        return dist, pt_a, pt_b, True
    if not math.isfinite(dist) or not (dist < dmax) or dist >= cutoff:
        return None
    return dist, pa_view.copy(), pb_view.copy(), False


def _fast_geom_surface_residual(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gid: int,
    p_world: np.ndarray,
    hull_cache: dict[int, Any],
    sdf_normal_fn: Callable[[mujoco.MjModel, mujoco.MjData, int, np.ndarray, dict[int, Any]], tuple[float, np.ndarray, np.ndarray]],
    mesh_hull_fn: Callable[[mujoco.MjModel, int], dict[str, Any]],
) -> float | None:
    """Fast O(F) exact convex-hull boundary residual for ``mjGEOM_MESH`` and O(1) closed-form scalar SDF for primitives.

    For a convex collision mesh ``H = {x : A x + b <= 0}`` with unit outward face normals ``A``,
    ``max(A p_loc + b) == 0`` iff ``p_loc`` lies on ``dH``, strictly ``< 0`` inside, and strictly
    ``> 0`` outside. Avoids expensive full point-to-triangle Voronoi scans and unnecessary normal
    allocations during endpoint disambiguation.
    """
    gtype = int(model.geom_type[gid])
    gpos = data.geom_xpos[gid]
    gmat = data.geom_xmat[gid]
    dx = float(p_world[0]) - float(gpos[0])
    dy = float(p_world[1]) - float(gpos[1])
    dz = float(p_world[2]) - float(gpos[2])
    px = float(gmat[0]) * dx + float(gmat[3]) * dy + float(gmat[6]) * dz
    py = float(gmat[1]) * dx + float(gmat[4]) * dy + float(gmat[7]) * dz
    pz = float(gmat[2]) * dx + float(gmat[5]) * dy + float(gmat[8]) * dz

    if gtype == _MJGEOM_MESH:
        mid = int(model.geom_dataid[gid])
        entry = hull_cache.get(mid)
        if entry is None:
            entry = mesh_hull_fn(model, mid)
            hull_cache[mid] = entry
        eqs = entry.get('equations')
        if eqs is not None and len(eqs) > 0:
            p_loc = np.array((px, py, pz), dtype=np.float64)
            return abs(float(np.max(eqs[:, :3] @ p_loc + eqs[:, 3])))
        return None
    sz = model.geom_size[gid]
    if gtype == _MJGEOM_SPHERE:
        return abs(math.hypot(px, py, pz) - float(sz[0]))
    if gtype == _MJGEOM_CAPSULE:
        r, hl = float(sz[0]), float(sz[1])
        zc = -hl if pz < -hl else (hl if pz > hl else pz)
        return abs(math.hypot(px, py, pz - zc) - r)
    if gtype == _MJGEOM_BOX:
        sx, sy, szz = float(sz[0]), float(sz[1]), float(sz[2])
        cx = -sx if px < -sx else (sx if px > sx else px)
        cy = -sy if py < -sy else (sy if py > sy else py)
        cz = -szz if pz < -szz else (szz if pz > szz else pz)
        ext_d = math.hypot(px - cx, py - cy, pz - cz)
        if ext_d > 1e-12:
            return ext_d
        return abs(min(sx - abs(px), sy - abs(py), szz - abs(pz)))
    if gtype == _MJGEOM_CYLINDER:
        r, hl = float(sz[0]), float(sz[1])
        d_rad = math.hypot(px, py) - r
        d_ax = abs(pz) - hl
        if d_rad > 1e-12 or d_ax > 1e-12:
            return math.hypot(d_rad if d_rad > 0.0 else 0.0, d_ax if d_ax > 0.0 else 0.0)
        return abs(d_rad if d_rad >= d_ax else d_ax)
    if gtype == _MJGEOM_ELLIPSOID:
        s0, s1, s2 = float(sz[0]), float(sz[1]), float(sz[2])
        scaled = math.hypot(px / (s0 if s0 > 1e-9 else 1e-9), py / (s1 if s1 > 1e-9 else 1e-9), pz / (s2 if s2 > 1e-9 else 1e-9))
        return abs((scaled - 1.0) * min(s0, s1, s2))
    if gtype == _MJGEOM_PLANE:
        return abs(pz)
    return abs(float(sdf_normal_fn(model, data, gid, p_world, hull_cache)[0]))


def _orient_pair_witness(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    g_a: int,
    g_b: int,
    dist: float,
    pt_a: np.ndarray,
    pt_b: np.ndarray,
    repaired_flag: bool,
    *,
    sdf_normal_fn: Callable[[mujoco.MjModel, mujoco.MjData, int, np.ndarray, dict[int, Any]], tuple[float, np.ndarray, np.ndarray]] | None = None,
    hull_cache: dict[int, Any] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
    """Orient raw witness endpoints ``(pt_a, pt_b)`` onto ``(g_a, g_b)`` and compute outward unit normal."""
    from .kin_api import _geom_local_surface_sdf_and_normal, _mesh_hull_cache_entry

    eff_sdf = _geom_local_surface_sdf_and_normal if sdf_normal_fn is None else sdf_normal_fn
    cache = hull_cache if hull_cache is not None else {}
    gtypes = model.geom_type
    ta_t = int(gtypes[g_a])
    tb_t = int(gtypes[g_b])
    if not repaired_flag:
        oriented = False
        has_mesh = ta_t == _MJGEOM_MESH or tb_t == _MJGEOM_MESH
        if eff_sdf is _geom_local_surface_sdf_and_normal:
            try:
                r_aa = _fast_geom_surface_residual(model, data, g_a, pt_a, cache, eff_sdf, _mesh_hull_cache_entry)
                r_bb = _fast_geom_surface_residual(model, data, g_b, pt_b, cache, eff_sdf, _mesh_hull_cache_entry)
                r_ab = _fast_geom_surface_residual(model, data, g_a, pt_b, cache, eff_sdf, _mesh_hull_cache_entry)
                r_ba = _fast_geom_surface_residual(model, data, g_b, pt_a, cache, eff_sdf, _mesh_hull_cache_entry)
                if r_aa is not None and r_bb is not None and r_ab is not None and r_ba is not None:
                    err_keep = r_aa + r_bb
                    err_swap = r_ab + r_ba
                    if has_mesh:
                        if (
                            math.isfinite(err_keep)
                            and math.isfinite(err_swap)
                            and min(err_keep, err_swap) <= _SDF_ORDER_TIE_TOL_M
                            and abs(err_keep - err_swap) > _SDF_ORDER_TIE_TOL_M
                        ):
                            if err_swap < err_keep:
                                pt_a, pt_b = pt_b, pt_a
                            oriented = True
                    else:
                        if math.isfinite(err_keep) and math.isfinite(err_swap) and abs(err_keep - err_swap) > _SDF_ORDER_TIE_TOL_M:
                            if err_swap < err_keep:
                                pt_a, pt_b = pt_b, pt_a
                            oriented = True
                        else:
                            # Exact primitive SDF already tied within tolerance; skip duplicate eff_sdf call.
                            oriented = False
            except Exception:
                oriented = False
        if not oriented and eff_sdf is not None and (has_mesh or eff_sdf is not _geom_local_surface_sdf_and_normal):
            try:
                d_aa = abs(float(eff_sdf(model, data, g_a, pt_a, cache)[0]))
                d_bb = abs(float(eff_sdf(model, data, g_b, pt_b, cache)[0]))
                d_ab = abs(float(eff_sdf(model, data, g_a, pt_b, cache)[0]))
                d_ba = abs(float(eff_sdf(model, data, g_b, pt_a, cache)[0]))
                err_keep = d_aa + d_bb
                err_swap = d_ab + d_ba
                if math.isfinite(err_keep) and math.isfinite(err_swap) and abs(err_keep - err_swap) > _SDF_ORDER_TIE_TOL_M:
                    if err_swap < err_keep:
                        pt_a, pt_b = pt_b, pt_a
                    oriented = True
            except Exception:
                oriented = False
        if not oriented:
            if tb_t == _MJGEOM_PLANE:
                ref_dir = np.asarray(data.geom_xmat[g_b], dtype=np.float64).reshape(3, 3)[:, 2]
            elif ta_t == _MJGEOM_PLANE:
                ref_dir = -np.asarray(data.geom_xmat[g_a], dtype=np.float64).reshape(3, 3)[:, 2]
            else:
                ref_dir = np.asarray(data.geom_xpos[g_a] - data.geom_xpos[g_b], dtype=np.float64)
            if float(np.dot(pt_a - pt_b, ref_dir)) * dist < 0.0:
                pt_a, pt_b = pt_b, pt_a

    normal: np.ndarray | None = None
    if abs(dist) >= _GRAD_DIST_FLOOR_M:
        cand_n = (pt_a - pt_b) / dist
        if abs(math.hypot(float(cand_n[0]), float(cand_n[1]), float(cand_n[2])) - 1.0) <= _GRAD_UNIT_TOL:
            normal = cand_n
    elif eff_sdf is not None:
        # Exact surface contact (|dist| < 1e-8 m): recover analytical outward unit normal
        # pointing g_b -> g_a so d(dist)/d(p_a) = +normal stays exact instead of 0/0 NaN.
        # Prefer C1-smooth geometries (sphere/capsule/ellipsoid/plane) whose boundary normal
        # is unique everywhere over piecewise-planar edges/vertices (box/mesh/cylinder).
        a_smooth = ta_t in _SMOOTH_GEOM_TYPES
        b_smooth = tb_t in _SMOOTH_GEOM_TYPES
        probe_order = (
            ((g_a, pt_a, -1.0), (g_b, pt_b, 1.0))
            if (a_smooth and not b_smooth)
            else ((g_b, pt_b, 1.0), (g_a, pt_a, -1.0))
        )
        for g_src, pt_src, sign_n in probe_order:
            _sd, _center_w, n_sdf = eff_sdf(model, data, g_src, pt_src, cache)
            n_arr = np.asarray(n_sdf, dtype=np.float64).reshape(3)
            n_mag = math.hypot(float(n_arr[0]), float(n_arr[1]), float(n_arr[2]))
            if math.isfinite(n_mag) and n_mag > 1e-9:
                cand_n = sign_n * (n_arr / n_mag)
                if abs(math.hypot(float(cand_n[0]), float(cand_n[1]), float(cand_n[2])) - 1.0) <= _GRAD_UNIT_TOL:
                    normal = cand_n
                    break
    return dist, pt_a, pt_b, normal


def orient_geom_pair_distance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ga: int,
    gb: int,
    distmax: float,
    *,
    sdf_normal_fn: Callable[[mujoco.MjModel, mujoco.MjData, int, np.ndarray, dict[int, Any]], tuple[float, np.ndarray, np.ndarray]] | None = None,
    hull_cache: dict[int, Any] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None] | None:
    """SSOT oriented geom-pair signed distance returning ``(dist, pt_on_ga, pt_on_gb, unit_normal_gb_to_ga)``.

    Repairs degenerate MuJoCo 3.3.7 convex mesh witnesses and disambiguates MuJoCo 3.3.7's
    swapped ``fromto`` endpoints via canonical geom-type order + exact surface membership,
    guaranteeing ``pt_on_ga`` lies on ``ga``, ``pt_on_gb`` lies on ``gb``, and ``normal`` ALWAYS points
    in the direction increasing ``dist`` (``d(dist)/d(p_a) = +normal``) for both separated and penetrating pairs.
    """
    g_a, g_b = int(ga), int(gb)
    seg = np.zeros(6, dtype=np.float64)
    raw = _raw_geom_pair_distance(model, data, g_a, g_b, float(distmax), seg)
    if raw is None:
        return None
    dist, pt_a, pt_b, repaired_flag = raw
    return _orient_pair_witness(
        model,
        data,
        g_a,
        g_b,
        dist,
        pt_a,
        pt_b,
        repaired_flag,
        sdf_normal_fn=sdf_normal_fn,
        hull_cache=hull_cache,
    )


def prepare_obj_gap_geometry(
    model: mujoco.MjModel,
    root_body_id: int,
    obj_body_id: int,
    obj_geom_ids: Sequence[int],
    hand_geom_ids: np.ndarray,
    *,
    scratch: mujoco.MjData | None = None,
) -> dict[str, Any]:
    """Validate and precompute object gap invariants (free/articulated DoF, rbound matrix, local geom offsets)."""
    obj_b = int(obj_body_id)
    og = np.asarray(list(dict.fromkeys(int(g) for g in obj_geom_ids)), dtype=np.int64)
    if og.size == 0 or not (0 < obj_b < int(model.nbody)) or obj_b == int(root_body_id):
        raise ValueError('Need a distinct non-world object body with collision geometry')
    obj_jnt = int(model.body_jntadr[obj_b]) if int(model.body_jntnum[obj_b]) > 0 else -1
    has_free = obj_jnt >= 0 and int(model.jnt_type[obj_jnt]) == int(mujoco.mjtJoint.mjJNT_FREE)
    has_dynamic_dof = has_free
    if not has_dynamic_dof:
        cur_b = obj_b
        while cur_b > 0:
            if int(model.body_jntnum[cur_b]) > 0:
                has_dynamic_dof = True
                break
            cur_b = int(model.body_parentid[cur_b])
    if not has_dynamic_dof:
        raise ValueError(f'Object body {obj_b} is static (no free or articulated joint in its kinematic chain)')

    gs = np.asarray(hand_geom_ids, dtype=np.int64)
    allg = np.concatenate((gs, og))
    if bool(np.any(model.geom_rbound[allg] <= 0.0)):
        raise ValueError('Need bounded collision geometry (geom_rbound > 0)')

    obj_qadr = int(model.jnt_qposadr[obj_jnt]) if has_free else -1
    radii = model.geom_rbound[gs, None] + model.geom_rbound[og][None, :]
    og_local_pos: np.ndarray | None = None
    og_local_rot: np.ndarray | None = None
    if not has_free:
        d_init = mujoco.MjData(model) if scratch is None else scratch
        mujoco.mj_resetData(model, d_init)
        mujoco.mj_kinematics(model, d_init)
        b_pos0 = np.asarray(d_init.xpos[obj_b], dtype=np.float64).copy()
        b_rot0 = np.asarray(d_init.xmat[obj_b], dtype=np.float64).reshape(3, 3).copy()
        og_local_pos = np.einsum('ji,gj->gi', b_rot0, np.asarray(d_init.geom_xpos[og], dtype=np.float64) - b_pos0[None, :])
        og_local_rot = np.einsum('ji,gjk->gik', b_rot0, np.asarray(d_init.geom_xmat[og], dtype=np.float64).reshape(-1, 3, 3))
    return {
        'obj_b': obj_b,
        'og': og,
        'has_free': has_free,
        'obj_qadr': obj_qadr,
        'radii': radii,
        'og_local_pos': og_local_pos,
        'og_local_rot': og_local_rot,
    }


def pose_hand_and_obj_scratch(
    model: mujoco.MjModel,
    scratch: mujoco.MjData,
    root_qadr: int,
    j_qadr: np.ndarray,
    aids: np.ndarray,
    dq_du: np.ndarray,
    q_off: np.ndarray,
    pos3: np.ndarray,
    quat4: np.ndarray,
    ctrl: np.ndarray,
    *,
    obj_precomp: Mapping[str, Any] | None = None,
    obj_pose7: np.ndarray | None = None,
) -> None:
    """Write a single hand (+ optional object) pose to private ``scratch`` and run ``mj_kinematics`` + ``mj_comPos``."""
    scratch.qpos[root_qadr : root_qadr + 3] = pos3
    scratch.qpos[root_qadr + 3 : root_qadr + 7] = quat4
    scratch.qpos[j_qadr] = ctrl[aids] * dq_du + q_off
    if obj_precomp is not None and obj_pose7 is not None and bool(obj_precomp['has_free']):
        oq = int(obj_precomp['obj_qadr'])
        scratch.qpos[oq : oq + 7] = obj_pose7
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    if (
        obj_precomp is not None
        and obj_pose7 is not None
        and not bool(obj_precomp['has_free'])
        and obj_precomp['og_local_pos'] is not None
        and obj_precomp['og_local_rot'] is not None
    ):
        obj_b = int(obj_precomp['obj_b'])
        og = obj_precomp['og']
        o_pos_w = obj_pose7[:3]
        o_rot_w = quat_wxyz_to_mat3(obj_pose7[3:7])
        scratch.xpos[obj_b] = o_pos_w
        scratch.xmat[obj_b] = o_rot_w.reshape(9)
        g_pos_w = o_pos_w[None, :] + np.einsum('ij,gj->gi', o_rot_w, obj_precomp['og_local_pos'])
        g_rot_w = np.einsum('ij,gjk->gik', o_rot_w, obj_precomp['og_local_rot'])
        scratch.geom_xpos[og] = g_pos_w
        scratch.geom_xmat[og] = g_rot_w.reshape(-1, 9)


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
    scratch: mujoco.MjData | None = None,
    precomputed_pose: bool = False,
    resolved_hand: tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    servo_map: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Batch command-pose FK of hand collision geom centers and frames on private ``MjData``."""
    if resolved_hand is None:
        _, root_jnt, gs, aids, joints = _resolve_hand_kinematics(model, chains, side, geom_ids)
    else:
        _, root_jnt, gs, aids, joints = resolved_hand
    p, q, u = _validate_hand_batch(model, pos, quat, ctrl)
    servo = resolve_affine_position_servo_map(model, aids, joints, side) if servo_map is None else servo_map
    dq_du = servo['dq_du']
    q_off = servo['q_offset']

    n = int(p.shape[0])
    if precomputed_pose and (scratch is None or n != 1):
        raise ValueError('precomputed_pose=True requires a posed scratch MjData and single-pose batch (N=1)')
    ng = int(gs.shape[0])
    k = int(model.jnt_qposadr[root_jnt])
    addr = np.asarray(model.jnt_qposadr[joints], dtype=np.int64)
    bodies = np.asarray(model.geom_bodyid[gs], dtype=np.int64)

    data = mujoco.MjData(model) if scratch is None else scratch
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
        if not precomputed_pose:
            data.qpos[k : k + 3] = p[i]
            data.qpos[k + 3 : k + 7] = q[i]
            data.qpos[addr] = u[i, aids] * dq_du + q_off
            mujoco.mj_kinematics(model, data)
        xyz[i] = data.geom_xpos[gs]
        rot[i] = data.geom_xmat[gs].reshape(ng, 3, 3)
        if jac:
            if not precomputed_pose:
                mujoco.mj_comPos(model, data)
            d_mat[i, :, :, 3:6] = np.cross(axes, (xyz[i] - p[i])[:, None, :]).swapaxes(1, 2)
            for h in range(ng):
                mujoco.mj_jac(model, data, j_buf, None, xyz[i, h], int(bodies[h]))
                d_mat[i, h, :, 6:] = j_buf[:, dof] * dq_du[None, :]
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
    scratch: mujoco.MjData | None = None,
    precomputed_pose: bool = False,
    resolved_hand: tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    servo_map: Mapping[str, np.ndarray] | None = None,
    obj_precomp: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Batch signed geom-to-object gaps (m), surface witnesses, and local analytic gradients."""
    if resolved_hand is None:
        root, root_jnt, gs, aids, joints = _resolve_hand_kinematics(model, chains, side, geom_ids)
    else:
        root, root_jnt, gs, aids, joints = resolved_hand
    p, q, u = _validate_hand_batch(model, pos, quat, ctrl)
    servo = resolve_affine_position_servo_map(model, aids, joints, side) if servo_map is None else servo_map
    dq_du = servo['dq_du']
    q_off = servo['q_offset']

    n = int(p.shape[0])
    if precomputed_pose and (scratch is None or n != 1):
        raise ValueError('precomputed_pose=True requires a posed scratch MjData and single-pose batch (N=1)')
    ng = int(gs.shape[0])
    obj = _validate_obj_pose_batch(obj_pose, n)

    data = mujoco.MjData(model) if scratch is None else scratch
    if obj_precomp is None:
        obj_info = prepare_obj_gap_geometry(
            model,
            root,
            obj_body_id,
            obj_geom_ids,
            gs,
            scratch=None if precomputed_pose else data,
        )
    else:
        obj_info = obj_precomp
    obj_b = int(obj_info['obj_b'])
    og = obj_info['og']
    has_free = bool(obj_info['has_free'])
    obj_qadr = int(obj_info['obj_qadr'])
    radii = obj_info['radii']
    og_local_pos = obj_info['og_local_pos']
    og_local_rot = obj_info['og_local_rot']

    k = int(model.jnt_qposadr[root_jnt])
    addr = np.asarray(model.jnt_qposadr[joints], dtype=np.int64)
    dof = np.asarray(model.jnt_dofadr[joints], dtype=np.int64)
    hand_bodies = np.asarray(model.geom_bodyid[gs], dtype=np.int64)
    geom_types = model.geom_type

    j_buf = np.empty((3, int(model.nv)), dtype=np.float64)
    seg = np.zeros(6, dtype=np.float64)
    cache = hull_cache if hull_cache is not None else {}

    gap = np.full((n, ng), np.nan, dtype=np.float64)
    hit = np.full((n, ng), -1, dtype=np.int64)
    point = np.full((n, ng, 3), np.nan, dtype=np.float64)
    other = np.full((n, ng, 3), np.nan, dtype=np.float64)
    grad = np.full((n, ng, 6 + int(aids.size)), np.nan, dtype=np.float64)

    for i in range(n):
        if not precomputed_pose:
            data.qpos[k : k + 3] = p[i]
            data.qpos[k + 3 : k + 7] = q[i]
            data.qpos[addr] = u[i, aids] * dq_du + q_off
            if has_free:
                data.qpos[obj_qadr : obj_qadr + 7] = obj[i]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            if not has_free and og_local_pos is not None and og_local_rot is not None:
                o_pos_w = obj[i, :3]
                o_rot_w = quat_wxyz_to_mat3(obj[i, 3:7])
                data.xpos[obj_b] = o_pos_w
                data.xmat[obj_b] = o_rot_w.reshape(9)
                g_pos_w = o_pos_w[None, :] + np.einsum('ij,gj->gi', o_rot_w, og_local_pos)
                g_rot_w = np.einsum('ij,gjk->gik', o_rot_w, og_local_rot)
                data.geom_xpos[og] = g_pos_w
                data.geom_xmat[og] = g_rot_w.reshape(-1, 9)

        delta = data.geom_xpos[gs, None] - data.geom_xpos[og][None, :]
        lower = np.sqrt(np.einsum('ijk,ijk->ij', delta, delta)) - radii
        orders = np.argsort(lower, axis=1)

        for h in range(ng):
            g = int(gs[h])
            best = math.inf
            best_o = -1
            best_raw_a: np.ndarray | None = None
            best_raw_b: np.ndarray | None = None
            best_repaired = False
            lower_h = lower[h]

            for r_idx in orders[h]:
                r = int(r_idx)
                if float(lower_h[r]) > best + 1e-7:
                    break
                o = int(og[r])
                raw_pair = _raw_geom_pair_distance(
                    model,
                    data,
                    g,
                    o,
                    _GAP_DISTMAX_M,
                    seg,
                    geom_types=geom_types,
                    cutoff=best,
                )
                if raw_pair is None:
                    continue
                dist, raw_a, raw_b, repaired_flag = raw_pair
                best = dist
                best_o = o
                best_raw_a = raw_a
                best_raw_b = raw_b
                best_repaired = repaired_flag

            if best_raw_a is None or best_raw_b is None or best_o < 0 or not math.isfinite(best):
                continue

            best, best_x, best_y, best_nrm = _orient_pair_witness(
                model,
                data,
                g,
                best_o,
                best,
                best_raw_a,
                best_raw_b,
                best_repaired,
                sdf_normal_fn=sdf_normal_fn,
                hull_cache=cache,
            )

            hit[i, h] = best_o
            gap[i, h] = best
            point[i, h] = best_x
            other[i, h] = best_y

            if best_nrm is None:
                continue
            mujoco.mj_jac(model, data, j_buf, None, best_x, int(hand_bodies[h]))
            grad[i, h, :3] = best_nrm
            grad[i, h, 3:6] = np.cross(best_x - p[i], best_nrm)
            grad[i, h, 6:] = (best_nrm @ j_buf[:, dof]) * dq_du

    return dict(
        geom_ids=gs.copy(),
        actuator_ids=aids.copy(),
        gap=gap,
        gradient=grad,
        point=point,
        other=other,
        obj_geom=hit,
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
    per_contact_torque_norm_nm = np.empty((n, nk), dtype=np.float64)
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
            tau_h = j_buf[:, dof].T @ fcs[i, h]
            per_contact_torque_norm_nm[i, h] = float(np.linalg.norm(tau_h))
            tau_i += tau_h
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
        per_contact_torque_norm_nm=per_contact_torque_norm_nm,
        force_saturated=force_saturated,
        ctrl_saturated=ctrl_saturated,
    )


def resolve_wrist_site_actuators(
    model: mujoco.MjModel,
    body_id: int,
    hand_meta: Mapping[str, Any] | None = None,
) -> list[int]:
    """Return the 6 site+refsite wrist compliance actuator IDs for ``body_id`` if present, else ``[]``."""
    body = int(body_id)
    raw_ids = (hand_meta or {}).get('wrist_actuator_ids') if isinstance(hand_meta, Mapping) else None
    if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes)) and len(raw_ids) == 6:
        cand_ids = [int(a) for a in raw_ids]
    else:
        cand_ids = []
        trn_site = int(mujoco.mjtTrn.mjTRN_SITE)
        for aid in range(int(model.nu)):
            if int(model.actuator_trntype[aid]) != trn_site:
                continue
            sid = int(model.actuator_trnid[aid, 0])
            rid = int(model.actuator_trnid[aid, 1]) if model.actuator_trnid.shape[1] > 1 else -1
            if sid < 0 or rid < 0:
                continue
            if int(model.site_bodyid[sid]) != body:
                continue
            ref_body = int(model.site_bodyid[rid])
            if int(model.body_mocapid[ref_body]) < 0:
                continue
            cand_ids.append(int(aid))

    if len(cand_ids) != 6 or len(set(cand_ids)) != 6:
        return []

    trn_site = int(mujoco.mjtTrn.mjTRN_SITE)
    dyn_none = int(mujoco.mjtDyn.mjDYN_NONE)
    bias_aff = int(mujoco.mjtBias.mjBIAS_AFFINE)
    for aid in cand_ids:
        if not (0 <= aid < int(model.nu)):
            return []
        if int(model.actuator_trntype[aid]) != trn_site:
            return []
        if int(model.actuator_dyntype[aid]) != dyn_none:
            return []
        if int(model.actuator_biastype[aid]) != bias_aff:
            return []
        if float(model.actuator_biasprm[aid, 1]) >= 0.0 or not math.isfinite(float(model.actuator_biasprm[aid, 1])):
            return []
        sid = int(model.actuator_trnid[aid, 0])
        rid = int(model.actuator_trnid[aid, 1]) if model.actuator_trnid.shape[1] > 1 else -1
        if sid < 0 or rid < 0:
            return []
        if int(model.site_bodyid[sid]) != body:
            return []
        ref_body = int(model.site_bodyid[rid])
        if int(model.body_mocapid[ref_body]) < 0:
            return []
    return cand_ids


def compute_wrist_compliance_feedforward(
    model: mujoco.MjModel,
    root_body_id: int,
    root_jnt_id: int,
    p_hand: np.ndarray,
    q_hand: np.ndarray,
    wrench_world_6: np.ndarray,
    *,
    hand_meta: Mapping[str, Any] | None = None,
    max_pos_m: float = 0.03,
    max_rot_rad: float = 0.25,
) -> dict[str, Any]:
    """Compute exact 6-DoF ``mjTRN_SITE`` wrist compliance feedforward and hardware-clamped achieved wrench."""
    zero3 = np.zeros((3,), dtype=np.float64)
    zero6 = np.zeros((6,), dtype=np.float64)
    w_req = np.asarray(wrench_world_6, dtype=np.float64).reshape(6)
    wrist_aids = resolve_wrist_site_actuators(model, int(root_body_id), hand_meta)
    if len(wrist_aids) != 6:
        return {
            'applied': False,
            'wrist_aids': [],
            'dp_m': zero3,
            'dr_rad': zero3,
            'achieved_wrench_world': zero6,
            'realization_ratio': 0.0,
            'force_saturated': False,
            'stroke_clamped': False,
        }

    d = mujoco.MjData(model)
    qadr = int(model.jnt_qposadr[int(root_jnt_id)])
    d.qpos[qadr : qadr + 3] = p_hand
    d.qpos[qadr + 3 : qadr + 7] = q_hand
    for aid in wrist_aids:
        rid = int(model.actuator_trnid[int(aid), 1])
        ref_body = int(model.site_bodyid[rid])
        mid = int(model.body_mocapid[ref_body])
        d.mocap_pos[mid] = p_hand
        d.mocap_quat[mid] = q_hand
    mujoco.mj_kinematics(model, d)

    h_mat = np.zeros((6, 6), dtype=np.float64)
    k_vec = np.zeros((6,), dtype=np.float64)
    for col, aid in enumerate(wrist_aids):
        a = int(aid)
        sid = int(model.actuator_trnid[a, 0])
        rid = int(model.actuator_trnid[a, 1])
        rot_ref = np.asarray(d.site_xmat[rid], dtype=np.float64).reshape(3, 3)
        r_site = np.asarray(d.site_xpos[sid], dtype=np.float64) - p_hand
        gear = np.asarray(model.actuator_gear[a], dtype=np.float64)
        g_f = rot_ref @ gear[:3]
        g_t = rot_ref @ gear[3:] + np.cross(r_site, g_f)
        h_mat[:3, col] = g_f
        h_mat[3:, col] = g_t
        k_vec[col] = -float(model.actuator_biasprm[a, 1])
    k_world = (h_mat * k_vec[None, :]) @ h_mat.T
    if not bool(np.isfinite(k_world).all()):
        return {
            'applied': False,
            'wrist_aids': wrist_aids,
            'dp_m': zero3,
            'dr_rad': zero3,
            'achieved_wrench_world': zero6,
            'realization_ratio': 0.0,
            'force_saturated': False,
            'stroke_clamped': False,
        }

    try:
        cond = float(np.linalg.cond(k_world))
        delta_6 = np.linalg.solve(k_world, w_req) if (math.isfinite(cond) and cond < 1e10) else (np.linalg.pinv(k_world) @ w_req)
    except np.linalg.LinAlgError:
        delta_6 = np.linalg.pinv(k_world) @ w_req
    if not bool(np.isfinite(delta_6).all()):
        return {
            'applied': False,
            'wrist_aids': wrist_aids,
            'dp_m': zero3,
            'dr_rad': zero3,
            'achieved_wrench_world': zero6,
            'realization_ratio': 0.0,
            'force_saturated': False,
            'stroke_clamped': False,
        }

    f_req_unclamped = k_vec * (h_mat.T @ delta_6)
    dp = delta_6[:3].copy()
    dr = delta_6[3:].copy()
    stroke_clamped = False
    dp_n = float(np.linalg.norm(dp))
    if dp_n > float(max_pos_m) and dp_n > 1e-12:
        dp *= float(max_pos_m) / dp_n
        stroke_clamped = True
    dr_n = float(np.linalg.norm(dr))
    if dr_n > float(max_rot_rad) and dr_n > 1e-12:
        dr *= float(max_rot_rad) / dr_n
        stroke_clamped = True

    delta_clamped = np.concatenate([dp, dr])
    f_after_stroke = k_vec * (h_mat.T @ delta_clamped)
    f_ach = f_after_stroke.copy()
    w_sat = False
    for col, aid in enumerate(wrist_aids):
        a = int(aid)
        if bool(model.actuator_forcelimited[a]):
            lo_f = float(model.actuator_forcerange[a, 0])
            hi_f = float(model.actuator_forcerange[a, 1])
            if f_req_unclamped[col] < lo_f - 1e-9 or f_req_unclamped[col] > hi_f + 1e-9:
                w_sat = True
            f_ach[col] = float(np.clip(f_after_stroke[col], lo_f, hi_f))

    w_ach = h_mat @ f_ach
    ratios: list[float] = []
    for col in range(6):
        if abs(float(f_req_unclamped[col])) > 1e-9:
            ratios.append(max(0.0, min(1.0, float(f_ach[col]) / float(f_req_unclamped[col]))))
    realization_ratio = min(ratios) if ratios else 1.0
    return {
        'applied': True,
        'wrist_aids': wrist_aids,
        'dp_m': dp,
        'dr_rad': dr,
        'achieved_wrench_world': w_ach,
        'realization_ratio': float(realization_ratio),
        'force_saturated': bool(w_sat),
        'stroke_clamped': bool(stroke_clamped),
    }


__all__ = [
    'compute_force_to_ctrl_delta',
    'compute_hand_fk',
    'compute_hand_gaps',
    'compute_wrist_compliance_feedforward',
    'get_chains_fast',
    'get_static_meta_fast',
    'orient_geom_pair_distance',
    'pose_hand_and_obj_scratch',
    'prepare_obj_gap_geometry',
    'resolve_affine_position_servo_map',
    'resolve_wrist_site_actuators',
]
