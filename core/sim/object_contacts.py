"""Label-free object-object reference contact discovery and batched Torch search cost.

Discovers active free-free and free-static object contact pairs purely from frozen
reference kinematics, MuJoCo collision geometry, and coupling/phase contracts.
Zero task-specific labels, entity names, hand names, or hardcoded timestamps.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
import math
import threading
import weakref

import numpy as np


# Label-free reference contact discovery constants (meters / frame counts).
FREE_DIRECT_CONTACT_M = 0.006
FREE_NEAR_FIELD_M = 0.015
FREE_INTERVAL_MIN_REACH_M = 0.008
STATIC_SURFACE_CONTACT_M = 0.004
MIN_CONTACT_INTERVAL_SAMPLES = 4
MIN_WORKING_STROKE_M = 0.025
MIN_WORKING_SPAN_M = 0.010
STATIC_MIN_TANGENTIAL_SPAN_M = 0.025
MAX_WITNESSES_PER_PAIR = 6
MAX_REF_TRAJECTORY_SAMPLES = 64
MIN_WINDOW_REF_STROKE_M = 0.005
WORKING_GEOM_TOL_M = 0.002

# Default cost term weights (kept below grasp-retention loss ~2-4+ so grasp safety dominates
# while clearly separating true loaded motion < static press < near hover/wrong-end < far hover).
DEFAULT_CONTACT_WEIGHT = 0.85
DEFAULT_MOTION_WEIGHT = 0.85
DEFAULT_GAP_SCALE_M = 0.010
WRONG_END_GAP_ALLOWANCE_M = 0.010

_DISCOVERY_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_WEAK_DISCOVERY_CACHE: "weakref.WeakKeyDictionary[object, dict]" = weakref.WeakKeyDictionary()
_INFLIGHT_LOCKS: "dict[tuple, list]" = {}
_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 64
_THREAD_LOCAL = threading.local()


def _local_mjdata(model):
    """Return a thread-local MuJoCo MjData bound to `model` without per-call allocation."""
    import mujoco

    cache = getattr(_THREAD_LOCAL, 'mjdata_by_id', None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.mjdata_by_id = cache
    key = id(model)
    entry = cache.get(key)
    if entry is not None:
        m_ref, data = entry
        if m_ref() is model:
            return data
    data = mujoco.MjData(model)
    try:
        m_ref = weakref.ref(model)
    except TypeError:
        return data
    if len(cache) > 16:
        cache.clear()
    cache[key] = (m_ref, data)
    return data


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _scene_cache_key(scene):
    """Derive a collision-safe immutable cache key surviving `_clone_isolated_scene`."""
    ident = getattr(scene, 'identity', None)
    if not (isinstance(ident, str) and ident):
        return None
    binding = getattr(scene, 'b', None)
    model = getattr(scene, 'm', None)
    model_hash = getattr(binding, 'model_hash', None) if binding is not None else None
    contract = getattr(scene, 'coupling_contract', None)
    clip_sha = (
        contract.get('clip', {}).get('sha256')
        if isinstance(contract, dict) and isinstance(contract.get('clip'), dict)
        else None
    )
    sup_sig = (
        tuple(sorted(int(g) for g in getattr(binding, 'support_geoms', ())))
        if binding is not None
        else ()
    )
    if _is_hex64(ident) and _is_hex64(model_hash) and _is_hex64(clip_sha):
        return ('sha256_scene', ident, model_hash, clip_sha, sup_sig)

    h = hashlib.blake2b(digest_size=16)
    h.update(ident.encode('utf-8'))
    if model is not None and hasattr(model, 'nbody') and hasattr(model, 'ngeom') and hasattr(model, 'njnt'):
        h.update(f'|m:{int(model.nbody)},{int(model.ngeom)},{int(model.njnt)}'.encode('ascii'))
        for attr in ('geom_type', 'geom_bodyid', 'geom_pos', 'geom_size', 'geom_contype', 'geom_conaffinity'):
            val = getattr(model, attr, None)
            if val is not None:
                h.update(np.ascontiguousarray(val).tobytes())
    reset = getattr(scene, 'reset', None)
    if reset is not None:
        h.update(b'|r:')
        h.update(np.ascontiguousarray(reset, dtype=np.float64).tobytes())
    arrays = getattr(scene, 'coupling_arrays', None)
    if isinstance(arrays, dict):
        for k in ('reference_time_s', 'reference_body_pose', 'pair_force', 'near_surface_weight'):
            if k in arrays and arrays[k] is not None:
                arr = np.ascontiguousarray(arrays[k])
                h.update(f'|a:{k}:{arr.shape}:{arr.dtype.str}:'.encode('ascii'))
                h.update(arr.tobytes())
    if isinstance(contract, dict):
        for k in ('capture_entities', 'entities', 'phase_interaction_contract', 'policy'):
            if k in contract:
                h.update(f'|c:{k}:'.encode('ascii'))
                h.update(json.dumps(contract[k], sort_keys=True, default=str).encode('utf-8'))
    obs_sig = tuple(
        (o.get('id'), o.get('body_id'), o.get('free_id'))
        for o in getattr(scene, 'observed_entities', ())
        if isinstance(o, dict)
    )
    obj_sig = tuple(
        (o.get('id'), o.get('body_id'), o.get('free_id'))
        for o in getattr(binding, 'objects', ())
        if isinstance(o, dict)
    ) if binding is not None else ()
    h.update(f'|o:{obs_sig}|b:{obj_sig}|s:{sup_sig}'.encode('utf-8'))
    return ('content_scene', ident, h.hexdigest())


def _scene_cache(scene):
    key = _scene_cache_key(scene)
    with _CACHE_LOCK:
        if key is not None:
            cache = _DISCOVERY_CACHE.get(key)
            if cache is None:
                cache = {}
                _DISCOVERY_CACHE[key] = cache
                while len(_DISCOVERY_CACHE) > _MAX_CACHE_ENTRIES:
                    _DISCOVERY_CACHE.popitem(last=False)
            else:
                _DISCOVERY_CACHE.move_to_end(key)
            return cache
        try:
            cache = _WEAK_DISCOVERY_CACHE.get(scene)
            if cache is None:
                cache = {}
                _WEAK_DISCOVERY_CACHE[scene] = cache
            return cache
        except TypeError:
            return {}


def _get_or_compute_cached(scene, slot, compute_fn):
    """Per-key single-flight cache lookup preventing concurrent thundering herd."""
    key = _scene_cache_key(scene)
    with _CACHE_LOCK:
        if key is not None:
            cache = _DISCOVERY_CACHE.get(key)
            if cache is not None:
                _DISCOVERY_CACHE.move_to_end(key)
                if slot in cache:
                    return cache[slot]
            flight_key = ('k', key, slot)
        else:
            try:
                cache = _WEAK_DISCOVERY_CACHE.get(scene)
            except TypeError:
                cache = None
            if cache is not None and slot in cache:
                return cache[slot]
            flight_key = ('obj', id(scene), slot)
        entry = _INFLIGHT_LOCKS.get(flight_key)
        if entry is None:
            entry = [threading.Lock(), 0]
            _INFLIGHT_LOCKS[flight_key] = entry
        entry[1] += 1
        flight_lock = entry[0]

    try:
        with flight_lock:
            with _CACHE_LOCK:
                if key is not None:
                    cache = _DISCOVERY_CACHE.get(key)
                    if cache is not None and slot in cache:
                        _DISCOVERY_CACHE.move_to_end(key)
                        return cache[slot]
                else:
                    try:
                        cache = _WEAK_DISCOVERY_CACHE.get(scene)
                    except TypeError:
                        cache = None
                    if cache is not None and slot in cache:
                        return cache[slot]
            value = compute_fn()
            with _CACHE_LOCK:
                if key is not None:
                    cache = _DISCOVERY_CACHE.get(key)
                    if cache is None:
                        cache = {}
                        _DISCOVERY_CACHE[key] = cache
                        while len(_DISCOVERY_CACHE) > _MAX_CACHE_ENTRIES:
                            _DISCOVERY_CACHE.popitem(last=False)
                    else:
                        _DISCOVERY_CACHE.move_to_end(key)
                    cache[slot] = value
                else:
                    try:
                        cache = _WEAK_DISCOVERY_CACHE.get(scene)
                        if cache is None:
                            cache = {}
                            _WEAK_DISCOVERY_CACHE[scene] = cache
                        cache[slot] = value
                    except TypeError:
                        pass
            return value
    finally:
        with _CACHE_LOCK:
            entry[1] -= 1
            if entry[1] <= 0 and _INFLIGHT_LOCKS.get(flight_key) is entry:
                del _INFLIGHT_LOCKS[flight_key]


def _quat_wxyz_to_mat(quat_wxyz):
    """Convert `[qw, qx, qy, qz]` quaternion to a `(3, 3)` rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _pose7_to_rt(pose7):
    """Convert `[x, y, z, qw, qx, qy, qz]` pose to `(R [3, 3], t [3])`."""
    t = np.asarray(pose7[:3], dtype=np.float64)
    return _quat_wxyz_to_mat(pose7[3:7]), t


def _point_to_triangles_min_dist(point, tri_a, tri_b, tri_c):
    """Exact minimum Euclidean distance from 3D `point` to a batch of triangles `(A, B, C)`."""
    ab = tri_b - tri_a
    ac = tri_c - tri_a
    ap = point[None, :] - tri_a
    d1 = np.einsum('ij,ij->i', ab, ap)
    d2 = np.einsum('ij,ij->i', ac, ap)

    bp = point[None, :] - tri_b
    d3 = np.einsum('ij,ij->i', ab, bp)
    d4 = np.einsum('ij,ij->i', ac, bp)

    cp = point[None, :] - tri_c
    d5 = np.einsum('ij,ij->i', ab, cp)
    d6 = np.einsum('ij,ij->i', ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom_face = va + vb + vc
    safe_face = np.where(np.abs(denom_face) > 1e-18, denom_face, 1.0)
    v_f = vb / safe_face
    w_f = vc / safe_face
    closest = tri_a + ab * v_f[:, None] + ac * w_f[:, None]

    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom_bc = (d4 - d3) + (d5 - d6)
    safe_bc = np.where(denom_bc > 1e-18, denom_bc, 1.0)
    w_bc = np.where(denom_bc > 1e-18, (d4 - d3) / safe_bc, 0.0)
    closest = np.where(m_bc[:, None], tri_b + (tri_c - tri_b) * w_bc[:, None], closest)

    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom_ac = d2 - d6
    safe_ac = np.where(denom_ac > 1e-18, denom_ac, 1.0)
    w_ac = np.where(denom_ac > 1e-18, d2 / safe_ac, 0.0)
    closest = np.where(m_ac[:, None], tri_a + ac * w_ac[:, None], closest)

    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom_ab = d1 - d3
    safe_ab = np.where(denom_ab > 1e-18, denom_ab, 1.0)
    v_ab = np.where(denom_ab > 1e-18, d1 / safe_ab, 0.0)
    closest = np.where(m_ab[:, None], tri_a + ab * v_ab[:, None], closest)

    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(m_c[:, None], tri_c, closest)

    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(m_b[:, None], tri_b, closest)

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(m_a[:, None], tri_a, closest)

    diff = closest - point[None, :]
    return float(np.sqrt(max(0.0, float(np.min(np.einsum('ij,ij->i', diff, diff))))))


def _geom_witness_min_distance_m(model, data, working_body_id, gid, witnesses_arr, *, tol_m=WORKING_GEOM_TOL_M):
    """Min Euclidean distance (m) from body-local `witnesses_arr` to collision geom `gid`."""
    import mujoco

    if int(model.geom_bodyid[gid]) == int(working_body_id):
        p_gb = np.asarray(model.geom_pos[gid], dtype=np.float64)
        R_gb = _quat_wxyz_to_mat(model.geom_quat[gid])
    else:
        if data is None:
            data = _local_mjdata(model)
            mujoco.mj_resetData(model, data)
            mujoco.mj_kinematics(model, data)
        R_body = np.asarray(data.xmat[int(working_body_id)], dtype=np.float64).reshape(3, 3)
        p_body = np.asarray(data.xpos[int(working_body_id)], dtype=np.float64)
        R_gb = R_body.T @ np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        p_gb = R_body.T @ (np.asarray(data.geom_xpos[gid], dtype=np.float64) - p_body)

    # Transform witnesses into geom `gid`'s local frame (orthogonal isometry preserves exact Euclidean distance).
    q = (witnesses_arr - p_gb[None, :]) @ R_gb
    gtype = int(model.geom_type[gid])
    kinds = mujoco.mjtGeom

    if gtype == int(kinds.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid >= 0 and int(model.mesh_vertnum[mid]) > 0:
            v_adr = int(model.mesh_vertadr[mid])
            v_num = int(model.mesh_vertnum[mid])
            verts = np.asarray(model.mesh_vert[v_adr:v_adr + v_num], dtype=np.float64)
            # Fast vertex distance check first.
            d_best = math.inf
            for pt in q:
                diff = verts - pt[None, :]
                d_v = float(np.sqrt(max(0.0, float(np.min(np.einsum('ij,ij->i', diff, diff))))))
                if d_v < d_best:
                    d_best = d_v
            if d_best <= tol_m:
                return d_best
            f_num = int(model.mesh_facenum[mid]) if hasattr(model, 'mesh_facenum') else 0
            if f_num > 0:
                f_adr = int(model.mesh_faceadr[mid])
                faces = np.asarray(model.mesh_face[f_adr:f_adr + f_num], dtype=np.int64)
                tri_a = verts[faces[:, 0]]
                tri_b = verts[faces[:, 1]]
                tri_c = verts[faces[:, 2]]
                for pt in q:
                    d_t = _point_to_triangles_min_dist(pt, tri_a, tri_b, tri_c)
                    if d_t < d_best:
                        d_best = d_t
            return d_best

    size = np.asarray(model.geom_size[gid], dtype=np.float64)
    if gtype == int(kinds.mjGEOM_BOX):
        d = np.linalg.norm(np.maximum(0.0, np.abs(q) - size[None, :]), axis=-1)
        return float(np.min(d))
    if gtype == int(kinds.mjGEOM_SPHERE):
        d = np.maximum(0.0, np.linalg.norm(q, axis=-1) - float(size[0]))
        return float(np.min(d))
    if gtype == int(kinds.mjGEOM_CAPSULE):
        r = float(size[0])
        half_len = float(size[1])
        delta = q.copy()
        delta[:, 2] -= np.clip(q[:, 2], -half_len, half_len)
        d = np.maximum(0.0, np.linalg.norm(delta, axis=-1) - r)
        return float(np.min(d))
    if gtype == int(kinds.mjGEOM_CYLINDER):
        r = float(size[0])
        half_len = float(size[1])
        radial = np.maximum(0.0, np.hypot(q[:, 0], q[:, 1]) - r)
        axial = np.maximum(0.0, np.abs(q[:, 2]) - half_len)
        return float(np.min(np.hypot(radial, axial)))
    if gtype == int(kinds.mjGEOM_ELLIPSOID):
        safe_s = np.maximum(size, 1e-12)
        k0 = np.linalg.norm(q / safe_s[None, :], axis=-1)
        k1 = np.linalg.norm(q / (safe_s * safe_s)[None, :], axis=-1)
        d = np.where(k0 <= 1.0, 0.0, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12))
        return float(np.min(d))
    if gtype == int(kinds.mjGEOM_PLANE):
        return float(np.min(np.abs(q[:, 2])))

    rbound = max(0.0, float(model.geom_rbound[gid])) if hasattr(model, 'geom_rbound') else 0.0
    return float(np.min(np.maximum(0.0, np.linalg.norm(q, axis=-1) - rbound)))


def infer_working_geom_ids(
    model,
    working_body_id,
    working_all_geom_ids,
    witnesses_local,
    *,
    data=None,
    tol_m=WORKING_GEOM_TOL_M,
):
    """Select sorted collision geom IDs on `working_entity` touching/containing `witnesses_local`.

    Label-free geometric isolation: selects all collision geoms whose minimum Euclidean
    distance to `witnesses_local` in `working_entity`'s body frame is `<= tol_m` (default 2 mm).
    If none satisfy `<= tol_m`, selects all geoms within `min_dist + tol_m`.
    """
    all_gids = sorted({int(g) for g in (working_all_geom_ids or ())})
    if not all_gids:
        return []
    if len(all_gids) == 1:
        return list(all_gids)
    w_arr = np.asarray(witnesses_local, dtype=np.float64)
    if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] != 3:
        return list(all_gids)
    w_arr = w_arr[np.isfinite(w_arr).all(axis=1)]
    if len(w_arr) == 0:
        return list(all_gids)

    tol = max(0.0, float(tol_m))
    dists = {}
    for gid in all_gids:
        dists[gid] = _geom_witness_min_distance_m(
            model, data, int(working_body_id), gid, w_arr, tol_m=tol
        )
    selected = [gid for gid in all_gids if dists[gid] <= tol + 1e-12]
    if not selected:
        finite_dists = [d for d in dists.values() if math.isfinite(d)]
        if not finite_dists:
            return list(all_gids)
        min_d = min(finite_dists)
        selected = [gid for gid in all_gids if dists[gid] <= min_d + tol + 1e-12]
    return sorted(selected)


def witness_bbox_local_m(witnesses_local):
    """Return `dict(min=[x,y,z], max=[x,y,z])` bounding box of `witnesses_local`."""
    arr = np.asarray(witnesses_local, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != 3:
        return dict(min=[0.0, 0.0, 0.0], max=[0.0, 0.0, 0.0])
    arr = arr[np.isfinite(arr).all(axis=1)]
    if len(arr) == 0:
        return dict(min=[0.0, 0.0, 0.0], max=[0.0, 0.0, 0.0])
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    return dict(
        min=[float(lo[0]), float(lo[1]), float(lo[2])],
        max=[float(hi[0]), float(hi[1]), float(hi[2])],
    )


def _explicit_pair_geoms(model):
    pair_g1 = getattr(model, 'pair_geom1', ())
    pair_g2 = getattr(model, 'pair_geom2', ())
    return {int(g) for pair in zip(pair_g1, pair_g2) for g in pair}


def _entity_collision_geoms(model, body_ids, *, explicit_geoms=None):
    bodies = {int(b) for b in body_ids}
    explicit = _explicit_pair_geoms(model) if explicit_geoms is None else explicit_geoms
    geoms = [
        gid for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) in bodies
        and (int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0 or gid in explicit)
    ]
    if not geoms:
        geoms = [gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in bodies]
    return geoms


def _slot_collision_geoms(model, geom_entity, slot, *, explicit_geoms=None):
    explicit = _explicit_pair_geoms(model) if explicit_geoms is None else explicit_geoms
    geoms = [
        gid for gid in range(min(model.ngeom, len(geom_entity)))
        if int(geom_entity[gid]) == int(slot)
        and (int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0 or gid in explicit)
    ]
    if not geoms:
        geoms = [
            gid for gid in range(min(model.ngeom, len(geom_entity)))
            if int(geom_entity[gid]) == int(slot)
        ]
    return geoms


def _pair_min_distance(model, data, geoms_a, geoms_b, *, cutoff=0.05):
    """Order-preserving geom-pair min distance with bounding-sphere prefilter and degenerate-zero guard."""
    from .coupling_modes import ordered_geom_distance

    best_dist = math.inf
    best_pa = None
    best_pb = None
    best_ga = -1
    best_gb = -1
    best_valid = False
    witness = np.empty(6, dtype=np.float64)
    rbound = model.geom_rbound
    xpos = data.geom_xpos
    for ga in geoms_a:
        ra = float(rbound[ga])
        xa = xpos[ga]
        for gb in geoms_b:
            rb = float(rbound[gb])
            if ra > 0.0 and rb > 0.0:
                gap = float(np.linalg.norm(xa - xpos[gb])) - (ra + rb)
                if gap > min(cutoff, best_dist):
                    continue
            witness[:] = 0.0
            dist = ordered_geom_distance(model, data, ga, gb, cutoff, witness)
            if not math.isfinite(dist) or dist >= cutoff - 1e-9:
                continue
            pa = witness[:3].copy()
            pb = witness[3:].copy()
            # Guard against MuJoCo degenerate 0.0 return on separated pairs.
            if dist == 0.0 and float(np.linalg.norm(pb - pa)) == 0.0 and ra > 0.0 and rb > 0.0:
                if float(np.linalg.norm(xa - xpos[gb])) > ra + rb + 1e-4:
                    continue
            if dist < best_dist:
                best_dist = dist
                best_pa = pa
                best_pb = pb
                best_ga = int(ga)
                best_gb = int(gb)
                best_valid = float(np.linalg.norm(pb - pa)) > 1e-9 or dist <= 1e-6
    return best_dist, best_pa, best_pb, best_ga, best_gb, best_valid


def _set_free_poses(model, data, free_objects, slot_of, pose7_row):
    for obj in free_objects:
        free_id = obj.get('free_id')
        if free_id is None:
            continue
        eid = obj['id']
        ci = slot_of.get(eid)
        if ci is None or ci >= len(pose7_row):
            continue
        adr = int(model.jnt_qposadr[int(free_id)])
        data.qpos[adr:adr + 7] = pose7_row[ci]


def _phase_support_flags(phase_contract, entity, times):
    """Return `(stationary [M], has_support [M], support_sets list[set[str]])`."""
    n = len(times)
    stationary = np.zeros(n, dtype=bool)
    has_support = np.zeros(n, dtype=bool)
    support_sets = [set() for _ in range(n)]
    phases = (phase_contract or {}).get('entities', {}).get(entity, ())
    if not phases:
        return stationary, has_support, support_sets
    for idx, phase in enumerate(phases):
        lo, hi = phase['reference_times_s']
        is_last = idx == len(phases) - 1
        mask = (times >= lo - 1e-9) & ((times <= hi + 1e-9) if is_last else (times < hi))
        if not np.any(mask):
            continue
        if phase.get('stationary'):
            stationary |= mask
        sup = set(phase.get('support_entities') or ())
        if sup:
            has_support |= mask
            for k in np.flatnonzero(mask):
                support_sets[int(k)].update(sup)
    return stationary, has_support, support_sets


def _contiguous_runs(mask):
    """Return inclusive `(start, end)` index tuples for all maximal True runs in 1D bool mask."""
    runs = []
    n = len(mask)
    idx = 0
    while idx < n:
        if not mask[idx]:
            idx += 1
            continue
        end = idx
        while end + 1 < n and mask[end + 1]:
            end += 1
        runs.append((idx, end))
        idx = end + 1
    return runs


def _farthest_witnesses(points, median_point, max_count=MAX_WITNESSES_PER_PAIR, min_sep_m=1e-3):
    """Deterministically select up to `max_count` well-spaced points from active contact witnesses."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0:
        return [median_point.astype(np.float64)]
    finite = np.isfinite(arr).all(axis=1)
    arr = arr[finite]
    if len(arr) == 0:
        return [median_point.astype(np.float64)]
    # Start from the observed contact point closest to the median so witness 0 lies on the patch.
    seed_idx = int(np.square(arr - median_point[None, :]).sum(axis=1).argmin())
    selected = [arr[seed_idx]]
    dist_sq = np.square(arr - selected[0][None, :]).sum(axis=1)
    min_sep_sq = min_sep_m * min_sep_m
    while len(selected) < max_count:
        cand_idx = int(dist_sq.argmax())
        if float(dist_sq[cand_idx]) <= min_sep_sq:
            break
        pt = arr[cand_idx]
        selected.append(pt)
        np.minimum(dist_sq, np.square(arr - pt[None, :]).sum(axis=1), out=dist_sq)
    return selected


def _compact_trajectory(sample_t, pts_in_tgt, surviving_runs, max_samples=MAX_REF_TRAJECTORY_SAMPLES):
    """Resample reference working-point trajectory spanning active intervals to compact keyframes."""
    span_start = surviving_runs[0][0]
    span_end = surviving_runs[-1][1]
    ts = sample_t[span_start:span_end + 1]
    pts = pts_in_tgt[span_start:span_end + 1]
    if len(ts) <= max_samples:
        return ts, pts
    indices = np.unique(np.round(np.linspace(0, len(ts) - 1, max_samples)).astype(int))
    return ts[indices], pts[indices]


def discover_reference_contact_pairs(scene):
    """Discover and cache label-free active object-object reference contact pairs for `scene`."""
    try:
        import mujoco
    except ImportError:
        return []

    model = getattr(scene, 'm', None)
    if not isinstance(model, mujoco.MjModel):
        return []

    return _get_or_compute_cached(
        scene,
        'object_contact_pairs',
        lambda: _discover_reference_contact_pairs_uncached(scene, mujoco, model),
    )


def _discover_reference_contact_pairs_uncached(scene, mujoco, model):
    contract = getattr(scene, 'coupling_contract', None) or {}
    arrays = getattr(scene, 'coupling_arrays', None) or {}
    if 'reference_time_s' not in arrays or 'reference_body_pose' not in arrays:
        return []

    ref_t = np.asarray(arrays['reference_time_s'], dtype=np.float64)
    ref_poses = np.asarray(arrays['reference_body_pose'], dtype=np.float64)
    if ref_t.ndim != 1 or len(ref_t) < 2 or ref_poses.ndim != 3 or ref_poses.shape[0] != len(ref_t):
        return []

    capture_map = contract.get('capture_entities') or {}
    capture_entities = list(capture_map)
    slot_of = {name: idx for idx, name in enumerate(capture_entities)}
    phase_contract = contract.get('phase_interaction_contract')
    if not isinstance(phase_contract, dict):
        phase_contract = None

    policy = contract.get('policy') or {}
    contact_force_n = float(
        (policy.get('evaluation') or {}).get(
            'contact_force_n',
            (policy.get('classification') or {}).get('contact_force_n', 0.05),
        )
    )
    contract_entities = list(contract.get('entities') or ())
    contract_entity_idx = {name: idx for idx, name in enumerate(contract_entities)}
    ref_pair_force = (
        np.asarray(arrays['pair_force'], dtype=np.float64)
        if 'pair_force' in arrays and np.asarray(arrays['pair_force']).ndim == 3
        else None
    )
    ref_near_surface = (
        np.asarray(arrays['near_surface_weight'], dtype=np.float64)
        if 'near_surface_weight' in arrays and np.asarray(arrays['near_surface_weight']).ndim == 3
        else None
    )

    binding = getattr(scene, 'b', None)
    free_objects = [
        obj for obj in getattr(binding, 'objects', ())
        if obj.get('free_id') is not None and obj.get('id') in slot_of
    ]
    if not free_objects:
        return []

    # Declared support entities across all free entities' phase contracts.
    declared_supports = set()
    if phase_contract is not None:
        for phases in (phase_contract.get('entities') or {}).values():
            for ph in phases or ():
                declared_supports.update(ph.get('support_entities') or ())

    explicit_geoms = _explicit_pair_geoms(model)
    geom_entity = contract.get('geom_entity')

    # Collect static entities from scene.observed_entities (excluding hand:* and undeclared environment:world)
    # plus any static entity in capture_entities explicitly referenced in phase support_entities.
    static_objects = []
    seen_static = set()
    geoms_by_id = {}

    for obj in free_objects:
        body_ids = obj.get('body_ids') or [obj['body_id']]
        geoms_by_id[obj['id']] = _entity_collision_geoms(model, body_ids, explicit_geoms=explicit_geoms)

    for obj in getattr(scene, 'observed_entities', ()):
        if obj.get('free_id') is not None:
            continue
        eid = obj.get('id')
        if not eid or eid not in slot_of or eid.startswith('hand:'):
            continue
        if eid == 'environment:world' and eid not in declared_supports:
            continue
        body_ids = obj.get('body_ids') or [obj['body_id']]
        geoms = _entity_collision_geoms(model, body_ids, explicit_geoms=explicit_geoms)
        if not geoms and geom_entity is not None:
            geoms = _slot_collision_geoms(model, geom_entity, slot_of[eid], explicit_geoms=explicit_geoms)
        if not geoms:
            continue
        static_objects.append(dict(id=eid, body_id=int(obj['body_id']), body_ids=list(body_ids)))
        seen_static.add(eid)
        geoms_by_id[eid] = geoms

    if isinstance(capture_map, dict):
        for eid, row in capture_map.items():
            if eid in seen_static or eid.startswith('hand:') or not isinstance(row, dict):
                continue
            if row.get('kind') != 'static':
                continue
            if eid not in declared_supports:
                continue
            body_id = int(row.get('body_id', 0))
            if geom_entity is not None:
                geoms = _slot_collision_geoms(model, geom_entity, slot_of[eid], explicit_geoms=explicit_geoms)
            elif body_id > 0:
                geoms = _entity_collision_geoms(model, [body_id], explicit_geoms=explicit_geoms)
            else:
                geoms = []
            if not geoms:
                continue
            static_objects.append(dict(id=eid, body_id=body_id, body_ids=[body_id]))
            seen_static.add(eid)
            geoms_by_id[eid] = geoms

    candidate_pairs = []
    for i in range(len(free_objects)):
        for j in range(i + 1, len(free_objects)):
            if geoms_by_id[free_objects[i]['id']] and geoms_by_id[free_objects[j]['id']]:
                candidate_pairs.append((free_objects[i], free_objects[j], False))
    for obj in free_objects:
        if not geoms_by_id[obj['id']]:
            continue
        for st in static_objects:
            if geoms_by_id[st['id']]:
                candidate_pairs.append((obj, st, True))

    if not candidate_pairs:
        return []

    stride = max(1, len(ref_t) // 160)
    sample_ids = np.unique(np.r_[np.arange(0, len(ref_t), stride), len(ref_t) - 1])
    sample_t = ref_t[sample_ids]
    n_samples = len(sample_ids)

    tmp = _local_mjdata(model)
    mujoco.mj_resetData(model, tmp)
    if hasattr(scene, 'reset'):
        mujoco.mj_setState(model, tmp, scene.reset, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_kinematics(model, tmp)

    static_rt = {}
    for st in static_objects:
        bid = int(st['body_id'])
        static_rt[st['id']] = (tmp.xmat[bid].reshape(3, 3).copy(), tmp.xpos[bid].copy())

    phase_entities = set((phase_contract.get('entities') or {}).keys()) if phase_contract is not None else set()
    phase_flags = {
        obj['id']: _phase_support_flags(phase_contract, obj['id'], sample_t)
        for obj in free_objects
    }

    from .coupling_modes import surface_normal_from_fd

    n_pairs = len(candidate_pairs)
    pair_dists = [np.full(n_samples, math.inf, dtype=np.float64) for _ in range(n_pairs)]
    pair_direct = [np.zeros(n_samples, dtype=bool) for _ in range(n_pairs)]
    pair_near = [np.zeros(n_samples, dtype=bool) for _ in range(n_pairs)]
    pair_pa_loc = [[None] * n_samples for _ in range(n_pairs)]
    pair_pb_loc = [[None] * n_samples for _ in range(n_pairs)]
    pair_n_in_b = [[None] * n_samples for _ in range(n_pairs)]
    pair_n_in_a = [[None] * n_samples for _ in range(n_pairs)]

    for out_i, ref_i in enumerate(sample_ids):
        _set_free_poses(model, tmp, free_objects, slot_of, ref_poses[ref_i])
        mujoco.mj_kinematics(model, tmp)

        for p_idx, (ent_a, ent_b, is_static_b) in enumerate(candidate_pairs):
            aid, bid = ent_a['id'], ent_b['id']
            sa, sb = slot_of[aid], slot_of[bid]
            stat_a, has_sup_a, sup_a = phase_flags[aid]

            if is_static_b:
                if stat_a[out_i]:
                    continue
                if aid in phase_entities and not (has_sup_a[out_i] and (bid in sup_a[out_i] or not sup_a[out_i])):
                    continue
                d, pa, pb, ga, gb, valid = _pair_min_distance(
                    model, tmp, geoms_by_id[aid], geoms_by_id[bid], cutoff=0.05
                )
                if not math.isfinite(d):
                    continue
                pair_dists[p_idx][out_i] = d
                if d <= STATIC_SURFACE_CONTACT_M and pa is not None and pb is not None:
                    pair_direct[p_idx][out_i] = True
                    pair_near[p_idx][out_i] = True
                else:
                    continue
            else:
                stat_b, _, sup_b = phase_flags[bid]
                both_stationary = bool(stat_a[out_i] and stat_b[out_i])
                mutual_support = (bid in sup_a[out_i]) or (aid in sup_b[out_i])
                if both_stationary and not mutual_support:
                    continue
                d, pa, pb, ga, gb, valid = _pair_min_distance(
                    model, tmp, geoms_by_id[aid], geoms_by_id[bid], cutoff=0.05
                )
                pf_val = 0.0
                if ref_pair_force is not None and sa < ref_pair_force.shape[1] and sb < ref_pair_force.shape[2]:
                    pf_val = max(float(ref_pair_force[ref_i, sa, sb]), float(ref_pair_force[ref_i, sb, sa]))
                nsw_val = 0.0
                if ref_near_surface is not None:
                    eia = contract_entity_idx.get(aid)
                    eib = contract_entity_idx.get(bid)
                    if eia is not None and sb < ref_near_surface.shape[2]:
                        nsw_val = max(nsw_val, float(ref_near_surface[ref_i, eia, sb]))
                    if eib is not None and sa < ref_near_surface.shape[2]:
                        nsw_val = max(nsw_val, float(ref_near_surface[ref_i, eib, sa]))
                if math.isfinite(d):
                    pair_dists[p_idx][out_i] = d
                is_direct = (
                    (math.isfinite(d) and d <= FREE_DIRECT_CONTACT_M)
                    or (pf_val >= contact_force_n)
                    or (nsw_val > 0.0)
                )
                is_near = is_direct or (math.isfinite(d) and d <= FREE_NEAR_FIELD_M)
                if not is_near:
                    continue
                pair_direct[p_idx][out_i] = is_direct
                pair_near[p_idx][out_i] = True
                if pa is None or pb is None:
                    continue

            ba = int(ent_a['body_id'])
            bb = int(ent_b['body_id'])
            Ra = tmp.xmat[ba].reshape(3, 3)
            xa = tmp.xpos[ba]
            Rb = tmp.xmat[bb].reshape(3, 3)
            xb = tmp.xpos[bb]
            pair_pa_loc[p_idx][out_i] = Ra.T @ (pa - xa)
            pair_pb_loc[p_idx][out_i] = Rb.T @ (pb - xb)

            # Outward unit normal pointing from B toward A in world frame.
            diff = pa - pb
            if d < 0.0:
                diff = -diff
            nrm = float(np.linalg.norm(diff))
            u_b_to_a = None
            if valid and abs(d) > 1e-8 and nrm > 1e-8:
                u_b_to_a = diff / nrm
            elif ga >= 0 and gb >= 0:
                fd_n = surface_normal_from_fd(model, tmp, ga, gb, eps=5e-4)
                if float(np.linalg.norm(fd_n)) > 1e-6:
                    u_b_to_a = fd_n
            if u_b_to_a is not None:
                pair_n_in_b[p_idx][out_i] = Rb.T @ u_b_to_a
                pair_n_in_a[p_idx][out_i] = Ra.T @ (-u_b_to_a)

    discovered = []
    for p_idx, (ent_a, ent_b, is_static_b) in enumerate(candidate_pairs):
        runs = _contiguous_runs(pair_near[p_idx])
        surviving_runs = []
        dists = pair_dists[p_idx]
        direct = pair_direct[p_idx]
        for i0, i1 in runs:
            if (i1 - i0 + 1) < MIN_CONTACT_INTERVAL_SAMPLES:
                continue
            if not is_static_b:
                seg_d = dists[i0:i1 + 1]
                min_d = float(np.min(seg_d)) if np.any(np.isfinite(seg_d)) else math.inf
                if min_d > FREE_INTERVAL_MIN_REACH_M and not bool(direct[i0:i1 + 1].any()):
                    continue
            surviving_runs.append((i0, i1))
        if not surviving_runs:
            continue

        active_mask = np.zeros(n_samples, dtype=bool)
        intervals_s = []
        for i0, i1 in surviving_runs:
            active_mask[i0:i1 + 1] = True
            intervals_s.append([float(sample_t[i0]), float(sample_t[i1])])

        aid, bid = ent_a['id'], ent_b['id']
        sa, sb = slot_of[aid], slot_of[bid]

        # Determine working_entity (more mobile body across active intervals) with deterministic tiebreak.
        swapped = False
        if not is_static_b:
            disp_a = 0.0
            disp_b = 0.0
            for i0, i1 in surviving_runs:
                seg_ref_ids = sample_ids[i0:i1 + 1]
                if len(seg_ref_ids) >= 2:
                    disp_a += float(np.linalg.norm(np.diff(ref_poses[seg_ref_ids, sa, :3], axis=0), axis=-1).sum())
                    disp_b += float(np.linalg.norm(np.diff(ref_poses[seg_ref_ids, sb, :3], axis=0), axis=-1).sum())
            if disp_b > disp_a + 1e-4 or (abs(disp_b - disp_a) <= 1e-4 and bid < aid):
                swapped = True

        if swapped:
            work_ent, tgt_ent = ent_b, ent_a
            work_slot, tgt_slot = sb, sa
            work_pts_raw = pair_pb_loc[p_idx]
            tgt_normals_raw = pair_n_in_a[p_idx]
            is_static_target = False
        else:
            work_ent, tgt_ent = ent_a, ent_b
            work_slot, tgt_slot = sa, sb
            work_pts_raw = pair_pa_loc[p_idx]
            tgt_normals_raw = pair_n_in_b[p_idx]
            is_static_target = bool(is_static_b)

        wid, tid = work_ent['id'], tgt_ent['id']

        # Prefer direct / close contact witnesses (<= 8 mm) so the patch represents actual contact.
        close_work_pts = [
            work_pts_raw[k]
            for k in np.flatnonzero(active_mask)
            if work_pts_raw[k] is not None and (direct[k] or dists[k] <= FREE_INTERVAL_MIN_REACH_M)
        ]
        if not close_work_pts:
            close_work_pts = [work_pts_raw[k] for k in np.flatnonzero(active_mask) if work_pts_raw[k] is not None]
        if close_work_pts:
            work_arr = np.asarray(close_work_pts, dtype=np.float64)
            work_point_local = np.median(work_arr, axis=0)
            witnesses_local = _farthest_witnesses(work_arr, work_point_local)
        else:
            work_point_local = np.zeros(3, dtype=np.float64)
            witnesses_local = [work_point_local.copy()]

        # Mean unit normal in target local frame pointing from target toward working entity.
        active_normals = [tgt_normals_raw[k] for k in np.flatnonzero(active_mask) if tgt_normals_raw[k] is not None]
        ref_normal_local = None
        if active_normals:
            mean_n = np.mean(np.asarray(active_normals, dtype=np.float64), axis=0)
            n_mag = float(np.linalg.norm(mean_n))
            if math.isfinite(n_mag) and n_mag > 1e-6:
                ref_normal_local = mean_n / n_mag

        # Compute reference trajectory of working_point_local expressed in target_entity local frame.
        pts_in_tgt = np.zeros((n_samples, 3), dtype=np.float64)
        for out_i, ref_i in enumerate(sample_ids):
            Rw, tw = _pose7_to_rt(ref_poses[ref_i, work_slot])
            pw_world = Rw @ work_point_local + tw
            if is_static_target and tid in static_rt:
                Rt, tt = static_rt[tid]
            else:
                Rt, tt = _pose7_to_rt(ref_poses[ref_i, tgt_slot])
            pts_in_tgt[out_i] = Rt.T @ (pw_world - tt)

        # Compute total tangential stroke length across surviving intervals and macro tangential span.
        ref_tangential_stroke_m = 0.0
        for i0, i1 in surviving_runs:
            seg_pts = pts_in_tgt[i0:i1 + 1]
            if len(seg_pts) < 2:
                continue
            diffs = np.diff(seg_pts, axis=0)
            if ref_normal_local is not None:
                diffs = diffs - np.outer(diffs @ ref_normal_local, ref_normal_local)
            ref_tangential_stroke_m += float(np.linalg.norm(diffs, axis=-1).sum())

        act_pts = pts_in_tgt[active_mask]
        if len(act_pts) >= 2:
            rel_pts = act_pts - act_pts.mean(axis=0, keepdims=True)
            if ref_normal_local is not None:
                rel_pts = rel_pts - np.outer(rel_pts @ ref_normal_local, ref_normal_local)
            tang_span_m = float(np.linalg.norm(rel_pts.max(axis=0) - rel_pts.min(axis=0)))
        else:
            tang_span_m = 0.0

        # Free-on-static requires genuine surface sliding/wiping (never triggers on static resting).
        if is_static_target and tang_span_m < STATIC_MIN_TANGENTIAL_SPAN_M:
            continue

        motion_active = bool(
            ref_tangential_stroke_m >= MIN_WORKING_STROKE_M
            and tang_span_m >= MIN_WORKING_SPAN_M
        )
        compact_t, compact_pts = _compact_trajectory(sample_t, pts_in_tgt, surviving_runs)
        working_all_geom_ids = sorted(int(g) for g in geoms_by_id[wid])
        working_geom_ids = infer_working_geom_ids(
            model,
            int(work_ent['body_id']),
            working_all_geom_ids,
            witnesses_local,
            data=tmp,
        )
        working_bbox = witness_bbox_local_m(witnesses_local)

        discovered.append(
            dict(
                id=f'obj_contact:{wid}:{tid}',
                working_entity=str(wid),
                target_entity=str(tid),
                working_slot=int(work_slot),
                target_slot=int(tgt_slot),
                working_body_id=int(work_ent['body_id']),
                target_body_id=int(tgt_ent['body_id']),
                is_static_target=bool(is_static_target),
                intervals_s=intervals_s,
                working_witnesses_local_m=[[float(x) for x in pt] for pt in witnesses_local],
                working_witness_bbox_local_m=working_bbox,
                working_point_local_m=[float(x) for x in work_point_local],
                working_geom_ids=working_geom_ids,
                working_all_geom_ids=working_all_geom_ids,
                target_geom_ids=[int(g) for g in geoms_by_id[tid]],
                ref_normal_local=(
                    [float(x) for x in ref_normal_local] if ref_normal_local is not None else None
                ),
                ref_tangential_stroke_m=float(ref_tangential_stroke_m),
                motion_active=bool(motion_active),
                ref_times_s=[float(t) for t in compact_t],
                ref_work_in_target_m=[[float(x) for x in pt] for pt in compact_pts],
                source='inferred_from_reference_geometry',
            )
        )

    discovered.sort(key=lambda row: (row['working_entity'], row['target_entity']))
    return discovered


def bind_object_contact_pairs(scene):
    """Return a compact JSON-serializable list of object-contact pair specs for `scene`."""
    try:
        pairs = discover_reference_contact_pairs(scene)
    except Exception:
        return []
    return copy.deepcopy(pairs)


def _quat_conj(q, torch):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def _quat_mul(a, b, torch):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat(
        (
            aw * bw - (av * bv).sum(dim=-1, keepdim=True),
            aw * bv + bw * av + torch.linalg.cross(av, bv, dim=-1),
        ),
        dim=-1,
    )


def _quat_rotate(q, v, torch):
    q_norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    qn = q / q_norm
    pure = torch.cat((torch.zeros_like(v[..., :1]), v), dim=-1)
    return _quat_mul(_quat_mul(qn, pure, torch), _quat_conj(qn, torch), torch)[..., 1:]


def _interp_vec3(ref_times, ref_pts, clock, torch):
    eps = torch.finfo(clock.dtype).eps
    ref_t = torch.as_tensor(ref_times, device=clock.device, dtype=clock.dtype)
    ref_p = torch.as_tensor(ref_pts, device=clock.device, dtype=clock.dtype)
    if len(ref_t) == 1:
        return ref_p[0].expand(*clock.shape, 3)
    right = torch.searchsorted(ref_t, clock.contiguous(), right=True).clamp(1, len(ref_t) - 1)
    left = right - 1
    denom = (ref_t[right] - ref_t[left]).clamp_min(eps)
    u = ((clock - ref_t[left]) / denom).clamp(0.0, 1.0)
    return ref_p[left] + u[..., None] * (ref_p[right] - ref_p[left])


def _interval_core_bounds(lo, hi, grace):
    span = float(hi) - float(lo)
    trim = span / 4.0 if span <= 2.0 * grace else float(grace)
    return float(lo) + trim, float(hi) - trim


def _intervals_overlap(a_lo, a_hi, intervals):
    for b_lo, b_hi in intervals:
        lo = max(float(a_lo), float(b_lo))
        hi = min(float(a_hi), float(b_hi))
        if hi > lo + 1e-9 or (abs(hi - lo) <= 1e-9 and float(a_lo) <= float(b_hi) and float(b_lo) <= float(a_hi)):
            return True
    return False


def _attributed_hands_for_pair(pair, phase, hands, hand_targets):
    """Attribute an object-contact pair to responsible hands purely via phase/target contracts."""
    intervals = pair.get('intervals_s') or ()
    allowed_hands = set(hands) if hands else None

    def overlapping_hands(entity, *, roles=None, require_non_stationary=False):
        found = []
        phases = (phase or {}).get('entities', {}).get(entity, ()) if isinstance(phase, dict) else ()
        for ph in phases or ():
            bounds = ph.get('reference_times_s')
            if not bounds or len(bounds) != 2:
                continue
            if intervals and not _intervals_overlap(bounds[0], bounds[1], intervals):
                continue
            if require_non_stationary and ph.get('stationary', False):
                continue
            for inter in ph.get('hand_interactions') or ():
                if roles is not None and inter.get('role') not in roles:
                    continue
                h = inter.get('hand')
                if not h or (allowed_hands is not None and h not in allowed_hands):
                    continue
                if h not in found:
                    found.append(h)
        return found

    from .phase_interactions import AIRBORNE_ROLES, VALID_ROLES

    work_ent = pair['working_entity']
    tgt_ent = pair['target_entity']
    is_static = bool(pair.get('is_static_target', False))

    attributed = list(overlapping_hands(work_ent, roles=VALID_ROLES))
    if not is_static:
        for h in overlapping_hands(tgt_ent, roles=AIRBORNE_ROLES, require_non_stationary=True):
            if h not in attributed:
                attributed.append(h)

    if not attributed and not is_static:
        attributed = list(overlapping_hands(tgt_ent, roles=VALID_ROLES))

    if not attributed and isinstance(hand_targets, dict):
        for h, targets in hand_targets.items():
            if work_ent in (targets or ()) and h not in attributed:
                attributed.append(h)
        if not attributed:
            for h, targets in hand_targets.items():
                if tgt_ent in (targets or ()) and h not in attributed:
                    attributed.append(h)

    return attributed


def object_contact_search_cost(
    pairs,
    phase,
    hands,
    capture_entities,
    clock,
    weights,
    actual_poses,
    observation,
    pair_gaps=None,
    *,
    threshold=0.05,
    gap_tolerance=0.010,
    grace=0.15,
    hand_targets=None,
    contact_weight=DEFAULT_CONTACT_WEIGHT,
    motion_weight=DEFAULT_MOTION_WEIGHT,
    torch=None,
):
    """Batched Torch search cost for reference-active object<->object contact & working motion.

    Compatible with both CPU and CUDA tensors, batch-order invariant, NaN-safe on padding
    steps (`weights <= 0`), and strictly 0.0 outside active reference contact intervals.

    Returns:
        `(cost_total [B], per_hand_costs: dict[str, Tensor[B]], breakdown: dict)`
        where `breakdown` contains `'contact_gap' [B]`, `'working_motion' [B]`, and `'per_pair'`.
    """
    if torch is None:
        import torch as _torch
        torch = _torch

    batch_size, n_steps = clock.shape
    device = clock.device
    dtype = clock.dtype
    zero = clock.new_zeros(batch_size)
    hand_list = list(hands or ())
    per_hand = {h: zero.clone() for h in hand_list}

    if not pairs:
        return zero, per_hand, dict(contact_gap=zero.clone(), working_motion=zero.clone(), per_pair={})

    slots = {name: idx for idx, name in enumerate(capture_entities)} if capture_entities is not None else {}
    pair_force = torch.as_tensor(observation['pair'], device=device, dtype=dtype)
    if 'unknown' in observation and observation['unknown'] is not None:
        unknown = torch.as_tensor(observation['unknown'], device=device)
    else:
        unknown = torch.zeros((batch_size, n_steps), device=device, dtype=torch.int64)
    poses = torch.as_tensor(actual_poses, device=device, dtype=dtype) if actual_poses is not None else None
    gaps_all = torch.as_tensor(pair_gaps, device=device, dtype=dtype) if pair_gaps is not None else None

    eps = torch.finfo(dtype).eps
    window_weight = weights.sum(dim=1).clamp_min(eps)
    f_th = max(float(threshold), 1e-9)
    d_scale = max(DEFAULT_GAP_SCALE_M, float(gap_tolerance))
    c_weight = float(contact_weight)
    m_weight = float(motion_weight)

    total_gap_cost = zero.clone()
    total_motion_cost = zero.clone()
    per_pair_breakdown = {}

    for pi, pair in enumerate(pairs):
        s_w = slots.get(pair['working_entity'], int(pair.get('working_slot', -1)))
        s_t = slots.get(pair['target_entity'], int(pair.get('target_slot', -1)))
        n_cap = pair_force.shape[-1]
        if s_w < 0 or s_t < 0 or s_w >= n_cap or s_t >= n_cap:
            per_pair_breakdown[pair['id']] = dict(contact_gap=zero.clone(), working_motion=zero.clone())
            continue

        intervals = pair.get('intervals_s') or ()
        core_mask = torch.zeros((batch_size, n_steps), device=device, dtype=torch.bool)
        interval_masks = []
        for lo, hi in intervals:
            c_lo, c_hi = _interval_core_bounds(lo, hi, grace)
            iv_mask = (clock >= c_lo) & (clock <= c_hi)
            core_mask |= iv_mask
            interval_masks.append(iv_mask)

        active_w = torch.where(core_mask, weights, 0.0)
        if not bool((active_w > 0.0).any()):
            per_pair_breakdown[pair['id']] = dict(contact_gap=zero.clone(), working_motion=zero.clone())
            continue

        f_ab = pair_force[:, :, s_w, s_t]
        f_ba = pair_force[:, :, s_t, s_w]
        force_finite = torch.isfinite(f_ab) & torch.isfinite(f_ba)
        safe_fab = torch.where(force_finite, f_ab, 0.0)
        safe_fba = torch.where(force_finite, f_ba, 0.0)
        load = torch.maximum(safe_fab, safe_fba).clamp_min(0.0)

        p_local = None
        poses_finite = torch.ones((batch_size, n_steps), device=device, dtype=torch.bool)
        if poses is not None and s_w < poses.shape[2] and s_t < poses.shape[2]:
            pose_w = poses[:, :, s_w]
            pose_t = poses[:, :, s_t]
            poses_finite = torch.isfinite(pose_w).all(dim=-1) & torch.isfinite(pose_t).all(dim=-1)
            safe_pw = torch.where(poses_finite[..., None], pose_w[..., :3], 0.0)
            safe_qw = torch.where(
                poses_finite[..., None],
                pose_w[..., 3:7],
                poses.new_tensor([1.0, 0.0, 0.0, 0.0]),
            )
            safe_pt = torch.where(poses_finite[..., None], pose_t[..., :3], 0.0)
            safe_qt = torch.where(
                poses_finite[..., None],
                pose_t[..., 3:7],
                poses.new_tensor([1.0, 0.0, 0.0, 0.0]),
            )
            work_pt_local = torch.as_tensor(
                pair.get('working_point_local_m', [0.0, 0.0, 0.0]),
                device=device,
                dtype=dtype,
            )
            p_world = safe_pw + _quat_rotate(safe_qw, work_pt_local.expand_as(safe_pw), torch)
            p_local = _quat_rotate(_quat_conj(safe_qt, torch), p_world - safe_pt, torch)

        p_ref_local = None
        ref_times = pair.get('ref_times_s')
        ref_work_pts = pair.get('ref_work_in_target_m')
        if ref_times and ref_work_pts:
            p_ref_local = _interp_vec3(ref_times, ref_work_pts, clock, torch)

        if gaps_all is not None and pi < gaps_all.shape[-1]:
            raw_gap = gaps_all[:, :, pi]
            gap_finite = torch.isfinite(raw_gap)
            gap_safe = torch.where(gap_finite, raw_gap.clamp_min(0.0), 0.0)
        elif p_local is not None and p_ref_local is not None:
            gap_finite = poses_finite
            diff_sq = (p_local - p_ref_local).square().sum(dim=-1)
            gap_safe = torch.where(diff_sq > 0.0, torch.sqrt(diff_sq.clamp_min(1e-24)), 0.0)
        else:
            gap_finite = torch.ones((batch_size, n_steps), device=device, dtype=torch.bool)
            gap_safe = torch.zeros((batch_size, n_steps), device=device, dtype=dtype)

        known_step = (unknown == 0) & force_finite & gap_finite & poses_finite
        pair_known = ((active_w == 0.0) | known_step).all(dim=1)

        # Term 1: Saturated surface load deficit + smooth working-end gap + wrong-end guard.
        deficit = (f_th - load).clamp_min(0.0) / f_th
        v_load_gap = deficit * (1.0 + torch.log1p(gap_safe / d_scale))
        v_wrong_end = torch.log1p((gap_safe - WRONG_END_GAP_ALLOWANCE_M).clamp_min(0.0) / d_scale)
        v_contact = torch.maximum(v_load_gap, v_wrong_end)
        raw_gap_cost = torch.where(active_w > 0.0, v_contact * active_w, 0.0).sum(dim=1) / window_weight

        # Term 2: Loaded directional tangential working stroke (includes direction reversals).
        raw_motion_cost = zero.clone()
        if bool(pair.get('motion_active', False)) and p_local is not None and p_ref_local is not None and n_steps >= 2:
            step_active = torch.zeros((batch_size, n_steps - 1), device=device, dtype=torch.bool)
            for iv_mask in interval_masks:
                step_active |= iv_mask[:, :-1] & iv_mask[:, 1:]
            step_active &= (weights[:, :-1] > 0.0) & (weights[:, 1:] > 0.0)

            if bool(step_active.any()):
                dp_ref = p_ref_local[:, 1:] - p_ref_local[:, :-1]
                dp_act = p_local[:, 1:] - p_local[:, :-1]
                ref_n = pair.get('ref_normal_local')
                if ref_n is not None and len(ref_n) == 3:
                    n_vec = torch.as_tensor(ref_n, device=device, dtype=dtype)
                    n_norm = torch.linalg.vector_norm(n_vec)
                    if bool(torch.isfinite(n_norm) and n_norm > 1e-6):
                        n_hat = n_vec / n_norm
                        dp_ref = dp_ref - (dp_ref * n_hat).sum(dim=-1, keepdim=True) * n_hat
                        dp_act = dp_act - (dp_act * n_hat).sum(dim=-1, keepdim=True) * n_hat

                r_step = torch.linalg.vector_norm(dp_ref, dim=-1)
                u_ref = dp_ref / r_step.clamp_min(1e-8)[..., None]

                load_step = 0.5 * (load[:, :-1] + load[:, 1:])
                gap_step = 0.5 * (gap_safe[:, :-1] + gap_safe[:, 1:])
                load_factor = (load_step / f_th).clamp(0.0, 1.0)
                end_gate = torch.exp(-(gap_step - WRONG_END_GAP_ALLOWANCE_M).clamp_min(0.0) / WRONG_END_GAP_ALLOWANCE_M)
                alpha = load_factor * end_gate

                proj = (dp_act * u_ref).sum(dim=-1)
                a_step = torch.minimum((alpha * proj).clamp_min(0.0), 1.25 * r_step)

                step_mask_f = step_active.to(dtype)
                ref_stroke = (step_mask_f * r_step).sum(dim=1)
                act_stroke = (step_mask_f * a_step).sum(dim=1)
                has_motion_ref = ref_stroke >= MIN_WINDOW_REF_STROKE_M
                rho = torch.where(
                    has_motion_ref,
                    act_stroke / ref_stroke.clamp_min(1e-9),
                    torch.ones_like(ref_stroke),
                ).clamp(0.0, 1.0)
                active_frac = active_w.sum(dim=1) / window_weight
                raw_motion_cost = torch.where(has_motion_ref, active_frac * (1.0 - rho), zero)

        cost_gap_p = torch.where(pair_known, c_weight * raw_gap_cost, torch.nan)
        cost_motion_p = torch.where(pair_known, m_weight * raw_motion_cost, torch.nan)
        cost_pair = cost_gap_p + cost_motion_p

        total_gap_cost = total_gap_cost + cost_gap_p
        total_motion_cost = total_motion_cost + cost_motion_p
        per_pair_breakdown[pair['id']] = dict(contact_gap=cost_gap_p, working_motion=cost_motion_p)

        for hand in _attributed_hands_for_pair(pair, phase, hand_list, hand_targets):
            if hand in per_hand:
                per_hand[hand] = per_hand[hand] + cost_pair
            else:
                per_hand[hand] = cost_pair.clone()

    cost_total = total_gap_cost + total_motion_cost
    breakdown = dict(
        contact_gap=total_gap_cost,
        working_motion=total_motion_cost,
        per_pair=per_pair_breakdown,
    )
    return cost_total, per_hand, breakdown
