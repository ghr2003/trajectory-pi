"""Exact convex Minkowski-difference witness recovery for inconsistent MuJoCo mesh pairs.

Background (empirically observed on MuJoCo 3.3.7 across 131,173 mesh-pair queries):
``mujoco.mj_geomDistance`` can occasionally return ``dist == 0.0`` (or another
inconsistent distance) with separated or out-of-bounding-sphere witness points
``(p0, p1)``, poisoning the minimum over multi-hull (CoACD) decomposed objects.

This module provides:
- ``_point_to_triangles_closest_and_dist``: SSOT vectorized Euclidean point-to-triangle
  projection used by both mesh hull SDF queries and polytope witness recovery.
- ``is_inconsistent_mesh_witness``: O(1) geometric-identity & bounding-sphere validator.
- ``recover_convex_mesh_pair_witness``: scale-invariant dual GJK/EPA polytope solver
  over the convex Minkowski difference ``conv(A) - conv(B)``. Returns exact signed
  distance and surface witness points ``(p_a, p_b)`` or ``None`` for unsupported /
  degenerate geometry.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

# Sub-micron geometric consistency floor (m), matching kin_api._SURFACE_SDF_TIE_TOL_M
# and >60x above normal MuJoCo 3.3.7 touching GJK noise (~1.6e-9 m).
_WITNESS_ABS_TOL_M = 1e-7
# Relative float tolerance for multi-meter spans / bounding radii.
_WITNESS_REL_TOL = 1e-6
# Dimensionless primal-dual gap tolerance in normalized Minkowski space (well above
# float64 machine epsilon ~2.2e-16 and Qhull conditioning noise).
_NORMALIZED_DUALITY_TOL = 1e-8
# Dimensionless threshold for origin lying on a polytope facet.
_ORIGIN_ON_FACET_TOL = 1e-12
# Dimensionless convex-combination tolerance for triangle barycentric reconstruction.
_BARYCENTRIC_TOL = 1e-6
# Upper bound on polytope expansion iterations (typical convex pairs converge in 4-20).
_MAX_POLYTOPE_ITERS = 128
_MJGEOM_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
_MJGEOM_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)


def _point_to_triangles_closest_and_dist(
    p_loc: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact Euclidean closest points & distances from ``p_loc`` to ``tris`` ``(F, 3, 3)``.

    Edge and barycentric ratios are computed in per-triangle edge-normalized coordinates so
    ``s = va + vb + vc`` (area^2, dimension L^4) never underflows on micro-scale or far-normalized facets.
    """
    a = tris[:, 0, :]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    ab = b - a
    ac = c - a
    bc = c - b

    # Per-triangle characteristic edge length L > 0 makes all dot products & area^2 dimensionless O(1).
    edge_scale = np.maximum(
        np.maximum(np.linalg.norm(ab, axis=1), np.linalg.norm(ac, axis=1)),
        np.linalg.norm(bc, axis=1),
    )
    inv_l = np.zeros_like(edge_scale, dtype=np.float64)
    nonzero_tri = edge_scale > 0.0
    inv_l[nonzero_tri] = 1.0 / edge_scale[nonzero_tri]

    ab_u = ab * inv_l[:, None]
    ac_u = ac * inv_l[:, None]
    ap_u = (p_loc[None, :] - a) * inv_l[:, None]

    d1 = np.einsum('ij,ij->i', ab_u, ap_u)
    d2 = np.einsum('ij,ij->i', ac_u, ap_u)

    bp_u = (p_loc[None, :] - b) * inv_l[:, None]
    d3 = np.einsum('ij,ij->i', ab_u, bp_u)
    d4 = np.einsum('ij,ij->i', ac_u, bp_u)

    cp_u = (p_loc[None, :] - c) * inv_l[:, None]
    d5 = np.einsum('ij,ij->i', ab_u, cp_u)
    d6 = np.einsum('ij,ij->i', ac_u, cp_u)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Dimensionless degeneracy guard in unit-edge coordinates (aspect ratio < ~1e-12).
    def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        ok = np.abs(den) > 1e-24
        out = np.zeros_like(num, dtype=np.float64)
        out[ok] = num[ok] / den[ok]
        return out

    closest = np.empty_like(a, dtype=np.float64)
    assigned = np.zeros(len(tris), dtype=bool)

    m_a = (~nonzero_tri) | ((d1 <= 0.0) & (d2 <= 0.0))
    closest[m_a] = a[m_a]
    assigned |= m_a

    m_b = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[m_b] = b[m_b]
    assigned |= m_b

    m_c = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[m_c] = c[m_c]
    assigned |= m_c

    m_ab = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        v = _safe_div(d1[m_ab], d1[m_ab] - d3[m_ab])
        closest[m_ab] = a[m_ab] + v[:, None] * ab[m_ab]
        assigned |= m_ab

    m_ac = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        w = _safe_div(d2[m_ac], d2[m_ac] - d6[m_ac])
        closest[m_ac] = a[m_ac] + w[:, None] * ac[m_ac]
        assigned |= m_ac

    m_bc = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        w = _safe_div(d4[m_bc] - d3[m_bc], (d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc]))
        closest[m_bc] = b[m_bc] + w[:, None] * bc[m_bc]
        assigned |= m_bc

    m_face = ~assigned
    if np.any(m_face):
        s = va[m_face] + vb[m_face] + vc[m_face]
        v = _safe_div(vb[m_face], s)
        w = _safe_div(vc[m_face], s)
        closest[m_face] = a[m_face] + v[:, None] * ab[m_face] + w[:, None] * ac[m_face]

    dists = np.linalg.norm(p_loc[None, :] - closest, axis=1)
    return closest, dists


def _is_supported_mesh_polytope_pair(model: mujoco.MjModel, ga: int, gb: int) -> bool:
    """True for convex polytope pairs involving at least one mesh (mesh-mesh, mesh-box, box-mesh)."""
    gtypes = model.geom_type
    ta = int(gtypes[ga])
    tb = int(gtypes[gb])
    return (ta == _MJGEOM_MESH or tb == _MJGEOM_MESH) and (
        (ta == _MJGEOM_MESH or ta == _MJGEOM_BOX) and (tb == _MJGEOM_MESH or tb == _MJGEOM_BOX)
    )


def is_inconsistent_mesh_witness(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_a: int,
    geom_b: int,
    dist: float,
    p0: np.ndarray,
    p1: np.ndarray,
    distmax: float,
) -> bool:
    """Return True iff a mesh-polytope ``mj_geomDistance`` result violates O(1) geometric invariants.

    Checks witness finiteness, metric identity ``||p0 - p1|| == |dist|``, and bounding-sphere
    containment (in either endpoint order). Note: exact coincident-centroid overlap where a solver
    returns ``dist == 0.0`` and ``p0 == p1`` inside both bounding spheres is outside O(1) detection.
    """
    ngeom = int(model.ngeom)
    ga, gb = int(geom_a), int(geom_b)
    if not (0 <= ga < ngeom and 0 <= gb < ngeom):
        return False
    gtypes = model.geom_type
    ta_t = int(gtypes[ga])
    tb_t = int(gtypes[gb])
    if not (
        (ta_t == _MJGEOM_MESH or tb_t == _MJGEOM_MESH)
        and (ta_t == _MJGEOM_MESH or ta_t == _MJGEOM_BOX)
        and (tb_t == _MJGEOM_MESH or tb_t == _MJGEOM_BOX)
    ):
        return False
    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
    if not (
        math.isfinite(dist)
        and math.isfinite(p0x) and math.isfinite(p0y) and math.isfinite(p0z)
        and math.isfinite(p1x) and math.isfinite(p1y) and math.isfinite(p1z)
    ):
        return True
    dmax = float(distmax)
    if math.isfinite(dmax) and dmax > 0.0 and dist >= dmax * (1.0 - 1e-9):
        return False

    span = math.hypot(p0x - p1x, p0y - p1y, p0z - p1z)
    adist = abs(dist)
    tol = _WITNESS_ABS_TOL_M if (_WITNESS_REL_TOL * adist) < _WITNESS_ABS_TOL_M else (_WITNESS_REL_TOL * adist)
    if abs(span - adist) > tol:
        return True

    rbounds = model.geom_rbound
    rb_a = float(rbounds[ga])
    rb_b = float(rbounds[gb])
    if rb_a > 0.0 and rb_b > 0.0:
        xpos = data.geom_xpos
        pos_a = xpos[ga]
        pos_b = xpos[gb]
        ax, ay, az = float(pos_a[0]), float(pos_a[1]), float(pos_a[2])
        bx, by, bz = float(pos_b[0]), float(pos_b[1]), float(pos_b[2])
        ta = rb_a + (_WITNESS_ABS_TOL_M if (_WITNESS_REL_TOL * rb_a) < _WITNESS_ABS_TOL_M else (_WITNESS_REL_TOL * rb_a))
        tb = rb_b + (_WITNESS_ABS_TOL_M if (_WITNESS_REL_TOL * rb_b) < _WITNESS_ABS_TOL_M else (_WITNESS_REL_TOL * rb_b))
        if (
            math.hypot(p0x - ax, p0y - ay, p0z - az) <= ta
            and math.hypot(p1x - bx, p1y - by, p1z - bz) <= tb
        ):
            return False
        if (
            math.hypot(p0x - bx, p0y - by, p0z - bz) <= tb
            and math.hypot(p1x - ax, p1y - ay, p1z - az) <= ta
        ):
            return False
        return True
    return False


_BOX_CORNER_SIGNS = np.asarray(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=np.float64,
)


def _polytope_world_vertices(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> np.ndarray | None:
    gtype = int(model.geom_type[geom_id])
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[geom_id])
        if mid < 0 or mid >= int(model.nmesh):
            return None
        start = int(model.mesh_vertadr[mid])
        count = int(model.mesh_vertnum[mid])
        if count <= 0:
            return None
        pts = np.asarray(model.mesh_vert[start:start + count], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or not bool(np.all(np.isfinite(pts))):
            return None
    elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        half = np.asarray(model.geom_size[geom_id], dtype=np.float64)
        if half.shape != (3,) or not bool(np.all(np.isfinite(half))) or bool(np.any(half <= 0.0)):
            return None
        pts = _BOX_CORNER_SIGNS * half[None, :]
    else:
        return None
    xmat = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    xpos = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    if not (bool(np.all(np.isfinite(xmat))) and bool(np.all(np.isfinite(xpos)))):
        return None
    return pts @ xmat.T + xpos


def recover_convex_mesh_pair_witness(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_a: int,
    geom_b: int,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Recover exact signed distance and surface witnesses ``(dist_m, p_a, p_b)`` for a mesh-polytope pair.

    Supports ``mesh-mesh``, ``mesh-box``, and ``box-mesh`` pairs by expanding an inner polytope of the
    convex Minkowski difference ``M = conv(A) - conv(B)`` via vertex support queries until the
    primal-dual gap certifies optimality. Returns ``None`` for unsupported, degenerate, or non-convergent geometry.
    """
    ngeom = int(model.ngeom)
    ga, gb = int(geom_a), int(geom_b)
    if not (0 <= ga < ngeom and 0 <= gb < ngeom):
        return None
    if not _is_supported_mesh_polytope_pair(model, ga, gb):
        return None

    a = _polytope_world_vertices(model, data, ga)
    b = _polytope_world_vertices(model, data, gb)
    if a is None or b is None:
        return None

    span_a = float(np.max(np.ptp(a, axis=0)))
    span_b = float(np.max(np.ptp(b, axis=0)))
    poly_scale = max(span_a, span_b)
    if not math.isfinite(poly_scale):
        return None
    if poly_scale <= 0.0:
        pa_w, pb_w = a[0].copy(), b[0].copy()
        d0 = float(np.linalg.norm(pa_w - pb_w))
        return (d0, pa_w, pb_w) if math.isfinite(d0) else None

    inv_poly = 1.0 / poly_scale
    mean_a = np.mean(a, axis=0)
    mean_b = np.mean(b, axis=0)
    a_centered = a - mean_a
    b_centered = b - mean_b
    q_origin = (mean_b - mean_a) * inv_poly
    if not bool(np.all(np.isfinite(q_origin))):
        return None

    def support(direction: np.ndarray) -> tuple[int, int]:
        return int(np.argmax(a_centered @ direction)), int(np.argmin(b_centered @ direction))

    def unit_diff(pair: tuple[int, int]) -> np.ndarray:
        return (a_centered[pair[0]] - b_centered[pair[1]]) * inv_poly

    # Deterministic 3D affine-expansion simplex seed in intrinsic unit-polytope coordinates
    # (survives rotated/diagonal meshes AND arbitrarily large separation-to-size ratios).
    axes = np.eye(3, dtype=np.float64)
    best_seg: tuple[float, tuple[int, int], tuple[int, int]] | None = None
    for ax in axes:
        pa = support(ax)
        pb = support(-ax)
        seg_len = float(np.linalg.norm(unit_diff(pa) - unit_diff(pb)))
        if best_seg is None or seg_len > best_seg[0]:
            best_seg = (seg_len, pa, pb)
    assert best_seg is not None
    seg_len = best_seg[0]
    if seg_len <= _ORIGIN_ON_FACET_TOL:
        p0 = best_seg[1]
        pa_w, pb_w = a[p0[0]].copy(), b[p0[1]].copy()
        return float(np.linalg.norm(pa_w - pb_w)), pa_w, pb_w

    p0, p1 = best_seg[1], best_seg[2]
    v0, v1 = unit_diff(p0), unit_diff(p1)
    e1 = (v1 - v0) / seg_len
    least_axis = axes[int(np.argmin(np.abs(e1)))]
    b1 = np.cross(e1, least_axis)
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm <= _ORIGIN_ON_FACET_TOL:
        return None
    b1 /= b1_norm
    b2 = np.cross(e1, b1)

    best_tri: tuple[float, tuple[int, int], np.ndarray] | None = None
    for d_perp in (b1, -b1, b2, -b2):
        pc = support(d_perp)
        rel = unit_diff(pc) - v0
        perp = rel - float(np.dot(rel, e1)) * e1
        h = float(np.linalg.norm(perp))
        if best_tri is None or h > best_tri[0]:
            best_tri = (h, pc, perp)
    assert best_tri is not None
    if best_tri[0] <= _ORIGIN_ON_FACET_TOL * seg_len:
        return None
    p2 = best_tri[1]
    e2 = best_tri[2] / best_tri[0]

    n_tri = np.cross(e1, e2)
    n_tri_norm = float(np.linalg.norm(n_tri))
    if n_tri_norm <= _ORIGIN_ON_FACET_TOL:
        return None
    n_tri /= n_tri_norm

    p3_pos = support(n_tri)
    p3_neg = support(-n_tri)
    h_pos = abs(float(np.dot(unit_diff(p3_pos) - v0, n_tri)))
    h_neg = abs(float(np.dot(unit_diff(p3_neg) - v0, n_tri)))
    if max(h_pos, h_neg) <= _ORIGIN_ON_FACET_TOL * seg_len:
        return None
    p3 = p3_pos if h_pos >= h_neg else p3_neg

    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def _add(pair: tuple[int, int]) -> None:
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)

    for seed in (p0, p1, p2, p3, p3_pos, p3_neg):
        _add(seed)
    for ax in axes:
        _add(support(ax))
        _add(support(-ax))

    for _ in range(_MAX_POLYTOPE_ITERS):
        ia = np.fromiter((p[0] for p in pairs), dtype=np.intp, count=len(pairs))
        ib = np.fromiter((p[1] for p in pairs), dtype=np.intp, count=len(pairs))
        diff = (a_centered[ia] - b_centered[ib]) * inv_poly
        try:
            hull = ConvexHull(diff)
        except QhullError:
            return None

        pts, lengths = _point_to_triangles_closest_and_dist(q_origin, diff[hull.simplices])
        k = int(np.argmin(lengths))
        dist_k = float(lengths[k])
        inside = float(np.max(hull.equations[:, :3] @ q_origin + hull.equations[:, 3])) <= 0.0

        if dist_k <= _ORIGIN_ON_FACET_TOL:
            signed = 0.0
            n = np.asarray(hull.equations[k, :3], dtype=np.float64)
        elif inside:
            signed = -dist_k
            n = np.asarray(hull.equations[k, :3], dtype=np.float64)
        else:
            signed = dist_k
            n = (q_origin - pts[k]) / dist_k

        n_norm = float(np.linalg.norm(n))
        if not math.isfinite(n_norm) or n_norm <= _ORIGIN_ON_FACET_TOL:
            return None
        n = n / n_norm

        cand_pair = support(n)
        s_val = float(np.dot(unit_diff(cand_pair), n))
        gap = s_val - float(np.dot(pts[k], n))
        if gap <= _NORMALIZED_DUALITY_TOL * max(1.0, dist_k):
            face = hull.simplices[k]
            tri = diff[face]
            uv, _, _, _ = np.linalg.lstsq((tri[1:] - tri[0]).T, pts[k] - tri[0], rcond=None)
            w = np.array([1.0 - float(uv[0]) - float(uv[1]), float(uv[0]), float(uv[1])], dtype=np.float64)
            if (
                not bool(np.all(np.isfinite(w)))
                or float(np.min(w)) < -_BARYCENTRIC_TOL
                or float(np.max(w)) > 1.0 + _BARYCENTRIC_TOL
                or float(np.linalg.norm(w @ tri - pts[k])) > _BARYCENTRIC_TOL
            ):
                return None
            w = np.clip(w, 0.0, 1.0)
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                return None
            w /= w_sum
            p_a = w @ a[ia[face]]
            p_b = w @ b[ib[face]]
            signed_m = float(signed * poly_scale)
            world_span = max(poly_scale, abs(signed_m))
            if abs(float(np.linalg.norm(p_a - p_b)) - abs(signed_m)) > max(
                _WITNESS_ABS_TOL_M, _WITNESS_REL_TOL * world_span
            ):
                return None
            return signed_m, p_a, p_b

        if cand_pair in seen:
            return None
        _add(cand_pair)

    return None


__all__ = [
    "_point_to_triangles_closest_and_dist",
    "is_inconsistent_mesh_witness",
    "recover_convex_mesh_pair_witness",
]
