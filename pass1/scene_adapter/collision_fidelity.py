"""White-box geometric collision fidelity audit and exact-weld high-fidelity escalation.

Design principles (first-principles, zero task/object hardcoding):
1. **Zero-displacement exact seam welding** (adapted from RoDex ``collision_source``):
   Merges only bitwise-coincident duplicate vertices (UV/normal export seams) and asserts
   ``np.array_equal(welded_triangles, raw_triangles)`` — never moves a single source vertex.
2. **Strict watertight 2-manifold check** before allowing ``preprocess_mode='off'``:
   Requires non-degenerate triangles, no duplicate faces, closed oriented 2-manifold edges
   (each undirected edge shared by exactly 2 oppositely directed half-edges), vertex-manifold
   single fan per vertex (rejects pinch-vertex pseudo-watertight meshes), and positive signed
   volume.
3. **Pure NumPy/SciPy exterior hull bloat measurement** (zero ``trimesh``/``rtree``/CUDA):
   - Dense triangle surface sampling on every convex hull (vertices + edge midpoints +
     centroids + adaptive interior barycentric grids) so large cavity-bridging faces are
     never missed.
   - Interior cut-plane filtering via half-space containment in sibling convex hulls
     (``A_j x + b_j <= 0``) PLUS 3-ray parity source-interior filtering when the source mesh
     is strictly watertight — eliminating false bloat on multi-hull cuts of solid bodies.
   - Exact point-to-triangle distance with circumradius bucketing + ``cKDTree`` pruning —
     eliminating false positives on large planar CAD triangles.
4. **Contract-derived bloat budget**:
   Default escalation trigger is ``0.5 * object_penetration_tolerance_m`` (derived directly
   from the deployed non-hand object-object penetration bound so two bodies' combined hull
   bloat cannot exhaust the penetration budget). Opt-in via explicit public config so default
   unconfigured paths keep identical cache keys and behavior.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree


DEFAULT_OBJECT_PENETRATION_BOUND_M: float = 0.005
# Empirically calibrated via paired CoACD ablation on reconstructed watertight meshes:
# threshold=0.02, max_convex_hull=96 vs 0.01/128 cuts jar_0 hifi from 346.5s -> 33.1s (10.5x) while
# reducing max_bloat 5.93mm -> 3.24mm (-45%) & p99 2.62mm -> 1.80mm (-31%), and cuts mug_0 hifi
# from 40.4s -> 21.3s (1.9x) with identical max_bloat (2.57mm vs 2.61mm) and lower p99 (1.02mm vs 1.05mm).
DEFAULT_HIFI_THRESHOLD: float = 0.02
DEFAULT_HIFI_MAX_CONVEX_HULL: int = 96
DEFAULT_HIFI_MAX_CH_VERTEX: int = 256
DEFAULT_HIFI_PREPROCESS_RESOLUTION: int = 200
DEFAULT_DIRECT_COACD_RESOLUTION: int = 2000
DEFAULT_DIRECT_COACD_MCTS_NODES: int = 20
DEFAULT_DIRECT_COACD_MCTS_ITERATIONS: int = 150
DEFAULT_DIRECT_COACD_MCTS_MAX_DEPTH: int = 3
DEFAULT_DIRECT_COACD_SEED: int = 1

_MIN_FACE_AREA_M2: float = 1e-14
_RAY_DIRECTIONS: tuple[tuple[float, float, float], ...] = (
    (0.8732154912, 0.3418927105, 0.3475688021),
    (-0.2941837126, 0.8927164203, 0.3413405192),
    (0.3812946105, -0.4173829140, 0.8248673419),
)


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_obj_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load OBJ vertices and triangulated 0-based face indices with zero vertex modification."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx: list[int] = []
                for tok in toks:
                    raw = int(tok.split("/")[0])
                    idx.append(raw - 1 if raw > 0 else len(verts) + raw)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    if not verts:
        raise ValueError(f"OBJ mesh has zero vertices: {path}")
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64).reshape(-1, 3) if faces else np.empty((0, 3), dtype=np.int64)
    if not np.isfinite(v_arr).all():
        raise ValueError(f"OBJ mesh contains non-finite vertices: {path}")
    return v_arr, f_arr


def _check_vertex_manifold(faces: np.ndarray, n_verts: int) -> bool:
    """Verify every referenced vertex has a single connected edge-sharing face fan (no pinch vertices)."""
    if len(faces) == 0:
        return False
    # Build incident face lists per vertex and verify fan cycle connectivity.
    incident: list[list[int]] = [[] for _ in range(n_verts)]
    for fi in range(len(faces)):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        incident[a].append(fi)
        incident[b].append(fi)
        incident[c].append(fi)

    for vi, flist in enumerate(incident):
        k = len(flist)
        if k == 0:
            continue
        if k < 3:
            return False
        # Around an oriented 2-manifold interior vertex, the opposite directed edges
        # (u -> w) of all incident faces must form ONE single closed cycle of length k.
        nxt: dict[int, int] = {}
        for fi in flist:
            a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            if a == vi:
                u, w = b, c
            elif b == vi:
                u, w = c, a
            else:
                u, w = a, b
            if u in nxt:
                return False
            nxt[u] = w
        if len(nxt) != k:
            return False
        start = next(iter(nxt))
        cur = start
        steps = 0
        while steps < k:
            cur = nxt.get(cur, -1)
            if cur < 0:
                return False
            steps += 1
            if cur == start:
                break
        if steps != k or cur != start:
            return False
    return True


def _segments_intersect_triangles(
    p0: np.ndarray,
    p1: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    t_eps: float = 1e-7,
    bary_eps: float = 1e-7,
) -> np.ndarray:
    """Vectorized Möller–Trumbore segment [p0, p1] vs triangle (a, b, c) strict intersection mask."""
    d = p1 - p0
    e1 = b - a
    e2 = c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    non_par = np.abs(det) > 1e-14
    out = np.zeros(len(p0), dtype=bool)
    if not np.any(non_par):
        return out
    idx = np.flatnonzero(non_par)
    inv_det = 1.0 / det[idx]
    s = p0[idx] - a[idx]
    u = np.einsum("ij,ij->i", s, h[idx]) * inv_det
    m_u = (u >= -bary_eps) & (u <= 1.0 + bary_eps)
    if not np.any(m_u):
        return out
    idx2 = idx[m_u]
    q = np.cross(s[m_u], e1[idx2])
    v = np.einsum("ij,ij->i", d[idx2], q) * inv_det[m_u]
    u2 = u[m_u]
    m_uv = (v >= -bary_eps) & ((u2 + v) <= 1.0 + bary_eps)
    if not np.any(m_uv):
        return out
    idx3 = idx2[m_uv]
    t = np.einsum("ij,ij->i", e2[idx3], q[m_uv]) * inv_det[m_u][m_uv]
    hit = (t >= t_eps) & (t <= 1.0 - t_eps)
    out[idx3[hit]] = True
    return out


def _coplanar_2d_tri_overlap(a2: np.ndarray, b2: np.ndarray, *, tol: float = 1e-9) -> bool:
    """Test whether two 2D triangles strictly overlap (interior or crossing edges)."""
    def _orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def _pt_in_tri_strict(pt: np.ndarray, tri: np.ndarray) -> bool:
        o0 = _orient(tri[0], tri[1], pt)
        o1 = _orient(tri[1], tri[2], pt)
        o2 = _orient(tri[2], tri[0], pt)
        return (o0 > tol and o1 > tol and o2 > tol) or (o0 < -tol and o1 < -tol and o2 < -tol)

    # Check strict segment crossings between all 3x3 edge pairs.
    for i in range(3):
        p0, p1 = a2[i], a2[(i + 1) % 3]
        for j in range(3):
            q0, q1 = b2[j], b2[(j + 1) % 3]
            o1 = _orient(p0, p1, q0)
            o2 = _orient(p0, p1, q1)
            o3 = _orient(q0, q1, p0)
            o4 = _orient(q0, q1, p1)
            if ((o1 > tol and o2 < -tol) or (o1 < -tol and o2 > tol)) and (
                (o3 > tol and o4 < -tol) or (o3 < -tol and o4 > tol)
            ):
                return True
    # Check vertices strictly inside opposite triangle (or centroid inside).
    for k in range(3):
        if _pt_in_tri_strict(a2[k], b2) or _pt_in_tri_strict(b2[k], a2):
            return True
    if _pt_in_tri_strict(a2.mean(axis=0), b2) or _pt_in_tri_strict(b2.mean(axis=0), a2):
        return True
    return False


def _has_self_intersections(vertices: np.ndarray, faces: np.ndarray) -> bool:
    """Pure-NumPy AABB sweep-and-prune triangle-triangle self-intersection test for closed manifolds."""
    n_tri = len(faces)
    if n_tri < 4:
        return False
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)

    # Sweep along axis of largest spread.
    spreads = np.ptp(tri_min, axis=0)
    ax = int(np.argmax(spreads))
    other = [k for k in range(3) if k != ax]
    o1, o2 = other[0], other[1]

    order = np.argsort(tri_min[:, ax], kind="mergesort")
    f_ord = faces[order]
    lo = tri_min[order]
    hi = tri_max[order]
    lo_ax = lo[:, ax]
    hi_ax = hi[:, ax]
    lo_o1, hi_o1 = lo[:, o1], hi[:, o1]
    lo_o2, hi_o2 = lo[:, o2], hi[:, o2]

    aabb_eps = 1e-9
    j_ends = np.searchsorted(lo_ax, hi_ax + aabb_eps, side="right")

    raw_n = np.cross(v1 - v0, v2 - v0)
    n_len = np.maximum(np.linalg.norm(raw_n, axis=1), 1e-18)
    n_ord = (raw_n / n_len[:, None])[order]
    v0_ord = v0[order]
    v1_ord = v1[order]
    v2_ord = v2[order]

    def _check_pair_batch(ia: np.ndarray, ib: np.ndarray) -> bool:
        if len(ia) == 0:
            return False
        fa = f_ord[ia]
        fb = f_ord[ib]
        # Count shared vertices between triangle A and triangle B.
        eq = fa[:, :, None] == fb[:, None, :]  # (P, 3, 3)
        n_shared = np.sum(eq, axis=(1, 2))
        keep = n_shared <= 1
        if not np.any(keep):
            return False
        ia = ia[keep]
        ib = ib[keep]
        fa = fa[keep]
        fb = fb[keep]
        n_shared = n_shared[keep]
        eq = eq[keep]

        # Fast separating-plane rejection (eliminates >98% of AABB-overlapping pairs).
        a0, a1, a2 = v0_ord[ia], v1_ord[ia], v2_ord[ia]
        b0, b1, b2 = v0_ord[ib], v1_ord[ib], v2_ord[ib]
        na, nb = n_ord[ia], n_ord[ib]

        da0 = np.einsum("ij,ij->i", a0 - b0, nb)
        da1 = np.einsum("ij,ij->i", a1 - b0, nb)
        da2 = np.einsum("ij,ij->i", a2 - b0, nb)
        plane_eps = 1e-9
        sep_a = ((da0 > plane_eps) & (da1 > plane_eps) & (da2 > plane_eps)) | (
            (da0 < -plane_eps) & (da1 < -plane_eps) & (da2 < -plane_eps)
        )
        db0 = np.einsum("ij,ij->i", b0 - a0, na)
        db1 = np.einsum("ij,ij->i", b1 - a0, na)
        db2 = np.einsum("ij,ij->i", b2 - a0, na)
        sep_b = ((db0 > plane_eps) & (db1 > plane_eps) & (db2 > plane_eps)) | (
            (db0 < -plane_eps) & (db1 < -plane_eps) & (db2 < -plane_eps)
        )
        cand = ~(sep_a | sep_b)
        if not np.any(cand):
            return False

        ia, ib = ia[cand], ib[cand]
        fa, fb = fa[cand], fb[cand]
        n_shared, eq = n_shared[cand], eq[cand]
        a0, a1, a2 = a0[cand], a1[cand], a2[cand]
        b0, b1, b2 = b0[cand], b1[cand], b2[cand]
        na, nb = na[cand], nb[cand]
        da0, da1, da2 = da0[cand], da1[cand], da2[cand]
        db0, db1, db2 = db0[cand], db1[cand], db2[cand]

        # 1. Disjoint pairs (0 shared vertices): test 3 edges of A vs B, 3 edges of B vs A, and coplanar overlap.
        m0 = n_shared == 0
        if np.any(m0):
            copl0 = (
                (np.abs(da0[m0]) <= plane_eps)
                & (np.abs(da1[m0]) <= plane_eps)
                & (np.abs(da2[m0]) <= plane_eps)
                & (np.abs(db0[m0]) <= plane_eps)
                & (np.abs(db1[m0]) <= plane_eps)
                & (np.abs(db2[m0]) <= plane_eps)
            )
            a0_0, a1_0, a2_0 = a0[m0], a1[m0], a2[m0]
            b0_0, b1_0, b2_0 = b0[m0], b1[m0], b2[m0]
            non_copl = ~copl0
            if np.any(non_copl):
                aa0, aa1, aa2 = a0_0[non_copl], a1_0[non_copl], a2_0[non_copl]
                bb0, bb1, bb2 = b0_0[non_copl], b1_0[non_copl], b2_0[non_copl]
                # Disjoint triangles: allow endpoint touching (t_eps=-1e-9) because they share 0 vertices!
                if (
                    np.any(_segments_intersect_triangles(aa0, aa1, bb0, bb1, bb2, t_eps=-1e-9, bary_eps=1e-9))
                    or np.any(_segments_intersect_triangles(aa1, aa2, bb0, bb1, bb2, t_eps=-1e-9, bary_eps=1e-9))
                    or np.any(_segments_intersect_triangles(aa2, aa0, bb0, bb1, bb2, t_eps=-1e-9, bary_eps=1e-9))
                    or np.any(_segments_intersect_triangles(bb0, bb1, aa0, aa1, aa2, t_eps=-1e-9, bary_eps=1e-9))
                    or np.any(_segments_intersect_triangles(bb1, bb2, aa0, aa1, aa2, t_eps=-1e-9, bary_eps=1e-9))
                    or np.any(_segments_intersect_triangles(bb2, bb0, aa0, aa1, aa2, t_eps=-1e-9, bary_eps=1e-9))
                ):
                    return True
            if np.any(copl0):
                na_c = na[m0][copl0]
                for ci in range(int(np.sum(copl0))):
                    drop = int(np.argmax(np.abs(na_c[ci])))
                    keep2 = [k for k in range(3) if k != drop]
                    ta2 = np.stack([a0_0[copl0][ci][keep2], a1_0[copl0][ci][keep2], a2_0[copl0][ci][keep2]], axis=0)
                    tb2 = np.stack([b0_0[copl0][ci][keep2], b1_0[copl0][ci][keep2], b2_0[copl0][ci][keep2]], axis=0)
                    if _coplanar_2d_tri_overlap(ta2, tb2):
                        return True

        # 2. Single-shared-vertex pairs: opposite edge of A pierces B, opposite edge of B pierces A,
        #    or coplanar overlap beyond the shared vertex (P2-A5).
        m1 = n_shared == 1
        if np.any(m1):
            idx1 = np.flatnonzero(m1)
            a_pts = np.stack([a0[idx1], a1[idx1], a2[idx1]], axis=1)  # (M, 3, 3)
            b_pts = np.stack([b0[idx1], b1[idx1], b2[idx1]], axis=1)
            eq1 = eq[idx1]  # (M, 3, 3)
            sh_a = np.argmax(np.any(eq1, axis=2), axis=1)
            sh_b = np.argmax(np.any(eq1, axis=1), axis=1)
            opp_a0 = a_pts[np.arange(len(idx1)), (sh_a + 1) % 3]
            opp_a1 = a_pts[np.arange(len(idx1)), (sh_a + 2) % 3]
            opp_b0 = b_pts[np.arange(len(idx1)), (sh_b + 1) % 3]
            opp_b1 = b_pts[np.arange(len(idx1)), (sh_b + 2) % 3]
            if (
                np.any(_segments_intersect_triangles(opp_a0, opp_a1, b_pts[:, 0], b_pts[:, 1], b_pts[:, 2], t_eps=-1e-9, bary_eps=1e-9))
                or np.any(_segments_intersect_triangles(opp_b0, opp_b1, a_pts[:, 0], a_pts[:, 1], a_pts[:, 2], t_eps=-1e-9, bary_eps=1e-9))
            ):
                return True
            copl1 = (
                (np.abs(da0[idx1]) <= plane_eps)
                & (np.abs(da1[idx1]) <= plane_eps)
                & (np.abs(da2[idx1]) <= plane_eps)
                & (np.abs(db0[idx1]) <= plane_eps)
                & (np.abs(db1[idx1]) <= plane_eps)
                & (np.abs(db2[idx1]) <= plane_eps)
            )
            if np.any(copl1):
                na_c1 = na[idx1][copl1]
                a_c1 = a_pts[copl1]
                b_c1 = b_pts[copl1]
                for ci in range(int(np.sum(copl1))):
                    drop = int(np.argmax(np.abs(na_c1[ci])))
                    keep2 = [k for k in range(3) if k != drop]
                    if _coplanar_2d_tri_overlap(a_c1[ci][:, keep2], b_c1[ci][:, keep2]):
                        return True
        return False

    buf_a: list[np.ndarray] = []
    buf_b: list[np.ndarray] = []
    buf_n = 0
    batch_limit = 16384
    for i in range(n_tri - 1):
        je = int(j_ends[i])
        if je <= i + 1:
            continue
        sl = slice(i + 1, je)
        ov = (
            (lo_o1[sl] <= hi_o1[i] + aabb_eps)
            & (hi_o1[sl] >= lo_o1[i] - aabb_eps)
            & (lo_o2[sl] <= hi_o2[i] + aabb_eps)
            & (hi_o2[sl] >= lo_o2[i] - aabb_eps)
        )
        if not np.any(ov):
            continue
        js = np.flatnonzero(ov) + (i + 1)
        buf_a.append(np.full(len(js), i, dtype=np.int64))
        buf_b.append(js)
        buf_n += len(js)
        if buf_n >= batch_limit:
            if _check_pair_batch(np.concatenate(buf_a), np.concatenate(buf_b)):
                return True
            buf_a.clear()
            buf_b.clear()
            buf_n = 0

    if buf_n > 0:
        if _check_pair_batch(np.concatenate(buf_a), np.concatenate(buf_b)):
            return True
    return False


def exact_weld_and_validate_manifold(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Weld only bitwise-identical duplicate vertices (zero geometry change) and audit strict manifoldness.

    Raises ``ValueError`` if welding ever alters a single triangle coordinate.
    """
    v_raw = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f_raw = np.asarray(faces, dtype=np.int64).reshape(-1, 3) if len(faces) else np.empty((0, 3), dtype=np.int64)
    if len(v_raw) == 0 or not np.isfinite(v_raw).all():
        raise ValueError("Source mesh vertices must be non-empty and finite")
    if len(f_raw) == 0:
        return v_raw.copy(), f_raw.copy(), {
            "welded": False,
            "raw_vertices": int(len(v_raw)),
            "welded_vertices": int(len(v_raw)),
            "raw_faces": 0,
            "retained_faces": 0,
            "degenerate_faces": 0,
            "duplicate_faces": 0,
            "edge_watertight": False,
            "vertex_manifold": False,
            "self_intersecting": False,
            "signed_volume_m3": 0.0,
            "strict_watertight_manifold": False,
            "source_triangles_bitwise_identical": True,
        }

    # Exact duplicate coordinate weld: normalize -0.0 to +0.0 without rounding or shifting coordinates.
    v_clean = v_raw.copy()
    v_clean[v_clean == 0.0] = 0.0
    uniq_v, inv = np.unique(v_clean, axis=0, return_inverse=True)
    f_weld = inv[f_raw]

    # Assert zero triangle displacement (bitwise identical coordinates for every face).
    raw_tris = v_clean[f_raw]
    weld_tris = uniq_v[f_weld]
    if not np.array_equal(raw_tris, weld_tris):
        raise ValueError("Exact duplicate vertex weld altered source triangle coordinates")

    v0 = uniq_v[f_weld[:, 0]]
    v1 = uniq_v[f_weld[:, 1]]
    v2 = uniq_v[f_weld[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    non_degen = (
        (f_weld[:, 0] != f_weld[:, 1])
        & (f_weld[:, 1] != f_weld[:, 2])
        & (f_weld[:, 2] != f_weld[:, 0])
        & np.isfinite(areas)
        & (areas > _MIN_FACE_AREA_M2)
    )
    n_degen = int(len(f_weld) - int(np.sum(non_degen)))
    f_valid = f_weld[non_degen]

    # Detect duplicate triangles (undirected vertex triples).
    if len(f_valid) > 0:
        tri_keys = np.sort(f_valid, axis=1)
        uniq_tris = np.unique(tri_keys, axis=0)
        n_dup_faces = int(len(f_valid) - len(uniq_tris))
    else:
        n_dup_faces = 0

    signed_vol = 0.0
    edge_watertight = False
    vertex_manifold = False
    if len(f_valid) >= 4:
        sv0 = uniq_v[f_valid[:, 0]]
        sv1 = uniq_v[f_valid[:, 1]]
        sv2 = uniq_v[f_valid[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", sv0, np.cross(sv1, sv2))) / 6.0)
        edges = np.concatenate([f_valid[:, [0, 1]], f_valid[:, [1, 2]], f_valid[:, [2, 0]]], axis=0)
        undir = np.sort(edges, axis=1)
        uniq_e, e_inv, counts = np.unique(undir, axis=0, return_inverse=True, return_counts=True)
        if len(uniq_e) > 0 and bool(np.all(counts == 2)):
            forward = edges[:, 0] < edges[:, 1]
            fwd_sum = np.bincount(e_inv, weights=forward.astype(np.int64), minlength=len(uniq_e))
            edge_watertight = bool(np.all(fwd_sum == 1))
        if edge_watertight and n_dup_faces == 0:
            vertex_manifold = _check_vertex_manifold(f_valid, len(uniq_v))

    self_intersecting = False
    topo_ok = bool(
        edge_watertight
        and vertex_manifold
        and n_degen == 0
        and n_dup_faces == 0
        and math.isfinite(signed_vol)
        and signed_vol > 1e-12
    )
    if topo_ok:
        self_intersecting = _has_self_intersections(uniq_v, f_valid)
    strict_ok = bool(topo_ok and not self_intersecting)
    report = {
        "welded": bool(len(uniq_v) != len(v_raw)),
        "raw_vertices": int(len(v_raw)),
        "welded_vertices": int(len(uniq_v)),
        "raw_faces": int(len(f_raw)),
        "retained_faces": int(len(f_valid)),
        "degenerate_faces": int(n_degen),
        "duplicate_faces": int(n_dup_faces),
        "edge_watertight": bool(edge_watertight),
        "vertex_manifold": bool(vertex_manifold),
        "self_intersecting": bool(self_intersecting),
        "signed_volume_m3": float(signed_vol),
        "strict_watertight_manifold": strict_ok,
        "source_triangles_bitwise_identical": True,
    }
    return uniq_v, f_weld, report


def _point_to_triangles_dist_sq(points: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance from M points to K triangles (broadcasted M x K)."""
    # Ericson Real-Time Collision Detection Section 5.1.5 vectorized over (M, K).
    # points: (M, 1, 3), v0/v1/v2: (1, K, 3)
    p = points[:, None, :]
    a = v0[None, :, :]
    b = v1[None, :, :]
    c = v2[None, :, :]

    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("ijk,ijk->ij", ab, ap)
    d2 = np.einsum("ijk,ijk->ij", ac, ap)

    bp = p - b
    d3 = np.einsum("ijk,ijk->ij", ab, bp)
    d4 = np.einsum("ijk,ijk->ij", ac, bp)

    cp = p - c
    d5 = np.einsum("ijk,ijk->ij", ab, cp)
    d6 = np.einsum("ijk,ijk->ij", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior barycentric projection.
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-24, denom, 1.0)
    v_int = vb / safe_denom
    w_int = vc / safe_denom
    closest = a + ab * v_int[:, :, None] + ac * w_int[:, :, None]

    # Region 6: edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        den = (d4 - d3) + (d5 - d6)
        w = np.where(np.abs(den) > 1e-24, (d4 - d3) / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
        cand = b + (c - b) * w[:, :, None]
        closest = np.where(m_bc[:, :, None], cand, closest)

    # Region 5: edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        den = d2 - d6
        w = np.where(np.abs(den) > 1e-24, d2 / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
        cand = a + ac * w[:, :, None]
        closest = np.where(m_ac[:, :, None], cand, closest)

    # Region 4: edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        den = d1 - d3
        v = np.where(np.abs(den) > 1e-24, d1 / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
        cand = a + ab * v[:, :, None]
        closest = np.where(m_ab[:, :, None], cand, closest)

    # Region 3: vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(m_c):
        closest = np.where(m_c[:, :, None], c, closest)

    # Region 2: vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(m_b):
        closest = np.where(m_b[:, :, None], b, closest)

    # Region 1: vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m_a):
        closest = np.where(m_a[:, :, None], a, closest)

    diff = p - closest
    return np.einsum("ijk,ijk->ij", diff, diff)


def _exact_points_to_mesh_distance(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Exact unsigned Euclidean distance from every point to the triangle mesh surface.

    Splits source triangles into fine (<= P95 radius) and coarse (> P95 radius) buckets so
    large planar CAD walls cannot produce false positives or defeat KD-tree pruning.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    valid = np.isfinite(areas) & (areas > _MIN_FACE_AREA_M2)
    if not np.any(valid):
        raise ValueError("Source mesh has no non-degenerate triangles for surface distance audit")
    v0, v1, v2 = v0[valid], v1[valid], v2[valid]
    n_tri = len(v0)

    # Small mesh fast path: direct batched exact point-to-triangle.
    if n_tri <= 256:
        out = np.empty(len(pts), dtype=np.float64)
        bs = 256
        for s in range(0, len(pts), bs):
            e = min(len(pts), s + bs)
            out[s:e] = np.sqrt(np.maximum(0.0, np.min(_point_to_triangles_dist_sq(pts[s:e], v0, v1, v2), axis=1)))
        return out

    centroids = (v0 + v1 + v2) / 3.0
    radii = np.maximum(
        np.linalg.norm(v0 - centroids, axis=1),
        np.maximum(np.linalg.norm(v1 - centroids, axis=1), np.linalg.norm(v2 - centroids, axis=1)),
    )
    r_cut = float(np.quantile(radii, 0.95))
    coarse_idx = np.flatnonzero(radii > r_cut)
    fine_idx = np.flatnonzero(radii <= r_cut)

    # Tight initial upper bound from nearest triangle vertices + full coarse triangle check.
    used_verts = v[np.unique(f[valid])]
    vert_tree = cKDTree(used_verts)
    ub_dist, _ = vert_tree.query(pts, k=1)
    ub_sq = np.asarray(ub_dist, dtype=np.float64) ** 2

    if len(coarse_idx) > 0:
        cv0, cv1, cv2 = v0[coarse_idx], v1[coarse_idx], v2[coarse_idx]
        # Evaluate coarse triangles in chunks to cap peak memory.
        for s in range(0, len(pts), 128):
            e = min(len(pts), s + 128)
            for ts in range(0, len(coarse_idx), 512):
                te = min(len(coarse_idx), ts + 512)
                dsq = _point_to_triangles_dist_sq(pts[s:e], cv0[ts:te], cv1[ts:te], cv2[ts:te])
                ub_sq[s:e] = np.minimum(ub_sq[s:e], np.min(dsq, axis=1))

    if len(fine_idx) == 0:
        return np.sqrt(np.maximum(0.0, ub_sq))

    fv0, fv1, fv2 = v0[fine_idx], v1[fine_idx], v2[fine_idx]
    f_cent = centroids[fine_idx]
    f_rmax = float(np.max(radii[fine_idx]))
    fine_tree = cKDTree(f_cent)

    # First tighten upper bound with k=8 nearest fine triangle centroids.
    k_seed = min(8, len(fine_idx))
    _, seed_nn = fine_tree.query(pts, k=k_seed)
    seed_nn = np.asarray(seed_nn, dtype=np.int64).reshape(len(pts), k_seed)
    for j in range(k_seed):
        idx_j = seed_nn[:, j]
        # Vectorized 1-to-1 point-triangle distance for seed_nn column j
        # Compute via per-chunk broadcast or exact 1-to-1 formula:
        a = fv0[idx_j]
        b = fv1[idx_j]
        c = fv2[idx_j]
        dsq_j = _point_to_triangles_dist_sq_paired(pts, a, b, c)
        ub_sq = np.minimum(ub_sq, dsq_j)

    ub = np.sqrt(np.maximum(0.0, ub_sq))
    # Query exact candidate ball r = ub[i] + f_rmax for every point.
    for i in range(len(pts)):
        rad = float(ub[i]) + f_rmax + 1e-12
        cand = fine_tree.query_ball_point(pts[i], r=rad)
        if not cand:
            continue
        c_arr = np.asarray(cand, dtype=np.int64)
        dsq = _point_to_triangles_dist_sq(pts[i : i + 1], fv0[c_arr], fv1[c_arr], fv2[c_arr])
        mval = float(np.min(dsq))
        if mval < ub_sq[i]:
            ub_sq[i] = mval
    return np.sqrt(np.maximum(0.0, ub_sq))


def _point_to_triangles_dist_sq_paired(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact squared distance between point i and triangle i for N pairs."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-24, denom, 1.0)
    v_int = vb / safe_denom
    w_int = vc / safe_denom
    closest = a + ab * v_int[:, None] + ac * w_int[:, None]

    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        den = (d4 - d3) + (d5 - d6)
        w = np.where(np.abs(den) > 1e-24, (d4 - d3) / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
        closest = np.where(m_bc[:, None], b + (c - b) * w[:, None], closest)

    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        den = d2 - d6
        w = np.where(np.abs(den) > 1e-24, d2 / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
        closest = np.where(m_ac[:, None], a + ac * w[:, None], closest)

    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        den = d1 - d3
        v = np.where(np.abs(den) > 1e-24, d1 / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
        closest = np.where(m_ab[:, None], a + ab * v[:, None], closest)

    m_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(m_c):
        closest = np.where(m_c[:, None], c, closest)
    m_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(m_b):
        closest = np.where(m_b[:, None], b, closest)
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m_a):
        closest = np.where(m_a[:, None], a, closest)

    diff = p - closest
    return np.einsum("ij,ij->i", diff, diff)


def _points_inside_closed_mesh_3ray(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Return boolean mask of points strictly inside a closed oriented mesh (3-ray unanimous agreement)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    # Broad-phase AABB per mesh.
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    in_box = np.all((pts >= lo - 1e-9) & (pts <= hi + 1e-9), axis=1)
    result = np.zeros(len(pts), dtype=bool)
    idx_cand = np.flatnonzero(in_box)
    if len(idx_cand) == 0:
        return result

    cand_pts = pts[idx_cand]
    all_inside = np.ones(len(cand_pts), dtype=bool)

    for rdir in _RAY_DIRECTIONS:
        d_vec = np.asarray(rdir, dtype=np.float64)
        d_vec /= np.linalg.norm(d_vec)
        # Möller–Trumbore ray-triangle intersection, chunked over points to keep memory tight.
        h = np.cross(d_vec[None, :], e2)  # (K, 3)
        a = np.einsum("ij,ij->i", e1, h)  # (K,)
        non_par = np.abs(a) > 1e-14
        if not np.any(non_par):
            all_inside[:] = False
            break
        v0_p = v0[non_par]
        e1_p = e1[non_par]
        e2_p = e2[non_par]
        h_p = h[non_par]
        inv_a = 1.0 / a[non_par]

        # Precompute 2D projection bounds perpendicular to ray to skip disjoint triangles quickly.
        hits_count = np.zeros(len(cand_pts), dtype=np.int64)
        p_chunk = 64
        t_chunk = 2048
        for ps in range(0, len(cand_pts), p_chunk):
            pe = min(len(cand_pts), ps + p_chunk)
            P = cand_pts[ps:pe]  # (Mp, 3)
            c_sub = np.zeros(pe - ps, dtype=np.int64)
            for ts in range(0, len(v0_p), t_chunk):
                te = min(len(v0_p), ts + t_chunk)
                s = P[:, None, :] - v0_p[None, ts:te, :]  # (Mp, Kt, 3)
                u = np.einsum("ijk,jk->ij", s, h_p[ts:te]) * inv_a[None, ts:te]
                m_u = (u >= 0.0) & (u <= 1.0)
                if not np.any(m_u):
                    continue
                q = np.cross(s, e1_p[None, ts:te, :])
                v_bar = np.einsum("ijk,k->ij", q, d_vec) * inv_a[None, ts:te]
                m_uv = m_u & (v_bar >= 0.0) & ((u + v_bar) <= 1.0)
                if not np.any(m_uv):
                    continue
                t_val = np.einsum("ijk,jk->ij", q, e2_p[ts:te]) * inv_a[None, ts:te]
                c_sub += np.sum(m_uv & (t_val > 1e-9), axis=1)
            hits_count[ps:pe] = c_sub
        all_inside &= (hits_count % 2) == 1
        if not np.any(all_inside):
            break

    result[idx_cand] = all_inside
    return result


def _sample_hull_surface(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    grid_step_m: float,
    max_points_for_hull: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample a convex hull surface (centroids + edge midpoints + adaptive face grids).

    Returns ``(points, outward_unit_normals)`` so sibling-hull interior cut-planes can be filtered.
    """
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(raw_n, axis=1)
    valid = np.isfinite(n_len) & (n_len > 1e-14)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    v0, v1, v2 = v0[valid], v1[valid], v2[valid]
    normals = raw_n[valid] / n_len[valid, None]

    # Ensure normals point outward from hull centroid.
    center = verts.mean(axis=0)
    face_cent = (v0 + v1 + v2) / 3.0
    flip = np.einsum("ij,ij->i", normals, face_cent - center[None, :]) < 0.0
    normals[flip] *= -1.0

    # Compute outward unit vertex normals (area-weighted average of incident outward face normals)
    # so sharp cone/needle tips and hull corners are ALWAYS explicitly sampled.
    f_valid = faces[valid]
    vert_n = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vert_n, f_valid[:, 0], normals * n_len[valid, None])
    np.add.at(vert_n, f_valid[:, 1], normals * n_len[valid, None])
    np.add.at(vert_n, f_valid[:, 2], normals * n_len[valid, None])
    vn_len = np.linalg.norm(vert_n, axis=1)
    fallback_dir = verts - center[None, :]
    fb_len = np.linalg.norm(fallback_dir, axis=1)
    vert_n_unit = np.where(
        vn_len[:, None] > 1e-14,
        vert_n / np.maximum(vn_len[:, None], 1e-14),
        fallback_dir / np.maximum(fb_len[:, None], 1e-14),
    )
    used_v_idx = np.unique(f_valid)
    hull_verts = verts[used_v_idx]
    hull_vnrms = vert_n_unit[used_v_idx]

    # Always include hull vertices + centroids + edge midpoints (never miss tips or bridging faces!).
    pts_list = [hull_verts, face_cent, 0.5 * (v0 + v1), 0.5 * (v1 + v2), 0.5 * (v2 + v0)]
    nrm_list = [hull_vnrms, normals, normals, normals, normals]

    # Subdivide large triangles with a regular barycentric grid based on longest edge / grid_step_m.
    edge_max = np.maximum(
        np.linalg.norm(v1 - v0, axis=1),
        np.maximum(np.linalg.norm(v2 - v1, axis=1), np.linalg.norm(v0 - v2, axis=1)),
    )
    large_idx = np.flatnonzero(edge_max > max(grid_step_m, 1e-4) * 1.5)
    for fi in large_idx:
        k = int(min(8, max(2, math.ceil(float(edge_max[fi]) / max(grid_step_m, 1e-4)))))
        a, b, c = v0[fi], v1[fi], v2[fi]
        ab = b - a
        ac = c - a
        grid_pts = []
        for i in range(1, k):
            for j in range(1, k - i):
                u = i / k
                w = j / k
                grid_pts.append(a + u * ab + w * ac)
        if grid_pts:
            gp = np.asarray(grid_pts, dtype=np.float64)
            pts_list.append(gp)
            nrm_list.append(np.repeat(normals[fi : fi + 1], len(gp), axis=0))

    pts = np.concatenate(pts_list, axis=0)
    nrms = np.concatenate(nrm_list, axis=0)
    if len(pts) > max_points_for_hull:
        # Preserve the extremal hull vertices farthest from centroid (up to half budget) so sharp
        # spikes/tips at ANY vertex index are never dropped when downsampling (P2-A6).
        n_keep_v = min(len(hull_verts), max(1, max_points_for_hull // 2))
        if n_keep_v < len(hull_verts):
            r_cent = np.linalg.norm(hull_verts - center[None, :], axis=1)
            v_sel = np.sort(np.argsort(-r_cent, kind="mergesort")[:n_keep_v])
        else:
            v_sel = np.arange(len(hull_verts))
        rem_budget = max_points_for_hull - len(v_sel)
        rest_n = len(pts) - len(hull_verts)
        if rem_budget > 0 and rest_n > 0:
            r_sel = len(hull_verts) + np.linspace(0, rest_n - 1, min(rem_budget, rest_n), dtype=int)
            sel = np.concatenate([v_sel, r_sel])
        else:
            sel = v_sel
        pts = pts[sel]
        nrms = nrms[sel]
    return pts, nrms


def _build_hull_halfspaces(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(A, b, bbox_min, bbox_max)`` where ``A x + b <= 0`` defines the convex hull."""
    if len(verts) < 4:
        return None
    try:
        ch = ConvexHull(verts)
    except QhullError:
        return None
    eq = np.asarray(ch.equations, dtype=np.float64)
    return eq[:, :3], eq[:, 3], verts.min(axis=0), verts.max(axis=0)


def measure_convex_union_bloat(
    raw_vertices: np.ndarray,
    raw_faces: np.ndarray,
    hull_meshes: Sequence[tuple[np.ndarray, np.ndarray] | str | Path],
    *,
    grid_step_m: float = 0.005,
    max_total_samples: int = 6144,
    seam_probe_eps_m: float = 1e-3,
) -> dict[str, Any]:
    """Measure exterior bloat (convex-union boundary deviation outside raw source surface).

    Eliminates two classic audit bugs:
    1. **Solid internal cut-plane false bloat**: excludes sample points whose outward-nudged
       probe ``p + eps * n`` lies inside any sibling convex hull, AND (when the source mesh
       is strictly watertight with positive signed volume) excludes remaining points that lie
       strictly inside the source solid.
    2. **Large planar CAD face false positives**: computes exact point-to-triangle distance
       instead of vertex-only KD-tree distance.
    """
    welded_v, welded_f, manifold_rep = exact_weld_and_validate_manifold(raw_vertices, raw_faces)
    raw_extents = welded_v.max(axis=0) - welded_v.min(axis=0)
    diag = float(np.linalg.norm(raw_extents))
    min_ext = float(np.min(raw_extents)) if np.all(raw_extents > 0) else diag
    eff_grid_step = min(float(grid_step_m), max(diag / 40.0, 1e-3)) if diag > 0 else float(grid_step_m)
    eff_eps = min(float(seam_probe_eps_m), max(0.05 * min_ext, 1e-5))

    parsed_hulls: list[tuple[np.ndarray, np.ndarray]] = []
    halfspaces: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = []
    for entry in hull_meshes:
        if isinstance(entry, (str, Path)):
            hv, hf = load_obj_mesh(entry)
        else:
            hv = np.asarray(entry[0], dtype=np.float64).reshape(-1, 3)
            hf = np.asarray(entry[1], dtype=np.int64).reshape(-1, 3)
        parsed_hulls.append((hv, hf))
        halfspaces.append(_build_hull_halfspaces(hv))

    if not parsed_hulls:
        raise ValueError("Cannot audit bloat of empty convex hull set")

    per_hull_cap = max(32, int(max_total_samples) // max(1, len(parsed_hulls)))
    all_pts_list: list[np.ndarray] = []
    all_nrm_list: list[np.ndarray] = []
    all_owner_list: list[np.ndarray] = []

    for hi, (hv, hf) in enumerate(parsed_hulls):
        if len(hf) == 0:
            continue
        hp, hn = _sample_hull_surface(hv, hf, grid_step_m=eff_grid_step, max_points_for_hull=per_hull_cap)
        if len(hp) == 0:
            continue
        all_pts_list.append(hp)
        all_nrm_list.append(hn)
        all_owner_list.append(np.full(len(hp), hi, dtype=np.int64))

    if not all_pts_list:
        raise ValueError("No valid triangles in convex hull set for bloat measurement")

    pts = np.concatenate(all_pts_list, axis=0)
    nrms = np.concatenate(all_nrm_list, axis=0)
    owners = np.concatenate(all_owner_list, axis=0)

    # Filter 1: skip interior cut-plane points whose outward nudge lands inside a sibling hull.
    probe_pts = pts + eff_eps * nrms
    exterior_mask = np.ones(len(pts), dtype=bool)
    if len(parsed_hulls) > 1:
        for hj, hs in enumerate(halfspaces):
            if hs is None:
                continue
            A, b, bmin, bmax = hs
            cand = exterior_mask & (owners != hj) & np.all(
                (probe_pts >= bmin - 1e-9) & (probe_pts <= bmax + 1e-9), axis=1
            )
            c_idx = np.flatnonzero(cand)
            if len(c_idx) == 0:
                continue
            signed = probe_pts[c_idx] @ A.T + b[None, :]
            inside_sibling = np.all(signed <= 1e-7, axis=1)
            exterior_mask[c_idx[inside_sibling]] = False

    n_seam_skipped = int(len(pts) - int(np.sum(exterior_mask)))
    ext_pts = pts[exterior_mask]
    if len(ext_pts) == 0:
        return {
            "max_bloat_m": 0.0,
            "p99_bloat_m": 0.0,
            "p95_bloat_m": 0.0,
            "hull_count": int(len(parsed_hulls)),
            "samples_total": int(len(pts)),
            "samples_evaluated": 0,
            "interior_seam_skipped": n_seam_skipped,
            "source_interior_skipped": 0,
            "source_strict_watertight": bool(manifold_rep["strict_watertight_manifold"]),
            "source_manifold": manifold_rep,
            "method": "exact_triangle_exterior_union_bloat_v1",
        }

    dists = _exact_points_to_mesh_distance(ext_pts, welded_v, welded_f)

    # Filter 2: when source is strictly closed watertight with positive volume, points strictly
    # inside the source solid are internal cut facets (not outward bloat into empty space).
    n_src_inside_skipped = 0
    if manifold_rep["strict_watertight_manifold"]:
        non_trivial = dists > 1e-5
        nt_idx = np.flatnonzero(non_trivial)
        if len(nt_idx) > 0:
            inside_src = _points_inside_closed_mesh_3ray(ext_pts[nt_idx], welded_v, welded_f)
            n_src_inside_skipped = int(np.sum(inside_src))
            if n_src_inside_skipped > 0:
                dists = dists.copy()
                dists[nt_idx[inside_src]] = 0.0

    max_b = float(np.max(dists)) if len(dists) else 0.0
    p99_b = float(np.quantile(dists, 0.99)) if len(dists) else 0.0
    p95_b = float(np.quantile(dists, 0.95)) if len(dists) else 0.0
    return {
        "max_bloat_m": max_b,
        "p99_bloat_m": p99_b,
        "p95_bloat_m": p95_b,
        "hull_count": int(len(parsed_hulls)),
        "samples_total": int(len(pts)),
        "samples_evaluated": int(len(ext_pts)),
        "interior_seam_skipped": n_seam_skipped,
        "source_interior_skipped": n_src_inside_skipped,
        "source_strict_watertight": bool(manifold_rep["strict_watertight_manifold"]),
        "source_manifold": manifold_rep,
        "method": "exact_triangle_exterior_union_bloat_v1",
    }


def resolve_fidelity_escalation_policy(
    collision_cfg: Mapping[str, Any] | None,
    *,
    document: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve explicit opt-in collision fidelity escalation policy, or ``None`` when disabled.

    Default bloat budget derives directly from half the deployed non-hand object-object
    penetration limit (``0.5 * object_penetration_limit_m``) so two interacting convex unions
    cannot exhaust the penetration gate solely through hull bloat.
    """
    if not isinstance(collision_cfg, Mapping):
        return None
    raw = collision_cfg.get("fidelity_escalation")
    if raw is None or raw is False:
        return None
    if raw is True:
        cfg: dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        if raw.get("enabled") is False:
            return None
        cfg = dict(raw)
    else:
        raise ValueError(f"collision.fidelity_escalation must be bool or object, got {type(raw).__name__}")

    # Derive contract-bound default bloat limit from deployed penetration limit.
    pen_limit = None
    basis = "explicit_config"
    if cfg.get("max_surface_bloat_m") is not None:
        max_bloat = float(cfg["max_surface_bloat_m"])
    else:
        doc = document if isinstance(document, Mapping) else {}
        ref_ref = doc.get("reference_refinement") if isinstance(doc.get("reference_refinement"), Mapping) else {}
        ref_cfg = doc.get("reference_config") if isinstance(doc.get("reference_config"), Mapping) else {}
        sim_cfg = ref_cfg.get("simulation") if isinstance(ref_cfg.get("simulation"), Mapping) else {}
        if ref_ref.get("object_penetration_tolerance_m") is not None:
            pen_limit = float(ref_ref["object_penetration_tolerance_m"])
            basis = "half_reference_refinement_object_penetration_tolerance_m"
        elif sim_cfg.get("max_penetration_m") is not None:
            pen_limit = float(sim_cfg["max_penetration_m"])
            basis = "half_reference_config_simulation_max_penetration_m"
        else:
            pen_limit = DEFAULT_OBJECT_PENETRATION_BOUND_M
            basis = "half_default_object_penetration_bound_5mm"
        max_bloat = 0.5 * pen_limit

    if not math.isfinite(max_bloat) or max_bloat <= 0.0:
        raise ValueError(f"Invalid max_surface_bloat_m: {max_bloat!r}")

    base_params = dict(collision_cfg.get("parameters") or {})
    hifi_raw = cfg.get("high_fidelity_parameters")
    hifi_params = dict(base_params)
    if isinstance(hifi_raw, Mapping):
        hifi_params.update(dict(hifi_raw))
    else:
        hifi_params["threshold"] = min(float(base_params.get("threshold", 0.05)), DEFAULT_HIFI_THRESHOLD)
        hifi_params["max_convex_hull"] = max(int(base_params.get("max_convex_hull", 48)), DEFAULT_HIFI_MAX_CONVEX_HULL)
        hifi_params["max_ch_vertex"] = max(int(base_params.get("max_ch_vertex", 256)), DEFAULT_HIFI_MAX_CH_VERTEX)
        hifi_params["preprocess_resolution"] = max(
            int(base_params.get("preprocess_resolution", 150)), DEFAULT_HIFI_PREPROCESS_RESOLUTION
        )

    use_direct_off = bool(cfg.get("use_exact_weld_off_when_strict_watertight", True))
    exact_seam_weld = bool(cfg.get("exact_seam_weld", True))
    direct_extra = {
        "resolution": int(cfg.get("direct_coacd_resolution", DEFAULT_DIRECT_COACD_RESOLUTION)),
        "mcts_nodes": int(cfg.get("direct_coacd_mcts_nodes", DEFAULT_DIRECT_COACD_MCTS_NODES)),
        "mcts_iterations": int(cfg.get("direct_coacd_mcts_iterations", DEFAULT_DIRECT_COACD_MCTS_ITERATIONS)),
        "mcts_max_depth": int(cfg.get("direct_coacd_mcts_max_depth", DEFAULT_DIRECT_COACD_MCTS_MAX_DEPTH)),
        "seed": int(cfg.get("direct_coacd_seed", DEFAULT_DIRECT_COACD_SEED)),
    }

    policy = {
        "schema": "pass1.collision_fidelity_escalation.v1",
        "enabled": True,
        "max_surface_bloat_m": float(max_bloat),
        "bloat_budget_basis": basis,
        "exact_seam_weld": exact_seam_weld,
        "use_exact_weld_off_when_strict_watertight": use_direct_off,
        "high_fidelity_parameters": hifi_params,
        "direct_coacd_extra": direct_extra,
    }
    policy["policy_sha256"] = _canonical_sha256(policy)
    return copy.deepcopy(policy)


__all__ = [
    "DEFAULT_HIFI_MAX_CH_VERTEX",
    "DEFAULT_HIFI_MAX_CONVEX_HULL",
    "DEFAULT_HIFI_PREPROCESS_RESOLUTION",
    "DEFAULT_HIFI_THRESHOLD",
    "DEFAULT_OBJECT_PENETRATION_BOUND_M",
    "exact_weld_and_validate_manifold",
    "load_obj_mesh",
    "measure_convex_union_bloat",
    "resolve_fidelity_escalation_policy",
]
