"""Zero-approximation exact convex component fast-path for CoACD decomposition.

Pluggable pure-geometry helper shared by ``coacd_worker.py`` (and thus identically by Stage 3,
Stage F, and Blender edit/split workflows via SSOT ``coacd_cache.py``).

Mathematical criterion (exact polyhedral convexity, zero approximation):
A mesh decomposes losslessly into its connected components ``C_1, ..., C_K`` if and only if:
  1. ``1 <= K <= max_convex_hull``;
  2. Every component ``C_i`` is a closed watertight manifold with consistent outward winding
     (``is_watertight``, ``is_winding_consistent``, ``signed_volume > 1e-11 m^3`` — strictly
     rejecting inward-facing hollow cavities and non-manifold sheets);
  3. Every component ``C_i`` is strictly convex under the exact half-space definition of a
     convex polyhedron: for every triangle face ``f`` (unit outward normal ``n_f``, vertex ``p_f``)
     and every vertex ``v`` of ``C_i``, ``(v - p_f) . n_f <= tol_m`` (``1e-5 m``, solely for
     float32/OBJ decimal rounding), AND its exact convex hull satisfies
     ``|vol(C_i) / vol(Hull(C_i)) - 1.0| <= 1e-4`` with ``<= max_ch_vertex`` hull vertices.

Any concave notch, L-shape, U-shape, hollow cavity, torus, or open shell violates (2) or (3)
and immediately returns ``None`` so the caller runs standard CoACD unchanged.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


# Pure numerical precision bounds (NOT task heuristics):
# - 1e-5 m (0.01 mm): accounts only for OBJ ASCII/float32 coordinate rounding on coplanar faces.
# - 1e-4 relative volume ratio: accounts only for triangulation rounding on watertight convex hulls.
# - 1e-11 m^3: rejects degenerate zero-volume / coplanar slivers.
# - 2048 faces / 1024 verts per component: keeps exact O(F * V) half-space matrix tiny (< 2M ops).
EXACT_CONVEX_HALFSPACE_TOL_M = 1e-5
EXACT_CONVEX_VOL_RATIO_MIN = 1.0 - 1e-4
EXACT_CONVEX_MIN_VOLUME_M3 = 1e-11
EXACT_CONVEX_MAX_COMP_FACES = 2048
EXACT_CONVEX_MAX_COMP_VERTS = 1024


def _split_connected_components_no_repair(
    verts: np.ndarray,
    faces: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exact vertex-connectivity component split with ZERO repair/hole-filling."""
    n_v = int(len(verts))
    parent = np.arange(n_v, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        _union(a, b)
        _union(b, c)

    face_roots: dict[int, list[int]] = {}
    for fi, f in enumerate(faces):
        r = _find(int(f[0]))
        face_roots.setdefault(r, []).append(fi)

    comps: list[tuple[np.ndarray, np.ndarray]] = []
    for f_idxs in face_roots.values():
        cf = faces[np.asarray(f_idxs, dtype=np.int64)]
        used = np.unique(cf)
        remap = np.empty(n_v, dtype=np.int64)
        remap[used] = np.arange(len(used), dtype=np.int64)
        comps.append((verts[used].copy(), remap[cf].copy()))
    return comps


def _is_strict_oriented_watertight_manifold(faces: np.ndarray) -> bool:
    """True iff every directed half-edge (u,v) occurs once and has exact opposite (v,u) (zero holes/non-manifold)."""
    if len(faces) < 4:
        return False
    # Reject any degenerate triangle with repeated vertices
    if bool(np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0]))):
        return False
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    half_edges = np.vstack([e01, e12, e20])  # (3F, 2)
    # Every directed half-edge must be unique (rejects duplicate/consistently-flipped non-manifold edges)
    u_he, c_he = np.unique(half_edges, axis=0, return_counts=True)
    if len(u_he) != len(half_edges) or bool(np.any(c_he != 1)):
        return False
    # Every undirected edge must appear EXACTLY twice (one u->v, one v->u => zero boundary holes!)
    undir = np.sort(half_edges, axis=1)
    _, c_undir = np.unique(undir, axis=0, return_counts=True)
    if bool(np.any(c_undir != 2)):
        return False
    return True


def _is_component_strictly_convex(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    max_ch_vertex: int,
    halfspace_tol_m: float = EXACT_CONVEX_HALFSPACE_TOL_M,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(hull_verts, hull_faces)`` iff ``(verts, faces)`` is an exact watertight outward convex polyhedron."""
    from scipy.spatial import ConvexHull, QhullError

    if (
        verts.ndim != 2
        or verts.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or len(verts) < 4
        or len(faces) < 4
        or len(verts) > EXACT_CONVEX_MAX_COMP_VERTS
        or len(faces) > EXACT_CONVEX_MAX_COMP_FACES
        or not bool(np.all(np.isfinite(verts)))
    ):
        return None

    # Exact directed half-edge check: strictly rejects open shells, holes, non-manifold edges, and inconsistent winding.
    if not _is_strict_oriented_watertight_manifold(faces):
        return None

    # Exact signed volume via divergence theorem: strictly rejects inward-wound hollow cavity walls (vol < 0).
    tri = verts[faces]  # (F, 3, 3)
    vol = float(np.sum(np.einsum("ij,ij->i", tri[:, 0, :], np.cross(tri[:, 1, :], tri[:, 2, :]))) / 6.0)
    if not math.isfinite(vol) or vol <= EXACT_CONVEX_MIN_VOLUME_M3:
        return None

    # Exact half-space convexity test: every vertex must lie in the closed inner half-space
    # of every outward-oriented face: (v - p_f) . n_hat_f <= halfspace_tol_m.
    e1 = tri[:, 1, :] - tri[:, 0, :]
    e2 = tri[:, 2, :] - tri[:, 0, :]
    cross = np.cross(e1, e2)
    norms = np.linalg.norm(cross, axis=1)
    valid_f = norms > 1e-12
    if not bool(np.any(valid_f)):
        return None
    n_hat = cross[valid_f] / norms[valid_f, None]  # (Fv, 3)
    p0 = tri[valid_f, 0, :]  # (Fv, 3)
    plane_d = np.einsum("ij,ij->i", p0, n_hat)  # (Fv,)
    signed_dists = (n_hat @ verts.T) - plane_d[:, None]  # (Fv, V)
    max_outside = float(np.max(signed_dists))
    if not math.isfinite(max_outside) or max_outside > float(halfspace_tol_m):
        return None

    # Cross-verify against Qhull convex hull volume and vertex count cap.
    local = verts - verts.mean(axis=0, keepdims=True)
    try:
        hull = ConvexHull(local)
    except QhullError:
        return None
    hull_vol = float(hull.volume)
    if not math.isfinite(hull_vol) or hull_vol <= EXACT_CONVEX_MIN_VOLUME_M3:
        return None
    if vol / hull_vol < EXACT_CONVEX_VOL_RATIO_MIN or vol / hull_vol > 1.0 + 1e-4:
        return None

    h_faces = np.asarray(hull.simplices, dtype=np.int64).copy()
    a, b, c = local[h_faces].transpose(1, 0, 2)
    h_normals = np.cross(b - a, c - a)
    reverse = np.einsum("ij,ij->i", h_normals, hull.equations[:, :3]) < 0
    h_faces[reverse] = h_faces[reverse][:, [0, 2, 1]]
    used = np.unique(h_faces)
    if len(used) < 4 or len(used) > int(max_ch_vertex):
        return None
    remap = np.empty(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return verts[used].copy(), remap[h_faces].copy()


def try_extract_exact_convex_components(
    mesh: Any,
    *,
    max_convex_hull: int = 48,
    max_ch_vertex: int = 256,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]] | None:
    """Decompose ``mesh`` into exact convex connected components iff EVERY component is strictly convex.

    Uses zero-repair topological connected components (never invokes trimesh hole-filling).
    Returns ``(parts, audit_dict)`` on exact zero-approximation match, or ``None`` to run CoACD.
    """
    import trimesh

    if not isinstance(mesh, trimesh.Trimesh):
        return None
    raw_verts = np.asarray(mesh.vertices)
    raw_faces = np.asarray(mesh.faces)
    if (
        raw_verts.ndim != 2
        or raw_verts.shape[1] != 3
        or raw_faces.ndim != 2
        or raw_faces.shape[1] != 3
        or not np.issubdtype(raw_faces.dtype, np.integer)
        or len(raw_verts) < 4
        or len(raw_faces) < 4
    ):
        return None
    verts = np.asarray(raw_verts, dtype=np.float64)
    faces = np.asarray(raw_faces, dtype=np.int64)
    if not bool(np.all(np.isfinite(verts))):
        return None
    if int(faces.min()) < 0 or int(faces.max()) >= len(verts):
        return None
    max_hulls = int(max_convex_hull)
    max_verts = int(max_ch_vertex)
    if max_hulls < 1 or max_verts < 4:
        return None

    comps = _split_connected_components_no_repair(verts, faces)
    if not comps or len(comps) > max_hulls:
        return None

    parts: list[tuple[np.ndarray, np.ndarray]] = []
    total_vol = 0.0
    for cv, cf in comps:
        res = _is_component_strictly_convex(cv, cf, max_ch_vertex=max_verts)
        if res is None:
            return None
        parts.append(res)
        tri = cv[cf]
        total_vol += float(np.sum(np.einsum("ij,ij->i", tri[:, 0, :], np.cross(tri[:, 1, :], tri[:, 2, :]))) / 6.0)

    return parts, {
        "component_count": len(parts),
        "total_volume_m3": round(total_vol, 9),
        "halfspace_tol_m": EXACT_CONVEX_HALFSPACE_TOL_M,
    }


__all__ = [
    "EXACT_CONVEX_HALFSPACE_TOL_M",
    "EXACT_CONVEX_VOL_RATIO_MIN",
    "try_extract_exact_convex_components",
]
