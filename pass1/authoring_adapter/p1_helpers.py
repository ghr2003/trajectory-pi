"""Standalone white-box Stage 1 and Stage 2 authoring helpers.

Pure geometry and canonical trajectory encoding utilities with zero task,
object, or frame hardcoding:
  1. `compute_mesh_stage1_diff`: two-stage mesh comparison separating
     authoring edits (`original_to_edited`) from convex collision proxy
     approximation artifacts (`edited_to_collision_proxy`).
  2. `build_emitted_object_candidate`: SE(3) validator and sparse
     `pose_offsets` encoder compatible with `apply_object_and_semantic_spec`
     and `compare_object_local_candidates`, verified by exact replay.
  3. `diagnose_t0_resting_support`: gravity-orthogonal 2D support-polygon
     convex hull and signed COM stability-margin diagnostic at T=0.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .proposals import (
    SPARSE_ROTATION_TOL_RAD,
    SPARSE_TRANSLATION_TOL_M,
    _sparse_indices,
)
from .trajectory_edits import frame_index, pose_offsets


# ---------------------------------------------------------------------------
# Internal Geometry & Mesh Loading Utilities
# ---------------------------------------------------------------------------

def _r(val: Any, digits: int = 4) -> float | None:
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        fv = float(val)
        return round(fv, digits) if math.isfinite(fv) else None
    return None


def _horizontal_basis(up_vec: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an orthonormal basis `(e1, e2, up)` with `e1 x e2 = up`."""
    u = np.asarray(up_vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(u))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('up_vec must be finite and nonzero')
    u = u / norm
    if u[2] > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    if u[2] < -1.0 + 1e-9:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, u)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    e2 /= float(np.linalg.norm(e2))
    return e1, e2, u


def _load_obj_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse an OBJ file into `(vertices (V,3) float64, faces (F,3) int64)`."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('v ') or line.startswith('v\t'):
            parts = line.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith('f ') or line.startswith('f\t'):
            parts = line.split()[1:]
            if len(parts) < 3:
                continue
            v_ids: list[int] = []
            n_v = len(verts)
            for tok in parts:
                v_str = tok.split('/')[0]
                vi = int(v_str)
                v_ids.append(vi - 1 if vi > 0 else n_v + vi)
            for k in range(1, len(v_ids) - 1):
                faces.append([v_ids[0], v_ids[k], v_ids[k + 1]])
    v_arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3) if verts else np.empty((0, 3), dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64).reshape(-1, 3) if faces else np.empty((0, 3), dtype=np.int64)
    return v_arr, f_arr


def _coerce_mesh(mesh_input: Any, *, allow_point_hull: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Coerce an OBJ path, `(vertices, faces)` tuple, or mesh dict to `(V, F)` arrays."""
    if isinstance(mesh_input, (str, Path)):
        verts, faces = _load_obj_arrays(Path(mesh_input))
    elif isinstance(mesh_input, dict):
        verts = np.asarray(mesh_input['vertices'], dtype=np.float64)
        raw_faces = mesh_input.get('faces')
        if raw_faces is None:
            faces = np.empty((0, 3), dtype=np.int64)
        elif isinstance(raw_faces, list) and raw_faces and isinstance(raw_faces[0], dict) and 'corners' in raw_faces[0]:
            faces = np.asarray([[c[0] for c in row['corners'][:3]] for row in raw_faces], dtype=np.int64)
        else:
            faces = np.asarray(raw_faces, dtype=np.int64)
    elif isinstance(mesh_input, (tuple, list)) and len(mesh_input) == 2 and not isinstance(mesh_input[0], (int, float)):
        verts = np.asarray(mesh_input[0], dtype=np.float64)
        faces = np.empty((0, 3), dtype=np.int64) if mesh_input[1] is None else np.asarray(mesh_input[1], dtype=np.int64)
    elif allow_point_hull:
        verts = np.asarray(mesh_input, dtype=np.float64)
        faces = np.empty((0, 3), dtype=np.int64)
    else:
        raise ValueError('Mesh input must be an OBJ path, (vertices, faces) pair, or dict with vertices/faces')

    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0 or not bool(np.isfinite(verts).all()):
        raise ValueError(f'Mesh vertices must be finite nonempty (V, 3), got shape {verts.shape}')

    if len(faces) == 0:
        if allow_point_hull and len(verts) >= 4:
            try:
                hull = ConvexHull(verts)
                faces = np.asarray(hull.simplices, dtype=np.int64)
            except QhullError:
                faces = np.empty((0, 3), dtype=np.int64)
        elif not allow_point_hull:
            raise ValueError('Mesh faces must be nonempty (F, 3)')
    else:
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f'Mesh faces must have shape (F, 3), got {faces.shape}')
        if int(faces.min()) < 0 or int(faces.max()) >= len(verts):
            raise ValueError('Mesh face vertex slots out of bounds')
    return verts, faces


def _mesh_volume_m3(verts: np.ndarray, faces: np.ndarray) -> float:
    """Compute exact unsigned enclosed volume in m^3 for a closed triangle mesh."""
    if len(faces) == 0:
        if len(verts) >= 4:
            try:
                return float(ConvexHull(verts).volume)
            except QhullError:
                return 0.0
        return 0.0
    tris = verts[faces]
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    signed_vol = float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)
    return abs(signed_vol)


def _sample_triangle_surface(
    verts: np.ndarray,
    faces: np.ndarray,
    sample_count: int,
    *,
    include_vertices: bool = True,
    seed: int = 0,
    face_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Deterministically sample points uniformly by surface area on triangles."""
    if len(faces) == 0:
        return verts.copy(), None
    tris = verts[faces]
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    cross = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if total_area <= 1e-18:
        return verts.copy(), None

    rng = np.random.default_rng(int(seed))
    probs = areas / total_area
    n_surf = max(int(sample_count), len(faces))
    chosen = rng.choice(len(faces), size=n_surf, replace=True, p=probs)
    u = rng.random(n_surf)
    v = rng.random(n_surf)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    pts = tris[chosen, 0] + u[:, None] * e1[chosen] + v[:, None] * e2[chosen]

    if face_normals is not None:
        norms = face_normals[chosen]
        return pts, norms

    if include_vertices:
        # Cap included vertices so very dense meshes stay fast while preserving full extrema coverage.
        if len(verts) <= max(sample_count, 4000):
            pts = np.vstack((verts, pts))
        else:
            step = max(1, len(verts) // max(sample_count, 2000))
            pts = np.vstack((verts[::step], pts))
    return pts, None


def _point_to_triangles_exact_batch(points: np.ndarray, tri_a: np.ndarray, tri_b: np.ndarray, tri_c: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from each point in `points (M,3)` to each triangle `(K,3)` -> `(M, K)`.

    Implements Ericson's Voronoi-region closest-point projection in vectorized float64.
    """
    # Broadcast shapes: p=(M, 1, 3), a/b/c=(1, K, 3)
    p = points[:, None, :]
    a = tri_a[None, :, :]
    b = tri_b[None, :, :]
    c = tri_c[None, :, :]

    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum('ijk,ijk->ij', ab, ap)
    d2 = np.einsum('ijk,ijk->ij', ac, ap)

    bp = p - b
    d3 = np.einsum('ijk,ijk->ij', ab, bp)
    d4 = np.einsum('ijk,ijk->ij', ac, bp)

    cp = p - c
    d5 = np.einsum('ijk,ijk->ij', ab, cp)
    d6 = np.einsum('ijk,ijk->ij', ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default to face interior projection (overwritten by boundary Voronoi regions below).
    denom_face = va + vb + vc
    safe_face = np.where(np.abs(denom_face) > 1e-18, denom_face, 1.0)
    v_face = np.where(np.abs(denom_face) > 1e-18, vb / safe_face, 0.0)
    w_face = np.where(np.abs(denom_face) > 1e-18, vc / safe_face, 0.0)
    closest = a + ab * v_face[:, :, None] + ac * w_face[:, :, None]

    # Region BC: va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0
    bc_num = d4 - d3
    bc_den = bc_num + (d5 - d6)
    m_bc = (va <= 0.0) & (bc_num >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = np.where(bc_den > 1e-18, bc_num / np.where(bc_den > 1e-18, bc_den, 1.0), 0.0)
    closest = np.where(m_bc[:, :, None], b + w_bc[:, :, None] * (c - b), closest)

    # Region AC: vb <= 0 and d2 >= 0 and d6 <= 0
    ac_den = d2 - d6
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = np.where(ac_den > 1e-18, d2 / np.where(ac_den > 1e-18, ac_den, 1.0), 0.0)
    closest = np.where(m_ac[:, :, None], a + w_ac[:, :, None] * ac, closest)

    # Region AB: vc <= 0 and d1 >= 0 and d3 <= 0
    ab_den = d1 - d3
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = np.where(ab_den > 1e-18, d1 / np.where(ab_den > 1e-18, ab_den, 1.0), 0.0)
    closest = np.where(m_ab[:, :, None], a + v_ab[:, :, None] * ab, closest)

    # Vertex C: d6 >= 0 and d5 <= d6
    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(m_c[:, :, None], c, closest)

    # Vertex B: d3 >= 0 and d4 <= d3
    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(m_b[:, :, None], b, closest)

    # Vertex A: d1 <= 0 and d2 <= 0
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(m_a[:, :, None], a, closest)

    diff = p - closest
    return np.sqrt(np.maximum(np.einsum('ijk,ijk->ij', diff, diff), 0.0))


def _point_to_triangles_exact_paired(points: np.ndarray, tri_a: np.ndarray, tri_b: np.ndarray, tri_c: np.ndarray) -> np.ndarray:
    """Exact distance for pre-paired `points (M, 3)` vs candidate triangles `(M, K, 3)` -> `(M,)`."""
    p = points[:, None, :]
    ab = tri_b - tri_a
    ac = tri_c - tri_a
    ap = p - tri_a

    d1 = np.einsum('ijk,ijk->ij', ab, ap)
    d2 = np.einsum('ijk,ijk->ij', ac, ap)

    bp = p - tri_b
    d3 = np.einsum('ijk,ijk->ij', ab, bp)
    d4 = np.einsum('ijk,ijk->ij', ac, bp)

    cp = p - tri_c
    d5 = np.einsum('ijk,ijk->ij', ab, cp)
    d6 = np.einsum('ijk,ijk->ij', ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom_face = va + vb + vc
    safe_face = np.where(np.abs(denom_face) > 1e-18, denom_face, 1.0)
    v_face = np.where(np.abs(denom_face) > 1e-18, vb / safe_face, 0.0)
    w_face = np.where(np.abs(denom_face) > 1e-18, vc / safe_face, 0.0)
    closest = tri_a + ab * v_face[:, :, None] + ac * w_face[:, :, None]

    bc_num = d4 - d3
    bc_den = bc_num + (d5 - d6)
    m_bc = (va <= 0.0) & (bc_num >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = np.where(bc_den > 1e-18, bc_num / np.where(bc_den > 1e-18, bc_den, 1.0), 0.0)
    closest = np.where(m_bc[:, :, None], tri_b + w_bc[:, :, None] * (tri_c - tri_b), closest)

    ac_den = d2 - d6
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = np.where(ac_den > 1e-18, d2 / np.where(ac_den > 1e-18, ac_den, 1.0), 0.0)
    closest = np.where(m_ac[:, :, None], tri_a + w_ac[:, :, None] * ac, closest)

    ab_den = d1 - d3
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = np.where(ab_den > 1e-18, d1 / np.where(ab_den > 1e-18, ab_den, 1.0), 0.0)
    closest = np.where(m_ab[:, :, None], tri_a + v_ab[:, :, None] * ab, closest)

    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(m_c[:, :, None], tri_c, closest)

    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(m_b[:, :, None], tri_b, closest)

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(m_a[:, :, None], tri_a, closest)

    diff = p - closest
    dists = np.sqrt(np.maximum(np.einsum('ijk,ijk->ij', diff, diff), 0.0))
    return dists.min(axis=1)


def _min_distance_points_to_tris_m(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Exact minimum Euclidean distance (m) from each point `(M,3)` to triangle soup `tris (F,3,3)`."""
    n_pts = len(points)
    n_tris = len(tris)
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64)
    if n_tris == 0:
        return np.full((n_pts,), np.inf, dtype=np.float64)

    # Exact brute-force chunked evaluation for small/medium meshes (zero approximation).
    if n_tris <= 600 or n_pts * n_tris <= 1_200_000:
        out = np.empty((n_pts,), dtype=np.float64)
        chunk = max(1, min(256, 400_000 // max(1, n_tris)))
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        for lo in range(0, n_pts, chunk):
            hi = min(n_pts, lo + chunk)
            dmat = _point_to_triangles_exact_batch(points[lo:hi], a, b, c)
            out[lo:hi] = dmat.min(axis=1)
        return out

    # Candidate pruning via dense area-weighted surface + vertex + centroid KDTree, followed by exact projection.
    centroids = tris.mean(axis=1)
    edge_mids = np.vstack((
        0.5 * (tris[:, 0] + tris[:, 1]),
        0.5 * (tris[:, 1] + tris[:, 2]),
        0.5 * (tris[:, 2] + tris[:, 0]),
    ))
    e1_t = tris[:, 1] - tris[:, 0]
    e2_t = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1_t, e2_t), axis=1)
    total_area = float(areas.sum())
    if total_area > 1e-18:
        rng = np.random.default_rng(707)
        n_area = max(4000, n_tris)
        chosen = rng.choice(n_tris, size=n_area, replace=True, p=areas / total_area)
        u = rng.random(n_area)
        v = rng.random(n_area)
        flip = (u + v) > 1.0
        u[flip] = 1.0 - u[flip]
        v[flip] = 1.0 - v[flip]
        area_pts = tris[chosen, 0] + u[:, None] * e1_t[chosen] + v[:, None] * e2_t[chosen]
        ref_pts = np.vstack((centroids, tris[:, 0], tris[:, 1], tris[:, 2], edge_mids, area_pts))
        ref_face_ids = np.concatenate((np.tile(np.arange(n_tris, dtype=np.int64), 7), chosen.astype(np.int64)))
    else:
        ref_pts = np.vstack((centroids, tris[:, 0], tris[:, 1], tris[:, 2], edge_mids))
        ref_face_ids = np.tile(np.arange(n_tris, dtype=np.int64), 7)
    tree = cKDTree(ref_pts)
    k_nn = min(48, len(ref_pts))
    _, nn_ids = tree.query(points, k=k_nn)
    if nn_ids.ndim == 1:
        nn_ids = nn_ids[:, None]
    cand_faces = ref_face_ids[nn_ids]

    out = np.empty((n_pts,), dtype=np.float64)
    chunk = 512
    for lo in range(0, n_pts, chunk):
        hi = min(n_pts, lo + chunk)
        cf = cand_faces[lo:hi]
        ctris = tris[cf]  # (B, K, 3, 3)
        out[lo:hi] = _point_to_triangles_exact_paired(
            points[lo:hi], ctris[:, :, 0, :], ctris[:, :, 1, :], ctris[:, :, 2, :]
        )
    return out


def _polygon_2d_hull_stats(pts_2d: np.ndarray) -> dict[str, Any]:
    """Compute exact 2D convex hull area (cm^2), area-centroid (m), and vertex count."""
    if len(pts_2d) == 0:
        return dict(area_cm2=0.0, centroid_2d_m=[0.0, 0.0], vertex_count=0, hull_vertices_2d=np.empty((0, 2)))
    rounded = np.round(pts_2d, 7)
    _, uniq_slots = np.unique(rounded, axis=0, return_index=True)
    uniq = pts_2d[np.sort(uniq_slots)]
    if len(uniq) == 1:
        return dict(area_cm2=0.0, centroid_2d_m=uniq[0].tolist(), vertex_count=1, hull_vertices_2d=uniq)
    if len(uniq) == 2:
        return dict(area_cm2=0.0, centroid_2d_m=uniq.mean(axis=0).tolist(), vertex_count=2, hull_vertices_2d=uniq)
    try:
        hull = ConvexHull(uniq)
    except QhullError:
        # Collinear points: area is 0, centroid is midpoint of extreme endpoints.
        centered = uniq - uniq.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vt[0]
        p_lo = uniq[int(np.argmin(proj))]
        p_hi = uniq[int(np.argmax(proj))]
        return dict(
            area_cm2=0.0,
            centroid_2d_m=(0.5 * (p_lo + p_hi)).tolist(),
            vertex_count=2,
            hull_vertices_2d=np.vstack((p_lo, p_hi)),
        )
    poly = uniq[hull.vertices]
    x, y = poly[:, 0], poly[:, 1]
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_next - x_next * y
    signed_area = 0.5 * float(cross.sum())
    if signed_area < 0.0:
        poly = poly[::-1]
        x, y = poly[:, 0], poly[:, 1]
        x_next, y_next = np.roll(x, -1), np.roll(y, -1)
        cross = x * y_next - x_next * y
        signed_area = 0.5 * float(cross.sum())
    area_m2 = abs(signed_area)
    if area_m2 > 1e-16:
        cx = float(((x + x_next) * cross).sum() / (6.0 * signed_area))
        cy = float(((y + y_next) * cross).sum() / (6.0 * signed_area))
        centroid = [cx, cy]
    else:
        centroid = poly.mean(axis=0).tolist()
    return dict(
        area_cm2=area_m2 * 1e4,
        centroid_2d_m=centroid,
        vertex_count=int(len(poly)),
        hull_vertices_2d=poly,
    )


def _extract_bottom_footprint(
    points: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    up: np.ndarray,
    *,
    contact_band_m: float,
) -> tuple[float, dict[str, Any]]:
    heights = points @ up
    bottom_h = float(heights.min())
    patch = points[heights <= bottom_h + float(contact_band_m)]
    pts_2d = np.column_stack((patch @ e1, patch @ e2))
    return bottom_h, _polygon_2d_hull_stats(pts_2d)


def _build_footprint_diff(before_fp: dict[str, Any], after_fp: dict[str, Any]) -> dict[str, Any]:
    a0 = float(before_fp['area_cm2'])
    a1 = float(after_fp['area_cm2'])
    c0 = np.asarray(before_fp['centroid_2d_m'], dtype=np.float64) * 1000.0
    c1 = np.asarray(after_fp['centroid_2d_m'], dtype=np.float64) * 1000.0
    shift = c1 - c0
    return dict(
        area_before_cm2=_r(a0, 4),
        area_after_cm2=_r(a1, 4),
        area_delta_cm2=_r(a1 - a0, 4),
        area_ratio=_r(a1 / a0, 4) if a0 > 1e-12 else None,
        centroid_before_xy_mm=[_r(c0[0], 3), _r(c0[1], 3)],
        centroid_after_xy_mm=[_r(c1[0], 3), _r(c1[1], 3)],
        centroid_shift_xy_mm=[_r(shift[0], 3), _r(shift[1], 3)],
        centroid_shift_norm_mm=_r(float(np.linalg.norm(shift)), 3),
        vertex_count_before=int(before_fp['vertex_count']),
        vertex_count_after=int(after_fp['vertex_count']),
    )


def _hull_union_exterior(
    proxy_meshes: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    sample_count: int,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Build exterior triangles, exterior surface samples, total volume (m^3), and vertices of a convex-hull union.

    Filters out internal seam faces shared between adjacent/overlapping convex parts so
    an exact multi-part convex decomposition reports 0.0 mm discrepancy against the surface.
    """
    hulls_meta: list[dict[str, Any]] = []
    total_vol = 0.0
    all_verts_list: list[np.ndarray] = []

    for h_slot, (v_raw, f_raw) in enumerate(proxy_meshes):
        all_verts_list.append(v_raw)
        hull_obj = None
        if len(v_raw) >= 4:
            try:
                hull_obj = ConvexHull(v_raw)
            except QhullError:
                hull_obj = None
        if hull_obj is not None:
            simplices = np.asarray(hull_obj.simplices, dtype=np.int64)
            eqs = np.asarray(hull_obj.equations, dtype=np.float64)
            normals = eqs[:, :3]
            offsets = eqs[:, 3]
            vol = float(hull_obj.volume)
            tris = v_raw[simplices]
        else:
            tris = v_raw[f_raw] if len(f_raw) else np.empty((0, 3, 3), dtype=np.float64)
            if len(tris):
                raw_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
                rn = np.linalg.norm(raw_n, axis=1, keepdims=True)
                normals = np.where(rn > 1e-12, raw_n / np.maximum(rn, 1e-12), np.array([[0.0, 0.0, 1.0]]))
            else:
                normals = np.empty((0, 3), dtype=np.float64)
            eqs = None
            offsets = None
            vol = _mesh_volume_m3(v_raw, f_raw)
        total_vol += vol
        hulls_meta.append(dict(
            slot=h_slot,
            verts=v_raw,
            tris=tris,
            normals=normals,
            eq_A=normals if eqs is not None else None,
            eq_b=offsets if eqs is not None else None,
        ))

    all_verts = np.vstack(all_verts_list) if all_verts_list else np.empty((0, 3), dtype=np.float64)
    bbox_diag = float(np.linalg.norm(np.ptp(all_verts, axis=0))) if len(all_verts) else 0.1
    eps_out = max(1e-5, 1e-4 * bbox_diag)

    def _is_inside_other_hull(pts: np.ndarray, owner_slot: int) -> np.ndarray:
        buried = np.zeros((len(pts),), dtype=bool)
        if len(pts) == 0:
            return buried
        for other in hulls_meta:
            if other['slot'] == owner_slot or other['eq_A'] is None or other['eq_b'] is None:
                continue
            # A point is strictly inside convex hull `other` iff max(A_j x + b_j) < -1e-7.
            vals = pts @ other['eq_A'].T + other['eq_b'][None, :]
            buried |= (vals.max(axis=1) < -1e-7)
        return buried

    # Filter exterior triangles & sample exterior points per hull.
    ext_tris_list: list[np.ndarray] = []
    ext_samples_list: list[np.ndarray] = []
    per_hull_areas = []
    for hm in hulls_meta:
        tris = hm['tris']
        if len(tris) == 0:
            per_hull_areas.append(0.0)
            continue
        areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        per_hull_areas.append(float(areas.sum()))
    total_hull_area = sum(per_hull_areas)

    for hm, h_area in zip(hulls_meta, per_hull_areas, strict=True):
        tris = hm['tris']
        normals = hm['normals']
        if len(tris) == 0:
            continue

        # 1. Identify exterior triangles (drop seam triangles buried inside another hull).
        if len(hulls_meta) == 1:
            keep_mask = np.ones((len(tris),), dtype=bool)
        else:
            centroids = tris.mean(axis=1)
            probes = [
                centroids + eps_out * normals,
                (0.7 * tris[:, 0] + 0.3 * centroids) + eps_out * normals,
                (0.7 * tris[:, 1] + 0.3 * centroids) + eps_out * normals,
                (0.7 * tris[:, 2] + 0.3 * centroids) + eps_out * normals,
            ]
            all_buried = np.ones((len(tris),), dtype=bool)
            for probe_pts in probes:
                all_buried &= _is_inside_other_hull(probe_pts, hm['slot'])
            keep_mask = ~all_buried

        kept_tris = tris[keep_mask]
        kept_normals = normals[keep_mask]
        if len(kept_tris):
            ext_tris_list.append(kept_tris)

        # 2. Sample exterior points directly on kept faces and filter any partial-overlap buried samples.
        if len(kept_tris) and total_hull_area > 1e-18:
            n_h = max(64, int(round(sample_count * (h_area / total_hull_area))))
            flat_v = kept_tris.reshape(-1, 3)
            flat_f = np.arange(len(kept_tris) * 3, dtype=np.int64).reshape(-1, 3)
            s_pts, s_norms = _sample_triangle_surface(
                flat_v, flat_f, n_h, include_vertices=False, seed=seed + hm['slot'], face_normals=kept_normals
            )
            if len(hulls_meta) > 1 and s_norms is not None and len(s_pts):
                ext_mask = ~_is_inside_other_hull(s_pts + eps_out * s_norms, hm['slot'])
                s_pts = s_pts[ext_mask]
            if len(s_pts):
                ext_samples_list.append(s_pts)

    ext_tris = np.vstack(ext_tris_list) if ext_tris_list else np.empty((0, 3, 3), dtype=np.float64)
    ext_samples = np.vstack(ext_samples_list) if ext_samples_list else all_verts.copy()
    return ext_tris, ext_samples, total_vol, all_verts


# ---------------------------------------------------------------------------
# 1. Stage 1 Two-Stage Mesh Diff (Authoring Edit vs CoACD Collision Proxy)
# ---------------------------------------------------------------------------

def compute_mesh_stage1_diff(
    original_mesh: Any,
    edited_mesh: Any,
    collision_proxy_meshes: Any = None,
    *,
    up_vec: Sequence[float] = (0.0, 0.0, 1.0),
    support_z: float = 0.0,
    contact_band_m: float = 0.002,
    sample_count: int = 2000,
) -> dict[str, Any]:
    """Compute a two-stage geometric diff separating mesh authoring edits from convex proxy artifacts.

    Parameters
    ----------
    original_mesh, edited_mesh:
        OBJ file path, `(vertices, faces)` tuple, or mesh dict with `vertices`/`faces`.
    collision_proxy_meshes:
        Optional single proxy mesh or sequence of convex proxy meshes (OBJ paths,
        `(vertices, faces)` pairs, or dicts). When provided, computes exact surface-to-
        convex-hull-union distance stats filtering internal seam faces.
    up_vec:
        Upward normal of the support plane (default `(0, 0, 1)`).
    support_z:
        Reference support-plane height along `up_vec` (default `0.0` m).
    contact_band_m:
        Thickness band above each mesh's bottom extremum used to extract its 2D support footprint.
    sample_count:
        Deterministic surface sampling density per mesh (default `2000`).
    """
    e1, e2, up = _horizontal_basis(up_vec)
    orig_v, orig_f = _coerce_mesh(original_mesh)
    edit_v, edit_f = _coerce_mesh(edited_mesh)

    orig_tris = orig_v[orig_f]
    edit_tris = edit_v[edit_f]

    orig_pts, _ = _sample_triangle_surface(orig_v, orig_f, sample_count, include_vertices=True, seed=101)
    edit_pts, _ = _sample_triangle_surface(edit_v, edit_f, sample_count, include_vertices=True, seed=202)

    # Section 1: original_to_edited (bidirectional exact surface-to-triangle distances).
    fwd_o2e_mm = _min_distance_points_to_tris_m(orig_pts, edit_tris) * 1000.0
    rev_e2o_mm = _min_distance_points_to_tris_m(edit_pts, orig_tris) * 1000.0
    both_o2e_mm = np.concatenate((fwd_o2e_mm, rev_e2o_mm))

    vol_orig_m3 = _mesh_volume_m3(orig_v, orig_f)
    vol_edit_m3 = _mesh_volume_m3(edit_v, edit_f)
    vol_orig_cm3 = vol_orig_m3 * 1e6
    vol_edit_cm3 = vol_edit_m3 * 1e6

    ext_orig = np.ptp(orig_v, axis=0)
    ext_edit = np.ptp(edit_v, axis=0)
    bbox_delta_mm = (ext_edit - ext_orig) * 1000.0

    orig_bottom_h, orig_fp = _extract_bottom_footprint(orig_pts, e1, e2, up, contact_band_m=contact_band_m)
    edit_bottom_h, edit_fp = _extract_bottom_footprint(edit_pts, e1, e2, up, contact_band_m=contact_band_m)

    original_to_edited = dict(
        max_mm=_r(float(both_o2e_mm.max()), 3),
        p95_mm=_r(float(np.percentile(both_o2e_mm, 95)), 3),
        median_mm=_r(float(np.median(both_o2e_mm)), 3),
        forward_max_mm=_r(float(fwd_o2e_mm.max()), 3),
        reverse_max_mm=_r(float(rev_e2o_mm.max()), 3),
        volume_before_cm3=_r(vol_orig_cm3, 4),
        volume_after_cm3=_r(vol_edit_cm3, 4),
        volume_ratio=_r(vol_edit_m3 / vol_orig_m3, 4) if vol_orig_m3 > 1e-15 else None,
        bbox_extent_delta_mm=[_r(bbox_delta_mm[0], 3), _r(bbox_delta_mm[1], 3), _r(bbox_delta_mm[2], 3)],
        bottom_z_delta_mm=_r((edit_bottom_h - orig_bottom_h) * 1000.0, 3),
        bottom_clearance_before_mm=_r((orig_bottom_h - float(support_z)) * 1000.0, 3),
        bottom_clearance_after_mm=_r((edit_bottom_h - float(support_z)) * 1000.0, 3),
        support_footprint_diff=_build_footprint_diff(orig_fp, edit_fp),
    )

    # Section 2: edited_to_collision_proxy (exact surface-to-convex-hull-union diff).
    edited_to_collision_proxy: dict[str, Any] | None = None
    if collision_proxy_meshes is not None:
        if isinstance(collision_proxy_meshes, (str, Path, dict)):
            proxy_items = [collision_proxy_meshes]
        elif (
            isinstance(collision_proxy_meshes, tuple)
            and len(collision_proxy_meshes) == 2
            and isinstance(collision_proxy_meshes[0], np.ndarray)
        ):
            proxy_items = [collision_proxy_meshes]
        else:
            proxy_items = list(collision_proxy_meshes)

        if not proxy_items:
            edited_to_collision_proxy = dict(
                hull_count=0,
                max_mm=None,
                p95_mm=None,
                median_mm=None,
                volume_edited_cm3=_r(vol_edit_cm3, 4),
                volume_proxy_cm3=0.0,
                volume_ratio=None,
                bottom_z_delta_mm=None,
                support_footprint_diff=None,
            )
        else:
            coerced_proxies = [_coerce_mesh(item, allow_point_hull=True) for item in proxy_items]
            ext_tris, ext_samples, proxy_vol_m3, proxy_all_verts = _hull_union_exterior(
                coerced_proxies, sample_count=sample_count, seed=303
            )
            fwd_e2p_mm = _min_distance_points_to_tris_m(edit_pts, ext_tris) * 1000.0
            rev_p2e_mm = _min_distance_points_to_tris_m(ext_samples, edit_tris) * 1000.0
            both_e2p_mm = np.concatenate((fwd_e2p_mm, rev_p2e_mm))

            proxy_fp_pts = np.vstack((proxy_all_verts, ext_samples)) if len(ext_samples) else proxy_all_verts
            proxy_bottom_h, proxy_fp = _extract_bottom_footprint(
                proxy_fp_pts, e1, e2, up, contact_band_m=contact_band_m
            )

            edited_to_collision_proxy = dict(
                hull_count=int(len(coerced_proxies)),
                max_mm=_r(float(both_e2p_mm.max()), 3),
                p95_mm=_r(float(np.percentile(both_e2p_mm, 95)), 3),
                median_mm=_r(float(np.median(both_e2p_mm)), 3),
                forward_max_mm=_r(float(fwd_e2p_mm.max()), 3),
                reverse_max_mm=_r(float(rev_p2e_mm.max()), 3),
                volume_edited_cm3=_r(vol_edit_cm3, 4),
                volume_proxy_cm3=_r(proxy_vol_m3 * 1e6, 4),
                volume_ratio=_r(proxy_vol_m3 / vol_edit_m3, 4) if vol_edit_m3 > 1e-15 else None,
                bottom_z_delta_mm=_r((proxy_bottom_h - edit_bottom_h) * 1000.0, 3),
                bottom_clearance_proxy_mm=_r((proxy_bottom_h - float(support_z)) * 1000.0, 3),
                support_footprint_diff=_build_footprint_diff(edit_fp, proxy_fp),
            )

    return dict(
        up_vec=[_r(up[0], 6), _r(up[1], 6), _r(up[2], 6)],
        support_z_m=_r(float(support_z), 6),
        original_to_edited=original_to_edited,
        edited_to_collision_proxy=edited_to_collision_proxy,
    )


# ---------------------------------------------------------------------------
# 2. Stage 2 Object Candidate Builder & Validator (`pose_offsets` Encoder)
# ---------------------------------------------------------------------------

def _validate_se3_batch(poses: Any, *, name: str, expected_len: int | None = None) -> np.ndarray:
    """Strictly validate a finite batch of SE(3) homogeneous transform matrices."""
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f'{name} must have shape (N, 4, 4), got {arr.shape}')
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f'{name} length {arr.shape[0]} does not match expected window length {expected_len}')
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f'{name} contains non-finite values')

    rot = arr[:, :3, :3]
    rtr = np.einsum('nji,njk->nik', rot, rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3)[None, :, :])))
    dets = np.linalg.det(rot)
    det_err = float(np.max(np.abs(dets - 1.0)))
    bot_err = float(np.max(np.abs(arr[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])[None, :])))
    if ortho_err > 1e-3 or det_err > 1e-3 or bot_err > 1e-4:
        raise ValueError(
            f'{name} contains invalid SE(3) transforms '
            f'(ortho_err={ortho_err:.4g}, min_det={float(dets.min()):.4g}, '
            f'max_det={float(dets.max()):.4g}, bottom_row_err={bot_err:.4g})'
        )
    return arr


def build_emitted_object_candidate(
    entity: str,
    start_frame: int,
    end_frame: int,
    poses_se3: Any,
    base_poses_se3: Any,
    source_frames: Sequence[int] | np.ndarray,
    clock_s: Sequence[float] | np.ndarray,
    *,
    blend_frames: int | None = None,
    label: str = '',
    note: str = '',
    frame: str = 'world',
    trans_tol_m: float = SPARSE_TRANSLATION_TOL_M,
    rot_tol_rad: float = SPARSE_ROTATION_TOL_RAD,
    round_digits: int = 4,
) -> dict[str, Any]:
    """Validate dense SE(3) object poses and encode into canonical sparse `pose_offsets` ops.

    Reuses `_sparse_indices` conventions from `proposals.py` and replays the emitted
    operation through `trajectory_edits.pose_offsets` to report exact encoding deviation.
    """
    if not isinstance(entity, str) or not entity.strip():
        raise ValueError('entity must be a non-empty string')
    entity_name = entity.strip()

    if isinstance(start_frame, bool) or not isinstance(start_frame, (int, np.integer)):
        raise ValueError('start_frame must be an integer')
    if isinstance(end_frame, bool) or not isinstance(end_frame, (int, np.integer)):
        raise ValueError('end_frame must be an integer')
    sf, ef = int(start_frame), int(end_frame)

    frames_arr = np.asarray(source_frames, dtype=np.int64)
    clock_arr = np.asarray(clock_s, dtype=np.float64)
    if frames_arr.ndim != 1 or len(frames_arr) == 0:
        raise ValueError('source_frames must be a non-empty 1D integer sequence')
    if clock_arr.shape != frames_arr.shape or not bool(np.isfinite(clock_arr).all()):
        raise ValueError('clock_s must be finite with the same shape as source_frames')
    if len(frames_arr) > 1 and (not bool(np.all(np.diff(frames_arr) > 0)) or not bool(np.all(np.diff(clock_arr) > 0.0))):
        raise ValueError('source_frames and clock_s must be strictly increasing')

    i0 = frame_index(frames_arr, sf)
    i1 = frame_index(frames_arr, ef)
    if i0 > i1:
        raise ValueError(f'start_frame ({sf}) must be <= end_frame ({ef})')
    n_win = i1 - i0 + 1

    target_win = _validate_se3_batch(poses_se3, name='poses_se3', expected_len=n_win)

    raw_base = np.asarray(base_poses_se3, dtype=np.float64)
    if raw_base.ndim == 3 and raw_base.shape[0] == len(frames_arr):
        base_full = _validate_se3_batch(raw_base, name='base_poses_se3', expected_len=len(frames_arr))
        base_win = base_full[i0:i1 + 1]
    else:
        base_win = _validate_se3_batch(raw_base, name='base_poses_se3', expected_len=n_win)
        base_full = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], len(frames_arr), axis=0)
        base_full[:i0] = base_win[0]
        base_full[i0:i1 + 1] = base_win
        base_full[i1 + 1:] = base_win[-1]

    if frame not in ('world', 'object_local'):
        raise ValueError(f'Unsupported frame {frame!r}; expected "world" or "object_local"')

    d_world = target_win[:, :3, 3] - base_win[:, :3, 3]
    r_world = Rotation.from_matrix(
        target_win[:, :3, :3] @ base_win[:, :3, :3].transpose(0, 2, 1)
    ).as_rotvec()

    if frame == 'object_local':
        base_rot = base_win[:, :3, :3]
        translations = np.einsum('nji,nj->ni', base_rot, d_world)
        rotations = np.einsum('nji,nj->ni', base_rot, r_world)
    else:
        translations = d_world
        rotations = r_world

    peak_trans_m = float(np.linalg.norm(d_world, axis=-1).max()) if n_win else 0.0
    peak_rot_rad = float(np.linalg.norm(r_world, axis=-1).max()) if n_win else 0.0
    changed = bool(peak_trans_m > 1e-6 or peak_rot_rad > 1e-5)

    if blend_frames is not None:
        if isinstance(blend_frames, bool) or not isinstance(blend_frames, (int, np.integer)):
            raise ValueError('blend_frames must be an integer in [0, 60]')
        req_blend = int(blend_frames)
        if req_blend < 0 or req_blend > 60:
            raise ValueError('blend_frames must be an integer in [0, 60]')
    else:
        req_blend = None

    cand_label = str(label or '').strip()[:64] or f'{entity_name}_{sf}_{ef}'
    cand_note = str(note or '')[:400]

    if not changed:
        eff_blend = 0 if req_blend is None else req_blend
        return dict(
            entity=entity_name,
            label=cand_label,
            note=cand_note,
            frames=[sf, ef],
            blend_frames=eff_blend,
            changed=False,
            operations=[],
            object_edits={entity_name: []},
            encoding_deviation=dict(max_trans_mm=0.0, max_rot_deg=0.0, knot_count=0),
            peak_translation_mm=0.0,
            peak_rotation_deg=0.0,
        )

    values = np.hstack((translations, rotations))
    pose_tol = np.array([float(trans_tol_m)] * 3 + [float(rot_tol_rad)] * 3, dtype=np.float64)
    keys = _sparse_indices(clock_arr[i0:i1 + 1], values, pose_tol)

    def _fmt(vec: np.ndarray) -> list[float]:
        if round_digits is not None:
            return [round(float(v), int(round_digits)) for v in vec]
        return [float(v) for v in vec]

    win_frames = frames_arr[i0:i1 + 1]
    knots = [
        dict(
            frame=int(win_frames[k]),
            translation_m=_fmt(translations[k]),
            rotvec_rad=_fmt(rotations[k]),
        )
        for k in keys
    ]

    first_nonzero = bool(np.any(np.abs(knots[0]['translation_m']) > 0.0) or np.any(np.abs(knots[0]['rotvec_rad']) > 0.0))
    last_nonzero = bool(np.any(np.abs(knots[-1]['translation_m']) > 0.0) or np.any(np.abs(knots[-1]['rotvec_rad']) > 0.0))
    needs_blend = (i0 > 0 and first_nonzero) or (i1 < len(frames_arr) - 1 and last_nonzero)

    if req_blend is None:
        if needs_blend:
            if len(clock_arr) > 1:
                fps_est = float(np.median(np.diff(frames_arr) / np.diff(clock_arr)))
                eff_blend = max(1, min(12, int(math.ceil(0.10 * fps_est))))
            else:
                eff_blend = 1
        else:
            eff_blend = 0
    else:
        eff_blend = max(1, req_blend) if needs_blend else req_blend

    op: dict[str, Any] = dict(
        op='pose_offsets',
        start_frame=sf,
        end_frame=ef,
        frame=frame,
        blend_frames=int(eff_blend),
        edge='zero',
        knots=knots,
    )

    # Exact canonical replay through trajectory_edits.pose_offsets to verify schema & deviation.
    replayed = base_full.copy()
    pose_offsets(replayed, frames_arr, clock_arr, op, camera=None, targets={}, raw=base_full, for_hand=False)
    replayed_win = replayed[i0:i1 + 1]
    trans_err_m = np.linalg.norm(replayed_win[:, :3, 3] - target_win[:, :3, 3], axis=-1)
    rot_err_rad = Rotation.from_matrix(
        replayed_win[:, :3, :3] @ target_win[:, :3, :3].transpose(0, 2, 1)
    ).magnitude()

    encoding_deviation = dict(
        max_trans_mm=_r(float(trans_err_m.max()) * 1000.0, 4),
        max_rot_deg=_r(float(np.degrees(rot_err_rad.max())), 4),
        knot_count=int(len(knots)),
    )

    return dict(
        entity=entity_name,
        label=cand_label,
        note=cand_note,
        frames=[sf, ef],
        blend_frames=int(eff_blend),
        changed=True,
        operations=[op],
        object_edits={entity_name: [op]},
        encoding_deviation=encoding_deviation,
        peak_translation_mm=_r(peak_trans_m * 1000.0, 3),
        peak_rotation_deg=_r(float(np.degrees(peak_rot_rad)), 3),
    )


# ---------------------------------------------------------------------------
# 3. Stage 2 T=0 Resting Stability Support-Polygon Diagnostic
# ---------------------------------------------------------------------------

def diagnose_t0_resting_support(
    com_world_m: Sequence[float] | np.ndarray,
    contact_or_bottom_points_world_m: Any,
    *,
    gravity_world: Sequence[float] = (0.0, 0.0, -9.81),
    support_plane_z: float | None = None,
    bottom_tolerance_m: float = 0.003,
) -> dict[str, Any]:
    """Diagnose static T=0 resting stability via 2D gravity-orthogonal support polygon.

    Computes the convex hull of bottom support points (within `bottom_tolerance_m`
    of the lowest height along `-gravity_world`), projects the COM onto the plane
    perpendicular to gravity, and measures the exact signed margin to the support
    polygon boundary:
      - `signed_margin_m > 0`: COM projects strictly inside the support polygon.
      - `signed_margin_m <= 0`: COM overhangs or sits on a degenerate/boundary edge
        and will tip or rock under gravity at T=0.
    """
    com = np.asarray(com_world_m, dtype=np.float64).reshape(3)
    if not bool(np.isfinite(com).all()):
        raise ValueError('com_world_m must be a finite 3D vector')
    g = np.asarray(gravity_world, dtype=np.float64).reshape(3)
    g_norm = float(np.linalg.norm(g))
    if not bool(np.isfinite(g).all()) or g_norm <= 1e-12:
        raise ValueError('gravity_world must be finite and nonzero')
    if not math.isfinite(float(bottom_tolerance_m)) or float(bottom_tolerance_m) < 0.0:
        raise ValueError('bottom_tolerance_m must be finite and nonnegative')

    e1, e2, up = _horizontal_basis(-g / g_norm)
    com_2d = np.array([float(com @ e1), float(com @ e2)], dtype=np.float64)

    raw_pts = np.asarray(contact_or_bottom_points_world_m, dtype=np.float64)
    if raw_pts.size == 0:
        return dict(
            is_inside_support=False,
            will_tip_or_rock=True,
            signed_margin_m=None,
            signed_margin_mm=None,
            support_point_count=0,
            hull_vertex_count=0,
            min_vertex_count=0,
            support_patch_diameter_m=0.0,
            support_patch_diameter_mm=0.0,
            support_area_cm2=0.0,
            com_proj_2d_m=[_r(com_2d[0], 6), _r(com_2d[1], 6)],
            hull_vertices_2d_m=[],
            nearest_edge_outward_normal_2d=None,
            nearest_edge_outward_normal_world=None,
            tip_direction_world=None,
            bottom_min_height_m=None,
            bottom_clearance_to_support_mm=None,
            degenerate_reason='no_support_points',
        )

    if raw_pts.ndim == 1:
        if raw_pts.shape[0] != 3:
            raise ValueError(f'contact_or_bottom_points_world_m must have shape (N, 3), got {raw_pts.shape}')
        raw_pts = raw_pts.reshape(1, 3)
    elif raw_pts.ndim != 2 or raw_pts.shape[1] != 3:
        raise ValueError(f'contact_or_bottom_points_world_m must have shape (N, 3), got {raw_pts.shape}')
    if not bool(np.isfinite(raw_pts).all()):
        raise ValueError('contact_or_bottom_points_world_m contains non-finite values')

    heights = raw_pts @ up
    min_h = float(heights.min())
    bottom_pts = raw_pts[heights <= min_h + float(bottom_tolerance_m)]
    clearance_mm = _r((min_h - float(support_plane_z)) * 1000.0, 3) if support_plane_z is not None else None

    pts_2d = np.column_stack((bottom_pts @ e1, bottom_pts @ e2))
    fp = _polygon_2d_hull_stats(pts_2d)
    hull_v = np.asarray(fp['hull_vertices_2d'], dtype=np.float64)
    k_verts = int(fp['vertex_count'])
    area_cm2 = float(fp['area_cm2'])

    def _to_world_dir(vec2: np.ndarray | None) -> list[float] | None:
        if vec2 is None:
            return None
        w = vec2[0] * e1 + vec2[1] * e2
        wn = float(np.linalg.norm(w))
        if wn <= 1e-12:
            return None
        w /= wn
        return [_r(w[0], 6), _r(w[1], 6), _r(w[2], 6)]

    # Case 1: single point support.
    if k_verts == 1:
        diff = com_2d - hull_v[0]
        dist = float(np.linalg.norm(diff))
        n_2d = (diff / dist) if dist > 1e-12 else None
        return dict(
            is_inside_support=False,
            will_tip_or_rock=True,
            signed_margin_m=_r(-dist, 6),
            signed_margin_mm=_r(-dist * 1000.0, 3),
            support_point_count=int(len(bottom_pts)),
            hull_vertex_count=1,
            min_vertex_count=1,
            support_patch_diameter_m=0.0,
            support_patch_diameter_mm=0.0,
            support_area_cm2=0.0,
            com_proj_2d_m=[_r(com_2d[0], 6), _r(com_2d[1], 6)],
            hull_vertices_2d_m=[[_r(hull_v[0, 0], 6), _r(hull_v[0, 1], 6)]],
            nearest_edge_outward_normal_2d=[_r(n_2d[0], 6), _r(n_2d[1], 6)] if n_2d is not None else None,
            nearest_edge_outward_normal_world=_to_world_dir(n_2d),
            tip_direction_world=_to_world_dir(n_2d),
            bottom_min_height_m=_r(min_h, 6),
            bottom_clearance_to_support_mm=clearance_mm,
            degenerate_reason='single_point_support',
        )

    # Case 2: 1D collinear line segment support.
    if k_verts == 2:
        a, b = hull_v[0], hull_v[1]
        seg = b - a
        seg_len = float(np.linalg.norm(seg))
        t = float(np.clip(np.dot(com_2d - a, seg) / max(seg_len * seg_len, 1e-18), 0.0, 1.0))
        closest = a + t * seg
        diff = com_2d - closest
        dist = float(np.linalg.norm(diff))
        if dist > 1e-12:
            n_2d = diff / dist
        elif seg_len > 1e-12:
            n_2d = np.array([seg[1], -seg[0]], dtype=np.float64) / seg_len
        else:
            n_2d = None
        return dict(
            is_inside_support=False,
            will_tip_or_rock=True,
            signed_margin_m=_r(-dist, 6),
            signed_margin_mm=_r(-dist * 1000.0, 3),
            support_point_count=int(len(bottom_pts)),
            hull_vertex_count=2,
            min_vertex_count=2,
            support_patch_diameter_m=_r(seg_len, 6),
            support_patch_diameter_mm=_r(seg_len * 1000.0, 3),
            support_area_cm2=0.0,
            com_proj_2d_m=[_r(com_2d[0], 6), _r(com_2d[1], 6)],
            hull_vertices_2d_m=[[_r(v[0], 6), _r(v[1], 6)] for v in hull_v],
            nearest_edge_outward_normal_2d=[_r(n_2d[0], 6), _r(n_2d[1], 6)] if n_2d is not None else None,
            nearest_edge_outward_normal_world=_to_world_dir(n_2d),
            tip_direction_world=_to_world_dir(n_2d),
            bottom_min_height_m=_r(min_h, 6),
            bottom_clearance_to_support_mm=clearance_mm,
            degenerate_reason='collinear_line_support',
        )

    # Case 3: non-degenerate 2D convex polygon (k_verts >= 3, strictly CCW).
    p_next = np.roll(hull_v, -1, axis=0)
    edges = p_next - hull_v
    edge_lens = np.linalg.norm(edges, axis=1)
    # Outward normal for a CCW polygon edge (dx, dy) is (dy, -dx) / len.
    out_normals = np.column_stack((edges[:, 1], -edges[:, 0])) / np.maximum(edge_lens[:, None], 1e-18)

    rel = com_2d[None, :] - hull_v
    # Half-space signed value: negative strictly inside, positive outside.
    halfspace_s = np.einsum('ij,ij->i', rel, out_normals)
    is_inside = bool(np.all(halfspace_s <= 1e-12))

    # Exact diameter across convex hull vertices.
    pair_diff = hull_v[:, None, :] - hull_v[None, :, :]
    diameter_m = float(np.sqrt(np.max(np.einsum('ijk,ijk->ij', pair_diff, pair_diff))))

    if is_inside:
        inward_margins = -halfspace_s
        nearest_slot = int(np.argmin(inward_margins))
        signed_margin_m = float(max(0.0, inward_margins[nearest_slot]))
        edge_n_2d = out_normals[nearest_slot]
        tip_2d = edge_n_2d
    else:
        # Exact Euclidean distance from com_2d to every polygon edge segment.
        t_proj = np.clip(
            np.einsum('ij,ij->i', rel, edges) / np.maximum(edge_lens * edge_lens, 1e-18),
            0.0,
            1.0,
        )
        closest_pts = hull_v + t_proj[:, None] * edges
        seg_diffs = com_2d[None, :] - closest_pts
        seg_dists = np.linalg.norm(seg_diffs, axis=1)
        closest_slot = int(np.argmin(seg_dists))
        signed_margin_m = -float(seg_dists[closest_slot])

        # Nearest violated edge outward normal (largest positive half-space overshoot).
        viol_slot = int(np.argmax(halfspace_s))
        edge_n_2d = out_normals[viol_slot]
        if seg_dists[closest_slot] > 1e-12:
            tip_2d = seg_diffs[closest_slot] / seg_dists[closest_slot]
        else:
            tip_2d = edge_n_2d

    strictly_inside = bool(signed_margin_m > 1e-9)
    return dict(
        is_inside_support=strictly_inside,
        will_tip_or_rock=not strictly_inside,
        signed_margin_m=_r(signed_margin_m, 6),
        signed_margin_mm=_r(signed_margin_m * 1000.0, 3),
        support_point_count=int(len(bottom_pts)),
        hull_vertex_count=k_verts,
        min_vertex_count=k_verts,
        support_patch_diameter_m=_r(diameter_m, 6),
        support_patch_diameter_mm=_r(diameter_m * 1000.0, 3),
        support_area_cm2=_r(area_cm2, 4),
        com_proj_2d_m=[_r(com_2d[0], 6), _r(com_2d[1], 6)],
        hull_vertices_2d_m=[[_r(v[0], 6), _r(v[1], 6)] for v in hull_v],
        nearest_edge_outward_normal_2d=[_r(edge_n_2d[0], 6), _r(edge_n_2d[1], 6)],
        nearest_edge_outward_normal_world=_to_world_dir(edge_n_2d),
        tip_direction_world=_to_world_dir(tip_2d),
        bottom_min_height_m=_r(min_h, 6),
        bottom_clearance_to_support_mm=clearance_mm,
        degenerate_reason=None,
    )
