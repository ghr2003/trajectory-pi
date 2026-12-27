"""Layered acyclic support-graph inference & first-principles Newtonian ballistic self-check for Pass 1.

Responsibilities (pluggable, zero hardware/task/object-name hardcoding):
1. SSOT closest-point-on-triangles primitive & exact triangle-AABB spatial pre-filtering (zero centroid bias).
2. Bidirectional load-bearing surface contact detection (``A`` lower vertices -> ``B`` upward load-bearing faces
   AND ``B`` upper vertices -> ``A`` downward bottom faces) that:
   - handles closed meshes using verified outward normals (never flipping bottom faces into fake top faces);
   - handles open-shell / non-watertight / UV-seam meshes gracefully by computing per-triangle normals;
   - filters load-bearing upward/downward faces BEFORE ``argmin`` so vertical side faces never mask top faces
     in equal-width / micro-penetrating stacks;
   - requires strictly positive horizontal footprint overlap so 0%-overlap side-grazing floating objects never
     forge support.
3. Frame-rate-independent hand-active support gating (based on real ``timestamps`` & contiguous contact runs) so
   hand-held wiping, brushing, and transient strike impact pauses keep unbroken ``grasp``, while set-down /
   pickup transitions connected to hand-free resting and sustained carrier riding resolve cleanly.
4. Acyclic layered DAG support propagation (``worktop`` / reviewed static -> tier 1 -> tier 2 -> ...),
   order-invariant tie-breaking by entity ID, post-debounce transitive grounding recomputation, and SSOT
   ``resolve_opening_initial_supports`` / ``validate_initial_support_dag`` shared across ``mocap_frontend.py``,
   ``run.py``, ``scene_adapter/adapter.py``, and ``scene_adapter/authored_geometry.py``.
5. First-principles Newtonian ballistic self-check on geometric CoM vertical motion:
   under pure free-fall (zero contact force), ``y(t) = z_CoM(t) + 0.5 * g * (t - t_s)^2`` is strictly affine in
   ``t`` regardless of frame rate, initial velocity, or off-origin tumbling; we reject any ``ballistic=True``
   phase whose exact Chebyshev minimax linear residual exceeds ``stationary_pos_m`` (zero arbitrary constants).
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.frozen.phase_interactions import (
    AIRBORNE_ROLES,
    REGIONS as SEMANTIC_REGIONS,
    REHEARSAL_SUPPORT_UPWARD_Z_MIN,
)


GRAVITY_M_S2 = 9.81
STANDARD_GRAVITY_M_S2 = GRAVITY_M_S2
# SSOT vertical support-contact clearances shared across Stage-F gravity audit & Stage-3 support_graph/mocap_frontend
DEFAULT_SUPPORT_CLEARANCE_M = 0.015
DEFAULT_INITIAL_SUPPORT_CLEARANCE_M = 0.025
# Same step-speed stillness thresholds already established in mocap_frontend._split_airborne_stationary_spans
_REL_STILL_LIN_SPEED_M_S = 0.02
_REL_STILL_ROT_SPEED_RAD_S = 0.25
# Minimal horizontal footprint overlap (0.1 mm) to rule out 0%-overlap exterior side-grazing contact
_MIN_HORIZONTAL_OVERLAP_M = 1e-4


def _dot3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 3D row-wise dot product avoiding ``np.einsum`` Python dispatch overhead."""
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def _closest_point_on_triangles_pairs(
    p: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    ab: np.ndarray,
    ac: np.ndarray,
    bc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized Christer Ericson closest point for ``K`` ``(point, triangle)`` pairs.

    Returns ``(d2_all, diff_all)`` with shapes ``(K,)`` and ``(K, 3)`` where ``diff_all = p - closest``.
    """
    ap = p - v0
    d1 = _dot3(ab, ap)
    d2 = _dot3(ac, ap)

    bp = p - v1
    d3 = _dot3(ab, bp)
    d4 = _dot3(ac, bp)

    cp = p - v2
    d5 = _dot3(ab, cp)
    d6 = _dot3(ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = va + vb + vc
    safe_denom = np.where(denom > 1e-18, denom, 1.0)
    v_face = np.where(denom > 1e-18, vb / safe_denom, 0.0)
    w_face = np.where(denom > 1e-18, vc / safe_denom, 0.0)
    closest = v0 + v_face[:, None] * ab + w_face[:, None] * ac

    r6 = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(r6):
        den6 = (d4[r6] - d3[r6]) + (d5[r6] - d6[r6])
        w6 = np.divide(d4[r6] - d3[r6], den6, out=np.zeros_like(den6), where=den6 > 1e-18)
        closest[r6] = v1[r6] + w6[:, None] * bc[r6]

    r5 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(r5):
        den5 = d2[r5] - d6[r5]
        w5 = np.divide(d2[r5], den5, out=np.zeros_like(den5), where=den5 > 1e-18)
        closest[r5] = v0[r5] + w5[:, None] * ac[r5]

    r4 = (d6 >= 0.0) & (d5 <= d6)
    if np.any(r4):
        closest[r4] = v2[r4]

    r3 = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(r3):
        den3 = d1[r3] - d3[r3]
        v3 = np.divide(d1[r3], den3, out=np.zeros_like(den3), where=den3 > 1e-18)
        closest[r3] = v0[r3] + v3[:, None] * ab[r3]

    r2 = (d3 >= 0.0) & (d4 <= d3)
    if np.any(r2):
        closest[r2] = v1[r2]

    r1 = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(r1):
        closest[r1] = v0[r1]

    diff = p - closest
    d2_all = _dot3(diff, diff)
    return d2_all, diff


def _closest_point_on_triangles(
    p: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    ab: np.ndarray,
    ac: np.ndarray,
    bc: np.ndarray,
) -> tuple[int, float, np.ndarray]:
    """Exact vectorized Christer Ericson closest point from 3D point ``p`` to ``F`` triangles."""
    d2_all, diff = _closest_point_on_triangles_pairs(
        np.broadcast_to(p[None, :], v0.shape), v0, v1, v2, ab, ac, bc
    )
    best_i = int(np.argmin(d2_all))
    return best_i, math.sqrt(float(d2_all[best_i])), diff[best_i]


def _debounce_label_1d(labels: Sequence[str | None], *, min_run: int = 2) -> list[str | None]:
    """Suppress isolated 1-frame flickers in a discrete label series without erasing genuine transitions."""
    out = list(labels)
    n = len(out)
    if n < 3 or min_run <= 1:
        return out
    changed = True
    while changed:
        changed = False
        i = 0
        while i < n:
            j = i + 1
            while j < n and out[j] == out[i]:
                j += 1
            if (j - i) < min_run and i > 0 and j < n and out[i - 1] == out[j]:
                for k in range(i, j):
                    out[k] = out[i - 1]
                changed = True
            i = j
    return out


class _MeshCache:
    """Precomputed per-object triangle geometry, normals (closed or open shell), and lazy spatial indices."""

    __slots__ = (
        "has_mesh",
        "normals_oriented",
        "verts_sub",
        "com_local",
        "v0",
        "v1",
        "v2",
        "ab",
        "ac",
        "bc",
        "face_unit",
        "tri_min",
        "tri_max",
        "_unique_ready",
        "_unique_face_verts",
        "_face_uvert_idx",
        "_spatial_ready",
        "_fine_idx",
        "_fine_max_r",
        "_fine_tree",
        "_coarse_idx",
        "_coarse_max_r",
        "_coarse_tree",
    )

    def __init__(self, verts_sub: np.ndarray, sidx: Mapping[str, Any]) -> None:
        vs = np.asarray(verts_sub, dtype=np.float64)
        self.verts_sub = vs
        aabb_mid = (
            0.5 * (np.min(vs, axis=0) + np.max(vs, axis=0))
            if len(vs) > 0
            else np.zeros(3, dtype=np.float64)
        )
        has_mesh = bool(sidx.get("has_mesh")) and sidx.get("v0") is not None and len(sidx["v0"]) > 0
        self.has_mesh = has_mesh
        self._unique_ready = False
        self._unique_face_verts = None
        self._face_uvert_idx = None
        self._spatial_ready = False
        self._fine_idx = self._coarse_idx = None
        self._fine_max_r = self._coarse_max_r = 0.0
        self._fine_tree = self._coarse_tree = None
        if not has_mesh:
            self.com_local = aabb_mid
            self.normals_oriented = False
            self.v0 = self.v1 = self.v2 = self.ab = self.ac = self.bc = self.face_unit = None
            self.tri_min = self.tri_max = None
            self._unique_ready = True
            self._spatial_ready = True
            return
        v0 = np.asarray(sidx["v0"], dtype=np.float64)
        v1 = np.asarray(sidx["v1"], dtype=np.float64)
        v2 = np.asarray(sidx["v2"], dtype=np.float64)
        ab = np.asarray(sidx["ab"], dtype=np.float64)
        ac = np.asarray(sidx["ac"], dtype=np.float64)
        bc = np.asarray(sidx["bc"], dtype=np.float64)
        fu = sidx.get("face_unit")
        if fu is not None and len(fu) == len(v0):
            self.face_unit = np.asarray(fu, dtype=np.float64)
            self.normals_oriented = True
            # Signed-volume tetrahedron centroid (100% invariant to non-uniform surface mesh tessellation! P2-2)
            o_ref = v0[0]
            p0, p1, p2 = v0 - o_ref, v1 - o_ref, v2 - o_ref
            vol6 = _dot3(p0, np.cross(p1, p2))
            total_vol6 = float(np.sum(vol6))
            if abs(total_vol6) > 1e-12:
                tet_c = 0.25 * (p0 + p1 + p2)
                self.com_local = o_ref + (vol6 @ tet_c) / total_vol6
            else:
                self.com_local = aabb_mid
        else:
            # Open-shell / non-watertight / UV-seam fallback: compute unit face normals directly (never crash!)
            raw_n = np.cross(ab, ac)
            n_mag = np.linalg.norm(raw_n, axis=1, keepdims=True)
            self.face_unit = np.divide(raw_n, n_mag, out=np.zeros_like(raw_n), where=n_mag > 1e-12)
            self.normals_oriented = False
            self.com_local = aabb_mid
        self.v0, self.v1, self.v2 = v0, v1, v2
        self.ab, self.ac, self.bc = ab, ac, bc
        self.tri_min = np.minimum(np.minimum(v0, v1), v2)
        self.tri_max = np.maximum(np.maximum(v0, v1), v2)

    def _ensure_unique_verts(self) -> None:
        if self._unique_ready:
            return
        self._unique_ready = True
        if not self.has_mesh:
            return
        all_pts = np.vstack([self.v0, self.v1, self.v2])
        finite_mask = np.all(np.isfinite(all_pts), axis=1)
        if not np.any(finite_mask):
            self._unique_face_verts = np.empty((0, 3), dtype=np.float64)
            self._face_uvert_idx = np.full((len(self.v0), 3), -1, dtype=np.int32)
            return
        finite_pts = all_pts[finite_mask]
        _, uniq_i, inv_f = np.unique(
            np.round(finite_pts * 1e6).astype(np.int64),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        inv = np.full(len(all_pts), -1, dtype=np.int32)
        inv[finite_mask] = inv_f.astype(np.int32, copy=False)
        self._unique_face_verts = finite_pts[uniq_i]
        self._face_uvert_idx = inv.reshape(3, len(self.v0)).T.astype(np.int32, copy=False)

    def _ensure_spatial_index(self) -> None:
        if self._spatial_ready:
            return
        self._spatial_ready = True
        if not self.has_mesh or len(self.v0) <= 64:
            return
        tri_center = 0.5 * (self.tri_min + self.tri_max)
        tri_half_r = 0.5 * np.linalg.norm(self.tri_max - self.tri_min, axis=1)
        if not (bool(np.all(np.isfinite(tri_center))) and bool(np.all(np.isfinite(tri_half_r)))):
            return
        r_cut = float(np.quantile(tri_half_r, 0.95))
        fine_idx = np.flatnonzero(tri_half_r <= r_cut)
        coarse_idx = np.flatnonzero(tri_half_r > r_cut)
        self._fine_idx = fine_idx
        self._fine_max_r = float(tri_half_r[fine_idx].max()) if len(fine_idx) else 0.0
        self._fine_tree = cKDTree(tri_center[fine_idx]) if len(fine_idx) else None
        self._coarse_idx = coarse_idx
        self._coarse_max_r = float(tri_half_r[coarse_idx].max()) if len(coarse_idx) else 0.0
        self._coarse_tree = cKDTree(tri_center[coarse_idx]) if len(coarse_idx) > 64 else None

    @property
    def fine_idx(self) -> np.ndarray | None:
        self._ensure_spatial_index()
        return self._fine_idx

    @property
    def fine_max_r(self) -> float:
        self._ensure_spatial_index()
        return self._fine_max_r

    @property
    def fine_tree(self) -> cKDTree | None:
        self._ensure_spatial_index()
        return self._fine_tree

    @property
    def coarse_idx(self) -> np.ndarray | None:
        self._ensure_spatial_index()
        return self._coarse_idx

    @property
    def coarse_max_r(self) -> float:
        self._ensure_spatial_index()
        return self._coarse_max_r

    @property
    def coarse_tree(self) -> cKDTree | None:
        self._ensure_spatial_index()
        return self._coarse_tree

    def unique_vertices_for_faces(self, face_idx: np.ndarray) -> np.ndarray:
        """Return deduplicated local vertices belonging to ``face_idx`` in O(|face_idx| + U)."""
        if not self.has_mesh or len(face_idx) == 0:
            return np.empty((0, 3), dtype=np.float64)
        self._ensure_unique_verts()
        if len(self._unique_face_verts) == 0:
            return np.empty((0, 3), dtype=np.float64)
        idx = self._face_uvert_idx[face_idx]
        valid = idx[idx >= 0]
        if len(valid) == 0:
            return np.empty((0, 3), dtype=np.float64)
        used = np.zeros(len(self._unique_face_verts), dtype=bool)
        used[valid] = True
        return self._unique_face_verts[used]


def _select_candidate_vertices(
    verts_world: np.ndarray,
    other_aabb_min: np.ndarray,
    other_aabb_max: np.ndarray,
    tol_m: float,
    *,
    prefer_high_z: bool = False,
    z_upper_bound: float | None = None,
    z_lower_bound: float | None = None,
    max_queries: int = 128,
) -> np.ndarray:
    """Filter vertices within ``other``'s inflated AABB and optional z-band, prioritized by bottom/top extremity."""
    in_box = (
        (verts_world[:, 0] >= other_aabb_min[0] - tol_m)
        & (verts_world[:, 0] <= other_aabb_max[0] + tol_m)
        & (verts_world[:, 1] >= other_aabb_min[1] - tol_m)
        & (verts_world[:, 1] <= other_aabb_max[1] + tol_m)
        & (verts_world[:, 2] >= other_aabb_min[2] - tol_m)
        & (verts_world[:, 2] <= other_aabb_max[2] + tol_m)
    )
    if z_upper_bound is not None:
        in_box &= verts_world[:, 2] <= float(z_upper_bound)
    if z_lower_bound is not None:
        in_box &= verts_world[:, 2] >= float(z_lower_bound)
    cand = verts_world[in_box]
    if len(cand) <= max_queries:
        return cand
    # Stratified extreme + uniform-strided sampling prevents dense non-contacting skirts/walls from starving ledges!
    order = np.argsort(-cand[:, 2] if prefer_high_z else cand[:, 2])
    half = max_queries // 2
    head_idx = order[:half]
    rem = order[half:]
    tail_take = max_queries - len(head_idx)
    if tail_take > 0 and len(rem) > 0:
        stride_pos = np.linspace(0, len(rem) - 1, min(tail_take, len(rem)), dtype=np.int64)
        picked = np.concatenate([head_idx, rem[stride_pos]])
    else:
        picked = head_idx
    return cand[picked]


def _flatten_ball_hits(
    hits: Sequence[Sequence[int]],
    bucket_face_idx: np.ndarray,
    face_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten ``cKDTree.query_ball_point`` output into masked ``(pair_q, pair_f)`` 1D arrays."""
    n_q = len(hits)
    counts = np.fromiter(map(len, hits), dtype=np.int64, count=n_q)
    total = int(counts.sum())
    if total == 0:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty
    flat_local = np.fromiter(itertools.chain.from_iterable(hits), dtype=np.int64, count=total)
    pair_f = bucket_face_idx[flat_local]
    keep = face_mask[pair_f]
    if not np.any(keep):
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty
    pair_q = np.repeat(np.arange(n_q, dtype=np.int64), counts)
    return pair_q[keep], pair_f[keep]


def _reduce_filtered_pairs_ericson(
    q_loc_batch: np.ndarray,
    mesh: _MeshCache,
    pq_w: np.ndarray,
    pf_w: np.ndarray,
    tol_f: float,
    best_d2: np.ndarray,
    results: list[tuple[int, float, np.ndarray] | None],
) -> None:
    """Evaluate exact Ericson point-to-triangle distance on already AABB-filtered ``(pq_w, pf_w)`` pairs."""
    if len(pq_w) == 0:
        return
    tol_sq_loose = (tol_f + 1e-12) * (tol_f + 1e-12)
    d2_all, diff_all = _closest_point_on_triangles_pairs(
        q_loc_batch[pq_w],
        mesh.v0[pf_w],
        mesh.v1[pf_w],
        mesh.v2[pf_w],
        mesh.ab[pf_w],
        mesh.ac[pf_w],
        mesh.bc[pf_w],
    )
    hit_idx = np.flatnonzero(d2_all <= tol_sq_loose)
    if len(hit_idx) == 0:
        return
    hq = pq_w[hit_idx]
    hf = pf_w[hit_idx]
    hd2 = d2_all[hit_idx]
    hdiff = diff_all[hit_idx]
    order = np.lexsort((hd2, hq))
    hq_s = hq[order]
    first = np.empty(len(hq_s), dtype=bool)
    first[0] = True
    first[1:] = hq_s[1:] != hq_s[:-1]
    for pos in np.flatnonzero(first):
        idx = int(order[pos])
        qi = int(hq[idx])
        d2_val = float(hd2[idx])
        if d2_val < best_d2[qi]:
            dist_m = math.sqrt(d2_val)
            if dist_m <= tol_f:
                best_d2[qi] = d2_val
                results[qi] = (int(hf[idx]), dist_m, hdiff[idx])


def _reduce_candidate_pairs_chunked(
    q_loc_batch: np.ndarray,
    mesh: _MeshCache,
    pair_q: np.ndarray,
    pair_f: np.ndarray,
    tol_f: float,
    *,
    chunk_size: int = 65536,
) -> list[tuple[int, float, np.ndarray] | None]:
    """Vectorized AABB filter + exact Ericson triangle distance + per-query min reduction."""
    n_q = len(q_loc_batch)
    results: list[tuple[int, float, np.ndarray] | None] = [None] * n_q
    n_pairs = len(pair_q)
    if n_pairs == 0:
        return results

    tol_sq_aabb = tol_f * tol_f + 1e-12
    best_d2 = np.full(n_q, float("inf"), dtype=np.float64)
    tri_min = mesh.tri_min
    tri_max = mesh.tri_max

    for start in range(0, n_pairs, chunk_size):
        end = min(n_pairs, start + chunk_size)
        pq = pair_q[start:end]
        pf = pair_f[start:end]
        pts = q_loc_batch[pq]
        tmin = tri_min[pf]
        tmax = tri_max[pf]
        dx = np.maximum(0.0, np.maximum(tmin[:, 0] - pts[:, 0], pts[:, 0] - tmax[:, 0]))
        dy = np.maximum(0.0, np.maximum(tmin[:, 1] - pts[:, 1], pts[:, 1] - tmax[:, 1]))
        dz = np.maximum(0.0, np.maximum(tmin[:, 2] - pts[:, 2], pts[:, 2] - tmax[:, 2]))
        within = (dx * dx + dy * dy + dz * dz) <= tol_sq_aabb
        if np.any(within):
            _reduce_filtered_pairs_ericson(q_loc_batch, mesh, pq[within], pf[within], tol_f, best_d2, results)
    return results


def _reduce_subset_broadcast_aabb(
    q_loc_batch: np.ndarray,
    mesh: _MeshCache,
    sub_idx: np.ndarray,
    tol_f: float,
    *,
    face_chunk: int = 1024,
) -> list[tuple[int, float, np.ndarray] | None]:
    """Exact L2-cache-friendly 2D AABB broadcast ``(Q, M_chunk)`` + batch Ericson distance."""
    n_q = len(q_loc_batch)
    results: list[tuple[int, float, np.ndarray] | None] = [None] * n_q
    n_sub = len(sub_idx)
    if n_q == 0 or n_sub == 0:
        return results

    tol_sq_aabb = tol_f * tol_f + 1e-12
    best_d2 = np.full(n_q, float("inf"), dtype=np.float64)
    qx = q_loc_batch[:, 0:1]
    qy = q_loc_batch[:, 1:2]
    qz = q_loc_batch[:, 2:3]
    tri_min = mesh.tri_min
    tri_max = mesh.tri_max

    for start in range(0, n_sub, face_chunk):
        end = min(n_sub, start + face_chunk)
        f_chunk = sub_idx[start:end]
        tmin = tri_min[f_chunk]
        tmax = tri_max[f_chunk]
        dx = np.maximum(0.0, np.maximum(tmin[:, 0] - qx, qx - tmax[:, 0]))
        d2 = dx * dx
        dy = np.maximum(0.0, np.maximum(tmin[:, 1] - qy, qy - tmax[:, 1]))
        d2 += dy * dy
        dz = np.maximum(0.0, np.maximum(tmin[:, 2] - qz, qz - tmax[:, 2]))
        d2 += dz * dz
        pq_w, pf_rel = np.nonzero(d2 <= tol_sq_aabb)
        if len(pq_w) > 0:
            _reduce_filtered_pairs_ericson(
                q_loc_batch, mesh, pq_w, f_chunk[pf_rel], tol_f, best_d2, results
            )
    return results


def _query_batch_closest_on_faces(
    q_loc_batch: np.ndarray,
    mesh: _MeshCache,
    face_idx: np.ndarray,
    tol_m: float,
    *,
    face_mask: np.ndarray | None = None,
) -> list[tuple[int, float, np.ndarray] | None]:
    """Exact batch closest-point query from ``q_loc_batch`` (Q, 3) to ``face_idx`` within ``tol_m``.

    - Non-finite query rows return ``None`` individually without suppressing finite sibling rows.
    - When ``face_mask`` is supplied, ``face_idx`` is intersected with ``face_mask`` upfront.
    - After batch-AABB culling of surviving faces, routes by exact 3D ball-volume pruning ratio:
      if ``len(sub_idx) > 256`` and the query ball spans ``< 1/3`` of the surviving faces' AABB
      volume, uses the exact 2-bucket triangle-inequality ``cKDTree`` (zero false negatives because
      ``||q - tri_center||_2 <= dist_aabb(q, tri) + tri_half_r``); otherwise uses L2-cache-chunked
      2D vectorized AABB broadcasting directly. Both paths evaluate exact vectorized Ericson
      point-to-triangle distance with mathematically identical results.
    """
    n_q = len(q_loc_batch)
    if not mesh.has_mesh or n_q == 0 or len(face_idx) == 0:
        return [None] * n_q

    if face_mask is not None:
        face_idx = face_idx[face_mask[face_idx]]
        if len(face_idx) == 0:
            return [None] * n_q

    tol_f = float(tol_m)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        return [None] * n_q

    finite_rows = np.all(np.isfinite(q_loc_batch), axis=1)
    if not np.all(finite_rows):
        if not np.any(finite_rows):
            return [None] * n_q
        valid_pos = np.flatnonzero(finite_rows)
        sub_res = _query_batch_closest_on_faces(q_loc_batch[valid_pos], mesh, face_idx, tol_f)
        out: list[tuple[int, float, np.ndarray] | None] = [None] * n_q
        for local_i, orig_i in enumerate(valid_pos):
            out[int(orig_i)] = sub_res[local_i]
        return out

    # Fast batch-AABB pre-filter on allowed faces (O(|face_idx|) single C-level pass)
    pad = tol_f + 1e-6
    q_min = np.min(q_loc_batch, axis=0) - pad
    q_max = np.max(q_loc_batch, axis=0) + pad
    tmin_f = mesh.tri_min[face_idx]
    tmax_f = mesh.tri_max[face_idx]
    keep = (
        (tmax_f[:, 0] >= q_min[0])
        & (tmin_f[:, 0] <= q_max[0])
        & (tmax_f[:, 1] >= q_min[1])
        & (tmin_f[:, 1] <= q_max[1])
        & (tmax_f[:, 2] >= q_min[2])
        & (tmin_f[:, 2] <= q_max[2])
    )
    sub_idx = face_idx[keep]
    if len(sub_idx) == 0:
        return [None] * n_q

    # First-principles spatial pruning criterion: cKDTree ball query beats direct 2D AABB broadcast
    # iff the query ball volume covers a small fraction (< 1/3) of the surviving faces' 3D AABB,
    # avoiding ball-list overhead on compact meshes (where the ball spans the whole object).
    use_kdtree = False
    if len(sub_idx) > 256 and mesh.fine_tree is not None:
        ball_diam = 2.0 * (tol_f + mesh.fine_max_r + 2e-6)
        sub_span = np.max(tmax_f[keep], axis=0) - np.min(tmin_f[keep], axis=0)
        frac_xyz = np.minimum(1.0, ball_diam / np.maximum(sub_span, ball_diam))
        use_kdtree = float(frac_xyz[0] * frac_xyz[1] * frac_xyz[2]) < (1.0 / 3.0)

    if not use_kdtree:
        return _reduce_subset_broadcast_aabb(q_loc_batch, mesh, sub_idx, tol_f)

    sub_mask = np.zeros(len(mesh.v0), dtype=bool)
    sub_mask[sub_idx] = True

    # Add 2e-6m slack above tol_m + half_r to strictly dominate sqrt(tol_m^2 + 1e-12) and IEEE-754 rounding
    fine_hits = mesh.fine_tree.query_ball_point(q_loc_batch, r=tol_f + mesh.fine_max_r + 2e-6)
    pq_parts: list[np.ndarray] = []
    pf_parts: list[np.ndarray] = []
    pq_f, pf_f = _flatten_ball_hits(fine_hits, mesh.fine_idx, sub_mask)
    if len(pq_f) > 0:
        pq_parts.append(pq_f)
        pf_parts.append(pf_f)

    coarse_idx = mesh.coarse_idx
    coarse_box = (
        coarse_idx[sub_mask[coarse_idx]]
        if (coarse_idx is not None and len(coarse_idx) > 0)
        else np.empty((0,), dtype=np.int64)
    )
    if len(coarse_box) > 64 and mesh.coarse_tree is not None:
        coarse_hits = mesh.coarse_tree.query_ball_point(q_loc_batch, r=tol_f + mesh.coarse_max_r + 2e-6)
        pq_c, pf_c = _flatten_ball_hits(coarse_hits, coarse_idx, sub_mask)
        if len(pq_c) > 0:
            pq_parts.append(pq_c)
            pf_parts.append(pf_c)
    elif len(coarse_box) > 0:
        pq_parts.append(np.repeat(np.arange(n_q, dtype=np.int64), len(coarse_box)))
        pf_parts.append(np.tile(coarse_box, n_q))

    if not pq_parts:
        return [None] * n_q
    pair_q = pq_parts[0] if len(pq_parts) == 1 else np.concatenate(pq_parts)
    pair_f = pf_parts[0] if len(pf_parts) == 1 else np.concatenate(pf_parts)
    return _reduce_candidate_pairs_chunked(q_loc_batch, mesh, pair_q, pair_f, tol_f)


def _closest_on_filtered_faces(
    q_loc: np.ndarray,
    mesh: _MeshCache,
    face_idx: np.ndarray,
    tol_m: float,
) -> tuple[int, float, np.ndarray] | None:
    """Exact closest point from ``q_loc`` to ``face_idx``, pre-filtered strictly by triangle AABB (zero centroid bias)."""
    return _query_batch_closest_on_faces(q_loc[None, :], mesh, face_idx, tol_m)[0]


def _open_shell_has_roof_above(
    mesh_b: _MeshCache,
    up_idx_b: np.ndarray,
    R_b: np.ndarray,
    t_b: np.ndarray,
    xy_world: np.ndarray,
    z_world: float,
    tol_m: float,
) -> bool:
    """Return True if unoriented open-shell ``mesh_b`` has a load-bearing face above ``(xy_world, z_world)``."""
    if len(up_idx_b) == 0:
        return False
    w0 = mesh_b.v0[up_idx_b] @ R_b.T + t_b[None, :]
    w1 = mesh_b.v1[up_idx_b] @ R_b.T + t_b[None, :]
    w2 = mesh_b.v2[up_idx_b] @ R_b.T + t_b[None, :]
    z_max = np.maximum(np.maximum(w0[:, 2], w1[:, 2]), w2[:, 2])
    cand = np.flatnonzero(z_max > z_world + tol_m)
    if len(cand) == 0:
        return False
    px, py = float(xy_world[0]), float(xy_world[1])
    a = w0[cand]
    b = w1[cand]
    c = w2[cand]
    x_min = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0]) - 1e-5
    x_max = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0]) + 1e-5
    y_min = np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1]) - 1e-5
    y_max = np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1]) + 1e-5
    in_bb = (px >= x_min) & (px <= x_max) & (py >= y_min) & (py <= y_max)
    if not np.any(in_bb):
        return False
    a, b, c = a[in_bb], b[in_bb], c[in_bb]
    v0x, v0y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    v1x, v1y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    v2x, v2y = px - a[:, 0], py - a[:, 1]
    det = v0x * v1y - v1x * v0y
    valid = np.abs(det) > 1e-12
    if not np.any(valid):
        return False
    a, b, c = a[valid], b[valid], c[valid]
    v0x, v0y, v1x, v1y, v2x, v2y, det = (
        v0x[valid], v0y[valid], v1x[valid], v1y[valid], v2x[valid], v2y[valid], det[valid]
    )
    u = (v2x * v1y - v1x * v2y) / det
    v = (v0x * v2y - v2x * v0y) / det
    inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
    if not np.any(inside):
        return False
    z_roof = a[inside, 2] + u[inside] * (b[inside, 2] - a[inside, 2]) + v[inside] * (c[inside, 2] - a[inside, 2])
    return bool(np.any(z_roof > z_world + tol_m))


def _has_upward_support_contact(
    *,
    verts_a_world: np.ndarray,
    com_a_world: np.ndarray,
    pose_a: np.ndarray,
    mesh_a: _MeshCache,
    aabb_a_min: np.ndarray,
    aabb_a_max: np.ndarray,
    verts_b_world: np.ndarray,
    com_b_world: np.ndarray,
    pose_b: np.ndarray,
    mesh_b: _MeshCache,
    aabb_b_min: np.ndarray,
    aabb_b_max: np.ndarray,
    tol_m: float,
    upward_z_min: float,
    max_queries: int = 128,
    precomputed_up_b: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    precomputed_down_a: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[bool, float]:
    """Bidirectional exact load-bearing support contact check: does ``A`` rest on ``B``?

    Checks BOTH:
      1. ``A`` lower vertices -> ``B`` upward load-bearing faces (pre-filtered by ``n_B_z >= upward_z_min`` for closed
         meshes, ``|n_B_z| >= upward_z_min`` for open shells);
      2. ``B`` upper vertices -> ``A`` downward bottom faces (pre-filtered by ``n_A_z <= -upward_z_min`` for closed
         meshes, ``|n_A_z| >= upward_z_min`` for open shells) — handles large sparse trays on small supports!

    Invariants:
    - Closed-mesh normals are NEVER flipped (prevents underside/bottom faces from masquerading as top faces).
    - Requires strictly positive 2D horizontal AABB overlap (``> _MIN_HORIZONTAL_OVERLAP_M``) so 0%-overlap
      side-grazing floating boxes cannot forge support.
    """
    # Strictly positive horizontal footprint overlap required for vertical gravity support
    ov_x = min(float(aabb_a_max[0]), float(aabb_b_max[0])) - max(float(aabb_a_min[0]), float(aabb_b_min[0]))
    ov_y = min(float(aabb_a_max[1]), float(aabb_b_max[1])) - max(float(aabb_a_min[1]), float(aabb_b_min[1]))
    if ov_x <= _MIN_HORIZONTAL_OVERLAP_M or ov_y <= _MIN_HORIZONTAL_OVERLAP_M:
        return False, float("inf")
    if float(aabb_a_min[2]) > float(aabb_b_max[2]) + tol_m:
        return False, float("inf")
    if float(aabb_a_max[2]) < float(aabb_b_min[2]) - tol_m:
        return False, float("inf")

    best_dist = float("inf")
    found = False
    com_a_z = float(com_a_world[2])
    min_a_z = float(aabb_a_min[2])

    # Direction 1: A's lower vertices -> B's upward load-bearing faces
    up_idx_b = np.empty((0,), dtype=np.int64)
    up_mask_b: np.ndarray | None = None
    up_verts_b_loc: np.ndarray | None = None
    if mesh_b.has_mesh:
        R_b = pose_b[:3, :3]
        t_b = pose_b[:3, 3]
        if precomputed_up_b is not None:
            up_idx_b, up_mask_b, up_verts_b_loc = precomputed_up_b
        else:
            n_b_world_z = R_b[2, :] @ mesh_b.face_unit.T
            if mesh_b.normals_oriented:
                up_mask_b = n_b_world_z >= upward_z_min
            else:
                up_mask_b = np.abs(n_b_world_z) >= upward_z_min
            up_idx_b = np.flatnonzero(up_mask_b)
        b_thick_z = float(aabb_b_max[2] - aabb_b_min[2])
        if len(up_idx_b) > 0:
            cand_a = _select_candidate_vertices(
                verts_a_world,
                aabb_b_min,
                aabb_b_max,
                tol_m,
                prefer_high_z=False,
                z_upper_bound=com_a_z + tol_m,
                max_queries=max_queries,
            )
            if len(cand_a) > 0:
                q_a_loc = (cand_a - t_b[None, :]) @ R_b
                hits_a = _query_batch_closest_on_faces(
                    q_a_loc, mesh_b, up_idx_b, tol_m, face_mask=up_mask_b
                )
                for qi, hit in enumerate(hits_a):
                    if hit is None:
                        continue
                    _fi, d_m, diff_loc = hit
                    closest_world = t_b + R_b @ (q_a_loc[qi] - diff_loc)
                    patch_z = float(closest_world[2])
                    if com_a_z <= patch_z + 1e-4:
                        continue
                    # For unoriented open shells, ensure vertex sits near/above surface and reject thick overhang undersides
                    # while preserving open-top containers (e.g. elevated/hand-held single-layer bowls with no roof above)
                    if not mesh_b.normals_oriented:
                        v_z = float(cand_a[qi, 2])
                        if v_z < patch_z - tol_m:
                            continue
                        if patch_z > min_a_z + max(tol_m, 0.5 * (com_a_z - min_a_z)):
                            continue
                        if (
                            b_thick_z > 2.0 * tol_m
                            and float(aabb_b_min[2]) > tol_m
                            and patch_z <= float(aabb_b_min[2]) + 1e-4
                            and v_z <= patch_z + 1e-4
                        ):
                            has_roof = _open_shell_has_roof_above(
                                mesh_b, up_idx_b, R_b, t_b, closest_world[:2], patch_z, tol_m
                            )
                            is_upward_protrusion = (v_z > min_a_z + 1e-4) and (min_a_z < patch_z - 1e-4)
                            if has_roof or is_upward_protrusion:
                                continue
                    if d_m < best_dist:
                        best_dist = d_m
                        found = True

    # Direction 2: B's load-bearing upward-face vertices -> A's downward load-bearing bottom faces
    # (handles large sparse trays resting on low decks of asymmetric/high-backed stands without com_b_z clipping!)
    if mesh_a.has_mesh:
        R_a = pose_a[:3, :3]
        t_a = pose_a[:3, 3]
        down_mask_a: np.ndarray | None = None
        if precomputed_down_a is not None:
            down_idx_a, down_mask_a = precomputed_down_a
        else:
            n_a_world_z = R_a[2, :] @ mesh_a.face_unit.T
            if mesh_a.normals_oriented:
                down_mask_a = n_a_world_z <= -upward_z_min
            else:
                down_mask_a = np.abs(n_a_world_z) >= upward_z_min
            down_idx_a = np.flatnonzero(down_mask_a)
        if len(down_idx_a) > 0:
            if mesh_b.has_mesh and len(up_idx_b) > 0:
                R_b = pose_b[:3, :3]
                t_b = pose_b[:3, 3]
                if up_verts_b_loc is None:
                    up_verts_b_loc = mesh_b.unique_vertices_for_faces(up_idx_b)
                b_support_verts_w = up_verts_b_loc @ R_b.T + t_b[None, :]
            elif not mesh_b.has_mesh:
                b_support_verts_w = verts_b_world
            else:
                b_support_verts_w = np.empty((0, 3), dtype=np.float64)
            if len(b_support_verts_w) > 0:
                cand_b = _select_candidate_vertices(
                    b_support_verts_w,
                    aabb_a_min,
                    aabb_a_max,
                    tol_m,
                    prefer_high_z=True,
                    z_upper_bound=com_a_z - 1e-4,
                    max_queries=max_queries,
                )
            else:
                cand_b = np.empty((0, 3), dtype=np.float64)
            if len(cand_b) > 0:
                q_b_loc = (cand_b - t_a[None, :]) @ R_a
                hits_b = _query_batch_closest_on_faces(
                    q_b_loc, mesh_a, down_idx_a, tol_m, face_mask=down_mask_a
                )
                b_thick_z = float(aabb_b_max[2] - aabb_b_min[2])
                for qi, hit in enumerate(hits_b):
                    if hit is None:
                        continue
                    _fi, d_m, diff_loc = hit
                    closest_world = t_a + R_a @ (q_b_loc[qi] - diff_loc)
                    patch_z = float(closest_world[2])
                    if com_a_z <= patch_z + 1e-4:
                        continue
                    if not mesh_b.normals_oriented and b_thick_z > 2.0 * tol_m and float(aabb_b_min[2]) > tol_m:
                        cb_z = float(cand_b[qi, 2])
                        if cb_z <= float(aabb_b_min[2]) + 1e-4:
                            if mesh_b.has_mesh and _open_shell_has_roof_above(
                                mesh_b, up_idx_b, pose_b[:3, :3], pose_b[:3, 3], cand_b[qi, :2], cb_z, tol_m
                            ):
                                continue
                    if not mesh_a.normals_oriented:
                        v_b_z = float(cand_b[qi, 2])
                        if v_b_z > patch_z + tol_m:
                            continue
                        if patch_z > min_a_z + max(tol_m, 0.5 * (com_a_z - min_a_z)):
                            continue
                    if d_m < best_dist:
                        best_dist = d_m
                        found = True

    if found:
        return True, float(best_dist)

    # Point-cloud fallback ONLY when neither A nor B has triangle faces
    if not mesh_a.has_mesh and not mesh_b.has_mesh:
        cand_a = _select_candidate_vertices(
            verts_a_world,
            aabb_b_min,
            aabb_b_max,
            tol_m,
            prefer_high_z=False,
            z_upper_bound=com_a_z + tol_m,
            max_queries=max_queries,
        )
        if len(cand_a) > 0 and len(verts_b_world) > 0:
            # Restrict B support points to upper portion of B and strictly below A's CoM
            b_top = verts_b_world[verts_b_world[:, 2] >= float(com_b_world[2]) - tol_m]
            if len(b_top) > 0:
                diff_mat = cand_a[:, None, :] - b_top[None, :, :]
                d2_mat = np.einsum("ijk,ijk->ij", diff_mat, diff_mat)
                flat_i = int(np.argmin(d2_mat))
                ai, bi = divmod(flat_i, len(b_top))
                d_m = math.sqrt(float(d2_mat[ai, bi]))
                patch_z = float(b_top[bi, 2])
                if d_m <= tol_m and com_a_z > patch_z + 1e-4 and float(cand_a[ai, 2]) >= patch_z - tol_m:
                    return True, float(d_m)

    return False, float("inf")


def _rot_geodesic_angles_from_ref(R_seg: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Exact geodesic rotation angles ``arccos((trace(R_k @ R_ref^T) - 1) / 2)`` in radians."""
    tr = np.einsum("tij,ij->t", R_seg, R_ref)
    return np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))


def _window_is_relatively_still(
    p_seg: np.ndarray,
    R_seg: np.ndarray,
    dt_win: float,
    *,
    stationary_pos_m: float,
    stationary_rot_rad: float,
) -> bool:
    """Check whether relative pose over window ``[w0, w1]`` stays within continuous stillness bounds.

    Uses the existing speed/displacement bounds (``stationary_pos_m``, ``stationary_rot_rad``,
    ``_REL_STILL_LIN_SPEED_M_S``, ``_REL_STILL_ROT_SPEED_RAD_S``) with zero new constants:
    for ``dt_win >= tau`` the limit equals ``stationary_*``; for shorter runs it scales smoothly
    as ``speed_lim * dt_win``. Uses a 2-pass diameter check so back-and-forth oscillation within
    the window is caught without inflating 3D isotropic noise.
    """
    if dt_win > 1e-9:
        lin_lim = min(float(stationary_pos_m), float(_REL_STILL_LIN_SPEED_M_S) * float(dt_win))
        rot_lim = min(float(stationary_rot_rad), float(_REL_STILL_ROT_SPEED_RAD_S) * float(dt_win))
    else:
        lin_lim = float(stationary_pos_m)
        rot_lim = float(stationary_rot_rad)
    d0 = np.linalg.norm(p_seg - p_seg[0], axis=-1)
    far_p = int(np.argmax(d0))
    pos_disp = float(d0[far_p])
    if pos_disp <= lin_lim and far_p > 0:
        pos_disp = max(pos_disp, float(np.linalg.norm(p_seg - p_seg[far_p], axis=-1).max()))
    if pos_disp > lin_lim:
        return False
    a0 = _rot_geodesic_angles_from_ref(R_seg, R_seg[0])
    far_r = int(np.argmax(a0))
    rot_disp = float(a0[far_r])
    if rot_disp <= rot_lim and far_r > 0:
        rot_disp = max(rot_disp, float(_rot_geodesic_angles_from_ref(R_seg, R_seg[far_r]).max()))
    return bool(rot_disp <= rot_lim)


def _compute_relative_still_steps(
    p_rel: np.ndarray,
    R_rel: np.ndarray,
    ts: np.ndarray,
    dt_steps: np.ndarray,
) -> np.ndarray:
    """SSOT frame-rate-independent relative-stillness step mask shared by passive mask & support graph.

    Bridges an isolated 1-step tracking jitter spike flanked by two still steps (``True, False, True``)
    ONLY when the 3-step average velocity across ``[k-1, k+2]`` remains within the exact same speed
    bounds — preserving real mocap resting stability while strictly rejecting continuous sliding,
    twisting, and high-frequency small-amplitude sinusoidal scrubbing at any frame rate.
    """
    n_frames = int(len(ts))
    if n_frames <= 1:
        return np.zeros((0,), dtype=bool)
    step_lin_spd = np.linalg.norm(np.diff(p_rel, axis=0), axis=-1) / dt_steps
    tr_step = np.einsum("tij,tij->t", R_rel[1:], R_rel[:-1])
    step_rot_spd = np.arccos(np.clip(0.5 * (tr_step - 1.0), -1.0, 1.0)) / dt_steps
    raw_still = (step_lin_spd <= _REL_STILL_LIN_SPEED_M_S) & (step_rot_spd <= _REL_STILL_ROT_SPEED_RAD_S)
    if len(raw_still) < 3:
        return raw_still
    out = raw_still.copy()
    cand = (~raw_still[1:-1]) & raw_still[:-2] & raw_still[2:]
    for k in np.flatnonzero(cand) + 1:
        dt_span = float(ts[k + 2] - ts[k - 1])
        if dt_span <= 1e-9:
            continue
        lin_span = float(np.linalg.norm(p_rel[k + 2] - p_rel[k - 1])) / dt_span
        tr_span = float(np.einsum("ij,ij->", R_rel[k + 2], R_rel[k - 1]))
        rot_span = float(math.acos(max(-1.0, min(1.0, 0.5 * (tr_span - 1.0))))) / dt_span
        if lin_span <= _REL_STILL_LIN_SPEED_M_S and rot_span <= _REL_STILL_ROT_SPEED_RAD_S:
            out[k] = True
    return out


def _mark_still_subruns_in_contact_run(
    out_col: np.ndarray,
    p_rel: np.ndarray,
    R_rel: np.ndarray,
    ts: np.ndarray,
    step_still: np.ndarray,
    r0: int,
    r1: int,
    *,
    stationary_pos_m: float,
    stationary_rot_rad: float,
    min_run: int,
) -> None:
    """SSOT contiguous relative-stillness sub-run detector shared by ``carrier_ride_allowed`` and
    ``compute_passive_env_support_mask``.

    Guarantees ``rel_still_at_frame`` (with ``min_run >= 2``) is strictly a subset of
    ``carrier_ride_allowed`` (``min_run = 2``), eliminating any SSOT split while accurately
    detecting both short motionless rests flanked by set-down/lift transitions and long rests
    subject to ultra-slow multi-second camera drift.
    """
    if r0 == r1:
        if min_run <= 1:
            out_col[r0] = True
        return

    full_dt = max(
        float(stationary_pos_m) / float(_REL_STILL_LIN_SPEED_M_S),
        float(stationary_rot_rad) / float(_REL_STILL_ROT_SPEED_RAD_S),
    )
    half_dt = 0.5 * full_dt
    eff_min_run = max(2, int(min_run))

    sub_i = r0
    while sub_i <= r1:
        if sub_i < r1 and not bool(step_still[sub_i]):
            sub_i += 1
            continue
        sub_e = sub_i
        while sub_e < r1 and bool(step_still[sub_e]):
            sub_e += 1
        if (sub_e - sub_i + 1) >= eff_min_run:
            sub_ts = ts[sub_i : sub_e + 1]
            sub_dur = float(sub_ts[-1] - sub_ts[0])
            if _window_is_relatively_still(
                p_rel[sub_i : sub_e + 1],
                R_rel[sub_i : sub_e + 1],
                sub_dur,
                stationary_pos_m=float(stationary_pos_m),
                stationary_rot_rad=float(stationary_rot_rad),
            ):
                out_col[sub_i : sub_e + 1] = True
            elif sub_dur > full_dt + 1e-9:
                for ti in range(sub_i, sub_e + 1):
                    t_cur = float(ts[ti])
                    win_spans: list[tuple[int, int]] = []
                    for t_lo, t_hi in (
                        (t_cur - full_dt, t_cur),
                        (t_cur - half_dt, t_cur + half_dt),
                        (t_cur, t_cur + full_dt),
                    ):
                        if t_lo < float(sub_ts[0]):
                            t_lo = float(sub_ts[0])
                            t_hi = min(float(sub_ts[-1]), t_lo + full_dt)
                        elif t_hi > float(sub_ts[-1]):
                            t_hi = float(sub_ts[-1])
                            t_lo = max(float(sub_ts[0]), t_hi - full_dt)
                        w0 = sub_i + int(np.searchsorted(sub_ts, t_lo, side="right")) - 1
                        w0 = max(sub_i, min(ti, w0))
                        w1 = sub_i + int(np.searchsorted(sub_ts, t_hi, side="left"))
                        w1 = min(sub_e, max(ti, w1))
                        if (w1 - w0 + 1) >= eff_min_run and (w0, w1) not in win_spans:
                            win_spans.append((w0, w1))
                    for w0, w1 in win_spans:
                        if _window_is_relatively_still(
                            p_rel[w0 : w1 + 1],
                            R_rel[w0 : w1 + 1],
                            float(ts[w1] - ts[w0]),
                            stationary_pos_m=float(stationary_pos_m),
                            stationary_rot_rad=float(stationary_rot_rad),
                        ):
                            out_col[ti] = True
                            break
        sub_i = sub_e + 1


def _compute_relative_support_gates(
    *,
    object_poses: np.ndarray,
    timestamps: np.ndarray,
    pair_contact: np.ndarray,
    has_hand: np.ndarray,
    stationary_pos_m: float,
    stationary_rot_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Frame-rate-independent relative-motion gates for (1) hand-active support and (2) airborne carrier riding.

    Returns ``(hand_sup_allowed, carrier_ride_allowed)`` boolean masks of shape ``(T, O, O)``:
    - ``hand_sup_allowed`` prevents hand-held wiping/brushing (any speed/fps) and transient strike pauses from
      downgrading ``grasp`` to ``contact``, while allowing set-down/pickup transitions connected to hand-free
      resting and rigidly-still boundary riding.
    - ``carrier_ride_allowed`` prevents an unheld object gliding/skimming above a non-statically-grounded carrier
      from forging support and bypassing the ballistic gate (R2-2).
    """
    n_frames, n_objects, _ = pair_contact.shape
    hand_allowed = np.zeros((n_frames, n_objects, n_objects), dtype=bool)
    carrier_allowed = np.zeros((n_frames, n_objects, n_objects), dtype=bool)
    if n_frames == 0 or n_objects < 2:
        return hand_allowed, carrier_allowed

    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    dt_steps = np.maximum(1e-6, np.diff(ts)) if n_frames > 1 else np.zeros((0,), dtype=np.float64)

    for oi in range(n_objects):
        for oj in range(n_objects):
            if oi == oj:
                continue
            mask = pair_contact[:, oi, oj]
            if not np.any(mask):
                continue

            R_a = object_poses[:, oi, :3, :3]
            t_a = object_poses[:, oi, :3, 3]
            R_b = object_poses[:, oj, :3, :3]
            t_b = object_poses[:, oj, :3, 3]
            R_b_T = np.swapaxes(R_b, -1, -2)
            p_rel = np.einsum("tij,tj->ti", R_b_T, t_a - t_b)
            R_rel = np.einsum("tij,tjk->tik", R_b_T, R_a)
            step_still = _compute_relative_still_steps(p_rel, R_rel, ts, dt_steps)

            idx = 0
            while idx < n_frames:
                if not mask[idx]:
                    idx += 1
                    continue
                end = idx + 1
                while end < n_frames and mask[end]:
                    end += 1
                r0, r1 = idx, end - 1
                idx = end

                # Carrier riding stillness check via SSOT sub-run detector (identical to compute_passive_env_support_mask)
                _mark_still_subruns_in_contact_run(
                    carrier_allowed[:, oi, oj],
                    p_rel,
                    R_rel,
                    ts,
                    step_still,
                    r0,
                    r1,
                    stationary_pos_m=float(stationary_pos_m),
                    stationary_rot_rad=float(stationary_rot_rad),
                    min_run=1 if r0 == r1 else 2,
                )

                run_has_hand_free = bool(np.any(~has_hand[r0 : r1 + 1, oi]))
                touches_clip_boundary = (r0 == 0) or (r1 == n_frames - 1)

                if not run_has_hand_free and not touches_clip_boundary:
                    continue

                if run_has_hand_free:
                    hand_free_indices = [k for k in range(r0, r1 + 1) if not has_hand[k, oi]]
                    for k in hand_free_indices:
                        hand_allowed[k, oi, oj] = True
                    for k in hand_free_indices:
                        anchor_p = p_rel[k]
                        anchor_R_T = R_rel[k].T
                        t_back = k - 1
                        while t_back >= r0 and has_hand[t_back, oi]:
                            if not step_still[t_back]:
                                break
                            dp = float(np.linalg.norm(p_rel[t_back] - anchor_p))
                            dr = float(Rotation.from_matrix(R_rel[t_back] @ anchor_R_T).magnitude())
                            if dp > stationary_pos_m or dr > stationary_rot_rad:
                                break
                            hand_allowed[t_back, oi, oj] = True
                            t_back -= 1
                        t_fwd = k + 1
                        while t_fwd <= r1 and has_hand[t_fwd, oi]:
                            if not step_still[t_fwd - 1]:
                                break
                            dp = float(np.linalg.norm(p_rel[t_fwd] - anchor_p))
                            dr = float(Rotation.from_matrix(R_rel[t_fwd] @ anchor_R_T).magnitude())
                            if dp > stationary_pos_m or dr > stationary_rot_rad:
                                break
                            hand_allowed[t_fwd, oi, oj] = True
                            t_fwd += 1
                else:
                    # Clip-boundary contact run where hand is active throughout: mirror the exact
                    # frame-by-frame stillness walk of the hand-free branch from any clip boundary
                    # where the object is genuinely stationary relative to its supporter, so a single
                    # lift-off step (f=11->12) or touchdown step never wipes out a stationary resting
                    # prefix/suffix, while wiping/sliding from t=0 (step_still[0]==False) or through
                    # clip end (step_still[r1-1]==False) remains strictly rejected.
                    if r0 == 0:
                        if r1 == 0:
                            hand_allowed[0, oi, oj] = True
                        elif bool(step_still[0]):
                            anchor_p = p_rel[0]
                            anchor_R_T = R_rel[0].T
                            hand_allowed[0, oi, oj] = True
                            t_fwd = 1
                            while t_fwd <= r1:
                                if not bool(step_still[t_fwd - 1]):
                                    break
                                dp = float(np.linalg.norm(p_rel[t_fwd] - anchor_p))
                                dr = float(Rotation.from_matrix(R_rel[t_fwd] @ anchor_R_T).magnitude())
                                if dp > stationary_pos_m or dr > stationary_rot_rad:
                                    break
                                hand_allowed[t_fwd, oi, oj] = True
                                t_fwd += 1
                    if r1 == n_frames - 1:
                        if r0 == r1:
                            hand_allowed[r1, oi, oj] = True
                        elif bool(step_still[r1 - 1]):
                            anchor_p = p_rel[r1]
                            anchor_R_T = R_rel[r1].T
                            hand_allowed[r1, oi, oj] = True
                            t_back = r1 - 1
                            while t_back >= r0:
                                if not bool(step_still[t_back]):
                                    break
                                dp = float(np.linalg.norm(p_rel[t_back] - anchor_p))
                                dr = float(Rotation.from_matrix(R_rel[t_back] @ anchor_R_T).magnitude())
                                if dp > stationary_pos_m or dr > stationary_rot_rad:
                                    break
                                hand_allowed[t_back, oi, oj] = True
                                t_back -= 1

    return hand_allowed, carrier_allowed


def precompute_support_geometry(
    *,
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    verts_sub: Mapping[str, np.ndarray],
    surface_indices: Mapping[str, Mapping[str, Any]],
    support_clearance_m: float = DEFAULT_SUPPORT_CLEARANCE_M,
    initial_support_clearance_m: float = DEFAULT_INITIAL_SUPPORT_CLEARANCE_M,
    upward_z_min: float = float(REHEARSAL_SUPPORT_UPWARD_Z_MIN),
    max_queries_per_pair: int = 128,
) -> dict[str, Any]:
    """Precompute SSOT world vertices, CoMs, AABBs, and bidirectional upward-support contacts."""
    n_frames = int(object_poses.shape[0])
    n_objects = len(object_ids)
    meshes = [_MeshCache(verts_sub[oid], surface_indices[oid]) for oid in object_ids]

    world_verts: list[list[np.ndarray]] = [[None] * n_objects for _ in range(n_frames)]  # type: ignore[list-item]
    world_coms = np.zeros((n_frames, n_objects, 3), dtype=np.float64)
    aabb_min = np.zeros((n_frames, n_objects, 3), dtype=np.float64)
    aabb_max = np.zeros((n_frames, n_objects, 3), dtype=np.float64)
    for oi in range(n_objects):
        vs = meshes[oi].verts_sub
        com_l = meshes[oi].com_local
        for ti in range(n_frames):
            R = object_poses[ti, oi, :3, :3]
            t = object_poses[ti, oi, :3, 3]
            vw = vs @ R.T + t[None, :]
            world_verts[ti][oi] = vw
            world_coms[ti, oi] = R @ com_l + t
            aabb_min[ti, oi] = np.min(vw, axis=0)
            aabb_max[ti, oi] = np.max(vw, axis=0)

    pair_contact = np.zeros((n_frames, n_objects, n_objects), dtype=bool)
    pair_dist = np.full((n_frames, n_objects, n_objects), float("inf"), dtype=np.float64)
    # Single-call exact caches (zero global state, zero quantization, zero approximation):
    # - upward/downward face subsets depend ONLY on (object_idx, R[2, :])
    # - full pair support verdict depends ONLY on exact (oi, oj, pose_a, pose_b, tol_ti)
    up_face_cache: dict[tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    down_face_cache: dict[tuple[int, bytes], tuple[np.ndarray, np.ndarray]] = {}
    pair_eval_cache: dict[tuple[int, int, bytes, bytes, float], tuple[bool, float]] = {}
    up_z_min_f = float(upward_z_min)

    def _get_up_faces(oj_idx: int, R_b_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        mb = meshes[oj_idx]
        if not mb.has_mesh:
            return None
        key = (oj_idx, np.ascontiguousarray(R_b_mat[2, :], dtype=np.float64).tobytes())
        cached = up_face_cache.get(key)
        if cached is not None:
            return cached
        nz = R_b_mat[2, :] @ mb.face_unit.T
        mask = (nz >= up_z_min_f) if mb.normals_oriented else (np.abs(nz) >= up_z_min_f)
        idx = np.flatnonzero(mask)
        verts_loc = mb.unique_vertices_for_faces(idx)
        res_triple = (idx, mask, verts_loc)
        up_face_cache[key] = res_triple
        return res_triple

    def _get_down_faces(oi_idx: int, R_a_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        ma = meshes[oi_idx]
        if not ma.has_mesh:
            return None
        key = (oi_idx, np.ascontiguousarray(R_a_mat[2, :], dtype=np.float64).tobytes())
        cached = down_face_cache.get(key)
        if cached is not None:
            return cached
        nz = R_a_mat[2, :] @ ma.face_unit.T
        mask = (nz <= -up_z_min_f) if ma.normals_oriented else (np.abs(nz) >= up_z_min_f)
        idx = np.flatnonzero(mask)
        res_pair = (idx, mask)
        down_face_cache[key] = res_pair
        return res_pair

    for ti in range(n_frames):
        tol_ti = float(initial_support_clearance_m if ti == 0 else support_clearance_m)
        pose_bytes = [
            np.ascontiguousarray(object_poses[ti, oi], dtype=np.float64).tobytes()
            for oi in range(n_objects)
        ]
        for oi in range(n_objects):
            for oj in range(n_objects):
                if oi == oj:
                    continue
                # Cheap AABB overlap early-exit before hashing or querying faces
                ov_x = min(float(aabb_max[ti, oi, 0]), float(aabb_max[ti, oj, 0])) - max(
                    float(aabb_min[ti, oi, 0]), float(aabb_min[ti, oj, 0])
                )
                ov_y = min(float(aabb_max[ti, oi, 1]), float(aabb_max[ti, oj, 1])) - max(
                    float(aabb_min[ti, oi, 1]), float(aabb_min[ti, oj, 1])
                )
                if (
                    ov_x <= _MIN_HORIZONTAL_OVERLAP_M
                    or ov_y <= _MIN_HORIZONTAL_OVERLAP_M
                    or float(aabb_min[ti, oi, 2]) > float(aabb_max[ti, oj, 2]) + tol_ti
                    or float(aabb_max[ti, oi, 2]) < float(aabb_min[ti, oj, 2]) - tol_ti
                ):
                    continue
                cache_key = (oi, oj, pose_bytes[oi], pose_bytes[oj], tol_ti)
                cached_res = pair_eval_cache.get(cache_key)
                if cached_res is not None:
                    ok_c, d_m = cached_res
                else:
                    ok_c, d_m = _has_upward_support_contact(
                        verts_a_world=world_verts[ti][oi],
                        com_a_world=world_coms[ti, oi],
                        pose_a=object_poses[ti, oi],
                        mesh_a=meshes[oi],
                        aabb_a_min=aabb_min[ti, oi],
                        aabb_a_max=aabb_max[ti, oi],
                        verts_b_world=world_verts[ti][oj],
                        com_b_world=world_coms[ti, oj],
                        pose_b=object_poses[ti, oj],
                        mesh_b=meshes[oj],
                        aabb_b_min=aabb_min[ti, oj],
                        aabb_b_max=aabb_max[ti, oj],
                        tol_m=tol_ti,
                        upward_z_min=up_z_min_f,
                        max_queries=int(max_queries_per_pair),
                        precomputed_up_b=_get_up_faces(oj, object_poses[ti, oj, :3, :3]),
                        precomputed_down_a=_get_down_faces(oi, object_poses[ti, oi, :3, :3]),
                    )
                    pair_eval_cache[cache_key] = (ok_c, d_m)
                if ok_c:
                    pair_contact[ti, oi, oj] = True
                    pair_dist[ti, oi, oj] = d_m

    return {
        "meshes": meshes,
        "world_verts": world_verts,
        "world_coms": world_coms,
        "aabb_min": aabb_min,
        "aabb_max": aabb_max,
        "pair_contact": pair_contact,
        "pair_dist": pair_dist,
    }


def _is_com_xy_inside_aabb(
    ti: int,
    oi: int,
    ok: int,
    world_coms: np.ndarray | None,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray | None,
) -> bool:
    if world_coms is None or aabb_max is None:
        return False
    cx = float(world_coms[ti, oi, 0])
    cy = float(world_coms[ti, oi, 1])
    return (
        float(aabb_min[ti, ok, 0]) <= cx <= float(aabb_max[ti, ok, 0])
        and float(aabb_min[ti, ok, 1]) <= cy <= float(aabb_max[ti, ok, 1])
    )


def _compute_worktop_interposed_by(
    ti: int,
    on_worktop: np.ndarray,
    pair_contact: np.ndarray,
    pair_dist: np.ndarray,
    aabb_min: np.ndarray,
    *,
    aabb_max: np.ndarray | None = None,
    world_coms: np.ndarray | None = None,
) -> list[list[int]]:
    """SSOT detector of lower objects physically interposed between ``oi`` and worktop at frame ``ti``."""
    n_objects = int(on_worktop.shape[1])
    interposed_by: list[list[int]] = [[] for _ in range(n_objects)]
    for oi in range(n_objects):
        if not bool(on_worktop[ti, oi]):
            continue
        wt_dist = max(0.0, float(aabb_min[ti, oi, 2]))
        for oj in range(n_objects):
            if oj == oi or not bool(pair_contact[ti, oi, oj]):
                continue
            if float(aabb_min[ti, oj, 2]) >= float(aabb_min[ti, oi, 2]) - 1e-4:
                continue
            closer_than_wt = float(pair_dist[ti, oi, oj]) <= wt_dist + 1e-4
            embedded_in_oj = (
                not bool(pair_contact[ti, oj, oi])
                and aabb_max is not None
                and float(aabb_min[ti, oi, 2]) < float(aabb_max[ti, oj, 2]) - 1e-4
                and _is_com_xy_inside_aabb(ti, oi, oj, world_coms, aabb_min, aabb_max)
            )
            if closer_than_wt or embedded_in_oj:
                interposed_by[oi].append(oj)
    return interposed_by


def _select_minimal_worktop_fallback(
    ti: int,
    supported_now: np.ndarray,
    on_worktop: np.ndarray,
    interposed_by: Sequence[Sequence[int]],
    object_ids: Sequence[str],
    aabb_min: np.ndarray | None,
) -> list[int]:
    """SSOT frozen-snapshot minimal-tier worktop fallback selector (100% invariant to object_ids order)."""
    n_objects = int(len(object_ids))
    wt_fb_cands = [
        oi
        for oi in range(n_objects)
        if (not bool(supported_now[oi]))
        and bool(on_worktop[ti, oi])
        and bool(interposed_by[oi])
        and not any(bool(supported_now[oj]) for oj in interposed_by[oi])
    ]
    if not wt_fb_cands:
        return []
    wt_fb_set = set(wt_fb_cands)
    minimal = [
        oi
        for oi in wt_fb_cands
        if not any(oj in wt_fb_set for oj in interposed_by[oi])
    ]
    if minimal:
        return minimal
    return [
        min(
            wt_fb_cands,
            key=lambda o: (
                round(float(aabb_min[ti, o, 2]), 9) if aabb_min is not None else 0.0,
                str(object_ids[o]),
            ),
        )
    ]


def compute_passive_env_support_mask(
    *,
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    timestamps: np.ndarray,
    on_worktop: np.ndarray,
    pair_contact: np.ndarray,
    pair_dist: np.ndarray | None = None,
    aabb_min: np.ndarray | None = None,
    aabb_max: np.ndarray | None = None,
    world_coms: np.ndarray | None = None,
    reviewed_support_by_frame: Mapping[str, Sequence[str | None]] | None = None,
    stationary_pos_m: float = 0.009,
    stationary_rot_rad: float = 0.14,
    min_phase_frames: int = 3,
) -> np.ndarray:
    """Return ``(T, M)`` boolean mask of frames where each object has passive environment/stack support.

    Shares the exact SSOT relative-stillness sub-run detector (``_compute_relative_still_steps`` +
    ``_mark_still_subruns_in_contact_run``), worktop interposition detector (``_compute_worktop_interposed_by``),
    and minimal-tier worktop fallback selector (``_select_minimal_worktop_fallback``) with
    ``infer_support_graph`` — guaranteeing frame-rate invariance, order invariance, short-rest
    sensitivity, and zero SSOT divergence against downstream support-graph physics checks.
    """
    n_frames, n_objects = on_worktop.shape
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if len(ts) != n_frames:
        raise ValueError(f"timestamps length {len(ts)} != n_frames {n_frames}")

    dt_steps = np.maximum(1e-6, np.diff(ts)) if n_frames > 1 else np.zeros((0,), dtype=np.float64)
    min_run = 1 if n_frames == 1 else min(n_frames, max(2, int(min_phase_frames)))
    rel_still_at_frame = np.zeros((n_frames, n_objects, n_objects), dtype=bool)
    for oi in range(n_objects):
        for oj in range(n_objects):
            if oi == oj or not np.any(pair_contact[:, oi, oj]):
                continue
            mask = pair_contact[:, oi, oj]
            if n_frames == 1:
                rel_still_at_frame[0, oi, oj] = bool(mask[0])
                continue
            R_a = object_poses[:, oi, :3, :3]
            t_a = object_poses[:, oi, :3, 3]
            R_b = object_poses[:, oj, :3, :3]
            t_b = object_poses[:, oj, :3, 3]
            R_b_T = np.swapaxes(R_b, -1, -2)
            p_rel = np.einsum("tij,tj->ti", R_b_T, t_a - t_b)
            R_rel = np.einsum("tij,tjk->tik", R_b_T, R_a)
            step_still = _compute_relative_still_steps(p_rel, R_rel, ts, dt_steps)

            idx = 0
            while idx < n_frames:
                if not mask[idx]:
                    idx += 1
                    continue
                end = idx + 1
                while end < n_frames and mask[end]:
                    end += 1
                r0, r1 = idx, end - 1
                idx = end
                if (r1 - r0 + 1) < min_run:
                    continue
                _mark_still_subruns_in_contact_run(
                    rel_still_at_frame[:, oi, oj],
                    p_rel,
                    R_rel,
                    ts,
                    step_still,
                    r0,
                    r1,
                    stationary_pos_m=float(stationary_pos_m),
                    stationary_rot_rad=float(stationary_rot_rad),
                    min_run=min_run,
                )

    passive = np.zeros((n_frames, n_objects), dtype=bool)
    for ti in range(n_frames):
        interposed_by = (
            _compute_worktop_interposed_by(
                ti,
                on_worktop,
                pair_contact,
                pair_dist,
                aabb_min,
                aabb_max=aabb_max,
                world_coms=world_coms,
            )
            if (pair_dist is not None and aabb_min is not None)
            else [[] for _ in range(n_objects)]
        )
        for oi, oid in enumerate(object_ids):
            rev = (
                reviewed_support_by_frame[oid][ti]
                if reviewed_support_by_frame and oid in reviewed_support_by_frame
                else None
            )
            if rev is not None or (bool(on_worktop[ti, oi]) and not interposed_by[oi]):
                passive[ti, oi] = True

        def _propagate_passive() -> None:
            for _layer in range(n_objects):
                changed = False
                for oi in range(n_objects):
                    if passive[ti, oi]:
                        continue
                    for oj in range(n_objects):
                        if oj != oi and passive[ti, oj] and bool(rel_still_at_frame[ti, oi, oj]):
                            passive[ti, oi] = True
                            changed = True
                            break
                if not changed:
                    break

        while True:
            _propagate_passive()
            minimal_wt = _select_minimal_worktop_fallback(
                ti,
                passive[ti],
                on_worktop,
                interposed_by,
                object_ids,
                aabb_min,
            )
            if not minimal_wt:
                break
            for oi in minimal_wt:
                passive[ti, oi] = True
    return passive


def _interposed_objects_between(
    ti: int,
    oi: int,
    oj: int,
    pair_contact: np.ndarray,
    pair_dist: np.ndarray,
    aabb_min: np.ndarray,
    *,
    aabb_max: np.ndarray | None = None,
    world_coms: np.ndarray | None = None,
) -> list[int]:
    """Return objects ``ok`` physically interposed between upper ``oi`` and lower candidate ``oj`` at frame ``ti``."""
    n_objects = int(pair_contact.shape[1])
    d_ij = float(pair_dist[ti, oi, oj])
    z_j = float(aabb_min[ti, oj, 2])
    out: list[int] = []
    for ok in range(n_objects):
        if ok == oi or ok == oj or not bool(pair_contact[ti, oi, ok]):
            continue
        if not (bool(pair_contact[ti, ok, oj]) or float(aabb_min[ti, ok, 2]) > z_j + 1e-4):
            continue
        closer_than_oj = float(pair_dist[ti, oi, ok]) <= d_ij + 1e-4
        embedded_in_ok = (
            bool(pair_contact[ti, ok, oj])
            and not bool(pair_contact[ti, ok, oi])
            and float(aabb_min[ti, ok, 2]) > z_j + 1e-4
            and float(aabb_min[ti, oi, 2]) > float(aabb_min[ti, ok, 2]) + 1e-4
            and aabb_max is not None
            and float(aabb_min[ti, oi, 2]) < float(aabb_max[ti, ok, 2]) - 1e-4
            and _is_com_xy_inside_aabb(ti, oi, ok, world_coms, aabb_min, aabb_max)
        )
        if closer_than_oj or embedded_in_ok:
            out.append(ok)
    return out


def infer_support_graph(
    *,
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    verts_sub: Mapping[str, np.ndarray],
    surface_indices: Mapping[str, Mapping[str, Any]],
    on_worktop: np.ndarray,
    contact_bool: np.ndarray,
    worktop_id: str,
    timestamps: np.ndarray | None = None,
    reviewed_support_by_frame: Mapping[str, Sequence[str | None]] | None = None,
    support_clearance_m: float = DEFAULT_SUPPORT_CLEARANCE_M,
    initial_support_clearance_m: float = DEFAULT_INITIAL_SUPPORT_CLEARANCE_M,
    stationary_pos_m: float = 0.009,
    stationary_rot_rad: float = 0.14,
    upward_z_min: float = float(REHEARSAL_SUPPORT_UPWARD_Z_MIN),
    min_phase_frames: int = 3,
    max_queries_per_pair: int = 128,
    precomputed_geometry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer an acyclic layered support entity label per ``(object, frame)``.

    Guarantees:
    - Never creates cyclic support chains (``A -> B -> A``).
    - Never allows airborne/ungrounded free objects to forge support for each other unless a carrier is actively
      held by a hand (e.g. cup riding on hand-held tray).
    - Never punches through a closer interposed container/plate to attach directly to a lower tier or worktop.
    - Preserves unbroken hand ``grasp`` during tool wiping/brushing/striking via frame-rate-independent gating.
    - Order-invariant tie-breaking by ``str(object_ids[oj])``.
    - Recomputes ``static_grounded_by_object`` strictly over the post-debounce support graph (zero stale flags).
    """
    n_frames, n_objects = on_worktop.shape
    if timestamps is None:
        ts = np.arange(n_frames, dtype=np.float64) / 30.0
    else:
        ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if len(ts) != n_frames:
            raise ValueError(f"timestamps length {len(ts)} != n_frames {n_frames}")

    has_hand = np.any(contact_bool, axis=1) if contact_bool.size > 0 else np.zeros((n_frames, n_objects), dtype=bool)
    geom = (
        precomputed_geometry
        if precomputed_geometry is not None
        else precompute_support_geometry(
            object_ids=object_ids,
            object_poses=object_poses,
            verts_sub=verts_sub,
            surface_indices=surface_indices,
            support_clearance_m=float(support_clearance_m),
            initial_support_clearance_m=float(initial_support_clearance_m),
            upward_z_min=float(upward_z_min),
            max_queries_per_pair=int(max_queries_per_pair),
        )
    )
    meshes = geom["meshes"]
    world_coms = geom["world_coms"]
    aabb_min = geom["aabb_min"]
    aabb_max = geom["aabb_max"]
    pair_contact = geom["pair_contact"]
    pair_dist = geom["pair_dist"]

    # Frame-rate-independent gates for hand-active objects & airborne carrier riding
    hand_sup_allowed, carrier_ride_allowed = _compute_relative_support_gates(
        object_poses=object_poses,
        timestamps=ts,
        pair_contact=pair_contact,
        has_hand=has_hand,
        stationary_pos_m=float(stationary_pos_m),
        stationary_rot_rad=float(stationary_rot_rad),
    )

    # Per-frame layered DAG propagation
    raw_support_labels: list[list[str | None]] = [[None] * n_frames for _ in range(n_objects)]
    raw_unreviewed_labels: list[list[str | None]] = [[None] * n_frames for _ in range(n_objects)]
    for ti in range(n_frames):
        grounded = np.zeros(n_objects, dtype=bool)
        interposed_by = _compute_worktop_interposed_by(
            ti,
            on_worktop,
            pair_contact,
            pair_dist,
            aabb_min,
            aabb_max=aabb_max,
            world_coms=world_coms,
        )

        # Layer 0: reviewed static supports + direct worktop (when no closer lower object is interposed)
        for oi, oid in enumerate(object_ids):
            rev = (
                reviewed_support_by_frame[oid][ti]
                if reviewed_support_by_frame and oid in reviewed_support_by_frame
                else None
            )
            if rev is not None:
                raw_support_labels[oi][ti] = str(rev)
                grounded[oi] = True
            if bool(on_worktop[ti, oi]) and not interposed_by[oi]:
                raw_unreviewed_labels[oi][ti] = str(worktop_id)
                if raw_support_labels[oi][ti] is None:
                    raw_support_labels[oi][ti] = str(worktop_id)
                grounded[oi] = True

        # Pass A: alternating strict non-interposed fixpoint + bottom-up minimal-tier fallback.
        # Whenever strict propagation stalls on an ungrounded decoy, commit ONLY minimal-tier
        # fallback objects (whose interposed list contains no other fallback candidate) and
        # immediately resume strict propagation so upper tiers ground on the newly grounded tier.
        def _run_pass_a_layered() -> None:
            while True:
                for _layer in range(n_objects):
                    newly_grounded: list[tuple[int, str]] = []
                    for oi in range(n_objects):
                        if grounded[oi]:
                            continue
                        a_has_hand = bool(has_hand[ti, oi])
                        best_key: tuple[float, str] | None = None
                        for oj in range(n_objects):
                            if oj == oi or not grounded[oj] or not bool(pair_contact[ti, oi, oj]):
                                continue
                            if a_has_hand and not bool(hand_sup_allowed[ti, oi, oj]):
                                continue
                            interposed = _interposed_objects_between(
                                ti,
                                oi,
                                oj,
                                pair_contact,
                                pair_dist,
                                aabb_min,
                                aabb_max=aabb_max,
                                world_coms=world_coms,
                            )
                            if interposed:
                                continue
                            cand_key = (round(float(pair_dist[ti, oi, oj]), 9), str(object_ids[oj]))
                            if best_key is None or cand_key < best_key:
                                best_key = cand_key
                        if best_key is not None:
                            newly_grounded.append((oi, best_key[1]))
                    if not newly_grounded:
                        break
                    for oi, sup_id in newly_grounded:
                        grounded[oi] = True
                        if raw_unreviewed_labels[oi][ti] is None:
                            raw_unreviewed_labels[oi][ti] = sup_id
                        if raw_support_labels[oi][ti] is None:
                            raw_support_labels[oi][ti] = sup_id

                fallback_cands: dict[int, tuple[str, list[int]]] = {}
                for oi in range(n_objects):
                    if grounded[oi]:
                        continue
                    a_has_hand = bool(has_hand[ti, oi])
                    best_key = None
                    best_interposed: list[int] = []
                    for oj in range(n_objects):
                        if oj == oi or not grounded[oj] or not bool(pair_contact[ti, oi, oj]):
                            continue
                        if a_has_hand and not bool(hand_sup_allowed[ti, oi, oj]):
                            continue
                        interposed = _interposed_objects_between(
                            ti,
                            oi,
                            oj,
                            pair_contact,
                            pair_dist,
                            aabb_min,
                            aabb_max=aabb_max,
                            world_coms=world_coms,
                        )
                        if any(grounded[ok] for ok in interposed):
                            continue
                        cand_key = (round(float(pair_dist[ti, oi, oj]), 9), str(object_ids[oj]))
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            best_interposed = interposed
                    if best_key is not None:
                        fallback_cands[oi] = (best_key[1], best_interposed)
                if not fallback_cands:
                    break
                minimal_ois = [
                    oi
                    for oi, (_sup_id, inter_list) in fallback_cands.items()
                    if not any(ok in fallback_cands for ok in inter_list)
                ]
                if not minimal_ois:
                    minimal_ois = [
                        min(
                            fallback_cands.keys(),
                            key=lambda o: (round(float(aabb_min[ti, o, 2]), 9), str(object_ids[o])),
                        )
                    ]
                for oi in minimal_ois:
                    sup_id = fallback_cands[oi][0]
                    grounded[oi] = True
                    if raw_unreviewed_labels[oi][ti] is None:
                        raw_unreviewed_labels[oi][ti] = sup_id
                    if raw_support_labels[oi][ti] is None:
                        raw_support_labels[oi][ti] = sup_id

        # Alternating Pass A layered grounding + minimal-tier worktop fallback (frozen snapshot so
        # object_ids order NEVER flips grounding or causes upper tiers to punch through lower tiers!).
        while True:
            _run_pass_a_layered()
            minimal_wt = _select_minimal_worktop_fallback(
                ti,
                grounded,
                on_worktop,
                interposed_by,
                object_ids,
                aabb_min,
            )
            if not minimal_wt:
                break
            for oi in minimal_wt:
                grounded[oi] = True
                if raw_unreviewed_labels[oi][ti] is None:
                    raw_unreviewed_labels[oi][ti] = str(worktop_id)
                if raw_support_labels[oi][ti] is None:
                    raw_support_labels[oi][ti] = str(worktop_id)

        # Pass B: strictly layered non-static carrier propagation (e.g. unheld cup riding on airborne hand-held tray).
        # Uses integer carrier_layer (grounded & hand-held roots at layer=1; ONLY layer==0 non-hand-held passengers
        # inherit layer+1) so two interlocking hand-held objects can NEVER form a 2-node A <-> B cycle (R2-1), AND
        # requires carrier_ride_allowed so unheld gliding objects cannot forge support (R2-2).
        # An interposed object blocks carrier oj ONLY if it is itself a valid carrier (or uncarried potential carrier)
        # for oi — never letting a sweeping non-rideable hand-held object starve a valid lower carrier!
        carrier_layer = np.where(grounded | has_hand[ti], 1, 0)

        def _is_valid_carrier(oi_c: int, ok_c: int) -> bool:
            return bool(carrier_layer[ok_c] > 0) and (
                bool(grounded[ok_c]) or bool(carrier_ride_allowed[ti, oi_c, ok_c])
            )

        def _potential_carrier_blockers(oi_c: int, inter_list: list[int]) -> list[int]:
            return [
                ok_c
                for ok_c in inter_list
                if carrier_layer[ok_c] == 0 and bool(carrier_ride_allowed[ti, oi_c, ok_c])
            ]

        while True:
            for _layer in range(n_objects):
                newly_carried: list[tuple[int, str, int]] = []
                for oi in range(n_objects):
                    if raw_support_labels[oi][ti] is not None or carrier_layer[oi] > 0:
                        continue
                    best_key = None
                    best_layer = 0
                    for oj in range(n_objects):
                        if oj == oi or not _is_valid_carrier(oi, oj) or not bool(pair_contact[ti, oi, oj]):
                            continue
                        interposed = _interposed_objects_between(
                            ti,
                            oi,
                            oj,
                            pair_contact,
                            pair_dist,
                            aabb_min,
                            aabb_max=aabb_max,
                            world_coms=world_coms,
                        )
                        if any(_is_valid_carrier(oi, ok) for ok in interposed):
                            continue
                        if _potential_carrier_blockers(oi, interposed):
                            continue
                        cand_key = (round(float(pair_dist[ti, oi, oj]), 9), str(object_ids[oj]))
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            best_layer = int(carrier_layer[oj]) + 1
                    if best_key is not None:
                        newly_carried.append((oi, best_key[1], best_layer))
                if not newly_carried:
                    break
                for oi, sup_id, new_lvl in newly_carried:
                    carrier_layer[oi] = new_lvl
                    if raw_unreviewed_labels[oi][ti] is None:
                        raw_unreviewed_labels[oi][ti] = sup_id
                    raw_support_labels[oi][ti] = sup_id

            fb_carried: dict[int, tuple[str, int, list[int]]] = {}
            for oi in range(n_objects):
                if raw_support_labels[oi][ti] is not None or carrier_layer[oi] > 0:
                    continue
                best_key = None
                best_layer = 0
                best_blockers: list[int] = []
                for oj in range(n_objects):
                    if oj == oi or not _is_valid_carrier(oi, oj) or not bool(pair_contact[ti, oi, oj]):
                        continue
                    interposed = _interposed_objects_between(
                        ti,
                        oi,
                        oj,
                        pair_contact,
                        pair_dist,
                        aabb_min,
                        aabb_max=aabb_max,
                        world_coms=world_coms,
                    )
                    if any(_is_valid_carrier(oi, ok) for ok in interposed):
                        continue
                    blockers = _potential_carrier_blockers(oi, interposed)
                    cand_key = (round(float(pair_dist[ti, oi, oj]), 9), str(object_ids[oj]))
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_layer = int(carrier_layer[oj]) + 1
                        best_blockers = blockers
                if best_key is not None:
                    fb_carried[oi] = (best_key[1], best_layer, best_blockers)
            if not fb_carried:
                break
            minimal_c = [
                oi
                for oi, (_sup_id, _lvl, blk) in fb_carried.items()
                if not any(ok in fb_carried for ok in blk)
            ]
            if not minimal_c:
                minimal_c = [
                    min(
                        fb_carried.keys(),
                        key=lambda o: (round(float(aabb_min[ti, o, 2]), 9), str(object_ids[o])),
                    )
                ]
            for oi in minimal_c:
                sup_id, new_lvl, _blk = fb_carried[oi]
                carrier_layer[oi] = new_lvl
                if raw_unreviewed_labels[oi][ti] is None:
                    raw_unreviewed_labels[oi][ti] = sup_id
                raw_support_labels[oi][ti] = sup_id

    # Debounce isolated 1-frame flickers per object
    debounced_by_obj: dict[str, list[str | None]] = {}
    debounced_unreviewed_by_obj: dict[str, list[str | None]] = {}
    for oi, oid in enumerate(object_ids):
        debounced_by_obj[oid] = _debounce_label_1d(raw_support_labels[oi], min_run=2)
        debounced_unreviewed_by_obj[oid] = _debounce_label_1d(raw_unreviewed_labels[oi], min_run=2)

    # Recompute static_grounded_by_object strictly over the POST-DEBOUNCE support graph (P2-3, zero stale flags!)
    obj_id_set = set(object_ids)
    static_grounded_by_obj: dict[str, list[bool]] = {oid: [False] * n_frames for oid in object_ids}
    for ti in range(n_frames):
        sg_now: set[str] = set()
        for oid in object_ids:
            lbl = debounced_by_obj[oid][ti]
            if lbl is not None and lbl not in obj_id_set:
                sg_now.add(oid)
        changed = True
        while changed:
            changed = False
            for oid in object_ids:
                if oid in sg_now:
                    continue
                lbl = debounced_by_obj[oid][ti]
                if lbl is not None and lbl in sg_now:
                    sg_now.add(oid)
                    changed = True
        for oid in sg_now:
            static_grounded_by_obj[oid][ti] = True

    # Diagnostic per-frame nearest upward distance matrix for ballistic failure reports
    geom_min_dist: dict[str, dict[str, np.ndarray]] = {}
    for oi, oid in enumerate(object_ids):
        row_d: dict[str, np.ndarray] = {
            str(worktop_id): np.maximum(0.0, aabb_min[:, oi, 2]).astype(np.float64)
        }
        for oj, ojd in enumerate(object_ids):
            if oj != oi:
                row_d[ojd] = pair_dist[:, oi, oj].copy()
        geom_min_dist[oid] = row_d

    return {
        "support_entity_by_object": debounced_by_obj,
        "unreviewed_support_by_object": debounced_unreviewed_by_obj,
        "static_grounded_by_object": static_grounded_by_obj,
        "com_local_by_object": {oid: meshes[oi].com_local.copy() for oi, oid in enumerate(object_ids)},
        "pair_contact": pair_contact,
        "pair_dist": pair_dist,
        "geom_min_dist": geom_min_dist,
    }


def resolve_opening_initial_supports(
    entities_kind_by_id: Mapping[str, str],
    opening_by_entity: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Single-source-of-truth transitive-static opening ``initial_support`` resolver & bottom-up topological order.

    Used by ``mocap_frontend.py`` (post-merge phases) AND ``scene_adapter/adapter.py:bind_initial_declarations``
    so both layers agree 100% on when a free entity is statically grounded (``mode='environment'``) vs riding an
    ungrounded carrier (``mode='hand_held'`` / ``'airborne'``).
    """
    static_ids = {eid for eid, k in entities_kind_by_id.items() if str(k) == "static"}
    free_ids = sorted(eid for eid in opening_by_entity if eid not in static_ids)

    # Fixed-point transitive static grounding over the post-merge opening support graph (cycles excluded!)
    grounded_depth: dict[str, int] = {sid: 0 for sid in static_ids}
    changed = True
    while changed:
        changed = False
        for eid in free_ids:
            if eid in grounded_depth:
                continue
            supports = list(opening_by_entity[eid].get("support_entities") or ())
            if supports and all(str(t) in grounded_depth for t in supports):
                grounded_depth[eid] = 1 + max(grounded_depth[str(t)] for t in supports)
                changed = True

    initial_supports: dict[str, dict[str, Any]] = {}
    for eid in sorted(entities_kind_by_id.keys()):
        if eid in static_ids:
            initial_supports[eid] = {"mode": "static", "support_entities": []}
    for eid in free_ids:
        opening = opening_by_entity[eid]
        supports = [str(t) for t in (opening.get("support_entities") or ())]
        if eid in grounded_depth:
            initial_supports[eid] = {"mode": "environment", "support_entities": supports}
        elif any(
            str(inter.get("role") or "") in AIRBORNE_ROLES
            for inter in (opening.get("hand_interactions") or ())
            if isinstance(inter, Mapping)
        ):
            initial_supports[eid] = {"mode": "hand_held", "support_entities": []}
        else:
            initial_supports[eid] = {"mode": "airborne", "support_entities": []}

    # Bottom-up topological order (lower grounded tiers first, then ungrounded free entities, deterministic by ID)
    ungrounded_rank = len(free_ids) + 2
    topo_order = sorted(
        free_ids,
        key=lambda eid: (grounded_depth.get(eid, ungrounded_rank), str(eid)),
    )
    return initial_supports, topo_order


def topological_calibration_order(
    entities_by_name: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Order entities bottom-up (static first, then tier-1 supporters before upper tiers) for initial calibration."""
    body_to_ent: dict[str, str] = {}
    for name, spec in entities_by_name.items():
        bname = spec.get("body_name")
        if isinstance(bname, str) and bname:
            body_to_ent[bname] = name
        body_to_ent[f"rgb_entity_{name}"] = name

    depth: dict[str, int] = {}
    for name, spec in entities_by_name.items():
        sup = spec.get("initial_support") or {}
        if spec.get("kind") == "static" or sup.get("mode") == "static":
            depth[name] = 0

    changed = True
    while changed:
        changed = False
        for name, spec in entities_by_name.items():
            if name in depth:
                continue
            sup = spec.get("initial_support") or {}
            if sup.get("mode") != "environment":
                continue
            raw_targets = sup.get("support_body_names") or sup.get("support_entities") or []
            if not raw_targets:
                continue
            resolved_depths: list[int] = []
            ok_all = True
            for t in raw_targets:
                if t == "world" and "world" not in entities_by_name:
                    resolved_depths.append(0)
                    continue
                ent = t if t in entities_by_name else body_to_ent.get(str(t))
                if ent is not None and ent in depth:
                    resolved_depths.append(depth[ent])
                else:
                    ok_all = False
                    break
            if ok_all and resolved_depths:
                depth[name] = 1 + max(resolved_depths)
                changed = True

    fallback = len(entities_by_name) + 2
    return sorted(entities_by_name.keys(), key=lambda n: (depth.get(n, fallback), str(n)))


def validate_initial_support_targets_dag(
    *,
    name: str,
    entities: Mapping[str, Any],
    targets: Sequence[str],
    legacy: bool,
) -> tuple[list[str], list[str]]:
    """SSOT DAG validator for ``initial_support`` chains (shared by ``run.py`` and ``authored_geometry.py``).

    Returns ``(resolved_support_body_names, errors)``.
    Guarantees:
    - ``'world'`` is treated as static worldbody ONLY when ``legacy=True`` AND ``'world'`` is NOT a declared entity.
    - Non-list / non-str ``support_entities`` / ``support_body_names`` on intermediate nodes fail cleanly (zero ``TypeError``).
    - Cycles, self-support, unknown entities, and ungrounded ``hand_held``/``airborne`` intermediate targets are rejected.
    """
    bodies: list[str] = []
    errs: list[str] = []
    body_to_ent: dict[str, str] = {}
    for eid, spec in entities.items():
        if isinstance(spec, Mapping) and isinstance(spec.get("body_name"), str) and spec["body_name"]:
            body_to_ent[str(spec["body_name"])] = str(eid)

    def _resolve_legacy_target(raw_tok: str) -> str:
        if raw_tok == "world" and "world" not in entities:
            return "world"
        if raw_tok in entities:
            return raw_tok
        if raw_tok in body_to_ent:
            return body_to_ent[raw_tok]
        return raw_tok.removeprefix("rgb_entity_")

    def _support_targets_of(ent_id: str) -> tuple[str | None, list[str], bool, str | None]:
        ent_spec = entities.get(ent_id)
        if not isinstance(ent_spec, Mapping):
            return None, [], False, f"unknown support target {ent_id!r}"
        sup = ent_spec.get("initial_support")
        if not isinstance(sup, Mapping):
            return None, [], False, f"support target {ent_id!r} missing valid initial_support mapping"
        smode = sup.get("mode")
        if "support_body_names" in sup:
            raw_t = sup.get("support_body_names")
            is_leg = True
        else:
            raw_t = sup.get("support_entities")
            is_leg = False
        if not isinstance(raw_t, list) or not all(isinstance(t, str) and bool(t) for t in raw_t):
            return None, [], is_leg, f"support target {ent_id!r} has invalid non-string-list support targets"
        norm_t = [_resolve_legacy_target(t) for t in raw_t] if is_leg else list(raw_t)
        return str(smode) if smode is not None else None, norm_t, is_leg, None

    def _grounds_to_static(start_ent: str, path_stack: tuple[str, ...], *, via_legacy: bool) -> tuple[bool, str | None]:
        if via_legacy and start_ent == "world" and "world" not in entities:
            return True, None
        if start_ent in path_stack:
            cycle = " -> ".join([*path_stack, start_ent])
            return False, f"cyclic initial_support chain ({cycle})"
        ent_spec = entities.get(start_ent)
        if not isinstance(ent_spec, Mapping):
            return False, f"unknown support target {start_ent!r}"
        if ent_spec.get("kind") == "static":
            return True, None
        smode, next_targets, next_leg, parse_err = _support_targets_of(start_ent)
        if parse_err is not None:
            return False, parse_err
        if smode != "environment" or not next_targets:
            return (
                False,
                f"free support target {start_ent!r} must have mode=\"environment\" grounding to a static entity (got mode={smode!r})",
            )
        next_stack = (*path_stack, start_ent)
        for nxt in next_targets:
            ok_g, err_g = _grounds_to_static(nxt, next_stack, via_legacy=next_leg)
            if not ok_g:
                return False, err_g
        return True, None

    for idx, target in enumerate(targets):
        if legacy and target == "world" and "world" not in entities:
            bodies.append("world")
            continue
        ent = _resolve_legacy_target(target) if legacy else target
        if ent == name or ent not in entities or not isinstance(entities[ent], Mapping):
            errs.append(f"[{idx}]: support target {target!r} must name a different declared entity")
            continue
        ok_chain, chain_err = _grounds_to_static(ent, (name,), via_legacy=legacy)
        if not ok_chain:
            errs.append(f"[{idx}]: support target {target!r} invalid: {chain_err}")
            continue
        ent_body = entities[ent].get("body_name")
        bodies.append(str(ent_body) if isinstance(ent_body, str) and ent_body else f"rgb_entity_{ent}")

    if len(set(bodies)) != len(bodies):
        errs.append("duplicate initial support body")
    return bodies, errs


def _chebyshev_line_fit_residual(tau: np.ndarray, y: np.ndarray) -> float:
    """Exact minimax L_inf residual ``min_{a,b} max_i |y_i - (a + b * tau_i)|`` via 3-var linear program."""
    m = len(tau)
    if m <= 2:
        return 0.0
    # Normalize tau to [0, 1] for numerical conditioning (residual eps is invariant!)
    span = float(tau[-1] - tau[0])
    if span <= 1e-9:
        return 0.5 * float(np.max(y) - np.min(y))
    u = (tau - tau[0]) / span
    # Variables: x = [a, b, eps], minimize eps s.t. a + b*u_i - eps <= y_i AND -a - b*u_i - eps <= -y_i
    c = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    A_ub = np.vstack([
        np.column_stack([np.ones(m), u, -np.ones(m)]),
        np.column_stack([-np.ones(m), -u, -np.ones(m)]),
    ])
    b_ub = np.concatenate([y, -y])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None), (None, None), (0.0, None)], method="highs")
    if res.success and res.x is not None and math.isfinite(float(res.x[2])):
        return max(0.0, float(res.x[2]))
    # Exact analytical fallback: OLS residual (only if solver unavailable)
    coef = np.polyfit(u, y, 1)
    return float(np.max(np.abs(y - (coef[1] + coef[0] * u))))


def evaluate_ballistic_phase_residual(
    *,
    seg_poses: np.ndarray,
    seg_timestamps: np.ndarray,
    com_local: np.ndarray,
    gravity_m_s2: float = GRAVITY_M_S2,
) -> tuple[float, float, float, float]:
    """Compute exact Newtonian free-fall minimax residual for a candidate ballistic segment.

    Under pure zero-contact free-fall (``z_CoM''(t) = -g``), the gravity-compensated vertical CoM curve
    ``y_i = z_CoM(t_i) + 0.5 * g * (t_i - t_s)^2`` is strictly affine in ``t_i``.
    Returns ``(minimax_resid_m, duration_s, obs_dz_m, freefall_min_dz_m)``.
    """
    ts = np.asarray(seg_timestamps, dtype=np.float64).reshape(-1)
    if len(ts) < 3:
        return 0.0, 0.0, 0.0, 0.0
    dt_s = float(ts[-1] - ts[0])
    if dt_s <= 1e-6:
        return 0.0, dt_s, 0.0, 0.0
    com = np.asarray(com_local, dtype=np.float64).reshape(3)
    z_com = np.einsum("tij,j->ti", seg_poses[:, :3, :3], com)[:, 2] + seg_poses[:, 2, 3]
    tau = ts - ts[0]
    y_comp = z_com + 0.5 * float(gravity_m_s2) * (tau * tau)
    minimax_resid = _chebyshev_line_fit_residual(tau, y_comp)
    obs_dz = float(np.max(z_com) - np.min(z_com))
    freefall_min_dz = 0.125 * float(gravity_m_s2) * dt_s * dt_s
    return float(minimax_resid), dt_s, obs_dz, freefall_min_dz


def _is_segment_stationary(
    seg_poses: np.ndarray,
    *,
    stationary_pos_m: float,
    stationary_rot_rad: float,
    child_entries: Sequence[tuple[Mapping[str, Any], Any]] = (),
    s: int = 0,
    e: int = 0,
) -> bool:
    pos_disp = float(np.linalg.norm(seg_poses[:, :3, 3] - seg_poses[0, :3, 3], axis=-1).max())
    rel_rot = seg_poses[:, :3, :3] @ seg_poses[0, :3, :3].T
    rot_disp = float(Rotation.from_matrix(rel_rot).magnitude().max())
    is_stat = bool(pos_disp <= stationary_pos_m and rot_disp <= stationary_rot_rad)
    if is_stat and child_entries:
        try:
            from pass1.frontend.articulated_mocap import child_motion_breaks_stationarity
        except ImportError:
            from frontend.articulated_mocap import child_motion_breaks_stationarity

        if child_motion_breaks_stationarity(
            [ch for ch, _ in child_entries],
            s,
            e,
            stationary_pos_m=float(stationary_pos_m),
            stationary_rot_rad=float(stationary_rot_rad),
        ):
            is_stat = False
    return is_stat


def _grounded_entities_at_frame(
    entity_phases: Mapping[str, Mapping[str, Any]],
    *,
    static_ids: set[str],
    frame_idx: int,
) -> set[str]:
    """Return all entities transitively grounded to ``static_ids`` at ``frame_idx`` in post-merge phases."""
    sup_at_frame: dict[str, list[str]] = {}
    for eid, row in entity_phases.items():
        if eid in static_ids:
            continue
        phases = row.get("phases", ())
        chosen = None
        for idx, ph in enumerate(phases):
            s_i, e_i = int(ph["source_frames"][0]), int(ph["source_frames"][1])
            if s_i <= frame_idx < e_i or (idx == len(phases) - 1 and frame_idx == e_i):
                chosen = ph
                break
        if chosen is not None and not chosen.get("ballistic"):
            sup_at_frame[eid] = [str(t) for t in (chosen.get("support_entities") or ())]
        else:
            sup_at_frame[eid] = []
    grounded = set(static_ids)
    changed = True
    while changed:
        changed = False
        for eid, sups in sup_at_frame.items():
            if eid in grounded:
                continue
            if sups and all(t in grounded for t in sups):
                grounded.add(eid)
                changed = True
    return grounded


def repair_unphysical_ballistic_phases(
    *,
    entity_phases: dict[str, dict[str, Any]],
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    timestamps: np.ndarray,
    hand_sides: Sequence[str],
    hand_keypoints_21: np.ndarray,
    surface_indices: Mapping[str, Mapping[str, Any]],
    query_closest_to_surface: Callable[[np.ndarray, Mapping[str, Any]], tuple[float, np.ndarray | None]],
    com_local_by_object: Mapping[str, np.ndarray],
    geom_min_dist: Mapping[str, Mapping[str, np.ndarray]],
    unmeasured_mask: np.ndarray,
    static_ids: set[str],
    initial_support_clearance_m: float,
    stationary_pos_m: float,
    stationary_rot_rad: float,
    support_geom: Mapping[str, Any] | None = None,
    child_surface_indices: Mapping[str, Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]] | None = None,
    gravity_m_s2: float = GRAVITY_M_S2,
) -> int:
    """Repair Newton-violating ``ballistic=True`` phases on unmeasured (e.g. monocular RGB/RGB-D) tracks.

    Strictly preserves genuine Newtonian free-fall (``minimax_resid <= stationary_pos_m``) and never alters
    objects with any tactile-measured hand contact. Uses ONLY declared tolerances (``stationary_pos_m``,
    ``stationary_rot_rad``, ``initial_support_clearance_m``) and ``GRAVITY_M_S2`` (zero arbitrary constants):
      1. Grounded-support repair (fixed-point, acyclic by construction): if a transitively grounded support
         entity maintains upward-support clearance ``<= initial_support_clearance_m`` across the phase
         (median ``<= clearance``, plus ``d_s <= clearance`` when ``s == 0`` and ``d_e <= clearance`` when
         non-stationary, ranked by median distance), assign ``support_entities=[best_sup]``, ``ballistic=False``,
         ``hand_interactions=[]``.
      2. Airborne unmeasured hand-hold repair: otherwise assign the closest finite hand over ``[s, e]`` with
         union role ``regrasp`` over canonical regions so frozen ``phase_interactions`` enforces genuine
         hand support without fabricating brittle single-finger opposition from drifted monocular depth.
    """
    idx_by_oid = {str(oid): i for i, oid in enumerate(object_ids)}
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    unm = np.asarray(unmeasured_mask, dtype=bool)
    n_hands = len(hand_sides)
    repaired = 0
    extended_pair_dist_cache: dict[tuple[int, int, int], float] = {}

    def _pair_dist_at_clearance(oi: int, oj: int, ti: int, base_d: float) -> float:
        if math.isfinite(base_d) or support_geom is None:
            return base_d
        key = (oi, oj, ti)
        if key in extended_pair_dist_cache:
            return extended_pair_dist_cache[key]
        tol = float(initial_support_clearance_m)
        aabb_min = support_geom["aabb_min"]
        aabb_max = support_geom["aabb_max"]
        ov_x = min(float(aabb_max[ti, oi, 0]), float(aabb_max[ti, oj, 0])) - max(
            float(aabb_min[ti, oi, 0]), float(aabb_min[ti, oj, 0])
        )
        ov_y = min(float(aabb_max[ti, oi, 1]), float(aabb_max[ti, oj, 1])) - max(
            float(aabb_min[ti, oi, 1]), float(aabb_min[ti, oj, 1])
        )
        if (
            ov_x <= _MIN_HORIZONTAL_OVERLAP_M
            or ov_y <= _MIN_HORIZONTAL_OVERLAP_M
            or float(aabb_min[ti, oi, 2]) > float(aabb_max[ti, oj, 2]) + tol
            or float(aabb_max[ti, oi, 2]) < float(aabb_min[ti, oj, 2]) - tol
        ):
            extended_pair_dist_cache[key] = float("inf")
            return float("inf")
        meshes = support_geom["meshes"]
        world_verts = support_geom["world_verts"]
        world_coms = support_geom["world_coms"]
        ok_c, d_m = _has_upward_support_contact(
            verts_a_world=world_verts[ti][oi],
            com_a_world=world_coms[ti, oi],
            pose_a=object_poses[ti, oi],
            mesh_a=meshes[oi],
            aabb_a_min=aabb_min[ti, oi],
            aabb_a_max=aabb_max[ti, oi],
            verts_b_world=world_verts[ti][oj],
            com_b_world=world_coms[ti, oj],
            pose_b=object_poses[ti, oj],
            mesh_b=meshes[oj],
            aabb_b_min=aabb_min[ti, oj],
            aabb_b_max=aabb_max[ti, oj],
            tol_m=tol,
            upward_z_min=float(REHEARSAL_SUPPORT_UPWARD_Z_MIN),
        )
        val = float(d_m) if ok_c else float("inf")
        extended_pair_dist_cache[key] = val
        return val

    def _collect_violations(*, include_sandwiched_zero_hand: bool = False) -> list[tuple[str, int, int, int, bool, set[str] | None]]:
        out: list[tuple[str, int, int, int, bool, set[str] | None]] = []
        for oid in object_ids:
            oi = idx_by_oid[str(oid)]
            if n_hands > 0 and not bool(np.all(unm[:, oi])):
                continue
            phases = entity_phases.get(str(oid), {}).get("phases", ())
            com_local = com_local_by_object[str(oid)]
            children = (child_surface_indices or {}).get(str(oid), ())
            for p_idx, ph in enumerate(phases):
                if not ph.get("ballistic"):
                    continue
                s, e = int(ph["source_frames"][0]), int(ph["source_frames"][1])
                seg_poses = object_poses[s : e + 1, oi]
                minimax_resid, _, _, _ = evaluate_ballistic_phase_residual(
                    seg_poses=seg_poses,
                    seg_timestamps=ts[s : e + 1],
                    com_local=com_local,
                    gravity_m_s2=gravity_m_s2,
                )
                allowed_sups: set[str] | None = None
                if minimax_resid <= float(stationary_pos_m):
                    # Newton's 1st Law: an unheld object resting on a support S cannot spontaneously
                    # launch into zero-contact free-fall and land back on S without any preceding hand
                    # contact. Catch short clearance-threshold flickers strictly in Pass 1 (restricted to
                    # shared support S within initial_support_clearance_m), never in Pass 2 hand assignment.
                    if not include_sandwiched_zero_hand or not (0 < p_idx < len(phases) - 1):
                        continue
                    prev_ph = phases[p_idx - 1]
                    next_ph = phases[p_idx + 1]
                    if prev_ph.get("hand_interactions"):
                        continue
                    shared_sups = {str(x) for x in (prev_ph.get("support_entities") or ())} & {
                        str(x) for x in (next_ph.get("support_entities") or ())
                    }
                    if not shared_sups:
                        continue
                    allowed_sups = shared_sups
                is_stat = _is_segment_stationary(
                    seg_poses,
                    stationary_pos_m=float(stationary_pos_m),
                    stationary_rot_rad=float(stationary_rot_rad),
                    child_entries=children,
                    s=s,
                    e=e,
                )
                out.append((str(oid), p_idx, s, e, is_stat, allowed_sups))
        return out

    # Pass 1 (fixed-point): repair phases resting on/starting on an acyclic grounded support surface.
    progressed = True
    while progressed:
        progressed = False
        for oid, p_idx, s, e, is_stat, allowed_sups in _collect_violations(include_sandwiched_zero_hand=True):
            grounded = _grounded_entities_at_frame(entity_phases, static_ids=static_ids, frame_idx=s)
            dmap = geom_min_dist.get(oid, {})
            best_sup: str | None = None
            best_key: tuple[float, str] | None = None
            oi = idx_by_oid[oid]
            for cand_sup, d_arr in dmap.items():
                if str(cand_sup) == oid or str(cand_sup) not in grounded:
                    continue
                if allowed_sups is not None and str(cand_sup) not in allowed_sups:
                    continue
                if str(cand_sup) in idx_by_oid and support_geom is not None:
                    oj = idx_by_oid[str(cand_sup)]
                    seg_d = np.array(
                        [_pair_dist_at_clearance(oi, oj, ti, float(d_arr[ti])) for ti in range(s, e + 1)],
                        dtype=np.float64,
                    )
                else:
                    seg_d = np.asarray(d_arr[s : e + 1], dtype=np.float64)
                d_s = float(seg_d[0])
                d_e = float(seg_d[-1])
                med_d = float(np.median(seg_d))
                if not (math.isfinite(med_d) and med_d <= float(initial_support_clearance_m)):
                    continue
                if s == 0 and not (math.isfinite(d_s) and d_s <= float(initial_support_clearance_m)):
                    continue
                if not is_stat and not (math.isfinite(d_e) and d_e <= float(initial_support_clearance_m)):
                    continue
                key = (round(med_d, 9), str(cand_sup))
                if best_key is None or key < best_key:
                    best_key = key
                    best_sup = str(cand_sup)
            if best_sup is not None:
                ph = entity_phases[oid]["phases"][p_idx]
                ph["support_entities"] = [best_sup]
                ph["ballistic"] = False
                ph["stationary"] = bool(is_stat)
                ph["hand_interactions"] = []
                repaired += 1
                progressed = True

    # Pass 2: remaining Newton-violating ballistic phases are genuinely airborne -> assign closest hand union hold.
    if n_hands > 0:
        for oid, p_idx, s, e, is_stat, _allowed_sups in _collect_violations(include_sandwiched_zero_hand=False):
            oi = idx_by_oid[oid]
            sidx = surface_indices[oid]
            children = (child_surface_indices or {}).get(oid, ())
            best_hi: int | None = None
            best_key: tuple[float, str] | None = None
            for hi in range(n_hands):
                frame_dists: list[float] = []
                for ti in range(s, e + 1):
                    kp_ti = hand_keypoints_21[ti, hi]
                    if not bool(np.all(np.isfinite(kp_ti))):
                        continue
                    R = object_poses[ti, oi, :3, :3]
                    t_vec = object_poses[ti, oi, :3, 3]
                    d_ti, _ = query_closest_to_surface((kp_ti - t_vec[None, :]) @ R, sidx)
                    for ch, c_sidx in children:
                        c_pose = ch["poses"][ti]
                        d_c, _ = query_closest_to_surface((kp_ti - c_pose[:3, 3][None, :]) @ c_pose[:3, :3], c_sidx)
                        if d_c < d_ti:
                            d_ti = d_c
                    if math.isfinite(float(d_ti)):
                        frame_dists.append(float(d_ti))
                if not frame_dists:
                    continue
                med_d = float(np.median(frame_dists))
                key = (round(med_d, 9), str(hand_sides[hi]))
                if best_key is None or key < best_key:
                    best_key = key
                    best_hi = hi
            if best_hi is not None:
                ph = entity_phases[oid]["phases"][p_idx]
                ph["support_entities"] = []
                ph["ballistic"] = False
                ph["stationary"] = bool(is_stat)
                ph["hand_interactions"] = [
                    {
                        "hand": str(hand_sides[best_hi]),
                        "role": "regrasp",
                        "load_groups": [[str(r)] for r in SEMANTIC_REGIONS],
                    }
                ]
                repaired += 1

    # Re-compact adjacent phases that became semantically identical after repair.
    if repaired > 0:
        for oid in object_ids:
            phases = entity_phases.get(str(oid), {}).get("phases", ())
            compacted: list[dict[str, Any]] = []
            for ph in phases:
                if compacted:
                    prev = compacted[-1]
                    if (
                        prev["support_entities"] == ph["support_entities"]
                        and prev["stationary"] == ph["stationary"]
                        and prev["ballistic"] == ph["ballistic"]
                        and prev["hand_interactions"] == ph["hand_interactions"]
                    ):
                        prev["source_frames"][1] = ph["source_frames"][1]
                        continue
                compacted.append(ph)
            entity_phases[str(oid)]["phases"] = compacted
    return repaired


def audit_ballistic_phases_first_principles(
    *,
    entity_phases: Mapping[str, Mapping[str, Any]],
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    timestamps: np.ndarray,
    stationary_pos_m: float,
    verts_sub: Mapping[str, np.ndarray] | None = None,
    com_local_by_object: Mapping[str, np.ndarray] | None = None,
    geom_min_dist: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    gravity_m_s2: float = GRAVITY_M_S2,
) -> list[dict[str, Any]]:
    """First-principles Newtonian free-fall self-check for every ``ballistic=True`` phase.

    Under pure zero-contact free-fall (``z_CoM''(t) = -g``), the gravity-compensated vertical CoM curve
    ``y_i = z_CoM(t_i) + 0.5 * g * (t_i - t_s)^2`` is strictly affine in ``t_i`` regardless of frame rate,
    initial velocity, or off-origin tumbling rotation.

    Any ``ballistic=True`` phase with ``>= 3`` samples whose exact minimax linear residual
    ``min_{a,b} max_i |y_i - (a + b * t_i)|`` exceeds ``stationary_pos_m`` (the declared position noise floor)
    violates Newtonian free-fall — proving unmodeled external support or hand contact (0 arbitrary constants).
    """
    violations: list[dict[str, Any]] = []
    idx_by_oid = {oid: i for i, oid in enumerate(object_ids)}
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)

    for oid, row in entity_phases.items():
        oi = idx_by_oid.get(oid)
        if oi is None:
            continue
        if com_local_by_object is not None and oid in com_local_by_object:
            com_local = np.asarray(com_local_by_object[oid], dtype=np.float64).reshape(3)
        else:
            vs = verts_sub.get(oid) if verts_sub is not None else None
            if vs is not None and len(vs) > 0:
                vs_arr = np.asarray(vs, dtype=np.float64)
                # Tessellation-invariant AABB midpoint fallback when signed-volume CoM was not passed
                com_local = 0.5 * (np.min(vs_arr, axis=0) + np.max(vs_arr, axis=0))
            else:
                com_local = np.zeros(3, dtype=np.float64)
        for ph in row.get("phases", ()):
            if not ph.get("ballistic"):
                continue
            s, e = int(ph["source_frames"][0]), int(ph["source_frames"][1])
            seg_poses = object_poses[s : e + 1, oi]
            minimax_resid, dt_s, obs_dz, freefall_min_dz = evaluate_ballistic_phase_residual(
                seg_poses=seg_poses,
                seg_timestamps=ts[s : e + 1],
                com_local=com_local,
                gravity_m_s2=gravity_m_s2,
            )
            if minimax_resid <= float(stationary_pos_m):
                continue

            nearest_ent: str | None = None
            nearest_med: float | None = None
            if geom_min_dist and oid in geom_min_dist:
                for cand_ent, d_arr in geom_min_dist[oid].items():
                    med_d = float(np.median(d_arr[s : e + 1]))
                    if math.isfinite(med_d) and (nearest_med is None or med_d < nearest_med):
                        nearest_med = med_d
                        nearest_ent = str(cand_ent)
            violations.append({
                "entity": str(oid),
                "source_frames": [s, e],
                "duration_s": round(dt_s, 4),
                "gravity_compensated_linear_residual_m": round(minimax_resid, 5),
                "position_noise_floor_m": round(float(stationary_pos_m), 5),
                "observed_vertical_range_m": round(obs_dz, 5),
                "newtonian_min_freefall_range_m": round(freefall_min_dz, 5),
                "nearest_supporting_entity": nearest_ent,
                "nearest_median_dist_m": round(nearest_med, 5) if nearest_med is not None else None,
            })
    return violations


__all__ = [
    "GRAVITY_M_S2",
    "STANDARD_GRAVITY_M_S2",
    "_closest_point_on_triangles",
    "audit_ballistic_phases_first_principles",
    "compute_passive_env_support_mask",
    "evaluate_ballistic_phase_residual",
    "infer_support_graph",
    "precompute_support_geometry",
    "repair_unphysical_ballistic_phases",
    "resolve_opening_initial_supports",
    "topological_calibration_order",
    "validate_initial_support_targets_dag",
]
