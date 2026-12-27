"""Pure-RGB 1-DoF articulated mechanism discovery, zero-dependency watertight slicing, and shared FK SSOT.

Design principles (first-principles, zero category/object hardcoding, zero external triangulation engines):
  1. **Shared 1-DoF Forward Kinematics SSOT**: ``compute_part_world_poses`` &
     ``compute_part_world_poses_from_spec`` match MuJoCo ``<body pos=... xyaxes=...><joint pos=... axis=.../>``
     and ``mechanism_fit.py`` identically across Stage D, Stage E, Stage F, and ``canonical_exporter.py``.
  2. **Dependency-Free Watertight Planar Slicer**: ``slice_mesh_watertight`` uses exact pure-NumPy
     half-space triangle clipping + boundary half-edge loop extraction + 2D parity nesting +
     Visibility Bridge (for hollow cross-sections with holes) + pure-NumPy 2D Ear-Clipping
     (zero Steiner vertices) + ``exact_weld_and_validate_manifold`` certification.
  3. **3-Way Model Tournament (6-DoF rigid vs 1-DoF hinge vs 1-DoF slide)**:
     Evaluates ALL three hypotheses with the exact same front-facing visible-surface Chamfer + 2D mask IoU +
     tabletop non-penetration objective, plus a fail-closed ``closed_template_detected`` guard so closed-state
     single-image templates and tipping rigid objects are NEVER falsely split.
  4. **Honest Unmeasured Passive Dynamics**: Emitted ``part_spec`` keeps ``stiffness=0.0, damping=0.0`` and
     omits ``frictionloss`` (``passive_dynamics_calibration="unmeasured"``) so Stage-3 ``passive_equilibrium.py``
     calibrates exact gravity-equilibrium friction honestly.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from pass1.frontend.components import sha
from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.recon.asset_builder import compute_mass_from_coacd_hulls, estimate_mass_from_visual_mesh
from pass1.scene_adapter.collision_fidelity import exact_weld_and_validate_manifold
from pass1.scene_adapter.mechanism_fit import build_part_spec_from_fit


# ---------------------------------------------------------------------------
# 1. Shared 1-DoF Forward Kinematics SSOT (used by Stage D/E/F & exporter)
# ---------------------------------------------------------------------------

def _joint_local_transform(
    axis: np.ndarray,
    pos: np.ndarray,
    joint_type: str,
    q_val: float,
) -> np.ndarray:
    """Single-frame 4x4 local transform of a MuJoCo 1-DoF hinge or slide joint in child frame."""
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    an = float(np.linalg.norm(a))
    if an <= 1e-12:
        raise ValueError("Joint axis has near-zero norm")
    a = a / an
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    T = np.eye(4, dtype=np.float64)
    if joint_type == "hinge":
        R = Rotation.from_rotvec(float(q_val) * a).as_matrix()
        T[:3, :3] = R
        T[:3, 3] = p - (R @ p)
    elif joint_type == "slide":
        T[:3, 3] = float(q_val) * a
    else:
        raise ValueError(f"Unsupported 1-DoF joint_type: {joint_type!r}")
    return T


def compute_part_world_poses(
    T_parent: np.ndarray,
    T_object_part: np.ndarray,
    axis: Sequence[float] | np.ndarray,
    pos: Sequence[float] | np.ndarray,
    joint_type: str,
    q: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Exact MuJoCo 1-DoF child world pose sequence ``T_world_child[t] = T_parent[t] @ T_object_part @ T_joint(q[t])``."""
    Tp = np.asarray(T_parent, dtype=np.float64)
    single = Tp.ndim == 2
    if single:
        Tp = Tp[None, :, :]
    T_op = np.asarray(T_object_part, dtype=np.float64).reshape(4, 4)
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    an = float(np.linalg.norm(a))
    if an <= 1e-12:
        raise ValueError("Joint axis has near-zero norm")
    a = a / an
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    n = len(Tp)
    if len(q_arr) != n:
        raise ValueError(f"Length mismatch: T_parent has {n} frames vs q has {len(q_arr)}")

    out = np.empty((n, 4, 4), dtype=np.float64)
    out[:, 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    R_op = T_op[:3, :3]
    t_op = T_op[:3, 3]

    if joint_type == "hinge":
        R_q = Rotation.from_rotvec(q_arr[:, None] * a[None, :]).as_matrix()  # (N, 3, 3)
        t_q = p[None, :] - np.einsum("tij,j->ti", R_q, p)  # (N, 3)
        R_pc = np.einsum("ij,tjk->tik", R_op, R_q)
        t_pc = t_op[None, :] + np.einsum("ij,tj->ti", R_op, t_q)
    elif joint_type == "slide":
        R_pc = np.repeat(R_op[None, :, :], n, axis=0)
        t_pc = t_op[None, :] + (q_arr[:, None] * (R_op @ a)[None, :])
    else:
        raise ValueError(f"Unsupported 1-DoF joint_type: {joint_type!r}")

    out[:, :3, :3] = np.einsum("tij,tjk->tik", Tp[:, :3, :3], R_pc)
    out[:, :3, 3] = Tp[:, :3, 3] + np.einsum("tij,tj->ti", Tp[:, :3, :3], t_pc)
    return out[0] if single else out


def compute_part_world_poses_from_spec(
    T_parent: np.ndarray,
    part_spec: Mapping[str, Any],
    q: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Convenience SSOT wrapper computing child world poses directly from a ``parts.py``-compliant ``part_spec``."""
    mech = part_spec.get("mechanism") if isinstance(part_spec.get("mechanism"), Mapping) else {}
    T_op = np.asarray(part_spec.get("T_object_part", np.eye(4)), dtype=np.float64)
    if mech.get("type") == "rigid_attached":
        Tp = np.asarray(T_parent, dtype=np.float64)
        if Tp.ndim == 2:
            return Tp @ T_op
        return np.einsum("tij,jk->tik", Tp, T_op)
    jtype = str(mech.get("joint_type") or "hinge")
    axis = np.asarray(mech["axis"], dtype=np.float64)
    pos = np.asarray(mech.get("pos") if mech.get("pos") is not None else [0.0, 0.0, 0.0], dtype=np.float64)
    return compute_part_world_poses(T_parent, T_op, axis, pos, jtype, q)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy 2D Polygon Helpers + Visibility Bridge + Ear-Clipping Capping
# ---------------------------------------------------------------------------

def _poly_signed_area_2d(pts2: np.ndarray) -> float:
    x = pts2[:, 0]
    y = pts2[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_poly_2d(pt: np.ndarray, poly: np.ndarray) -> bool:
    """2D ray-casting even-odd point-in-polygon test."""
    px, py = float(pt[0]), float(pt[1])
    n = len(poly)
    inside = False
    x1, y1 = float(poly[-1, 0]), float(poly[-1, 1])
    for i in range(n):
        x2, y2 = float(poly[i, 0]), float(poly[i, 1])
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_int:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def _cross2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _point_in_tri_2d_inclusive(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-12) -> bool:
    c1 = _cross2d(a, b, p)
    c2 = _cross2d(b, c, p)
    c3 = _cross2d(c, a, p)
    return c1 >= -eps and c2 >= -eps and c3 >= -eps


def _bridge_hole_into_outer(
    outer_idx: list[int],
    hole_idx: list[int],
    pts2_all: np.ndarray,
) -> list[int]:
    """Connect a CW hole loop into a CCW outer loop via Eberly's zero-Steiner-vertex Visibility Bridge."""
    h_pts = pts2_all[hole_idx]
    m_pos = int(np.argmax(h_pts[:, 0]))
    m_v = hole_idx[m_pos]
    mx, my = float(pts2_all[m_v, 0]), float(pts2_all[m_v, 1])

    # Cast horizontal ray +x from M to find closest intersection with outer polygon edges.
    n_out = len(outer_idx)
    best_x = float("inf")
    best_edge = -1
    hit_vertex_pos = -1
    for i in range(n_out):
        u_i = outer_idx[i]
        v_i = outer_idx[(i + 1) % n_out]
        ux, uy = float(pts2_all[u_i, 0]), float(pts2_all[u_i, 1])
        vx, vy = float(pts2_all[v_i, 0]), float(pts2_all[v_i, 1])
        # Only edges crossing y = my from below to above (CCW outer has interior to left of edge!)
        # or horizontally straddling. Check general non-horizontal straddle:
        if (uy <= my < vy) or (vy <= my < uy):
            t = (my - uy) / (vy - uy)
            xi = ux + t * (vx - ux)
            if xi >= mx - 1e-12 and xi < best_x:
                best_x = xi
                best_edge = i
                if abs(t) < 1e-12:
                    hit_vertex_pos = i
                elif abs(1.0 - t) < 1e-12:
                    hit_vertex_pos = (i + 1) % n_out
                else:
                    hit_vertex_pos = -1
        elif abs(uy - my) < 1e-12 and ux >= mx - 1e-12 and ux < best_x:
            best_x = ux
            best_edge = i
            hit_vertex_pos = i

    if best_edge < 0:
        # Fallback: nearest outer vertex to M
        o_pts = pts2_all[outer_idx]
        d2 = np.sum((o_pts - pts2_all[m_v][None, :]) ** 2, axis=1)
        vis_pos = int(np.argmin(d2))
    elif hit_vertex_pos >= 0:
        vis_pos = hit_vertex_pos
    else:
        i0 = best_edge
        i1 = (best_edge + 1) % n_out
        p0 = pts2_all[outer_idx[i0]]
        p1 = pts2_all[outer_idx[i1]]
        p_pos = i0 if float(p0[0]) >= float(p1[0]) else i1
        p_pt = pts2_all[outer_idx[p_pos]]
        i_pt = np.array([best_x, my], dtype=np.float64)
        m_pt = np.array([mx, my], dtype=np.float64)

        # Ensure triangle (M, I, P) is CCW for consistent inside test
        tri_a, tri_b, tri_c = (m_pt, i_pt, p_pt) if _cross2d(m_pt, i_pt, p_pt) >= 0.0 else (m_pt, p_pt, i_pt)

        # Search for any reflex vertices of outer strictly inside triangle (M, I, P)
        best_r_pos = -1
        best_angle = float("inf")
        best_dist = float("inf")
        for k in range(n_out):
            if k == p_pos or outer_idx[k] == outer_idx[p_pos]:
                continue
            prev_pt = pts2_all[outer_idx[(k - 1) % n_out]]
            curr_pt = pts2_all[outer_idx[k]]
            next_pt = pts2_all[outer_idx[(k + 1) % n_out]]
            # Reflex vertex in CCW polygon has cross < 0
            if _cross2d(prev_pt, curr_pt, next_pt) >= -1e-12:
                continue
            if _point_in_tri_2d_inclusive(curr_pt, tri_a, tri_b, tri_c, eps=1e-12):
                dv = curr_pt - m_pt
                dist_r = float(np.linalg.norm(dv))
                if dist_r <= 1e-12:
                    continue
                ang = abs(math.atan2(float(dv[1]), float(dv[0])))
                if (ang < best_angle - 1e-12) or (abs(ang - best_angle) <= 1e-12 and dist_r < best_dist):
                    best_angle = ang
                    best_dist = dist_r
                    best_r_pos = k
        vis_pos = best_r_pos if best_r_pos >= 0 else p_pos

    # Splice hole (reordered to start at m_pos) into outer right after vis_pos
    hole_rot = hole_idx[m_pos:] + hole_idx[:m_pos]
    v_vis = outer_idx[vis_pos]
    return outer_idx[: vis_pos + 1] + hole_rot + [m_v, v_vis] + outer_idx[vis_pos + 1 :]


def _ear_clip_polygon_2d(poly_idx: list[int], pts2_all: np.ndarray) -> list[tuple[int, int, int]]:
    """Pure-NumPy O(n^2) Ear-Clipping triangulation of a simple CCW 2D polygon (zero Steiner vertices)."""
    ring = list(poly_idx)
    # Remove immediate consecutive duplicates
    cleaned: list[int] = []
    for vid in ring:
        if not cleaned or cleaned[-1] != vid:
            cleaned.append(vid)
    while len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    ring = cleaned

    tris: list[tuple[int, int, int]] = []
    if len(ring) < 3:
        return tris

    # Remove trivial zero-area pinches (u, v, u) formed by bridges if adjacent
    def _prune_pinches(r: list[int]) -> list[int]:
        changed = True
        while changed and len(r) >= 3:
            changed = False
            n = len(r)
            for i in range(n):
                if r[(i - 1) % n] == r[(i + 1) % n]:
                    r.pop(i)
                    changed = True
                    break
        return r

    ring = _prune_pinches(ring)
    max_iters = max(4 * len(ring) * len(ring), 200)
    it = 0
    eps_area = 1e-13

    while len(ring) > 3 and it < max_iters:
        it += 1
        n = len(ring)

        # First pop any duplicate consecutive/opposite vertex triple before vectorized ear scoring
        ear_found = False
        for i in range(n):
            i_prev = ring[(i - 1) % n]
            i_curr = ring[i]
            i_next = ring[(i + 1) % n]
            if i_prev == i_curr or i_curr == i_next or i_prev == i_next:
                ring.pop(i)
                ear_found = True
                break
        if ear_found:
            ring = _prune_pinches(ring)
            continue

        ring_arr = np.asarray(ring, dtype=np.int64)
        P = pts2_all[ring_arr]  # (n, 2)
        A = np.roll(P, 1, axis=0)
        B = P
        C = np.roll(P, -1, axis=0)
        cr_all = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
        conv_idx = np.flatnonzero(cr_all > eps_area)

        best_ear_pos = -1
        if len(conv_idx) > 0:
            # Sort convex candidates by descending ear quality (area / perim^2); first unblocked ear is exact argmax!
            l_ab = np.linalg.norm(B[conv_idx] - A[conv_idx], axis=1)
            l_bc = np.linalg.norm(C[conv_idx] - B[conv_idx], axis=1)
            l_ca = np.linalg.norm(A[conv_idx] - C[conv_idx], axis=1)
            perim2 = np.maximum((l_ab + l_bc + l_ca) ** 2, 1e-18)
            scores = cr_all[conv_idx] / perim2
            order = np.lexsort((conv_idx, -scores))
            px = P[:, 0]
            py = P[:, 1]
            for oi_pos in order:
                i = int(conv_idx[int(oi_pos)])
                i_prev = ring[(i - 1) % n]
                i_curr = ring[i]
                i_next = ring[(i + 1) % n]
                ax, ay = float(A[i, 0]), float(A[i, 1])
                bx, by = float(B[i, 0]), float(B[i, 1])
                cx, cy = float(C[i, 0]), float(C[i, 1])

                min_x = min(ax, bx, cx) - 1e-12
                max_x = max(ax, bx, cx) + 1e-12
                min_y = min(ay, by, cy) - 1e-12
                max_y = max(ay, by, cy) + 1e-12
                cand_m = (
                    (px >= min_x)
                    & (px <= max_x)
                    & (py >= min_y)
                    & (py <= max_y)
                    & (ring_arr != i_prev)
                    & (ring_arr != i_curr)
                    & (ring_arr != i_next)
                )
                blocked = False
                if np.any(cand_m):
                    qx = px[cand_m]
                    qy = py[cand_m]
                    coinc = (
                        ((np.abs(qx - ax) <= 1e-12) & (np.abs(qy - ay) <= 1e-12))
                        | ((np.abs(qx - bx) <= 1e-12) & (np.abs(qy - by) <= 1e-12))
                        | ((np.abs(qx - cx) <= 1e-12) & (np.abs(qy - cy) <= 1e-12))
                    )
                    if not np.all(coinc):
                        qx = qx[~coinc]
                        qy = qy[~coinc]
                        c1 = (bx - ax) * (qy - ay) - (by - ay) * (qx - ax)
                        c2 = (cx - bx) * (qy - by) - (cy - by) * (qx - bx)
                        c3 = (ax - cx) * (qy - cy) - (ay - cy) * (qx - cx)
                        if bool(np.any((c1 >= -1e-12) & (c2 >= -1e-12) & (c3 >= -1e-12))):
                            blocked = True
                if not blocked:
                    best_ear_pos = i
                    break

        if best_ear_pos >= 0:
            i_prev = ring[(best_ear_pos - 1) % n]
            i_curr = ring[best_ear_pos]
            i_next = ring[(best_ear_pos + 1) % n]
            tris.append((i_prev, i_curr, i_next))
            ring.pop(best_ear_pos)
            ring = _prune_pinches(ring)
            continue

        # Emergency fallback for numerical-precision tie: clip largest strictly-positive-cross vertex
        # (never drop a boundary vertex without emitting a triangle, which would create a T-junction!).
        if len(conv_idx) > 0:
            best_fb = int(conv_idx[int(np.argmax(cr_all[conv_idx]))])
            tris.append((ring[(best_fb - 1) % n], ring[best_fb], ring[(best_fb + 1) % n]))
            ring.pop(best_fb)
            ring = _prune_pinches(ring)
        else:
            break

    if len(ring) == 3:
        a, b, c = ring[0], ring[1], ring[2]
        if a != b and b != c and a != c and _cross2d(pts2_all[a], pts2_all[b], pts2_all[c]) > eps_area:
            tris.append((a, b, c))
    return tris


def _extract_boundary_cycles(
    faces: np.ndarray,
    pts2_all: np.ndarray,
) -> list[list[int]]:
    """Extract reversed boundary half-edges ``(v -> u)`` of an open mesh and chain into closed 2D loops."""
    from collections import Counter, defaultdict

    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        edge_counts[(ia, ib)] += 1
        edge_counts[(ib, ic)] += 1
        edge_counts[(ic, ia)] += 1

    # Unmatched wall half-edges (u -> v) require reversed cap half-edges (v -> u)
    cap_adj: dict[int, list[int]] = defaultdict(list)
    cap_edges: list[tuple[int, int]] = []
    for (u, v), cnt in edge_counts.items():
        rev_cnt = edge_counts.get((v, u), 0)
        if cnt > rev_cnt:
            for _ in range(cnt - rev_cnt):
                cap_adj[v].append(u)
                cap_edges.append((v, u))

    if not cap_edges:
        return []

    used: Counter[tuple[int, int]] = Counter()
    total_avail: Counter[tuple[int, int]] = Counter(cap_edges)
    cycles: list[list[int]] = []

    for start_u, start_v in cap_edges:
        if used[(start_u, start_v)] >= total_avail[(start_u, start_v)]:
            continue
        loop = [start_u]
        used[(start_u, start_v)] += 1
        prev_v = start_u
        cur_v = start_v
        guard = len(cap_edges) + 4
        closed = False
        while guard > 0:
            guard -= 1
            if cur_v == start_u:
                closed = True
                break
            loop.append(cur_v)
            cands = [nxt for nxt in cap_adj.get(cur_v, []) if used[(cur_v, nxt)] < total_avail[(cur_v, nxt)]]
            if not cands:
                break
            if len(cands) == 1:
                nxt_v = cands[0]
            else:
                # Resolve pinch vertex cleanly by choosing sharpest right-turn (smallest CCW turn angle)
                in_dir = pts2_all[cur_v] - pts2_all[prev_v]
                in_ang = math.atan2(float(in_dir[1]), float(in_dir[0]))
                best_nxt = cands[0]
                best_turn = float("inf")
                for cand in cands:
                    out_dir = pts2_all[cand] - pts2_all[cur_v]
                    turn = (math.atan2(float(out_dir[1]), float(out_dir[0])) - (in_ang + math.pi)) % (2.0 * math.pi)
                    if turn < best_turn:
                        best_turn = turn
                        best_nxt = cand
                nxt_v = best_nxt
            used[(cur_v, nxt_v)] += 1
            prev_v = cur_v
            cur_v = nxt_v
        if closed and len(loop) >= 3:
            cycles.append(loop)
    return cycles


def _clip_triangles_halfspace(
    verts: np.ndarray,
    faces: np.ndarray,
    plane_normal: np.ndarray,
    plane_origin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact half-space triangle clipper keeping ``(x - origin) . normal >= 0`` (zero shapely/trimesh deps).

    Assumes ``plane_origin`` has been perturbed so no input vertex has ``|(v - o) . n| <= 1e-7``.
    Caches edge intersections by undirected edge ``(min(u, v), max(u, v))`` so adjacent triangles
    share exact bitwise-identical cut-plane vertices with zero T-junctions.
    """
    s = (verts - plane_origin[None, :]) @ plane_normal
    pos = s > 0.0
    out_verts: list[np.ndarray] = [v.copy() for v in verts]
    edge_cache: dict[tuple[int, int], int] = {}
    out_faces: list[tuple[int, int, int]] = []

    def _edge_intersect(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        cached = edge_cache.get(key)
        if cached is not None:
            return cached
        su, sv = float(s[u]), float(s[v])
        t = su / (su - sv)
        pt = verts[u] + t * (verts[v] - verts[u])
        # Project numerically onto exact plane (zero floating-point drift)
        pt = pt - float(np.dot(pt - plane_origin, plane_normal)) * plane_normal
        idx = len(out_verts)
        out_verts.append(pt)
        edge_cache[key] = idx
        return idx

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = bool(pos[i0]), bool(pos[i1]), bool(pos[i2])
        cnt = int(p0) + int(p1) + int(p2)
        if cnt == 0:
            continue
        if cnt == 3:
            out_faces.append((i0, i1, i2))
        elif cnt == 1:
            # Cyclically rotate so positive vertex is first (preserves CCW winding!)
            if p0:
                a, b, c = i0, i1, i2
            elif p1:
                a, b, c = i1, i2, i0
            else:
                a, b, c = i2, i0, i1
            ab = _edge_intersect(a, b)
            ac = _edge_intersect(a, c)
            out_faces.append((a, ab, ac))
        else:  # cnt == 2: cyclically rotate so negative vertex is last (preserves CCW winding!)
            if not p2:
                a, b, c = i0, i1, i2
            elif not p0:
                a, b, c = i1, i2, i0
            else:
                a, b, c = i2, i0, i1
            bc = _edge_intersect(b, c)
            ca = _edge_intersect(c, a)
            out_faces.append((a, b, bc))
            out_faces.append((a, bc, ca))

    if not out_faces:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    return np.asarray(out_verts, dtype=np.float64), np.asarray(out_faces, dtype=np.int64)


def slice_mesh_watertight(
    mesh: trimesh.Trimesh,
    plane_normal: Sequence[float] | np.ndarray,
    plane_origin: Sequence[float] | np.ndarray,
) -> tuple[trimesh.Trimesh | None, dict[str, Any]]:
    """Slice a closed mesh keeping the ``(x - origin) . normal >= 0`` half-space and cap watertight with zero external engines.

    Pure-NumPy half-space triangle clipping + boundary cycle extraction + 2D parity nesting +
    Visibility Bridge + pure-NumPy Ear-Clipping + ``exact_weld_and_validate_manifold``.
    """
    n = np.asarray(plane_normal, dtype=np.float64).reshape(3)
    nn = float(np.linalg.norm(n))
    if nn <= 1e-12:
        return None, {"ok": False, "reason": "zero_plane_normal"}
    n = n / nn
    o = np.asarray(plane_origin, dtype=np.float64).reshape(3)

    # Pre-clean input mesh copy (exact weld + drop degenerate triangles)
    v_in = np.asarray(mesh.vertices, dtype=np.float64)
    f_in = np.asarray(mesh.faces, dtype=np.int64)
    if len(v_in) < 4 or len(f_in) < 4:
        return None, {"ok": False, "reason": "degenerate_input_mesh"}
    v_in = v_in.copy()
    v_in[v_in == 0.0] = 0.0
    uniq_in, inv_in = np.unique(v_in, axis=0, return_inverse=True)
    f_w = inv_in[f_in]
    # Ensure positive outward volume orientation
    sv0, sv1, sv2 = uniq_in[f_w[:, 0]], uniq_in[f_w[:, 1]], uniq_in[f_w[:, 2]]
    areas_in = 0.5 * np.linalg.norm(np.cross(sv1 - sv0, sv2 - sv0), axis=1)
    keep_in = (f_w[:, 0] != f_w[:, 1]) & (f_w[:, 1] != f_w[:, 2]) & (f_w[:, 2] != f_w[:, 0]) & (areas_in > 1e-14)
    f_w = f_w[keep_in]
    if len(f_w) < 4:
        return None, {"ok": False, "reason": "degenerate_after_clean"}
    signed_vol_in = float(np.sum(np.einsum("ij,ij->i", uniq_in[f_w[:, 0]], np.cross(uniq_in[f_w[:, 1]], uniq_in[f_w[:, 2]]))) / 6.0)
    if signed_vol_in < 0.0:
        f_w = f_w[:, [0, 2, 1]]

    # Deterministic coplanar perturbation so no source vertex lies within 2e-6 m of the cut plane
    # (prevents submicron cut planes from collapsing near-plane faces onto the cut boundary).
    o_eff = o.copy()
    found_clear_plane = False
    for shift_k in (0, 1, -1, 2, -2, 3, -3, 5, -5, 8, -8, 13, -13):
        cand_o = o + (shift_k * 5.3e-6) * n
        s_dist = (uniq_in - cand_o[None, :]) @ n
        if float(np.min(np.abs(s_dist))) > 2.0e-6:
            o_eff = cand_o
            found_clear_plane = True
            break
    if not found_clear_plane:
        for shift_k in range(1, 51):
            for sgn in (1.0, -1.0):
                cand_o = o + (sgn * shift_k * 1.13e-5) * n
                s_dist = (uniq_in - cand_o[None, :]) @ n
                if float(np.min(np.abs(s_dist))) > 2.0e-6:
                    o_eff = cand_o
                    found_clear_plane = True
                    break
            if found_clear_plane:
                break

    s_all = (uniq_in - o_eff[None, :]) @ n
    if not bool(np.any(s_all > 1e-6)):
        return None, {"ok": False, "reason": "empty_positive_halfspace"}
    if bool(np.all(s_all >= -1e-6)):
        # Whole mesh lies inside kept half-space; nothing cut
        m_full = trimesh.Trimesh(vertices=uniq_in, faces=f_w, process=False)
        _, _, rep = exact_weld_and_validate_manifold(uniq_in, f_w)
        ok_uncut = bool(rep["strict_watertight_manifold"] and rep["signed_volume_m3"] > 1e-10)
        return (m_full if ok_uncut else None), {
            "ok": ok_uncut,
            "uncut": True,
            "manifold": rep,
        }

    v_s, f_s = _clip_triangles_halfspace(uniq_in, f_w, n, o_eff)
    if len(v_s) < 3 or len(f_s) < 1:
        return None, {"ok": False, "reason": "slice_returned_empty"}

    # Snap ONLY exact plane-intersection vertices (|sd| < 1e-9 << 2e-6 vertex avoidance) onto the cut plane,
    # then weld near-coincident intersection duplicates at 1e-9 m and clean zero-area slivers.
    sd = (v_s - o_eff[None, :]) @ n
    on_plane = np.abs(sd) < 1e-9
    v_s[on_plane] = v_s[on_plane] - sd[on_plane, None] * n[None, :]
    q_key = np.round(v_s * 1e9).astype(np.int64)
    _, first_idx, inv_s = np.unique(q_key, axis=0, return_index=True, return_inverse=True)
    v_weld = v_s[first_idx]
    f_weld = inv_s[f_s]

    a_v, b_v, c_v = v_weld[f_weld[:, 0]], v_weld[f_weld[:, 1]], v_weld[f_weld[:, 2]]
    areas_s = 0.5 * np.linalg.norm(np.cross(b_v - a_v, c_v - a_v), axis=1)
    good_f = (f_weld[:, 0] != f_weld[:, 1]) & (f_weld[:, 1] != f_weld[:, 2]) & (f_weld[:, 2] != f_weld[:, 0]) & (areas_s > 1e-14)
    f_weld = f_weld[good_f]
    if len(f_weld) < 1:
        return None, {"ok": False, "reason": "no_valid_sliced_faces"}

    # Orthonormal 2D basis (e1, e2) on cut plane with e1 x e2 = -n (outward cap normal)
    cap_n = -n
    ref_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(cap_n[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(cap_n, ref_ax)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(cap_n, e1)
    e2 /= float(np.linalg.norm(e2))

    rel_v = v_weld - o_eff[None, :]
    pts2 = np.stack([rel_v @ e1, rel_v @ e2], axis=-1)

    cycles = _extract_boundary_cycles(f_weld, pts2)
    cap_tris: list[tuple[int, int, int]] = []
    if cycles:
        outers: list[tuple[float, list[int]]] = []
        holes: list[tuple[float, list[int]]] = []
        for cyc in cycles:
            area2 = _poly_signed_area_2d(pts2[cyc])
            if area2 > 1e-12:
                outers.append((area2, cyc))
            elif area2 < -1e-12:
                holes.append((area2, cyc))

        # Assign each CW hole to its tightest enclosing CCW outer polygon
        holes_by_outer: dict[int, list[list[int]]] = {oi: [] for oi in range(len(outers))}
        for _, h_cyc in holes:
            probe_pt = pts2[h_cyc[0]]
            best_oi = -1
            best_area = float("inf")
            for oi, (o_area, o_cyc) in enumerate(outers):
                if _point_in_poly_2d(probe_pt, pts2[o_cyc]) and o_area < best_area:
                    best_area = o_area
                    best_oi = oi
            if best_oi >= 0:
                holes_by_outer[best_oi].append(h_cyc)

        for oi, (_, o_cyc) in enumerate(outers):
            merged = list(o_cyc)
            o_holes = holes_by_outer[oi]
            # Process holes from rightmost x_max to leftmost (Eberly ordering invariant!)
            o_holes.sort(key=lambda hc: float(np.max(pts2[hc, 0])), reverse=True)
            for h_cyc in o_holes:
                merged = _bridge_hole_into_outer(merged, h_cyc, pts2)
            cap_tris.extend(_ear_clip_polygon_2d(merged, pts2))

    if cap_tris:
        f_cap = np.asarray(cap_tris, dtype=np.int64).reshape(-1, 3)
        f_comb = np.concatenate([f_weld, f_cap], axis=0)
    else:
        f_comb = f_weld

    # Compact to only referenced vertices
    used_v = np.unique(f_comb)
    remap = np.full(len(v_weld), -1, dtype=np.int64)
    remap[used_v] = np.arange(len(used_v), dtype=np.int64)
    v_final = v_weld[used_v]
    f_final = remap[f_comb]

    # Exact SSOT strict watertight 2-manifold & non-self-intersection certification (zero external deps!)
    v_cert, f_cert, rep = exact_weld_and_validate_manifold(v_final, f_final)
    ok = bool(
        rep["strict_watertight_manifold"]
        and rep["signed_volume_m3"] > 1e-10
        and rep["retained_faces"] >= 4
    )
    out_mesh = trimesh.Trimesh(vertices=v_cert, faces=f_cert, process=False)
    return (out_mesh if ok else None), {
        "ok": ok,
        "n_cycles": len(cycles),
        "n_cap_tris": len(cap_tris),
        "manifold": rep,
    }


# ---------------------------------------------------------------------------
# 3. Pure-RGB 1-DoF Articulated Discovery & 3-Way Tournament
# ---------------------------------------------------------------------------

def _unproject_obs_cloud_world(
    depth_m: np.ndarray,
    K: np.ndarray,
    T_wc_t: np.ndarray,
    mask: np.ndarray,
    *,
    max_points: int = 1200,
    min_depth_m: float = 0.05,
    max_depth_m: float = 3.5,
) -> np.ndarray:
    h, w = depth_m.shape
    stride = 2 if (h * w) >= 160000 else 1
    ys = np.arange(0, h, stride, dtype=np.int64)
    xs = np.arange(0, w, stride, dtype=np.int64)
    uu, vv = np.meshgrid(xs, ys)
    z = depth_m[vv, uu]
    ok = mask[vv, uu] & np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    if int(np.sum(ok)) < 20:
        return np.zeros((0, 3), dtype=np.float64)
    zv = z[ok].astype(np.float64)
    q10, q90 = np.percentile(zv, [10, 90])
    iqr = max(float(q90 - q10), 0.04)
    inl = (zv >= q10 - 0.5 * iqr) & (zv <= q90 + 0.5 * iqr)
    if int(np.sum(inl)) < 15:
        return np.zeros((0, 3), dtype=np.float64)
    u = uu[ok][inl].astype(np.float64)
    v = vv[ok][inl].astype(np.float64)
    zv = zv[inl]
    if len(zv) > max_points:
        sel = np.linspace(0, len(zv) - 1, max_points, dtype=int)
        u, v, zv = u[sel], v[sel], zv[sel]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    pts_c = np.stack([(u - cx) * zv / fx, (v - cy) * zv / fy, zv], axis=-1)
    return (pts_c @ T_wc_t[:3, :3].T) + T_wc_t[:3, 3][None, :]


def _sample_mesh_pts_and_normals(mesh: trimesh.Trimesh, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    # Deterministic uniform surface sampling via triangle area CDF
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-14)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    v0, v1, v2 = v0[valid], v1[valid], v2[valid]
    fnrms = cross[valid] / norms[valid, None]
    areas = 0.5 * norms[valid]
    probs = areas / float(np.sum(areas))
    f_sel = rng.choice(len(v0), size=int(n_samples), replace=True, p=probs)
    r1 = np.sqrt(rng.random(int(n_samples)))
    r2 = rng.random(int(n_samples))
    pts = (1.0 - r1)[:, None] * v0[f_sel] + (r1 * (1.0 - r2))[:, None] * v1[f_sel] + (r1 * r2)[:, None] * v2[f_sel]
    return pts, fnrms[f_sel]


def _fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Fit unit normal plane ``n . x = d`` via SVD; return ``(n, d, rms_residual, bbox_extent)``."""
    c = np.mean(pts, axis=0)
    centered = pts - c[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n = vt[-1]
    n = n / max(float(np.linalg.norm(n)), 1e-15)
    d = float(np.dot(n, c))
    res = float(np.sqrt(np.mean((centered @ n) ** 2)))
    ext = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    return n, d, res, max(ext, 1e-6)


def _otsu_threshold_1d(vals: np.ndarray, n_bins: int = 48) -> float:
    v = np.asarray(vals, dtype=np.float64)
    vmin, vmax = float(np.min(v)), float(np.max(v))
    if vmax - vmin <= 1e-9:
        return vmin
    hist, edges = np.histogram(v, bins=n_bins, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(centers[idx])


def _smooth_vertex_labels_graph(faces: np.ndarray, labels: np.ndarray, n_iters: int = 3) -> np.ndarray:
    """Majority-vote label smoothing over mesh vertex adjacency graph (removes isolated noise islands)."""
    n_v = len(labels)
    adj: list[list[int]] = [[] for _ in range(n_v)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].extend((ib, ic))
        adj[ib].extend((ia, ic))
        adj[ic].extend((ia, ib))
    cur = np.asarray(labels, dtype=bool).copy()
    for _ in range(int(n_iters)):
        nxt = cur.copy()
        for vi in range(n_v):
            nbrs = adj[vi]
            if not nbrs:
                continue
            votes = sum(1 for nb in nbrs if cur[nb])
            if votes * 2 > len(nbrs):
                nxt[vi] = True
            elif votes * 2 < len(nbrs):
                nxt[vi] = False
        cur = nxt
    return cur


def _extract_seam_vertices(faces: np.ndarray, child_label: np.ndarray) -> np.ndarray:
    """Return indices of vertices incident to at least one edge crossing base <-> child."""
    f = np.asarray(faces, dtype=np.int64)
    lb = child_label[f]
    mixed = (lb[:, 0] != lb[:, 1]) | (lb[:, 1] != lb[:, 2]) | (lb[:, 2] != lb[:, 0])
    if not np.any(mixed):
        return np.empty(0, dtype=np.int64)
    return np.unique(f[mixed])


def _visible_surface_chamfer_and_iou(
    pts_w: np.ndarray,
    nrms_w: np.ndarray,
    obs_cloud_w: np.ndarray,
    obs_tree: cKDTree,
    cam_pos_w: np.ndarray,
    K: np.ndarray,
    T_cw: np.ndarray,
    mask_ds: np.ndarray,
    ds_factor: int,
    *,
    clip_m: float = 0.15,
    r_obj: float = 0.15,
) -> tuple[float, float, float]:
    """Compute front-facing visible-surface bidirectional Chamfer (m), 2D mask IoU, and composite loss."""
    view = cam_pos_w[None, :] - pts_w
    vnorm = np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-12)
    vis = np.einsum("ij,ij->i", nrms_w, view / vnorm) > 0.10
    vis_pts = pts_w[vis] if int(np.sum(vis)) >= 30 else pts_w

    # Model -> Observed
    d_m2o, _ = obs_tree.query(vis_pts, k=1)
    d_m2o = np.minimum(np.asarray(d_m2o, dtype=np.float64), clip_m)
    # Observed -> Model
    m_tree = cKDTree(vis_pts)
    d_o2m, _ = m_tree.query(obs_cloud_w, k=1)
    d_o2m = np.minimum(np.asarray(d_o2m, dtype=np.float64), clip_m)
    chamfer = float(0.5 * np.mean(d_m2o) + 0.5 * np.mean(d_o2m))

    # 2D silhouette IoU on downsampled mask grid
    h_ds, w_ds = mask_ds.shape
    pts_c = (vis_pts @ T_cw[:3, :3].T) + T_cw[:3, 3][None, :]
    in_front = pts_c[:, 2] > 0.05
    iou = 0.0
    if np.any(in_front):
        pc = pts_c[in_front]
        u = np.round((K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]) / float(ds_factor)).astype(np.int64)
        v = np.round((K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]) / float(ds_factor)).astype(np.int64)
        in_img = (u >= 0) & (u < w_ds) & (v >= 0) & (v < h_ds)
        if np.any(in_img):
            proj = np.zeros((h_ds, w_ds), dtype=bool)
            proj[v[in_img], u[in_img]] = True
            # 3x3 dilation covers sparse surface samples cleanly at 1/4 resolution
            p_dil = proj.copy()
            p_dil[1:, :] |= proj[:-1, :]
            p_dil[:-1, :] |= proj[1:, :]
            p_dil[:, 1:] |= p_dil[:, :-1]
            p_dil[:, :-1] |= p_dil[:, 1:]
            inter = int(np.sum(p_dil & mask_ds))
            union = int(np.sum(p_dil | mask_ds))
            iou = float(inter) / float(max(union, 1))

    # Composite metric in metres: Chamfer + 0.10 * r_obj * (1 - IoU)
    loss = chamfer + 0.10 * float(r_obj) * (1.0 - iou)
    return chamfer, iou, loss


def _solve_1dof_trajectory_dp_and_refine(
    base_pts_l: np.ndarray,
    base_nrms_l: np.ndarray,
    child_pts_l: np.ndarray,
    child_nrms_l: np.ndarray,
    T_base: np.ndarray,
    axis_l: np.ndarray,
    pivot_l: np.ndarray,
    joint_type: str,
    q_grid: np.ndarray,
    obs_clouds_w: list[np.ndarray],
    obs_trees: list[cKDTree | None],
    cam_pos_w: np.ndarray,
    T_cw: np.ndarray,
    K: np.ndarray,
    masks_ds: np.ndarray,
    ds_factor: int,
    valid_frames: list[int],
    *,
    r_obj: float,
    table_pen_tol_m: float = 0.003,
) -> tuple[np.ndarray, float, float, float]:
    """Global 1D grid evaluation + Viterbi temporal smoothing + continuous golden-section refinement for q(t)."""
    n_frames = len(T_base)
    n_q = len(q_grid)
    cost_mat = np.full((n_frames, n_q), 0.0, dtype=np.float64)

    # Precompute transformed base points/normals per valid frame
    base_w_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for t in valid_frames:
        Rb, pb = T_base[t, :3, :3], T_base[t, :3, 3]
        base_w_cache[t] = ((base_pts_l @ Rb.T) + pb[None, :], base_nrms_l @ Rb.T)

    # Precompute child local transformed samples for every grid value q_k
    a = axis_l / max(float(np.linalg.norm(axis_l)), 1e-15)
    child_q_pts: list[np.ndarray] = []
    child_q_nrms: list[np.ndarray] = []
    for qv in q_grid:
        if joint_type == "hinge":
            Rq = Rotation.from_rotvec(float(qv) * a).as_matrix()
            pq = pivot_l - (Rq @ pivot_l)
            child_q_pts.append((child_pts_l @ Rq.T) + pq[None, :])
            child_q_nrms.append(child_nrms_l @ Rq.T)
        else:
            child_q_pts.append(child_pts_l + (float(qv) * a)[None, :])
            child_q_nrms.append(child_nrms_l)

    def _frame_q_eval(t: int, qv: float) -> tuple[float, float, float]:
        tree = obs_trees[t]
        cloud = obs_clouds_w[t]
        if tree is None or len(cloud) < 15:
            return 0.0, 1.0, 0.0
        bp, bn = base_w_cache[t]
        Rb, pb = T_base[t, :3, :3], T_base[t, :3, 3]
        if joint_type == "hinge":
            Rq = Rotation.from_rotvec(float(qv) * a).as_matrix()
            pq = pivot_l - (Rq @ pivot_l)
            cp_l = (child_pts_l @ Rq.T) + pq[None, :]
            cn_l = child_nrms_l @ Rq.T
        else:
            cp_l = child_pts_l + (float(qv) * a)[None, :]
            cn_l = child_nrms_l
        cp_w = (cp_l @ Rb.T) + pb[None, :]
        cn_w = cn_l @ Rb.T
        min_z = float(np.min(cp_w[:, 2])) if len(cp_w) else 0.0
        z_pen = max(0.0, -(min_z + table_pen_tol_m)) * 2.0
        comb_p = np.concatenate([bp, cp_w], axis=0)
        comb_n = np.concatenate([bn, cn_w], axis=0)
        ch, iou, loss = _visible_surface_chamfer_and_iou(
            comb_p, comb_n, cloud, tree, cam_pos_w[t], K, T_cw[t], masks_ds[t], ds_factor, r_obj=r_obj
        )
        return ch, iou, loss + z_pen

    for t in valid_frames:
        tree = obs_trees[t]
        cloud = obs_clouds_w[t]
        if tree is None or len(cloud) < 15:
            continue
        bp, bn = base_w_cache[t]
        Rb, pb = T_base[t, :3, :3], T_base[t, :3, 3]
        for qi in range(n_q):
            cp_w = (child_q_pts[qi] @ Rb.T) + pb[None, :]
            cn_w = child_q_nrms[qi] @ Rb.T
            min_z = float(np.min(cp_w[:, 2])) if len(cp_w) else 0.0
            z_pen = max(0.0, -(min_z + table_pen_tol_m)) * 2.0
            comb_p = np.concatenate([bp, cp_w], axis=0)
            comb_n = np.concatenate([bn, cn_w], axis=0)
            _, _, loss = _visible_surface_chamfer_and_iou(
                comb_p, comb_n, cloud, tree, cam_pos_w[t], K, T_cw[t], masks_ds[t], ds_factor, r_obj=r_obj
            )
            cost_mat[t, qi] = loss + z_pen

    # Dynamic programming (Viterbi) temporal smoothing along valid_frames
    step_scale = float(q_grid[1] - q_grid[0]) if n_q > 1 else 1.0
    smooth_w = (0.0025 * float(r_obj)) / max(step_scale ** 2, 1e-8)
    # Pairwise quadratic smoothness matrix normalized to step units
    dq_mat = (q_grid[:, None] - q_grid[None, :]) ** 2
    pen_mat = smooth_w * dq_mat

    dp = np.zeros((len(valid_frames), n_q), dtype=np.float64)
    back = np.zeros((len(valid_frames), n_q), dtype=np.int64)
    dp[0] = cost_mat[valid_frames[0]]
    for k in range(1, len(valid_frames)):
        t_cur = valid_frames[k]
        # dp[k-1, prev] + pen_mat[prev, cur]
        trans = dp[k - 1][:, None] + pen_mat
        best_prev = np.argmin(trans, axis=0)
        dp[k] = cost_mat[t_cur] + trans[best_prev, np.arange(n_q)]
        back[k] = best_prev

    q_idx_path = np.zeros(len(valid_frames), dtype=np.int64)
    q_idx_path[-1] = int(np.argmin(dp[-1]))
    for k in range(len(valid_frames) - 2, -1, -1):
        q_idx_path[k] = back[k + 1, q_idx_path[k + 1]]

    # Continuous bounded local refinement around DP path
    q_valid = np.empty(len(valid_frames), dtype=np.float64)
    half_win = 1.5 * abs(step_scale)
    q_lo_all, q_hi_all = float(q_grid[0]), float(q_grid[-1])
    ch_vals: list[float] = []
    iou_vals: list[float] = []
    loss_vals: list[float] = []
    for k, t in enumerate(valid_frames):
        q_c = float(q_grid[q_idx_path[k]])
        lo = max(q_lo_all, q_c - half_win)
        hi = min(q_hi_all, q_c + half_win)
        res = minimize_scalar(
            lambda q_try: _frame_q_eval(t, float(q_try))[2],
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-3, "maxiter": 14},
        )
        q_opt = float(res.x) if bool(res.success) and math.isfinite(float(res.x)) else q_c
        q_valid[k] = q_opt
        ch_t, iou_t, loss_t = _frame_q_eval(t, q_opt)
        ch_vals.append(ch_t)
        iou_vals.append(iou_t)
        loss_vals.append(loss_t)

    # Interpolate unobserved frames cleanly
    v_idx = np.asarray(valid_frames, dtype=np.float64)
    q_full = np.interp(np.arange(n_frames, dtype=np.float64), v_idx, q_valid)
    return (
        q_full,
        float(np.mean(ch_vals)) if ch_vals else float("inf"),
        float(np.mean(iou_vals)) if iou_vals else 0.0,
        float(np.mean(loss_vals)) if loss_vals else float("inf"),
    )


def discover_and_fit_articulated_rgb(
    *,
    oid: str,
    whole_mesh_path: Path,
    T_wo_rigid: np.ndarray,
    obs_rigid: np.ndarray,
    masks: np.ndarray,
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    init_frame: int,
    kinematic_hint: str,
    out_dir: Path,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Run pure-RGB 1-DoF articulated discovery & 3-way tournament (6-DoF rigid vs hinge vs slide).

    Returns ``{"status": "articulated", ...}`` ONLY when a watertight 1-DoF mechanism beats full
    6-DoF rigid tracking by the public ``ReconPolicyConfig`` margin on front-facing visible Chamfer
    and composite loss; otherwise returns ``{"status": "rigid_...", ...}`` fail-closed.
    """
    if not bool(policy.artic_rgb_enabled):
        return {"status": "disabled"}

    whole_mesh = trimesh.load(str(whole_mesh_path), force="mesh", process=False)
    if not isinstance(whole_mesh, trimesh.Trimesh) or len(whole_mesh.vertices) < 12 or len(whole_mesh.faces) < 12:
        return {"status": "rejected_degenerate_mesh"}

    n_frames, h, w = depth_maps.shape
    if n_frames < 5:
        return {"status": "rejected_too_few_frames"}

    # 1. Extract observed world point clouds & downsampled 2D masks (strictly filtering non-finite poses/cameras!)
    T_wo_arr = np.asarray(T_wo_rigid, dtype=np.float64)
    T_wc_arr = np.asarray(T_wc, dtype=np.float64)
    if T_wo_arr.shape != (n_frames, 4, 4) or T_wc_arr.shape != (n_frames, 4, 4):
        return {"status": "rejected_invalid_pose_shape"}
    obs_arr = (
        np.asarray(obs_rigid, dtype=bool).reshape(-1)
        if obs_rigid is not None and len(np.asarray(obs_rigid).reshape(-1)) == n_frames
        else np.ones(n_frames, dtype=bool)
    )
    pose_finite = np.array([bool(np.all(np.isfinite(T_wo_arr[t]))) for t in range(n_frames)], dtype=bool)
    cam_finite = np.array([bool(np.all(np.isfinite(T_wc_arr[t]))) for t in range(n_frames)], dtype=bool)

    obs_clouds_w: list[np.ndarray] = []
    obs_trees: list[cKDTree | None] = []
    valid_frames: list[int] = []
    cam_pos_w = np.zeros((n_frames, 3), dtype=np.float64)
    T_cw = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n_frames, axis=0)
    for t in range(n_frames):
        if not bool(cam_finite[t]):
            obs_clouds_w.append(np.zeros((0, 3), dtype=np.float64))
            obs_trees.append(None)
            continue
        cam_pos_w[t] = T_wc_arr[t, :3, 3]
        R_wc = T_wc_arr[t, :3, :3]
        T_cw[t, :3, :3] = R_wc.T
        T_cw[t, :3, 3] = -(R_wc.T @ T_wc_arr[t, :3, 3])
        cloud = _unproject_obs_cloud_world(
            depth_maps[t],
            K,
            T_wc_arr[t],
            masks[t],
            min_depth_m=policy.min_valid_depth_m,
            max_depth_m=min(3.5, policy.max_valid_depth_m),
        )
        obs_clouds_w.append(cloud)
        if len(cloud) >= 25 and bool(pose_finite[t]):
            obs_trees.append(cKDTree(cloud))
            valid_frames.append(t)
        else:
            obs_trees.append(None)

    if len(valid_frames) < 5:
        status_rej = (
            "rejected_non_finite_rigid_track"
            if int(np.sum(pose_finite & cam_finite)) < 5
            else "rejected_insufficient_valid_depth_frames"
        )
        return {
            "status": status_rej,
            "valid_frames": len(valid_frames),
            "finite_pose_frames": int(np.sum(pose_finite)),
        }

    ds_factor = 4 if min(h, w) >= 240 else 2
    masks_ds = masks[:, ::ds_factor, ::ds_factor].astype(bool)

    # Choose reference open frame t_ref: prefer observed finite valid frames (`obs_rigid[t]`), falling back to valid_frames
    obs_valid_frames = [t for t in valid_frames if bool(obs_arr[t])]
    ref_pool = obs_valid_frames if obs_valid_frames else valid_frames
    t_ref = int(init_frame) if int(init_frame) in ref_pool else min(ref_pool, key=lambda x: abs(x - int(init_frame)))
    T_ref = T_wo_arr[t_ref].copy()
    V_local = np.asarray(whole_mesh.vertices, dtype=np.float64)
    F_local = np.asarray(whole_mesh.faces, dtype=np.int64)
    mesh_diag = max(float(np.linalg.norm(V_local.max(axis=0) - V_local.min(axis=0))), 0.02)
    r_obj = 0.5 * mesh_diag
    V_ref_w = (V_local @ T_ref[:3, :3].T) + T_ref[:3, 3][None, :]
    ref_tree = cKDTree(V_ref_w)

    # 2. Fast bidirectional d_vac / d_appear pre-screen
    n_v = len(V_local)
    d_vac_all = np.zeros((len(valid_frames), n_v), dtype=np.float64)
    p90_vac = np.zeros(len(valid_frames), dtype=np.float64)
    p90_appear = np.zeros(len(valid_frames), dtype=np.float64)
    for ki, t in enumerate(valid_frames):
        d_v, _ = obs_trees[t].query(V_ref_w, k=1)
        d_vac_all[ki] = d_v
        p90_vac[ki] = float(np.percentile(d_v, 90))
        d_a, _ = ref_tree.query(obs_clouds_w[t], k=1)
        p90_appear[ki] = float(np.percentile(d_a, 90))

    max_p90_vac = float(np.max(p90_vac))
    max_p90_appear = float(np.max(p90_appear))
    vac_floor = float(policy.artic_vacate_bimodal_min_m)

    # Closed-template fail-closed guard (P1-1): observed cloud grows far outward from a collapsed template
    # without the template itself vacating comparably (open templates have p90_vac >> p90_appear!).
    closed_ratio = float(policy.artic_closed_template_appear_ratio)
    if max_p90_appear >= vac_floor and max_p90_appear > closed_ratio * max(max_p90_vac, 0.015):
        return {
            "status": "rejected_closed_template",
            "closed_template_detected": True,
            "t_ref": t_ref,
            "max_p90_vac_m": round(max_p90_vac, 5),
            "max_p90_appear_m": round(max_p90_appear, 5),
        }

    if max_p90_vac < vac_floor:
        return {
            "status": "rigid_fast_exit",
            "closed_template_detected": False,
            "t_ref": t_ref,
            "max_p90_vac_m": round(max_p90_vac, 5),
            "max_p90_appear_m": round(max_p90_appear, 5),
        }

    # 3. Partition vertices into base vs moving child using top-3 vacate frames + Otsu + graph smoothing
    top_k = min(3, len(valid_frames))
    ext_k_idx = np.argsort(-p90_vac)[:top_k]
    d_vert = np.median(d_vac_all[ext_k_idx], axis=0)
    tau = _otsu_threshold_1d(d_vert)
    raw_child = d_vert >= max(tau, 0.5 * vac_floor)
    child_lbl = _smooth_vertex_labels_graph(F_local, raw_child, n_iters=3)

    min_frac = float(policy.artic_min_part_vertex_fraction)
    child_frac = float(np.mean(child_lbl))
    if child_frac < min_frac or (1.0 - child_frac) < min_frac:
        return {
            "status": "rejected_unbalanced_partition",
            "t_ref": t_ref,
            "child_vertex_fraction": round(child_frac, 4),
            "max_p90_vac_m": round(max_p90_vac, 5),
        }

    # 4. Evaluate Baseline 0: Full 6-DoF Rigid Tracking using the EXACT same visible-surface objective!
    whole_pts_l, whole_nrms_l = _sample_mesh_pts_and_normals(whole_mesh, 1000)
    rigid_ch_list: list[float] = []
    rigid_iou_list: list[float] = []
    rigid_loss_list: list[float] = []
    for t in valid_frames:
        Rw, pw = T_wo_arr[t, :3, :3], T_wo_arr[t, :3, 3]
        pw_pts = (whole_pts_l @ Rw.T) + pw[None, :]
        pw_nrms = whole_nrms_l @ Rw.T
        ch_t, iou_t, loss_t = _visible_surface_chamfer_and_iou(
            pw_pts, pw_nrms, obs_clouds_w[t], obs_trees[t], cam_pos_w[t], K, T_cw[t], masks_ds[t], ds_factor, r_obj=r_obj
        )
        rigid_ch_list.append(ch_t)
        rigid_iou_list.append(iou_t)
        rigid_loss_list.append(loss_t)
    rigid_chamfer = float(np.mean(rigid_ch_list))
    rigid_iou = float(np.mean(rigid_iou_list))
    rigid_loss = float(np.mean(rigid_loss_list))

    # Build candidate T_base sequence: keep T_base anchored at T_ref if base vertices stay occupied in world frame
    # across the majority of frames (75th percentile avoids single-frame hand occlusion spikes on long videos);
    # otherwise fall back to finite-interpolated T_wo_arr for moving carriers.
    base_v_ref_w = V_ref_w[~child_lbl]
    base_med_vac = float(np.percentile([np.median(d_vac_all[ki, ~child_lbl]) for ki in range(len(valid_frames))], 75))
    if base_med_vac <= max(0.025, 0.12 * mesh_diag):
        T_base_seq = np.repeat(T_ref[None, :, :], n_frames, axis=0)
        base_track_mode = "stationary_anchored_at_t_ref"
    else:
        T_base_seq = T_wo_arr.copy()
        if not bool(np.all(pose_finite)):
            fin_idx = np.where(pose_finite)[0]
            if len(fin_idx) == 1:
                T_base_seq[:] = T_wo_arr[fin_idx[0]]
            else:
                f_axis = np.arange(n_frames, dtype=np.float64)
                fin_f = fin_idx.astype(np.float64)
                clamped_f = np.clip(f_axis, fin_f[0], fin_f[-1])
                slerp_b = Slerp(fin_f, Rotation.from_matrix(T_wo_arr[fin_idx, :3, :3]))
                R_interp = slerp_b(clamped_f).as_matrix()
                t_interp = np.stack([np.interp(f_axis, fin_f, T_wo_arr[fin_idx, ax, 3]) for ax in range(3)], axis=-1)
                for ti in range(n_frames):
                    if not bool(pose_finite[ti]):
                        T_base_seq[ti] = np.eye(4, dtype=np.float64)
                        T_base_seq[ti, :3, :3] = R_interp[ti]
                        T_base_seq[ti, :3, 3] = t_interp[ti]
        base_track_mode = "rigid_carrier_track"

    # Helper to compute core subsets (top/bottom 35% of vertex vacate score) and seam vertices
    core_b = (~child_lbl) & (d_vert <= float(np.percentile(d_vert[~child_lbl], 65)))
    core_c = child_lbl & (d_vert >= float(np.percentile(d_vert[child_lbl], 35)))
    if int(np.sum(core_b)) < 12:
        core_b = ~child_lbl
    if int(np.sum(core_c)) < 12:
        core_c = child_lbl
    seam_idx = _extract_seam_vertices(F_local, child_lbl)
    seam_pts_l = V_local[seam_idx] if len(seam_idx) >= 3 else V_local[child_lbl]
    seam_center_l = np.mean(seam_pts_l, axis=0)
    base_center_l = np.mean(V_local[core_b], axis=0)
    child_center_l = np.mean(V_local[core_c], axis=0)

    candidates: dict[str, dict[str, Any]] = {}

    # 5. Candidate 1: 1-DoF Revolute Hinge (Exact Plane Intersection -> fallback Seam PCA)
    nb, db, res_b, ext_b = _fit_plane_svd(V_local[core_b])
    nc, dc, res_c, ext_c = _fit_plane_svd(V_local[core_c])
    cross_bn = np.cross(nb, nc)
    sin_ang = float(np.linalg.norm(cross_bn))
    plane_ok = (
        res_b <= float(policy.artic_plane_fit_residual_ratio) * ext_b
        and res_c <= float(policy.artic_plane_fit_residual_ratio) * ext_c
        and sin_ang >= float(policy.artic_plane_min_sin_angle)
    )

    hinge_axis_l: np.ndarray | None = None
    hinge_pivot_l: np.ndarray | None = None
    hinge_cut_n: np.ndarray | None = None
    hinge_mode = "seam_pca_fallback"

    if plane_ok:
        ax_cand = cross_bn / sin_ang
        A_sys = np.vstack([nb, nc, ax_cand])
        b_sys = np.array([db, dc, float(np.dot(ax_cand, seam_center_l))], dtype=np.float64)
        try:
            piv_cand = np.linalg.solve(A_sys, b_sys)
            dist_to_seam = float(np.min(np.linalg.norm(seam_pts_l - piv_cand[None, :], axis=1)))
            if np.all(np.isfinite(piv_cand)) and dist_to_seam <= 0.35 * mesh_diag:
                hinge_axis_l = ax_cand
                hinge_pivot_l = piv_cand
                # Cut plane normal = bisector between base-plane and child-plane oriented into child_center
                nb_c = nb if float(np.dot(nb, child_center_l - piv_cand)) >= 0.0 else -nb
                nc_b = nc if float(np.dot(nc, base_center_l - piv_cand)) <= 0.0 else -nc
                bis = nb_c + nc_b
                if float(np.linalg.norm(bis)) < 1e-6:
                    bis = child_center_l - base_center_l
                bis = bis - float(np.dot(bis, hinge_axis_l)) * hinge_axis_l
                bn_norm = float(np.linalg.norm(bis))
                if bn_norm > 1e-6:
                    hinge_cut_n = bis / bn_norm
                    if float(np.dot(hinge_cut_n, child_center_l - hinge_pivot_l)) < 0.0:
                        hinge_cut_n = -hinge_cut_n
                    hinge_mode = "exact_plane_intersection"
        except np.linalg.LinAlgError:
            pass

    if hinge_axis_l is None or hinge_pivot_l is None or hinge_cut_n is None:
        hinge_pivot_l = seam_center_l.copy()
        if len(seam_pts_l) >= 3:
            sc = seam_pts_l - seam_center_l[None, :]
            _, _, vt_s = np.linalg.svd(sc, full_matrices=False)
            hinge_axis_l = vt_s[0] / max(float(np.linalg.norm(vt_s[0])), 1e-15)
        else:
            hinge_axis_l = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        sep_dir = child_center_l - base_center_l
        sep_perp = sep_dir - float(np.dot(sep_dir, hinge_axis_l)) * hinge_axis_l
        if float(np.linalg.norm(sep_perp)) < 1e-6:
            sep_perp = np.cross(hinge_axis_l, np.array([0.0, 0.0, 1.0]))
            if float(np.linalg.norm(sep_perp)) < 1e-6:
                sep_perp = np.cross(hinge_axis_l, np.array([1.0, 0.0, 0.0]))
        hinge_cut_n = sep_perp / max(float(np.linalg.norm(sep_perp)), 1e-15)
        if float(np.dot(hinge_cut_n, child_center_l - hinge_pivot_l)) < 0.0:
            hinge_cut_n = -hinge_cut_n

    # Deterministic axis sign convention
    dom_h = int(np.argmax(np.abs(hinge_axis_l)))
    if hinge_axis_l[dom_h] < 0.0:
        hinge_axis_l = -hinge_axis_l

    min_vol_frac = float(policy.artic_min_slice_volume_fraction)
    h_child_mesh, h_child_rep = slice_mesh_watertight(whole_mesh, hinge_cut_n, hinge_pivot_l)
    h_base_mesh, h_base_rep = slice_mesh_watertight(whole_mesh, -hinge_cut_n, hinge_pivot_l)
    if h_child_mesh is not None and h_base_mesh is not None:
        v_tot = max(
            float(h_base_rep["manifold"]["signed_volume_m3"]) + float(h_child_rep["manifold"]["signed_volume_m3"]),
            1e-12,
        )
        vf_c = float(h_child_rep["manifold"]["signed_volume_m3"]) / v_tot
        if min_vol_frac <= vf_c <= (1.0 - min_vol_frac):
            hb_pts, hb_nrms = _sample_mesh_pts_and_normals(h_base_mesh, 500)
            hc_pts, hc_nrms = _sample_mesh_pts_and_normals(h_child_mesh, 500)
            q_grid_h = np.linspace(-2.6, 2.6, 53)
            q_h, ch_h, iou_h, loss_h = _solve_1dof_trajectory_dp_and_refine(
                hb_pts, hb_nrms, hc_pts, hc_nrms,
                T_base_seq, hinge_axis_l, hinge_pivot_l, "hinge", q_grid_h,
                obs_clouds_w, obs_trees, cam_pos_w, T_cw, K, masks_ds, ds_factor, valid_frames,
                r_obj=r_obj,
            )
            travel_h = float(np.max(q_h) - np.min(q_h))
            if travel_h >= float(policy.artic_min_hinge_travel_rad):
                candidates["hinge"] = {
                    "joint_type": "hinge",
                    "axis_local": hinge_axis_l,
                    "pivot_local": hinge_pivot_l,
                    "cut_normal": hinge_cut_n,
                    "base_mesh": h_base_mesh,
                    "child_mesh": h_child_mesh,
                    "q_from_tref": q_h,
                    "travel": travel_h,
                    "chamfer_m": ch_h,
                    "mask_iou": iou_h,
                    "loss": loss_h,
                    "mode": hinge_mode,
                    "slice_audit": {"base": h_base_rep, "child": h_child_rep},
                }

    max_iou_reg = (
        float(policy.artic_max_iou_regression)
        if str(kinematic_hint) == "articulated_1dof"
        else 0.0
    )

    def _passes_iou_gate(cand_iou: float) -> bool:
        return (float(cand_iou) - float(rigid_iou)) >= -max_iou_reg

    # 6. Candidate 2: 1-DoF Prismatic Slide (test both cloud-displacement axis and base->child separation axis)
    ext_t_best = valid_frames[int(ext_k_idx[0])]
    ext_cloud = obs_clouds_w[ext_t_best]
    base_tree_w = cKDTree(base_v_ref_w)
    d_ext_to_base, _ = base_tree_w.query(ext_cloud, k=1)
    moved_obs = ext_cloud[d_ext_to_base > max(0.02, 0.5 * vac_floor)]
    sep_l = child_center_l - base_center_l
    slide_axes_cands: list[tuple[str, np.ndarray]] = []
    if float(np.linalg.norm(sep_l)) > 1e-4:
        slide_axes_cands.append(("part_separation_axis", sep_l / float(np.linalg.norm(sep_l))))
    if len(moved_obs) >= 15:
        disp_w = np.mean(moved_obs, axis=0) - np.mean(V_ref_w[core_c], axis=0)
        disp_l = T_ref[:3, :3].T @ disp_w
        if float(np.linalg.norm(disp_l)) > 1e-4:
            disp_u = disp_l / float(np.linalg.norm(disp_l))
            if not slide_axes_cands or abs(float(np.dot(disp_u, slide_axes_cands[0][1]))) < 0.90:
                slide_axes_cands.append(("cloud_displacement_axis", disp_u))

    if slide_axes_cands:
        s_cut_n = sep_l / float(np.linalg.norm(sep_l)) if float(np.linalg.norm(sep_l)) > 1e-6 else slide_axes_cands[0][1].copy()
        s_origin_l = seam_center_l.copy()
        s_child_mesh, s_child_rep = slice_mesh_watertight(whole_mesh, s_cut_n, s_origin_l)
        s_base_mesh, s_base_rep = slice_mesh_watertight(whole_mesh, -s_cut_n, s_origin_l)
        if s_child_mesh is not None and s_base_mesh is not None:
            v_tot_s = max(
                float(s_base_rep["manifold"]["signed_volume_m3"]) + float(s_child_rep["manifold"]["signed_volume_m3"]),
                1e-12,
            )
            vf_s = float(s_child_rep["manifold"]["signed_volume_m3"]) / v_tot_s
            if min_vol_frac <= vf_s <= (1.0 - min_vol_frac):
                sb_pts, sb_nrms = _sample_mesh_pts_and_normals(s_base_mesh, 500)
                sc_pts, sc_nrms = _sample_mesh_pts_and_normals(s_child_mesh, 500)
                best_slide_cand: dict[str, Any] | None = None
                sb_v_all = np.asarray(s_base_mesh.vertices, dtype=np.float64)
                sc_v_all = np.asarray(s_child_mesh.vertices, dtype=np.float64)
                for smode, s_ax in slide_axes_cands:
                    # First-principles physical derailment bound:
                    # 1) Search strictly WIDER than whole_axis_span so free rigid translation cannot hide by
                    #    saturating against a truncated grid boundary.
                    # 2) Reject any candidate that saturates at the search boundary, exceeds whole_axis_span,
                    #    or creates an axial air gap larger than the base part's own axial span.
                    whole_axis_span = float(np.ptp(V_local @ s_ax))
                    if whole_axis_span < float(policy.artic_min_slide_travel_m):
                        continue
                    base_proj = sb_v_all @ s_ax
                    child_proj = sc_v_all @ s_ax
                    base_lo, base_hi = float(np.min(base_proj)), float(np.max(base_proj))
                    child_lo, child_hi = float(np.min(child_proj)), float(np.max(child_proj))
                    base_span = max(0.0, base_hi - base_lo)

                    search_span = max(0.25, 1.5 * whole_axis_span)
                    q_grid_s = np.linspace(-search_span, search_span, 65)
                    q_s, ch_s, iou_s, loss_s = _solve_1dof_trajectory_dp_and_refine(
                        sb_pts, sb_nrms, sc_pts, sc_nrms,
                        T_base_seq, s_ax, np.zeros(3, dtype=np.float64), "slide", q_grid_s,
                        obs_clouds_w, obs_trees, cam_pos_w, T_cw, K, masks_ds, ds_factor, valid_frames,
                        r_obj=r_obj,
                    )
                    q_min_s = float(np.min(q_s))
                    q_max_s = float(np.max(q_s))
                    travel_s = q_max_s - q_min_s
                    max_abs_q = float(max(abs(q_min_s), abs(q_max_s)))
                    max_axial_gap = max(
                        max(0.0, (child_lo + qv) - base_hi, base_lo - (child_hi + qv))
                        for qv in (q_min_s, q_max_s)
                    )
                    if (
                        travel_s >= float(policy.artic_min_slide_travel_m)
                        and travel_s <= whole_axis_span + 1e-6
                        and max_abs_q <= whole_axis_span + 1e-6
                        and max_abs_q < search_span - 1e-3
                        and max_axial_gap <= base_span + 1e-6
                    ):
                        cand_s = {
                            "joint_type": "slide",
                            "axis_local": s_ax,
                            "pivot_local": np.zeros(3, dtype=np.float64),
                            "cut_normal": s_cut_n,
                            "base_mesh": s_base_mesh,
                            "child_mesh": s_child_mesh,
                            "q_from_tref": q_s,
                            "travel": travel_s,
                            "chamfer_m": ch_s,
                            "mask_iou": iou_s,
                            "loss": loss_s,
                            "mode": smode,
                            "slice_audit": {"base": s_base_rep, "child": s_child_rep},
                        }
                        if best_slide_cand is None or (
                            (not _passes_iou_gate(iou_s), loss_s)
                            < (not _passes_iou_gate(best_slide_cand["mask_iou"]), best_slide_cand["loss"])
                        ):
                            best_slide_cand = cand_s
                if best_slide_cand is not None:
                    candidates["slide"] = best_slide_cand

    # 7. 3-Way Strict Tournament (6-DoF rigid vs 1-DoF hinge vs 1-DoF slide)
    tournament_summary = {
        "t_ref": t_ref,
        "base_track_mode": base_track_mode,
        "rigid": {"chamfer_m": round(rigid_chamfer, 5), "mask_iou": round(rigid_iou, 4), "loss": round(rigid_loss, 5)},
        "candidates": {
            k: {
                "chamfer_m": round(v["chamfer_m"], 5),
                "mask_iou": round(v["mask_iou"], 4),
                "loss": round(v["loss"], 5),
                "travel": round(v["travel"], 5),
                "mode": v["mode"],
            }
            for k, v in candidates.items()
        },
    }
    if not candidates:
        return {"status": "rejected_no_valid_articulated_candidate", **tournament_summary}

    iou_ok_kinds = [k for k, v in candidates.items() if _passes_iou_gate(v["mask_iou"])]
    if not iou_ok_kinds:
        best_any = min(candidates.keys(), key=lambda k: candidates[k]["loss"])
        win_any = candidates[best_any]
        return {
            "status": "rejected_rigid_wins_tournament_iou",
            "selected_candidate": best_any,
            "chamfer_ratio": round(win_any["chamfer_m"] / max(rigid_chamfer, 1e-6), 4),
            "loss_ratio": round(win_any["loss"] / max(rigid_loss, 1e-6), 4),
            "iou_delta": round(float(win_any["mask_iou"]) - float(rigid_iou), 4),
            "max_iou_regression": round(max_iou_reg, 4),
            **tournament_summary,
        }

    best_kind = min(iou_ok_kinds, key=lambda k: candidates[k]["loss"])
    win = candidates[best_kind]
    req_ratio = (
        float(policy.artic_prompted_chamfer_improve_ratio)
        if str(kinematic_hint) == "articulated_1dof"
        else float(policy.artic_rigid_chamfer_improve_ratio)
    )
    chamfer_ratio = win["chamfer_m"] / max(rigid_chamfer, 1e-6)
    loss_ratio = win["loss"] / max(rigid_loss, 1e-6)
    if chamfer_ratio > req_ratio or loss_ratio > req_ratio:
        return {
            "status": "rejected_rigid_wins_tournament",
            "selected_candidate": best_kind,
            "chamfer_ratio": round(chamfer_ratio, 4),
            "loss_ratio": round(loss_ratio, 4),
            "required_ratio": req_ratio,
            **tournament_summary,
        }

    # 8. Re-anchor q_ref so q_ref[0] == 0.0 (SSOT convention matching mechanism_fit.py & model.qpos0 == q_ref[0])!
    #    Because T_joint(q0) fixes both hinge (pivot_local, axis_local) and slide axis_local,
    #    T_object_part = T_joint(q0) with q_ref = q_from_tref - q0 reproduces every frame's world pose identically!
    q_from_tref = np.asarray(win["q_from_tref"], dtype=np.float64)
    q0 = float(q_from_tref[0])
    q_ref = q_from_tref - q0
    axis_local = np.asarray(win["axis_local"], dtype=np.float64)
    pivot_local = np.asarray(win["pivot_local"], dtype=np.float64)
    jtype = str(win["joint_type"])
    T_object_part = _joint_local_transform(axis_local, pivot_local, jtype, q0)

    # Export watertight base & child meshes and compute child mass from CoACD hulls (SSOT!)
    part_dir = Path(out_dir).resolve() / f"artic_rgb_{oid}"
    part_dir.mkdir(parents=True, exist_ok=True)
    part_id = "moving_part"
    base_mesh_p = part_dir / f"{oid}_base.obj"
    child_mesh_p = part_dir / f"{oid}_{part_id}.obj"
    win["base_mesh"].export(str(base_mesh_p))
    win["child_mesh"].export(str(child_mesh_p))

    # R8: defer CoACD until post-Stage-E ensure_final_coacd_hulls; use zero-CoACD visual mass provisionally.
    child_hulls: list[str] = []
    child_mass_kg = estimate_mass_from_visual_mesh(child_mesh_p, deployment)

    obs_lo, obs_hi = float(np.min(q_ref)), float(np.max(q_ref))
    fit_dict: dict[str, Any] = {
        "joint_type": jtype,
        "reference_index": 0,
        "T_parent_child_zero": T_object_part,
        "axis_child": axis_local,
        "pivot_child_m": pivot_local,
        "observed_range": [obs_lo, obs_hi],
        "q_ref": q_ref,
        "fit_report": {
            "source": "pure_rgb_1dof_tournament",
            "t_ref": t_ref,
            "q_at_frame0_from_tref": round(q0, 6),
            "chamfer_m": round(win["chamfer_m"], 5),
            "rigid_chamfer_m": round(rigid_chamfer, 5),
            "chamfer_ratio": round(chamfer_ratio, 4),
            "mask_iou": round(win["mask_iou"], 4),
            "rigid_mask_iou": round(rigid_iou, 4),
            "travel_span": round(float(obs_hi - obs_lo), 5),
            "unit": "rad" if jtype == "hinge" else "m",
            "mode": win["mode"],
            "range_basis": "observed_source_travel_only_unobserved_stops_unknown",
        },
    }
    part_spec = build_part_spec_from_fit(
        part_id=part_id,
        fit=fit_dict,
        mesh_path=str(child_mesh_p),
        mesh_sha256=sha(child_mesh_p),
        mass_kg=child_mass_kg,
        source_basis=f"recon_pure_rgb_1dof_{jtype}_{win['mode']}",
        stiffness=0.0,
        damping=0.0,
        exclude_parent_collision=True,
    )
    jname = f"rgb_part_joint_{oid}_{part_id}"
    return {
        "status": "articulated",
        "selected": jtype,
        "base_part": "base",
        "child_part": part_id,
        "base_mesh_path": str(base_mesh_p),
        "child_mesh_path": str(child_mesh_p),
        "child_coacd_hulls": child_hulls,
        "child_mass_kg": round(child_mass_kg, 5),
        "joint_name": jname,
        "q_ref": q_ref,
        "T_base": T_base_seq,
        "part_spec": part_spec,
        "chamfer_ratio": round(chamfer_ratio, 4),
        "loss_ratio": round(loss_ratio, 4),
        "slice_audit": win["slice_audit"],
        **tournament_summary,
    }


def fit_1dof_articulation_for_split_meshes(
    *,
    oid: str,
    base_mesh_path: str | Path,
    child_mesh_path: str | Path,
    T_base: np.ndarray,
    obs_mask: np.ndarray,
    masks: np.ndarray,
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    joint_spec: Mapping[str, Any],
    out_dir: str | Path,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    base_coacd_hulls: Sequence[str | Path] | None = None,
    child_coacd_hulls: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Fit a full-timeline 1-DoF ``q_ref(t)`` & ``parts.py``-validated ``part_spec`` for externally split meshes.

    Reuses ``_solve_1dof_trajectory_dp_and_refine``, ``_joint_local_transform``, ``build_part_spec_from_fit``,
    ``coacd_cache.decompose_mesh_with_ssot_cache``, ``compute_mass_from_coacd_hulls``, and ``parts.validate_parts``
    so Blender-split articulated objects satisfy the exact same mathematical & physical contracts as Stage D.
    """
    from pass1.scene_adapter.coacd_cache import decompose_mesh_with_ssot_cache
    from pass1.scene_adapter.parts import validate_parts

    jtype = str(joint_spec.get("joint_type") or "").strip().lower()
    if jtype not in ("hinge", "slide"):
        raise ValueError(f"joint_spec.joint_type must be 'hinge' or 'slide', got {jtype!r}")
    axis_raw = np.asarray(joint_spec.get("axis"), dtype=np.float64).reshape(3)
    axis_norm = float(np.linalg.norm(axis_raw))
    if not np.all(np.isfinite(axis_raw)) or axis_norm <= 1e-8:
        raise ValueError("joint_spec.axis must be a finite non-zero 3-vector")
    axis_l = axis_raw / axis_norm

    pos_raw = joint_spec.get("pos")
    pivot_l = (
        np.zeros(3, dtype=np.float64)
        if pos_raw is None
        else np.asarray(pos_raw, dtype=np.float64).reshape(3)
    )
    if not np.all(np.isfinite(pivot_l)):
        raise ValueError("joint_spec.pos must be a finite 3-vector")

    part_id = str(joint_spec.get("part_id") or "moving_part").strip() or "moving_part"

    base_p = Path(base_mesh_path).resolve()
    child_p = Path(child_mesh_path).resolve()
    base_mesh = trimesh.load(str(base_p), force="mesh", process=False)
    child_mesh = trimesh.load(str(child_p), force="mesh", process=False)
    if isinstance(base_mesh, trimesh.Scene):
        base_mesh = trimesh.util.concatenate(list(base_mesh.geometry.values()))
    if isinstance(child_mesh, trimesh.Scene):
        child_mesh = trimesh.util.concatenate(list(child_mesh.geometry.values()))

    vb = np.asarray(base_mesh.vertices, dtype=np.float64)
    vc = np.asarray(child_mesh.vertices, dtype=np.float64)
    comb_ext = np.ptp(np.concatenate([vb, vc], axis=0), axis=0)
    r_obj = max(float(np.linalg.norm(comb_ext)), 0.02)

    T_base_arr = np.asarray(T_base, dtype=np.float64)
    obs_arr = np.asarray(obs_mask, dtype=bool).reshape(-1)
    n_frames = int(T_base_arr.shape[0])
    h, w = int(depth_maps.shape[1]), int(depth_maps.shape[2])
    ds_factor = 2 if max(h, w) >= 480 else 1
    masks_b = np.asarray(masks, dtype=bool)
    masks_ds = masks_b[:, ::ds_factor, ::ds_factor]

    T_cw = np.linalg.inv(np.asarray(T_wc, dtype=np.float64))
    cam_pos_w = np.asarray(T_wc[:, :3, 3], dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)

    min_d = float(policy.min_valid_depth_m)
    max_d = min(3.5, float(policy.max_valid_depth_m))
    obs_clouds_w: list[np.ndarray] = []
    obs_trees: list[cKDTree | None] = []
    valid_frames: list[int] = []
    for t in range(n_frames):
        if obs_arr[t] and int(np.sum(masks_b[t])) >= 30:
            cld = _unproject_obs_cloud_world(
                depth_maps[t],
                K_arr,
                T_wc[t],
                masks_b[t],
                max_points=1000,
                min_depth_m=min_d,
                max_depth_m=max_d,
            )
            obs_clouds_w.append(cld)
            if len(cld) >= 15:
                obs_trees.append(cKDTree(cld))
                valid_frames.append(t)
            else:
                obs_trees.append(None)
        else:
            obs_clouds_w.append(np.zeros((0, 3), dtype=np.float64))
            obs_trees.append(None)

    base_pts_l, base_nrms_l = _sample_mesh_pts_and_normals(base_mesh, 400)
    child_pts_l, child_nrms_l = _sample_mesh_pts_and_normals(child_mesh, 400)

    user_range = joint_spec.get("range")
    if user_range is not None:
        ur = np.asarray(user_range, dtype=np.float64).reshape(2)
        if not np.all(np.isfinite(ur)) or ur[1] <= ur[0] + 1e-4:
            raise ValueError(f"joint_spec.range must have strictly increasing finite bounds, got {user_range!r}")
        q_lo, q_hi = float(ur[0]), float(ur[1])
    elif jtype == "hinge":
        q_lo, q_hi = -2.2, 2.2
    else:
        max_slide = max(0.05, min(0.60, float(np.max(comb_ext)) * 1.25))
        q_lo, q_hi = -max_slide, max_slide

    q_grid = np.linspace(q_lo, q_hi, 33, dtype=np.float64)
    if len(valid_frames) >= 2 and len(base_pts_l) > 0 and len(child_pts_l) > 0:
        q_from_tref, mean_chamfer, mean_iou, mean_loss = _solve_1dof_trajectory_dp_and_refine(
            base_pts_l,
            base_nrms_l,
            child_pts_l,
            child_nrms_l,
            T_base_arr,
            axis_l,
            pivot_l,
            jtype,
            q_grid,
            obs_clouds_w,
            obs_trees,
            cam_pos_w,
            T_cw,
            K_arr,
            masks_ds,
            ds_factor,
            valid_frames,
            r_obj=r_obj,
        )
    else:
        q_from_tref = np.zeros(n_frames, dtype=np.float64)
        mean_chamfer, mean_iou, mean_loss = 0.0, 0.0, 0.0

    # Re-anchor q_ref[0] == 0.0 & T_object_part = T_joint(q0) (exact Stage-D SSOT convention)
    q0 = float(q_from_tref[0])
    q_ref = np.asarray(q_from_tref - q0, dtype=np.float64)
    T_object_part = _joint_local_transform(axis_l, pivot_l, jtype, q0)

    obs_lo, obs_hi = float(np.min(q_ref)), float(np.max(q_ref))
    if user_range is not None:
        ur = np.asarray(user_range, dtype=np.float64).reshape(2) - q0
        lim_lo = min(obs_lo, float(ur[0]))
        lim_hi = max(obs_hi, float(ur[1]))
    else:
        lim_lo, lim_hi = obs_lo, obs_hi

    if not (math.isfinite(lim_lo) and math.isfinite(lim_hi) and lim_hi > lim_lo + 1e-4):
        raise ValueError(
            f"Fitted 1-DoF split for {oid!r} has zero travel span [{lim_lo:.6f}, {lim_hi:.6f}]; "
            "provide valid non-degenerate joint_spec or keep object rigid."
        )

    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    if base_coacd_hulls and all(Path(h).is_file() for h in base_coacd_hulls):
        b_hulls = [str(Path(h).resolve()) for h in base_coacd_hulls]
    else:
        bp_paths, _ = decompose_mesh_with_ssot_cache(
            base_p,
            out_p / f"{oid}_base_coacd",
            deployment,
            entity_id=f"{oid}_base",
            enable_fidelity_escalation=bool(policy.stage_f_coacd_escalation_enabled),
        )
        b_hulls = [str(p.resolve()) for p in bp_paths]

    if child_coacd_hulls and all(Path(h).is_file() for h in child_coacd_hulls):
        c_hulls = [str(Path(h).resolve()) for h in child_coacd_hulls]
    else:
        cp_paths, _ = decompose_mesh_with_ssot_cache(
            child_p,
            out_p / f"{oid}_{part_id}_coacd",
            deployment,
            entity_id=f"{oid}_{part_id}",
            enable_fidelity_escalation=bool(policy.stage_f_coacd_escalation_enabled),
        )
        c_hulls = [str(p.resolve()) for p in cp_paths]

    base_mass_kg = compute_mass_from_coacd_hulls(b_hulls, deployment)
    child_mass_kg = compute_mass_from_coacd_hulls(c_hulls, deployment)

    fit_dict: dict[str, Any] = {
        "joint_type": jtype,
        "reference_index": 0,
        "T_parent_child_zero": T_object_part,
        "axis_child": axis_l,
        "pivot_child_m": pivot_l,
        "observed_range": [lim_lo, lim_hi],
        "q_ref": q_ref,
        "fit_report": {
            "source": "blender_split_1dof_dp_fit",
            "q_at_frame0_before_reanchor": round(q0, 6),
            "chamfer_m": round(float(mean_chamfer), 5),
            "mask_iou": round(float(mean_iou), 4),
            "loss": round(float(mean_loss), 5),
            "travel_span": round(float(lim_hi - lim_lo), 5),
            "unit": "rad" if jtype == "hinge" else "m",
            "valid_frames": len(valid_frames),
        },
    }
    part_spec = build_part_spec_from_fit(
        part_id=part_id,
        fit=fit_dict,
        mesh_path=str(child_p),
        mesh_sha256=sha(child_p),
        mass_kg=child_mass_kg,
        source_basis=f"scene_ops_blender_split_1dof_{jtype}",
        stiffness=0.0,
        damping=0.0,
        exclude_parent_collision=True,
    )
    validate_parts([part_spec])

    jname = f"rgb_part_joint_{oid}_{part_id}"
    return {
        "status": "articulated",
        "selected": jtype,
        "base_part": "base",
        "child_part": part_id,
        "base_mesh_path": str(base_p),
        "child_mesh_path": str(child_p),
        "base_coacd_hulls": b_hulls,
        "child_coacd_hulls": c_hulls,
        "base_mass_kg": round(float(base_mass_kg), 5),
        "child_mass_kg": round(float(child_mass_kg), 5),
        "joint_name": jname,
        "q_ref": q_ref,
        "part_spec": part_spec,
        "fit_metrics": fit_dict["fit_report"],
    }


__all__ = [
    "compute_part_world_poses",
    "compute_part_world_poses_from_spec",
    "discover_and_fit_articulated_rgb",
    "fit_1dof_articulation_for_split_meshes",
    "slice_mesh_watertight",
]
