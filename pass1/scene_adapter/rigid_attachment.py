"""Layer-A purely geometric discovery of rigidly attached static sub-parts.

Solves real multi-part CAD assemblies (e.g. a recessed unpressed button on a microwave face,
or an unactuated side-mounted crank carried rigidly with a sharpener body) WITHOUT EVER
falsely welding free stacked/carried objects (such as a donut carried on a plate or block B
resting atop block A).

First-principles physical proof required (red-team audited):
After passing Gate 1 (full-timeline tight surface contact) and Gate 2 (full-timeline near-zero
relative SE(3) drift and NOT already claimed by a 1-DoF articulated joint), a candidate
parent -> child pair is accepted as ``rigid_attached`` ONLY IF on frames where the child has
NO hand contact it satisfies at least one **physical impossibility proof** for an independent
free rigid body:

- **Proof P1 (Static gravity unsupportability)**:
  Child is elevated above the worktop (``min_z > z_table + support_clearance_m``) with parent
  as its sole close neighbor, AND the parent mesh has NO upward-facing support patches
  (``n_z >= 0.25``) within the frozen support-gap tolerance (``3.0 mm``) beneath the child, OR
  the child CoM XY projection lies strictly outside the 2D convex hull of those upward support
  patches (cantilevered side attachment).
  *Counterexamples safely rejected*: block B on block A, donut on plate, lid on pot — all have
  dense upward parent support patches within 3 mm enclosing the child CoM in XY!

- **Proof P2 (Friction-cone / inversion impossibility during co-motion)**:
  On unhanded co-motion frames, the parent tilts past the deployed Coulomb friction cone
  ``atan(mu_rigid)`` (e.g. ``atan(0.45) = 24.2 deg``) without direct friction-cone support
  or an enclosing concave container rim cradling the child against downslope slip, while the
  child exhibits zero relative slip or separation.
  *Counterexamples safely rejected*: carrying a donut level on a plate (tilt < 10 deg) or
  tilting an apple/block 30-40 deg inside a deep bowl or shallow 10 mm rimmed tray — fails
  both P1 and P2, stays free!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .auto_mechanism_discovery import (
    _normalize_mesh_entry,
    _sample_surface_points,
    compute_pair_surface_proximity,
    estimate_part_mass_kg,
    resolve_deployment_mass_priors,
)
from .mechanism_fit import compute_relative_trajectory
from .track_observability import (
    TrackObservabilityConfig,
    audit_pair_causal_observability,
    audit_track_observability,
    compute_stationary_body_mask,
    compute_unhanded_mask,
    has_effective_forcing_channels,
    _contiguous_true_runs,
)


RIGID_ATTACHMENT_REPORT_SCHEMA = "pass1.rigid_attachment_report.v1"
# Reused from frozen phase_interactions.py:25 (REHEARSAL_SUPPORT_UPWARD_Z_MIN = 0.25).
UPWARD_SUPPORT_NORMAL_Z_MIN: float = 0.25


@dataclass(frozen=True)
class RigidAttachmentConfig:
    """Publicly auditable first-principles bounds for static rigid sub-part discovery."""

    # Gate 1: Full-timeline surface proximity (rejects floating/missing-stem parts like 171 mm lamp shade).
    max_surface_gap_p99_m: float = 0.015
    max_surface_gap_hard_m: float = 0.025
    # Gate 2: Full-timeline near-zero relative rigid drift.
    max_rel_pos_p99_m: float = 0.006
    max_rel_pos_max_m: float = 0.010
    max_rel_rot_p99_rad: float = math.radians(3.0)
    max_rel_rot_max_rad: float = math.radians(5.0)
    # Small-part measurement-noise-bounded surface-vertex Gate 2 parameters (derived directly from
    # max_rel_pos_p99_m / max_rel_rot_p99_rad and AutoMechanismDiscoveryConfig.min_hinge_rad;
    # active ONLY when unhanded-static optical jitter proves zero excess actuated motion and zero
    # persistent or single-sided handed state shift):
    min_unhanded_static_noise_frames: int = 10
    min_shift_window_frames: int = 3
    small_part_vert_med_ratio: float = 0.25
    min_unhanded_noise_ratio: float = 0.10
    max_small_part_rot_bound_rad: float = 0.15
    static_parent_step_pos_m: float = 0.003
    static_parent_step_rot_rad: float = math.radians(1.0)
    # Proof P1: Support clearance & upward parent patch contact band.
    worktop_clearance_m: float = 0.015
    # Child bottom must sit strictly above parent's bottom plane so co-elevated independent objects
    # resting side-by-side on an unmodeled shelf are never misclassified as cantilevered sub-parts.
    parent_bottom_clearance_m: float = 0.010
    upward_support_band_m: float = 0.003
    # Safety buffer added to the pair's measured Gate-1 surface gap (d_surf_p99_m) so pose noise up to
    # max_surface_gap_p99_m never defeats upward-support detection on stacked free objects.
    upward_support_noise_margin_m: float = 0.005
    upward_normal_z_min: float = UPWARD_SUPPORT_NORMAL_Z_MIN
    # Minimum XY margin outside 2D support convex hull to prove cantilever tipping (m).
    cantilever_hull_margin_m: float = 0.003
    # Proof P2: Coulomb friction coefficient (from physics.friction[0]) and tilt safety margin.
    rigid_friction_mu: float = 0.45
    tilt_margin_rad: float = math.radians(5.0)
    min_comotion_displacement_m: float = 0.020
    # Unhanded frame proximity exclusion when explicit contact labels are unavailable (m).
    hand_clear_distance_m: float = 0.040
    # Evaluation subsampling.
    target_eval_frames: int = 240
    surface_sample_points: int = 512
    surface_sample_seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mesh_com_local(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Volume-weighted centroid if closed signed volume is non-trivial, else area/vertex centroid."""
    if len(faces) >= 4:
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        o_ref = v0[0]
        p0, p1, p2 = v0 - o_ref, v1 - o_ref, v2 - o_ref
        vol6 = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
        tot = float(np.sum(vol6))
        if abs(tot) > 1e-12:
            return o_ref + (vol6 @ (0.25 * (p0 + p1 + p2))) / tot
    return np.mean(verts, axis=0)


def compute_canonical_rigid_relative_pose(
    rel: np.ndarray,
    child_com_local: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single source of truth for canonical rigid relative SE(3) pose ``T_parent_child``.

    Computes the intrinsic SO(3) Fréchet mean rotation ``R_mean`` and median child-CoM position
    ``c_com_med`` in the parent frame, returning ``(T_canonical, R_mean, c_com_med)``. Using this
    SSOT in both Gate 2 discovery and downstream ``rigid_attached`` folding eliminates Frame-0
    mocap jitter bias and mesh-origin lever-arm coupling.
    """
    rel_arr = np.asarray(rel, dtype=np.float64)
    if rel_arr.ndim != 3 or rel_arr.shape[1:] != (4, 4) or len(rel_arr) == 0:
        raise ValueError(f"rel must have shape [T, 4, 4] with T >= 1, got {rel_arr.shape}")
    com = np.zeros(3, dtype=np.float64) if child_com_local is None else np.asarray(child_com_local, dtype=np.float64).reshape(3)
    R_rel = rel_arr[:, :3, :3]
    R_mean = Rotation.from_matrix(R_rel).mean().as_matrix()
    c_com_in_p = np.einsum("tij,j->ti", R_rel, com) + rel_arr[:, :3, 3]
    c_com_med = np.median(c_com_in_p, axis=0)
    T_canon = np.eye(4, dtype=np.float64)
    T_canon[:3, :3] = R_mean
    T_canon[:3, 3] = c_com_med - R_mean @ com
    return T_canon, R_mean, c_com_med


def _pairwise_geodesic_span_rad(R_subset: np.ndarray) -> float:
    """Exact maximum pairwise SO(3) geodesic angle (rad) across a subset of rotation matrices."""
    if len(R_subset) < 2:
        return 0.0
    qs = Rotation.from_matrix(R_subset).as_quat()
    dots = np.clip(np.abs(qs @ qs.T), 0.0, 1.0)
    return float(2.0 * np.arccos(float(np.min(dots))))


def _pairwise_euclidean_span_m(pts_subset: np.ndarray) -> float:
    """Exact maximum pairwise Euclidean distance (m) across a subset of 3D points."""
    if len(pts_subset) < 2:
        return 0.0
    diff = pts_subset[:, None, :] - pts_subset[None, :, :]
    return float(np.sqrt(float(np.max(np.einsum("ijk,ijk->ij", diff, diff)))))


def _point_outside_2d_hull_margin(pt_xy: np.ndarray, support_xy: np.ndarray) -> tuple[bool, float]:
    """Return ``(strictly_outside, signed_distance_m)`` where positive means outside the 2D convex hull."""
    if len(support_xy) == 0:
        return True, float("inf")
    if len(support_xy) < 3:
        dist = float(np.min(np.linalg.norm(support_xy - pt_xy[None, :], axis=1)))
        return dist > 1e-6, dist
    # Check collinearity before ConvexHull.
    centered = support_xy - support_xy.mean(axis=0)
    if float(np.linalg.svd(centered, compute_uv=False)[-1]) < 1e-6:
        dist = float(np.min(np.linalg.norm(support_xy - pt_xy[None, :], axis=1)))
        return dist > 1e-6, dist
    try:
        hull = ConvexHull(support_xy)
    except QhullError:
        dist = float(np.min(np.linalg.norm(support_xy - pt_xy[None, :], axis=1)))
        return dist > 1e-6, dist
    # In scipy 2D ConvexHull, equations are [nx, ny, offset] with nx*x + ny*y + offset <= 0 inside.
    eq = hull.equations
    signed = float(np.max(eq[:, :2] @ pt_xy + eq[:, 2]))
    return signed > 0.0, signed


def _closest_points_on_triangles_world(
    points: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(min_dists, closest_pts_world)`` from M points to K triangles (chunked exact)."""
    m = len(points)
    min_sq = np.full(m, np.inf, dtype=np.float64)
    best_pt = np.zeros((m, 3), dtype=np.float64)
    if m == 0 or len(v0) == 0:
        return np.sqrt(min_sq), best_pt
    p_chunk = 128
    t_chunk = 512
    for ps in range(0, m, p_chunk):
        pe = min(m, ps + p_chunk)
        p = points[ps:pe, None, :]
        for ts in range(0, len(v0), t_chunk):
            te = min(len(v0), ts + t_chunk)
            a = v0[None, ts:te, :]
            b = v1[None, ts:te, :]
            c = v2[None, ts:te, :]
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
            denom = va + vb + vc
            safe_d = np.where(np.abs(denom) > 1e-24, denom, 1.0)
            closest = a + ab * (vb / safe_d)[:, :, None] + ac * (vc / safe_d)[:, :, None]

            m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
            if np.any(m_bc):
                den = (d4 - d3) + (d5 - d6)
                w = np.where(np.abs(den) > 1e-24, (d4 - d3) / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
                closest = np.where(m_bc[:, :, None], b + (c - b) * w[:, :, None], closest)
            m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
            if np.any(m_ac):
                den = d2 - d6
                w = np.where(np.abs(den) > 1e-24, d2 / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
                closest = np.where(m_ac[:, :, None], a + ac * w[:, :, None], closest)
            m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
            if np.any(m_ab):
                den = d1 - d3
                v = np.where(np.abs(den) > 1e-24, d1 / np.where(np.abs(den) > 1e-24, den, 1.0), 0.0)
                closest = np.where(m_ab[:, :, None], a + ab * v[:, :, None], closest)
            m_c = (d6 >= 0.0) & (d5 <= d6)
            if np.any(m_c):
                closest = np.where(m_c[:, :, None], c, closest)
            m_b = (d3 >= 0.0) & (d4 <= d3)
            if np.any(m_b):
                closest = np.where(m_b[:, :, None], b, closest)
            m_a = (d1 <= 0.0) & (d2 <= 0.0)
            if np.any(m_a):
                closest = np.where(m_a[:, :, None], a, closest)

            diff = p - closest
            dsq = np.einsum("ijk,ijk->ij", diff, diff)
            best_j = np.argmin(dsq, axis=1)
            row_idx = np.arange(pe - ps)
            cand_sq = dsq[row_idx, best_j]
            upd = cand_sq < min_sq[ps:pe]
            if np.any(upd):
                u_idx = np.flatnonzero(upd)
                min_sq[ps + u_idx] = cand_sq[u_idx]
                best_pt[ps + u_idx] = closest[u_idx, best_j[u_idx]]
    return np.sqrt(np.maximum(0.0, min_sq)), best_pt


def _ray_hits_mesh_nearest(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    *,
    max_dist: float,
) -> tuple[bool, float, np.ndarray | None, np.ndarray | None]:
    """Exact Möller–Trumbore nearest ray-triangle hit within ``(1e-6, max_dist]``.

    Returns ``(hit, distance, hit_point_world, hit_unit_normal_world)`` where the returned normal
    is oriented opposing ``direction`` (facing toward the ray origin).
    """
    d = np.asarray(direction, dtype=np.float64)
    dn = float(np.linalg.norm(d))
    if dn <= 1e-12 or len(v0) == 0:
        return False, float("inf"), None, None
    d = d / dn
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    non_par = np.abs(a) > 1e-14
    if not np.any(non_par):
        return False, float("inf"), None, None
    np_idx = np.flatnonzero(non_par)
    inv_a = 1.0 / a[np_idx]
    s = origin[None, :] - v0[np_idx]
    u = np.einsum("ij,ij->i", s, h[np_idx]) * inv_a
    m_u = (u >= -1e-7) & (u <= 1.0 + 1e-7)
    if not np.any(m_u):
        return False, float("inf"), None, None
    idx_u = np_idx[m_u]
    s_u = s[m_u]
    e1_u = e1[idx_u]
    e2_u = e2[idx_u]
    inv_u = inv_a[m_u]
    q = np.cross(s_u, e1_u)
    v = np.einsum("ij,j->i", q, d) * inv_u
    u_u = u[m_u]
    m_uv = (v >= -1e-7) & ((u_u + v) <= 1.0 + 1e-7)
    if not np.any(m_uv):
        return False, float("inf"), None, None
    idx_uv = idx_u[m_uv]
    t = np.einsum("ij,ij->i", e2_u[m_uv], q[m_uv]) * inv_u[m_uv]
    valid = (t > 1e-6) & (t <= float(max_dist))
    if not np.any(valid):
        return False, float("inf"), None, None
    v_idx = np.flatnonzero(valid)
    best_loc = v_idx[int(np.argmin(t[v_idx]))]
    best_t = float(t[best_loc])
    tri_id = int(idx_uv[best_loc])
    hit_pt = origin + best_t * d
    raw_n = np.cross(e1[tri_id], e2[tri_id])
    n_len = float(np.linalg.norm(raw_n))
    if n_len > 1e-14:
        hit_n = raw_n / n_len
        if float(np.dot(hit_n, d)) > 0.0:
            hit_n = -hit_n
    else:
        hit_n = -d
    return True, best_t, hit_pt, hit_n


def _parent_upward_support_points_world(
    parent_verts: np.ndarray,
    parent_faces: np.ndarray,
    T_world_parent: np.ndarray,
    child_pts_world: np.ndarray,
    child_com_world: np.ndarray,
    *,
    band_m: float,
    upward_z_min: float,
) -> np.ndarray:
    """Collect world-space closest points on upward-facing parent triangles supporting the child from below.

    Uses exact point-to-triangle projection so large planar faces are never missed, returns the
    actual parent-surface contact points (never child points outside the parent's footprint), and
    rejects overhanging upward surfaces above the child point.
    """
    if len(parent_faces) == 0 or len(child_pts_world) == 0:
        return np.empty((0, 3), dtype=np.float64)

    R = T_world_parent[:3, :3]
    t = T_world_parent[:3, 3]
    v_w = parent_verts @ R.T + t[None, :]
    v0 = v_w[parent_faces[:, 0]]
    v1 = v_w[parent_faces[:, 1]]
    v2 = v_w[parent_faces[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(raw_n, axis=1)
    valid = n_len > 1e-14
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    n_unit = raw_n[valid] / n_len[valid, None]
    f_valid = parent_faces[valid]
    tri_min_z = np.minimum(np.minimum(v0[valid, 2], v1[valid, 2]), v2[valid, 2])

    # Ensure outward normal orientation for closed meshes with negative signed volume.
    v0_loc = parent_verts[parent_faces[:, 0]]
    v1_loc = parent_verts[parent_faces[:, 1]]
    v2_loc = parent_verts[parent_faces[:, 2]]
    svol = float(np.sum(np.einsum("ij,ij->i", v0_loc, np.cross(v1_loc, v2_loc))) / 6.0)
    if svol < -1e-12:
        n_unit = -n_unit

    upward = (n_unit[:, 2] >= float(upward_z_min)) & (tri_min_z <= float(child_com_world[2]) + 1e-4)
    if not np.any(upward):
        return np.empty((0, 3), dtype=np.float64)
    up_faces = f_valid[upward]

    # Broad-phase filter child points to those at or below child CoM + 5 mm and within parent XY AABB + band_m.
    up_verts = v_w[np.unique(up_faces)]
    lo = up_verts.min(axis=0) - float(band_m) - 1e-4
    hi = up_verts.max(axis=0) + float(band_m) + 1e-4
    cand_mask = (
        (child_pts_world[:, 2] <= float(child_com_world[2]) + 0.005)
        & np.all((child_pts_world >= lo[None, :]) & (child_pts_world <= hi[None, :]), axis=1)
    )
    cand_pts = child_pts_world[cand_mask]
    if len(cand_pts) == 0:
        return np.empty((0, 3), dtype=np.float64)

    uv0 = v_w[up_faces[:, 0]]
    uv1 = v_w[up_faces[:, 1]]
    uv2 = v_w[up_faces[:, 2]]
    # Narrow triangles further to those whose AABB overlaps the candidate point cloud + band_m.
    c_lo = cand_pts.min(axis=0) - float(band_m) - 1e-4
    c_hi = cand_pts.max(axis=0) + float(band_m) + 1e-4
    t_lo = np.minimum(np.minimum(uv0, uv1), uv2)
    t_hi = np.maximum(np.maximum(uv0, uv1), uv2)
    t_ov = np.all((t_lo <= c_hi[None, :]) & (t_hi >= c_lo[None, :]), axis=1)
    if not np.any(t_ov):
        return np.empty((0, 3), dtype=np.float64)
    uv0, uv1, uv2 = uv0[t_ov], uv1[t_ov], uv2[t_ov]

    dists, closest_pts = _closest_points_on_triangles_world(cand_pts, uv0, uv1, uv2)
    # Require the closest parent surface point to be within band_m AND not above the child point (+3 mm tolerance).
    ok = (dists <= float(band_m)) & (closest_pts[:, 2] <= cand_pts[:, 2] + 0.003)
    return closest_pts[ok]


def _child_cradled_in_tilted_parent(
    parent_verts: np.ndarray,
    parent_faces: np.ndarray,
    T_world_parent: np.ndarray,
    child_pts_world: np.ndarray,
    child_com_world: np.ndarray,
    *,
    band_m: float,
    friction_cone_rad: float,
    cantilever_margin_m: float,
    parent_up_world: np.ndarray | None = None,
) -> bool:
    """Return True if a free child can rest stably on/inside the tilted parent without welding.

    Coordinate-frame invariant (works identically for Z-up, Y-up, or arbitrarily oriented meshes).
    Checks two physical stability mechanisms:
    1. Direct friction-cone support: upward parent patches with ``n_z >= cos(friction_cone_rad)``
       within ``band_m`` enclose the child CoM in XY (no sliding on the tilted plane).
    2. Concave container cradling (deep bowls AND shallow 10-15 mm rimmed trays):
       a downward ``-Z`` ray from child CoM hits a supporting parent floor with world normal
       ``floor_n``, AND a downslope floor-parallel (``g_tang``) or horizontal retaining-wall ray
       cast from the child CoM, lower-body midpoint, or near-bottom floor-hugging contact zone
       (``+2 mm`` off the hit floor plane so flat rimless boards are never false-hit) hits a
       retaining parent rim/wall blocking downslope slip.
    """
    if len(parent_faces) == 0 or len(child_pts_world) == 0:
        return False

    # Mechanism 1: direct friction-cone upward support (n_z >= cos(friction_cone_rad)).
    nz_fric = max(UPWARD_SUPPORT_NORMAL_Z_MIN, float(math.cos(friction_cone_rad)))
    sup_pts = _parent_upward_support_points_world(
        parent_verts, parent_faces, T_world_parent, child_pts_world, child_com_world,
        band_m=band_m, upward_z_min=nz_fric,
    )
    if len(sup_pts) > 0:
        outside, margin_m = _point_outside_2d_hull_margin(child_com_world[:2], sup_pts[:, :2])
        if not outside or margin_m <= cantilever_margin_m:
            return True

    # Mechanism 2: concave container wall cradling against downslope gravity slip.
    R = T_world_parent[:3, :3]
    t = T_world_parent[:3, 3]
    v_w = parent_verts @ R.T + t[None, :]
    v0 = v_w[parent_faces[:, 0]]
    v1 = v_w[parent_faces[:, 1]]
    v2 = v_w[parent_faces[:, 2]]
    p_diag = float(np.linalg.norm(v_w.max(axis=0) - v_w.min(axis=0)))
    max_ray = max(p_diag, 0.05)

    # Must have supporting floor directly underneath child CoM.
    hit_down, _, hit_pt, hit_n = _ray_hits_mesh_nearest(
        child_com_world, np.array([0.0, 0.0, -1.0]), v0, v1, v2, max_dist=max_ray
    )
    if not hit_down or hit_pt is None or hit_n is None:
        return False

    # Derive floor normal purely from the hit floor triangle (or frame-invariant parent_up_world),
    # NEVER assuming mesh-local +Z is up (so Y-up meshes work identically to Z-up meshes).
    floor_n = hit_n.copy()
    if float(floor_n[2]) < 0.0:
        floor_n = -floor_n
    if float(floor_n[2]) < 0.1 and parent_up_world is not None:
        pu = np.asarray(parent_up_world, dtype=np.float64)
        pun = float(np.linalg.norm(pu))
        if pun > 1e-12:
            floor_n = pu / pun
            if float(floor_n[2]) < 0.0:
                floor_n = -floor_n

    # Compute downslope directions strictly from floor_n:
    # - g_tang is strictly parallel to the tilted floor plane (dot(g_tang, floor_n) == 0),
    # - horiz points horizontally away from the floor plane (dot(horiz, floor_n) >= 0).
    # Neither direction can ever self-intersect a flat rimless board when cast above the board plane!
    horiz = np.array([float(floor_n[0]), float(floor_n[1]), 0.0], dtype=np.float64)
    h_norm = float(np.linalg.norm(horiz))
    g_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    g_tang = g_vec - float(np.dot(g_vec, floor_n)) * floor_n
    gt_norm = float(np.linalg.norm(g_tang))
    slip_dirs: list[np.ndarray] = []
    if gt_norm > 1e-4:
        slip_dirs.append(g_tang / gt_norm)
    if h_norm > 1e-4:
        slip_dirs.append(horiz / h_norm)
    if not slip_dirs:
        slip_dirs = [
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
        ]

    # Probe retaining walls from 3 heights along floor_n, ALL strictly >= +2 mm above the hit floor
    # plane along floor_n so no ray origin can ever penetrate a flat rimless board regardless of child
    # aspect ratio (P1-C8), while catching deep bowls, mid rims, and shallow 10-15 mm tray rims!
    proj = (child_pts_world - hit_pt[None, :]) @ floor_n
    k_low = max(1, min(24, len(proj) // 10))
    low_order = np.argsort(proj)[:k_low]
    bottom_c = child_pts_world[low_order].mean(axis=0)
    b_height = float(np.dot(bottom_c - hit_pt, floor_n))
    bottom_origin = bottom_c + max(0.002, 0.002 - b_height) * floor_n

    com_h = float(np.dot(child_com_world - hit_pt, floor_n))
    com_origin = child_com_world + max(0.0, 0.002 - com_h) * floor_n

    lower_origin = 0.5 * (com_origin + bottom_origin)
    low_h = float(np.dot(lower_origin - hit_pt, floor_n))
    if low_h < 0.002:
        lower_origin = lower_origin + (0.002 - low_h) * floor_n

    for orig in (com_origin, lower_origin, bottom_origin):
        for sdir in slip_dirs:
            if _ray_hits_mesh_nearest(orig, sdir, v0, v1, v2, max_dist=max_ray)[0]:
                return True
    return False


def _surface_vertex_displacement_metrics(
    rel: np.ndarray,
    T_canon: np.ndarray,
    child_surface_pts_local: np.ndarray,
) -> dict[str, float]:
    """Compute physical 3D surface-vertex displacement (m) in the parent frame against ``T_canon``.

    Eliminates small-radius lever-arm angular noise amplification by measuring the actual 3D
    Euclidean displacement of the child's surface points (median, P95, P99, max, and 95%-inlier
    pairwise surface diameter).
    """
    pts = np.asarray(child_surface_pts_local, dtype=np.float64)
    if len(rel) == 0 or len(pts) == 0:
        return {
            "vert_med_m": 0.0,
            "vert_p95_m": 0.0,
            "vert_p99_m": 0.0,
            "vert_max_m": 0.0,
            "vert_span_in95_m": 0.0,
            "child_max_radius_m": 0.0,
        }
    R_rel = rel[:, :3, :3]
    t_rel = rel[:, :3, 3]
    X_all = np.einsum("tij,nj->tni", R_rel, pts) + t_rel[:, None, :]
    X_ref = pts @ T_canon[:3, :3].T + T_canon[:3, 3][None, :]
    frame_max = np.linalg.norm(X_all - X_ref[None, :, :], axis=-1).max(axis=1)
    v_p95 = float(np.quantile(frame_max, 0.95))
    in95 = frame_max <= v_p95 + 1e-12
    X_in95 = X_all[in95]
    # Exact pairwise maximum surface-point diameter on <= 120 strided inlier frames
    if len(X_in95) >= 2:
        k_idx = np.linspace(0, len(X_in95) - 1, min(len(X_in95), 120), dtype=int)
        Xs = X_in95[k_idx]
        v_span95 = 0.0
        for k in range(len(Xs)):
            d = float(np.linalg.norm(Xs[k][None, :, :] - Xs, axis=-1).max())
            if d > v_span95:
                v_span95 = d
    else:
        v_span95 = 0.0
    c_center = np.mean(pts, axis=0)
    r_max = float(np.linalg.norm(pts - c_center[None, :], axis=1).max())
    return {
        "vert_med_m": float(np.median(frame_max)),
        "vert_p95_m": v_p95,
        "vert_p99_m": float(np.quantile(frame_max, 0.99)),
        "vert_max_m": float(np.max(frame_max)),
        "vert_span_in95_m": v_span95,
        "child_max_radius_m": r_max,
    }


def discover_rigid_attachments(
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    *,
    meshes_by_obj: Mapping[str, Any],
    timestamps: np.ndarray | None = None,
    z_table_m: float = 0.0,
    contact: np.ndarray | None = None,
    hand_keypoints_21: np.ndarray | None = None,
    claimed_children: Sequence[str] = (),
    claimed_parents: Sequence[str] = (),
    physics_cfg: Mapping[str, Any] | None = None,
    config: RigidAttachmentConfig | None = None,
    object_valid: np.ndarray | None = None,
    observability_audit: Mapping[str, Any] | None = None,
    observability_config: TrackObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Discover statically attached rigid sub-parts via physical gravity/friction-cone impossibility proofs.

    Returns ``{"schema", "config", "evaluated_pairs", "accepted_attachments", "rejected_pairs",
    "attachment_specs"}``. Each entry in ``attachment_specs`` is directly consumable by
    ``fold_articulated_mocap_objects`` with ``joint_type="rigid_attached"``.
    """
    cfg = config if config is not None else RigidAttachmentConfig()
    obs_cfg = observability_config if observability_config is not None else TrackObservabilityConfig()
    oids = [str(o) for o in object_ids]
    n_obj = len(oids)
    poses_all = np.asarray(object_poses, dtype=np.float64)
    if poses_all.ndim != 4 or poses_all.shape[1] != n_obj or poses_all.shape[2:] != (4, 4):
        raise ValueError(f"object_poses must have shape [T, {n_obj}, 4, 4], got {poses_all.shape}")
    n_frames = int(poses_all.shape[0])
    if n_obj < 2 or n_frames < 3:
        return {
            "schema": RIGID_ATTACHMENT_REPORT_SCHEMA,
            "config": cfg.to_dict(),
            "evaluated_pairs": [],
            "accepted_attachments": [],
            "rejected_pairs": [],
            "attachment_specs": [],
        }

    poses_by_obj = {oid: poses_all[:, oi] for oi, oid in enumerate(oids)}
    if observability_audit is None:
        obs_audit = audit_track_observability(
            oids,
            poses_all,
            object_valid=object_valid,
            timestamps=timestamps,
            config=obs_cfg,
        )
    else:
        obs_audit = observability_audit

    claimed_set = set(str(x) for x in claimed_children)
    claimed_parents_set = set(str(x) for x in claimed_parents)
    priors = resolve_deployment_mass_priors(physics_cfg)

    # Parse meshes, surface samples, local CoMs, and volumes.
    parsed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    samples: dict[str, np.ndarray] = {}
    coms_local: dict[str, np.ndarray] = {}
    volumes: dict[str, float] = {}
    for oid in oids:
        if oid not in meshes_by_obj:
            continue
        v, f = _normalize_mesh_entry(meshes_by_obj[oid])
        parsed[oid] = (v, f)
        samples[oid] = _sample_surface_points(v, f, n_points=cfg.surface_sample_points, seed=cfg.surface_sample_seed)
        coms_local[oid] = mesh_com_local(v, f)
        if len(f) >= 4:
            sv = abs(float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))) / 6.0))
        else:
            sv = 0.0
        if sv <= 1e-12:
            ext = v.max(axis=0) - v.min(axis=0)
            sv = float(np.prod(np.maximum(ext, 1e-4)))
        volumes[oid] = sv

    # Compute per-object median min_z on strided base-observable finite frames for parent/child ordering.
    masks_by_obj = obs_audit.get("_masks_by_obj") or {}
    z_med_by_obj: dict[str, float] = {}
    for oi, oid in enumerate(oids):
        if oid not in parsed:
            continue
        obj_m = masks_by_obj.get(oid)
        fin_oi = np.all(np.isfinite(poses_all[:, oi]), axis=(1, 2))
        obs_oi = (
            np.flatnonzero(np.asarray(obj_m["base_observable"][:n_frames], dtype=bool) & fin_oi)
            if obj_m is not None
            else np.flatnonzero(fin_oi)
        )
        if len(obs_oi) == 0:
            z_med_by_obj[oid] = float("inf")
            continue
        stride_oi = max(1, len(obs_oi) // max(1, int(cfg.target_eval_frames)))
        g_idx = obs_oi[::stride_oi]
        if g_idx[-1] != obs_oi[-1]:
            g_idx = np.append(g_idx, obs_oi[-1])
        pts_l = samples[oid]
        z_arr = np.empty(len(g_idx), dtype=np.float64)
        for ti, fi in enumerate(g_idx):
            R = poses_all[fi, oi, :3, :3]
            p = poses_all[fi, oi, :3, 3]
            z_arr[ti] = float(np.min(pts_l @ R[2, :] + p[2]))
        z_med_by_obj[oid] = float(np.median(z_arr))

    evaluated: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    mu = float(cfg.rigid_friction_mu)
    if isinstance(physics_cfg, Mapping) and isinstance(physics_cfg.get("friction"), Sequence) and len(physics_cfg["friction"]) >= 1:
        mu = float(physics_cfg["friction"][0])
    friction_cone_rad = math.atan(max(mu, 1e-6)) + float(cfg.tilt_margin_rad)
    has_forcing_channels = has_effective_forcing_channels(contact, hand_keypoints_21)

    for i in range(n_obj):
        for j in range(i + 1, n_obj):
            oi_id, oj_id = oids[i], oids[j]
            if oi_id not in parsed or oj_id not in parsed:
                continue
            vi_vol, vj_vol = volumes[oi_id], volumes[oj_id]
            z_i_med = z_med_by_obj[oi_id]
            z_j_med = z_med_by_obj[oj_id]
            if (z_i_med <= z_table_m + cfg.worktop_clearance_m) and (z_j_med > z_table_m + cfg.worktop_clearance_m):
                order = [(i, j)]
            elif (z_j_med <= z_table_m + cfg.worktop_clearance_m) and (z_i_med > z_table_m + cfg.worktop_clearance_m):
                order = [(j, i)]
            elif vi_vol >= vj_vol:
                order = [(i, j)]
            else:
                order = [(j, i)]

            for pi, ci in order:
                pid, cid = oids[pi], oids[ci]
                if cid in claimed_set or pid in claimed_set or cid in claimed_parents_set:
                    continue

                pair_obs_info = audit_pair_causal_observability(
                    parent_id=pid,
                    child_id=cid,
                    object_ids=oids,
                    poses_by_obj=poses_by_obj,
                    observability_audit=obs_audit,
                    child_com_local=coms_local[cid],
                    surface_pts_by_obj=samples,
                    contact=contact,
                    hand_keypoints_21=hand_keypoints_21,
                    timestamps=timestamps,
                    config=obs_cfg,
                )
                pair_obs_mask = pair_obs_info["_pair_observable_mask"]
                obs_all = np.flatnonzero(pair_obs_mask)
                if len(obs_all) < 3:
                    rec_low = {
                        "parent_id": pid,
                        "child_id": cid,
                        "observability": {k: v for k, v in pair_obs_info.items() if not str(k).startswith("_")},
                        "verdict": "REJECT",
                        "reject_reasons": [f"insufficient_observable_frames(n={len(obs_all)})"],
                    }
                    evaluated.append(rec_low)
                    rejected.append(rec_low)
                    continue

                # Subsample deterministically strictly within observable frames while preserving endpoints.
                pair_stride = max(1, len(obs_all) // max(1, int(cfg.target_eval_frames)))
                s_idx = obs_all[::pair_stride]
                if s_idx[-1] != obs_all[-1]:
                    s_idx = np.append(s_idx, obs_all[-1])

                s_poses = poses_all[s_idx]
                s_contact = contact[s_idx] if contact is not None else None
                s_kps = hand_keypoints_21[s_idx] if hand_keypoints_21 is not None else None

                p_tr = s_poses[:, pi]
                c_tr = s_poses[:, ci]
                rel = compute_relative_trajectory(p_tr, c_tr)
                T_canon, R_mean, c_com_med = compute_canonical_rigid_relative_pose(rel, coms_local[cid])
                R_rel = rel[:, :3, :3]
                c_com_in_p = np.einsum("tij,j->ti", R_rel, coms_local[cid]) + rel[:, :3, 3]
                pos_drift = np.linalg.norm(c_com_in_p - c_com_med[None, :], axis=1)
                rot_drift = np.linalg.norm(
                    Rotation.from_matrix(np.einsum("tij,kj->tik", R_rel, R_mean)).as_rotvec(),
                    axis=1,
                )
                pos_p99 = float(np.quantile(pos_drift, 0.99))
                pos_max = float(np.max(pos_drift))
                rot_med = float(np.median(rot_drift))
                rot_p95 = float(np.quantile(rot_drift, 0.95))
                rot_p99 = float(np.quantile(rot_drift, 0.99))
                rot_max = float(np.max(rot_drift))

                in95_p = pos_drift <= float(np.quantile(pos_drift, 0.95)) + 1e-12
                in99_p = pos_drift <= pos_p99 + 1e-12
                in95_r = rot_drift <= rot_p95 + 1e-12
                in99_r = rot_drift <= rot_p99 + 1e-12
                pos_span_in95 = _pairwise_euclidean_span_m(c_com_in_p[in95_p])
                pos_span_in99 = _pairwise_euclidean_span_m(c_com_in_p[in99_p])
                rot_span_in95 = _pairwise_geodesic_span_rad(R_rel[in95_r])
                rot_span_in99 = _pairwise_geodesic_span_rad(R_rel[in99_r])

                # Physical 3D surface-vertex displacement metrics (m) in parent frame
                vert_metrics = _surface_vertex_displacement_metrics(rel, T_canon, samples[cid])

                vp, fp = parsed[pid]
                vc, fc = parsed[cid]
                surf = compute_pair_surface_proximity(
                    vp, fp, vc, fc, rel,
                    n_samples=cfg.surface_sample_points,
                    seed=cfg.surface_sample_seed,
                )

                # Compute unhanded masks on s_idx via SSOT
                unhanded_child = compute_unhanded_mask(
                    child_idx=ci,
                    child_poses=c_tr,
                    child_pts_local=samples[cid],
                    contact=s_contact,
                    hand_keypoints_21=s_kps,
                    clear_dist_m=cfg.hand_clear_distance_m,
                )

                reject_reasons: list[str] = []
                if not pair_obs_info["meets_min_observable_fraction"]:
                    reject_reasons.append(
                        f"gate0_insufficient_observable_coverage({pair_obs_info['pair_observable_fraction']:.3f}<{obs_cfg.min_observable_fraction:.2f})"
                    )
                # Gate 1: Tight surface contact on observable frames
                if surf["d_surf_p99_m"] > cfg.max_surface_gap_p99_m or surf["d_surf_max_m"] > cfg.max_surface_gap_hard_m:
                    reject_reasons.append(
                        f"gate1_surface_gap(p99={surf['d_surf_p99_m']:.4f}m,max={surf['d_surf_max_m']:.4f}m)"
                    )

                # Gate 2: Near-zero relative drift — Path A (strict SE(3)) or Path B (small-part
                # measurement-noise-bounded 3D surface-vertex proof with unhanded-static witness).
                pos_strict_ok = (
                    pos_p99 <= cfg.max_rel_pos_p99_m
                    and pos_span_in95 <= cfg.max_rel_pos_p99_m
                    and pos_max <= cfg.max_rel_pos_max_m
                    and pos_span_in99 <= cfg.max_rel_pos_max_m
                )
                rot_strict_ok = (
                    rot_p99 <= cfg.max_rel_rot_p99_rad
                    and rot_span_in95 <= cfg.max_rel_rot_p99_rad
                    and rot_max <= cfg.max_rel_rot_max_rad
                    and rot_span_in99 <= cfg.max_rel_rot_max_rad
                )
                gate2_mode = "strict_se3"
                noise_proof_doc: dict[str, Any] | None = None

                if pos_strict_ok and rot_strict_ok:
                    gate2_ok = True
                elif (
                    pos_strict_ok
                    and has_forcing_channels
                    and float(vert_metrics["child_max_radius_m"]) >= float(cfg.max_rel_pos_p99_m)
                ):
                    # Check Path B: strictly small-radius measurable noisy-sensor rigid part.
                    # Requires measurable lever arm (r_max >= 6 mm) so degenerate tiny meshes cannot
                    # gain unbounded angle budgets, and caps small_part_rot_bound at max_small_part_rot_bound_rad.
                    r_max = float(vert_metrics["child_max_radius_m"])
                    small_part_rot_bound = min(
                        float(cfg.max_rel_pos_p99_m) / r_max,
                        float(cfg.max_small_part_rot_bound_rad),
                    )
                    half_rot_tol = 0.5 * float(cfg.max_rel_rot_p99_rad)
                    # Triangle-inequality hard vertex displacement bound: max_com_disp + r_max * max_rot_bound
                    hard_vert_max_bound = float(cfg.max_rel_pos_max_m) + r_max * small_part_rot_bound

                    # Strict unhanded mask (also checking parent contact & surface proximity)
                    unh_strict_c = compute_unhanded_mask(
                        child_idx=ci,
                        child_poses=c_tr,
                        child_pts_local=samples[cid],
                        contact=s_contact,
                        hand_keypoints_21=s_kps,
                        clear_dist_m=float(obs_cfg.hand_contact_reach_m),
                        use_surface_proximity_when_contact_present=True,
                    )
                    unh_strict_p = compute_unhanded_mask(
                        child_idx=pi,
                        child_poses=p_tr,
                        child_pts_local=samples[pid],
                        contact=s_contact,
                        hand_keypoints_21=s_kps,
                        clear_dist_m=float(obs_cfg.hand_contact_reach_m),
                        use_surface_proximity_when_contact_present=True,
                    )
                    p_static = compute_stationary_body_mask(
                        p_tr,
                        max_step_pos_m=float(cfg.static_parent_step_pos_m),
                        max_step_rot_rad=float(cfg.static_parent_step_rot_rad),
                    )
                    unh_static_mask = unh_strict_c & unh_strict_p & p_static
                    handed_mask = (~unh_strict_c) | (~unh_strict_p)
                    unh_st_idx = np.flatnonzero(unh_static_mask)

                    vert_ok = (
                        vert_metrics["vert_p99_m"] <= float(cfg.max_rel_pos_p99_m)
                        and vert_metrics["vert_med_m"] <= float(cfg.small_part_vert_med_ratio) * float(cfg.max_rel_pos_p99_m)
                        and vert_metrics["vert_span_in95_m"] <= float(cfg.max_rel_pos_max_m)
                        and vert_metrics["vert_max_m"] <= hard_vert_max_bound
                    )
                    dim_ok = (
                        small_part_rot_bound > float(cfg.max_rel_rot_p99_rad)
                        and rot_p99 <= small_part_rot_bound
                        and rot_med <= half_rot_tol
                    )

                    witness_ok = False
                    rot_p95_unh = 0.0
                    rot_p99_unh = 0.0
                    rot_p99_hand = 0.0
                    max_unh_seg_shift = float("inf")
                    max_unh_slide_shift = float("inf")
                    max_handed_ep_mean_shift = 0.0
                    max_handed_subwin_shift = 0.0
                    pre_post_shift: float | None = None
                    min_win = max(2, int(cfg.min_shift_window_frames))
                    sub_win = max(min_win, int(cfg.min_unhanded_static_noise_frames))
                    if len(unh_st_idx) >= int(cfg.min_unhanded_static_noise_frames):
                        rot_p95_unh = float(np.quantile(rot_drift[unh_st_idx], 0.95))
                        rot_p99_unh = float(np.quantile(rot_drift[unh_st_idx], 0.99))
                        # Prove genuine non-zero optical sensor jitter (rejects noiseless synthetic
                        # clips while supporting low-noise real optical tracks with ~1 deg jitter).
                        has_real_unh_noise = rot_p95_unh > float(cfg.min_unhanded_noise_ratio) * float(cfg.max_rel_rot_p99_rad)
                        no_excess_all = rot_p95 <= (rot_p95_unh + half_rot_tol)
                        if bool(np.any(handed_mask)):
                            rot_p99_hand = float(np.quantile(rot_drift[handed_mask], 0.99))
                            no_excess_handed = rot_p99_hand <= (rot_p99_unh + half_rot_tol)
                        else:
                            no_excess_handed = True

                        # 1) Multi-window unhanded static stationarity:
                        #    (a) Outer halves, outer quintiles, and contiguous unhanded segments <= half_rot_tol (1.5 deg);
                        #    (b) Full-coverage sliding quintiles across unh_st_idx <= max_rel_rot_p99_rad (3.0 deg)
                        #        so a multi-second mid-clip sustained offset cannot hide between outer windows.
                        R_unh_mean = Rotation.from_matrix(R_rel[unh_st_idx]).mean().as_matrix()

                        def _robust_rot_center(R_seg: np.ndarray) -> np.ndarray:
                            d_rv = Rotation.from_matrix(np.einsum("tij,kj->tik", R_seg, R_unh_mean)).as_rotvec()
                            med_rv = np.median(d_rv, axis=0)
                            return Rotation.from_rotvec(med_rv).as_matrix() @ R_unh_mean

                        mid = len(unh_st_idx) // 2
                        q_len = max(min_win, len(unh_st_idx) // 5)
                        seg_means: list[np.ndarray] = [
                            _robust_rot_center(R_rel[unh_st_idx[:mid]]),
                            _robust_rot_center(R_rel[unh_st_idx[mid:]]),
                            _robust_rot_center(R_rel[unh_st_idx[:q_len]]),
                            _robust_rot_center(R_rel[unh_st_idx[-q_len:]]),
                        ]
                        for us, ue in _contiguous_true_runs(unh_static_mask):
                            if (ue - us + 1) >= min_win:
                                seg_means.append(_robust_rot_center(R_rel[us : ue + 1]))
                        max_unh_seg_shift = 0.0
                        for ia in range(len(seg_means)):
                            for ib in range(ia + 1, len(seg_means)):
                                d_seg = float(np.linalg.norm(Rotation.from_matrix(seg_means[ib] @ seg_means[ia].T).as_rotvec()))
                                if d_seg > max_unh_seg_shift:
                                    max_unh_seg_shift = d_seg

                        q_step = max(1, q_len // 2)
                        q_starts = list(range(0, max(1, len(unh_st_idx) - q_len + 1), q_step))
                        last_q_start = max(0, len(unh_st_idx) - q_len)
                        if q_starts[-1] != last_q_start:
                            q_starts.append(last_q_start)
                        slide_centers = [_robust_rot_center(R_rel[unh_st_idx[qs : qs + q_len]]) for qs in q_starts]
                        max_unh_slide_shift = 0.0
                        for ia in range(len(slide_centers)):
                            for ib in range(ia + 1, len(slide_centers)):
                                d_sl = float(np.linalg.norm(Rotation.from_matrix(slide_centers[ib] @ slide_centers[ia].T).as_rotvec()))
                                if d_sl > max_unh_slide_shift:
                                    max_unh_slide_shift = d_sl

                        # 2) Handed actuation shift checks:
                        #    (a) Check BOTH child-only (~unh_strict_c) AND parent|child union episodes against
                        #        half_rot_tol (1.5 deg) so holding parent while flipping child is never diluted;
                        #    (b) Slide sub-windows of width sub_win (incl. terminal window) inside long handed
                        #        episodes against max_rel_rot_p99_rad (3.0 deg) so brief/terminal flips during
                        #        a long parent+child grip cannot be averaged away;
                        #    (c) Local pre-vs-post unhanded shift across each handed episode <= half_rot_tol.
                        handed_ep_ok = True
                        handed_subwin_ok = True
                        pre_post_ok = True
                        child_handed_mask = ~unh_strict_c
                        for h_mask in (child_handed_mask, handed_mask):
                            if not bool(np.any(h_mask)):
                                continue
                            for hs, he in _contiguous_true_runs(h_mask):
                                ep_len = he - hs + 1
                                if ep_len >= min_win:
                                    R_h_ep = Rotation.from_matrix(R_rel[hs : he + 1]).mean().as_matrix()
                                    h_shift = float(np.linalg.norm(Rotation.from_matrix(R_h_ep @ R_unh_mean.T).as_rotvec()))
                                    if h_shift > max_handed_ep_mean_shift:
                                        max_handed_ep_mean_shift = h_shift
                                    if h_shift > half_rot_tol:
                                        handed_ep_ok = False
                                if ep_len >= sub_win:
                                    w_step = max(1, sub_win // 2)
                                    w_starts = list(range(hs, he - sub_win + 2, w_step))
                                    if w_starts[-1] != he - sub_win + 1:
                                        w_starts.append(he - sub_win + 1)
                                    for ws in w_starts:
                                        R_hw = Rotation.from_matrix(R_rel[ws : ws + sub_win]).mean().as_matrix()
                                        w_shift = float(np.linalg.norm(Rotation.from_matrix(R_hw @ R_unh_mean.T).as_rotvec()))
                                        if w_shift > max_handed_subwin_shift:
                                            max_handed_subwin_shift = w_shift
                                        if w_shift > float(cfg.max_rel_rot_p99_rad):
                                            handed_subwin_ok = False
                        if bool(np.any(handed_mask)):
                            for hs, he in _contiguous_true_runs(handed_mask):
                                pre_idx = unh_st_idx[unh_st_idx < hs]
                                post_idx = unh_st_idx[unh_st_idx > he]
                                if len(pre_idx) >= min_win and len(post_idx) >= min_win:
                                    R_pre = Rotation.from_matrix(R_rel[pre_idx]).mean().as_matrix()
                                    R_post = Rotation.from_matrix(R_rel[post_idx]).mean().as_matrix()
                                    pp_val = float(np.linalg.norm(Rotation.from_matrix(R_post @ R_pre.T).as_rotvec()))
                                    if pre_post_shift is None or pp_val > pre_post_shift:
                                        pre_post_shift = pp_val
                                    if pp_val > half_rot_tol:
                                        pre_post_ok = False

                        witness_ok = bool(
                            has_real_unh_noise
                            and no_excess_all
                            and no_excess_handed
                            and max_unh_seg_shift <= half_rot_tol
                            and max_unh_slide_shift <= float(cfg.max_rel_rot_p99_rad)
                            and handed_ep_ok
                            and handed_subwin_ok
                            and pre_post_ok
                        )

                    gate2_ok = bool(vert_ok and dim_ok and witness_ok)
                    if gate2_ok:
                        gate2_mode = "surface_vertex_noise_bounded"
                    noise_proof_doc = {
                        "evaluated": True,
                        "passed": gate2_ok,
                        "vert_ok": bool(vert_ok),
                        "dim_ok": bool(dim_ok),
                        "witness_ok": bool(witness_ok),
                        "small_part_rot_bound_deg": round(math.degrees(small_part_rot_bound), 2),
                        "hard_vert_max_bound_m": round(hard_vert_max_bound, 5),
                        "n_unhanded_static_frames": int(len(unh_st_idx)),
                        "rot_p95_unhanded_static_deg": round(math.degrees(rot_p95_unh), 2),
                        "rot_p99_unhanded_static_deg": round(math.degrees(rot_p99_unh), 2),
                        "rot_p99_handed_deg": round(math.degrees(rot_p99_hand), 2),
                        "max_unhanded_segment_shift_deg": None if not math.isfinite(max_unh_seg_shift) else round(math.degrees(max_unh_seg_shift), 3),
                        "max_unhanded_sliding_quintile_shift_deg": None if not math.isfinite(max_unh_slide_shift) else round(math.degrees(max_unh_slide_shift), 3),
                        "max_handed_episode_mean_shift_deg": round(math.degrees(max_handed_ep_mean_shift), 3),
                        "max_handed_subwindow_shift_deg": round(math.degrees(max_handed_subwin_shift), 3),
                        "pre_post_handed_shift_deg": None if pre_post_shift is None else round(math.degrees(pre_post_shift), 3),
                    }
                else:
                    gate2_ok = False

                if not gate2_ok:
                    reject_reasons.append(
                        f"gate2_relative_drift(pos_p99={pos_p99:.4f}m,pos_span95={pos_span_in95:.4f}m,"
                        f"pos_max={pos_max:.4f}m,pos_span99={pos_span_in99:.4f}m,"
                        f"rot_p99={math.degrees(rot_p99):.2f}deg,rot_span95={math.degrees(rot_span_in95):.2f}deg,"
                        f"rot_max={math.degrees(rot_max):.2f}deg,rot_span99={math.degrees(rot_span_in99):.2f}deg,"
                        f"vert_p99={vert_metrics['vert_p99_m']:.4f}m,vert_span95={vert_metrics['vert_span_in95_m']:.4f}m)"
                    )

                p1_proof: dict[str, Any] = {"satisfied": False}
                p2_proof: dict[str, Any] = {"satisfied": False}

                if not reject_reasons:
                    p_min_z = np.array(
                        [float(np.min(samples[pid] @ p_tr[ti, 2, :3] + p_tr[ti, 2, 3])) for ti in range(len(s_idx))],
                        dtype=np.float64,
                    )
                    c_min_z = np.array(
                        [float(np.min(samples[cid] @ c_tr[ti, 2, :3] + c_tr[ti, 2, 3])) for ti in range(len(s_idx))],
                        dtype=np.float64,
                    )

                    eff_support_band = min(
                        float(cfg.max_surface_gap_hard_m),
                        max(float(cfg.upward_support_band_m), float(surf["d_surf_p99_m"]) + float(cfg.upward_support_noise_margin_m)),
                    )
                    p_disp = float(np.max(np.linalg.norm(p_tr[:, :3, 3] - p_tr[0, :3, 3], axis=1)))
                    p_z_range = float(np.max(p_min_z) - np.min(p_min_z))
                    u_local_up = p_tr[0, 2, :3].copy()
                    u_world_up = np.einsum("tij,j->ti", p_tr[:, :3, :3], u_local_up)
                    tilt_all = np.arccos(np.clip(u_world_up[:, 2], -1.0, 1.0))

                    unh_idx = np.flatnonzero(unhanded_child)
                    if len(unh_idx) == 0:
                        reject_reasons.append("no_unhanded_child_frames_for_physical_proof")
                    else:
                        p1_frames = 0
                        p1_checked = 0
                        p1_examples: list[dict[str, Any]] = []
                        check_sub = unh_idx[:: max(1, len(unh_idx) // 24)]
                        for ti in check_sub:
                            z_min = float(c_min_z[ti])
                            p_z_min = float(p_min_z[ti])
                            if z_min <= float(z_table_m) + float(cfg.worktop_clearance_m):
                                continue
                            c_T = s_poses[ti, ci]
                            c_pts_w = samples[cid] @ c_T[:3, :3].T + c_T[:3, 3][None, :]
                            c_com_w = c_T[:3, :3] @ coms_local[cid] + c_T[:3, 3]
                            p_static_elevated = (
                                p_z_min > float(z_table_m) + float(cfg.worktop_clearance_m)
                                and p_disp < float(cfg.min_comotion_displacement_m)
                                and p_z_range < float(cfg.worktop_clearance_m)
                            )
                            if (
                                p_static_elevated
                                and abs(z_min - p_z_min) <= float(cfg.parent_bottom_clearance_m)
                                and float(c_com_w[2]) >= p_z_min
                            ):
                                continue
                            other_under = False
                            for ok_i, ok_id in enumerate(oids):
                                if ok_i in (pi, ci) or ok_id not in parsed:
                                    continue
                                ok_v, ok_f = parsed[ok_id]
                                ok_sup = _parent_upward_support_points_world(
                                    ok_v, ok_f, s_poses[ti, ok_i], c_pts_w, c_com_w,
                                    band_m=eff_support_band,
                                    upward_z_min=cfg.upward_normal_z_min,
                                )
                                if len(ok_sup) > 0:
                                    ok_out, ok_margin = _point_outside_2d_hull_margin(c_com_w[:2], ok_sup[:, :2])
                                    if not ok_out or ok_margin <= float(cfg.cantilever_hull_margin_m):
                                        other_under = True
                                        break
                            if other_under:
                                continue

                            p1_checked += 1
                            sup_pts = _parent_upward_support_points_world(
                                vp, fp, s_poses[ti, pi], c_pts_w, c_com_w,
                                band_m=eff_support_band,
                                upward_z_min=cfg.upward_normal_z_min,
                            )
                            outside, margin_m = _point_outside_2d_hull_margin(c_com_w[:2], sup_pts[:, :2] if len(sup_pts) else np.empty((0, 2)))
                            is_unsup = len(sup_pts) == 0 or (outside and margin_m > cfg.cantilever_hull_margin_m)
                            if is_unsup and len(sup_pts) > 0:
                                if _child_cradled_in_tilted_parent(
                                    vp, fp, s_poses[ti, pi], c_pts_w, c_com_w,
                                    band_m=eff_support_band,
                                    friction_cone_rad=friction_cone_rad,
                                    cantilever_margin_m=cfg.cantilever_hull_margin_m,
                                    parent_up_world=u_world_up[ti],
                                ):
                                    is_unsup = False
                            if is_unsup:
                                p1_frames += 1
                                if len(p1_examples) < 3:
                                    p1_examples.append({
                                        "sample_idx": int(s_idx[ti]),
                                        "min_z_m": round(z_min, 5),
                                        "parent_min_z_m": round(p_z_min, 5),
                                        "support_band_m": round(eff_support_band, 5),
                                        "upward_support_pts": int(len(sup_pts)),
                                        "com_hull_signed_margin_m": None if not math.isfinite(margin_m) else round(margin_m, 5),
                                    })

                        p1_ok = p1_checked >= 3 and (p1_frames / max(p1_checked, 1)) >= 0.80
                        p1_proof = {
                            "satisfied": bool(p1_ok),
                            "elevated_unhanded_checked": int(p1_checked),
                            "unsupportable_frames": int(p1_frames),
                            "support_band_m": round(eff_support_band, 5),
                            "examples": p1_examples,
                        }

                        tilt_unh = tilt_all[unh_idx]
                        over_cone_frames = int(np.sum(tilt_unh > friction_cone_rad))
                        p2_ok = False
                        if p_disp >= cfg.min_comotion_displacement_m and over_cone_frames >= 3:
                            tilted_sel = unh_idx[tilt_unh > friction_cone_rad]
                            tilted_unsup = 0
                            for ti in tilted_sel[:: max(1, len(tilted_sel) // 8)]:
                                c_T = s_poses[ti, ci]
                                c_pts_w = samples[cid] @ c_T[:3, :3].T + c_T[:3, 3][None, :]
                                c_com_w = c_T[:3, :3] @ coms_local[cid] + c_T[:3, 3]
                                if not _child_cradled_in_tilted_parent(
                                    vp, fp, s_poses[ti, pi], c_pts_w, c_com_w,
                                    band_m=eff_support_band,
                                    friction_cone_rad=friction_cone_rad,
                                    cantilever_margin_m=cfg.cantilever_hull_margin_m,
                                    parent_up_world=u_world_up[ti],
                                ):
                                    tilted_unsup += 1
                            p2_ok = tilted_unsup >= 2
                        p2_proof = {
                            "satisfied": bool(p2_ok),
                            "parent_max_disp_m": round(p_disp, 5),
                            "friction_cone_threshold_deg": round(math.degrees(friction_cone_rad), 2),
                            "max_unhanded_tilt_deg": round(float(np.degrees(np.max(tilt_unh))), 2) if len(tilt_unh) else 0.0,
                            "frames_over_friction_cone": over_cone_frames,
                        }

                        if not (p1_ok or p2_ok):
                            reject_reasons.append("physical_impossibility_not_proven_keep_free")

                rec = {
                    "parent_id": pid,
                    "child_id": cid,
                    "observability": {k: v for k, v in pair_obs_info.items() if not str(k).startswith("_")},
                    "surface_proximity": surf,
                    "canonical_T_object_part": T_canon.tolist(),
                    "relative_drift": {
                        "gate2_mode": gate2_mode,
                        "pos_p99_m": pos_p99,
                        "pos_span_in95_m": pos_span_in95,
                        "pos_span_in99_m": pos_span_in99,
                        "pos_max_m": pos_max,
                        "rot_med_deg": math.degrees(rot_med),
                        "rot_p95_deg": math.degrees(rot_p95),
                        "rot_p99_deg": math.degrees(rot_p99),
                        "rot_span_in95_deg": math.degrees(rot_span_in95),
                        "rot_span_in99_deg": math.degrees(rot_span_in99),
                        "rot_max_deg": math.degrees(rot_max),
                        **vert_metrics,
                        **({"surface_vertex_noise_proof": noise_proof_doc} if noise_proof_doc is not None else {}),
                    },
                    "proof_p1_gravity_unsupportable": p1_proof,
                    "proof_p2_friction_cone_exceeded": p2_proof,
                    "verdict": "ATTACH" if not reject_reasons else "REJECT",
                    "reject_reasons": reject_reasons,
                }
                evaluated.append(rec)
                if not reject_reasons:
                    candidates.append(rec)
                else:
                    rejected.append(rec)

    # Resolve tree uniqueness: each child attaches to at most one parent (best surface gap + drift),
    # and no rigid_attached child can also act as parent.
    candidates.sort(key=lambda r: (r["surface_proximity"]["d_surf_p99_m"], r["relative_drift"]["pos_p99_m"]))
    accepted: list[dict[str, Any]] = []
    used_children: set[str] = set()
    used_parents: set[str] = set()
    specs: list[dict[str, Any]] = []

    for rec in candidates:
        pid, cid = rec["parent_id"], rec["child_id"]
        if cid in used_children or cid in used_parents or pid in used_children:
            rec["verdict"] = "REJECT"
            rec["reject_reasons"].append("tree_uniqueness_conflict")
            rejected.append(rec)
            continue
        used_children.add(cid)
        used_parents.add(pid)
        accepted.append(rec)

        # Estimate child mass cleanly using deployment priors.
        vc, fc = parsed[cid]
        if cid in priors["entity_mass_kg"] and priors["entity_mass_kg"][cid] is not None:
            mass_val = float(priors["entity_mass_kg"][cid])
            mass_prov = {"mass_source": "deployment_entity_mass_kg", "calibration_status": "declared"}
        else:
            est = estimate_part_mass_kg(
                vc, fc,
                density_kg_m3=priors["density_kg_m3"] if priors["default_mass_mode"] != "fixed" else None,
                mass_clamp_kg=priors["mass_clamp_kg"],
                fallback_mass_kg=priors["fallback_mass_kg"],
            )
            mass_val = est.get("mass_kg")
            mass_prov = {
                "mass_source": est["mass_source"],
                "calibration_status": est["calibration_status"],
                "watertight": est["watertight"],
            }
        proof_basis = []
        if rec["proof_p1_gravity_unsupportable"]["satisfied"]:
            proof_basis.append("P1_static_gravity_unsupportable")
        if rec["proof_p2_friction_cone_exceeded"]["satisfied"]:
            proof_basis.append("P2_friction_cone_exceeded")

        spec_entry: dict[str, Any] = {
            "parent_id": pid,
            "child_id": cid,
            "part_id": cid,
            "joint_type": "rigid_attached",
            "T_object_part": rec["canonical_T_object_part"],
            "exclude_parent_collision": True,
            "source_basis": f"layer_a_rigid_attachment({pid}->{cid}, {'+'.join(proof_basis)})",
            "mass_provenance": mass_prov,
        }
        if mass_val is not None:
            spec_entry["mass_kg"] = float(mass_val)
        specs.append(spec_entry)

    return {
        "schema": RIGID_ATTACHMENT_REPORT_SCHEMA,
        "config": cfg.to_dict(),
        "evaluated_pairs": evaluated,
        "accepted_attachments": accepted,
        "rejected_pairs": rejected,
        "attachment_specs": specs,
    }


__all__ = [
    "RIGID_ATTACHMENT_REPORT_SCHEMA",
    "RigidAttachmentConfig",
    "UPWARD_SUPPORT_NORMAL_Z_MIN",
    "compute_canonical_rigid_relative_pose",
    "discover_rigid_attachments",
    "mesh_com_local",
]
