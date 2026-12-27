"""Object- and contact-aware 28-DoF joint trajectory retargeting engine.

Hardware-agnostic, white-box Levenberg-Marquardt retargeting directly inside MuJoCo
using exact analytical Jacobians (``mj_jac`` / ``mj_jacGeom``), manifold-exact pose
updates (``mj_integratePos``), scale-invariant bone unit-direction matching, real
DexPilot-style pinch gap preservation, thin-wall side-consistent contact anchoring
projected directly onto compiled MuJoCo CoACD collision surfaces, and exact
four-class non-penetration barriers.

Zero external geometry dependencies (NumPy + SciPy + MuJoCo only; never imports
``trimesh`` or ``cv2``). Never mutates the caller's ``MjModel``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import time
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from library.risk_lookahead import build_collision_filter
try:
    from pass1._internal.opposing_clamp_escape import (
        PushContact,
        build_geom_to_chain_map,
        compute_escape_tangent_basis,
        detect_data_opposing_clamp,
        detect_opposing_clamps,
    )
    from pass1._internal.retarget_topology_guard import (
        active_contact_chain_names,
        assess_contact_topology_preservation,
        rank_polish_candidate,
        retract_idle_table_penetrating_chains,
        try_reverse_neighbor_warmstart_t0,
    )
    from pass1._internal.wrist_constraints import (
        DEFAULT_FR3_ENVELOPE,
        DEFAULT_RETARGET_CONSTRAINTS_PROFILE,
        DEFAULT_WRIST_BOUNDS,
        check_arm_reachability_in_scene,
        find_scene_support_z,
        fr3_wrist_envelope_residuals_and_jac,
        is_kinematic_bounded_profile,
        load_arm_kinematics_for_constraints,
        normalize_retarget_constraints_profile,
        summarize_wrist_deviation_track,
        wrist_rom_residuals_and_jac,
    )
except ImportError:
    from _internal.opposing_clamp_escape import (
        PushContact,
        build_geom_to_chain_map,
        compute_escape_tangent_basis,
        detect_data_opposing_clamp,
        detect_opposing_clamps,
    )
    from _internal.retarget_topology_guard import (
        active_contact_chain_names,
        assess_contact_topology_preservation,
        rank_polish_candidate,
        retract_idle_table_penetrating_chains,
        try_reverse_neighbor_warmstart_t0,
    )
    from _internal.wrist_constraints import (
        DEFAULT_FR3_ENVELOPE,
        DEFAULT_RETARGET_CONSTRAINTS_PROFILE,
        DEFAULT_WRIST_BOUNDS,
        check_arm_reachability_in_scene,
        find_scene_support_z,
        fr3_wrist_envelope_residuals_and_jac,
        is_kinematic_bounded_profile,
        load_arm_kinematics_for_constraints,
        normalize_retarget_constraints_profile,
        summarize_wrist_deviation_track,
        wrist_rom_residuals_and_jac,
    )

CONTACT_RETARGET_SOLVER_VERSION: str = '28dof.v3'

FINGERS: tuple[str, ...] = ('thumb', 'index', 'middle', 'ring', 'pinky')
TIP_PAIR_PARTNERS: tuple[str, ...] = ('index', 'middle', 'ring', 'pinky')

HUMAN_TIP_INDICES: dict[str, int] = {
    'thumb': 4,
    'index': 8,
    'middle': 12,
    'ring': 16,
    'pinky': 20,
}

# Canonical 21-keypoint chains (base -> proximal -> middle -> tip).
HUMAN_FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    'thumb': (1, 2, 3, 4),
    'index': (5, 6, 7, 8),
    'middle': (9, 10, 11, 12),
    'ring': (13, 14, 15, 16),
    'pinky': (17, 18, 19, 20),
}

_CAMEL_RE = re.compile(r'([a-z0-9])([A-Z])')
_EMPTY_I32 = np.zeros(0, dtype=np.int32)
_EMPTY_F64 = np.zeros(0, dtype=np.float64)
_FINGER_PATTERNS: dict[str, re.Pattern[str]] = {
    'thumb': re.compile(r'(?:thumb|pollex|(?:^|[_\-.\s])th(?:\d+|base|hub|prox|mid|dist|tip|pad|mc|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'index': re.compile(r'(?:index|(?:^|[_\-.\s])ff(?:\d+|base|prox|mid|dist|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'ring': re.compile(r'(?:(?:^|[^a-z])ring|(?:^|[_\-.\s])rf(?:\d+|base|prox|mid|dist|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'pinky': re.compile(r'(?:pinky|pinkie|(?:^|[^a-z])little|(?:^|[_\-.\s])lf(?:\d+|base|prox|mid|dist|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'middle': re.compile(r'(?:(?:^|[^a-z])middle|(?:^|[_\-.\s])mf(?:\d+|base|prox|mid|dist|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
}
_SIDE_PATTERNS: dict[str, re.Pattern[str]] = {
    'left': re.compile(r'(?:^|[_\-.\s/])left(?:$|[_\-.\s/])|^lh[_\-]'),
    'right': re.compile(r'(?:^|[_\-.\s/])right(?:$|[_\-.\s/])|^rh[_\-]'),
}


def _norm_token(text: str) -> str:
    return _CAMEL_RE.sub(r'\1_\2', str(text or '')).lower()


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    """C^1 smoothstep supporting both ascending (edge0 < edge1) and descending (edge0 > edge1)."""
    if abs(edge1 - edge0) <= 1e-12:
        return 1.0 if (x >= edge1 if edge1 >= edge0 else x <= edge1) else 0.0
    u = (float(x) - float(edge0)) / (float(edge1) - float(edge0))
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    n = float(np.linalg.norm(q))
    return (q / n) if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    out = np.empty(9, dtype=np.float64)
    q_arr = np.ascontiguousarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q_arr))
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    mujoco.mju_quat2Mat(out, q_arr / n)
    return out.reshape(3, 3)


def _project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64))
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _seq_or_empty(val: Any) -> Any:
    return () if val is None else val


def _project_rotation_to_active_axes(
    R_cur: np.ndarray,
    R_ref: np.ndarray,
    rot_mask_3: np.ndarray,
) -> np.ndarray:
    """Project body-local rotation increment `log(R_ref^T R_cur)` strictly onto active axes in `rot_mask_3`.

    Guarantees that locked wrist rotation axes carry exactly 0.0 rotation increment relative to `R_ref`,
    eliminating single-axis leakage and two-axis Lie-bracket holonomy drift.
    """
    rm = np.asarray(rot_mask_3, dtype=bool).reshape(3)
    n_open = int(np.sum(rm))
    if n_open == 0:
        return np.asarray(R_ref, dtype=np.float64).copy()
    if n_open == 3:
        return _project_so3(R_cur)
    R_ref_c = _project_so3(R_ref)
    R_rel = _project_so3(R_ref_c.T @ _project_so3(R_cur))
    rv = Rotation.from_matrix(R_rel).as_rotvec()
    rv_proj = np.where(rm, rv, 0.0)
    return _project_so3(R_ref_c @ Rotation.from_rotvec(rv_proj).as_matrix())


def _mean_rotation(rotations: Sequence[np.ndarray]) -> np.ndarray:
    """Chordal L2 / SVD projection mean on SO(3)."""
    if not rotations:
        return np.eye(3, dtype=np.float64)
    acc = np.zeros((3, 3), dtype=np.float64)
    for R in rotations:
        acc += np.asarray(R, dtype=np.float64)
    if not np.isfinite(acc).all() or float(np.linalg.norm(acc)) <= 1e-12:
        return np.eye(3, dtype=np.float64)
    return _project_so3(acc / float(len(rotations)))


def _interp_se3(T_a: np.ndarray, T_b: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic SE(3) interpolation at ``alpha in [0, 1]`` (linear translation + SO(3) SLERP)."""
    a = min(1.0, max(0.0, float(alpha)))
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = (1.0 - a) * T_a[:3, 3] + a * T_b[:3, 3]
    Ra = T_a[:3, :3]
    Rb = T_b[:3, :3]
    drot = Rotation.from_matrix(_project_so3(Ra.T @ Rb)).as_rotvec()
    out[:3, :3] = _project_so3(Ra @ Rotation.from_rotvec(a * drot).as_matrix())
    return out


def _pose_from_free_qpos(qpos_slice: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = qpos_slice[:3]
    T[:3, :3] = _quat_wxyz_to_mat(qpos_slice[3:7])
    return T


def _set_free_qpos(data: mujoco.MjData, free_qadr: int, pose: np.ndarray) -> None:
    data.qpos[free_qadr:free_qadr + 3] = pose[:3, 3]
    data.qpos[free_qadr + 3:free_qadr + 7] = _mat_to_quat_wxyz(pose[:3, :3])


def _rot_err_body_local(R_cur: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """Return body-local rotation vector w such that R_cur @ exp([w]_x) = R_target."""
    return Rotation.from_matrix(_project_so3(R_cur.T @ R_target)).as_rotvec()


def _resolve_static_table_z_m(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    static_geom_ids: Sequence[int] | None,
    ref_wrist_z_m: float | None = None,
) -> float | None:
    """Resolve work-surface top Z once from scene static plane or support box geometry."""
    if not static_geom_ids:
        return None
    plane_z: float | None = None
    box_z: float | None = None
    for sg in static_geom_ids:
        sg_i = int(sg)
        gtype = int(model.geom_type[sg_i])
        R_sg = data.geom_xmat[sg_i].reshape(3, 3)
        if float(R_sg[2, 2]) <= 0.0:
            continue
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            z_top = float(data.geom_xpos[sg_i, 2])
            if (ref_wrist_z_m is None or z_top <= ref_wrist_z_m) and (plane_z is None or z_top > plane_z):
                plane_z = z_top
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = model.geom_size[sg_i]
            z_top = float(data.geom_xpos[sg_i, 2]) + float(np.sum(np.abs(R_sg[2, :]) * half))
            if (ref_wrist_z_m is None or z_top <= ref_wrist_z_m) and (box_z is None or z_top > box_z):
                box_z = z_top
    if box_z is not None:
        return box_z
    return plane_z


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContactRetargetConfig:
    """Explicit, unit-annotated physical tolerances and solver parameters."""

    # Contact proximity smoothstep window [d_lo, d_hi] (tightened near-field true contact!)
    contact_d_lo_m: float = 0.005
    contact_d_hi_m: float = 0.016
    # Stricter startup approach guard to prevent t=0 pre-contact pull-in collisions.
    startup_contact_d_hi_m: float = 0.012
    startup_frames: int = 3
    # Flush contact gap against compiled CoACD surface (0.0 m = flush, avoids air-gap hover).
    target_clearance_m: float = 0.0
    # Thin-wall same-side candidate search margin (m) when protecting against 180-deg normal flips.
    thin_wall_side_margin_m: float = 0.030
    # Cutoff (m) for live CoACD mj_geomDistance surface projection during LM solve.
    coacd_anchor_cutoff_m: float = 0.060

    # Inter-digit fingertip pair proximity window (thumb <-> 4 fingers)
    tip_pair_d_lo_m: float = 0.020
    tip_pair_d_hi_m: float = 0.055
    human_finger_radius_m: float = 0.006
    tip_pair_min_gap_m: float = 0.0005

    # Residual physical standard deviations (weight = 1 / sigma)
    sigma_contact_normal_m: float = 0.0019
    sigma_contact_tangent_m: float = 0.0050
    # Soft hierarchical task priority: relax bone imitation ONLY on actively contacting digits (w_c > 0).
    sigma_bone_dir: float = 0.14
    sigma_finger_dir: float = 0.16
    sigma_palm_tip_dir: float = 0.22
    contact_bone_relax_factor: float = 1.8
    contact_finger_relax_factor: float = 1.8
    contact_palm_relax_factor: float = 2.0
    # Contacting fingertip pad orientation (gentle null-space pad bias + anti-dorsal-rubbing guard).
    sigma_pad_align_soft: float = 0.85
    pad_align_min_cos: float = 0.0
    sigma_pad_align_guard: float = 0.30
    sigma_tip_pair_m: float = 0.0030
    sigma_wrist_pos_free_m: float = 0.045
    sigma_wrist_pos_contact_m: float = 0.090
    sigma_wrist_rot_free_rad: float = 0.22
    sigma_wrist_rot_contact_rad: float = 0.36
    # Very gentle null-space joint damping; manipulability protection is handled by the 10% deadzone JLAP barrier.
    sigma_q_reg_rad: float = 5.0
    # Standard JLAP deadzone joint-limit soft barrier: strictly ZERO in middle 80%, smooth quadratic in outer 10%.
    joint_limit_margin_frac: float = 0.10
    sigma_joint_limit_margin_frac: float = 0.24

    # Four-class non-penetration barriers (aligned with DEPLOYMENT.json limits)
    # Active contacting fingertip allows light flush touch (down to -0.5 mm); non-contact hand parts stay >= 0 mm.
    obj_min_dist_m: float = -0.0005
    non_contact_obj_min_dist_m: float = 0.0002
    obj_deep_dist_m: float = -0.0020
    static_min_dist_m: float = 0.0010
    static_min_dist_t0_m: float = 0.0015
    t0_zero_penetration: bool = False
    self_non_adj_min_dist_m: float = 0.0010
    self_adj_min_dist_m: float = -0.0010
    self_adj_deep_dist_m: float = -0.0028
    bimanual_min_dist_m: float = 0.0010

    sigma_pen_obj_m: float = 0.00050
    sigma_pen_obj_deep_m: float = 0.00022
    sigma_pen_static_m: float = 0.00045
    sigma_pen_static_deep_m: float = 0.00022
    sigma_pen_self_m: float = 0.00050
    sigma_pen_self_deep_m: float = 0.00025
    sigma_pen_bimanual_m: float = 0.00035

    # Two-pass temporal smoothing (Sweep 1 forward velocity + Sweep 2 centered)
    sigma_vel_pos_m: float = 0.018
    sigma_vel_rot_rad: float = 0.12
    sigma_vel_q_rad: float = 0.22
    sigma_smooth_pos_m: float = 0.010
    sigma_smooth_rot_rad: float = 0.07
    sigma_smooth_q_rad: float = 0.14

    # LM solver controls + lightweight outlier penetration polish fallback
    max_iters_init: int = 32
    max_iters_sweep1: int = 16
    max_iters_sweep2: int = 10
    max_iters_bimanual: int = 20
    outlier_obj_pen_trigger_mm: float = 2.0
    outlier_self_pen_trigger_mm: float = 1.2
    outlier_table_pen_trigger_mm: float = 0.5
    outlier_obj_pen_target_mm: float = 1.5
    outlier_table_pen_target_mm: float = 0.2
    outlier_self_pen_target_mm: float = 0.8
    outlier_deep_finger_thresh_mm: float = 1.2
    outlier_pen_boost: float = 3.0
    outlier_smooth_relax: float = 3.0
    outlier_pose_relax: float = 2.0
    outlier_escape_pose_relax: float = 3.5
    outlier_escape_steps: int = 5
    outlier_max_seeds: int = 4
    # Explicit orthogonal tangent budget for v2 opposing-clamp escape (2 orthogonal directions ±u_secondary;
    # strictly capped whenever caller explicitly lowers outlier_max_seeds or outlier_escape_steps).
    outlier_clamp_extra_seeds: int = 2
    outlier_clamp_escape_steps: int = 8
    max_iters_outlier_polish: int = 14
    wrist_pos_step_max_m: float = 0.030
    wrist_rot_step_max_rad: float = 0.22
    joint_step_max_rad: float = 0.28
    damping_init: float = 1e-2
    damping_min: float = 1e-5
    damping_max: float = 1e3
    enable_sweep2: bool = True
    enable_bimanual_coupling: bool = True
    surface_k_neighbors: int = 32
    retarget_constraints_profile: str = DEFAULT_RETARGET_CONSTRAINTS_PROFILE


# ---------------------------------------------------------------------------
# Pure NumPy + SciPy Surface Indices (Zero trimesh / rtree / embree)
# ---------------------------------------------------------------------------

def load_obj_mesh(path: Path | str, *, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices (V, 3) and triangulated faces (F, 3) from a Wavefront .obj file."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    scale_f = float(scale)
    with Path(path).open('r', encoding='utf-8', errors='replace') as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('v '):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((
                        float(parts[1]) * scale_f,
                        float(parts[2]) * scale_f,
                        float(parts[3]) * scale_f,
                    ))
            elif line.startswith('f '):
                parts = line.split()[1:]
                if len(parts) < 3:
                    continue
                n_v = len(verts)
                poly: list[int] = []
                for tok in parts:
                    v_tok = tok.split('/')[0]
                    if not v_tok:
                        continue
                    idx = int(v_tok)
                    idx = (idx - 1) if idx > 0 else (n_v + idx)
                    if 0 <= idx < n_v:
                        poly.append(idx)
                if len(poly) >= 3:
                    v0 = poly[0]
                    for k in range(1, len(poly) - 1):
                        faces.append((v0, poly[k], poly[k + 1]))
    v_arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    f_arr = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return v_arr, f_arr


def _closest_points_on_triangles_all(
    p: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    ab: np.ndarray,
    ac: np.ndarray,
    bc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized Christer Ericson closest points from 3D point p to F triangles.

    Returns ``(closest_pts (F, 3), dists (F,), regions (F,))`` where ``regions`` is:
      1=vertex A, 2=vertex B, 3=edge AB, 4=vertex C, 5=edge AC, 6=edge BC, 7=face interior.
    """
    ap = p[None, :] - v0
    d1 = np.einsum('ij,ij->i', ab, ap)
    d2 = np.einsum('ij,ij->i', ac, ap)

    bp = p[None, :] - v1
    d3 = np.einsum('ij,ij->i', ab, bp)
    d4 = np.einsum('ij,ij->i', ac, bp)

    cp = p[None, :] - v2
    d5 = np.einsum('ij,ij->i', ab, cp)
    d6 = np.einsum('ij,ij->i', ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default Region 7: triangle interior.
    denom = va + vb + vc
    safe_denom = np.where(denom > 1e-18, denom, 1.0)
    v_face = np.where(denom > 1e-18, vb / safe_denom, 0.0)
    w_face = np.where(denom > 1e-18, vc / safe_denom, 0.0)
    closest = v0 + v_face[:, None] * ab + w_face[:, None] * ac
    region = np.full(len(v0), 7, dtype=np.int32)

    # Region 6: edge BC.
    r6 = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(r6):
        den6 = (d4[r6] - d3[r6]) + (d5[r6] - d6[r6])
        w6 = np.divide(d4[r6] - d3[r6], den6, out=np.zeros_like(den6), where=den6 > 1e-18)
        closest[r6] = v1[r6] + w6[:, None] * bc[r6]
        region[r6] = 6

    # Region 5: edge AC.
    r5 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(r5):
        den5 = d2[r5] - d6[r5]
        w5 = np.divide(d2[r5], den5, out=np.zeros_like(den5), where=den5 > 1e-18)
        closest[r5] = v0[r5] + w5[:, None] * ac[r5]
        region[r5] = 5

    # Region 4: vertex C.
    r4 = (d6 >= 0.0) & (d5 <= d6)
    if np.any(r4):
        closest[r4] = v2[r4]
        region[r4] = 4

    # Region 3: edge AB.
    r3 = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(r3):
        den3 = d1[r3] - d3[r3]
        v3 = np.divide(d1[r3], den3, out=np.zeros_like(den3), where=den3 > 1e-18)
        closest[r3] = v0[r3] + v3[:, None] * ab[r3]
        region[r3] = 3

    # Region 2: vertex B.
    r2 = (d3 >= 0.0) & (d4 <= d3)
    if np.any(r2):
        closest[r2] = v1[r2]
        region[r2] = 2

    # Region 1: vertex A.
    r1 = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(r1):
        closest[r1] = v0[r1]
        region[r1] = 1

    diff = p[None, :] - closest
    d2_all = np.maximum(0.0, np.einsum('ij,ij->i', diff, diff))
    return closest, np.sqrt(d2_all), region


class TriangleSurfaceIndex:
    """Exact triangle-mesh closest-point & outward-normal query index (pure NumPy + cKDTree)."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        k_neighbors: int = 32,
    ) -> None:
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
            raise ValueError(f'vertices must have shape (V, 3) with V > 0, got {v.shape}')
        if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
            raise ValueError(f'faces must have shape (F, 3) with F > 0, got {f.shape}')
        if int(f.min()) < 0 or int(f.max()) >= len(v):
            raise ValueError('face vertex indices out of bounds')

        v0_raw = v[f[:, 0]]
        v1_raw = v[f[:, 1]]
        v2_raw = v[f[:, 2]]
        cross_raw = np.cross(v1_raw - v0_raw, v2_raw - v0_raw)
        area2 = np.linalg.norm(cross_raw, axis=1)
        keep = area2 > 1e-14
        if not np.any(keep):
            raise ValueError('all triangle faces are degenerate (zero area)')

        f = f[keep].copy()
        v0 = v[f[:, 0]]
        v1 = v[f[:, 1]]
        v2 = v[f[:, 2]]
        ab = v1 - v0
        ac = v2 - v0
        bc = v2 - v1
        face_cross = np.cross(ab, ac)

        # Closed watertight manifold detection + outward orientation via signed volume.
        is_closed = False
        if len(f) >= 4:
            edges = np.sort(
                np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0),
                axis=1,
            )
            keys = edges[:, 0] * (len(v) + 1) + edges[:, 1]
            _, counts = np.unique(keys, return_counts=True)
            is_closed = bool(len(counts) > 0 and np.all(counts == 2))

        signed_vol = float(np.einsum('ij,ij->i', v0, face_cross).sum()) / 6.0
        if is_closed and signed_vol < -1e-12:
            f = f[:, [0, 2, 1]]
            v1, v2 = v2, v1
            ab = v1 - v0
            ac = v2 - v0
            bc = v2 - v1
            face_cross = -face_cross
            signed_vol = -signed_vol
        elif is_closed and abs(signed_vol) <= 1e-12:
            is_closed = False

        f_mag = np.linalg.norm(face_cross, axis=1, keepdims=True)
        face_normals = face_cross / np.maximum(f_mag, 1e-15)

        # Angle-weighted vertex pseudonormals (Baerentzen & Aanaes 2005) for exact inside/outside.
        vertex_normals = np.zeros_like(v)
        ba_n = np.linalg.norm(ab, axis=1, keepdims=True)
        ca_n = np.linalg.norm(ac, axis=1, keepdims=True)
        cb_n = np.linalg.norm(bc, axis=1, keepdims=True)
        u_ab = ab / np.maximum(ba_n, 1e-15)
        u_ac = ac / np.maximum(ca_n, 1e-15)
        u_bc = bc / np.maximum(cb_n, 1e-15)
        ang0 = np.arccos(np.clip(np.einsum('ij,ij->i', u_ab, u_ac), -1.0, 1.0))
        ang1 = np.arccos(np.clip(np.einsum('ij,ij->i', -u_ab, u_bc), -1.0, 1.0))
        ang2 = np.arccos(np.clip(np.einsum('ij,ij->i', -u_ac, -u_bc), -1.0, 1.0))
        np.add.at(vertex_normals, f[:, 0], face_normals * ang0[:, None])
        np.add.at(vertex_normals, f[:, 1], face_normals * ang1[:, None])
        np.add.at(vertex_normals, f[:, 2], face_normals * ang2[:, None])
        vn_mag = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        vertex_normals = np.divide(
            vertex_normals,
            vn_mag,
            out=np.zeros_like(vertex_normals),
            where=vn_mag > 1e-12,
        )

        # Edge pseudonormals for closed meshes (sum of incident face normals).
        edge_normals: dict[tuple[int, int], np.ndarray] = {}
        if is_closed:
            for fi in range(len(f)):
                a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
                fn = face_normals[fi]
                for u, w in ((a, b), (b, c), (c, a)):
                    ek = (u, w) if u < w else (w, u)
                    prev = edge_normals.get(ek)
                    if prev is None:
                        edge_normals[ek] = fn.copy()
                    else:
                        prev += fn
            for ek, en in edge_normals.items():
                en_mag = float(np.linalg.norm(en))
                if en_mag > 1e-12:
                    edge_normals[ek] = en / en_mag

        centroids = (v0 + v1 + v2) / 3.0
        max_edge = np.maximum(
            np.maximum(ba_n[:, 0], ca_n[:, 0]),
            cb_n[:, 0],
        )
        med_edge = float(np.median(max_edge)) if len(max_edge) else 0.0
        coarse_thresh = max(0.015, 3.0 * med_edge)
        coarse_idx = np.flatnonzero(max_edge > coarse_thresh).astype(np.int64)

        self.vertices = v
        self.faces = f
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.ab = ab
        self.ac = ac
        self.bc = bc
        self.centroids = centroids
        self.face_normals = face_normals
        self.vertex_normals = vertex_normals
        self.edge_normals = edge_normals
        self.is_closed = bool(is_closed)
        self.signed_volume = float(signed_vol)
        self.coarse_idx = coarse_idx
        self.k_neighbors = max(12, int(k_neighbors))
        self.tree = cKDTree(centroids)

    @classmethod
    def from_obj(
        cls,
        path: Path | str,
        *,
        scale: float = 1.0,
        k_neighbors: int = 32,
    ) -> TriangleSurfaceIndex:
        verts, faces = load_obj_mesh(path, scale=scale)
        return cls(verts, faces, k_neighbors=k_neighbors)

    @classmethod
    def from_model_body(
        cls,
        model: mujoco.MjModel,
        body_id: int,
        *,
        geom_ids: Sequence[int] | None = None,
        k_neighbors: int = 32,
    ) -> TriangleSurfaceIndex | MuJoCoGeomSurfaceIndex:
        """Build a surface index for an object body from compiled MuJoCo meshes or primitive geoms."""
        body_id = int(body_id)
        if geom_ids is None:
            subtree = {body_id}
            for b in range(body_id + 1, int(model.nbody)):
                if int(model.body_parentid[b]) in subtree:
                    subtree.add(b)
            explicit = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
            gids = [
                g for g in range(int(model.ngeom))
                if int(model.geom_bodyid[g]) in subtree
                and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]) or g in explicit)
            ]
            if not gids:
                gids = [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) in subtree]
        else:
            gids = [int(g) for g in geom_ids]

        d_rest = mujoco.MjData(model)
        mujoco.mj_kinematics(model, d_rest)
        R_root = d_rest.xmat[body_id].reshape(3, 3)
        t_root = d_rest.xpos[body_id]

        mesh_verts: list[np.ndarray] = []
        mesh_faces: list[np.ndarray] = []
        v_offset = 0
        non_mesh_gids: list[int] = []
        for g in gids:
            gtype = int(model.geom_type[g])
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(model.geom_dataid[g])
                if mid < 0:
                    continue
                v_adr = int(model.mesh_vertadr[mid])
                v_num = int(model.mesh_vertnum[mid])
                f_adr = int(model.mesh_faceadr[mid])
                f_num = int(model.mesh_facenum[mid])
                if v_num <= 0 or f_num <= 0:
                    continue
                verts_m = np.asarray(model.mesh_vert[v_adr:v_adr + v_num], dtype=np.float64)
                faces_m = np.asarray(model.mesh_face[f_adr:f_adr + f_num], dtype=np.int64)
                R_g_world = d_rest.geom_xmat[g].reshape(3, 3)
                t_g_world = d_rest.geom_xpos[g]
                R_local = R_root.T @ R_g_world
                t_local = R_root.T @ (t_g_world - t_root)
                verts_local = verts_m @ R_local.T + t_local[None, :]
                mesh_verts.append(verts_local)
                mesh_faces.append(faces_m + v_offset)
                v_offset += v_num
            else:
                non_mesh_gids.append(g)

        if mesh_verts and not non_mesh_gids:
            return cls(
                np.vstack(mesh_verts),
                np.vstack(mesh_faces),
                k_neighbors=k_neighbors,
            )
        return MuJoCoGeomSurfaceIndex(model, body_id, geom_ids=gids, k_neighbors=k_neighbors)

    def _pseudonormal(self, face_idx: int, region_code: int) -> np.ndarray:
        if region_code == 7 or not self.is_closed:
            return self.face_normals[face_idx]
        a, b, c = int(self.faces[face_idx, 0]), int(self.faces[face_idx, 1]), int(self.faces[face_idx, 2])
        if region_code == 1:
            n = self.vertex_normals[a]
        elif region_code == 2:
            n = self.vertex_normals[b]
        elif region_code == 4:
            n = self.vertex_normals[c]
        elif region_code == 3:
            ek = (a, b) if a < b else (b, a)
            n = self.edge_normals.get(ek, self.face_normals[face_idx])
        elif region_code == 5:
            ek = (a, c) if a < c else (c, a)
            n = self.edge_normals.get(ek, self.face_normals[face_idx])
        elif region_code == 6:
            ek = (b, c) if b < c else (c, b)
            n = self.edge_normals.get(ek, self.face_normals[face_idx])
        else:
            n = self.face_normals[face_idx]
        nm = float(np.linalg.norm(n))
        return (n / nm) if nm > 1e-12 else self.face_normals[face_idx]

    def _candidate_faces(self, p: np.ndarray) -> np.ndarray | None:
        n_faces = len(self.v0)
        if n_faces <= 256:
            return None
        k_use = min(self.k_neighbors, n_faces)
        _, nn = self.tree.query(p, k=k_use)
        near_idx = np.atleast_1d(np.asarray(nn, dtype=np.int64))
        if len(self.coarse_idx) == 0:
            return near_idx
        if len(self.coarse_idx) <= 128:
            return np.union1d(near_idx, self.coarse_idx)
        cd2 = np.einsum(
            'ij,ij->i',
            self.centroids[self.coarse_idx] - p[None, :],
            self.centroids[self.coarse_idx] - p[None, :],
        )
        c_near = self.coarse_idx[np.argpartition(cd2, 127)[:128]]
        return np.union1d(near_idx, c_near)

    def _resolve_face_normal_and_sdist(
        self,
        p: np.ndarray,
        cpt: np.ndarray,
        dist: float,
        face_idx: int,
        reg: int,
        preferred_dir: np.ndarray | None,
    ) -> tuple[np.ndarray, float]:
        diff = p - cpt
        diff_n = float(np.linalg.norm(diff))
        if self.is_closed:
            pn = self._pseudonormal(face_idx, reg)
            if diff_n <= 1e-8:
                return pn, 0.0
            if float(np.dot(diff, pn)) < 0.0:
                return pn, -dist
            return diff / diff_n, dist
        # Open / thin-shell surface: preserve query side, or orient consistently with preferred_dir.
        fn = self.face_normals[face_idx]
        if preferred_dir is not None:
            # Flip open-shell face normal toward the verified side if query crossed the thin wall.
            n_side = fn if float(np.dot(fn, preferred_dir)) >= 0.0 else -fn
            if diff_n <= 1e-8:
                return n_side, 0.0
            u_diff = diff / diff_n
            if float(np.dot(u_diff, n_side)) < 0.0:
                return n_side, -dist
            return u_diff, dist
        if diff_n > 1e-8:
            return diff / diff_n, dist
        return fn, 0.0

    def query_local(
        self,
        points_local: np.ndarray,
        *,
        proximal_dirs_local: np.ndarray | None = None,
        prev_normals_local: np.ndarray | None = None,
        side_margin_m: float = 0.030,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Query exact (closest_pts, outward_normals, unsigned_dists, signed_dists) in object-local frame.

        When ``prev_normals_local`` (temporal same-side continuity) or ``proximal_dirs_local``
        (proximal-phalanx unit direction pointing from fingertip back toward DIP/PIP) are
        provided, thin-wall 180-degree normal flips are prevented by selecting the closest
        same-side candidate triangle within ``side_margin_m``.
        """
        pts = np.asarray(points_local, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = pts.reshape(1, 3) if single else pts.reshape(-1, 3)
        n_q = len(pts_2d)

        app_2d = None
        if proximal_dirs_local is not None:
            a = np.asarray(proximal_dirs_local, dtype=np.float64)
            app_2d = a.reshape(1, 3) if single else a.reshape(-1, 3)
        prev_2d = None
        if prev_normals_local is not None:
            pr = np.asarray(prev_normals_local, dtype=np.float64)
            prev_2d = pr.reshape(1, 3) if single else pr.reshape(-1, 3)

        closest_out = np.empty((n_q, 3), dtype=np.float64)
        normals_out = np.empty((n_q, 3), dtype=np.float64)
        dist_out = np.empty(n_q, dtype=np.float64)
        sdist_out = np.empty(n_q, dtype=np.float64)

        for qi in range(n_q):
            p = pts_2d[qi]
            sub_idx = self._candidate_faces(p)
            if sub_idx is None:
                cpts_all, dists_all, regs_all = _closest_points_on_triangles_all(
                    p, self.v0, self.v1, self.v2, self.ab, self.ac, self.bc,
                )
            else:
                cpts_all, dists_all, regs_all = _closest_points_on_triangles_all(
                    p,
                    self.v0[sub_idx],
                    self.v1[sub_idx],
                    self.v2[sub_idx],
                    self.ab[sub_idx],
                    self.ac[sub_idx],
                    self.bc[sub_idx],
                )

            best_loc = int(np.argmin(dists_all))
            best_fi = best_loc if sub_idx is None else int(sub_idx[best_loc])
            best_dist = float(dists_all[best_loc])
            best_cpt = cpts_all[best_loc]
            best_reg = int(regs_all[best_loc])

            prev_n = None
            if prev_2d is not None and np.isfinite(prev_2d[qi]).all():
                pn_mag = float(np.linalg.norm(prev_2d[qi]))
                if pn_mag > 1e-6:
                    prev_n = prev_2d[qi] / pn_mag
            app_d = None
            if app_2d is not None and np.isfinite(app_2d[qi]).all():
                ad_mag = float(np.linalg.norm(app_2d[qi]))
                if ad_mag > 1e-6:
                    app_d = app_2d[qi] / ad_mag

            # Primary side reference: temporal continuity first, then proximal phalanx approach direction.
            side_ref = prev_n if prev_n is not None else app_d
            normal, sdist = self._resolve_face_normal_and_sdist(
                p, best_cpt, best_dist, best_fi, best_reg, side_ref,
            )

            # Thin-wall anti-flip guard on closed thin shells (or multi-layered surfaces):
            # - For interior queries (sdist <= 0), keep the same-side entry face whenever normal opposes prev_n.
            # - For strictly exterior queries (sdist > 0), only override when the proximal phalanx shaft
            #   (app_d) itself opposes `normal` and points back toward `prev_n` (proving thin-wall punch-through),
            #   so exterior fingers wrapping around a curved rim or retracting into free space never lock onto
            #   the opposite face with fake negative depth.
            need_same_side = False
            guard_dir = None
            min_cos = 0.0
            if prev_n is not None and float(np.dot(normal, prev_n)) < 0.0:
                dot_prev = float(np.dot(normal, prev_n))
                if sdist <= 0.0:
                    need_same_side = True
                    guard_dir = prev_n
                    min_cos = 0.10
                elif app_d is not None:
                    if (
                        dot_prev < -0.25
                        and float(np.dot(normal, app_d)) < -0.25
                        and float(np.dot(prev_n, app_d)) > 0.15
                    ):
                        need_same_side = True
                        guard_dir = prev_n
                        min_cos = 0.10
                elif dot_prev < -0.50 and best_dist <= 0.5 * float(side_margin_m):
                    need_same_side = True
                    guard_dir = prev_n
                    min_cos = 0.10
            elif prev_n is None and app_d is not None and self.is_closed and float(np.dot(normal, app_d)) < -0.25:
                need_same_side = True
                guard_dir = app_d
                min_cos = 0.05

            if need_same_side and guard_dir is not None and side_margin_m > 0.0:
                cand_fns = self.face_normals if sub_idx is None else self.face_normals[sub_idx]
                dots = cand_fns @ guard_dir
                near_mask = (dists_all <= best_dist + float(side_margin_m)) & (dots > min_cos)
                if np.any(near_mask):
                    near_idxs = np.flatnonzero(near_mask)
                    alt_loc = int(near_idxs[int(np.argmin(dists_all[near_idxs]))])
                    alt_fi = alt_loc if sub_idx is None else int(sub_idx[alt_loc])
                    best_dist = float(dists_all[alt_loc])
                    best_cpt = cpts_all[alt_loc]
                    best_reg = int(regs_all[alt_loc])
                    alt_n = self._pseudonormal(alt_fi, best_reg)
                    if float(np.dot(alt_n, guard_dir)) < 0.0:
                        alt_n = cand_fns[alt_loc]
                    diff_alt = p - best_cpt
                    diff_alt_n = float(np.linalg.norm(diff_alt))
                    normal = alt_n
                    sdist = (-best_dist if (diff_alt_n > 1e-8 and float(np.dot(diff_alt, alt_n)) < 0.0) else best_dist)

            closest_out[qi] = best_cpt
            normals_out[qi] = normal
            dist_out[qi] = best_dist
            sdist_out[qi] = sdist

        if single:
            return closest_out[0], normals_out[0], float(dist_out[0]), float(sdist_out[0])  # type: ignore[return-value]
        return closest_out, normals_out, dist_out, sdist_out

    def query_world(
        self,
        points_world: np.ndarray,
        T_world_obj: np.ndarray,
        *,
        proximal_dirs_world: np.ndarray | None = None,
        prev_normals_local: np.ndarray | None = None,
        side_margin_m: float = 0.030,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Query exact surface closest point & outward normal in world coordinates."""
        pts = np.asarray(points_world, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = pts.reshape(1, 3) if single else pts.reshape(-1, 3)
        R = np.asarray(T_world_obj[:3, :3], dtype=np.float64)
        t = np.asarray(T_world_obj[:3, 3], dtype=np.float64)
        pts_local = (pts_2d - t[None, :]) @ R

        app_local = None
        if proximal_dirs_world is not None:
            aw = np.asarray(proximal_dirs_world, dtype=np.float64)
            aw_2d = aw.reshape(1, 3) if single else aw.reshape(-1, 3)
            app_local = aw_2d @ R

        c_loc, n_loc, dist, sdist = self.query_local(
            pts_local,
            proximal_dirs_local=app_local,
            prev_normals_local=prev_normals_local,
            side_margin_m=side_margin_m,
        )
        c_w = c_loc @ R.T + t[None, :]
        n_w = n_loc @ R.T
        n_mag = np.linalg.norm(n_w, axis=1, keepdims=True)
        n_w = np.divide(n_w, n_mag, out=np.zeros_like(n_w), where=n_mag > 1e-12)
        if single:
            return c_w[0], n_w[0], float(dist[0]), float(sdist[0])  # type: ignore[return-value]
        return c_w, n_w, dist, sdist


def _primitive_closest_local(
    p: np.ndarray,
    gtype: int,
    size: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact (closest_pt, outward_normal, signed_dist) in a single MuJoCo geom's local frame."""
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(size[0])
        d = float(np.linalg.norm(p))
        n = (p / d) if d > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return r * n, n, d - r

    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r = float(size[0])
        hh = float(size[1])
        cz = min(hh, max(-hh, float(p[2])))
        axis_pt = np.array([0.0, 0.0, cz], dtype=np.float64)
        diff = p - axis_pt
        d = float(np.linalg.norm(diff))
        n = (diff / d) if d > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return axis_pt + r * n, n, d - r

    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r = float(size[0])
        hh = float(size[1])
        rho = math.hypot(float(p[0]), float(p[1]))
        z = float(p[2])
        dr = rho - r
        dz = abs(z) - hh
        ur = (np.array([p[0] / rho, p[1] / rho, 0.0], dtype=np.float64)
              if rho > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64))
        sz = 1.0 if z >= 0.0 else -1.0
        if dr <= 0.0 and dz <= 0.0:
            if dr >= dz:
                cpt = np.array([r * ur[0], r * ur[1], z], dtype=np.float64)
                return cpt, ur, dr
            cpt = np.array([p[0], p[1], sz * hh], dtype=np.float64)
            return cpt, np.array([0.0, 0.0, sz], dtype=np.float64), dz
        zc = min(hh, max(-hh, z))
        rhoc = min(r, rho)
        cpt = np.array([rhoc * ur[0], rhoc * ur[1], zc], dtype=np.float64)
        diff = p - cpt
        dist = float(np.linalg.norm(diff))
        if dist > 1e-12:
            n = diff / dist
        else:
            n = ur if dr >= dz else np.array([0.0, 0.0, sz], dtype=np.float64)
        return cpt, n, dist

    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        b = np.asarray(size[:3], dtype=np.float64)
        q = np.abs(p) - b
        if float(np.max(q)) <= 0.0:
            ax = int(np.argmax(q))
            s = 1.0 if p[ax] >= 0.0 else -1.0
            cpt = p.copy()
            cpt[ax] = s * b[ax]
            n = np.zeros(3, dtype=np.float64)
            n[ax] = s
            return cpt, n, float(q[ax])
        cpt = np.clip(p, -b, b)
        diff = p - cpt
        dist = float(np.linalg.norm(diff))
        if dist > 1e-12:
            n = diff / dist
        else:
            ax = int(np.argmax(q))
            n = np.zeros(3, dtype=np.float64)
            n[ax] = 1.0 if p[ax] >= 0.0 else -1.0
        return cpt, n, dist

    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        rad = np.maximum(np.asarray(size[:3], dtype=np.float64), 1e-6)
        u = p / rad
        un = float(np.linalg.norm(u))
        if un <= 1e-12:
            ax = int(np.argmin(rad))
            n = np.zeros(3, dtype=np.float64)
            n[ax] = 1.0
            return rad[ax] * n, n, -float(rad[ax])
        cpt = (u / un) * rad
        grad = cpt / (rad * rad)
        gn = float(np.linalg.norm(grad))
        n = (grad / gn) if gn > 1e-12 else (u / un)
        dist = float(np.linalg.norm(p - cpt))
        return cpt, n, (-dist if un < 1.0 else dist)

    if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
        cpt = np.array([p[0], p[1], 0.0], dtype=np.float64)
        return cpt, np.array([0.0, 0.0, 1.0], dtype=np.float64), float(p[2])

    r = max(1e-4, float(np.max(size[:3])))
    d = float(np.linalg.norm(p))
    n = (p / d) if d > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return r * n, n, d - r


class MuJoCoGeomSurfaceIndex:
    """Fallback surface index built from a body's compiled MuJoCo geoms (meshes + primitives)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        body_id: int,
        *,
        geom_ids: Sequence[int] | None = None,
        k_neighbors: int = 32,
    ) -> None:
        self.body_id = int(body_id)
        d_rest = mujoco.MjData(model)
        mujoco.mj_kinematics(model, d_rest)
        R_root = d_rest.xmat[self.body_id].reshape(3, 3)
        t_root = d_rest.xpos[self.body_id]

        if geom_ids is None:
            subtree = {self.body_id}
            for b in range(self.body_id + 1, int(model.nbody)):
                if int(model.body_parentid[b]) in subtree:
                    subtree.add(b)
            gids = [
                g for g in range(int(model.ngeom))
                if int(model.geom_bodyid[g]) in subtree
                and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
            ]
            if not gids:
                gids = [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) in subtree]
        else:
            gids = [int(g) for g in geom_ids]

        self._primitives: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._mesh_indices: list[tuple[TriangleSurfaceIndex, np.ndarray, np.ndarray]] = []
        for g in gids:
            R_g = R_root.T @ d_rest.geom_xmat[g].reshape(3, 3)
            t_g = R_root.T @ (d_rest.geom_xpos[g] - t_root)
            gtype = int(model.geom_type[g])
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(model.geom_dataid[g])
                if mid >= 0 and int(model.mesh_facenum[mid]) > 0:
                    v_adr, v_num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                    f_adr, f_num = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
                    verts = np.asarray(model.mesh_vert[v_adr:v_adr + v_num], dtype=np.float64)
                    faces = np.asarray(model.mesh_face[f_adr:f_adr + f_num], dtype=np.int64)
                    try:
                        sub_idx = TriangleSurfaceIndex(verts, faces, k_neighbors=k_neighbors)
                        self._mesh_indices.append((sub_idx, R_g, t_g))
                        continue
                    except ValueError:
                        pass
            self._primitives.append((gtype, np.asarray(model.geom_size[g], dtype=np.float64).copy(), R_g, t_g))

    def query_local(
        self,
        points_local: np.ndarray,
        *,
        proximal_dirs_local: np.ndarray | None = None,
        prev_normals_local: np.ndarray | None = None,
        side_margin_m: float = 0.030,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(points_local, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = pts.reshape(1, 3) if single else pts.reshape(-1, 3)
        n_q = len(pts_2d)

        app_2d = None if proximal_dirs_local is None else (
            np.asarray(proximal_dirs_local, dtype=np.float64).reshape(1, 3)
            if single else np.asarray(proximal_dirs_local, dtype=np.float64).reshape(-1, 3)
        )
        prev_2d = None if prev_normals_local is None else (
            np.asarray(prev_normals_local, dtype=np.float64).reshape(1, 3)
            if single else np.asarray(prev_normals_local, dtype=np.float64).reshape(-1, 3)
        )

        closest_out = np.zeros((n_q, 3), dtype=np.float64)
        normals_out = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n_q, 1))
        dist_out = np.full(n_q, np.inf, dtype=np.float64)
        sdist_out = np.full(n_q, np.inf, dtype=np.float64)

        for qi in range(n_q):
            p = pts_2d[qi]
            cands: list[tuple[float, np.ndarray, np.ndarray]] = []
            for gtype, sz, R_g, t_g in self._primitives:
                p_g = R_g.T @ (p - t_g)
                cpt_g, n_g, sd = _primitive_closest_local(p_g, gtype, sz)
                n_loc = R_g @ n_g
                nn = float(np.linalg.norm(n_loc))
                if nn > 1e-12:
                    n_loc = n_loc / nn
                cands.append((float(sd), R_g @ cpt_g + t_g, n_loc))
            for sub_idx, R_g, t_g in self._mesh_indices:
                p_g = R_g.T @ (p - t_g)
                app_g = None if app_2d is None else (R_g.T @ app_2d[qi])
                prv_g = None if prev_2d is None else (R_g.T @ prev_2d[qi])
                cpt_g, n_g, _, sd = sub_idx.query_local(
                    p_g, proximal_dirs_local=app_g, prev_normals_local=prv_g, side_margin_m=side_margin_m,
                )
                n_loc = R_g @ n_g
                nn = float(np.linalg.norm(n_loc))
                if nn > 1e-12:
                    n_loc = n_loc / nn
                cands.append((float(sd), R_g @ cpt_g + t_g, n_loc))

            if not cands:
                continue
            best_sd, best_cpt, best_n = min(cands, key=lambda item: item[0])

            # Same-side guard across composite multi-geom shells (e.g. thin wall built from boxes).
            # Exterior points (best_sd > 0) require proximal-phalanx approach confirmation to avoid
            # false opposite-side locking when wrapping around curved edges or retracting away.
            guard_dir = None
            min_cos = 0.0
            pn = None
            if prev_2d is not None and np.isfinite(prev_2d[qi]).all() and float(np.linalg.norm(prev_2d[qi])) > 1e-6:
                pn = prev_2d[qi] / float(np.linalg.norm(prev_2d[qi]))
            ad = None
            if app_2d is not None and np.isfinite(app_2d[qi]).all() and float(np.linalg.norm(app_2d[qi])) > 1e-6:
                ad = app_2d[qi] / float(np.linalg.norm(app_2d[qi]))

            if pn is not None and float(np.dot(best_n, pn)) < 0.0:
                dot_prev = float(np.dot(best_n, pn))
                if best_sd <= 0.0:
                    guard_dir, min_cos = pn, 0.10
                elif ad is not None:
                    if (
                        dot_prev < -0.25
                        and float(np.dot(best_n, ad)) < -0.25
                        and float(np.dot(pn, ad)) > 0.15
                    ):
                        guard_dir, min_cos = pn, 0.10
                elif dot_prev < -0.50 and abs(best_sd) <= 0.5 * float(side_margin_m):
                    guard_dir, min_cos = pn, 0.10
            elif pn is None and ad is not None and float(np.dot(best_n, ad)) < -0.25:
                guard_dir, min_cos = ad, 0.05

            if guard_dir is not None and side_margin_m > 0.0:
                same_side = [
                    c for c in cands
                    if abs(c[0]) <= abs(best_sd) + float(side_margin_m) and float(np.dot(c[2], guard_dir)) > min_cos
                ]
                if same_side:
                    best_sd, best_cpt, best_n = min(same_side, key=lambda item: abs(item[0]))

            closest_out[qi] = best_cpt
            normals_out[qi] = best_n
            dist_out[qi] = abs(best_sd) if np.isfinite(best_sd) else np.inf
            sdist_out[qi] = best_sd

        if single:
            return closest_out[0], normals_out[0], float(dist_out[0]), float(sdist_out[0])  # type: ignore[return-value]
        return closest_out, normals_out, dist_out, sdist_out

    def query_world(
        self,
        points_world: np.ndarray,
        T_world_obj: np.ndarray,
        *,
        proximal_dirs_world: np.ndarray | None = None,
        prev_normals_local: np.ndarray | None = None,
        side_margin_m: float = 0.030,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(points_world, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = pts.reshape(1, 3) if single else pts.reshape(-1, 3)
        R = np.asarray(T_world_obj[:3, :3], dtype=np.float64)
        t = np.asarray(T_world_obj[:3, 3], dtype=np.float64)
        pts_local = (pts_2d - t[None, :]) @ R

        app_local = None
        if proximal_dirs_world is not None:
            aw = np.asarray(proximal_dirs_world, dtype=np.float64)
            aw_2d = aw.reshape(1, 3) if single else aw.reshape(-1, 3)
            app_local = aw_2d @ R

        c_loc, n_loc, dist, sdist = self.query_local(
            pts_local,
            proximal_dirs_local=app_local,
            prev_normals_local=prev_normals_local,
            side_margin_m=side_margin_m,
        )
        c_w = c_loc @ R.T + t[None, :]
        n_w = n_loc @ R.T
        n_mag = np.linalg.norm(n_w, axis=1, keepdims=True)
        n_w = np.divide(n_w, n_mag, out=np.zeros_like(n_w), where=n_mag > 1e-12)
        if single:
            return c_w[0], n_w[0], float(dist[0]), float(sdist[0])  # type: ignore[return-value]
        return c_w, n_w, dist, sdist


# ---------------------------------------------------------------------------
# Hardware-Agnostic Model Resolution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FingerChainBinding:
    """Resolved kinematic chain, collision capsule, and pad normal for a single digit."""

    finger: str
    tip_geom_id: int
    tip_body_id: int
    tip_radius_m: float
    tip_site_id: int  # -1 if absent
    segment_body_ids: tuple[int, ...]  # Proximal -> distal physical bodies (zero-length VL skipped)
    human_segment_indices: tuple[tuple[int, int], ...]
    base_body_id: int
    digit_geom_ids: tuple[int, ...]
    pad_normal_local: np.ndarray | None = None  # Unit outward pad normal in tip_body_id local frame
    pad_normal_source: str = 'none'


@dataclass(frozen=True)
class HandKinematicModel:
    """Auto-resolved floating hand kinematic & collision descriptors from MuJoCo MjModel."""

    side: str
    root_body_id: int
    root_body_name: str
    free_jid: int
    free_qadr: int
    free_dadr: int
    joint_ids: tuple[int, ...]
    joint_names: tuple[str, ...]
    joint_qadrs: tuple[int, ...]
    joint_dadrs: tuple[int, ...]
    joint_limits: np.ndarray  # (N_j, 2)
    dof_indices: tuple[int, ...]  # [free_dadr..+5] + joint_dadrs (28 for Sharpa)
    body_ids: tuple[int, ...]
    collision_geom_ids: tuple[int, ...]
    fingers: dict[str, FingerChainBinding]
    adjacent_body_pairs: frozenset[tuple[int, int]]
    non_adj_geom_pairs: tuple[tuple[int, int, int, int, float], ...]
    # Vectorized broadphase arrays for fast O(1)-Python-overhead per-iteration culling.
    coll_geom_arr: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.zeros(0, dtype=np.int32))
    coll_rbound_arr: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.zeros(0, dtype=np.float64))
    non_adj_ga: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.zeros(0, dtype=np.int32))
    non_adj_gb: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.zeros(0, dtype=np.int32))
    non_adj_ba: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.zeros(0, dtype=np.int32))
    non_adj_bb: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.zeros(0, dtype=np.int32))
    non_adj_rsum: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.zeros(0, dtype=np.float64))


def _body_subtree(model: mujoco.MjModel, root_body_id: int) -> list[int]:
    sel = {int(root_body_id)}
    for b in range(int(root_body_id) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in sel:
            sel.add(b)
    return sorted(sel)


def _body_depth(model: mujoco.MjModel, bid: int, root_bid: int) -> int:
    depth = 0
    cur = int(bid)
    while cur > 0 and cur != int(root_bid) and depth < 64:
        cur = int(model.body_parentid[cur])
        depth += 1
    return depth


def _geom_effective_radius(model: mujoco.MjModel, gid: int) -> float:
    gtype = int(model.geom_type[gid])
    sz = model.geom_size[gid]
    if gtype in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        return max(0.002, float(sz[0]))
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        return max(0.002, float(np.min(sz[:3])))
    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return max(0.002, float(np.min(sz[:3])))
    rb = float(model.geom_rbound[gid])
    return max(0.002, min(0.015, 0.5 * rb)) if rb > 0.0 else 0.008


def _infer_body_finger(model: mujoco.MjModel, bid: int, root_bid: int) -> str | None:
    cur = int(bid)
    visited: set[int] = set()
    while cur > 0 and cur != int(root_bid) and cur not in visited:
        visited.add(cur)
        bname = _norm_token(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, cur) or '')
        for finger in ('thumb', 'index', 'ring', 'pinky', 'middle'):
            if _FINGER_PATTERNS[finger].search(bname):
                return finger
        cur = int(model.body_parentid[cur])
    return None


def _geom_centroid_in_body_local(
    model: mujoco.MjModel,
    d_rest: mujoco.MjData,
    gid: int,
    target_bid: int,
) -> np.ndarray:
    """Compute a geom's geometric centroid (mesh vertices mean if mesh, else geom_xpos) in target_bid frame."""
    R_b = d_rest.xmat[target_bid].reshape(3, 3)
    t_b = d_rest.xpos[target_bid]
    R_g = d_rest.geom_xmat[gid].reshape(3, 3)
    t_g = d_rest.geom_xpos[gid]
    if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid >= 0 and int(model.mesh_vertnum[mid]) > 0:
            v_adr = int(model.mesh_vertadr[mid])
            v_num = int(model.mesh_vertnum[mid])
            mean_v = np.mean(model.mesh_vert[v_adr:v_adr + v_num], axis=0, dtype=np.float64)
            world_c = R_g @ mean_v + t_g
            return R_b.T @ (world_c - t_b)
    return R_b.T @ (t_g - t_b)


def _infer_fingertip_pad_normal_local(
    model: mujoco.MjModel,
    d_rest: mujoco.MjData,
    tip_bid: int,
    tip_gid: int,
    finger_body_ids: Sequence[int],
    emb_surf_info: Mapping[str, Any] | None,
) -> tuple[np.ndarray | None, str]:
    """Infer unit outward finger-pad normal in ``tip_bid`` local frame (zero hardcoding).

    Priority 1: Soft elastomer / skin pad visual mesh centroid offset relative to dorsal shell
                or fingertip collision capsule (projected orthogonal to phalanx bone axis).
    Priority 2: Flexion-kinematics fallback — perturb asymmetric flexion hinge joints on this
                finger along their dominant flexion direction and read the resulting fingertip
                displacement orthogonal to the distal phalanx axis.
    """
    R_tip = d_rest.xmat[tip_bid].reshape(3, 3)
    t_tip = d_rest.xpos[tip_bid]

    # Distal phalanx bone axis in tip_bid local frame (to remove longitudinal component).
    bone_axis = R_tip.T @ (d_rest.geom_xpos[tip_gid] - t_tip)
    ba_n = float(np.linalg.norm(bone_axis))
    if ba_n > 1e-5:
        bone_axis = bone_axis / ba_n
    elif int(model.geom_type[tip_gid]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        bone_axis = R_tip.T @ d_rest.geom_xmat[tip_gid].reshape(3, 3)[:, 2]
        ba_n = float(np.linalg.norm(bone_axis))
        bone_axis = (bone_axis / ba_n) if ba_n > 1e-6 else None
    else:
        bone_axis = None

    # 1. Inspect elastomer/pad vs dorsal shell visual geoms/meshes on tip_bid.
    spec = emb_surf_info.get('spec') if isinstance(emb_surf_info, Mapping) else None
    pad_name_hints = {str(x).lower() for x in _seq_or_empty(spec.get('pad_mesh_names'))} if isinstance(spec, Mapping) else set()
    shell_name_hints = {str(x).lower() for x in _seq_or_empty(spec.get('shell_mesh_names'))} if isinstance(spec, Mapping) else set()

    pad_gids: list[int] = []
    shell_gids: list[int] = []
    for g in range(int(model.ngeom)):
        if int(model.geom_bodyid[g]) != tip_bid:
            continue
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').lower()
        mname = ''
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and int(model.geom_dataid[g]) >= 0:
            mname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])) or '').lower()
        if (
            (gname and gname in pad_name_hints)
            or (mname and mname in pad_name_hints)
            or any(tok in gname or tok in mname for tok in ('elastomer', 'tactile', 'fingerpad', '_pad', 'skin'))
        ):
            pad_gids.append(g)
        elif (
            (gname and gname in shell_name_hints)
            or (mname and mname in shell_name_hints)
            or (g != tip_gid and any(tok in gname or tok in mname for tok in ('shell', 'dp_visual', 'dorsal')))
        ):
            shell_gids.append(g)

    if pad_gids:
        c_pad = np.mean([_geom_centroid_in_body_local(model, d_rest, g, tip_bid) for g in pad_gids], axis=0)
        if shell_gids:
            c_ref = np.mean([_geom_centroid_in_body_local(model, d_rest, g, tip_bid) for g in shell_gids], axis=0)
        else:
            c_ref = _geom_centroid_in_body_local(model, d_rest, tip_gid, tip_bid)
        vec = c_pad - c_ref
        if bone_axis is not None:
            vec = vec - float(np.dot(vec, bone_axis)) * bone_axis
        vn = float(np.linalg.norm(vec))
        if vn > 4e-4:
            return (vec / vn).astype(np.float64), 'elastomer_mesh_offset'

    # 2. Pure kinematic fallback: perturb dominant flexion hinge(s) on this finger.
    fb_set = set(int(b) for b in finger_body_ids)
    tip_joints = [
        j for j in range(int(model.njnt))
        if int(model.jnt_bodyid[j]) == tip_bid and int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)
    ]
    if not tip_joints:
        tip_joints = [
            j for j in range(int(model.njnt))
            if int(model.jnt_bodyid[j]) in fb_set and int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        ]
    # Prefer joints with strongly asymmetric range (true flexion hinges rather than symmetric AA abduction).
    flex_joints: list[tuple[int, float]] = []
    for j in tip_joints:
        if not int(model.jnt_limited[j]):
            continue
        lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        if hi - lo < 0.2:
            continue
        if hi > abs(lo) + 0.15:
            flex_joints.append((j, +1.0))
        elif abs(lo) > hi + 0.15:
            flex_joints.append((j, -1.0))
    if flex_joints:
        d_pert = mujoco.MjData(model)
        d_pert.qpos[:] = d_rest.qpos
        for j, sgn in flex_joints:
            qadr = int(model.jnt_qposadr[j])
            lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
            d_pert.qpos[qadr] = float(np.clip(d_pert.qpos[qadr] + 0.08 * sgn, lo, hi))
        mujoco.mj_kinematics(model, d_pert)
        dp_w = d_pert.geom_xpos[tip_gid] - d_rest.geom_xpos[tip_gid]
        dp_loc = R_tip.T @ dp_w
        if bone_axis is not None:
            dp_loc = dp_loc - float(np.dot(dp_loc, bone_axis)) * bone_axis
        dn = float(np.linalg.norm(dp_loc))
        if dn > 1e-5:
            return (dp_loc / dn).astype(np.float64), 'flexion_kinematics'

    return None, 'none'


def _auto_find_hand_root(model: mujoco.MjModel, side: str) -> int:
    """Locate a floating hand root body in ``model`` matching ``side``."""
    free_bodies = [
        int(model.jnt_bodyid[j])
        for j in range(int(model.njnt))
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    side_pat = _SIDE_PATTERNS.get(side)
    scored: list[tuple[int, int]] = []
    for bid in free_bodies:
        sub = _body_subtree(model, bid)
        sub_jnts = [
            j for j in range(int(model.njnt))
            if int(model.jnt_bodyid[j]) in sub
            and int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        ]
        if len(sub_jnts) < 3:
            continue
        bname = _norm_token(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or '')
        score = len(sub_jnts)
        if side_pat is not None and side_pat.search(bname):
            score += 1000
        elif side in bname:
            score += 500
        scored.append((score, bid))
    if not scored:
        raise ValueError(f'No articulated floating hand body found in model for side={side!r}')
    scored.sort(key=lambda pair: -pair[0])
    return scored[0][1]


def resolve_hand_kinematic_model(
    model: mujoco.MjModel,
    side: str,
    *,
    hand_binding: Mapping[str, Any] | None = None,
    embodiment: Any | None = None,
    whole_hand_contract: Mapping[str, Any] | None = None,
) -> HandKinematicModel:
    """Resolve floating hand joints, finger chains, fingertip capsules, and collision pairs."""
    side = str(side).strip().lower()
    if hand_binding is not None and 'body_id' in hand_binding:
        root_bid = int(hand_binding['body_id'])
    elif embodiment is not None and hasattr(embodiment, 'hands') and side in embodiment.hands:
        rname = str(embodiment.hands[side]['root_body'])
        root_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rname))
        if root_bid < 0:
            root_bid = _auto_find_hand_root(model, side)
    else:
        root_bid = _auto_find_hand_root(model, side)

    root_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_bid) or f'body:{root_bid}'
    subtree = _body_subtree(model, root_bid)
    subtree_set = set(subtree)

    raw_fj = None
    if hand_binding is not None:
        raw_fj = hand_binding.get('free_jid')
        if raw_fj is None:
            raw_fj = hand_binding.get('free_id')
    if raw_fj is not None and int(raw_fj) >= 0:
        free_jid = int(raw_fj)
    else:
        free_jid = next(
            (
                j for j in range(int(model.njnt))
                if int(model.jnt_bodyid[j]) == root_bid
                and int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
            ),
            -1,
        )
    if free_jid < 0:
        raise ValueError(f'Hand root body {root_name!r} has no freejoint')
    free_qadr = int(model.jnt_qposadr[free_jid])
    free_dadr = int(model.jnt_dofadr[free_jid])

    jids_raw = hand_binding.get('jids') if hand_binding is not None else None
    if jids_raw is not None and len(jids_raw) > 0:
        jids = [int(j) for j in jids_raw]
    else:
        jids = [
            j for j in range(int(model.njnt))
            if int(model.jnt_bodyid[j]) in subtree_set
            and int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        ]
    jnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f'joint:{j}' for j in jids]
    jqadrs = [int(model.jnt_qposadr[j]) for j in jids]
    jdadrs = [int(model.jnt_dofadr[j]) for j in jids]
    limits = np.empty((len(jids), 2), dtype=np.float64)
    for k, j in enumerate(jids):
        if int(model.jnt_limited[j]):
            lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
            limits[k] = (min(lo, hi), max(lo, hi))
        else:
            limits[k] = (-math.pi, math.pi)
    dof_indices = tuple(range(free_dadr, free_dadr + 6)) + tuple(jdadrs)

    explicit_geoms = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
    coll_gids = [
        g for g in range(int(model.ngeom))
        if int(model.geom_bodyid[g]) in subtree_set
        and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]) or g in explicit_geoms)
    ]

    d_rest = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d_rest)

    emb_surfaces: dict[str, dict[str, Any]] = {}
    if embodiment is not None and hasattr(embodiment, 'resolve_surfaces'):
        try:
            resolved = embodiment.resolve_surfaces(model)
            for (s, reg), info in resolved.items():
                if str(s) == side and str(reg) in FINGERS:
                    emb_surfaces[str(reg)] = info
        except Exception:
            pass
    if not emb_surfaces and isinstance(whole_hand_contract, Mapping):
        emb_dict = whole_hand_contract.get('robot_embodiment')
        hands_d = emb_dict.get('hands') if isinstance(emb_dict, Mapping) else None
        hspec = hands_d.get(side) if isinstance(hands_d, Mapping) else None
        surfs = hspec.get('contact_surfaces') if isinstance(hspec, Mapping) else None
        if isinstance(surfs, Mapping):
            for f in FINGERS:
                s = surfs.get(f)
                if isinstance(s, Mapping) and s.get('body'):
                    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(s['body'])))
                    if bid >= 0:
                        g_ids = [
                            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(gn)))
                            for gn in _seq_or_empty(s.get('collision_geom_names'))
                        ]
                        g_ids = [g for g in g_ids if g >= 0]
                        emb_surfaces[f] = dict(body_id=bid, primary_geom_ids=g_ids)

    bodies_by_finger: dict[str, list[int]] = {f: [] for f in FINGERS}
    for b in subtree:
        if b == root_bid:
            continue
        f_lbl = _infer_body_finger(model, b, root_bid)
        if f_lbl in bodies_by_finger:
            bodies_by_finger[f_lbl].append(b)

    fingers_out: dict[str, FingerChainBinding] = {}
    for f in FINGERS:
        fbodies = sorted(bodies_by_finger[f], key=lambda b: (_body_depth(model, b, root_bid), b))
        if not fbodies and f in emb_surfaces:
            cur = int(emb_surfaces[f]['body_id'])
            chain_rev: list[int] = []
            while cur > 0 and cur != root_bid:
                chain_rev.append(cur)
                cur = int(model.body_parentid[cur])
            fbodies = list(reversed(chain_rev))
        if not fbodies:
            continue

        tip_bid = int(emb_surfaces[f]['body_id']) if f in emb_surfaces else fbodies[-1]
        tip_gid = -1
        pg_raw = emb_surfaces[f].get('primary_geom_ids') if f in emb_surfaces else None
        if pg_raw is not None and len(pg_raw) > 0:
            tip_gid = int(pg_raw[0])
        if tip_gid < 0:
            tip_cands = [g for g in coll_gids if int(model.geom_bodyid[g]) == tip_bid]
            if tip_cands:
                tip_cands.sort(key=lambda g: (
                    0 if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else (
                        1 if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_SPHERE) else 2
                    ),
                    0 if 'tip' in _norm_token(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '') else 1,
                    g,
                ))
                tip_gid = tip_cands[0]
        if tip_gid < 0:
            fg_all = [g for g in coll_gids if int(model.geom_bodyid[g]) in set(fbodies)]
            if fg_all:
                tip_gid = max(fg_all, key=lambda g: _body_depth(model, int(model.geom_bodyid[g]), root_bid))
            else:
                any_g = [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) == tip_bid]
                if not any_g:
                    continue
                tip_gid = any_g[0]

        tip_radius = _geom_effective_radius(model, tip_gid)

        tip_sid = -1
        for sid in range(int(model.nsite)):
            if int(model.site_bodyid[sid]) == tip_bid:
                sname = _norm_token(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid) or '')
                if 'tip' in sname or f in sname:
                    tip_sid = sid
                    break
        if tip_sid < 0:
            for sid in range(int(model.nsite)):
                if int(model.site_bodyid[sid]) == tip_bid:
                    tip_sid = sid
                    break

        anc: list[int] = []
        cur = tip_bid
        while cur > 0 and cur != root_bid:
            anc.append(cur)
            cur = int(model.body_parentid[cur])
        anc.reverse()

        phys_chain: list[int] = []
        for b in anc:
            if not phys_chain:
                phys_chain.append(b)
            else:
                if float(np.linalg.norm(d_rest.xpos[b] - d_rest.xpos[phys_chain[-1]])) > 1e-4:
                    phys_chain.append(b)
                else:
                    phys_chain[-1] = b
        if phys_chain and phys_chain[-1] != tip_bid:
            phys_chain.append(tip_bid)
        if len(phys_chain) > 3:
            phys_chain = phys_chain[-3:]

        hc = HUMAN_FINGER_CHAINS[f]
        if len(phys_chain) == 3:
            seg_human: tuple[tuple[int, int], ...] = (
                (hc[0], hc[1]),
                (hc[1], hc[2]),
                (hc[2], hc[3]),
            )
        elif len(phys_chain) == 2:
            seg_human = ((hc[0], hc[2]), (hc[2], hc[3]))
        else:
            seg_human = ((hc[0], hc[3]),)

        digit_gids = tuple(g for g in coll_gids if int(model.geom_bodyid[g]) in set(fbodies))
        pad_n_local, pad_n_src = _infer_fingertip_pad_normal_local(
            model, d_rest, int(tip_bid), int(tip_gid), fbodies, emb_surfaces.get(f),
        )
        fingers_out[f] = FingerChainBinding(
            finger=f,
            tip_geom_id=int(tip_gid),
            tip_body_id=int(tip_bid),
            tip_radius_m=float(tip_radius),
            tip_site_id=int(tip_sid),
            segment_body_ids=tuple(int(b) for b in phys_chain),
            human_segment_indices=seg_human,
            base_body_id=int(phys_chain[0]) if phys_chain else int(tip_bid),
            digit_geom_ids=digit_gids,
            pad_normal_local=pad_n_local,
            pad_normal_source=pad_n_src,
        )

    adj_pairs: set[tuple[int, int]] = set()
    if embodiment is not None and hasattr(embodiment, 'adjacent_rubbing_pairs'):
        try:
            for na, nb in embodiment.adjacent_rubbing_pairs(model):
                ba = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(na)))
                bb = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(nb)))
                if ba in subtree_set and bb in subtree_set:
                    adj_pairs.add((ba, bb) if ba < bb else (bb, ba))
        except Exception:
            pass
    for b in subtree:
        p = int(model.body_parentid[b])
        if p in subtree_set:
            adj_pairs.add((b, p) if b < p else (p, b))
            gp = int(model.body_parentid[p])
            if gp in subtree_set and float(np.linalg.norm(d_rest.xpos[b] - d_rest.xpos[p])) <= 1e-4:
                adj_pairs.add((b, gp) if b < gp else (gp, b))
    for f_a, f_b in zip(FINGERS[:-1], FINGERS[1:]):
        if f_a in fingers_out and f_b in fingers_out:
            ca = fingers_out[f_a].segment_body_ids
            cb = fingers_out[f_b].segment_body_ids
            for ia, ba in enumerate(ca):
                for ib, bb in enumerate(cb):
                    if abs(ia - ib) <= 1 and (ia < len(ca) - 1 or ib < len(cb) - 1):
                        adj_pairs.add((ba, bb) if ba < bb else (bb, ba))

    collides = build_collision_filter(model)
    non_adj_pairs: list[tuple[int, int, int, int, float]] = []
    for i in range(len(coll_gids)):
        ga = coll_gids[i]
        ba = int(model.geom_bodyid[ga])
        ra = float(model.geom_rbound[ga])
        for j in range(i + 1, len(coll_gids)):
            gb = coll_gids[j]
            bb = int(model.geom_bodyid[gb])
            bpair = (ba, bb) if ba < bb else (bb, ba)
            if ba == bb or bpair in adj_pairs:
                continue
            if not collides(ga, gb):
                continue
            non_adj_pairs.append((ga, gb, ba, bb, ra + float(model.geom_rbound[gb])))

    coll_arr = np.asarray(coll_gids, dtype=np.int32)
    coll_rb = model.geom_rbound[coll_arr].astype(np.float64) if len(coll_arr) else np.zeros(0, dtype=np.float64)
    if non_adj_pairs:
        na_ga = np.fromiter((p[0] for p in non_adj_pairs), dtype=np.int32, count=len(non_adj_pairs))
        na_gb = np.fromiter((p[1] for p in non_adj_pairs), dtype=np.int32, count=len(non_adj_pairs))
        na_ba = np.fromiter((p[2] for p in non_adj_pairs), dtype=np.int32, count=len(non_adj_pairs))
        na_bb = np.fromiter((p[3] for p in non_adj_pairs), dtype=np.int32, count=len(non_adj_pairs))
        na_rs = np.fromiter((p[4] for p in non_adj_pairs), dtype=np.float64, count=len(non_adj_pairs))
    else:
        na_ga = np.zeros(0, dtype=np.int32)
        na_gb = np.zeros(0, dtype=np.int32)
        na_ba = np.zeros(0, dtype=np.int32)
        na_bb = np.zeros(0, dtype=np.int32)
        na_rs = np.zeros(0, dtype=np.float64)

    return HandKinematicModel(
        side=side,
        root_body_id=int(root_bid),
        root_body_name=root_name,
        free_jid=int(free_jid),
        free_qadr=int(free_qadr),
        free_dadr=int(free_dadr),
        joint_ids=tuple(jids),
        joint_names=tuple(jnames),
        joint_qadrs=tuple(jqadrs),
        joint_dadrs=tuple(jdadrs),
        joint_limits=limits,
        dof_indices=dof_indices,
        body_ids=tuple(subtree),
        collision_geom_ids=tuple(coll_gids),
        fingers=fingers_out,
        adjacent_body_pairs=frozenset(adj_pairs),
        non_adj_geom_pairs=tuple(non_adj_pairs),
        coll_geom_arr=coll_arr,
        coll_rbound_arr=coll_rb,
        non_adj_ga=na_ga,
        non_adj_gb=na_gb,
        non_adj_ba=na_ba,
        non_adj_bb=na_bb,
        non_adj_rsum=na_rs,
    )


# ---------------------------------------------------------------------------
# Human 21-Keypoint Contact, Anatomical Frame, Bone Direction & Pinch Extraction
# ---------------------------------------------------------------------------

@dataclass
class HumanHandTargets:
    """Extracted scale-invariant geometry, contact anchors, and pinch targets for one hand."""

    side: str
    anatomical_bases: np.ndarray  # (F, 3, 3)
    wrist_rot_offset: np.ndarray  # (3, 3)
    wrist_pos_offset_local: np.ndarray  # (3,)
    wrist_target_poses: np.ndarray  # (F, 4, 4)
    contact_weights: np.ndarray  # (F, 5)
    contact_points_world: np.ndarray  # (F, 5, 3)
    contact_normals_world: np.ndarray  # (F, 5, 3)
    contact_obj_indices: np.ndarray  # (F, 5)
    contact_signed_dists_m: np.ndarray  # (F, 5)
    bone_unit_dirs: dict[str, np.ndarray]  # finger -> (F, 3, 3)
    bone_dir_valid: dict[str, np.ndarray]  # finger -> (F, 3) bool
    finger_unit_dirs: np.ndarray  # (F, 5, 3)
    finger_dir_valid: np.ndarray  # (F, 5) bool
    palm_tip_unit_dirs: np.ndarray  # (F, 5, 3)
    palm_tip_dir_valid: np.ndarray  # (F, 5) bool
    tip_pair_weights: np.ndarray  # (F, 4)
    tip_pair_human_dists_m: np.ndarray  # (F, 4)
    tip_pair_target_gap_m: np.ndarray  # (F, 4)
    hand_valid: np.ndarray  # (F,) bool


class _RetargetTimeoutError(Exception):
    """Internal cooperative timeout signal carrying exact stage and frame progress."""

    def __init__(self, stage: str, frame_idx: int | None = None) -> None:
        super().__init__(f'retarget_timeout:{stage}')
        self.stage = str(stage)
        self.frame_idx = int(frame_idx) if frame_idx is not None else None


def _is_timed_out(deadline_monotonic: float | None) -> bool:
    return deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic)


def _check_deadline(deadline_monotonic: float | None, stage: str, frame_idx: int | None = None) -> None:
    if _is_timed_out(deadline_monotonic):
        raise _RetargetTimeoutError(stage, frame_idx)


@dataclass(frozen=True)
class GeometricPointTarget:
    """Explicit 3D world-space point target on a hand body/geom/site/local point."""

    hand: str
    body_id: int
    local_point_m: np.ndarray  # (3,) in body_id local frame
    target_world_m: np.ndarray  # (F, 3)
    valid: np.ndarray  # (F,) bool
    sigma_m: float
    label: str = ''


@dataclass(frozen=True)
class GeometricSurfaceTarget:
    """Explicit contact/clearance surface target for a hand body/geom/site/local point."""

    hand: str
    body_id: int
    geom_id: int  # >=0 if referencing a collision geom on the hand, else -1
    local_point_m: np.ndarray  # (3,) in body_id local frame
    tip_radius_m: float
    object_index: int  # >=0 if referencing a dynamic object in obj_geoms_by_oi, else -1
    contact_points_world: np.ndarray  # (F, 3)
    contact_normals_world: np.ndarray  # (F, 3) unit outward normals
    weights: np.ndarray  # (F,) >= 0
    clearance_m: float = 0.0
    sigma_normal_m: float = 0.0019
    sigma_tangent_m: float = 0.0050
    label: str = ''


def make_empty_human_targets(
    side: str,
    n_f: int,
    wrist_target_poses: np.ndarray,
) -> HumanHandTargets:
    """Create a pure-geometry target container with zero synthetic 21-keypoint human priors."""
    wt = np.asarray(wrist_target_poses, dtype=np.float64)
    if wt.shape != (n_f, 4, 4):
        raise ValueError(f'wrist_target_poses must have shape ({n_f}, 4, 4), got {wt.shape}')
    return HumanHandTargets(
        side=str(side).strip().lower(),
        anatomical_bases=np.repeat(np.eye(3, dtype=np.float64)[None], n_f, axis=0),
        wrist_rot_offset=np.eye(3, dtype=np.float64),
        wrist_pos_offset_local=np.zeros(3, dtype=np.float64),
        wrist_target_poses=wt.copy(),
        contact_weights=np.zeros((n_f, 5), dtype=np.float64),
        contact_points_world=np.zeros((n_f, 5, 3), dtype=np.float64),
        contact_normals_world=np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n_f, 5, 1)),
        contact_obj_indices=np.full((n_f, 5), -1, dtype=np.int64),
        contact_signed_dists_m=np.full((n_f, 5), np.inf, dtype=np.float64),
        bone_unit_dirs={f: np.zeros((n_f, 3, 3), dtype=np.float64) for f in FINGERS},
        bone_dir_valid={f: np.zeros((n_f, 3), dtype=bool) for f in FINGERS},
        finger_unit_dirs=np.zeros((n_f, 5, 3), dtype=np.float64),
        finger_dir_valid=np.zeros((n_f, 5), dtype=bool),
        palm_tip_unit_dirs=np.zeros((n_f, 5, 3), dtype=np.float64),
        palm_tip_dir_valid=np.zeros((n_f, 5), dtype=bool),
        tip_pair_weights=np.zeros((n_f, 4), dtype=np.float64),
        tip_pair_human_dists_m=np.full((n_f, 4), np.inf, dtype=np.float64),
        tip_pair_target_gap_m=np.zeros((n_f, 4), dtype=np.float64),
        hand_valid=np.zeros(n_f, dtype=bool),
    )


def _compute_anatomical_basis(pts_21: np.ndarray, side: str) -> np.ndarray | None:
    """Build right-handed anatomical palm basis consistent with ``egodex_sharpa.geometry``."""
    p = np.asarray(pts_21, dtype=np.float64)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        return None
    x = p[9] - p[0]
    lat = p[17] - p[5]
    nx = float(np.linalg.norm(x))
    nl = float(np.linalg.norm(lat))
    if nx < 1e-6 or nl < 1e-6:
        return None
    x = x / nx
    lat = lat / nl
    z = np.cross(x, lat)
    nz = float(np.linalg.norm(z))
    if nz < 1e-6:
        return None
    z = z / nz
    y = np.cross(z, x)
    ny = float(np.linalg.norm(y))
    if ny < 1e-6:
        return None
    y = y / ny
    basis = np.column_stack((-z, y, x))
    if side == 'right':
        basis[:, :2] *= -1.0
    return basis


def _fingertip_proximal_dirs(pts_21: np.ndarray) -> np.ndarray:
    """Compute unit vectors pointing from each fingertip back toward its proximal phalanges (DIP/PIP).

    Used as a geometric side-reference vector to disambiguate opposite faces on thin-walled shells.
    """
    dirs = np.zeros((5, 3), dtype=np.float64)
    for fi, f in enumerate(FINGERS):
        tip = HUMAN_TIP_INDICES[f]
        dip = tip - 1
        pip = tip - 2
        v1 = pts_21[dip] - pts_21[tip]
        v2 = pts_21[pip] - pts_21[tip]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        acc = np.zeros(3, dtype=np.float64)
        if n1 > 1e-6:
            acc += 0.65 * (v1 / n1)
        if n2 > 1e-6:
            acc += 0.35 * (v2 / n2)
        an = float(np.linalg.norm(acc))
        if an > 1e-6:
            dirs[fi] = acc / an
    return dirs


def _build_semantic_contact_gate(
    semantic_phases: Mapping[str, Any] | None,
    side: str,
    object_ids: Sequence[str] | None,
    n_f: int,
    source_frames: np.ndarray | None,
    timestamps: np.ndarray | None,
) -> np.ndarray | None:
    """Build optional (F, O) soft contact-attraction gate from VIDEO_SEMANTIC_SPEC / phase contract.

    Returns True where contact attraction is allowed and False where the semantic phase explicitly
    declares that ``side`` is NOT interacting with object ``oi`` (e.g. free approach/retract).
    Non-penetration collision barriers ALWAYS remain active regardless of this gate.
    """
    if not isinstance(semantic_phases, Mapping) or not object_ids or n_f <= 0:
        return None
    entities = semantic_phases.get('entities')
    if not isinstance(entities, Mapping):
        return None
    n_o = len(object_ids)
    gate = np.ones((n_f, n_o), dtype=bool)
    frames_arr = np.arange(n_f, dtype=np.int64) if source_frames is None else np.asarray(source_frames, dtype=np.int64).ravel()
    times_arr = None if timestamps is None else np.asarray(timestamps, dtype=np.float64).ravel()

    any_declared = False
    for oi, oid in enumerate(object_ids):
        espec = entities.get(str(oid))
        if isinstance(espec, Mapping):
            phases = espec.get('phases')
        elif isinstance(espec, Sequence) and not isinstance(espec, (str, bytes)):
            phases = espec
        else:
            continue
        if not isinstance(phases, Sequence) or isinstance(phases, (str, bytes)) or not len(phases):
            continue
        any_declared = True
        covered = np.zeros(n_f, dtype=bool)
        allowed = np.zeros(n_f, dtype=bool)
        for pi, ph in enumerate(phases):
            if not isinstance(ph, Mapping):
                continue
            last = (pi == len(phases) - 1)
            mask = np.zeros(n_f, dtype=bool)
            sf = ph.get('source_frames')
            rt = ph.get('reference_times_s')
            if isinstance(sf, Sequence) and len(sf) == 2 and len(frames_arr) == n_f:
                lo_f, hi_f = int(sf[0]), int(sf[1])
                mask = (frames_arr >= lo_f) & ((frames_arr <= hi_f) if last else (frames_arr < hi_f))
            elif isinstance(rt, Sequence) and len(rt) == 2 and times_arr is not None and len(times_arr) == n_f:
                lo_t, hi_t = float(rt[0]), float(rt[1])
                mask = (times_arr >= lo_t - 1e-6) & ((times_arr <= hi_t + 1e-6) if last else (times_arr < hi_t - 1e-6))
            if not np.any(mask):
                continue
            covered |= mask
            interactions = _seq_or_empty(ph.get('hand_interactions'))
            hand_active = any(
                isinstance(hi, Mapping) and str(hi.get('hand', '')).strip().lower() == side
                for hi in interactions
            )
            if hand_active:
                allowed |= mask
        # Where explicit phase coverage exists and this hand is NOT interacting, block pre-contact suction.
        gate[covered & (~allowed), oi] = False

    return gate if any_declared else None


def extract_human_contact_and_pose_targets(
    keypoints: np.ndarray,
    side: str,
    object_poses: np.ndarray | None = None,
    object_surfaces: Sequence[TriangleSurfaceIndex | MuJoCoGeomSurfaceIndex | None] | None = None,
    *,
    object_valid: np.ndarray | None = None,
    init_wrists: np.ndarray | None = None,
    hand_valid: np.ndarray | None = None,
    semantic_phases: Mapping[str, Any] | None = None,
    object_ids: Sequence[str] | None = None,
    source_frames: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    tip_radii_m: Sequence[float] | None = None,
    initial_contact_history: Mapping[str, Any] | None = None,
    global_sample_indices: Sequence[int] | np.ndarray | None = None,
    enable_startup_guard: bool = True,
    deadline_monotonic: float | None = None,
    config: ContactRetargetConfig | None = None,
) -> HumanHandTargets:
    """Extract wrist frame priors, thin-wall side-consistent contact anchors, bone unit vectors, and pinch targets."""
    cfg = config or ContactRetargetConfig()
    side = str(side).strip().lower()
    kp = np.asarray(keypoints, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[1:] != (21, 3):
        raise ValueError(f'keypoints must have shape (F, 21, 3), got {kp.shape}')
    n_f = int(kp.shape[0])

    if hand_valid is None:
        h_valid = np.isfinite(kp).all(axis=(1, 2))
    else:
        hv = np.asarray(hand_valid, dtype=bool)
        if hv.ndim == 2 and hv.shape == (n_f, 21):
            h_valid = hv.all(axis=1) & np.isfinite(kp).all(axis=(1, 2))
        else:
            h_valid = hv.reshape(n_f) & np.isfinite(kp).all(axis=(1, 2))

    # 1. Anatomical palm basis per frame + automatic constant-offset calibration against init_wrists.
    bases = np.repeat(np.eye(3, dtype=np.float64)[None], n_f, axis=0)
    basis_ok = np.zeros(n_f, dtype=bool)
    for t in range(n_f):
        if not h_valid[t]:
            continue
        b = _compute_anatomical_basis(kp[t], side)
        if b is not None:
            bases[t] = b
            basis_ok[t] = True

    good_idx = np.flatnonzero(basis_ok)
    if len(good_idx) > 0:
        first_g = int(good_idx[0])
        bases[:first_g] = bases[first_g]
        last_g = first_g
        for t in range(first_g + 1, n_f):
            if basis_ok[t]:
                last_g = t
            else:
                bases[t] = bases[last_g]

    rot_offset = np.eye(3, dtype=np.float64)
    pos_offset_local = np.zeros(3, dtype=np.float64)
    if init_wrists is not None:
        iw = np.asarray(init_wrists, dtype=np.float64)
        if iw.shape != (n_f, 4, 4):
            raise ValueError(f'init_wrists must have shape ({n_f}, 4, 4), got {iw.shape}')
        rot_samples: list[np.ndarray] = []
        pos_samples: list[np.ndarray] = []
        for t in range(n_f):
            if basis_ok[t] and np.isfinite(iw[t]).all():
                R_init = _project_so3(iw[t, :3, :3])
                rot_samples.append(bases[t].T @ R_init)
                pos_samples.append(bases[t].T @ (iw[t, :3, 3] - kp[t, 0]))
        if rot_samples:
            rot_offset = _mean_rotation(rot_samples)
        if pos_samples:
            med_pos = np.median(np.asarray(pos_samples, dtype=np.float64), axis=0)
            norm_p = float(np.linalg.norm(med_pos))
            if norm_p > 0.08:
                med_pos = med_pos * (0.08 / norm_p)
            pos_offset_local = med_pos

    wrist_targets = np.repeat(np.eye(4, dtype=np.float64)[None], n_f, axis=0)
    for t in range(n_f):
        if basis_ok[t]:
            wrist_targets[t, :3, :3] = _project_so3(bases[t] @ rot_offset)
            wrist_targets[t, :3, 3] = kp[t, 0] + bases[t] @ pos_offset_local
        elif init_wrists is not None and np.isfinite(init_wrists[t]).all():
            wrist_targets[t] = init_wrists[t]
        elif t > 0:
            wrist_targets[t] = wrist_targets[t - 1]

    # 2. Contact anchors on dynamic object surfaces with thin-wall anti-flip & temporal side continuity.
    n_o = 0 if object_poses is None else int(np.asarray(object_poses).shape[1])
    obj_p = None if (object_poses is None or n_o == 0) else np.asarray(object_poses, dtype=np.float64)
    obj_v = None if object_valid is None else np.asarray(object_valid, dtype=bool)
    surfs = list(object_surfaces) if object_surfaces is not None else []

    contact_weights = np.zeros((n_f, 5), dtype=np.float64)
    contact_points = np.zeros((n_f, 5, 3), dtype=np.float64)
    contact_normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n_f, 5, 1))
    contact_obj_idx = np.full((n_f, 5), -1, dtype=np.int64)
    contact_signed_dists = np.full((n_f, 5), np.inf, dtype=np.float64)

    tip_indices = np.array([HUMAN_TIP_INDICES[f] for f in FINGERS], dtype=np.int64)
    # Track per-finger previous object-local contact normal for cross-frame thin-wall continuity.
    prev_contact_oi = np.full(5, -1, dtype=np.int64)
    prev_contact_n_local = np.full((5, 3), np.nan, dtype=np.float64)
    prev_contact_w = np.zeros(5, dtype=np.float64)

    # Seed contact history from verified checkpoint observations when supplied (never zeroed blindly).
    if isinstance(initial_contact_history, Mapping):
        oid_to_idx = {str(oid): idx for idx, oid in enumerate(_seq_or_empty(object_ids))}
        hand_hist = initial_contact_history.get(side, initial_contact_history)
        if isinstance(hand_hist, Mapping):
            for fi, fname in enumerate(FINGERS):
                entry = hand_hist.get(fname)
                if not isinstance(entry, Mapping):
                    continue
                if not bool(entry.get('valid', False)):
                    continue
                oi_raw = entry.get('object_index')
                if oi_raw is None:
                    ent_key = entry.get('entity', entry.get('object_id'))
                    if ent_key is not None and str(ent_key) in oid_to_idx:
                        oi_raw = oid_to_idx[str(ent_key)]
                if oi_raw is None:
                    continue
                oi_val = int(oi_raw)
                n_raw = entry.get('normal_local')
                w_raw = float(entry.get('weight', 0.0))
                if n_raw is None or not math.isfinite(w_raw) or w_raw <= 0.0:
                    continue
                n_arr = np.asarray(n_raw, dtype=np.float64).reshape(3)
                n_norm = float(np.linalg.norm(n_arr))
                if oi_val >= 0 and np.isfinite(n_arr).all() and n_norm > 1e-6:
                    prev_contact_oi[fi] = oi_val
                    prev_contact_n_local[fi] = n_arr / n_norm
                    prev_contact_w[fi] = w_raw

    gsi_arr: np.ndarray | None = None
    if global_sample_indices is not None:
        gsi_arr = np.asarray(global_sample_indices, dtype=np.int64).reshape(-1)
        if len(gsi_arr) != n_f:
            raise ValueError(f'global_sample_indices must have length {n_f}, got {len(gsi_arr)}')

    # Optional semantic phase contact-attraction gate (never relaxes non-penetration barriers).
    sem_gate = _build_semantic_contact_gate(
        semantic_phases, side, object_ids, n_f, source_frames, timestamps,
    )

    if obj_p is not None and n_o > 0 and len(surfs) >= n_o:
        for t in range(n_f):
            _check_deadline(deadline_monotonic, 'target_extraction', t)
            if not h_valid[t]:
                prev_contact_w[:] = 0.0
                continue
            tips_w = kp[t, tip_indices]  # (5, 3)
            proximal_w = _fingertip_proximal_dirs(kp[t])  # (5, 3)
            if gsi_arr is not None:
                in_startup = bool(enable_startup_guard and int(gsi_arr[t]) < int(cfg.startup_frames))
            else:
                in_startup = bool(enable_startup_guard and t < int(cfg.startup_frames))
            d_hi_t = (
                min(cfg.contact_d_hi_m, cfg.startup_contact_d_hi_m)
                if in_startup else cfg.contact_d_hi_m
            )

            best_n_local_t = np.full((5, 3), np.nan, dtype=np.float64)
            for oi in range(n_o):
                surf = surfs[oi]
                if surf is None:
                    continue
                if obj_v is not None and not bool(obj_v[t, oi]):
                    continue
                if sem_gate is not None and oi < sem_gate.shape[1] and not bool(sem_gate[t, oi]):
                    continue
                T_wo = obj_p[t, oi]
                if not np.isfinite(T_wo).all():
                    continue
                # Supply previous object-local normal only for fingers actively contacting this same object.
                prev_n_for_oi = np.full((5, 3), np.nan, dtype=np.float64)
                for fi in range(5):
                    if prev_contact_oi[fi] == oi and prev_contact_w[fi] > 0.25 and np.isfinite(prev_contact_n_local[fi]).all():
                        prev_n_for_oi[fi] = prev_contact_n_local[fi]

                c_w, n_w, _, sd_arr = surf.query_world(
                    tips_w,
                    T_wo,
                    proximal_dirs_world=proximal_w,
                    prev_normals_local=prev_n_for_oi,
                    side_margin_m=cfg.thin_wall_side_margin_m,
                )
                R_wo = T_wo[:3, :3]
                for fi in range(5):
                    sd = float(sd_arr[fi])
                    if sd < contact_signed_dists[t, fi]:
                        contact_signed_dists[t, fi] = sd
                        contact_points[t, fi] = c_w[fi]
                        contact_normals[t, fi] = n_w[fi]
                        contact_obj_idx[t, fi] = oi
                        best_n_local_t[fi] = R_wo.T @ n_w[fi]

            for fi in range(5):
                sd = float(contact_signed_dists[t, fi])
                if np.isfinite(sd):
                    d_eff = max(0.0, sd)
                    wc = _smoothstep(d_hi_t, cfg.contact_d_lo_m, d_eff)
                    # Multi-object occlusion attenuation: if another dynamic object physically
                    # occupies the desired fingertip center (p_surf + r_tip * n_surf), smoothly
                    # attenuate contact suction so the solver never jams a digit into a 2-object vise.
                    oi_best = int(contact_obj_idx[t, fi])
                    if wc > 1e-4 and n_o >= 2 and oi_best >= 0:
                        r_probe = (
                            float(tip_radii_m[fi])
                            if (tip_radii_m is not None and fi < len(tip_radii_m) and float(tip_radii_m[fi]) > 1e-4)
                            else 0.008
                        )
                        p_des = contact_points[t, fi] + r_probe * contact_normals[t, fi]
                        min_other_sd = np.inf
                        for oj in range(n_o):
                            if oj == oi_best:
                                continue
                            surf_j = surfs[oj]
                            if surf_j is None:
                                continue
                            if obj_v is not None and not bool(obj_v[t, oj]):
                                continue
                            T_woj = obj_p[t, oj]
                            if not np.isfinite(T_woj).all():
                                continue
                            _, _, _, sd_j = surf_j.query_world(p_des, T_woj, side_margin_m=0.0)
                            if np.isfinite(sd_j) and float(sd_j) < min_other_sd:
                                min_other_sd = float(sd_j)
                        if np.isfinite(min_other_sd) and min_other_sd < 1.25 * r_probe:
                            wc *= _smoothstep(0.5 * r_probe, 1.25 * r_probe, min_other_sd)
                    contact_weights[t, fi] = wc
                    if wc > 0.25 and contact_obj_idx[t, fi] >= 0 and np.isfinite(best_n_local_t[fi]).all():
                        prev_contact_oi[fi] = int(contact_obj_idx[t, fi])
                        prev_contact_n_local[fi] = best_n_local_t[fi]
                        prev_contact_w[fi] = wc
                    elif wc < 0.05:
                        prev_contact_oi[fi] = -1
                        prev_contact_n_local[fi] = np.nan
                        prev_contact_w[fi] = 0.0

    # 3. Scale-invariant bone unit direction vectors.
    bone_dirs: dict[str, np.ndarray] = {f: np.zeros((n_f, 3, 3), dtype=np.float64) for f in FINGERS}
    bone_valid: dict[str, np.ndarray] = {f: np.zeros((n_f, 3), dtype=bool) for f in FINGERS}
    finger_dirs = np.zeros((n_f, 5, 3), dtype=np.float64)
    finger_valid = np.zeros((n_f, 5), dtype=bool)
    palm_tip_dirs = np.zeros((n_f, 5, 3), dtype=np.float64)
    palm_tip_valid = np.zeros((n_f, 5), dtype=bool)

    for t in range(n_f):
        if not h_valid[t]:
            continue
        palm_c = 0.25 * (kp[t, 5] + kp[t, 9] + kp[t, 13] + kp[t, 17])
        for fi, f in enumerate(FINGERS):
            hc = HUMAN_FINGER_CHAINS[f]
            for si in range(3):
                vec = kp[t, hc[si + 1]] - kp[t, hc[si]]
                ln = float(np.linalg.norm(vec))
                if ln > 1e-5:
                    bone_dirs[f][t, si] = vec / ln
                    bone_valid[f][t, si] = True
            fvec = kp[t, hc[3]] - kp[t, hc[0]]
            fln = float(np.linalg.norm(fvec))
            if fln > 1e-5:
                finger_dirs[t, fi] = fvec / fln
                finger_valid[t, fi] = True
            pvec = kp[t, hc[3]] - palm_c
            pln = float(np.linalg.norm(pvec))
            if pln > 1e-5:
                palm_tip_dirs[t, fi] = pvec / pln
                palm_tip_valid[t, fi] = True

    # 4. Real inter-digit fingertip-pair gaps (thumb tip <-> 4 fingertips).
    tip_pair_weights = np.zeros((n_f, 4), dtype=np.float64)
    tip_pair_human_dists = np.full((n_f, 4), np.inf, dtype=np.float64)
    tip_pair_target_gaps = np.zeros((n_f, 4), dtype=np.float64)
    human_r_sum = 2.0 * float(cfg.human_finger_radius_m)

    for t in range(n_f):
        if not h_valid[t]:
            continue
        p_th = kp[t, 4]
        for pi, partner in enumerate(TIP_PAIR_PARTNERS):
            p_other = kp[t, HUMAN_TIP_INDICES[partner]]
            d_h = float(np.linalg.norm(p_other - p_th))
            tip_pair_human_dists[t, pi] = d_h
            tip_pair_weights[t, pi] = _smoothstep(cfg.tip_pair_d_hi_m, cfg.tip_pair_d_lo_m, d_h)
            tip_pair_target_gaps[t, pi] = max(float(cfg.tip_pair_min_gap_m), d_h - human_r_sum)

    return HumanHandTargets(
        side=side,
        anatomical_bases=bases,
        wrist_rot_offset=rot_offset,
        wrist_pos_offset_local=pos_offset_local,
        wrist_target_poses=wrist_targets,
        contact_weights=contact_weights,
        contact_points_world=contact_points,
        contact_normals_world=contact_normals,
        contact_obj_indices=contact_obj_idx,
        contact_signed_dists_m=contact_signed_dists,
        bone_unit_dirs=bone_dirs,
        bone_dir_valid=bone_valid,
        finger_unit_dirs=finger_dirs,
        finger_dir_valid=finger_valid,
        palm_tip_unit_dirs=palm_tip_dirs,
        palm_tip_dir_valid=palm_tip_valid,
        tip_pair_weights=tip_pair_weights,
        tip_pair_human_dists_m=tip_pair_human_dists,
        tip_pair_target_gap_m=tip_pair_target_gaps,
        hand_valid=h_valid,
    )


# ---------------------------------------------------------------------------
# Fast Box-Constrained Damped Gauss-Newton / LM Step Solver
# ---------------------------------------------------------------------------

def _solve_box_lm_step(
    J: np.ndarray,
    r: np.ndarray,
    damp_diag: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> np.ndarray:
    """Solve ``min 0.5 ||J dx - r||^2 + 0.5 sum_i damp_i dx_i^2`` s.t. ``lb <= dx <= ub``."""
    n = int(J.shape[1])
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    H = J.T @ J
    g = J.T @ r
    H_d = H + np.diag(np.maximum(damp_diag, 1e-12))

    # Fast path 1: unconstrained solve lies strictly within box.
    try:
        dx = np.linalg.solve(H_d, g)
        if np.isfinite(dx).all() and np.all(dx >= lb - 1e-12) and np.all(dx <= ub + 1e-12):
            return np.clip(dx, lb, ub)
    except np.linalg.LinAlgError:
        pass

    # Fast path 2: lightweight active-set projection (2-4 sub-solves, ~0.04 ms for 28-DoF).
    dx_cand = np.zeros(n, dtype=np.float64)
    try:
        dx_unc = np.linalg.solve(H_d, g)
        if np.isfinite(dx_unc).all():
            dx_cand = np.clip(dx_unc, lb, ub)
    except np.linalg.LinAlgError:
        pass

    active_lo = dx_cand <= lb + 1e-12
    active_hi = dx_cand >= ub - 1e-12
    for _ in range(4):
        fixed = active_lo | active_hi
        free = np.flatnonzero(~fixed)
        if len(free) == 0:
            break
        dx_try = dx_cand.copy()
        dx_try[active_lo] = lb[active_lo]
        dx_try[active_hi] = ub[active_hi]
        rhs = g[free] - H_d[np.ix_(free, np.flatnonzero(fixed))] @ dx_try[fixed] if np.any(fixed) else g[free]
        try:
            sol_f = np.linalg.solve(H_d[np.ix_(free, free)], rhs)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(sol_f).all():
            break
        dx_try[free] = sol_f
        over_lo = dx_try < lb - 1e-10
        over_hi = dx_try > ub + 1e-10
        if not (np.any(over_lo) or np.any(over_hi)):
            grad = H_d @ dx_try - g
            release_lo = active_lo & (grad < -1e-9)
            release_hi = active_hi & (grad > 1e-9)
            if not (np.any(release_lo) or np.any(release_hi)):
                return np.clip(dx_try, lb, ub)
            active_lo = active_lo & (~release_lo)
            active_hi = active_hi & (~release_hi)
            dx_cand = np.clip(dx_try, lb, ub)
        else:
            dx_cand = np.clip(dx_try, lb, ub)
            active_lo = dx_cand <= lb + 1e-12
            active_hi = dx_cand >= ub - 1e-12

    J_aug = np.vstack((J, np.diag(np.sqrt(np.maximum(damp_diag, 1e-12)))))
    r_aug = np.concatenate((r, np.zeros(n, dtype=np.float64)))
    try:
        res = lsq_linear(J_aug, r_aug, bounds=(lb, ub), method='bvls' if n <= 64 else 'trf', tol=1e-8, max_iter=120)
        if np.isfinite(res.x).all():
            return np.clip(np.asarray(res.x, dtype=np.float64), lb, ub)
    except Exception:
        pass
    return np.clip(dx_cand, lb, ub)


# ---------------------------------------------------------------------------
# Single-Hand and Bimanual 28-DoF LM Retargeting Solvers
# ---------------------------------------------------------------------------

@dataclass
class Retarget28DoFResult:
    """White-box output of 28-DoF object- and contact-aware retargeting."""

    wrists: np.ndarray  # (F, H, 4, 4)
    q: np.ndarray  # (F, sum(N_j))
    hand_sides: tuple[str, ...]
    joint_names: tuple[str, ...]
    per_frame_diagnostics: list[dict[str, Any]]
    summary: dict[str, Any]
    targets_by_hand: dict[str, HumanHandTargets] = field(default_factory=dict)
    timed_out: bool = False


def _scene_geom_sets(
    model: mujoco.MjModel,
    hand_models: Sequence[HandKinematicModel],
    obj_body_ids: Sequence[int],
    static_geom_ids: Sequence[int] | None = None,
    *,
    extra_excluded_bodies: set[int] | None = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict[int, int], list[int]]:
    """Classify dynamic object geoms (by object index) and static environment geoms without mutating model."""
    hand_bodies = {b for hm in hand_models for b in hm.body_ids}
    if extra_excluded_bodies:
        hand_bodies |= set(extra_excluded_bodies)
    obj_geom_to_oi: dict[int, int] = {}
    obj_geoms_by_oi: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    obj_bodies: set[int] = set()
    explicit = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
    collidable = [
        g for g in range(int(model.ngeom))
        if int(model.geom_contype[g]) or int(model.geom_conaffinity[g]) or g in explicit
    ]
    for oi, obid in enumerate(obj_body_ids):
        if obid < 0:
            obj_geoms_by_oi[oi] = (_EMPTY_I32, _EMPTY_F64)
            continue
        sub = set(_body_subtree(model, obid))
        obj_bodies.update(sub)
        glist = [g for g in collidable if int(model.geom_bodyid[g]) in sub]
        g_arr = np.asarray(glist, dtype=np.int32)
        rb_arr = model.geom_rbound[g_arr].astype(np.float64) if len(g_arr) else _EMPTY_F64
        obj_geoms_by_oi[oi] = (g_arr, rb_arr)
        for g in glist:
            obj_geom_to_oi[g] = oi

    if static_geom_ids is not None:
        static_list = [int(g) for g in static_geom_ids]
    else:
        claimed = hand_bodies | obj_bodies
        # Include ALL collidable non-hand, non-tracked-object, non-mocap scene geoms (both static world
        # geometry AND passive articulated scene bodies such as doors/drawers/hinged lids).
        static_list = [
            g for g in collidable
            if int(model.geom_bodyid[g]) not in claimed
            and int(model.body_mocapid[int(model.geom_bodyid[g])]) < 0
        ]
    return obj_geoms_by_oi, obj_geom_to_oi, static_list


def _set_objects_in_data(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_free_qadrs: Sequence[int],
    obj_poses_t: np.ndarray | None,
    obj_valid_t: np.ndarray | None = None,
    *,
    passive_joint_qadrs: Sequence[int] | None = None,
    passive_joint_positions_t: np.ndarray | None = None,
) -> None:
    if obj_poses_t is not None and len(obj_free_qadrs) > 0:
        for oi, qadr in enumerate(obj_free_qadrs):
            if qadr < 0 or oi >= len(obj_poses_t):
                continue
            if obj_valid_t is not None and not bool(obj_valid_t[oi]):
                continue
            pose = obj_poses_t[oi]
            if np.isfinite(pose).all():
                _set_free_qpos(data, qadr, pose)
    if passive_joint_qadrs and passive_joint_positions_t is not None:
        for pi, qadr in enumerate(passive_joint_qadrs):
            if 0 <= int(qadr) < int(model.nq) and pi < len(passive_joint_positions_t):
                qv = float(passive_joint_positions_t[pi])
                if math.isfinite(qv):
                    data.qpos[int(qadr)] = qv


def _coacd_tip_witness(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tip_gid: int,
    obj_gids_arr: np.ndarray,
    obj_rbounds_arr: np.ndarray,
    *,
    cutoff_m: float,
    ft_buf: np.ndarray,
) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Query exact MuJoCo CoACD signed distance & witness points between fingertip capsule and object geoms.

    Returns ``(best_signed_dist_m, normal_obj_to_tip, pt_on_tip, pt_on_obj)``.
    """
    if len(obj_gids_arr) == 0:
        return np.inf, None, None, None
    gpos = data.geom_xpos
    xt = gpos[tip_gid]
    rt = float(model.geom_rbound[tip_gid])
    diff = gpos[obj_gids_arr] - xt[None, :]
    rsum = rt + obj_rbounds_arr + cutoff_m
    cand_idx = np.flatnonzero(np.einsum('ij,ij->i', diff, diff) <= rsum * rsum)
    if len(cand_idx) == 0:
        return np.inf, None, None, None

    best_dist = np.inf
    best_pt_tip = None
    best_pt_obj = None
    best_og = -1
    for ci_o in cand_idx:
        og = int(obj_gids_arr[ci_o])
        ft_buf.fill(0.0)
        d_val = float(mujoco.mj_geomDistance(model, data, tip_gid, og, cutoff_m, ft_buf))
        if not np.isfinite(d_val) or d_val >= cutoff_m:
            continue
        if d_val < best_dist:
            best_dist = d_val
            best_pt_tip = ft_buf[:3].copy()
            best_pt_obj = ft_buf[3:6].copy()
            best_og = og

    if best_pt_tip is None or best_pt_obj is None:
        return np.inf, None, None, None

    # Compute outward normal pointing from object toward fingertip.
    vec = best_pt_tip - best_pt_obj
    vn = float(np.linalg.norm(vec))
    normal = None
    if abs(best_dist) > 1e-8 and vn > 1e-10:
        normal = (vec / vn) if best_dist >= 0.0 else (-vec / vn)
    else:
        # Flush contact (dist ~= 0): read exact contact frame from data.contact if present.
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == best_og and g2 == tip_gid:
                fn = np.asarray(c.frame[:3], dtype=np.float64)
                fnn = float(np.linalg.norm(fn))
                if fnn > 1e-9:
                    normal = fn / fnn
                    break
            elif g1 == tip_gid and g2 == best_og:
                fn = -np.asarray(c.frame[:3], dtype=np.float64)
                fnn = float(np.linalg.norm(fn))
                if fnn > 1e-9:
                    normal = fn / fnn
                    break
    return best_dist, normal, best_pt_tip, best_pt_obj


def _append_hand_residuals(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: HandKinematicModel,
    targets: HumanHandTargets,
    frame_idx: int,
    *,
    dof_col_offset: int,
    total_dofs: int,
    cfg: ContactRetargetConfig,
    obj_geoms_by_oi: Mapping[int, tuple[np.ndarray, np.ndarray]],
    obj_geom_to_oi: Mapping[int, int],
    static_geom_ids: Sequence[int],
    static_geom_set: set[int],
    q_ref_t: np.ndarray | None,
    prev_wrist: np.ndarray | None,
    prev_q: np.ndarray | None,
    smooth_wrist: np.ndarray | None,
    smooth_q: np.ndarray | None,
    dt_scale: float,
    need_jac: bool,
    rows_J: list[np.ndarray],
    rows_r: list[np.ndarray],
    jacp_buf: np.ndarray,
    jacr_buf: np.ndarray,
    ft_buf: np.ndarray,
    collides: Any,
    is_t0: bool,
    pen_boost: float = 1.0,
    smooth_relax: float = 1.0,
    pose_relax: float = 1.0,
    suppressed_contact_fingers: frozenset[str] | None = None,
    point_targets: Sequence[GeometricPointTarget] | None = None,
    surface_targets: Sequence[GeometricSurfaceTarget] | None = None,
    fixed_obstacle_geoms: set[int] | None = None,
    fixed_obstacle_arr: tuple[np.ndarray, np.ndarray] | None = None,
    table_z_m: float | None = None,
    arm_reach_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble all residual blocks (contact, pad orientation, bone dir, pinch, JLAP, barriers, smoothness)."""
    n_h_dof = len(hm.dof_indices)
    dof_idx = list(hm.dof_indices)
    c0, c1 = dof_col_offset, dof_col_offset + n_h_dof

    def _pad_J(J_local: np.ndarray) -> np.ndarray:
        if dof_col_offset == 0 and n_h_dof == total_dofs:
            return J_local
        out = np.zeros((J_local.shape[0], total_dofs), dtype=np.float64)
        out[:, c0:c1] = J_local
        return out

    def _jac_point(pt: np.ndarray, bid: int) -> np.ndarray:
        jacp_buf.fill(0.0)
        mujoco.mj_jac(model, data, jacp_buf, None, pt, int(bid))
        return jacp_buf[:, dof_idx].copy()

    def _jac_geom(gid: int) -> np.ndarray:
        jacp_buf.fill(0.0)
        mujoco.mj_jacGeom(model, data, jacp_buf, None, int(gid))
        return jacp_buf[:, dof_idx].copy()

    def _jac_body(bid: int) -> np.ndarray:
        jacp_buf.fill(0.0)
        mujoco.mj_jacBody(model, data, jacp_buf, None, int(bid))
        return jacp_buf[:, dof_idx].copy()

    def _jac_body_rot(bid: int) -> np.ndarray:
        jacr_buf.fill(0.0)
        mujoco.mj_jacBody(model, data, None, jacr_buf, int(bid))
        return jacr_buf[:, dof_idx].copy()

    hand_geom_set = set(hm.collision_geom_ids)
    cur_wrist = _pose_from_free_qpos(data.qpos[hm.free_qadr:hm.free_qadr + 7])
    cur_q = data.qpos[list(hm.joint_qadrs)].copy()

    tip_pos: dict[str, np.ndarray] = {}
    tip_jac: dict[str, np.ndarray] = {}
    # Maps active contacting tip_geom_id -> (verified_outward_normal, p_surf, tip_radius, obj_idx, contact_weight, finger).
    tip_contact_info: dict[int, tuple[np.ndarray, np.ndarray, float, int, float, str]] = {}
    max_w_c = float(np.max(targets.contact_weights[frame_idx])) if targets.hand_valid[frame_idx] else 0.0
    pr = max(1.0, float(pose_relax))

    for f in FINGERS:
        fc = hm.fingers.get(f)
        if fc is None:
            continue
        tip_pos[f] = data.geom_xpos[fc.tip_geom_id].copy()
        if need_jac:
            tip_jac[f] = _jac_geom(fc.tip_geom_id)

    # 1. Contact anchor residuals projected directly onto compiled MuJoCo CoACD surfaces
    #    + contacting fingertip pad-orientation alignment (pad faces object surface, prevents dorsal rubbing).
    constraints_profile = normalize_retarget_constraints_profile(
        getattr(cfg, 'retarget_constraints_profile', None)
    )
    is_kin_bounded = is_kinematic_bounded_profile(constraints_profile)
    is_v2_res = (constraints_profile == 'kinematic_bounded_v2')
    is_t0_strict_res = is_t0 and (is_v2_res or bool(getattr(cfg, 't0_zero_penetration', False)))
    # First-principles t=0 non-interference under kinematic_bounded_v2 or geometric_init_v1: frozen
    # export_original_reset clamps hands at t=0 during MuJoCo environment-support settling, so any
    # dist < 0 injects spurious frozen-piston impulses into settling objects.
    eff_target_clearance_m = (
        max(0.0, float(cfg.target_clearance_m), float(cfg.non_contact_obj_min_dist_m))
        if is_t0_strict_res
        else float(cfg.target_clearance_m)
    )
    body_to_finger: dict[int, str] = {}
    for fname, fc_map in hm.fingers.items():
        body_to_finger[int(fc_map.tip_body_id)] = fname
        for bid_seg in fc_map.segment_body_ids:
            if int(bid_seg) != int(hm.root_body_id):
                body_to_finger[int(bid_seg)] = fname
        if int(fc_map.base_body_id) != int(hm.root_body_id):
            body_to_finger[int(fc_map.base_body_id)] = fname
    tip_contact_weights: dict[str, float] = {fname: 0.0 for fname in hm.fingers}
    finger_surface_weights: dict[str, float] = {fname: 0.0 for fname in hm.fingers}
    palm_contact_weight = 0.0

    contact_err_mm_list: list[float] = []
    fingertip_gaps_mm: dict[str, float] = {}
    pad_align_cos: dict[str, float] = {}
    for fi, f in enumerate(FINGERS):
        fc = hm.fingers.get(f)
        if fc is None:
            continue
        w_c = float(targets.contact_weights[frame_idx, fi])
        if suppressed_contact_fingers and f in suppressed_contact_fingers:
            w_c = 0.0
        tip_contact_weights[f] = w_c
        oi = int(targets.contact_obj_indices[frame_idx, fi])
        if w_c > 1e-4 and oi >= 0:
            p_surf = targets.contact_points_world[frame_idx, fi]
            n_surf = targets.contact_normals_world[frame_idx, fi]
            tip_contact_info[fc.tip_geom_id] = (n_surf, p_surf, fc.tip_radius_m, oi, w_c, f)

            sw_c = math.sqrt(w_c)
            wn = sw_c / max(cfg.sigma_contact_normal_m * pr, 1e-6)
            wt = sw_c / max(cfg.sigma_contact_tangent_m * pr, 1e-6)

            og_arr, og_rb = obj_geoms_by_oi.get(oi, (_EMPTY_I32, _EMPTY_F64))
            d_coacd, n_coacd, pt_tip_coacd, _ = _coacd_tip_witness(
                model,
                data,
                fc.tip_geom_id,
                og_arr,
                og_rb,
                cutoff_m=cfg.coacd_anchor_cutoff_m,
                ft_buf=ft_buf,
            )
            on_verified_side = float(np.dot(tip_pos[f] - p_surf, n_surf)) > -0.25 * fc.tip_radius_m
            coacd_same_side = (
                np.isfinite(d_coacd)
                and pt_tip_coacd is not None
                and on_verified_side
                and (n_coacd is None or float(np.dot(n_coacd, n_surf)) > 0.15)
            )

            if coacd_same_side:
                n_eff = n_coacd if n_coacd is not None else n_surf
                err_n_coacd = eff_target_clearance_m - float(d_coacd)
                P_tan = np.eye(3, dtype=np.float64) - np.outer(n_eff, n_eff)
                err_t = P_tan @ (p_surf - pt_tip_coacd)
                fingertip_gaps_mm[f] = round(float(d_coacd) * 1000.0, 3)
                contact_err_mm_list.append(math.hypot(err_n_coacd, float(np.linalg.norm(err_t))) * 1000.0)

                rows_r.append(np.array([wn * err_n_coacd], dtype=np.float64))
                rows_r.append(wt * err_t)
                if need_jac:
                    J_pt = _jac_point(pt_tip_coacd, fc.tip_body_id)
                    rows_J.append(_pad_J((wn * (n_eff @ J_pt))[None, :]))
                    rows_J.append(_pad_J(wt * (P_tan @ J_pt)))
            else:
                n_eff = n_surf
                target_center = p_surf + (fc.tip_radius_m + eff_target_clearance_m) * n_surf
                err = target_center - tip_pos[f]
                err_n = float(np.dot(err, n_surf))
                err_t = err - err_n * n_surf
                signed_gap_m = (
                    float(d_coacd) if np.isfinite(d_coacd)
                    else (float(np.dot(tip_pos[f] - p_surf, n_surf)) - fc.tip_radius_m)
                )
                fingertip_gaps_mm[f] = round(signed_gap_m * 1000.0, 3)
                contact_err_mm_list.append(float(np.linalg.norm(err)) * 1000.0)

                wn_pull = wn * (2.5 if (not on_verified_side and pr <= 1.0) else 1.0)
                rows_r.append(np.array([wn_pull * err_n], dtype=np.float64))
                rows_r.append(wt * err_t)
                if need_jac:
                    Jt = tip_jac[f]
                    rows_J.append(_pad_J((wn_pull * (n_surf @ Jt))[None, :]))
                    P_tan = np.eye(3, dtype=np.float64) - np.outer(n_surf, n_surf)
                    rows_J.append(_pad_J(wt * (P_tan @ Jt)))

            # Contacting fingertip pad orientation residual: soft elastomer pad faces -n_eff (toward object surface).
            if fc.pad_normal_local is not None:
                R_dp = data.xmat[fc.tip_body_id].reshape(3, 3)
                u_pad = R_dp @ fc.pad_normal_local
                u_des = -n_eff
                cos_pad = float(np.clip(np.dot(u_pad, u_des), -1.0, 1.0))
                pad_align_cos[f] = round(cos_pad, 3)

                w_ps = sw_c / max(cfg.sigma_pad_align_soft, 1e-6)
                rows_r.append(w_ps * (u_des - u_pad))
                J_r_dp = _jac_body_rot(fc.tip_body_id) if need_jac else None
                if need_jac and J_r_dp is not None:
                    skew_u = np.array([
                        [0.0, -u_pad[2], u_pad[1]],
                        [u_pad[2], 0.0, -u_pad[0]],
                        [-u_pad[1], u_pad[0], 0.0],
                    ], dtype=np.float64)
                    rows_J.append(_pad_J(w_ps * (-skew_u @ J_r_dp)))
                if cos_pad < cfg.pad_align_min_cos:
                    w_pg = sw_c / max(cfg.sigma_pad_align_guard, 1e-6)
                    rows_r.append(np.array([w_pg * (cfg.pad_align_min_cos - cos_pad)], dtype=np.float64))
                    if need_jac and J_r_dp is not None:
                        # Exact derivative: d(u_pad . u_des)/dx = (u_pad x u_des)^T @ J_r_dp
                        rows_J.append(_pad_J((w_pg * (np.cross(u_pad, u_des) @ J_r_dp))[None, :]))

    # 1b. Explicit robot-space surface contact targets (no fabricated 21-keypoint human priors).
    surface_err_mm_list: list[float] = []
    if surface_targets:
        for st in surface_targets:
            w_s = float(st.weights[frame_idx]) if frame_idx < len(st.weights) else 0.0
            if not math.isfinite(w_s) or w_s <= 1e-6:
                continue
            surf_finger = body_to_finger.get(int(st.body_id))
            if surf_finger is not None:
                finger_surface_weights[surf_finger] = max(finger_surface_weights.get(surf_finger, 0.0), w_s)
            else:
                palm_contact_weight = max(palm_contact_weight, w_s)
            p_surf = st.contact_points_world[frame_idx]
            n_surf = st.contact_normals_world[frame_idx]
            if not (np.isfinite(p_surf).all() and np.isfinite(n_surf).all()):
                continue
            nn_s = float(np.linalg.norm(n_surf))
            if nn_s <= 1e-9:
                continue
            n_surf = n_surf / nn_s
            sw_s = math.sqrt(w_s)
            wn_s = sw_s / max(float(st.sigma_normal_m) * pr, 1e-6)
            wt_s = sw_s / max(float(st.sigma_tangent_m) * pr, 1e-6)
            p_cur = data.xpos[st.body_id] + data.xmat[st.body_id].reshape(3, 3) @ st.local_point_m
            if st.geom_id >= 0 and st.object_index >= 0 and w_s > 0.25:
                tip_contact_info.setdefault(
                    int(st.geom_id),
                    (n_surf, p_surf, float(st.tip_radius_m), int(st.object_index), w_s, st.label or f'geom:{st.geom_id}'),
                )
            used_coacd = False
            if st.geom_id >= 0 and st.object_index >= 0:
                og_arr, og_rb = obj_geoms_by_oi.get(int(st.object_index), (_EMPTY_I32, _EMPTY_F64))
                d_coacd, n_coacd, pt_tip_coacd, _ = _coacd_tip_witness(
                    model, data, int(st.geom_id), og_arr, og_rb,
                    cutoff_m=cfg.coacd_anchor_cutoff_m, ft_buf=ft_buf,
                )
                on_side = float(np.dot(data.geom_xpos[int(st.geom_id)] - p_surf, n_surf)) > -0.25 * max(float(st.tip_radius_m), 0.004)
                if (
                    np.isfinite(d_coacd)
                    and pt_tip_coacd is not None
                    and on_side
                    and (n_coacd is None or float(np.dot(n_coacd, n_surf)) > 0.15)
                ):
                    used_coacd = True
                    n_eff = n_coacd if n_coacd is not None else n_surf
                    eff_st_clearance = (
                        max(float(st.clearance_m), eff_target_clearance_m)
                        if is_t0_strict_res
                        else float(st.clearance_m)
                    )
                    err_n_c = eff_st_clearance - float(d_coacd)
                    P_tan = np.eye(3, dtype=np.float64) - np.outer(n_eff, n_eff)
                    err_t_c = P_tan @ (p_surf - pt_tip_coacd)
                    surface_err_mm_list.append(math.hypot(err_n_c, float(np.linalg.norm(err_t_c))) * 1000.0)
                    rows_r.append(np.array([wn_s * err_n_c], dtype=np.float64))
                    rows_r.append(wt_s * err_t_c)
                    if need_jac:
                        J_pt = _jac_point(pt_tip_coacd, st.body_id)
                        rows_J.append(_pad_J((wn_s * (n_eff @ J_pt))[None, :]))
                        rows_J.append(_pad_J(wt_s * (P_tan @ J_pt)))
            if not used_coacd:
                eff_st_clearance = (
                    max(float(st.clearance_m), eff_target_clearance_m)
                    if is_t0_strict_res
                    else float(st.clearance_m)
                )
                tgt_pt = p_surf + (float(st.tip_radius_m) + eff_st_clearance) * n_surf
                err_s = tgt_pt - p_cur
                err_n_s = float(np.dot(err_s, n_surf))
                err_t_s = err_s - err_n_s * n_surf
                surface_err_mm_list.append(float(np.linalg.norm(err_s)) * 1000.0)
                rows_r.append(np.array([wn_s * err_n_s], dtype=np.float64))
                rows_r.append(wt_s * err_t_s)
                if need_jac:
                    J_pt = _jac_point(p_cur, st.body_id)
                    P_tan = np.eye(3, dtype=np.float64) - np.outer(n_surf, n_surf)
                    rows_J.append(_pad_J((wn_s * (n_surf @ J_pt))[None, :]))
                    rows_J.append(_pad_J(wt_s * (P_tan @ J_pt)))

    # 1c. Explicit robot-space 3D point targets (exact mj_jac at body local point).
    point_err_mm_list: list[float] = []
    if point_targets:
        for pt in point_targets:
            if frame_idx >= len(pt.valid) or not bool(pt.valid[frame_idx]):
                continue
            tgt_w = pt.target_world_m[frame_idx]
            if not np.isfinite(tgt_w).all():
                continue
            p_cur = data.xpos[pt.body_id] + data.xmat[pt.body_id].reshape(3, 3) @ pt.local_point_m
            err_p = tgt_w - p_cur
            point_err_mm_list.append(float(np.linalg.norm(err_p)) * 1000.0)
            w_pt = 1.0 / max(float(pt.sigma_m) * pr, 1e-6)
            rows_r.append(w_pt * err_p)
            if need_jac:
                J_pt = _jac_point(p_cur, pt.body_id)
                rows_J.append(_pad_J(w_pt * J_pt))

    # 2. Scale-invariant bone unit direction residuals with soft hierarchical priority:
    #    relax ONLY actively contacting digits (w_c > 0) by 2.5-3.0x so long fingers bend naturally;
    #    non-contact digits (w_c == 0) keep full free-space direction tracking!
    if targets.hand_valid[frame_idx]:
        palm_bases = [hm.fingers[f].base_body_id for f in ('index', 'middle', 'ring', 'pinky') if f in hm.fingers]
        if palm_bases:
            palm_pos = np.mean([data.xpos[b] for b in palm_bases], axis=0)
            palm_jac = np.mean([_jac_body(b) for b in palm_bases], axis=0) if need_jac else None
        else:
            palm_pos = data.xpos[hm.root_body_id].copy()
            palm_jac = _jac_body(hm.root_body_id) if need_jac else None

        body_jac_cache: dict[int, np.ndarray] = {}

        def _get_body_jac(bid: int) -> np.ndarray:
            j = body_jac_cache.get(bid)
            if j is None:
                j = _jac_body(bid)
                body_jac_cache[bid] = j
            return j

        def _add_unit_dir(
            pos_a: np.ndarray,
            pos_b: np.ndarray,
            jac_a: np.ndarray | None,
            jac_b: np.ndarray | None,
            u_target: np.ndarray,
            weight: float,
        ) -> None:
            vec = pos_b - pos_a
            ln = float(np.linalg.norm(vec))
            if ln <= 1e-5:
                return
            u_cur = vec / ln
            rows_r.append(weight * (u_target - u_cur))
            if need_jac and jac_a is not None and jac_b is not None:
                proj = (np.eye(3, dtype=np.float64) - np.outer(u_cur, u_cur)) / ln
                rows_J.append(_pad_J(weight * (proj @ (jac_b - jac_a))))

        for fi, f in enumerate(FINGERS):
            fc = hm.fingers.get(f)
            if fc is None:
                continue
            w_c = tip_contact_weights.get(f, float(targets.contact_weights[frame_idx, fi]))
            if constraints_profile == 'kinematic_bounded_v2' and suppressed_contact_fingers and f in suppressed_contact_fingers:
                # Relax bone directions on suppressed/clamped digits being escaped in Stage B
                # so the polish does not drag the escaped digit back into the thin-wall clamp.
                w_c_dir = 1.0
            else:
                w_c_dir = w_c
            chain_contact_w = max(w_c, finger_surface_weights.get(f, 0.0), palm_contact_weight)
            # Only v1 keeps world-frame bone dirs un-relaxed under pose_relax; v2 keeps idle-chain
            # retention strictly in joint space (w_q_reg_idle) so idle fingers never lever-arm the wrist.
            pr_f = 1.0 if (constraints_profile == 'kinematic_bounded_v1' and chain_contact_w == 0.0) else pr
            sigma_b = cfg.sigma_bone_dir * (1.0 + cfg.contact_bone_relax_factor * w_c_dir) * pr_f
            sigma_f = cfg.sigma_finger_dir * (1.0 + cfg.contact_finger_relax_factor * w_c_dir) * pr_f
            sigma_p = cfg.sigma_palm_tip_dir * (1.0 + cfg.contact_palm_relax_factor * w_c_dir) * pr_f
            w_bone = 1.0 / max(sigma_b, 1e-6)
            w_fing = 1.0 / max(sigma_f, 1e-6)
            w_palm = 1.0 / max(sigma_p, 1e-6)

            chain = fc.segment_body_ids
            n_seg = len(chain)
            for si in range(n_seg):
                if n_seg == 3:
                    h_seg_idx = si
                elif n_seg == 2:
                    h_seg_idx = 0 if si == 0 else 2
                else:
                    h_seg_idx = 2
                if not bool(targets.bone_dir_valid[f][frame_idx, h_seg_idx]):
                    continue
                b_a = chain[si]
                pos_a = data.xpos[b_a]
                jac_a = _get_body_jac(b_a) if need_jac else None
                if si < n_seg - 1:
                    b_b = chain[si + 1]
                    pos_b = data.xpos[b_b]
                    jac_b = _get_body_jac(b_b) if need_jac else None
                else:
                    pos_b = tip_pos[f]
                    jac_b = tip_jac[f] if need_jac else None
                _add_unit_dir(pos_a, pos_b, jac_a, jac_b, targets.bone_unit_dirs[f][frame_idx, h_seg_idx], w_bone)

            if bool(targets.finger_dir_valid[frame_idx, fi]):
                b0 = fc.base_body_id
                _add_unit_dir(
                    data.xpos[b0],
                    tip_pos[f],
                    _get_body_jac(b0) if need_jac else None,
                    tip_jac[f] if need_jac else None,
                    targets.finger_unit_dirs[frame_idx, fi],
                    w_fing,
                )

            if bool(targets.palm_tip_dir_valid[frame_idx, fi]):
                _add_unit_dir(
                    palm_pos,
                    tip_pos[f],
                    palm_jac,
                    tip_jac[f] if need_jac else None,
                    targets.palm_tip_unit_dirs[frame_idx, fi],
                    w_palm,
                )

    # 3. Inter-digit fingertip-pair gap preservation (thumb <-> 4 fingers).
    if 'thumb' in hm.fingers:
        fc_th = hm.fingers['thumb']
        p_th = tip_pos['thumb']
        J_th = tip_jac['thumb'] if need_jac else None
        for pi, partner in enumerate(TIP_PAIR_PARTNERS):
            w_p = float(targets.tip_pair_weights[frame_idx, pi])
            if w_p <= 1e-4 or partner not in hm.fingers:
                continue
            fc_o = hm.fingers[partner]
            p_o = tip_pos[partner]
            diff = p_o - p_th
            cur_dist = float(np.linalg.norm(diff))
            if cur_dist <= 1e-6:
                continue
            u_to = diff / cur_dist
            target_center_dist = float(targets.tip_pair_target_gap_m[frame_idx, pi]) + fc_th.tip_radius_m + fc_o.tip_radius_m
            wp = math.sqrt(w_p) / max(cfg.sigma_tip_pair_m, 1e-6)
            rows_r.append(np.array([wp * (target_center_dist - cur_dist)], dtype=np.float64))
            if need_jac and J_th is not None:
                rows_J.append(_pad_J((wp * (u_to @ (tip_jac[partner] - J_th)))[None, :]))

    # 4. Gentle wrist pose prior & light joint regularization (never locks wrist!).
    #    Under kinematic_bounded_v1, non-contact idle finger chains keep pr_idle = 1.0 so they
    #    remain tightly anchored to their reference posture even when outlier pose_relax > 1.0.
    w_t_pos = 1.0 / max(((1.0 - max_w_c) * cfg.sigma_wrist_pos_free_m + max_w_c * cfg.sigma_wrist_pos_contact_m) * pr, 1e-6)
    w_t_rot = 1.0 / max(((1.0 - max_w_c) * cfg.sigma_wrist_rot_free_rad + max_w_c * cfg.sigma_wrist_rot_contact_rad) * pr, 1e-6)
    w_q_reg = 1.0 / max(cfg.sigma_q_reg_rad * pr, 1e-6)
    w_q_reg_idle = 1.0 / max(cfg.sigma_q_reg_rad, 1e-6)
    w_q_reg_vec = np.empty(len(hm.joint_ids), dtype=np.float64)
    for j_i, jid in enumerate(hm.joint_ids):
        jf = body_to_finger.get(int(model.jnt_bodyid[jid]))
        is_idle_chain = (
            is_kin_bounded
            and jf is not None
            and not (is_v2_res and suppressed_contact_fingers and jf in suppressed_contact_fingers)
            and max(tip_contact_weights.get(jf, 0.0), finger_surface_weights.get(jf, 0.0), palm_contact_weight) == 0.0
        )
        w_q_reg_vec[j_i] = w_q_reg_idle if is_idle_chain else w_q_reg

    T_ref = targets.wrist_target_poses[frame_idx]
    e_wp = T_ref[:3, 3] - cur_wrist[:3, 3]
    e_wr = _rot_err_body_local(cur_wrist[:3, :3], T_ref[:3, :3])
    q_anchor = (
        np.clip(q_ref_t, hm.joint_limits[:, 0], hm.joint_limits[:, 1])
        if q_ref_t is not None else 0.5 * (hm.joint_limits[:, 0] + hm.joint_limits[:, 1])
    )
    e_q = q_anchor - cur_q
    w_diag = np.concatenate((
        np.full(3, w_t_pos, dtype=np.float64),
        np.full(3, w_t_rot, dtype=np.float64),
        w_q_reg_vec,
    ))
    rows_r.append(w_diag * np.concatenate((e_wp, e_wr, e_q)))
    if need_jac:
        rows_J.append(_pad_J(np.diag(w_diag)))

    if is_kin_bounded:
        rom_r, rom_J, _rom_metrics = wrist_rom_residuals_and_jac(
            T_ref[:3, :3],
            cur_wrist[:3, :3],
            hm.side,
            need_jac=need_jac,
            n_h_dof=n_h_dof,
            pose_relax=1.0,
        )
        rows_r.extend(rom_r)
        if need_jac:
            rows_J.extend(_pad_J(jr) for jr in rom_J)

        if arm_reach_result is not None:
            env_r, env_J, _env_metrics = fr3_wrist_envelope_residuals_and_jac(
                cur_wrist,
                hm.side,
                need_jac=need_jac,
                n_h_dof=n_h_dof,
                table_z_m=table_z_m,
                arm_reach_result=arm_reach_result,
            )
            rows_r.extend(env_r)
            if need_jac:
                rows_J.extend(_pad_J(jr) for jr in env_J)

    # 4b. Deadzone JLAP joint-limit soft barrier (strictly ZERO penalty & gradient in middle 80%!).
    min_j_margin_frac = 0.5
    n_j_in_deadzone = 0
    if len(hm.joint_ids) > 0 and cfg.joint_limit_margin_frac > 0.0:
        span_j = hm.joint_limits[:, 1] - hm.joint_limits[:, 0]
        margin_j = float(cfg.joint_limit_margin_frac) * span_j
        lo_safe = hm.joint_limits[:, 0] + margin_j
        hi_safe = hm.joint_limits[:, 1] - margin_j
        for j_i in range(len(hm.joint_ids)):
            sj = float(span_j[j_i])
            mj = float(margin_j[j_i])
            if sj <= 1e-4 or mj <= 1e-5:
                continue
            qj = float(cur_q[j_i])
            rel_dist = min(qj - float(hm.joint_limits[j_i, 0]), float(hm.joint_limits[j_i, 1]) - qj) / sj
            if rel_dist < min_j_margin_frac:
                min_j_margin_frac = rel_dist
            delta_j = 0.0
            if qj < float(lo_safe[j_i]):
                delta_j = float(lo_safe[j_i]) - qj
            elif qj > float(hi_safe[j_i]):
                delta_j = float(hi_safe[j_i]) - qj
            if delta_j != 0.0:
                n_j_in_deadzone += 1
                w_jl = 1.0 / max(float(cfg.sigma_joint_limit_margin_frac) * mj, 1e-6)
                rows_r.append(np.array([w_jl * delta_j], dtype=np.float64))
                if need_jac:
                    j_row = np.zeros((1, n_h_dof), dtype=np.float64)
                    j_row[0, 6 + j_i] = w_jl
                    rows_J.append(_pad_J(j_row))

    # 5. Four-class analytical MuJoCo non-penetration barriers (strictly C0-continuous, zero cost holes!).
    max_obj_pen_m = 0.0
    worst_obj_pair: list[str] | None = None
    max_table_pen_m = 0.0
    max_self_non_adj_pen_m = 0.0
    max_self_adj_pen_m = 0.0
    max_fixed_hand_pen_m = 0.0
    seen_static_geoms: set[int] = set()
    seen_self_pairs: set[tuple[int, int]] = set()
    seen_fixed_hand_pairs: set[tuple[int, int]] = set()

    pb = max(1.0, float(pen_boost))
    static_target = float(cfg.static_min_dist_t0_m if is_t0 else cfg.static_min_dist_m)
    w_obj = pb / max(cfg.sigma_pen_obj_m, 1e-6)
    w_obj_deep = pb / max(cfg.sigma_pen_obj_deep_m, 1e-6)
    w_stat = pb / max(cfg.sigma_pen_static_m, 1e-6)
    w_stat_deep = pb / max(cfg.sigma_pen_static_deep_m, 1e-6)
    w_self = pb / max(cfg.sigma_pen_self_m, 1e-6)
    w_self_deep = pb / max(cfg.sigma_pen_self_deep_m, 1e-6)
    w_fh = pb / max(cfg.sigma_pen_bimanual_m, 1e-6)
    w_fh_deep = 2.0 * w_fh

    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        dist = float(c.dist)
        in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
        if not (in1 or in2):
            continue
        normal = np.asarray(c.frame[:3], dtype=np.float64)
        n_mag = float(np.linalg.norm(normal))
        if n_mag <= 1e-9:
            continue
        normal = normal / n_mag
        pos_c = np.asarray(c.pos, dtype=np.float64)

        # (a) Hand <-> dynamic object
        if (in1 and g2 in obj_geom_to_oi) or (in2 and g1 in obj_geom_to_oi):
            hg = g1 if in1 else g2
            og = g2 if in1 else g1
            if dist < 0.0 and (-dist) > max_obj_pen_m:
                max_obj_pen_m = -dist
                gn_h = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, hg) or f'geom:{hg}'
                gn_o = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, og) or f'geom:{og}'
                worst_obj_pair = [gn_h, gn_o]
            tc_info = tip_contact_info.get(hg)
            is_active_contact_tip = bool(tc_info is not None and tc_info[3] == obj_geom_to_oi[og] and tc_info[4] > 0.25)
            min_allowed = (
                max(0.0, float(cfg.obj_min_dist_m), float(cfg.non_contact_obj_min_dist_m))
                if is_t0_strict_res
                else float(cfg.obj_min_dist_m if is_active_contact_tip else cfg.non_contact_obj_min_dist_m)
            )
            if dist >= min_allowed:
                continue
            push = -normal if hg == g1 else normal
            j_push = (push @ _jac_point(pos_c, int(model.geom_bodyid[hg]))) if need_jac else None
            rows_r.append(np.array([w_obj * (min_allowed - dist)], dtype=np.float64))
            if need_jac and j_push is not None:
                rows_J.append(_pad_J((w_obj * j_push)[None, :]))
            obj_deep_thresh = 0.0 if is_t0_strict_res else float(cfg.obj_deep_dist_m)
            if dist < obj_deep_thresh:
                rows_r.append(np.array([w_obj_deep * (obj_deep_thresh - dist)], dtype=np.float64))
                if need_jac and j_push is not None:
                    rows_J.append(_pad_J((w_obj_deep * j_push)[None, :]))

        # (b) Hand <-> static environment
        elif (in1 and g2 in static_geom_set) or (in2 and g1 in static_geom_set):
            if dist < 0.0:
                max_table_pen_m = max(max_table_pen_m, -dist)
            hg = g1 if in1 else g2
            seen_static_geoms.add(hg)
            if dist >= static_target:
                continue
            push = -normal if hg == g1 else normal
            j_push = (push @ _jac_point(pos_c, int(model.geom_bodyid[hg]))) if need_jac else None
            rows_r.append(np.array([w_stat * (static_target - dist)], dtype=np.float64))
            if need_jac and j_push is not None:
                rows_J.append(_pad_J((w_stat * j_push)[None, :]))
            if dist < 0.0:
                rows_r.append(np.array([w_stat_deep * (-dist)], dtype=np.float64))
                if need_jac and j_push is not None:
                    rows_J.append(_pad_J((w_stat_deep * j_push)[None, :]))

        # (c/d) Hand <-> same hand self-collision
        elif in1 and in2 and collides(g1, g2):
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            bpair = (b1, b2) if b1 < b2 else (b2, b1)
            gpair = (g1, g2) if g1 < g2 else (g2, g1)
            is_adj = bpair in hm.adjacent_body_pairs
            if is_adj:
                if dist < 0.0:
                    max_self_adj_pen_m = max(max_self_adj_pen_m, -dist)
                if dist >= cfg.self_adj_min_dist_m:
                    continue
                j_sep = (
                    normal @ (_jac_point(pos_c, b2) - _jac_point(pos_c, b1))
                    if need_jac else None
                )
                rows_r.append(np.array([w_self * (cfg.self_adj_min_dist_m - dist)], dtype=np.float64))
                if need_jac and j_sep is not None:
                    rows_J.append(_pad_J((w_self * j_sep)[None, :]))
                if dist < cfg.self_adj_deep_dist_m:
                    rows_r.append(np.array([w_self_deep * (cfg.self_adj_deep_dist_m - dist)], dtype=np.float64))
                    if need_jac and j_sep is not None:
                        rows_J.append(_pad_J((w_self_deep * j_sep)[None, :]))
            else:
                seen_self_pairs.add(gpair)
                if dist < 0.0:
                    max_self_non_adj_pen_m = max(max_self_non_adj_pen_m, -dist)
                if dist >= cfg.self_non_adj_min_dist_m:
                    continue
                j_sep = (
                    normal @ (_jac_point(pos_c, b2) - _jac_point(pos_c, b1))
                    if need_jac else None
                )
                rows_r.append(np.array([w_self * (cfg.self_non_adj_min_dist_m - dist)], dtype=np.float64))
                if need_jac and j_sep is not None:
                    rows_J.append(_pad_J((w_self * j_sep)[None, :]))
                if dist < 0.0:
                    rows_r.append(np.array([w_self_deep * (-dist)], dtype=np.float64))
                    if need_jac and j_sep is not None:
                        rows_J.append(_pad_J((w_self_deep * j_sep)[None, :]))

        # (e) Active hand <-> fixed unselected obstacle hand (never parked away in online solve).
        elif fixed_obstacle_geoms and ((in1 and g2 in fixed_obstacle_geoms) or (in2 and g1 in fixed_obstacle_geoms)):
            hg = g1 if in1 else g2
            og = g2 if in1 else g1
            seen_fixed_hand_pairs.add((hg, og))
            if dist < 0.0:
                max_fixed_hand_pen_m = max(max_fixed_hand_pen_m, -dist)
            if dist >= cfg.bimanual_min_dist_m:
                continue
            push = -normal if hg == g1 else normal
            j_push = (push @ _jac_point(pos_c, int(model.geom_bodyid[hg]))) if need_jac else None
            rows_r.append(np.array([w_fh * (cfg.bimanual_min_dist_m - dist)], dtype=np.float64))
            if need_jac and j_push is not None:
                rows_J.append(_pad_J((w_fh * j_push)[None, :]))
            if dist < 0.0:
                rows_r.append(np.array([w_fh_deep * (-dist)], dtype=np.float64))
                if need_jac and j_push is not None:
                    rows_J.append(_pad_J((w_fh_deep * j_push)[None, :]))

    # Proactive positive-clearance check against static table (vectorized broadphase, never mutates model).
    if static_geom_ids and len(hm.coll_geom_arr) > 0:
        cutoff_s = static_target + 0.002
        gpos = data.geom_xpos
        h_pos = gpos[hm.coll_geom_arr]
        h_rb = hm.coll_rbound_arr
        for sg in static_geom_ids:
            sg_type = int(model.geom_type[sg])
            if sg_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
                n_pl = data.geom_xmat[sg].reshape(3, 3)[:, 2]
                p_pl = gpos[sg]
                signed_h = (h_pos - p_pl[None, :]) @ n_pl - h_rb
                cand_h = np.flatnonzero(signed_h <= cutoff_s)
            elif sg_type == int(mujoco.mjtGeom.mjGEOM_HFIELD):
                cand_h = np.arange(len(hm.coll_geom_arr), dtype=np.int64)
            else:
                rs = float(model.geom_rbound[sg])
                diff = h_pos - gpos[sg][None, :]
                rsum = h_rb + rs + cutoff_s
                cand_h = np.flatnonzero(np.einsum('ij,ij->i', diff, diff) <= rsum * rsum)
            for idx_h in cand_h:
                hg = int(hm.coll_geom_arr[idx_h])
                if hg in seen_static_geoms or not collides(hg, sg):
                    continue
                ft_buf.fill(0.0)
                d_sg = float(mujoco.mj_geomDistance(model, data, hg, sg, cutoff_s, ft_buf))
                if not np.isfinite(d_sg) or d_sg >= static_target:
                    continue
                if d_sg < 0.0:
                    max_table_pen_m = max(max_table_pen_m, -d_sg)
                vec = ft_buf[:3] - ft_buf[3:6]
                vn = float(np.linalg.norm(vec))
                if vn > 1e-8:
                    push = (vec / vn) if d_sg >= 0.0 else (-vec / vn)
                elif sg_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
                    push = data.geom_xmat[sg].reshape(3, 3)[:, 2].copy()
                else:
                    push = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                pt_h = ft_buf[:3] if np.isfinite(ft_buf[:3]).all() else gpos[hg]
                j_push = (push @ _jac_point(pt_h, int(model.geom_bodyid[hg]))) if need_jac else None
                rows_r.append(np.array([w_stat * (static_target - d_sg)], dtype=np.float64))
                if need_jac and j_push is not None:
                    rows_J.append(_pad_J((w_stat * j_push)[None, :]))
                if d_sg < 0.0:
                    rows_r.append(np.array([w_stat_deep * (-d_sg)], dtype=np.float64))
                    if need_jac and j_push is not None:
                        rows_J.append(_pad_J((w_stat_deep * j_push)[None, :]))

    # Proactive positive-clearance check for non-adjacent self-collision pairs (vectorized broadphase).
    if len(hm.non_adj_ga) > 0:
        cutoff_self = cfg.self_non_adj_min_dist_m + 0.0015
        gpos = data.geom_xpos
        diff_all = gpos[hm.non_adj_gb] - gpos[hm.non_adj_ga]
        rsum_cut = hm.non_adj_rsum + cutoff_self
        hit_idx = np.flatnonzero(np.einsum('ij,ij->i', diff_all, diff_all) <= rsum_cut * rsum_cut)
        for pi_s in hit_idx:
            ga = int(hm.non_adj_ga[pi_s])
            gb = int(hm.non_adj_gb[pi_s])
            gpair = (ga, gb) if ga < gb else (gb, ga)
            if gpair in seen_self_pairs:
                continue
            ba = int(hm.non_adj_ba[pi_s])
            bb = int(hm.non_adj_bb[pi_s])
            ft_buf.fill(0.0)
            d_pair = float(mujoco.mj_geomDistance(model, data, ga, gb, cutoff_self, ft_buf))
            if not np.isfinite(d_pair) or d_pair >= cfg.self_non_adj_min_dist_m:
                continue
            if d_pair < 0.0:
                max_self_non_adj_pen_m = max(max_self_non_adj_pen_m, -d_pair)
            vec = ft_buf[3:6] - ft_buf[:3]
            vn = float(np.linalg.norm(vec))
            if vn > 1e-8:
                n_ab = (vec / vn) if d_pair >= 0.0 else (-vec / vn)
            else:
                diff_c = diff_all[pi_s]
                cn = float(np.linalg.norm(diff_c))
                n_ab = (diff_c / cn) if cn > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            j_sep = (
                n_ab @ (_jac_point(ft_buf[3:6], bb) - _jac_point(ft_buf[:3], ba))
                if need_jac else None
            )
            rows_r.append(np.array([w_self * (cfg.self_non_adj_min_dist_m - d_pair)], dtype=np.float64))
            if need_jac and j_sep is not None:
                rows_J.append(_pad_J((w_self * j_sep)[None, :]))

    # Proactive positive-clearance check against fixed unselected obstacle hand geoms.
    if fixed_obstacle_arr is not None and len(fixed_obstacle_arr[0]) > 0 and len(hm.coll_geom_arr) > 0:
        fh_gids, fh_rbs = fixed_obstacle_arr
        cutoff_fh = cfg.bimanual_min_dist_m + 0.002
        gpos = data.geom_xpos
        h_pos = gpos[hm.coll_geom_arr]
        h_rb = hm.coll_rbound_arr
        for fi_o in range(len(fh_gids)):
            og = int(fh_gids[fi_o])
            ro = float(fh_rbs[fi_o])
            diff_fh = h_pos - gpos[og][None, :]
            rsum_fh = h_rb + ro + cutoff_fh
            cand_h = np.flatnonzero(np.einsum('ij,ij->i', diff_fh, diff_fh) <= rsum_fh * rsum_fh)
            for idx_h in cand_h:
                hg = int(hm.coll_geom_arr[idx_h])
                if (hg, og) in seen_fixed_hand_pairs or not collides(hg, og):
                    continue
                ft_buf.fill(0.0)
                d_fh = float(mujoco.mj_geomDistance(model, data, hg, og, cutoff_fh, ft_buf))
                if not np.isfinite(d_fh) or d_fh >= cfg.bimanual_min_dist_m:
                    continue
                if d_fh < 0.0:
                    max_fixed_hand_pen_m = max(max_fixed_hand_pen_m, -d_fh)
                vec = ft_buf[:3] - ft_buf[3:6]
                vn = float(np.linalg.norm(vec))
                if vn > 1e-8:
                    push = (vec / vn) if d_fh >= 0.0 else (-vec / vn)
                else:
                    dc = gpos[hg] - gpos[og]
                    dn = float(np.linalg.norm(dc))
                    push = (dc / dn) if dn > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                pt_h = ft_buf[:3] if np.isfinite(ft_buf[:3]).all() else gpos[hg]
                j_push = (push @ _jac_point(pt_h, int(model.geom_bodyid[hg]))) if need_jac else None
                rows_r.append(np.array([w_fh * (cfg.bimanual_min_dist_m - d_fh)], dtype=np.float64))
                if need_jac and j_push is not None:
                    rows_J.append(_pad_J((w_fh * j_push)[None, :]))
                if d_fh < 0.0:
                    rows_r.append(np.array([w_fh_deep * (-d_fh)], dtype=np.float64))
                    if need_jac and j_push is not None:
                        rows_J.append(_pad_J((w_fh_deep * j_push)[None, :]))

    # 6. Temporal smoothness (Sweep 1 first-order velocity OR Sweep 2 centered midpoint).
    sr = max(1.0, float(smooth_relax))
    if prev_wrist is not None and prev_q is not None:
        sc = max(0.35, float(dt_scale)) * sr
        wv_p = 1.0 / max(cfg.sigma_vel_pos_m * sc, 1e-6)
        wv_r = 1.0 / max(cfg.sigma_vel_rot_rad * sc, 1e-6)
        wv_q = 1.0 / max(cfg.sigma_vel_q_rad * sc, 1e-6)
        w_vel = np.concatenate((
            np.full(3, wv_p, dtype=np.float64),
            np.full(3, wv_r, dtype=np.float64),
            np.full(len(hm.joint_ids), wv_q, dtype=np.float64),
        ))
        e_vp = prev_wrist[:3, 3] - cur_wrist[:3, 3]
        e_vr = _rot_err_body_local(cur_wrist[:3, :3], prev_wrist[:3, :3])
        e_vq = prev_q - cur_q
        rows_r.append(w_vel * np.concatenate((e_vp, e_vr, e_vq)))
        if need_jac:
            rows_J.append(_pad_J(np.diag(w_vel)))

    if smooth_wrist is not None and smooth_q is not None:
        ws_p = 1.0 / max(cfg.sigma_smooth_pos_m * sr, 1e-6)
        ws_r = 1.0 / max(cfg.sigma_smooth_rot_rad * sr, 1e-6)
        ws_q = 1.0 / max(cfg.sigma_smooth_q_rad * sr, 1e-6)
        w_sm = np.concatenate((
            np.full(3, ws_p, dtype=np.float64),
            np.full(3, ws_r, dtype=np.float64),
            np.full(len(hm.joint_ids), ws_q, dtype=np.float64),
        ))
        e_sp = smooth_wrist[:3, 3] - cur_wrist[:3, 3]
        e_sr = _rot_err_body_local(cur_wrist[:3, :3], smooth_wrist[:3, :3])
        e_sq = smooth_q - cur_q
        rows_r.append(w_sm * np.concatenate((e_sp, e_sr, e_sq)))
        if need_jac:
            rows_J.append(_pad_J(np.diag(w_sm)))

    diag_out = dict(
        hand_obj_pen_mm=round(max_obj_pen_m * 1000.0, 3),
        worst_obj_pair=worst_obj_pair,
        hand_table_pen_mm=round(max_table_pen_m * 1000.0, 3),
        self_non_adj_pen_mm=round(max_self_non_adj_pen_m * 1000.0, 3),
        self_adj_pen_mm=round(max_self_adj_pen_m * 1000.0, 3),
        wrist_target_pos_err_mm=round(float(np.linalg.norm(e_wp)) * 1000.0, 3),
        wrist_target_rot_err_deg=round(math.degrees(float(np.linalg.norm(e_wr))), 3),
        contact_anchor_err_mm=round(float(np.mean(contact_err_mm_list)), 3) if contact_err_mm_list else None,
        fingertip_obj_gap_mm=fingertip_gaps_mm,
        pad_align_cos=pad_align_cos,
        min_joint_margin_frac=round(float(min_j_margin_frac), 4),
        joints_in_limit_deadzone=int(n_j_in_deadzone),
        max_contact_weight=round(max_w_c, 3),
    )
    if max_fixed_hand_pen_m > 0.0 or fixed_obstacle_geoms:
        diag_out['fixed_hand_pen_mm'] = round(max_fixed_hand_pen_m * 1000.0, 3)
    if point_err_mm_list:
        diag_out['point_target_err_mm'] = round(float(np.mean(point_err_mm_list)), 3)
        diag_out['point_target_max_err_mm'] = round(float(np.max(point_err_mm_list)), 3)
    if surface_err_mm_list:
        diag_out['surface_target_err_mm'] = round(float(np.mean(surface_err_mm_list)), 3)
        diag_out['surface_target_max_err_mm'] = round(float(np.max(surface_err_mm_list)), 3)
    if constraints_profile == 'kinematic_bounded_v2':
        has_clamp, clamp_chains = detect_data_opposing_clamp(
            model,
            data,
            hm,
            obj_geom_to_oi,
            static_geom_set,
            fixed_obstacle_geoms=fixed_obstacle_geoms,
            min_pen_m=0.0 if (is_t0 and is_v2_res) else max(0.0, -float(cfg.obj_min_dist_m)),
        )
        diag_out['has_opposing_clamp'] = bool(has_clamp)
        diag_out['opposing_clamp_chains'] = sorted(clamp_chains)
    return diag_out


def _solve_single_hand_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: HandKinematicModel,
    targets: HumanHandTargets,
    frame_idx: int,
    *,
    init_wrist: np.ndarray,
    init_q: np.ndarray,
    q_ref_t: np.ndarray | None,
    prev_wrist: np.ndarray | None,
    prev_q: np.ndarray | None,
    smooth_wrist: np.ndarray | None,
    smooth_q: np.ndarray | None,
    dt_scale: float,
    max_iters: int,
    cfg: ContactRetargetConfig,
    obj_geoms_by_oi: Mapping[int, tuple[np.ndarray, np.ndarray]],
    obj_geom_to_oi: Mapping[int, int],
    static_geom_ids: Sequence[int],
    static_geom_set: set[int],
    collides: Any,
    is_t0: bool,
    pen_boost: float = 1.0,
    smooth_relax: float = 1.0,
    pose_relax: float = 1.0,
    suppressed_contact_fingers: frozenset[str] | None = None,
    point_targets: Sequence[GeometricPointTarget] | None = None,
    surface_targets: Sequence[GeometricSurfaceTarget] | None = None,
    fixed_obstacle_geoms: set[int] | None = None,
    fixed_obstacle_arr: tuple[np.ndarray, np.ndarray] | None = None,
    active_dof_mask: np.ndarray | None = None,
    lock_ref_wrist: np.ndarray | None = None,
    deadline_monotonic: float | None = None,
    table_z_m: float | None = None,
    arm_reach_result: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run damped Gauss-Newton / LM optimization on one hand for one frame."""
    n_dof = len(hm.dof_indices)
    n_j = len(hm.joint_ids)
    q_adrs = list(hm.joint_qadrs)
    lo_lim = hm.joint_limits[:, 0]
    hi_lim = hm.joint_limits[:, 1]

    mask = (
        np.ones(n_dof, dtype=bool)
        if active_dof_mask is None
        else np.asarray(active_dof_mask, dtype=bool).reshape(n_dof)
    )
    active_cols = np.flatnonzero(mask)
    locked_q_mask = (~mask[6:]) if n_j else np.zeros(0, dtype=bool)
    wrist_any_active = bool(np.any(mask[:6]))

    raw_init_w = np.asarray(init_wrist, dtype=np.float64).copy()
    lock_ref_w = raw_init_w if lock_ref_wrist is None else np.asarray(lock_ref_wrist, dtype=np.float64).copy()
    raw_init_q = np.asarray(init_q, dtype=np.float64).copy()
    cur_w = raw_init_w.copy()
    if wrist_any_active:
        for ax_i in range(3):
            if not bool(mask[ax_i]):
                cur_w[ax_i, 3] = lock_ref_w[ax_i, 3]
        cur_w[:3, :3] = _project_rotation_to_active_axes(cur_w[:3, :3], lock_ref_w[:3, :3], mask[3:6])
    cur_q = np.clip(raw_init_q, lo_lim, hi_lim)
    if n_j and np.any(locked_q_mask):
        cur_q[locked_q_mask] = raw_init_q[locked_q_mask]

    jacp_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    jacr_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    ft_buf = np.zeros(6, dtype=np.float64)
    dq_full = np.zeros(int(model.nv), dtype=np.float64)

    lm_floor = np.concatenate((
        np.full(3, 1.0, dtype=np.float64),
        np.full(3, 0.25, dtype=np.float64),
        np.full(n_j, 0.10, dtype=np.float64),
    )) ** 2

    def _apply_and_eval(w_mat: np.ndarray, q_vec: np.ndarray, need_jac: bool):
        _set_free_qpos(data, hm.free_qadr, w_mat)
        if n_j:
            data.qpos[q_adrs] = q_vec
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        rows_J: list[np.ndarray] = []
        rows_r: list[np.ndarray] = []
        diag = _append_hand_residuals(
            model, data, hm, targets, frame_idx,
            dof_col_offset=0, total_dofs=n_dof, cfg=cfg,
            obj_geoms_by_oi=obj_geoms_by_oi,
            obj_geom_to_oi=obj_geom_to_oi,
            static_geom_ids=static_geom_ids,
            static_geom_set=static_geom_set,
            q_ref_t=q_ref_t,
            prev_wrist=prev_wrist, prev_q=prev_q,
            smooth_wrist=smooth_wrist, smooth_q=smooth_q,
            dt_scale=dt_scale, need_jac=need_jac,
            rows_J=rows_J, rows_r=rows_r,
            jacp_buf=jacp_buf, jacr_buf=jacr_buf, ft_buf=ft_buf,
            collides=collides, is_t0=is_t0,
            pen_boost=pen_boost, smooth_relax=smooth_relax, pose_relax=pose_relax,
            suppressed_contact_fingers=suppressed_contact_fingers,
            point_targets=point_targets,
            surface_targets=surface_targets,
            fixed_obstacle_geoms=fixed_obstacle_geoms,
            fixed_obstacle_arr=fixed_obstacle_arr,
            table_z_m=table_z_m,
            arm_reach_result=arm_reach_result,
        )
        r_vec = np.concatenate(rows_r) if rows_r else np.zeros(1, dtype=np.float64)
        J_mat = np.vstack(rows_J) if (need_jac and rows_J) else None
        cost = 0.5 * float(np.dot(r_vec, r_vec))
        return J_mat, r_vec, cost, diag

    _check_deadline(deadline_monotonic, 'single_hand_init', frame_idx)
    if len(active_cols) == 0 or int(max_iters) <= 0:
        _, _, cost, diag = _apply_and_eval(cur_w, cur_q, need_jac=False)
        diag['iters'] = 0
        diag['iterations_completed'] = 0
        diag['converged'] = False
        diag['optimizer_stop_reason'] = 'no_active_dofs' if len(active_cols) == 0 else 'zero_max_iters'
        diag['final_cost'] = round(float(cost), 4)
        return cur_w, cur_q, diag

    lam = float(cfg.damping_init)
    J, r, cost, diag = _apply_and_eval(cur_w, cur_q, need_jac=True)
    iters_used = 0
    opt_converged = False
    stop_reason = 'max_iters_reached'

    constraints_profile = normalize_retarget_constraints_profile(
        getattr(cfg, 'retarget_constraints_profile', None)
    )
    is_v2_solve = (constraints_profile == 'kinematic_bounded_v2')
    rot_step_scale = (
        DEFAULT_WRIST_BOUNDS.lm_wrist_rot_step_scale
        if constraints_profile == 'kinematic_bounded_v1'
        else 1.0
    )

    for it in range(max(0, int(max_iters))):
        _check_deadline(deadline_monotonic, 'lm_iter', frame_idx)
        iters_used = it + 1
        step_lo = np.empty(n_dof, dtype=np.float64)
        step_hi = np.empty(n_dof, dtype=np.float64)
        step_lo[:3] = -cfg.wrist_pos_step_max_m
        step_hi[:3] = cfg.wrist_pos_step_max_m
        step_lo[3:6] = -rot_step_scale * cfg.wrist_rot_step_max_rad
        step_hi[3:6] = rot_step_scale * cfg.wrist_rot_step_max_rad
        if n_j:
            step_lo[6:] = np.maximum(-cfg.joint_step_max_rad, lo_lim - cur_q)
            step_hi[6:] = np.minimum(cfg.joint_step_max_rad, hi_lim - cur_q)

        accepted = False
        qpos_saved = data.qpos.copy()
        J_act = J[:, active_cols]
        jtj_diag = np.einsum('ij,ij->j', J_act, J_act)
        damp_base = np.maximum(jtj_diag, lm_floor[active_cols])
        lo_act = step_lo[active_cols]
        hi_act = step_hi[active_cols]
        for bt in range(7):
            _check_deadline(deadline_monotonic, 'lm_linesearch', frame_idx)
            trust_scale = 0.6 ** bt if bt >= 2 else 1.0
            dx_act = _solve_box_lm_step(
                J_act, r, lam * damp_base,
                lo_act * trust_scale, hi_act * trust_scale,
            )
            if float(np.linalg.norm(dx_act)) < 1e-8:
                opt_converged = True
                stop_reason = 'step_norm_below_tol'
                break
            dx = np.zeros(n_dof, dtype=np.float64)
            dx[active_cols] = dx_act
            qpos_trial = qpos_saved.copy()
            dq_full.fill(0.0)
            dq_full[list(hm.dof_indices)] = dx
            mujoco.mj_integratePos(model, qpos_trial, dq_full, 1.0)
            if n_j:
                q_trial = np.clip(qpos_trial[q_adrs], lo_lim, hi_lim)
                if np.any(locked_q_mask):
                    q_trial[locked_q_mask] = raw_init_q[locked_q_mask]
                qpos_trial[q_adrs] = q_trial
            else:
                q_trial = cur_q.copy()
            w_trial = (
                _pose_from_free_qpos(qpos_trial[hm.free_qadr:hm.free_qadr + 7])
                if wrist_any_active else cur_w.copy()
            )
            if wrist_any_active:
                for ax_i in range(3):
                    if not bool(mask[ax_i]):
                        w_trial[ax_i, 3] = lock_ref_w[ax_i, 3]
                w_trial[:3, :3] = _project_rotation_to_active_axes(
                    w_trial[:3, :3], lock_ref_w[:3, :3], mask[3:6],
                )
            _, r_try, cost_try, diag_try = _apply_and_eval(w_trial, q_trial, need_jac=False)
            if cost_try < cost - 1e-10:
                rel_drop = (cost - cost_try) / max(cost, 1e-9)
                cur_w, cur_q = w_trial, q_trial
                cost, diag = cost_try, diag_try
                lam = max(cfg.damping_min, lam * 0.4)
                accepted = True
                ho_clean_limit_mm = 0.0 if (is_t0 and (is_v2_solve or bool(getattr(cfg, 't0_zero_penetration', False)))) else 0.65
                clean_pen = (
                    diag['hand_obj_pen_mm'] <= ho_clean_limit_mm
                    and diag['hand_table_pen_mm'] <= 0.1
                    and diag['self_non_adj_pen_mm'] <= 0.1
                )
                if rel_drop < 2e-4 and clean_pen:
                    opt_converged = True
                    stop_reason = 'rel_cost_drop_below_tol'
                break
            lam = min(cfg.damping_max, lam * 6.0)

        if opt_converged:
            break
        if not accepted:
            stop_reason = 'line_search_stalled'
            break
        if it < max_iters - 1:
            _check_deadline(deadline_monotonic, 'lm_iter', frame_idx)
            J, r, cost, diag = _apply_and_eval(cur_w, cur_q, need_jac=True)

    _, _, cost, diag = _apply_and_eval(cur_w, cur_q, need_jac=False)

    # Check whether explicit penetration or geometric target residuals remain unresolved.
    ho_unresolved_limit_mm = 1e-6 if (is_t0 and (is_v2_solve or bool(getattr(cfg, 't0_zero_penetration', False)))) else abs(float(cfg.obj_min_dist_m)) * 1000.0 + 1e-6
    pen_unresolved = bool(
        float(diag.get('hand_obj_pen_mm', 0.0)) > ho_unresolved_limit_mm
        or float(diag.get('hand_table_pen_mm', 0.0)) > 0.0
        or float(diag.get('self_non_adj_pen_mm', 0.0)) > 0.0
        or float(diag.get('fixed_hand_pen_mm', 0.0)) > 0.0
    )
    pt_unresolved = False
    if point_targets and diag.get('point_target_max_err_mm') is not None:
        active_pt_sigmas = [
            float(pt.sigma_m) * 1000.0
            for pt in point_targets
            if frame_idx < len(pt.valid) and bool(pt.valid[frame_idx])
        ]
        if active_pt_sigmas and float(diag['point_target_max_err_mm']) > max(active_pt_sigmas):
            pt_unresolved = True
    sf_unresolved = False
    if surface_targets and diag.get('surface_target_max_err_mm') is not None:
        active_sf_sigmas = [
            max(float(st.sigma_normal_m), float(st.sigma_tangent_m)) * 1000.0
            for st in surface_targets
            if frame_idx < len(st.weights) and float(st.weights[frame_idx]) > 1e-6
        ]
        if active_sf_sigmas and float(diag['surface_target_max_err_mm']) > max(active_sf_sigmas):
            sf_unresolved = True

    has_unresolved_frame = pen_unresolved or pt_unresolved or sf_unresolved
    if opt_converged and has_unresolved_frame:
        stop_reason = 'stationary_with_unresolved_residuals'

    diag['iters'] = int(iters_used)
    diag['iterations_completed'] = int(iters_used)
    diag['optimizer_stop_reason'] = stop_reason
    diag['converged'] = bool(opt_converged and (not has_unresolved_frame) and iters_used > 0)
    diag['final_cost'] = round(float(cost), 4)
    return cur_w, cur_q, diag


def _project_collision_escape_seed(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: HandKinematicModel,
    init_wrist: np.ndarray,
    init_q: np.ndarray,
    *,
    obj_geom_to_oi: Mapping[int, int],
    static_geom_set: set[int],
    collides: Any,
    cfg: ContactRetargetConfig,
    is_t0: bool,
    max_steps: int = 5,
    opposing_slide_sign: float = 0.0,
    fixed_obstacle_geoms: set[int] | None = None,
    active_dof_mask: np.ndarray | None = None,
    lock_ref_wrist: np.ndarray | None = None,
    deadline_monotonic: float | None = None,
    table_z_m: float | None = None,
    arm_reach_result: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-collision geometric escape projection for deep-penetration / opposing-obstacle seeds.

    Uses exact MuJoCo contact normals and analytical Jacobians (zero pose/contact-attraction terms)
    to project penetrating hand geoms cleanly outside obstacles. When ``opposing_slide_sign != 0``
    and a hand geom is squeezed between two opposing obstacle faces (``dot(push_a, push_b) < -0.35``),
    adds a pure geometric lateral slide along ``opposing_slide_sign * normalize(push_a x push_b)``
    (or root-directed tangent when strictly antipodal) to escape the opposing-normal saddle point.
    """
    n_dof = len(hm.dof_indices)
    n_j = len(hm.joint_ids)
    q_adrs = list(hm.joint_qadrs)
    dof_idx = list(hm.dof_indices)
    lo_lim = hm.joint_limits[:, 0]
    hi_lim = hm.joint_limits[:, 1]
    hand_geom_set = set(hm.collision_geom_ids)
    static_target = float(cfg.static_min_dist_t0_m if is_t0 else cfg.static_min_dist_m)

    mask = (
        np.ones(n_dof, dtype=bool)
        if active_dof_mask is None
        else np.asarray(active_dof_mask, dtype=bool).reshape(n_dof)
    )
    active_cols = np.flatnonzero(mask)
    locked_q_mask = (~mask[6:]) if n_j else np.zeros(0, dtype=bool)
    wrist_any_active = bool(np.any(mask[:6]))

    raw_init_w = np.asarray(init_wrist, dtype=np.float64).copy()
    lock_ref_w = raw_init_w if lock_ref_wrist is None else np.asarray(lock_ref_wrist, dtype=np.float64).copy()
    raw_init_q = np.asarray(init_q, dtype=np.float64).copy()
    cur_w = raw_init_w.copy()
    if wrist_any_active:
        for ax_i in range(3):
            if not bool(mask[ax_i]):
                cur_w[ax_i, 3] = lock_ref_w[ax_i, 3]
        cur_w[:3, :3] = _project_rotation_to_active_axes(cur_w[:3, :3], lock_ref_w[:3, :3], mask[3:6])
    cur_q = np.clip(raw_init_q, lo_lim, hi_lim)
    if n_j and np.any(locked_q_mask):
        cur_q[locked_q_mask] = raw_init_q[locked_q_mask]
    if len(active_cols) == 0:
        return cur_w, cur_q

    jacp_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    ft_buf = np.zeros(6, dtype=np.float64)
    dq_full = np.zeros(int(model.nv), dtype=np.float64)
    constraints_profile = normalize_retarget_constraints_profile(
        getattr(cfg, 'retarget_constraints_profile', None)
    )
    is_kin_bounded = is_kinematic_bounded_profile(constraints_profile)
    is_v2 = (constraints_profile == 'kinematic_bounded_v2')
    geom_to_chain = build_geom_to_chain_map(hm) if is_v2 else {}
    if is_kin_bounded:
        # Prioritize finger joint retraction & ray/normal wrist translation over wrist rotation.
        damp_diag = np.concatenate((
            np.full(3, DEFAULT_WRIST_BOUNDS.escape_wrist_trans_damp, dtype=np.float64),
            np.full(3, DEFAULT_WRIST_BOUNDS.escape_wrist_rot_damp, dtype=np.float64),
            np.full(n_j, DEFAULT_WRIST_BOUNDS.escape_finger_joint_damp, dtype=np.float64),
        ))
        esc_rot_step_max = DEFAULT_WRIST_BOUNDS.escape_wrist_rot_step_scale * cfg.wrist_rot_step_max_rad
    else:
        # Mild step-size damping favoring finger articulation + wrist translation over wild wrist spin.
        damp_diag = np.concatenate((
            np.full(3, 12.0, dtype=np.float64),
            np.full(3, 35.0, dtype=np.float64),
            np.full(n_j, 2.0, dtype=np.float64),
        ))
        esc_rot_step_max = 1.2 * cfg.wrist_rot_step_max_rad

    def _measure_pen_state(w_m: np.ndarray, q_v: np.ndarray) -> tuple[float, float]:
        """Return ``(max_pen_m, sum_sq_pen_m2)`` using exact ``mj_geomDistance`` per active pair.

        Using exact ``mj_geomDistance`` prevents MuJoCo's multi-contact rim clipping from
        reporting a non-monotonic apparent penetration increase while a capsule climbs out of a rim.
        """
        _set_free_qpos(data, hm.free_qadr, w_m)
        if n_j:
            data.qpos[q_adrs] = q_v
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        pair_pen: dict[tuple[int, int], float] = {}
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            d_c = float(c.dist)
            if d_c >= 0.0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
            active = False
            if (in1 and g2 in obj_geom_to_oi) or (in2 and g1 in obj_geom_to_oi):
                active = True
            elif (in1 and g2 in static_geom_set) or (in2 and g1 in static_geom_set):
                active = True
            elif fixed_obstacle_geoms and ((in1 and g2 in fixed_obstacle_geoms) or (in2 and g1 in fixed_obstacle_geoms)):
                active = True
            elif in1 and in2 and collides(g1, g2):
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                bp = (b1, b2) if b1 < b2 else (b2, b1)
                if bp not in hm.adjacent_body_pairs:
                    active = True
                elif d_c < float(cfg.self_adj_deep_dist_m):
                    active = True
            if not active:
                continue
            pk = (g1, g2) if g1 < g2 else (g2, g1)
            prev_p = pair_pen.get(pk, 0.0)
            is_adj_self = (
                in1 and in2 and collides(g1, g2)
                and ((min(int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])),
                      max(int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2]))) in hm.adjacent_body_pairs)
            )
            pen_v = (float(cfg.self_adj_deep_dist_m) - d_c) if is_adj_self else -d_c
            if pk not in pair_pen:
                gd = float(mujoco.mj_geomDistance(model, data, pk[0], pk[1], 0.05, ft_buf))
                if is_adj_self:
                    if gd < float(cfg.self_adj_deep_dist_m):
                        pen_v = max(pen_v, float(cfg.self_adj_deep_dist_m) - gd)
                elif gd < 0.0:
                    pen_v = max(pen_v, -gd)
            if pen_v > prev_p:
                pair_pen[pk] = pen_v
        if not pair_pen:
            return 0.0, 0.0
        vals = list(pair_pen.values())
        return max(vals), float(sum(v * v for v in vals))

    cur_pen, cur_sq = _measure_pen_state(cur_w, cur_q)
    best_esc_w, best_esc_q = cur_w.copy(), cur_q.copy()
    best_esc_pen, best_esc_sq = cur_pen, cur_sq
    best_esc_clamped = (
        detect_data_opposing_clamp(
            model, data, hm, obj_geom_to_oi, static_geom_set,
            fixed_obstacle_geoms=fixed_obstacle_geoms,
            min_pen_m=0.0 if (is_t0 and is_v2) else max(0.0, -float(cfg.obj_min_dist_m)),
        )[0]
        if is_v2 else False
    )
    escape_done_pen = 0.0 if (is_t0 and (is_v2 or bool(getattr(cfg, 't0_zero_penetration', False)))) else 0.0003
    for _ in range(max(0, int(max_steps))):
        _check_deadline(deadline_monotonic, 'escape_projection')
        if cur_pen <= escape_done_pen:
            break
        rows_J: list[np.ndarray] = []
        rows_r: list[np.ndarray] = []
        pushes_by_hg: dict[int, list[tuple[float, np.ndarray, np.ndarray]]] = {}
        push_contacts: list[PushContact] = []
        seen_obj_pairs: set[tuple[int, int]] = set()

        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            dist = float(c.dist)
            in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
            if not (in1 or in2):
                continue
            normal = np.asarray(c.frame[:3], dtype=np.float64)
            nm = float(np.linalg.norm(normal))
            if nm <= 1e-9:
                continue
            normal = normal / nm
            pos_c = np.asarray(c.pos, dtype=np.float64)

            if (in1 and g2 in obj_geom_to_oi) or (in2 and g1 in obj_geom_to_oi):
                hg = g1 if in1 else g2
                og = g2 if in1 else g1
                target_d = 0.0015
                if dist >= target_d:
                    continue
                push = -normal if hg == g1 else normal
                if dist < 0.0:
                    pushes_by_hg.setdefault(hg, []).append((-dist, push, pos_c))
                    if is_v2:
                        push_contacts.append(PushContact(
                            pen_m=-dist,
                            push_normal=push,
                            pos_world=pos_c.copy(),
                            hand_geom_id=hg,
                            chain_id=geom_to_chain.get(hg, 'palm'),
                        ))
                jacp_buf.fill(0.0)
                mujoco.mj_jac(model, data, jacp_buf, None, pos_c, int(model.geom_bodyid[hg]))
                w_c = 1500.0 if dist >= -0.002 else 3000.0
                rows_r.append(np.array([w_c * (target_d - dist)], dtype=np.float64))
                rows_J.append((w_c * (push @ jacp_buf[:, dof_idx]))[None, :])
                # Also add exact mj_geomDistance escape normal once per deeply rim-clipped pair.
                pk = (hg, og)
                if dist < 0.0 and pk not in seen_obj_pairs:
                    seen_obj_pairs.add(pk)
                    ft_buf.fill(0.0)
                    gd = float(mujoco.mj_geomDistance(model, data, hg, og, 0.05, ft_buf))
                    if gd < dist - 0.0005:
                        # For penetrating geoms, fromto points from witness on hg -> witness on og;
                        # separating hg from og moves along -(ft[3:6] - ft[:3]) = ft[:3] - ft[3:6] when gd > 0,
                        # or +(ft[3:6] - ft[:3]) when gd < 0 (inverted penetration witnesses).
                        dv = ft_buf[3:6] - ft_buf[:3]
                        dn = float(np.linalg.norm(dv))
                        if dn > 1e-7:
                            push_gd = dv / dn
                            if is_v2:
                                # Orient push_gd with the MuJoCo contact normal push rather than hull centroid.
                                if float(np.dot(push_gd, push)) < 0.0:
                                    push_gd = -push_gd
                            elif float(np.dot(push_gd, data.geom_xpos[hg] - data.geom_xpos[og])) < 0.0:
                                push_gd = -push_gd
                            jacp_buf.fill(0.0)
                            mujoco.mj_jac(model, data, jacp_buf, None, ft_buf[:3], int(model.geom_bodyid[hg]))
                            w_gd = 2400.0
                            rows_r.append(np.array([w_gd * (target_d - gd)], dtype=np.float64))
                            rows_J.append((w_gd * (push_gd @ jacp_buf[:, dof_idx]))[None, :])
            elif (in1 and g2 in static_geom_set) or (in2 and g1 in static_geom_set):
                hg = g1 if in1 else g2
                target_d = static_target + 0.001
                if dist >= target_d:
                    continue
                push = -normal if hg == g1 else normal
                if dist < 0.0:
                    pushes_by_hg.setdefault(hg, []).append((-dist, push, pos_c))
                    if is_v2:
                        push_contacts.append(PushContact(
                            pen_m=-dist,
                            push_normal=push,
                            pos_world=pos_c.copy(),
                            hand_geom_id=hg,
                            chain_id=geom_to_chain.get(hg, 'palm'),
                        ))
                jacp_buf.fill(0.0)
                mujoco.mj_jac(model, data, jacp_buf, None, pos_c, int(model.geom_bodyid[hg]))
                w_c = 2200.0
                rows_r.append(np.array([w_c * (target_d - dist)], dtype=np.float64))
                rows_J.append((w_c * (push @ jacp_buf[:, dof_idx]))[None, :])
            elif fixed_obstacle_geoms and ((in1 and g2 in fixed_obstacle_geoms) or (in2 and g1 in fixed_obstacle_geoms)):
                hg = g1 if in1 else g2
                target_d = cfg.bimanual_min_dist_m + 0.001
                if dist >= target_d:
                    continue
                push = -normal if hg == g1 else normal
                if dist < 0.0:
                    pushes_by_hg.setdefault(hg, []).append((-dist, push, pos_c))
                    if is_v2:
                        push_contacts.append(PushContact(
                            pen_m=-dist,
                            push_normal=push,
                            pos_world=pos_c.copy(),
                            hand_geom_id=hg,
                            chain_id=geom_to_chain.get(hg, 'palm'),
                        ))
                jacp_buf.fill(0.0)
                mujoco.mj_jac(model, data, jacp_buf, None, pos_c, int(model.geom_bodyid[hg]))
                w_c = 2200.0
                rows_r.append(np.array([w_c * (target_d - dist)], dtype=np.float64))
                rows_J.append((w_c * (push @ jacp_buf[:, dof_idx]))[None, :])
            elif in1 and in2 and collides(g1, g2):
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                bp = (b1, b2) if b1 < b2 else (b2, b1)
                if bp in hm.adjacent_body_pairs:
                    target_adj = float(cfg.self_adj_deep_dist_m)
                    if dist >= target_adj:
                        continue
                    jacp_buf.fill(0.0)
                    mujoco.mj_jac(model, data, jacp_buf, None, pos_c, b1)
                    j1 = jacp_buf[:, dof_idx].copy()
                    jacp_buf.fill(0.0)
                    mujoco.mj_jac(model, data, jacp_buf, None, pos_c, b2)
                    j2 = jacp_buf[:, dof_idx].copy()
                    w_c = 1800.0
                    rows_r.append(np.array([w_c * (target_adj - dist)], dtype=np.float64))
                    rows_J.append((w_c * (normal @ (j2 - j1)))[None, :])
                    continue
                if dist >= cfg.self_non_adj_min_dist_m:
                    continue
                jacp_buf.fill(0.0)
                mujoco.mj_jac(model, data, jacp_buf, None, pos_c, b1)
                j1 = jacp_buf[:, dof_idx].copy()
                jacp_buf.fill(0.0)
                mujoco.mj_jac(model, data, jacp_buf, None, pos_c, b2)
                j2 = jacp_buf[:, dof_idx].copy()
                w_c = 1800.0
                rows_r.append(np.array([w_c * (cfg.self_non_adj_min_dist_m - dist)], dtype=np.float64))
                rows_J.append((w_c * (normal @ (j2 - j1)))[None, :])

        # Opposing-obstacle detection: when a hand geom is squeezed between opposing faces
        # (dot(push_a, push_b) < -0.35), add a pure geometric lateral slide orthogonal to both faces
        # to escape the opposing-normal saddle trap without assuming joint sign/limit conventions.
        if opposing_slide_sign != 0.0:
            if is_v2:
                use_secondary = abs(float(opposing_slide_sign)) > 1.5
                slide_dir_sign = 1.0 if float(opposing_slide_sign) > 0.0 else -1.0
                for cl in detect_opposing_clamps(push_contacts, include_cross_chain_fallback=True):
                    u_prim, u_sec = compute_escape_tangent_basis(
                        cl.a.push_normal,
                        cl.b.push_normal,
                        cl.a.pos_world,
                        cl.b.pos_world,
                        data.xpos[hm.root_body_id],
                    )
                    u_lat = (u_sec if use_secondary else u_prim) * slide_dir_sign
                    if float(np.linalg.norm(u_lat)) <= 1e-4:
                        continue
                    slide_m = min(0.018, 2.5 * max(cl.a.pen_m, cl.b.pen_m) + 0.006)
                    w_lat = 900.0
                    # Apply the same lateral tangent slide to both clamped bodies (deduped if same geom).
                    targets_slide = (
                        ((cl.a.pos_world, cl.a.hand_geom_id),)
                        if cl.a.hand_geom_id == cl.b.hand_geom_id
                        else ((cl.a.pos_world, cl.a.hand_geom_id), (cl.b.pos_world, cl.b.hand_geom_id))
                    )
                    for pos_k, hgk in targets_slide:
                        jacp_buf.fill(0.0)
                        mujoco.mj_jac(model, data, jacp_buf, None, pos_k, int(model.geom_bodyid[hgk]))
                        rows_r.append(np.array([w_lat * slide_m], dtype=np.float64))
                        rows_J.append((w_lat * (u_lat @ jacp_buf[:, dof_idx]))[None, :])
            else:
                for hg, plist in pushes_by_hg.items():
                    if len(plist) < 2:
                        continue
                    best_pair = None
                    min_dot = -0.35
                    for ia in range(len(plist)):
                        for ib in range(ia + 1, len(plist)):
                            dv = float(np.dot(plist[ia][1], plist[ib][1]))
                            if dv < min_dot:
                                min_dot = dv
                                best_pair = (plist[ia], plist[ib])
                    if best_pair is None:
                        continue
                    (pa_d, pa_n, pa_pos), (pb_d, pb_n, _) = best_pair
                    bid_h = int(model.geom_bodyid[hg])
                    lat = np.cross(pa_n, pb_n)
                    ln = float(np.linalg.norm(lat))
                    if ln > 1e-4:
                        u_lat = (lat / ln) * float(opposing_slide_sign)
                    else:
                        # Strictly antipodal walls: slide along tangent pointing toward the hand root.
                        back = data.xpos[hm.root_body_id] - data.geom_xpos[hg]
                        back = back - float(np.dot(back, pa_n)) * pa_n
                        bn = float(np.linalg.norm(back))
                        u_lat = (back / bn) * float(opposing_slide_sign) if bn > 1e-5 else np.zeros(3, dtype=np.float64)
                    if float(np.linalg.norm(u_lat)) > 1e-4:
                        jacp_buf.fill(0.0)
                        mujoco.mj_jac(model, data, jacp_buf, None, pa_pos, bid_h)
                        slide_m = min(0.018, 2.5 * max(pa_d, pb_d) + 0.006)
                        w_lat = 900.0
                        rows_r.append(np.array([w_lat * slide_m], dtype=np.float64))
                        rows_J.append((w_lat * (u_lat @ jacp_buf[:, dof_idx]))[None, :])

        if is_kin_bounded:
            rom_r, rom_J, _ = wrist_rom_residuals_and_jac(
                raw_init_w[:3, :3],
                cur_w[:3, :3],
                hm.side,
                need_jac=True,
                n_h_dof=n_dof,
                pose_relax=1.0,
            )
            w_anchor = float(DEFAULT_WRIST_BOUNDS.escape_rom_anchor_weight)
            e_anchor = _rot_err_body_local(cur_w[:3, :3], raw_init_w[:3, :3])
            rows_r.append(w_anchor * e_anchor)
            jr_anchor = np.zeros((3, n_dof), dtype=np.float64)
            jr_anchor[:, 3:6] = np.eye(3, dtype=np.float64) * w_anchor
            rows_J.append(jr_anchor)
            rows_r.extend(rom_r)
            rows_J.extend(rom_J)
            if arm_reach_result is not None:
                env_r, env_J, _ = fr3_wrist_envelope_residuals_and_jac(
                    cur_w,
                    hm.side,
                    need_jac=True,
                    n_h_dof=n_dof,
                    table_z_m=table_z_m,
                    arm_reach_result=arm_reach_result,
                )
                rows_r.extend(env_r)
                rows_J.extend(env_J)

        if not rows_r:
            break
        J_c = np.vstack(rows_J)
        r_c = np.concatenate(rows_r)
        step_lo = np.empty(n_dof, dtype=np.float64)
        step_hi = np.empty(n_dof, dtype=np.float64)
        step_lo[:3] = -1.5 * cfg.wrist_pos_step_max_m
        step_hi[:3] = 1.5 * cfg.wrist_pos_step_max_m
        step_lo[3:6] = -esc_rot_step_max
        step_hi[3:6] = esc_rot_step_max
        if n_j:
            step_lo[6:] = np.maximum(-1.5 * cfg.joint_step_max_rad, lo_lim - cur_q)
            step_hi[6:] = np.minimum(1.5 * cfg.joint_step_max_rad, hi_lim - cur_q)

        dx_act = _solve_box_lm_step(
            J_c[:, active_cols], r_c, damp_diag[active_cols],
            step_lo[active_cols], step_hi[active_cols],
        )
        if float(np.linalg.norm(dx_act)) < 1e-7:
            break
        dx = np.zeros(n_dof, dtype=np.float64)
        dx[active_cols] = dx_act
        qpos_saved = data.qpos.copy()
        improved = False
        saddle_fallback: tuple[np.ndarray, np.ndarray, float, float] | None = None
        for alpha in (1.0, 0.5, 0.25):
            _check_deadline(deadline_monotonic, 'escape_linesearch')
            qt = qpos_saved.copy()
            dq_full.fill(0.0)
            dq_full[dof_idx] = alpha * dx
            mujoco.mj_integratePos(model, qt, dq_full, 1.0)
            if n_j:
                qv = np.clip(qt[q_adrs], lo_lim, hi_lim)
                if np.any(locked_q_mask):
                    qv[locked_q_mask] = raw_init_q[locked_q_mask]
                qt[q_adrs] = qv
            else:
                qv = cur_q.copy()
            wt = (
                _pose_from_free_qpos(qt[hm.free_qadr:hm.free_qadr + 7])
                if wrist_any_active else cur_w.copy()
            )
            if wrist_any_active:
                for ax_i in range(3):
                    if not bool(mask[ax_i]):
                        wt[ax_i, 3] = lock_ref_w[ax_i, 3]
                wt[:3, :3] = _project_rotation_to_active_axes(wt[:3, :3], lock_ref_w[:3, :3], mask[3:6])
                if is_kin_bounded:
                    # Cap cumulative escape wrist rotation at AAOS minimum single-axis ROM (radial deviation = 20 deg)
                    # so penetration escape prefers finger joint retraction & wrist translation over twisting.
                    rel_esc = _rot_err_body_local(raw_init_w[:3, :3], wt[:3, :3])
                    rel_esc_norm = float(np.linalg.norm(rel_esc))
                    max_esc_rot = float(DEFAULT_WRIST_BOUNDS.radial_deviation_hard_rad)
                    if rel_esc_norm > max_esc_rot > 1e-6:
                        wt[:3, :3] = raw_init_w[:3, :3] @ Rotation.from_rotvec(rel_esc * (max_esc_rot / rel_esc_norm)).as_matrix()
                        wt[:3, :3] = _project_rotation_to_active_axes(wt[:3, :3], lock_ref_w[:3, :3], mask[3:6])
            pen_try, sq_try = _measure_pen_state(wt, qv)
            clamped_try = (
                detect_data_opposing_clamp(
                    model, data, hm, obj_geom_to_oi, static_geom_set,
                    fixed_obstacle_geoms=fixed_obstacle_geoms,
                    min_pen_m=0.0 if (is_t0 and is_v2) else max(0.0, -float(cfg.obj_min_dist_m)),
                )[0]
                if is_v2 else False
            )
            if is_v2 and (
                (not clamped_try and best_esc_clamped and pen_try <= best_esc_pen + 0.0005)
                or (clamped_try == best_esc_clamped and (pen_try < best_esc_pen - 1e-5 or (pen_try <= best_esc_pen + 1e-5 and sq_try < best_esc_sq)))
                or (pen_try < best_esc_pen - 0.0005)
            ):
                best_esc_w, best_esc_q = wt.copy(), qv.copy()
                best_esc_pen, best_esc_sq, best_esc_clamped = pen_try, sq_try, clamped_try
            if (
                pen_try < cur_pen - 1e-5
                or (sq_try < cur_sq * 0.995 and pen_try <= cur_pen + 0.0005)
                or (opposing_slide_sign != 0.0 and alpha == 1.0 and pen_try <= cur_pen + 0.001)
            ):
                cur_w, cur_q, cur_pen, cur_sq = wt, qv, pen_try, sq_try
                improved = True
                break
            if (
                is_v2
                and opposing_slide_sign != 0.0
                and alpha == 1.0
                and math.isfinite(pen_try)
                and pen_try <= best_esc_pen + 1.5 * float(cfg.wrist_pos_step_max_m)
            ):
                saddle_fallback = (wt, qv, pen_try, sq_try)
        if not improved and saddle_fallback is not None:
            cur_w, cur_q, cur_pen, cur_sq = saddle_fallback
            _measure_pen_state(cur_w, cur_q)
            improved = True
        if not improved:
            break
    if is_v2:
        return best_esc_w, best_esc_q
    return cur_w, cur_q


def _eval_standard_hand_objective(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: HandKinematicModel,
    targets: HumanHandTargets,
    frame_idx: int,
    w_mat: np.ndarray,
    q_vec: np.ndarray,
    *,
    q_ref_t: np.ndarray | None,
    prev_wrist: np.ndarray | None,
    prev_q: np.ndarray | None,
    smooth_wrist: np.ndarray | None,
    smooth_q: np.ndarray | None,
    dt_scale: float,
    cfg: ContactRetargetConfig,
    obj_geoms_by_oi: Mapping[int, tuple[np.ndarray, np.ndarray]],
    obj_geom_to_oi: Mapping[int, int],
    static_geom_ids: Sequence[int],
    static_geom_set: set[int],
    collides: Any,
    is_t0: bool,
    point_targets: Sequence[GeometricPointTarget] | None = None,
    surface_targets: Sequence[GeometricSurfaceTarget] | None = None,
    fixed_obstacle_geoms: set[int] | None = None,
    fixed_obstacle_arr: tuple[np.ndarray, np.ndarray] | None = None,
    table_z_m: float | None = None,
    arm_reach_result: Mapping[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Evaluate a candidate ``(w_mat, q_vec)`` on the exact unperturbed standard objective."""
    _set_free_qpos(data, hm.free_qadr, w_mat)
    if hm.joint_qadrs:
        data.qpos[list(hm.joint_qadrs)] = q_vec
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_collision(model, data)
    rows_J: list[np.ndarray] = []
    rows_r: list[np.ndarray] = []
    diag = _append_hand_residuals(
        model, data, hm, targets, frame_idx,
        dof_col_offset=0, total_dofs=len(hm.dof_indices), cfg=cfg,
        obj_geoms_by_oi=obj_geoms_by_oi,
        obj_geom_to_oi=obj_geom_to_oi,
        static_geom_ids=static_geom_ids,
        static_geom_set=static_geom_set,
        q_ref_t=q_ref_t,
        prev_wrist=prev_wrist, prev_q=prev_q,
        smooth_wrist=smooth_wrist, smooth_q=smooth_q,
        dt_scale=dt_scale, need_jac=False,
        rows_J=rows_J, rows_r=rows_r,
        jacp_buf=np.zeros((3, int(model.nv)), dtype=np.float64),
        jacr_buf=np.zeros((3, int(model.nv)), dtype=np.float64),
        ft_buf=np.zeros(6, dtype=np.float64),
        collides=collides, is_t0=is_t0,
        pen_boost=1.0, smooth_relax=1.0, pose_relax=1.0,
        suppressed_contact_fingers=None,
        point_targets=point_targets,
        surface_targets=surface_targets,
        fixed_obstacle_geoms=fixed_obstacle_geoms,
        fixed_obstacle_arr=fixed_obstacle_arr,
        table_z_m=table_z_m,
        arm_reach_result=arm_reach_result,
    )
    r_vec = np.concatenate(rows_r) if rows_r else np.zeros(1, dtype=np.float64)
    std_cost = 0.5 * float(np.dot(r_vec, r_vec))
    diag['final_cost'] = round(std_cost, 4)
    return std_cost, diag


def _polish_outlier_hand_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: HandKinematicModel,
    targets: HumanHandTargets,
    frame_idx: int,
    *,
    cur_w: np.ndarray,
    cur_q: np.ndarray,
    cur_diag: Mapping[str, Any],
    q_ref_t: np.ndarray | None,
    prev_wrist: np.ndarray | None,
    prev_q: np.ndarray | None,
    smooth_wrist: np.ndarray | None,
    smooth_q: np.ndarray | None,
    dt_scale: float,
    cfg: ContactRetargetConfig,
    obj_geoms_by_oi: Mapping[int, tuple[np.ndarray, np.ndarray]],
    obj_geom_to_oi: Mapping[int, int],
    static_geom_ids: Sequence[int],
    static_geom_set: set[int],
    collides: Any,
    is_t0: bool,
    point_targets: Sequence[GeometricPointTarget] | None = None,
    surface_targets: Sequence[GeometricSurfaceTarget] | None = None,
    fixed_obstacle_geoms: set[int] | None = None,
    fixed_obstacle_arr: tuple[np.ndarray, np.ndarray] | None = None,
    active_dof_mask: np.ndarray | None = None,
    lock_ref_wrist: np.ndarray | None = None,
    deadline_monotonic: float | None = None,
    table_z_m: float | None = None,
    arm_reach_result: Mapping[str, Any] | None = None,
    topology_ref_w: np.ndarray | None = None,
    topology_ref_q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Multi-candidate monotone penetration-escape polish ranked on ONE unified standard objective.

    Stage A: High-priority continuous LM polish with boosted collision barrier and relaxed pose/smoothness.
    Stage B: Pure-collision geometric escape seeds (direct normal projection + bidirectional
             ``±normalize(push_a x push_b)`` opposing-obstacle lateral escape seeds).

    Every candidate (including the unpolished initial pose) is evaluated on the exact same
    unperturbed standard objective (``pen_boost=1, smooth_relax=1, pose_relax=1, suppressed=None``)
    so tie-breaking and monotone acceptance are strictly comparable and auditable.
    """
    adj_pen_limit_mm = abs(float(cfg.self_adj_deep_dist_m)) * 1000.0
    is_v2_polish = (
        normalize_retarget_constraints_profile(getattr(cfg, 'retarget_constraints_profile', None))
        == 'kinematic_bounded_v2'
    )

    def _needs_more(d_row: Mapping[str, Any]) -> bool:
        ho_mm = float(d_row.get('hand_obj_pen_mm', 0.0))
        if (
            ho_mm > cfg.outlier_obj_pen_trigger_mm
            or float(d_row.get('self_non_adj_pen_mm', 0.0)) > cfg.outlier_self_pen_trigger_mm
            or float(d_row.get('self_adj_pen_mm', 0.0)) > adj_pen_limit_mm
            or float(d_row.get('hand_table_pen_mm', 0.0)) > cfg.outlier_table_pen_trigger_mm
        ):
            return True
        if bool(getattr(cfg, 't0_zero_penetration', False)) and is_t0 and ho_mm > 0.0:
            return True
        if is_v2_polish:
            fh_mm = float(d_row.get('fixed_hand_pen_mm', 0.0))
            if fh_mm > float(cfg.outlier_self_pen_trigger_mm):
                return True
            if is_t0 and (ho_mm > 0.0 or fh_mm > float(cfg.outlier_self_pen_target_mm)):
                return True
            if bool(d_row.get('has_opposing_clamp', False)):
                return True
        return False

    def _rank(d_std: Mapping[str, Any], std_cost: float) -> tuple[float, ...]:
        return rank_polish_candidate(
            d_std, std_cost, cfg=cfg, is_t0=is_t0, is_v2_polish=is_v2_polish,
        )

    def _eval_std(w_m: np.ndarray, q_v: np.ndarray) -> tuple[float, dict[str, Any]]:
        return _eval_standard_hand_objective(
            model, data, hm, targets, frame_idx, w_m, q_v,
            q_ref_t=q_ref_t,
            prev_wrist=prev_wrist, prev_q=prev_q,
            smooth_wrist=smooth_wrist, smooth_q=smooth_q,
            dt_scale=dt_scale, cfg=cfg,
            obj_geoms_by_oi=obj_geoms_by_oi,
            obj_geom_to_oi=obj_geom_to_oi,
            static_geom_ids=static_geom_ids, static_geom_set=static_geom_set,
            collides=collides, is_t0=is_t0,
            point_targets=point_targets,
            surface_targets=surface_targets,
            fixed_obstacle_geoms=fixed_obstacle_geoms,
            fixed_obstacle_arr=fixed_obstacle_arr,
            table_z_m=table_z_m,
            arm_reach_result=arm_reach_result,
        )

    best_w = np.asarray(cur_w, dtype=np.float64).copy()
    best_q = np.asarray(cur_q, dtype=np.float64).copy()
    topo_ref_w_eff = np.asarray(topology_ref_w if topology_ref_w is not None else best_w, dtype=np.float64).copy()
    topo_ref_q_eff = np.asarray(topology_ref_q if topology_ref_q is not None else best_q, dtype=np.float64).copy()
    init_std_cost, init_std_diag = _eval_std(best_w, best_q)
    init_std_diag['iters'] = int(cur_diag.get('iters', 0))
    init_std_diag['iterations_completed'] = int(cur_diag.get('iterations_completed', cur_diag.get('iters', 0)))
    init_std_diag['optimizer_stop_reason'] = cur_diag.get('optimizer_stop_reason')
    init_std_diag['converged'] = bool(cur_diag.get('converged', False))
    best_diag = dict(init_std_diag)
    best_std_cost = float(init_std_cost)
    best_rank = _rank(best_diag, best_std_cost)

    pen_before = dict(
        hand_obj_pen_mm=float(best_diag.get('hand_obj_pen_mm', 0.0)),
        hand_table_pen_mm=float(best_diag.get('hand_table_pen_mm', 0.0)),
        self_non_adj_pen_mm=float(best_diag.get('self_non_adj_pen_mm', 0.0)),
        self_adj_pen_mm=float(best_diag.get('self_adj_pen_mm', 0.0)),
    )
    if is_v2_polish and fixed_obstacle_geoms:
        pen_before['fixed_hand_pen_mm'] = float(best_diag.get('fixed_hand_pen_mm', 0.0))
    selected_seed = 'initial'
    selection_reason = 'initial_retained'
    attempts: list[dict[str, Any]] = []
    seeds_tried = 0
    max_seeds = max(0, int(cfg.outlier_max_seeds))

    def _accept_candidate(
        seed_name: str,
        w_try: np.ndarray,
        q_try: np.ndarray,
        *,
        iters: int = 0,
        iterations_completed: int = 0,
        optimizer_stop_reason: Any = None,
        converged: bool = False,
    ) -> None:
        nonlocal best_w, best_q, best_diag, best_std_cost, best_rank, selected_seed, selection_reason
        std_cost_try, d_std_try = _eval_std(w_try, q_try)
        d_std_try['iters'] = int(iters)
        d_std_try['iterations_completed'] = int(iterations_completed)
        d_std_try['optimizer_stop_reason'] = optimizer_stop_reason
        d_std_try['converged'] = bool(converged)
        r_try = _rank(d_std_try, std_cost_try)
        topo_rejected = False
        topo_reason = "ok"
        if is_v2_polish and seed_name.startswith("stage_b_"):
            topo_chk = assess_contact_topology_preservation(
                model,
                data,
                hm,
                targets,
                frame_idx,
                cand_w=w_try,
                cand_q=q_try,
                ref_w=topo_ref_w_eff,
                ref_q=topo_ref_q_eff,
                obj_geom_to_oi=obj_geom_to_oi,
                collides=collides,
                finger_names_ordered=FINGERS,
                point_targets=point_targets,
                surface_targets=surface_targets,
            )
            topo_rejected = not topo_chk.preserved
            topo_reason = topo_chk.reason
        accepted = bool((not topo_rejected) and (r_try < best_rank))
        att_row = dict(
            seed=seed_name,
            hand_obj_pen_mm=float(d_std_try.get('hand_obj_pen_mm', 0.0)),
            hand_table_pen_mm=float(d_std_try.get('hand_table_pen_mm', 0.0)),
            self_non_adj_pen_mm=float(d_std_try.get('self_non_adj_pen_mm', 0.0)),
            self_adj_pen_mm=float(d_std_try.get('self_adj_pen_mm', 0.0)),
            standard_cost=round(float(std_cost_try), 4),
            rank_excess_mm=float(r_try[0]),
            rank_max_pen_mm=float(r_try[-2]),
            accepted=accepted,
            rejected_topology_swap=topo_rejected,
            topology_guard_reason=topo_reason,
        )
        if is_v2_polish and fixed_obstacle_geoms:
            att_row['fixed_hand_pen_mm'] = float(d_std_try.get('fixed_hand_pen_mm', 0.0))
        attempts.append(att_row)
        if accepted:
            if r_try[:-1] < best_rank[:-1]:
                selection_reason = 'reduced_penetration'
            else:
                selection_reason = 'lower_standard_cost_at_equal_penetration'
            best_w, best_q, best_diag, best_std_cost, best_rank = (
                w_try, q_try, d_std_try, std_cost_try, r_try,
            )
            selected_seed = seed_name

    def _try_polish_seed(
        seed_name: str,
        seed_w: np.ndarray,
        seed_q: np.ndarray,
        *,
        pose_relax: float,
        suppressed_fingers: frozenset[str] | None = None,
        seed_limit: int | None = None,
    ) -> None:
        nonlocal seeds_tried
        eff_lim = max_seeds if seed_limit is None else seed_limit
        if seeds_tried >= eff_lim:
            return
        seeds_tried += 1
        _check_deadline(deadline_monotonic, 'outlier_polish', frame_idx)
        w_try, q_try, d_solve = _solve_single_hand_frame(
            model, data, hm, targets, frame_idx,
            init_wrist=seed_w, init_q=seed_q,
            q_ref_t=q_ref_t,
            prev_wrist=prev_wrist, prev_q=prev_q,
            smooth_wrist=smooth_wrist, smooth_q=smooth_q,
            dt_scale=dt_scale, max_iters=cfg.max_iters_outlier_polish,
            cfg=cfg,
            obj_geoms_by_oi=obj_geoms_by_oi,
            obj_geom_to_oi=obj_geom_to_oi,
            static_geom_ids=static_geom_ids, static_geom_set=static_geom_set,
            collides=collides, is_t0=is_t0,
            pen_boost=cfg.outlier_pen_boost,
            smooth_relax=cfg.outlier_smooth_relax,
            pose_relax=pose_relax,
            suppressed_contact_fingers=suppressed_fingers,
            point_targets=point_targets,
            surface_targets=surface_targets,
            fixed_obstacle_geoms=fixed_obstacle_geoms,
            fixed_obstacle_arr=fixed_obstacle_arr,
            active_dof_mask=active_dof_mask,
            lock_ref_wrist=lock_ref_wrist,
            deadline_monotonic=deadline_monotonic,
            table_z_m=table_z_m,
            arm_reach_result=arm_reach_result,
        )
        _accept_candidate(
            seed_name,
            w_try,
            q_try,
            iters=int(d_solve.get('iters', 0)),
            iterations_completed=int(d_solve.get('iterations_completed', d_solve.get('iters', 0))),
            optimizer_stop_reason=d_solve.get('optimizer_stop_reason'),
            converged=bool(d_solve.get('converged', False)),
        )

    def _detect_deep_penetrating_fingers(w_m: np.ndarray, q_v: np.ndarray) -> frozenset[str]:
        _set_free_qpos(data, hm.free_qadr, w_m)
        if hm.joint_qadrs:
            data.qpos[list(hm.joint_qadrs)] = q_v
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        geom_to_finger: dict[int, str] = {}
        for fname, fc in hm.fingers.items():
            for dg in fc.digit_geom_ids:
                geom_to_finger[dg] = fname
            geom_to_finger[fc.tip_geom_id] = fname
        bad: set[str] = set()
        thresh_m = -abs(float(cfg.outlier_deep_finger_thresh_mm)) * 1e-3
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            if float(c.dist) >= thresh_m:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in geom_to_finger and (g2 in obj_geom_to_oi or g2 in static_geom_set):
                bad.add(geom_to_finger[g1])
            elif g2 in geom_to_finger and (g1 in obj_geom_to_oi or g1 in static_geom_set):
                bad.add(geom_to_finger[g2])
        return frozenset(bad)

    def _finalize() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        pen_after = dict(
            hand_obj_pen_mm=float(best_diag.get('hand_obj_pen_mm', 0.0)),
            hand_table_pen_mm=float(best_diag.get('hand_table_pen_mm', 0.0)),
            self_non_adj_pen_mm=float(best_diag.get('self_non_adj_pen_mm', 0.0)),
            self_adj_pen_mm=float(best_diag.get('self_adj_pen_mm', 0.0)),
        )
        if is_v2_polish and fixed_obstacle_geoms:
            pen_after['fixed_hand_pen_mm'] = float(best_diag.get('fixed_hand_pen_mm', 0.0))
        best_diag['polish_audit'] = dict(
            pen_before_mm=pen_before,
            pen_after_mm=pen_after,
            standard_cost_before=round(float(init_std_cost), 4),
            standard_cost_after=round(float(best_std_cost), 4),
            selected_seed=selected_seed,
            selection_reason=selection_reason,
            attempts=attempts,
        )
        return best_w, best_q, best_diag

    # Stage A: High-priority continuous polish directly from current pose.
    _try_polish_seed('stage_a_continuous', best_w, best_q, pose_relax=cfg.outlier_pose_relax)
    if not _needs_more(best_diag) or seeds_tried >= max_seeds:
        return _finalize()

    # Stage B: Pure-collision geometric escape seeds (direct projection + bidirectional tangent slides).
    base_w, base_q = best_w.copy(), best_q.copy()
    deep_fingers = _detect_deep_penetrating_fingers(base_w, base_q)
    clamp_chains = (
        frozenset(str(x) for x in (best_diag.get('opposing_clamp_chains') or ()))
        if is_v2_polish else frozenset()
    )
    suppressed_b = (deep_fingers | clamp_chains) if (deep_fingers or clamp_chains) else None
    has_clamp_b = bool(is_v2_polish and best_diag.get('has_opposing_clamp', False))
    default_max_seeds = int(ContactRetargetConfig.outlier_max_seeds)
    default_escape_steps = int(ContactRetargetConfig.outlier_escape_steps)
    # Respect any caller-lowered/zero outlier_max_seeds or outlier_escape_steps strictly;
    # only add the explicit orthogonal tangent budget when caller keeps >= default cap.
    if has_clamp_b and max_seeds >= default_max_seeds:
        eff_max_seeds = max_seeds + max(0, int(cfg.outlier_clamp_extra_seeds))
    else:
        eff_max_seeds = max_seeds
    raw_esc_steps = max(0, int(cfg.outlier_escape_steps))
    if has_clamp_b and raw_esc_steps >= default_escape_steps:
        eff_escape_steps = max(raw_esc_steps, max(0, int(cfg.outlier_clamp_escape_steps)))
    else:
        eff_escape_steps = raw_esc_steps
    escape_plan: tuple[tuple[str, float], ...] = (
        (
            ('stage_b_direct_projection', 0.0),
            ('stage_b_opposing_slide_pos', +1.0),
            ('stage_b_opposing_slide_neg', -1.0),
            ('stage_b_opposing_orth_pos', +2.0),
            ('stage_b_opposing_orth_neg', -2.0),
        )
        if has_clamp_b
        else (
            ('stage_b_direct_projection', 0.0),
            ('stage_b_opposing_slide_pos', +1.0),
            ('stage_b_opposing_slide_neg', -1.0),
        )
    )
    for seed_name, slide_sign in escape_plan:
        if seeds_tried >= eff_max_seeds:
            break
        esc_w, esc_q = _project_collision_escape_seed(
            model, data, hm, base_w, base_q,
            obj_geom_to_oi=obj_geom_to_oi,
            static_geom_set=static_geom_set,
            collides=collides, cfg=cfg, is_t0=is_t0,
            max_steps=eff_escape_steps,
            opposing_slide_sign=slide_sign,
            fixed_obstacle_geoms=fixed_obstacle_geoms,
            active_dof_mask=active_dof_mask,
            lock_ref_wrist=lock_ref_wrist,
            deadline_monotonic=deadline_monotonic,
            table_z_m=table_z_m,
            arm_reach_result=arm_reach_result,
        )
        _try_polish_seed(
            seed_name,
            esc_w, esc_q,
            pose_relax=max(cfg.outlier_pose_relax, cfg.outlier_escape_pose_relax),
            suppressed_fingers=suppressed_b,
            seed_limit=eff_max_seeds,
        )
        # Under v2, if LM polish re-entered penetration/clamp relative to the clean escape seed,
        # also evaluate the direct escape seed on the exact same unified objective & rank.
        if is_v2_polish and _needs_more(best_diag):
            _accept_candidate(
                f'{seed_name}_raw_escape',
                esc_w,
                esc_q,
                iters=0,
                iterations_completed=0,
                optimizer_stop_reason='direct_escape_seed',
                converged=True,
            )
        if not _needs_more(best_diag):
            return _finalize()

    return _finalize()


def _resolve_bimanual_collision_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hand_models: Sequence[HandKinematicModel],
    targets_list: Sequence[HumanHandTargets],
    frame_idx: int,
    *,
    init_wrists: Sequence[np.ndarray],
    init_qs: Sequence[np.ndarray],
    q_refs: Sequence[np.ndarray | None],
    smooth_wrists: Sequence[np.ndarray | None],
    smooth_qs: Sequence[np.ndarray | None],
    cfg: ContactRetargetConfig,
    obj_geoms_by_oi: Mapping[int, tuple[np.ndarray, np.ndarray]],
    obj_geom_to_oi: Mapping[int, int],
    static_geom_ids: Sequence[int],
    static_geom_set: set[int],
    collides: Any,
    is_t0: bool,
    point_targets_by_hand: Sequence[Sequence[GeometricPointTarget] | None] | None = None,
    surface_targets_by_hand: Sequence[Sequence[GeometricSurfaceTarget] | None] | None = None,
    fixed_obstacle_geoms: set[int] | None = None,
    fixed_obstacle_arr: tuple[np.ndarray, np.ndarray] | None = None,
    active_dof_masks: Sequence[np.ndarray | None] | None = None,
    lock_ref_wrists: Sequence[np.ndarray] | None = None,
    deadline_monotonic: float | None = None,
    table_z_m: float | None = None,
    arm_reach_results: Sequence[Mapping[str, Any] | None] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], float, list[dict[str, Any]]]:
    """Coupled 56-DoF (28*H) LM push-apart solve for frames with inter-hand penetration."""
    offsets: list[int] = []
    total_dofs = 0
    masks_h: list[np.ndarray] = []
    for hi, hm in enumerate(hand_models):
        offsets.append(total_dofs)
        nd = len(hm.dof_indices)
        total_dofs += nd
        raw_m = active_dof_masks[hi] if (active_dof_masks is not None and hi < len(active_dof_masks)) else None
        m_arr = np.ones(nd, dtype=bool) if raw_m is None else np.asarray(raw_m, dtype=bool).reshape(nd)
        masks_h.append(m_arr)

    concat_mask = np.concatenate(masks_h) if masks_h else np.zeros(0, dtype=bool)
    active_cols = np.flatnonzero(concat_mask)

    raw_init_ws = [np.asarray(w, dtype=np.float64).copy() for w in init_wrists]
    lock_ref_ws = (
        [np.asarray(w, dtype=np.float64).copy() for w in lock_ref_wrists]
        if lock_ref_wrists is not None else raw_init_ws
    )
    raw_init_qs = [np.asarray(q, dtype=np.float64).copy() for q in init_qs]
    cur_ws = [w.copy() for w in raw_init_ws]
    cur_qs: list[np.ndarray] = []
    for hi, (q, hm) in enumerate(zip(raw_init_qs, hand_models)):
        qc = np.clip(q, hm.joint_limits[:, 0], hm.joint_limits[:, 1])
        locked_q = ~masks_h[hi][6:]
        if len(locked_q) and np.any(locked_q):
            qc[locked_q] = q[locked_q]
        cur_qs.append(qc)

    hand_geom_owner: dict[int, int] = {
        g: hi for hi, hm in enumerate(hand_models) for g in hm.collision_geom_ids
    }
    jacp_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    jacr_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    ft_buf = np.zeros(6, dtype=np.float64)
    dq_full = np.zeros(int(model.nv), dtype=np.float64)
    lm_floor = np.concatenate([
        np.concatenate((
            np.full(3, 1.0, dtype=np.float64),
            np.full(3, 0.25, dtype=np.float64),
            np.full(len(hm.joint_ids), 0.10, dtype=np.float64),
        )) ** 2
        for hm in hand_models
    ])
    bi_is_v2 = (
        normalize_retarget_constraints_profile(getattr(cfg, 'retarget_constraints_profile', None))
        == 'kinematic_bounded_v2'
    )
    w_bi = 1.0 / max(cfg.sigma_pen_bimanual_m, 1e-6)
    w_bi_deep = 2.0 * w_bi

    def _eval(ws: Sequence[np.ndarray], qs: Sequence[np.ndarray], need_jac: bool):
        for hm, w_m, q_v in zip(hand_models, ws, qs):
            _set_free_qpos(data, hm.free_qadr, w_m)
            if hm.joint_qadrs:
                data.qpos[list(hm.joint_qadrs)] = q_v
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)

        rows_J: list[np.ndarray] = []
        rows_r: list[np.ndarray] = []
        hand_diags: list[dict[str, Any]] = []
        for hi, hm in enumerate(hand_models):
            pts_h = point_targets_by_hand[hi] if (point_targets_by_hand is not None and hi < len(point_targets_by_hand)) else None
            surfs_h = surface_targets_by_hand[hi] if (surface_targets_by_hand is not None and hi < len(surface_targets_by_hand)) else None
            diag_h = _append_hand_residuals(
                model, data, hm, targets_list[hi], frame_idx,
                dof_col_offset=offsets[hi], total_dofs=total_dofs, cfg=cfg,
                obj_geoms_by_oi=obj_geoms_by_oi,
                obj_geom_to_oi=obj_geom_to_oi,
                static_geom_ids=static_geom_ids,
                static_geom_set=static_geom_set,
                q_ref_t=q_refs[hi],
                prev_wrist=None, prev_q=None,
                smooth_wrist=smooth_wrists[hi], smooth_q=smooth_qs[hi],
                dt_scale=1.0, need_jac=need_jac,
                rows_J=rows_J, rows_r=rows_r,
                jacp_buf=jacp_buf, jacr_buf=jacr_buf, ft_buf=ft_buf,
                collides=collides, is_t0=is_t0,
                pen_boost=(cfg.outlier_pen_boost if bi_is_v2 else 1.0),
                point_targets=pts_h,
                surface_targets=surfs_h,
                fixed_obstacle_geoms=fixed_obstacle_geoms,
                fixed_obstacle_arr=fixed_obstacle_arr,
                table_z_m=table_z_m,
                arm_reach_result=(arm_reach_results[hi] if (arm_reach_results is not None and hi < len(arm_reach_results)) else None),
            )
            hand_diags.append(diag_h)

        max_bi_pen = 0.0
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            h1 = hand_geom_owner.get(g1)
            h2 = hand_geom_owner.get(g2)
            if h1 is None or h2 is None or h1 == h2:
                continue
            dist = float(c.dist)
            if dist < 0.0:
                max_bi_pen = max(max_bi_pen, -dist)
            if dist >= cfg.bimanual_min_dist_m:
                continue
            normal = np.asarray(c.frame[:3], dtype=np.float64)
            n_mag = float(np.linalg.norm(normal))
            if n_mag <= 1e-9:
                continue
            normal = normal / n_mag
            pos_c = np.asarray(c.pos, dtype=np.float64)
            j_row = None
            if need_jac:
                j_row = np.zeros(total_dofs, dtype=np.float64)
                jacp_buf.fill(0.0)
                mujoco.mj_jac(model, data, jacp_buf, None, pos_c, int(model.geom_bodyid[g1]))
                hm1 = hand_models[h1]
                j_row[offsets[h1]:offsets[h1] + len(hm1.dof_indices)] -= normal @ jacp_buf[:, list(hm1.dof_indices)]
                jacp_buf.fill(0.0)
                mujoco.mj_jac(model, data, jacp_buf, None, pos_c, int(model.geom_bodyid[g2]))
                hm2 = hand_models[h2]
                j_row[offsets[h2]:offsets[h2] + len(hm2.dof_indices)] += normal @ jacp_buf[:, list(hm2.dof_indices)]
            rows_r.append(np.array([w_bi * (cfg.bimanual_min_dist_m - dist)], dtype=np.float64))
            if need_jac and j_row is not None:
                rows_J.append((w_bi * j_row)[None, :])
            if dist < 0.0:
                rows_r.append(np.array([w_bi_deep * (-dist)], dtype=np.float64))
                if need_jac and j_row is not None:
                    rows_J.append((w_bi_deep * j_row)[None, :])

        r_vec = np.concatenate(rows_r) if rows_r else np.zeros(1, dtype=np.float64)
        J_mat = np.vstack(rows_J) if (need_jac and rows_J) else None
        return J_mat, r_vec, 0.5 * float(np.dot(r_vec, r_vec)), max_bi_pen, hand_diags

    _check_deadline(deadline_monotonic, 'bimanual_init', frame_idx)
    if len(active_cols) == 0:
        _, _, _, max_bi, cur_diags = _eval(cur_ws, cur_qs, need_jac=False)
        return cur_ws, cur_qs, max_bi * 1000.0, cur_diags

    lam = float(cfg.damping_init)
    J, r, cost, max_bi, cur_diags = _eval(cur_ws, cur_qs, need_jac=True)
    bi_rot_step = (
        DEFAULT_WRIST_BOUNDS.lm_wrist_rot_step_scale * cfg.wrist_rot_step_max_rad
        if normalize_retarget_constraints_profile(getattr(cfg, 'retarget_constraints_profile', None)) == 'kinematic_bounded_v1'
        else cfg.wrist_rot_step_max_rad
    )
    for it in range(int(cfg.max_iters_bimanual)):
        _check_deadline(deadline_monotonic, 'bimanual_iter', frame_idx)
        if max_bi <= 0.0002:
            break
        lb = np.empty(total_dofs, dtype=np.float64)
        ub = np.empty(total_dofs, dtype=np.float64)
        for hi, hm in enumerate(hand_models):
            c0 = offsets[hi]
            lb[c0:c0 + 3] = -cfg.wrist_pos_step_max_m
            ub[c0:c0 + 3] = cfg.wrist_pos_step_max_m
            lb[c0 + 3:c0 + 6] = -bi_rot_step
            ub[c0 + 3:c0 + 6] = bi_rot_step
            n_j = len(hm.joint_ids)
            if n_j:
                lb[c0 + 6:c0 + 6 + n_j] = np.maximum(-cfg.joint_step_max_rad, hm.joint_limits[:, 0] - cur_qs[hi])
                ub[c0 + 6:c0 + 6 + n_j] = np.minimum(cfg.joint_step_max_rad, hm.joint_limits[:, 1] - cur_qs[hi])

        qpos_saved = data.qpos.copy()
        J_act = J[:, active_cols]
        jtj_diag = np.einsum('ij,ij->j', J_act, J_act)
        damp_base = np.maximum(jtj_diag, lm_floor[active_cols])
        lb_act = lb[active_cols]
        ub_act = ub[active_cols]
        accepted = False
        for bt in range(7):
            _check_deadline(deadline_monotonic, 'bimanual_linesearch', frame_idx)
            trust_scale = 0.6 ** bt if bt >= 2 else 1.0
            dx_act = _solve_box_lm_step(
                J_act, r, lam * damp_base,
                lb_act * trust_scale, ub_act * trust_scale,
            )
            if float(np.linalg.norm(dx_act)) < 1e-8:
                break
            dx = np.zeros(total_dofs, dtype=np.float64)
            dx[active_cols] = dx_act
            qpos_trial = qpos_saved.copy()
            dq_full.fill(0.0)
            for hi, hm in enumerate(hand_models):
                c0 = offsets[hi]
                dq_full[list(hm.dof_indices)] = dx[c0:c0 + len(hm.dof_indices)]
            mujoco.mj_integratePos(model, qpos_trial, dq_full, 1.0)
            ws_try: list[np.ndarray] = []
            qs_try: list[np.ndarray] = []
            for hi, hm in enumerate(hand_models):
                if hm.joint_qadrs:
                    q_v = np.clip(qpos_trial[list(hm.joint_qadrs)], hm.joint_limits[:, 0], hm.joint_limits[:, 1])
                    locked_q = ~masks_h[hi][6:]
                    if np.any(locked_q):
                        q_v[locked_q] = raw_init_qs[hi][locked_q]
                    qpos_trial[list(hm.joint_qadrs)] = q_v
                else:
                    q_v = cur_qs[hi].copy()
                w_v = (
                    _pose_from_free_qpos(qpos_trial[hm.free_qadr:hm.free_qadr + 7])
                    if bool(np.any(masks_h[hi][:6])) else cur_ws[hi].copy()
                )
                if bool(np.any(masks_h[hi][:6])):
                    for ax_i in range(3):
                        if not bool(masks_h[hi][ax_i]):
                            w_v[ax_i, 3] = lock_ref_ws[hi][ax_i, 3]
                    w_v[:3, :3] = _project_rotation_to_active_axes(
                        w_v[:3, :3], lock_ref_ws[hi][:3, :3], masks_h[hi][3:6],
                    )
                ws_try.append(w_v)
                qs_try.append(q_v)
            _, _, cost_try, bi_try, diags_try = _eval(ws_try, qs_try, need_jac=False)
            if cost_try < cost - 1e-10:
                cur_ws, cur_qs = ws_try, qs_try
                cost, max_bi, cur_diags = cost_try, bi_try, diags_try
                lam = max(cfg.damping_min, lam * 0.4)
                accepted = True
                break
            lam = min(cfg.damping_max, lam * 6.0)
        if not accepted:
            break
        if it < cfg.max_iters_bimanual - 1:
            _check_deadline(deadline_monotonic, 'bimanual_iter', frame_idx)
            J, r, cost, max_bi, cur_diags = _eval(cur_ws, cur_qs, need_jac=True)

    return cur_ws, cur_qs, max_bi * 1000.0, cur_diags


def _resolve_object_body_ids(
    model: mujoco.MjModel,
    hand_models: Sequence[HandKinematicModel],
    *,
    object_poses: np.ndarray | None,
    object_body_ids: Sequence[int] | None,
    obj_bindings: Sequence[Mapping[str, Any]] | None,
    object_ids: Sequence[str] | None,
    n_f: int,
    extra_hand_roots: set[int] | None = None,
) -> tuple[list[int], list[str] | None, np.ndarray | None]:
    resolved_obj_ids: list[str] | None = None
    if object_ids is not None:
        resolved_obj_ids = [str(x) for x in object_ids]
    elif obj_bindings is not None:
        resolved_obj_ids = [str(o.get('id', f'obj_{oi}')) for oi, o in enumerate(obj_bindings)]

    explicit_obj_binding = (object_body_ids is not None) or (obj_bindings is not None)
    if object_body_ids is not None:
        obj_bids = [int(b) for b in object_body_ids]
    elif obj_bindings is not None:
        obj_bids = [int(o['body_id']) for o in obj_bindings]
    else:
        hand_root_set = {hm.root_body_id for hm in hand_models} | set(_seq_or_empty(extra_hand_roots))
        obj_bids = [
            int(model.jnt_bodyid[j])
            for j in range(int(model.njnt))
            if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
            and int(model.jnt_bodyid[j]) not in hand_root_set
        ]

    n_o = 0 if object_poses is None else int(np.asarray(object_poses).shape[1])
    obj_p = None if (object_poses is None or n_o == 0) else np.asarray(object_poses, dtype=np.float64)
    if obj_p is not None:
        if obj_p.ndim != 4 or obj_p.shape[0] != n_f or obj_p.shape[2:] != (4, 4):
            raise ValueError(f'object_poses must have shape ({n_f}, O, 4, 4), got {obj_p.shape}')
        if len(obj_bids) != n_o:
            if not explicit_obj_binding and resolved_obj_ids is not None and len(resolved_obj_ids) == n_o:
                bid_names = {
                    bid: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or '')
                    for bid in obj_bids
                }
                mapped_bids: list[int] = []
                used_bids: set[int] = set()
                for oid in resolved_obj_ids:
                    exact = [b for b in obj_bids if bid_names[b] == oid and b not in used_bids]
                    if len(exact) == 1:
                        mapped_bids.append(exact[0])
                        used_bids.add(exact[0])
                        continue
                    norm_oid = _norm_token(oid)
                    suffix = [
                        b for b in obj_bids
                        if b not in used_bids
                        and (
                            _norm_token(bid_names[b]) == norm_oid
                            or _norm_token(bid_names[b]).endswith('_' + norm_oid)
                        )
                    ]
                    if len(suffix) == 1:
                        mapped_bids.append(suffix[0])
                        used_bids.add(suffix[0])
                        continue
                    raise ValueError(
                        f'Cannot uniquely map object_id {oid!r} among auto-discovered free bodies '
                        f'{[bid_names[b] for b in obj_bids]} (object_poses has {n_o} objects); '
                        f'pass explicit object_body_ids.'
                    )
                obj_bids = mapped_bids
            else:
                raise ValueError(
                    f'object_poses has {n_o} objects but resolved {len(obj_bids)} object_body_ids; '
                    f'refusing silent truncation.'
                )
    return obj_bids, resolved_obj_ids, obj_p


def solve_bimanual_geometric_targets_28dof(
    model: mujoco.MjModel,
    hand_sides: Sequence[str],
    *,
    n_frames: int,
    init_wrists: np.ndarray | None = None,
    init_q: np.ndarray | None = None,
    wrist_targets: Mapping[str, np.ndarray] | np.ndarray | None = None,
    point_targets: Sequence[GeometricPointTarget] | None = None,
    surface_targets: Sequence[GeometricSurfaceTarget] | None = None,
    human_targets_by_hand: Mapping[str, HumanHandTargets] | None = None,
    object_poses: np.ndarray | None = None,
    object_body_ids: Sequence[int] | None = None,
    object_surfaces: Sequence[TriangleSurfaceIndex | MuJoCoGeomSurfaceIndex | None] | None = None,
    object_valid: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    hand_bindings: Sequence[Mapping[str, Any]] | None = None,
    hand_models: Sequence[HandKinematicModel] | None = None,
    obj_bindings: Sequence[Mapping[str, Any]] | None = None,
    static_geom_ids: Sequence[int] | None = None,
    embodiment: Any | None = None,
    whole_hand_contract: Mapping[str, Any] | None = None,
    object_ids: Sequence[str] | None = None,
    lock_first_frame: bool = False,
    unselected_hand_states: Sequence[Mapping[str, Any]] | None = None,
    active_dof_mask: Mapping[str, np.ndarray] | Sequence[np.ndarray | None] | np.ndarray | None = None,
    allow_escape_multiseed: bool = True,
    global_sample_indices: Sequence[int] | np.ndarray | None = None,
    enable_startup_guard: bool = True,
    base_qpos: np.ndarray | None = None,
    passive_joint_qadrs: Sequence[int] | None = None,
    passive_joint_positions: np.ndarray | None = None,
    deadline_monotonic: float | None = None,
    config: ContactRetargetConfig | None = None,
) -> Retarget28DoFResult:
    """Shared white-box 28-DoF geometric & contact retargeting core (human-free or human-guided).

    Supports:
      - Pure robot geometric targets (`wrist_targets`, `point_targets`, `surface_targets`) with zero
        fabricated 21-keypoint human hand data (`human_targets_by_hand=None`).
      - Optional human-extracted targets (`human_targets_by_hand`) from Pass 1 or verified synced keypoints.
      - Strict `lock_first_frame`, `unselected_hand_states` (real obstacle geometry, never parked away),
        and `active_dof_mask` enforced inside every LM step of Sweep 1, Sweep 2, outlier polish, and
        bimanual collision push-apart.
      - Explicit single-seed online mode (`allow_escape_multiseed=False`) and cooperative `deadline_monotonic`.
    """
    t0_wall = time.perf_counter()
    cfg = config or ContactRetargetConfig()
    constraints_profile = normalize_retarget_constraints_profile(
        getattr(cfg, 'retarget_constraints_profile', None)
    )
    sides = tuple(str(s).strip().lower() for s in hand_sides)
    n_h = len(sides)
    n_f = int(n_frames)
    if n_h == 0:
        raise ValueError('hand_sides must be non-empty')
    if n_f <= 0:
        raise ValueError(f'n_frames must be >= 1, got {n_f}')

    raw_pj_qadrs = tuple(passive_joint_qadrs or ())
    if any(isinstance(q, (bool, np.bool_)) for q in raw_pj_qadrs):
        raise ValueError('passive_joint_qadrs must contain integer qpos addresses, not bool')
    pj_qadrs: tuple[int, ...] = tuple(int(q) for q in raw_pj_qadrs)
    pj_pos_arr: np.ndarray | None = None
    if pj_qadrs or passive_joint_positions is not None:
        if not pj_qadrs or passive_joint_positions is None:
            raise ValueError('passive_joint_qadrs and passive_joint_positions must both be provided together')
        if isinstance(passive_joint_positions, (bool, np.bool_)):
            raise ValueError('passive_joint_positions must contain finite numbers, not bool')
        if isinstance(passive_joint_positions, (list, tuple)):
            _stk = list(passive_joint_positions)
            while _stk:
                _it = _stk.pop()
                if isinstance(_it, (bool, np.bool_)):
                    raise ValueError('passive_joint_positions must contain finite numbers, not bool')
                if isinstance(_it, (list, tuple)):
                    _stk.extend(_it)
        raw_pj_pos = np.asarray(passive_joint_positions)
        if raw_pj_pos.dtype == np.bool_ or (
            raw_pj_pos.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in raw_pj_pos.flat)
        ):
            raise ValueError('passive_joint_positions must contain finite numbers, not bool')
        pj_pos_arr = np.asarray(raw_pj_pos, dtype=np.float64)
        if pj_pos_arr.shape != (n_f, len(pj_qadrs)) or not bool(np.isfinite(pj_pos_arr).all()):
            raise ValueError(
                f'passive_joint_positions must be finite with shape ({n_f}, {len(pj_qadrs)}), got {pj_pos_arr.shape}'
            )
        for qadr in pj_qadrs:
            if not (0 <= qadr < int(model.nq)):
                raise ValueError(f'passive_joint_qadr {qadr} out of bounds for model.nq={int(model.nq)}')

    if hand_models is not None:
        h_models = list(hand_models)
        if len(h_models) != n_h:
            raise ValueError(f'hand_models length ({len(h_models)}) != hand_sides length ({n_h})')
    else:
        h_models = [
            resolve_hand_kinematic_model(
                model,
                side,
                hand_binding=hand_bindings[hi] if (hand_bindings is not None and hi < len(hand_bindings)) else None,
                embodiment=embodiment,
                whole_hand_contract=whole_hand_contract,
            )
            for hi, side in enumerate(sides)
        ]

    # Resolve unselected hands kept as real collision obstacles (never parked away).
    resolved_unselected: list[tuple[HandKinematicModel, np.ndarray, np.ndarray]] = []
    unselected_bodies: set[int] = set()
    unselected_roots: set[int] = set()
    base_fixed_obs_geoms: set[int] = set()
    for uh in _seq_or_empty(unselected_hand_states):
        if not isinstance(uh, Mapping):
            continue
        uh_hm = uh.get('hand_model')
        if uh_hm is None:
            uh_hm = resolve_hand_kinematic_model(
                model,
                str(uh['side']),
                hand_binding=uh.get('hand_binding'),
                embodiment=embodiment,
                whole_hand_contract=whole_hand_contract,
            )
        uh_w = np.asarray(uh['wrists'], dtype=np.float64)
        if uh_w.shape == (4, 4):
            uh_w = np.broadcast_to(uh_w[None], (n_f, 4, 4)).copy()
        elif uh_w.shape != (n_f, 4, 4):
            raise ValueError(f'unselected hand wrists must have shape ({n_f}, 4, 4) or (4, 4), got {uh_w.shape}')
        uh_q = np.asarray(uh['q'], dtype=np.float64)
        nj_u = len(uh_hm.joint_ids)
        if uh_q.shape == (nj_u,):
            uh_q = np.broadcast_to(uh_q[None], (n_f, nj_u)).copy()
        elif uh_q.shape != (n_f, nj_u):
            raise ValueError(f'unselected hand q must have shape ({n_f}, {nj_u}) or ({nj_u},), got {uh_q.shape}')
        resolved_unselected.append((uh_hm, uh_w, uh_q))
        unselected_bodies.update(uh_hm.body_ids)
        unselected_roots.add(uh_hm.root_body_id)
        base_fixed_obs_geoms.update(uh_hm.collision_geom_ids)

    obj_bids, resolved_obj_ids, obj_p = _resolve_object_body_ids(
        model,
        h_models,
        object_poses=object_poses,
        object_body_ids=object_body_ids,
        obj_bindings=obj_bindings,
        object_ids=object_ids,
        n_f=n_f,
        extra_hand_roots=unselected_roots,
    )
    obj_v = None if object_valid is None else np.asarray(object_valid, dtype=bool)

    obj_free_qadrs: list[int] = []
    for obid in obj_bids:
        fj = next(
            (
                j for j in range(int(model.njnt))
                if int(model.jnt_bodyid[j]) == obid
                and int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
            ),
            -1,
        )
        obj_free_qadrs.append(int(model.jnt_qposadr[fj]) if fj >= 0 else -1)

    obj_geoms_by_oi, obj_geom_to_oi, static_list = _scene_geom_sets(
        model,
        h_models,
        obj_bids,
        static_geom_ids=static_geom_ids,
        extra_excluded_bodies=unselected_bodies if unselected_bodies else None,
    )
    static_set = set(static_list)
    collides = build_collision_filter(model)

    iw_arr = None if init_wrists is None else np.asarray(init_wrists, dtype=np.float64)
    if iw_arr is not None and iw_arr.shape != (n_f, n_h, 4, 4):
        raise ValueError(f'init_wrists must have shape ({n_f}, {n_h}, 4, 4), got {iw_arr.shape}')

    iq_per_hand: list[np.ndarray | None] = []
    total_j = sum(len(hm.joint_ids) for hm in h_models)
    if init_q is not None:
        iq_arr = np.asarray(init_q, dtype=np.float64)
        if iq_arr.shape != (n_f, total_j):
            raise ValueError(f'init_q must have shape ({n_f}, {total_j}), got {iq_arr.shape}')
        cursor = 0
        for hm in h_models:
            nj = len(hm.joint_ids)
            iq_per_hand.append(iq_arr[:, cursor:cursor + nj].copy())
            cursor += nj
    else:
        iq_per_hand = [None for _ in h_models]

    if lock_first_frame and (iw_arr is None or any(q_h is None for q_h in iq_per_hand)):
        raise ValueError('lock_first_frame=True requires explicit init_wrists and init_q')

    # Normalize per-hand active_dof_mask (enforced across Sweep 1, Sweep 2, outlier polish, and bimanual coupling).
    masks_per_hand: list[np.ndarray] = []
    if active_dof_mask is None:
        masks_per_hand = [np.ones(len(hm.dof_indices), dtype=bool) for hm in h_models]
    elif isinstance(active_dof_mask, Mapping):
        for hi, (side, hm) in enumerate(zip(sides, h_models)):
            nd = len(hm.dof_indices)
            raw_m = active_dof_mask.get(side)
            masks_per_hand.append(np.ones(nd, dtype=bool) if raw_m is None else np.asarray(raw_m, dtype=bool).reshape(nd).copy())
    elif isinstance(active_dof_mask, np.ndarray) and active_dof_mask.ndim == 1 and n_h == 1:
        masks_per_hand = [np.asarray(active_dof_mask, dtype=bool).reshape(len(h_models[0].dof_indices)).copy()]
    else:
        seq_m = list(active_dof_mask)
        if len(seq_m) != n_h:
            raise ValueError(f'active_dof_mask length ({len(seq_m)}) != n_hands ({n_h})')
        for hi, hm in enumerate(h_models):
            nd = len(hm.dof_indices)
            raw_m = seq_m[hi]
            masks_per_hand.append(np.ones(nd, dtype=bool) if raw_m is None else np.asarray(raw_m, dtype=bool).reshape(nd).copy())

    ts_arr: np.ndarray | None = None
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if len(ts_arr) != n_f:
            raise ValueError(f'timestamps must have length {n_f}, got {len(ts_arr)}')
        if not np.isfinite(ts_arr).all():
            raise ValueError('timestamps must be finite')
        if n_f >= 2:
            raw_dts = np.diff(ts_arr)
            if np.any(raw_dts < 0.0):
                bad_idx = int(np.flatnonzero(raw_dts < 0.0)[0])
                raise ValueError(
                    f'timestamps must be monotonically non-decreasing; '
                    f'found dt={float(raw_dts[bad_idx]):.6f}s at index {bad_idx}->{bad_idx + 1}'
                )
            dts = np.maximum(1e-3, raw_dts)
            dt_scales = np.sqrt(np.clip(dts / (1.0 / 30.0), 0.15, 4.0))
        else:
            dt_scales = np.ones(0, dtype=np.float64)
    else:
        dt_scales = np.ones(max(0, n_f - 1), dtype=np.float64)

    gsi_arr: np.ndarray | None = None
    if global_sample_indices is not None:
        gsi_arr = np.asarray(global_sample_indices, dtype=np.int64).reshape(-1)
        if len(gsi_arr) != n_f:
            raise ValueError(f'global_sample_indices must have length {n_f}, got {len(gsi_arr)}')

    def _is_frame_t0(t_idx: int) -> bool:
        if gsi_arr is not None:
            return bool(enable_startup_guard and int(gsi_arr[t_idx]) == 0)
        return bool(enable_startup_guard and t_idx == 0)

    # Assemble per-hand HumanHandTargets (either human-derived or pure empty geometry container).
    targets_list: list[HumanHandTargets] = []
    for hi, side in enumerate(sides):
        ht = human_targets_by_hand.get(side) if isinstance(human_targets_by_hand, Mapping) else None
        wt_override: np.ndarray | None = None
        if isinstance(wrist_targets, Mapping) and side in wrist_targets and wrist_targets[side] is not None:
            wt_raw = np.asarray(wrist_targets[side], dtype=np.float64)
            wt_override = np.broadcast_to(wt_raw[None], (n_f, 4, 4)).copy() if wt_raw.shape == (4, 4) else wt_raw.reshape(n_f, 4, 4).copy()
        elif isinstance(wrist_targets, np.ndarray):
            if wrist_targets.shape == (n_f, n_h, 4, 4):
                wt_override = np.asarray(wrist_targets[:, hi], dtype=np.float64).copy()
            elif n_h == 1 and wrist_targets.shape == (n_f, 4, 4):
                wt_override = np.asarray(wrist_targets, dtype=np.float64).copy()

        if ht is not None:
            if wt_override is not None:
                ht = HumanHandTargets(
                    side=ht.side,
                    anatomical_bases=ht.anatomical_bases,
                    wrist_rot_offset=ht.wrist_rot_offset,
                    wrist_pos_offset_local=ht.wrist_pos_offset_local,
                    wrist_target_poses=wt_override,
                    contact_weights=ht.contact_weights,
                    contact_points_world=ht.contact_points_world,
                    contact_normals_world=ht.contact_normals_world,
                    contact_obj_indices=ht.contact_obj_indices,
                    contact_signed_dists_m=ht.contact_signed_dists_m,
                    bone_unit_dirs=ht.bone_unit_dirs,
                    bone_dir_valid=ht.bone_dir_valid,
                    finger_unit_dirs=ht.finger_unit_dirs,
                    finger_dir_valid=ht.finger_dir_valid,
                    palm_tip_unit_dirs=ht.palm_tip_unit_dirs,
                    palm_tip_dir_valid=ht.palm_tip_dir_valid,
                    tip_pair_weights=ht.tip_pair_weights,
                    tip_pair_human_dists_m=ht.tip_pair_human_dists_m,
                    tip_pair_target_gap_m=ht.tip_pair_target_gap_m,
                    hand_valid=ht.hand_valid,
                )
            targets_list.append(ht)
        else:
            if wt_override is not None:
                wt_use = wt_override
            elif iw_arr is not None:
                wt_use = iw_arr[:, hi].copy()
            else:
                raise ValueError(f'Pure geometric solve for hand {side!r} requires init_wrists or wrist_targets')
            targets_list.append(make_empty_human_targets(side, n_f, wt_use))

    # Partition explicit robot point & surface targets per hand.
    pts_by_hand: list[list[GeometricPointTarget]] = [[] for _ in range(n_h)]
    side_to_hi = {s: hi for hi, s in enumerate(sides)}
    for pt in _seq_or_empty(point_targets):
        hi_t = side_to_hi.get(str(pt.hand).strip().lower())
        if hi_t is None:
            raise ValueError(f'GeometricPointTarget hand {pt.hand!r} not in active hand_sides {sides}')
        pts_by_hand[hi_t].append(pt)
    surfs_by_hand: list[list[GeometricSurfaceTarget]] = [[] for _ in range(n_h)]
    for st in _seq_or_empty(surface_targets):
        hi_t = side_to_hi.get(str(st.hand).strip().lower())
        if hi_t is None:
            raise ValueError(f'GeometricSurfaceTarget hand {st.hand!r} not in active hand_sides {sides}')
        surfs_by_hand[hi_t].append(st)

    out_wrists = np.repeat(np.eye(4, dtype=np.float64)[None, None], n_f, axis=0)
    out_wrists = np.repeat(out_wrists, n_h, axis=1)
    if iw_arr is not None:
        out_wrists[:] = iw_arr
    out_qs = [
        (iq_per_hand[hi].copy() if iq_per_hand[hi] is not None else np.zeros((n_f, len(hm.joint_ids)), dtype=np.float64))
        for hi, hm in enumerate(h_models)
    ]
    per_hand_diags: list[list[dict[str, Any]]] = [[{} for _ in range(n_f)] for _ in range(n_h)]
    completed_frames_by_hand: dict[str, int] = {s: 0 for s in sides}
    joint_names = tuple(name for hm in h_models for name in hm.joint_names)

    base_qpos_arr: np.ndarray | None = None
    if base_qpos is not None:
        bq = np.asarray(base_qpos, dtype=np.float64).reshape(-1)
        if bq.size != int(model.nq):
            raise ValueError(f'base_qpos length ({bq.size}) != model.nq ({int(model.nq)})')
        if not np.isfinite(bq).all():
            raise ValueError('base_qpos contains non-finite values')
        base_qpos_arr = bq.copy()

    data = mujoco.MjData(model)

    def _reset_working_data() -> None:
        mujoco.mj_resetData(model, data)
        if base_qpos_arr is not None:
            data.qpos[:] = base_qpos_arr

    def _set_unselected_hands_in_data(t_idx: int) -> None:
        for uh_hm, uh_w, uh_q in resolved_unselected:
            _set_free_qpos(data, uh_hm.free_qadr, uh_w[t_idx])
            if uh_hm.joint_qadrs:
                data.qpos[list(uh_hm.joint_qadrs)] = uh_q[t_idx]

    def _fixed_obs_for_hand(active_hi: int) -> tuple[set[int] | None, tuple[np.ndarray, np.ndarray] | None, list[int]]:
        """Return fixed obstacle geoms from unselected hands + any fully-locked sibling hands."""
        locked_siblings: list[int] = []
        gset: set[int] = set(base_fixed_obs_geoms)
        for other_hi, other_hm in enumerate(h_models):
            if other_hi == active_hi:
                continue
            if not np.any(masks_per_hand[other_hi]):
                locked_siblings.append(other_hi)
                gset.update(other_hm.collision_geom_ids)
        if not gset:
            return None, None, locked_siblings
        g_arr = np.asarray(sorted(gset), dtype=np.int32)
        rb_arr = model.geom_rbound[g_arr].astype(np.float64)
        return gset, (g_arr, rb_arr), locked_siblings

    def _park_movable_other_hands(active_hi: int, locked_siblings: Sequence[int]) -> None:
        locked_set = set(locked_siblings)
        for other_hi, other_hm in enumerate(h_models):
            if other_hi == active_hi or other_hi in locked_set:
                continue
            park_pose = np.eye(4, dtype=np.float64)
            park_pose[:3, 3] = np.array([50.0 + 5.0 * other_hi, 50.0, 50.0], dtype=np.float64)
            _set_free_qpos(data, other_hm.free_qadr, park_pose)

    def _set_locked_siblings_in_data(locked_siblings: Sequence[int], t_idx: int) -> None:
        for other_hi in locked_siblings:
            ohm = h_models[other_hi]
            _set_free_qpos(data, ohm.free_qadr, out_wrists[t_idx, other_hi])
            if ohm.joint_qadrs:
                data.qpos[list(ohm.joint_qadrs)] = out_qs[other_hi][t_idx]

    adj_pen_limit_mm = abs(float(cfg.self_adj_deep_dist_m)) * 1000.0
    is_v2_scene = (constraints_profile == 'kinematic_bounded_v2')

    def _needs_outlier_polish(d_row: Mapping[str, Any], *, is_t0_frame: bool = False) -> bool:
        ho_mm = float(d_row.get('hand_obj_pen_mm', 0.0))
        if (
            ho_mm > cfg.outlier_obj_pen_trigger_mm
            or float(d_row.get('self_non_adj_pen_mm', 0.0)) > cfg.outlier_self_pen_trigger_mm
            or float(d_row.get('self_adj_pen_mm', 0.0)) > adj_pen_limit_mm
            or float(d_row.get('hand_table_pen_mm', 0.0)) > cfg.outlier_table_pen_trigger_mm
        ):
            return True
        if bool(getattr(cfg, 't0_zero_penetration', False)) and is_t0_frame and ho_mm > 0.0:
            return True
        if is_v2_scene:
            fh_mm = float(d_row.get('fixed_hand_pen_mm', 0.0))
            if fh_mm > float(cfg.outlier_self_pen_trigger_mm):
                return True
            if is_t0_frame and (ho_mm > 0.0 or fh_mm > float(cfg.outlier_self_pen_target_mm)):
                return True
            if bool(d_row.get('has_opposing_clamp', False)):
                return True
        return False

    outlier_polish_frames: list[dict[str, Any]] = []
    bimanual_coupled_frames: list[int] = []
    bimanual_pen_mm = np.zeros(n_f, dtype=np.float64)
    timed_out = False
    timeout_stage: str | None = None
    timeout_frame: int | None = None

    _reset_working_data()
    mujoco.mj_kinematics(model, data)
    ref_wrist_z_init = (
        float(out_wrists[0, 0, 2, 3])
        if iw_arr is not None
        else float(targets_list[0].wrist_target_poses[0, 2, 3])
    )
    static_table_z_m = find_scene_support_z(model, data)
    if static_table_z_m is None:
        static_table_z_m = _resolve_static_table_z_m(model, data, static_list, ref_wrist_z_m=ref_wrist_z_init)
    same_frame = any(
        all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{hm.side}_fr3v2_joint{k}') >= 0 for k in range(1, 8))
        for hm in h_models
    )
    # Enforce full FR3 7-DOF arm reachability & D405 tabletop clearance strictly on robot-arm
    # scenes (same_frame=True, where `{side}_fr3v2_joint1..7` exist in `model`). External
    # floating-hand human videos (same_frame=False) keep anatomical wrist ROM, idle-chain fidelity,
    # and contact/non-penetration constraints without FR3 arm-collision wrist twisting.
    arm_kin = (
        load_arm_kinematics_for_constraints(
            table_z_m=static_table_z_m,
            min_clearance_m=DEFAULT_FR3_ENVELOPE.min_clearance_m,
        )
        if is_kinematic_bounded_profile(constraints_profile) and same_frame
        else None
    )
    arm_pos_tol_m = float(DEFAULT_FR3_ENVELOPE.pos_tol_m)
    arm_rot_tol_rad = float(DEFAULT_FR3_ENVELOPE.rot_tol_rad)
    prev_arm_q_by_hand: list[np.ndarray | None] = [None] * n_h
    arm_reach_cache: list[list[Mapping[str, Any] | None]] = [[None for _ in range(n_f)] for _ in range(n_h)]
    arm_reach_target_cache: list[list[Mapping[str, Any] | None]] = [[None for _ in range(n_f)] for _ in range(n_h)]

    def _check_arm_reach(side_name: str, w_pose: np.ndarray, prev_aq: np.ndarray | None) -> Mapping[str, Any] | None:
        if arm_kin is None:
            return None
        return check_arm_reachability_in_scene(
            arm_kin,
            side_name,
            w_pose,
            prev_arm_q=prev_aq,
            scene_origin=None,
            table_z_m=static_table_z_m,
            include_wrist_camera=True,
        )

    def _project_far_unreachable_seed(
        w_seed: np.ndarray,
        reach_res: Mapping[str, Any] | None,
        mask_h_arr: np.ndarray,
        step_budget_m: float,
    ) -> np.ndarray:
        if reach_res is None or bool(reach_res.get('reachable', True)):
            return w_seed
        pose_info = reach_res.get('nearest_reachable_pose')
        if not isinstance(pose_info, Mapping) or not bool(np.any(mask_h_arr[:6])):
            return w_seed
        tgt_pos = np.asarray(pose_info['pos_m'], dtype=np.float64)
        dist_m = float(np.linalg.norm(tgt_pos - w_seed[:3, 3]))
        # Compare directly against the real LM trust-region step budget (1e-6 m numerical zero guard).
        if dist_m <= max(step_budget_m, 1e-6):
            return w_seed
        w_proj = w_seed.copy()
        for ax_i in range(3):
            if bool(mask_h_arr[ax_i]):
                w_proj[ax_i, 3] = tgt_pos[ax_i]
        tgt_R = _quat_wxyz_to_mat(np.asarray(pose_info['quat_wxyz'], dtype=np.float64))
        w_proj[:3, :3] = _project_rotation_to_active_axes(tgt_R, w_seed[:3, :3], mask_h_arr[3:6])
        return w_proj

    def _resolve_reach_constraint(
        side_name: str,
        w_seed: np.ndarray,
        w_ref: np.ndarray,
        prev_aq: np.ndarray | None,
        hi: int,
        t_idx: int,
    ) -> Mapping[str, Any] | None:
        reach_seed = _check_arm_reach(side_name, w_seed, prev_aq)
        if reach_seed is None:
            return None
        if not reach_seed.get('reachable', True):
            return reach_seed
        if float(np.linalg.norm(w_ref[:3, 3] - w_seed[:3, 3])) > DEFAULT_FR3_ENVELOPE.ref_pose_diff_tol_m:
            reach_ref = arm_reach_target_cache[hi][t_idx]
            if reach_ref is None:
                reach_ref = _check_arm_reach(side_name, w_ref, prev_aq)
                arm_reach_target_cache[hi][t_idx] = reach_ref
            if reach_ref is not None and not reach_ref.get('reachable', True):
                return reach_ref
        return reach_seed

    def _ensure_post_solve_arm_reach(
        hm_arg: HandKinematicModel,
        targets_arg: HumanHandTargets,
        t_idx: int,
        w_sol_arg: np.ndarray,
        q_sol_arg: np.ndarray,
        diag_arg: dict[str, Any],
        *,
        q_ref_t: np.ndarray | None,
        prev_wrist: np.ndarray | None,
        prev_q: np.ndarray | None,
        smooth_wrist: np.ndarray | None,
        smooth_q: np.ndarray | None,
        dt_scale: float,
        max_iters_fallback: int,
        is_t0_flag: bool,
        pts_h: Sequence[GeometricPointTarget] | None,
        surfs_h: Sequence[GeometricSurfaceTarget] | None,
        fixed_obs_set: set[int] | None,
        fixed_obs_arr: tuple[np.ndarray, np.ndarray] | None,
        mask_h_arr: np.ndarray,
        lock_ref_w: np.ndarray,
        prev_aq: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any], Mapping[str, Any] | None]:
        reach_post = _check_arm_reach(hm_arg.side, w_sol_arg, prev_aq)
        if reach_post is not None and not reach_post.get('reachable', True) and np.any(mask_h_arr[:6]):
            pose_info = reach_post.get('nearest_reachable_pose')
            skip_negligible = False
            if isinstance(pose_info, Mapping):
                tgt_pos = np.asarray(pose_info['pos_m'], dtype=np.float64)
                tgt_R = _quat_wxyz_to_mat(np.asarray(pose_info['quat_wxyz'], dtype=np.float64))
                trans_delta_m = float(np.linalg.norm(tgt_pos - w_sol_arg[:3, 3]))
                rot_delta_rad = float(np.linalg.norm(_rot_err_body_local(w_sol_arg[:3, :3], tgt_R)))
                if (
                    trans_delta_m < DEFAULT_FR3_ENVELOPE.negligible_reach_delta_pos_m
                    and rot_delta_rad < DEFAULT_FR3_ENVELOPE.negligible_reach_delta_rot_rad
                ):
                    skip_negligible = True
            if not skip_negligible:
                pos_err1 = float(reach_post.get('pos_err_m', float('inf')))
                rot_err1 = float(reach_post.get('rot_err_rad', float('inf')))
                ik_exceeded = (pos_err1 > arm_pos_tol_m) or (rot_err1 > arm_rot_tol_rad)
                # Only project directly when actual IK reachability is exceeded, or keep step-budgeted recovery
                # when only arm clearance is marginal so object collision escape is never overwritten.
                proj_budget = 0.0 if ik_exceeded else max(1, int(max_iters_fallback)) * float(cfg.wrist_pos_step_max_m)
                w_sol_proj = _project_far_unreachable_seed(w_sol_arg, reach_post, mask_h_arr, proj_budget)
                w_sol2, q_sol2, diag2 = _solve_single_hand_frame(
                    model, data, hm_arg, targets_arg, t_idx,
                    init_wrist=w_sol_proj, init_q=q_sol_arg,
                    q_ref_t=q_ref_t,
                    prev_wrist=prev_wrist, prev_q=prev_q,
                    smooth_wrist=smooth_wrist, smooth_q=smooth_q,
                    dt_scale=dt_scale, max_iters=max(1, int(max_iters_fallback)),
                    cfg=cfg,
                    obj_geoms_by_oi=obj_geoms_by_oi,
                    obj_geom_to_oi=obj_geom_to_oi,
                    static_geom_ids=static_list, static_geom_set=static_set,
                    collides=collides, is_t0=is_t0_flag,
                    point_targets=pts_h, surface_targets=surfs_h,
                    fixed_obstacle_geoms=fixed_obs_set,
                    fixed_obstacle_arr=fixed_obs_arr,
                    active_dof_mask=mask_h_arr,
                    lock_ref_wrist=lock_ref_w,
                    deadline_monotonic=deadline_monotonic,
                    table_z_m=static_table_z_m,
                    arm_reach_result=reach_post,
                )
                reach_post2 = _check_arm_reach(hm_arg.side, w_sol2, prev_aq)
                if reach_post2 is not None:
                    pos_err2 = float(reach_post2.get('pos_err_m', float('inf')))
                    pen1 = float(diag_arg.get('hand_obj_pen_mm', 0.0))
                    pen2 = float(diag2.get('hand_obj_pen_mm', 0.0))
                    accept_re_solve = bool(reach_post2.get('reachable', False)) or (
                        pos_err2 < pos_err1 and (ik_exceeded or pen2 <= pen1 + 1e-6)
                    )
                    if accept_re_solve:
                        w_sol_arg, q_sol_arg, diag_arg, reach_post = w_sol2, q_sol2, diag2, reach_post2
        if reach_post is not None:
            diag_arg['arm_reachable'] = bool(reach_post.get('reachable', True))
            clr_val = float(reach_post.get('min_clearance_m', float('inf')))
            diag_arg['arm_min_clearance_m'] = round(clr_val, 5) if math.isfinite(clr_val) else None
        return w_sol_arg, q_sol_arg, diag_arg, reach_post

    try:
        # Sweep 1: Forward warm-start solve per hand.
        for hi, hm in enumerate(h_models):
            _check_deadline(deadline_monotonic, 'sweep1_hand_start', 0)
            targets = targets_list[hi]
            iq_h = iq_per_hand[hi]
            q_mid = 0.5 * (hm.joint_limits[:, 0] + hm.joint_limits[:, 1])
            mask_h = masks_per_hand[hi]
            pts_h = pts_by_hand[hi] if pts_by_hand[hi] else None
            surfs_h = surfs_by_hand[hi] if surfs_by_hand[hi] else None
            fixed_obs_set, fixed_obs_arr, locked_siblings = _fixed_obs_for_hand(hi)

            _reset_working_data()
            _park_movable_other_hands(hi, locked_siblings)

            for t in range(n_f):
                _check_deadline(deadline_monotonic, 'sweep1', t)
                _set_objects_in_data(
                    model, data, obj_free_qadrs,
                    None if obj_p is None else obj_p[t],
                    None if obj_v is None else obj_v[t],
                    passive_joint_qadrs=pj_qadrs or None,
                    passive_joint_positions_t=None if pj_pos_arr is None else pj_pos_arr[t],
                )
                _set_unselected_hands_in_data(t)
                _set_locked_siblings_in_data(locked_siblings, t)

                q_ref_t = iq_h[t] if iq_h is not None else None
                is_t0_flag = _is_frame_t0(t)

                if lock_first_frame and t == 0:
                    w_sol = iw_arr[0, hi].copy()
                    q_sol = iq_h[0].copy()
                    _, diag = _eval_standard_hand_objective(
                        model, data, hm, targets, 0, w_sol, q_sol,
                        q_ref_t=q_ref_t,
                        prev_wrist=None, prev_q=None,
                        smooth_wrist=None, smooth_q=None,
                        dt_scale=1.0, cfg=cfg,
                        obj_geoms_by_oi=obj_geoms_by_oi,
                        obj_geom_to_oi=obj_geom_to_oi,
                        static_geom_ids=static_list, static_geom_set=static_set,
                        collides=collides, is_t0=is_t0_flag,
                        point_targets=pts_h, surface_targets=surfs_h,
                        fixed_obstacle_geoms=fixed_obs_set,
                        fixed_obstacle_arr=fixed_obs_arr,
                    )
                    diag['iters'] = 0
                    diag['iterations_completed'] = 0
                    diag['converged'] = False
                    diag['optimizer_stop_reason'] = 'locked_first_frame'
                    diag['locked_first_frame'] = True
                    out_wrists[0, hi] = w_sol
                    out_qs[hi][0] = q_sol
                    per_hand_diags[hi][0] = diag
                    completed_frames_by_hand[hm.side] = 1
                    continue

                if t == 0:
                    w_init = iw_arr[0, hi] if iw_arr is not None else targets.wrist_target_poses[0]
                    q_init = iq_h[0] if iq_h is not None else q_mid
                    prev_w, prev_q = None, None
                    dt_sc = 1.0
                    max_it = cfg.max_iters_init
                else:
                    if bool(np.any(mask_h[:6])):
                        w_init = out_wrists[t - 1, hi].copy()
                        if iw_arr is not None:
                            for ax_i in range(3):
                                if not bool(mask_h[ax_i]):
                                    w_init[ax_i, 3] = iw_arr[t, hi, ax_i, 3]
                            w_init[:3, :3] = _project_rotation_to_active_axes(
                                w_init[:3, :3], iw_arr[t, hi, :3, :3], mask_h[3:6],
                            )
                    else:
                        w_init = iw_arr[t, hi].copy() if iw_arr is not None else out_wrists[t - 1, hi].copy()
                    if iq_h is not None and not np.all(mask_h[6:]):
                        q_init = out_qs[hi][t - 1].copy()
                        locked_j = ~mask_h[6:]
                        q_init[locked_j] = iq_h[t, locked_j]
                    else:
                        q_init = out_qs[hi][t - 1]
                    prev_w, prev_q = out_wrists[t - 1, hi], out_qs[hi][t - 1]
                    dt_sc = float(dt_scales[t - 1])
                    max_it = cfg.max_iters_sweep1

                lock_ref_w_t = iw_arr[t, hi] if iw_arr is not None else w_init
                arm_reach_t = _resolve_reach_constraint(
                    hm.side, w_init, targets.wrist_target_poses[t], prev_arm_q_by_hand[hi], hi, t,
                )
                w_init_eff = _project_far_unreachable_seed(
                    w_init,
                    arm_reach_t,
                    mask_h,
                    max(1, int(max_it)) * float(cfg.wrist_pos_step_max_m),
                )
                q_init_eff = q_init
                idle_retract_audit: dict[str, Any] | None = None
                if is_v2_scene and static_list and np.any(mask_h[6:]):
                    active_chains_t = active_contact_chain_names(
                        hm,
                        targets,
                        t,
                        finger_names_ordered=FINGERS,
                        point_targets=pts_h,
                        surface_targets=surfs_h,
                    )
                    static_target_t = float(cfg.static_min_dist_t0_m if is_t0_flag else cfg.static_min_dist_m)
                    q_init_eff, idle_retract_audit = retract_idle_table_penetrating_chains(
                        model,
                        data,
                        hm,
                        w_init_eff,
                        q_init,
                        active_chains=active_chains_t,
                        static_geom_ids=static_list,
                        obj_geom_to_oi=obj_geom_to_oi,
                        collides=collides,
                        static_target_m=static_target_t,
                        joint_step_max_rad=float(cfg.joint_step_max_rad),
                        max_iters=int(cfg.max_iters_outlier_polish),
                        active_dof_mask=mask_h,
                        fixed_obstacle_geoms=fixed_obs_set,
                    )
                w_sol, q_sol, diag = _solve_single_hand_frame(
                    model, data, hm, targets, t,
                    init_wrist=w_init_eff, init_q=q_init_eff,
                    q_ref_t=q_ref_t,
                    prev_wrist=prev_w, prev_q=prev_q,
                    smooth_wrist=None, smooth_q=None,
                    dt_scale=dt_sc, max_iters=max_it,
                    cfg=cfg,
                    obj_geoms_by_oi=obj_geoms_by_oi,
                    obj_geom_to_oi=obj_geom_to_oi,
                    static_geom_ids=static_list, static_geom_set=static_set,
                    collides=collides, is_t0=is_t0_flag,
                    point_targets=pts_h, surface_targets=surfs_h,
                    fixed_obstacle_geoms=fixed_obs_set,
                    fixed_obstacle_arr=fixed_obs_arr,
                    active_dof_mask=mask_h,
                    lock_ref_wrist=lock_ref_w_t,
                    deadline_monotonic=deadline_monotonic,
                    table_z_m=static_table_z_m,
                    arm_reach_result=arm_reach_t,
                )
                if idle_retract_audit is not None and idle_retract_audit.get('applied'):
                    diag['idle_table_retract'] = idle_retract_audit
                if allow_escape_multiseed and _needs_outlier_polish(diag, is_t0_frame=is_t0_flag) and cfg.max_iters_outlier_polish > 0 and np.any(mask_h):
                    pen_before = float(diag.get('hand_obj_pen_mm', 0.0))
                    w_sol, q_sol, diag = _polish_outlier_hand_frame(
                        model, data, hm, targets, t,
                        cur_w=w_sol, cur_q=q_sol, cur_diag=diag,
                        q_ref_t=q_ref_t,
                        prev_wrist=prev_w, prev_q=prev_q,
                        smooth_wrist=None, smooth_q=None,
                        dt_scale=dt_sc, cfg=cfg,
                        obj_geoms_by_oi=obj_geoms_by_oi,
                        obj_geom_to_oi=obj_geom_to_oi,
                        static_geom_ids=static_list, static_geom_set=static_set,
                        collides=collides, is_t0=is_t0_flag,
                        point_targets=pts_h, surface_targets=surfs_h,
                        fixed_obstacle_geoms=fixed_obs_set,
                        fixed_obstacle_arr=fixed_obs_arr,
                        active_dof_mask=mask_h,
                        lock_ref_wrist=lock_ref_w_t,
                        deadline_monotonic=deadline_monotonic,
                        table_z_m=static_table_z_m,
                        arm_reach_result=arm_reach_t,
                        topology_ref_w=w_init_eff,
                        topology_ref_q=q_init_eff,
                    )
                    pa = dict(diag.get('polish_audit') or {})
                    outlier_polish_frames.append(dict(
                        sweep=1, side=hm.side, frame=int(t),
                        obj_pen_before_mm=round(pen_before, 3),
                        obj_pen_after_mm=float(diag.get('hand_obj_pen_mm', 0.0)),
                        selected_seed=pa.get('selected_seed'),
                        selection_reason=pa.get('selection_reason'),
                        standard_cost_before=pa.get('standard_cost_before'),
                        standard_cost_after=pa.get('standard_cost_after'),
                        attempts=pa.get('attempts', []),
                    ))
                w_sol, q_sol, diag, reach_post = _ensure_post_solve_arm_reach(
                    hm, targets, t, w_sol, q_sol, diag,
                    q_ref_t=q_ref_t,
                    prev_wrist=prev_w, prev_q=prev_q,
                    smooth_wrist=None, smooth_q=None,
                    dt_scale=dt_sc,
                    max_iters_fallback=cfg.max_iters_sweep1,
                    is_t0_flag=is_t0_flag,
                    pts_h=pts_h, surfs_h=surfs_h,
                    fixed_obs_set=fixed_obs_set, fixed_obs_arr=fixed_obs_arr,
                    mask_h_arr=mask_h, lock_ref_w=lock_ref_w_t,
                    prev_aq=prev_arm_q_by_hand[hi],
                )
                if reach_post is not None:
                    prev_arm_q_by_hand[hi] = np.asarray(reach_post['arm_q'], dtype=np.float64).copy()
                    arm_reach_cache[hi][t] = reach_post
                out_wrists[t, hi] = w_sol
                out_qs[hi][t] = q_sol
                per_hand_diags[hi][t] = diag
                completed_frames_by_hand[hm.side] = t + 1

                # Reverse neighbor warm-start for frame 0 (strictly under kinematic_bounded_v2).
                if (
                    is_v2_scene
                    and t == 1
                    and not lock_first_frame
                    and np.any(mask_h)
                    and not _needs_outlier_polish(diag, is_t0_frame=False)
                ):
                    d0_cur = per_hand_diags[hi][0]
                    if isinstance(d0_cur.get('polish_audit'), Mapping) or _needs_outlier_polish(d0_cur, is_t0_frame=True):
                        _check_deadline(deadline_monotonic, 'reverse_t1_warmstart', 0)
                        try:
                            _set_objects_in_data(
                                model, data, obj_free_qadrs,
                                None if obj_p is None else obj_p[0],
                                None if obj_v is None else obj_v[0],
                                passive_joint_qadrs=pj_qadrs or None,
                                passive_joint_positions_t=None if pj_pos_arr is None else pj_pos_arr[0],
                            )
                            _set_unselected_hands_in_data(0)
                            _set_locked_siblings_in_data(locked_siblings, 0)
                            q_ref_0 = iq_h[0] if iq_h is not None else None
                            lock_ref_w_0 = iw_arr[0, hi] if iw_arr is not None else targets.wrist_target_poses[0]
                            arm_reach_0 = arm_reach_cache[hi][0]
                            topo_ref_w0 = iw_arr[0, hi] if iw_arr is not None else targets.wrist_target_poses[0]
                            topo_ref_q0 = iq_h[0] if iq_h is not None else q_mid

                            def _solve_t0_from_seed(w_s: np.ndarray, q_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
                                w_r, q_r, d_r = _solve_single_hand_frame(
                                    model, data, hm, targets, 0,
                                    init_wrist=w_s, init_q=q_s, q_ref_t=q_ref_0,
                                    prev_wrist=None, prev_q=None, smooth_wrist=None, smooth_q=None,
                                    dt_scale=1.0, max_iters=cfg.max_iters_init, cfg=cfg,
                                    obj_geoms_by_oi=obj_geoms_by_oi, obj_geom_to_oi=obj_geom_to_oi,
                                    static_geom_ids=static_list, static_geom_set=static_set,
                                    collides=collides, is_t0=True,
                                    point_targets=pts_h, surface_targets=surfs_h,
                                    fixed_obstacle_geoms=fixed_obs_set, fixed_obstacle_arr=fixed_obs_arr,
                                    active_dof_mask=mask_h, lock_ref_wrist=lock_ref_w_0,
                                    deadline_monotonic=deadline_monotonic, table_z_m=static_table_z_m,
                                    arm_reach_result=arm_reach_0,
                                )
                                if allow_escape_multiseed and _needs_outlier_polish(d_r, is_t0_frame=True) and cfg.max_iters_outlier_polish > 0:
                                    w_r, q_r, d_r = _polish_outlier_hand_frame(
                                        model, data, hm, targets, 0,
                                        cur_w=w_r, cur_q=q_r, cur_diag=d_r, q_ref_t=q_ref_0,
                                        prev_wrist=None, prev_q=None, smooth_wrist=None, smooth_q=None,
                                        dt_scale=1.0, cfg=cfg,
                                        obj_geoms_by_oi=obj_geoms_by_oi, obj_geom_to_oi=obj_geom_to_oi,
                                        static_geom_ids=static_list, static_geom_set=static_set,
                                        collides=collides, is_t0=True,
                                        point_targets=pts_h, surface_targets=surfs_h,
                                        fixed_obstacle_geoms=fixed_obs_set, fixed_obstacle_arr=fixed_obs_arr,
                                        active_dof_mask=mask_h, lock_ref_wrist=lock_ref_w_0,
                                        deadline_monotonic=deadline_monotonic, table_z_m=static_table_z_m,
                                        arm_reach_result=arm_reach_0,
                                        topology_ref_w=topo_ref_w0, topology_ref_q=topo_ref_q0,
                                    )
                                return w_r, q_r, d_r

                            def _eval_std_t0(w_e: np.ndarray, q_e: np.ndarray) -> tuple[float, dict[str, Any]]:
                                return _eval_standard_hand_objective(
                                    model, data, hm, targets, 0, w_e, q_e,
                                    q_ref_t=q_ref_0, prev_wrist=None, prev_q=None,
                                    smooth_wrist=None, smooth_q=None, dt_scale=1.0, cfg=cfg,
                                    obj_geoms_by_oi=obj_geoms_by_oi, obj_geom_to_oi=obj_geom_to_oi,
                                    static_geom_ids=static_list, static_geom_set=static_set,
                                    collides=collides, is_t0=True,
                                    point_targets=pts_h, surface_targets=surfs_h,
                                    fixed_obstacle_geoms=fixed_obs_set, fixed_obstacle_arr=fixed_obs_arr,
                                    table_z_m=static_table_z_m, arm_reach_result=arm_reach_0,
                                )

                            rev_ok, w0_new, q0_new, d0_new = try_reverse_neighbor_warmstart_t0(
                                model=model, data=data, hm=hm, targets=targets,
                                cur_w0=out_wrists[0, hi], cur_q0=out_qs[hi][0],
                                neighbor_w1=out_wrists[1, hi], neighbor_q1=out_qs[hi][1],
                                lock_ref_w0=lock_ref_w_0, lock_ref_q0=q_ref_0,
                                topo_ref_w0=topo_ref_w0, topo_ref_q0=topo_ref_q0,
                                project_rot_fn=_project_rotation_to_active_axes,
                                cfg=cfg, is_v2_scene=is_v2_scene,
                                static_geom_ids=static_list, obj_geom_to_oi=obj_geom_to_oi,
                                collides=collides, finger_names_ordered=FINGERS,
                                active_dof_mask=mask_h, point_targets=pts_h, surface_targets=surfs_h,
                                solve_t0_fn=_solve_t0_from_seed, eval_std_t0_fn=_eval_std_t0,
                                fixed_obstacle_geoms=fixed_obs_set,
                            )
                            if rev_ok and d0_new is not None:
                                w0_new, q0_new, d0_new, reach_post_0 = _ensure_post_solve_arm_reach(
                                    hm, targets, 0, w0_new, q0_new, d0_new,
                                    q_ref_t=q_ref_0, prev_wrist=None, prev_q=None,
                                    smooth_wrist=None, smooth_q=None, dt_scale=1.0,
                                    max_iters_fallback=cfg.max_iters_init, is_t0_flag=True,
                                    pts_h=pts_h, surfs_h=surfs_h,
                                    fixed_obs_set=fixed_obs_set, fixed_obs_arr=fixed_obs_arr,
                                    mask_h_arr=mask_h, lock_ref_w=lock_ref_w_0, prev_aq=None,
                                )
                                if reach_post_0 is not None:
                                    arm_reach_cache[hi][0] = reach_post_0
                                out_wrists[0, hi] = w0_new
                                out_qs[hi][0] = q0_new
                                per_hand_diags[hi][0] = d0_new
                        finally:
                            _set_objects_in_data(
                                model, data, obj_free_qadrs,
                                None if obj_p is None else obj_p[1],
                                None if obj_v is None else obj_v[1],
                                passive_joint_qadrs=pj_qadrs or None,
                                passive_joint_positions_t=None if pj_pos_arr is None else pj_pos_arr[1],
                            )
                            _set_unselected_hands_in_data(1)
                            _set_locked_siblings_in_data(locked_siblings, 1)
                            _set_free_qpos(data, hm.free_qadr, out_wrists[1, hi])
                            if hm.joint_qadrs:
                                data.qpos[list(hm.joint_qadrs)] = out_qs[hi][1]

            # Sweep 2: Centered bidirectional smoothness refinement (strictly obeys active_dof_mask & frame 0 lock).
            if cfg.enable_sweep2 and n_f >= 3 and np.any(mask_h):
                w_s1 = out_wrists[:, hi].copy()
                q_s1 = out_qs[hi].copy()
                prev_arm_q_s2 = (
                    np.asarray(arm_reach_cache[hi][0]['arm_q'], dtype=np.float64).copy()
                    if arm_reach_cache[hi][0] is not None
                    else None
                )
                for t in range(1, n_f - 1):
                    _check_deadline(deadline_monotonic, 'sweep2', t)
                    _set_objects_in_data(
                        model, data, obj_free_qadrs,
                        None if obj_p is None else obj_p[t],
                        None if obj_v is None else obj_v[t],
                        passive_joint_qadrs=pj_qadrs or None,
                        passive_joint_positions_t=None if pj_pos_arr is None else pj_pos_arr[t],
                    )
                    _set_unselected_hands_in_data(t)
                    _set_locked_siblings_in_data(locked_siblings, t)

                    if ts_arr is not None:
                        span_t = float(ts_arr[t + 1] - ts_arr[t - 1])
                        alpha_t = (
                            float(ts_arr[t] - ts_arr[t - 1]) / span_t
                            if span_t > 1e-9 else 0.5
                        )
                    else:
                        alpha_t = 0.5
                    sm_w = _interp_se3(out_wrists[t - 1, hi], w_s1[t + 1], alpha_t)
                    sm_q = (1.0 - alpha_t) * out_qs[hi][t - 1] + alpha_t * q_s1[t + 1]
                    lock_ref_w_s2 = iw_arr[t, hi] if iw_arr is not None else w_s1[t]
                    arm_reach_s2 = _resolve_reach_constraint(
                        hm.side, w_s1[t], targets.wrist_target_poses[t], prev_arm_q_s2, hi, t,
                    ) or arm_reach_cache[hi][t]
                    w_init_s2 = _project_far_unreachable_seed(
                        w_s1[t],
                        arm_reach_s2,
                        mask_h,
                        max(1, int(cfg.max_iters_sweep2)) * float(cfg.wrist_pos_step_max_m),
                    )
                    w_sol, q_sol, diag = _solve_single_hand_frame(
                        model, data, hm, targets, t,
                        init_wrist=w_init_s2, init_q=q_s1[t],
                        q_ref_t=iq_h[t] if iq_h is not None else None,
                        prev_wrist=None, prev_q=None,
                        smooth_wrist=sm_w, smooth_q=sm_q,
                        dt_scale=1.0, max_iters=cfg.max_iters_sweep2,
                        cfg=cfg,
                        obj_geoms_by_oi=obj_geoms_by_oi,
                        obj_geom_to_oi=obj_geom_to_oi,
                        static_geom_ids=static_list, static_geom_set=static_set,
                        collides=collides, is_t0=False,
                        point_targets=pts_h, surface_targets=surfs_h,
                        fixed_obstacle_geoms=fixed_obs_set,
                        fixed_obstacle_arr=fixed_obs_arr,
                        active_dof_mask=mask_h,
                        lock_ref_wrist=lock_ref_w_s2,
                        deadline_monotonic=deadline_monotonic,
                        table_z_m=static_table_z_m,
                        arm_reach_result=arm_reach_s2,
                    )
                    if allow_escape_multiseed and _needs_outlier_polish(diag) and cfg.max_iters_outlier_polish > 0:
                        pen_before = float(diag.get('hand_obj_pen_mm', 0.0))
                        w_sol, q_sol, diag = _polish_outlier_hand_frame(
                            model, data, hm, targets, t,
                            cur_w=w_sol, cur_q=q_sol, cur_diag=diag,
                            q_ref_t=iq_h[t] if iq_h is not None else None,
                            prev_wrist=None, prev_q=None,
                            smooth_wrist=sm_w, smooth_q=sm_q,
                            dt_scale=1.0, cfg=cfg,
                            obj_geoms_by_oi=obj_geoms_by_oi,
                            obj_geom_to_oi=obj_geom_to_oi,
                            static_geom_ids=static_list, static_geom_set=static_set,
                            collides=collides, is_t0=False,
                            point_targets=pts_h, surface_targets=surfs_h,
                            fixed_obstacle_geoms=fixed_obs_set,
                            fixed_obstacle_arr=fixed_obs_arr,
                            active_dof_mask=mask_h,
                            lock_ref_wrist=lock_ref_w_s2,
                            deadline_monotonic=deadline_monotonic,
                            table_z_m=static_table_z_m,
                            arm_reach_result=arm_reach_s2,
                            topology_ref_w=iw_arr[t, hi] if iw_arr is not None else targets.wrist_target_poses[t],
                            topology_ref_q=iq_h[t] if iq_h is not None else q_mid,
                        )
                        pa = dict(diag.get('polish_audit') or {})
                        outlier_polish_frames.append(dict(
                            sweep=2, side=hm.side, frame=int(t),
                            obj_pen_before_mm=round(pen_before, 3),
                            obj_pen_after_mm=float(diag.get('hand_obj_pen_mm', 0.0)),
                            selected_seed=pa.get('selected_seed'),
                            selection_reason=pa.get('selection_reason'),
                            standard_cost_before=pa.get('standard_cost_before'),
                            standard_cost_after=pa.get('standard_cost_after'),
                            attempts=pa.get('attempts', []),
                        ))
                    w_sol, q_sol, diag, reach_post_s2 = _ensure_post_solve_arm_reach(
                        hm, targets, t, w_sol, q_sol, diag,
                        q_ref_t=iq_h[t] if iq_h is not None else None,
                        prev_wrist=None, prev_q=None,
                        smooth_wrist=sm_w, smooth_q=sm_q,
                        dt_scale=1.0,
                        max_iters_fallback=cfg.max_iters_sweep2,
                        is_t0_flag=False,
                        pts_h=pts_h, surfs_h=surfs_h,
                        fixed_obs_set=fixed_obs_set, fixed_obs_arr=fixed_obs_arr,
                        mask_h_arr=mask_h, lock_ref_w=lock_ref_w_s2,
                        prev_aq=prev_arm_q_s2,
                    )
                    if reach_post_s2 is not None:
                        prev_arm_q_s2 = np.asarray(reach_post_s2['arm_q'], dtype=np.float64).copy()
                        arm_reach_cache[hi][t] = reach_post_s2
                    out_wrists[t, hi] = w_sol
                    out_qs[hi][t] = q_sol
                    per_hand_diags[hi][t] = diag

        # Bimanual coupling check: detect & resolve left <-> right inter-hand penetration frames.
        if n_h >= 2:
            hand_geom_owner = {g: hi for hi, hm in enumerate(h_models) for g in hm.collision_geom_ids}
            base_fh_set = set(base_fixed_obs_geoms) if base_fixed_obs_geoms else None
            base_fh_arr = (
                (np.asarray(sorted(base_fixed_obs_geoms), dtype=np.int32),
                 model.geom_rbound[np.asarray(sorted(base_fixed_obs_geoms), dtype=np.int32)].astype(np.float64))
                if base_fixed_obs_geoms else None
            )
            any_movable = any(bool(np.any(m)) for m in masks_per_hand)
            _reset_working_data()
            for t in range(n_f):
                _check_deadline(deadline_monotonic, 'bimanual_check', t)
                _set_objects_in_data(
                    model, data, obj_free_qadrs,
                    None if obj_p is None else obj_p[t],
                    None if obj_v is None else obj_v[t],
                    passive_joint_qadrs=pj_qadrs or None,
                    passive_joint_positions_t=None if pj_pos_arr is None else pj_pos_arr[t],
                )
                _set_unselected_hands_in_data(t)
                for hi, hm in enumerate(h_models):
                    _set_free_qpos(data, hm.free_qadr, out_wrists[t, hi])
                    if hm.joint_qadrs:
                        data.qpos[list(hm.joint_qadrs)] = out_qs[hi][t]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_collision(model, data)

                max_bi = 0.0
                for ci in range(int(data.ncon)):
                    c = data.contact[ci]
                    h1 = hand_geom_owner.get(int(c.geom1))
                    h2 = hand_geom_owner.get(int(c.geom2))
                    if h1 is not None and h2 is not None and h1 != h2 and float(c.dist) < 0.0:
                        max_bi = max(max_bi, -float(c.dist))
                bimanual_pen_mm[t] = max_bi * 1000.0

                if cfg.enable_bimanual_coupling and max_bi > 1e-4 and any_movable and not (lock_first_frame and t == 0):
                    sm_ws = [None for _ in range(n_h)]
                    sm_qs = [None for _ in range(n_h)]
                    bi_lock_refs = [iw_arr[t, hi] if iw_arr is not None else out_wrists[t, hi] for hi in range(n_h)]
                    bi_arm_reach_in = [
                        _resolve_reach_constraint(
                            h_models[hi].side,
                            out_wrists[t, hi],
                            targets_list[hi].wrist_target_poses[t],
                            (
                                np.asarray(arm_reach_cache[hi][t - 1]['arm_q'], dtype=np.float64)
                                if t > 0 and arm_reach_cache[hi][t - 1] is not None
                                else None
                            ),
                            hi,
                            t,
                        )
                        or arm_reach_cache[hi][t]
                        for hi in range(n_h)
                    ]
                    new_ws, new_qs, bi_after_mm, new_diags = _resolve_bimanual_collision_frame(
                        model, data, h_models, targets_list, t,
                        init_wrists=[out_wrists[t, hi] for hi in range(n_h)],
                        init_qs=[out_qs[hi][t] for hi in range(n_h)],
                        q_refs=[iq_per_hand[hi][t] if iq_per_hand[hi] is not None else None for hi in range(n_h)],
                        smooth_wrists=sm_ws, smooth_qs=sm_qs,
                        cfg=cfg,
                        obj_geoms_by_oi=obj_geoms_by_oi,
                        obj_geom_to_oi=obj_geom_to_oi,
                        static_geom_ids=static_list, static_geom_set=static_set,
                        collides=collides, is_t0=_is_frame_t0(t),
                        point_targets_by_hand=[pts_by_hand[hi] if pts_by_hand[hi] else None for hi in range(n_h)],
                        surface_targets_by_hand=[surfs_by_hand[hi] if surfs_by_hand[hi] else None for hi in range(n_h)],
                        fixed_obstacle_geoms=base_fh_set,
                        fixed_obstacle_arr=base_fh_arr,
                        active_dof_masks=masks_per_hand,
                        lock_ref_wrists=bi_lock_refs,
                        deadline_monotonic=deadline_monotonic,
                        table_z_m=static_table_z_m,
                        arm_reach_results=bi_arm_reach_in,
                    )
                    for hi in range(n_h):
                        hm_bi = h_models[hi]
                        prev_aq_bi = (
                            np.asarray(arm_reach_cache[hi][t - 1]['arm_q'], dtype=np.float64)
                            if t > 0 and arm_reach_cache[hi][t - 1] is not None
                            else None
                        )
                        pts_bi = pts_by_hand[hi] if pts_by_hand[hi] else None
                        surfs_bi = surfs_by_hand[hi] if surfs_by_hand[hi] else None
                        fh_bi_set, fh_bi_arr, _ = _fixed_obs_for_hand(hi)
                        for other_hi, other_hm in enumerate(h_models):
                            if other_hi == hi:
                                continue
                            _set_free_qpos(data, other_hm.free_qadr, new_ws[other_hi])
                            if other_hm.joint_qadrs:
                                data.qpos[list(other_hm.joint_qadrs)] = new_qs[other_hi]
                        w_bi_in, q_bi_in, diag_bi_in = new_ws[hi], new_qs[hi], dict(new_diags[hi])
                        reach_obs_set, reach_obs_arr = fh_bi_set, fh_bi_arr
                        if is_v2_scene:
                            bi_obs_set: set[int] = set(fh_bi_set or ())
                            for other_hi, other_hm in enumerate(h_models):
                                if other_hi != hi:
                                    bi_obs_set.update(other_hm.collision_geom_ids)
                            bi_obs_g = np.asarray(sorted(bi_obs_set), dtype=np.int32)
                            bi_obs_arr = (bi_obs_g, model.geom_rbound[bi_obs_g].astype(np.float64)) if bi_obs_g.size else None
                            reach_obs_set = bi_obs_set if bi_obs_set else None
                            reach_obs_arr = bi_obs_arr
                            if (
                                allow_escape_multiseed
                                and cfg.max_iters_outlier_polish > 0
                                and np.any(masks_per_hand[hi])
                                and _needs_outlier_polish(diag_bi_in, is_t0_frame=_is_frame_t0(t))
                            ):
                                pen_bi_before = float(diag_bi_in.get('hand_obj_pen_mm', 0.0))
                                w_bi_in, q_bi_in, diag_bi_in = _polish_outlier_hand_frame(
                                    model, data, hm_bi, targets_list[hi], t,
                                    cur_w=w_bi_in, cur_q=q_bi_in, cur_diag=diag_bi_in,
                                    q_ref_t=iq_per_hand[hi][t] if iq_per_hand[hi] is not None else None,
                                    prev_wrist=None, prev_q=None,
                                    smooth_wrist=None, smooth_q=None,
                                    dt_scale=1.0, cfg=cfg,
                                    obj_geoms_by_oi=obj_geoms_by_oi,
                                    obj_geom_to_oi=obj_geom_to_oi,
                                    static_geom_ids=static_list, static_geom_set=static_set,
                                    collides=collides, is_t0=_is_frame_t0(t),
                                    point_targets=pts_bi, surface_targets=surfs_bi,
                                    fixed_obstacle_geoms=reach_obs_set,
                                    fixed_obstacle_arr=reach_obs_arr,
                                    active_dof_mask=masks_per_hand[hi],
                                    lock_ref_wrist=bi_lock_refs[hi],
                                    deadline_monotonic=deadline_monotonic,
                                    table_z_m=static_table_z_m,
                                    arm_reach_result=bi_arm_reach_in[hi],
                                    topology_ref_w=iw_arr[t, hi] if iw_arr is not None else targets_list[hi].wrist_target_poses[t],
                                    topology_ref_q=iq_per_hand[hi][t] if iq_per_hand[hi] is not None else (0.5 * (hm_bi.joint_limits[:, 0] + hm_bi.joint_limits[:, 1])),
                                )
                                pa_bi = dict(diag_bi_in.get('polish_audit') or {})
                                outlier_polish_frames.append(dict(
                                    sweep=3, side=hm_bi.side, frame=int(t),
                                    obj_pen_before_mm=round(pen_bi_before, 3),
                                    obj_pen_after_mm=float(diag_bi_in.get('hand_obj_pen_mm', 0.0)),
                                    selected_seed=pa_bi.get('selected_seed'),
                                    selection_reason=pa_bi.get('selection_reason'),
                                    standard_cost_before=pa_bi.get('standard_cost_before'),
                                    standard_cost_after=pa_bi.get('standard_cost_after'),
                                    attempts=pa_bi.get('attempts', []),
                                ))
                        w_bi, q_bi, diag_bi, reach_post_bi = _ensure_post_solve_arm_reach(
                            hm_bi, targets_list[hi], t,
                            w_bi_in, q_bi_in, diag_bi_in,
                            q_ref_t=iq_per_hand[hi][t] if iq_per_hand[hi] is not None else None,
                            prev_wrist=None, prev_q=None,
                            smooth_wrist=None, smooth_q=None,
                            dt_scale=1.0,
                            max_iters_fallback=cfg.max_iters_sweep2,
                            is_t0_flag=_is_frame_t0(t),
                            pts_h=pts_bi, surfs_h=surfs_bi,
                            fixed_obs_set=reach_obs_set, fixed_obs_arr=reach_obs_arr,
                            mask_h_arr=masks_per_hand[hi],
                            lock_ref_w=bi_lock_refs[hi],
                            prev_aq=prev_aq_bi,
                        )
                        new_ws[hi] = w_bi
                        new_qs[hi] = q_bi
                        if reach_post_bi is not None:
                            arm_reach_cache[hi][t] = reach_post_bi
                        out_wrists[t, hi] = w_bi
                        out_qs[hi][t] = q_bi
                        prev_diag = per_hand_diags[hi][t]
                        diag_bi['iters'] = prev_diag.get('iters', 0)
                        diag_bi['iterations_completed'] = prev_diag.get('iterations_completed', prev_diag.get('iters', 0))
                        diag_bi['optimizer_stop_reason'] = prev_diag.get('optimizer_stop_reason')
                        diag_bi['converged'] = prev_diag.get('converged', False)
                        diag_bi['bimanual_coupled'] = True
                        per_hand_diags[hi][t] = diag_bi
                    if is_v2_scene:
                        for hi_r, hm_r in enumerate(h_models):
                            _set_free_qpos(data, hm_r.free_qadr, out_wrists[t, hi_r])
                            if hm_r.joint_qadrs:
                                data.qpos[list(hm_r.joint_qadrs)] = out_qs[hi_r][t]
                        mujoco.mj_kinematics(model, data)
                        mujoco.mj_comPos(model, data)
                        mujoco.mj_collision(model, data)
                        bi_recheck = 0.0
                        for ci_r in range(int(data.ncon)):
                            c_r = data.contact[ci_r]
                            h1_r = hand_geom_owner.get(int(c_r.geom1))
                            h2_r = hand_geom_owner.get(int(c_r.geom2))
                            if h1_r is not None and h2_r is not None and h1_r != h2_r and float(c_r.dist) < 0.0:
                                bi_recheck = max(bi_recheck, -float(c_r.dist))
                        bimanual_pen_mm[t] = bi_recheck * 1000.0
                    else:
                        bimanual_pen_mm[t] = bi_after_mm
                    bimanual_coupled_frames.append(int(t))
    except _RetargetTimeoutError as exc:
        timed_out = True
        timeout_stage = exc.stage
        timeout_frame = exc.frame_idx

    out_q_concat = np.concatenate(out_qs, axis=1) if out_qs else np.zeros((n_f, 0), dtype=np.float64)

    per_frame: list[dict[str, Any]] = []
    all_wrist_shifts_mm: list[float] = []
    all_contact_err_mm: list[float] = []
    all_pad_cos: list[float] = []
    min_j_margin_all = 0.5
    frames_with_j_deadzone = 0
    gaps_by_digit: dict[str, list[float]] = {}

    max_obj_pen = 0.0
    max_table_pen = 0.0
    max_self_non_adj = 0.0
    max_self_adj = 0.0
    max_fixed_hand_pen = 0.0
    max_bi_pen = float(np.max(bimanual_pen_mm)) if len(bimanual_pen_mm) else 0.0

    for t in range(n_f):
        hand_rows: dict[str, Any] = {}
        f_obj_pen = 0.0
        f_worst_pair: list[str] | None = None
        f_table_pen = 0.0
        f_self_na = 0.0
        f_self_adj = 0.0
        f_fh_pen = 0.0
        f_any_j_dz = False
        for hi, side in enumerate(sides):
            d_h = dict(per_hand_diags[hi][t])
            if iw_arr is not None and d_h:
                shift_mm = float(np.linalg.norm(out_wrists[t, hi, :3, 3] - iw_arr[t, hi, :3, 3])) * 1000.0
                d_h['wrist_shift_vs_old_mm'] = round(shift_mm, 3)
                all_wrist_shifts_mm.append(shift_mm)
            if d_h.get('contact_anchor_err_mm') is not None:
                all_contact_err_mm.append(float(d_h['contact_anchor_err_mm']))
            for dig, g_mm in (d_h.get('fingertip_obj_gap_mm') or {}).items():
                gaps_by_digit.setdefault(f'{side}:{dig}', []).append(float(g_mm))
            for c_val in (d_h.get('pad_align_cos') or {}).values():
                all_pad_cos.append(float(c_val))
            if d_h.get('min_joint_margin_frac') is not None:
                min_j_margin_all = min(min_j_margin_all, float(d_h['min_joint_margin_frac']))
            if int(d_h.get('joints_in_limit_deadzone', 0)) > 0:
                f_any_j_dz = True
            h_obj = float(d_h.get('hand_obj_pen_mm', 0.0))
            if h_obj > f_obj_pen:
                f_obj_pen = h_obj
                f_worst_pair = d_h.get('worst_obj_pair')
            f_table_pen = max(f_table_pen, float(d_h.get('hand_table_pen_mm', 0.0)))
            f_self_na = max(f_self_na, float(d_h.get('self_non_adj_pen_mm', 0.0)))
            f_self_adj = max(f_self_adj, float(d_h.get('self_adj_pen_mm', 0.0)))
            f_fh_pen = max(f_fh_pen, float(d_h.get('fixed_hand_pen_mm', 0.0)))
            hand_rows[side] = d_h

        if f_any_j_dz:
            frames_with_j_deadzone += 1
        max_obj_pen = max(max_obj_pen, f_obj_pen)
        max_table_pen = max(max_table_pen, f_table_pen)
        max_self_non_adj = max(max_self_non_adj, f_self_na)
        max_self_adj = max(max_self_adj, f_self_adj)
        max_fixed_hand_pen = max(max_fixed_hand_pen, f_fh_pen)
        row_doc = dict(
            frame=int(t),
            time_s=round(float(timestamps[t]), 6) if (timestamps is not None and t < len(timestamps)) else None,
            hand_obj_pen_mm=round(f_obj_pen, 3),
            worst_obj_pair=f_worst_pair,
            hand_table_pen_mm=round(f_table_pen, 3),
            self_non_adj_pen_mm=round(f_self_na, 3),
            self_adj_pen_mm=round(f_self_adj, 3),
            bimanual_pen_mm=round(float(max(bimanual_pen_mm[t], f_fh_pen)), 3),
            hands=hand_rows,
        )
        per_frame.append(row_doc)

    adj_pen_limit_mm = max(0.0, -float(cfg.self_adj_deep_dist_m)) * 1000.0
    ranked_worst = sorted(
        per_frame,
        key=lambda row: (
            -max(
                row['hand_obj_pen_mm'],
                row['hand_table_pen_mm'],
                row['self_non_adj_pen_mm'],
                max(0.0, row['self_adj_pen_mm'] - adj_pen_limit_mm),
                row['bimanual_pen_mm'],
            ),
            -row['hand_obj_pen_mm'],
            row['frame'],
        ),
    )
    worst_pen_frames = [
        dict(
            frame=int(r['frame']),
            time_s=r['time_s'],
            hand_obj_pen_mm=r['hand_obj_pen_mm'],
            hand_table_pen_mm=r['hand_table_pen_mm'],
            self_non_adj_pen_mm=r['self_non_adj_pen_mm'],
            self_adj_pen_mm=r['self_adj_pen_mm'],
            self_adj_excess_mm=round(max(0.0, r['self_adj_pen_mm'] - adj_pen_limit_mm), 3),
            bimanual_pen_mm=r['bimanual_pen_mm'],
            worst_obj_pair=r['worst_obj_pair'],
        )
        for r in ranked_worst[:5]
        if max(
            r['hand_obj_pen_mm'],
            r['hand_table_pen_mm'],
            r['self_non_adj_pen_mm'],
            max(0.0, r['self_adj_pen_mm'] - adj_pen_limit_mm),
            r['bimanual_pen_mm'],
        ) > 0.0
    ]

    gap_summary: dict[str, dict[str, float]] = {}
    for key, vals in sorted(gaps_by_digit.items()):
        arr = np.asarray(vals, dtype=np.float64)
        gap_summary[key] = dict(
            count=int(len(arr)),
            min_mm=round(float(np.min(arr)), 3),
            median_mm=round(float(np.median(arr)), 3),
            p95_mm=round(float(np.quantile(arr, 0.95)), 3),
            max_mm=round(float(np.max(arr)), 3),
        )

    pad_summary = None
    if all_pad_cos:
        pa = np.asarray(all_pad_cos, dtype=np.float64)
        pad_summary = dict(
            count=int(len(pa)),
            min_cos=round(float(np.min(pa)), 3),
            p10_cos=round(float(np.quantile(pa, 0.10)), 3),
            median_cos=round(float(np.median(pa)), 3),
        )

    min_completed = min(completed_frames_by_hand.values()) if completed_frames_by_hand else 0
    completed_range = [0, min_completed - 1] if min_completed > 0 else None
    wall_s = time.perf_counter() - t0_wall
    eff_max_bi = max(max_bi_pen, max_fixed_hand_pen)
    ref_wrists_arr = np.stack([targets_list[hi].wrist_target_poses for hi in range(n_h)], axis=1)
    wrist_dev_summary = summarize_wrist_deviation_track(ref_wrists_arr, out_wrists, sides)
    summary = dict(
        solver_version=CONTACT_RETARGET_SOLVER_VERSION,
        retarget_constraints_profile=constraints_profile,
        wall_time_s=round(wall_s, 4),
        n_frames=int(n_f),
        n_hands=int(n_h),
        hand_sides=list(sides),
        timed_out=bool(timed_out),
        timeout_stage=timeout_stage,
        timeout_frame=timeout_frame,
        completed_frames_by_hand=dict(completed_frames_by_hand),
        completed_frame_range=completed_range,
        lock_first_frame=bool(lock_first_frame),
        allow_escape_multiseed=bool(allow_escape_multiseed),
        unselected_obstacle_hands=[uh_hm.side for uh_hm, _, _ in resolved_unselected],
        target_clearance_m=float(cfg.target_clearance_m),
        contact_window_m=[float(cfg.contact_d_lo_m), float(cfg.contact_d_hi_m)],
        max_hand_obj_pen_mm=round(max_obj_pen, 3),
        max_hand_table_pen_mm=round(max_table_pen, 3),
        max_self_pen_mm=round(max(max_self_non_adj, max_self_adj, eff_max_bi), 3),
        max_self_non_adj_pen_mm=round(max_self_non_adj, 3),
        max_self_adj_pen_mm=round(max_self_adj, 3),
        max_bimanual_pen_mm=round(eff_max_bi, 3),
        max_fixed_hand_pen_mm=round(max_fixed_hand_pen, 3),
        median_wrist_shift_vs_old_mm=(
            round(float(np.median(all_wrist_shifts_mm)), 3) if all_wrist_shifts_mm else None
        ),
        max_wrist_shift_vs_old_mm=(
            round(float(np.max(all_wrist_shifts_mm)), 3) if all_wrist_shifts_mm else None
        ),
        contact_anchor_err_mm=(
            dict(
                median_mm=round(float(np.median(all_contact_err_mm)), 3),
                p95_mm=round(float(np.quantile(all_contact_err_mm, 0.95)), 3),
                max_mm=round(float(np.max(all_contact_err_mm)), 3),
                n_active_finger_frames=int(len(all_contact_err_mm)),
            )
            if all_contact_err_mm else None
        ),
        fingertip_obj_gap_summary=gap_summary,
        pad_alignment_cos_summary=pad_summary,
        joint_limit_margin_summary=dict(
            margin_frac=float(cfg.joint_limit_margin_frac),
            min_observed_margin_frac=round(float(min_j_margin_all), 4),
            frames_entering_deadzone=int(frames_with_j_deadzone),
        ),
        outlier_polish_count=int(len(outlier_polish_frames)),
        outlier_polish_frames=outlier_polish_frames,
        worst_penetration_frames=worst_pen_frames,
        bimanual_coupled_frames=bimanual_coupled_frames,
        wrist_deviation_summary=wrist_dev_summary,
        arm_reachability_summary=(
            dict(
                enforced=True,
                same_frame=True,
                checked_frames=sum(1 for row in arm_reach_cache for item in row if item is not None),
                reachable_frames=sum(1 for row in arm_reach_cache for item in row if item is not None and bool(item.get('reachable', True))),
                unreachable_frames=sum(1 for row in arm_reach_cache for item in row if item is not None and not bool(item.get('reachable', True))),
            )
            if arm_kin is not None
            else dict(
                enforced=False,
                same_frame=bool(same_frame),
                checked_frames=0,
                reachable_frames=0,
                unreachable_frames=0,
            )
        ),
    )

    return Retarget28DoFResult(
        wrists=out_wrists,
        q=out_q_concat,
        hand_sides=sides,
        joint_names=joint_names,
        per_frame_diagnostics=per_frame,
        summary=summary,
        targets_by_hand={side: targets_list[hi] for hi, side in enumerate(sides)},
        timed_out=bool(timed_out),
    )


def retarget_bimanual_scene_28dof(
    model: mujoco.MjModel,
    hand_sides: Sequence[str],
    keypoints: np.ndarray,
    *,
    object_poses: np.ndarray | None = None,
    object_body_ids: Sequence[int] | None = None,
    object_surfaces: Sequence[TriangleSurfaceIndex | MuJoCoGeomSurfaceIndex | None] | None = None,
    object_valid: np.ndarray | None = None,
    init_wrists: np.ndarray | None = None,
    init_q: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    hand_valid: np.ndarray | None = None,
    hand_bindings: Sequence[Mapping[str, Any]] | None = None,
    obj_bindings: Sequence[Mapping[str, Any]] | None = None,
    static_geom_ids: Sequence[int] | None = None,
    embodiment: Any | None = None,
    whole_hand_contract: Mapping[str, Any] | None = None,
    semantic_phases: Mapping[str, Any] | None = None,
    object_ids: Sequence[str] | None = None,
    source_frames: np.ndarray | None = None,
    initial_contact_history: Mapping[str, Any] | None = None,
    global_sample_indices: Sequence[int] | np.ndarray | None = None,
    enable_startup_guard: bool = True,
    lock_first_frame: bool = False,
    unselected_hand_states: Sequence[Mapping[str, Any]] | None = None,
    active_dof_mask: Mapping[str, np.ndarray] | Sequence[np.ndarray | None] | np.ndarray | None = None,
    allow_escape_multiseed: bool = True,
    base_qpos: np.ndarray | None = None,
    passive_joint_qadrs: Sequence[int] | None = None,
    passive_joint_positions: np.ndarray | None = None,
    deadline_monotonic: float | None = None,
    config: ContactRetargetConfig | None = None,
) -> Retarget28DoFResult:
    """Solve single- or dual-hand 28-DoF joint trajectory retargeting with two-pass smoothing.

    Extracts scale-invariant human hand targets from 21 keypoints, then delegates to the shared
    geometric solver core `solve_bimanual_geometric_targets_28dof`.
    """
    t0_wall = time.perf_counter()
    cfg = config or ContactRetargetConfig()
    constraints_profile = normalize_retarget_constraints_profile(
        getattr(cfg, 'retarget_constraints_profile', None)
    )
    sides = tuple(str(s).strip().lower() for s in hand_sides)
    n_h = len(sides)
    if n_h == 0:
        raise ValueError('hand_sides must be non-empty')

    kp = np.asarray(keypoints, dtype=np.float64)
    if kp.ndim != 4 or kp.shape[1] != n_h or kp.shape[2:] != (21, 3):
        raise ValueError(f'keypoints must have shape (F, {n_h}, 21, 3), got {kp.shape}')
    n_f = int(kp.shape[0])

    hand_models = [
        resolve_hand_kinematic_model(
            model,
            side,
            hand_binding=hand_bindings[hi] if (hand_bindings is not None and hi < len(hand_bindings)) else None,
            embodiment=embodiment,
            whole_hand_contract=whole_hand_contract,
        )
        for hi, side in enumerate(sides)
    ]

    unselected_roots: set[int] = set()
    for uh in _seq_or_empty(unselected_hand_states):
        if isinstance(uh, Mapping):
            uh_hm = uh.get('hand_model')
            if uh_hm is not None:
                unselected_roots.add(int(uh_hm.root_body_id))

    obj_bids, resolved_obj_ids, obj_p = _resolve_object_body_ids(
        model,
        hand_models,
        object_poses=object_poses,
        object_body_ids=object_body_ids,
        obj_bindings=obj_bindings,
        object_ids=object_ids,
        n_f=n_f,
        extra_hand_roots=unselected_roots,
    )
    obj_v = None if object_valid is None else np.asarray(object_valid, dtype=bool)

    iw_arr = None if init_wrists is None else np.asarray(init_wrists, dtype=np.float64)
    if iw_arr is not None and iw_arr.shape != (n_f, n_h, 4, 4):
        raise ValueError(f'init_wrists must have shape ({n_f}, {n_h}, 4, 4), got {iw_arr.shape}')

    joint_names = tuple(name for hm in hand_models for name in hm.joint_names)
    total_j = len(joint_names)

    def _timeout_result(stage: str, frame_idx: int | None) -> Retarget28DoFResult:
        out_w = np.repeat(np.repeat(np.eye(4, dtype=np.float64)[None, None], n_f, axis=0), n_h, axis=1)
        out_q = np.zeros((n_f, total_j), dtype=np.float64)
        return Retarget28DoFResult(
            wrists=out_w,
            q=out_q,
            hand_sides=sides,
            joint_names=joint_names,
            per_frame_diagnostics=[],
            summary=dict(
                solver_version=CONTACT_RETARGET_SOLVER_VERSION,
                wall_time_s=round(time.perf_counter() - t0_wall, 4),
                n_frames=int(n_f),
                n_hands=int(n_h),
                hand_sides=list(sides),
                timed_out=True,
                timeout_stage=str(stage),
                timeout_frame=frame_idx,
                completed_frames_by_hand={s: 0 for s in sides},
                completed_frame_range=None,
                lock_first_frame=bool(lock_first_frame),
                allow_escape_multiseed=bool(allow_escape_multiseed),
            ),
            targets_by_hand={},
            timed_out=True,
        )

    try:
        resolved_surfaces: list[TriangleSurfaceIndex | MuJoCoGeomSurfaceIndex | None] = []
        for oi in range(len(obj_bids)):
            _check_deadline(deadline_monotonic, 'surface_index_build', oi)
            provided = (
                object_surfaces[oi]
                if (object_surfaces is not None and oi < len(object_surfaces))
                else None
            )
            if provided is not None:
                resolved_surfaces.append(provided)
            else:
                ob_gids = (
                    obj_bindings[oi].get('geom_ids')
                    if (obj_bindings is not None and oi < len(obj_bindings))
                    else None
                )
                resolved_surfaces.append(
                    TriangleSurfaceIndex.from_model_body(
                        model,
                        obj_bids[oi],
                        geom_ids=ob_gids,
                        k_neighbors=cfg.surface_k_neighbors,
                    )
                )

        targets_by_hand: dict[str, HumanHandTargets] = {}
        for hi, side in enumerate(sides):
            _check_deadline(deadline_monotonic, 'target_extraction', 0)
            hv_h = None if hand_valid is None else np.asarray(hand_valid)[:, hi]
            iw_h = None if iw_arr is None else iw_arr[:, hi]
            hm_i = hand_models[hi]
            tip_radii_i = [
                float(hm_i.fingers[f].tip_radius_m) if f in hm_i.fingers else 0.008
                for f in FINGERS
            ]
            targets_by_hand[side] = extract_human_contact_and_pose_targets(
                kp[:, hi],
                side,
                object_poses=obj_p,
                object_surfaces=resolved_surfaces,
                object_valid=obj_v,
                init_wrists=iw_h,
                hand_valid=hv_h,
                semantic_phases=semantic_phases,
                object_ids=resolved_obj_ids,
                source_frames=source_frames,
                timestamps=timestamps,
                tip_radii_m=tip_radii_i,
                initial_contact_history=initial_contact_history,
                global_sample_indices=global_sample_indices,
                enable_startup_guard=enable_startup_guard,
                deadline_monotonic=deadline_monotonic,
                config=cfg,
            )
    except _RetargetTimeoutError as exc:
        return _timeout_result(exc.stage, exc.frame_idx)

    return solve_bimanual_geometric_targets_28dof(
        model=model,
        hand_sides=sides,
        n_frames=n_f,
        init_wrists=iw_arr,
        init_q=init_q,
        human_targets_by_hand=targets_by_hand,
        object_poses=obj_p,
        object_body_ids=obj_bids,
        object_surfaces=resolved_surfaces,
        object_valid=obj_v,
        timestamps=timestamps,
        hand_bindings=hand_bindings,
        hand_models=hand_models,
        obj_bindings=obj_bindings,
        static_geom_ids=static_geom_ids,
        embodiment=embodiment,
        whole_hand_contract=whole_hand_contract,
        object_ids=resolved_obj_ids,
        lock_first_frame=lock_first_frame,
        unselected_hand_states=unselected_hand_states,
        active_dof_mask=active_dof_mask,
        allow_escape_multiseed=allow_escape_multiseed,
        global_sample_indices=global_sample_indices,
        enable_startup_guard=enable_startup_guard,
        base_qpos=base_qpos,
        passive_joint_qadrs=passive_joint_qadrs,
        passive_joint_positions=passive_joint_positions,
        deadline_monotonic=deadline_monotonic,
        config=cfg,
    )
