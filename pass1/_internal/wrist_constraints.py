"""Generic anatomical wrist ROM bounds, orthogonal error decomposition, and co-transport glitch gating.

References for physiological human wrist ROM bounds (no task/video-specific tuning):
  - AAOS (American Academy of Orthopaedic Surgeons) Joint Motion: Method of Measuring and Recording
  - Kapandji, I. A., The Physiology of the Joints, Vol. 1 (Upper Limb)
  - AMA Guides to the Evaluation of Permanent Impairment, 6th Edition
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from hardware.arm_hand_kinematics import (
    _ARM_BASE_SPECS,
    POS_TOL_M,
    ROT_TOL_RAD,
    WRIST_CAMERA_BACK,
    WRIST_CAMERA_HALF,
    check_arm_reachability_in_scene,
    find_scene_support_z,
    resolve_scene_twin_alignment,
)

_LOG = logging.getLogger(__name__)

VALID_RETARGET_CONSTRAINTS_PROFILES: tuple[str, ...] = (
    'baseline_v1',
    'kinematic_bounded_v1',
    'kinematic_bounded_v2',
    'demo2skill_finger_first_v1',
)
DEFAULT_RETARGET_CONSTRAINTS_PROFILE = 'baseline_v1'


def is_kinematic_bounded_profile(profile: Any) -> bool:
    """Return True for any kinematic-bounded Pass 1 retarget profile (v1, v2, or demo2skill_finger_first_v1)."""
    return normalize_retarget_constraints_profile(profile) in (
        'kinematic_bounded_v1',
        'kinematic_bounded_v2',
        'demo2skill_finger_first_v1',
    )


def normalize_retarget_constraints_profile(raw: Any = None) -> str:
    """Validate and normalize ``retarget_constraints_profile``."""
    if raw is None:
        return DEFAULT_RETARGET_CONSTRAINTS_PROFILE
    tok = str(raw).strip().lower()
    if not tok:
        return DEFAULT_RETARGET_CONSTRAINTS_PROFILE
    if tok not in VALID_RETARGET_CONSTRAINTS_PROFILES:
        raise ValueError(
            f'Invalid retarget_constraints_profile {raw!r}; expected one of {VALID_RETARGET_CONSTRAINTS_PROFILES}'
        )
    return tok


@dataclass(frozen=True)
class WristConstraintBounds:
    """Physiological wrist ROM envelopes and escape prioritization factors.

    Axis convention matches Sharpa / anatomical right-handed hand root frames:
      +X = palmar normal, +Z = longitudinal wrist-to-distal axis, +Y = Z x X
      (left: +Y ulnar / -Y radial; right: +Y radial / -Y ulnar).
    All angles in radians unless explicitly suffixed ``_deg`` or ``_rad_s``.
    """

    # AAOS / Kapandji / AMA 6th ed. active wrist ROM hard bounds
    palmar_flexion_hard_rad: float = math.radians(80.0)
    dorsal_extension_hard_rad: float = math.radians(70.0)
    radial_deviation_hard_rad: float = math.radians(20.0)
    ulnar_deviation_hard_rad: float = math.radians(30.0)
    pronation_supination_hard_rad: float = math.radians(85.0)

    # Soft quadratic comfort-zone boundary (45 deg -> 60 deg ramp; Spec §3.4)
    tilt_soft_start_rad: float = math.radians(45.0)
    twist_soft_start_rad: float = math.radians(45.0)
    deviation_soft_frac: float = 0.75  # 15 deg radial / 22.5 deg ulnar
    sigma_tilt_soft_rad: float = math.radians(15.0)
    sigma_twist_soft_rad: float = math.radians(15.0)
    sigma_rom_hard_rad: float = math.radians(3.0)

    # Escape prioritization: strongly damp wrist spin vs finger retraction & ray translation
    lm_wrist_rot_step_scale: float = 0.50
    escape_wrist_rot_step_scale: float = 0.25
    escape_wrist_trans_damp: float = 8.0
    escape_wrist_rot_damp: float = 180.0
    escape_finger_joint_damp: float = 1.5
    escape_rom_anchor_weight: float = 6.0


@dataclass(frozen=True)
class FR3WristEnvelopeConfig:
    """FR3 + Sharpa Wave SE + wrist D405 reachability envelope parameters.

    Physical dimensions & DLS tolerances sync directly from ``hardware/arm_hand_kinematics.py``
    (``pyrua/codebox/kin.py:16-18``):
      - ``WRIST_CAMERA_HALF = (0.025, 0.025, 0.016) m``, ``WRIST_CAMERA_BACK = 0.0115 m``
      - ``POS_TOL_M = 0.0008 m``, ``ROT_TOL_RAD = 0.012 rad``, ``min_clearance_m = 0.0 m``

    Optimization weights (``measured=False``, uncalibrated on physical sensors) derive by
    first-principles LM stiffness balance against ``ContactRetargetConfig``
    (``sigma_pen_static_m=0.00045``, ``sigma_contact_normal_m=0.0019``,
    ``sigma_smooth_pos_m=0.010``, ``sigma_smooth_rot_rad=0.07``,
    ``sigma_wrist_pos_free_m=0.045``, ``sigma_wrist_rot_free_rad=0.22``):
      - ``sigma_d405_clearance_m = 0.00045 m``: matches static non-penetration ``sigma_pen_static_m``.
      - ``sigma_reach_pos_m = POS_TOL_M = 0.0008 m``: stays strictly softer than ``sigma_pen_static_m``
        (3.16x) while dominating ``sigma_contact_normal_m`` (5.6x), ``sigma_smooth_pos_m`` (156x),
        and ``sigma_wrist_pos_free_m`` (3164x) so even 0.5 m target pulls settle within ``POS_TOL_M``.
      - ``sigma_reach_rot_rad = ROT_TOL_RAD = 0.012 rad``: 34x stiffer than ``sigma_smooth_rot_rad``
        and 336x stiffer than ``sigma_wrist_rot_free_rad`` so 1.5 rad target pulls settle within ``ROT_TOL_RAD``.
      - ``ref_pose_diff_tol_m = POS_TOL_M`` & ``negligible_reach_delta_* = (POS_TOL_M, ROT_TOL_RAD)``:
        exact hardware DLS IK convergence ball below which re-solves cannot refine reachability.
    """

    min_clearance_m: float = 0.0
    d405_half_extents_m: tuple[float, float, float] = WRIST_CAMERA_HALF
    d405_cam_back_m: float = WRIST_CAMERA_BACK
    pos_tol_m: float = POS_TOL_M
    rot_tol_rad: float = ROT_TOL_RAD
    # Uncalibrated optimization weights (measured=False; derived from LM balance vs ContactRetargetConfig)
    sigma_d405_clearance_m: float = 0.00045
    sigma_reach_pos_m: float = POS_TOL_M
    sigma_reach_rot_rad: float = ROT_TOL_RAD
    ref_pose_diff_tol_m: float = POS_TOL_M
    negligible_reach_delta_pos_m: float = POS_TOL_M
    negligible_reach_delta_rot_rad: float = ROT_TOL_RAD
    measured: bool = False


@dataclass(frozen=True)
class CoTransportGateConfig:
    """Temporal continuity gate parameters for Stage 2/3 co-transport.

    All rates/angles derive from AAOS pronation-supination ROM (85 deg),
    `authoring_adapter.trajectory_edits.CO_TRANSPORT_BLEND_FRAMES`, and the Weiszfeld
    L1 geodesic median breakdown bound (< 25% corruption inside the sliding window).
    """

    # Minimum discrepancy from local geodesic SO(3) median to inspect as transient glitch
    min_outlier_angle_rad: float = math.radians(8.0)
    # Angular velocity boundary derived from full 85 deg pron/sup arc over ~0.35s (~4.2 rad/s)
    max_sustained_delta_omega_rad_s: float = math.radians(85.0) / 0.35
    # Additional margin above observed raw human wrist angular speed
    wrist_omega_margin_rad_s: float = math.radians(100.0)
    # Quiescent human wrist ceiling during a glitch check
    quiescent_wrist_omega_rad_s: float = math.radians(180.0)
    # Default half-window matching authoring_adapter.trajectory_edits.CO_TRANSPORT_BLEND_FRAMES
    default_blend_half_window: int = 5
    # Minimum glitch run (spike + 1 boundary frame) and minimum median half-window guaranteeing
    # <= 3/(2*6+1) = 23.1% < 25% Weiszfeld breakdown contamination for short glitches.
    min_glitch_frames: int = 2
    min_median_half_window_frames: int = 6
    measured: bool = False


DEFAULT_WRIST_BOUNDS = WristConstraintBounds()
DEFAULT_COTRANSPORT_GATE_CFG = CoTransportGateConfig()
DEFAULT_FR3_ENVELOPE = FR3WristEnvelopeConfig()


def _quat_wxyz_to_mat(q_wxyz: Sequence[float]) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    q = q / n
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _mat_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(_project_so3(mat)).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


@functools.lru_cache(maxsize=8)
def _palm_to_d405_box_transform(side: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]] | None:
    """Return ``(R_palm_cam, p_box_in_palm, half_extents_m)`` directly from ``hardware.arm_hand_kinematics``."""
    s = str(side).strip().lower()
    spec_src = _ARM_BASE_SPECS.get(s) if isinstance(_ARM_BASE_SPECS, Mapping) else None
    if spec_src is None:
        return None
    half = tuple(float(v) for v in WRIST_CAMERA_HALF)
    cam_back = float(WRIST_CAMERA_BACK)

    R_l8_cam = _quat_wxyz_to_mat(spec_src['cam_quat'])
    p_l8_cam = np.asarray(spec_src['cam_pos'], dtype=np.float64)
    R_l8_palm = _quat_wxyz_to_mat(spec_src['mount_quat'])
    p_l8_palm = np.asarray(spec_src['mount_pos'], dtype=np.float64)

    T_l8_cam = np.eye(4, dtype=np.float64)
    T_l8_cam[:3, :3], T_l8_cam[:3, 3] = R_l8_cam, p_l8_cam
    T_l8_palm = np.eye(4, dtype=np.float64)
    T_l8_palm[:3, :3], T_l8_palm[:3, 3] = R_l8_palm, p_l8_palm
    T_palm_cam = np.linalg.inv(T_l8_palm) @ T_l8_cam
    R_palm_cam = T_palm_cam[:3, :3]
    p_box_palm = T_palm_cam[:3, 3] + R_palm_cam @ np.array([0.0, 0.0, cam_back], dtype=np.float64)
    return R_palm_cam, p_box_palm, (float(half[0]), float(half[1]), float(half[2]))


@functools.lru_cache(maxsize=4)
def load_arm_kinematics_for_constraints(
    table_z_m: float | None = None,
    xml_path: str | None = None,
    assets_root: str | None = None,
    min_clearance_m: float = DEFAULT_FR3_ENVELOPE.min_clearance_m,
) -> Any | None:
    """Lazily load ``hardware.arm_hand_kinematics.DualArmKinematics`` for Stage 3 reachability checks."""
    try:
        from hardware.arm_hand_kinematics import load_dual_arm_kinematics
        return load_dual_arm_kinematics(
            xml_path=xml_path,
            assets_root=assets_root,
            table_z_m=table_z_m,
            min_clearance_m=float(min_clearance_m),
        )
    except (ImportError, FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        _LOG.warning("load_arm_kinematics_for_constraints unavailable (falling back to analytic D405 envelope): %s", exc)
        return None


def _project_so3(mat: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(mat, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u = u.copy()
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def so3_right_jacobian_inv(theta: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian J_r^{-1}(theta) on SO(3): delta(Log(R0^T R)) ≈ J_r^{-1}(theta) d_phi."""
    ang = float(np.linalg.norm(theta))
    if ang < 1e-6:
        return np.eye(3, dtype=np.float64) + 0.5 * _skew(theta)
    k = _skew(theta)
    half = 0.5 * ang
    if ang < 1e-3:
        c2 = (1.0 / 12.0) + (ang * ang) / 720.0
    else:
        c2 = (1.0 / (ang * ang)) - ((1.0 + math.cos(ang)) / (2.0 * ang * math.sin(ang)))
    return np.eye(3, dtype=np.float64) + 0.5 * k + c2 * (k @ k)


def decompose_hand_rotation_error(
    R_ref: np.ndarray,
    R_cur: np.ndarray,
    side: str = 'left',
) -> dict[str, Any]:
    """Orthogonally decompose ``Log(R_ref^T @ R_cur)`` into twist (+Z), flexion (+Y), and deviation (+X)."""
    rel = _project_so3(np.asarray(R_ref, dtype=np.float64).T @ np.asarray(R_cur, dtype=np.float64))
    rotvec = Rotation.from_matrix(rel).as_rotvec()
    dev_x = float(rotvec[0])
    flex_y = float(rotvec[1])
    twist_z = float(rotvec[2])
    tilt_rad = float(math.hypot(dev_x, flex_y))
    total_rad = float(np.linalg.norm(rotvec))
    return dict(
        rotvec_local=rotvec,
        dev_x_rad=dev_x,
        flex_y_rad=flex_y,
        twist_z_rad=twist_z,
        tilt_rad=tilt_rad,
        total_rad=total_rad,
        side=str(side).strip().lower(),
    )


def wrist_axis_bounds(side: str, bounds: WristConstraintBounds = DEFAULT_WRIST_BOUNDS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(soft_lo, soft_hi, hard_lo, hard_hi)`` for local ``[dev_x, flex_y, twist_z]``."""
    s = str(side).strip().lower()
    if s == 'right':
        # Right hand: +Y radial, so +dev_x tilts toward ulnar (+30 deg), -dev_x toward radial (-20 deg)
        hard_x_lo = -bounds.radial_deviation_hard_rad
        hard_x_hi = bounds.ulnar_deviation_hard_rad
    else:
        # Left hand: +Y ulnar, so +dev_x tilts toward radial (+20 deg), -dev_x toward ulnar (-30 deg)
        hard_x_lo = -bounds.ulnar_deviation_hard_rad
        hard_x_hi = bounds.radial_deviation_hard_rad

    hard_lo = np.array(
        [hard_x_lo, -bounds.dorsal_extension_hard_rad, -bounds.pronation_supination_hard_rad],
        dtype=np.float64,
    )
    hard_hi = np.array(
        [hard_x_hi, bounds.palmar_flexion_hard_rad, bounds.pronation_supination_hard_rad],
        dtype=np.float64,
    )
    soft_lo = np.array(
        [
            hard_x_lo * bounds.deviation_soft_frac,
            -bounds.tilt_soft_start_rad,
            -bounds.twist_soft_start_rad,
        ],
        dtype=np.float64,
    )
    soft_hi = np.array(
        [
            hard_x_hi * bounds.deviation_soft_frac,
            bounds.tilt_soft_start_rad,
            bounds.twist_soft_start_rad,
        ],
        dtype=np.float64,
    )
    return soft_lo, soft_hi, hard_lo, hard_hi


def wrist_rom_residuals_and_jac(
    R_ref: np.ndarray,
    R_cur: np.ndarray,
    side: str,
    *,
    need_jac: bool,
    n_h_dof: int,
    pose_relax: float = 1.0,
    bounds: WristConstraintBounds = DEFAULT_WRIST_BOUNDS,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, float]]:
    """Build C0-continuous soft/hard wrist ROM residuals in ``J dx ≈ r`` convention."""
    decomp = decompose_hand_rotation_error(R_ref, R_cur, side=side)
    theta = decomp['rotvec_local']
    soft_lo, soft_hi, hard_lo, hard_hi = wrist_axis_bounds(side, bounds)

    j_inv = so3_right_jacobian_inv(theta) if need_jac else None
    rows_r: list[np.ndarray] = []
    rows_J: list[np.ndarray] = []

    relax = max(float(pose_relax), 1.0)
    soft_scales = np.array(
        [
            max(0.25 * max(abs(hard_lo[0]), abs(hard_hi[0])), 1e-4) * relax,
            max(bounds.sigma_tilt_soft_rad, 1e-4) * relax,
            max(bounds.sigma_twist_soft_rad, 1e-4) * relax,
        ],
        dtype=np.float64,
    )
    hard_scale = max(bounds.sigma_rom_hard_rad, 1e-4)

    def _add_axis_barrier(axis_i: int, excess: float, scale: float) -> None:
        # Desired step reduces theta[axis_i] by `excess` -> J_inv[axis_i] @ dx_rot ≈ -excess
        w = 1.0 / scale
        rows_r.append(np.array([-w * excess], dtype=np.float64))
        if need_jac and j_inv is not None:
            jr = np.zeros((1, n_h_dof), dtype=np.float64)
            jr[0, 3:6] = w * j_inv[axis_i, :]
            rows_J.append(jr)

    for ax_i in range(3):
        val = float(theta[ax_i])
        if val > float(soft_hi[ax_i]):
            _add_axis_barrier(ax_i, val - float(soft_hi[ax_i]), float(soft_scales[ax_i]))
        elif val < float(soft_lo[ax_i]):
            _add_axis_barrier(ax_i, val - float(soft_lo[ax_i]), float(soft_scales[ax_i]))

        if val > float(hard_hi[ax_i]):
            _add_axis_barrier(ax_i, val - float(hard_hi[ax_i]), hard_scale)
        elif val < float(hard_lo[ax_i]):
            _add_axis_barrier(ax_i, val - float(hard_lo[ax_i]), hard_scale)

    # Combined off-axis tilt barrier beyond 45 deg
    tilt = float(decomp['tilt_rad'])
    if tilt > bounds.tilt_soft_start_rad and tilt > 1e-6:
        excess_tilt = tilt - bounds.tilt_soft_start_rad
        w_t = 1.0 / (max(bounds.sigma_tilt_soft_rad, 1e-4) * relax)
        u_xy = np.array([theta[0] / tilt, theta[1] / tilt, 0.0], dtype=np.float64)
        rows_r.append(np.array([-w_t * excess_tilt], dtype=np.float64))
        if need_jac and j_inv is not None:
            jr = np.zeros((1, n_h_dof), dtype=np.float64)
            jr[0, 3:6] = w_t * (u_xy @ j_inv)
            rows_J.append(jr)

    metrics = dict(
        wrist_twist_deg=round(math.degrees(abs(decomp['twist_z_rad'])), 3),
        wrist_tilt_deg=round(math.degrees(decomp['tilt_rad']), 3),
        wrist_total_err_deg=round(math.degrees(decomp['total_rad']), 3),
    )
    return rows_r, rows_J, metrics


def fr3_wrist_envelope_residuals_and_jac(
    cur_wrist: np.ndarray,
    side: str,
    *,
    need_jac: bool,
    n_h_dof: int,
    table_z_m: float | None = None,
    arm_kinematics: Any | None = None,
    arm_reach_result: Mapping[str, Any] | None = None,
    prev_arm_q: Sequence[float] | None = None,
    scene_obstacles: Any | None = None,
    env_cfg: FR3WristEnvelopeConfig = DEFAULT_FR3_ENVELOPE,
    include_wrist_camera: bool | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Evaluate FR3 + Sharpa (+ optional D405) wrist envelope residuals & Jacobians (``J dx ≈ r``).

    Combines:
      1. Pure geometric analytic D405 dorsal camera housing clearance against ``table_z_m``:
         always logged in ``metrics['d405_table_clearance_m']`` as diagnostic telemetry, and
         enforced as an LM penalty only when ``include_wrist_camera=True`` (default ``True`` when
         omitted unless ``arm_reach_result['include_wrist_camera']`` is explicitly ``False``).
      2. Optional continuous ``DualArmKinematics.arm_reachability`` soft pose projection
         toward ``nearest_reachable_pose`` when ``arm_kinematics`` or precomputed
         ``arm_reach_result`` is supplied.
    """
    T_cur = np.asarray(cur_wrist, dtype=np.float64)
    R_w = T_cur[:3, :3]
    p_w = T_cur[:3, 3]
    s = str(side).strip().lower()
    if include_wrist_camera is None:
        eff_include_cam = (
            bool(arm_reach_result.get('include_wrist_camera', True))
            if isinstance(arm_reach_result, Mapping)
            else True
        )
    else:
        eff_include_cam = bool(include_wrist_camera)

    rows_r: list[np.ndarray] = []
    rows_J: list[np.ndarray] = []
    d405_clearance_m: float | None = None

    palm_cam = _palm_to_d405_box_transform(s)
    if table_z_m is not None and palm_cam is not None:
        R_palm_cam, p_box_palm, half = palm_cam
        p_box_w = p_w + R_w @ p_box_palm
        R_cam_w = R_w @ R_palm_cam
        # Row 2 of R_cam_w = R_w[2, :] @ R_palm_cam
        r2 = R_w[2, :]
        cam_z_row = R_cam_w[2, :]
        signs = np.where(cam_z_row >= 0.0, 1.0, -1.0)
        ext_z = float(np.sum(np.abs(cam_z_row) * np.asarray(half, dtype=np.float64)))
        z_min = float(p_box_w[2]) - ext_z
        d405_clearance_m = float(z_min - float(table_z_m))
        if eff_include_cam and d405_clearance_m < env_cfg.min_clearance_m:
            err_clr = float(env_cfg.min_clearance_m - d405_clearance_m)
            w_clr = 1.0 / max(env_cfg.sigma_d405_clearance_m, 1e-6)
            rows_r.append(np.array([w_clr * err_clr], dtype=np.float64))
            if need_jac:
                # d(p_box_w[2])/d(omega_body) = (p_box_palm x R_w[2, :])
                # d(R_cam_w[2, k])/d(omega_body) = (R_palm_cam[:, k] x R_w[2, :])
                d_z_d_omega = np.cross(p_box_palm, r2)
                for k in range(3):
                    d_z_d_omega -= float(signs[k] * half[k]) * np.cross(R_palm_cam[:, k], r2)
                jr = np.zeros((1, n_h_dof), dtype=np.float64)
                jr[0, 2] = w_clr
                jr[0, 3:6] = w_clr * d_z_d_omega
                rows_J.append(jr)

    reach = arm_reach_result
    if reach is None and arm_kinematics is not None and hasattr(arm_kinematics, 'arm_reachability'):
        reach = arm_kinematics.arm_reachability(
            s,
            p_w,
            _mat_to_quat_wxyz(R_w),
            prev_arm_q=prev_arm_q,
            scene_obstacles=scene_obstacles,
            table_z=table_z_m,
            pos_tol_m=env_cfg.pos_tol_m,
            rot_tol_rad=env_cfg.rot_tol_rad,
            include_wrist_camera=eff_include_cam,
        )

    arm_reachable = True
    arm_min_clr: float | None = None
    if isinstance(reach, Mapping):
        arm_reachable = bool(reach.get('reachable', True))
        if reach.get('min_clearance_m') is not None and np.isfinite(float(reach['min_clearance_m'])):
            arm_min_clr = float(reach['min_clearance_m'])
        pose_info = reach.get('nearest_reachable_pose')
        pos_err = float(reach.get('pos_err_m', 0.0))
        rot_err = float(reach.get('rot_err_rad', 0.0))
        if (not arm_reachable or pos_err > env_cfg.pos_tol_m or rot_err > env_cfg.rot_tol_rad) and isinstance(pose_info, Mapping):
            tgt_pos = np.asarray(pose_info['pos_m'], dtype=np.float64)
            tgt_R = _quat_wxyz_to_mat(pose_info['quat_wxyz'])
            w_p = 1.0 / max(env_cfg.sigma_reach_pos_m, 1e-6)
            w_r = 1.0 / max(env_cfg.sigma_reach_rot_rad, 1e-6)
            e_p = tgt_pos - p_w
            e_r = Rotation.from_matrix(_project_so3(R_w.T @ tgt_R)).as_rotvec()
            rows_r.append(w_p * e_p)
            rows_r.append(w_r * e_r)
            if need_jac:
                jp = np.zeros((3, n_h_dof), dtype=np.float64)
                jp[:, 0:3] = np.eye(3, dtype=np.float64) * w_p
                jr = np.zeros((3, n_h_dof), dtype=np.float64)
                jr[:, 3:6] = np.eye(3, dtype=np.float64) * w_r
                rows_J.extend((jp, jr))

    metrics: dict[str, Any] = dict(
        d405_table_clearance_m=round(d405_clearance_m, 5) if d405_clearance_m is not None else None,
        arm_reachable=arm_reachable,
        arm_min_clearance_m=round(arm_min_clr, 5) if arm_min_clr is not None else None,
    )
    return rows_r, rows_J, metrics


def _geodesic_quat_median(quats_w: np.ndarray, *, max_iters: int = 12) -> np.ndarray:
    """Weiszfeld L1 geodesic median on antipodal-aligned unit quaternions (xyzw)."""
    q = np.asarray(quats_w, dtype=np.float64).copy()
    if len(q) == 1:
        return q[0]
    ref = q[len(q) // 2].copy()
    dots = q @ ref
    q[dots < 0.0] *= -1.0
    cur = np.mean(q, axis=0)
    nrm = float(np.linalg.norm(cur))
    cur = cur / nrm if nrm > 1e-12 else ref.copy()
    for _ in range(max_iters):
        dots = q @ cur
        q_al = q.copy()
        q_al[dots < 0.0] *= -1.0
        dists = np.linalg.norm(q_al - cur[None, :], axis=1)
        weights = 1.0 / np.maximum(dists, 1e-5)
        nxt = np.sum(weights[:, None] * q_al, axis=0)
        nrm = float(np.linalg.norm(nxt))
        if nrm <= 1e-12:
            break
        nxt /= nrm
        if float(np.linalg.norm(nxt - cur)) < 1e-7:
            cur = nxt
            break
        cur = nxt
    return cur


def gate_co_transport_object_delta(
    delta_r: np.ndarray,
    trans_diff: np.ndarray,
    wrist_raw: np.ndarray,
    timestamps: np.ndarray,
    active_mask: np.ndarray,
    *,
    blend_frames: int | None = None,
    cfg: CoTransportGateConfig = DEFAULT_COTRANSPORT_GATE_CFG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Detect and isolate short-window object tracking glitches in ``delta_r = r_after @ r_before^T``.

    Preserves legitimate static/smooth global object offsets while preventing transient
    high-angular-velocity object glitches from being injected into smooth human hand tracks.
    """
    n_f = len(delta_r)
    act = np.asarray(active_mask, dtype=bool)
    out_r = np.asarray(delta_r, dtype=np.float64).copy()
    out_t = np.asarray(trans_diff, dtype=np.float64).copy()
    gated = np.zeros(n_f, dtype=bool)

    if n_f < 5 or int(np.sum(act)) < 3:
        return out_r, out_t, gated, dict(gated_frame_count=0, max_blocked_glitch_deg=0.0)

    dt = np.diff(np.asarray(timestamps, dtype=np.float64))
    dt = np.maximum(dt, 1e-4)

    # Human raw wrist angular velocity (rad/s) and step angle (rad)
    w_rot = np.asarray(wrist_raw[:, :3, :3], dtype=np.float64)
    dw_steps = w_rot[1:] @ w_rot[:-1].transpose(0, 2, 1)
    dtheta_wrist = np.linalg.norm(Rotation.from_matrix(dw_steps).as_rotvec(), axis=1)
    omega_wrist = dtheta_wrist / dt

    # Frame-to-frame object delta rotation rate (rad/s) and step angle (rad)
    dd_steps = out_r[1:] @ out_r[:-1].transpose(0, 2, 1)
    dtheta_step = np.linalg.norm(Rotation.from_matrix(dd_steps).as_rotvec(), axis=1)
    omega_delta = dtheta_step / dt

    eff_blend = int(blend_frames if blend_frames is not None else cfg.default_blend_half_window)
    max_glitch = max(int(cfg.min_glitch_frames), eff_blend)
    # Ensure < 25% corruption in the sliding median window (2 * half_w + 1 > 4 * max_glitch).
    half_w = max(int(cfg.min_median_half_window_frames), 2 * max_glitch)
    act_idx = np.flatnonzero(act)
    quats_all = Rotation.from_matrix(out_r).as_quat()

    local_dev_rad = np.zeros(n_f, dtype=np.float64)
    local_med_quats = quats_all.copy()
    for idx in act_idx:
        lo = max(0, int(idx) - half_w)
        hi = min(n_f, int(idx) + half_w + 1)
        win_mask = act[lo:hi]
        win_quats = quats_all[lo:hi][win_mask]
        if len(win_quats) < 3:
            continue
        q_med = _geodesic_quat_median(win_quats)
        local_med_quats[idx] = q_med
        dot_v = min(1.0, abs(float(np.dot(quats_all[idx], q_med))))
        local_dev_rad[idx] = 2.0 * math.acos(dot_v)

    # Group candidate frames (local_dev > min_outlier_angle_rad) into contiguous active blocks
    # and evaluate ONLY each block's own entry/internal/exit steps so distant glitches never
    # spill over onto nearby smooth transitions.
    cand_indices = [int(i) for i in act_idx if local_dev_rad[int(i)] > cfg.min_outlier_angle_rad]
    blocks: list[list[int]] = []
    for c_i in cand_indices:
        if blocks and c_i == blocks[-1][-1] + 1:
            blocks[-1].append(c_i)
        else:
            blocks.append([c_i])

    short_jump_thresh = float(DEFAULT_WRIST_BOUNDS.radial_deviation_hard_rad)
    for blk in blocks:
        blk_lo, blk_hi = blk[0], blk[-1]
        s_lo = max(0, blk_lo - 1)
        s_hi = min(n_f - 1, blk_hi + 1)
        if s_hi <= s_lo:
            continue
        peak_omega_d = float(np.max(omega_delta[s_lo:s_hi]))
        local_omega_w = float(np.median(omega_wrist[s_lo:s_hi]))
        peak_step_d = float(np.max(dtheta_step[s_lo:s_hi]))
        local_step_w = float(np.median(dtheta_wrist[s_lo:s_hi]))

        allowed_rate = max(cfg.max_sustained_delta_omega_rad_s, local_omega_w + cfg.wrist_omega_margin_rad_s)
        rate_anomaly = peak_omega_d > allowed_rate
        short_block_jump_anomaly = (
            len(blk) <= max_glitch
            and peak_step_d > (local_step_w + short_jump_thresh)
        )
        wrist_quiescent = local_omega_w <= max(cfg.quiescent_wrist_omega_rad_s, 0.5 * peak_omega_d)
        if (rate_anomaly or short_block_jump_anomaly) and wrist_quiescent:
            for k in blk:
                gated[k] = True

    if not np.any(gated):
        return out_r, out_t, gated, dict(gated_frame_count=0, max_blocked_glitch_deg=0.0)

    # Interpolate flagged runs cleanly from nearest un-gated anchor frames (or local geodesic median)
    blocked_angles = [math.degrees(float(local_dev_rad[i])) for i in np.flatnonzero(gated)]
    clean_idx = np.flatnonzero(act & (~gated))
    i = 0
    while i < n_f:
        if not gated[i]:
            i += 1
            continue
        j = i
        while j < n_f and gated[j]:
            j += 1
        # Contiguous flagged run [i, j)
        left_candidates = clean_idx[clean_idx < i]
        right_candidates = clean_idx[clean_idx >= j]
        if len(left_candidates) > 0 and len(right_candidates) > 0:
            il = int(left_candidates[-1])
            ir = int(right_candidates[0])
            rl = Rotation.from_matrix(out_r[il])
            rr = Rotation.from_matrix(out_r[ir])
            rel = rl.inv() * rr
            rel_vec = rel.as_rotvec()
            span_t = max(float(timestamps[ir] - timestamps[il]), 1e-6)
            for k in range(i, j):
                alpha = float(np.clip((timestamps[k] - timestamps[il]) / span_t, 0.0, 1.0))
                out_r[k] = (rl * Rotation.from_rotvec(alpha * rel_vec)).as_matrix()
                out_t[k] = (1.0 - alpha) * out_t[il] + alpha * out_t[ir]
        elif len(left_candidates) > 0:
            il = int(left_candidates[-1])
            out_r[i:j] = out_r[il]
            out_t[i:j] = out_t[il]
        elif len(right_candidates) > 0:
            ir = int(right_candidates[0])
            out_r[i:j] = out_r[ir]
            out_t[i:j] = out_t[ir]
        else:
            for k in range(i, j):
                out_r[k] = Rotation.from_quat(local_med_quats[k]).as_matrix()
        i = j

    return out_r, out_t, gated, dict(
        gated_frame_count=int(np.sum(gated)),
        max_blocked_glitch_deg=round(max(blocked_angles) if blocked_angles else 0.0, 3),
        gated_frames=np.flatnonzero(gated).tolist(),
    )


def summarize_wrist_deviation_track(
    ref_wrists: np.ndarray,
    solved_wrists: np.ndarray,
    sides: Sequence[str],
    hand_valid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize per-hand orthogonal wrist twist/tilt/total deviations across a solved trajectory."""
    per_side: dict[str, Any] = {}
    all_twist: list[float] = []
    all_tilt: list[float] = []
    all_total: list[float] = []
    n_f = int(solved_wrists.shape[0])
    for hi, side in enumerate(sides):
        tw: list[float] = []
        tl: list[float] = []
        tt: list[float] = []
        for t in range(n_f):
            if hand_valid is not None and not bool(hand_valid[t, hi]):
                continue
            d = decompose_hand_rotation_error(ref_wrists[t, hi, :3, :3], solved_wrists[t, hi, :3, :3], side=side)
            tw.append(math.degrees(abs(d['twist_z_rad'])))
            tl.append(math.degrees(d['tilt_rad']))
            tt.append(math.degrees(d['total_rad']))
        if tt:
            per_side[str(side)] = dict(
                max_twist_deg=round(max(tw), 3),
                p95_twist_deg=round(float(np.quantile(tw, 0.95)), 3),
                max_tilt_deg=round(max(tl), 3),
                max_total_deg=round(max(tt), 3),
            )
            all_twist.extend(tw)
            all_tilt.extend(tl)
            all_total.extend(tt)
    return dict(
        per_hand=per_side,
        max_twist_deg=round(max(all_twist), 3) if all_twist else 0.0,
        max_tilt_deg=round(max(all_tilt), 3) if all_tilt else 0.0,
        max_total_deg=round(max(all_total), 3) if all_total else 0.0,
    )
