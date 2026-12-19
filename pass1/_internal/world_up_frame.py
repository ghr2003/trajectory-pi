"""Pure-geometry world vertical axis (+Z) normalization and camera-up preflight gate.

MuJoCo simulation scenes assume right-handed world coordinates with gravity along ``-Z``
(``[0, 0, -9.81]``) and horizontal support planes with outward normal ``+Z`` (``[0, 0, +1]``).
Some upstream capture datasets (e.g., Y-up tabletop rigs) store world poses and camera
extrinsics with ``+Y`` pointing vertically upward. Importing such tracks into a Z-up
MuJoCo scene without a rigid ``SO(3)`` world-frame rotation tilts gravity 90 degrees sideways
and stands the support plane vertically.

All transforms in this module are exact proper rotations (``R^T R = I``, ``det(R) = +1``),
so composing ``T_cw' = T_cw @ inv(T_world_from_source)`` keeps 3D-to-2D camera pixel
projections strictly invariant to machine precision while aligning world ``+Z`` with true
physical vertical up.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

CANONICAL_UP_AXES: tuple[str, ...] = ("+z", "+y", "-y", "-z", "+x", "-x")
VALID_SOURCE_UP_AXIS_MODES: tuple[str, ...] = ("auto", *CANONICAL_UP_AXES)

_AXIS_UNIT_VECTORS: dict[str, np.ndarray] = {
    "+z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "+y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "+x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-x": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
}

# Exact right-handed SO(3) rotations R such that R @ e_axis == [0, 0, +1] and det(R) == +1.
# In particular, "+y" -> R_x(+90 deg): (x, y, z)_Yup -> (x, -z, y)_Zup.
_ROTATION_TO_Z_UP: dict[str, np.ndarray] = {
    "+z": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    "+y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    "-y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
    "-z": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "+x": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
    "-x": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
}


def normalize_up_axis_spec(raw: Any, *, allow_auto: bool = True) -> str:
    """Validate and normalize a canonical up-axis specifier."""
    if raw is None:
        return "auto" if allow_auto else "+z"
    tok = str(raw).strip().lower()
    aliases = {"z": "+z", "z_up": "+z", "y": "+y", "y_up": "+y", "x": "+x", "x_up": "+x"}
    tok = aliases.get(tok, tok)
    valid = VALID_SOURCE_UP_AXIS_MODES if allow_auto else CANONICAL_UP_AXES
    if tok not in valid:
        raise ValueError(f"Unsupported source_up_axis={raw!r}; expected one of {valid}")
    return tok


def up_axis_from_coordinate_frame_label(label: Any) -> str | None:
    """Infer a non-Z canonical up-axis when a coordinate_frame string explicitly declares one.

    Intentionally returns ``None`` for ``z_up`` labels (such as ``world_right_handed_z_up``)
    so ``source_up_axis="auto"`` still verifies physical uprightness against real camera
    extrinsics when upstream metadata is mislabeled.
    """
    if not isinstance(label, str) or not label.strip():
        return None
    low = label.strip().lower()
    if "y_down" in low or "-y_up" in low or "neg_y_up" in low:
        return "-y"
    if "y_up" in low or "+y_up" in low:
        return "+y"
    if "z_down" in low or "-z_up" in low or "neg_z_up" in low:
        return "-z"
    if "x_down" in low or "-x_up" in low or "neg_x_up" in low:
        return "-x"
    if "x_up" in low or "+x_up" in low:
        return "+x"
    return None


def rotation_to_z_up(up_axis: str) -> np.ndarray:
    """Return exact float64 (3, 3) proper rotation mapping ``up_axis`` onto ``[0, 0, +1]``."""
    key = normalize_up_axis_spec(up_axis, allow_auto=False)
    return _ROTATION_TO_Z_UP[key].copy()


def transform_to_z_up(up_axis: str) -> np.ndarray:
    """Return exact float64 (4, 4) rigid SE(3) transform mapping ``up_axis`` onto ``+Z``."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation_to_z_up(up_axis)
    return T


def is_identity_transform(T: np.ndarray, *, atol: float = 1e-12) -> bool:
    arr = np.asarray(T, dtype=np.float64)
    return arr.shape == (4, 4) and bool(np.allclose(arr, np.eye(4, dtype=np.float64), atol=atol, rtol=0.0))


def _validate_rigid_se3_stack(
    arr: np.ndarray,
    *,
    label: str = "transform",
    max_ortho_err: float = 1e-2,
) -> np.ndarray:
    """Validate that an ``(..., 4, 4)`` array contains finite proper rigid SE(3) transforms."""
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim < 2 or mat.shape[-2:] != (4, 4) or mat.size == 0 or not np.isfinite(mat).all():
        raise ValueError(f"{label} must be non-empty finite (..., 4, 4), got shape {mat.shape}")
    flat = mat.reshape(-1, 4, 4)
    expected_bottom = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not np.allclose(flat[:, 3, :], expected_bottom[None, :], atol=1e-6, rtol=0.0):
        raise ValueError(f"{label} bottom row must be [0, 0, 0, 1], got {flat[0, 3, :]!r}")
    R = flat[:, :3, :3]
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    rtr = np.einsum("nji,njk->nik", R, R)
    ortho_err = float(np.max(np.abs(rtr - eye3)))
    dets = np.linalg.det(R)
    min_det = float(np.min(dets))
    if ortho_err > max_ortho_err or min_det <= 0.0:
        raise ValueError(
            f"{label} must be proper rigid SO(3) (ortho_err={ortho_err:.3e}, min_det={min_det:.6f})"
        )
    return mat


def validate_rigid_se3_transform(
    T: np.ndarray,
    *,
    label: str = "transform",
    max_ortho_err: float = 1e-2,
) -> np.ndarray:
    """Validate a single ``(4, 4)`` finite proper rigid SE(3) transform."""
    mat = np.asarray(T, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"{label} must be finite (4, 4), got shape {mat.shape}")
    return _validate_rigid_se3_stack(mat, label=label, max_ortho_err=max_ortho_err)


def apply_world_rigid_transform_to_poses(poses: np.ndarray, T_new_from_old: np.ndarray) -> np.ndarray:
    """Left-multiply ``(..., 4, 4)`` world poses by rigid ``T_new_from_old`` (preserving local frames)."""
    T = validate_rigid_se3_transform(T_new_from_old, label="T_new_from_old")
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected poses shape (..., 4, 4), got {arr.shape}")
    if is_identity_transform(T):
        return arr.copy()
    R = T[:3, :3]
    t = T[:3, 3]
    out = arr.copy()
    out[..., :3, :3] = np.einsum("ij,...jk->...ik", R, arr[..., :3, :3])
    out[..., :3, 3] = np.einsum("ij,...j->...i", R, arr[..., :3, 3]) + t
    out[..., 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


def apply_world_rigid_transform_to_points(points: np.ndarray, T_new_from_old: np.ndarray) -> np.ndarray:
    """Transform ``(..., 3)`` world points by rigid ``T_new_from_old``."""
    T = validate_rigid_se3_transform(T_new_from_old, label="T_new_from_old")
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim < 1 or pts.shape[-1] != 3:
        raise ValueError(f"Expected points shape (..., 3), got {pts.shape}")
    if is_identity_transform(T):
        return pts.copy()
    return np.einsum("ij,...j->...i", T[:3, :3], pts) + T[:3, 3]


def _normalize_camera_pose_stack(T_world_camera: np.ndarray) -> np.ndarray:
    arr = np.asarray(T_world_camera, dtype=np.float64)
    if arr.shape == (4, 4):
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] < 1 or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite T_world_camera shape (4, 4) or (N, 4, 4), got {arr.shape}")
    return _validate_rigid_se3_stack(arr, label="T_world_camera")


def measure_camera_uprightness(
    T_world_camera: np.ndarray,
    *,
    up_axis: str = "+z",
) -> dict[str, Any]:
    """Measure pinhole camera uprightness relative to a candidate canonical world-up axis.

    Under OpenCV pinhole camera convention (``+X`` right, ``+Y`` down, ``+Z`` forward in
    camera frame), the world-space image-up vector is ``cam_up = -R_wc[:, 1]`` and the
    world-space image-right vector is ``cam_right = R_wc[:, 0]``.

    Spherical-geometry uprightness criterion (zero arbitrary constants):
    under ``R_wc = R_yaw @ R_pitch(p) @ R_roll(r)``, ``cam_up . u = cos(p) cos(r)`` and
    ``|cam_right . u| = cos(p) |sin(r)|``. A camera is strictly upright iff:
      1. ``cam_up . u > 0`` (image top is in the upper hemisphere, not inverted), AND
      2. ``cam_up . u > |cam_right . u|`` (equivalently ``|r| < 45 deg`` for any pitch
         ``|p| < 90 deg``; guarantees any 90-degree Y-up-in-Z-up mislabeling fails cleanly).
    """
    axis_key = normalize_up_axis_spec(up_axis, allow_auto=False)
    u = _AXIS_UNIT_VECTORS[axis_key]
    poses = _normalize_camera_pose_stack(T_world_camera)
    R_wc = poses[:, :3, :3]
    cam_right = R_wc[:, :, 0]
    cam_up = -R_wc[:, :, 1]
    cam_fwd = R_wc[:, :, 2]

    up_dots = cam_up @ u
    abs_right_dots = np.abs(cam_right @ u)
    fwd_dots = cam_fwd @ u
    horizon_roll_deg = np.degrees(np.arctan2(abs_right_dots, up_dots))

    up_med = float(np.median(up_dots))
    up_min = float(np.min(up_dots))
    up_mean = float(np.mean(up_dots))
    right_med = float(np.median(abs_right_dots))
    right_max = float(np.max(abs_right_dots))
    fwd_med = float(np.median(fwd_dots))
    roll_med_deg = float(np.median(horizon_roll_deg))
    upright = bool(up_med > 0.0 and up_med > right_med)

    return {
        "tested_up_axis": axis_key,
        "n_frames": int(poses.shape[0]),
        "upright": upright,
        "up_dot_median": round(up_med, 6),
        "up_dot_min": round(up_min, 6),
        "up_dot_mean": round(up_mean, 6),
        "abs_right_dot_median": round(right_med, 6),
        "abs_right_dot_max": round(right_max, 6),
        "fwd_dot_median": round(fwd_med, 6),
        "up_tilt_deg_median": round(math.degrees(math.acos(max(-1.0, min(1.0, up_med)))), 3),
        "horizon_roll_deg_median": round(roll_med_deg, 3),
        "mean_cam_up_world": [round(float(x), 6) for x in cam_up.mean(axis=0)],
        "mean_cam_right_world": [round(float(x), 6) for x in cam_right.mean(axis=0)],
    }


def infer_world_up_axis_from_cameras(
    cameras_by_view: Mapping[str, np.ndarray],
    *,
    roles_by_view: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Infer the true physical world-up axis from calibrated real camera extrinsics.

    Prefers allocentric (tripod/room-fixed) views when available because head-mounted
    egocentric cameras can pitch steeply downward. Never rotates away from ``+z`` if
    ``+z`` already satisfies uprightness across all evaluated views.
    """
    if not cameras_by_view:
        raise ValueError("infer_world_up_axis_from_cameras requires at least one calibrated view")

    roles = roles_by_view or {}
    allo_views = {vid: T for vid, T in cameras_by_view.items() if str(roles.get(vid, "")).lower() == "allocentric"}
    eval_views = allo_views if allo_views else dict(cameras_by_view)
    eval_scope = "allocentric" if allo_views else "all_views"

    axis_scores: dict[str, dict[str, Any]] = {}
    for axis in CANONICAL_UP_AXES:
        per_view = {vid: measure_camera_uprightness(T, up_axis=axis) for vid, T in sorted(eval_views.items())}
        up_vals = [m["up_dot_median"] for m in per_view.values()]
        r_vals = [m["abs_right_dot_median"] for m in per_view.values()]
        n_upright = sum(1 for m in per_view.values() if m["upright"])
        axis_scores[axis] = {
            "all_upright": bool(n_upright == len(per_view)),
            "n_upright": int(n_upright),
            "n_views": int(len(per_view)),
            "min_up_dot": round(float(min(up_vals)), 6),
            "median_up_dot": round(float(np.median(up_vals)), 6),
            "max_abs_right_dot": round(float(max(r_vals)), 6),
            "per_view": per_view,
        }

    z_score = axis_scores["+z"]
    if z_score["all_upright"]:
        return {
            "resolved_up_axis": "+z",
            "needs_rotation": False,
            "resolution_basis": "already_z_up_by_camera_extrinsics",
            "evaluated_scope": eval_scope,
            "evaluated_views": sorted(eval_views.keys()),
            "z_up_check": z_score,
            "selected_axis_check": z_score,
        }

    # +z failed uprightness on at least one calibrated view; pick canonical axis where all views are upright.
    candidates = [axis for axis in CANONICAL_UP_AXES if axis != "+z" and axis_scores[axis]["all_upright"]]
    if len(candidates) == 1:
        best = candidates[0]
        return {
            "resolved_up_axis": best,
            "needs_rotation": True,
            "resolution_basis": "measured_real_camera_extrinsics",
            "evaluated_scope": eval_scope,
            "evaluated_views": sorted(eval_views.keys()),
            "z_up_check": z_score,
            "selected_axis_check": axis_scores[best],
        }
    if len(candidates) > 1:
        # Rank deterministically by highest minimum cam_up dot, then smallest horizon roll.
        candidates.sort(
            key=lambda a: (
                -axis_scores[a]["min_up_dot"],
                axis_scores[a]["max_abs_right_dot"],
                -axis_scores[a]["median_up_dot"],
                CANONICAL_UP_AXES.index(a),
            )
        )
        best = candidates[0]
        return {
            "resolved_up_axis": best,
            "needs_rotation": True,
            "resolution_basis": "measured_real_camera_extrinsics",
            "evaluated_scope": eval_scope,
            "evaluated_views": sorted(eval_views.keys()),
            "z_up_check": z_score,
            "selected_axis_check": axis_scores[best],
        }

    summary = {
        ax: {
            "n_upright": sc["n_upright"],
            "min_up_dot": sc["min_up_dot"],
            "max_abs_right_dot": sc["max_abs_right_dot"],
        }
        for ax, sc in axis_scores.items()
    }
    raise ValueError(
        "Unable to infer an upright canonical world-up axis from real camera extrinsics "
        f"(scope={eval_scope}, views={sorted(eval_views.keys())}, axis_scores={summary}). "
        "Provide explicit source_up_axis or verify camera extrinsic convention."
    )


def verify_bound_camera_world_up(
    T_world_camera: np.ndarray,
    *,
    context_label: str = "primary_camera",
) -> dict[str, Any]:
    """Hard preflight gate: refuse sideways or inverted cameras in Z-up MuJoCo world coordinates."""
    metrics = measure_camera_uprightness(T_world_camera, up_axis="+z")
    if not metrics["upright"]:
        # Identify which canonical axis looks most upright purely for actionable error diagnosis.
        alt_scores = {
            ax: measure_camera_uprightness(T_world_camera, up_axis=ax)
            for ax in CANONICAL_UP_AXES
            if ax != "+z"
        }
        best_alt = max(
            alt_scores.items(),
            key=lambda kv: (1 if kv[1]["upright"] else 0, kv[1]["up_dot_median"], -kv[1]["abs_right_dot_median"]),
        )
        hint = (
            f" Camera appears upright along '{best_alt[0]}' "
            f"(up_dot={best_alt[1]['up_dot_median']:+.3f}, |right_dot|={best_alt[1]['abs_right_dot_median']:.3f}); "
            f"apply a rigid {best_alt[0]} -> +z world-up rotation (e.g. source_up_axis='{best_alt[0]}')."
            if best_alt[1]["upright"]
            else " Check camera extrinsic convention and world gravity alignment."
        )
        raise ValueError(
            f"World-up preflight failed for {context_label}: bound camera is not upright relative to "
            f"MuJoCo +Z world_up (up_dot_median={metrics['up_dot_median']:+.4f}, "
            f"abs_right_dot_median={metrics['abs_right_dot_median']:.4f}, "
            f"horizon_roll_deg={metrics['horizon_roll_deg_median']:.1f}, "
            f"mean_cam_up={metrics['mean_cam_up_world']}).{hint}"
        )
    return metrics


__all__ = [
    "CANONICAL_UP_AXES",
    "VALID_SOURCE_UP_AXIS_MODES",
    "apply_world_rigid_transform_to_points",
    "apply_world_rigid_transform_to_poses",
    "infer_world_up_axis_from_cameras",
    "is_identity_transform",
    "measure_camera_uprightness",
    "normalize_up_axis_spec",
    "rotation_to_z_up",
    "transform_to_z_up",
    "up_axis_from_coordinate_frame_label",
    "validate_rigid_se3_transform",
    "verify_bound_camera_world_up",
]
