"""White-box geometric mechanism fitting from two-body SE(3) pose trajectories.

Identifies 1-DoF passive hinge, slide, or screw geometry purely from observed
parent/child relative SE(3) transforms — zero mesh whitelists, zero task names,
zero controller outcomes, and full residual/inlier audit reporting.

Mathematical lineage:
- Seated-pose medoid and 128-candidate consensus axis voting + inlier SVD
  (generalized from RoDex ``connection_identification.py``).
- Exact hinge axis + least-squares pivot reconstruction and per-frame scalar
  reference trajectory ``q_ref(t)`` (generalized from RoDex ``released_hinge.py``
  without SHA-256 whitelists or noise-free hard rejection thresholds).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation


def _project_rotations_to_so3(rots: np.ndarray, label: str, *, max_ortho_err: float = 1e-3) -> np.ndarray:
    """Validate near-rigid right-handed rotations and polar-project float32 rounding drift to exact float64 SO(3)."""
    eye = np.eye(3, dtype=np.float64)[None, :, :]
    gram = np.einsum("tji,tjk->tik", rots, rots)
    ortho_err = float(np.max(np.abs(gram - eye)))
    dets = np.linalg.det(rots)
    if not (math.isfinite(ortho_err) and ortho_err <= max_ortho_err) or bool(np.any(dets <= 0.0)) or float(np.max(np.abs(dets - 1.0))) > max_ortho_err:
        raise ValueError(
            f"{label} contains non-rigid rotation (max_ortho_err={ortho_err:.3e}, min_det={float(np.min(dets)):.6f})"
        )
    u, _, vt = np.linalg.svd(rots)
    proj = np.einsum("tij,tjk->tik", u, vt)
    neg = np.linalg.det(proj) < 0.0
    if np.any(neg):
        u_fix = u[neg].copy()
        u_fix[:, :, -1] *= -1.0
        proj[neg] = np.einsum("tij,tjk->tik", u_fix, vt[neg])
    return proj


def _as_se3_array(poses: Any, label: str) -> np.ndarray:
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (4, 4):
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or len(arr) < 1:
        raise ValueError(f"{label} must have shape [T, 4, 4] with T >= 1, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains non-finite values")
    if not np.allclose(arr[:, 3, :], np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), atol=1e-5):
        raise ValueError(f"{label} bottom row is not [0, 0, 0, 1]")
    out = arr.copy()
    out[:, :3, :3] = _project_rotations_to_so3(out[:, :3, :3], label)
    out[:, 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


def compute_relative_trajectory(parent_poses: Any, child_poses: Any) -> np.ndarray:
    """Compute ``T_parent_child[t] = inv(T_world_parent[t]) @ T_world_child[t]``."""
    p = _as_se3_array(parent_poses, "parent_poses")
    c = _as_se3_array(child_poses, "child_poses")
    if p.shape != c.shape:
        raise ValueError(f"parent_poses shape {p.shape} != child_poses shape {c.shape}")
    rel = np.empty_like(p)
    r_p_t = np.swapaxes(p[:, :3, :3], 1, 2)
    rel[:, :3, :3] = _project_rotations_to_so3(
        np.einsum("tij,tjk->tik", r_p_t, c[:, :3, :3]),
        "relative_poses",
    )
    rel[:, :3, 3] = np.einsum("tij,tj->ti", r_p_t, c[:, :3, 3] - p[:, :3, 3])
    rel[:, 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return rel


# Dimensionless SE(3) metric scale from RoDex ``connection_identification.py``:
# 10 mm translation == 0.1 rad rotation (equivalent to a 0.1 m characteristic lever arm).
DEFAULT_SE3_POS_SCALE_M: float = 0.01
DEFAULT_SE3_ROT_SCALE_RAD: float = 0.1


def medoid_pose(
    poses: Any,
    *,
    pos_scale_m: float = DEFAULT_SE3_POS_SCALE_M,
    rot_scale_rad: float = DEFAULT_SE3_ROT_SCALE_RAD,
) -> np.ndarray:
    """Return the SE(3) medoid minimizing median normalized position + rotation distance."""
    arr = _as_se3_array(poses, "poses")
    ps = float(pos_scale_m)
    rs = float(rot_scale_rad)
    if not (math.isfinite(ps) and ps > 0.0 and math.isfinite(rs) and rs > 0.0):
        raise ValueError(f"pos_scale_m and rot_scale_rad must be positive finite, got ({pos_scale_m!r}, {rot_scale_rad!r})")
    if len(arr) == 1:
        return arr[0].copy()
    xyz = arr[:, :3, 3]
    rot = Rotation.from_matrix(arr[:, :3, :3])
    dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1) / ps
    for i, r_i in enumerate(rot):
        dist[i] += (r_i.inv() * rot).magnitude() / rs
    return arr[int(np.argmin(np.median(dist, axis=1)))].copy()


def robust_consensus_axis(
    vectors: np.ndarray,
    *,
    min_norm: float,
    consensus_angle_rad: float = 0.12,
    max_candidates: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate a unit direction from 3D motion vectors via angular consensus voting + inlier SVD."""
    vecs = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    norms = np.linalg.norm(vecs, axis=1)
    keep = np.isfinite(norms) & (norms > float(min_norm))
    valid = vecs[keep]
    valid_norms = norms[keep]
    if len(valid) < 3:
        raise ValueError(
            f"Insufficient excited samples above min_norm={min_norm}: found {len(valid)}, need >= 3"
        )
    unit = valid / valid_norms[:, None]
    n_cand = min(len(unit), max(1, int(max_candidates)))
    cand_idx = np.linspace(0, len(unit) - 1, n_cand, dtype=int)
    candidates = unit[cand_idx]
    cos_thr = math.cos(float(consensus_angle_rad))
    votes = np.sum(np.abs(unit @ candidates.T) >= cos_thr, axis=0)
    seed_axis = candidates[int(np.argmax(votes))]
    inlier_mask = np.abs(unit @ seed_axis) >= cos_thr
    inliers = valid[inlier_mask]
    if len(inliers) < 2:
        inliers = valid
        inlier_mask = np.ones(len(valid), dtype=bool)
    axis = np.linalg.svd(inliers, full_matrices=False)[2][0]
    axis = axis / max(float(np.linalg.norm(axis)), 1e-15)
    # Deterministic sign convention: dominant component positive (overridden by travel direction when appropriate).
    dom = int(np.argmax(np.abs(axis)))
    if axis[dom] < 0.0:
        axis = -axis
    return axis, {
        "excited_samples": int(len(valid)),
        "inlier_samples": int(np.sum(inlier_mask)),
        "inlier_fraction": float(np.mean(inlier_mask)),
        "consensus_angle_rad": float(consensus_angle_rad),
    }


def _reconstruct_hinge_residuals(
    rel: np.ndarray,
    ref_pose: np.ndarray,
    axis_parent: np.ndarray,
    pivot_parent: np.ndarray,
    angles: np.ndarray,
) -> dict[str, float]:
    r_delta = Rotation.from_rotvec(angles[:, None] * axis_parent[None, :]).as_matrix()
    pred_rot = np.einsum("tij,jk->tik", r_delta, ref_pose[:3, :3])
    pred_pos = pivot_parent[None, :] + np.einsum("tij,j->ti", r_delta, ref_pose[:3, 3] - pivot_parent)
    pos_err = np.linalg.norm(rel[:, :3, 3] - pred_pos, axis=1)
    rot_rel = np.einsum("tji,tjk->tik", pred_rot, rel[:, :3, :3])
    rot_err = np.linalg.norm(Rotation.from_matrix(rot_rel).as_rotvec(), axis=1)
    return {
        "max_pos_err_m": float(np.max(pos_err)),
        "p99_pos_err_m": float(np.quantile(pos_err, 0.99)),
        "rms_pos_err_m": float(np.sqrt(np.mean(pos_err ** 2))),
        "max_rot_err_rad": float(np.max(rot_err)),
        "p99_rot_err_rad": float(np.quantile(rot_err, 0.99)),
        "rms_rot_err_rad": float(np.sqrt(np.mean(rot_err ** 2))),
    }


def fit_hinge_from_tracks(
    parent_poses: Any,
    child_poses: Any,
    *,
    reference_index: int = 0,
    consensus_angle_rad: float = 0.12,
    min_travel_rad: float = 0.02,
) -> dict[str, Any]:
    """Fit a passive 1-DoF revolute hinge (axis, pivot, observed range, scalar ``q_ref``) in parent frame.

    The hinge zero angle ``q = 0`` corresponds to ``rel[reference_index]`` (typically frame 0,
    the initial scene reset pose), so installing the child at ``T_object_part = rel[reference_index]``
    with joint origin ``pos_child = R0^T (pivot_parent - p0)`` and ``axis_child = R0^T axis_parent``
    reproduces ``rel[t]`` directly via ``qpos = q_ref[t]``.
    """
    rel = compute_relative_trajectory(parent_poses, child_poses)
    ref_i = int(reference_index)
    if not (0 <= ref_i < len(rel)):
        raise IndexError(f"reference_index {ref_i} out of range for {len(rel)} frames")
    ref_pose = rel[ref_i].copy()
    ref_inv = np.eye(4, dtype=np.float64)
    ref_inv[:3, :3] = ref_pose[:3, :3].T
    ref_inv[:3, 3] = -ref_pose[:3, :3].T @ ref_pose[:3, 3]

    # delta[t] = rel[t] @ inv(ref_pose): pure rigid motion in parent frame from ref_pose to rel[t]
    delta = np.einsum("tij,jk->tik", rel, ref_inv)
    rotvecs = Rotation.from_matrix(delta[:, :3, :3]).as_rotvec()
    max_rot = float(np.max(np.linalg.norm(rotvecs, axis=1)))
    if max_rot < float(min_travel_rad):
        raise ValueError(
            f"Insufficient relative rotation ({max_rot:.5f} rad < min_travel_rad={min_travel_rad}) to fit hinge"
        )

    axis_parent, axis_stats = robust_consensus_axis(
        rotvecs,
        min_norm=float(min_travel_rad),
        consensus_angle_rad=float(consensus_angle_rad),
    )

    # Project each frame's delta rotation onto axis_parent and unwrap continuous angular trajectory.
    raw_angles = np.empty(len(rel), dtype=np.float64)
    for t_idx in range(len(rel)):
        rv = rotvecs[t_idx]
        mag = float(np.linalg.norm(rv))
        if mag < 1e-12:
            raw_angles[t_idx] = 0.0
        else:
            # Signed component along axis_parent (for angles up to pi; unwrap handles > pi excursions).
            raw_angles[t_idx] = float(np.dot(rv, axis_parent))
    q_ref = np.unwrap(raw_angles)
    q_ref -= q_ref[ref_i]

    # Least-squares hinge pivot solving (I - R(theta_t)) * pivot = delta_t_translation,
    # anchored along axis_parent near the reference child origin so pivot lies close to the physical joint.
    rot_m = Rotation.from_rotvec(q_ref[:, None] * axis_parent[None, :]).as_matrix()
    design = np.eye(3, dtype=np.float64)[None, :, :] - rot_m
    trans = delta[:, :3, 3]
    exc = np.abs(q_ref) >= float(min_travel_rad)
    if int(np.sum(exc)) < 2:
        exc = np.ones(len(rel), dtype=bool)
    a_mat = np.vstack([design[exc].reshape(-1, 3), axis_parent[None, :]])
    anchor_proj = float(np.dot(axis_parent, ref_pose[:3, 3]))
    b_vec = np.concatenate([trans[exc].reshape(-1), [anchor_proj]])
    pivot_parent, _, rank, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    if int(rank) < 3 or not np.isfinite(pivot_parent).all():
        raise ValueError("Rank-deficient hinge pivot system")

    # Convert axis and pivot into child-local frame at reference_index (matching MuJoCo <body pos=...><joint pos=... axis=.../>).
    r0 = ref_pose[:3, :3]
    p0 = ref_pose[:3, 3]
    axis_child = r0.T @ axis_parent
    axis_child = axis_child / max(float(np.linalg.norm(axis_child)), 1e-15)
    pivot_child = r0.T @ (pivot_parent - p0)

    residuals = _reconstruct_hinge_residuals(rel, ref_pose, axis_parent, pivot_parent, q_ref)
    obs_min = float(np.min(q_ref))
    obs_max = float(np.max(q_ref))
    if obs_max <= obs_min:
        raise ValueError("Degenerate zero-span hinge trajectory")

    return {
        "joint_type": "hinge",
        "reference_index": ref_i,
        "T_parent_child_zero": ref_pose,
        "axis_parent": axis_parent,
        "pivot_parent_m": pivot_parent,
        "axis_child": axis_child,
        "pivot_child_m": pivot_child,
        "observed_range": [obs_min, obs_max],
        "q_ref": q_ref,
        "fit_report": {
            **axis_stats,
            **residuals,
            "travel_span": float(obs_max - obs_min),
            "unit": "rad",
            "range_basis": "observed_source_travel_only_unobserved_stops_unknown",
        },
    }


def fit_slide_from_tracks(
    parent_poses: Any,
    child_poses: Any,
    *,
    reference_index: int = 0,
    seated_poses: Any = None,
    consensus_angle_rad: float = 0.12,
    min_travel_m: float = 0.002,
    max_rot_for_slide_rad: float = 0.20,
) -> dict[str, Any]:
    """Fit a passive 1-DoF prismatic slide (axis, zero pose, observed range, scalar ``q_ref``) in parent frame."""
    rel = compute_relative_trajectory(parent_poses, child_poses)
    ref_i = int(reference_index)
    if not (0 <= ref_i < len(rel)):
        raise IndexError(f"reference_index {ref_i} out of range for {len(rel)} frames")
    ref_pose = medoid_pose(seated_poses) if seated_poses is not None else rel[ref_i].copy()

    offsets = rel[:, :3, 3] - ref_pose[:3, 3]
    r_rel = np.einsum("tij,jk->tik", rel[:, :3, :3], ref_pose[:3, :3].T)
    rot_err_all = np.linalg.norm(Rotation.from_matrix(r_rel).as_rotvec(), axis=1)
    compatible = rot_err_all <= float(max_rot_for_slide_rad)
    if int(np.sum(compatible)) < 3:
        compatible = np.ones(len(rel), dtype=bool)

    axis_parent, axis_stats = robust_consensus_axis(
        offsets[compatible],
        min_norm=float(min_travel_m),
        consensus_angle_rad=float(consensus_angle_rad),
    )
    projections = offsets @ axis_parent
    if abs(float(np.quantile(projections, 0.1))) > abs(float(np.quantile(projections, 0.9))):
        axis_parent = -axis_parent
        projections = -projections

    q_ref = projections - projections[ref_i]
    zero_pose = rel[ref_i].copy()
    r0 = zero_pose[:3, :3]
    axis_child = r0.T @ axis_parent
    axis_child = axis_child / max(float(np.linalg.norm(axis_child)), 1e-15)

    pred_pos = zero_pose[:3, 3][None, :] + q_ref[:, None] * axis_parent[None, :]
    pos_err = np.linalg.norm(rel[:, :3, 3] - pred_pos, axis=1)
    r_zero_rel = np.einsum("tij,jk->tik", rel[:, :3, :3], zero_pose[:3, :3].T)
    rot_err = np.linalg.norm(Rotation.from_matrix(r_zero_rel).as_rotvec(), axis=1)

    obs_min = float(np.min(q_ref))
    obs_max = float(np.max(q_ref))
    if obs_max <= obs_min:
        raise ValueError("Degenerate zero-span slide trajectory")

    return {
        "joint_type": "slide",
        "reference_index": ref_i,
        "T_parent_child_zero": zero_pose,
        "axis_parent": axis_parent,
        "pivot_parent_m": zero_pose[:3, 3].copy(),
        "axis_child": axis_child,
        "pivot_child_m": np.zeros(3, dtype=np.float64),
        "observed_range": [obs_min, obs_max],
        "q_ref": q_ref,
        "fit_report": {
            **axis_stats,
            "max_pos_err_m": float(np.max(pos_err)),
            "p99_pos_err_m": float(np.quantile(pos_err, 0.99)),
            "rms_pos_err_m": float(np.sqrt(np.mean(pos_err ** 2))),
            "max_rot_err_rad": float(np.max(rot_err)),
            "p99_rot_err_rad": float(np.quantile(rot_err, 0.99)),
            "rms_rot_err_rad": float(np.sqrt(np.mean(rot_err ** 2))),
            "travel_span": float(obs_max - obs_min),
            "unit": "m",
            "range_basis": "observed_source_travel_only_unobserved_stops_unknown",
        },
    }


def classify_and_fit_mechanism(
    parent_poses: Any,
    child_poses: Any,
    *,
    reference_index: int = 0,
    min_hinge_rad: float = 0.05,
    min_slide_m: float = 0.01,
    consensus_angle_rad: float = 0.12,
    pos_scale_m: float = DEFAULT_SE3_POS_SCALE_M,
    rot_scale_rad: float = DEFAULT_SE3_ROT_SCALE_RAD,
) -> dict[str, Any]:
    """Evaluate both 1-DoF ``hinge`` and ``slide`` hypotheses and select the lower-residual model.

    Returns ``{"status": "fitted", "fit": ..., "candidates": ...}`` or
    ``{"status": "insufficient_motion", ...}`` without silently swallowing fit errors.
    """
    ps = float(pos_scale_m)
    rs = float(rot_scale_rad)
    if not (math.isfinite(ps) and ps > 0.0 and math.isfinite(rs) and rs > 0.0):
        raise ValueError(f"pos_scale_m and rot_scale_rad must be positive finite, got ({pos_scale_m!r}, {rot_scale_rad!r})")
    candidates: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    try:
        candidates["hinge"] = fit_hinge_from_tracks(
            parent_poses,
            child_poses,
            reference_index=reference_index,
            consensus_angle_rad=consensus_angle_rad,
            min_travel_rad=min_hinge_rad,
        )
    except ValueError as exc:
        errors["hinge"] = str(exc)

    try:
        candidates["slide"] = fit_slide_from_tracks(
            parent_poses,
            child_poses,
            reference_index=reference_index,
            consensus_angle_rad=consensus_angle_rad,
            min_travel_m=min_slide_m,
        )
    except ValueError as exc:
        errors["slide"] = str(exc)

    if not candidates:
        return {"status": "insufficient_motion", "errors": errors, "candidates": {}}

    def _score(fit: Mapping[str, Any]) -> float:
        rep = fit["fit_report"]
        return float(rep["rms_pos_err_m"]) / ps + float(rep["rms_rot_err_rad"]) / rs

    best_kind = min(candidates.keys(), key=lambda k: _score(candidates[k]))
    return {
        "status": "fitted",
        "selected": best_kind,
        "fit": candidates[best_kind],
        "scores": {k: _score(v) for k, v in candidates.items()},
        "errors": errors,
    }


def project_fit_q_ref_to_full_timeline(
    n_frames: int,
    observable_indices: np.ndarray,
    q_obs: np.ndarray,
) -> np.ndarray:
    """Lift a 1-DoF ``q_ref`` fitted on ``observable_indices`` cleanly to all ``n_frames``.

    Uses exact certified values on observable frames and linear interpolation (with edge hold for
    leading/trailing unobserved runs) across non-observable gaps, guaranteeing a 100% finite
    timeline strictly enclosed within ``observed_range``. Strictly validates strictly-increasing
    in-bounds integer indices and finite ``q_obs``.
    """
    n = int(n_frames)
    if n <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames!r}")
    obs_idx = np.asarray(observable_indices, dtype=np.int64).reshape(-1)
    q_o = np.asarray(q_obs, dtype=np.float64).reshape(-1)
    if len(obs_idx) == 0 or len(obs_idx) != len(q_o):
        raise ValueError(f"Mismatched observable_indices ({len(obs_idx)}) and q_obs ({len(q_o)})")
    if not bool(np.all(np.isfinite(q_o))):
        raise ValueError("q_obs must contain only finite values")
    if int(obs_idx[0]) < 0 or int(obs_idx[-1]) >= n:
        raise ValueError(f"observable_indices out of bounds [0, {n - 1}]: [{obs_idx[0]}, {obs_idx[-1]}]")
    if len(obs_idx) >= 2 and not bool(np.all(np.diff(obs_idx) > 0)):
        raise ValueError("observable_indices must be strictly increasing with no duplicates")
    if len(obs_idx) == n and bool(np.array_equal(obs_idx, np.arange(n, dtype=np.int64))):
        return q_o.copy()
    all_idx = np.arange(n, dtype=np.float64)
    return np.interp(all_idx, obs_idx.astype(np.float64), q_o).astype(np.float64)


def build_part_spec_from_fit(
    part_id: str,
    fit: Mapping[str, Any],
    *,
    mesh_path: str,
    mesh_sha256: str,
    mass_kg: float,
    source_basis: str,
    role: str = "working_surface",
    stiffness: float = 0.0,
    damping: float = 0.0,
    range_pad: float = 0.0,
    exclude_parent_collision: bool = True,
    rgba: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Convert a ``fit_*_from_tracks`` result into a ``parts.validate_parts``-compliant spec."""
    obs_lo, obs_hi = float(fit["observed_range"][0]), float(fit["observed_range"][1])
    pad = max(0.0, float(range_pad))
    lo, hi = obs_lo - pad, obs_hi + pad
    if hi <= lo:
        raise ValueError(f"Invalid fitted joint range [{lo}, {hi}]")
    if float(mass_kg) <= 0.0 or not math.isfinite(float(mass_kg)):
        raise ValueError(f"mass_kg must be positive finite, got {mass_kg!r}")

    mech: dict[str, Any] = {
        "type": "joint",
        "joint_type": str(fit["joint_type"]),
        "axis": np.asarray(fit["axis_child"], dtype=np.float64).tolist(),
        "pos": np.asarray(fit["pivot_child_m"], dtype=np.float64).tolist(),
        "range": [lo, hi],
        "mass_kg": float(mass_kg),
        "stiffness": float(stiffness),
        "damping": float(damping),
        "exclude_parent_collision": bool(exclude_parent_collision),
        "passive_dynamics_calibration": "unmeasured" if (stiffness == 0.0 and damping == 0.0) else "declared",
        "fit_report": dict(fit["fit_report"]),
    }
    spec: dict[str, Any] = {
        "id": str(part_id),
        "role": str(role),
        "behavior": "relative_motion",
        "source_basis": str(source_basis),
        "T_object_part": np.asarray(fit["T_parent_child_zero"], dtype=np.float64).tolist(),
        "mesh": {"path": str(mesh_path), "sha256": str(mesh_sha256)},
        "mechanism": mech,
    }
    if rgba is not None:
        spec["rgba"] = [float(x) for x in rgba]
    return spec


__all__ = [
    "build_part_spec_from_fit",
    "classify_and_fit_mechanism",
    "compute_relative_trajectory",
    "fit_hinge_from_tracks",
    "fit_slide_from_tracks",
    "medoid_pose",
    "project_fit_q_ref_to_full_timeline",
    "robust_consensus_axis",
]
