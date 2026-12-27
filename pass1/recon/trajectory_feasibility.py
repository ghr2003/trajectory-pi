"""White-box physical trajectory feasibility ops for Pass-1 reconstruction (SSOT).

Strictly contains ONLY two auditable, scale-aware physical ops (NEVER object-object relaxation):
  1. ``sanitize_isolated_tracking_glitches`` (Stage D, pre-articulation):
     Scale-invariant isolated occlusion-spike detection & exact SE(3) SLERP interpolation over real timestamps.
  2. ``project_trajectories_above_worktop`` (Pipeline post-scale, pre-Stage F):
     Bounded metric worktop non-penetration projection (across parent + articulated child meshes) with
     zero-phase Gaussian envelope smoothing, hard non-penetration re-clamping, and 2D SAM3 reprojection guard.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    PhysicsGateParams,
    ReconPolicyConfig,
)
from pass1.recon.articulated_rgb import compute_part_world_poses_from_spec
from pass1.recon.scene_verifier import compute_reprojection_coverage
from pass1.scene_adapter.collision_fidelity import load_obj_mesh


def _normalize_timestamps(
    timestamps_s: Sequence[float] | np.ndarray | None,
    n_frames: int,
) -> tuple[np.ndarray, str]:
    """Return strictly increasing zero-anchored timestamps in seconds (fallback 30 Hz)."""
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64), "empty"
    if timestamps_s is not None:
        arr = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
        if len(arr) == n_frames and np.all(np.isfinite(arr)):
            if n_frames == 1:
                return np.array([0.0], dtype=np.float64), "timestamps_s"
            diffs = np.diff(arr)
            if np.all(diffs > 1e-9):
                return arr - float(arr[0]), "timestamps_s"
    return np.arange(n_frames, dtype=np.float64) / 30.0, "fallback_30hz"


def _rot_geodesic_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)))
    return float(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))


def sanitize_isolated_tracking_glitches(
    T_wo: np.ndarray,
    obs: np.ndarray,
    timestamps_s: Sequence[float] | np.ndarray | None,
    mesh_radius_m: float,
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Detect and SE(3)-interpolate strictly bracketed isolated occlusion spikes without erasing real motion.

    A contiguous run ``[a..b]`` (``1 <= a <= b <= N-2``) bracketed by valid observed anchors ``a-1`` and
    ``b+1`` is sanitized ONLY IF:
      (a) Run duration ``<= policy.traj_glitch_max_duration_s``;
      (b) Both entry step ``(a-1 -> a)`` AND exit step ``(b -> b+1)`` exceed physical jump bounds
          (``trans_jump > policy.traj_glitch_rel_disp_factor * max(mesh_radius_m, 1e-3)`` OR
           ``rot_vel > policy.pose_track_max_ang_vel_rad_s``); AND
      (c) Bracket endpoints ``(a-1, b+1)`` are mutually consistent:
          translational bracket ``<= policy.traj_glitch_bracket_consistency_ratio * max(entry_trans, exit_trans)``
          (when translational spike occurred, else ``<= disp_thresh``), and when a rotational spike occurred,
          ``bracket_rot <= max(policy.pose_track_max_ang_vel_rad_s * dt_bracket, 0.25)``.
    """
    T_out = np.asarray(T_wo, dtype=np.float64).copy()
    obs_out = np.asarray(obs, dtype=bool).copy()
    if T_out.ndim != 3 or T_out.shape[1:] != (4, 4):
        raise ValueError(f"Expected T_wo shape (N, 4, 4), got {T_out.shape}")
    n = int(T_out.shape[0])
    if obs_out.shape != (n,):
        raise ValueError(f"Expected obs shape ({n},), got {obs_out.shape}")

    ts, ts_source = _normalize_timestamps(timestamps_s, n)
    rad = max(float(mesh_radius_m) if math.isfinite(float(mesh_radius_m)) else 0.0, 1e-3)
    disp_thresh = float(policy.traj_glitch_rel_disp_factor) * rad
    ang_vel_thresh = float(policy.pose_track_max_ang_vel_rad_s)
    max_dur_s = float(policy.traj_glitch_max_duration_s)
    bracket_ratio = float(policy.traj_glitch_bracket_consistency_ratio)

    sanitized_frames: list[int] = []
    sanitized_spans: list[dict[str, Any]] = []
    untouched_events: list[dict[str, Any]] = []

    if n < 3:
        return T_out, obs_out, {
            "applied": False,
            "n_frames": n,
            "timestamps_source": ts_source,
            "mesh_radius_m": round(rad, 6),
            "disp_thresh_m": round(disp_thresh, 6),
            "ang_vel_thresh_rad_s": round(ang_vel_thresh, 4),
            "max_duration_s": max_dur_s,
            "bracket_consistency_ratio": bracket_ratio,
            "calibration_status": str(policy.traj_feasibility_calibration_status),
            "n_sanitized_frames": 0,
            "sanitized_frames": [],
            "sanitized_spans": [],
            "untouched_events": [],
        }

    def _step_metrics(i0: int, i1: int) -> tuple[float, float, float, bool, bool]:
        dt = max(float(ts[i1] - ts[i0]), 1e-6)
        t_jump = float(np.linalg.norm(T_out[i1, :3, 3] - T_out[i0, :3, 3]))
        r_jump = _rot_geodesic_rad(T_out[i0, :3, :3], T_out[i1, :3, :3])
        r_vel = r_jump / dt
        is_t = t_jump > disp_thresh
        is_r = r_vel > ang_vel_thresh
        return t_jump, r_jump, r_vel, is_t, is_r

    def _run_duration_s(a_idx: int, b_idx: int) -> float:
        # Exact Voronoi time support represented by discrete samples [a_idx..b_idx]
        return float(0.5 * ((ts[b_idx] + ts[b_idx + 1]) - (ts[a_idx - 1] + ts[a_idx])))

    def _bracket_consistent(
        a_idx: int,
        b_idx: int,
        entry_t: float,
        exit_t: float,
        any_t_spike: bool,
        any_r_spike: bool,
    ) -> tuple[bool, float, float, float]:
        dt_b = max(float(ts[b_idx + 1] - ts[a_idx - 1]), 1e-6)
        b_trans = float(np.linalg.norm(T_out[b_idx + 1, :3, 3] - T_out[a_idx - 1, :3, 3]))
        b_rot = _rot_geodesic_rad(T_out[a_idx - 1, :3, :3], T_out[b_idx + 1, :3, :3])
        if any_t_spike:
            trans_ok = b_trans <= bracket_ratio * max(entry_t, exit_t)
        else:
            trans_ok = b_trans <= disp_thresh
        rot_limit = ang_vel_thresh * dt_b
        rot_ok = (b_rot <= rot_limit) if any_r_spike else True
        score = (b_trans / max(disp_thresh, 1e-6)) + (b_rot / max(rot_limit, 1e-6))
        return bool(trans_ok and rot_ok), b_trans, b_rot, float(score)

    a = 1
    while a <= n - 2:
        if not (bool(obs_out[a - 1]) and bool(obs_out[a])):
            a += 1
            continue
        entry_t, entry_r, entry_rv, entry_is_t, entry_is_r = _step_metrics(a - 1, a)
        if not (entry_is_t or entry_is_r):
            a += 1
            continue

        # Search all candidate ends b >= a within max_duration_s for the best consistent bracket (a-1, b+1)
        best_cand: dict[str, Any] | None = None
        saw_inconsistent_within_dur = False
        b = a
        while b <= n - 2:
            dur_s = _run_duration_s(a, b)
            if dur_s > max_dur_s + 1e-9:
                break
            if bool(obs_out[b + 1]):
                exit_t, exit_r, exit_rv, exit_is_t, exit_is_r = _step_metrics(b, b + 1)
                if exit_is_t or exit_is_r:
                    any_t = entry_is_t or exit_is_t
                    any_r = entry_is_r or exit_is_r
                    ok, b_trans, b_rot, score = _bracket_consistent(a, b, entry_t, exit_t, any_t, any_r)
                    if ok:
                        if best_cand is None or score < best_cand["score"] - 1e-9:
                            best_cand = {
                                "b": b,
                                "dur_s": dur_s,
                                "score": score,
                                "entry_t": entry_t,
                                "exit_t": exit_t,
                                "entry_rv": entry_rv,
                                "exit_rv": exit_rv,
                                "b_trans": b_trans,
                                "b_rot": b_rot,
                            }
                    else:
                        saw_inconsistent_within_dur = True
            b += 1

        if best_cand is not None:
            b_sel = int(best_cand["b"])
            t0_s, t1_s = float(ts[a - 1]), float(ts[b_sel + 1])
            dt_span = max(t1_s - t0_s, 1e-9)
            p0 = T_out[a - 1, :3, 3].copy()
            p1 = T_out[b_sel + 1, :3, 3].copy()
            slerp = Slerp(
                np.array([t0_s, t1_s], dtype=np.float64),
                Rotation.from_matrix(np.stack([T_out[a - 1, :3, :3], T_out[b_sel + 1, :3, :3]], axis=0)),
            )
            for k in range(a, b_sel + 1):
                alpha = float(np.clip((float(ts[k]) - t0_s) / dt_span, 0.0, 1.0))
                T_interp = np.eye(4, dtype=np.float64)
                T_interp[:3, :3] = slerp([float(ts[k])]).as_matrix()[0]
                T_interp[:3, 3] = (1.0 - alpha) * p0 + alpha * p1
                T_out[k] = T_interp
                obs_out[k] = False
                sanitized_frames.append(int(k))

            sanitized_spans.append(
                {
                    "start_frame": int(a),
                    "end_frame": int(b_sel),
                    "duration_s": round(float(best_cand["dur_s"]), 5),
                    "entry_trans_m": round(float(best_cand["entry_t"]), 6),
                    "exit_trans_m": round(float(best_cand["exit_t"]), 6),
                    "entry_rot_vel_rad_s": round(float(best_cand["entry_rv"]), 4),
                    "exit_rot_vel_rad_s": round(float(best_cand["exit_rv"]), 4),
                    "bracket_trans_m": round(float(best_cand["b_trans"]), 6),
                    "bracket_rot_rad": round(float(best_cand["b_rot"]), 6),
                }
            )
            # Advance to b_sel + 1 so b_sel + 1 can serve as left anchor for a later independent spike
            a = b_sel + 1
            continue

        # No valid isolated glitch span matched; diagnose honestly for audit receipt without mutating T_out!
        long_return_end: int | None = None
        for b_long in range(b, n - 1):
            if not bool(obs_out[b_long + 1]):
                continue
            ex_t, _ex_r, _ex_rv, ex_is_t, ex_is_r = _step_metrics(b_long, b_long + 1)
            if ex_is_t or ex_is_r:
                ok_l, _, _, _ = _bracket_consistent(
                    a, b_long, entry_t, ex_t, entry_is_t or ex_is_t, entry_is_r or ex_is_r
                )
                if ok_l:
                    long_return_end = b_long
                    break

        if long_return_end is not None:
            untouched_events.append(
                {
                    "start_frame": int(a),
                    "end_frame": int(long_return_end),
                    "duration_s": round(_run_duration_s(a, long_return_end), 5),
                    "reason": "duration_exceeded",
                    "entry_trans_m": round(entry_t, 6),
                    "entry_rot_vel_rad_s": round(entry_rv, 4),
                }
            )
            # Skip past the long return end so we don't log duplicate sub-events for the same motion span
            a = long_return_end + 1
        else:
            untouched_events.append(
                {
                    "start_frame": int(a),
                    "reason": "inconsistent_bracket" if saw_inconsistent_within_dur else "unclosed_step_jump",
                    "entry_trans_m": round(entry_t, 6),
                    "entry_rot_vel_rad_s": round(entry_rv, 4),
                }
            )
            a += 1

    receipt = {
        "applied": bool(len(sanitized_frames) > 0),
        "n_frames": n,
        "timestamps_source": ts_source,
        "mesh_radius_m": round(rad, 6),
        "disp_thresh_m": round(disp_thresh, 6),
        "ang_vel_thresh_rad_s": round(ang_vel_thresh, 4),
        "max_duration_s": max_dur_s,
        "bracket_consistency_ratio": bracket_ratio,
        "calibration_status": str(policy.traj_feasibility_calibration_status),
        "n_sanitized_frames": len(sanitized_frames),
        "sanitized_frames": sanitized_frames,
        "sanitized_spans": sanitized_spans,
        "untouched_events": untouched_events,
    }
    return T_out, obs_out, receipt


def project_trajectories_above_worktop(
    T_world_object: np.ndarray,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    timestamps_s: Sequence[float] | np.ndarray | None,
    *,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_positions: np.ndarray | None = None,
    obj_masks_by_id: Mapping[str, np.ndarray] | None = None,
    T_world_camera: np.ndarray | None = None,
    K: np.ndarray | None = None,
    phys: PhysicsGateParams | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Lift trajectories above the z=0 worktop in exact metric Z-up coordinates with smoothing and 2D reproj guard.

    Strictly performs ONLY bounded z>=0 worktop clearance (NEVER object-object relaxation):
      - Computes per-frame exact world lowest vertex ``z_min(t)`` across parent mesh and articulated child parts.
      - No-op if ``max_dip <= phys.initial_penetration_tolerance_m``.
      - Skips honestly (``status="skipped_excessive_dip"``) if ``max_dip > policy.traj_worktop_proj_max_lift_m``.
      - Smooths target lift with a zero-phase Gaussian over ``policy.traj_worktop_proj_smooth_s`` and hard re-clamps
        ``dz(t) = max(dz_smooth(t), dip(t))`` on every penetrating frame so smoothing never re-introduces penetration.
      - Reverts per object (``status="rejected_reproj_drop"``) if 2D SAM3 reprojection coverage drops below
        ``policy.scene_verifier_min_rel_reproj_coverage_ratio * base_cov``.
    """
    T_out = np.asarray(T_world_object, dtype=np.float64).copy()
    oids = [str(o) for o in object_ids]
    if T_out.ndim != 4 or T_out.shape[0] != len(oids) or T_out.shape[2:] != (4, 4):
        raise ValueError(f"Invalid T_world_object shape {T_out.shape} for {len(oids)} objects")

    n_frames = int(T_out.shape[1])
    phys_eff = phys if phys is not None else PhysicsGateParams()
    tol_m = float(phys_eff.initial_penetration_tolerance_m)
    max_lift_limit_m = float(policy.traj_worktop_proj_max_lift_m)
    smooth_s = float(policy.traj_worktop_proj_smooth_s)
    min_reproj_ratio = float(policy.scene_verifier_min_rel_reproj_coverage_ratio)

    ts, ts_source = _normalize_timestamps(timestamps_s, n_frames)
    median_dt = float(np.median(np.diff(ts))) if n_frames >= 2 else (1.0 / 30.0)
    sigma_frames = (0.5 * smooth_s / max(median_dt, 1e-6)) if (smooth_s > 0.0 and n_frames >= 3) else 0.0

    pj_names = list(passive_joint_names or ())
    can_check_reproj = bool(obj_masks_by_id) and (T_world_camera is not None) and (K is not None)

    per_object: dict[str, dict[str, Any]] = {}
    projected_oids: list[str] = []

    for oi, oid in enumerate(oids):
        if n_frames == 0:
            per_object[oid] = {"status": "noop_empty", "max_dip_m": 0.0, "max_lift_m": 0.0}
            continue
        mesh_p = Path(str(object_meshes[oid]))
        v_parent, _ = load_obj_mesh(mesh_p)
        if len(v_parent) == 0:
            per_object[oid] = {"status": "noop_empty_mesh", "max_dip_m": 0.0, "max_lift_m": 0.0}
            continue

        # Exact per-frame world lowest vertex z_min(t) across parent mesh
        T_obj = T_out[oi]  # (N, 4, 4)
        z_parent_min = np.min(v_parent @ T_obj[:, 2, :3].T, axis=0) + T_obj[:, 2, 3]
        z_min = z_parent_min.copy()

        # Include any articulated child meshes at passive_joint_positions[t] via SSOT FK
        for pspec in (articulated_parts_by_parent or {}).get(oid) or ():
            mrec = pspec.get("mesh")
            if not (isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file()):
                continue
            v_child, _ = load_obj_mesh(Path(str(mrec["path"])))
            if len(v_child) == 0:
                continue
            pid = str(pspec.get("id") or "part")
            jname = f"rgb_part_joint_{oid}_{pid}"
            if passive_joint_positions is not None and jname in pj_names:
                q_col = np.asarray(passive_joint_positions[:, pj_names.index(jname)], dtype=np.float64)
            else:
                q_col = np.zeros(n_frames, dtype=np.float64)
            T_child = compute_part_world_poses_from_spec(T_obj, pspec, q_col)
            z_child_min = np.min(v_child @ T_child[:, 2, :3].T, axis=0) + T_child[:, 2, 3]
            z_min = np.minimum(z_min, z_child_min)

        dip = np.maximum(0.0, -z_min)
        max_dip = float(np.max(dip))

        if max_dip <= tol_m:
            per_object[oid] = {
                "status": "noop_within_tolerance",
                "max_dip_m": round(max_dip, 6),
                "max_lift_m": 0.0,
                "n_lifted_frames": 0,
            }
            continue

        if max_dip > max_lift_limit_m:
            per_object[oid] = {
                "status": "skipped_excessive_dip",
                "max_dip_m": round(max_dip, 6),
                "max_lift_limit_m": round(max_lift_limit_m, 6),
                "max_lift_m": 0.0,
                "n_lifted_frames": 0,
            }
            continue

        pen_mask = dip > tol_m
        dz_raw = np.where(pen_mask, dip, 0.0)
        if sigma_frames > 1e-6:
            dz_smooth = gaussian_filter1d(dz_raw, sigma=sigma_frames, mode="nearest")
            dz_smooth = np.maximum(0.0, dz_smooth)
        else:
            dz_smooth = dz_raw.copy()

        # Hard re-clamp on every penetrating frame so smoothing NEVER re-introduces penetration
        dz = dz_smooth.copy()
        dz[pen_mask] = np.maximum(dz_smooth[pen_mask], dip[pen_mask])

        T_cand_obj = T_obj.copy()
        T_cand_obj[:, 2, 3] += dz

        # Anti-fabrication 2D reprojection guard using SSOT compute_reprojection_coverage
        # Evaluate identical apples-to-apples keyframes INCLUDING peak-dip frame argmax(dip)!
        base_cov: float | None = None
        after_cov: float | None = None
        reproj_skipped_reason: str | None = None
        if can_check_reproj and oid in (obj_masks_by_id or {}):
            sub_parts = {oid: (articulated_parts_by_parent or {})[oid]} if (articulated_parts_by_parent and oid in articulated_parts_by_parent) else None
            masks_oid = np.asarray(obj_masks_by_id[oid], dtype=bool)  # type: ignore[index]
            if masks_oid.ndim != 3 or masks_oid.shape[0] != n_frames or masks_oid.shape[1] <= 0 or masks_oid.shape[2] <= 0:
                reproj_skipped_reason = f"mask_shape_mismatch:{list(masks_oid.shape)}_expected_n_frames={n_frames}"
            else:
                areas_oid = masks_oid.reshape(n_frames, -1).sum(axis=1)
                vis_oid = np.where(areas_oid >= 10)[0]
                disp_base = np.linalg.norm(T_obj[:, :3, 3] - T_obj[0:1, :3, 3], axis=-1)
                kf_set = {0, int(np.argmax(dip)), int(np.argmax(disp_base))}
                if len(vis_oid) > 0:
                    kf_set.add(int(vis_oid[-1]))
                kf_list = sorted(f for f in kf_set if 0 <= f < n_frames and int(areas_oid[f]) >= 10)
                kf_map = {oid: kf_list} if kf_list else None
                base_rep = compute_reprojection_coverage(
                    object_ids=[oid],
                    object_meshes={oid: str(mesh_p)},
                    T_world_object=T_obj[None, :, :, :],
                    obj_masks_by_id={oid: masks_oid},
                    T_world_camera=np.asarray(T_world_camera, dtype=np.float64),
                    K=np.asarray(K, dtype=np.float64),
                    articulated_parts_by_parent=sub_parts,
                    passive_joint_names=pj_names,
                    passive_joint_positions=passive_joint_positions,
                    keyframes_by_oid=kf_map,
                )
                after_rep = compute_reprojection_coverage(
                    object_ids=[oid],
                    object_meshes={oid: str(mesh_p)},
                    T_world_object=T_cand_obj[None, :, :, :],
                    obj_masks_by_id={oid: masks_oid},
                    T_world_camera=np.asarray(T_world_camera, dtype=np.float64),
                    K=np.asarray(K, dtype=np.float64),
                    articulated_parts_by_parent=sub_parts,
                    passive_joint_names=pj_names,
                    passive_joint_positions=passive_joint_positions,
                    keyframes_by_oid=kf_map,
                )
                base_cov = float((base_rep.get(oid) or {}).get("mean_coverage", 0.0))
                after_cov = float((after_rep.get(oid) or {}).get("mean_coverage", 0.0))
                if base_cov > 0.01 and after_cov < min_reproj_ratio * base_cov:
                    per_object[oid] = {
                        "status": "rejected_reproj_drop",
                        "max_dip_m": round(max_dip, 6),
                        "attempted_max_lift_m": round(float(np.max(dz)), 6),
                        "max_lift_m": 0.0,
                        "n_lifted_frames": 0,
                        "base_reproj_coverage": round(base_cov, 4),
                        "after_reproj_coverage": round(after_cov, 4),
                    }
                    continue

        T_out[oi] = T_cand_obj
        projected_oids.append(oid)
        rec_obj: dict[str, Any] = {
            "status": "projected",
            "max_dip_m": round(max_dip, 6),
            "max_lift_m": round(float(np.max(dz)), 6),
            "n_lifted_frames": int(np.sum(dz > 1e-9)),
            "z_min_after_m": round(float(np.min(z_min + dz)), 6),
        }
        if base_cov is not None and after_cov is not None:
            rec_obj["base_reproj_coverage"] = round(base_cov, 4)
            rec_obj["after_reproj_coverage"] = round(after_cov, 4)
        if reproj_skipped_reason is not None:
            rec_obj["reproj_guard_skipped_reason"] = reproj_skipped_reason
        per_object[oid] = rec_obj

    receipt = {
        "applied": bool(len(projected_oids) > 0),
        "projected_oids": projected_oids,
        "timestamps_source": ts_source,
        "median_dt_s": round(median_dt, 6),
        "penetration_tolerance_m": round(tol_m, 6),
        "max_lift_limit_m": round(max_lift_limit_m, 6),
        "smooth_window_s": round(smooth_s, 6),
        "min_rel_reproj_coverage_ratio": round(min_reproj_ratio, 4),
        "calibration_status": str(policy.traj_feasibility_calibration_status),
        "per_object": per_object,
    }
    return T_out, receipt


__all__ = [
    "project_trajectories_above_worktop",
    "sanitize_isolated_tracking_glitches",
]
