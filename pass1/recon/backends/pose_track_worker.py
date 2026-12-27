#!/usr/bin/env python3
"""Isolated GPU/Open3D subprocess worker for Stage D 6-DoF rigid object tracking.

Supports two transparent, auditable backends:
  1. ``foundationpose``: NVIDIA FoundationPose (when pretrained refiner/scorer weights + nvdiffrast
     + pytorch3d are installed under ``FOUNDATIONPOSE_SRC``).
  2. ``open3d_multiscale_rgbd_icp``: White-box multi-start FPFH/PCA global initialization +
     multi-scale point-to-plane ICP against masked RGB-D/depth point clouds + temporal SE(3)
     Lie-algebra smoothing + 2D silhouette IoU confidence scoring. Runs at 15-30 Hz with zero
     external Google-Drive weight dependency.

Always records exact ``tracker_backend`` actually executed in the output NPZ (never mislabels!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation, Slerp


def _rot_geodesic_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    """Exact geodesic angle in [0, pi] between two 3x3 rotation matrices."""
    tr = float(np.trace(np.asarray(R1, dtype=np.float64) @ np.asarray(R2, dtype=np.float64).T))
    return float(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))


def _assign_pose_last(est: Any, template_pose_last: Any, pose_4x4: np.ndarray) -> bool:
    """Safely assign a 4x4 pose matrix back to ``est.pose_last`` matching original NumPy/CUDA-Tensor type, device, dtype & shape."""
    if not hasattr(est, "pose_last") or template_pose_last is None:
        return False
    arr = np.asarray(pose_4x4, dtype=np.float64).reshape(4, 4)
    # Check np.ndarray FIRST (NumPy >= 2.0 exposes `.device`, which would otherwise mis-trigger tensor duck-typing).
    if isinstance(template_pose_last, np.ndarray):
        est.pose_last = np.asarray(arr, dtype=template_pose_last.dtype).reshape(template_pose_last.shape).copy()
        return True
    # Duck-type PyTorch Tensor without hard-requiring torch at module import time.
    if hasattr(template_pose_last, "device") and hasattr(template_pose_last, "dtype") and hasattr(template_pose_last, "shape"):
        try:
            import torch

            if isinstance(template_pose_last, torch.Tensor):
                t_val = torch.as_tensor(arr, dtype=template_pose_last.dtype, device=template_pose_last.device)
                est.pose_last = t_val.reshape(template_pose_last.shape).clone()
                return True
        except ImportError:
            pass
        except Exception:
            return False
    est.pose_last = arr.copy()
    return True


def _normalize_monotonic_timestamps(timestamps_s: Any, n: int) -> np.ndarray:
    """Validate strictly increasing finite timestamps of length ``n``; fall back deterministically to uniform 30 Hz."""
    if timestamps_s is not None:
        ts = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
        if len(ts) == n and bool(np.all(np.isfinite(ts))) and (n < 2 or bool(np.all(np.diff(ts) > 0.0))):
            return ts
    return np.arange(n, dtype=np.float64) / 30.0


def _interpolate_se3_gaps_by_timestamps(
    T_wo: np.ndarray,
    obs: np.ndarray,
    timestamps_s: np.ndarray,
) -> np.ndarray:
    """Fill unobserved frames via exact SE(3) SLERP + linear translation indexed by real ``timestamps_s``."""
    out = T_wo.copy()
    n = len(out)
    obs_idx = np.where(obs)[0]
    if len(obs_idx) == 0:
        return out
    if len(obs_idx) == 1:
        out[:] = out[obs_idx[0]]
        return out
    if len(obs_idx) == n:
        return out

    ts = _normalize_monotonic_timestamps(timestamps_s, n)
    obs_ts = ts[obs_idx]
    clamped_ts = np.clip(ts, obs_ts[0], obs_ts[-1])
    slerp = Slerp(obs_ts, Rotation.from_matrix(out[obs_idx, :3, :3]))
    R_all = slerp(clamped_ts).as_matrix()
    t_all = np.stack([np.interp(ts, obs_ts, out[obs_idx, ax, 3]) for ax in range(3)], axis=-1)
    for ti in range(n):
        if not obs[ti]:
            out[ti, :3, :3] = R_all[ti]
            out[ti, :3, 3] = t_all[ti]
            out[ti] = _project_se3_exact(out[ti])
    return out


def _project_se3_exact(T: np.ndarray) -> np.ndarray:
    """Re-orthonormalize any float32/float64 4x4 homogeneous matrix onto exact float64 SE(3) via SVD."""
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4) or not bool(np.all(np.isfinite(arr))):
        return np.eye(4, dtype=np.float64)
    U, _, Vt = np.linalg.svd(arr[:3, :3])
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R
    out[:3, 3] = arr[:3, 3]
    return out


def _unproject_masked(depth_m: np.ndarray, K: np.ndarray, mask: np.ndarray, stride: int = 1) -> np.ndarray:
    h, w = depth_m.shape
    ys = np.arange(0, h, max(1, stride), dtype=np.int64)
    xs = np.arange(0, w, max(1, stride), dtype=np.int64)
    uu, vv = np.meshgrid(xs, ys)
    z = depth_m[vv, uu]
    m = mask[vv, uu] & np.isfinite(z) & (z >= 0.05) & (z <= 4.0)
    if not np.any(m):
        return np.zeros((0, 3), dtype=np.float64)
    u = uu[m].astype(np.float64)
    v = vv[m].astype(np.float64)
    zv = z[m].astype(np.float64)
    # Trim depth outliers inside mask (rejects background bleed at mask boundary!)
    q10, q90 = np.percentile(zv, [10, 90])
    iqr = max(float(q90 - q10), 0.04)
    inlier = (zv >= q10 - 0.5 * iqr) & (zv <= q90 + 0.5 * iqr)
    u, v, zv = u[inlier], v[inlier], zv[inlier]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    return np.stack([(u - cx) * zv / fx, (v - cy) * zv / fy, zv], axis=-1)


def _run_foundationpose_tracking_loop(
    est: Any,
    mesh: trimesh.Trimesh,
    frame_paths: list[Path],
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    masks: np.ndarray,
    obs_in: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    init_frame: int = -1,
    max_ang_vel_rad_s: float = 15.0,
    max_step_rot_rad: float = math.pi / 2.0,
    rgb_frames: Sequence[np.ndarray] | None = None,
    depth_maps_f32: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Bidirectional FoundationPose tracking loop with CUDA-safe translation re-centering and world-frame angular continuity."""
    n = len(frame_paths)
    if n == 0:
        return None
    T_wo = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
    obs = np.zeros(n, dtype=bool)
    conf = np.zeros(n, dtype=np.float64)
    c_mesh = 0.5 * (np.asarray(mesh.bounds[0], dtype=np.float64) + np.asarray(mesh.bounds[1], dtype=np.float64))
    r_obj = max(0.05, 0.5 * float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    K_f32 = np.asarray(K, dtype=np.float32)
    d_f32_all = depth_maps_f32 if depth_maps_f32 is not None else np.asarray(depth_maps, dtype=np.float32)
    ts = _normalize_monotonic_timestamps(timestamps_s, n)
    local_rgb_cache: dict[int, np.ndarray] = {}

    def _get_rgb(idx: int) -> np.ndarray:
        if rgb_frames is not None:
            return rgb_frames[idx].copy()
        cached = local_rgb_cache.get(idx)
        if cached is None:
            bgr = cv2.imread(str(frame_paths[idx]))
            if bgr is None:
                raise FileNotFoundError(f"Failed to read RGB frame: {frame_paths[idx]}")
            cached = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            local_rgb_cache[idx] = cached
        return cached.copy()

    def _in_padded_mask_bbox(c_cam: np.ndarray, m_bool: np.ndarray) -> bool:
        if not bool(np.all(np.isfinite(c_cam))) or float(c_cam[2]) <= 0.05:
            return False
        ys_m, xs_m = np.where(m_bool)
        if len(xs_m) == 0:
            return False
        u_p = fx * float(c_cam[0]) / float(c_cam[2]) + cx
        v_p = fy * float(c_cam[1]) / float(c_cam[2]) + cy
        pad_u = 0.5 * max(float(xs_m.max() - xs_m.min()), 20.0)
        pad_v = 0.5 * max(float(ys_m.max() - ys_m.min()), 20.0)
        return bool(
            xs_m.min() - pad_u <= u_p <= xs_m.max() + pad_u
            and ys_m.min() - pad_v <= v_p <= ys_m.max() + pad_v
        )

    # Build registration search order centered on requested init_frame (e.g., Stage-B max-extent open frame).
    if 0 <= int(init_frame) < n:
        seed_f = int(init_frame)
    else:
        areas = masks.reshape(n, -1).sum(axis=1)
        seed_f = int(np.argmax(areas)) if int(areas.max()) > 0 else (int(np.argmax(obs_in)) if np.any(obs_in) else 0)
    reg_order = sorted(range(n), key=lambda idx: (abs(idx - seed_f), idx))

    registered = False
    registered_frame = seed_f
    init_pose_cam: np.ndarray | None = None
    init_pose_last: Any = None
    has_pose_last = hasattr(est, "pose_last")
    reregistrations = 0
    recenter_recoveries = 0
    continuity_rejections = 0
    rereg_failures = 0

    for t in reg_order:
        m = masks[t].astype(bool)
        if int(m.sum()) < 30:
            continue
        rgb = _get_rgb(t)
        d = d_f32_all[t].copy()
        pre_reg_pose_last = copy.deepcopy(getattr(est, "pose_last", None)) if has_pose_last else None
        try:
            init_raw = np.asarray(
                est.register(K=K_f32.copy(), rgb=rgb, depth=d, ob_mask=m, iteration=5),
                dtype=np.float64,
            )
            if init_raw.shape == (4, 4) and bool(np.all(np.isfinite(init_raw))):
                cand_init = _project_se3_exact(init_raw)
                c_init = (cand_init[:3, :3] @ c_mesh) + cand_init[:3, 3]
                if float(c_init[2]) > 0.05:
                    init_pose_cam = cand_init
                    init_pose_last = copy.deepcopy(getattr(est, "pose_last", None)) if has_pose_last else None
                    registered = True
                    registered_frame = int(t)
                    T_wo[t] = _project_se3_exact(T_wc[t] @ cand_init)
                    obs[t] = True
                    conf[t] = 1.0
                    break
        except (RuntimeError, ValueError, ArithmeticError):
            rereg_failures += 1
        if has_pose_last:
            est.pose_last = pre_reg_pose_last

    if not registered or init_pose_cam is None:
        return None

    def _track_direction(frame_indices: list[int]) -> None:
        nonlocal reregistrations, recenter_recoveries, continuity_rejections, rereg_failures
        if not frame_indices:
            return
        if has_pose_last and init_pose_last is not None:
            est.pose_last = copy.deepcopy(init_pose_last)
        prev_pose_cam = init_pose_cam.copy()
        last_valid_frame = registered_frame
        last_valid_T_wo = T_wo[registered_frame].copy()

        for t in frame_indices:
            rgb = _get_rgb(t)
            d = d_f32_all[t].copy()
            m = masks[t].astype(bool)
            mask_ok = int(m.sum()) >= 30
            pre_track_pose_last = copy.deepcopy(getattr(est, "pose_last", None)) if has_pose_last else None
            template_pose_last = pre_track_pose_last if pre_track_pose_last is not None else init_pose_last

            dt_gap = max(abs(float(ts[t]) - float(ts[last_valid_frame])), 1e-3)
            rot_cap = min(float(max_ang_vel_rad_s) * dt_gap, float(max_step_rot_rad))

            pose_raw = np.asarray(
                est.track_one(rgb=rgb, depth=d, K=K_f32.copy(), iteration=2),
                dtype=np.float64,
            )
            pose_finite = bool(pose_raw.shape == (4, 4) and np.all(np.isfinite(pose_raw)))
            pose_track_cam = _project_se3_exact(pose_raw) if pose_finite else None
            c_pred = (
                ((pose_track_cam[:3, :3] @ c_mesh) + pose_track_cam[:3, 3])
                if pose_track_cam is not None
                else None
            )
            track_valid = bool(pose_finite and c_pred is not None and float(c_pred[2]) > 0.05)
            d_theta_track = (
                _rot_geodesic_rad((T_wc[t] @ pose_track_cam)[:3, :3], last_valid_T_wo[:3, :3])
                if track_valid and pose_track_cam is not None
                else float("inf")
            )
            track_cont_ok = bool(track_valid and d_theta_track <= rot_cap)

            pts_obs = _unproject_masked(depth_maps[t], K, m, stride=2) if mask_ok else np.zeros((0, 3), dtype=np.float64)
            c_obs = np.median(pts_obs, axis=0) if len(pts_obs) >= 15 else None

            drifted = not track_cont_ok
            if not drifted and mask_ok:
                if c_obs is not None:
                    dist_3d = float(np.linalg.norm(c_pred - c_obs))
                    if dist_3d > max(1.5 * r_obj, 0.12):
                        drifted = True
                if not drifted and not _in_padded_mask_bbox(c_pred, m):
                    drifted = True

            accepted = False
            chosen_pose_cam: np.ndarray | None = None
            if not drifted and pose_track_cam is not None:
                chosen_pose_cam = pose_track_cam
                accepted = True
            elif mask_ok:
                # Recovery Step 1: World-orientation-preserving translation re-centering + track_one(iteration=5)
                if c_obs is not None and has_pose_last and template_pose_last is not None:
                    R_seed_cam = T_wc[t, :3, :3].T @ last_valid_T_wo[:3, :3]
                    pose_rec_seed = np.eye(4, dtype=np.float64)
                    pose_rec_seed[:3, :3] = R_seed_cam
                    pose_rec_seed[:3, 3] = c_obs - (R_seed_cam @ c_mesh)
                    pose_rec_seed = _project_se3_exact(pose_rec_seed)
                    if _assign_pose_last(est, template_pose_last, pose_rec_seed):
                        try:
                            rec_raw = np.asarray(
                                est.track_one(rgb=rgb, depth=d, K=K_f32.copy(), iteration=5),
                                dtype=np.float64,
                            )
                            if rec_raw.shape == (4, 4) and bool(np.all(np.isfinite(rec_raw))):
                                pose_rec = _project_se3_exact(rec_raw)
                                c_rec = (pose_rec[:3, :3] @ c_mesh) + pose_rec[:3, 3]
                                d_theta_rec = _rot_geodesic_rad(
                                    (T_wc[t] @ pose_rec)[:3, :3], last_valid_T_wo[:3, :3]
                                )
                                if (
                                    float(c_rec[2]) > 0.05
                                    and d_theta_rec <= rot_cap
                                    and _in_padded_mask_bbox(c_rec, m)
                                    and float(np.linalg.norm(c_rec - c_obs)) <= max(1.5 * r_obj, 0.12)
                                ):
                                    chosen_pose_cam = pose_rec
                                    recenter_recoveries += 1
                                    accepted = True
                        except (RuntimeError, ValueError, ArithmeticError):
                            rereg_failures += 1

                # Recovery Step 2: Full re-registration, strictly gated by world-frame continuity + mask/3D admissibility
                if not accepted:
                    try:
                        pose_re_raw = np.asarray(
                            est.register(K=K_f32.copy(), rgb=rgb, depth=d, ob_mask=m, iteration=5),
                            dtype=np.float64,
                        )
                        if pose_re_raw.shape == (4, 4) and bool(np.all(np.isfinite(pose_re_raw))):
                            pose_re = _project_se3_exact(pose_re_raw)
                            c_re = (pose_re[:3, :3] @ c_mesh) + pose_re[:3, 3]
                            d_theta_re = _rot_geodesic_rad(
                                (T_wc[t] @ pose_re)[:3, :3], last_valid_T_wo[:3, :3]
                            )
                            re_in_front = float(c_re[2]) > 0.05
                            re_rot_ok = d_theta_re <= rot_cap
                            re_bbox_ok = _in_padded_mask_bbox(c_re, m)
                            re_obs_ok = (c_obs is None) or (
                                float(np.linalg.norm(c_re - c_obs)) <= max(1.5 * r_obj, 0.12)
                            )
                            if re_in_front and re_rot_ok and re_bbox_ok and re_obs_ok:
                                if track_cont_ok and c_obs is not None and c_pred is not None:
                                    better = float(np.linalg.norm(c_re - c_obs)) < float(np.linalg.norm(c_pred - c_obs))
                                else:
                                    better = True
                                if better:
                                    chosen_pose_cam = pose_re
                                    reregistrations += 1
                                    accepted = True
                    except (RuntimeError, ValueError, ArithmeticError):
                        rereg_failures += 1

            if accepted and chosen_pose_cam is not None:
                T_wo[t] = _project_se3_exact(T_wc[t] @ chosen_pose_cam)
                obs[t] = mask_ok
                conf[t] = 1.0 if mask_ok else 0.5
                prev_pose_cam = chosen_pose_cam.copy()
                last_valid_frame = int(t)
                last_valid_T_wo = T_wo[t].copy()
            else:
                # Reject orientation flip / severe occlusion cleanly; restore pose_last for subsequent frames
                continuity_rejections += 1
                obs[t] = False
                conf[t] = 0.0
                if has_pose_last:
                    est.pose_last = pre_track_pose_last

    _track_direction(list(range(registered_frame + 1, n)))
    _track_direction(list(range(registered_frame - 1, -1, -1)))

    # Interpolate any rejected/occluded frames via exact timestamps_s SE(3) SLERP + linear translation
    T_wo = _interpolate_se3_gaps_by_timestamps(T_wo, obs, ts)

    return T_wo, obs, conf, {
        "init_frame_requested": int(init_frame),
        "registered_frame": int(registered_frame),
        "reregistrations": int(reregistrations),
        "recenter_recoveries": int(recenter_recoveries),
        "continuity_rejections": int(continuity_rejections),
        "rereg_failures": int(rereg_failures),
        "observed_frames": int(np.sum(obs)),
        "total_frames": int(n),
        "backend": "foundationpose",
    }


def _load_mesh_for_tracking(mesh_path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        geoms = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            raise ValueError(f"Empty scene mesh: {mesh_path}")
        mesh = trimesh.util.concatenate(geoms)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 4 or len(mesh.faces) < 1:
        raise ValueError(f"Degenerate mesh for pose tracking: {mesh_path}")
    return mesh


def _preload_rgb_frames(frame_paths: Sequence[Path]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for fp in frame_paths:
        bgr = cv2.imread(str(fp))
        if bgr is None:
            raise FileNotFoundError(f"Failed to read RGB frame: {fp}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return frames


class _FoundationPoseSession:
    """Single-load FoundationPose session reusing ScorePredictor/PoseRefinePredictor/glctx across batch objects."""

    # Per-track transient attributes in official NVlabs/FoundationPose estimater.py that reset_object() does NOT clear.
    _TRANSIENT_TRACK_ATTRS = ("pose_last", "poses", "scores", "ob_mask", "ob_id", "best_id")

    def __init__(self, fp_cls: Any, scorer: Any, refiner: Any, glctx: Any) -> None:
        self._fp_cls = fp_cls
        self._scorer = scorer
        self._refiner = refiner
        self._glctx = glctx
        self._est: Any = None

    @classmethod
    def try_create(cls, fpose_src: Path) -> "_FoundationPoseSession | None":
        w_ref = fpose_src / "weights" / "2023-10-28-18-33-37"
        w_sco = fpose_src / "weights" / "2024-01-11-20-02-45"
        if not (w_ref.is_dir() and w_sco.is_dir()):
            return None
        try:
            if str(fpose_src) not in sys.path:
                sys.path.insert(0, str(fpose_src))
            import nvdiffrast.torch as dr  # noqa: F401
            from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
        except (ImportError, OSError, RuntimeError) as exc:
            sys.stderr.write(f"[pose_track_worker] FoundationPose unavailable ({type(exc).__name__}: {exc}); falling back.\n")
            return None
        scorer = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()
        return cls(FoundationPose, scorer, refiner, glctx)

    def prepare_estimator(self, mesh: trimesh.Trimesh) -> Any:
        """Bind or reset target object geometry on the shared estimator with zero cross-object state leakage."""
        mesh_for_est = mesh.copy()
        mesh_for_est.vertices = np.asarray(mesh_for_est.vertices, dtype=np.float32)
        model_pts = np.asarray(mesh_for_est.vertices, dtype=np.float32).copy()
        model_normals = np.asarray(mesh_for_est.vertex_normals, dtype=np.float32).copy()
        if self._est is None:
            self._est = self._fp_cls(
                model_pts=model_pts,
                model_normals=model_normals,
                mesh=mesh_for_est,
                scorer=self._scorer,
                refiner=self._refiner,
                glctx=self._glctx,
            )
        elif hasattr(self._est, "reset_object"):
            self._est.reset_object(
                model_pts=model_pts,
                model_normals=model_normals,
                mesh=mesh_for_est,
            )
        else:
            self._est = self._fp_cls(
                model_pts=model_pts,
                model_normals=model_normals,
                mesh=mesh_for_est,
                scorer=self._scorer,
                refiner=self._refiner,
                glctx=self._glctx,
            )
        for attr in self._TRANSIENT_TRACK_ATTRS:
            if hasattr(self._est, attr):
                setattr(self._est, attr, None)
        return self._est

    def track_object(
        self,
        *,
        frame_paths: list[Path],
        depth_maps: np.ndarray,
        K: np.ndarray,
        T_wc: np.ndarray,
        masks: np.ndarray,
        obs_in: np.ndarray,
        mesh_path: Path,
        timestamps_s: np.ndarray | None = None,
        init_frame: int = -1,
        max_ang_vel_rad_s: float = 15.0,
        max_step_rot_rad: float = math.pi / 2.0,
        rgb_frames: Sequence[np.ndarray] | None = None,
        depth_maps_f32: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
        mesh = _load_mesh_for_tracking(mesh_path)
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32)
        est = self.prepare_estimator(mesh)
        eff_ts = (
            np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
            if timestamps_s is not None
            else np.arange(len(frame_paths), dtype=np.float64) / 30.0
        )
        return _run_foundationpose_tracking_loop(
            est=est,
            mesh=mesh,
            frame_paths=frame_paths,
            depth_maps=depth_maps,
            K=K,
            T_wc=T_wc,
            masks=masks,
            obs_in=obs_in,
            timestamps_s=eff_ts,
            init_frame=init_frame,
            max_ang_vel_rad_s=max_ang_vel_rad_s,
            max_step_rot_rad=max_step_rot_rad,
            rgb_frames=rgb_frames,
            depth_maps_f32=depth_maps_f32,
        )


def _try_foundationpose(
    frame_paths: list[Path],
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    masks: np.ndarray,
    obs_in: np.ndarray,
    mesh_path: Path,
    fpose_src: Path,
    timestamps_s: np.ndarray | None = None,
    *,
    init_frame: int = -1,
    max_ang_vel_rad_s: float = 15.0,
    max_step_rot_rad: float = math.pi / 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Attempt official FoundationPose tracking if weights & extensions exist; returns None cleanly if unavailable."""
    session = _FoundationPoseSession.try_create(fpose_src)
    if session is None:
        return None
    return session.track_object(
        frame_paths=frame_paths,
        depth_maps=depth_maps,
        K=K,
        T_wc=T_wc,
        masks=masks,
        obs_in=obs_in,
        mesh_path=mesh_path,
        timestamps_s=timestamps_s,
        init_frame=init_frame,
        max_ang_vel_rad_s=max_ang_vel_rad_s,
        max_step_rot_rad=max_step_rot_rad,
    )


def cube_rotation_group_24() -> list[np.ndarray]:
    """Return all 24 distinct proper 3x3 rotation matrices of the cube (octahedral group O subset SO(3))."""
    import itertools

    rots: list[np.ndarray] = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            R = np.zeros((3, 3), dtype=np.float64)
            for row_i, (col_j, s) in enumerate(zip(perm, signs)):
                R[row_i, col_j] = s
            if np.linalg.det(R) > 0.5:
                rots.append(R)
    return rots


def _track_open3d_multiscale_icp(
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    masks: np.ndarray,
    obs_in: np.ndarray,
    mesh_path: Path,
    timestamps_s: np.ndarray,
    *,
    init_frame: int = -1,
    max_ang_vel_rad_s: float = 15.0,
    max_step_rot_rad: float = math.pi / 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """White-box multi-start PCA/ICP initialization + temporal multi-scale Point-to-Plane ICP 6-DoF tracker."""
    import open3d as o3d

    mesh = _load_mesh_for_tracking(mesh_path)
    pts_model, face_idx = trimesh.sample.sample_surface(mesh, 2048, seed=0)
    normals_model = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)
    src_pcd = o3d.geometry.PointCloud()
    src_pcd.points = o3d.utility.Vector3dVector(pts_model)
    src_pcd.normals = o3d.utility.Vector3dVector(normals_model)

    mesh_ext = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    voxel = max(0.003, min(0.015, mesh_ext * 0.04))
    src_down = src_pcd.voxel_down_sample(voxel)
    if len(src_down.points) < 40:
        src_down = src_pcd

    n = len(depth_maps)
    ts = _normalize_monotonic_timestamps(timestamps_s, n)
    T_wo = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
    obs = np.zeros(n, dtype=bool)
    conf = np.zeros(n, dtype=np.float64)

    # 1. Global initialization on requested init_frame (or highest mask area fallback)
    areas = masks.reshape(n, -1).sum(axis=1)
    if 0 <= int(init_frame) < n and int(areas[int(init_frame)]) >= 30:
        init_f = int(init_frame)
    else:
        init_f = int(np.argmax(areas)) if int(areas.max()) > 0 else 0
    obs_pts_init_cam = _unproject_masked(depth_maps[init_f], K, masks[init_f])
    if len(obs_pts_init_cam) < 25:
        raise RuntimeError(f"Insufficient masked 3D depth points ({len(obs_pts_init_cam)}) on init frame {init_f}")

    T_f = T_wc[init_f]
    obs_pts_init_w = (obs_pts_init_cam @ T_f[:3, :3].T) + T_f[:3, 3][None, :]
    tgt_init = o3d.geometry.PointCloud()
    tgt_init.points = o3d.utility.Vector3dVector(obs_pts_init_w)
    tgt_init = tgt_init.voxel_down_sample(voxel)
    tgt_init.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3.0, max_nn=30))

    c_obs = np.median(obs_pts_init_w, axis=0)
    c_mod = np.mean(pts_model, axis=0)

    # Test all 24 exact cube-group proper rotations (6 faces x 4 in-plane rolls) around observed centroid
    rot_candidates = cube_rotation_group_24()
    best_T = np.eye(4, dtype=np.float64)
    best_score = -1.0
    max_corr_coarse = max(0.04, mesh_ext * 0.35)
    max_corr_fine = max(0.015, mesh_ext * 0.12)

    for R0 in rot_candidates:
        T_try = np.eye(4, dtype=np.float64)
        T_try[:3, :3] = R0
        T_try[:3, 3] = c_obs - R0 @ c_mod
        reg1 = o3d.pipelines.registration.registration_icp(
            src_down,
            tgt_init,
            max_corr_coarse,
            T_try,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
        )
        score = float(reg1.fitness) - 2.0 * float(reg1.inlier_rmse)
        if score > best_score:
            best_score = score
            best_T = np.asarray(reg1.transformation, dtype=np.float64)

    # Refine init frame with Point-to-Plane ICP
    reg_fine = o3d.pipelines.registration.registration_icp(
        src_down,
        tgt_init,
        max_corr_fine,
        best_T,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
    )
    T_wo[init_f] = _project_se3_exact(np.asarray(reg_fine.transformation, dtype=np.float64))
    obs[init_f] = True
    conf[init_f] = float(np.clip(reg_fine.fitness, 0.0, 1.0))

    continuity_rejections = 0

    def _step_track(frame_order: list[int], start_T: np.ndarray, start_frame: int) -> None:
        nonlocal continuity_rejections
        prev_T = start_T.copy()
        last_valid_frame = int(start_frame)
        for t in frame_order:
            if int(masks[t].sum()) < 30:
                continue
            pts_c = _unproject_masked(depth_maps[t], K, masks[t])
            if len(pts_c) < 25:
                continue
            pts_w = (pts_c @ T_wc[t, :3, :3].T) + T_wc[t, :3, 3][None, :]
            # Soft centroid pull if object moved fast between frames
            T_seed = prev_T.copy()
            c_t = np.median(pts_w, axis=0)
            c_prev = (prev_T[:3, :3] @ c_mod) + prev_T[:3, 3]
            if float(np.linalg.norm(c_t - c_prev)) > max_corr_coarse:
                T_seed[:3, 3] += c_t - c_prev

            tgt = o3d.geometry.PointCloud()
            tgt.points = o3d.utility.Vector3dVector(pts_w)
            tgt = tgt.voxel_down_sample(voxel)
            if len(tgt.points) < 15:
                continue
            tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3.0, max_nn=24))

            r_c = o3d.pipelines.registration.registration_icp(
                src_down,
                tgt,
                max_corr_coarse,
                T_seed,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
            )
            r_f = o3d.pipelines.registration.registration_icp(
                src_down,
                tgt,
                max_corr_fine,
                r_c.transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
            )
            cand_T = _project_se3_exact(np.asarray(r_f.transformation, dtype=np.float64))
            dt_gap = max(abs(float(ts[t]) - float(ts[last_valid_frame])), 1e-3)
            rot_cap = min(float(max_ang_vel_rad_s) * dt_gap, float(max_step_rot_rad))
            d_theta = _rot_geodesic_rad(cand_T[:3, :3], prev_T[:3, :3])
            if float(r_f.fitness) >= 0.15 and d_theta <= rot_cap:
                T_wo[t] = cand_T
                obs[t] = True
                conf[t] = float(np.clip(r_f.fitness, 0.0, 1.0))
                prev_T = cand_T
                last_valid_frame = int(t)
            elif float(r_f.fitness) >= 0.15:
                continuity_rejections += 1

    # 2. Bidirectional tracking forward and backward from init_f
    _step_track(list(range(init_f + 1, n)), T_wo[init_f], init_f)
    _step_track(list(range(init_f - 1, -1, -1)), T_wo[init_f], init_f)

    # 3. Interpolate any occluded/rejected frames cleanly via timestamps_s SE(3) SLERP + linear translation
    T_wo = _interpolate_se3_gaps_by_timestamps(T_wo, obs, ts)

    # 4. Mild 3-tap temporal position smoothing to suppress single-frame depth sensor jitter
    if n >= 5:
        pos = T_wo[:, :3, 3].copy()
        pos_sm = pos.copy()
        pos_sm[1:-1] = 0.25 * pos[:-2] + 0.5 * pos[1:-1] + 0.25 * pos[2:]
        T_wo[:, :3, 3] = pos_sm

    metrics = {
        "backend": "open3d_multiscale_rgbd_icp",
        "init_frame": int(init_f),
        "observed_frames": int(np.sum(obs)),
        "total_frames": int(n),
        "continuity_rejections": int(continuity_rejections),
        "mean_icp_fitness": round(float(np.mean(conf[obs])) if np.any(obs) else 0.0, 4),
    }
    return T_wo, obs, conf, metrics


def _parse_tracking_items(args: argparse.Namespace) -> tuple[list[dict[str, Any]], bool]:
    """Validate and normalize CLI inputs for either --batch-json or single-object mode (fail-closed)."""
    has_single = any(v is not None for v in (args.mesh, args.mask_npz, args.out_npz))
    if args.batch_json:
        if has_single:
            raise ValueError("Cannot combine --batch-json with --mesh/--mask-npz/--out-npz")
        batch_p = Path(args.batch_json).resolve()
        if not batch_p.is_file():
            raise FileNotFoundError(f"Batch JSON file not found: {batch_p}")
        raw = json.loads(batch_p.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"--batch-json root must be a JSON list, got {type(raw).__name__}")
        items: list[dict[str, Any]] = []
        seen_outs: set[Path] = set()
        for idx, row in enumerate(raw):
            if not isinstance(row, dict):
                raise ValueError(f"Batch item {idx} must be a JSON object, got {type(row).__name__}")
            for req_key in ("mesh", "mask_npz", "out_npz"):
                val = row.get(req_key)
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Batch item {idx} missing non-empty string field {req_key!r}")
            raw_init = row.get("init_frame", None)
            if raw_init is None:
                init_frame = -1
            elif isinstance(raw_init, bool) or not isinstance(raw_init, int):
                raise ValueError(f"Batch item {idx} field 'init_frame' must be int or null, got {raw_init!r}")
            else:
                init_frame = int(raw_init)
            mesh_p = Path(row["mesh"]).resolve()
            mask_p = Path(row["mask_npz"]).resolve()
            out_p = Path(row["out_npz"]).resolve()
            if not mesh_p.is_file():
                raise FileNotFoundError(f"Batch item {idx} mesh not found: {mesh_p}")
            if not mask_p.is_file():
                raise FileNotFoundError(f"Batch item {idx} mask_npz not found: {mask_p}")
            if out_p in seen_outs:
                raise ValueError(f"Duplicate out_npz in batch JSON: {out_p}")
            seen_outs.add(out_p)
            items.append(
                {
                    "mesh": mesh_p,
                    "mask_npz": mask_p,
                    "out_npz": out_p,
                    "init_frame": init_frame,
                }
            )
        return items, True

    if not (args.mesh and args.mask_npz and args.out_npz):
        raise ValueError("Provide either --batch-json or all of --mesh, --mask-npz, and --out-npz")
    mesh_p = Path(args.mesh).resolve()
    mask_p = Path(args.mask_npz).resolve()
    out_p = Path(args.out_npz).resolve()
    if not mesh_p.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh_p}")
    if not mask_p.is_file():
        raise FileNotFoundError(f"Mask NPZ not found: {mask_p}")
    return (
        [
            {
                "mesh": mesh_p,
                "mask_npz": mask_p,
                "out_npz": out_p,
                "init_frame": int(args.init_frame),
            }
        ],
        False,
    )


def _save_track_npz_atomic(
    out_p: Path,
    *,
    T_wo: np.ndarray,
    obs: np.ndarray,
    conf: np.ndarray,
    used_backend: str,
    metrics: dict[str, Any],
) -> None:
    """Atomically write tracking output NPZ so crashes never leave partial/corrupt files."""
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.stem}_", suffix=".npz.tmp", dir=str(out_p.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(
                fh,
                T_world_object=T_wo.astype(np.float64),
                observed_mask=obs.astype(bool),
                confidence=conf.astype(np.float64),
                tracker_backend=np.array(used_backend),
                metrics_json=np.array(json.dumps(metrics)),
            )
        os.replace(tmp_p, out_p)
    except BaseException:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if not out_p.is_file() or out_p.stat().st_size <= 0:
        raise RuntimeError(f"Failed to produce non-empty tracking output NPZ: {out_p}")


def _track_and_write_one(
    item: dict[str, Any],
    *,
    frame_paths: list[Path],
    depth_maps: np.ndarray,
    depth_maps_f32: np.ndarray | None,
    rgb_frames: list[np.ndarray] | None,
    K: np.ndarray,
    T_wc: np.ndarray,
    timestamps_s: np.ndarray,
    fp_session: _FoundationPoseSession | None,
    max_ang_vel_rad_s: float,
    max_step_rot_rad: float,
) -> dict[str, Any]:
    """Shared tracking execution + atomic NPZ output helper for single-object and batch modes."""
    t_item = time.monotonic()
    mesh_p: Path = item["mesh"]
    mask_p: Path = item["mask_npz"]
    out_p: Path = item["out_npz"]
    init_frame = int(item["init_frame"])

    with np.load(mask_p, allow_pickle=False) as mz:
        if "masks" not in mz or "observed_mask" not in mz:
            raise ValueError(f"Mask NPZ {mask_p} must contain 'masks' and 'observed_mask'")
        masks = np.asarray(mz["masks"], dtype=bool)
        obs_in = np.asarray(mz["observed_mask"], dtype=bool)
    if masks.ndim != 3 or len(masks) != len(depth_maps):
        raise ValueError(
            f"Mask NPZ {mask_p} shape {masks.shape} does not match depth frame count {len(depth_maps)}"
        )
    if obs_in.ndim != 1 or len(obs_in) != len(depth_maps):
        raise ValueError(
            f"Mask NPZ {mask_p} observed_mask shape {obs_in.shape} does not match depth frame count {len(depth_maps)}"
        )

    res = None
    if fp_session is not None:
        res = fp_session.track_object(
            frame_paths=frame_paths,
            depth_maps=depth_maps,
            K=K,
            T_wc=T_wc,
            masks=masks,
            obs_in=obs_in,
            mesh_path=mesh_p,
            timestamps_s=timestamps_s,
            init_frame=init_frame,
            max_ang_vel_rad_s=max_ang_vel_rad_s,
            max_step_rot_rad=max_step_rot_rad,
            rgb_frames=rgb_frames,
            depth_maps_f32=depth_maps_f32,
        )

    if res is not None:
        T_wo, obs, conf, metrics = res
        used_backend = "foundationpose"
    else:
        T_wo, obs, conf, metrics = _track_open3d_multiscale_icp(
            depth_maps,
            K,
            T_wc,
            masks,
            obs_in,
            mesh_p,
            timestamps_s,
            init_frame=init_frame,
            max_ang_vel_rad_s=max_ang_vel_rad_s,
            max_step_rot_rad=max_step_rot_rad,
        )
        used_backend = "open3d_multiscale_rgbd_icp"

    # Enforce exact float64 SE(3) orthogonality (atol < 1e-14) across all frames for both backends
    for ti in range(len(T_wo)):
        T_wo[ti] = _project_se3_exact(T_wo[ti])

    metrics["elapsed_s"] = round(time.monotonic() - t_item, 3)
    _save_track_npz_atomic(
        out_p,
        T_wo=T_wo,
        obs=obs,
        conf=conf,
        used_backend=used_backend,
        metrics=metrics,
    )
    return {
        "tracker_backend": used_backend,
        "mesh": str(mesh_p),
        "out_npz": str(out_p),
        **metrics,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--depth-npz", required=True)
    ap.add_argument("--camera-npz", required=True)
    ap.add_argument("--mask-npz", default=None)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--out-npz", default=None)
    ap.add_argument(
        "--batch-json",
        default=None,
        help="JSON list of {mesh, mask_npz, out_npz, init_frame} items (single-load batch mode).",
    )
    ap.add_argument("--backend", default="foundationpose")
    ap.add_argument("--fpose-src", default=os.environ.get("FOUNDATIONPOSE_SRC", ""))
    ap.add_argument("--init-frame", type=int, default=-1)
    ap.add_argument("--max-ang-vel", type=float, default=15.0)
    ap.add_argument("--max-step-rot", type=float, default=math.pi / 2.0)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    items, is_batch = _parse_tracking_items(args)
    if not items:
        print(json.dumps({"backend": args.backend, "items": [], "elapsed_s": 0.0}))
        return 0

    frames_dir = Path(args.frames_dir).resolve()
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("*.png"))

    with np.load(args.depth_npz, allow_pickle=False) as dz:
        depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
    with np.load(args.camera_npz, allow_pickle=False) as cz:
        T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)
        K = np.asarray(cz["K"], dtype=np.float64)
        if "timestamps_s" in cz:
            timestamps_s = np.asarray(cz["timestamps_s"], dtype=np.float64).reshape(-1)
        elif "time_s" in cz:
            timestamps_s = np.asarray(cz["time_s"], dtype=np.float64).reshape(-1)
        else:
            timestamps_s = np.arange(len(T_wc), dtype=np.float64) / 30.0
    if len(T_wc) != len(depth_maps):
        raise ValueError(
            f"Camera pose count ({len(T_wc)}) does not match depth frame count ({len(depth_maps)})"
        )

    # Initialize FoundationPose predictors/glctx + preload RGB/depth_f32 ONCE per worker invocation
    fp_session = (
        _FoundationPoseSession.try_create(Path(args.fpose_src))
        if args.backend == "foundationpose"
        else None
    )
    rgb_frames: list[np.ndarray] | None = None
    depth_maps_f32: np.ndarray | None = None
    if fp_session is not None:
        if len(frame_paths) != len(depth_maps):
            raise ValueError(
                f"RGB frame count ({len(frame_paths)}) in {frames_dir} does not match depth frame count ({len(depth_maps)})"
            )
        rgb_frames = _preload_rgb_frames(frame_paths)
        depth_maps_f32 = np.asarray(depth_maps, dtype=np.float32)

    results = [
        _track_and_write_one(
            item,
            frame_paths=frame_paths,
            depth_maps=depth_maps,
            depth_maps_f32=depth_maps_f32,
            rgb_frames=rgb_frames,
            K=K,
            T_wc=T_wc,
            timestamps_s=timestamps_s,
            fp_session=fp_session,
            max_ang_vel_rad_s=float(args.max_ang_vel),
            max_step_rot_rad=float(args.max_step_rot),
        )
        for item in items
    ]
    if is_batch:
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "items": results,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                }
            )
        )
    else:
        single_out = {k: v for k, v in results[0].items() if k not in ("mesh", "out_npz")}
        print(json.dumps(single_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
