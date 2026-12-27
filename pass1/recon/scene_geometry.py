"""Stage A: Metric scene geometry, depth validation, and Z-up tabletop world-frame alignment.

Supports both:
  - Track 2 (``rgbd``): calibrated consumer RGB-D (StandardRGBDDir + native DexYCB RealSense D415)
    with first-principles depth-unit sanity validation and deterministic RANSAC tabletop plane fitting.
  - Track 3 (``monocular_rgb``): isolated ``VGGT-1B`` + ``MoGe-3`` subprocess worker producing
    camera trajectory, intrinsics, metric-scale depth & surface normals, and tabletop Z-up alignment.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from pass1.intake.inspect import (
    InputCapabilities,
    find_dexycb_intrinsics_source,
    load_camera_intrinsics_from_source,
)
from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.intake.router import TrackDecision
from pass1.recon.contracts import SceneGeometryArtifact


class DepthSanityError(ValueError):
    """Raised fail-closed when RGB-D sensor depth is corrupted, empty, or wrong unit (e.g. mm vs m)."""


def depth_unit_to_meters_scale(depth_unit: str | None) -> float:
    """Single SSOT conversion factor from declared depth unit to metres (fail-closed on unknown units)."""
    unit = str(depth_unit or "mm").strip().lower()
    if unit in ("mm", "millimeter", "millimeters"):
        return 0.001
    if unit in ("m", "meter", "meters"):
        return 1.0
    if unit in ("cm", "centimeter", "centimeters"):
        return 0.01
    raise DepthSanityError(f"Unsupported depth_unit {depth_unit!r}")


def _read_depth_image_m(path: Path, *, depth_unit: str) -> np.ndarray:
    """Load a depth image (.png/.npy/.npz) and convert strictly to metres."""
    suf = path.suffix.lower()
    if suf == ".npy":
        arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    elif suf == ".npz":
        with np.load(path, allow_pickle=False) as z:
            key = "depth" if "depth" in z else z.files[0]
            arr = np.asarray(z[key], dtype=np.float64)
    else:
        arr = np.asarray(Image.open(path), dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr * depth_unit_to_meters_scale(depth_unit)


def validate_metric_depth_maps(
    depth_maps_m: np.ndarray,
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """First-principles metric depth sanity & unit-mismatch validator (fail-closed)."""
    if depth_maps_m.ndim != 3 or depth_maps_m.shape[0] < 1:
        raise DepthSanityError(f"Expected depth_maps_m shape (N, H, W), got {depth_maps_m.shape}")
    finite_pos = np.isfinite(depth_maps_m) & (depth_maps_m > 0.0)
    total_px = int(depth_maps_m.size)
    valid_pos_count = int(np.sum(finite_pos))
    if valid_pos_count == 0:
        raise DepthSanityError("All RGB-D depth pixels are zero, negative, or non-finite.")

    pos_vals = depth_maps_m[finite_pos]
    median_pos = float(np.median(pos_vals))
    if median_pos > float(policy.max_valid_depth_m):
        raise DepthSanityError(
            f"Depth unit sanity failed: median positive depth is {median_pos:.3f} m (> {policy.max_valid_depth_m} m). "
            "Likely millimeter depth declared as meters (1000x unit mismatch)."
        )
    if median_pos < float(policy.min_valid_depth_m):
        raise DepthSanityError(
            f"Depth unit sanity failed: median positive depth is {median_pos:.5f} m (< {policy.min_valid_depth_m} m). "
            "Likely meter depth mistakenly divided by 1000 (0.001x unit mismatch)."
        )

    in_range = finite_pos & (depth_maps_m >= float(policy.min_valid_depth_m)) & (depth_maps_m <= float(policy.max_valid_depth_m))
    valid_ratio = float(np.sum(in_range)) / float(max(1, total_px))
    if valid_ratio < float(policy.min_valid_depth_pixel_ratio):
        raise DepthSanityError(
            f"Valid depth pixel ratio {valid_ratio:.4f} < {policy.min_valid_depth_pixel_ratio} "
            f"(median_m={median_pos:.3f})."
        )
    return {
        "valid_ratio": round(valid_ratio, 4),
        "median_depth_m": round(median_pos, 4),
        "p10_depth_m": round(float(np.percentile(pos_vals, 10)), 4),
        "p90_depth_m": round(float(np.percentile(pos_vals, 90)), 4),
    }


def filter_camera_depth_inliers(
    pts_cam: np.ndarray,
    *,
    min_points: int = 20,
    fence_k: float = 1.5,
    min_iqr_m: float = 0.02,
) -> np.ndarray:
    """Reject non-finite rows and background depth-bleed outliers along camera ray depth Z via Tukey fence.

    Uses true quartiles (Q1=25th, Q3=75th; 25% breakdown point) with textbook Tukey fence
    ``[Q1 - fence_k * IQR, Q3 + fence_k * IQR]`` (default ``fence_k=1.5`` preserves 100% of any
    uniform depth span while rejecting near-table and distant-wall depth bleed) and a planar-face
    floor from ``1.4826 * MAD`` (minimum ``min_iqr_m=0.02`` m).
    """
    pts = np.asarray(pts_cam, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        return pts
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < int(min_points):
        return pts
    z = pts[:, 2]
    q25, q50, q75 = np.percentile(z, [25.0, 50.0, 75.0])
    mad_sigma = 1.4826 * float(np.median(np.abs(z - q50)))
    iqr = max(float(q75 - q25), mad_sigma, float(min_iqr_m))
    k = float(fence_k)
    inl = (z >= float(q25) - k * iqr) & (z <= float(q75) + k * iqr)
    if int(np.sum(inl)) >= int(min_points):
        return pts[inl]
    return pts


def unproject_depth_to_points(
    depth_m: np.ndarray,
    K: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    stride: int = 1,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
) -> np.ndarray:
    """Unproject valid depth pixels into 3D camera coordinates (OpenCV +X right, +Y down, +Z forward)."""
    h, w = depth_m.shape
    ys = np.arange(0, h, max(1, int(stride)), dtype=np.int64)
    xs = np.arange(0, w, max(1, int(stride)), dtype=np.int64)
    uu, vv = np.meshgrid(xs, ys)
    z = depth_m[vv, uu]
    valid = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)[vv, uu]
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)
    u = uu[valid].astype(np.float64)
    v = vv[valid].astype(np.float64)
    zv = z[valid].astype(np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (u - cx) * zv / fx
    y = (v - cy) * zv / fy
    return np.stack([x, y, zv], axis=-1)


def fit_tabletop_plane_ransac(
    points_cam: np.ndarray,
    *,
    inlier_thresh_m: float = 0.012,
    n_iters: int = 400,
    seed: int = 0,
) -> tuple[np.ndarray, float, int, float]:
    """Deterministic RANSAC tabletop plane fit in camera frame.

    Returns ``(normal_unit, d_offset, inlier_count, median_residual_m)`` where
    ``dot(normal_unit, p) + d_offset == 0`` and ``normal_unit`` points toward the camera origin
    (so the camera lies in the ``z > 0`` half-space after aligning ``normal_unit -> +Z``).
    """
    pts = np.asarray(points_cam, dtype=np.float64)
    if len(pts) < 30:
        raise ValueError(f"Too few 3D points ({len(pts)}) for RANSAC tabletop plane fitting")
    rng = np.random.default_rng(seed)
    if len(pts) > 25000:
        pts = pts[rng.choice(len(pts), 25000, replace=False)]

    # Prefer dominant horizontal/tabletop plane whose oriented normal has camera -Y component (n_y <= -0.35 in OpenCV +Y-down)
    # so large vertical back walls cannot hijack tabletop fitting; relax to best_any only if zero upward candidates exist.
    n_pts = len(pts)
    best_up_inliers = np.zeros(n_pts, dtype=bool)
    best_up_count = 0
    best_any_inliers = np.zeros(n_pts, dtype=bool)
    best_any_count = 0

    idx_triples = rng.integers(0, n_pts, size=(n_iters, 3))
    for i0, i1, i2 in idx_triples:
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-8:
            continue
        n = n / norm
        # Orient normal so camera origin (0, 0, 0) has positive signed distance (table sits below/in front of camera)
        d = -float(np.dot(n, p0))
        if d < 0.0:
            n = -n
            d = -d
        dist = np.abs(pts @ n + d)
        inliers = dist <= inlier_thresh_m
        cnt = int(np.sum(inliers))
        if cnt > best_any_count:
            best_any_count = cnt
            best_any_inliers = inliers
        if float(n[1]) <= -0.35 and cnt > best_up_count:
            best_up_count = cnt
            best_up_inliers = inliers

    # Prefer tilted/front-facing horizontal tabletop (n_y <= -0.35) over vertical back walls ONLY when
    # it represents a substantive planar support (>= 12% of best_any and >= 10% of all scene points);
    # otherwise an overhead camera (table normal [0,0,-1]) cleanly retains its full dominant plane!
    min_up_inliers = max(15, int(0.12 * best_any_count), int(0.10 * n_pts))
    if best_up_count >= min_up_inliers:
        best_count = best_up_count
        best_inliers = best_up_inliers
    else:
        best_count = best_any_count
        best_inliers = best_any_inliers

    if best_count < 15:
        raise ValueError(f"RANSAC failed to find a coherent tabletop plane (max inliers={best_count})")

    # SVD refit over all inliers
    inlier_pts = pts[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    n_ref = vt[-1]
    n_ref = n_ref / max(float(np.linalg.norm(n_ref)), 1e-12)
    d_ref = -float(np.dot(n_ref, centroid))
    if d_ref < 0.0:
        n_ref = -n_ref
        d_ref = -d_ref
    residuals = np.abs(inlier_pts @ n_ref + d_ref)
    return n_ref, d_ref, int(best_count), float(np.median(residuals))


def build_z_up_world_from_camera_plane(
    plane_normal_cam: np.ndarray,
    plane_d_cam: float,
    *,
    anchor_point_cam: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact SE(3) ``T_world_camera`` putting the tabletop plane on ``z = 0`` with ``+Z`` upward.

    ``world +Z`` = ``plane_normal_cam`` (pointing toward camera).
    ``world +X`` = camera ``+X`` projected onto the tabletop plane.
    ``world +Y`` = ``Z x X``.
    World XY origin sits directly at the projection of ``anchor_point_cam`` (or tabletop point under camera) onto ``z = 0``.
    """
    z_axis_in_cam = np.asarray(plane_normal_cam, dtype=np.float64)
    z_axis_in_cam = z_axis_in_cam / np.linalg.norm(z_axis_in_cam)

    cam_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(cam_x, z_axis_in_cam))) > 0.95:
        cam_x = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis_in_cam = cam_x - float(np.dot(cam_x, z_axis_in_cam)) * z_axis_in_cam
    x_axis_in_cam = x_axis_in_cam / np.linalg.norm(x_axis_in_cam)
    y_axis_in_cam = np.cross(z_axis_in_cam, x_axis_in_cam)
    y_axis_in_cam = y_axis_in_cam / np.linalg.norm(y_axis_in_cam)

    # Rows of R_world_cam are the world basis axes expressed in camera coordinates
    R_wc = np.stack([x_axis_in_cam, y_axis_in_cam, z_axis_in_cam], axis=0)
    if np.linalg.det(R_wc) < 0.0:
        R_wc[1] *= -1.0

    # Any point p_cam on plane satisfies dot(z_axis_in_cam, p_cam) + plane_d_cam == 0
    # -> (R_wc @ p_cam)_z = -plane_d_cam, so t_wc_z = +plane_d_cam makes p_world_z = 0!
    if anchor_point_cam is not None:
        p0_cam = np.asarray(anchor_point_cam, dtype=np.float64)
        # Project anchor onto plane
        p0_on_plane = p0_cam - (float(np.dot(z_axis_in_cam, p0_cam)) + plane_d_cam) * z_axis_in_cam
        t_wc = -(R_wc @ p0_on_plane)
    else:
        t_wc = np.array([0.0, 0.0, float(plane_d_cam)], dtype=np.float64)

    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_wc
    T_wc[:3, 3] = t_wc
    return T_wc


def _encode_frames_to_mp4(frame_paths: Sequence[Path], out_mp4: Path, *, fps: float) -> Path:
    """Encode RGB image sequence into H.264/mp4v video without dropping frames."""
    import cv2

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Failed to read RGB frame {frame_paths[0]}")
    h, w = first.shape[:2]
    # Try ffmpeg first for H.264 universal compatibility; fall back to OpenCV mp4v cleanly
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            f"{fps:.4f}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for fp in frame_paths:
            img = cv2.imread(str(fp))
            if img is None:
                continue
            if img.shape[0] != h or img.shape[1] != w:
                img = cv2.resize(img, (w, h))
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        rc = proc.wait(timeout=120)
        if rc == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 0:
            return out_mp4
    except (OSError, subprocess.SubprocessError):
        pass

    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for fp in frame_paths:
        img = cv2.imread(str(fp))
        if img is not None:
            if img.shape[0] != h or img.shape[1] != w:
                img = cv2.resize(img, (w, h))
            writer.write(img)
    writer.release()
    return out_mp4


def _load_dexycb_intrinsics(capture_dir: Path, camera_meta: Path | None) -> tuple[np.ndarray, float]:
    """Resolve DexYCB RealSense D415 intrinsics via shared intake SSOT (fail-closed on missing/invalid K)."""
    if camera_meta is not None:
        K, doc, _ = load_camera_intrinsics_from_source(camera_meta)
        if K is not None:
            return K, float(doc.get("fps") or 30.0)
    K, doc, _ = find_dexycb_intrinsics_source(capture_dir)
    if K is not None:
        return K, float(doc.get("fps") or 30.0)
    serial = capture_dir.name
    raise ValueError(
        f"DexYCB capture {capture_dir} requires explicit intrinsics (camera.json or calibration/intrinsics/{serial}_640x480.yml); "
        "refusing to guess focal length."
    )


def _clear_staged_frames_dir(frames_dir: Path) -> None:
    """Remove any stale staged frames so frames_dir always matches exact scene_geom.frame_count."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.iterdir():
        if old.is_file() and old.suffix.lower() in (".jpg", ".jpeg", ".png"):
            old.unlink()


def _select_uniform_frame_indices(n_avail: int, max_frames: int | None) -> np.ndarray:
    """Return strictly increasing frame indices uniformly spanning [0, n_avail - 1] when capped."""
    n_total = max(0, int(n_avail))
    if n_total == 0:
        return np.zeros(0, dtype=np.int64)
    if max_frames is None or int(max_frames) >= n_total:
        return np.arange(n_total, dtype=np.int64)
    n_keep = max(1, int(max_frames))
    return np.linspace(0, n_total - 1, n_keep, dtype=np.int64)


def _extract_video_frames_uniform(
    video_path: str | Path,
    frames_dir: Path,
    *,
    max_frames: int | None,
    n_cap: int | None = None,
    default_fps: float = 30.0,
) -> tuple[list[Path], np.ndarray, float]:
    """Extract uniformly strided video frames with exact source indices and source fps."""
    import cv2

    src_vid = str(Path(video_path).resolve())
    cap = cv2.VideoCapture(src_vid)
    fps_v = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    src_fps = fps_v if (math.isfinite(fps_v) and fps_v > 0.0) else float(default_fps)
    if n_cap is not None and int(n_cap) <= 0:
        cap.release()
        return [], np.zeros(0, dtype=np.int64), src_fps
    total_avail = 0
    while cap.grab():
        total_avail += 1
        if n_cap is not None and total_avail >= int(n_cap):
            break
    cap.release()

    sel_idx = _select_uniform_frame_indices(total_avail, max_frames)
    sel_set = set(int(i) for i in sel_idx.tolist())
    rgb_files: list[Path] = []
    kept_indices: list[int] = []
    if sel_set:
        cap2 = cv2.VideoCapture(src_vid)
        raw_i = 0
        out_i = 0
        max_needed = int(sel_idx[-1])
        while raw_i <= max_needed:
            if raw_i in sel_set:
                ok, bgr = cap2.read()
                if not ok:
                    break
                fp = frames_dir / f"{out_i:06d}.jpg"
                cv2.imwrite(str(fp), bgr)
                rgb_files.append(fp)
                kept_indices.append(raw_i)
                out_i += 1
            else:
                if not cap2.grab():
                    break
            raw_i += 1
        cap2.release()
    return rgb_files, np.asarray(kept_indices, dtype=np.int64), src_fps


def _effective_fps_for_timestamps(timestamps_s: np.ndarray, src_fps: float) -> float:
    if len(timestamps_s) >= 2:
        span = float(timestamps_s[-1] - timestamps_s[0])
        if span > 1e-6:
            return float(len(timestamps_s) - 1) / span
    return float(src_fps)


def _run_rgbd_scene_geometry(
    capabilities: InputCapabilities,
    out_dir: Path,
    *,
    policy: ReconPolicyConfig,
    max_frames: int | None = None,
) -> SceneGeometryArtifact:
    cap_dir = Path(capabilities.input_path).resolve()
    frames_dir = out_dir / "frames"
    _clear_staged_frames_dir(frames_dir)

    # Collect RGB + depth pairs & intrinsics K (honoring dict camera_meta overrides persisted in capabilities.metadata)
    override_k_raw = (capabilities.metadata or {}).get("camera_intrinsics_k")
    override_k = np.asarray(override_k_raw, dtype=np.float64) if override_k_raw is not None else None
    if capabilities.rgbd_adapter_name == "dexycb_realsense_dir":
        rgb_files = sorted(cap_dir.glob("color_*.jpg"))
        depth_files = sorted(cap_dir.glob("aligned_depth_to_color_*.png"))
        if override_k is not None:
            K = override_k
            fps = float((capabilities.metadata or {}).get("fps") or 30.0)
        else:
            cam_meta = Path(capabilities.camera_meta_path) if capabilities.camera_meta_path else None
            K, fps = _load_dexycb_intrinsics(cap_dir, cam_meta)
        depth_unit = str((capabilities.metadata or {}).get("depth_unit") or capabilities.depth_unit or "mm")
    else:
        cam_p = Path(capabilities.camera_meta_path).resolve() if capabilities.camera_meta_path else None
        K_file, cam_doc, _ = load_camera_intrinsics_from_source(cam_p)
        K = override_k if override_k is not None else K_file
        if K is None:
            raise ValueError(f"RGB-D capture missing valid camera intrinsics K at {cam_p!r}")
        fps = float((capabilities.metadata or {}).get("fps") or cam_doc.get("fps") or 30.0)
        depth_unit = str(
            (capabilities.metadata or {}).get("depth_unit")
            or cam_doc.get("depth_unit")
            or capabilities.depth_unit
            or "mm"
        )
        rgb_src = (cap_dir / "rgb") if (cap_dir / "rgb").is_dir() else (cap_dir / "color")
        if rgb_src.is_dir():
            rgb_files = sorted(p for p in rgb_src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        else:
            rgb_files = []
        depth_loc = Path(capabilities.depth_dir_or_file).resolve()
        if depth_loc.is_dir():
            depth_files = sorted(p for p in depth_loc.iterdir() if p.suffix.lower() in (".png", ".npy", ".npz"))
        else:
            depth_files = [depth_loc]

    # Determine synchronized depth frame count BEFORE selecting frames so uniform striding spans the whole clip
    depth_npz_stack: np.ndarray | None = None
    if len(depth_files) == 1 and depth_files[0].suffix.lower() == ".npz":
        with np.load(depth_files[0], allow_pickle=False) as z:
            key = "depth" if "depth" in z else z.files[0]
            raw_d = np.asarray(z[key], dtype=np.float64)
        depth_npz_stack = raw_d * depth_unit_to_meters_scale(depth_unit)
        n_depth_avail = int(depth_npz_stack.shape[0])
    else:
        n_depth_avail = len(depth_files)

    # If video was supplied instead of rgb/ frames, extract uniformly strided synchronized frames
    if not rgb_files and capabilities.rgb_video_path:
        rgb_files, sel_idx, fps = _extract_video_frames_uniform(
            capabilities.rgb_video_path,
            frames_dir,
            max_frames=max_frames,
            n_cap=n_depth_avail,
            default_fps=fps,
        )
        n_frames = len(rgb_files)
    else:
        n_avail = min(len(rgb_files), n_depth_avail)
        sel_idx = _select_uniform_frame_indices(n_avail, max_frames)
        rgb_files = [rgb_files[int(i)] for i in sel_idx.tolist()]
        n_frames = len(rgb_files)

    if n_frames < 3:
        raise ValueError(f"RGB-D capture must contain >= 3 synchronized frames, got {n_frames}")
    if depth_npz_stack is not None:
        depth_stack = depth_npz_stack[sel_idx]
    else:
        sel_depth_files = [depth_files[int(i)] for i in sel_idx.tolist()]
        depth_stack = np.stack([_read_depth_image_m(df, depth_unit=depth_unit) for df in sel_depth_files], axis=0)

    # Validate metric depth sanity & unit integrity fail-closed
    d_stats = validate_metric_depth_maps(depth_stack, policy=policy)

    # Copy/stage canonical frames & verify exact frames_dir count == n_frames
    staged_frames: list[Path] = []
    for i, rf in enumerate(rgb_files):
        dst = frames_dir / f"{i:06d}.jpg"
        if rf.resolve() != dst.resolve():
            img = Image.open(rf).convert("RGB")
            img.save(dst, quality=95)
        staged_frames.append(dst)
    # Remove any extra frames beyond n_frames (defensive against partial video reads)
    expected_names = {p.name for p in staged_frames}
    for extra in list(frames_dir.iterdir()):
        if extra.is_file() and extra.name not in expected_names:
            extra.unlink()
    if len(list(frames_dir.glob("*.jpg"))) != n_frames:
        raise RuntimeError(f"frames_dir count mismatch: expected {n_frames}")

    timestamps_s = sel_idx.astype(np.float64) / float(fps)
    eff_fps = _effective_fps_for_timestamps(timestamps_s, fps)
    w_img, h_img = Image.open(staged_frames[0]).size
    video_mp4 = _encode_frames_to_mp4(staged_frames, out_dir / "source_video.mp4", fps=eff_fps)

    # Fit tabletop plane using median static depth over sampled frames (suppresses moving hands/objects!)
    sample_idx = np.linspace(0, n_frames - 1, min(n_frames, 12), dtype=int)
    d_sub = depth_stack[sample_idx]
    with np.errstate(all="ignore"):
        d_med = np.nanmedian(np.where((d_sub >= policy.min_valid_depth_m) & (d_sub <= policy.max_valid_depth_m), d_sub, np.nan), axis=0)
    d_med = np.where(np.isfinite(d_med), d_med, 0.0)
    bg_pts = unproject_depth_to_points(
        d_med,
        K,
        stride=2,
        min_depth_m=policy.min_valid_depth_m,
        max_depth_m=min(3.5, policy.max_valid_depth_m),
    )
    plane_n, plane_d, n_inliers, plane_res = fit_tabletop_plane_ransac(bg_pts)
    anchor_cam = np.median(bg_pts, axis=0)
    T_wc0 = build_z_up_world_from_camera_plane(plane_n, plane_d, anchor_point_cam=anchor_cam)
    T_wc = np.repeat(T_wc0[None, :, :], n_frames, axis=0)

    depth_npz = out_dir / "depth_maps.npz"
    np.savez_compressed(depth_npz, depth_m=depth_stack.astype(np.float32))
    cam_npz = out_dir / "camera_poses.npz"
    np.savez_compressed(cam_npz, T_world_camera=T_wc, timestamps_s=timestamps_s, K=K, plane_normal_cam=plane_n, plane_d_cam=np.array(plane_d))

    art = SceneGeometryArtifact(
        video_path=str(video_mp4),
        frames_dir=str(frames_dir),
        depth_maps_npz=str(depth_npz),
        fps=float(eff_fps),
        frame_count=int(n_frames),
        image_size_wh=(int(w_img), int(h_img)),
        K=K.tolist(),
        T_world_camera_npz=str(cam_npz),
        depth_source="metric_rgbd_sensor",
        depth_unit_validated=True,
        median_depth_m=float(d_stats["median_depth_m"]),
        valid_depth_pixel_ratio=float(d_stats["valid_ratio"]),
        support_plane_observed=True,
        support_plane_inliers=int(n_inliers),
        support_plane_residual_m=round(float(plane_res), 5),
        backend_name=f"rgbd_sensor:{capabilities.rgbd_adapter_name}",
    )
    (out_dir / "SCENE_GEOMETRY.json").write_text(json.dumps(art.to_dict(), indent=2) + "\n", encoding="utf-8")
    return art


def _is_valid_se3(T: np.ndarray) -> bool:
    """Verify 4x4 matrix is a finite rigid SE(3) transform (orthonormal det=+1 rotation, [0,0,0,1] bottom row)."""
    if T.shape != (4, 4) or not bool(np.all(np.isfinite(T))):
        return False
    if not bool(np.allclose(T[3], np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), atol=1e-3, rtol=0.0)):
        return False
    R = T[:3, :3]
    if not bool(np.allclose(R.T @ R, np.eye(3, dtype=np.float64), atol=1e-2, rtol=0.0)):
        return False
    return abs(float(np.linalg.det(R)) - 1.0) <= 1e-2


def _reproject_static_depth_pairs(
    depth_src: np.ndarray,
    rgb_src: np.ndarray,
    T_wc_src: np.ndarray,
    depth_dst: np.ndarray,
    rgb_dst: np.ndarray,
    T_cw_dst: np.ndarray,
    K: np.ndarray,
    *,
    stride: int,
    min_valid: float,
    max_valid: float,
    photo_l1_thresh: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproject strided valid depth from ``src`` into ``dst`` (Z-buffered) and return static ``(x_dst, y_proj)`` pairs."""
    h, w = depth_src.shape
    ys = np.arange(0, h, stride, dtype=np.int64)
    xs = np.arange(0, w, stride, dtype=np.int64)
    uu, vv = np.meshgrid(xs, ys)
    uf, vf = uu.ravel(), vv.ravel()
    ds = depth_src[vf, uf]
    v0 = np.isfinite(ds) & (ds >= min_valid) & (ds <= max_valid)
    if int(np.sum(v0)) < 50:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    uf, vf, ds = uf[v0], vf[v0], ds[v0]

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    p_cam_s = np.stack([(uf - cx) * ds / fx, (vf - cy) * ds / fy, ds], axis=-1)
    p_w = (p_cam_s @ T_wc_src[:3, :3].T) + T_wc_src[:3, 3][None, :]
    p_cam_d = (p_w @ T_cw_dst[:3, :3].T) + T_cw_dst[:3, 3][None, :]
    z_proj = p_cam_d[:, 2]
    ok_z = (
        np.all(np.isfinite(p_cam_d), axis=1)
        & (z_proj >= min_valid)
        & (z_proj <= max_valid)
    )
    if int(np.sum(ok_z)) < 50:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    z_safe = np.where(ok_z, z_proj, 1.0)
    with np.errstate(all="ignore"):
        u_f = fx * p_cam_d[:, 0] / z_safe + cx
        v_f = fy * p_cam_d[:, 1] / z_safe + cy
    # Filter finite & in-bounds in float64 BEFORE int64 cast (immune to ARM64 int64(NaN)==0 trap).
    inb = (
        ok_z
        & np.isfinite(u_f)
        & np.isfinite(v_f)
        & (u_f >= -0.5)
        & (u_f < float(w) - 0.5)
        & (v_f >= -0.5)
        & (v_f < float(h) - 0.5)
    )
    idx = np.flatnonzero(inb)
    if len(idx) < 50:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    ud_i = np.clip(np.rint(u_f[idx]).astype(np.int64), 0, w - 1)
    vd_i = np.clip(np.rint(v_f[idx]).astype(np.int64), 0, h - 1)
    zp_i = z_proj[idx]

    # Z-buffer visibility dedup: keep only the nearest 3D point per destination pixel (prevents occluded
    # background points from colliding with foreground depth on moving cameras).
    lin_d = vd_i * w + ud_i
    order = np.lexsort((zp_i, lin_d))
    lin_sorted = lin_d[order]
    first_mask = np.empty(len(lin_sorted), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = lin_sorted[1:] != lin_sorted[:-1]
    keep = order[first_mask]
    idx, ud_i, vd_i, zp_i = idx[keep], ud_i[keep], vd_i[keep], zp_i[keep]

    dt_obs = depth_dst[vd_i, ud_i]
    ok_d = np.isfinite(dt_obs) & (dt_obs >= min_valid) & (dt_obs <= max_valid)
    if int(np.sum(ok_d)) < 50:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    idx = idx[ok_d]
    ud_i, vd_i, zp_i, dt_obs = ud_i[ok_d], vd_i[ok_d], zp_i[ok_d], dt_obs[ok_d]

    c_src = rgb_src[vf[idx], uf[idx]]
    c_dst = rgb_dst[vd_i, ud_i]
    delta = c_dst - c_src
    photo_err = np.mean(np.abs(delta), axis=1)
    stat = photo_err < float(photo_l1_thresh)
    if int(np.sum(stat)) < 200:
        # Exposure-shift fallback: compensate uniform per-channel brightness bias (up to 45/255)
        # while strictly rejecting unrelated scene cuts AND never shrinking an already-clean small overlap.
        bias = np.median(delta, axis=0)
        if float(np.max(np.abs(bias))) <= 45.0:
            err_centered = np.mean(np.abs(delta - bias[None, :]), axis=1)
            cand_stat = err_centered < float(photo_l1_thresh)
            if int(np.sum(cand_stat)) > int(np.sum(stat)):
                stat = cand_stat
    if int(np.sum(stat)) < 50 or float(np.mean(stat)) < 0.15:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return dt_obs[stat].astype(np.float64), zp_i[stat].astype(np.float64)


def _load_rgb_float32(path: str | Path, target_hw: tuple[int, int]) -> np.ndarray | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            rgb_im = im.convert("RGB")
            th, tw = int(target_hw[0]), int(target_hw[1])
            if rgb_im.size != (tw, th):
                rgb_im = rgb_im.resize((tw, th), Image.BILINEAR)
            return np.asarray(rgb_im, dtype=np.float32)
    except (OSError, ValueError, SyntaxError, EOFError):
        return None


def stabilize_monocular_depth_temporally(
    depth_stack: np.ndarray,
    T_world_camera: np.ndarray,
    K: np.ndarray,
    frame_paths: Sequence[str | Path],
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Eliminate single-image monocular depth scale/shift breathing via multi-view static-background co-registration.

    First-principles geometry (zero object masks, zero task priors, works for both static and moving cameras):
      1. Validates SE(3) camera rigidity and reprojects frame 0's valid depth into frame ``t`` via
         ``T_cw[t] @ T_wc[0]`` with Z-buffer visibility dedup (zero cumulative drift); for wide-panning
         moving cameras where frame-0 overlap drops below 200 static matches, automatically chains from
         the previous stabilized frame ``prev_idx``.
      2. Selects rigid static background pixels via photometric L1 consistency (with bounded uniform
         exposure-bias fallback that rejects scene cuts) + 50%-breakdown-point median scale ``s`` and
         2.5*MAD geometric outlier rejection + fail-closed 15% relative residual quality gate.
      3. Upgrades to well-conditioned affine ``z ≈ a * d_t + b`` ONLY when background depth span >= 0.15 m,
         median residual strictly improves over pure scale, and foreground/far-range depth quantiles remain
         strictly inside ``(min_valid, max_valid)`` without crushing near-field hands/objects.
      4. Strictly preserves invalid/non-finite/masked-out pixels and never mutates input ``depth_stack``.
    """
    import time as _time

    t0 = _time.monotonic()
    dm = np.asarray(depth_stack, dtype=np.float64)
    out = dm.copy()
    if dm.ndim != 3 or dm.shape[0] < 2 or dm.shape[1] < 4 or dm.shape[2] < 4:
        return out, {"status": "skipped_invalid_depth_shape", "applied": False}
    min_raw = float(policy.min_valid_depth_m)
    max_raw = float(policy.max_valid_depth_m)
    if not (math.isfinite(min_raw) and math.isfinite(max_raw)):
        return out, {"status": "skipped_invalid_depth_bounds", "applied": False}
    min_valid = max(min_raw, 0.05)
    max_valid = max_raw
    if min_valid >= max_valid:
        return out, {"status": "skipped_invalid_depth_bounds", "applied": False}

    n_frames, h, w = int(dm.shape[0]), int(dm.shape[1]), int(dm.shape[2])
    T_wc = np.asarray(T_world_camera, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    if (
        T_wc.shape != (n_frames, 4, 4)
        or K_arr.shape != (3, 3)
        or len(frame_paths) != n_frames
        or not bool(np.all(np.isfinite(K_arr)))
        or float(K_arr[0, 0]) <= 0.0
        or float(K_arr[1, 1]) <= 0.0
    ):
        return out, {"status": "skipped_invalid_camera_or_frames", "applied": False}
    if not _is_valid_se3(T_wc[0]):
        return out, {"status": "skipped_invalid_frame0_se3", "applied": False}
    try:
        inv0 = np.linalg.inv(T_wc[0])
        if not bool(np.all(np.isfinite(inv0))):
            return out, {"status": "skipped_singular_frame0_camera", "applied": False}
    except np.linalg.LinAlgError:
        return out, {"status": "skipped_singular_frame0_camera", "applied": False}

    rgb0 = _load_rgb_float32(frame_paths[0], (h, w))
    if rgb0 is None:
        return out, {"status": "skipped_missing_frame0_rgb", "applied": False}

    stride = max(1, min(h, w) // 120)

    n_affine = 0
    n_scale = 0
    n_identity = 0
    n_chained_prev = 0
    scales_used: list[float] = []
    shifts_used: list[float] = []
    inlier_counts: list[int] = []

    rgb_prev = rgb0
    prev_idx = 0
    for t in range(1, n_frames):
        rgb_t = _load_rgb_float32(frame_paths[t], (h, w))
        if rgb_t is None or not _is_valid_se3(T_wc[t]):
            n_identity += 1
            continue
        try:
            T_cw_t = np.linalg.inv(T_wc[t])
            if not bool(np.all(np.isfinite(T_cw_t))):
                raise np.linalg.LinAlgError("non-finite inverse")
        except np.linalg.LinAlgError:
            n_identity += 1
            continue

        x, y = _reproject_static_depth_pairs(
            out[0],
            rgb0,
            T_wc[0],
            dm[t],
            rgb_t,
            T_cw_t,
            K_arr,
            stride=stride,
            min_valid=min_valid,
            max_valid=max_valid,
        )
        chained = False
        if len(x) < 200 and prev_idx > 0 and _is_valid_se3(T_wc[prev_idx]):
            x_prev, y_prev = _reproject_static_depth_pairs(
                out[prev_idx],
                rgb_prev,
                T_wc[prev_idx],
                dm[t],
                rgb_t,
                T_cw_t,
                K_arr,
                stride=stride,
                min_valid=min_valid,
                max_valid=max_valid,
            )
            if len(x_prev) > len(x):
                x, y = x_prev, y_prev
                chained = True

        if len(x) < 50:
            n_identity += 1
            continue

        s = float(np.median(y / x))
        if not math.isfinite(s) or s < 0.5 or s > 2.0:
            n_identity += 1
            continue

        r_s = y - s * x
        mad_sigma = max(1.4826 * float(np.median(np.abs(r_s))), 0.005)
        inl = np.abs(r_s) <= 2.5 * mad_sigma
        xi, yi = x[inl], y[inl]
        # Fail closed when too few geometric inliers agree on a consistent depth scale (scene cut / severe outlier).
        if len(xi) < 30:
            n_identity += 1
            continue

        med_y = float(np.median(yi))
        err_sc = float(np.median(np.abs(yi - s * xi)))
        a, b = s, 0.0
        err_best = err_sc
        mode = "scale"

        dt = dm[t]
        valid_px = np.isfinite(dt) & (dt >= min_valid) & (dt <= max_valid)
        if not bool(np.any(valid_px)):
            n_identity += 1
            continue
        valid_vals = dt[valid_px]
        d_near = float(np.percentile(valid_vals, 1.0))
        d_far = float(np.percentile(valid_vals, 99.0))

        depth_span = float(np.percentile(xi, 90.0) - np.percentile(xi, 10.0)) if len(xi) >= 50 else 0.0
        if len(xi) >= 50 and depth_span >= 0.15:
            A = np.column_stack([xi, np.ones(len(xi), dtype=np.float64)])
            try:
                ab, _, _, _ = np.linalg.lstsq(A, yi, rcond=None)
                ac, bc = float(ab[0]), float(ab[1])
                if (
                    math.isfinite(ac)
                    and math.isfinite(bc)
                    and 0.5 <= ac <= 2.0
                    and abs(bc) <= 0.5 * max(med_y, 0.1)
                    # Near/far foreground non-crushing guard: affine must never squash near hands/objects to min_valid
                    and (ac * d_near + bc) > max(min_valid, 0.5 * s * d_near)
                    and (ac * d_far + bc) < max_valid
                ):
                    err_aff = float(np.median(np.abs(yi - (ac * xi + bc))))
                    if err_aff < err_sc - 1e-4:
                        a, b = ac, bc
                        err_best = err_aff
                        mode = "affine"
            except np.linalg.LinAlgError:
                pass

        # Fail-closed geometric fit quality gate: reject unrelated scenes / bimodal garbage (>15% median error).
        if not math.isfinite(err_best) or (err_best / max(med_y, 0.1)) > 0.15:
            n_identity += 1
            continue

        transformed = np.where(valid_px, np.clip(a * dt + b, min_valid, max_valid), dt)
        out[t] = transformed
        rgb_prev = rgb_t
        prev_idx = t

        if mode == "affine":
            n_affine += 1
        else:
            n_scale += 1
        if chained:
            n_chained_prev += 1
        scales_used.append(a)
        shifts_used.append(b)
        inlier_counts.append(int(len(xi)))

    report = {
        "status": "stabilized" if (n_affine + n_scale) > 0 else "identity_no_valid_pairs",
        "applied": bool((n_affine + n_scale) > 0),
        "frames_total": n_frames,
        "frames_affine": n_affine,
        "frames_scale": n_scale,
        "frames_chained_prev": n_chained_prev,
        "frames_identity": n_identity,
        "stride": stride,
        "scale_min": round(float(min(scales_used)), 5) if scales_used else 1.0,
        "scale_max": round(float(max(scales_used)), 5) if scales_used else 1.0,
        "shift_min_m": round(float(min(shifts_used)), 5) if shifts_used else 0.0,
        "shift_max_m": round(float(max(shifts_used)), 5) if shifts_used else 0.0,
        "median_inliers": int(np.median(inlier_counts)) if inlier_counts else 0,
        "elapsed_s": round(_time.monotonic() - t0, 3),
    }
    return out, report


def _run_monocular_scene_geometry(
    capabilities: InputCapabilities,
    out_dir: Path,
    *,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig,
    max_frames: int | None = None,
) -> SceneGeometryArtifact:
    """Track 3 monocular RGB Stage-A geometry via isolated VGGT-1B + MoGe-3 subprocess worker."""
    frames_dir = out_dir / "frames"
    _clear_staged_frames_dir(frames_dir)
    fps = 30.0
    rgb_files: list[Path] = []
    if capabilities.rgb_video_path:
        rgb_files, sel_idx, fps = _extract_video_frames_uniform(
            capabilities.rgb_video_path,
            frames_dir,
            max_frames=max_frames,
            default_fps=fps,
        )
    else:
        src_dir = Path(capabilities.input_path).resolve()
        raw_imgs = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        sel_idx = _select_uniform_frame_indices(len(raw_imgs), max_frames)
        for i, raw_i in enumerate(sel_idx.tolist()):
            dst = frames_dir / f"{i:06d}.jpg"
            Image.open(raw_imgs[raw_i]).convert("RGB").save(dst, quality=95)
            rgb_files.append(dst)

    if len(rgb_files) < 3:
        raise ValueError(f"Monocular RGB input must have >= 3 frames, got {len(rgb_files)}")

    timestamps_s = sel_idx.astype(np.float64) / float(fps)
    eff_fps = _effective_fps_for_timestamps(timestamps_s, fps)
    video_mp4 = _encode_frames_to_mp4(rgb_files, out_dir / "source_video.mp4", fps=eff_fps)

    recon_cfg = deployment.get("recon") if isinstance(deployment.get("recon"), Mapping) else {}
    worker_py = str(recon_cfg.get("scene_geom_python") or sys.executable)
    worker_script = Path(__file__).resolve().parent / "backends" / "vggt_moge_worker.py"
    worker_out = out_dir / "vggt_moge_raw"
    worker_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        worker_py,
        "-B",
        str(worker_script),
        "--frames-dir",
        str(frames_dir),
        "--out-dir",
        str(worker_out),
        "--fps",
        f"{eff_fps:.6f}",
    ]
    if capabilities.camera_meta_path:
        cmd.extend(["--camera-meta", str(capabilities.camera_meta_path)])
    elif (capabilities.metadata or {}).get("camera_intrinsics_k") is not None:
        cam_override_p = worker_out / "camera_override.json"
        cam_override_p.write_text(
            json.dumps({"K": capabilities.metadata["camera_intrinsics_k"]}),
            encoding="utf-8",
        )
        cmd.extend(["--camera-meta", str(cam_override_p)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(
            f"vggt_moge_worker failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    meta = json.loads((worker_out / "SCENE_GEOM_RAW.json").read_text(encoding="utf-8"))
    with np.load(worker_out / "depth_maps.npz", allow_pickle=False) as dz:
        depth_stack = np.asarray(dz["depth_m"], dtype=np.float64)
    with np.load(worker_out / "camera_poses.npz", allow_pickle=False) as cz:
        T_cam_raw = np.asarray(cz["T_world_camera"], dtype=np.float64)
        K = np.asarray(cz["K"], dtype=np.float64)

    # Fit tabletop plane on frame-0 MoGe-3 metric depth cloud (prefer upward-facing normals if present)
    n_frames = len(rgb_files)
    w_img, h_img = Image.open(rgb_files[0]).size
    d0 = depth_stack[0]
    normal_mask = None
    norm_p = worker_out / "frame0_normal.npy"
    if norm_p.is_file():
        nrm = np.load(norm_p, allow_pickle=False)
        # In OpenCV camera frame (+Y down), upward-facing horizontal surfaces have n_y < -0.5
        if nrm.shape[:2] == d0.shape:
            cand_m = nrm[:, :, 1] < -0.45
            if int(np.sum(cand_m)) >= 300:
                normal_mask = cand_m

    pts0 = unproject_depth_to_points(
        d0,
        K,
        mask=normal_mask,
        stride=2,
        min_depth_m=policy.min_valid_depth_m,
        max_depth_m=min(4.0, policy.max_valid_depth_m),
    )
    if len(pts0) < 50:
        pts0 = unproject_depth_to_points(d0, K, stride=2, min_depth_m=policy.min_valid_depth_m, max_depth_m=4.0)
    plane_n, plane_d, n_inliers, plane_res = fit_tabletop_plane_ransac(pts0, inlier_thresh_m=0.015)
    T_align_f0 = build_z_up_world_from_camera_plane(plane_n, plane_d, anchor_point_cam=np.median(pts0, axis=0))

    # Align entire VGGT camera trajectory so frame 0 sits in Z-up tabletop world frame
    T_f0_inv = np.linalg.inv(T_cam_raw[0])
    T_wc = np.einsum("ij,tjk->tik", T_align_f0 @ T_f0_inv, T_cam_raw)

    # Eliminate per-frame single-image monocular depth scale/shift breathing via multi-view static
    # background co-registration anchored to frame 0 (zero object masks, static + moving camera safe).
    depth_stack, stab_report = stabilize_monocular_depth_temporally(
        depth_stack,
        T_wc,
        K,
        rgb_files,
        policy=policy,
    )
    (out_dir / "DEPTH_TEMPORAL_STABILIZATION.json").write_text(
        json.dumps(stab_report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    depth_npz = out_dir / "depth_maps.npz"
    np.savez_compressed(depth_npz, depth_m=depth_stack.astype(np.float32))
    cam_npz = out_dir / "camera_poses.npz"
    np.savez_compressed(cam_npz, T_world_camera=T_wc, timestamps_s=timestamps_s, K=K, plane_normal_cam=plane_n, plane_d_cam=np.array(plane_d))

    d_stats = validate_metric_depth_maps(depth_stack, policy=policy)
    art = SceneGeometryArtifact(
        video_path=str(video_mp4),
        frames_dir=str(frames_dir),
        depth_maps_npz=str(depth_npz),
        fps=float(eff_fps),
        frame_count=int(n_frames),
        image_size_wh=(int(w_img), int(h_img)),
        K=K.tolist(),
        T_world_camera_npz=str(cam_npz),
        depth_source="monocular_estimated",
        depth_unit_validated=True,
        median_depth_m=float(d_stats["median_depth_m"]),
        valid_depth_pixel_ratio=float(d_stats["valid_ratio"]),
        support_plane_observed=True,
        support_plane_inliers=int(n_inliers),
        support_plane_residual_m=round(float(plane_res), 5),
        backend_name=str(meta.get("backend_name") or "vggt_moge3"),
    )
    (out_dir / "SCENE_GEOMETRY.json").write_text(json.dumps(art.to_dict(), indent=2) + "\n", encoding="utf-8")
    return art


def run_scene_geometry_stage(
    *,
    capabilities: InputCapabilities,
    track_decision: TrackDecision,
    deployment: Mapping[str, Any],
    out_dir: str | Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    max_frames: int | None = None,
) -> SceneGeometryArtifact:
    """Dispatch Stage A strictly according to the Level-1 TrackDecision."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if track_decision.track == "rgbd":
        return _run_rgbd_scene_geometry(capabilities, out, policy=policy, max_frames=max_frames)
    if track_decision.track == "monocular_rgb":
        return _run_monocular_scene_geometry(
            capabilities, out, deployment=deployment, policy=policy, max_frames=max_frames
        )
    raise ValueError(f"Stage A scene_geometry only handles 'rgbd' or 'monocular_rgb', got {track_decision.track!r}")


def compute_observed_cloud_and_pca(
    *,
    depth_map: np.ndarray,
    K: np.ndarray,
    T_wc_frame: np.ndarray,
    mask: np.ndarray,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[np.ndarray, list[float] | None]:
    """SSOT: unproject masked depth inliers into world frame and compute trimmed [major, mid, minor] PCA extents."""
    pts_cam = filter_camera_depth_inliers(
        unproject_depth_to_points(
            depth_map,
            K,
            mask=mask,
            stride=1,
            min_depth_m=float(policy.min_valid_depth_m),
            max_depth_m=min(3.5, float(policy.max_valid_depth_m)),
        ),
        min_points=30,
    )
    if len(pts_cam) < 30:
        return np.zeros((0, 3), dtype=np.float64), None
    pts_w = (pts_cam @ T_wc_frame[:3, :3].T) + T_wc_frame[:3, 3][None, :]
    centered = pts_w - np.mean(pts_w, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    lo = np.percentile(proj, 5, axis=0)
    hi = np.percentile(proj, 95, axis=0)
    exts = np.sort(np.maximum(hi - lo, 0.002))[::-1]
    if not np.all(np.isfinite(exts)) or float(exts[0]) <= 1e-4:
        return pts_w, None
    return pts_w, [round(float(x), 4) for x in exts.tolist()]


def compute_observed_cloud_pca_extents(
    *,
    depth_map: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    mask: np.ndarray,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> list[float] | None:
    """Compute robust trimmed (p05..p95) world-space PCA principal extents [major, mid, minor] in metres."""
    _, exts = compute_observed_cloud_and_pca(
        depth_map=depth_map,
        K=K,
        T_wc_frame=T_wc,
        mask=mask,
        policy=policy,
    )
    return exts
