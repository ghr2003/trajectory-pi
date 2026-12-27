"""Shared pure-geometry projection, camera-frame lookup, native-RGB decoding, and aligned ROI rendering.

Single source of truth reused by Workbench (`workbench/renderer.py`), Pass-2 verifiers
(`verifier/midrun_check.py`, `cli/replay_review.py`), and Research Judge
(`harness/research/visual_primitives.py`, `harness/research/judge_evidence.py`).

Design invariants:
- Strictly read-only: never mutates caller's ``MjData`` or leaves ``MjModel.vis`` modified.
- Zero hardware-specific or task-specific vocabulary.
- Native decoding probes the real video stream FIRST and NEVER upscales a downscaled thumbnail
  or stride-mangled buffer as native RGB.
- Explicit camera/decode failure states (`missing_camera`, `time_desync`, `invalid_pose`,
  `invalid_time`, `missing_intrinsics`, `decode_failed`, `unavailable`) are returned explicitly.
- When `camera_size_wh != native_wh`, `decode_native_rgb_frame` rescales `K` once and updates
  `camera_size_wh` to `(w_out, h_out)` (preserving `raw_camera_size_wh`), preventing double scaling.
- Under render resolution limits (`MAX_RENDER_DIM` or interactive cap), RGB / Staged / Sim align
  via exact floating-point normalized boxes `full_im.resize(..., box=(fx0, fy0, fx1, fy1))`.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import core  # noqa: F401
from core.review._video_stream import resolve_video_seek_time_s
from core.sim.passive_joints import (
    apply_reference_passive_joints,
    resolve_staged_passive_joint_tracks,
)
from library.review_triptych import (
    DEFAULT_FFMPEG_DECODE_TIMEOUT_S,
    _find_ffmpeg_exe,
    _is_valid_se3,
    _letterbox_image,
    _source_projection,
)

# Canonical bounds & publicly auditable framing/event constants (with explicit provenance):
MAX_RENDER_DIM = 4096
MIN_RENDER_DIM = 64
# 1280 px (720p width) cap for fast interactive/midrun crop renders; replay/judge use MAX_RENDER_DIM.
DEFAULT_INTERACTIVE_MAX_RENDER_DIM = 1280
# 0.15 s = 4.5 video frames at 30 fps (consistent with harness/research/cases.py & visual_primitives.py).
DEFAULT_CAMERA_TRACK_TOL_S = 0.15
CLOSEUP_PROVENANCE_SCHEMA = "trajectory.visual_closeup_provenance.v1"
CLOSEUP_RENDER_VERSION = "closeup_roi.v1"

# Visual framing geometry bounds (strictly for camera ROI framing, never used in physics gates/scoring).
DEFAULT_CLOSEUP_TILE_WH = (384, 288)
DEFAULT_ROI_MIN_RADIUS_M = 0.09
DEFAULT_ROI_MAX_RADIUS_M = 0.24
DEFAULT_ROI_MIN_CROP_PX = 140
DEFAULT_CLOSEUP_HEADLIGHT_GAIN = 1.45
DEFAULT_CLOSEUP_BRIGHTNESS_GAIN = 1.25
# Minimum center separation (m) between left/right hand bodies to emit two distinct bimanual ROIs
# (~1.3x typical palm breadth ~0.09 m so overlapping hands stay in one frame while separated hands split).
BIMANUAL_SEPARATION_MIN_M = 0.12

# Event keyframe selection constants (shared across midrun_check, replay_review, judge_evidence):
# 0.012 s = 3 native control ticks at 250 Hz (dt = 0.004 s).
DEFAULT_EVENT_DEDUP_S = 0.012
# 1 mm floor filters floating-point noise while preserving genuine wrist drift events.
DEFAULT_WRIST_DRIFT_MIN_M = 1e-3
# Relative & absolute joint command step spike floors (rad/tick).
DEFAULT_COMMAND_SPIKE_RATIO = 2.5
DEFAULT_COMMAND_SPIKE_FLOOR_RAD = 1e-4

# Generic kinematic body-name tokens belonging to upstream manipulator arms / mounts rather than distal end-effector hands.
_NON_HAND_BODY_TOKENS = ("arm", "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "shoulder", "elbow", "forearm", "upper_arm", "torso", "base_link", "mount", "pedestal")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def probe_video_native_size(
    video_path: str | Path,
    camera_track: Mapping[str, Any] | None = None,
    *,
    allow_camera_fallback: bool = False,
) -> tuple[int, int] | None:
    """Probe genuine encoded video stream `(width, height)` via ffprobe, PyAV, or OpenCV.

    NEVER blindly prefers `camera_track["size"]` over the actual encoded stream (which would cause
    stride corruption in rawvideo decoding when calibration resolution differs from video resolution).
    Set `allow_camera_fallback=True` only for non-rawvideo metadata hints when stream probing fails.
    """
    vp = Path(video_path)
    if vp.is_file():
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            try:
                proc = subprocess.run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height",
                        "-of",
                        "json",
                        str(vp),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=8.0,
                    check=False,
                )
                if proc.returncode == 0:
                    doc = json.loads(proc.stdout.decode("utf-8", errors="replace"))
                    streams = doc.get("streams") or []
                    if streams:
                        w = int(streams[0].get("width") or 0)
                        h = int(streams[0].get("height") or 0)
                        if w > 0 and h > 0:
                            return w, h
            except Exception:
                pass
        try:
            import av  # type: ignore

            with av.open(str(vp)) as container:
                stream = next((s for s in container.streams if s.type == "video"), None)
                if stream is not None and stream.width > 0 and stream.height > 0:
                    return int(stream.width), int(stream.height)
        except Exception:
            pass
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(str(vp))
            try:
                if cap.isOpened():
                    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0.0)
                    w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
                    h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))
                    if w > 0 and h > 0:
                        return w, h
            finally:
                cap.release()
        except Exception:
            pass
    if allow_camera_fallback and isinstance(camera_track, Mapping):
        sz = camera_track.get("size")
        if sz is not None and len(sz) == 2:
            w, h = int(sz[0]), int(sz[1])
            if w > 0 and h > 0:
                return w, h
    return None


def lookup_camera_frame(
    camera_track: Mapping[str, Any] | None,
    t_req: float,
    *,
    tol_s: float = DEFAULT_CAMERA_TRACK_TOL_S,
) -> dict[str, Any]:
    """Look up per-frame camera calibration & pose by reference time with explicit error & status."""
    out: dict[str, Any] = {
        "source_pts_s": None,
        "frame_index": None,
        "camera_time_error_s": None,
        "camera_aligned": False,
        "camera_status": "missing_camera",
        "K": None,
        "T_world_camera": None,
        "T_camera_world": None,
        "camera_size_wh": None,
    }
    try:
        t_q = float(t_req)
        tol_f = float(tol_s)
    except (TypeError, ValueError):
        out["camera_status"] = "invalid_time"
        return out
    if not (math.isfinite(t_q) and math.isfinite(tol_f) and tol_f >= 0.0):
        out["camera_status"] = "invalid_time"
        return out

    if not isinstance(camera_track, Mapping):
        return out
    raw_times = np.asarray(camera_track.get("times", ()), dtype=np.float64).reshape(-1)
    if raw_times.size == 0 or not np.all(np.isfinite(raw_times)):
        return out

    rel_t = raw_times - float(raw_times[0])
    cidx = int(np.argmin(np.abs(rel_t - t_q)))
    err_s = float(abs(float(rel_t[cidx]) - t_q))
    if not math.isfinite(err_s):
        out["camera_status"] = "invalid_time"
        return out
    out["camera_time_error_s"] = round(err_s, 6)
    if err_s > tol_f:
        out["camera_status"] = "time_desync"
        return out

    pts = camera_track.get("pts")
    frames = camera_track.get("frames")
    if pts is not None and cidx < len(pts):
        p_val = float(pts[cidx])
        if math.isfinite(p_val):
            out["source_pts_s"] = p_val
    if frames is not None and cidx < len(frames):
        out["frame_index"] = int(frames[cidx])
    sz = camera_track.get("size")
    if sz is not None and len(sz) == 2 and int(sz[0]) > 0 and int(sz[1]) > 0:
        out["camera_size_wh"] = (int(sz[0]), int(sz[1]))

    K_raw = camera_track.get("K")
    if K_raw is not None:
        K_arr = np.asarray(K_raw, dtype=np.float64)
        if K_arr.shape == (3, 3) and np.all(np.isfinite(K_arr)) and abs(float(K_arr[0, 0])) > 1e-6 and abs(float(K_arr[1, 1])) > 1e-6:
            out["K"] = K_arr.copy()

    poses = camera_track.get("poses")
    pose_ok = False
    if poses is not None and cidx < len(poses):
        T_wc = np.asarray(poses[cidx], dtype=np.float64)
        if _is_valid_se3(T_wc):
            out["T_world_camera"] = T_wc.copy()
            R = T_wc[:3, :3]
            t = T_wc[:3, 3]
            T_cw = np.eye(4, dtype=np.float64)
            T_cw[:3, :3] = R.T
            T_cw[:3, 3] = -(R.T @ t)
            out["T_camera_world"] = T_cw
            pose_ok = True

    if pose_ok and out["K"] is not None:
        out["camera_aligned"] = True
        out["camera_status"] = "aligned"
    elif not pose_ok:
        out["camera_status"] = "invalid_pose"
    else:
        out["camera_status"] = "missing_intrinsics"
    return out


def rescale_intrinsics_for_resize(
    K: np.ndarray,
    src_wh: tuple[int, int],
    dst_wh: tuple[int, int],
) -> np.ndarray:
    """Rescale pinhole intrinsics `K` for a resize from `src_wh` to `dst_wh`."""
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
    sw, sh = int(src_wh[0]), int(src_wh[1])
    dw, dh = int(dst_wh[0]), int(dst_wh[1])
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        raise ValueError(f"Dimensions must be positive, got src={src_wh}, dst={dst_wh}")
    sx = float(dw) / float(sw)
    sy = float(dh) / float(sh)
    K_arr[0, 0] *= sx
    K_arr[0, 1] *= sx
    K_arr[0, 2] = (K_arr[0, 2] + 0.5) * sx - 0.5
    K_arr[1, 0] *= sy
    K_arr[1, 1] *= sy
    K_arr[1, 2] = (K_arr[1, 2] + 0.5) * sy - 0.5
    return K_arr


def rescale_intrinsics_for_crop_and_resize(
    K: np.ndarray,
    crop_box_xyxy: Sequence[int | float],
    dst_wh: tuple[int, int],
) -> np.ndarray:
    """Adjust pinhole intrinsics `K` for cropping `(x0, y0, x1, y1)` then resizing to `dst_wh`."""
    if len(crop_box_xyxy) != 4:
        raise ValueError(f"crop_box_xyxy must have 4 numbers, got {crop_box_xyxy!r}")
    x0, y0, x1, y1 = (float(v) for v in crop_box_xyxy)
    cw = x1 - x0
    ch = y1 - y0
    dw, dh = int(dst_wh[0]), int(dst_wh[1])
    if cw <= 0.0 or ch <= 0.0 or dw <= 0 or dh <= 0:
        raise ValueError(f"Invalid crop/target dimensions: crop={crop_box_xyxy}, dst={dst_wh}")
    K_crop = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
    K_crop[0, :] = K_crop[0, :] - x0 * K_crop[2, :]
    K_crop[1, :] = K_crop[1, :] - y0 * K_crop[2, :]
    sx = float(dw) / cw
    sy = float(dh) / ch
    K_crop[0, 0] *= sx
    K_crop[0, 1] *= sx
    K_crop[0, 2] = (K_crop[0, 2] + 0.5) * sx - 0.5
    K_crop[1, 0] *= sy
    K_crop[1, 1] *= sy
    K_crop[1, 2] = (K_crop[1, 2] + 0.5) * sy - 0.5
    return K_crop


def decode_native_rgb_frame(
    video_path: str | Path | None,
    t_s: float,
    *,
    camera_track: Mapping[str, Any] | None = None,
    tol_s: float = DEFAULT_CAMERA_TRACK_TOL_S,
    allowed_backends: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Decode a genuine native-resolution RGB frame (`uint8 (H, W, 3)`) plus synchronized `K` & `T_world_camera`.

    - Probes the real video stream dimensions FIRST; `ffmpeg_raw` requires exact byte count `== w*h*3`
      matching the probed stream dimensions (eliminating stride corruption when `camera_track["size"]`
      differs from encoded video size).
    - Synchronizes `K` to `(w_out, h_out)` AND updates `camera_size_wh` to `(w_out, h_out)` (preserving
      original calibration dimensions in `raw_camera_size_wh`) so downstream consumers NEVER double-scale `K`.
    - NEVER returns downscaled thumbnails or placeholders disguised as native RGB.
    """
    t_req = float(t_s)
    if not math.isfinite(t_req):
        raise ValueError(f"t_s must be finite, got {t_s!r}")

    cam_info = lookup_camera_frame(camera_track, t_req, tol_s=tol_s)
    vp = Path(video_path) if video_path is not None else None
    if vp is None or not vp.is_file():
        return {
            "status": "unavailable",
            "delivered": False,
            "is_native": False,
            "decode_backend": None,
            "rgb": None,
            "width": 0,
            "height": 0,
            "native_wh": None,
            "raw_camera_size_wh": cam_info.get("camera_size_wh"),
            "requested_time_s": round(t_req, 6),
            "camera_convention": "opencv_rdf",
            **cam_info,
        }

    backends = (
        tuple(str(b).strip().lower() for b in allowed_backends)
        if allowed_backends is not None
        else ("ffmpeg_raw", "ffmpeg_png", "pyav", "imageio", "opencv")
    )
    eff_ss_ff = resolve_video_seek_time_s(
        vp,
        time_s=t_req,
        source_pts_s=cam_info["source_pts_s"],
        frame_index=cam_info["frame_index"],
        relative_to_start=True,
    )
    eff_ss_abs = resolve_video_seek_time_s(
        vp,
        time_s=t_req,
        source_pts_s=cam_info["source_pts_s"],
        frame_index=cam_info["frame_index"],
        relative_to_start=False,
    )
    ss_ff = max(0.0, float(eff_ss_ff)) if eff_ss_ff is not None else max(0.0, t_req)
    ss = max(0.0, float(eff_ss_abs)) if eff_ss_abs is not None else max(0.0, t_req)
    # P0-1 fix: probe ONLY from actual video stream (never from camera_track["size"]) for rawvideo stride safety!
    stream_wh = probe_video_native_size(vp, camera_track=None, allow_camera_fallback=False)
    rgb_arr: np.ndarray | None = None
    used_backend: str | None = None

    ff_bin = _find_ffmpeg_exe() if any(b in backends for b in ("ffmpeg_raw", "ffmpeg_png")) else None

    # 1a) Exact-size rawvideo decode via ffmpeg ONLY when actual stream dimensions are verified & byte count matches strictly!
    if "ffmpeg_raw" in backends and ff_bin and stream_wh is not None:
        w, h = stream_wh
        need = w * h * 3
        cmd = [
            ff_bin,
            "-nostdin",
            "-v",
            "error",
            "-noautorotate",
            "-ss",
            f"{ss_ff:.6f}",
            "-i",
            str(vp),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=DEFAULT_FFMPEG_DECODE_TIMEOUT_S,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) == need:
                rgb_arr = np.frombuffer(proc.stdout, dtype=np.uint8).reshape((h, w, 3)).copy()
                used_backend = "ffmpeg_raw"
        except Exception:
            rgb_arr = None

    # 1b) Self-describing lossless PNG pipe via ffmpeg (carries true decoded width/height in PNG header!)
    if rgb_arr is None and "ffmpeg_png" in backends and ff_bin:
        cmd_png = [
            ff_bin,
            "-nostdin",
            "-v",
            "error",
            "-noautorotate",
            "-ss",
            f"{ss_ff:.6f}",
            "-i",
            str(vp),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ]
        try:
            proc_png = subprocess.run(
                cmd_png,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=DEFAULT_FFMPEG_DECODE_TIMEOUT_S,
                check=False,
            )
            if proc_png.returncode == 0 and proc_png.stdout:
                with Image.open(io.BytesIO(proc_png.stdout)) as im:
                    rgb_arr = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
                    used_backend = "ffmpeg_png"
        except Exception:
            rgb_arr = None

    # 2) PyAV native decode
    if rgb_arr is None and "pyav" in backends:
        try:
            import av  # type: ignore

            with av.open(str(vp)) as container:
                stream = next((s for s in container.streams if s.type == "video"), None)
                if stream is not None:
                    if stream.time_base is not None and ss > 0.0:
                        container.seek(int(max(0.0, ss / float(stream.time_base))), stream=stream, backward=True)
                    chosen = None
                    for fr in container.decode(stream):
                        f_pts = float(fr.pts * stream.time_base) if (fr.pts is not None and stream.time_base is not None) else None
                        chosen = fr
                        if f_pts is None or f_pts >= ss - 1e-3:
                            break
                    if chosen is not None:
                        rgb_arr = np.ascontiguousarray(chosen.to_ndarray(format="rgb24"), dtype=np.uint8)
                        used_backend = "pyav"
        except Exception:
            rgb_arr = None

    # 3) imageio v3 native decode
    if rgb_arr is None and "imageio" in backends:
        try:
            import imageio.v3 as iio  # type: ignore

            meta = iio.immeta(str(vp))
            vfps = float(meta.get("fps") or 30.0)
            idx = int(cam_info["frame_index"]) if cam_info["frame_index"] is not None else max(0, int(round(ss * vfps)))
            arr = iio.imread(str(vp), index=idx)
            rgb_arr = np.ascontiguousarray(np.asarray(arr, dtype=np.uint8)[..., :3])
            used_backend = "imageio"
        except Exception:
            rgb_arr = None

    # 4) OpenCV VideoCapture native decode
    if rgb_arr is None and "opencv" in backends:
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(str(vp))
            try:
                if cap.isOpened():
                    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0.0)
                    if cam_info["frame_index"] is not None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(int(cam_info["frame_index"])))
                    else:
                        cap.set(cv2.CAP_PROP_POS_MSEC, float(ss) * 1000.0)
                    ok_fr, bgr = cap.read()
                    if not ok_fr and ss <= 1e-3:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                        ok_fr, bgr = cap.read()
                    if ok_fr and bgr is not None and bgr.ndim == 3 and bgr.shape[2] >= 3:
                        rgb_arr = np.ascontiguousarray(bgr[:, :, 2::-1], dtype=np.uint8)
                        used_backend = "opencv"
            finally:
                cap.release()
        except Exception:
            rgb_arr = None

    if rgb_arr is None or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        return {
            "status": "decode_failed",
            "delivered": False,
            "is_native": False,
            "decode_backend": None,
            "rgb": None,
            "width": 0,
            "height": 0,
            "native_wh": list(stream_wh) if stream_wh is not None else None,
            "raw_camera_size_wh": cam_info.get("camera_size_wh"),
            "requested_time_s": round(t_req, 6),
            "camera_convention": "opencv_rdf",
            **cam_info,
        }

    h_out, w_out = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    raw_cam_wh = cam_info.get("camera_size_wh")
    K_out = cam_info.get("K")
    # P0-2 fix: rescale K ONCE and update camera_size_wh to (w_out, h_out) so downstream never double-scales!
    if K_out is not None and raw_cam_wh is not None and (int(raw_cam_wh[0]) != w_out or int(raw_cam_wh[1]) != h_out):
        K_out = rescale_intrinsics_for_resize(K_out, (int(raw_cam_wh[0]), int(raw_cam_wh[1])), (w_out, h_out))

    updated_cam = {
        **cam_info,
        "K": K_out,
        "camera_size_wh": (w_out, h_out) if K_out is not None else raw_cam_wh,
    }
    return {
        "status": "delivered",
        "delivered": True,
        "is_native": True,
        "decode_backend": used_backend,
        "rgb": rgb_arr,
        "width": w_out,
        "height": h_out,
        "native_wh": [w_out, h_out],
        "raw_camera_size_wh": list(raw_cam_wh) if raw_cam_wh is not None else None,
        "requested_time_s": round(t_req, 6),
        "camera_convention": "opencv_rdf",
        **updated_cam,
    }


def project_world_points_to_image(
    points_world: np.ndarray,
    T_world_camera: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world points `(N, 3)` into OpenCV pixel coordinates `(N, 2)` + visibility mask `(N,)`."""
    pts = np.asarray(points_world, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points_world must have shape (N, 3), got {pts.shape}")
    T_wc = np.asarray(T_world_camera, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    if T_wc.shape != (4, 4) or K_arr.shape != (3, 3):
        raise ValueError(f"Expected T_world_camera (4,4) and K (3,3), got {T_wc.shape} and {K_arr.shape}")

    R = T_wc[:3, :3]
    t = T_wc[:3, 3]
    p_cam = (pts - t[None, :]) @ R
    z = p_cam[:, 2]
    valid = np.isfinite(p_cam).all(axis=1) & (z > 1e-6)
    uv = np.full((pts.shape[0], 2), np.nan, dtype=np.float64)
    if np.any(valid):
        xn = p_cam[valid, 0] / z[valid]
        yn = p_cam[valid, 1] / z[valid]
        u = K_arr[0, 0] * xn + K_arr[0, 1] * yn + K_arr[0, 2]
        v = K_arr[1, 0] * xn + K_arr[1, 1] * yn + K_arr[1, 2]
        uv[valid, 0] = u
        uv[valid, 1] = v
    return uv, valid


def compute_aligned_roi_crop_box(
    center_world: np.ndarray,
    radius_m: float,
    T_world_camera: np.ndarray | None,
    K: np.ndarray | None,
    img_w: int,
    img_h: int,
    *,
    target_wh: tuple[int, int] = DEFAULT_CLOSEUP_TILE_WH,
    min_crop_px: int = DEFAULT_ROI_MIN_CROP_PX,
) -> dict[str, Any]:
    """Compute exact native pixel crop box, normalized box, and crop-adjusted intrinsics `K_crop`."""
    empty: dict[str, Any] = {
        "valid": False,
        "crop_box_xyxy": None,
        "norm_box": None,
        "K_crop": None,
        "center_uv": None,
    }
    if T_world_camera is None or K is None or int(img_w) < 32 or int(img_h) < 32:
        return empty
    w_i, h_i = int(img_w), int(img_h)
    r_m = max(1e-3, float(radius_m))
    offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [r_m, 0.0, 0.0],
            [-r_m, 0.0, 0.0],
            [0.0, r_m, 0.0],
            [0.0, -r_m, 0.0],
            [0.0, 0.0, r_m],
            [0.0, 0.0, -r_m],
        ],
        dtype=np.float64,
    )
    pts = np.asarray(center_world, dtype=np.float64).reshape(1, 3) + offsets
    uv, valid = project_world_points_to_image(pts, T_world_camera, K)
    if not bool(valid[0]):
        return empty
    cx, cy = float(uv[0, 0]), float(uv[0, 1])
    if not (-0.25 * w_i <= cx <= 1.25 * w_i and -0.25 * h_i <= cy <= 1.25 * h_i):
        return empty

    vis_uv = uv[valid]
    half_w = float(np.max(np.abs(vis_uv[:, 0] - cx))) * 1.35 if len(vis_uv) > 1 else 0.18 * w_i
    half_h = float(np.max(np.abs(vis_uv[:, 1] - cy))) * 1.35 if len(vis_uv) > 1 else 0.18 * h_i
    tw = max(1, int(target_wh[0]))
    th = max(1, int(target_wh[1]))
    aspect = float(tw) / float(th)
    crop_w = max(float(min_crop_px), 2.0 * half_w, 2.0 * half_h * aspect)
    crop_h = crop_w / aspect
    if crop_w > float(w_i) or crop_h > float(h_i):
        scale = min(float(w_i) / crop_w, float(h_i) / crop_h)
        crop_w *= scale
        crop_h *= scale

    cw = max(32, min(w_i, int(round(crop_w))))
    ch = max(32, min(h_i, int(round(crop_h))))
    x0 = max(0, min(w_i - cw, int(round(cx - 0.5 * cw))))
    y0 = max(0, min(h_i - ch, int(round(cy - 0.5 * ch))))
    x1 = x0 + cw
    y1 = y0 + ch
    box = (int(x0), int(y0), int(x1), int(y1))
    norm_box = (
        round(float(x0) / float(w_i), 6),
        round(float(y0) / float(h_i), 6),
        round(float(x1) / float(w_i), 6),
        round(float(y1) / float(h_i), 6),
    )
    K_crop = rescale_intrinsics_for_crop_and_resize(K, box, (tw, th))
    return {
        "valid": True,
        "crop_box_xyxy": box,
        "norm_box": norm_box,
        "K_crop": K_crop,
        "center_uv": (round(cx, 2), round(cy, 2)),
    }


def compute_clamped_render_size(
    native_wh: tuple[int, int],
    *,
    max_render_dim: int = MAX_RENDER_DIM,
) -> tuple[int, int]:
    """Scale `(nat_w, nat_h)` proportionally into `[MIN_RENDER_DIM, max_render_dim]`."""
    nw, nh = max(1, int(native_wh[0])), max(1, int(native_wh[1]))
    cap = max(MIN_RENDER_DIM, min(MAX_RENDER_DIM, int(max_render_dim)))
    scale = min(1.0, float(cap) / float(max(nw, nh)))
    return max(MIN_RENDER_DIM, int(round(nw * scale))), max(MIN_RENDER_DIM, int(round(nh * scale)))


def map_norm_box_to_panel_float(
    norm_box: Sequence[float],
    *,
    inner_box: tuple[int, int],
    offset_xy: tuple[int, int],
    panel_wh: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Map normalized region `[nx0, ny0, nx1, ny1]` to exact floating-point crop box on render canvas."""
    nx0, ny0, nx1, ny1 = (float(v) for v in norm_box)
    sw, sh = float(inner_box[0]), float(inner_box[1])
    ox, oy = float(offset_xy[0]), float(offset_xy[1])
    pw, ph = float(panel_wh[0]), float(panel_wh[1])
    fx0 = max(0.0, min(pw - 1e-3, ox + nx0 * sw))
    fy0 = max(0.0, min(ph - 1e-3, oy + ny0 * sh))
    fx1 = max(fx0 + 1e-3, min(pw, ox + nx1 * sw))
    fy1 = max(fy0 + 1e-3, min(ph, oy + ny1 * sh))
    return fx0, fy0, fx1, fy1


def map_norm_box_to_panel(
    norm_box: Sequence[float],
    *,
    inner_box: tuple[int, int],
    offset_xy: tuple[int, int],
    panel_wh: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Integer-rounded panel box convenience helper (use `map_norm_box_to_panel_float` for sub-pixel crops)."""
    fx0, fy0, fx1, fy1 = map_norm_box_to_panel_float(
        norm_box, inner_box=inner_box, offset_xy=offset_xy, panel_wh=panel_wh
    )
    pw, ph = int(panel_wh[0]), int(panel_wh[1])
    sx0 = max(0, min(pw - 1, int(round(fx0))))
    sy0 = max(0, min(ph - 1, int(round(fy0))))
    sx1 = max(sx0 + 1, min(pw, int(round(fx1))))
    sy1 = max(sy0 + 1, min(ph, int(round(fy1))))
    return sx0, sy0, sx1, sy1


def _side_body_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
    *,
    binding: Any | None = None,
) -> np.ndarray:
    """Collect world 3D positions of distal hand bodies for `side` ('left' or 'right').

    P1-3 fix: ALWAYS prefer `binding.hands` (which contains strictly hand bodies and excludes
    1 m robot arm links like `left_fr3v2_link*`). When `binding` is absent, exclude known arm tokens.
    """
    tok = str(side).strip().lower()
    pts: list[np.ndarray] = []
    if binding is not None:
        hand_ids: set[int] = set()
        for h in getattr(binding, "hands", ()) or ():
            hside = str(h.get("side") or "").strip().lower()
            if hside != tok:
                continue
            for bid in h.get("body_ids") or ():
                hand_ids.add(int(bid))
            if h.get("root_body_id") is not None:
                hand_ids.add(int(h["root_body_id"]))
        for bid in sorted(hand_ids):
            if 0 < bid < int(model.nbody):
                p = np.asarray(data.xpos[bid], dtype=np.float64)
                if np.all(np.isfinite(p)):
                    pts.append(p)
        if pts:
            return np.stack(pts, axis=0)

    short_tok = "lh" if tok == "left" else ("rh" if tok == "right" else "")
    for bid in range(1, int(model.nbody)):
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        matches_side = (
            bname.startswith(f"{tok}_")
            or bname.startswith(f"{tok}:")
            or f"_{tok}_" in bname
            or bname == tok
            or (short_tok and (bname.startswith(f"{short_tok}_") or bname.startswith(f"{short_tok}:")))
        )
        if not matches_side:
            continue
        if any(arm_tok in bname for arm_tok in _NON_HAND_BODY_TOKENS):
            continue
        p = np.asarray(data.xpos[bid], dtype=np.float64)
        if np.all(np.isfinite(p)):
            pts.append(p)
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(pts, axis=0)


def _body_or_object_positions(model: mujoco.MjModel, data: mujoco.MjData, query: str) -> np.ndarray:
    """Collect world 3D positions for an explicit entity/body/geom name token."""
    q = str(query).strip().lower()
    if q.startswith("object:"):
        q = q.split(":", 1)[1].strip()
    if not q:
        return np.zeros((0, 3), dtype=np.float64)
    pts: list[np.ndarray] = []
    for bid in range(1, int(model.nbody)):
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        if q == bname or q in bname:
            p = np.asarray(data.xpos[bid], dtype=np.float64)
            if np.all(np.isfinite(p)):
                pts.append(p)
    if not pts:
        for gid in range(int(model.ngeom)):
            gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            if q == gname or q in gname:
                p = np.asarray(data.geom_xpos[gid], dtype=np.float64)
                if np.all(np.isfinite(p)):
                    pts.append(p)
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(pts, axis=0)


def _hand_object_contact_center_from_data(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    side_filter: str | None = None,
    binding: Any | None = None,
) -> tuple[np.ndarray | None, float]:
    hand_bodies: set[int] = set()
    obj_bodies: set[int] = set()
    sf = str(side_filter).strip().lower() if side_filter else None
    if binding is not None:
        for h in getattr(binding, "hands", ()) or ():
            hside = str(h.get("side") or "").strip().lower()
            if sf and hside and hside != sf:
                continue
            for bid in h.get("body_ids") or ():
                hand_bodies.add(int(bid))
            if h.get("root_body_id") is not None:
                hand_bodies.add(int(h["root_body_id"]))
        for o in getattr(binding, "objects", ()) or ():
            for bid in o.get("body_ids") or ():
                obj_bodies.add(int(bid))
    else:
        for bid in range(1, int(model.nbody)):
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            is_arm = any(arm_tok in bname for arm_tok in _NON_HAND_BODY_TOKENS)
            is_left = (not is_arm) and (bname.startswith("left_") or bname.startswith("left:") or bname.startswith("lh_"))
            is_right = (not is_arm) and (bname.startswith("right_") or bname.startswith("right:") or bname.startswith("rh_"))
            if is_left or is_right:
                if sf is None or (sf == "left" and is_left) or (sf == "right" and is_right):
                    hand_bodies.add(bid)
            elif not is_arm and "table" not in bname and "floor" not in bname and "world" not in bname:
                obj_bodies.add(bid)

    c_pts: list[np.ndarray] = []
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1 = int(model.geom_bodyid[int(con.geom1)])
        b2 = int(model.geom_bodyid[int(con.geom2)])
        if (b1 in hand_bodies and b2 in obj_bodies) or (b2 in hand_bodies and b1 in obj_bodies):
            p3 = np.asarray(con.pos, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(p3)):
                c_pts.append(p3)
    if not c_pts:
        return None, 0.0
    arr = np.stack(c_pts, axis=0)
    ctr = np.mean(arr, axis=0)
    spread = float(np.max(np.linalg.norm(arr - ctr[None, :], axis=1))) if len(arr) > 1 else 0.0
    return ctr, spread


def estimate_anchor_focus_3d(
    model: mujoco.MjModel,
    data_anchor: mujoco.MjData,
    *,
    focus: str | Sequence[float] = "auto",
    binding: Any | None = None,
    trace_row: Mapping[str, Any] | None = None,
    min_radius_m: float = DEFAULT_ROI_MIN_RADIUS_M,
    max_radius_m: float = DEFAULT_ROI_MAX_RADIUS_M,
) -> tuple[np.ndarray, float, str]:
    """Compute anchor-first 3D focus `(center_world_m, radius_m, focus_label)` strictly from `data_anchor`."""
    if isinstance(focus, (list, tuple, np.ndarray)) and len(focus) == 3:
        arr = np.asarray(focus, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(arr)):
            return arr, float(np.clip(0.14, min_radius_m, max_radius_m)), "point_3d"

    tok = str(focus or "auto").strip().lower()

    if tok in ("left", "right", "left_hand", "right_hand"):
        side = "left" if tok.startswith("left") else "right"
        pts = _side_body_positions(model, data_anchor, side, binding=binding)
        if pts.shape[0] > 0:
            ctr = np.mean(pts, axis=0)
            spread = float(np.max(np.linalg.norm(pts - ctr[None, :], axis=1))) if len(pts) > 1 else 0.08
            return ctr, float(np.clip(spread + 0.06, min_radius_m, max_radius_m)), side

    if tok not in ("", "auto", "both"):
        pts = _body_or_object_positions(model, data_anchor, tok)
        if pts.shape[0] > 0:
            ctr = np.mean(pts, axis=0)
            spread = float(np.max(np.linalg.norm(pts - ctr[None, :], axis=1))) if len(pts) > 1 else 0.08
            return ctr, float(np.clip(spread + 0.06, min_radius_m, max_radius_m)), tok

    ctr_con, spread_con = _hand_object_contact_center_from_data(model, data_anchor, binding=binding)
    if ctr_con is not None:
        return ctr_con, float(np.clip(spread_con + 0.11, min_radius_m, max_radius_m)), "contact_region"

    if isinstance(trace_row, Mapping):
        obs = trace_row.get("observation") if isinstance(trace_row.get("observation"), Mapping) else trace_row
        contacts = obs.get("contacts") if isinstance(obs, Mapping) else None
        if isinstance(contacts, Sequence):
            pts_c: list[np.ndarray] = []
            for c in contacts:
                if not isinstance(c, Mapping):
                    continue
                owners = [str(o).lower() for o in (c.get("owners") or ())]
                if len(owners) == 2 and any(o.startswith("object:") for o in owners) and any(
                    o in ("left", "right", "left_hand", "right_hand") or o.startswith("hand:") for o in owners
                ):
                    pos = c.get("position_world_m") or c.get("pos_world") or c.get("pos") or c.get("position")
                    if pos is not None:
                        try:
                            p3 = np.asarray(pos, dtype=np.float64).reshape(3)
                            if np.all(np.isfinite(p3)):
                                pts_c.append(p3)
                        except Exception:
                            pass
            if pts_c:
                arr = np.stack(pts_c, axis=0)
                ctr = np.mean(arr, axis=0)
                spread = float(np.max(np.linalg.norm(arr - ctr[None, :], axis=1))) if len(arr) > 1 else 0.0
                return ctr, float(np.clip(spread + 0.11, min_radius_m, max_radius_m)), "contact_region"

    h_pts_list: list[np.ndarray] = []
    o_pts_list: list[np.ndarray] = []
    for side in ("left", "right"):
        sp = _side_body_positions(model, data_anchor, side, binding=binding)
        if sp.shape[0] > 0:
            h_pts_list.append(sp)
    if binding is not None:
        for o in getattr(binding, "objects", ()) or ():
            for bid in o.get("body_ids") or ():
                p = np.asarray(data_anchor.xpos[int(bid)], dtype=np.float64)
                if np.all(np.isfinite(p)):
                    o_pts_list.append(p.reshape(1, 3))
    else:
        for bid in range(1, int(model.nbody)):
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            is_arm = any(arm_tok in bname for arm_tok in _NON_HAND_BODY_TOKENS)
            if not (is_arm or bname.startswith("left_") or bname.startswith("right_") or "table" in bname or "floor" in bname):
                p = np.asarray(data_anchor.xpos[bid], dtype=np.float64)
                if np.all(np.isfinite(p)):
                    o_pts_list.append(p.reshape(1, 3))

    if h_pts_list and o_pts_list:
        h_arr = np.concatenate(h_pts_list, axis=0)
        o_arr = np.concatenate(o_pts_list, axis=0)
        dists = np.linalg.norm(h_arr[:, None, :] - o_arr[None, :, :], axis=-1)
        hi, oi = np.unravel_index(int(np.argmin(dists)), dists.shape)
        dmin = float(dists[hi, oi])
        ctr = 0.5 * (h_arr[hi] + o_arr[oi])
        return ctr, float(np.clip(0.5 * dmin + 0.12, min_radius_m, max_radius_m)), "auto_interaction"

    if h_pts_list:
        h_arr = np.concatenate(h_pts_list, axis=0)
        return np.mean(h_arr, axis=0), float(np.clip(0.16, min_radius_m, max_radius_m)), "hands"

    return np.asarray(model.stat.center, dtype=np.float64).copy(), float(np.clip(0.18, min_radius_m, max_radius_m)), "scene_center"


def resolve_bimanual_focus_targets(
    model: mujoco.MjModel,
    data_anchor: mujoco.MjData,
    *,
    preferred_sides: Sequence[str] | None = None,
    binding: Any | None = None,
    trace_row: Mapping[str, Any] | None = None,
    min_separation_m: float = BIMANUAL_SEPARATION_MIN_M,
) -> list[dict[str, Any]]:
    """Return distinct per-hand anchor-first focus targets for bimanual scenes (left/right separately)."""
    sides_req = [str(s).strip().lower() for s in (preferred_sides or ()) if str(s).strip().lower() in ("left", "right")]
    out: list[dict[str, Any]] = []
    if sides_req:
        for side in dict.fromkeys(sides_req):
            pts = _side_body_positions(model, data_anchor, side, binding=binding)
            if pts.shape[0] > 0:
                ctr, rad, lbl = estimate_anchor_focus_3d(model, data_anchor, focus=side, binding=binding)
                out.append({"focus_label": lbl, "side": side, "center_world_m": ctr, "radius_m": rad})
        if out:
            return out

    l_pts = _side_body_positions(model, data_anchor, "left", binding=binding)
    r_pts = _side_body_positions(model, data_anchor, "right", binding=binding)
    if l_pts.shape[0] > 0 and r_pts.shape[0] > 0:
        l_ctr = np.mean(l_pts, axis=0)
        r_ctr = np.mean(r_pts, axis=0)
        if float(np.linalg.norm(l_ctr - r_ctr)) >= float(min_separation_m):
            for side in ("left", "right"):
                ctr, rad, lbl = estimate_anchor_focus_3d(model, data_anchor, focus=side, binding=binding)
                out.append({"focus_label": lbl, "side": side, "center_world_m": ctr, "radius_m": rad})
            return out

    ctr, rad, lbl = estimate_anchor_focus_3d(model, data_anchor, focus="auto", binding=binding, trace_row=trace_row)
    return [{"focus_label": lbl, "side": None, "center_world_m": ctr, "radius_m": rad}]


def build_staged_snapshot_resolver(
    scene: Any,
    clip_dir: str | Path,
    reference_path: str | Path,
) -> Callable[[float], Mapping[str, Any] | None] | None:
    """Single canonical Stage-3 / reference snapshot resolver shared by service, cases, and replay_review.

    P0-3 fix: strictly indexes source object arrays by `int(obj["source_index"])`, checks `obj["id"]`
    against `initial_only_objects`, and handles `object_valid is None` identically to `review_triptych.py`.
    """
    from scipy.spatial.transform import Rotation

    from core.sim.common import arrays as load_npz_arrays, load_clip
    from core.sim.model import set_free

    rm = getattr(scene, "m", None)
    b = getattr(scene, "b", None)
    t_arr = getattr(scene, "t", None)
    if rm is None or b is None or t_arr is None or len(t_arr) == 0:
        return None
    try:
        meta, source = load_clip(Path(clip_dir).resolve())
        ref_arr = load_npz_arrays(Path(reference_path).resolve())
    except Exception:
        return None

    rd_staged = mujoco.MjData(rm)
    int_sz = int(mujoco.mj_stateSize(rm, mujoco.mjtState.mjSTATE_INTEGRATION))
    initial_only = {str(x) for x in meta.get("initial_only_objects", ())}
    obj_initial = source.get("object_initial_pose")
    obj_poses = source.get("object_pose")
    obj_valid = source.get("object_valid")
    scene_t = np.asarray(t_arr, dtype=np.float64)
    _, pj_pos, pj_qadrs = resolve_staged_passive_joint_tracks(
        rm,
        source,
        expected_names=getattr(b, "monitored", None),
        controlled_joint_ids=set(int(j) for j in getattr(b, "jids", ())),
        scene_t=scene_t,
        coupling_contract=getattr(scene, "coupling_contract", None),
        coupling_arrays=getattr(scene, "coupling_arrays", None),
    )

    def _resolve_staged(t_s: float) -> Mapping[str, Any] | None:
        ri = int(np.argmin(np.abs(scene_t - float(t_s))))
        mujoco.mj_resetData(rm, rd_staged)
        for hi, h in enumerate(b.hands):
            hp = ref_arr["root_pose"][ri, hi]
            if _is_valid_se3(hp):
                if h.get("free_id") is not None:
                    set_free(rm, rd_staged, h["free_id"], hp)
                mid = h.get("mocap_id")
                if mid is not None and int(mid) >= 0:
                    rd_staged.mocap_pos[int(mid)] = np.asarray(hp[:3, 3], dtype=np.float64)
                    q_xyzw = Rotation.from_matrix(np.asarray(hp[:3, :3], dtype=np.float64)).as_quat()
                    rd_staged.mocap_quat[int(mid)] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        qc = ref_arr["q_command"][ri]
        if np.isfinite(qc).all():
            rd_staged.qpos[b.qadr] = qc
            if len(b.aids) == len(qc) and int(rm.nu) > 0:
                rd_staged.ctrl[b.aids] = qc
        for oi, obj in enumerate(b.objects):
            fid = obj.get("free_id")
            if fid is None:
                continue
            oid = str(obj.get("id") if obj.get("id") is not None else (obj.get("name") or ""))
            sidx = int(obj["source_index"]) if obj.get("source_index") is not None else int(oi)
            use_init = oid in initial_only
            pose = None
            if (
                not use_init
                and obj_poses is not None
                and ri < len(obj_poses)
                and sidx < obj_poses.shape[1]
                and (obj_valid is None or (ri < len(obj_valid) and sidx < obj_valid.shape[1] and bool(obj_valid[ri, sidx])))
            ):
                pose = obj_poses[ri, sidx]
            elif obj_initial is not None and sidx < len(obj_initial):
                pose = obj_initial[sidx]
            if pose is not None and _is_valid_se3(pose):
                set_free(rm, rd_staged, fid, pose)
        if pj_qadrs:
            apply_reference_passive_joints(rm, rd_staged, pj_qadrs, pj_pos[ri])
        rd_staged.time = float(scene_t[ri])
        mujoco.mj_forward(rm, rd_staged)
        state_vec = np.zeros((int_sz,), dtype=np.float64)
        mujoco.mj_getState(rm, rd_staged, state_vec, int(mujoco.mjtState.mjSTATE_INTEGRATION))
        return {
            "time_s": float(scene_t[ri]),
            "integration_state": state_vec,
            "qpos": rd_staged.qpos.copy(),
            "qvel": rd_staged.qvel.copy(),
            "ctrl": np.array(rd_staged.ctrl, dtype=np.float64, copy=True) if int(rm.nu) > 0 else np.zeros((0,), dtype=np.float64),
        }

    return _resolve_staged


def render_free_camera_tile(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    lookat: Sequence[float],
    distance: float,
    azimuth: float,
    elevation: float,
    out_wh: tuple[int, int] = DEFAULT_CLOSEUP_TILE_WH,
    scene_option: mujoco.MjvOption | None = None,
    headlight_gain: float | None = DEFAULT_CLOSEUP_HEADLIGHT_GAIN,
    brightness_gain: float | None = DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
) -> Image.Image:
    """Shared free-camera single tile renderer with consistent lighting & guaranteed `model.vis` restoration."""
    w, h = max(32, int(out_wh[0])), max(32, int(out_wh[1]))
    orig_ow = int(model.vis.global_.offwidth)
    orig_oh = int(model.vis.global_.offheight)
    orig_amb = np.array(model.vis.headlight.ambient, dtype=np.float32, copy=True)
    orig_dif = np.array(model.vis.headlight.diffuse, dtype=np.float32, copy=True)
    orig_spec = np.array(model.vis.headlight.specular, dtype=np.float32, copy=True)

    try:
        model.vis.global_.offwidth = max(orig_ow, w)
        model.vis.global_.offheight = max(orig_oh, h)
        if headlight_gain is not None:
            hg = float(headlight_gain)
            if math.isfinite(hg) and hg > 0.0:
                model.vis.headlight.ambient[:] = np.clip(orig_amb * hg, 0.0, 1.0)
                model.vis.headlight.diffuse[:] = np.clip(orig_dif * hg, 0.0, 1.0)
                model.vis.headlight.specular[:] = np.clip(orig_spec * hg, 0.0, 1.0)
        opt = scene_option
        if opt is None:
            opt = mujoco.MjvOption()
            mujoco.mjv_defaultOption(opt)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        cam.lookat[:] = np.asarray(lookat, dtype=np.float64).reshape(3)
        cam.distance = max(0.05, float(distance))
        cam.azimuth = float(azimuth)
        cam.elevation = float(elevation)
        renderer = mujoco.Renderer(model, height=h, width=w)
        try:
            renderer.update_scene(data, camera=cam, scene_option=opt)
            rgb = np.array(renderer.render(), dtype=np.uint8, copy=True)
        finally:
            renderer.close()
    finally:
        model.vis.global_.offwidth = orig_ow
        model.vis.global_.offheight = orig_oh
        model.vis.headlight.ambient[:] = orig_amb
        model.vis.headlight.diffuse[:] = orig_dif
        model.vis.headlight.specular[:] = orig_spec

    if brightness_gain is not None:
        bg = float(brightness_gain)
        if math.isfinite(bg) and bg > 0.0:
            rgb = np.clip(np.round(rgb.astype(np.float32) * bg), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def draw_status_placeholder_tile(
    width: int,
    height: int,
    *,
    time_s: float,
    status_tag: str,
    detail: str = "",
) -> Image.Image:
    """Render an explicit, honest status tile (e.g. MISSING_CAMERA, CAMERA_TIME_DESYNC, RGB_DECODE_FAILED)."""
    w, h = max(32, int(width)), max(32, int(height))
    im = Image.new("RGB", (w, h), (30, 26, 32))
    draw = ImageDraw.Draw(im)
    draw.rectangle([3, 3, w - 4, h - 4], outline=(215, 130, 80), width=2)
    font = ImageFont.load_default()
    draw.text((10, max(10, h // 2 - 18)), str(status_tag), fill=(250, 195, 110), font=font)
    if detail:
        draw.text((10, max(24, h // 2)), str(detail)[:48], fill=(215, 220, 232), font=font)
    draw.text((10, max(38, h // 2 + 16)), f"t_ref={float(time_s):.3f}s", fill=(180, 190, 208), font=font)
    return im


def render_camera_matched_sim_crop(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    T_world_camera: np.ndarray,
    K_native: np.ndarray,
    native_wh: tuple[int, int],
    norm_box: Sequence[float],
    out_wh: tuple[int, int] = DEFAULT_CLOSEUP_TILE_WH,
    max_render_dim: int = MAX_RENDER_DIM,
    scene_option: mujoco.MjvOption | None = None,
    collision: bool = False,
    extra_geom_fn: Callable[[mujoco.Renderer], None] | None = None,
    headlight_gain: float | None = None,
    brightness_gain: float | None = None,
) -> dict[str, Any]:
    """Render camera-matched MuJoCo frame and extract exact floating-point normalized ROI `[nx0, ny0, nx1, ny1]`.

    P1-1 fix: passes exact floating-point `(fx0, fy0, fx1, fy1)` to `Image.resize(..., box=...)`
    eliminating 1–2.5 px integer crop quantization drift under `max_render_dim` clamping.
    """
    sim_w, sim_h = compute_clamped_render_size(native_wh, max_render_dim=max_render_dim)
    K_arr = np.asarray(K_native, dtype=np.float64).reshape(3, 3)
    T_wc = np.asarray(T_world_camera, dtype=np.float64).reshape(4, 4)
    inner_box, focal_px, affine_mat = _source_projection(K_arr, native_wh, (sim_w, sim_h))
    offset_xy = ((sim_w - inner_box[0]) // 2, (sim_h - inner_box[1]) // 2)

    orig_offw = int(model.vis.global_.offwidth)
    orig_offh = int(model.vis.global_.offheight)
    orig_amb = np.array(model.vis.headlight.ambient, dtype=np.float32, copy=True)
    orig_dif = np.array(model.vis.headlight.diffuse, dtype=np.float32, copy=True)
    orig_spec = np.array(model.vis.headlight.specular, dtype=np.float32, copy=True)

    try:
        model.vis.global_.offwidth = max(orig_offw, sim_w)
        model.vis.global_.offheight = max(orig_offh, sim_h)
        if headlight_gain is not None:
            hg = float(headlight_gain)
            if math.isfinite(hg) and hg > 0.0:
                model.vis.headlight.ambient[:] = np.clip(orig_amb * hg, 0.0, 1.0)
                model.vis.headlight.diffuse[:] = np.clip(orig_dif * hg, 0.0, 1.0)
                model.vis.headlight.specular[:] = np.clip(orig_spec * hg, 0.0, 1.0)

        opt = scene_option
        if opt is None:
            opt = mujoco.MjvOption()
            mujoco.mjv_defaultOption(opt)
            if collision:
                opt.geomgroup[:] = 1
                opt.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTPOINT)] = 1
                opt.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)] = 1

        renderer = mujoco.Renderer(model, height=sim_h, width=sim_w)
        try:
            renderer.update_scene(data, scene_option=opt)
            for gl in renderer.scene.camera:
                gl.pos[:] = T_wc[:3, 3]
                gl.forward[:] = T_wc[:3, 2]
                gl.up[:] = -T_wc[:3, 1]
                gl.orthographic = 0
                gl.frustum_center = 0
                near = float(gl.frustum_near)
                gl.frustum_top = near * float(sim_h) / (2.0 * float(focal_px))
                gl.frustum_bottom = -gl.frustum_top
            if extra_geom_fn is not None:
                extra_geom_fn(renderer)
            raw_px = renderer.render()
        finally:
            renderer.close()
    finally:
        model.vis.global_.offwidth = orig_offw
        model.vis.global_.offheight = orig_offh
        model.vis.headlight.ambient[:] = orig_amb
        model.vis.headlight.diffuse[:] = orig_dif
        model.vis.headlight.specular[:] = orig_spec

    warped = Image.fromarray(raw_px).transform(
        inner_box, Image.Transform.AFFINE, affine_mat, Image.Resampling.BILINEAR
    )
    if inner_box == (sim_w, sim_h) and offset_xy == (0, 0):
        full_im = warped
    else:
        full_im = Image.new("RGB", (sim_w, sim_h), (0, 0, 0))
        full_im.paste(warped, offset_xy)

    if brightness_gain is not None:
        bg = float(brightness_gain)
        if math.isfinite(bg) and bg > 0.0:
            arr = np.clip(np.round(np.asarray(full_im, dtype=np.float32) * bg), 0, 255).astype(np.uint8)
            full_im = Image.fromarray(arr)

    fx0, fy0, fx1, fy1 = map_norm_box_to_panel_float(
        norm_box, inner_box=inner_box, offset_xy=offset_xy, panel_wh=(sim_w, sim_h)
    )
    out_w, out_h = max(32, int(out_wh[0])), max(32, int(out_wh[1]))
    cropped = full_im.resize((out_w, out_h), Image.Resampling.LANCZOS, box=(fx0, fy0, fx1, fy1))
    return {
        "image": cropped,
        "render_wh": [sim_w, sim_h],
        "render_crop_xyxy_float": [round(fx0, 4), round(fy0, 4), round(fx1, 4), round(fy1, 4)],
        "inner_box": [int(inner_box[0]), int(inner_box[1])],
        "offset_xy": [int(offset_xy[0]), int(offset_xy[1])],
    }


def build_closeup_provenance_record(
    *,
    ref_time_s: float,
    source_frame: int | None,
    source_pts_s: float | None,
    crop_box_xyxy: Sequence[int] | None,
    norm_box: Sequence[float] | None,
    native_wh: Sequence[int] | None,
    is_native_rgb: bool,
    rgb_status: str,
    camera_status: str,
    camera_time_error_s: float | None,
    entity: str,
    focus_label: str,
    reason: str = "keyframe",
    K_crop: np.ndarray | None = None,
    image_sha256: str | None = None,
    version: str = CLOSEUP_RENDER_VERSION,
) -> dict[str, Any]:
    """Build canonical provenance record linking a rendered close-up panel to exact source frame & ROI."""
    core_payload: dict[str, Any] = {
        "schema": CLOSEUP_PROVENANCE_SCHEMA,
        "closeup_schema_version": str(version),
        "ref_time_s": round(float(ref_time_s), 6),
        "source_frame": int(source_frame) if source_frame is not None else None,
        "source_pts_s": round(float(source_pts_s), 6) if source_pts_s is not None else None,
        "crop_box_xyxy": [int(v) for v in crop_box_xyxy] if crop_box_xyxy is not None else None,
        "norm_box": [round(float(v), 6) for v in norm_box] if norm_box is not None else None,
        "native_wh": [int(v) for v in native_wh] if native_wh is not None else None,
        "is_native_rgb": bool(is_native_rgb),
        "rgb_status": str(rgb_status),
        "camera_status": str(camera_status),
        "camera_time_error_s": round(float(camera_time_error_s), 6) if camera_time_error_s is not None else None,
        "entity": str(entity),
        "focus_label": str(focus_label),
        "reason": str(reason),
        "image_sha256": str(image_sha256) if image_sha256 else None,
    }
    if K_crop is not None:
        arr = np.asarray(K_crop, dtype=np.float64).reshape(3, 3)
        core_payload["K_crop"] = [[round(float(v), 4) for v in row] for row in arr]
    core_payload["evidence_digest"] = _canonical_sha256(core_payload)
    return {
        "version": str(version),
        **core_payload,
    }


def finalize_closeup_provenance(
    record: Mapping[str, Any],
    *,
    image_sha256: str,
    image_rel_path: str | None = None,
) -> dict[str, Any]:
    """Attach final image SHA-256 (and optional rel path) and recompute cryptographic `evidence_digest`."""
    out = dict(record)
    version = str(out.get("version") or out.get("closeup_schema_version") or CLOSEUP_RENDER_VERSION)
    out["image_sha256"] = str(image_sha256)
    if image_rel_path is not None:
        out["image_rel_path"] = str(image_rel_path)
    digest_body = {k: v for k, v in out.items() if k not in ("version", "evidence_digest")}
    out["evidence_digest"] = _canonical_sha256(digest_body)
    out["version"] = version
    return out


def verify_closeup_provenance_record(record: Mapping[str, Any]) -> bool:
    """Return True iff `record["evidence_digest"]` matches canonical SHA-256 of its fields."""
    if not isinstance(record, Mapping):
        return False
    expected = str(record.get("evidence_digest") or "").strip().lower()
    if len(expected) != 64:
        return False
    digest_body = {k: v for k, v in record.items() if k not in ("version", "evidence_digest")}
    return _canonical_sha256(digest_body) == expected


def camera_azimuth_deg_from_pose(T_world_camera: np.ndarray | None, target_world: np.ndarray) -> float:
    if T_world_camera is None:
        return 90.0
    vec = np.asarray(T_world_camera[:3, 3], dtype=np.float64) - np.asarray(target_world, dtype=np.float64).reshape(3)
    if float(np.linalg.norm(vec[:2])) < 1e-6:
        return 90.0
    return float(math.degrees(math.atan2(vec[1], vec[0])))


__all__ = [
    "BIMANUAL_SEPARATION_MIN_M",
    "CLOSEUP_PROVENANCE_SCHEMA",
    "CLOSEUP_RENDER_VERSION",
    "DEFAULT_CAMERA_TRACK_TOL_S",
    "DEFAULT_CLOSEUP_BRIGHTNESS_GAIN",
    "DEFAULT_CLOSEUP_HEADLIGHT_GAIN",
    "DEFAULT_CLOSEUP_TILE_WH",
    "DEFAULT_COMMAND_SPIKE_FLOOR_RAD",
    "DEFAULT_COMMAND_SPIKE_RATIO",
    "DEFAULT_EVENT_DEDUP_S",
    "DEFAULT_INTERACTIVE_MAX_RENDER_DIM",
    "DEFAULT_ROI_MAX_RADIUS_M",
    "DEFAULT_ROI_MIN_CROP_PX",
    "DEFAULT_ROI_MIN_RADIUS_M",
    "DEFAULT_WRIST_DRIFT_MIN_M",
    "MAX_RENDER_DIM",
    "MIN_RENDER_DIM",
    "build_closeup_provenance_record",
    "build_staged_snapshot_resolver",
    "camera_azimuth_deg_from_pose",
    "compute_aligned_roi_crop_box",
    "compute_clamped_render_size",
    "decode_native_rgb_frame",
    "draw_status_placeholder_tile",
    "estimate_anchor_focus_3d",
    "finalize_closeup_provenance",
    "lookup_camera_frame",
    "map_norm_box_to_panel",
    "map_norm_box_to_panel_float",
    "probe_video_native_size",
    "project_world_points_to_image",
    "render_camera_matched_sim_crop",
    "render_free_camera_tile",
    "rescale_intrinsics_for_crop_and_resize",
    "rescale_intrinsics_for_resize",
    "resolve_bimanual_focus_targets",
    "verify_closeup_provenance_record",
]
