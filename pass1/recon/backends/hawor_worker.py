#!/usr/bin/env python3
"""Isolated GPU subprocess worker for Stage E 3D hand recovery via HaWoR (MANO 21-point keypoints).

Runs inside the configured HaWoR Python environment (``deployment['recon']['hawor_python']``)
and emits canonical OpenCV camera-frame 21-point hand keypoints:
  - ``hand_sides``: array of strings subset of ["left", "right"]
  - ``hand_keypoints_21_cam``: (N, H, 21, 3) float64 metres in OpenCV camera coordinates (+X right, +Y down, +Z forward)
  - ``hands_valid``: (H, N) bool
  - ``hand_confidence``: (H, N) float64
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _resolve_hawor_root(explicit: str | None) -> Path:
    candidates = [
        explicit,
        os.environ.get("HAWOR_REPO_ROOT"),
    ]
    for c in candidates:
        if c and Path(c).is_dir() and (Path(c) / "hawor").is_dir():
            return Path(c).resolve()
    raise FileNotFoundError(
        f"HaWoR repository root not found; pass --hawor-root or set HAWOR_REPO_ROOT (checked: {candidates})"
    )


def scatter_hawor_window_to_timeline(
    joints_win: np.ndarray,
    valid_win: np.ndarray,
    *,
    start_idx: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter HaWoR's detected sub-window ``[start_idx, start_idx + T)`` onto exact full video frames.

    Frames outside ``[start_idx, start_idx + T)`` keep ``valid=False`` while holding the nearest
    valid keypoint pose (so finite array invariants hold without ever fabricating validity).
    """
    jw = np.asarray(joints_win, dtype=np.float64)
    vw = np.asarray(valid_win, dtype=bool).reshape(-1)
    T = int(jw.shape[0])
    out_kp = np.zeros((int(n_frames), 21, 3), dtype=np.float64)
    out_val = np.zeros((int(n_frames),), dtype=bool)
    if T == 0 or n_frames <= 0:
        return out_kp, out_val

    s = int(start_idx)
    src_lo = max(0, -s)
    dst_lo = max(0, s)
    count = min(T - src_lo, int(n_frames) - dst_lo)
    if count > 0:
        out_kp[dst_lo : dst_lo + count] = jw[src_lo : src_lo + count]
        out_val[dst_lo : dst_lo + count] = vw[src_lo : src_lo + count]
    # Enforce finite array invariant: fill frames OUTSIDE the copied window OR non-finite frames
    # from nearest valid finite frame (or 0.0 if none exist), without clobbering finite in-window frames.
    in_window = np.zeros((int(n_frames),), dtype=bool)
    if count > 0:
        in_window[dst_lo : dst_lo + count] = True
    finite_rows = np.all(np.isfinite(out_kp.reshape(int(n_frames), -1)), axis=1)
    out_val &= finite_rows
    good_idx = np.flatnonzero(out_val)
    if len(good_idx) == 0:
        good_idx = np.flatnonzero(in_window & finite_rows)
    if len(good_idx) > 0:
        for fi in range(int(n_frames)):
            if (not in_window[fi]) or (not finite_rows[fi]):
                nearest = int(good_idx[int(np.argmin(np.abs(good_idx - fi)))])
                out_kp[fi] = out_kp[nearest]
    else:
        out_kp[:] = 0.0
    return out_kp, out_val


def filter_physically_in_front_of_camera(
    joints_win: np.ndarray,
    valid_win: np.ndarray,
    *,
    min_wrist_depth_m: float = 0.12,
    max_wrist_depth_m: float = 4.0,
) -> np.ndarray:
    """Reject HaWoR zero-translation ghost tracks sitting inside/behind the camera lens (first-principles optics)."""
    jw = np.asarray(joints_win, dtype=np.float64)
    vw = np.asarray(valid_win, dtype=bool).reshape(-1)
    if jw.shape[0] == 0:
        return vw
    z_wrist = jw[:, 0, 2]
    finite_all = np.all(np.isfinite(jw.reshape(jw.shape[0], -1)), axis=1)
    all_in_front = np.all(jw[:, :, 2] > 0.0, axis=1)
    return vw & finite_all & all_in_front & (z_wrist >= float(min_wrist_depth_m)) & (z_wrist <= float(max_wrist_depth_m))


def _tensor_to_bool_1d(val: object) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    return np.asarray(val, dtype=bool).reshape(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Source MP4 video path.")
    ap.add_argument("--frames-dir", required=True, help="Directory of extracted RGB frames (for exact frame count).")
    ap.add_argument("--out-dir", required=True, help="Output directory for hawor_hands.npz.")
    ap.add_argument("--focal", type=float, default=600.0, help="Camera focal length in pixels.")
    ap.add_argument("--sides", default=None, help="Optional comma-separated sides (e.g. 'right' or 'left,right').")
    ap.add_argument("--hawor-root", default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    hawor_dir = _resolve_hawor_root(args.hawor_root)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_dir = Path(args.frames_dir).resolve()
    n_frames = len(sorted(frames_dir.glob("*.jpg")) or sorted(frames_dir.glob("*.png")))
    if n_frames < 2:
        raise ValueError(f"Expected >= 2 frames in {frames_dir}, got {n_frames}")

    old_cwd = os.getcwd()
    os.chdir(str(hawor_dir))
    if str(hawor_dir) not in sys.path:
        sys.path.insert(0, str(hawor_dir))
    try:
        import torch
        from scripts.scripts_test_video.detect_track_video import detect_track_video
        from scripts.scripts_test_video.hawor_video import hawor_infiller, hawor_motion_estimation
        from hawor.utils.process import run_mano, run_mano_left

        hw_args = SimpleNamespace(
            img_focal=float(args.focal),
            video_path=str(Path(args.video).resolve()),
            input_type="file",
            checkpoint="./weights/hawor/checkpoints/hawor.ckpt",
            infiller_weight="./weights/hawor/checkpoints/infiller.pt",
            vis_mode="cam",
            static_camera=True,
        )
        start_idx, end_idx, seq_folder, _imgfiles = detect_track_video(hw_args)
        frame_chunks_all, img_focal_used = hawor_motion_estimation(hw_args, start_idx, end_idx, seq_folder)
        pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller(
            hw_args, start_idx, end_idx, frame_chunks_all, True
        )
        T = int(pred_trans.shape[1])
        # HaWoR's run_mano / run_mano_left already emit 21-point hand joints in OpenCV camera coordinates
        # (+X right, +Y down, +Z forward), empirically verified against DexYCB calibrated GT (<25mm raw MPJPE).
        pred_r = run_mano(pred_trans[1:2, :T], pred_rot[1:2, :T], pred_hand_pose[1:2, :T], betas=pred_betas[1:2, :T])
        pred_l = run_mano_left(pred_trans[0:1, :T], pred_rot[0:1, :T], pred_hand_pose[0:1, :T], betas=pred_betas[0:1, :T])

        right_win = pred_r["joints"][0].detach().cpu().numpy().astype(np.float64)
        left_win = pred_l["joints"][0].detach().cpu().numpy().astype(np.float64)
        left_val_win = filter_physically_in_front_of_camera(left_win, _tensor_to_bool_1d(pred_valid[0, :T]))
        right_val_win = filter_physically_in_front_of_camera(right_win, _tensor_to_bool_1d(pred_valid[1, :T]))
    finally:
        os.chdir(old_cwd)

    left_cam, left_valid = scatter_hawor_window_to_timeline(
        left_win, left_val_win, start_idx=int(start_idx), n_frames=n_frames
    )
    right_cam, right_valid = scatter_hawor_window_to_timeline(
        right_win, right_val_win, start_idx=int(start_idx), n_frames=n_frames
    )

    # Decide active participating hands (strictly validate explicit --sides if provided)
    if args.sides is not None:
        raw_tokens = [s.strip().lower() for s in args.sides.split(",") if s.strip()]
        invalid_tokens = [s for s in raw_tokens if s not in ("left", "right")]
        if not raw_tokens or invalid_tokens or len(set(raw_tokens)) != len(raw_tokens):
            raise ValueError(f"Invalid --sides value {args.sides!r}: expected unique non-empty subset of 'left','right'")
        req_sides = raw_tokens
    else:
        req_sides = []
        if int(np.sum(right_valid)) >= max(2, int(0.05 * n_frames)):
            req_sides.append("right")
        if int(np.sum(left_valid)) >= max(2, int(0.05 * n_frames)):
            req_sides.append("left")
        if not req_sides:
            req_sides = ["right" if int(np.sum(right_valid)) >= int(np.sum(left_valid)) else "left"]

    kp_list = []
    val_list = []
    for s in req_sides:
        if s == "left":
            kp_list.append(left_cam)
            val_list.append(left_valid)
        else:
            kp_list.append(right_cam)
            val_list.append(right_valid)

    kp_stack = np.stack(kp_list, axis=1)  # (N, H, 21, 3)
    val_stack = np.stack(val_list, axis=0)  # (H, N)
    conf_stack = np.where(val_stack, 1.0, 0.0).astype(np.float64)

    out_npz = out_dir / "hawor_hands.npz"
    np.savez_compressed(
        out_npz,
        hand_sides=np.asarray(req_sides),
        hand_keypoints_21_cam=kp_stack,
        hands_valid=val_stack,
        hand_confidence=conf_stack,
        img_focal=np.array(float(img_focal_used)),
    )
    info = {
        "out_npz": str(out_npz),
        "hand_sides": req_sides,
        "n_frames": n_frames,
        "valid_counts": {s: int(np.sum(val_stack[i])) for i, s in enumerate(req_sides)},
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
