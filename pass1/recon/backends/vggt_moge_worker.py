#!/usr/bin/env python3
"""Isolated GPU subprocess worker for Stage A monocular scene geometry (VGGT-1B + MoGe-2).

Runs inside the configured scene-geometry Python environment (``deployment['recon']['scene_geom_python']``).
Outputs:
  - ``depth_maps.npz`` (`depth_m` float32 (N, H, W) metric-scale depth aligned via MoGe-2)
  - ``camera_poses.npz`` (`T_world_camera` (N, 4, 4) float64, `K` (3, 3) float64)
  - ``frame0_normal.npy`` ((H, W, 3) float32 surface normals from MoGe-2 for tabletop RANSAC)
  - ``SCENE_GEOM_RAW.json``
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(x) for x in obj)
    return False


def _load_optional_camera_k(camera_meta: str | None) -> np.ndarray | None:
    if not camera_meta:
        return None
    p = Path(camera_meta)
    if not p.is_file():
        return None
    raw_txt = p.read_text(encoding="utf-8")
    doc = None
    if p.suffix.lower() in (".yml", ".yaml"):
        try:
            import yaml

            doc = yaml.safe_load(raw_txt)
        except ImportError:
            import re

            parsed = {}
            cur_sec = None
            for line in raw_txt.splitlines():
                sec_m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*$", line)
                if sec_m:
                    cur_sec = sec_m.group(1).lower()
                    continue
                if cur_sec is not None and cur_sec not in ("color", "rgb"):
                    continue
                m = re.match(r"^\s*(fx|fy|ppx|ppy|cx|cy)\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", line)
                if m:
                    parsed[m.group(1)] = float(m.group(2))
            doc = parsed if parsed else None
    else:
        doc = json.loads(raw_txt)
    if not isinstance(doc, dict):
        return None

    k = doc.get("K")
    if k is None:
        k = doc.get("intrinsics")
    if k is None and isinstance(doc.get("camera_matrix"), dict):
        k = doc["camera_matrix"].get("matrix_3x3")
    if k is None:
        c = doc.get("color") if isinstance(doc.get("color"), dict) else doc
        if isinstance(c, dict) and "fx" in c and "fy" in c:
            raw_fx = c["fx"]
            raw_fy = c["fy"]
            ppx = c.get("ppx", c.get("cx"))
            ppy = c.get("ppy", c.get("cy"))
            if (
                ppx is not None
                and ppy is not None
                and not any(isinstance(v, bool) for v in (raw_fx, raw_fy, ppx, ppy))
            ):
                k = [[float(raw_fx), 0.0, float(ppx)], [0.0, float(raw_fy), float(ppy)], [0.0, 0.0, 1.0]]
    if k is None or _contains_bool(k):
        return None
    arr = np.asarray(k, dtype=np.float64)
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return None
    if float(arr[0, 0]) <= 0.0 or float(arr[1, 1]) <= 0.0:
        return None
    if abs(float(arr[2, 0])) > 1e-6 or abs(float(arr[2, 1])) > 1e-6 or abs(float(arr[2, 2]) - 1.0) > 1e-3:
        return None
    return arr


def _run_moge2_metric_depth(frame_paths: list[Path], device: str, sample_stride: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run microsoft/moge-2-vitl-normal to obtain metric depth maps, intrinsics K, and frame-0 normals."""
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal").to(device).eval()
    first = np.asarray(Image.open(frame_paths[0]).convert("RGB"), dtype=np.uint8)
    h, w = first.shape[:2]

    n = len(frame_paths)
    sample_ids = list(range(0, n, max(1, sample_stride)))
    if sample_ids[-1] != n - 1:
        sample_ids.append(n - 1)

    sampled_depths: list[np.ndarray] = []
    K_out: np.ndarray | None = None
    normal0: np.ndarray | None = None

    with torch.no_grad():
        for idx_pos, fi in enumerate(sample_ids):
            rgb = np.asarray(Image.open(frame_paths[fi]).convert("RGB"), dtype=np.float32) / 255.0
            inp = torch.from_numpy(rgb).permute(2, 0, 1).to(device)
            out = model.infer(inp)
            d = out["depth"].detach().cpu().numpy().astype(np.float32)
            mask = out["mask"].detach().cpu().numpy().astype(bool) if "mask" in out else np.isfinite(d)
            d = np.where(mask & np.isfinite(d) & (d > 0.05) & (d < 8.0), d, 0.0).astype(np.float32)
            if d.shape != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
            sampled_depths.append(d)
            if idx_pos == 0:
                if "intrinsics" in out:
                    k_norm = out["intrinsics"].detach().cpu().numpy().astype(np.float64)
                    # MoGe intrinsics are normalized to [0, 1] image coords
                    K_out = np.array(
                        [
                            [k_norm[0, 0] * w, 0.0, k_norm[0, 2] * w],
                            [0.0, k_norm[1, 1] * h, k_norm[1, 2] * h],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float64,
                    )
                if "normal" in out:
                    nrm = out["normal"].detach().cpu().numpy().astype(np.float32)
                    if nrm.shape[:2] != (h, w):
                        nrm = cv2.resize(nrm, (w, h), interpolation=cv2.INTER_LINEAR)
                    normal0 = nrm

    del model
    torch.cuda.empty_cache()

    if len(sample_ids) == n:
        depth_stack = np.stack(sampled_depths, axis=0)
    else:
        # Linear temporal interpolation between sampled MoGe-2 depth keyframes
        depth_stack = np.zeros((n, h, w), dtype=np.float32)
        for k_i in range(len(sample_ids) - 1):
            a, b = sample_ids[k_i], sample_ids[k_i + 1]
            da, db = sampled_depths[k_i], sampled_depths[k_i + 1]
            for f in range(a, b + 1):
                alpha = float(f - a) / float(max(1, b - a))
                depth_stack[f] = (1.0 - alpha) * da + alpha * db

    if K_out is None:
        fl = 0.9 * max(w, h)
        K_out = np.array([[fl, 0.0, w * 0.5], [0.0, fl, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    if normal0 is None:
        normal0 = np.zeros((h, w, 3), dtype=np.float32)
    return depth_stack, K_out, normal0


def _run_vggt_camera_poses(
    frame_paths: list[Path],
    moge_depth_stack: np.ndarray,
    device: str,
    max_vggt_keyframes: int = 16,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run facebook/VGGT-1B on subsampled keyframes to recover multi-frame camera motion, scaled to MoGe-2."""
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    n = len(frame_paths)
    kf_idx = np.unique(np.linspace(0, n - 1, min(n, max_vggt_keyframes), dtype=int)).tolist()
    kf_paths = [str(frame_paths[i]) for i in kf_idx]

    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    imgs = load_and_preprocess_images(kf_paths).to(device)  # (S, 3, H', W')
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        preds = model(imgs.unsqueeze(0))

    extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], imgs.shape[-2:])
    # extri: (1, S, 3, 4) world-to-camera [R|t] in VGGT convention
    ext_np = extri[0].detach().cpu().float().numpy()
    vggt_depth = preds["depth"][0, :, :, :, 0].detach().cpu().float().numpy()  # (S, H', W')

    del model, preds, imgs
    torch.cuda.empty_cache()

    # Align VGGT scale to MoGe-2 metric depth using frame-0 median positive depth ratio
    vd0 = vggt_depth[0]
    md0 = moge_depth_stack[kf_idx[0]]
    vd0_rs = cv2.resize(vd0, (md0.shape[1], md0.shape[0]), interpolation=cv2.INTER_LINEAR)
    valid = (vd0_rs > 1e-3) & (md0 > 0.05) & (md0 < 5.0)
    scale = float(np.median(md0[valid] / vd0_rs[valid])) if int(np.sum(valid)) >= 100 else 1.0
    scale = float(np.clip(scale, 0.05, 50.0))

    # Convert VGGT world-to-camera (3x4) to camera-to-world (T_world_camera 4x4) with metric scale
    T_wc_kf = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], len(kf_idx), axis=0)
    for i in range(len(kf_idx)):
        R_cw = ext_np[i, :3, :3].astype(np.float64)
        t_cw = ext_np[i, :3, 3].astype(np.float64) * scale
        R_wc = R_cw.T
        t_wc = -(R_wc @ t_cw)
        T_wc_kf[i, :3, :3] = R_wc
        T_wc_kf[i, :3, 3] = t_wc

    # Interpolate SE(3) poses across all frames cleanly via SLERP + linear translation
    from scipy.spatial.transform import Rotation, Slerp

    if len(kf_idx) == 1:
        T_wc_all = np.repeat(T_wc_kf[0:1], n, axis=0)
    else:
        slerp = Slerp(np.asarray(kf_idx, dtype=np.float64), Rotation.from_matrix(T_wc_kf[:, :3, :3]))
        all_t = np.arange(n, dtype=np.float64)
        R_all = slerp(all_t).as_matrix()
        t_all = np.stack(
            [np.interp(all_t, np.asarray(kf_idx, dtype=np.float64), T_wc_kf[:, axis, 3]) for axis in range(3)],
            axis=-1,
        )
        T_wc_all = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
        T_wc_all[:, :3, :3] = R_all
        T_wc_all[:, :3, 3] = t_all
    return T_wc_all, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--camera-meta", default=None)
    ap.add_argument(
        "--moge-stride",
        type=int,
        default=1,
        help="Run MoGe-2 every N frames (default 1 = exact per-frame metric depth; >1 linearly interpolates and blurs moving silhouettes).",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    frames_dir = Path(args.frames_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("*.png"))
    if len(frame_paths) < 2:
        raise ValueError(f"Expected >= 2 frames in {frames_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stride = max(1, int(args.moge_stride))
    depth_stack, K_moge, normal0 = _run_moge2_metric_depth(frame_paths, device=device, sample_stride=stride)

    K_override = _load_optional_camera_k(args.camera_meta)
    K_final = K_override if K_override is not None else K_moge

    T_wc, _ = _run_vggt_camera_poses(frame_paths, depth_stack, device=device)

    np.savez_compressed(out_dir / "depth_maps.npz", depth_m=depth_stack.astype(np.float32))
    np.savez_compressed(out_dir / "camera_poses.npz", T_world_camera=T_wc.astype(np.float64), K=K_final.astype(np.float64))
    np.save(out_dir / "frame0_normal.npy", normal0.astype(np.float32))

    meta = {
        "backend_name": "vggt1b_moge2_vitl_normal",
        "frame_count": len(frame_paths),
        "moge_stride": stride,
        "intrinsics_source": "supplied_camera_meta" if K_override is not None else "moge2_estimated",
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    (out_dir / "SCENE_GEOM_RAW.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
