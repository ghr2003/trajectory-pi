#!/usr/bin/env python3
"""Isolated GPU subprocess worker for Stage B SAM3 video object segmentation & temporal propagation.

Runs inside the configured SAM3 Python environment (``deployment['recon']['sam3_python']``),
loading the SAM3 video predictor ONCE across all requested objects & optional articulated parts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def _resolve_sam3_pkg_dir(explicit: str | None = None) -> str | None:
    for cand in (explicit, os.environ.get("SAM3_PKG_DIR")):
        if cand and Path(cand).is_dir():
            return str(Path(cand).resolve())
    return None


def _highest_score_mask(outputs: dict) -> np.ndarray | None:
    obj_ids = outputs.get("out_obj_ids")
    probs = outputs.get("out_probs")
    masks = outputs.get("out_binary_masks")
    if obj_ids is None or len(obj_ids) == 0:
        return None
    best_idx = int(np.argmax(probs))
    return np.asarray(masks[best_idx], dtype=bool)


def _fallback_seed_frames(total: int) -> list[int]:
    """Symmetric interior and terminal probe keyframes for objects/parts occluded or closed at frame 0."""
    cands: list[int] = []
    if int(total) < 4:
        return cands
    for cf in (total // 2, (3 * total) // 4, total - 1, total // 4):
        if 0 < cf < total and cf not in cands:
            cands.append(cf)
    return cands


def _segment_single_prompt(
    predictor,
    *,
    video_path: str,
    n_frames: int,
    h: int,
    w: int,
    seed_frame: int,
    text: str | None,
    point_uv: list[float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    resp = predictor.handle_request(request=dict(type="start_session", resource_path=video_path))
    sid = resp["session_id"]
    try:
        req: dict = dict(
            type="add_prompt",
            session_id=sid,
            frame_index=int(seed_frame),
            obj_id=1,
        )
        if text and not text.startswith("foreground_object_"):
            req["text"] = str(text)
        elif point_uv is not None and len(point_uv) == 2:
            rel_pt = [[float(point_uv[0]) / float(w), float(point_uv[1]) / float(h)]]
            req["points"] = torch.tensor(rel_pt, dtype=torch.float32)
            req["point_labels"] = torch.tensor([1], dtype=torch.int32)
        else:
            req["text"] = str(text or "object")

        predictor.handle_request(request=req)

        def _consume_stream(req_payload: dict) -> tuple[np.ndarray, np.ndarray]:
            m_out = np.zeros((n_frames, h, w), dtype=bool)
            o_out = np.zeros(n_frames, dtype=bool)
            for step_resp in predictor.handle_stream_request(request=req_payload):
                fi = int(step_resp["frame_index"])
                if 0 <= fi < n_frames:
                    m = _highest_score_mask(step_resp["outputs"])
                    if m is not None:
                        if m.shape != (h, w):
                            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        m_out[fi] = m
                        o_out[fi] = bool(int(m.sum()) >= 30)
            return m_out, o_out

        base_prop = dict(type="propagate_in_video", session_id=sid)
        if int(seed_frame) > 0:
            try:
                masks, obs = _consume_stream({**base_prop, "propagation_direction": "both"})
            except (TypeError, KeyError, ValueError, RuntimeError):
                masks, obs = _consume_stream(base_prop)
        else:
            masks, obs = _consume_stream(base_prop)
        return masks, obs
    finally:
        predictor.handle_request(request=dict(type="close_session", session_id=sid))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--prompts-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sam3-root", default=None)
    ap.add_argument("--sam3-checkpoint", default=os.environ.get("SAM3_CHECKPOINT") or None)
    args = ap.parse_args()

    t0 = time.monotonic()
    sam3_dir = _resolve_sam3_pkg_dir(args.sam3_root)
    if sam3_dir and sam3_dir not in sys.path:
        sys.path.insert(0, sam3_dir)

    frames_dir = Path(args.frames_dir).resolve()
    frame_paths = sorted(frames_dir.glob("*.jpg")) or sorted(frames_dir.glob("*.png"))
    n_frames = len(frame_paths)
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Failed to read {frame_paths[0]}")
    h, w = first.shape[:2]

    prompts_doc = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from sam3.model_builder import build_sam3_video_predictor

    if args.sam3_checkpoint:
        ckpt_p = Path(args.sam3_checkpoint).resolve()
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Explicit --sam3-checkpoint does not exist: {ckpt_p}")
        predictor = build_sam3_video_predictor(checkpoint_path=str(ckpt_p))
    else:
        predictor = build_sam3_video_predictor()
    results = []
    try:
        for obj in prompts_doc.get("objects") or []:
            eid = str(obj["entity_id"])
            seed_f = int(obj.get("seed_frame") or 0)
            masks, obs = _segment_single_prompt(
                predictor,
                video_path=str(Path(args.video).resolve()),
                n_frames=n_frames,
                h=h,
                w=w,
                seed_frame=seed_f,
                text=obj.get("description"),
                point_uv=obj.get("point_uv"),
            )
            # If text prompt missed frame 0 (e.g. initial occlusion or closed articulated state),
            # probe symmetric interior & terminal keyframes bidirectionally and take best coverage.
            if int(np.sum(obs)) == 0 and seed_f == 0 and n_frames >= 4 and obj.get("description") and not str(obj.get("description")).startswith("foreground_object_"):
                for fb_f in _fallback_seed_frames(n_frames):
                    masks, obs = _segment_single_prompt(
                        predictor,
                        video_path=str(Path(args.video).resolve()),
                        n_frames=n_frames,
                        h=h,
                        w=w,
                        seed_frame=fb_f,
                        text=obj.get("description"),
                        point_uv=None,
                    )
                    if int(np.sum(obs)) > 0:
                        break
            mask_npz = out_dir / f"mask_{eid}.npz"
            np.savez_compressed(mask_npz, masks=masks, observed_mask=obs)

            part_mask_paths = {}
            for pidx, pdesc in enumerate(obj.get("part_descriptions") or []):
                pdesc_s = str(pdesc or "").strip()
                if not pdesc_s:
                    continue
                pname = f"part_{pidx}"
                pmasks, pobs = _segment_single_prompt(
                    predictor,
                    video_path=str(Path(args.video).resolve()),
                    n_frames=n_frames,
                    h=h,
                    w=w,
                    seed_frame=seed_f,
                    text=pdesc_s,
                    point_uv=None,
                )
                if int(np.sum(pobs)) == 0 and seed_f == 0 and n_frames >= 4:
                    # Probe midpoint, 3/4, terminal, and 1/4 keyframes so close->open (e.g., opening a
                    # laptop) and close->open->close (e.g., drawer) mechanisms reliably discover hidden parts.
                    best_pmasks, best_pobs, best_cnt = pmasks, pobs, 0
                    for fb_f in _fallback_seed_frames(n_frames):
                        cand_pm, cand_po = _segment_single_prompt(
                            predictor,
                            video_path=str(Path(args.video).resolve()),
                            n_frames=n_frames,
                            h=h,
                            w=w,
                            seed_frame=fb_f,
                            text=pdesc_s,
                            point_uv=None,
                        )
                        cnt = int(np.sum(cand_po))
                        if cnt > best_cnt:
                            best_pmasks, best_pobs, best_cnt = cand_pm, cand_po, cnt
                    pmasks, pobs = best_pmasks, best_pobs
                pm_npz = out_dir / f"mask_{eid}_{pname}.npz"
                np.savez_compressed(pm_npz, masks=pmasks, observed_mask=pobs)
                part_mask_paths[pname] = str(pm_npz)

            results.append(
                {
                    "entity_id": eid,
                    "mask_npz_path": str(mask_npz),
                    "observed_frames": int(np.sum(obs)),
                    "part_mask_npz_paths": part_mask_paths,
                }
            )
    finally:
        predictor.shutdown()

    payload = {
        "backend": "sam3_video_predictor",
        "objects": results,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    (out_dir / "SAM3_RESULT.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
