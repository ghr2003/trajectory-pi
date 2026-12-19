#!/usr/bin/env python3
"""Persistent batch SAM3 video segmentation with fast mask-only output by default."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')


def _sorted_image_paths(video_dir):
    frame_paths = [
        os.path.join(video_dir, p)
        for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1].lower() in IMAGE_EXTS
    ]
    try:
        frame_paths.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    except ValueError:
        frame_paths.sort()
    return frame_paths


def get_video_hw(video_path):
    """Read only the first frame to determine exact (height, width) without decoding the whole clip."""
    if isinstance(video_path, str) and video_path.endswith('.mp4'):
        cap = cv2.VideoCapture(video_path)
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f'Failed to read first frame from video: {video_path}')
            return int(frame.shape[0]), int(frame.shape[1])
        finally:
            cap.release()
    frame_paths = _sorted_image_paths(video_path)
    if not frame_paths:
        raise RuntimeError(f'No image frames found in directory: {video_path}')
    first = cv2.imread(frame_paths[0])
    if first is None:
        raise RuntimeError(f'Failed to read first image: {frame_paths[0]}')
    return int(first.shape[0]), int(first.shape[1])


def load_video_frames(video_path):
    """Load RGB video frames; only needed when debug overlay rendering is enabled."""
    if isinstance(video_path, str) and video_path.endswith('.mp4'):
        cap = cv2.VideoCapture(video_path)
        frames = []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        return frames
    return [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in _sorted_image_paths(video_path)]


def get_source_fps(video_path):
    """Return the encoded MP4 frame rate for diagnostic overlay playback."""
    if not (isinstance(video_path, str) and video_path.endswith('.mp4')):
        return 30.0
    cap = cv2.VideoCapture(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    return fps if np.isfinite(fps) and fps > 0 else 30.0


def get_highest_score_obj(outputs):
    """From a frame output dict, return the obj_id, score, and binary mask with the highest score."""
    obj_ids = outputs['out_obj_ids']
    probs = outputs['out_probs']
    masks = outputs['out_binary_masks']
    if len(obj_ids) == 0:
        return None, None, None
    best_idx = int(np.argmax(probs))
    return obj_ids[best_idx], probs[best_idx], masks[best_idx]


def overlay_mask_on_frame(frame, mask, color=(30, 144, 255), alpha=0.5):
    """Overlay a binary mask on an RGB frame (matches run_sam3_video.py)."""
    overlay = frame.copy()
    overlay[mask] = (
        (1 - alpha) * overlay[mask] + alpha * np.array(color, dtype=np.uint8)
    ).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, color, 2)
    return overlay


def _parse_points_and_labels(points, point_labels):
    if isinstance(points, str):
        points_list = [[float(c) for c in pt.split(',')] for pt in points.split(';')]
    else:
        points_list = [[float(x), float(y)] for x, y in points]
    if isinstance(point_labels, str):
        labels_list = [int(lbl) for lbl in point_labels.split(';')]
    else:
        labels_list = [int(lbl) for lbl in point_labels]
    if not points_list or len(points_list) != len(labels_list):
        raise ValueError('Number of points must be nonempty and match number of labels')
    return points_list, labels_list


def _validate_items(items):
    if not isinstance(items, list):
        raise ValueError('SAM3 batch manifest requires an items list')
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f'SAM3 batch item {idx} must be a dict')
        for key in ('video', 'obj_id', 'output_dir'):
            if not item.get(key):
                raise ValueError(f'SAM3 batch item {idx} missing required field {key!r}')
        has_text = item.get('text') is not None
        has_points = item.get('points') is not None
        if not has_text and not has_points:
            raise ValueError(f'SAM3 batch item {idx} requires either points or text prompt')
        if has_points:
            if item.get('point_labels') is None:
                raise ValueError(f'SAM3 batch item {idx} requires point_labels with points')
            _parse_points_and_labels(item['points'], item['point_labels'])


def run_batch(manifest_path, *, save_overlays=False):
    """Load the SAM3 video predictor once and segment every object in the batch manifest."""
    manifest = json.loads(Path(manifest_path).read_text())
    items = manifest.get('items', [])
    _validate_items(items)
    if not items:
        return

    sam3_pkg_dir = manifest.get('sam3_pkg_dir') or os.environ.get('SAM3_PKG_DIR')
    if not sam3_pkg_dir:
        candidate = Path.cwd() / 'modules' / 'sam3'
        if candidate.is_dir():
            sam3_pkg_dir = str(candidate)
    if sam3_pkg_dir and sam3_pkg_dir not in sys.path:
        sys.path.append(sam3_pkg_dir)

    default_save_overlays = bool(
        save_overlays
        or manifest.get('save_overlays', False)
        or os.environ.get('RGB_FRONTEND_DEBUG_OVERLAYS') == '1'
    )
    fresh_session_per_item = bool(manifest.get('fresh_session_per_item', False))
    checkpoint = manifest.get('checkpoint') or os.environ.get('SAM3_CHECKPOINT')

    import torch
    from sam3.model_builder import build_sam3_video_predictor

    print(f'[SAM3-batch] Loading SAM3 model once (items={len(items)})...', flush=True)
    predictor = build_sam3_video_predictor(checkpoint_path=checkpoint)

    hw_cache = {}
    frames_cache = {}
    active_video = None
    session_id = None

    try:
        for idx, item in enumerate(items):
            name = str(item.get('name', item['obj_id']))
            video = str(item['video'])
            obj_id = str(item['obj_id'])
            frame_idx = int(item.get('frame_idx', 0))
            output_dir = str(item['output_dir'])
            item_save_overlays = bool(item.get('save_overlays', default_save_overlays))

            print(f'=== [SAM3_BATCH_ITEM_START] {name} ===', flush=True)

            if video not in hw_cache:
                hw_cache[video] = get_video_hw(video)
            h, w = hw_cache[video]

            if session_id is None or video != active_video or fresh_session_per_item:
                if session_id is not None:
                    predictor.handle_request(request=dict(type='close_session', session_id=session_id))
                    session_id = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                print(f'Starting session on: {video}', flush=True)
                response = predictor.handle_request(
                    request=dict(type='start_session', resource_path=video)
                )
                session_id = response['session_id']
                active_video = video
            else:
                predictor.handle_request(request=dict(type='reset_session', session_id=session_id))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # SAM3 requires an integer obj_id; use 1 internally identically to run_sam3_video.py.
            sam3_obj_id = 1
            text = item.get('text')
            if text is not None:
                prompt_name = str(text).replace(' ', '_')
                print(f"Adding text prompt: '{text}' on frame {frame_idx}", flush=True)
                response = predictor.handle_request(
                    request=dict(
                        type='add_prompt',
                        session_id=session_id,
                        frame_index=frame_idx,
                        text=text,
                        obj_id=sam3_obj_id,
                    )
                )
            else:
                prompt_name = 'points'
                points_list, labels_list = _parse_points_and_labels(item['points'], item['point_labels'])
                rel_points = [[x / w, y / h] for x, y in points_list]
                points_tensor = torch.tensor(rel_points, dtype=torch.float32)
                labels_tensor = torch.tensor(labels_list, dtype=torch.int32)
                print(
                    f'Adding point prompt on frame {frame_idx}: points={points_list}, labels={labels_list}',
                    flush=True,
                )
                response = predictor.handle_request(
                    request=dict(
                        type='add_prompt',
                        session_id=session_id,
                        frame_index=frame_idx,
                        points=points_tensor,
                        point_labels=labels_tensor,
                        obj_id=sam3_obj_id,
                    )
                )

            prompt_out = response['outputs']
            best_obj_id, best_score, _ = get_highest_score_obj(prompt_out)
            if best_obj_id is not None:
                print(f'Prompt frame {frame_idx}: best obj_id={best_obj_id}, score={best_score:.4f}', flush=True)
            else:
                print('No objects detected on the prompt frame.', flush=True)

            print('Propagating through video...', flush=True)
            outputs_per_frame = {frame_idx: prompt_out}
            for resp in predictor.handle_stream_request(
                request=dict(type='propagate_in_video', session_id=session_id)
            ):
                outputs_per_frame[resp['frame_index']] = resp['outputs']

            masks_base_dir = os.path.join(output_dir, 'masks')
            os.makedirs(masks_base_dir, exist_ok=True)
            overlay_dir = None
            video_frames = None
            if item_save_overlays:
                overlay_dir = os.path.join(output_dir, 'overlays')
                os.makedirs(overlay_dir, exist_ok=True)
                if video not in frames_cache:
                    frames_cache[video] = load_video_frames(video)
                video_frames = frames_cache[video]

            sorted_frames = sorted(outputs_per_frame.keys())
            print(
                f'Saving {len(sorted_frames)} frames to {output_dir}/ '
                f'(overlays={"on" if item_save_overlays else "off"})...',
                flush=True,
            )
            for fidx in sorted_frames:
                out = outputs_per_frame[fidx]
                _, _, best_mask = get_highest_score_obj(out)

                frame_mask_dir = os.path.join(masks_base_dir, f'frame_{fidx:06d}_masks')
                os.makedirs(frame_mask_dir, exist_ok=True)
                if best_mask is not None:
                    mask_uint8 = (best_mask * 255).astype(np.uint8)
                else:
                    mask_uint8 = np.zeros((h, w), dtype=np.uint8)
                mask_path = os.path.join(frame_mask_dir, f'{obj_id}.png')
                if not cv2.imwrite(mask_path, mask_uint8):
                    raise OSError(f'Failed to write mask PNG: {mask_path}')

                if item_save_overlays and video_frames is not None and fidx < len(video_frames):
                    frame = video_frames[fidx]
                    overlay = overlay_mask_on_frame(frame, best_mask) if best_mask is not None else frame
                    overlay_path = os.path.join(overlay_dir, f'frame_{fidx:06d}.png')
                    if not cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
                        raise OSError(f'Failed to write overlay PNG: {overlay_path}')

            if item_save_overlays:
                out_video_path = os.path.join(output_dir, f'tracked_{obj_id}_{prompt_name}.mp4')
                print(f'Encoding tracked video with H264: {out_video_path}', flush=True)
                source_fps = get_source_fps(video)
                subprocess.run(
                    [
                        'ffmpeg', '-y',
                        '-framerate', f'{source_fps:.9g}',
                        '-i', os.path.join(overlay_dir, 'frame_%06d.png'),
                        '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p',
                        out_video_path,
                    ],
                    check=True,
                )

            print(f'Done! Output saved to: {output_dir}/', flush=True)
            print(f'=== [SAM3_BATCH_ITEM_END] {name} ===', flush=True)
    finally:
        if session_id is not None:
            predictor.handle_request(request=dict(type='close_session', session_id=session_id))
        predictor.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-manifest', required=True, type=Path)
    parser.add_argument(
        '--save-overlays',
        action='store_true',
        help='Also render overlay PNGs and H264 tracked video (disabled by default for speed).',
    )
    args = parser.parse_args(argv)
    run_batch(args.batch_manifest, save_overlays=args.save_overlays)


if __name__ == '__main__':
    main()
