"""White-box 3-way review triptych video (`REVIEW_TRIPTYCH.mp4`) and deviation report (`REVIEW_DEVIATION_REPORT.json`)."""
from __future__ import annotations

import contextlib
import gzip
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from core.review._video_stream import SequentialVideoFrameReader
from core.sim.passive_joints import (
    apply_reference_passive_joints,
    resolve_staged_passive_joint_tracks,
)
from .bimanual import Scene
from .common import arrays, load_clip, read_json, sha256, write_json
from .model import set_free

_LOGGER = logging.getLogger(__name__)

REPORT_SCHEMA = 'trajectory.review_deviation_report.v1'

# Public configurable constants with verifiable provenance (`SPEC.md §3` & engineering derivations):
# - `DEFAULT_TRIPTYCH_FPS=30` from `SPEC.md §3` (`REVIEW_TRIPTYCH.mp4` 30 fps specification).
# - `DEFAULT_TRIPTYCH_PANEL_SIZE=(426, 240)`: 1/3 width of 1280x720 16:9 HD (`1280 // 3 = 426`;
#   total width `3 * 426 = 1278` even for `yuv420p`; 16:9 height `426 * 9 / 16 = 239.6 -> 240`).
# - `DEFAULT_HEADER_H=44` (2-line overlay banner) & `DEFAULT_COL_BAR_H=22` (matches `renderer.py:TITLE_BAR_H=22`;
#   total height `44 + 22 + 240 = 306`, even for `yuv420p`).
# - `DEFAULT_CAMERA_TRACK_MAX_EXTRAP_S=0.05`: 1.5-frame window at 30 fps (`1.5 / 30 = 0.05 s`),
#   matching `renderer.py` & `runner.py` track lookup envelope.
# - `DEFAULT_FFMPEG_CRF=20`, `DEFAULT_FFMPEG_TIMEOUT_MIN_S=60.0`, `DEFAULT_FFMPEG_TIMEOUT_PER_FRAME_S=0.5`:
#   standard visually lossless libx264 CRF and bounded per-frame encoding budget.
# - `DEFAULT_WORKSPACE_CAM_*`: aligned with `renderer.py:_make_free_camera` (`distance_scale=2.4`,
#   `azimuth=90.0`, `elevation=-22.0`, `min_radius=0.14`, `max_radius=1.5`).
DEFAULT_TRIPTYCH_FPS = 30
DEFAULT_TRIPTYCH_PANEL_SIZE = (426, 240)
DEFAULT_HEADER_H = 44
DEFAULT_COL_BAR_H = 22
DEFAULT_CAMERA_TRACK_MAX_EXTRAP_S = 0.05
DEFAULT_FFMPEG_DECODE_TIMEOUT_S = 8.0
DEFAULT_FFMPEG_CRF = 20
DEFAULT_FFMPEG_TIMEOUT_MIN_S = 60.0
DEFAULT_FFMPEG_TIMEOUT_PER_FRAME_S = 0.5
DEFAULT_WORKSPACE_CAM_MIN_RADIUS_M = 0.14
DEFAULT_WORKSPACE_CAM_MAX_RADIUS_M = 1.5
DEFAULT_WORKSPACE_CAM_PADDING_M = 0.08
DEFAULT_WORKSPACE_CAM_MIN_DISTANCE_M = 0.20
DEFAULT_WORKSPACE_CAM_DISTANCE_SCALE = 2.4
DEFAULT_WORKSPACE_CAM_AZIMUTH_DEG = 90.0
DEFAULT_WORKSPACE_CAM_ELEVATION_DEG = -22.0
DEFAULT_SE3_HOMOG_ATOL = 1e-5
DEFAULT_SE3_ORTHO_ATOL = 1e-3

PANEL_W, PANEL_H = DEFAULT_TRIPTYCH_PANEL_SIZE
HEADER_H = DEFAULT_HEADER_H
COL_BAR_H = DEFAULT_COL_BAR_H


def _make_even(n: int) -> int:
    return n if n % 2 == 0 else n + 1


def _finite_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_valid_se3(pose: Any) -> bool:
    """Return True iff `pose` is a finite 4x4 rigid SE(3) matrix safe for `set_free` / `Rotation.from_matrix`."""
    try:
        arr = np.asarray(pose, dtype=np.float64)
    except Exception:
        return False
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        return False
    if not np.allclose(arr[3, :], [0.0, 0.0, 0.0, 1.0], atol=DEFAULT_SE3_HOMOG_ATOL):
        return False
    rot = arr[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=DEFAULT_SE3_ORTHO_ATOL):
        return False
    return abs(float(np.linalg.det(rot)) - 1.0) <= DEFAULT_SE3_ORTHO_ATOL


def _draw_placeholder_tile(width: int, height: int, time_s: float, label: str, reason: str) -> Image.Image:
    img = Image.new('RGB', (width, height), (28, 32, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(110, 120, 138), width=2)
    font = ImageFont.load_default()
    draw.text((14, max(14, height // 2 - 14)), f'{label} ({reason})' if reason else label, fill=(235, 190, 90), font=font)
    draw.text((14, max(30, height // 2 + 4)), f't={time_s:.3f}s', fill=(195, 205, 220), font=font)
    return img


def _letterbox_image(
    im: Image.Image,
    width: int,
    height: int,
    *,
    inner_size: tuple[int, int] | None = None,
    offset_xy: tuple[int, int] | None = None,
) -> Image.Image:
    rgb = im if im.mode == 'RGB' else im.convert('RGB')
    if inner_size is not None and offset_xy is not None and inner_size[0] > 0 and inner_size[1] > 0:
        sw, sh = int(inner_size[0]), int(inner_size[1])
        ox, oy = int(offset_xy[0]), int(offset_xy[1])
    else:
        scale = min(width / max(1, rgb.width), height / max(1, rgb.height))
        sw, sh = max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))
        ox, oy = (width - sw) // 2, (height - sh) // 2
    canvas = Image.new('RGB', (width, height), (0, 0, 0))
    canvas.paste(rgb.resize((sw, sh), Image.Resampling.BILINEAR), (ox, oy))
    return canvas


def _source_projection(K: np.ndarray, size: Sequence[int], panel: tuple[int, int]) -> tuple[tuple[int, int], float, list[float]]:
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    sz = (int(size[0]), int(size[1]))
    w, h = int(panel[0]), int(panel[1])
    scale = min(w / sz[0], h / sz[1])
    sw, sh = max(1, round(scale * sz[0])), max(1, round(scale * sz[1]))
    sx, sy = sw / sz[0], sh / sz[1]
    dest = np.diag([sx, sy, 1.0]) @ (np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]) @ K_arr)
    rays = np.linalg.solve(dest, [[0.0, sw, sw, 0.0], [0.0, 0.0, sh, sh], [1.0, 1.0, 1.0, 1.0]])
    focal = float(min((w - 2) / (2.0 * np.max(np.abs(rays[0]))), (h - 2) / (2.0 * np.max(np.abs(rays[1])))))
    virtual = np.array([[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]])
    return (sw, sh), focal, (virtual @ np.linalg.inv(dest))[:2].ravel().tolist()


def _find_ffmpeg_exe() -> str | None:
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and Path(cand).is_file():
            return str(cand)
    except Exception:
        pass
    return None


def _try_decode_video_frame(
    video_path: Path | None,
    time_s: float,
    width: int,
    height: int,
    *,
    source_pts_s: float | None = None,
    frame_index: int | None = None,
    inner_size: tuple[int, int] | None = None,
    offset_xy: tuple[int, int] | None = None,
) -> tuple[Image.Image | None, str]:
    """Attempt real RGB frame decode; returns ``(Image, 'delivered')`` or ``(None, reason)`` without drawing placeholders."""
    if video_path is None:
        return None, 'no_video_path'
    if not video_path.is_file():
        return None, 'video_missing'
    ss = max(0.0, float(source_pts_s)) if (source_pts_s is not None and math.isfinite(float(source_pts_s))) else max(0.0, float(time_s))
    use_inner = inner_size is not None and offset_xy is not None and inner_size[0] > 0 and inner_size[1] > 0
    ffmpeg_bin = _find_ffmpeg_exe()
    if ffmpeg_bin:
        if use_inner:
            sw, sh = int(inner_size[0]), int(inner_size[1])
            ox, oy = int(offset_xy[0]), int(offset_xy[1])
            vf = f'scale={sw}:{sh}'
            need = sw * sh * 3
        else:
            vf = f'scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2'
            need = width * height * 3
        cmd = [
            ffmpeg_bin, '-nostdin', '-v', 'error', '-noautorotate', '-ss', f'{ss:.6f}',
            '-i', str(video_path), '-map', '0:v:0', '-vf', vf, '-frames:v', '1',
            '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1',
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=DEFAULT_FFMPEG_DECODE_TIMEOUT_S, check=False)
            if res.returncode == 0 and len(res.stdout) >= need:
                if use_inner:
                    inner_img = Image.frombytes('RGB', (sw, sh), res.stdout[:need])
                    canvas = Image.new('RGB', (width, height), (0, 0, 0))
                    canvas.paste(inner_img, (ox, oy))
                    return canvas, 'delivered'
                return Image.frombytes('RGB', (width, height), res.stdout[:need]), 'delivered'
        except Exception:
            pass
    try:
        import av  # type: ignore
        with av.open(str(video_path)) as container:
            stream = next((s for s in container.streams if s.type == 'video'), None)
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
                    return _letterbox_image(chosen.to_image(), width, height, inner_size=inner_size, offset_xy=offset_xy), 'delivered'
    except Exception:
        pass
    try:
        import imageio.v3 as iio  # type: ignore
        meta = iio.immeta(str(video_path))
        vfps = float(meta.get('fps') or 30.0)
        idx = int(frame_index) if frame_index is not None else max(0, int(round(ss * vfps)))
        arr = iio.imread(str(video_path), index=idx)
        return _letterbox_image(Image.fromarray(np.asarray(arr, dtype=np.uint8)[..., :3], 'RGB'), width, height, inner_size=inner_size, offset_xy=offset_xy), 'delivered'
    except Exception:
        pass
    return None, 'decode_failed'


def _extract_video_frame(
    video_path: Path | None,
    time_s: float,
    width: int,
    height: int,
    *,
    source_pts_s: float | None = None,
    frame_index: int | None = None,
    inner_size: tuple[int, int] | None = None,
    offset_xy: tuple[int, int] | None = None,
    reader: SequentialVideoFrameReader | None = None,
) -> Image.Image:
    if reader is not None:
        img, reason = reader.decode(
            time_s,
            width,
            height,
            source_pts_s=source_pts_s,
            frame_index=frame_index,
            inner_size=inner_size,
            offset_xy=offset_xy,
        )
    else:
        img, reason = _try_decode_video_frame(
            video_path,
            time_s,
            width,
            height,
            source_pts_s=source_pts_s,
            frame_index=frame_index,
            inner_size=inner_size,
            offset_xy=offset_xy,
        )
    if img is not None:
        return img
    return _draw_placeholder_tile(width, height, time_s, 'NO_RGB', reason)


def _pose_visual_kinematics(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Update exact visual geometry, COM, camera/light, tendon, and flex state without collision/constraint solves.

    Safe strictly for visual-only rendering (`opt.flags[mjVIS_CONTACT*] == 0`, no reads of `data.ncon`/`contact`).
    """
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    mujoco.mj_tendon(model, data)
    if int(model.nflex) > 0:
        mujoco.mj_flex(model, data)


def _resolve_replay_dir(replay_result_or_dir: Any, output_dir: Path) -> tuple[Path | None, dict[str, Any]]:
    if isinstance(replay_result_or_dir, (str, Path)):
        rdir = Path(replay_result_or_dir)
        res_p = rdir / 'RESULT.json'
        res = read_json(res_p) if res_p.is_file() else {}
        return rdir, res
    if isinstance(replay_result_or_dir, Mapping):
        res = dict(replay_result_or_dir)
        for key in ('replay_output_dir', 'output_dir', 'dir'):
            val = res.get(key)
            if val:
                return Path(str(val)), res
        receipts = res.get('receipts')
        if isinstance(receipts, Mapping):
            for val in receipts.values():
                if isinstance(val, (str, Path)) and Path(str(val)).is_file():
                    return Path(str(val)).parent, res
        if (output_dir / 'TRANSITIONS.npz').is_file() or (output_dir / 'RESULT.json').is_file():
            return output_dir, res
        if (output_dir / 'replay' / 'TRANSITIONS.npz').is_file() or (output_dir / 'replay' / 'RESULT.json').is_file():
            return output_dir / 'replay', res
        return None, res
    return None, {}


def _resolve_video_path(meta: Mapping[str, Any], clip_path: Path, config_path: Path) -> Path | None:
    src = meta.get('source')
    if isinstance(src, Mapping) and src.get('video'):
        vp = Path(str(src['video']))
        if vp.is_absolute() and vp.is_file():
            return vp
        for base in (clip_path, clip_path.parent, config_path.parent):
            cand = (base / vp).resolve()
            if cand.is_file():
                return cand
    return None


def _try_load_camera_track(clip_path: Path, config_path: Path) -> dict[str, Any] | None:
    candidates = [
        clip_path / 'camera.npz',
        clip_path.parent / 'camera.npz',
        config_path.parent / 'camera.npz',
        config_path.parent / 'reference' / 'camera.npz',
    ]
    for bdir in (clip_path.parent, config_path.parent):
        for bname in ('RESULT.json', 'BUNDLE_RESULT.json'):
            bp = bdir / bname
            if bp.is_file():
                try:
                    bdoc = read_json(bp)
                    cam_ref = ((bdoc.get('artifacts') or {}).get('camera') or {}).get('path')
                    if cam_ref:
                        cp = Path(str(cam_ref))
                        candidates.insert(0, cp if cp.is_absolute() else (bdir / cp).resolve())
                except Exception:
                    pass
    for cp in candidates:
        if not cp.is_file():
            continue
        try:
            with np.load(cp, allow_pickle=False) as cam:
                frames = cam['source_frame']
                pts = cam['source_pts_s']
                times = cam['timestamps']
                poses = cam['T_world_camera']
                K = cam['K']
                size = tuple(map(int, cam['image_size_wh']))
            if len(frames) > 0 and poses.shape == (len(frames), 4, 4) and K.shape == (3, 3):
                return dict(frames=frames, pts=pts, times=times, poses=poses, K=K, size=size)
        except Exception:
            continue
    return None


def _interpolate_reference_object_pose(
    ref_t: np.ndarray,
    obj_poses: np.ndarray,
    obj_valid: np.ndarray | None,
    obj_idx: int,
    t_query: float,
) -> np.ndarray | None:
    if obj_poses.ndim != 4 or obj_idx >= obj_poses.shape[1] or ref_t.size == 0:
        return None
    if obj_valid is not None:
        valid_col = np.asarray(obj_valid[:, obj_idx], dtype=bool)
        if not np.any(valid_col):
            return None
    else:
        valid_col = np.ones(ref_t.shape[0], dtype=bool)
    hi = int(np.searchsorted(ref_t, t_query, side='right'))
    if hi <= 0:
        if not valid_col[0]:
            return None
        p = obj_poses[0, obj_idx]
        return p if _is_valid_se3(p) else None
    if hi >= ref_t.size:
        if not valid_col[-1]:
            return None
        p = obj_poses[-1, obj_idx]
        return p if _is_valid_se3(p) else None
    lo = hi - 1
    if not (valid_col[lo] and valid_col[hi]):
        nearest = lo if abs(t_query - ref_t[lo]) <= abs(ref_t[hi] - t_query) else hi
        if not valid_col[nearest]:
            return None
        p = obj_poses[nearest, obj_idx]
        return p if _is_valid_se3(p) else None
    denom = float(ref_t[hi] - ref_t[lo])
    alpha = 0.0 if denom <= 1e-12 else float(np.clip((t_query - ref_t[lo]) / denom, 0.0, 1.0))
    p0 = obj_poses[lo, obj_idx]
    p1 = obj_poses[hi, obj_idx]
    if not (_is_valid_se3(p0) and _is_valid_se3(p1)):
        return None
    pos = (1.0 - alpha) * p0[:3, 3] + alpha * p1[:3, 3]
    q0 = Rotation.from_matrix(p0[:3, :3]).as_quat()
    q1 = Rotation.from_matrix(p1[:3, :3]).as_quat()
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - alpha) * q0 + alpha * q1
    nrm = float(np.linalg.norm(q))
    q = q / nrm if nrm > 1e-12 else q0
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rotation.from_quat(q).as_matrix()
    out[:3, 3] = pos
    return out


def _rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float | None:
    if not (np.isfinite(R_a).all() and np.isfinite(R_b).all()):
        return None
    try:
        qa = Rotation.from_matrix(R_a).as_quat()
        qb = Rotation.from_matrix(R_b).as_quat()
    except Exception:
        return None
    dot = float(np.clip(abs(float(np.dot(qa, qb))), 0.0, 1.0))
    return float(math.degrees(2.0 * math.acos(dot)))


def _resolve_phase_label(coupling_contract: Mapping[str, Any], ref_t: float) -> str:
    pic = coupling_contract.get('phase_interaction_contract') if isinstance(coupling_contract, Mapping) else None
    entities = pic.get('entities') if isinstance(pic, Mapping) else None
    if not isinstance(entities, Mapping) or not entities:
        return 'unannotated'
    labels: list[str] = []
    for eid, segs in entities.items():
        if not isinstance(segs, Sequence):
            continue
        for seg in segs:
            if not isinstance(seg, Mapping):
                continue
            rt = seg.get('reference_times_s')
            if not isinstance(rt, Sequence) or len(rt) != 2:
                continue
            if float(rt[0]) - 1e-9 <= ref_t <= float(rt[1]) + 1e-9:
                if seg.get('phase_name'):
                    labels.append(str(seg['phase_name']))
                elif seg.get('stationary'):
                    labels.append(f'{eid}:stationary')
                elif seg.get('ballistic'):
                    labels.append(f'{eid}:ballistic')
                elif seg.get('hand_interactions'):
                    hi = seg['hand_interactions'][0]
                    if isinstance(hi, Mapping):
                        labels.append(f"{eid}:{hi.get('hand', 'hand')}:{hi.get('mode', 'contact')}")
                    else:
                        labels.append(f'{eid}:interact')
                else:
                    supp = seg.get('support_entities') or []
                    labels.append(f"{eid}@{supp[0]}" if supp else str(eid))
                break
    return ' | '.join(labels) if labels else 'unannotated'


def _load_states_diagnostics(states_gz: Path) -> tuple[list[dict[str, dict[str, Any]]], list[float | None]]:
    """Read optional `states.jsonl.gz` for per-step wrist wrench and active grasp contact loads."""
    wrench_steps: list[dict[str, dict[str, Any]]] = []
    grasp_loads: list[float | None] = []
    if not states_gz.is_file():
        return wrench_steps, grasp_loads
    with gzip.open(states_gz, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            obs = row.get('observation') if isinstance(row, Mapping) else None
            if not isinstance(obs, Mapping):
                wrench_steps.append({})
                grasp_loads.append(None)
                continue
            hands_obs = obs.get('hands') if isinstance(obs.get('hands'), Mapping) else {}
            w_step: dict[str, dict[str, Any]] = {}
            for side, hval in hands_obs.items():
                if isinstance(hval, Mapping) and isinstance(hval.get('weld_wrench'), Mapping):
                    w_step[str(side)] = dict(hval['weld_wrench'])
            wrench_steps.append(w_step)
            contacts = obs.get('contacts')
            if isinstance(contacts, Sequence):
                total_load = 0.0
                for c in contacts:
                    if not isinstance(c, Mapping):
                        continue
                    owners = c.get('owners') or []
                    if len(owners) == 2 and any(str(o).startswith('object:') for o in owners) and any(str(o) in ('left', 'right') for o in owners):
                        nf = c.get('normal_force_n')
                        if isinstance(nf, (int, float)) and not isinstance(nf, bool) and math.isfinite(float(nf)):
                            total_load += max(0.0, float(nf))
                grasp_loads.append(total_load)
            else:
                grasp_loads.append(None)
    return wrench_steps, grasp_loads


def _compute_smoothness_stats(transitions: Mapping[str, np.ndarray] | None, scene: Scene) -> dict[str, Any]:
    if not transitions:
        return dict(status='unmeasured', reason='missing_transitions_npz')
    t = np.asarray(transitions.get('time_s', []), dtype=np.float64).reshape(-1)
    if t.size < 2:
        return dict(status='unmeasured', reason='insufficient_steps', num_steps=int(max(0, t.size - 1)))
    dt = float(np.median(np.diff(t)))
    out: dict[str, Any] = dict(status='measured', dt_s=dt, num_steps=int(t.size - 1))

    qvel = transitions.get('qvel')
    if qvel is not None:
        qv = np.asarray(qvel, dtype=np.float64)
        hand_vadr = np.asarray(scene.b.vadr, dtype=np.int64)
        if qv.ndim == 2 and qv.shape[0] >= 2 and hand_vadr.size > 0 and int(hand_vadr.max()) < qv.shape[1]:
            hqv = qv[:, hand_vadr]
            out['hand_joint_vel_peak_rad_s'] = _finite_or_none(np.max(np.abs(hqv)))
            out['hand_joint_acc_peak_rad_s2'] = _finite_or_none(np.max(np.abs(np.diff(hqv, axis=0)) / max(dt, 1e-9)))
        elif qv.ndim == 2 and qv.shape[0] >= 2 and qv.shape[1] > 0:
            out['hand_joint_vel_peak_rad_s'] = _finite_or_none(np.max(np.abs(qv)))
            out['hand_joint_acc_peak_rad_s2'] = _finite_or_none(np.max(np.abs(np.diff(qv, axis=0)) / max(dt, 1e-9)))

    jcmd = transitions.get('joint_command_rad')
    if jcmd is not None:
        jc = np.asarray(jcmd, dtype=np.float64)
        if jc.ndim == 2 and jc.shape[0] >= 2 and jc.shape[1] > 0:
            djc = np.diff(jc, axis=0)
            out['joint_cmd_step_delta_peak_rad'] = _finite_or_none(np.max(np.abs(djc)))
            out['joint_cmd_step_delta_rms_rad'] = _finite_or_none(np.sqrt(np.mean(djc * djc)))
        else:
            out['joint_cmd_step_delta_peak_rad'] = None
            out['joint_cmd_step_delta_rms_rad'] = None

    wcmd = transitions.get('wrist_command_world')
    if wcmd is not None:
        wc = np.asarray(wcmd, dtype=np.float64)
        if wc.ndim == 4 and wc.shape[0] >= 2 and wc.shape[2:] == (4, 4):
            pos = wc[:, :, :3, 3]
            dpos = np.linalg.norm(np.diff(pos, axis=0), axis=-1)
            out['wrist_pos_step_delta_peak_m'] = _finite_or_none(np.max(dpos))
            if wc.shape[0] >= 3:
                ddpos = np.linalg.norm(np.diff(pos, n=2, axis=0), axis=-1) / (max(dt, 1e-9) ** 2)
                out['wrist_lin_acc_peak_m_s2'] = _finite_or_none(np.max(ddpos))
            else:
                out['wrist_lin_acc_peak_m_s2'] = None
            rot_deltas = []
            for i in range(wc.shape[0] - 1):
                for h in range(wc.shape[1]):
                    err_deg = _rotation_error_deg(wc[i, h, :3, :3], wc[i + 1, h, :3, :3])
                    if err_deg is not None:
                        rot_deltas.append(err_deg * math.pi / 180.0)
            if rot_deltas:
                rd_arr = np.asarray(rot_deltas, dtype=np.float64)
                out['wrist_rot_step_delta_peak_rad'] = _finite_or_none(np.max(rd_arr))
                out['wrist_ang_vel_peak_rad_s'] = _finite_or_none(np.max(rd_arr) / max(dt, 1e-9))
    return out


def _compute_workspace_free_camera(
    scene: Scene,
    qpos_seq: np.ndarray | None,
    ref: Mapping[str, np.ndarray],
    source: Mapping[str, np.ndarray],
    *,
    initial_only: set[str] | frozenset[str] = frozenset(),
) -> mujoco.MjvCamera:
    m, d = scene.m, scene.d
    pts: list[np.ndarray] = []
    hand_bodies = {bid for item in scene.b.hands for bid in item['body_ids']}
    obj_valid = source.get('object_valid')
    obj_initial = source.get('object_initial_pose')
    saved_qpos = d.qpos.copy()
    try:
        if qpos_seq is not None and len(qpos_seq) > 0:
            idxs = np.unique(np.linspace(0, len(qpos_seq) - 1, min(8, len(qpos_seq)), dtype=int))
            for idx in idxs:
                if np.isfinite(qpos_seq[idx]).all():
                    d.qpos[:] = qpos_seq[idx]
                    mujoco.mj_kinematics(m, d)
                    for b in hand_bodies:
                        pts.append(d.xpos[b].copy())
                    for o in scene.b.objects:
                        for b in o['body_ids']:
                            pts.append(d.xpos[b].copy())
        n_ref = len(scene.t)
        _, cam_pj_pos, cam_pj_qadrs = resolve_staged_passive_joint_tracks(
            m,
            source,
            expected_names=getattr(scene.b, 'monitored', None),
            controlled_joint_ids=set(int(j) for j in getattr(scene.b, 'jids', ())),
            scene_t=scene.t,
            coupling_contract=getattr(scene, 'coupling_contract', None),
            coupling_arrays=getattr(scene, 'coupling_arrays', None),
        )
        for idx in np.unique(np.linspace(0, max(0, n_ref - 1), min(8, max(1, n_ref)), dtype=int)):
            for hi, h in enumerate(scene.b.hands):
                h_pose = ref['root_pose'][idx, hi]
                if _is_valid_se3(h_pose):
                    set_free(m, d, h['free_id'], h_pose)
            q_cmd = ref['q_command'][idx]
            if np.isfinite(q_cmd).all():
                d.qpos[scene.b.qadr] = q_cmd
            valid_obj_bodies: set[int] = set()
            for o in scene.b.objects:
                oid = str(o['id'])
                sidx = int(o['source_index'])
                pose_mat = None
                if oid in initial_only:
                    if obj_initial is not None and sidx < len(obj_initial) and _is_valid_se3(obj_initial[sidx]):
                        pose_mat = obj_initial[sidx]
                elif 'object_pose' in source:
                    is_ok = True if obj_valid is None else bool(obj_valid[idx, sidx])
                    cand_pose = source['object_pose'][idx, sidx]
                    if is_ok and _is_valid_se3(cand_pose):
                        pose_mat = cand_pose
                if pose_mat is not None:
                    if o['free_id'] is not None:
                        set_free(m, d, o['free_id'], pose_mat)
                    valid_obj_bodies.update(int(b) for b in o['body_ids'])
            if cam_pj_qadrs:
                apply_reference_passive_joints(m, d, cam_pj_qadrs, cam_pj_pos[idx])
            mujoco.mj_kinematics(m, d)
            for b in hand_bodies | valid_obj_bodies:
                pts.append(d.xpos[b].copy())
    finally:
        d.qpos[:] = saved_qpos
        mujoco.mj_kinematics(m, d)
    if pts:
        arr = np.stack(pts, axis=0)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        center = 0.5 * (lo + hi)
        radius = max(
            DEFAULT_WORKSPACE_CAM_MIN_RADIUS_M,
            min(DEFAULT_WORKSPACE_CAM_MAX_RADIUS_M, 0.5 * float(np.linalg.norm(hi - lo)) + DEFAULT_WORKSPACE_CAM_PADDING_M),
        )
    else:
        center = np.asarray(m.stat.center, dtype=np.float64).reshape(3)
        radius = max(DEFAULT_WORKSPACE_CAM_MIN_DISTANCE_M, 0.5 * float(m.stat.extent))
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = center
    cam.distance = max(DEFAULT_WORKSPACE_CAM_MIN_DISTANCE_M, radius * DEFAULT_WORKSPACE_CAM_DISTANCE_SCALE)
    cam.azimuth = DEFAULT_WORKSPACE_CAM_AZIMUTH_DEG
    cam.elevation = DEFAULT_WORKSPACE_CAM_ELEVATION_DEG
    return cam


def _render_mujoco_panel(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    opt: mujoco.MjvOption,
    width: int,
    height: int,
    *,
    cam_pose: np.ndarray | None,
    inner_box: tuple[int, int] | None,
    focal_px: float | None,
    affine_mat: list[float] | None,
    offset_xy: tuple[int, int] | None,
    free_cam: mujoco.MjvCamera,
) -> Image.Image:
    if cam_pose is not None and inner_box is not None and focal_px is not None and affine_mat is not None and offset_xy is not None:
        renderer.update_scene(data, scene_option=opt)
        for gl in renderer.scene.camera:
            gl.pos[:] = cam_pose[:3, 3]
            gl.forward[:] = cam_pose[:3, 2]
            gl.up[:] = -cam_pose[:3, 1]
            gl.orthographic = 0
            gl.frustum_center = 0
            near = float(gl.frustum_near)
            gl.frustum_top = near * float(height) / (2.0 * float(focal_px))
            gl.frustum_bottom = -gl.frustum_top
        warped = Image.fromarray(renderer.render()).transform(inner_box, Image.Transform.AFFINE, affine_mat, Image.Resampling.BILINEAR)
        tile = Image.new('RGB', (width, height), (0, 0, 0))
        tile.paste(warped, offset_xy)
        return tile
    renderer.update_scene(data, camera=free_cam, scene_option=opt)
    return Image.fromarray(renderer.render())


def _encode_mp4_frames(frames: Sequence[Image.Image], out_mp4: Path, width: int, height: int, fps: int) -> tuple[str, str | None]:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f'.{out_mp4.stem}.tmp.mp4')
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    ffmpeg_bin = shutil.which('ffmpeg')
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, '-y', '-nostdin', '-v', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
            '-r', str(int(fps)), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-crf', str(int(DEFAULT_FFMPEG_CRF)), '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(tmp_mp4),
        ]
        proc = None
        try:
            with tempfile.TemporaryFile() as stderr_f:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_f,
                )
                assert proc.stdin is not None
                broken_pipe = False
                for fr in frames:
                    try:
                        proc.stdin.write(fr.convert('RGB').tobytes())
                    except BrokenPipeError:
                        broken_pipe = True
                        break
                try:
                    if not broken_pipe:
                        proc.stdin.flush()
                except BrokenPipeError:
                    pass
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                proc.wait(timeout=max(DEFAULT_FFMPEG_TIMEOUT_MIN_S, len(frames) * DEFAULT_FFMPEG_TIMEOUT_PER_FRAME_S))
                stderr_f.seek(0)
                stderr_b = stderr_f.read()
                if proc.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                    tmp_mp4.replace(out_mp4)
                    return 'generated', None
                err_msg = f'ffmpeg_encode_rc_{proc.returncode}:{stderr_b.decode("utf-8", errors="ignore")[:160]}'
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            err_msg = f'ffmpeg_encode_failed:{exc}'
        if tmp_mp4.exists():
            tmp_mp4.unlink()
    else:
        err_msg = 'no_mp4_encoder_available'

    try:
        import imageio_ffmpeg  # type: ignore
        writer = imageio_ffmpeg.write_frames(str(tmp_mp4), (width, height), fps=float(fps), codec='libx264', pix_fmt_out='yuv420p')
        writer.send(None)
        for fr in frames:
            writer.send(np.asarray(fr.convert('RGB'), dtype=np.uint8).tobytes())
        writer.close()
        if tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
            tmp_mp4.replace(out_mp4)
            return 'generated', None
    except Exception:
        if tmp_mp4.exists():
            tmp_mp4.unlink()

    try:
        import imageio.v2 as imageio  # type: ignore
        with imageio.get_writer(str(tmp_mp4), fps=float(fps), codec='libx264') as writer:
            for fr in frames:
                writer.append_data(np.asarray(fr.convert('RGB'), dtype=np.uint8))
        if tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
            tmp_mp4.replace(out_mp4)
            return 'generated', None
    except Exception:
        if tmp_mp4.exists():
            tmp_mp4.unlink()

    try:
        import av  # type: ignore
        with av.open(str(tmp_mp4), mode='w') as container:
            stream = container.add_stream('libx264', rate=int(fps))
            stream.width = width
            stream.height = height
            stream.pix_fmt = 'yuv420p'
            for fr in frames:
                vf = av.VideoFrame.from_image(fr.convert('RGB'))
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        if tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
            tmp_mp4.replace(out_mp4)
            return 'generated', None
    except Exception:
        if tmp_mp4.exists():
            tmp_mp4.unlink()

    return 'unavailable', err_msg


def generate_review_triptych(
    clip,
    config,
    reference,
    replay_result_or_dir,
    output_dir,
    *,
    staged_video_path=None,
    fps=DEFAULT_TRIPTYCH_FPS,
) -> dict:
    """Generate 30 fps `REVIEW_TRIPTYCH.mp4` (`[Real RGB | Stage 3 | Independent Native Replay]`) and `REVIEW_DEVIATION_REPORT.json`."""
    fps_i = max(1, int(fps))
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_path = Path(clip).resolve()
    config_path = Path(config).resolve()
    ref_path = Path(reference).resolve()

    meta, source = load_clip(clip_path)
    ref_arr = arrays(ref_path)
    scene = Scene(clip_path, config_path, ref_path)

    replay_dir, replay_res = _resolve_replay_dir(replay_result_or_dir, out_dir)
    transitions: dict[str, np.ndarray] | None = None
    rollout: dict[str, np.ndarray] | None = None
    wrench_steps: list[dict[str, dict[str, Any]]] = []
    grasp_loads: list[float | None] = []
    if replay_dir is not None:
        if (replay_dir / 'TRANSITIONS.npz').is_file():
            transitions = arrays(replay_dir / 'TRANSITIONS.npz')
        if (replay_dir / 'rollout.npz').is_file():
            rollout = arrays(replay_dir / 'rollout.npz')
        if (replay_dir / 'states.jsonl.gz').is_file():
            wrench_steps, grasp_loads = _load_states_diagnostics(replay_dir / 'states.jsonl.gz')

    # Time axes from replay artifacts
    if transitions is not None and 'time_s' in transitions and 'reference_time_s' in transitions:
        act_times = np.asarray(transitions['time_s'], dtype=np.float64).reshape(-1)
        ref_times = np.asarray(transitions['reference_time_s'], dtype=np.float64).reshape(-1)
    elif rollout is not None and 'time_s' in rollout and 'reference_time_s' in rollout:
        act_times = np.asarray(rollout['time_s'], dtype=np.float64).reshape(-1)
        ref_times = np.asarray(rollout['reference_time_s'], dtype=np.float64).reshape(-1)
    else:
        act_times = np.array([0.0], dtype=np.float64)
        ref_times = np.array([0.0], dtype=np.float64)

    qpos_seq = np.asarray(transitions['qpos'], dtype=np.float64) if (transitions is not None and 'qpos' in transitions) else None
    obj_rollout = np.asarray(rollout['object_pose'], dtype=np.float64) if (rollout is not None and 'object_pose' in rollout) else None

    # 1. Object error stats (replayed vs reference object_pose, honoring object_valid / initial_only_objects)
    initial_only = set(meta.get('initial_only_objects') or [])
    obj_valid = source.get('object_valid')
    per_object_stats: dict[str, dict[str, Any]] = {}
    per_step_obj_errs: list[dict[str, tuple[float, float]]] = [{} for _ in range(len(ref_times))]
    if obj_rollout is not None and 'object_pose' in source and len(scene.b.objects) > 0:
        src_obj = np.asarray(source['object_pose'], dtype=np.float64)
        for o in scene.b.objects:
            oid = str(o['id'])
            sidx = int(o['source_index'])
            if oid in initial_only:
                per_object_stats[oid] = dict(
                    status='unmeasured',
                    reason='initial_only_object',
                    measured_frames=0,
                    max_pos_err_m=None, mean_pos_err_m=None, p95_pos_err_m=None, final_pos_err_m=None,
                    max_rot_err_deg=None, mean_rot_err_deg=None, p95_rot_err_deg=None, final_rot_err_deg=None,
                )
                continue
            pos_errs: list[float] = []
            rot_errs: list[float] = []
            n_cmp = min(len(ref_times), obj_rollout.shape[0])
            for i in range(n_cmp):
                ref_pose = _interpolate_reference_object_pose(scene.t, src_obj, obj_valid, sidx, float(ref_times[i]))
                if ref_pose is None:
                    continue
                act_pose = obj_rollout[i, scene.b.objects.index(o)]
                if not _is_valid_se3(act_pose):
                    continue
                pe = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
                re = _rotation_error_deg(act_pose[:3, :3], ref_pose[:3, :3])
                if re is None or not math.isfinite(pe):
                    continue
                pos_errs.append(pe)
                rot_errs.append(re)
                per_step_obj_errs[i][oid] = (pe, re)
            if not pos_errs:
                per_object_stats[oid] = dict(
                    status='unmeasured',
                    reason='no_valid_reference_frames',
                    measured_frames=0,
                    max_pos_err_m=None, mean_pos_err_m=None, p95_pos_err_m=None, final_pos_err_m=None,
                    max_rot_err_deg=None, mean_rot_err_deg=None, p95_rot_err_deg=None, final_rot_err_deg=None,
                )
            else:
                pa = np.asarray(pos_errs, dtype=np.float64)
                ra = np.asarray(rot_errs, dtype=np.float64)
                per_object_stats[oid] = dict(
                    status='measured',
                    measured_frames=int(pa.size),
                    max_pos_err_m=float(np.max(pa)),
                    mean_pos_err_m=float(np.mean(pa)),
                    p95_pos_err_m=float(np.percentile(pa, 95)),
                    final_pos_err_m=float(pa[-1]),
                    max_rot_err_deg=float(np.max(ra)),
                    mean_rot_err_deg=float(np.mean(ra)),
                    p95_rot_err_deg=float(np.percentile(ra, 95)),
                    final_rot_err_deg=float(ra[-1]),
                )
    measured_objs = [v for v in per_object_stats.values() if v.get('status') == 'measured']
    object_error_stats = dict(
        status='measured' if measured_objs else 'unmeasured',
        per_object=per_object_stats,
        overall=dict(
            max_pos_err_m=max(v['max_pos_err_m'] for v in measured_objs) if measured_objs else None,
            mean_pos_err_m=float(np.mean([v['mean_pos_err_m'] for v in measured_objs])) if measured_objs else None,
            max_rot_err_deg=max(v['max_rot_err_deg'] for v in measured_objs) if measured_objs else None,
            mean_rot_err_deg=float(np.mean([v['mean_rot_err_deg'] for v in measured_objs])) if measured_objs else None,
        ),
    )

    # 2. Wrist wrench peaks (stay unknown if unmeasured)
    per_hand_wrench: dict[str, dict[str, Any]] = {}
    for h in scene.b.hands:
        side = str(h['side'])
        forces: list[float] = []
        torques: list[float] = []
        for w_row in wrench_steps:
            ww = w_row.get(side)
            if isinstance(ww, Mapping) and ww.get('status') == 'known':
                fn = ww.get('force_norm_n')
                tn = ww.get('torque_norm_nm')
                if isinstance(fn, (int, float)) and not isinstance(fn, bool) and math.isfinite(float(fn)):
                    forces.append(float(fn))
                if isinstance(tn, (int, float)) and not isinstance(tn, bool) and math.isfinite(float(tn)):
                    torques.append(float(tn))
        if forces:
            fa = np.asarray(forces, dtype=np.float64)
            ta = np.asarray(torques, dtype=np.float64) if torques else np.zeros(1, dtype=np.float64)
            per_hand_wrench[side] = dict(
                status='known',
                measured_frames=int(fa.size),
                peak_force_n=float(np.max(fa)),
                mean_force_n=float(np.mean(fa)),
                peak_torque_nm=float(np.max(ta)) if torques else None,
                mean_torque_nm=float(np.mean(ta)) if torques else None,
            )
        else:
            per_hand_wrench[side] = dict(
                status='unknown',
                measured_frames=0,
                peak_force_n=None,
                mean_force_n=None,
                peak_torque_nm=None,
                mean_torque_nm=None,
            )
    known_hands = [v for v in per_hand_wrench.values() if v['status'] == 'known']
    wrist_wrench_peaks = dict(
        status='known' if known_hands else 'unknown',
        per_hand=per_hand_wrench,
        peak_force_n=max(v['peak_force_n'] for v in known_hands) if known_hands else None,
        peak_torque_nm=max((v['peak_torque_nm'] for v in known_hands if v['peak_torque_nm'] is not None), default=None),
    )

    # 3. Smoothness stats
    smoothness_stats = _compute_smoothness_stats(transitions, scene)

    # 4. Consistency, qualified prefix range, and uncovered sections (never weaken frozen task_end)
    retained = replay_res.get('retained_range') if isinstance(replay_res.get('retained_range'), Mapping) else {}
    replayed_steps = int(replay_res.get('replayed_steps', max(0, len(act_times) - 1)))
    ref_start_s = float(retained.get('reference_start_s', ref_times[0] if ref_times.size else 0.0))
    ref_end_s = float(retained.get('reference_end_s', ref_times[-1] if ref_times.size else 0.0))
    frozen_end_s = float(retained.get('reference_duration_s', scene.t[-1]))
    complete = bool(replay_res.get('reference_timeline_complete', ref_end_s >= frozen_end_s - 1e-9))

    local_state_consistency = dict(
        all_states_identical=replay_res.get('all_states_identical'),
        replayed_steps=replayed_steps,
        final_state_sha256=replay_res.get('final_state_sha256'),
        trace_sha256=replay_res.get('trace_sha256'),
        transitions_sha256=replay_res.get('transitions_sha256'),
    )
    prefix_qualified_range = dict(
        reference_start_s=ref_start_s,
        reference_end_s=ref_end_s,
        actual_start_s=float(act_times[0]) if act_times.size else 0.0,
        actual_end_s=float(act_times[-1]) if act_times.size else 0.0,
        native_start_step=int(retained.get('native_start_step', 0)),
        native_end_step=int(retained.get('native_end_step', replayed_steps)),
        reference_timeline_complete=complete,
        reference_tracking_chain_qualified=replay_res.get('reference_tracking_chain_qualified'),
        reference_tracking_prefixes=list(replay_res.get('reference_tracking_prefixes') or []),
    )
    uncovered = dict(
        frozen_task_end_s=frozen_end_s,
        reference_timeline_complete=complete,
        uncovered_reference_start_s=ref_end_s,
        uncovered_reference_end_s=frozen_end_s,
        uncovered_reference_s=max(0.0, frozen_end_s - ref_end_s),
        full_clip_passed=False,
    )

    # 5. Render 30 fps triptych frames (`[Real RGB | Stage 3 | Independent Native Replay]`)
    total_w = _make_even(3 * PANEL_W)
    total_h = _make_even(HEADER_H + COL_BAR_H + PANEL_H)
    rgb_video_path = _resolve_video_path(meta, clip_path, config_path)
    staged_vid_p = Path(str(staged_video_path)).resolve() if staged_video_path and Path(str(staged_video_path)).is_file() else None
    camera_track = _try_load_camera_track(clip_path, config_path)
    inner_box: tuple[int, int] | None = None
    focal_px: float | None = None
    affine_mat: list[float] | None = None
    offset_xy: tuple[int, int] | None = None
    track_rel_t: np.ndarray | None = None
    if camera_track is not None:
        try:
            inner_box, focal_px, affine_mat = _source_projection(camera_track['K'], camera_track['size'], (PANEL_W, PANEL_H))
            offset_xy = ((PANEL_W - inner_box[0]) // 2, (PANEL_H - inner_box[1]) // 2)
            t_arr = np.asarray(camera_track['times'], dtype=np.float64).reshape(-1)
            track_rel_t = t_arr - t_arr[0]
        except Exception:
            camera_track = None
            inner_box = focal_px = affine_mat = offset_xy = track_rel_t = None

    act_end_s = float(act_times[-1]) if act_times.size else 0.0
    if act_end_s <= 1e-9:
        sample_act_ts = [0.0]
    else:
        n_vid = max(2, int(math.floor(act_end_s * fps_i + 1e-9)) + 1)
        sample_act_ts = [min(act_end_s, i / float(fps_i)) for i in range(n_vid)]
        if act_end_s - sample_act_ts[-1] > 0.25 / float(fps_i):
            sample_act_ts.append(act_end_s)

    free_cam = _compute_workspace_free_camera(scene, qpos_seq, ref_arr, source, initial_only=initial_only)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1
    opt.geomgroup[3] = 0
    font = ImageFont.load_default()
    frames_out: list[Image.Image] = []
    video_mp4 = out_dir / 'REVIEW_TRIPTYCH.mp4'
    preview_png = out_dir / 'REVIEW_TRIPTYCH_PREVIEW.png'
    video_status = 'unavailable'
    video_error: str | None = None
    staged_diag_counts: dict[tuple[str, str], int] = {}
    logged_staged_warnings: set[tuple[str, str]] = set()
    obj_initial = source.get('object_initial_pose')

    rm = scene.m
    original_alpha = rm.geom_rgba[:, 3].copy()
    object_geoms = {str(o['id']): np.isin(rm.geom_bodyid, list(o['body_ids'])) for o in scene.b.objects}
    _, staged_pj_pos, staged_pj_qadrs = resolve_staged_passive_joint_tracks(
        rm,
        source,
        expected_names=getattr(scene.b, 'monitored', None),
        controlled_joint_ids=set(int(j) for j in getattr(scene.b, 'jids', ())),
        scene_t=scene.t,
        coupling_contract=getattr(scene, 'coupling_contract', None),
        coupling_arrays=getattr(scene, 'coupling_arrays', None),
    )
    try:
        rm.vis.global_.offwidth = max(int(rm.vis.global_.offwidth), PANEL_W)
        rm.vis.global_.offheight = max(int(rm.vis.global_.offheight), PANEL_H)
        rd_sim = mujoco.MjData(rm)
        rd_staged = mujoco.MjData(rm)
        with contextlib.ExitStack() as stack:
            mj_renderer = stack.enter_context(mujoco.Renderer(rm, height=PANEL_H, width=PANEL_W))
            rgb_reader = stack.enter_context(
                SequentialVideoFrameReader(
                    rgb_video_path,
                    letterbox_fn=_letterbox_image,
                    fallback_decode_fn=_try_decode_video_frame,
                )
            )
            staged_reader = (
                stack.enter_context(
                    SequentialVideoFrameReader(
                        staged_vid_p,
                        letterbox_fn=_letterbox_image,
                        fallback_decode_fn=_try_decode_video_frame,
                    )
                )
                if staged_vid_p is not None
                else None
            )
            for t_act in sample_act_ts:
                step_idx = int(np.argmin(np.abs(act_times - t_act))) if act_times.size else 0
                t_ref = float(ref_times[step_idx]) if step_idx < ref_times.size else float(t_act)
                cam_pose = None
                src_pts_s = None
                src_frame_idx = None
                if (
                    camera_track is not None
                    and track_rel_t is not None
                    and float(track_rel_t[0]) - DEFAULT_CAMERA_TRACK_MAX_EXTRAP_S <= t_ref <= float(track_rel_t[-1]) + DEFAULT_CAMERA_TRACK_MAX_EXTRAP_S
                ):
                    cidx = int(np.argmin(np.abs(track_rel_t - t_ref)))
                    cam_pose = np.asarray(camera_track['poses'][cidx], dtype=np.float64)
                    src_pts_s = float(camera_track['pts'][cidx])
                    src_frame_idx = int(camera_track['frames'][cidx])

                # Panel 0: Real RGB
                rgb_tile = _extract_video_frame(
                    rgb_video_path, t_ref, PANEL_W, PANEL_H,
                    source_pts_s=src_pts_s, frame_index=src_frame_idx,
                    inner_size=inner_box, offset_xy=offset_xy,
                    reader=rgb_reader,
                )

                # Panel 1: Stage 3 Staged (pre-rendered video or zero-step MuJoCo pose)
                if staged_vid_p is not None:
                    staged_tile = _extract_video_frame(
                        staged_vid_p, t_ref, PANEL_W, PANEL_H,
                        source_pts_s=src_pts_s, frame_index=src_frame_idx,
                        inner_size=inner_box, offset_xy=offset_xy,
                        reader=staged_reader,
                    )
                else:
                    ref_idx = int(np.argmin(np.abs(scene.t - t_ref))) if scene.t.size else 0
                    mujoco.mj_resetData(rm, rd_staged)
                    for hi, h in enumerate(scene.b.hands):
                        h_pose = ref_arr['root_pose'][ref_idx, hi]
                        if _is_valid_se3(h_pose):
                            set_free(rm, rd_staged, h['free_id'], h_pose)
                    q_cmd = ref_arr['q_command'][ref_idx]
                    if np.isfinite(q_cmd).all():
                        rd_staged.qpos[scene.b.qadr] = q_cmd
                    for o in scene.b.objects:
                        oid = str(o['id'])
                        sidx = int(o['source_index'])
                        pose_mat = None
                        skip_reason: str | None = None
                        if oid in initial_only:
                            if obj_initial is not None and sidx < len(obj_initial) and _is_valid_se3(obj_initial[sidx]):
                                pose_mat = obj_initial[sidx]
                            else:
                                skip_reason = 'initial_only_missing_pose'
                        elif 'object_pose' in source:
                            is_ok = True if obj_valid is None else bool(obj_valid[ref_idx, sidx])
                            cand_pose = source['object_pose'][ref_idx, sidx]
                            if not is_ok:
                                skip_reason = 'object_valid_false'
                            elif not _is_valid_se3(cand_pose):
                                skip_reason = 'invalid_or_nonfinite_se3'
                            else:
                                pose_mat = cand_pose
                        else:
                            skip_reason = 'object_pose_missing'

                        if pose_mat is None:
                            rm.geom_rgba[object_geoms[oid], 3] = 0.0
                            r_key = (oid, skip_reason or 'invalid_pose')
                            staged_diag_counts[r_key] = staged_diag_counts.get(r_key, 0) + 1
                            if r_key not in logged_staged_warnings:
                                logged_staged_warnings.add(r_key)
                                _LOGGER.warning(
                                    'review_triptych: hiding staged object %r (%s) at ref_idx=%d t_ref=%.3fs',
                                    oid, r_key[1], ref_idx, t_ref,
                                )
                        else:
                            rm.geom_rgba[object_geoms[oid], 3] = original_alpha[object_geoms[oid]]
                            if o['free_id'] is not None:
                                set_free(rm, rd_staged, o['free_id'], pose_mat)
                    if staged_pj_qadrs:
                        apply_reference_passive_joints(rm, rd_staged, staged_pj_qadrs, staged_pj_pos[ref_idx])
                    _pose_visual_kinematics(rm, rd_staged)
                    staged_tile = _render_mujoco_panel(
                        mj_renderer, rd_staged, opt, PANEL_W, PANEL_H,
                        cam_pose=cam_pose, inner_box=inner_box, focal_px=focal_px,
                        affine_mat=affine_mat, offset_xy=offset_xy, free_cam=free_cam,
                    )

                # Panel 2: Independent Native Replay (ensure all object geoms are visible!)
                rm.geom_rgba[:, 3] = original_alpha
                if qpos_seq is not None and step_idx < qpos_seq.shape[0]:
                    mujoco.mj_resetData(rm, rd_sim)
                    rd_sim.qpos[:] = qpos_seq[step_idx]
                    rd_sim.time = float(act_times[step_idx])
                    _pose_visual_kinematics(rm, rd_sim)
                    sim_tile = _render_mujoco_panel(
                        mj_renderer, rd_sim, opt, PANEL_W, PANEL_H,
                        cam_pose=cam_pose, inner_box=inner_box, focal_px=focal_px,
                        affine_mat=affine_mat, offset_xy=offset_xy, free_cam=free_cam,
                    )
                else:
                    sim_tile = _draw_placeholder_tile(PANEL_W, PANEL_H, t_act, 'NO_SIM', 'missing_qpos')

                # Build top header overlay
                phase_lbl = _resolve_phase_label(scene.coupling_contract, t_ref)
                step_errs = per_step_obj_errs[step_idx] if step_idx < len(per_step_obj_errs) else {}
                if step_errs:
                    err_parts = [f'{oid}:{pe * 1000.0:.1f}mm/{re:.1f}deg' for oid, (pe, re) in sorted(step_errs.items())]
                    obj_err_str = ', '.join(err_parts[:3])
                else:
                    obj_err_str = 'unmeasured'

                load_parts: list[str] = []
                if step_idx < len(grasp_loads) and grasp_loads[step_idx] is not None:
                    load_parts.append(f'contact={grasp_loads[step_idx]:.2f}N')
                if step_idx < len(wrench_steps):
                    for side, ww in sorted(wrench_steps[step_idx].items()):
                        if ww.get('status') == 'known' and ww.get('force_norm_n') is not None:
                            load_parts.append(f'{side}={float(ww["force_norm_n"]):.2f}N')
                grasp_str = ' '.join(load_parts) if load_parts else 'unmeasured'

                canvas = Image.new('RGB', (total_w, total_h), (18, 20, 25))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle([0, 0, total_w - 1, HEADER_H - 1], fill=(16, 20, 28))
                draw.text((10, 5), f'act={t_act:.3f}s | ref={t_ref:.3f}s | phase={phase_lbl}', fill=(240, 244, 250), font=font)
                draw.text((10, 23), f'obj_err: {obj_err_str} | grasp_load: {grasp_str}', fill=(180, 215, 250), font=font)

                col_titles = (
                    f'Real RGB (f{src_frame_idx})' if src_frame_idx is not None else 'Real RGB',
                    'Stage 3 Staged',
                    f'Independent Native Replay (step={step_idx})',
                )
                for c_idx, (ctitle, tile) in enumerate(zip(col_titles, (rgb_tile, staged_tile, sim_tile))):
                    x0 = c_idx * PANEL_W
                    draw.rectangle([x0, HEADER_H, x0 + PANEL_W - 1, HEADER_H + COL_BAR_H - 1], fill=(28, 32, 42))
                    draw.text((x0 + 8, HEADER_H + 5), ctitle, fill=(225, 232, 240), font=font)
                    canvas.paste(tile, (x0, HEADER_H + COL_BAR_H))
                frames_out.append(canvas)

        if frames_out:
            # Always write a compact keyframe preview strip PNG for quick inspection
            key_idxs = sorted({0, len(frames_out) // 2, len(frames_out) - 1})
            strip = Image.new('RGB', (total_w, len(key_idxs) * total_h), (18, 20, 25))
            for k_i, f_i in enumerate(key_idxs):
                strip.paste(frames_out[f_i], (0, k_i * total_h))
            strip.save(preview_png, format='PNG', compress_level=3)
            video_status, video_error = _encode_mp4_frames(frames_out, video_mp4, total_w, total_h, fps_i)
        else:
            video_status, video_error = 'unavailable', 'zero_frames_rendered'
    except Exception as exc:
        video_status = 'unavailable'
        video_error = f'{type(exc).__name__}: {exc}'
    finally:
        rm.geom_rgba[:, 3] = original_alpha

    staged_render_diagnostics = [
        dict(object_id=oid, reason=reason, hidden_frames=cnt)
        for (oid, reason), cnt in sorted(staged_diag_counts.items())
    ]

    report_doc = dict(
        schema=REPORT_SCHEMA,
        local_state_consistency=local_state_consistency,
        prefix_qualified_range=prefix_qualified_range,
        uncovered=uncovered,
        object_error_stats=object_error_stats,
        wrist_wrench_peaks=wrist_wrench_peaks,
        smoothness_stats=smoothness_stats,
        staged_render_diagnostics=dict(
            occluded_or_invalid_objects=staged_render_diagnostics,
        ),
        human_review=dict(
            status='pending',
            verdict=None,
            overrides_physical_gate=False,
            note='Human visual review is tracked separately and never overrides physical failures, uncovered timelines, or missing metrics.',
        ),
        video=dict(
            path=str(video_mp4) if video_status == 'generated' else None,
            sha256=sha256(video_mp4) if (video_status == 'generated' and video_mp4.is_file()) else None,
            preview_path=str(preview_png) if preview_png.is_file() else None,
            status=video_status,
            fps=fps_i,
            frame_count=len(frames_out),
            width=total_w,
            height=total_h,
            error=video_error,
        ),
    )
    report_path = out_dir / 'REVIEW_DEVIATION_REPORT.json'
    write_json(report_path, report_doc)

    return dict(
        schema=REPORT_SCHEMA,
        report_path=str(report_path),
        report_sha256=sha256(report_path),
        video_path=str(video_mp4) if video_status == 'generated' else None,
        video_sha256=report_doc['video']['sha256'],
        preview_path=report_doc['video']['preview_path'],
        video_status=video_status,
        video_error=video_error,
        fps=fps_i,
        frame_count=len(frames_out),
        report=report_doc,
    )
