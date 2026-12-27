"""Dedicated-thread offscreen MuJoCo renderer, ``render_compare_sheet``, & ``render_watch_strip``."""
from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.review.closeup_roi import (
    DEFAULT_CAMERA_TRACK_TOL_S,
    DEFAULT_CLOSEUP_HEADLIGHT_GAIN,
    DEFAULT_INTERACTIVE_MAX_RENDER_DIM,
    MAX_RENDER_DIM,
    build_closeup_provenance_record,
    compute_aligned_roi_crop_box,
    draw_status_placeholder_tile,
    estimate_anchor_focus_3d,
    finalize_closeup_provenance,
    lookup_camera_frame,
    render_camera_matched_sim_crop,
    rescale_intrinsics_for_resize,
)

from .candidate import freeze_readonly, unfreeze_for_json
from .contact_diff import diff_contacts, normalize_contact_plan
from .sandbox import model_physics_fingerprint

VALID_VIEWS = ('rgb', 'camera', 'source', 'front', 'side', 'top', 'grasp')
VALID_SCALES = ('wide', 'manipulation', 'contact_closeup')
VALID_WATCH_MODES = ('rgb_and_staged', 'rgb_and_candidate', 'rgb', 'staged', 'candidate')

DEFAULT_WATCH_FPS = 2.0
DEFAULT_WATCH_MAX_FRAMES = 6
DEFAULT_MAX_FRAMES_LIMIT = 12
DEFAULT_WATCH_SIZE = (480, 270)
DEFAULT_COMPARE_PANEL_SIZE = (384, 216)
DEFAULT_NEAR_FIELD_CUTOFF_M = 0.05
DEFAULT_CAMERA_TRACK_MAX_EXTRAP_S = 0.05
TITLE_BAR_H = 22
# Provenance: pi/node_modules/@earendil-works/pi-coding-agent/dist/utils/image-resize-core.js:11-12 (maxHeight: 2000).
# Sheets taller than 2000 px trigger Pi SDK resize + PNG fallback; chunking rows below 2000 px keeps native panel sharpness and compact JPEG wire format.
PI_SDK_MAX_WIRE_IMAGE_HEIGHT_PX = 2000
MAX_PENETRATION_MARKERS = 3
_MAX_RENDERER_CACHE = 8
_VIEW_CAMERA_PRESETS: Mapping[str, tuple[float, float, float]] = MappingProxyType({
    'top': (90.0, -88.0, 1.05),
    'front': (0.0, -18.0, 1.0),
    'side': (90.0, -12.0, 1.0),
    'grasp': (45.0, -30.0, 0.72),
    'camera': (135.0, -28.0, 1.0),
    'source': (135.0, -28.0, 1.0),
})
DEFAULT_SCALE_ZOOM: Mapping[str, float] = MappingProxyType({
    'wide': 0.78,
    'manipulation': 1.0,
    'contact_closeup': 1.8,
})
_HULL_PALETTE = (
    np.array([0.22, 0.72, 0.96, 0.42], dtype=np.float32),
    np.array([0.96, 0.62, 0.20, 0.42], dtype=np.float32),
    np.array([0.30, 0.85, 0.48, 0.42], dtype=np.float32),
    np.array([0.86, 0.42, 0.92, 0.42], dtype=np.float32),
    np.array([0.96, 0.86, 0.25, 0.42], dtype=np.float32),
)


def _encode_wire_jpeg(sheet: Image.Image) -> tuple[str, str, int]:
    """Encode a composite sheet as Pillow default IJG JPEG for compact wire transport."""
    buf = io.BytesIO()
    sheet.convert('RGB').save(buf, format='JPEG', optimize=True)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode('ascii'), 'image/jpeg', len(raw)


def _encode_wire_jpeg_chunks(
    sheet: Image.Image,
    *,
    row_h: int,
    times_out: Sequence[float],
    max_height_px: int = PI_SDK_MAX_WIRE_IMAGE_HEIGHT_PX,
) -> list[dict[str, Any]]:
    """Split tall compare sheets along row boundaries so every wire chunk stays <= Pi SDK maxHeight."""
    n_rows = len(times_out)
    if sheet.height <= max_height_px or n_rows <= 1 or row_h <= 0:
        b64, mime, nbytes = _encode_wire_jpeg(sheet)
        return [{
            'wire_b64': b64,
            'wire_mime_type': mime,
            'wire_bytes': nbytes,
            'times_s': [float(t) for t in times_out],
            'width_px': int(sheet.width),
            'height_px': int(sheet.height),
        }]
    max_rows = max(1, int(max_height_px) // int(row_h))
    chunks: list[dict[str, Any]] = []
    for r0 in range(0, n_rows, max_rows):
        r1 = min(n_rows, r0 + max_rows)
        y0 = r0 * int(row_h)
        y1 = min(sheet.height, r1 * int(row_h))
        sub = sheet.crop((0, y0, sheet.width, y1))
        b64, mime, nbytes = _encode_wire_jpeg(sub)
        chunks.append({
            'wire_b64': b64,
            'wire_mime_type': mime,
            'wire_bytes': nbytes,
            'times_s': [float(t) for t in times_out[r0:r1]],
            'width_px': int(sub.width),
            'height_px': int(sub.height),
        })
    return chunks


class ShowReceipt:
    """Compact read-only receipt returned by ``ctx.show(...)`` / ``ctx.watch(...)``."""

    __slots__ = (
        'path', 'artifact_id', 'wire_b64', 'wire_mime_type', 'wire_bytes', 'wire_chunks',
        'times_s', 'views', 'focus', 'collision',
        'role', 'pinned', 'render_ms', 'png_bytes', 'clearances_by_time',
        'clearances_text', 'penetration_markers_drawn', 'camera_fallback', 'camera_statuses',
        'closeup_provenance', 'panel_headers',
        'missing_times_s', 'scale', 'compare', 'mode',
        'columns', 'sampled_times_s', 'native_step_range', 'is_three_way_complete',
        'candidate_id', 'compiled_digest', 'contact_plan_digest', 'contact_overlay_counts',
        'contact_diff_summary', 'receipt_seq',
    )

    def __init__(
        self,
        *,
        path: str,
        artifact_id: str,
        wire_b64: str,
        wire_mime_type: str = 'image/jpeg',
        wire_bytes: int = 0,
        wire_chunks: Sequence[Mapping[str, Any]] | None = None,
        times_s: Sequence[float],
        views: Sequence[str],
        focus: str = 'auto',
        collision: bool = False,
        role: str = 'diagnostic',
        pinned: bool = False,
        render_ms: float = 0.0,
        png_bytes: int = 0,
        clearances_by_time: Sequence[Mapping[str, Any]] = (),
        clearances_text: str = '',
        penetration_markers_drawn: int = 0,
        camera_fallback: bool = False,
        camera_statuses: Sequence[Mapping[str, Any]] = (),
        closeup_provenance: Sequence[Mapping[str, Any]] = (),
        panel_headers: Sequence[str] = (),
        missing_times_s: Sequence[Mapping[str, Any]] = (),
        scale: str | None = None,
        compare: Sequence[str] | None = None,
        mode: str | None = None,
        columns: Sequence[str] | None = None,
        sampled_times_s: Sequence[float] | None = None,
        native_step_range: Sequence[int] | None = None,
        is_three_way_complete: bool | None = None,
        candidate_id: str | None = None,
        compiled_digest: str | None = None,
        contact_plan_digest: str | None = None,
        contact_overlay_counts: Mapping[str, int] | None = None,
        contact_diff_summary: Mapping[str, Any] | None = None,
        receipt_seq: int | None = None,
    ):
        step_rng_norm: tuple[int, int] | None = None
        if isinstance(native_step_range, (list, tuple)) and len(native_step_range) == 2:
            s0, s1 = native_step_range[0], native_step_range[1]
            if not isinstance(s0, bool) and not isinstance(s1, bool) and s0 is not None and s1 is not None:
                step_rng_norm = (int(s0), int(s1))
        chunks_norm = (
            freeze_readonly([dict(ch) for ch in wire_chunks])
            if wire_chunks
            else freeze_readonly([{
                'wire_b64': str(wire_b64),
                'wire_mime_type': str(wire_mime_type or 'image/jpeg'),
                'wire_bytes': int(wire_bytes),
                'times_s': [round(float(t), 4) for t in times_s],
            }])
        )
        vals = dict(
            path=str(path),
            artifact_id=str(artifact_id),
            wire_b64=str(wire_b64),
            wire_mime_type=str(wire_mime_type or 'image/jpeg'),
            wire_bytes=int(wire_bytes),
            wire_chunks=chunks_norm,
            times_s=tuple(round(float(t), 4) for t in times_s),
            views=tuple(str(v) for v in views),
            focus=str(focus),
            collision=bool(collision),
            role=str(role),
            pinned=bool(pinned),
            render_ms=round(float(render_ms), 2),
            png_bytes=int(png_bytes),
            clearances_by_time=freeze_readonly(list(clearances_by_time)),
            clearances_text=str(clearances_text),
            penetration_markers_drawn=int(penetration_markers_drawn),
            camera_fallback=bool(camera_fallback),
            camera_statuses=freeze_readonly(list(camera_statuses)),
            closeup_provenance=freeze_readonly(list(closeup_provenance)),
            panel_headers=tuple(str(h) for h in panel_headers),
            missing_times_s=freeze_readonly(list(missing_times_s)),
            scale=str(scale) if scale is not None else None,
            compare=tuple(str(c) for c in compare) if compare is not None else None,
            mode=str(mode) if mode is not None else None,
            columns=tuple(str(c) for c in columns) if columns is not None else None,
            sampled_times_s=tuple(round(float(t), 4) for t in sampled_times_s) if sampled_times_s is not None else None,
            native_step_range=step_rng_norm,
            is_three_way_complete=bool(is_three_way_complete) if is_three_way_complete is not None else None,
            candidate_id=str(candidate_id).strip() if (candidate_id is not None and str(candidate_id).strip()) else None,
            compiled_digest=str(compiled_digest).strip() if (compiled_digest is not None and str(compiled_digest).strip()) else None,
            contact_plan_digest=str(contact_plan_digest).strip() if (contact_plan_digest is not None and str(contact_plan_digest).strip()) else None,
            contact_overlay_counts=freeze_readonly(dict(contact_overlay_counts)) if isinstance(contact_overlay_counts, Mapping) else None,
            contact_diff_summary=freeze_readonly(dict(contact_diff_summary)) if isinstance(contact_diff_summary, Mapping) else None,
            receipt_seq=int(receipt_seq) if receipt_seq is not None else None,
        )
        for k, v in vals.items():
            object.__setattr__(self, k, v)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('ShowReceipt is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('ShowReceipt is read-only')

    def to_metadata_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(
            path=self.path,
            artifact_id=self.artifact_id,
            times_s=list(self.times_s),
            views=list(self.views),
            focus=self.focus,
            collision=self.collision,
            role=self.role,
            pinned=self.pinned,
            render_ms=self.render_ms,
            png_bytes=self.png_bytes,
            wire_bytes=self.wire_bytes,
            wire_mime_type=self.wire_mime_type,
            clearances_text=self.clearances_text,
            penetration_markers_drawn=self.penetration_markers_drawn,
            camera_fallback=self.camera_fallback,
            panel_headers=list(self.panel_headers),
            candidate_id=self.candidate_id,
            compiled_digest=self.compiled_digest,
            contact_plan_digest=self.contact_plan_digest,
        )
        if self.contact_overlay_counts is not None:
            out['contact_overlay_counts'] = unfreeze_for_json(self.contact_overlay_counts)
        if self.contact_diff_summary is not None:
            out['contact_diff_summary'] = unfreeze_for_json(self.contact_diff_summary)
        if self.camera_statuses:
            out['camera_statuses'] = unfreeze_for_json(self.camera_statuses)
        if self.closeup_provenance:
            out['closeup_provenance'] = unfreeze_for_json(self.closeup_provenance)
        if self.missing_times_s:
            out['missing_times_s'] = unfreeze_for_json(self.missing_times_s)
        if self.scale is not None:
            out['scale'] = self.scale
        if self.compare is not None:
            out['compare'] = list(self.compare)
        if self.columns is not None:
            out['columns'] = list(self.columns)
        if self.sampled_times_s is not None:
            out['sampled_times_s'] = list(self.sampled_times_s)
        if self.native_step_range is not None:
            out['native_step_range'] = list(self.native_step_range)
        if self.is_three_way_complete is not None:
            out['is_three_way_complete'] = self.is_three_way_complete
        if self.mode is not None:
            out['mode'] = self.mode
        if self.receipt_seq is not None:
            out['receipt_seq'] = self.receipt_seq
        return out

    def __repr__(self) -> str:
        t_lbl = ','.join(f'{t:.2f}s' for t in self.times_s)
        return (
            f"ShowReceipt(artifact_id={self.artifact_id!r}, t=[{t_lbl}], views={list(self.views)}, "
            f"focus={self.focus!r}, collision={self.collision}, render_ms={self.render_ms:.1f}, "
            f"png_bytes={self.png_bytes}, wire_bytes={self.wire_bytes})"
        )


def compute_top_clearances(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    k: int = 5,
    dist_cutoff_m: float = DEFAULT_NEAR_FIELD_CUTOFF_M,
) -> list[dict[str, Any]]:
    """Compute top-k nearest non-same-body geom clearances via ``mj_geomDistance``."""
    ngeom = int(model.ngeom)
    pairs: list[dict[str, Any]] = []
    fromto = np.zeros(6, dtype=np.float64)
    for g1 in range(ngeom):
        if int(model.geom_contype[g1]) == 0 and int(model.geom_conaffinity[g1]) == 0:
            continue
        b1 = int(model.geom_bodyid[g1])
        for g2 in range(g1 + 1, ngeom):
            if int(model.geom_contype[g2]) == 0 and int(model.geom_conaffinity[g2]) == 0:
                continue
            b2 = int(model.geom_bodyid[g2])
            if b1 == b2:
                continue
            if int(model.body_parentid[b1]) == b2 or int(model.body_parentid[b2]) == b1:
                continue
            fromto.fill(0.0)
            dist = float(mujoco.mj_geomDistance(model, data, g1, g2, float(dist_cutoff_m), fromto))
            if math.isfinite(dist) and dist < float(dist_cutoff_m):
                n1 = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f'g{g1}')
                n2 = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f'g{g2}')
                mid = (0.5 * (fromto[:3] + fromto[3:6])).tolist()
                pairs.append(dict(geom_a=n1, geom_b=n2, dist_m=round(dist, 6), pos=mid))
    pairs.sort(key=lambda r: float(r['dist_m']))
    return pairs[:max(0, int(k))]


def _draw_placeholder_tile(width: int, height: int, time_s: float, reason: str, *, tag: str) -> Image.Image:
    img = Image.new('RGB', (width, height), (28, 32, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(110, 120, 138), width=2)
    font = ImageFont.load_default()
    draw.text((14, max(12, height // 2 - 14)), f'{tag} ({reason})' if reason else tag, fill=(235, 190, 90), font=font)
    draw.text((14, max(28, height // 2 + 4)), f't={time_s:.3f}s', fill=(195, 205, 220), font=font)
    return img


def _apply_snapshot_to_data(rm: mujoco.MjModel, rd: mujoco.MjData, snap: Mapping[str, Any], t_s: float) -> None:
    mujoco.mj_resetData(rm, rd)
    if snap.get('integration_state') is not None or snap.get('full_state') is not None:
        raw_st = snap.get('integration_state') if snap.get('integration_state') is not None else snap.get('full_state')
        fs_arr = np.asarray(raw_st, dtype=np.float64).reshape(-1)
        int_sz = int(mujoco.mj_stateSize(rm, mujoco.mjtState.mjSTATE_INTEGRATION))
        fp_sz = int(mujoco.mj_stateSize(rm, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        if fs_arr.size == int_sz:
            mujoco.mj_setState(rm, rd, fs_arr, mujoco.mjtState.mjSTATE_INTEGRATION)
        elif fs_arr.size == fp_sz:
            mujoco.mj_setState(rm, rd, fs_arr, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    else:
        if snap.get('qpos') is not None:
            rd.qpos[:] = np.asarray(snap['qpos'], dtype=np.float64)
        if snap.get('qvel') is not None:
            rd.qvel[:] = np.asarray(snap['qvel'], dtype=np.float64)
        if snap.get('ctrl') is not None and int(rm.nu) > 0:
            rd.ctrl[:] = np.asarray(snap['ctrl'], dtype=np.float64)
        rd.time = float(t_s)
    mujoco.mj_forward(rm, rd)


def _snapshots_distinct(snap_a: Mapping[str, Any] | None, snap_b: Mapping[str, Any] | None) -> bool:
    if snap_a is None or snap_b is None:
        return True
    if snap_a is snap_b:
        return False
    compared = False
    for key in ('integration_state', 'full_state', 'qpos', 'ctrl', 'mocap_pos', 'mocap_quat'):
        va, vb = snap_a.get(key), snap_b.get(key)
        if va is not None and vb is not None:
            aa = np.asarray(va, dtype=np.float64).ravel()
            ab = np.asarray(vb, dtype=np.float64).ravel()
            if aa.shape != ab.shape:
                return True
            compared = True
            if not np.allclose(aa, ab, atol=1e-9, rtol=0.0):
                return True
    return False


def _make_free_camera(center: np.ndarray, radius: float, *, azimuth: float, elevation: float, distance_scale: float = 2.3) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = center
    cam.distance = max(0.15, float(radius) * float(distance_scale))
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _resolve_focus_center_radius(model: mujoco.MjModel, data: mujoco.MjData, focus: str = 'auto') -> tuple[np.ndarray, float]:
    fl = str(focus or 'auto').strip().lower()
    body_ids: list[int] = []
    if fl != 'auto':
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(focus).strip())
        if bid > 0:
            body_ids = [int(bid)]
        else:
            body_ids = [b for b in range(1, int(model.nbody)) if fl in str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').lower()]
    if not body_ids:
        body_ids = [b for b in range(1, int(model.nbody)) if int(model.body_dofnum[b]) > 0 or int(model.body_mocapid[b]) >= 0]
    if not body_ids:
        ext = float(model.stat.extent) if (math.isfinite(float(model.stat.extent)) and float(model.stat.extent) > 0.0) else 0.5
        return np.asarray(model.stat.center, dtype=np.float64).reshape(3), max(0.15, 0.5 * ext)
    pts = [np.asarray(data.xpos[b], dtype=np.float64) for b in body_ids]
    arr = np.stack(pts, axis=0)
    center = 0.5 * (arr.min(axis=0) + arr.max(axis=0))
    radius = max(0.12, 0.5 * float(np.linalg.norm(arr.max(axis=0) - arr.min(axis=0))) + 0.08)
    return center, min(1.5, radius)


def _inject_markers(renderer: mujoco.Renderer, markers: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {'blue': 0, 'green': 0, 'yellow': 0, 'red': 0, 'total': 0}
    eye3 = np.eye(3, dtype=np.float64).ravel()
    sphere_type = int(mujoco.mjtGeom.mjGEOM_SPHERE)
    for m in markers:
        if renderer.scene.ngeom >= renderer.scene.maxgeom:
            break
        pos_raw = m.get('pos_world_m') or m.get('pos')
        if pos_raw is None:
            continue
        pos = np.asarray(pos_raw, dtype=np.float64).reshape(-1)
        if pos.size != 3 or not np.all(np.isfinite(pos)):
            continue
        ck = str(m.get('color') or 'blue')
        rgba = np.asarray(m.get('rgba') or [0.22, 0.55, 0.98, 0.9], dtype=np.float32).reshape(4)
        mujoco.mjv_initGeom(
            renderer.scene.geoms[renderer.scene.ngeom],
            sphere_type,
            np.array([0.006, 0.0, 0.0], dtype=np.float64),
            pos,
            eye3,
            rgba,
        )
        renderer.scene.ngeom += 1
        counts[ck] = counts.get(ck, 0) + 1
        counts['total'] += 1
    return counts


def _unpack_rgb_frame_and_meta(
    rgb_frame: Any,
    *,
    expected_camera_wh: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Normalize raw RGB resolver output (structured dict, PIL Image, ndarray, or None).

    P1-4 fixes:
    - Respects explicit `delivered=False` (never promotes placeholder tiles to delivered).
    - Flags unwrapped low-resolution inputs (< 0.5x `expected_camera_wh`) as `is_native=False`
      so close-ups never silently upscale thumbnails as native RGB.
    - Always reports actual `image` pixel size as authoritative crop bounds.
    """
    base: dict[str, Any] = {
        'image': None,
        'delivered': False,
        'is_native': False,
        'status': 'unavailable',
        'native_wh': None,
        'frame_index': None,
        'source_pts_s': None,
        'camera_status': None,
        'camera_time_error_s': None,
    }
    if rgb_frame is None:
        return base
    if isinstance(rgb_frame, Mapping):
        explicit_deliv = rgb_frame.get('delivered')
        base['status'] = str(rgb_frame.get('status') or ('delivered' if rgb_frame.get('rgb') is not None else 'unavailable'))
        base['frame_index'] = rgb_frame.get('frame_index')
        base['source_pts_s'] = rgb_frame.get('source_pts_s')
        base['camera_status'] = rgb_frame.get('camera_status')
        base['camera_time_error_s'] = rgb_frame.get('camera_time_error_s')
        nwh = rgb_frame.get('native_wh')
        if isinstance(nwh, (list, tuple)) and len(nwh) == 2 and int(nwh[0]) > 0 and int(nwh[1]) > 0:
            base['native_wh'] = (int(nwh[0]), int(nwh[1]))
        if explicit_deliv is False:
            return base
        payload = rgb_frame.get('rgb') if rgb_frame.get('rgb') is not None else rgb_frame.get('image')
        if payload is None:
            return base
        im = _raw_to_pil_rgb(payload)
        if im is not None:
            base['image'] = im
            base['delivered'] = True
            base['is_native'] = bool(rgb_frame.get('is_native', False))
            if base['is_native']:
                base['native_wh'] = (int(im.width), int(im.height))
        return base
    im = _raw_to_pil_rgb(rgb_frame)
    if im is not None:
        base['image'] = im
        base['delivered'] = True
        is_downscaled = bool(
            expected_camera_wh is not None
            and expected_camera_wh[0] > 0
            and expected_camera_wh[1] > 0
            and (int(im.width) < int(expected_camera_wh[0]) * 0.5 or int(im.height) < int(expected_camera_wh[1]) * 0.5)
        )
        base['is_native'] = not is_downscaled
        base['status'] = 'non_native_input' if is_downscaled else 'delivered'
        base['native_wh'] = (int(im.width), int(im.height))
    return base


def _raw_to_pil_rgb(rgb_frame: Any) -> Image.Image | None:
    if isinstance(rgb_frame, Image.Image):
        return rgb_frame.convert('RGB')
    if isinstance(rgb_frame, np.ndarray):
        arr = np.asarray(rgb_frame)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            if arr.dtype != np.uint8:
                arr = np.clip(arr[..., :3] * (255.0 if float(np.max(arr)) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            else:
                arr = arr[..., :3]
            return Image.fromarray(arr)
    return None


def _decode_rgb_image(rgb_frame: Any, width: int, height: int) -> Image.Image | None:
    info = _unpack_rgb_frame_and_meta(rgb_frame)
    im = info.get('image')
    if im is None:
        return None
    return im.resize((width, height), Image.Resampling.BILINEAR)


class PersistentRenderer:
    """Dedicated single-thread offscreen MuJoCo renderer caching only ``(model, data)``."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wb-render')
        self._cache: OrderedDict[tuple[str, int, int], tuple[mujoco.MjModel, mujoco.MjData]] = OrderedDict()
        self._closed = False

    def _ensure_model_data_on_thread(
        self,
        model: mujoco.MjModel,
        model_key: str,
        width: int,
        height: int,
    ) -> tuple[mujoco.MjModel, mujoco.MjData]:
        key = (str(model_key), int(width), int(height))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        rm = copy.copy(model)
        rm.vis.global_.offwidth = max(int(rm.vis.global_.offwidth), int(width))
        rm.vis.global_.offheight = max(int(rm.vis.global_.offheight), int(height))
        # Visual-only headlight consistency on isolated offscreen render copy (never mutates physics model)
        hg = float(DEFAULT_CLOSEUP_HEADLIGHT_GAIN)
        if math.isfinite(hg) and hg > 0.0:
            rm.vis.headlight.active = 1
            rm.vis.headlight.ambient[:] = np.clip(np.asarray(rm.vis.headlight.ambient, dtype=np.float32) * hg, 0.0, 1.0)
            rm.vis.headlight.diffuse[:] = np.clip(np.asarray(rm.vis.headlight.diffuse, dtype=np.float32) * hg, 0.0, 1.0)
            rm.vis.headlight.specular[:] = np.clip(np.asarray(rm.vis.headlight.specular, dtype=np.float32) * hg, 0.0, 1.0)
        rd = mujoco.MjData(rm)
        self._cache[key] = (rm, rd)
        while len(self._cache) > _MAX_RENDERER_CACHE:
            self._cache.popitem(last=False)
        return rm, rd

    def _render_compare_on_thread(
        self,
        *,
        model: mujoco.MjModel,
        model_key: str,
        rows: Sequence[Mapping[str, Any]],
        compare_columns: tuple[str, ...],
        scale: str,
        focus: str,
        collision: bool,
        width: int,
        height: int,
        out_path: Path,
        camera_name: str | None,
        label: str | None,
        contact_plan: Any | None,
        expected_compiled_digest: str | None,
        actual_compiled_digest: str | None,
        expected_candidate_id: str | None,
        actual_candidate_id: str | None,
        lookup: Mapping[str, Any] | None,
        rgb_resolver: Callable[[float], Any] | None,
        camera_track: Mapping[str, Any] | None = None,
        binding: Any | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        rm, rd = self._ensure_model_data_on_thread(model, model_key, width, height)
        needs_gl = any(c.strip().lower() != 'rgb' for c in compare_columns)
        renderer = mujoco.Renderer(rm, height=int(height), width=int(width)) if needs_gl else None
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 1
        opt.geomgroup[3] = 1 if collision else 0

        saved_rgba = None
        if collision:
            saved_rgba = rm.geom_rgba.copy()
            for g in range(int(rm.ngeom)):
                if (int(rm.geom_contype[g]) or int(rm.geom_conaffinity[g])) and (int(rm.geom_group[g]) == 3 or float(rm.geom_rgba[g, 3]) < 0.05):
                    rm.geom_rgba[g] = _HULL_PALETTE[(int(rm.geom_bodyid[g]) + g) % len(_HULL_PALETTE)]

        cp_digest = None
        cp_digest_short = None
        if contact_plan is not None:
            norm_cp = normalize_contact_plan(contact_plan)
            cp_digest = norm_cp.get('contact_plan_digest')
            cp_digest_short = norm_cp.get('contact_plan_digest_short')

        col_lowers = [c.strip().lower() for c in compare_columns]
        has_3_distinct_cols = ('rgb' in col_lowers) and ('staged' in col_lowers) and any(c in ('sim', 'candidate', 'actual') for c in col_lowers)
        has_rgb_sim_cols = (
            ('rgb' in col_lowers)
            and any(c in ('sim', 'candidate', 'actual') for c in col_lowers)
            and len(col_lowers) == len(set(col_lowers))
        )
        tile_h = int(height) + TITLE_BAR_H
        sheet = Image.new('RGB', (len(compare_columns) * int(width), len(rows) * tile_h), (18, 20, 25))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()

        inner_box: tuple[int, int] | None = None
        focal_px: float | None = None
        affine_mat: list[float] | None = None
        offset_xy: tuple[int, int] | None = None
        track_rel_t: np.ndarray | None = None
        track_poses: np.ndarray | None = None
        rt_helpers: tuple[Any, Any, Any] | None = None
        if isinstance(camera_track, Mapping):
            try:
                import core  # noqa: F401
                from library.review_triptych import (
                    _is_valid_se3,
                    _letterbox_image,
                    _render_mujoco_panel,
                    _source_projection,
                )

                t_arr = np.asarray(camera_track['times'], dtype=np.float64).reshape(-1)
                poses_arr = np.asarray(camera_track['poses'], dtype=np.float64)
                if t_arr.size > 0 and poses_arr.shape == (t_arr.size, 4, 4):
                    inner_box, focal_px, affine_mat = _source_projection(
                        camera_track['K'], camera_track['size'], (int(width), int(height))
                    )
                    offset_xy = ((int(width) - inner_box[0]) // 2, (int(height) - inner_box[1]) // 2)
                    track_rel_t = t_arr - float(t_arr[0])
                    track_poses = poses_arr
                    rt_helpers = (_is_valid_se3, _render_mujoco_panel, _letterbox_image)
            except Exception:
                inner_box = focal_px = affine_mat = offset_xy = track_rel_t = track_poses = None
                rt_helpers = None

        times_out: list[float] = []
        sampled_times_s: list[float] = []
        missing_times_s: list[dict[str, Any]] = []
        clearances_by_time: list[dict[str, Any]] = []
        clearances_lines: list[str] = []
        panel_headers: list[str] = []
        overlay_counts: dict[str, int] | None = {'blue': 0, 'green': 0, 'yellow': 0, 'red': 0, 'total': 0} if contact_plan is not None else None
        contact_diff_per_time: list[dict[str, Any]] = []
        closeup_provenance: list[dict[str, Any]] = []
        camera_statuses: list[dict[str, Any]] = []
        max_pen_markers = 0
        camera_fallback = False
        is_closeup = (scale == 'contact_closeup')

        sheet_has_distinct_sim = any(
            _snapshots_distinct(
                r.get('staged') if isinstance(r.get('staged'), Mapping) else None,
                r.get('sim') if isinstance(r.get('sim'), Mapping) else (r.get('candidate') if isinstance(r.get('candidate'), Mapping) else None),
            )
            for r in rows
            if (
                isinstance(r.get('staged'), Mapping)
                and (isinstance(r.get('sim'), Mapping) or isinstance(r.get('candidate'), Mapping))
            )
        )

        try:
            for r_idx, row in enumerate(rows):
                t_s = float(row.get('time_s', 0.0))
                times_out.append(round(t_s, 6))
                staged_snap = row.get('staged') if isinstance(row.get('staged'), Mapping) else None
                sim_snap = row.get('sim') if isinstance(row.get('sim'), Mapping) else (row.get('candidate') if isinstance(row.get('candidate'), Mapping) else None)
                row_sim_distinct = _snapshots_distinct(staged_snap, sim_snap)
                # At formal reset (t=0.0s), a genuine candidate rollout starts at the exact same
                # initial pose as staged while diverging on subsequent rows; allow that boundary
                # coincidence only when sim_snap is a separate snapshot object AND the sheet
                # contains at least one genuinely distinct sim row.
                coincident_formal_reset = bool(
                    (not row_sim_distinct)
                    and sim_snap is not None
                    and staged_snap is not None
                    and sim_snap is not staged_snap
                    and t_s >= 0.0
                    and round(t_s, 6) == 0.0
                    and sheet_has_distinct_sim
                )
                sim_distinct = bool(row_sim_distinct or coincident_formal_reset)

                cam_frame = lookup_camera_frame(camera_track, t_s, tol_s=DEFAULT_CAMERA_TRACK_TOL_S)
                cam_status = str(cam_frame['camera_status'])
                cam_err_s = cam_frame['camera_time_error_s']
                camera_statuses.append({
                    'time_s': round(t_s, 6),
                    'camera_status': cam_status,
                    'camera_aligned': bool(cam_frame['camera_aligned']),
                    'camera_time_error_s': cam_err_s,
                    'source_frame': cam_frame['frame_index'],
                    'source_pts_s': cam_frame['source_pts_s'],
                })

                # Resolve RGB once per row so RGB / Staged / Sim share the exact same source frame & pixel ROI box.
                row_rgb_info: dict[str, Any] | None = None
                if 'rgb' in col_lowers:
                    raw_rgb = row.get('rgb_frame')
                    if raw_rgb is None and callable(rgb_resolver):
                        raw_rgb = rgb_resolver(t_s)
                    row_rgb_info = _unpack_rgb_frame_and_meta(raw_rgb, expected_camera_wh=cam_frame.get('camera_size_wh'))

                # Compute anchor-first ROI box ONCE per row when scale == 'contact_closeup'
                # (anchors on staged_snap whenever present so a drifted candidate never pulls ROI off the real human hand).
                row_roi: dict[str, Any] = {'valid': False, 'crop_box_xyxy': None, 'norm_box': None, 'K_crop': None}
                row_nat_wh: tuple[int, int] | None = None
                row_K_nat: np.ndarray | None = None
                row_focus_label = str(focus or 'auto').strip() or 'auto'
                if is_closeup:
                    anchor_snap = staged_snap if staged_snap is not None else sim_snap
                    if anchor_snap is not None:
                        _apply_snapshot_to_data(rm, rd, anchor_snap, t_s)
                        f_ctr, f_rad, row_focus_label = estimate_anchor_focus_3d(rm, rd, focus=focus, binding=binding)
                    else:
                        f_ctr, f_rad = _resolve_focus_center_radius(rm, rd, focus)
                    # P1-4 fix: actual decoded PIL image dimensions are authoritative crop bounds!
                    if row_rgb_info is not None and row_rgb_info.get('is_native') and row_rgb_info.get('image') is not None:
                        im_chk = row_rgb_info['image']
                        row_nat_wh = (int(im_chk.width), int(im_chk.height))
                    elif cam_frame.get('camera_size_wh') is not None:
                        row_nat_wh = tuple(cam_frame['camera_size_wh'])
                    if cam_frame['camera_aligned'] and cam_frame['K'] is not None and cam_frame['T_world_camera'] is not None and row_nat_wh is not None:
                        row_K_nat = np.asarray(cam_frame['K'], dtype=np.float64).copy()
                        cwh = cam_frame.get('camera_size_wh')
                        if cwh is not None and (int(cwh[0]) != int(row_nat_wh[0]) or int(cwh[1]) != int(row_nat_wh[1])):
                            row_K_nat = rescale_intrinsics_for_resize(row_K_nat, (int(cwh[0]), int(cwh[1])), row_nat_wh)
                        row_roi = compute_aligned_roi_crop_box(
                            f_ctr,
                            f_rad,
                            cam_frame['T_world_camera'],
                            row_K_nat,
                            int(row_nat_wh[0]),
                            int(row_nat_wh[1]),
                            target_wh=(int(width), int(height)),
                        )

                row_rgb_ok = False
                row_staged_ok = False
                row_sim_ok = False

                for c_idx, col_tok in enumerate(compare_columns):
                    col_l = col_tok.strip().lower()
                    x0, y0 = c_idx * int(width), r_idx * tile_h
                    hdr_suffix = ''
                    if col_l == 'rgb':
                        info_r = row_rgb_info if row_rgb_info is not None else _unpack_rgb_frame_and_meta(None)
                        im_raw = info_r.get('image')
                        is_nat = bool(info_r.get('is_native'))
                        r_stat = str(info_r.get('status') or 'unavailable')
                        if is_closeup:
                            if not info_r.get('delivered') or im_raw is None:
                                tile = draw_status_placeholder_tile(
                                    int(width), int(height),
                                    time_s=t_s,
                                    status_tag='RGB_DECODE_FAILED',
                                    detail=f'status={r_stat}',
                                )
                                hdr_suffix = ' [RGB_DECODE_FAILED]'
                                missing_times_s.append(dict(requested_time_s=round(t_s, 6), channel='rgb', reason=r_stat))
                            elif not is_nat:
                                # Strict §3.3 rule: NEVER upscale 384x216 thumbnail and claim native close-up!
                                tile = draw_status_placeholder_tile(
                                    int(width), int(height),
                                    time_s=t_s,
                                    status_tag='NON_NATIVE_FALLBACK',
                                    detail=f'{im_raw.width}x{im_raw.height} (not native)',
                                )
                                hdr_suffix = f' [non-native {im_raw.width}x{im_raw.height}]'
                                missing_times_s.append(dict(
                                    requested_time_s=round(t_s, 6),
                                    channel='rgb',
                                    reason='non_native_thumbnail_fallback',
                                    delivered_wh=[int(im_raw.width), int(im_raw.height)],
                                ))
                            elif row_roi['valid'] and row_roi['crop_box_xyxy'] is not None:
                                cx0, cy0, cx1, cy1 = row_roi['crop_box_xyxy']
                                tile = im_raw.crop((cx0, cy0, cx1, cy1)).resize((int(width), int(height)), Image.Resampling.LANCZOS)
                                hdr_suffix = f' [roi:{row_focus_label}]'
                                row_rgb_ok = True
                            else:
                                if rt_helpers is not None and inner_box is not None and offset_xy is not None:
                                    tile = rt_helpers[2](im_raw, int(width), int(height), inner_size=inner_box, offset_xy=offset_xy)
                                else:
                                    tile = im_raw.resize((int(width), int(height)), Image.Resampling.BILINEAR)
                                unproj_lbl = 'roi_out_of_view' if cam_status == 'aligned' else cam_status
                                hdr_suffix = f' [{unproj_lbl}]'
                                row_rgb_ok = True
                        else:
                            if info_r.get('delivered') and im_raw is not None:
                                if is_nat and rt_helpers is not None and inner_box is not None and offset_xy is not None:
                                    tile = rt_helpers[2](im_raw, int(width), int(height), inner_size=inner_box, offset_xy=offset_xy)
                                else:
                                    tile = im_raw.resize((int(width), int(height)), Image.Resampling.BILINEAR)
                                if not is_nat:
                                    hdr_suffix = f' [non-native {im_raw.width}x{im_raw.height}]'
                                row_rgb_ok = True
                            else:
                                tile = _draw_placeholder_tile(int(width), int(height), t_s, r_stat, tag='NO_RGB')
                                missing_times_s.append(dict(requested_time_s=round(t_s, 6), channel='rgb', reason=r_stat))
                    else:
                        is_staged = (col_l == 'staged')
                        is_sim_col = col_l in ('sim', 'candidate', 'actual')
                        snap = staged_snap if is_staged else (sim_snap if is_sim_col else (sim_snap if sim_snap is not None else staged_snap))
                        ch_lbl = col_l
                        if snap is None:
                            tile = _draw_placeholder_tile(int(width), int(height), t_s, f'no_{ch_lbl}', tag=f'NO_{ch_lbl.upper()}')
                            missing_times_s.append(dict(requested_time_s=round(t_s, 6), channel=ch_lbl, reason=f'no_{ch_lbl}'))
                        else:
                            snap_t = snap.get('time_s')
                            time_ok = (snap_t is None) or (abs(float(snap_t) - t_s) <= DEFAULT_CAMERA_TRACK_MAX_EXTRAP_S + 1e-6)
                            if is_sim_col and not sim_distinct:
                                missing_times_s.append(dict(requested_time_s=round(t_s, 6), channel='sim', reason='duplicate_of_staged'))
                            elif not time_ok:
                                missing_times_s.append(dict(requested_time_s=round(t_s, 6), channel=ch_lbl, reason='time_mismatch'))
                            else:
                                if is_staged:
                                    row_staged_ok = True
                                else:
                                    row_sim_ok = True

                            _apply_snapshot_to_data(rm, rd, snap, t_s)
                            top5 = compute_top_clearances(rm, rd, k=5, dist_cutoff_m=DEFAULT_NEAR_FIELD_CUTOFF_M)
                            clearances_by_time.append(dict(time_s=round(t_s, 4), channel=ch_lbl, pairs=top5))
                            if top5:
                                clearances_lines.append(f't={t_s:.2f}s[{ch_lbl}]:{top5[0]["geom_a"]}<->{top5[0]["geom_b"]}={top5[0]["dist_m"]*1000:.1f}mm')

                            markers: list[dict[str, Any]] = []
                            if contact_plan is not None:
                                is_sim_measured_col = bool(
                                    (not is_staged)
                                    and (snap is sim_snap)
                                    and sim_distinct
                                    and time_ok
                                )
                                is_sim_bound = bool(is_sim_measured_col and (actual_compiled_digest or snap.get('compiled_digest')))
                                diff_res = diff_contacts(
                                    contact_plan,
                                    dict(
                                        contacts=list(snap.get('contacts') or ()),
                                        near_pairs=list(snap.get('near_pairs') or ()),
                                        compiled_digest=snap.get('compiled_digest') if is_sim_bound else None,
                                        candidate_id=snap.get('candidate_id') if is_sim_measured_col else None,
                                    ),
                                    model=rm,
                                    data=rd,
                                    lookup=lookup,
                                    expected_compiled_digest=expected_compiled_digest if is_sim_bound else None,
                                    actual_compiled_digest=actual_compiled_digest if is_sim_bound else None,
                                    expected_candidate_id=expected_candidate_id if is_sim_measured_col else None,
                                    actual_candidate_id=actual_candidate_id if is_sim_measured_col else None,
                                )
                                markers = list(diff_res.get('render_markers') or ())
                                regimes = diff_res.get('regimes') or {}
                                contact_diff_per_time.append(
                                    dict(
                                        time_s=round(t_s, 6),
                                        channel=ch_lbl,
                                        is_sim_channel=is_sim_measured_col,
                                        is_sim_bound=is_sim_bound,
                                        missing=diff_res.get('missing', []),
                                        unexpected_extra=diff_res.get('unexpected_extra', []),
                                        established=diff_res.get('established', []),
                                        load_bearing=regimes.get('load_bearing', []),
                                        near_gap=regimes.get('near_gap', []),
                                        active_contact=regimes.get('active_contact', []),
                                        penetrations=diff_res.get('penetrations', []),
                                        self_collisions=diff_res.get('self_collisions', []),
                                        observed_counts=regimes.get('observed_counts', {}),
                                    )
                                )

                            center, radius = _resolve_focus_center_radius(rm, rd, focus)
                            dist_scale = 3.2 if scale == 'wide' else (1.3 if is_closeup else 2.2)
                            use_named_cam = (
                                camera_name is not None
                                and col_l not in ('top', 'front', 'side', 'grasp')
                                and mujoco.mj_name2id(rm, mujoco.mjtObj.mjOBJ_CAMERA, camera_name) >= 0
                            )
                            is_cam_matched_col = (not use_named_cam) and (col_l in ('camera', 'staged', 'sim', 'candidate', 'actual'))
                            # Explicit focus (e.g. 'left', 'right', entity name) MUST preserve camera matching!
                            cam_pose: np.ndarray | None = (
                                cam_frame['T_world_camera']
                                if (is_cam_matched_col and cam_frame['camera_aligned'] and rt_helpers is not None)
                                else None
                            )

                            def _inject_overlays_into(r_obj: mujoco.Renderer) -> None:
                                nonlocal max_pen_markers
                                if collision:
                                    pen_cnt = 0
                                    for c_item in top5:
                                        if pen_cnt >= MAX_PENETRATION_MARKERS or float(c_item['dist_m']) >= -1e-6:
                                            break
                                        if r_obj.scene.ngeom < r_obj.scene.maxgeom:
                                            mujoco.mjv_initGeom(
                                                r_obj.scene.geoms[r_obj.scene.ngeom],
                                                int(mujoco.mjtGeom.mjGEOM_SPHERE),
                                                np.array([0.008, 0.0, 0.0], dtype=np.float64),
                                                np.asarray(c_item['pos'], dtype=np.float64).reshape(3),
                                                np.eye(3, dtype=np.float64).ravel(),
                                                np.array([1.0, 0.12, 0.12, 0.85], dtype=np.float32),
                                            )
                                            r_obj.scene.ngeom += 1
                                            pen_cnt += 1
                                    max_pen_markers = max(max_pen_markers, pen_cnt)
                                if markers:
                                    mc = _inject_markers(r_obj, markers)
                                    if overlay_counts is not None:
                                        for mk, mv in mc.items():
                                            overlay_counts[mk] = overlay_counts.get(mk, 0) + int(mv)

                            if (
                                is_closeup
                                and is_cam_matched_col
                                and cam_pose is not None
                                and row_K_nat is not None
                                and row_nat_wh is not None
                                and row_roi['valid']
                                and row_roi['norm_box'] is not None
                            ):
                                crop_res = render_camera_matched_sim_crop(
                                    rm,
                                    rd,
                                    T_world_camera=cam_pose,
                                    K_native=row_K_nat,
                                    native_wh=row_nat_wh,
                                    norm_box=row_roi['norm_box'],
                                    out_wh=(int(width), int(height)),
                                    max_render_dim=min(MAX_RENDER_DIM, max(int(width) * 3, DEFAULT_INTERACTIVE_MAX_RENDER_DIM)),
                                    scene_option=opt,
                                    collision=bool(collision),
                                    extra_geom_fn=_inject_overlays_into,
                                )
                                tile = crop_res['image']
                                hdr_suffix = f' [roi:{row_focus_label}]'
                            else:
                                needs_pen_spheres = bool(
                                    collision
                                    and any(float(c_item['dist_m']) < -1e-6 for c_item in top5[:MAX_PENETRATION_MARKERS])
                                )
                                if use_named_cam:
                                    renderer.update_scene(rd, camera=camera_name, scene_option=opt)
                                elif cam_pose is not None and not markers and not needs_pen_spheres:
                                    tile = rt_helpers[1](
                                        renderer,
                                        rd,
                                        opt,
                                        int(width),
                                        int(height),
                                        cam_pose=cam_pose,
                                        inner_box=inner_box,
                                        focal_px=focal_px,
                                        affine_mat=affine_mat,
                                        offset_xy=offset_xy,
                                        free_cam=_make_free_camera(center, radius, azimuth=135.0, elevation=-26.0, distance_scale=dist_scale),
                                    )
                                elif cam_pose is not None and inner_box is not None and focal_px is not None and affine_mat is not None and offset_xy is not None:
                                    renderer.update_scene(rd, scene_option=opt)
                                    for gl in renderer.scene.camera:
                                        gl.pos[:] = cam_pose[:3, 3]
                                        gl.forward[:] = cam_pose[:3, 2]
                                        gl.up[:] = -cam_pose[:3, 1]
                                        gl.orthographic = 0
                                        gl.frustum_center = 0
                                        near = float(gl.frustum_near)
                                        gl.frustum_top = near * float(height) / (2.0 * float(focal_px))
                                        gl.frustum_bottom = -gl.frustum_top
                                else:
                                    camera_fallback = True
                                    if is_cam_matched_col:
                                        hdr_suffix = f' [{cam_status}, sim-only]'
                                    elif col_l in ('top', 'front', 'side', 'grasp'):
                                        hdr_suffix = ' [sim-only]'
                                    az, el, zf = _VIEW_CAMERA_PRESETS.get(col_l, (135.0, -26.0, 1.0))
                                    cam = _make_free_camera(center, radius, azimuth=az, elevation=el, distance_scale=dist_scale * zf)
                                    renderer.update_scene(rd, camera=cam, scene_option=opt)

                                if not (cam_pose is not None and not markers and not needs_pen_spheres and not use_named_cam):
                                    _inject_overlays_into(renderer)
                                    if cam_pose is not None and not use_named_cam and inner_box is not None and affine_mat is not None and offset_xy is not None:
                                        warped = Image.fromarray(renderer.render()).transform(
                                            inner_box, Image.Transform.AFFINE, affine_mat, Image.Resampling.BILINEAR
                                        )
                                        tile = Image.new('RGB', (int(width), int(height)), (0, 0, 0))
                                        tile.paste(warped, offset_xy)
                                    else:
                                        tile = Image.fromarray(renderer.render())

                    hdr = f't={t_s:.2f}s | {col_tok}{hdr_suffix}'
                    if label and r_idx == 0 and c_idx == 0:
                        hdr = f'{label} | {hdr}'
                    panel_headers.append(hdr)
                    draw.rectangle([x0, y0, x0 + int(width) - 1, y0 + TITLE_BAR_H - 1], fill=(24, 28, 36))
                    draw.text((x0 + 6, y0 + 5), hdr, fill=(230, 236, 244), font=font)
                    sheet.paste(tile, (x0, y0 + TITLE_BAR_H))

                if is_closeup:
                    closeup_provenance.append(build_closeup_provenance_record(
                        ref_time_s=t_s,
                        source_frame=(row_rgb_info.get('frame_index') if row_rgb_info else None) if (row_rgb_info and row_rgb_info.get('frame_index') is not None) else cam_frame.get('frame_index'),
                        source_pts_s=(row_rgb_info.get('source_pts_s') if row_rgb_info else None) if (row_rgb_info and row_rgb_info.get('source_pts_s') is not None) else cam_frame.get('source_pts_s'),
                        crop_box_xyxy=row_roi.get('crop_box_xyxy'),
                        norm_box=row_roi.get('norm_box'),
                        native_wh=row_nat_wh,
                        is_native_rgb=bool(
                            row_rgb_info.get('is_native')
                            and row_rgb_info.get('delivered')
                            and row_rgb_info.get('image') is not None
                        ) if row_rgb_info is not None else False,
                        rgb_status=str(row_rgb_info.get('status') or 'unavailable') if row_rgb_info is not None else 'not_requested',
                        camera_status=cam_status,
                        camera_time_error_s=cam_err_s,
                        entity=row_focus_label,
                        focus_label=row_focus_label,
                        reason='contact_closeup',
                        K_crop=row_roi.get('K_crop'),
                    ))

                if has_3_distinct_cols:
                    if row_rgb_ok and row_staged_ok and row_sim_ok:
                        sampled_times_s.append(round(t_s, 6))
                elif has_rgb_sim_cols:
                    if row_rgb_ok and row_sim_ok:
                        sampled_times_s.append(round(t_s, 6))
                elif row_rgb_ok or row_staged_ok or row_sim_ok:
                    sampled_times_s.append(round(t_s, 6))
        finally:
            if saved_rgba is not None:
                rm.geom_rgba[:] = saved_rgba
            if renderer is not None:
                renderer.close()

        is_three_way_complete = bool(
            has_3_distinct_cols
            and len(rows) > 0
            and len(sampled_times_s) == len(rows)
            and len(missing_times_s) == 0
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        sheet.save(buf, format='PNG', compress_level=3)
        png_raw = buf.getvalue()
        out_path.write_bytes(png_raw)
        if closeup_provenance:
            png_sha = hashlib.sha256(png_raw).hexdigest()
            closeup_provenance = [finalize_closeup_provenance(p, image_sha256=png_sha) for p in closeup_provenance]
        wire_chunks = _encode_wire_jpeg_chunks(
            sheet,
            row_h=int(height) + TITLE_BAR_H,
            times_out=times_out,
        )
        wire_b64 = wire_chunks[0]['wire_b64']
        wire_mime_type = wire_chunks[0]['wire_mime_type']
        wire_bytes = sum(int(ch['wire_bytes']) for ch in wire_chunks)

        contact_diff_summary: dict[str, Any] | None = None
        if contact_plan is not None:
            by_channel: dict[str, dict[str, Any]] = {}
            for entry in contact_diff_per_time:
                ch_name = str(entry.get('channel') or 'unknown')
                bucket = by_channel.setdefault(
                    ch_name,
                    dict(
                        channel=ch_name,
                        is_sim_channel=bool(entry.get('is_sim_channel')),
                        times_s=[],
                        n_frames=0,
                        n_missing_planned=0,
                        n_unplanned_active=0,
                        n_established=0,
                        n_load_bearing=0,
                        n_near_gap=0,
                        n_penetrations=0,
                        n_self_collisions=0,
                    ),
                )
                bucket['is_sim_channel'] = bool(bucket['is_sim_channel'] and entry.get('is_sim_channel'))
                bucket['times_s'].append(float(entry['time_s']))
                bucket['n_frames'] += 1
                bucket['n_missing_planned'] += len(entry.get('missing') or ())
                bucket['n_unplanned_active'] += len(entry.get('unexpected_extra') or ())
                bucket['n_established'] += len(entry.get('established') or ())
                bucket['n_load_bearing'] += len(entry.get('load_bearing') or ())
                bucket['n_near_gap'] += len(entry.get('near_gap') or ())
                bucket['n_penetrations'] += len(entry.get('penetrations') or ())
                bucket['n_self_collisions'] += len(entry.get('self_collisions') or ())

            sim_rows = [r for r in contact_diff_per_time if r.get('is_sim_channel')]
            staged_rows = [r for r in contact_diff_per_time if r.get('channel') == 'staged']
            sim_measured = len(sim_rows) > 0
            sim_bound_candidate = sim_measured and all(bool(r.get('is_sim_bound')) for r in sim_rows)
            sim_times_s = sorted({round(float(r['time_s']), 6) for r in sim_rows})
            contact_diff_summary = dict(
                contact_plan_digest=cp_digest,
                contact_plan_digest_short=cp_digest_short,
                candidate_id=actual_candidate_id or expected_candidate_id,
                compiled_digest=actual_compiled_digest or expected_compiled_digest,
                sim_measured=sim_measured,
                sim_bound_candidate=sim_bound_candidate,
                source_channel='sim' if sim_measured else ('staged_only' if staged_rows else 'none'),
                sim_sampled_times_s=sim_times_s,
                reference_time_range=[sim_times_s[0], sim_times_s[-1]] if sim_times_s else None,
                per_time=contact_diff_per_time,
                by_channel=by_channel,
                staged_diagnostic=by_channel.get('staged'),
                n_missing_planned=sum(len(r['missing']) for r in sim_rows) if sim_measured else None,
                n_unplanned_active=sum(len(r['unexpected_extra']) for r in sim_rows) if sim_measured else None,
                n_established=sum(len(r['established']) for r in sim_rows) if sim_measured else None,
                n_load_bearing=sum(len(r['load_bearing']) for r in sim_rows) if sim_measured else None,
                n_near_gap=sum(len(r['near_gap']) for r in sim_rows) if sim_measured else None,
            )

        return dict(
            path=str(out_path.resolve()),
            wire_b64=wire_b64,
            wire_mime_type=wire_mime_type,
            wire_bytes=wire_bytes,
            wire_chunks=wire_chunks,
            times_s=times_out,
            sampled_times_s=sampled_times_s,
            views=list(compare_columns),
            compare=list(compare_columns),
            columns=list(compare_columns),
            is_three_way_complete=is_three_way_complete,
            scale=scale,
            focus=focus,
            collision=bool(collision),
            render_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            png_bytes=len(png_raw),
            clearances_by_time=clearances_by_time,
            clearances_text=' ; '.join(clearances_lines),
            penetration_markers_drawn=max_pen_markers,
            camera_fallback=camera_fallback,
            camera_statuses=camera_statuses,
            closeup_provenance=closeup_provenance,
            panel_headers=panel_headers,
            missing_times_s=missing_times_s,
            candidate_id=actual_candidate_id or expected_candidate_id,
            compiled_digest=actual_compiled_digest or expected_compiled_digest,
            contact_plan_digest=cp_digest,
            contact_overlay_counts=overlay_counts,
            contact_diff_summary=contact_diff_summary,
        )

    def render_compare_sheet(
        self,
        *,
        model: mujoco.MjModel,
        rows: Sequence[Mapping[str, Any]],
        compare: Sequence[str] = ('rgb', 'staged', 'sim'),
        scale: str = 'manipulation',
        focus: str = 'auto',
        collision: bool = False,
        width: int = DEFAULT_COMPARE_PANEL_SIZE[0],
        height: int = DEFAULT_COMPARE_PANEL_SIZE[1],
        out_path: Path | str,
        model_key: str | None = None,
        camera_name: str | None = None,
        label: str | None = None,
        contact_plan: Any | None = None,
        expected_compiled_digest: str | None = None,
        actual_compiled_digest: str | None = None,
        expected_candidate_id: str | None = None,
        actual_candidate_id: str | None = None,
        lookup: Mapping[str, Any] | None = None,
        rgb_resolver: Callable[[float], Any] | None = None,
        camera_track: Mapping[str, Any] | None = None,
        binding: Any | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError('PersistentRenderer has been closed')
        sc = str(scale or 'manipulation').strip().lower()
        if sc not in VALID_SCALES:
            raise ValueError(f'Invalid scale={scale!r}; expected one of {VALID_SCALES}')
        cols = tuple(str(c).strip() for c in compare)
        if not cols or not rows:
            raise ValueError('compare and rows must be non-empty')
        mkey = str(model_key) if model_key else model_physics_fingerprint(model)[:16]
        return self._executor.submit(
            self._render_compare_on_thread,
            model=model,
            model_key=mkey,
            rows=list(rows),
            compare_columns=cols,
            scale=sc,
            focus=str(focus or 'auto'),
            collision=bool(collision),
            width=max(64, int(width)),
            height=max(64, int(height)),
            out_path=Path(out_path),
            camera_name=camera_name,
            label=label,
            contact_plan=contact_plan,
            expected_compiled_digest=expected_compiled_digest,
            actual_compiled_digest=actual_compiled_digest,
            expected_candidate_id=expected_candidate_id,
            actual_candidate_id=actual_candidate_id,
            lookup=lookup,
            rgb_resolver=rgb_resolver,
            camera_track=camera_track,
            binding=binding,
        ).result()

    def render_watch_strip(
        self,
        *,
        model: mujoco.MjModel,
        t0: float,
        t1: float,
        out_path: Path | str,
        fps: float = DEFAULT_WATCH_FPS,
        max_frames: int = DEFAULT_WATCH_MAX_FRAMES,
        max_frames_limit: int = DEFAULT_MAX_FRAMES_LIMIT,
        mode: str = 'rgb_and_staged',
        width: int = DEFAULT_WATCH_SIZE[0],
        height: int = DEFAULT_WATCH_SIZE[1],
        staged_snapshot_resolver: Callable[[float], Mapping[str, Any] | None] | None = None,
        candidate_snapshot_resolver: Callable[[float], Mapping[str, Any] | None] | None = None,
        rgb_resolver: Callable[[float], Any] | None = None,
        camera_name: str | None = None,
        focus: str = 'auto',
        collision: bool = False,
        label: str | None = None,
        camera_track: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError('PersistentRenderer has been closed')
        m = str(mode or 'rgb_and_staged').strip().lower()
        if m not in VALID_WATCH_MODES:
            raise ValueError(f'Invalid watch mode={mode!r}; expected one of {VALID_WATCH_MODES}')
        lo, hi = float(t0), float(t1)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
            raise ValueError(f'Invalid watch window ({t0}, {t1})')
        eff_limit = max(1, min(int(max_frames_limit), DEFAULT_MAX_FRAMES_LIMIT))
        req_n = max(1, int(round((hi - lo) * float(fps))) + 1) if hi > lo else 1
        n_frames = min(int(max_frames), req_n, eff_limit)
        times = np.linspace(lo, hi, n_frames).tolist() if n_frames > 1 else [lo]

        if m == 'rgb_and_staged':
            cols = ('rgb', 'staged')
        elif m == 'rgb_and_candidate':
            cols = ('rgb', 'sim')
        elif m == 'candidate':
            cols = ('sim',)
        else:
            cols = (m,)

        rows: list[dict[str, Any]] = []
        for t_s in times:
            r_doc: dict[str, Any] = {'time_s': float(t_s)}
            if callable(rgb_resolver):
                r_doc['rgb_frame'] = rgb_resolver(float(t_s))
            if callable(staged_snapshot_resolver):
                r_doc['staged'] = staged_snapshot_resolver(float(t_s))
            if callable(candidate_snapshot_resolver):
                r_doc['sim'] = candidate_snapshot_resolver(float(t_s))
            rows.append(r_doc)

        res = self.render_compare_sheet(
            model=model,
            rows=rows,
            compare=cols,
            scale='manipulation',
            focus=focus,
            collision=collision,
            width=width,
            height=height,
            out_path=out_path,
            camera_name=camera_name,
            label=label,
            rgb_resolver=rgb_resolver,
            camera_track=camera_track,
        )
        res['mode'] = m
        res['role'] = 'watch_strip'
        return res

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        self._executor.shutdown(wait=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


PersistentEglRenderer = PersistentRenderer

__all__ = [
    'DEFAULT_CAMERA_TRACK_MAX_EXTRAP_S',
    'DEFAULT_COMPARE_PANEL_SIZE',
    'DEFAULT_MAX_FRAMES_LIMIT',
    'DEFAULT_NEAR_FIELD_CUTOFF_M',
    'DEFAULT_SCALE_ZOOM',
    'DEFAULT_WATCH_FPS',
    'DEFAULT_WATCH_MAX_FRAMES',
    'DEFAULT_WATCH_SIZE',
    'PersistentEglRenderer',
    'PersistentRenderer',
    'ShowReceipt',
    'VALID_SCALES',
    'VALID_VIEWS',
    'VALID_WATCH_MODES',
    'compute_top_clearances',
]
