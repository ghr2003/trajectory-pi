"""Read-only Turn-0 2x2 Real RGB macro overview compositor (SSOT for Production Pass-2 & Research Lab A/B).

Design guarantees:
- Pure read-only: consumes any existing ``rgb_resolver(t_s)`` without touching physics state or mutating scenes.
- Resolution floor: scales each cell preserving aspect ratio so the short side is >= ``min_cell_px``
  (default 384 px, aligned with ``harness/service.py:970`` 384x216 overview floor), capped cleanly to bound payload.
- Explicit ``OVERVIEW_ONLY`` banner & metadata so the Solver never confuses macro overview frames with
  native-resolution ``ctx.show(..., scale='contact_closeup')`` contact verification.
- Compact JPEG encoding (~80-160 KB) with content-addressed disk cache; base64 payload stays strictly
  out of ``OPENING_SUMMARY.json`` and ``ctx.meta['opening_summary']``.
- Graceful degradation: returns ``None`` when no Real RGB video frames are available.
"""
from __future__ import annotations

import base64
import hashlib
import io
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

OVERVIEW_ROLE = "overview_only"
OVERVIEW_BANNER_TEXT = "OVERVIEW_ONLY — macro context; verify contacts with ctx.show(..., scale='contact_closeup')"
DEFAULT_OVERVIEW_MIN_CELL_PX = 384  # Aligned with harness/service.py:970 384x216 overview floor
DEFAULT_OVERVIEW_MAX_CELL_LONG_PX = 640  # Engineering payload cap (~80-160 KB JPEG for 2x2 grid)
DEFAULT_OVERVIEW_JPEG_QUALITY = 85


def _extract_rgb_array(raw: Any) -> np.ndarray | None:
    """Normalize ``rgb_resolver(t_s)`` outputs from both Production ``service.py`` and Research ``cases.py``."""
    if raw is None:
        return None
    arr = None
    if isinstance(raw, Mapping):
        if raw.get("delivered") is False:
            return None
        arr = raw.get("rgb")
        if arr is None:
            arr = raw.get("image")
    elif isinstance(raw, Image.Image):
        return np.ascontiguousarray(np.asarray(raw.convert("RGB"), dtype=np.uint8))
    elif isinstance(raw, np.ndarray):
        arr = raw
    if arr is None:
        return None
    if isinstance(arr, Image.Image):
        return np.ascontiguousarray(np.asarray(arr.convert("RGB"), dtype=np.uint8))
    np_arr = np.asarray(arr)
    if np_arr.ndim != 3 or np_arr.shape[2] < 3 or np_arr.shape[0] < 4 or np_arr.shape[1] < 4:
        return None
    if np_arr.dtype != np.uint8:
        if np.issubdtype(np_arr.dtype, np.floating) and float(np.nanmax(np_arr)) <= 1.0:
            np_arr = np.clip(np.round(np_arr * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            np_arr = np.clip(np.round(np_arr), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(np_arr[:, :, :3])


def _select_four_sample_times(window_s: Sequence[float]) -> list[float]:
    if not isinstance(window_s, (list, tuple)) or len(window_s) != 2:
        return []
    t0, t1 = float(window_s[0]), float(window_s[1])
    if not (math.isfinite(t0) and math.isfinite(t1)):
        return []
    if t1 < t0:
        t0, t1 = t1, t0
    if abs(t1 - t0) <= 1e-6:
        return [round(t0, 6)] * 4
    vals = np.linspace(t0, t1, 4, dtype=np.float64)
    return [round(float(v), 6) for v in vals]


def _resize_cell_preserve_aspect(
    im: Image.Image,
    *,
    min_cell_px: int,
    max_long_px: int,
) -> Image.Image:
    w, h = int(im.width), int(im.height)
    if w <= 0 or h <= 0:
        return im
    short_side = min(w, h)
    long_side = max(w, h)
    # First satisfy minimum short-side floor, then enforce long-side cap without dropping below floor when feasible.
    scale = float(min_cell_px) / float(short_side)
    if long_side * scale > float(max_long_px):
        scale = min(scale, float(max_long_px) / float(long_side))
    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))
    # Ensure width is at least min_cell_px for landscape 16:9 / 4:3 frames
    if max(target_w, target_h) < min_cell_px:
        boost = float(min_cell_px) / float(max(target_w, target_h))
        target_w = max(1, int(round(target_w * boost)))
        target_h = max(1, int(round(target_h * boost)))
    if target_w == w and target_h == h:
        return im
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _compute_cache_key(
    times_s: Sequence[float],
    min_cell_px: int,
    jpeg_quality: int,
    source_tag: str,
) -> str:
    payload = f"{source_tag}|{','.join(f'{float(t):.4f}' for t in times_s)}|{int(min_cell_px)}|{int(jpeg_quality)}|{OVERVIEW_BANNER_TEXT}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def render_opening_rgb_2x2(
    rgb_resolver: Callable[[float], Any] | None,
    window_s: Sequence[float] | None,
    *,
    cache_dir: str | Path | None = None,
    min_cell_px: int = DEFAULT_OVERVIEW_MIN_CELL_PX,
    max_long_px: int = DEFAULT_OVERVIEW_MAX_CELL_LONG_PX,
    jpeg_quality: int = DEFAULT_OVERVIEW_JPEG_QUALITY,
    source_tag: str | None = None,
) -> dict[str, Any] | None:
    """Render (or reuse cached) 2x2 Real RGB macro overview JPEG with explicit ``OVERVIEW_ONLY`` banner.

    Returns ``None`` cleanly when ``rgb_resolver`` is missing or yields zero valid Real RGB frames.
    """
    if rgb_resolver is None or not callable(rgb_resolver) or window_s is None:
        return None
    times_s = _select_four_sample_times(window_s)
    if len(times_s) != 4:
        return None

    eff_min = max(128, int(min_cell_px))
    eff_max_long = max(eff_min, int(max_long_px))
    eff_q = int(np.clip(int(jpeg_quality), 50, 95))

    resolved_tag = str(source_tag or "").strip()
    if not resolved_tag:
        vp = getattr(rgb_resolver, "video_path", None)
        if vp is not None:
            try:
                p = Path(str(vp)).resolve()
                st = p.stat()
                resolved_tag = f"{p.name}:{st.st_size}:{int(st.st_mtime)}"
            except OSError:
                resolved_tag = str(vp)
        else:
            resolved_tag = "rgb_resolver"

    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir).resolve()
        cdir.mkdir(parents=True, exist_ok=True)
        ck = _compute_cache_key(times_s, eff_min, eff_q, resolved_tag)
        cache_path = cdir / f"opening_overview_2x2_{ck}.jpg"
        if cache_path.is_file() and not cache_path.is_symlink() and cache_path.stat().st_size > 0:
            raw_bytes = cache_path.read_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as cached_im:
                cw, ch = int(cached_im.width), int(cached_im.height)
            return {
                "role": OVERVIEW_ROLE,
                "banner": OVERVIEW_BANNER_TEXT,
                "path": str(cache_path),
                "mime_type": "image/jpeg",
                "base64_data": base64.b64encode(raw_bytes).decode("ascii"),
                "bytes": len(raw_bytes),
                "size_wh": [cw, ch],
                "times_s": list(times_s),
                "cached": True,
            }

    frames: list[tuple[float, Image.Image | None]] = []
    valid_images: list[Image.Image] = []
    for ts in times_s:
        try:
            raw = rgb_resolver(float(ts))
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
            raw = None
        arr = _extract_rgb_array(raw)
        if arr is not None:
            im = _resize_cell_preserve_aspect(
                Image.fromarray(arr, mode="RGB"),
                min_cell_px=eff_min,
                max_long_px=eff_max_long,
            )
            frames.append((ts, im))
            valid_images.append(im)
        else:
            frames.append((ts, None))

    if not valid_images:
        return None

    cell_w = max(im.width for im in valid_images)
    cell_h = max(im.height for im in valid_images)
    banner_h = 28
    label_h = 20
    pad = 4
    grid_w = cell_w * 2 + pad * 3
    grid_h = banner_h + (cell_h + label_h) * 2 + pad * 3

    canvas = Image.new("RGB", (grid_w, grid_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (grid_w, banner_h)], fill=(42, 48, 60))
    draw.text((8, 7), OVERVIEW_BANNER_TEXT, fill=(255, 224, 130))

    for idx, (ts, im_opt) in enumerate(frames):
        row = idx // 2
        col = idx % 2
        x0 = pad + col * (cell_w + pad)
        y0 = banner_h + pad + row * (cell_h + label_h + pad)
        draw.rectangle([(x0, y0), (x0 + cell_w, y0 + label_h)], fill=(30, 34, 42))
        draw.text((x0 + 6, y0 + 4), f"Real RGB [{idx + 1}/4] t={ts:.2f}s (overview_only)", fill=(235, 240, 245))
        if im_opt is not None:
            cell_im = im_opt if (im_opt.width == cell_w and im_opt.height == cell_h) else im_opt.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            canvas.paste(cell_im, (x0, y0 + label_h))
        else:
            draw.rectangle([(x0, y0 + label_h), (x0 + cell_w, y0 + label_h + cell_h)], fill=(45, 45, 48))
            draw.text((x0 + 12, y0 + label_h + 12), f"frame unavailable @ t={ts:.2f}s", fill=(210, 120, 120))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=eff_q, optimize=True)
    raw_bytes = buf.getvalue()

    saved_path: str | None = None
    if cache_path is not None:
        tmp_p = cache_path.with_suffix(".jpg.tmp")
        tmp_p.write_bytes(raw_bytes)
        tmp_p.replace(cache_path)
        saved_path = str(cache_path)

    return {
        "role": OVERVIEW_ROLE,
        "banner": OVERVIEW_BANNER_TEXT,
        "path": saved_path,
        "mime_type": "image/jpeg",
        "base64_data": base64.b64encode(raw_bytes).decode("ascii"),
        "bytes": len(raw_bytes),
        "size_wh": [int(grid_w), int(grid_h)],
        "times_s": list(times_s),
        "cached": False,
    }


__all__ = [
    "DEFAULT_OVERVIEW_JPEG_QUALITY",
    "DEFAULT_OVERVIEW_MAX_CELL_LONG_PX",
    "DEFAULT_OVERVIEW_MIN_CELL_PX",
    "OVERVIEW_BANNER_TEXT",
    "OVERVIEW_ROLE",
    "render_opening_rgb_2x2",
]
