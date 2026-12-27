"""Persistent sequential video frame reader for 30 fps review triptych rendering.

Eliminates per-frame `ffmpeg` subprocess spawning across monotonic timestamps while preserving
exact PTS selection semantics (`first frame with pts >= target_s - 1e-3`, clamped to last frame
at EOF) and lossless fallback to single-frame decoding when PyAV is unavailable or fails.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Mapping

import numpy as np
from PIL import Image

# Matches `_try_decode_video_frame` in `core/review/review_triptych.py`:
# select first decoded frame with `f_pts >= ss - _PTS_MATCH_TOL_S`.
_PTS_MATCH_TOL_S = 1e-3
_VIDEO_STREAM_INFO_CACHE: dict[tuple[str, int, int], dict[str, Any] | None] = {}
_VIDEO_STREAM_CACHE_CAP = 256


def _parse_rate_fraction(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        if isinstance(raw, str) and '/' in raw:
            num_s, den_s = raw.split('/', 1)
            num, den = float(num_s), float(den_s)
            val = num / den if den != 0.0 else float('nan')
        else:
            val = float(raw)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def probe_video_cfr_stream_info(video_path: Path | None) -> dict[str, Any] | None:
    """Probe CFR frame rate, frame count, and start PTS of a video stream (stat-cached).

    Returns ``{"is_cfr": bool, "fps": float, "nb_frames": int | None, "duration_s": float | None, "start_time_s": float}``
    or ``None`` if probing fails.
    """
    if video_path is None:
        return None
    vp = Path(video_path)
    try:
        st = vp.stat()
    except OSError:
        return None
    if not vp.is_file():
        return None
    try:
        vp_key = str(vp.resolve())
    except OSError:
        vp_key = str(vp)
    cache_key = (vp_key, int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_size))
    if cache_key in _VIDEO_STREAM_INFO_CACHE:
        return _VIDEO_STREAM_INFO_CACHE[cache_key]

    info: dict[str, Any] | None = None
    # 1) Fast in-process PyAV probe
    try:
        import av  # type: ignore

        with av.open(str(vp)) as container:
            stream = next((s for s in container.streams if s.type == 'video'), None)
            if stream is not None:
                avg_fps = _parse_rate_fraction(getattr(stream, 'average_rate', None))
                base_fps = _parse_rate_fraction(getattr(stream, 'base_rate', None))
                nb_raw = int(getattr(stream, 'frames', 0) or 0)
                nb_frames = nb_raw if nb_raw > 0 else None
                tb = float(stream.time_base) if stream.time_base is not None else None
                dur_s: float | None = None
                if stream.duration is not None and tb is not None and math.isfinite(tb) and tb > 0.0:
                    d_cand = float(stream.duration) * tb
                    if math.isfinite(d_cand) and d_cand > 0.0:
                        dur_s = d_cand
                elif container.duration is not None:
                    d_cand = float(container.duration) / 1_000_000.0
                    if math.isfinite(d_cand) and d_cand > 0.0:
                        dur_s = d_cand
                start_s = 0.0
                if stream.start_time is not None and tb is not None and math.isfinite(tb) and tb > 0.0:
                    sc = float(stream.start_time) * tb
                    if math.isfinite(sc) and sc >= 0.0:
                        start_s = sc
                if avg_fps is not None and base_fps is not None:
                    rate_match = abs(avg_fps - base_fps) / max(base_fps, 1e-9) < 0.01
                    dur_ok = True
                    if nb_frames is not None and dur_s is not None:
                        dur_ok = abs((float(nb_frames) / avg_fps) - dur_s) <= max(0.15, 2.0 / avg_fps)
                    info = {
                        'is_cfr': bool(rate_match and dur_ok),
                        'fps': float(avg_fps),
                        'nb_frames': nb_frames,
                        'duration_s': dur_s,
                        'start_time_s': float(start_s),
                    }
    except Exception:
        info = None

    # 2) Fallback: ffprobe
    if info is None:
        ffprobe = shutil.which('ffprobe')
        if ffprobe:
            try:
                proc = subprocess.run(
                    [
                        ffprobe,
                        '-v', 'error',
                        '-select_streams', 'v:0',
                        '-show_entries', 'stream=nb_frames,r_frame_rate,avg_frame_rate,duration,start_time',
                        '-of', 'json',
                        str(vp),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=8.0,
                    check=False,
                )
                if proc.returncode == 0:
                    streams = (json.loads(proc.stdout.decode('utf-8', errors='replace')).get('streams') or [])
                    if streams:
                        s0 = streams[0]
                        avg_fps = _parse_rate_fraction(s0.get('avg_frame_rate'))
                        r_fps = _parse_rate_fraction(s0.get('r_frame_rate'))
                        nb_frames = None
                        try:
                            nb_i = int(s0.get('nb_frames'))
                            if nb_i > 0:
                                nb_frames = nb_i
                        except (TypeError, ValueError):
                            pass
                        dur_s = None
                        try:
                            d_f = float(s0.get('duration'))
                            if math.isfinite(d_f) and d_f > 0.0:
                                dur_s = d_f
                        except (TypeError, ValueError):
                            pass
                        start_s = 0.0
                        try:
                            st_f = float(s0.get('start_time'))
                            if math.isfinite(st_f) and st_f >= 0.0:
                                start_s = st_f
                        except (TypeError, ValueError):
                            pass
                        if avg_fps is not None and r_fps is not None:
                            rate_match = abs(avg_fps - r_fps) / max(r_fps, 1e-9) < 0.01
                            dur_ok = True
                            if nb_frames is not None and dur_s is not None:
                                dur_ok = abs((float(nb_frames) / avg_fps) - dur_s) <= max(0.15, 2.0 / avg_fps)
                            info = {
                                'is_cfr': bool(rate_match and dur_ok),
                                'fps': float(avg_fps),
                                'nb_frames': nb_frames,
                                'duration_s': dur_s,
                                'start_time_s': float(start_s),
                            }
            except Exception:
                info = None

    # 3) Fallback: OpenCV VideoCapture (when neither PyAV nor ffprobe is installed)
    # Never assume CFR blindly: empirically verify constant inter-frame spacing via CAP_PROP_POS_MSEC
    # across the stream, and extract actual first-frame start_time_s. Conservatively return is_cfr=False
    # for VFR or unreadable timestamps so source_pts_s is never corrupted.
    if info is None:
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(str(vp))
            try:
                if cap.isOpened():
                    fps_cv = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    nb_cv = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))
                    if math.isfinite(fps_cv) and fps_cv > 0.0 and nb_cv > 0:
                        expected_dt_ms = 1000.0 / fps_cv
                        frame_ms: list[tuple[int, float]] = []
                        # Read sequentially up to min(nb_cv, 120) frames (or early + mid + late samples for long videos)
                        # so VFR stts jumps anywhere in the stream are caught without false CFR classification.
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                        if nb_cv <= 180:
                            for idx_i in range(nb_cv):
                                ok_r, _ = cap.read()
                                if not ok_r:
                                    break
                                ms_val = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                                if math.isfinite(ms_val):
                                    frame_ms.append((idx_i, ms_val))
                        else:
                            probe_indices = sorted(set(
                                list(range(0, 6))
                                + [nb_cv // 4, nb_cv // 4 + 1, nb_cv // 2, nb_cv // 2 + 1, (3 * nb_cv) // 4, (3 * nb_cv) // 4 + 1, nb_cv - 2, nb_cv - 1]
                            ))
                            for idx_i in probe_indices:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx_i))
                                ok_r, _ = cap.read()
                                if not ok_r:
                                    continue
                                ms_val = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                                if math.isfinite(ms_val):
                                    frame_ms.append((idx_i, ms_val))

                        is_cfr_cv = False
                        start_s_cv = 0.0
                        if len(frame_ms) >= 3:
                            idx0, ms0 = frame_ms[0]
                            # OpenCV POS_MSEC after reading frame 0 can be 0.0 or 1*dt depending on backend;
                            # anchor expected time at frame 0's measured timestamp and verify linearity across all samples.
                            if idx0 == 0 and ms0 > expected_dt_ms * 1.5:
                                start_s_cv = max(0.0, (ms0 - expected_dt_ms) / 1000.0)
                            # Check consecutive pair dt consistency AND global linear drift against expected_dt_ms
                            tol_step_ms = max(2.0, 0.05 * expected_dt_ms)
                            tol_global_ms = max(15.0, 0.5 * expected_dt_ms)
                            ok_steps = True
                            seen_consec = False
                            for (i_a, m_a), (i_b, m_b) in zip(frame_ms[:-1], frame_ms[1:]):
                                if i_b == i_a + 1:
                                    seen_consec = True
                                    dt_ms = m_b - m_a
                                    if abs(dt_ms - expected_dt_ms) > tol_step_ms:
                                        ok_steps = False
                                        break
                                expected_rel = float(i_b - idx0) * expected_dt_ms
                                if abs((m_b - ms0) - expected_rel) > tol_global_ms:
                                    ok_steps = False
                                    break
                            is_cfr_cv = bool(ok_steps and seen_consec)
                        info = {
                            'is_cfr': is_cfr_cv,
                            'fps': fps_cv,
                            'nb_frames': nb_cv,
                            'duration_s': float(nb_cv) / fps_cv,
                            'start_time_s': start_s_cv,
                        }
            finally:
                cap.release()
        except Exception:
            info = None

    if len(_VIDEO_STREAM_INFO_CACHE) >= _VIDEO_STREAM_CACHE_CAP:
        _VIDEO_STREAM_INFO_CACHE.clear()
    _VIDEO_STREAM_INFO_CACHE[cache_key] = info
    return info


def _is_bool_like(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _parse_nonneg_int_frame_index(val: Any) -> int | None:
    if val is None or _is_bool_like(val):
        return None
    if isinstance(val, (int, np.integer)):
        fi = int(val)
        return fi if fi >= 0 else None
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f) or f < 0.0 or not f.is_integer():
            return None
        try:
            fi = int(f)
        except (OverflowError, ValueError):
            return None
        return fi if fi >= 0 else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            fi = int(s)
        except ValueError:
            return None
        return fi if fi >= 0 else None
    return None


def resolve_video_seek_time_s(
    video_path: Path | None,
    *,
    time_s: float,
    source_pts_s: float | None = None,
    frame_index: int | None = None,
    relative_to_start: bool = False,
) -> float | None:
    """SSOT container seek timestamp resolver shared across PyAV, ffmpeg, and close-up decoders.

    For Constant-Frame-Rate (CFR) streams with a valid 0-based ``frame_index`` in ``[0, nb_frames)``,
    resolves exact container PTS (with a tiny sub-50us downward bias for ``fi > 0`` so 6-decimal
    formatting never rounds UP past ``fi / fps`` on ``fi % 3 == 2`` frames in ``ffmpeg -ss``).
    Set ``relative_to_start=True`` for ``ffmpeg -ss <t> -i <file>`` callers (which already add
    container ``start_time`` internally), and ``False`` (default) for PyAV absolute PTS seekers.
    """
    fi = _parse_nonneg_int_frame_index(frame_index)
    if fi is not None and video_path is not None:
        info = probe_video_cfr_stream_info(video_path)
        if info is not None and info.get('is_cfr') and float(info.get('fps') or 0.0) > 0.0:
            fps = float(info['fps'])
            nb = info.get('nb_frames')
            dur = info.get('duration_s')
            if nb is not None:
                in_bounds = fi < int(nb)
            elif dur is not None:
                in_bounds = (float(fi) / fps) < (float(dur) - 1e-6)
            else:
                # Fail-closed when container exposes neither nb_frames nor duration_s
                in_bounds = False
            if in_bounds:
                base_s = 0.0 if relative_to_start else float(info.get('start_time_s') or 0.0)
                eps = min(5e-5, 0.05 / fps) if fi > 0 else 0.0
                return max(0.0, base_s + (float(fi) / fps) - eps)

    if source_pts_s is not None and not _is_bool_like(source_pts_s):
        try:
            cand = float(source_pts_s)
            if math.isfinite(cand):
                return max(0.0, cand)
        except (TypeError, ValueError, OverflowError):
            pass
    if not _is_bool_like(time_s):
        try:
            cand_t = float(time_s)
            if math.isfinite(cand_t):
                return max(0.0, cand_t)
        except (TypeError, ValueError, OverflowError):
            pass
    return None

FallbackDecodeFn = Callable[..., tuple[Image.Image | None, str]]
LetterboxFn = Callable[..., Image.Image]


class SequentialVideoFrameReader:
    """Reusable sequential PyAV video frame reader with guaranteed cleanup and fallback."""

    def __init__(
        self,
        video_path: Path | None,
        *,
        letterbox_fn: LetterboxFn,
        fallback_decode_fn: FallbackDecodeFn,
    ) -> None:
        self._video_path = video_path
        self._letterbox_fn = letterbox_fn
        self._fallback_decode_fn = fallback_decode_fn
        self._container: Any = None
        self._stream: Any = None
        self._iter: Any = None
        self._time_base: float | None = None
        self._opened = False
        self._disabled = False
        self._eof = False
        self._at_stream_start = False
        self._last_target_s: float | None = None
        self._prev_pts: float | None = None
        self._cur_pts: float | None = None
        self._cur_img: Image.Image | None = None
        self._cached_tile_key: tuple[Any, ...] | None = None
        self._cached_tile: Image.Image | None = None

    def __enter__(self) -> SequentialVideoFrameReader:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        container = self._container
        self._container = None
        self._stream = None
        self._iter = None
        self._time_base = None
        self._at_stream_start = False
        self._last_target_s = None
        self._prev_pts = None
        self._cur_pts = None
        self._cur_img = None
        self._cached_tile_key = None
        self._cached_tile = None
        self._eof = False
        if container is not None:
            try:
                container.close()
            except Exception:
                pass

    def _disable_and_close(self) -> None:
        self._disabled = True
        self.close()

    def _ensure_open(self) -> bool:
        if self._disabled:
            return False
        if self._container is not None:
            return True
        if self._opened:
            return False
        self._opened = True
        if self._video_path is None or not self._video_path.is_file():
            self._disabled = True
            return False
        try:
            import av  # type: ignore

            container = av.open(str(self._video_path))
            stream = next((s for s in container.streams if s.type == 'video'), None)
            if stream is None or stream.time_base is None:
                container.close()
                self._disabled = True
                return False
            tb = float(stream.time_base)
            if not math.isfinite(tb) or tb <= 0.0:
                container.close()
                self._disabled = True
                return False
            self._container = container
            self._stream = stream
            self._time_base = tb
            return True
        except Exception:
            self._disable_and_close()
            return False

    def _seek_and_reset_iter(self, target_s: float) -> None:
        assert self._container is not None and self._stream is not None and self._time_base is not None
        # Subtract `_PTS_MATCH_TOL_S` and floor so backward seek always lands at or before
        # the earliest candidate frame satisfying `f_pts >= target_s - _PTS_MATCH_TOL_S`.
        seek_pts = max(0, math.floor((target_s - _PTS_MATCH_TOL_S) / self._time_base))
        self._container.seek(seek_pts, stream=self._stream, backward=True)
        self._iter = self._container.decode(self._stream)
        self._eof = False
        self._at_stream_start = seek_pts == 0
        self._prev_pts = None
        self._cur_pts = None
        self._cur_img = None
        self._cached_tile_key = None
        self._cached_tile = None

    def _advance_to(self, target_s: float) -> Image.Image | None:
        if not self._ensure_open():
            return None
        assert self._container is not None and self._stream is not None and self._time_base is not None

        # Initial open: seek directly when first requested timestamp is > 0.
        if self._iter is None:
            if target_s > 0.0:
                self._seek_and_reset_iter(target_s)
            else:
                self._iter = self._container.decode(self._stream)
                self._at_stream_start = True

        # Exact interval invariant: frame `k` is valid iff either `k == 0` (`_at_stream_start`),
        # or `p_{k-1} < target_s - _PTS_MATCH_TOL_S` (i.e. `target_s > _prev_pts + _PTS_MATCH_TOL_S`).
        # For monotonic forward queries, `target_s <= _prev_pts + _PTS_MATCH_TOL_S` is strictly False (0 seeks).
        # If `_prev_pts` is unknown (first frame right after a non-zero seek), any strictly smaller target
        # must re-seek backward so an uninspected predecessor frame is never skipped.
        elif self._cur_pts is not None:
            need_seek = (
                (self._prev_pts is not None and target_s <= self._prev_pts + _PTS_MATCH_TOL_S)
                or (
                    self._prev_pts is None
                    and not self._at_stream_start
                    and self._last_target_s is not None
                    and target_s < self._last_target_s
                )
            )
            if need_seek:
                self._seek_and_reset_iter(target_s)

        self._last_target_s = target_s

        # Fast path: current decoded frame already covers `target_s`.
        if self._cur_img is not None and self._cur_pts is not None:
            if self._cur_pts >= target_s - _PTS_MATCH_TOL_S or self._eof:
                return self._cur_img

        # Monotonic forward decode until first frame with `f_pts >= target_s - _PTS_MATCH_TOL_S`.
        while True:
            try:
                frame = next(self._iter)
            except StopIteration:
                if self._cur_img is None:
                    # 0-frame stream: close empty container once rather than re-probing forever.
                    self._disable_and_close()
                    return None
                self._eof = True
                return self._cur_img
            if frame.pts is None:
                # Missing PTS cannot guarantee frame alignment; fall back cleanly.
                self._disable_and_close()
                return None
            f_pts = float(frame.pts * self._time_base)
            if self._cur_pts is not None:
                self._at_stream_start = False
            self._prev_pts = self._cur_pts
            self._cur_pts = f_pts
            self._cur_img = frame.to_image()
            self._cached_tile_key = None
            self._cached_tile = None
            if f_pts >= target_s - _PTS_MATCH_TOL_S:
                return self._cur_img

    def decode(
        self,
        time_s: float,
        width: int,
        height: int,
        *,
        source_pts_s: float | None = None,
        frame_index: int | None = None,
        inner_size: tuple[int, int] | None = None,
        offset_xy: tuple[int, int] | None = None,
    ) -> tuple[Image.Image | None, str]:
        if self._video_path is None:
            return None, 'no_video_path'
        if not self._video_path.is_file():
            return None, 'video_missing'

        ss = resolve_video_seek_time_s(
            self._video_path,
            time_s=time_s,
            source_pts_s=source_pts_s,
            frame_index=frame_index,
        )

        # Non-finite timestamp delegates to fallback without poisoning the open streaming reader.
        if ss is not None and not self._disabled:
            try:
                img = self._advance_to(ss)
                if img is not None:
                    tile_key = (
                        int(width),
                        int(height),
                        tuple(inner_size) if inner_size is not None else None,
                        tuple(offset_xy) if offset_xy is not None else None,
                    )
                    if self._cached_tile is None or self._cached_tile_key != tile_key:
                        self._cached_tile = self._letterbox_fn(
                            img,
                            width,
                            height,
                            inner_size=inner_size,
                            offset_xy=offset_xy,
                        )
                        self._cached_tile_key = tile_key
                    return self._cached_tile.copy(), 'delivered'
            except Exception:
                self._disable_and_close()

        ss_fallback = resolve_video_seek_time_s(
            self._video_path,
            time_s=time_s,
            source_pts_s=source_pts_s,
            frame_index=frame_index,
            relative_to_start=True,
        )
        return self._fallback_decode_fn(
            self._video_path,
            time_s,
            width,
            height,
            source_pts_s=ss_fallback if ss_fallback is not None else source_pts_s,
            frame_index=frame_index,
            inner_size=inner_size,
            offset_xy=offset_xy,
        )
