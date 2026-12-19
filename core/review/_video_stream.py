"""Persistent sequential video frame reader for 30 fps review triptych rendering.

Eliminates per-frame `ffmpeg` subprocess spawning across monotonic timestamps while preserving
exact PTS selection semantics (`first frame with pts >= target_s - 1e-3`, clamped to last frame
at EOF) and lossless fallback to single-frame decoding when PyAV is unavailable or fails.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

from PIL import Image

# Matches `_try_decode_video_frame` in `core/review/review_triptych.py`:
# select first decoded frame with `f_pts >= ss - _PTS_MATCH_TOL_S`.
_PTS_MATCH_TOL_S = 1e-3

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

        ss: float | None = None
        if source_pts_s is not None:
            try:
                cand = float(source_pts_s)
                if math.isfinite(cand):
                    ss = max(0.0, cand)
            except (TypeError, ValueError):
                pass
        if ss is None:
            try:
                cand_t = float(time_s)
                if math.isfinite(cand_t):
                    ss = max(0.0, cand_t)
            except (TypeError, ValueError):
                pass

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

        return self._fallback_decode_fn(
            self._video_path,
            time_s,
            width,
            height,
            source_pts_s=source_pts_s,
            frame_index=frame_index,
            inner_size=inner_size,
            offset_xy=offset_xy,
        )
