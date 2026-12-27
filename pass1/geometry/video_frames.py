"""Read-only source video frame & timestamp extraction via ffprobe/ffmpeg."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Sequence


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def inspect(
    video: str | Path,
    output: str | Path,
    *,
    frames: Sequence[int] | None = None,
    samples: int = 8,
) -> dict[str, Any]:
    """Extract requested frame indices and exact PTS timestamps from an original RGB video."""
    video_p = Path(video).resolve()
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_streams",
                "-show_entries",
                "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(video_p),
            ]
        )
    )
    stream = info["streams"][0]
    pts = [float(f["best_effort_timestamp_time"]) for f in info["frames"]]
    if not pts or samples < 1:
        raise ValueError("Video and sample count must contain at least one frame")
    try:
        fps = float(Fraction(stream["avg_frame_rate"]))
    except (KeyError, ZeroDivisionError, ValueError):
        fps = None
    if not fps or fps <= 0:
        fps = (len(pts) - 1) / (pts[-1] - pts[0]) if len(pts) > 1 and pts[-1] > pts[0] else None
    indices = (
        sorted(set(int(i) for i in frames))
        if frames is not None
        else sorted(
            {round(i * (len(pts) - 1) / max(1, min(samples, len(pts)) - 1)) for i in range(min(samples, len(pts)))}
        )
    )
    if not indices or min(indices) < 0 or max(indices) >= len(pts):
        raise ValueError("Requested frame outside original RGB stream")
    output_p = Path(output).resolve()
    if output_p.exists():
        raise FileExistsError(output_p)
    output_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_p.parent) as tmp:
        folder = Path(tmp) / "review"
        folder.mkdir()
        select = "+".join(f"eq(n\\,{i})" for i in indices)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-noautorotate",
                "-i",
                str(video_p),
                "-map",
                "0:v:0",
                "-vf",
                "select=" + select,
                "-vsync",
                "0",
                "-q:v",
                "2",
                str(folder / "%06d.jpg"),
            ],
            check=True,
        )
        images = []
        for j, i in enumerate(indices, 1):
            name = f"frame_{i:06d}.jpg"
            path = folder / name
            (folder / f"{j:06d}.jpg").rename(path)
            images.append(dict(frame=i, pts_s=pts[i], path=str(output_p / name), sha256=_sha256_file(path)))
        source = dict(
            video_sha256=_sha256_file(video_p),
            frame_count=len(pts),
            image_size_wh=[stream["width"], stream["height"]],
            fps=fps,
        )
        result = dict(
            status="ready_for_rgb_review",
            video=str(video_p),
            source=source,
            frames=images,
        )
        _write_json(folder / "RESULT.json", result)
        os.rename(folder, output_p)
    return result
