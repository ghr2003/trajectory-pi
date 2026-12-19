"""EgoDex HDF5 reader and confidence-aware gap handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mapping import HandSide, egodex_joint_names


@dataclass(frozen=True)
class HandTrack:
    transforms: np.ndarray  # [T,21,4,4], world-from-joint
    confidence: np.ndarray  # [T,21]
    fps: float = 30.0
    timestamps: np.ndarray | None = None


def read_hand_track(path: str | Path, side: HandSide) -> HandTrack:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "Reading EgoDex requires h5py; install the project dependencies"
        ) from exc

    names = egodex_joint_names(side)
    with h5py.File(path, "r") as root:
        if "transforms" not in root:
            raise ValueError("Missing /transforms in EgoDex HDF5")
        group = root["transforms"]
        missing = [name for name in names if name not in group]
        if missing:
            raise ValueError(f"Missing EgoDex transforms: {missing}")
        arrays = [np.asarray(group[name], dtype=np.float64) for name in names]
        lengths = {a.shape[0] for a in arrays}
        if len(lengths) != 1 or any(a.shape[1:] != (4, 4) for a in arrays):
            raise ValueError("EgoDex joint transforms must all have shape [T,4,4]")
        transforms = np.stack(arrays, axis=1)

        confidence = np.ones(transforms.shape[:2], dtype=np.float64)
        if "confidences" in root:
            cg = root["confidences"]
            for j, name in enumerate(names):
                if name in cg:
                    c = np.asarray(cg[name], dtype=np.float64).reshape(-1)
                    if len(c) != transforms.shape[0]:
                        raise ValueError(f"Confidence length mismatch for {name}")
                    confidence[:, j] = np.clip(c, 0.0, 1.0)
    return HandTrack(transforms=transforms, confidence=confidence)


def fill_short_gaps(
    values: np.ndarray,
    confidence: np.ndarray,
    *,
    threshold: float,
    max_gap: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill bounded low-confidence gaps; leave long/edge gaps invalid."""
    values = np.asarray(values, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    if values.shape[:2] != confidence.shape:
        raise ValueError("values and confidence first two dimensions must match")
    out = values.copy()
    valid = (confidence >= threshold) & np.isfinite(values).all(axis=-1)
    time = values.shape[0]
    for j in range(values.shape[1]):
        bad = ~valid[:, j]
        start = 0
        while start < time:
            if not bad[start]:
                start += 1
                continue
            end = start
            while end < time and bad[end]:
                end += 1
            if start > 0 and end < time and end - start <= max_gap:
                for k in range(start, end):
                    u = (k - start + 1) / (end - start + 1)
                    out[k, j] = (1.0 - u) * out[start - 1, j] + u * out[end, j]
                    valid[k, j] = True
            start = end
    return out, valid


def hold_invalid_values(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Replace remaining invalid samples by the nearest previous valid sample.

    Leading gaps use the first later valid sample. The validity mask is not
    changed, so the pipeline can still reject frames with too little observed
    data. This prevents low-confidence raw coordinates entering the optimizer.
    """
    out = np.asarray(values, dtype=np.float64).copy()
    valid = np.asarray(valid, dtype=bool)
    for j in range(out.shape[1]):
        good = np.flatnonzero(valid[:, j])
        if not len(good):
            out[:, j] = np.nan
            continue
        out[: good[0], j] = out[good[0], j]
        last = good[0]
        for t in range(good[0] + 1, out.shape[0]):
            if valid[t, j]:
                last = t
            else:
                out[t, j] = out[last, j]
    return out
