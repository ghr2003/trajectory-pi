"""Robust episode-level human-to-robot landmark scaling."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .mapping import FINGER_CHAINS, PALM_BASES


@dataclass(frozen=True)
class ScaleFactors:
    palm: float
    fingers: dict[str, float]


def _clamped_ratio(target: float, source: float, bounds: tuple[float, float]) -> float:
    if not np.isfinite(source) or source < 1e-8:
        return 1.0
    return float(np.clip(target / source, *bounds))


def estimate_human_lengths(
    points: np.ndarray, valid: np.ndarray
) -> tuple[float, dict[str, float]]:
    palm_ok = valid[:, 5] & valid[:, 17]
    palm_samples = np.linalg.norm(points[:, 5] - points[:, 17], axis=1)[palm_ok]
    palm = float(np.median(palm_samples)) if len(palm_samples) else np.nan
    fingers: dict[str, float] = {}
    for name, chain in FINGER_CHAINS.items():
        ok = np.all(valid[:, chain], axis=1)
        segments = [
            np.linalg.norm(points[:, b] - points[:, a], axis=1)
            for a, b in pairwise(chain)
        ]
        total = np.sum(segments, axis=0)
        fingers[name] = float(np.median(total[ok])) if np.any(ok) else np.nan
    return palm, fingers


def make_scale_factors(
    points: np.ndarray,
    valid: np.ndarray,
    robot_palm_span: float,
    robot_finger_lengths: dict[str, float],
    bounds: tuple[float, float] = (0.5, 2.5),
) -> ScaleFactors:
    human_palm, human_fingers = estimate_human_lengths(points, valid)
    return ScaleFactors(
        palm=_clamped_ratio(robot_palm_span, human_palm, bounds),
        fingers={
            name: _clamped_ratio(
                robot_finger_lengths[name], human_fingers[name], bounds
            )
            for name in FINGER_CHAINS
        },
    )


def apply_scales(points: np.ndarray, scales: ScaleFactors) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    out = points.copy()
    wrist = points[:, 0]
    for base in PALM_BASES:
        out[:, base] = wrist + scales.palm * (points[:, base] - wrist)
    for name, chain in FINGER_CHAINS.items():
        base = chain[0]
        for idx in chain[1:]:
            out[:, idx] = out[:, base] + scales.fingers[name] * (
                points[:, idx] - points[:, base]
            )
    return out
