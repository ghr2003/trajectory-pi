"""Unified Pass-1 HandReferenceTrack loader (SPEC.md §5.1).

Emits `workbench.telemetry.HandReferenceTrack` with strict monotonic `times_s`
and SO(3) shortest-arc hemisphere-aligned `pose7_wxyz` quaternions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from workbench.telemetry import HandReferenceTrack


def normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.shape[-1] != 4:
        raise ValueError(f"Expected quaternion shape (..., 4), got {arr.shape}")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, arr / np.where(norms > 1e-12, norms, 1.0), np.array([1.0, 0.0, 0.0, 0.0]))
    return safe[0] if single else safe


def align_quat_hemisphere_wxyz(quats: np.ndarray) -> np.ndarray:
    """Enforce consecutive shortest-arc hemisphere continuity (dot(q[i-1], q[i]) >= 0)."""
    q = normalize_quat_wxyz(quats).copy()
    if q.shape[0] <= 1:
        return q
    for i in range(1, q.shape[0]):
        if float(np.dot(q[i - 1], q[i])) < 0.0:
            q[i] = -q[i]
    return q


def mat4_to_pos_quat_wxyz(mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert `(4, 4)` or `(N, 4, 4)` homogeneous transforms to `(pos, quat_wxyz)`."""
    arr = np.asarray(mats, dtype=np.float64)
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (N, 4, 4) transform array, got {arr.shape}")
    n = arr.shape[0]
    pos = arr[:, :3, 3].copy()
    quats = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        R = arr[i, :3, :3]
        tr = float(R[0, 0] + R[1, 1] + R[2, 2])
        if tr > 0.0:
            s = 2.0 * np.sqrt(tr + 1.0)
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
        quats[i] = [qw, qx, qy, qz]
    quats = align_quat_hemisphere_wxyz(quats)
    if single:
        return pos[0], quats[0]
    return pos, quats


def _build_track(
    side: str,
    times_s: Any,
    pose7_wxyz: Any,
    *,
    joints_rad: Any = None,
    actuator_ids: Any = None,
    joint_names: Any = (),
    source_priority: str = "reference",
) -> HandReferenceTrack:
    t_arr = np.asarray(times_s, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError(f"HandReferenceTrack[{side!r}].times_s must be non-empty 1D array, got {t_arr.shape}")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError(f"HandReferenceTrack[{side!r}].times_s contains non-finite values")
    if t_arr.size > 1 and not np.all(np.diff(t_arr) > 0.0):
        raise ValueError(f"HandReferenceTrack[{side!r}].times_s must be strictly increasing")

    p7 = np.asarray(pose7_wxyz, dtype=np.float64)
    if p7.shape != (t_arr.size, 7):
        raise ValueError(f"HandReferenceTrack[{side!r}].pose7_wxyz shape {p7.shape} != ({t_arr.size}, 7)")
    if not np.all(np.isfinite(p7)):
        raise ValueError(f"HandReferenceTrack[{side!r}].pose7_wxyz contains non-finite values")
    p7 = p7.copy()
    p7[:, 3:7] = align_quat_hemisphere_wxyz(p7[:, 3:7])

    j_arr = np.asarray(joints_rad, dtype=np.float64).copy() if joints_rad is not None else None
    if j_arr is not None and (j_arr.ndim != 2 or j_arr.shape[0] != t_arr.size):
        raise ValueError(f"HandReferenceTrack[{side!r}].joints_rad shape {j_arr.shape} incompatible with N={t_arr.size}")
    a_arr = np.asarray(actuator_ids, dtype=np.int32).copy() if actuator_ids is not None else None
    j_names = tuple(str(n) for n in (joint_names or ()))
    return HandReferenceTrack(
        hand_name=str(side),
        times_s=t_arr.copy(),
        pos_world_m=p7[:, :3].copy(),
        quat_wxyz=p7[:, 3:7].copy(),
        joints_rad=j_arr,
        joint_names=j_names,
        actuator_ids=a_arr,
        source_priority=str(source_priority or "reference"),
    )


def load_pass1_tracks_from_dict(payload: Mapping[str, Any]) -> dict[str, HandReferenceTrack]:
    """Build `dict[side, HandReferenceTrack]` from an in-memory or JSON dictionary."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload, got {type(payload).__name__}")
    raw_hands = payload.get("hands") if isinstance(payload.get("hands"), Mapping) else payload
    tracks: dict[str, HandReferenceTrack] = {}
    for side, item in raw_hands.items():
        if isinstance(item, HandReferenceTrack):
            tracks[str(side)] = item
            continue
        if not isinstance(item, Mapping):
            continue
        if "pose7_wxyz" in item:
            pose7 = item["pose7_wxyz"]
        elif "matrices" in item or "transforms" in item:
            mats = item.get("matrices") if "matrices" in item else item.get("transforms")
            pos, quat = mat4_to_pos_quat_wxyz(np.asarray(mats, dtype=np.float64))
            pose7 = np.column_stack((pos, quat))
        elif "pos" in item and "quat_wxyz" in item:
            pose7 = np.column_stack((np.asarray(item["pos"], dtype=np.float64), np.asarray(item["quat_wxyz"], dtype=np.float64)))
        else:
            continue
        t_src = item.get("times_s") if item.get("times_s") is not None else payload.get("times_s")
        tracks[str(side)] = _build_track(
            str(side),
            t_src,
            pose7,
            joints_rad=item.get("joints_rad"),
            actuator_ids=item.get("actuator_ids"),
            joint_names=item.get("joint_names") or (),
        )
    return tracks


def load_pass1_tracks_from_scene(scene: Any) -> dict[str, HandReferenceTrack]:
    """Extract `dict[side, HandReferenceTrack]` from a Pass-1 `Scene` or stub."""
    if scene is None:
        return {}
    explicit = getattr(scene, "pass1_hand_tracks", None)
    if isinstance(explicit, Mapping) and explicit:
        return load_pass1_tracks_from_dict(explicit)

    b = getattr(scene, "b", None)
    t_arr = getattr(scene, "t", None)
    roots = getattr(scene, "roots", None)
    q_arr = getattr(scene, "q", None)
    if b is None or t_arr is None or roots is None:
        return {}

    hands_meta = getattr(b, "hands", None) or ()
    aids_all = getattr(b, "aids", None)
    t_np = np.asarray(t_arr, dtype=np.float64)
    q_np = np.asarray(q_arr, dtype=np.float64) if q_arr is not None else None
    tracks: dict[str, HandReferenceTrack] = {}
    for hi, h in enumerate(hands_meta):
        if hi >= len(roots):
            break
        side = str(h["side"])
        root_sampler = roots[hi]
        raw_p = getattr(root_sampler, "p", root_sampler)
        mats = np.asarray(raw_p, dtype=np.float64)
        if mats.ndim == 3 and mats.shape[-2:] == (4, 4):
            pos, quat = mat4_to_pos_quat_wxyz(mats)
            pose7 = np.column_stack((pos, quat))
        elif mats.ndim == 2 and mats.shape[-1] == 7:
            pose7 = mats.copy()
        else:
            continue
        sl = h.get("slice")
        joints_rad = None
        act_ids = None
        if q_np is not None and sl is not None:
            joints_rad = np.asarray(q_np[:, sl], dtype=np.float64)
            if aids_all is not None:
                act_ids = np.asarray(aids_all[sl], dtype=np.int64)
        tracks[side] = _build_track(
            side,
            t_np,
            pose7,
            joints_rad=joints_rad,
            actuator_ids=act_ids,
            joint_names=h.get("joint_names") or (),
            source_priority="staged_reference",
        )
    return tracks


def load_video_tracks_from_scene(scene: Any) -> dict[str, HandReferenceTrack]:
    """Extract raw video hand reference tracks (``scene.roots_video`` / ``scene.q_video``) when present.

    Strictly distinct from Stage-3 retarget reference tracks (``scene.roots`` / ``scene.q``);
    delegates to ``workbench.telemetry.extract_scene_video_hand_track`` and returns ``{}``
    rather than falling back to Stage-3 tracks or crashing on non-finite/malformed fields.
    """
    if scene is None:
        return {}
    b = getattr(scene, "b", None)
    t_arr = getattr(scene, "t", None)
    roots_v = getattr(scene, "roots_video", None)
    if b is None or t_arr is None or roots_v is None:
        return {}

    from workbench.telemetry import extract_scene_video_hand_track

    hands_meta = getattr(b, "hands", None) or ()
    tracks: dict[str, HandReferenceTrack] = {}
    for hi, h in enumerate(hands_meta):
        if not isinstance(h, Mapping) or "side" not in h:
            continue
        side = str(h["side"])
        trk = extract_scene_video_hand_track(
            scene,
            hand_name=side,
            slot=hi,
            hand_entry=h,
            times_s=t_arr,
            source_priority="raw_video_reference",
        )
        if trk is not None:
            tracks[side] = trk
    return tracks


def load_pass1_tracks_from_path(path: Path | str) -> dict[str, HandReferenceTrack]:
    """Load `HandReferenceTrack` mapping from a persisted JSON or NPZ file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Pass-1 hand tracks file not found: {p}")
    if p.suffix.lower() == ".npz":
        tracks: dict[str, HandReferenceTrack] = {}
        with np.load(p, allow_pickle=False) as npz:
            sides_raw = npz["sides"].tolist() if "sides" in npz else []
            if not sides_raw:
                for key in npz.files:
                    if key.endswith("_pose7_wxyz"):
                        sides_raw.append(key[: -len("_pose7_wxyz")])
            for side in sides_raw:
                s = str(side)
                t_key = f"{s}_times_s" if f"{s}_times_s" in npz else "times_s"
                j_key = f"{s}_joints_rad"
                a_key = f"{s}_actuator_ids"
                jn_key = f"{s}_joint_names"
                tracks[s] = _build_track(
                    s,
                    npz[t_key],
                    npz[f"{s}_pose7_wxyz"],
                    joints_rad=npz[j_key] if j_key in npz else None,
                    actuator_ids=npz[a_key] if a_key in npz else None,
                    joint_names=npz[jn_key].tolist() if jn_key in npz else (),
                )
        return tracks

    doc = json.loads(p.read_text(encoding="utf-8"))
    return load_pass1_tracks_from_dict(doc)


__all__ = [
    "align_quat_hemisphere_wxyz",
    "load_pass1_tracks_from_dict",
    "load_pass1_tracks_from_path",
    "load_pass1_tracks_from_scene",
    "load_video_tracks_from_scene",
    "mat4_to_pos_quat_wxyz",
    "normalize_quat_wxyz",
]
