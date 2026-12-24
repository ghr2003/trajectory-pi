"""Pure read-only surface point-cloud F-score / Chamfer Distance and DexAgent tracking metrics.

Provides an independent, embodiment-agnostic benchmark evaluation module shared by
production reports and Research Lab comparisons.

Default normalization (``normalization="bbox_diagonal"``) matches the RoDex / OakInk2
reference protocol (``object_surface_metrics.py``) to ``< 1e-12``:
- ``SURFACE_SAMPLES = 1024``, deterministic area-weighted sampling (``seed = 0``)
- ``distance_scale_m = ||ptp(reference_mesh_vertices)||_2`` (bounding-box diagonal)
- ``f_5`` at normalized distance ``<= 0.05`` (percentage in ``[0, 100]``)
- ``f_10`` at normalized distance ``<= 0.10`` (percentage in ``[0, 100]``)
- ``cd_x100 = 50 * (mean(fwd_norm**2) + mean(bwd_norm**2))``
- ``cd_mm = 500 * (mean(fwd_m) + mean(bwd_m))``

Also supports ``normalization="metric_meters"`` for explicit physical millimeter
threshold diagnostics without ever conflating the two conventions.

Zero mutation, zero arbitrary pass/fail gates, fail-closed on empty/non-finite inputs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

METRIC_NAMES = ("f_5", "f_10", "cd_x100")
SURFACE_SAMPLES = 1024
VALID_NORMALIZATIONS = ("bbox_diagonal", "metric_meters")
RODEX_SURFACE_CONTRACT = {
    "f_5_threshold": 0.05,
    "f_10_threshold": 0.10,
    "f_score_range": [0, 100],
    "f_score_units": "percent",
    "normalization": "same reference mesh bounding box diagonal for both surfaces",
    "cd": "100 times the mean of both directional mean squared normalized Euclidean distances",
    "cd_display_unit": "10^-2",
    "cd_mm": "diagnostic: mean of both directional mean Euclidean distances in mm",
    "alignment": "registered world frame and source clock; no alignment to the answer",
    "sampling": "area weighted, with fixed seed 0",
    "surface_samples": SURFACE_SAMPLES,
}


def _load_obj_triangles(mesh_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices [V,3] and triangulated faces [F,3] from a Wavefront OBJ or via trimesh."""
    p = Path(mesh_path)
    if not p.is_file():
        raise FileNotFoundError(f"Surface mesh not found: {p}")
    if p.suffix.lower() != ".obj":
        import trimesh

        loaded = trimesh.load(str(p), force="mesh", process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
        verts = np.asarray(loaded.vertices, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(loaded.faces, dtype=np.int64).reshape(-1, 3)
        if len(verts) == 0 or len(faces) == 0:
            raise ValueError(f"Mesh has no valid vertices or faces: {p}")
        if not np.isfinite(verts).all():
            raise ValueError(f"Mesh contains non-finite vertices: {p}")
        if faces.min() < 0 or faces.max() >= len(verts):
            raise ValueError(f"Mesh contains out-of-range face indices: {p}")
        return verts, faces

    verts_list: list[list[float]] = []
    faces_list: list[tuple[int, int, int]] = []
    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("f "):
            parts = line.split()[1:]
            idx: list[int] = []
            for tok in parts:
                v_str = tok.split("/", 1)[0]
                if not v_str:
                    continue
                vi = int(v_str)
                idx.append(vi - 1 if vi > 0 else len(verts_list) + vi)
            for k in range(1, len(idx) - 1):
                faces_list.append((idx[0], idx[k], idx[k + 1]))
    if not verts_list or not faces_list:
        raise ValueError(f"Mesh has no valid vertices or faces: {p}")
    verts = np.asarray(verts_list, dtype=np.float64)
    faces = np.asarray(faces_list, dtype=np.int64)
    if not np.isfinite(verts).all():
        raise ValueError(f"Mesh contains non-finite vertices: {p}")
    if faces.min() < 0 or faces.max() >= len(verts):
        raise ValueError(f"Mesh contains out-of-range face indices: {p}")
    return verts, faces


def mesh_bbox_diagonal_m(mesh_path: str | Path) -> float:
    """Return the exact Euclidean bounding-box diagonal ``||ptp(vertices)||_2`` in metres."""
    verts, _ = _load_obj_triangles(mesh_path)
    diag = float(np.linalg.norm(np.ptp(verts, axis=0)))
    if not (math.isfinite(diag) and diag > 0.0):
        raise ValueError(f"Degenerate zero-extent surface mesh: {mesh_path}")
    return diag


def sample_mesh_surface_points(
    mesh_path: str | Path,
    *,
    n_points: int = SURFACE_SAMPLES,
    seed: int = 0,
    return_scale: bool = False,
    prefer_trimesh: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Deterministically sample ``n_points`` uniformly by triangle area in the mesh's local frame.

    When ``return_scale=True``, returns ``(points, distance_scale_m)`` where
    ``distance_scale_m`` is the exact full-mesh bounding-box diagonal (identical to
    ``float(np.linalg.norm(trimesh.load(mesh_path, force='mesh').extents))``).
    """
    count = int(n_points)
    if count < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points!r}")

    if prefer_trimesh:
        import trimesh

        mesh = trimesh.load(str(Path(mesh_path)), force="mesh")
        if not np.isfinite(mesh.area) or float(mesh.area) <= 0.0:
            raise ValueError(f"Degenerate zero-area surface mesh: {mesh_path}")
        pts_tm, _ = trimesh.sample.sample_surface(mesh, count, seed=int(seed))
        pts_arr = np.ascontiguousarray(pts_tm, dtype=np.float64)
        scale_m = float(np.linalg.norm(mesh.extents))
        if not (math.isfinite(scale_m) and scale_m > 0.0):
            raise ValueError(f"Degenerate zero-extent surface mesh: {mesh_path}")
        return (pts_arr, scale_m) if return_scale else pts_arr

    verts, faces = _load_obj_triangles(mesh_path)
    tri = verts[faces]  # [F, 3, 3]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(np.sum(areas))
    if not (math.isfinite(total_area) and total_area > 0.0):
        raise ValueError(f"Degenerate zero-area surface mesh: {mesh_path}")
    scale_m = float(np.linalg.norm(np.ptp(verts, axis=0)))
    if not (math.isfinite(scale_m) and scale_m > 0.0):
        raise ValueError(f"Degenerate zero-extent surface mesh: {mesh_path}")
    probs = areas / total_area
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(len(faces), size=count, replace=True, p=probs)
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    w0 = 1.0 - u
    w1 = u * (1.0 - v)
    w2 = u * v
    picked = tri[chosen]
    pts = w0[:, None] * picked[:, 0] + w1[:, None] * picked[:, 1] + w2[:, None] * picked[:, 2]
    pts_arr = np.ascontiguousarray(pts, dtype=np.float64)
    return (pts_arr, scale_m) if return_scale else pts_arr


def _validate_points(points: Any, label: str = "points") -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 1 or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be finite non-empty [N, 3] in metres, got {arr.shape}")
    return arr


def _as_pose_mats(poses: Any) -> np.ndarray:
    """Convert ``[T, 4, 4]`` SE(3) matrices or ``[T, 7]`` (xyz + wxyz) into ``[T, 4, 4]``."""
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (4, 4):
        arr = arr[None, :, :]
    elif arr.ndim == 1 and arr.shape == (7,):
        arr = arr[None, :]
    if arr.ndim == 3 and arr.shape[1:] == (4, 4):
        if len(arr) < 1:
            raise ValueError("poses must contain at least 1 frame")
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite pose matrices in surface metrics")
        return arr
    if arr.ndim == 2 and arr.shape[1] == 7:
        if len(arr) < 1:
            raise ValueError("poses must contain at least 1 frame")
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite xyz+wxyz poses in surface metrics")
        mats = np.tile(np.eye(4, dtype=np.float64), (len(arr), 1, 1))
        mats[:, :3, 3] = arr[:, :3]
        q_wxyz = arr[:, 3:7]
        norms = np.linalg.norm(q_wxyz, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Zero-norm quaternion in surface metrics")
        q_xyzw = np.roll(q_wxyz / norms, -1, axis=1)
        mats[:, :3, :3] = Rotation.from_quat(q_xyzw).as_matrix()
        return mats
    raise ValueError(f"Expected poses shape [T,4,4] or [T,7], got {arr.shape}")


def _score_distances_array(
    forward: np.ndarray,
    backward: np.ndarray,
    *,
    normalization: str,
    distance_scale_m: float | None,
    thresholds_normalized: tuple[float, ...],
    thresholds_m: tuple[float, ...],
) -> dict[str, np.ndarray]:
    if normalization not in VALID_NORMALIZATIONS:
        raise ValueError(f"Unsupported normalization={normalization!r}; expected one of {VALID_NORMALIZATIONS}")
    fwd = np.asarray(forward, dtype=np.float64)
    bwd = np.asarray(backward, dtype=np.float64)
    result: dict[str, np.ndarray] = {
        "cd_mm": 500.0 * (np.mean(fwd, axis=-1) + np.mean(bwd, axis=-1)),
    }
    if normalization == "bbox_diagonal":
        if distance_scale_m is None or not math.isfinite(float(distance_scale_m)) or float(distance_scale_m) <= 0.0:
            raise ValueError("bbox_diagonal normalization requires a finite positive distance_scale_m in metres")
        scale = float(distance_scale_m)
        fwd_n = fwd / scale
        bwd_n = bwd / scale
        for tol in thresholds_normalized:
            prec = np.mean(fwd_n <= tol, axis=-1)
            rec = np.mean(bwd_n <= tol, axis=-1)
            denom = prec + rec
            f_pct = np.divide(200.0 * prec * rec, denom, out=np.zeros_like(prec, dtype=np.float64), where=denom > 0.0)
            pct_tag = int(round(tol * 100.0))
            result[f"f_{pct_tag}"] = f_pct
        result["cd_x100"] = 50.0 * (np.mean(fwd_n ** 2, axis=-1) + np.mean(bwd_n ** 2, axis=-1))
    else:
        for thr in thresholds_m:
            prec = np.mean(fwd <= thr, axis=-1)
            rec = np.mean(bwd <= thr, axis=-1)
            denom = prec + rec
            f_pct = np.divide(200.0 * prec * rec, denom, out=np.zeros_like(prec, dtype=np.float64), where=denom > 0.0)
            mm_tag = int(round(thr * 1e3))
            result[f"f_{mm_tag}"] = f_pct
        result["cd_x100"] = 50.0 * (np.mean(fwd ** 2, axis=-1) + np.mean(bwd ** 2, axis=-1))
    return result


def compare_surface_point_clouds(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    distance_scale_m: float | None = None,
    normalization: str = "bbox_diagonal",
    thresholds_normalized: Sequence[float] = (0.05, 0.10),
    thresholds_m: Sequence[float] = (0.005, 0.010),
) -> dict[str, float]:
    """Compare two registered world-frame point clouds (matching RoDex ``compare_surfaces``)."""
    cand = _validate_points(candidate, "candidate")
    ref = _validate_points(reference, "reference")
    scale = distance_scale_m
    if normalization == "bbox_diagonal" and scale is None:
        scale = float(np.linalg.norm(np.ptp(ref, axis=0)))
    thrs_n = tuple(float(t) for t in thresholds_normalized)
    thrs_m = tuple(float(t) for t in thresholds_m)
    if normalization == "bbox_diagonal":
        if not thrs_n or any((not math.isfinite(t) or t <= 0.0) for t in thrs_n):
            raise ValueError(f"thresholds_normalized must be positive finite values, got {thresholds_normalized!r}")
    else:
        if not thrs_m or any((not math.isfinite(t) or t <= 0.0) for t in thrs_m):
            raise ValueError(f"thresholds_m must be positive finite metres, got {thresholds_m!r}")
    fwd = cKDTree(ref).query(cand, k=1)[0]
    bwd = cKDTree(cand).query(ref, k=1)[0]
    scores = _score_distances_array(
        fwd,
        bwd,
        normalization=normalization,
        distance_scale_m=scale,
        thresholds_normalized=thrs_n,
        thresholds_m=thrs_m,
    )
    return {k: float(v) for k, v in scores.items()}


def compute_surface_fscore_cd(
    actual_poses: Any,
    ref_poses: Any,
    local_points_m: np.ndarray,
    *,
    distance_scale_m: float | None = None,
    normalization: str = "bbox_diagonal",
    thresholds_normalized: Sequence[float] = (0.05, 0.10),
    thresholds_m: Sequence[float] = (0.005, 0.010),
    sample_stride: int = 1,
    return_series: bool = False,
) -> dict[str, Any]:
    """Compute per-frame and mean/terminal F-5, F-10, CD*100, CD(mm), epos(m), erot(rad).

    Works identically for free rigid roots and articulated child links (any body with 6-DoF
    world poses ``actual_poses`` vs ``ref_poses`` and local surface points ``local_points_m``).

    Uses a single object-frame ``cKDTree(local_points_m)`` across all frames, matching RoDex
    ``object_surface_metrics.pose_track_metrics`` to machine precision (``< 1e-12``).
    """
    if normalization not in VALID_NORMALIZATIONS:
        raise ValueError(f"Unsupported normalization={normalization!r}; expected one of {VALID_NORMALIZATIONS}")
    act = _as_pose_mats(actual_poses)
    ref = _as_pose_mats(ref_poses)
    if act.shape != ref.shape:
        raise ValueError(f"actual_poses shape {act.shape} != ref_poses shape {ref.shape}")
    pts = _validate_points(local_points_m, "local_points_m")
    stride = int(sample_stride)
    if stride < 1:
        raise ValueError(f"sample_stride must be >= 1, got {sample_stride!r}")
    thrs_n = tuple(float(t) for t in thresholds_normalized)
    thrs_m = tuple(float(t) for t in thresholds_m)
    if normalization == "bbox_diagonal":
        if not thrs_n or any((not math.isfinite(t) or t <= 0.0) for t in thrs_n):
            raise ValueError(f"thresholds_normalized must be positive finite values, got {thresholds_normalized!r}")
        scale = float(np.linalg.norm(np.ptp(pts, axis=0))) if distance_scale_m is None else float(distance_scale_m)
        if not (math.isfinite(scale) and scale > 0.0):
            raise ValueError(f"bbox_diagonal normalization requires positive finite distance_scale_m, got {scale!r}")
    else:
        if not thrs_m or any((not math.isfinite(t) or t <= 0.0) for t in thrs_m):
            raise ValueError(f"thresholds_m must contain positive finite metres, got {thresholds_m!r}")
        scale = None if distance_scale_m is None else float(distance_scale_m)

    T = len(act)
    indices = list(range(0, T, stride))
    if indices[-1] != T - 1:
        indices.append(T - 1)
    idx_arr = np.asarray(indices, dtype=np.int64)

    # Full-resolution SE(3) pose errors (m, rad)
    epos_all = np.linalg.norm(act[:, :3, 3] - ref[:, :3, 3], axis=1)
    r_rel = np.einsum("tji,tjk->tik", ref[:, :3, :3], act[:, :3, :3])
    erot_all = np.linalg.norm(Rotation.from_matrix(r_rel).as_rotvec(), axis=1)

    # Single object-frame KDTree queries (exact isometric equivalence to world-frame queries).
    r_act = act[idx_arr, :3, :3]
    r_ref = ref[idx_arr, :3, :3]
    delta = act[idx_arr, :3, 3] - ref[idx_arr, :3, 3]
    target_from_actual = np.swapaxes(r_ref, 1, 2) @ r_act
    target_offset = np.einsum("tji,tj->ti", r_ref, delta)
    actual_offset = np.einsum("tji,tj->ti", r_act, -delta)

    tree = cKDTree(pts)
    forward = np.empty((len(indices), len(pts)), dtype=np.float64)
    backward = np.empty((len(indices), len(pts)), dtype=np.float64)
    for k_idx, (rot_t, t_off, a_off) in enumerate(zip(target_from_actual, target_offset, actual_offset)):
        forward[k_idx] = tree.query(pts @ rot_t.T + t_off, k=1)[0]
        backward[k_idx] = tree.query(pts @ rot_t + a_off, k=1)[0]

    series = _score_distances_array(
        forward,
        backward,
        normalization=normalization,
        distance_scale_m=scale,
        thresholds_normalized=thrs_n,
        thresholds_m=thrs_m,
    )
    mean_dict = {k: float(np.mean(v)) for k, v in series.items()}
    term_dict = {k: float(v[-1]) for k, v in series.items()}
    worst_i = int(np.argmax(series["cd_x100"]))
    out: dict[str, Any] = {
        "normalization": normalization,
        "distance_scale_m": scale,
        "frames_total": int(T),
        "frames_evaluated": int(len(indices)),
        "mean": mean_dict,
        "terminal": term_dict,
        "worst_cd": {
            "frame_index": int(indices[worst_i]),
            "cd_x100": float(series["cd_x100"][worst_i]),
            "cd_mm": float(series["cd_mm"][worst_i]),
        },
        "epos_mean_m": float(np.mean(epos_all)),
        "epos_max_m": float(np.max(epos_all)),
        "erot_mean_rad": float(np.mean(erot_all)),
        "erot_max_rad": float(np.max(erot_all)),
    }
    if return_series:
        out["frame_indices"] = [int(i) for i in indices]
        out["series"] = {k: v.tolist() for k, v in series.items()}
    return out


def evaluate_entities_surface_metrics(
    actual_by_entity: Mapping[str, Any],
    ref_by_entity: Mapping[str, Any],
    mesh_by_entity: Mapping[str, str | Path],
    *,
    n_points: int = SURFACE_SAMPLES,
    seed: int = 0,
    normalization: str = "bbox_diagonal",
    thresholds_normalized: Sequence[float] = (0.05, 0.10),
    thresholds_m: Sequence[float] = (0.005, 0.010),
    sample_stride: int = 1,
    prefer_trimesh: bool = False,
    return_series: bool = False,
) -> dict[str, Any]:
    """Evaluate surface F-score, CD, and pose errors across multiple entities or articulated links."""
    per_entity: dict[str, Any] = {}
    epos_means: list[float] = []
    erot_means: list[float] = []
    scales_by_entity: dict[str, float] = {}
    for eid in sorted(mesh_by_entity.keys()):
        if eid not in actual_by_entity or eid not in ref_by_entity:
            raise KeyError(f"Entity {eid!r} missing from actual_by_entity or ref_by_entity")
        pts, scale_m = sample_mesh_surface_points(
            mesh_by_entity[eid],
            n_points=n_points,
            seed=seed,
            return_scale=True,
            prefer_trimesh=prefer_trimesh,
        )
        scales_by_entity[eid] = scale_m
        row = compute_surface_fscore_cd(
            actual_by_entity[eid],
            ref_by_entity[eid],
            pts,
            distance_scale_m=scale_m,
            normalization=normalization,
            thresholds_normalized=thresholds_normalized,
            thresholds_m=thresholds_m,
            sample_stride=sample_stride,
            return_series=return_series,
        )
        per_entity[eid] = row
        epos_means.append(row["epos_mean_m"])
        erot_means.append(row["erot_mean_rad"])

    summary: dict[str, Any] = {
        "normalization": normalization,
        "entity_ids": sorted(per_entity.keys()),
        "distance_scale_m_by_entity": scales_by_entity,
        "epos_mean_m": float(np.mean(epos_means)) if epos_means else None,
        "erot_mean_rad": float(np.mean(erot_means)) if erot_means else None,
    }
    if per_entity:
        sample_keys = list(next(iter(per_entity.values()))["mean"].keys())
        summary["mean"] = {
            k: float(np.mean([per_entity[e]["mean"][k] for e in per_entity]))
            for k in sample_keys
        }
        summary["terminal"] = {
            k: float(np.mean([per_entity[e]["terminal"][k] for e in per_entity]))
            for k in sample_keys
        }
    return {"contract": dict(RODEX_SURFACE_CONTRACT), "per_entity": per_entity, "aggregate": summary}


__all__ = [
    "METRIC_NAMES",
    "RODEX_SURFACE_CONTRACT",
    "SURFACE_SAMPLES",
    "VALID_NORMALIZATIONS",
    "compare_surface_point_clouds",
    "compute_surface_fscore_cd",
    "evaluate_entities_surface_metrics",
    "mesh_bbox_diagonal_m",
    "sample_mesh_surface_points",
]
