"""Pure OBJ mesh validation, principal-axis geometry, NPZ loading, and relative SE(3) utilities."""
from __future__ import annotations

from collections.abc import Collection
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

KNOWN_MESHES_SCHEMA = "video_only_known_meshes_v1"
KNOWN_MESHES_SOURCE = "known_mesh_override"
ENTITY_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_KNOWN_MESH_KEYS = frozenset({"path", "sha256", "units", "scale_to_m", "require_watertight"})
UNIT_SCALES_TO_M: dict[str, float] = {"m": 1.0, "cm": 0.01, "mm": 0.001}
MAX_MESH_BYTES = 256 * 1024 * 1024


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    p = Path(path)
    if p.suffix != ".npz":
        raise ValueError("explicit NPZ artifact required")
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def relative_pose(T_world_object: np.ndarray, T_world_hand: np.ndarray) -> np.ndarray:
    """Express T_world_hand in the object frame: T_object_hand = inv(T_world_object) @ T_world_hand."""
    return np.linalg.inv(T_world_object) @ T_world_hand


def principal_axes_and_extents(vertices: np.ndarray, faces: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic principal axes (columns, descending variance) and extents along each axis."""
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3:
        raise ValueError("At least three 3D vertices are required for principal axes")
    moment = None
    if faces is not None and len(faces):
        f = np.asarray(faces, dtype=np.int64)
        triangles = v[f]
        area = np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        )
        if np.isfinite(area).all() and area.sum() > 0:
            weights = area / area.sum()
            center = weights @ triangles.mean(1)
            shifted = triangles - center
            sums = shifted.sum(1)
            moment = (
                np.einsum("t,tvi,tvj->ij", weights, shifted, shifted)
                + np.einsum("t,ti,tj->ij", weights, sums, sums)
            ) / 12.0
    if moment is None:
        shifted = v - v.mean(axis=0)
        moment = (shifted.T @ shifted) / max(len(v), 1)
    _, axes = np.linalg.eigh(moment)
    axes = axes[:, ::-1].copy()
    for i in range(3):
        sign = np.sign(axes[np.abs(axes[:, i]).argmax(), i])
        axes[:, i] *= 1.0 if sign == 0 else sign
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    extents = np.ptp(v @ axes, axis=0)
    return axes, extents


def thin_principal_axis(vertices: np.ndarray, faces: np.ndarray | None = None) -> np.ndarray:
    """Return the deterministic unit shortest/thin principal axis of a mesh."""
    axes, extents = principal_axes_and_extents(vertices, faces)
    thin = axes[:, int(np.argmin(extents))].copy()
    norm = float(np.linalg.norm(thin))
    if norm <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return thin / norm


def _validate_entity_id(entity: Any) -> str:
    if (
        not isinstance(entity, str)
        or not ENTITY_ID_RE.fullmatch(entity)
        or entity == "robot"
        or entity.startswith("hand_")
    ):
        raise ValueError(f"Invalid or reserved entity ID in known_meshes: {entity!r}")
    return entity


def inspect_obj_mesh(
    path: str | Path,
    *,
    scale_to_m: float = 1.0,
    min_extent_m: float = 1e-4,
    max_extent_m: float = 10.0,
) -> dict[str, Any]:
    """Validate an .obj mesh file and compute SHA-256, watertightness, and bbox stats."""
    mesh_path = Path(path)
    if not mesh_path.is_absolute():
        raise ValueError(f"Known mesh path must be absolute: {path!r}")
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Known mesh file not found: {mesh_path}")
    if mesh_path.suffix.lower() != ".obj":
        raise ValueError(f"Known mesh must be an .obj file: {mesh_path.name}")
    size = mesh_path.stat().st_size
    if size == 0 or size > MAX_MESH_BYTES:
        raise ValueError(f"Known mesh file size out of bounds ({size} bytes): {mesh_path}")

    scale = float(scale_to_m)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale_to_m must be positive and finite (got {scale_to_m!r})")

    raw = mesh_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("v "):
            parts = stripped.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed OBJ vertex line in {mesh_path}: {stripped!r}")
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif stripped.startswith("f "):
            parts = stripped.split()[1:]
            if len(parts) < 3:
                continue
            ids = []
            for token in parts:
                idx = int(token.split("/")[0])
                ids.append(idx - 1 if idx > 0 else len(vertices) + idx)
            for j in range(1, len(ids) - 1):
                faces.append([ids[0], ids[j], ids[j + 1]])

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError(f"Invalid or nonfinite OBJ vertices in {mesh_path}")
    if f.ndim != 2 or f.shape[1] != 3 or len(f) < 1 or f.min() < 0 or f.max() >= len(v):
        raise ValueError(f"Invalid OBJ face indices in {mesh_path}")

    v_m = v * scale
    tri = v_m[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if not math.isfinite(total_area) or total_area <= 1e-12:
        raise ValueError(f"Degenerate zero-area OBJ mesh: {mesh_path}")

    bbox_min = v_m.min(axis=0)
    bbox_max = v_m.max(axis=0)
    extents = bbox_max - bbox_min
    max_extent = float(extents.max())
    diagonal = float(np.linalg.norm(extents))
    if not np.isfinite(extents).all() or max_extent < min_extent_m or max_extent > max_extent_m:
        raise ValueError(
            f"Bounding box sanity check failed for {mesh_path}: max extent {max_extent:.6g} m "
            f"outside [{min_extent_m}, {max_extent_m}] m (extents={extents.tolist()})"
        )

    half_edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    undirected = np.sort(half_edges, axis=1)
    _, und_counts = np.unique(undirected, axis=0, return_counts=True)
    boundary_edges = int(np.sum(und_counts == 1))
    non_manifold_edges = int(np.sum(und_counts > 2))
    _, dir_counts = np.unique(half_edges, axis=0, return_counts=True)
    consistent_winding = bool(np.all(dir_counts == 1))
    watertight = bool(boundary_edges == 0 and non_manifold_edges == 0 and consistent_winding)

    return {
        "path": str(mesh_path.resolve()),
        "sha256": digest,
        "bytes": int(size),
        "vertices": int(len(v_m)),
        "faces": int(len(f)),
        "surface_area_m2": total_area,
        "bbox_min_m": bbox_min.tolist(),
        "bbox_max_m": bbox_max.tolist(),
        "extents_m": extents.tolist(),
        "diagonal_m": diagonal,
        "watertight": watertight,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "consistent_winding": consistent_winding,
    }


def validate_known_meshes(
    manifest_path: str | Path,
    *,
    expected_entities: Collection[str] | None = None,
    require_watertight: bool = False,
    min_extent_m: float = 1e-4,
    max_extent_m: float = 10.0,
) -> dict[str, Any]:
    """Load and validate a supplied mesh manifest JSON mapping {entity: '/abs/path/to/mesh.obj'}."""
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"Known meshes manifest not found: {mpath}")
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Known meshes manifest must be a nonempty JSON object mapping entity -> path")

    expected_set = set(expected_entities) if expected_entities is not None else None
    validated_entities: dict[str, dict[str, Any]] = {}

    for entity_key, entry in raw.items():
        entity = _validate_entity_id(entity_key)
        if expected_set is not None and entity not in expected_set:
            raise ValueError(
                f"Known mesh entity {entity!r} is not declared in hints entities {sorted(expected_set)}"
            )

        expected_sha: str | None = None
        entry_units = "m"
        entry_scale = 1.0
        entry_require_watertight = require_watertight

        if isinstance(entry, str):
            raw_mesh_path = entry
        elif isinstance(entry, dict):
            extra = set(entry) - ALLOWED_KNOWN_MESH_KEYS
            if extra:
                raise ValueError(f"{entity}: unsupported known_meshes fields {sorted(extra)}")
            if not isinstance(entry.get("path"), str) or not entry["path"].strip():
                raise ValueError(f"{entity}: known_meshes entry requires a nonempty string 'path'")
            raw_mesh_path = entry["path"]
            if "sha256" in entry and entry["sha256"] is not None:
                cand_sha = str(entry["sha256"]).lower()
                if not SHA256_RE.fullmatch(cand_sha):
                    raise ValueError(f"{entity}: invalid expected sha256 {entry['sha256']!r}")
                expected_sha = cand_sha
            if "units" in entry and entry["units"] is not None:
                entry_units = str(entry["units"]).lower()
                if entry_units not in UNIT_SCALES_TO_M:
                    raise ValueError(f"{entity}: unsupported mesh units {entry['units']!r}")
                entry_scale = UNIT_SCALES_TO_M[entry_units]
            if "scale_to_m" in entry and entry["scale_to_m"] is not None:
                entry_scale = float(entry["scale_to_m"])
            if "require_watertight" in entry:
                if type(entry["require_watertight"]) is not bool:
                    raise ValueError(f"{entity}: require_watertight must be boolean")
                entry_require_watertight = entry_require_watertight or entry["require_watertight"]
        else:
            raise ValueError(
                f"{entity}: known_meshes value must be an absolute path string or object (got {type(entry).__name__})"
            )

        stats = inspect_obj_mesh(
            raw_mesh_path,
            scale_to_m=entry_scale,
            min_extent_m=min_extent_m,
            max_extent_m=max_extent_m,
        )
        if expected_sha is not None and stats["sha256"] != expected_sha:
            raise ValueError(
                f"{entity}: SHA-256 mismatch for {raw_mesh_path} "
                f"(expected {expected_sha}, got {stats['sha256']})"
            )
        if entry_require_watertight and not stats["watertight"]:
            raise ValueError(
                f"{entity}: mesh is not watertight "
                f"(boundary_edges={stats['boundary_edges']}, non_manifold_edges={stats['non_manifold_edges']})"
            )

        validated_entities[entity] = {
            "entity": entity,
            "mesh_source": KNOWN_MESHES_SOURCE,
            "scale_to_m": entry_scale,
            "units": entry_units,
            **stats,
        }

    return {
        "schema": KNOWN_MESHES_SCHEMA,
        "mesh_source": KNOWN_MESHES_SOURCE,
        "manifest_path": str(mpath),
        "manifest_sha256": sha256_file(mpath),
        "overridden_entities": sorted(validated_entities),
        "entities": validated_entities,
    }
