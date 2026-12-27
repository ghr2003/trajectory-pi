"""Thin optional Mocap -> Stage 1 FRONTEND_MANIFEST.json + Stage 2 Semantic Spec adapter.

Treats a verified canonical `operation_library_v1` mocap clip (e.g. TACO or GRAB;
never EgoDex) as a zero-perception-error Stage 1 Frontend emitting the standard
SHA-256-bound `video_only_frontend_manifest_v1` directory, then feeding straight
into the existing Pass 1 Stage 2 -> Stage 3 -> Stage 4 pipeline:
  - Reuses `pass1.retarget.sharpa` (`calibrated_retarget` + `fill_retarget` +
    `smooth_work_center`) and `pass1.retarget.bank` (`build_bank` / `write_bank`).
  - Emits deterministic zero-LLM `VIDEO_SEMANTIC_SPEC.json` & `AUTHORING_STATE.json`
    strictly validated by `library.phase_interactions.validate` and
    `authoring_adapter.state.validate_spec`.
  - Records explicit `input_source_mode="optional_mocap_frontend"` and
    `mocap_provenance` while keeping `uses_egodex_labels=False` (enforced by
    rejecting any EgoDex clip) and leaving the default pure-RGB pipeline 100%
    untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PIPELINE_ROOT.parent
OP_LIB_ROOT = CODE_ROOT / "operation_library_v1"
for _path in (str(CODE_ROOT), str(OP_LIB_ROOT)):
    if Path(_path).is_dir() and _path not in sys.path:
        sys.path.insert(0, _path)
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401
from pass1._namespace import build_pass1_pythonpath  # noqa: E402

from authoring_adapter.state import digest as authoring_digest, initial_state, validate_spec
from frontend.components import artifact, checked, read as read_json, sha
from frontend.evidence_provenance import (
    build_channel_provenance,
    classify_mocap_contact_provenance,
)
from pass1.geometry.mesh_io import inspect_obj_mesh
from frontend.real_rgb_bridge import (
    REAL_RGB_VIDEO_CAPTURE_SOURCE,
    export_aligned_real_rgb,
    probe_real_rgb_calibrations,
)
try:
    from pass1._internal.world_up_frame import (
        VALID_SOURCE_UP_AXIS_MODES,
        apply_world_rigid_transform_to_points,
        apply_world_rigid_transform_to_poses,
        infer_world_up_axis_from_cameras,
        is_identity_transform,
        measure_camera_uprightness,
        normalize_up_axis_spec,
        transform_to_z_up,
        up_axis_from_coordinate_frame_label,
        validate_rigid_se3_transform,
        verify_bound_camera_world_up,
    )
except ImportError:
    from _internal.world_up_frame import (
        VALID_SOURCE_UP_AXIS_MODES,
        apply_world_rigid_transform_to_points,
        apply_world_rigid_transform_to_poses,
        infer_world_up_axis_from_cameras,
        is_identity_transform,
        measure_camera_uprightness,
        normalize_up_axis_spec,
        transform_to_z_up,
        up_axis_from_coordinate_frame_label,
        validate_rigid_se3_transform,
        verify_bound_camera_world_up,
    )
from pass1.frontend.contracts import (
    _validate_hints_contract,
    bank_object,
    frontend_deployment,
    participating_hands,
    reference_banks,
    write as write_json,
)
from frontend.source_identity import source_id
from pass1.geometry.appearance import appearance_dependencies, transform_obj
from pass1.retarget.bank import build_bank, write_bank
from library.common import load_clip, se3
from library.phase_interactions import (
    AIRBORNE_ROLES,
    REGIONS as SEMANTIC_REGIONS,
    REHEARSAL_OPPOSITION_COS_MAX,
    REHEARSAL_SUPPORT_UPWARD_Z_MIN,
    SEMANTIC_SCHEMA,
    validate as validate_semantic,
)
from library.reused.mapping import CANONICAL_NAMES

FRONTEND_SCHEMA = "video_only_frontend_manifest_v1"
INPUT_SOURCE_MODE = "optional_mocap_frontend"
MESH_SOURCE = "mocap_ground_truth_mesh"
VIDEO_CAPTURE_SOURCE = "mocap_virtual_rerendered_video"
PROVENANCE_SCHEMA = "mocap_frontend_provenance.v1"
DEFAULT_IMAGE_SIZE_WH: tuple[int, int] = (640, 480)
ENTITY_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
UNIT_SCALES_TO_M: dict[str, float] = {"m": 1.0, "cm": 0.01, "mm": 0.001}

# Canonical 21-keypoint indices per anatomical contact region.
CANONICAL_REGION_KEYPOINTS: dict[str, tuple[int, ...]] = {
    "thumb": (3, 4),
    "index": (7, 8),
    "middle": (11, 12),
    "ring": (15, 16),
    "pinky": (19, 20),
    "palm": (0, 5, 9, 13, 17),
}

# Skeleton edges over the 21 canonical hand keypoints for virtual camera rendering.
HAND_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)

# frontend/run.py uses "little" in HAND_REGIONS whereas phase_interactions.py uses "pinky".
HINT_REGION_FROM_SEMANTIC: dict[str, str] = {
    "thumb": "thumb",
    "index": "index",
    "middle": "middle",
    "ring": "ring",
    "pinky": "little",
    "palm": "palm",
}


def _file_record(path: str | Path) -> dict[str, Any]:
    p = Path(path).resolve()
    return {"path": str(p), "sha256": sha(p), "bytes": int(p.stat().st_size)}


def _semantic_digest(document: Mapping[str, Any]) -> str:
    content = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _validate_entity_id(name: Any) -> str:
    if (
        not isinstance(name, str)
        or not ENTITY_ID_RE.fullmatch(name)
        or name == "robot"
        or name.startswith("hand_")
    ):
        raise ValueError(f"Unsupported or reserved entity ID for Pass 1 scene adapter: {name!r}")
    return name


def _choose_worktop_entity_id(object_ids: Sequence[str]) -> str:
    used = set(object_ids)
    for candidate in ("worktop", "mocap_worktop", "support_worktop", "table_worktop"):
        if candidate not in used:
            return candidate
    idx = 1
    while f"worktop_{idx}" in used:
        idx += 1
    return f"worktop_{idx}"


def assert_not_egodex(clip_meta: Mapping[str, Any]) -> None:
    """Enforce uses_egodex_labels=False truthfully by rejecting EgoDex source clips."""
    if clip_meta.get("uses_egodex_labels") is True:
        raise ValueError("Refusing clip with uses_egodex_labels=True in optional mocap frontend")

    source = clip_meta.get("source") if isinstance(clip_meta.get("source"), Mapping) else {}
    checked_fields: list[tuple[str, Any]] = [
        ("provenance", clip_meta.get("provenance")),
        ("clip_id", clip_meta.get("clip_id")),
        ("source.dataset", source.get("dataset")),
        ("source.url", source.get("url")),
        ("source.sequence", source.get("sequence")),
        ("source_action", clip_meta.get("source_action")),
    ]
    raw_source_path = source.get("path")
    if isinstance(raw_source_path, str) and raw_source_path.strip():
        # Inspect only the filename (not parent storage directory names).
        checked_fields.append(("source.path.name", Path(raw_source_path).name))

    for field_name, value in checked_fields:
        if isinstance(value, str) and "egodex" in value.lower():
            raise ValueError(
                f"Refusing EgoDex clip ({field_name}={value!r}): optional mocap frontend "
                "requires uses_egodex_labels=False and accepts only non-EgoDex mocap datasets (e.g. TACO, GRAB)"
            )


def discover_scene_config(clip_dir: str | Path, scene_config: str | Path | None = None) -> Path | None:
    """Resolve an explicit or sibling operation_library_v1 scene config.json when present."""
    if scene_config is not None:
        cfg_path = Path(scene_config).resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Scene config not found: {cfg_path}")
        return cfg_path
    cdir = Path(clip_dir).resolve()
    # Standard TACO/GRAB pilot layout: <root>/clips/<clip_name>/ and <root>/scenes/<clip_name>/config.json
    if cdir.parent.name == "clips":
        candidate = cdir.parents[1] / "scenes" / cdir.name / "config.json"
        if candidate.is_file():
            return candidate.resolve()
    direct = cdir / "config.json"
    if direct.is_file():
        return direct.resolve()
    return None


def _parse_obj_vertices_faces(raw_text: str) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("v "):
            parts = stripped.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed OBJ vertex line: {stripped!r}")
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif stripped.startswith("f "):
            parts = stripped.split()[1:]
            if len(parts) < 3:
                continue
            ids = []
            for tok in parts:
                idx = int(tok.split("/")[0])
                ids.append(idx - 1 if idx > 0 else len(verts) + idx)
            for j in range(1, len(ids) - 1):
                faces.append([ids[0], ids[j], ids[j + 1]])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or not np.isfinite(v).all():
        raise ValueError("OBJ mesh requires at least 4 finite vertices")
    if f.ndim != 2 or f.shape[1] != 3 or len(f) < 1 or f.min() < 0 or f.max() >= len(v):
        raise ValueError("OBJ mesh has invalid face indices")
    return v, f


def _write_scaled_obj_file(
    src_path: Path,
    dst_path: Path,
    scale_to_m: float,
) -> list[dict[str, str]]:
    """Export a metric OBJ into dst_path, preserving appearance attachments when present."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    scale = float(scale_to_m)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale_to_m must be finite and positive (got {scale_to_m!r})")

    has_mtllib = False
    try:
        deps = appearance_dependencies(src_path)
        has_mtllib = bool(deps)
    except Exception:
        has_mtllib = False

    if has_mtllib:
        return transform_obj(src_path, dst_path, None if math.isclose(scale, 1.0, rel_tol=1e-12) else scale, (0.0, 0.0, 0.0))

    if math.isclose(scale, 1.0, rel_tol=1e-12, abs_tol=0.0):
        shutil.copyfile(src_path, dst_path)
        return []

    out_lines: list[str] = []
    for line in src_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            parts = line.split()
            x = float(parts[1]) * scale
            y = float(parts[2]) * scale
            z = float(parts[3]) * scale
            suffix = (" " + " ".join(parts[4:])) if len(parts) > 4 else ""
            out_lines.append(f"v {x:.17g} {y:.17g} {z:.17g}{suffix}")
        else:
            out_lines.append(line)
    dst_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return []


def _write_worktop_obj(path: Path, xy_min: Sequence[float], xy_max: Sequence[float], thickness_m: float = 0.02) -> None:
    """Write a clean thin slab OBJ whose top face lies strictly on z = 0."""
    x0, y0 = float(xy_min[0]), float(xy_min[1])
    x1, y1 = float(xy_max[0]), float(xy_max[1])
    if x1 <= x0:
        x0, x1 = x0 - 0.5, x0 + 0.5
    if y1 <= y0:
        y0, y1 = y0 - 0.5, y0 + 0.5
    z0, z1 = -abs(float(thickness_m)), 0.0
    verts = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [
        (1, 3, 2), (1, 4, 3),
        (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 4, 8), (3, 8, 7),
        (4, 1, 5), (4, 5, 8),
    ]
    lines = [f"v {x:.12g} {y:.12g} {z:.12g}" for x, y, z in verts]
    lines += [f"f {a} {b} {c}" for a, b, c in faces]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolve_mocap_meshes(
    clip_dir: str | Path,
    clip_meta: Mapping[str, Any],
    *,
    scene_config_data: Mapping[str, Any] | None = None,
    object_meshes: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve verified .obj mesh sources & metric scales for every object in clip_meta['objects']."""
    cdir = Path(clip_dir).resolve()
    raw_objects = list(clip_meta.get("objects") or ())
    if not raw_objects:
        raise ValueError("Mocap clip must declare at least one object in clip.json['objects']")
    object_ids = [_validate_entity_id(name) for name in raw_objects]
    if len(set(object_ids)) != len(object_ids):
        raise ValueError(f"Duplicate object IDs in clip.json: {object_ids}")

    clip_assets_list = [row for row in (clip_meta.get("object_assets") or ()) if isinstance(row, Mapping)]
    clip_assets_by_id = {str(row.get("id")): row for row in clip_assets_list if row.get("id")}

    scene_assets_list: list[Mapping[str, Any]] = []
    if isinstance(scene_config_data, Mapping):
        sa = scene_config_data.get("scene_assumptions")
        if isinstance(sa, Mapping) and isinstance(sa.get("object_assets"), list):
            scene_assets_list = [row for row in sa["object_assets"] if isinstance(row, Mapping)]

    resolved: dict[str, dict[str, Any]] = {}
    for idx, obj_id in enumerate(object_ids):
        clip_asset = clip_assets_by_id.get(obj_id)
        if clip_asset is None and idx < len(clip_assets_list):
            clip_asset = clip_assets_list[idx]

        # Match scene_assumptions asset (if available) by ID, source_mesh basename, stem, or index.
        scene_asset: Mapping[str, Any] | None = None
        if scene_assets_list:
            basename = str(clip_asset.get("mesh_basename") or "") if clip_asset else ""
            stem = Path(basename).stem if basename else ""
            for cand in scene_assets_list:
                if str(cand.get("id") or "") == obj_id:
                    scene_asset = cand
                    break
                if basename and str(cand.get("source_mesh") or "") == basename:
                    scene_asset = cand
                    break
                if stem and str(cand.get("id") or "") == stem:
                    scene_asset = cand
                    break
            if scene_asset is None and len(scene_assets_list) == len(object_ids):
                scene_asset = scene_assets_list[idx]

        mass_kg: float | None = None
        if scene_asset is not None and isinstance(scene_asset.get("mass_kg"), (int, float)):
            mval = float(scene_asset["mass_kg"])
            if math.isfinite(mval) and mval > 0.0:
                mass_kg = mval

        # Priority 1: explicit object_meshes argument.
        if object_meshes is not None and obj_id in object_meshes:
            entry = object_meshes[obj_id]
            scale_to_m = 1.0
            expected_sha: str | None = None
            if isinstance(entry, (str, Path)):
                mpath = Path(entry).resolve()
            elif isinstance(entry, Mapping):
                mpath = Path(entry["path"]).resolve()
                if entry.get("units") is not None:
                    u = str(entry["units"]).lower()
                    if u not in UNIT_SCALES_TO_M:
                        raise ValueError(f"{obj_id}: unsupported mesh units {entry['units']!r}")
                    scale_to_m = UNIT_SCALES_TO_M[u]
                if entry.get("scale_to_m") is not None:
                    scale_to_m = float(entry["scale_to_m"])
                if entry.get("sha256") is not None:
                    expected_sha = str(entry["sha256"]).lower()
                if entry.get("mass_kg") is not None:
                    mval = float(entry["mass_kg"])
                    if not math.isfinite(mval) or mval <= 0.0:
                        raise ValueError(f"{obj_id}: invalid mass_kg {entry['mass_kg']!r}")
                    mass_kg = mval
            else:
                raise ValueError(f"{obj_id}: invalid object_meshes entry type {type(entry).__name__}")
            if not mpath.is_file():
                raise FileNotFoundError(f"{obj_id}: explicit mesh file not found: {mpath}")
            if expected_sha is not None and sha(mpath) != expected_sha:
                raise ValueError(f"{obj_id}: explicit mesh SHA-256 mismatch for {mpath}")
            resolved[obj_id] = dict(
                source_kind="explicit_mesh",
                source_path=mpath,
                archive_entry=None,
                scale_to_m=scale_to_m,
                mass_kg=mass_kg,
            )
            continue

        # Priority 2: scene_config object_cache visual.obj (already baked in meters!).
        if scene_asset is not None and isinstance(scene_asset.get("visual"), str):
            vis_path = Path(scene_asset["visual"]).resolve()
            if vis_path.is_file():
                resolved[obj_id] = dict(
                    source_kind="scene_config_visual_cache",
                    source_path=vis_path,
                    archive_entry=None,
                    scale_to_m=1.0,
                    mass_kg=mass_kg,
                    source_mesh_name=scene_asset.get("source_mesh"),
                    source_mesh_scale_to_m=scene_asset.get("mesh_scale_to_m"),
                )
                continue

        # Priority 3: clip.json object_assets (mesh_path, mesh_archive+mesh_entry, or local meshes/ dir).
        if clip_asset is not None:
            scale_to_m = float(clip_asset.get("scale_to_m", 1.0))
            if isinstance(clip_asset.get("mesh_path"), str):
                mp = Path(clip_asset["mesh_path"])
                mp = (mp if mp.is_absolute() else (cdir / mp)).resolve()
                if mp.is_file():
                    resolved[obj_id] = dict(
                        source_kind="clip_asset_path",
                        source_path=mp,
                        archive_entry=None,
                        scale_to_m=scale_to_m,
                        mass_kg=mass_kg,
                    )
                    continue
            if isinstance(clip_asset.get("mesh_archive"), str) and isinstance(clip_asset.get("mesh_entry"), str):
                arch = Path(clip_asset["mesh_archive"])
                arch = (arch if arch.is_absolute() else (cdir / arch)).resolve()
                if arch.is_file():
                    resolved[obj_id] = dict(
                        source_kind="clip_asset_archive",
                        source_path=arch,
                        archive_entry=str(clip_asset["mesh_entry"]),
                        scale_to_m=scale_to_m,
                        mass_kg=mass_kg,
                    )
                    continue
            basename = clip_asset.get("mesh_basename")
            if isinstance(basename, str) and basename.strip():
                for candidate in (cdir / "meshes" / basename, cdir / basename):
                    if candidate.is_file():
                        resolved[obj_id] = dict(
                            source_kind="clip_local_mesh",
                            source_path=candidate.resolve(),
                            archive_entry=None,
                            scale_to_m=scale_to_m,
                            mass_kg=mass_kg,
                        )
                        break
                if obj_id in resolved:
                    continue

        # Priority 4: direct clip_dir/meshes/<obj_id>.obj or clip_dir/<obj_id>.obj
        for candidate in (cdir / "meshes" / f"{obj_id}.obj", cdir / f"{obj_id}.obj"):
            if candidate.is_file():
                resolved[obj_id] = dict(
                    source_kind="clip_local_mesh",
                    source_path=candidate.resolve(),
                    archive_entry=None,
                    scale_to_m=1.0,
                    mass_kg=mass_kg,
                )
                break
        if obj_id not in resolved:
            raise FileNotFoundError(
                f"Unable to locate .obj mesh for mocap object {obj_id!r} in clip {cdir}. "
                "Provide --scene-config or explicit object_meshes."
            )
    return resolved


def resolve_support_height_m(
    object_poses: np.ndarray,
    object_vertices: Mapping[str, np.ndarray],
    object_ids: Sequence[str],
    *,
    object_valid: np.ndarray | None = None,
    scene_config_data: Mapping[str, Any] | None = None,
    clip_meta: Mapping[str, Any] | None = None,
    explicit_support_height_m: float | None = None,
    ignore_clip_support_height: bool = False,
    margin_m: float = 0.002,
) -> tuple[float, str]:
    """Determine the mocap worktop plane height z_table (m) with zero hardcoded coordinates."""
    if explicit_support_height_m is not None:
        val = float(explicit_support_height_m)
        if not math.isfinite(val):
            raise ValueError(f"explicit_support_height_m must be finite (got {explicit_support_height_m!r})")
        return val, "explicit_override"

    if isinstance(scene_config_data, Mapping):
        sa = scene_config_data.get("scene_assumptions")
        if isinstance(sa, Mapping) and isinstance(sa.get("support_height_m"), (int, float)):
            val = float(sa["support_height_m"])
            if math.isfinite(val):
                return val, "scene_config.scene_assumptions.support_height_m"
        model_cfg = scene_config_data.get("model")
        if isinstance(model_cfg, Mapping) and isinstance(model_cfg.get("scene"), str):
            scene_xml = Path(model_cfg["scene"])
            if scene_xml.is_file():
                try:
                    root = ET.parse(scene_xml).getroot()
                    for geom in root.findall("./worldbody/geom"):
                        if geom.get("type") == "plane" and geom.get("pos"):
                            coords = [float(x) for x in geom.get("pos", "").split()]
                            if len(coords) == 3 and math.isfinite(coords[2]):
                                return coords[2], f"scene_xml.{geom.get('name', 'plane')}"
                except Exception:
                    pass

    if not ignore_clip_support_height and isinstance(clip_meta, Mapping):
        csa = clip_meta.get("scene_assumptions")
        if isinstance(csa, Mapping) and isinstance(csa.get("support_height_m"), (int, float)):
            val = float(csa["support_height_m"])
            if math.isfinite(val):
                src_label = str(csa.get("support_height_source") or "clip_meta.scene_assumptions.support_height_m")
                return val, src_label

    # Pure geometric derivation from observed posed object vertices.
    min_z = math.inf
    for oi, obj_id in enumerate(object_ids):
        verts = np.asarray(object_vertices[obj_id], dtype=np.float64)
        poses = object_poses[:, oi]
        mask = np.ones(len(poses), dtype=bool) if object_valid is None else np.asarray(object_valid[:, oi], dtype=bool)
        valid_poses = poses[mask]
        if not len(valid_poses):
            valid_poses = poses
        # Compute exact minimum z over all vertices without allocating huge 3D tensors.
        rot_z = valid_poses[:, 2, :3]  # (T, 3)
        trans_z = valid_poses[:, 2, 3]  # (T,)
        z_vals = rot_z @ verts.T + trans_z[:, None]
        cand = float(np.min(z_vals))
        if math.isfinite(cand) and cand < min_z:
            min_z = cand
    if not math.isfinite(min_z):
        raise ValueError("Cannot derive support plane height from non-finite object geometry")
    return float(min_z - margin_m), f"derived_lowest_observed_object_vertex_minus_{int(round(margin_m * 1000))}mm"


def expand_canonical_keypoints(
    keypoints_21: np.ndarray,
    canonical_indices: Sequence[int],
) -> np.ndarray:
    """Embed canonical 21-point hand keypoints (N, 21, 3) into deployment's keypoint layout."""
    pts = np.asarray(keypoints_21, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[1:] != (21, 3) or not np.isfinite(pts).all():
        raise ValueError(f"Expected finite (N, 21, 3) canonical keypoints, got shape {pts.shape}")
    indices = np.asarray(canonical_indices, dtype=int)
    if indices.shape != (21,) or len(set(indices.tolist())) != 21 or np.any(indices < 0):
        raise ValueError(f"canonical_keypoint_indices must contain 21 distinct non-negative ints, got {canonical_indices!r}")

    n_frames = pts.shape[0]
    n_joints = max(21, int(indices.max()) + 1)
    if n_joints == 21 and np.array_equal(indices, np.arange(21)):
        return pts.copy()

    expanded = np.empty((n_frames, n_joints, 3), dtype=np.float64)
    expanded[:] = np.nan
    for k, slot in enumerate(indices.tolist()):
        expanded[:, slot, :] = pts[:, k, :]

    # Fill any metacarpal/unused slots smoothly as midpoint between wrist and next distal knuckle.
    wrist = pts[:, 0, :]
    used_set = set(indices.tolist())
    for slot in range(n_joints):
        if slot in used_set:
            continue
        if (slot + 1) in used_set:
            expanded[:, slot, :] = 0.5 * (wrist + expanded[:, slot + 1, :])
        else:
            expanded[:, slot, :] = wrist

    if not np.isfinite(expanded).all() or not np.array_equal(expanded[:, indices], pts):
        raise RuntimeError("Expanded keypoint mapping failed exact round-trip verification")
    return expanded


def _fill_invalid_poses(poses: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Ensure every frame holds a float64-orthonormal SE(3) pose while preserving valid frames."""
    out = np.asarray(poses, dtype=np.float64).copy()
    mask = np.asarray(valid, dtype=bool)
    if not mask.all():
        valid_ids = np.flatnonzero(mask)
        if not len(valid_ids):
            out[:] = np.eye(4, dtype=np.float64)
            return out
        for i in np.flatnonzero(~mask):
            nearest = valid_ids[int(np.argmin(np.abs(valid_ids - i)))]
            out[i] = out[nearest]
    se3(out)
    # Polar-project validated rotations to float64 SO(3) so float32 mocap rounding (~1e-6)
    # satisfies scene_adapter's strict float64 orthogonality check (atol=1e-6).
    u, _, vt = np.linalg.svd(out[:, :3, :3])
    r_proj = u @ vt
    det = np.linalg.det(r_proj)
    if np.any(det < 0):
        u_fix = u.copy()
        u_fix[det < 0, :, -1] *= -1.0
        r_proj = u_fix @ vt
    out[:, :3, :3] = r_proj
    out[:, 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return se3(out)


def compute_virtual_camera(
    world_points: np.ndarray,
    hand_keypoints_world: np.ndarray,
    image_size_wh: tuple[int, int] = DEFAULT_IMAGE_SIZE_WH,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive a fixed OpenCV pinhole virtual camera framing all workspace motion (zero hardcoding)."""
    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    if w <= 0 or h <= 0 or (w % 2) != 0 or (h % 2) != 0:
        raise ValueError(f"image_size_wh must be positive even integers, got {image_size_wh!r}")

    pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or not np.isfinite(pts).all():
        raise ValueError("compute_virtual_camera requires finite non-empty 3D workspace points")

    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    span = hi - lo
    radius = max(0.14, 0.5 * float(np.linalg.norm(span)))

    focal = 1.05 * float(max(w, h))
    K = np.array([[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Derive viewing azimuth purely from mean hand pointing direction (middle_mcp - wrist) on XY.
    kps = np.asarray(hand_keypoints_world, dtype=np.float64)
    azimuth = math.radians(135.0)
    if kps.ndim == 4 and kps.shape[2] >= 10 and np.isfinite(kps).all():
        hand_fwd = (kps[:, :, 9, :] - kps[:, :, 0, :]).reshape(-1, 3).mean(axis=0)
        xy_norm = float(np.hypot(hand_fwd[0], hand_fwd[1]))
        if xy_norm > 1e-4:
            # Place camera at a 3/4 view slightly ahead and to the side of the hands' forward axis.
            azimuth = math.atan2(hand_fwd[1], hand_fwd[0]) + math.radians(145.0)

    elevation = math.radians(34.0)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    direction_from_target = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ],
        dtype=np.float64,
    )
    direction_from_target /= float(np.linalg.norm(direction_from_target))

    dist = max(0.65, 2.4 * radius)
    # Iteratively pull distance back until all workspace points lie well inside the frustum.
    T_wc = np.eye(4, dtype=np.float64)
    for _ in range(12):
        cam_pos = center + dist * direction_from_target
        cam_pos[2] = max(cam_pos[2], 0.25)
        z_cam = center - cam_pos
        z_norm = float(np.linalg.norm(z_cam))
        z_cam = z_cam / z_norm
        x_cam = np.cross(z_cam, world_up)
        x_norm = float(np.linalg.norm(x_cam))
        if x_norm < 1e-6:
            x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            x_cam = x_cam / x_norm
        y_cam = np.cross(z_cam, x_cam)
        y_cam = y_cam / float(np.linalg.norm(y_cam))

        R_wc = np.column_stack((x_cam, y_cam, z_cam))
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = R_wc
        T_wc[:3, 3] = cam_pos

        p_cam = (pts - cam_pos[None, :]) @ R_wc
        z_vals = p_cam[:, 2]
        if float(z_vals.min()) > 0.12:
            uv = (p_cam[:, :2] / z_vals[:, None]) * focal + np.array([w / 2.0, h / 2.0])
            in_x = (uv[:, 0] >= 0.08 * w) & (uv[:, 0] <= 0.92 * w)
            in_y = (uv[:, 1] >= 0.08 * h) & (uv[:, 1] <= 0.92 * h)
            if bool(in_x.all() and in_y.all()):
                break
        dist *= 1.25

    se3(T_wc)
    return T_wc, K


def _project_points(points_world: np.ndarray, T_world_camera: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (M, 3) world points into OpenCV pinhole pixels (M, 2) and depths (M,)."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    R_wc = T_world_camera[:3, :3]
    t_wc = T_world_camera[:3, 3]
    p_cam = (pts - t_wc[None, :]) @ R_wc
    z = p_cam[:, 2]
    safe_z = np.where(z > 1e-4, z, 1e-4)
    u = K[0, 0] * (p_cam[:, 0] / safe_z) + K[0, 2]
    v = K[1, 1] * (p_cam[:, 1] / safe_z) + K[1, 2]
    return np.column_stack((u, v)), z


def _build_pil_frame_renderer(
    *,
    T_world_camera: np.ndarray,
    K: np.ndarray,
    image_size_wh: tuple[int, int],
    object_ids: Sequence[str],
    object_vertices_sampled: Mapping[str, np.ndarray],
    object_bbox_corners: Mapping[str, np.ndarray],
    hand_sides: Sequence[str],
    worktop_xy: tuple[tuple[float, float], tuple[float, float]],
) -> Callable[[int, float, np.ndarray, np.ndarray], np.ndarray]:
    from PIL import Image, ImageDraw

    w, h = image_size_wh
    obj_palette = (
        (215, 115, 55),
        (72, 148, 210),
        (95, 178, 108),
        (178, 110, 195),
        (210, 175, 65),
    )
    hand_colors = {"left": (50, 195, 225), "right": (240, 95, 120)}
    box_edges = (
        (0, 1), (1, 3), (3, 2), (2, 0),
        (4, 5), (5, 7), (7, 6), (6, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )

    # Precompute worktop grid lines on z = 0.
    (x0, y0), (x1, y1) = worktop_xy
    xs = np.linspace(x0, x1, 9)
    ys = np.linspace(y0, y1, 9)
    grid_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for xv in xs:
        uv, z = _project_points(np.array([[xv, y0, 0.0], [xv, y1, 0.0]]), T_world_camera, K)
        if z.min() > 0.05:
            grid_segments.append(((float(uv[0, 0]), float(uv[0, 1])), (float(uv[1, 0]), float(uv[1, 1]))))
    for yv in ys:
        uv, z = _project_points(np.array([[x0, yv, 0.0], [x1, yv, 0.0]]), T_world_camera, K)
        if z.min() > 0.05:
            grid_segments.append(((float(uv[0, 0]), float(uv[0, 1])), (float(uv[1, 0]), float(uv[1, 1]))))

    def render_frame(frame_idx: int, timestamp_s: float, obj_poses_t: np.ndarray, hand_kps_t: np.ndarray) -> np.ndarray:
        img = Image.new("RGB", (w, h), (26, 30, 36))
        draw = ImageDraw.Draw(img)
        for p0, p1 in grid_segments:
            draw.line([p0, p1], fill=(56, 63, 72), width=1)

        # Draw posed object point clouds & oriented bounding boxes.
        for oi, obj_id in enumerate(object_ids):
            color = obj_palette[oi % len(obj_palette)]
            pose = obj_poses_t[oi]
            R, t = pose[:3, :3], pose[:3, 3]
            verts = object_vertices_sampled[obj_id] @ R.T + t[None, :]
            uv, z = _project_points(verts, T_world_camera, K)
            for (u, v), zv in zip(uv, z):
                if zv > 0.05 and 0 <= u < w and 0 <= v < h:
                    draw.ellipse((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill=color)
            corners_w = object_bbox_corners[obj_id] @ R.T + t[None, :]
            c_uv, c_z = _project_points(corners_w, T_world_camera, K)
            for a, b in box_edges:
                if c_z[a] > 0.05 and c_z[b] > 0.05:
                    draw.line(
                        [(float(c_uv[a, 0]), float(c_uv[a, 1])), (float(c_uv[b, 0]), float(c_uv[b, 1]))],
                        fill=color,
                        width=2,
                    )

        # Draw articulated 21-joint hand skeletons.
        for hi, side in enumerate(hand_sides):
            color = hand_colors.get(side, (235, 220, 90))
            pts = hand_kps_t[hi]
            uv, z = _project_points(pts, T_world_camera, K)
            for a, b in HAND_SKELETON_EDGES:
                if z[a] > 0.05 and z[b] > 0.05:
                    draw.line(
                        [(float(uv[a, 0]), float(uv[a, 1])), (float(uv[b, 0]), float(uv[b, 1]))],
                        fill=color,
                        width=2,
                    )
            for ji, ((u, v), zv) in enumerate(zip(uv, z)):
                if zv > 0.05 and 0 <= u < w and 0 <= v < h:
                    rad = 4.0 if ji in (0, 4, 8, 12, 16, 20) else 2.5
                    draw.ellipse((u - rad, v - rad, u + rad, v + rad), fill=(255, 255, 255) if ji == 0 else color)

        draw.rectangle((0, 0, w, 24), fill=(18, 21, 26))
        draw.text((8, 6), f"mocap virtual cam | f{frame_idx:04d} | t={timestamp_s:.3f}s", fill=(235, 240, 245))
        return np.asarray(img, dtype=np.uint8)

    return render_frame


def _try_build_mujoco_frame_renderer(
    *,
    T_world_camera: np.ndarray,
    K: np.ndarray,
    image_size_wh: tuple[int, int],
    object_ids: Sequence[str],
    object_mesh_paths: Mapping[str, Path],
    hand_sides: Sequence[str],
    worktop_xy: tuple[tuple[float, float], tuple[float, float]],
):
    """Build a lightweight MuJoCo offscreen renderer matching K and T_world_camera, or None if GL unavailable."""
    try:
        import mujoco
        from library.model import pose_quaternion
    except Exception:
        return None

    w, h = image_size_wh
    fovy_deg = float(2.0 * math.degrees(math.atan2(h / 2.0, K[1, 1])))
    root = ET.Element("mujoco", model="mocap_virtual_source")
    ET.SubElement(root, "compiler", angle="radian")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth=str(max(w, 640)), offheight=str(max(h, 480)))
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="grid_tex", type="2d", builtin="checker",
                  rgb1="0.82 0.85 0.80", rgb2="0.72 0.76 0.71", width="256", height="256")
    ET.SubElement(asset, "material", name="worktop_mat", texture="grid_tex", texrepeat="12 12", reflectance="0.05")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 2.5", dir="0 0 -1", diffuse="0.8 0.8 0.8", ambient="0.45 0.45 0.45")

    (x0, y0), (x1, y1) = worktop_xy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = max(0.75, 0.5 * (x1 - x0)), max(0.75, 0.5 * (y1 - y0))
    ET.SubElement(world, "geom", name="worktop_plane", type="plane", pos=f"{cx:.6g} {cy:.6g} 0",
                  size=f"{hx:.6g} {hy:.6g} 0.05", material="worktop_mat", contype="0", conaffinity="0")

    # OpenCV camera frame (+Z forward, -Y up) -> MuJoCo camera frame (-Z forward, +Y up): flip Y & Z!
    R_mj = T_world_camera[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    cam_T = np.eye(4, dtype=np.float64)
    cam_T[:3, :3] = R_mj
    cam_T[:3, 3] = T_world_camera[:3, 3]
    cam_quat = pose_quaternion(cam_T, native=True)
    ET.SubElement(
        world,
        "camera",
        name="virtual_rgb",
        pos=" ".join(f"{v:.9g}" for v in cam_T[:3, 3]),
        quat=" ".join(f"{v:.9g}" for v in cam_quat),
        fovy=f"{fovy_deg:.9g}",
    )

    obj_palette = (
        "0.84 0.45 0.22 1",
        "0.28 0.58 0.82 1",
        "0.37 0.70 0.42 1",
        "0.70 0.43 0.76 1",
        "0.82 0.69 0.25 1",
    )
    for oi, obj_id in enumerate(object_ids):
        mpath = Path(object_mesh_paths[obj_id]).resolve()
        ET.SubElement(asset, "mesh", name=f"mesh_{obj_id}", file=str(mpath))
        body = ET.SubElement(world, "body", name=f"mocap_obj_{obj_id}", mocap="true")
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=f"mesh_{obj_id}",
            rgba=obj_palette[oi % len(obj_palette)],
            contype="0",
            conaffinity="0",
        )

    hand_rgba = {"left": "0.20 0.76 0.88 1", "right": "0.94 0.37 0.47 1"}
    tip_rgba = {"left": "0.55 0.96 1.00 1", "right": "1.00 0.72 0.78 1"}
    tendon = ET.SubElement(root, "tendon")
    for side in hand_sides:
        rgba = hand_rgba.get(side, "0.92 0.86 0.35 1")
        t_rgba = tip_rgba.get(side, "1.0 0.96 0.65 1")
        for ji in range(21):
            body = ET.SubElement(world, "body", name=f"kp_{side}_{ji:02d}", mocap="true")
            rad = 0.009 if ji == 0 else (0.0068 if ji in (4, 8, 12, 16, 20) else 0.0052)
            j_rgba = "0.95 0.97 1.0 1" if ji == 0 else (t_rgba if ji in (4, 8, 12, 16, 20) else rgba)
            ET.SubElement(body, "geom", type="sphere", size=f"{rad:.5g}", rgba=j_rgba, contype="0", conaffinity="0")
            ET.SubElement(body, "site", name=f"site_{side}_{ji:02d}", size="0.001", rgba="0 0 0 0")
        for ei, (a, b) in enumerate(HAND_SKELETON_EDGES):
            width = "0.0046" if (a == 0 or (a in (5, 9, 13) and b in (9, 13, 17))) else "0.0038"
            sp = ET.SubElement(tendon, "spatial", name=f"bone_{side}_{ei:02d}", width=width, rgba=rgba)
            ET.SubElement(sp, "site", site=f"site_{side}_{a:02d}")
            ET.SubElement(sp, "site", site=f"site_{side}_{b:02d}")

    try:
        xml_str = ET.tostring(root, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml_str)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=h, width=w)
        # Smoke render 1 frame to verify headless GL context actually works.
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="virtual_rgb")
        _ = renderer.render()
    except Exception:
        return None

    obj_mocap_ids = [int(model.body_mocapid[model.body(f"mocap_obj_{oid}").id]) for oid in object_ids]
    kp_mocap_ids = [
        [int(model.body_mocapid[model.body(f"kp_{side}_{ji:02d}").id]) for ji in range(21)]
        for side in hand_sides
    ]

    def render_frame(frame_idx: int, _timestamp_s: float, obj_poses_t: np.ndarray, hand_kps_t: np.ndarray) -> np.ndarray:
        for oi, mid in enumerate(obj_mocap_ids):
            pose = obj_poses_t[oi]
            data.mocap_pos[mid] = pose[:3, 3]
            data.mocap_quat[mid] = pose_quaternion(pose, native=True)
        for hi, ids in enumerate(kp_mocap_ids):
            for ji, mid in enumerate(ids):
                data.mocap_pos[mid] = hand_kps_t[hi, ji]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="virtual_rgb")
        return renderer.render().copy()

    return render_frame, renderer.close


def _encode_rgb_frames_to_mp4(
    out_mp4: Path,
    frames_iter,
    *,
    width: int,
    height: int,
    fps: float,
    expected_count: int,
) -> str:
    """Encode RGB uint8 frames into a standard MP4 using ffmpeg (preferred) or cv2 fallback."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, "-nostdin", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", f"{fps:.12g}", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        written = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for frame in frames_iter:
                    arr = np.ascontiguousarray(frame, dtype=np.uint8)
                    if arr.shape != (height, width, 3):
                        raise ValueError(f"Expected frame shape {(height, width, 3)}, got {arr.shape}")
                    assert proc.stdin is not None
                    proc.stdin.write(arr.tobytes())
                    written += 1
            finally:
                if proc.stdin is not None:
                    proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed encoding virtual mocap video: {out_mp4}")
        if written != expected_count:
            raise RuntimeError(f"Encoded {written} frames, expected {expected_count}")
        return "ffmpeg_libx264"

    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Neither ffmpeg nor cv2.VideoWriter could open {out_mp4}")
    written = 0
    try:
        for frame in frames_iter:
            arr = np.ascontiguousarray(frame, dtype=np.uint8)
            if arr.shape != (height, width, 3):
                raise ValueError(f"Expected frame shape {(height, width, 3)}, got {arr.shape}")
            writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            written += 1
    finally:
        writer.release()
    if written != expected_count or not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"cv2.VideoWriter produced invalid video at {out_mp4} (written={written})")
    return "cv2_mp4v"


def render_virtual_source_video(
    out_mp4: str | Path,
    *,
    T_world_camera: np.ndarray,
    K: np.ndarray,
    image_size_wh: tuple[int, int],
    fps: float,
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    object_mesh_paths: Mapping[str, Path],
    object_vertices: Mapping[str, np.ndarray],
    hand_sides: Sequence[str],
    hand_keypoints_world: np.ndarray,
    timestamps: np.ndarray,
    worktop_xy: tuple[tuple[float, float], tuple[float, float]],
    prefer_mujoco: bool = True,
) -> dict[str, Any]:
    """Render a deterministic synchronized MP4 from the derived fixed virtual camera."""
    out_path = Path(out_mp4).resolve()
    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    n_frames = len(timestamps)

    closer = None
    renderer_backend = "pil_perspective_3d"
    render_fn = None
    if prefer_mujoco:
        mj = _try_build_mujoco_frame_renderer(
            T_world_camera=T_world_camera,
            K=K,
            image_size_wh=(w, h),
            object_ids=object_ids,
            object_mesh_paths=object_mesh_paths,
            hand_sides=hand_sides,
            worktop_xy=worktop_xy,
        )
        if mj is not None:
            render_fn, closer = mj
            renderer_backend = "mujoco_offscreen"

    if render_fn is None:
        sampled: dict[str, np.ndarray] = {}
        bbox_corners: dict[str, np.ndarray] = {}
        for oid in object_ids:
            v = np.asarray(object_vertices[oid], dtype=np.float64)
            step = max(1, len(v) // 300)
            sampled[oid] = v[::step]
            lo, hi = v.min(axis=0), v.max(axis=0)
            bbox_corners[oid] = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                dtype=np.float64,
            )
        render_fn = _build_pil_frame_renderer(
            T_world_camera=T_world_camera,
            K=K,
            image_size_wh=(w, h),
            object_ids=object_ids,
            object_vertices_sampled=sampled,
            object_bbox_corners=bbox_corners,
            hand_sides=hand_sides,
            worktop_xy=worktop_xy,
        )

    def _gen():
        for i in range(n_frames):
            yield render_fn(i, float(timestamps[i]), object_poses[i], hand_keypoints_world[i])

    try:
        encoder_backend = _encode_rgb_frames_to_mp4(
            out_path,
            _gen(),
            width=w,
            height=h,
            fps=fps,
            expected_count=n_frames,
        )
    finally:
        if closer is not None:
            closer()

    return {
        "path": str(out_path),
        "sha256": sha(out_path),
        "frame_count": int(n_frames),
        "image_size_wh": [w, h],
        "fps": float(fps),
        "renderer_backend": renderer_backend,
        "encoder_backend": encoder_backend,
    }


def _debounce_bool_1d(mask: np.ndarray, min_run: int = 2) -> np.ndarray:
    """Remove isolated 1..min_run-1 frame glitches inside longer contiguous runs."""
    out = np.asarray(mask, dtype=bool).copy()
    n = len(out)
    if n < 2 * min_run + 1 or min_run <= 1:
        return out
    changed = True
    while changed:
        changed = False
        i = 0
        while i < n:
            j = i + 1
            while j < n and out[j] == out[i]:
                j += 1
            if (j - i) < min_run and i > 0 and j < n and out[i - 1] == out[j]:
                out[i:j] = out[i - 1]
                changed = True
            i = j
    return out


def _build_object_surface_index(
    verts: np.ndarray,
    faces: np.ndarray | None = None,
    *,
    max_points: int = 1024,
) -> dict[str, Any]:
    """Build exact triangle-mesh surface index (with outward normals when closed) or vertex fallback."""
    v = np.asarray(verts, dtype=np.float64)
    step = max(1, len(v) // max_points) if len(v) else 1
    verts_sub = v[::step]

    f = None if faces is None else np.asarray(faces, dtype=np.int64)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or len(v) == 0
        or f is None
        or f.ndim != 2
        or f.shape[1] != 3
        or len(f) == 0
        or int(f.min()) < 0
        or int(f.max()) >= len(v)
    ):
        return {"has_mesh": False, "verts_sub": verts_sub}

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    ab = v1 - v0
    ac = v2 - v0
    bc = v2 - v1
    face_cross = np.cross(ab, ac)
    signed_vol = float(np.einsum("ij,ij->i", v0, face_cross).sum()) / 6.0

    is_closed = False
    if len(f) >= 4:
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0), axis=1)
        keys = edges[:, 0] * (len(v) + 1) + edges[:, 1]
        _, counts = np.unique(keys, return_counts=True)
        is_closed = bool(len(counts) > 0 and np.all(counts == 2))

    face_unit: np.ndarray | None = None
    if is_closed and abs(signed_vol) > 1e-12:
        oriented_cross = -face_cross if signed_vol < 0.0 else face_cross
        f_mag = np.linalg.norm(oriented_cross, axis=1, keepdims=True)
        face_unit = np.divide(oriented_cross, f_mag, out=np.zeros_like(oriented_cross), where=f_mag > 1e-12)

    centroids = (v0 + v1 + v2) / 3.0
    max_edge = np.maximum(
        np.maximum(np.linalg.norm(ab, axis=1), np.linalg.norm(ac, axis=1)),
        np.linalg.norm(bc, axis=1),
    )
    coarse_idx = np.flatnonzero(max_edge > 0.015)
    centroid_tree = cKDTree(centroids) if len(v0) > 512 and np.all(np.isfinite(centroids)) else None
    coarse_tree = (
        cKDTree(centroids[coarse_idx])
        if len(coarse_idx) > 256 and np.all(np.isfinite(centroids[coarse_idx]))
        else None
    )

    return {
        "has_mesh": True,
        "verts_sub": verts_sub,
        "v0": v0,
        "v1": v1,
        "v2": v2,
        "ab": ab,
        "ac": ac,
        "bc": bc,
        "centroids": centroids,
        "face_unit": face_unit,
        "coarse_idx": coarse_idx,
        "centroid_tree": centroid_tree,
        "coarse_tree": coarse_tree,
    }


from .support_graph import _closest_point_on_triangles


def _query_closest_to_surface(
    query_pts_local: np.ndarray,
    surface_index: Mapping[str, Any],
) -> tuple[float, np.ndarray | None]:
    """Return exact (min_dist_m, unit_obj_to_hand_local) from query points to an object surface."""
    if not surface_index.get("has_mesh"):
        verts_sub = surface_index["verts_sub"]
        diff = query_pts_local[:, None, :] - verts_sub[None, :, :]
        d2 = np.einsum("qvk,qvk->qv", diff, diff)
        flat_idx = int(np.argmin(d2))
        q_i, v_i = divmod(flat_idx, d2.shape[1])
        dist = math.sqrt(float(d2[q_i, v_i]))
        vec = diff[q_i, v_i]
        norm = float(np.linalg.norm(vec))
        return dist, (vec / norm if norm > 1e-6 else None)

    v0 = surface_index["v0"]
    v1 = surface_index["v1"]
    v2 = surface_index["v2"]
    ab = surface_index["ab"]
    ac = surface_index["ac"]
    bc = surface_index["bc"]
    centroids = surface_index["centroids"]
    face_unit = surface_index["face_unit"]
    coarse_idx = surface_index["coarse_idx"]
    centroid_tree = surface_index.get("centroid_tree")
    coarse_tree = surface_index.get("coarse_tree")
    n_faces = len(v0)
    n_queries = len(query_pts_local)
    if n_queries == 0:
        return math.inf, None

    use_kdtree = (
        n_faces > 512
        and centroid_tree is not None
        and bool(np.all(np.isfinite(query_pts_local)))
    )
    near_batch: np.ndarray | None = None
    coarse_batch: np.ndarray | None = None
    if use_kdtree:
        k = min(64, n_faces)
        _, raw_near = centroid_tree.query(query_pts_local, k=k)
        near_batch = np.asarray(raw_near, dtype=np.int64).reshape(n_queries, k)
        if len(coarse_idx) > 256 and coarse_tree is not None:
            _, raw_coarse = coarse_tree.query(query_pts_local, k=256)
            coarse_batch = coarse_idx[np.asarray(raw_coarse, dtype=np.int64).reshape(n_queries, 256)]

    best_dist = math.inf
    best_vec: np.ndarray | None = None
    best_face_idx = -1
    for qi in range(n_queries):
        q = query_pts_local[qi]
        if n_faces <= 512:
            fi_loc, dist, vec = _closest_point_on_triangles(q, v0, v1, v2, ab, ac, bc)
            fi = fi_loc
        else:
            if near_batch is not None:
                near_idx = near_batch[qi]
                if coarse_batch is not None:
                    sub_idx = np.union1d(near_idx, coarse_batch[qi])
                elif len(coarse_idx) > 256:
                    cd2_c = np.einsum("ij,ij->i", centroids[coarse_idx] - q[None, :], centroids[coarse_idx] - q[None, :])
                    c_near = coarse_idx[np.argpartition(cd2_c, 255)[:256]]
                    sub_idx = np.union1d(near_idx, c_near)
                elif len(coarse_idx):
                    sub_idx = np.union1d(near_idx, coarse_idx)
                else:
                    sub_idx = near_idx
            else:
                cd2 = np.einsum("ij,ij->i", centroids - q[None, :], centroids - q[None, :])
                k = min(64, n_faces)
                near_idx = np.argpartition(cd2, k - 1)[:k]
                if len(coarse_idx) > 256:
                    c_near = coarse_idx[np.argpartition(cd2[coarse_idx], 255)[:256]]
                    sub_idx = np.union1d(near_idx, c_near)
                elif len(coarse_idx):
                    sub_idx = np.union1d(near_idx, coarse_idx)
                else:
                    sub_idx = near_idx
            fi_loc, dist, vec = _closest_point_on_triangles(
                q,
                v0[sub_idx],
                v1[sub_idx],
                v2[sub_idx],
                ab[sub_idx],
                ac[sub_idx],
                bc[sub_idx],
            )
            fi = int(sub_idx[fi_loc])
        if dist < best_dist:
            best_dist = dist
            best_vec = vec
            best_face_idx = fi

    if best_vec is None:
        return best_dist, None
    norm = float(np.linalg.norm(best_vec))
    u_local: np.ndarray | None = None
    if face_unit is not None and best_face_idx >= 0:
        n_out = face_unit[best_face_idx]
        n_mag = float(np.linalg.norm(n_out))
        if n_mag > 1e-6:
            n_unit = n_out / n_mag
            if norm <= 1e-6 or float(np.dot(best_vec, n_unit)) < 0.0:
                u_local = n_unit
            else:
                u_local = best_vec / norm
    if u_local is None and norm > 1e-6:
        u_local = best_vec / norm
    return best_dist, u_local


def _analyze_hand_span_geometry(
    hand_kp_span: np.ndarray,
    obj_poses_span: np.ndarray,
    obj_surface: np.ndarray | Mapping[str, Any],
    *,
    region_query_cache: dict[tuple[int, int, int, str], tuple[float, np.ndarray | None]] | None = None,
    frame_offset: int = 0,
    hand_idx: int | None = None,
    obj_idx: int | None = None,
) -> dict[str, Any]:
    """Compute per-region proximity and world/local obj->hand unit directions for a span."""
    surface_index = (
        obj_surface
        if isinstance(obj_surface, Mapping)
        else {"has_mesh": False, "verts_sub": np.asarray(obj_surface, dtype=np.float64)}
    )
    t_len = len(hand_kp_span)
    region_dists = {r: np.empty(t_len, dtype=np.float64) for r in SEMANTIC_REGIONS}
    region_dirs_local: dict[str, list[np.ndarray]] = {r: [] for r in SEMANTIC_REGIONS}
    region_dirs_world = {r: np.zeros((t_len, 3), dtype=np.float64) for r in SEMANTIC_REGIONS}
    region_dirs_valid = {r: np.zeros(t_len, dtype=bool) for r in SEMANTIC_REGIONS}
    can_cache = region_query_cache is not None and hand_idx is not None and obj_idx is not None

    for ti in range(t_len):
        R = obj_poses_span[ti, :3, :3]
        t_vec = obj_poses_span[ti, :3, 3]
        kp_local: np.ndarray | None = None
        abs_ti = frame_offset + ti
        for region, indices in CANONICAL_REGION_KEYPOINTS.items():
            cached = (
                region_query_cache.get((abs_ti, int(hand_idx), int(obj_idx), region))
                if can_cache
                else None
            )
            if cached is not None:
                dist, u_local = cached
            else:
                if kp_local is None:
                    # Map keypoints into object-local coordinates for exact distance & normal queries.
                    kp_local = (hand_kp_span[ti] - t_vec[None, :]) @ R  # (21, 3)
                if region == "palm":
                    query_pts = kp_local[list(indices)].mean(axis=0, keepdims=True)
                else:
                    query_pts = kp_local[list(indices)]
                dist, u_local = _query_closest_to_surface(query_pts, surface_index)
                if can_cache:
                    region_query_cache[(abs_ti, int(hand_idx), int(obj_idx), region)] = (float(dist), u_local)
            region_dists[region][ti] = dist
            if u_local is not None:
                region_dirs_local[region].append(u_local)
                u_world = R @ u_local
                uw_mag = float(np.linalg.norm(u_world))
                if uw_mag > 1e-6:
                    region_dirs_world[region][ti] = u_world / uw_mag
                    region_dirs_valid[region][ti] = True

    median_dist = {r: float(np.median(region_dists[r])) for r in SEMANTIC_REGIONS}
    ordered = sorted(SEMANTIC_REGIONS, key=lambda r: median_dist[r])
    closest_d = median_dist[ordered[0]]
    cutoff = min(0.036, max(0.022, closest_d + 0.012))
    active = [r for r in ordered if median_dist[r] <= cutoff]
    if not active:
        active = ordered[:1]

    mean_dir_local: dict[str, np.ndarray] = {}
    mean_dir_world: dict[str, np.ndarray] = {}
    region_upward_z: dict[str, float | None] = {}
    for r in SEMANTIC_REGIONS:
        if region_dirs_local[r]:
            vl = np.mean(np.asarray(region_dirs_local[r], dtype=np.float64), axis=0)
            nvl = float(np.linalg.norm(vl))
            if nvl > 1e-6:
                mean_dir_local[r] = vl / nvl
        valid_w = region_dirs_world[r][region_dirs_valid[r]]
        if len(valid_w):
            vw = valid_w.mean(axis=0)
            nvw = float(np.linalg.norm(vw))
            if nvw > 1e-6:
                mean_dir_world[r] = vw / nvw
            # Hand pushing force on object is -obj_to_hand_world, so upward gravity support is -u_world[2].
            region_upward_z[r] = float(np.median(-valid_w[:, 2]))
        else:
            region_upward_z[r] = None

    # Per-frame aggregated world obj->hand unit normal over the hand's primary active regions.
    hand_regions = active[:3]
    hand_dirs_world = np.zeros((t_len, 3), dtype=np.float64)
    hand_dirs_valid = np.zeros(t_len, dtype=bool)
    for ti in range(t_len):
        valid_rs = [r for r in hand_regions if region_dirs_valid[r][ti]]
        if not valid_rs:
            continue
        mean_vec = np.mean(np.stack([region_dirs_world[r][ti] for r in valid_rs], axis=0), axis=0)
        mag = float(np.linalg.norm(mean_vec))
        if mag > 1e-6:
            hand_dirs_world[ti] = mean_vec / mag
            hand_dirs_valid[ti] = True
        else:
            best_r = min(valid_rs, key=lambda r: float(region_dists[r][ti]))
            hand_dirs_world[ti] = region_dirs_world[best_r][ti]
            hand_dirs_valid[ti] = True

    hand_mean_dir_world: np.ndarray | None = None
    hand_upward_z_median: float | None = None
    if np.any(hand_dirs_valid):
        hw_valid = hand_dirs_world[hand_dirs_valid]
        hm = hw_valid.mean(axis=0)
        hm_mag = float(np.linalg.norm(hm))
        if hm_mag > 1e-6:
            hand_mean_dir_world = hm / hm_mag
        hand_upward_z_median = float(np.median(-hw_valid[:, 2]))

    # Single-hand internal opposition over genuinely active regions.
    opp_candidates = list(active[:4])
    best_internal_dot: float | None = None
    for i in range(len(opp_candidates)):
        for j in range(i + 1, len(opp_candidates)):
            ra, rb = opp_candidates[i], opp_candidates[j]
            both = region_dirs_valid[ra] & region_dirs_valid[rb]
            if np.any(both):
                dot_val = float(np.median(np.einsum("ti,ti->t", region_dirs_world[ra][both], region_dirs_world[rb][both])))
            elif ra in mean_dir_local and rb in mean_dir_local:
                dot_val = float(np.dot(mean_dir_local[ra], mean_dir_local[rb]))
            else:
                continue
            if best_internal_dot is None or dot_val < best_internal_dot:
                best_internal_dot = dot_val

    has_single_hand_opposition = (
        len(opp_candidates) >= 2
        and best_internal_dot is not None
        and best_internal_dot <= REHEARSAL_OPPOSITION_COS_MAX
    )

    return {
        "median_dist": median_dist,
        "ordered": ordered,
        "active": active,
        "mean_dir_local": mean_dir_local,
        "mean_dir_world": mean_dir_world,
        "region_dirs_world": region_dirs_world,
        "region_dirs_valid": region_dirs_valid,
        "region_upward_z": region_upward_z,
        "hand_dirs_world": hand_dirs_world,
        "hand_dirs_valid": hand_dirs_valid,
        "hand_mean_dir_world": hand_mean_dir_world,
        "hand_upward_z_median": hand_upward_z_median,
        "best_internal_dot": best_internal_dot,
        "has_single_hand_opposition": has_single_hand_opposition,
    }


def _select_load_groups_from_geometry(geom: Mapping[str, Any], *, role: str) -> list[list[str]]:
    """Convert span contact geometry into role-compliant anatomical load_groups."""
    ordered: list[str] = list(geom["ordered"])
    active: list[str] = list(geom["active"])
    mean_dir: Mapping[str, np.ndarray] = geom["mean_dir_local"]

    if role in ("contact", "bimanual_grasp"):
        # Keep only the genuinely closest 1..3 contacting regions to avoid declaring unloaded fingers.
        return [active[:3]]

    if role == "support":
        region_upward_z: Mapping[str, float | None] = geom["region_upward_z"]
        underneath_active = [
            r for r in active
            if region_upward_z.get(r) is not None and float(region_upward_z[r]) >= REHEARSAL_SUPPORT_UPWARD_Z_MIN
        ]
        chosen = underneath_active if underneath_active else active
        return [chosen[:3]]

    if role == "regrasp":
        return [[r] for r in active[:4]]

    # role == "grasp": require >= 2 opposing load groups.
    candidates = list(active[:4])
    if len(candidates) < 2:
        for r in ordered:
            if r not in candidates:
                candidates.append(r)
                if len(candidates) >= 2:
                    break

    # Prefer thumb vs opposing finger(s) when thumb is among active/near candidates.
    if "thumb" in candidates:
        others = [r for r in candidates if r != "thumb"]
        if others:
            return [["thumb"], others[:3]]

    # Otherwise split into the two most opposing directional clusters.
    best_pair = (candidates[0], candidates[1])
    best_dot = 2.0
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            ra, rb = candidates[i], candidates[j]
            if ra in mean_dir and rb in mean_dir:
                dot = float(np.dot(mean_dir[ra], mean_dir[rb]))
                if dot < best_dot:
                    best_dot = dot
                    best_pair = (ra, rb)
    g0 = [best_pair[0]]
    g1 = [best_pair[1]]
    for r in candidates:
        if r in best_pair:
            continue
        if r in mean_dir and best_pair[0] in mean_dir and best_pair[1] in mean_dir:
            d0 = float(np.dot(mean_dir[r], mean_dir[best_pair[0]]))
            d1 = float(np.dot(mean_dir[r], mean_dir[best_pair[1]]))
            (g0 if d0 >= d1 else g1).append(r)
        else:
            g1.append(r)
    return [g0, g1]


def _infer_load_groups_for_span(
    hand_kp_span: np.ndarray,
    obj_poses_span: np.ndarray,
    obj_verts_sub: np.ndarray | Mapping[str, Any],
    *,
    role: str,
    region_query_cache: dict[tuple[int, int, int, str], tuple[float, np.ndarray | None]] | None = None,
    frame_offset: int = 0,
    hand_idx: int | None = None,
    obj_idx: int | None = None,
) -> list[list[str]]:
    """Derive contacting anatomical regions & opposing load groups purely from 3D geometry."""
    geom = _analyze_hand_span_geometry(
        hand_kp_span,
        obj_poses_span,
        obj_verts_sub,
        region_query_cache=region_query_cache,
        frame_offset=frame_offset,
        hand_idx=hand_idx,
        obj_idx=obj_idx,
    )
    return _select_load_groups_from_geometry(geom, role=role)


def _bind_review_views(review, directory, archive=None):
    """Keep relative evidence references resolvable beside both copies of the review."""
    for view in review.get("measurements", {}).get("views", ()):
        if "file" not in view:
            continue
        rel = Path(view["file"])
        if not rel.parts or rel.parts[0] != "audit" or ".." in rel.parts:
            raise ValueError("Support evidence must use a relative path under audit/")
        for base in (directory,) if archive is None else (directory, archive):
            path = base / rel
            if not path.resolve().is_relative_to(base.resolve()):
                raise ValueError("Support evidence escapes the review directory")
            if base == archive and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with (directory / rel).open("rb") as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            checked({"path": path.resolve(), "sha256": view["sha256"]})


def _support_reviews(entries, *, object_ids, worktop_id, clip_sha, z_shift, n_frames, archive=None):
    """Explicit static environment declarations, in the shifted metric world, before grounding."""
    if not isinstance(entries, list):
        raise ValueError("reviewed_static_supports must be a list of mesh and review records")
    reviews = {}
    occupied = {eid: set() for eid in object_ids}
    for entry in entries:
        review_path = checked(entry["review"])
        review = read_json(review_path)
        name = _validate_entity_id(review["entity"])
        if name in reviews or name in object_ids or name == worktop_id:
            raise ValueError(f"{name}: a support cannot replace an existing entity")
        if (review.get("schema") != "reviewed_static_support.v1" or review.get("units") != "m"
                or review.get("clip_json_sha256") != clip_sha or review.get("world_z_shift_m") != z_shift
                or review.get("mesh_sha256") != entry["mesh"]["sha256"]):
            raise ValueError(f"{name}: support review does not match clip, world frame or mesh")
        if not all(isinstance(review.get(k), str) and review[k].strip() for k in ("static_basis", "geometry_basis")):
            raise ValueError(f"{name}: explain the static and geometric assumptions")
        T = np.asarray(review["T_world_object"], dtype=float)
        if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.array_equal(T[3], [0, 0, 0, 1])
                or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), rtol=0, atol=1e-8)
                or np.linalg.det(T[:3, :3]) <= 0):
            raise ValueError(f"{name}: expected a finite rigid T_world_object")
        seen = review["reviewed_frames"]
        if (not seen or not all(type(i) is int and 0 <= i < n_frames for i in seen)
                or sorted(set(seen)) != seen):
            raise ValueError(f"{name}: invalid reviewed_frames")
        if not isinstance(review.get("support_intervals"), dict) or not review["support_intervals"]:
            raise ValueError(f"{name}: no support intervals declared")
        for target, intervals in review["support_intervals"].items():
            if target not in occupied or not intervals:
                raise ValueError(f"{name}: expected intervals for a tracked entity")
            for start, end in intervals:
                if not (type(start) is int and type(end) is int and 0 <= start < end < n_frames):
                    raise ValueError(f"{target}: invalid support interval")
                # Phases share their endpoint, so intervals constrain edges, not isolated samples.
                if not occupied[target].isdisjoint(range(start, end)):
                    raise ValueError(f"{target}: overlapping reviewed supports")
                occupied[target].update(range(start, end))
        checked(entry["mesh"])
        _bind_review_views(review, review_path.parent, archive)
        reviews[name] = review
    return reviews


def _split_airborne_stationary_spans(
    spans: Sequence[tuple[int, int, tuple[str | None, tuple[int, ...]]]],
    poses: np.ndarray,
    timestamps: np.ndarray,
    *,
    stationary_pos_m: float,
    stationary_rot_rad: float,
    min_phase_frames: int,
) -> list[tuple[int, int, tuple[str | None, tuple[int, ...]]]]:
    """Split genuine airborne hover sub-spans from moving segments without fragmenting smooth arcs."""
    out: list[tuple[int, int, tuple[str | None, tuple[int, ...]]]] = []
    min_hover_frames = max(int(min_phase_frames) + 1, 4)

    def _is_stationary_interval(a: int, b: int) -> bool:
        seg = poses[a : b + 1]
        p_disp = float(np.linalg.norm(seg[:, :3, 3] - seg[0, :3, 3], axis=-1).max())
        r_disp = float(Rotation.from_matrix(seg[:, :3, :3] @ seg[0, :3, :3].T).magnitude().max())
        return p_disp <= stationary_pos_m and r_disp <= stationary_rot_rad

    for s, e, (supported_flag, active_hands) in spans:
        if supported_flag or not active_hands:
            out.append((s, e, (supported_flag, active_hands)))
            continue
        span_len = e - s + 1
        if span_len < min_hover_frames + max(1, min_phase_frames - 1) or _is_stationary_interval(s, e):
            out.append((s, e, (supported_flag, active_hands)))
            continue

        dt_steps = np.maximum(1e-6, np.diff(timestamps[s : e + 1]))
        lin_speeds = np.linalg.norm(np.diff(poses[s : e + 1, :3, 3], axis=0), axis=-1) / dt_steps
        step_rel_rot = poses[s + 1 : e + 1, :3, :3] @ np.swapaxes(poses[s : e, :3, :3], -1, -2)
        rot_speeds = Rotation.from_matrix(step_rel_rot).magnitude() / dt_steps
        step_still = _debounce_bool_1d((lin_speeds <= 0.02) & (rot_speeds <= 0.25), min_run=2)

        min_hover_s = min(0.08, 0.25 * float(timestamps[e] - timestamps[s]))
        accepted: list[tuple[int, int]] = []
        idx = 0
        n_steps = len(step_still)
        while idx < n_steps:
            if not step_still[idx]:
                idx += 1
                continue
            j = idx + 1
            while j < n_steps and step_still[j]:
                j += 1
            a = s + idx
            b = s + j
            if 0 < (a - s) < (min_phase_frames - 1) and _is_stationary_interval(s, b):
                a = s
            if 0 < (e - b) < (min_phase_frames - 1) and _is_stationary_interval(a, e):
                b = e
            valid_hover = (
                (b - a + 1) >= min_hover_frames
                and float(timestamps[b] - timestamps[a]) >= min_hover_s - 1e-9
                and _is_stationary_interval(a, b)
                and (a == s or (a - s + 1) >= min_phase_frames)
                and (b == e or (e - b + 1) >= min_phase_frames)
            )
            if valid_hover:
                if accepted and (a - accepted[-1][1] + 1) < min_phase_frames:
                    if _is_stationary_interval(accepted[-1][0], b):
                        accepted[-1] = (accepted[-1][0], b)
                else:
                    accepted.append((a, b))
            idx = j

        if not accepted:
            out.append((s, e, (supported_flag, active_hands)))
            continue

        cuts = sorted({s, e, *(pt for pair in accepted for pt in pair)})
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if c1 > c0:
                out.append((c0, c1, (supported_flag, active_hands)))
    return out


def infer_entity_phases_and_load_groups(
    *,
    object_ids: Sequence[str],
    object_poses: np.ndarray,
    object_vertices: Mapping[str, np.ndarray],
    hand_sides: Sequence[str],
    hand_keypoints_21: np.ndarray,
    timestamps: np.ndarray,
    worktop_id: str,
    contact: np.ndarray | None = None,
    contact_provenance: str | None = None,
    object_faces: Mapping[str, np.ndarray] | None = None,
    reviewed_supports: Mapping[str, dict] | None = None,
    articulated_children: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    support_clearance_m: float = 0.015,
    initial_support_clearance_m: float = 0.025,
    stationary_pos_m: float = 0.009,
    stationary_rot_rad: float = 0.14,
    min_phase_frames: int = 3,
    enforce_ballistic_physics: bool = True,
    repair_unphysical_ballistic: bool = False,
    weak_hand_prior: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Deterministically infer Pass 1 Stage 2 phases, initial_support, and hand hint phases.

    Zero task/object hardcoding: derived strictly from 3D object poses, object mesh vertices
    (in z=0 support-shifted world coordinates), 21-joint hand trajectories, and optional
    clip contact labels.
    """
    n_frames = len(timestamps)
    n_hands = len(hand_sides)
    n_objects = len(object_ids)
    if n_frames < 3:
        raise ValueError(f"At least 3 frames required for Pass 1 phase inference (got {n_frames})")

    # Subsample vertices for exact min_z support checks and build exact triangle surface index for contact geometry.
    verts_sub: dict[str, np.ndarray] = {}
    surface_indices: dict[str, dict[str, Any]] = {}
    for oid in object_ids:
        v = np.asarray(object_vertices[oid], dtype=np.float64)
        step = max(1, len(v) // 1024)
        verts_sub[oid] = v[::step]
        f = object_faces.get(oid) if object_faces is not None else None
        surface_indices[oid] = _build_object_surface_index(v, f, max_points=1024)
    child_surface_indices: dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]] = {}
    if articulated_children:
        for parent_id, children in articulated_children.items():
            if parent_id in surface_indices and children:
                child_surface_indices[parent_id] = [
                    (ch, _build_object_surface_index(np.asarray(ch["vertices"], dtype=np.float64), ch.get("faces"), max_points=1024))
                    for ch in children
                ]

    # Resolve (N, H, M) boolean hand-object contact array and record per-pair label availability.
    contact_bool = np.zeros((n_frames, n_hands, n_objects), dtype=bool)
    pair_has_label: dict[tuple[str, str], bool] = {}
    for hi in range(n_hands):
        for oi, oid in enumerate(object_ids):
            has_label = (
                contact is not None
                and contact.shape == (n_frames, n_hands, n_objects)
                and bool(np.any(contact[:, hi, oi] >= 0))
            )
            pair_has_label[(hand_sides[hi], oid)] = has_label
            if has_label:
                raw_mask = contact[:, hi, oi] == 1
            else:
                # Geometric fallback when clip lacks attributed contact array (e.g. GRAB unattributed).
                sidx = surface_indices[oid]
                children_oi = child_surface_indices.get(oid, ())
                dists = np.empty(n_frames, dtype=np.float64)
                for ti in range(n_frames):
                    R = object_poses[ti, oi, :3, :3]
                    t_vec = object_poses[ti, oi, :3, 3]
                    kp_loc = (hand_keypoints_21[ti, hi] - t_vec[None, :]) @ R
                    dist_ti, _ = _query_closest_to_surface(kp_loc, sidx)
                    for ch, c_sidx in children_oi:
                        c_pose = ch["poses"][ti]
                        kp_c = (hand_keypoints_21[ti, hi] - c_pose[:3, 3][None, :]) @ c_pose[:3, :3]
                        d_c, _ = _query_closest_to_surface(kp_c, c_sidx)
                        if d_c < dist_ti:
                            dist_ti = d_c
                    dists[ti] = dist_ti
                raw_mask = dists <= 0.025
            contact_bool[:, hi, oi] = _debounce_bool_1d(raw_mask, min_run=2)

    # Compute worktop contact per object/frame first, then infer layered acyclic object-to-object supports.
    on_worktop_mat = np.zeros((n_frames, n_objects), dtype=bool)
    for oi, oid in enumerate(object_ids):
        vs = verts_sub[oid]
        poses = object_poses[:, oi]
        rot_z = poses[:, 2, :3]
        trans_z = poses[:, 2, 3]
        min_z = np.min(rot_z @ vs.T + trans_z[:, None], axis=1)
        ow = min_z <= support_clearance_m
        # At t=0, tolerate slightly larger clearance within initial_calibration.max_translation_correction_m.
        if min_z[0] <= initial_support_clearance_m:
            ow[0] = True
        on_worktop_mat[:, oi] = _debounce_bool_1d(ow, min_run=2)

    reviewed_support_by_frame: dict[str, list[str | None]] = {}
    reviewed_names = set((reviewed_supports or {}).keys())
    if reviewed_supports:
        for oid in object_ids:
            arr: list[str | None] = [None] * n_frames
            for rev_name, rev_row in reviewed_supports.items():
                for a, b in rev_row.get("support_intervals", {}).get(oid, ()):
                    # Reviewed support intervals constrain phase edges [a, b), never leaking into frame b's tail!
                    for fi in range(max(0, int(a)), min(n_frames, int(b))):
                        arr[fi] = str(rev_name)
            reviewed_support_by_frame[oid] = arr

    from .contact_attribution import (
        DEFAULT_CONTACT_PROXIMITY_M,
        attribute_unmeasured_hand_contacts,
    )
    from .support_graph import (
        audit_ballistic_phases_first_principles,
        compute_passive_env_support_mask,
        infer_support_graph,
        precompute_support_geometry,
        repair_unphysical_ballistic_phases,
        resolve_opening_initial_supports,
    )

    support_geom = precompute_support_geometry(
        object_ids=object_ids,
        object_poses=object_poses,
        verts_sub=verts_sub,
        surface_indices=surface_indices,
        support_clearance_m=float(support_clearance_m),
        initial_support_clearance_m=float(initial_support_clearance_m),
        upward_z_min=float(REHEARSAL_SUPPORT_UPWARD_Z_MIN),
    )

    unmeasured_mask = np.zeros((n_hands, n_objects), dtype=bool)
    for hi in range(n_hands):
        for oi, oid in enumerate(object_ids):
            cinfo_pair = classify_mocap_contact_provenance(
                has_label=pair_has_label.get((hand_sides[hi], oid), False),
                upstream_contact_provenance=contact_provenance,
            )
            unmeasured_mask[hi, oi] = not bool(cinfo_pair.get("measured"))

    region_query_cache: dict[tuple[int, int, int, str], tuple[float, np.ndarray | None]] = {}
    if np.any(unmeasured_mask):
        passive_env_supported = compute_passive_env_support_mask(
            object_ids=object_ids,
            object_poses=object_poses,
            timestamps=timestamps,
            on_worktop=on_worktop_mat,
            pair_contact=support_geom["pair_contact"],
            pair_dist=support_geom["pair_dist"],
            aabb_min=support_geom["aabb_min"],
            aabb_max=support_geom["aabb_max"],
            world_coms=support_geom["world_coms"],
            reviewed_support_by_frame=reviewed_support_by_frame,
            stationary_pos_m=float(stationary_pos_m),
            stationary_rot_rad=float(stationary_rot_rad),
            min_phase_frames=int(min_phase_frames),
        )
        # Never suppress hand-contact attribution on an articulated parent that has moving child links
        # (whose surface moves independently of the stationary base). Parents with ONLY static rigid_attached
        # sub-parts retain normal passive_env_supported gating while still preserving child contact queries.
        if child_surface_indices:
            for oi, oid in enumerate(object_ids):
                ch_list = child_surface_indices.get(oid)
                if ch_list and any(ch.get("q_ref") is not None for ch, _ in ch_list):
                    passive_env_supported[:, oi] = False
        contact_bool_before_attr = contact_bool.copy()
        contact_bool = attribute_unmeasured_hand_contacts(
            contact_bool=contact_bool,
            unmeasured_mask=unmeasured_mask,
            object_ids=object_ids,
            object_poses=object_poses,
            hand_sides=hand_sides,
            hand_keypoints_21=hand_keypoints_21,
            surface_indices=surface_indices,
            region_keypoints=CANONICAL_REGION_KEYPOINTS,
            query_closest_to_surface=_query_closest_to_surface,
            passive_env_supported=passive_env_supported,
            pair_contact=support_geom["pair_contact"],
            timestamps=timestamps,
            contact_proximity_m=float(DEFAULT_CONTACT_PROXIMITY_M),
            support_clearance_m=float(support_clearance_m),
            stationary_pos_m=float(stationary_pos_m),
            stationary_rot_rad=float(stationary_rot_rad),
            region_query_cache=region_query_cache,
        )
        # Preserve child-link contact detected before single-body parent attribution.
        if child_surface_indices:
            for oi, oid in enumerate(object_ids):
                if oid in child_surface_indices:
                    contact_bool[:, :, oi] |= contact_bool_before_attr[:, :, oi]

    support_graph = infer_support_graph(
        object_ids=object_ids,
        object_poses=object_poses,
        verts_sub=verts_sub,
        surface_indices=surface_indices,
        on_worktop=on_worktop_mat,
        contact_bool=contact_bool,
        worktop_id=worktop_id,
        timestamps=timestamps,
        reviewed_support_by_frame=reviewed_support_by_frame,
        support_clearance_m=float(support_clearance_m),
        initial_support_clearance_m=float(initial_support_clearance_m),
        stationary_pos_m=float(stationary_pos_m),
        stationary_rot_rad=float(stationary_rot_rad),
        upward_z_min=float(REHEARSAL_SUPPORT_UPWARD_Z_MIN),
        min_phase_frames=int(min_phase_frames),
        precomputed_geometry=support_geom,
    )

    entity_phases: dict[str, dict[str, Any]] = {}
    initial_supports: dict[str, dict[str, Any]] = {}

    for oi, oid in enumerate(object_ids):
        sidx = surface_indices[oid]
        poses = object_poses[:, oi]
        inferred_sup = support_graph["support_entity_by_object"][oid]
        unreviewed_sup = support_graph["unreviewed_support_by_object"][oid]

        # Build discrete per-frame state signatures: (support_entity_or_none, active_hands_tuple).
        states = [
            (inferred_sup[ti], tuple(hi for hi in range(n_hands) if contact_bool[ti, hi, oi]))
            for ti in range(n_frames)
        ]

        # Segment contiguous frame runs [start_idx, end_idx] (inclusive).
        runs: list[list[Any]] = []
        i = 0
        while i < n_frames:
            j = i + 1
            while j < n_frames and states[j] == states[i]:
                j += 1
            runs.append([i, j - 1, states[i]])
            i = j

        # Merge ultra-short runs (< min_phase_frames) into neighboring run to avoid 1-frame noise phases,
        # while always keeping opening support consistent with t=0 when there is an initial resting phase.
        merged = list(runs)
        while len(merged) > 1:
            short_idx = next(
                (
                    idx for idx, row in enumerate(merged)
                    if (row[1] - row[0] + 1) < min_phase_frames
                ),
                None,
            )
            if short_idx is None:
                break
            if short_idx == 0:
                merged[1][0] = merged[0][0]
                merged.pop(0)
            elif short_idx == len(merged) - 1:
                merged[-2][1] = merged[-1][1]
                merged.pop()
            else:
                prev_len = merged[short_idx - 1][1] - merged[short_idx - 1][0] + 1
                next_len = merged[short_idx + 1][1] - merged[short_idx + 1][0] + 1
                if prev_len >= next_len:
                    merged[short_idx - 1][1] = merged[short_idx][1]
                else:
                    merged[short_idx + 1][0] = merged[short_idx][0]
                merged.pop(short_idx)

        # Convert inclusive runs to contiguous Pass 1 shared-endpoint spans [s, e] covering [0, n_frames - 1].
        spans: list[tuple[int, int, tuple[str | None, tuple[int, ...]]]] = []
        for idx, (r_start, r_end, state) in enumerate(merged):
            s = 0 if idx == 0 else spans[-1][1]
            e = (n_frames - 1) if idx == len(merged) - 1 else min(n_frames - 1, r_end + 1)
            if e <= s:
                continue
            spans.append((s, e, state))
        if not spans:
            spans = [(0, n_frames - 1, states[0])]
        elif spans[-1][1] != n_frames - 1:
            s_last, _, st_last = spans[-1]
            spans[-1] = (s_last, n_frames - 1, st_last)

        # Split genuine airborne hover sub-segments while leaving smooth lift arcs intact.
        spans = _split_airborne_stationary_spans(
            spans,
            poses,
            timestamps,
            stationary_pos_m=stationary_pos_m,
            stationary_rot_rad=stationary_rot_rad,
            min_phase_frames=min_phase_frames,
        )

        # Apply reviewed boundaries after contact debouncing so a short interval cannot be erased.
        supports = [(a, b, name) for name, row in (reviewed_supports or {}).items()
                    for a, b in row["support_intervals"].get(oid, ())]
        segments = []
        for start, end, (sup_lbl, hands) in spans:
            cuts = sorted({start, end, *(i for a, b, _ in supports for i in (a, b) if start < i < end)})
            for s, e in zip(cuts, cuts[1:]):
                rev_match = next((name for a, b, name in supports if a <= s < b), None)
                if rev_match is not None:
                    support = rev_match
                elif sup_lbl in reviewed_names:
                    # Never leak a reviewed-support label past its declared [a, b) interval!
                    support = unreviewed_sup[s]
                else:
                    support = sup_lbl
                segments.append((s, e, support, hands))

        phases_out: list[dict[str, Any]] = []
        for s, e, support, active_hands in segments:
            seg_poses = poses[s : e + 1]
            pos_disp = float(np.linalg.norm(seg_poses[:, :3, 3] - seg_poses[0, :3, 3], axis=-1).max())
            rel_rot = seg_poses[:, :3, :3] @ seg_poses[0, :3, :3].T
            rot_disp = float(Rotation.from_matrix(rel_rot).magnitude().max())
            is_stationary = bool(pos_disp <= stationary_pos_m and rot_disp <= stationary_rot_rad)
            child_active_motion = False
            if oid in child_surface_indices:
                try:
                    from pass1.frontend.articulated_mocap import child_motion_breaks_stationarity
                except ImportError:
                    from frontend.articulated_mocap import child_motion_breaks_stationarity

                child_active_motion = bool(
                    child_motion_breaks_stationarity(
                        [ch for ch, _ in child_surface_indices[oid]],
                        s,
                        e,
                        stationary_pos_m=float(stationary_pos_m),
                        stationary_rot_rad=float(stationary_rot_rad),
                    )
                )
                if child_active_motion:
                    is_stationary = False

            support_entities = [support] if support else []
            ballistic = False
            interactions: list[dict[str, Any]] = []

            def _select_weak_prior_steady_holders() -> list[int]:
                """SSOT holder filter for weak_hand_prior=True (shared by airborne & articulated-motion phases).

                Drops unmeasured mid-clip boundary-grazing secondary hands whenever at least one steady
                driving hand is present, while keeping all active hands when every hand is transitioning.
                """
                unmeasured_transition_hands: set[int] = set()
                for hi_t in active_hands:
                    cinfo_hi = classify_mocap_contact_provenance(
                        has_label=pair_has_label.get((hand_sides[hi_t], oid), False),
                        upstream_contact_provenance=contact_provenance,
                    )
                    if cinfo_hi.get("measured"):
                        continue
                    enters_mid_clip = s > 0 and not bool(contact_bool[s - 1, hi_t, oi])
                    exits_mid_clip = (e + 1) < n_frames and not bool(contact_bool[e + 1, hi_t, oi])
                    if enters_mid_clip or exits_mid_clip:
                        unmeasured_transition_hands.add(hi_t)
                steady = [hi_t for hi_t in active_hands if hi_t not in unmeasured_transition_hands]
                return steady if steady else list(active_hands)

            if not support_entities and not active_hands:
                # Airborne without hand contact -> ballistic (non-stationary).
                ballistic = True
                is_stationary = False
            elif not support_entities:
                if weak_hand_prior:
                    # Estimated/monocular 3D hand tracks (hand_3d_gt_available=False) carry 20-60 mm depth
                    # noise and zero tactile measurement: never fabricate brittle single-finger opposing
                    # grasp/support pairs from noisy HaWoR fingertips. Emit frozen-contract-compliant union
                    # role="regrasp" (requiring >=0.05 N continuous hand load across >=80% replay coverage,
                    # SSOT aligned with support_graph.repair_unphysical_ballistic_phases) for steady airborne
                    # holder(s), dropping unmeasured boundary-grazing secondary hands when a steady holder exists.
                    union_groups = [[str(r)] for r in SEMANTIC_REGIONS]
                    for hi in _select_weak_prior_steady_holders():
                        interactions.append(
                            {
                                "hand": hand_sides[hi],
                                "role": "regrasp",
                                "load_groups": [list(g) for g in union_groups],
                            }
                        )
                else:
                    # Optical mocap (hand_3d_gt_available=True): preserve true is_stationary (hovering holds are legal!)
                    # and infer orthogonal mechanics roles (bimanual_grasp / support / grasp) purely from 3D geometry.
                    geom_by_hand: dict[int, dict[str, Any]] = {
                        hi: _analyze_hand_span_geometry(
                            hand_keypoints_21[s : e + 1, hi],
                            seg_poses,
                            sidx,
                            region_query_cache=region_query_cache,
                            frame_offset=s,
                            hand_idx=hi,
                            obj_idx=oi,
                        )
                        for hi in active_hands
                    }
                    bimanual_hands: set[int] = set()
                    if len(active_hands) >= 2:
                        for idx_a in range(len(active_hands)):
                            for idx_b in range(idx_a + 1, len(active_hands)):
                                ha, hb = active_hands[idx_a], active_hands[idx_b]
                                ga, gb = geom_by_hand[ha], geom_by_hand[hb]
                                # Only form a bimanual_grasp pair when NEITHER hand independently holds the
                                # object via single-hand opposition; otherwise an incidental 1-finger touch on
                                # the opposite side hijacks the primary holder into bimanual_grasp.
                                if ga["has_single_hand_opposition"] or gb["has_single_hand_opposition"]:
                                    continue
                                both_valid = ga["hand_dirs_valid"] & gb["hand_dirs_valid"]
                                if np.any(both_valid):
                                    cross_cos = float(
                                        np.median(
                                            np.einsum(
                                                "ti,ti->t",
                                                ga["hand_dirs_world"][both_valid],
                                                gb["hand_dirs_world"][both_valid],
                                            )
                                        )
                                    )
                                elif (
                                    ga["hand_mean_dir_world"] is not None
                                    and gb["hand_mean_dir_world"] is not None
                                ):
                                    cross_cos = float(
                                        np.dot(ga["hand_mean_dir_world"], gb["hand_mean_dir_world"])
                                    )
                                else:
                                    cross_cos = None
                                if cross_cos is not None and cross_cos <= REHEARSAL_OPPOSITION_COS_MAX:
                                    bimanual_hands.add(ha)
                                    bimanual_hands.add(hb)

                    raw_roles: dict[int, str] = {}
                    independent_holders: set[int] = set()
                    for hi in active_hands:
                        geom = geom_by_hand[hi]
                        if hi in bimanual_hands:
                            raw_roles[hi] = "bimanual_grasp"
                        elif geom["has_single_hand_opposition"]:
                            raw_roles[hi] = "grasp"
                            independent_holders.add(hi)
                        else:
                            region_up_z = geom["region_upward_z"]
                            underneath_active = [
                                r for r in geom["active"]
                                if region_up_z.get(r) is not None
                                and float(region_up_z[r]) >= REHEARSAL_SUPPORT_UPWARD_Z_MIN
                            ]
                            hand_up_z = geom["hand_upward_z_median"]
                            if underneath_active and (
                                geom["active"][0] in underneath_active
                                or (hand_up_z is not None and hand_up_z >= REHEARSAL_SUPPORT_UPWARD_Z_MIN)
                            ):
                                raw_roles[hi] = "support"
                                independent_holders.add(hi)
                    for hi in active_hands:
                        if hi not in raw_roles:
                            # If another hand already provides a valid independent airborne hold, keep a
                            # non-opposing non-underneath secondary hand as "contact" instead of fabricating
                            # a second single-hand opposing grasp.
                            raw_roles[hi] = "contact" if (independent_holders or len(bimanual_hands) >= 2) else "grasp"

                    # When contact provenance is unmeasured/proximity-derived (not tactile-measured),
                    # coarse proximity labels lead real skin contact by 1-4 frames on approach/release.
                    # If another steady hand already provides a valid airborne hold (preserving frozen
                    # phase_interactions.validate's has_airborne_hold), downgrade an unmeasured
                    # boundary-transitioning secondary hand to observed role="contact" so the frozen
                    # contract never deadlocks against Real RGB on approach/release timing.
                    unmeasured_transition_hands: set[int] = set()
                    for hi in active_hands:
                        cinfo_hi = classify_mocap_contact_provenance(
                            has_label=pair_has_label.get((hand_sides[hi], oid), False),
                            upstream_contact_provenance=contact_provenance,
                        )
                        if cinfo_hi.get("measured"):
                            continue
                        enters_mid_clip = s > 0 and not bool(contact_bool[s - 1, hi, oi])
                        exits_mid_clip = (e + 1) < n_frames and not bool(contact_bool[e + 1, hi, oi])
                        if enters_mid_clip or exits_mid_clip:
                            unmeasured_transition_hands.add(hi)

                    steady_single_holders = {
                        hi for hi in active_hands
                        if raw_roles[hi] in ("grasp", "support", "regrasp")
                        and hi not in unmeasured_transition_hands
                    }
                    for hi in active_hands:
                        side = hand_sides[hi]
                        geom = geom_by_hand[hi]
                        role = raw_roles[hi]
                        if (
                            len(active_hands) >= 2
                            and steady_single_holders
                            and hi in unmeasured_transition_hands
                            and hi not in steady_single_holders
                        ):
                            # Never leave a lone bimanual_grasp partner behind; if hi was in
                            # bimanual_hands, steady_single_holders already satisfies airborne hold.
                            role = "contact"
                        load_groups = _select_load_groups_from_geometry(geom, role=role)
                        interactions.append(
                            {
                                "hand": side,
                                "role": role,
                                "load_groups": load_groups,
                            }
                        )
                    # Guard: if downgrading left only 1 bimanual_grasp hand (while steady_single_holders holds),
                    # normalize any orphan bimanual_grasp to "contact" to strictly satisfy phase_interactions.validate().
                    bm_idxs = [idx_i for idx_i, inter in enumerate(interactions) if inter["role"] == "bimanual_grasp"]
                    if len(bm_idxs) == 1:
                        orphan_hi = active_hands[bm_idxs[0]]
                        interactions[bm_idxs[0]]["role"] = "contact"
                        interactions[bm_idxs[0]]["load_groups"] = _select_load_groups_from_geometry(
                            geom_by_hand[orphan_hi], role="contact"
                        )
            elif weak_hand_prior:
                # Supported phase under estimated/monocular hand prior:
                # - Never fabricate unmeasured per-finger role="contact" force gates on parked/resting rigid
                #   objects or pre-lift approaches (final_review.py hard-fails unloaded contact fingers!).
                # - When an articulated child link is actively moving on a supported base (e.g., closing a
                #   laptop lid or pulling a drawer), emit union role="regrasp" (valid for non-stationary
                #   supported phases in phase_interactions.validate) so passive_equilibrium.py and Pass-2
                #   preserve the driving hand(s) without brittle single-finger hallucinations.
                if child_active_motion and active_hands:
                    union_groups = [[str(r)] for r in SEMANTIC_REGIONS]
                    for hi in _select_weak_prior_steady_holders():
                        interactions.append(
                            {
                                "hand": hand_sides[hi],
                                "role": "regrasp",
                                "load_groups": [list(g) for g in union_groups],
                            }
                        )
            else:
                for hi in active_hands:
                    side = hand_sides[hi]
                    # Object rests on a static support entity: frozen phase_interactions.py permits
                    # role="contact" for all supported phases (stationary or moving) without imposing
                    # unphysical opposing-squeeze force gates during pre-lift setup or release.
                    role = "contact"
                    if oid in child_surface_indices:
                        try:
                            from pass1.frontend.articulated_mocap import closest_articulated_region_load_groups
                        except ImportError:
                            from frontend.articulated_mocap import closest_articulated_region_load_groups

                        load_groups = closest_articulated_region_load_groups(
                            hand_keypoints_21[s : e + 1, hi],
                            seg_poses,
                            sidx,
                            child_surface_indices[oid],
                            region_keypoints=CANONICAL_REGION_KEYPOINTS,
                            query_fn=_query_closest_to_surface,
                            start_idx=s,
                            end_idx=e,
                        )
                    else:
                        load_groups = _infer_load_groups_for_span(
                            hand_keypoints_21[s : e + 1, hi],
                            seg_poses,
                            sidx,
                            role=role,
                            region_query_cache=region_query_cache,
                            frame_offset=s,
                            hand_idx=hi,
                            obj_idx=oi,
                        )
                    interactions.append(
                        {
                            "hand": side,
                            "role": role,
                            "load_groups": load_groups,
                        }
                    )

            interactions.sort(key=lambda row: str(row["hand"]))
            phases_out.append(
                {
                    "source_frames": [int(s), int(e)],
                    "support_entities": support_entities,
                    "stationary": bool(is_stationary),
                    "ballistic": bool(ballistic),
                    "hand_interactions": interactions,
                }
            )

        # Merge adjacent phases that ended up with identical semantics (support, stationary, ballistic, interactions).
        compact_phases: list[dict[str, Any]] = []
        for ph in phases_out:
            if compact_phases:
                prev = compact_phases[-1]
                if (
                    prev["support_entities"] == ph["support_entities"]
                    and prev["stationary"] == ph["stationary"]
                    and prev["ballistic"] == ph["ballistic"]
                    and prev["hand_interactions"] == ph["hand_interactions"]
                ):
                    prev["source_frames"][1] = ph["source_frames"][1]
                    continue
            compact_phases.append(ph)

        entity_phases[oid] = {"phases": compact_phases}

    # Resolve t=0 initial_supports over the POST-MERGE opening support graph via SSOT transitive grounding (P0-5)!
    entities_kind_map: dict[str, str] = {str(worktop_id): "static"}
    for rev_name in reviewed_names:
        entities_kind_map[str(rev_name)] = "static"
    for oid in object_ids:
        entities_kind_map[str(oid)] = "free"
    if repair_unphysical_ballistic:
        static_id_set = {eid for eid, k in entities_kind_map.items() if k == "static"}
        repair_unphysical_ballistic_phases(
            entity_phases=entity_phases,
            object_ids=object_ids,
            object_poses=object_poses,
            timestamps=timestamps,
            hand_sides=hand_sides,
            hand_keypoints_21=hand_keypoints_21,
            surface_indices=surface_indices,
            query_closest_to_surface=_query_closest_to_surface,
            com_local_by_object=support_graph["com_local_by_object"],
            geom_min_dist=support_graph["geom_min_dist"],
            unmeasured_mask=unmeasured_mask,
            static_ids=static_id_set,
            initial_support_clearance_m=float(initial_support_clearance_m),
            stationary_pos_m=float(stationary_pos_m),
            stationary_rot_rad=float(stationary_rot_rad),
            support_geom=support_geom,
            child_surface_indices=child_surface_indices if child_surface_indices else None,
        )
    opening_map = {str(oid): entity_phases[oid]["phases"][0] for oid in object_ids}
    resolved_init_all, _topo_order = resolve_opening_initial_supports(entities_kind_map, opening_map)
    for oid in object_ids:
        initial_supports[oid] = resolved_init_all[str(oid)]

    if enforce_ballistic_physics:
        ballistic_violations = audit_ballistic_phases_first_principles(
            entity_phases=entity_phases,
            object_ids=object_ids,
            object_poses=object_poses,
            timestamps=timestamps,
            stationary_pos_m=float(stationary_pos_m),
            verts_sub=verts_sub,
            com_local_by_object=support_graph.get("com_local_by_object"),
            geom_min_dist=support_graph["geom_min_dist"],
        )
        if ballistic_violations:
            details = "; ".join(
                f"{v['entity']} frames={v['source_frames']} dt={v['duration_s']}s "
                f"g_resid={v['gravity_compensated_linear_residual_m']}m > noise={v['position_noise_floor_m']}m "
                f"(obs_dz={v['observed_vertical_range_m']}m, nearest={v['nearest_supporting_entity']}@{v['nearest_median_dist_m']}m)"
                for v in ballistic_violations
            )
            raise ValueError(
                f"Pass 1 first-principles ballistic self-check failed (refusing unphysical zero-contact contract): {details}"
            )

    # Derive per-hand hints phases cleanly for HINTS.json (mapping pinky -> little for frontend/run.py).
    hand_phases_for_hints: dict[str, list[dict[str, Any]]] = {side: [] for side in hand_sides}
    for side in hand_sides:
        # Collect active intervals for this hand across all free objects.
        events: list[tuple[int, int, str, str, list[str]]] = []
        for oid in object_ids:
            for ph in entity_phases[oid]["phases"]:
                for inter in ph["hand_interactions"]:
                    if inter["hand"] != side:
                        continue
                    regs = [r for grp in inter["load_groups"] for r in grp]
                    s, e = ph["source_frames"]
                    events.append((s, e, oid, inter["role"], regs))
        events.sort(key=lambda row: (row[0], row[1], row[2]))
        for idx, (s, e, oid, role, regs) in enumerate(events):
            cinfo = classify_mocap_contact_provenance(
                has_label=pair_has_label.get((side, oid), False),
                upstream_contact_provenance=contact_provenance,
            )
            regions_map = {}
            is_load_bearing = role in AIRBORNE_ROLES
            for r in regs:
                hreg = HINT_REGION_FROM_SEMANTIC[r]
                regions_map[hreg] = {
                    "participation": "load_bearing" if is_load_bearing else "contact",
                    "evidence": cinfo["hint_evidence"],
                    "target": oid,
                }
            mode = "maintain" if is_load_bearing else "acquire"
            hand_phases_for_hints[side].append(
                {
                    "id": f"{side}_{oid}_{idx}",
                    "mode": mode,
                    "source_frames": [int(s), int(e)],
                    "regions": regions_map,
                    "evidence": f"{cinfo['summary_prefix']} on {oid} ({role}) over frames [{s}, {e}]",
                }
            )

    return entity_phases, initial_supports, hand_phases_for_hints


def _extract_declared_mocap_relations(
    clip_meta: Mapping[str, Any],
    scene_cfg_data: Mapping[str, Any] | None,
    valid_entity_ids: Sequence[str],
) -> list[dict[str, str]]:
    """Preserve optional Stage 1 authoring relations declared in clip/scene metadata without fabricating contact guesses."""
    allowed_entities = set(valid_entity_ids)
    allowed_fields = ("phase", "subject", "relation", "object", "evidence", "note")
    raw_sources: list[Any] = [clip_meta.get("relations")]
    if isinstance(scene_cfg_data, Mapping):
        raw_sources.append(scene_cfg_data.get("relations"))
        assumptions = scene_cfg_data.get("scene_assumptions")
        if isinstance(assumptions, Mapping):
            raw_sources.append(assumptions.get("relations"))

    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for block in raw_sources:
        if not isinstance(block, list):
            continue
        for item in block:
            if not isinstance(item, Mapping):
                continue
            subj = str(item.get("subject") or "").strip()
            obj_end = str(item.get("object") or item.get("target") or "").strip()
            if not subj or not obj_end or subj not in allowed_entities or obj_end not in allowed_entities:
                continue
            pred = str(item.get("relation") or item.get("kind") or "").strip()
            note = str(item.get("note") or "").strip()
            if not pred and not note:
                continue
            phase = str(item.get("phase") or "").strip()
            dedup = (subj, pred, obj_end, phase)
            if dedup in seen:
                continue
            seen.add(dedup)
            row: dict[str, str] = {"subject": subj, "object": obj_end}
            if pred:
                row["relation"] = pred
            for key in allowed_fields:
                if key in row:
                    continue
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    row[key] = val.strip()
            cleaned.append(row)
    return cleaned


def _run_default_retarget(
    prepared_dir: Path,
    fit_dir: Path,
    retarget_deployment_path: Path,
    retarget_dir: Path,
    deployment: Mapping[str, Any],
) -> None:
    """Invoke the calibrated Sharpa SDK retargeter (`pass1.retarget.sharpa`)."""
    hand_python = deployment.get("hand_python")
    hand_root = deployment.get("hand_root")
    if not hand_python or not hand_root:
        raise ValueError("Deployment requires 'hand_python' and 'hand_root' to run pass1.retarget.sharpa")
    cmd = [
        str(hand_python),
        "-B",
        "-m",
        "pass1.retarget.sharpa",
        "--input",
        str(prepared_dir),
        "--run",
        str(fit_dir),
        "--hand-root",
        str(hand_root),
        "--deployment",
        str(retarget_deployment_path),
        "--output",
        str(retarget_dir),
    ]
    env = dict(
        os.environ,
        PYTHONPATH=build_pass1_pythonpath(PIPELINE_ROOT, os.environ.get("PYTHONPATH")),
        PYTHONDONTWRITEBYTECODE="1",
    )
    completed = subprocess.run(cmd, cwd=str(PIPELINE_ROOT), env=env, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"pass1.retarget.sharpa failed (exit {completed.returncode}):\n"
            f"STDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-2000:]}"
        )


def build_mocap_frontend(
    clip_dir: str | Path,
    deployment_path: str | Path,
    out_dir: str | Path,
    *,
    scene_config: str | Path | None = None,
    object_meshes: Mapping[str, Any] | None = None,
    articulated_mechanisms: str | Sequence[Mapping[str, Any]] | None = None,
    ambiguous_mechanism_policy: str = "keep_free_with_receipt",
    support_height_m: float | None = None,
    image_size_wh: tuple[int, int] = DEFAULT_IMAGE_SIZE_WH,
    retarget_fn: Callable[[Path, Path, Path, Path], None] | None = None,
    render_video_fn: Callable[..., dict[str, Any]] | None = None,
    prefer_mujoco_render: bool = True,
    validate_manifest: bool = True,
    real_rgb_config: Mapping[str, Any] | None = None,
    source_up_axis: str = "auto",
) -> dict[str, Any]:
    """Convert a verified canonical mocap clip into a SHA-256-bound Stage 1 FRONTEND_MANIFEST.json directory."""
    started = time.monotonic()
    cdir = Path(clip_dir).resolve()
    dep_path = Path(deployment_path).resolve()
    out = Path(out_dir).resolve()
    if out.exists():
        raise FileExistsError(f"Mocap frontend output directory already exists: {out}")

    # 1. Load & verify canonical clip and enforce non-EgoDex provenance.
    clip_meta, clip_arrays = load_clip(cdir)
    assert_not_egodex(clip_meta)
    if real_rgb_config is not None:
        if not isinstance(real_rgb_config, Mapping):
            raise ValueError(f"real_rgb_config must be a mapping or None, got {type(real_rgb_config).__name__}")
        if real_rgb_config.get("T_world_from_calib") is not None:
            raise ValueError(
                "real_rgb_config['T_world_from_calib'] is not allowed in build_mocap_frontend because "
                "mocap_frontend composes T_zshift @ T_up_align @ T_world_source automatically; "
                "specify calibration alignment via clip_meta.source.T_world_source and vertical axis via source_up_axis."
            )

    raw_T_ws = (
        (clip_meta.get("source") or {}).get("T_world_source")
        if isinstance(clip_meta.get("source"), Mapping)
        else None
    )
    T_ws = (
        validate_rigid_se3_transform(raw_T_ws, label="clip_meta.source.T_world_source")
        if raw_T_ws is not None
        else np.eye(4, dtype=np.float64)
    )

    # Resolve canonical world-up (+Z) alignment BEFORE deriving support height, worktop slab, or phases.
    raw_up_req = source_up_axis
    if raw_up_req == "auto" and isinstance(real_rgb_config, Mapping) and real_rgb_config.get("source_up_axis") is not None:
        raw_up_req = real_rgb_config.get("source_up_axis")
    if raw_up_req == "auto" and clip_meta.get("source_up_axis") is not None:
        raw_up_req = clip_meta.get("source_up_axis")
    up_axis_req = normalize_up_axis_spec(raw_up_req, allow_auto=True)

    probed_real_cals: dict[str, Any] | None = None
    preloaded_real_rgb_ctx: dict[str, Any] | None = None
    if real_rgb_config is not None:
        probed_real_cals, preloaded_real_rgb_ctx = probe_real_rgb_calibrations(
            real_rgb_config,
            clip_meta=clip_meta,
            clip_arrays=clip_arrays,
            T_world_from_calib=T_ws,
        )

    up_inference_diag: dict[str, Any] | None = None
    if up_axis_req != "auto":
        resolved_up_axis = up_axis_req
        up_resolution_basis = "explicit_source_up_axis"
    else:
        labeled_up = up_axis_from_coordinate_frame_label(clip_meta.get("coordinate_frame"))
        if labeled_up is not None:
            resolved_up_axis = labeled_up
            up_resolution_basis = "clip_coordinate_frame_label"
        elif probed_real_cals:
            cams_for_infer = {vid: cal.T_world_camera_samples() for vid, cal in probed_real_cals.items()}
            roles_for_infer = {vid: cal.role for vid, cal in probed_real_cals.items()}
            up_inference_diag = infer_world_up_axis_from_cameras(cams_for_infer, roles_by_view=roles_for_infer)
            resolved_up_axis = str(up_inference_diag["resolved_up_axis"])
            up_resolution_basis = str(up_inference_diag["resolution_basis"])
        else:
            resolved_up_axis = "+z"
            up_resolution_basis = "default_z_up"

    T_up_align = transform_to_z_up(resolved_up_axis)
    applied_up_rotation = not is_identity_transform(T_up_align)

    deployment = read_json(dep_path)
    fe_dep = frontend_deployment(deployment)
    retarget_scene = fe_dep.get("retarget_scene")
    if not isinstance(retarget_scene, Mapping) or "robots_by_hand" not in retarget_scene:
        raise ValueError("Deployment must provide backend.scene_adapter.robots_by_hand (retarget_scene)")

    sides = list(clip_meta["hands"])
    object_ids = [_validate_entity_id(name) for name in clip_meta.get("objects", ())]
    worktop_id = _choose_worktop_entity_id(object_ids)

    timestamps_raw = np.asarray(clip_arrays["timestamps"], dtype=np.float64)
    n_frames = len(timestamps_raw)
    if n_frames < 3:
        raise ValueError(f"Pass 1 scene adapter requires >= 3 frames (got {n_frames})")
    pts_s = timestamps_raw - float(timestamps_raw[0])
    dt = np.diff(pts_s)
    if not np.isfinite(pts_s).all() or np.any(dt <= 0.0):
        raise ValueError("Clip timestamps must be finite and strictly increasing")
    raw_fps = 1.0 / float(np.median(dt))
    fps = float(round(raw_fps)) if abs(raw_fps - round(raw_fps)) < 1e-3 else raw_fps
    frames = np.arange(n_frames, dtype=np.int64)

    # 2. Optional scene config + object mesh resolution & metric export.
    resolved_scene_cfg = discover_scene_config(cdir, scene_config)
    scene_cfg_data = read_json(resolved_scene_cfg) if resolved_scene_cfg is not None else None
    mesh_sources = resolve_mocap_meshes(
        cdir,
        clip_meta,
        scene_config_data=scene_cfg_data,
        object_meshes=object_meshes,
    )

    out.mkdir(parents=True, exist_ok=False)
    assets_dir = out / "joint/assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    staged_mesh_paths: dict[str, Path] = {}
    object_vertices: dict[str, np.ndarray] = {}
    object_faces: dict[str, np.ndarray] = {}
    object_faces_count: dict[str, int] = {}
    object_appearances: dict[str, list[dict[str, str]]] = {}
    object_mesh_provenance: dict[str, dict[str, Any]] = {}
    object_masses: dict[str, float] = {}

    for oid in object_ids:
        msrc = mesh_sources[oid]
        dest_obj = assets_dir / f"{oid}.obj"
        if msrc["source_kind"] == "clip_asset_archive":
            with zipfile.ZipFile(msrc["source_path"]) as zf:
                raw_bytes = zf.read(msrc["archive_entry"])
            with tempfile.TemporaryDirectory(dir=out) as tmp_dir:
                tmp_obj = Path(tmp_dir) / f"{oid}_raw.obj"
                tmp_obj.write_bytes(raw_bytes)
                appearance = _write_scaled_obj_file(tmp_obj, dest_obj, float(msrc["scale_to_m"]))
        else:
            appearance = _write_scaled_obj_file(msrc["source_path"], dest_obj, float(msrc["scale_to_m"]))

        stats = inspect_obj_mesh(dest_obj, scale_to_m=1.0)
        verts, faces = _parse_obj_vertices_faces(dest_obj.read_text(encoding="utf-8", errors="replace"))
        staged_mesh_paths[oid] = dest_obj.resolve()
        object_vertices[oid] = verts
        object_faces[oid] = faces
        object_faces_count[oid] = int(len(faces))
        object_appearances[oid] = appearance
        if msrc.get("mass_kg") is not None:
            object_masses[oid] = float(msrc["mass_kg"])
        object_mesh_provenance[oid] = {
            "source_kind": msrc["source_kind"],
            "source_path": str(msrc["source_path"]),
            "archive_entry": msrc.get("archive_entry"),
            "scale_to_m_applied": float(msrc["scale_to_m"]),
            "exported_mesh_sha256": stats["sha256"],
            "vertices": stats["vertices"],
            "faces": stats["faces"],
            "extents_m": stats["extents_m"],
            "watertight": stats["watertight"],
        }

    # 3. Extract object & hand tracks, align world +Z vertical up, derive support height, shift Z -> 0!
    raw_obj_poses = np.asarray(clip_arrays["object_pose"], dtype=np.float64)  # (N, M, 4, 4)
    raw_obj_valid = (
        np.asarray(clip_arrays["object_valid"], dtype=bool)
        if "object_valid" in clip_arrays
        else np.ones((n_frames, len(object_ids)), dtype=bool)
    )
    clean_obj_poses = np.stack(
        [_fill_invalid_poses(raw_obj_poses[:, oi], raw_obj_valid[:, oi]) for oi in range(len(object_ids))],
        axis=1,
    )
    hand_kp_21_world = np.asarray(clip_arrays["keypoints"], dtype=np.float64).copy()  # (N, H, 21, 3)

    if applied_up_rotation:
        if isinstance(scene_cfg_data, Mapping):
            sa_cfg = scene_cfg_data.get("scene_assumptions")
            model_cfg = scene_cfg_data.get("model")
            cfg_up_raw = (
                sa_cfg.get("world_up_axis")
                if isinstance(sa_cfg, Mapping) and sa_cfg.get("world_up_axis") is not None
                else scene_cfg_data.get("world_up_axis")
            )
            cfg_up = normalize_up_axis_spec(cfg_up_raw, allow_auto=False) if cfg_up_raw is not None else None
            has_z_dependent_scene_cfg = bool(
                scene_cfg_data.get("reviewed_static_supports")
                or (isinstance(sa_cfg, Mapping) and sa_cfg.get("support_height_m") is not None)
                or (isinstance(model_cfg, Mapping) and isinstance(model_cfg.get("scene"), str) and model_cfg.get("scene").strip())
            )
            if has_z_dependent_scene_cfg and cfg_up != "+z":
                raise ValueError(
                    f"Non-identity world-up rotation ({resolved_up_axis} -> +z) conflicts with scene_config "
                    "reviewed_static_supports / support_height_m / model.scene authored without world_up_axis='+z'"
                )
        clean_obj_poses = apply_world_rigid_transform_to_poses(clean_obj_poses, T_up_align)
        hand_kp_21_world = apply_world_rigid_transform_to_points(hand_kp_21_world, T_up_align)

    clip_sa = clip_meta.get("scene_assumptions")
    clip_sa_up_raw = clip_sa.get("world_up_axis") if isinstance(clip_sa, Mapping) else None
    clip_sa_up = normalize_up_axis_spec(clip_sa_up_raw, allow_auto=False) if clip_sa_up_raw is not None else None
    ignore_clip_support_height = bool(applied_up_rotation and clip_sa_up != "+z")

    z_table, support_source = resolve_support_height_m(
        clean_obj_poses,
        object_vertices,
        object_ids,
        object_valid=raw_obj_valid,
        scene_config_data=scene_cfg_data,
        clip_meta=clip_meta,
        explicit_support_height_m=support_height_m,
        ignore_clip_support_height=ignore_clip_support_height,
    )
    z_shift = -float(z_table)

    # Shift all world poses & hand keypoints vertically by -z_table so support plane is strictly z = 0.
    shifted_obj_poses = clean_obj_poses.copy()
    shifted_obj_poses[:, :, 2, 3] += z_shift
    hand_kp_21_world[:, :, :, 2] += z_shift
    hands_valid_21 = np.asarray(clip_arrays["valid"], dtype=bool)  # (N, H, 21)
    hands_valid = hands_valid_21.all(axis=-1).T.copy()  # (H, N)
    hand_confidence = np.where(hands_valid, 1.0, 0.0).astype(np.float64)  # (H, N)

    # Optional 1-DoF articulated mechanism discovery ('auto') and folding: keeps all meshes/poses for
    # workspace & virtual rendering while mounting child links as `parts` on parent entities.
    raw_render_object_ids = list(object_ids)
    raw_render_obj_poses = shifted_obj_poses
    raw_contact_arr = np.asarray(clip_arrays["contact"], dtype=np.int8) if "contact" in clip_arrays else None
    obs_audit_record: dict[str, Any] | None = None
    auto_mech_report_record: dict[str, Any] | None = None
    mech_spec_record: dict[str, Any] | None = None
    ambiguous_mech_pairs: list[dict[str, Any]] = []
    if isinstance(articulated_mechanisms, str):
        if articulated_mechanisms.strip().lower() != "auto":
            raise ValueError(
                f"Unsupported articulated_mechanisms string {articulated_mechanisms!r}; expected 'auto'"
            )
        try:
            from pass1.scene_adapter.layer_a_discovery import run_layer_a_mechanism_discovery
        except ImportError:
            from scene_adapter.layer_a_discovery import run_layer_a_mechanism_discovery
        dep_sa = deployment.get("backend", deployment).get("scene_adapter", {})
        dep_phys = dep_sa.get("physics") if isinstance(dep_sa, Mapping) else {}
        meshes_map = {oid: (object_vertices[oid], object_faces[oid]) for oid in object_ids}
        layer_a = run_layer_a_mechanism_discovery(
            object_ids=object_ids,
            shifted_obj_poses=shifted_obj_poses,
            meshes_by_obj=meshes_map,
            timestamps=pts_s,
            z_table_m=0.0,
            explicit_masses_kg=object_masses,
            physics_cfg=dep_phys,
            contact=raw_contact_arr,
            hand_keypoints_21=hand_kp_21_world,
            object_valid=raw_obj_valid,
            ambiguous_mechanism_policy=ambiguous_mechanism_policy,
            artifact_dir=out / "inputs",
        )
        obs_audit_record = _file_record(layer_a["artifact_paths"]["track_observability_audit"])
        auto_mech_report_record = _file_record(layer_a["artifact_paths"]["auto_mechanism_report"])
        mech_spec_record = _file_record(layer_a["artifact_paths"]["mechanism_spec"])
        ambiguous_mech_pairs = list(layer_a["ambiguous_pairs"])
        eff_articulated_decls = list(layer_a["mechanism_specs"])
    else:
        eff_articulated_decls = (
            list(articulated_mechanisms)
            if articulated_mechanisms is not None
            else list(clip_meta.get("articulated_mechanisms") or ())
        )
    articulated_folded: dict[str, Any] | None = None
    articulated_artifact_files: dict[str, dict[str, Any]] = {}
    if eff_articulated_decls:
        try:
            from pass1.frontend.articulated_mocap import (
                fold_articulated_mocap_objects,
                save_articulated_frontend_artifacts,
            )
            from pass1.scene_adapter.auto_mechanism_discovery import seed_missing_parent_masses
        except ImportError:
            from frontend.articulated_mocap import (
                fold_articulated_mocap_objects,
                save_articulated_frontend_artifacts,
            )
            from scene_adapter.auto_mechanism_discovery import seed_missing_parent_masses

        dep_sa_fold = deployment.get("backend", deployment).get("scene_adapter", {})
        seed_missing_parent_masses(
            eff_articulated_decls,
            object_masses,
            object_vertices=object_vertices,
            object_faces=object_faces,
            physics_cfg=dep_sa_fold.get("physics") if isinstance(dep_sa_fold, Mapping) else None,
        )
        articulated_folded = fold_articulated_mocap_objects(
            object_ids=object_ids,
            shifted_obj_poses=shifted_obj_poses,
            raw_obj_valid=raw_obj_valid,
            staged_mesh_paths=staged_mesh_paths,
            object_vertices=object_vertices,
            object_faces=object_faces,
            object_masses=object_masses,
            contact_arr=raw_contact_arr,
            declarations=eff_articulated_decls,
        )
        object_ids = list(articulated_folded["top_object_ids"])
        shifted_obj_poses = articulated_folded["top_obj_poses"]
        raw_obj_valid = articulated_folded["top_obj_valid"]
        object_masses = dict(articulated_folded["parent_total_masses"])
        contact_arr = articulated_folded["merged_contact"]
        articulated_artifact_files = save_articulated_frontend_artifacts(out, articulated_folded)
    else:
        contact_arr = raw_contact_arr

    records = (scene_cfg_data or {}).get("reviewed_static_supports", [])
    if records and scene_config is None:
        raise ValueError("Reviewed static geometry requires an explicit scene_config")
    reviews = _support_reviews(records, object_ids=object_ids, worktop_id=worktop_id,
                               clip_sha=sha(cdir / "clip.json"), z_shift=z_shift, n_frames=n_frames,
                               archive=assets_dir)
    all_entity_ids = [*object_ids, *reviews, worktop_id]
    mesh_source = "mocap_and_reviewed_environment" if reviews else MESH_SOURCE
    review_artifacts = {}
    for (name, review), entry in zip(reviews.items(), records, strict=True):
        target = assets_dir / f"{name}.obj"
        shutil.copyfile(checked(entry["mesh"]), target)
        stats = inspect_obj_mesh(target, scale_to_m=1.0)
        if stats["sha256"] != review["mesh_sha256"] or not stats["watertight"]:
            raise ValueError(f"{name}: expected the reviewed, watertight metric mesh")
        verts, faces = _parse_obj_vertices_faces(target.read_text())
        staged_mesh_paths[name] = target
        object_vertices[name] = verts
        object_faces_count[name] = len(faces)
        object_appearances[name] = []
        review_path = assets_dir / f"{name}.review.json"
        shutil.copyfile(checked(entry["review"]), review_path)
        record = _file_record(review_path)
        if record["sha256"] != entry["review"]["sha256"]:
            raise ValueError(f"{name}: support review changed during intake")
        review_artifacts[f"support_review_{name}"] = record
    static_poses = np.asarray([row["T_world_object"] for row in reviews.values()] + [np.eye(4)], dtype=float)
    static_tracks = np.broadcast_to(static_poses, (n_frames, len(static_poses), 4, 4))
    scene_tracks = np.concatenate([shifted_obj_poses, static_tracks], axis=1)

    # Compute workspace bounds in shifted world coordinates for worktop slab & virtual camera.
    workspace_pts_list: list[np.ndarray] = [hand_kp_21_world.reshape(-1, 3)]
    render_entity_ids = [*raw_render_object_ids, *reviews]
    render_tracks_list = [raw_render_obj_poses]
    if reviews:
        rev_poses = np.asarray([row["T_world_object"] for row in reviews.values()], dtype=float)
        render_tracks_list.append(np.broadcast_to(rev_poses, (n_frames, len(reviews), 4, 4)))
    render_tracks = np.concatenate(render_tracks_list, axis=1)
    for oi, oid in enumerate(render_entity_ids):
        v = object_vertices[oid]
        lo, hi = v.min(axis=0), v.max(axis=0)
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        poses_oi = render_tracks[:, oi]
        posed_corners = np.einsum("tij,cj->tci", poses_oi[:, :3, :3], corners) + poses_oi[:, None, :3, 3]
        workspace_pts_list.append(posed_corners.reshape(-1, 3))
    workspace_pts = np.concatenate(workspace_pts_list, axis=0)
    xy_min = workspace_pts[:, :2].min(axis=0) - 0.25
    xy_max = workspace_pts[:, :2].max(axis=0) + 0.25

    worktop_obj = assets_dir / f"{worktop_id}.obj"
    _write_worktop_obj(worktop_obj, xy_min, xy_max)
    staged_mesh_paths[worktop_id] = worktop_obj.resolve()
    worktop_verts, worktop_faces = _parse_obj_vertices_faces(worktop_obj.read_text(encoding="utf-8"))
    object_vertices[worktop_id] = worktop_verts
    object_faces_count[worktop_id] = int(len(worktop_faces))
    object_appearances[worktop_id] = []

    # 4. Fixed virtual pinhole camera & synchronized source/video.mp4 rendering
    #    (or opt-in real RGB single-camera primary binding with independent aux view sidecars).
    T_wc_single, K_virt = compute_virtual_camera(workspace_pts, hand_kp_21_world, image_size_wh=image_size_wh)
    bound_T_world_camera = np.repeat(T_wc_single[None, :, :], n_frames, axis=0)  # (N, 4, 4)
    bound_K = K_virt.copy()
    bound_cam_wh = (int(image_size_wh[0]), int(image_size_wh[1]))
    camera_binding_source = "mocap_virtual_camera"
    bound_primary_view_id: str | None = None
    bound_undistorted = False
    bound_composite_mode: str | None = None
    aux_artifact_files: dict[str, dict[str, Any]] = {}
    multiview_preview_record: dict[str, Any] | None = None

    video_path = out / "source/video.mp4"
    video_kwargs = dict(
        T_world_camera=T_wc_single,
        K=K_virt,
        image_size_wh=image_size_wh,
        fps=fps,
        object_ids=render_entity_ids,
        object_poses=render_tracks,
        object_mesh_paths=staged_mesh_paths,
        object_vertices=object_vertices,
        hand_sides=sides,
        hand_keypoints_world=hand_kp_21_world,
        timestamps=pts_s,
        worktop_xy=((float(xy_min[0]), float(xy_min[1])), (float(xy_max[0]), float(xy_max[1]))),
        prefer_mujoco=prefer_mujoco_render,
    )

    real_rgb_receipt: dict[str, Any] | None = None
    real_rgb_alignment_path: Path | None = None
    companion_video_path: Path | None = None
    companion_video_record: dict[str, Any] | None = None

    if real_rgb_config is None:
        if render_video_fn is not None:
            video_receipt = render_video_fn(video_path, **video_kwargs)
        else:
            video_receipt = render_virtual_source_video(video_path, **video_kwargs)
        video_sha = sha(video_path)
        video_capture_source = VIDEO_CAPTURE_SOURCE
        is_synthetic_video = True
        source_image_size_wh = bound_cam_wh
    else:
        if not isinstance(real_rgb_config, Mapping):
            raise ValueError(f"real_rgb_config must be a mapping or None, got {type(real_rgb_config).__name__}")
        keep_companion = bool(real_rgb_config.get("keep_synthetic_companion", True))
        if keep_companion:
            companion_video_path = out / "source/mocap_virtual_companion.mp4"
            if render_video_fn is not None:
                video_receipt = render_video_fn(companion_video_path, **video_kwargs)
            else:
                video_receipt = render_virtual_source_video(companion_video_path, **video_kwargs)
            companion_video_record = {
                **_file_record(companion_video_path),
                "renderer_backend": video_receipt.get("renderer_backend"),
                "encoder_backend": video_receipt.get("encoder_backend"),
                "image_size_wh": [int(image_size_wh[0]), int(image_size_wh[1])],
            }
        else:
            video_receipt = {}

        T_zshift = np.eye(4, dtype=np.float64)
        T_zshift[2, 3] = float(z_shift)
        T_world_from_calib = T_zshift @ T_up_align @ T_ws

        real_rgb_alignment_path = out / "source/REAL_RGB_ALIGNMENT.json"
        real_rgb_receipt = export_aligned_real_rgb(
            real_rgb_config,
            video_path,
            real_rgb_alignment_path,
            n_frames=int(n_frames),
            fps=float(fps),
            timestamps=pts_s,
            workspace_points_m=shifted_obj_poses,
            T_world_from_calib=T_world_from_calib,
            clip_meta=clip_meta,
            clip_arrays=clip_arrays,
            preloaded_context=preloaded_real_rgb_ctx,
        )
        video_sha = sha(video_path)
        video_capture_source = REAL_RGB_VIDEO_CAPTURE_SOURCE
        is_synthetic_video = False
        bound_composite_mode = str(real_rgb_receipt.get("composite_mode") or "single_camera")
        comp_wh = real_rgb_receipt["composite_video"]["image_size_wh"]
        source_image_size_wh = (int(comp_wh[0]), int(comp_wh[1]))

        primary_rt = real_rgb_receipt.get("_primary_camera_runtime")
        if bound_composite_mode == "single_camera":
            if not isinstance(primary_rt, Mapping):
                raise RuntimeError("single_camera real RGB export did not return primary camera binding")
            bound_T_world_camera = np.asarray(primary_rt["T_world_camera"], dtype=np.float64)
            bound_K = np.asarray(primary_rt["K"], dtype=np.float64)
            bound_cam_wh = (int(primary_rt["image_size_wh"][0]), int(primary_rt["image_size_wh"][1]))
            if bound_cam_wh != source_image_size_wh:
                raise RuntimeError(
                    f"Primary real camera resolution {bound_cam_wh} != exported video resolution {source_image_size_wh}"
                )
            if bound_T_world_camera.shape != (n_frames, 4, 4):
                raise RuntimeError(
                    f"Primary real camera pose track shape {bound_T_world_camera.shape} != {(n_frames, 4, 4)}"
                )
            camera_binding_source = "real_rgb_primary_camera"
            bound_primary_view_id = str(primary_rt["view_id"])
            bound_undistorted = bool(primary_rt.get("undistorted", False))
            aux_artifact_files = dict(primary_rt.get("aux_artifact_files") or {})
            multiview_preview_record = primary_rt.get("multiview_preview_record")
        else:
            camera_binding_source = "virtual_camera_legacy_grid_preview"
            bound_primary_view_id = real_rgb_receipt.get("primary_view_id")

    # Hard world-up preflight gate: never emit a scene whose bound camera is sideways or inverted vs +Z gravity.
    bound_camera_uprightness = verify_bound_camera_world_up(
        bound_T_world_camera,
        context_label=f"mocap_frontend:{camera_binding_source}"
        + (f":{bound_primary_view_id}" if bound_primary_view_id else ""),
    )
    grid_real_camera_uprightness: dict[str, Any] | None = None
    if real_rgb_config is not None and bound_composite_mode != "single_camera" and probed_real_cals:
        T_final_from_clip = np.eye(4, dtype=np.float64)
        T_final_from_clip[2, 3] = float(z_shift)
        T_final_from_clip = T_final_from_clip @ T_up_align
        allo_cals = {vid: cal for vid, cal in probed_real_cals.items() if str(cal.role).lower() == "allocentric"}
        cals_to_check = allo_cals if allo_cals else probed_real_cals
        grid_real_camera_uprightness = {
            vid: verify_bound_camera_world_up(
                cal.with_world_transform(T_final_from_clip).T_world_camera_samples(),
                context_label=f"mocap_frontend:real_rgb_grid_view:{vid}",
            )
            for vid, cal in sorted(cals_to_check.items())
        }
    world_up_alignment_doc: dict[str, Any] = {
        "requested_mode": up_axis_req,
        "resolved_up_axis": resolved_up_axis,
        "resolution_basis": up_resolution_basis,
        "applied_rotation": bool(applied_up_rotation),
        "T_zup_from_clip": T_up_align.tolist(),
        "bound_camera_uprightness": bound_camera_uprightness,
    }
    if grid_real_camera_uprightness is not None:
        world_up_alignment_doc["grid_real_camera_uprightness"] = grid_real_camera_uprightness
    if up_inference_diag is not None:
        world_up_alignment_doc["camera_inference_summary"] = {
            "evaluated_scope": up_inference_diag["evaluated_scope"],
            "evaluated_views": up_inference_diag["evaluated_views"],
            "raw_z_up_all_upright": up_inference_diag["z_up_check"]["all_upright"],
            "raw_z_up_min_up_dot": up_inference_diag["z_up_check"]["min_up_dot"],
            "raw_z_up_max_abs_right_dot": up_inference_diag["z_up_check"]["max_abs_right_dot"],
            "selected_axis_min_up_dot": up_inference_diag["selected_axis_check"]["min_up_dot"],
            "selected_axis_max_abs_right_dot": up_inference_diag["selected_axis_check"]["max_abs_right_dot"],
        }

    # 5. Deterministic phase & initial_support inference -> HINTS.json (validated by frontend/run.py!).
    upstream_contact_prov = clip_meta.get("contact_provenance")
    _, initial_supports, hand_phases_hints = infer_entity_phases_and_load_groups(
        reviewed_supports=reviews,
        object_ids=object_ids,
        object_poses=shifted_obj_poses,
        object_vertices=object_vertices,
        object_faces=object_faces,
        hand_sides=sides,
        hand_keypoints_21=hand_kp_21_world,
        timestamps=pts_s,
        worktop_id=worktop_id,
        contact=contact_arr,
        contact_provenance=upstream_contact_prov if isinstance(upstream_contact_prov, str) else None,
        articulated_children=(articulated_folded["child_tracks_by_parent"] if articulated_folded else None),
    )

    # Select primary manipulated object cleanly by largest total displacement (zero name hardcoding),
    # including articulated child link motion so an articulated assembly on a stationary base ranks above props.
    displacements: list[float] = []
    for oi, oid in enumerate(object_ids):
        d_val = float(np.linalg.norm(shifted_obj_poses[:, oi, :3, 3] - shifted_obj_poses[0, oi, :3, 3], axis=-1).max())
        if articulated_folded and oid in articulated_folded["child_tracks_by_parent"]:
            for ch in articulated_folded["child_tracks_by_parent"][oid]:
                cp = ch["poses"]
                c_disp = float(np.linalg.norm(cp[:, :3, 3] - cp[0, :3, 3], axis=-1).max())
                # Exact metric world-frame vertex travel across child bounding-box corners (pure meters, zero scale magic).
                c_verts = np.asarray(ch["vertices"], dtype=np.float64)
                lo_v, hi_v = c_verts.min(axis=0), c_verts.max(axis=0)
                corners = np.array(
                    [[x, y, z] for x in (lo_v[0], hi_v[0]) for y in (lo_v[1], hi_v[1]) for z in (lo_v[2], hi_v[2])],
                    dtype=np.float64,
                )
                w_corners = np.einsum("tij,cj->tci", cp[:, :3, :3], corners) + cp[:, None, :3, 3]
                c_vert_disp = float(np.linalg.norm(w_corners - w_corners[0:1], axis=-1).max())
                d_val = max(d_val, c_disp, c_vert_disp)
        displacements.append(d_val)
    primary_obj = object_ids[int(np.argmax(displacements))]

    scene_entities: dict[str, dict[str, Any]] = {}
    for oid in object_ids:
        entry: dict[str, Any] = {
            "kind": "free",
            "role": "manipulated" if oid == primary_obj else "workpiece",
            "initial_support": copy.deepcopy(initial_supports[oid]),
        }
        if oid in object_masses:
            entry["mass_kg"] = float(object_masses[oid])
        scene_entities[oid] = entry
    for name in reviews:
        scene_entities[name] = dict(kind="static", role="context", collision_representation="mesh",
                                    initial_support=dict(mode="static", support_entities=[]))
    scene_entities[worktop_id] = {
        "kind": "static",
        "role": "work_surface",
        "collision_representation": "support_plane",
        "initial_support": {"mode": "static", "support_entities": []},
    }

    cam_w_img, cam_h_img = int(bound_cam_wh[0]), int(bound_cam_wh[1])
    w_img, h_img = int(source_image_size_wh[0]), int(source_image_size_wh[1])
    T_wc_frame0 = bound_T_world_camera[0]

    def _clamp_uv(u: float, v: float) -> list[float]:
        return [float(np.clip(u, 1.0, w_img - 2.0)), float(np.clip(v, 1.0, h_img - 2.0))]

    recon_hands = []
    for hi, side in enumerate(sides):
        uv_h, _ = _project_points(hand_kp_21_world[0, hi], T_wc_frame0, bound_K)
        x0 = float(np.clip(uv_h[:, 0].min() - 12.0, 0.0, w_img - 4.0))
        y0 = float(np.clip(uv_h[:, 1].min() - 12.0, 0.0, h_img - 4.0))
        x1 = float(np.clip(uv_h[:, 0].max() + 12.0, x0 + 2.0, w_img - 1.0))
        y1 = float(np.clip(uv_h[:, 1].max() + 12.0, y0 + 2.0, h_img - 1.0))
        recon_hands.append(
            {
                "side": side,
                "frame": 0,
                "bbox_xyxy": [x0, y0, x1, y1],
                "visible_extent": "complete",
            }
        )

    recon_objects = []
    for oi, oid in enumerate(all_entity_ids[:-1]):
        center_w = scene_tracks[0, oi, :3, 3]
        uv_o, _ = _project_points(center_w[None, :], T_wc_frame0, bound_K)
        recon_objects.append(
            {
                "role": oid,
                "frame": 0,
                "points_uv": [_clamp_uv(float(uv_o[0, 0]), float(uv_o[0, 1]))],
                "point_labels": [1],
                "visible_extent": "complete",
                "evidence": "visible",
                "note": reviews[oid]["geometry_basis"] if oid in reviews else f"Mocap ground-truth entity {oid}",
            }
        )
    wt_center = np.array([[0.5 * (xy_min[0] + xy_max[0]), 0.5 * (xy_min[1] + xy_max[1]), 0.0]], dtype=np.float64)
    uv_wt, _ = _project_points(wt_center, T_wc_frame0, bound_K)
    recon_objects.append(
        {
            "role": worktop_id,
            "frame": 0,
            "points_uv": [_clamp_uv(float(uv_wt[0, 0]), float(uv_wt[0, 1]))],
            "point_labels": [1],
            "visible_extent": "complete",
            "evidence": "visible",
            "note": f"Mocap support plane ({support_source})",
        }
    )

    # Support polygon projected from 4 corners on z = 0.
    poly_3d = np.array(
        [
            [xy_min[0], xy_min[1], 0.0],
            [xy_max[0], xy_min[1], 0.0],
            [xy_max[0], xy_max[1], 0.0],
            [xy_min[0], xy_max[1], 0.0],
        ],
        dtype=np.float64,
    )
    poly_uv_raw, _ = _project_points(poly_3d, T_wc_frame0, bound_K)
    poly_uv = [_clamp_uv(float(u), float(v)) for u, v in poly_uv_raw]

    source_meta = {
        "video_sha256": video_sha,
        "frame_count": int(n_frames),
        "image_size_wh": [w_img, h_img],
        "fps": float(fps),
    }
    source_meta["source_id"] = source_id(source_meta)

    declared_relations = _extract_declared_mocap_relations(clip_meta, scene_cfg_data, all_entity_ids)

    hints_doc: dict[str, Any] = {
        "schema": "video_only_agent_hints_v1",
        "reconstruction": {
            "schema": "rgb_reconstruction_hints_v1",
            "source": copy.deepcopy(source_meta),
            "review": {
                "status": "reviewed",
                "reviewer": "optional_mocap_frontend",
            },
            "hands": recon_hands,
            "objects": recon_objects,
            "relations": declared_relations,
        },
        "scene_entities": scene_entities,
        "interaction": {
            "hand": sides[0],
            "hands": list(sides),
            "primary_object": primary_obj,
            "primary_target": worktop_id,
            "phases_by_hand": hand_phases_hints,
            "phases": copy.deepcopy(hand_phases_hints[sides[0]]),
        },
        "registration": {
            "objects": [
                {"id": eid, "static": eid not in object_ids, "resting_pose": "unknown"}
                for eid in all_entity_ids
            ],
            "support_plane": {
                "entity_id": worktop_id,
                "frame": 0,
                "polygon_uv": poly_uv,
                "evidence": "visible",
                "basis": "reviewed_rgb_polygon",
                "note": f"Mocap support plane at z=0 (shifted by {z_shift:.6f} m from {support_source})",
            },
            "relations": [],
        },
    }
    hints_errors = _validate_hints_contract(hints_doc, video=video_path)
    if hints_errors:
        raise ValueError("Generated mocap HINTS.json failed contract validation:\n" + "\n".join(hints_errors))

    hints_path = out / "inputs/HINTS.json"
    write_json(hints_path, hints_doc)
    retarget_dep_path = out / "inputs/DEPLOYMENT.json"
    write_json(retarget_dep_path, fe_dep)

    mocap_contact_path: Path | None = None
    if contact_arr is not None:
        mocap_contact_path = out / "inputs/MOCAP_CONTACT.npz"
        np.savez_compressed(
            mocap_contact_path,
            contact=contact_arr,
            hand_sides=np.asarray(sides),
            object_ids=np.asarray(object_ids),
            source_frame_id=frames,
        )

    # 6. Write timeline.npz, intrinsics.json, prepared/{INPUT.json, INPUT.npz}, fit/{RESULT.json, JOINT_SCENE.npz}, assets/ASSETS.json.
    timeline_path = out / "rgb/source_frames/timeline.npz"
    timeline_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(timeline_path, source_frame_id=frames, pts_s=pts_s)

    intrinsics_path = out / "camera/intrinsics.json"
    intrinsics_doc: dict[str, Any] = {
        "model": "PINHOLE",
        "image_width": cam_w_img,
        "image_height": cam_h_img,
        "camera_matrix": {"matrix_3x3": bound_K.tolist()},
        "distortion_coefficients": [],
        "camera_binding_source": camera_binding_source,
    }
    if bound_primary_view_id is not None:
        intrinsics_doc["primary_view_id"] = bound_primary_view_id
        intrinsics_doc["undistorted"] = bool(bound_undistorted)
    write_json(intrinsics_path, intrinsics_doc)

    # Expand 21-point keypoints into deployment's canonical_keypoint_indices layout (e.g., 25-joint Sharpa)
    # and transform into per-frame camera coordinates using T_world_camera[t] so
    # T_world_camera[t] @ root_camera[t] == root_world[t] holds strictly on every frame.
    expanded_world_by_hand: list[np.ndarray] = []
    expanded_cam_by_hand: list[np.ndarray] = []
    R_wc_all = bound_T_world_camera[:, :3, :3]  # (N, 3, 3)
    t_wc_all = bound_T_world_camera[:, :3, 3]   # (N, 3)
    for hi, side in enumerate(sides):
        robot_cfg = retarget_scene["robots_by_hand"][side]
        canon_indices = robot_cfg["canonical_keypoint_indices"]
        kp_w = expand_canonical_keypoints(hand_kp_21_world[:, hi], canon_indices)
        kp_c = np.einsum("tnj,tji->tni", kp_w - t_wc_all[:, None, :], R_wc_all)
        kp_w_check = np.einsum("tij,tnj->tni", R_wc_all, kp_c) + t_wc_all[:, None, :]
        if not np.allclose(kp_w_check, kp_w, atol=1e-8, rtol=0.0):
            raise RuntimeError(f"{side}: per-frame camera->world keypoint round-trip verification failed")
        expanded_world_by_hand.append(kp_w)
        expanded_cam_by_hand.append(kp_c)
    if len({arr.shape[1] for arr in expanded_world_by_hand}) != 1:
        raise ValueError("Participating hands have mismatched expanded keypoint counts in deployment")
    hands_joints_world = np.stack(expanded_world_by_hand, axis=0)  # (H, N, J, 3)
    hands_joints_camera = np.stack(expanded_cam_by_hand, axis=0)  # (H, N, J, 3)

    T_world_object = scene_tracks.transpose(1, 0, 2, 3)
    object_observed_mask = np.ones((len(all_entity_ids), n_frames), dtype=bool)
    object_observed_mask[:len(object_ids)] = raw_obj_valid.T
    for i, review in enumerate(reviews.values(), start=len(object_ids)):
        object_observed_mask[i] = np.isin(frames, review["reviewed_frames"])
    object_confidence = np.where(object_observed_mask, 1.0, 0.0).astype(np.float64)

    prepared_dir = out / "joint/prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    input_npz_path = prepared_dir / "INPUT.npz"
    np.savez_compressed(
        input_npz_path,
        frame_id=frames,
        hand_sides=np.asarray(sides),
        hands=hands_joints_camera,
        gravity_world=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        plane=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
        image_size_wh=np.array([cam_w_img, cam_h_img], dtype=np.int64),
        K=bound_K,
        photo_owned=np.empty((0, 8, 8), dtype=bool),
    )

    retarget_policy = copy.deepcopy(
        (deployment.get("joint_registration") or {}).get(
            "retarget_policy",
            {"interpolation_damping_s": 0.2, "confidence_gap_decay_s": 0.5},
        )
    )
    input_json_path = prepared_dir / "INPUT.json"
    prepared_doc = {
        "schema": "joint_rgb_prepared_v1",
        "source": copy.deepcopy(source_meta),
        "uses_egodex_labels": False,
        "input_source_mode": INPUT_SOURCE_MODE,
        "hand_side": sides[0],
        "hand_sides": list(sides),
        "retarget_policy": retarget_policy,
        "arrays_sha256": sha(input_npz_path),
        "fingerprints": {str(video_path.resolve()): video_sha},
        "objects": [
            {
                "id": eid,
                "mesh": str(staged_mesh_paths[eid]),
                "mesh_sha256": sha(staged_mesh_paths[eid]),
                "mesh_center": [0.0, 0.0, 0.0],
                "static": eid not in object_ids,
            }
            for eid in all_entity_ids
        ],
        "observations": [],
        "metric_scale_basis": "mocap_canonical_metres",
        "original_support_height_m": float(z_table),
        "world_z_shift_m": float(z_shift),
        "world_up_alignment": world_up_alignment_doc,
    }
    write_json(input_json_path, prepared_doc)

    fit_dir = out / "joint/fit"
    fit_dir.mkdir(parents=True, exist_ok=True)
    joint_scene_path = fit_dir / "JOINT_SCENE.npz"
    hands_correction_camera = np.zeros((len(sides), n_frames, 3), dtype=np.float64)
    joint_scene_payload = dict(
        source_frame_id=frames,
        pts_s=pts_s,
        T_world_camera=bound_T_world_camera,
        T_world_object=T_world_object,
        object_ids=np.asarray(all_entity_ids),
        object_scale=np.ones(len(all_entity_ids), dtype=np.float64),
        object_observed_mask=object_observed_mask,
        object_confidence=object_confidence,
        hand_sides=np.asarray(sides),
        hands_joints_world=hands_joints_world,
        hands_correction_camera=hands_correction_camera,
        hands_valid=hands_valid,
        hand_confidence=hand_confidence,
        hand_joints_world=hands_joints_world[0],
        hand_correction_camera=hands_correction_camera[0],
        hand_valid=hands_valid[0],
        common_gauge=np.eye(4, dtype=np.float64),
        camera_scale=np.array(1.0, dtype=np.float64),
        raw_q_accepted_mask=np.zeros(n_frames, dtype=bool),
    )
    if articulated_folded and articulated_folded["passive_joint_names"]:
        joint_scene_payload["passive_joint_names"] = np.asarray(articulated_folded["passive_joint_names"], dtype=str)
        joint_scene_payload["passive_joint_positions"] = np.ascontiguousarray(
            articulated_folded["passive_joint_positions"], dtype=np.float64
        )
    np.savez_compressed(joint_scene_path, **joint_scene_payload)

    joint_result_path = fit_dir / "RESULT.json"
    joint_result_doc = {
        "schema": "joint_rgb_registration_result_v1",
        "solver_success": True,
        "status": "mocap_with_reviewed_environment_bound" if reviews else "mocap_ground_truth_bound",
        "backend": INPUT_SOURCE_MODE,
        "reference_status": "model_fitted_review_required",
        "uses_egodex_labels": False,
        "input_source_mode": INPUT_SOURCE_MODE,
        "prepared_manifest_sha256": sha(input_json_path),
        "arrays_sha256": sha(joint_scene_path),
        "hand_sides": list(sides),
        "pending_relations": [],
        "metric_scale_verified": bool((clip_meta.get("source_checks") or {}).get("units_verified", False)),
        "optimizer_input_ready": False,
    }
    write_json(joint_result_path, joint_result_doc)

    assets_objects = []
    for eid in all_entity_ids:
        v = object_vertices[eid]
        mpath = staged_mesh_paths[eid]
        msha = sha(mpath)
        asset_entry: dict[str, Any] = {
            "id": eid,
            "path": str(mpath),
            "sha256": msha,
            "source_mesh_sha256": msha,
            "source_mesh_center": [0.0, 0.0, 0.0],
            "uniform_scale": 1.0,
            "bounds": [v.min(axis=0).tolist(), v.max(axis=0).tolist()],
            "faces": object_faces_count[eid],
            "vertices": int(len(v)),
            "appearance": object_appearances[eid],
            "object_frame": "reviewed_metric_frame" if eid in reviews else "mocap_metric_object_frame",
        }
        if articulated_folded and eid in articulated_folded["parts_by_parent"]:
            asset_entry["parts"] = copy.deepcopy(articulated_folded["parts_by_parent"][eid])
        assets_objects.append(asset_entry)
    assets_json_path = assets_dir / "ASSETS.json"
    write_json(
        assets_json_path,
        {
            "schema": "joint_rgb_scene_assets_v1",
            "source_video_sha256": video_sha,
            "joint_result_sha256": sha(joint_result_path),
            "objects": assets_objects,
            "units": "m",
            "metric_scale_verified": bool((clip_meta.get("source_checks") or {}).get("units_verified", False)),
            "topology_preserved": True,
            "physics_validated": False,
            "hand_scale_basis": "mocap_canonical_metres",
            "source_world_coordinates_required": False,
            "pending_relations": [],
            "mesh_source": mesh_source,
        },
    )

    # 7. Run existing calibrated Sharpa SDK retargeter (or injected test retargeter).
    retarget_dir = out / "joint/retarget"
    if retarget_fn is not None:
        retarget_fn(prepared_dir, fit_dir, retarget_dep_path, retarget_dir)
    else:
        _run_default_retarget(prepared_dir, fit_dir, retarget_dep_path, retarget_dir, deployment)

    retarget_binding_path = retarget_dir / "BINDING.json"
    retarget_binding = read_json(retarget_binding_path)
    if retarget_binding.get("hand_sides") != sides:
        raise ValueError(
            f"Retarget hand_sides {retarget_binding.get('hand_sides')!r} != clip hands {sides!r}"
        )

    # 8. Build reference banks via pass1.retarget.bank for canonical frontend parity.
    artifacts_map: dict[str, dict[str, Any]] = {
        "intrinsics": _file_record(intrinsics_path),
        "timeline": _file_record(timeline_path),
        "hints": _file_record(hints_path),
        "normalized_hints": _file_record(hints_path),
        "prepared_manifest": _file_record(input_json_path),
        "prepared_arrays": _file_record(input_npz_path),
        "joint_result": _file_record(joint_result_path),
        "joint_scene": _file_record(joint_scene_path),
        "assets": _file_record(assets_json_path),
        "sharpa_reference": _file_record(retarget_dir / "SHARPA_REFERENCE.npz"),
        "sharpa_binding": _file_record(retarget_binding_path),
    }
    artifacts_map.update(review_artifacts)
    artifacts_map.update(articulated_artifact_files)
    if real_rgb_alignment_path is not None:
        artifacts_map["real_rgb_alignment"] = _file_record(real_rgb_alignment_path)
    if companion_video_path is not None:
        artifacts_map["synthetic_companion_video"] = _file_record(companion_video_path)
    if multiview_preview_record is not None:
        artifacts_map["multiview_preview"] = {
            "path": multiview_preview_record["path"],
            "sha256": multiview_preview_record["sha256"],
            "bytes": multiview_preview_record["bytes"],
        }
    for aux_key, aux_rec in aux_artifact_files.items():
        artifacts_map[aux_key] = {
            "path": aux_rec["path"],
            "sha256": aux_rec["sha256"],
            "bytes": aux_rec["bytes"],
        }

    hands_summary: dict[str, dict[str, int]] = {}
    for side in sides:
        ref_file = retarget_dir / retarget_binding["hands"][side]["reference"]
        artifacts_map[f"hand_reference_{side}"] = _file_record(ref_file)
        with np.load(ref_file, allow_pickle=False) as h_npz:
            hands_summary[side] = {
                "solved_frames": int(np.asarray(h_npz["solved"], dtype=bool).sum()),
                "source_frames": int(len(h_npz["source_frame_id"])),
            }

    anchor = bank_object(hints_doc)
    banks_by_hand: dict[str, dict[str, dict[str, str]]] = {side: {} for side in sides}
    for side, name, suffix in reference_banks(hints_doc):
        hand_file = (
            retarget_dir / "SHARPA_REFERENCE.npz"
            if side == sides[0]
            else retarget_dir / retarget_binding["hands"][side]["reference"]
        )
        bank_dir = out / "joint" / ("bank" + suffix)
        write_bank(build_bank(fit_dir, hand_file, name), bank_dir)
        array_key, binding_key = f"reference_bank{suffix}", f"bank_binding{suffix}"
        artifacts_map[array_key] = _file_record(bank_dir / "REFERENCE_BANK.npz")
        artifacts_map[binding_key] = _file_record(bank_dir / "BINDING.json")
        if name == anchor and side == sides[0]:
            artifacts_map[f"reference_bank_{side}"] = artifacts_map[array_key]
            artifacts_map[f"bank_binding_{side}"] = artifacts_map[binding_key]
        banks_by_hand[side][name] = {"arrays": array_key, "binding": binding_key}

    # 9. Emit transparent, auditable FRONTEND_MANIFEST.json.
    has_any_contact_label = (
        contact_arr is not None
        and contact_arr.shape == (n_frames, len(sides), len(object_ids))
        and bool(np.any(contact_arr >= 0))
    )
    contact_valid_mask = (
        (contact_arr >= 0).all(axis=(1, 2))
        if has_any_contact_label
        else None
    )
    contact_info = classify_mocap_contact_provenance(
        has_label=has_any_contact_label,
        upstream_contact_provenance=upstream_contact_prov if isinstance(upstream_contact_prov, str) else None,
    )
    if is_synthetic_video:
        channel_provenance = build_channel_provenance(
            modality="mocap",
            total_frames=int(n_frames),
            fps=float(fps),
            object_valid_mask=raw_obj_valid.T,
            object_ids=object_ids,
            hands_valid_mask=hands_valid_21,
            hand_sides=sides,
            contact_has_label=has_any_contact_label,
            contact_valid_mask=contact_valid_mask,
            upstream_contact_provenance=upstream_contact_prov if isinstance(upstream_contact_prov, str) else None,
            support_surface_source=support_source,
            support_surface_details={
                "support_plane_source": support_source,
                "original_support_height_m": float(z_table),
                "world_z_shift_m": float(z_shift),
            },
            video_capture_source=VIDEO_CAPTURE_SOURCE,
            synthetic_render=True,
            renderer_backend=video_receipt.get("renderer_backend"),
            encoder_backend=video_receipt.get("encoder_backend"),
            virtual_camera_derived_from="workspace_trajectory_bounds",
        )
    else:
        assert real_rgb_receipt is not None
        eff_video_valid_mask = (
            real_rgb_receipt["primary_view_valid_mask"]
            if bound_composite_mode == "single_camera" and "primary_view_valid_mask" in real_rgb_receipt
            else real_rgb_receipt["all_views_valid_mask"]
        )
        channel_provenance = build_channel_provenance(
            modality="mocap",
            total_frames=int(n_frames),
            fps=float(fps),
            object_valid_mask=raw_obj_valid.T,
            object_ids=object_ids,
            hands_valid_mask=hands_valid_21,
            hand_sides=sides,
            contact_has_label=has_any_contact_label,
            contact_valid_mask=contact_valid_mask,
            upstream_contact_provenance=upstream_contact_prov if isinstance(upstream_contact_prov, str) else None,
            support_surface_source=support_source,
            support_surface_details={
                "support_plane_source": support_source,
                "original_support_height_m": float(z_table),
                "world_z_shift_m": float(z_shift),
            },
            video_capture_source=video_capture_source,
            synthetic_render=False,
            encoder_backend=real_rgb_receipt["composite_video"]["encoder_backend"],
            video_valid_mask=eff_video_valid_mask,
            real_rgb_views=real_rgb_receipt["provenance_view_descriptors"],
            frame_mapping_mode=real_rgb_receipt["frame_mapping_mode"],
            synthetic_companion_video=companion_video_record,
        )

    mocap_provenance: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "dataset": (clip_meta.get("source") or {}).get("dataset") or clip_meta.get("provenance") or "mocap",
        "provenance": clip_meta.get("provenance") or (clip_meta.get("source") or {}).get("dataset") or "mocap",
        "clip_id": clip_meta.get("clip_id"),
        "clip_dir": str(cdir),
        "clip_json_sha256": sha(cdir / "clip.json"),
        "trajectory_sha256": str(clip_meta["trajectory_sha256"]),
        "scene_config_path": str(resolved_scene_cfg) if resolved_scene_cfg is not None else None,
        "scene_config_sha256": sha(resolved_scene_cfg) if resolved_scene_cfg is not None else None,
        "mesh_source": mesh_source,
        "object_mesh_sources": object_mesh_provenance,
        "worktop_entity_id": worktop_id,
        "support_plane_source": support_source,
        "original_support_height_m": float(z_table),
        "world_z_shift_m": float(z_shift),
        "world_up_alignment": world_up_alignment_doc,
        "video_capture_source": video_capture_source,
        "synthetic_render": bool(is_synthetic_video),
        "camera_binding_source": camera_binding_source,
        "virtual_camera_derived_from": "workspace_trajectory_bounds",
        "virtual_video_renderer": video_receipt.get("renderer_backend"),
        "virtual_video_encoder": video_receipt.get("encoder_backend"),
        "mocap_contact_npz": _file_record(mocap_contact_path) if mocap_contact_path is not None else None,
        "contact_provenance": contact_info["channel_source"],
        "upstream_contact_provenance": contact_info["upstream_contact_provenance"],
        "retarget_backend": "pass1.retarget.sharpa" if retarget_fn is None else "injected_retarget_fn",
    }
    if articulated_folded and articulated_artifact_files:
        mocap_provenance["articulated_mechanisms"] = copy.deepcopy(articulated_artifact_files["articulated_mechanisms"])
        mocap_provenance["passive_joint_names"] = list(articulated_folded["passive_joint_names"])
        mocap_provenance["articulated_records"] = copy.deepcopy(articulated_folded["records"])
    if auto_mech_report_record is not None:
        mocap_provenance["track_observability_audit"] = copy.deepcopy(obs_audit_record)
        mocap_provenance["auto_mechanism_report"] = copy.deepcopy(auto_mech_report_record)
        mocap_provenance["mechanism_spec"] = copy.deepcopy(mech_spec_record)
        mocap_provenance["ambiguous_mechanism_pairs"] = copy.deepcopy(ambiguous_mech_pairs)
    if real_rgb_receipt is not None and real_rgb_alignment_path is not None:
        mocap_provenance["real_rgb_alignment"] = _file_record(real_rgb_alignment_path)
        mocap_provenance["real_rgb_views"] = real_rgb_receipt["provenance_view_descriptors"]
        mocap_provenance["frame_mapping_mode"] = real_rgb_receipt["frame_mapping_mode"]
        mocap_provenance["composite_mode"] = bound_composite_mode
        mocap_provenance["primary_view_id"] = bound_primary_view_id
        mocap_provenance["same_camera_contract_valid"] = bool(real_rgb_receipt.get("same_camera_contract_valid", False))
        mocap_provenance["aux_views"] = list(real_rgb_receipt.get("aux_views") or [])
        mocap_provenance["multiview_preview"] = multiview_preview_record
        mocap_provenance["synthetic_companion_video"] = companion_video_record

    objects_manifest = [
        {
            "id": eid,
            "mesh": _file_record(staged_mesh_paths[eid]),
            "mesh_source": ("reviewed_static_support" if eid in reviews else
                            MESH_SOURCE if eid in object_ids else "synthesized_worktop_plane"),
            "reference_static_assumption": eid not in object_ids,
            "physical_mobility": "not_set_by_frontend",
            "object_frame": "reviewed_metric_frame" if eid in reviews else "mocap_metric_object_frame",
            "topology_preserved": True,
        }
        for eid in all_entity_ids
    ]

    manifest_doc: dict[str, Any] = {
        "schema": FRONTEND_SCHEMA,
        "status": "conversion_complete",
        "conversion_complete": True,
        "uses_egodex_labels": False,
        "input_source_mode": INPUT_SOURCE_MODE,
        "mesh_source": mesh_source,
        "mocap_provenance": mocap_provenance,
        "channel_provenance": channel_provenance,
        "metric_scale_verified": bool((clip_meta.get("source_checks") or {}).get("units_verified", False)),
        "units": "m",
        "physics_validated": False,
        "physics_steps": 0,
        "quality_status": "review_required",
        "source": {
            **source_meta,
            "video": str(video_path.resolve()),
            "video_resolved": str(video_path.resolve()),
            "video_capture_source": video_capture_source,
            "synthetic_render": bool(is_synthetic_video),
            **(
                {
                    "real_rgb_alignment": _file_record(real_rgb_alignment_path),
                    "composite_mode": bound_composite_mode,
                    "primary_view_id": bound_primary_view_id,
                    "camera_binding_source": camera_binding_source,
                    "same_camera_contract_valid": bool(real_rgb_receipt.get("same_camera_contract_valid", False)),
                    **(
                        {"multiview_preview": multiview_preview_record}
                        if multiview_preview_record is not None
                        else {}
                    ),
                    **(
                        {"synthetic_companion_video": companion_video_record}
                        if companion_video_record is not None
                        else {}
                    ),
                }
                if real_rgb_receipt is not None and real_rgb_alignment_path is not None
                else {}
            ),
        },
        "deployment_sha256": sha(retarget_dep_path),
        "hints_sha256": sha(hints_path),
        "normalized_hints_sha256": sha(hints_path),
        "static_reference_assumption_is_not_physical_fixation": True,
        "current_stage": None,
        "scene_entities": scene_entities,
        "participating_hands": list(sides),
        "hand_side": sides[0],
        "hand_sides": list(sides),
        "artifacts": artifacts_map,
        "objects": objects_manifest,
        "timeline": {
            "frame_count": int(n_frames),
            "first_pts_s": float(pts_s[0]),
            "last_pts_s": float(pts_s[-1]),
            "retimed": False,
            "frame_ids": "mocap_canonical_order",
            "complete": True,
        },
        "reference_summary": {
            "solved_hand_frames": hands_summary[sides[0]]["solved_frames"],
            "source_frames": int(n_frames),
            "object_ids": list(all_entity_ids),
            "observed_object_frames": object_observed_mask.sum(axis=1).astype(int).tolist(),
            "hands": hands_summary,
            "bank_object_id": anchor,
            "bank_status": "created" if any(banks_by_hand.values()) else "skipped: no operated object",
            "banks_by_hand_and_object": banks_by_hand,
        },
        "assembly_notes": {
            "object_pose": "Mocap ground-truth world poses shifted vertically so support plane lies at z=0",
            "wrist_pose": "T_world_camera @ calibrated work-center-aligned SHARPA_REFERENCE.root_camera",
            "static": "A reference-fit assumption, never authorization to fix a body in the physical scene",
            "phases": "Derived deterministically from mocap contact & object-support geometry",
        },
        "stages": [
            {"stage": "mocap_intake", "status": "complete"},
            *(
                [
                    {
                        "stage": "virtual_camera_render",
                        "status": "complete",
                        "renderer": video_receipt.get("renderer_backend"),
                    }
                ]
                if (is_synthetic_video or companion_video_path is not None)
                else []
            ),
            *(
                [
                    {
                        "stage": "real_rgb_alignment",
                        "status": "complete",
                        "dataset_format": real_rgb_receipt["dataset_format"],
                        "selected_view_ids": real_rgb_receipt["selected_view_ids"],
                        "valid_frame_count": real_rgb_receipt["valid_frame_count"],
                        "missing_frame_count": real_rgb_receipt["missing_frame_count"],
                    }
                ]
                if real_rgb_receipt is not None
                else []
            ),
            {"stage": "joint_inputs_bind", "status": "complete"},
            {"stage": "sharpa_retarget", "status": "complete"},
            {"stage": "reference_banks", "status": "complete"},
            {"stage": "collect_artifacts", "status": "complete", "elapsed_s": time.monotonic() - started},
        ],
    }

    if reviews:
        manifest_doc["assembly_notes"]["object_pose"] = (
            "Tracked poses from shifted mocap. Additional environment poses from explicit static reviews."
        )
        manifest_doc["assembly_notes"]["reviewed_static_supports"] = {
            name: {"review": review_artifacts[f"support_review_{name}"], "static_basis": row["static_basis"],
                   "geometry_basis": row["geometry_basis"], "support_intervals": row["support_intervals"]}
            for name, row in reviews.items()
        }
    manifest_path = out / "FRONTEND_MANIFEST.json"
    write_json(manifest_path, manifest_doc)

    # Self-verify against scene_adapter/frontend.py contract immediately!
    if validate_manifest:
        from scene_adapter.frontend import build_input_manifest

        build_input_manifest(manifest_path, dep_path, hints_path)

    result_payload: dict[str, Any] = {
        "frontend_dir": str(out),
        "frontend_manifest": str(manifest_path),
        "frontend_manifest_sha256": sha(manifest_path),
        "hints": str(hints_path),
        "hints_sha256": sha(hints_path),
        "source_video": str(video_path.resolve()),
        "source_video_sha256": video_sha,
        "input_source_mode": INPUT_SOURCE_MODE,
        "mocap_provenance": mocap_provenance,
        "manifest": manifest_doc,
    }
    if real_rgb_alignment_path is not None and real_rgb_receipt is not None:
        result_payload["real_rgb_alignment"] = str(real_rgb_alignment_path.resolve())
        result_payload["composite_mode"] = bound_composite_mode
        result_payload["primary_view_id"] = bound_primary_view_id
        result_payload["same_camera_contract_valid"] = bool(real_rgb_receipt.get("same_camera_contract_valid", False))
        result_payload["aux_views"] = list(real_rgb_receipt.get("aux_views") or [])
        result_payload["multiview_preview"] = (
            multiview_preview_record["path"] if multiview_preview_record is not None else None
        )
        result_payload["synthetic_companion_video"] = (
            str(companion_video_path.resolve()) if companion_video_path is not None else None
        )
    return result_payload


def build_mocap_semantic_spec_and_state(
    frontend_manifest_path: str | Path,
    deployment_path: str | Path,
    output_dir: str | Path,
    *,
    clip_dir: str | Path | None = None,
    authoring_edits: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic zero-LLM Stage 2 builder emitting VIDEO_SEMANTIC_SPEC.json + AUTHORING_STATE.json."""
    fm_path = Path(frontend_manifest_path).resolve()
    dep_path = Path(deployment_path).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    front = read_json(fm_path)
    if front.get("schema") != FRONTEND_SCHEMA or front.get("status") != "conversion_complete":
        raise ValueError("build_mocap_semantic_spec_and_state requires a completed FRONTEND_MANIFEST.json")
    if front.get("uses_egodex_labels") is not False:
        raise ValueError("Frontend manifest must declare uses_egodex_labels=False")

    dep = read_json(dep_path)
    retarget_scene = frontend_deployment(dep)["retarget_scene"]
    hints = read_json(checked(front["artifacts"]["hints"]))
    assets = read_json(checked(front["artifacts"]["assets"]))
    assets_by_id = {row["id"]: row for row in assets["objects"]}

    with np.load(checked(front["artifacts"]["joint_scene"]), allow_pickle=False) as fit:
        frames = np.asarray(fit["source_frame_id"], dtype=int)
        times = np.asarray(fit["pts_s"], dtype=np.float64)
        times = times - float(times[0])
        hand_sides = [str(s) for s in fit["hand_sides"].tolist()]
        all_obj_ids = [str(o) for o in fit["object_ids"].tolist()]
        T_world_object = np.asarray(fit["T_world_object"], dtype=np.float64)
        hands_joints_world = np.asarray(fit["hands_joints_world"], dtype=np.float64)

    scene_entities = front["scene_entities"]
    free_entity_ids = [oid for oid in all_obj_ids if oid in scene_entities and scene_entities[oid]["kind"] == "free"]
    if not free_entity_ids:
        raise ValueError("No free dynamic entities found in frontend manifest")

    worktop_id = (
        ((hints.get("registration") or {}).get("support_plane") or {}).get("entity_id")
        or next(
            (eid for eid, spec in scene_entities.items() if spec.get("kind") == "static"),
            "worktop",
        )
    )

    # Extract canonical 21-point hand keypoints (N, H, 21, 3) via deployment's canonical_keypoint_indices.
    kp21_list = []
    for hi, side in enumerate(hand_sides):
        indices = np.asarray(retarget_scene["robots_by_hand"][side]["canonical_keypoint_indices"], dtype=int)
        kp21_list.append(hands_joints_world[hi][:, indices, :])
    hand_kp_21 = np.stack(kp21_list, axis=1)  # (N, H, 21, 3)

    # Gather object poses (N, M_free, 4, 4) and metric mesh vertices.
    obj_poses_free = np.stack(
        [T_world_object[all_obj_ids.index(oid)] for oid in free_entity_ids],
        axis=1,
    )
    obj_vertices: dict[str, np.ndarray] = {}
    obj_faces: dict[str, np.ndarray] = {}
    for oid in free_entity_ids:
        mpath = checked({"path": assets_by_id[oid]["path"], "sha256": assets_by_id[oid]["sha256"]})
        verts, faces = _parse_obj_vertices_faces(mpath.read_text(encoding="utf-8", errors="replace"))
        obj_vertices[oid] = verts
        obj_faces[oid] = faces

    # Load optional clip contact array if bound in mocap_provenance or clip_dir.
    contact_arr: np.ndarray | None = None
    prov = front.get("mocap_provenance") if isinstance(front.get("mocap_provenance"), Mapping) else {}
    upstream_contact_prov = prov.get("upstream_contact_provenance")
    contact_rec = prov.get("mocap_contact_npz")
    if isinstance(contact_rec, Mapping) and contact_rec.get("path"):
        cpath = checked(contact_rec)
        with np.load(cpath, allow_pickle=False) as cnpz:
            raw_c = np.asarray(cnpz["contact"], dtype=np.int8)
            c_hands = [str(s) for s in cnpz["hand_sides"].tolist()]
            c_objs = [str(o) for o in cnpz["object_ids"].tolist()]
            if c_hands == hand_sides and c_objs == free_entity_ids and raw_c.shape[0] == len(frames):
                contact_arr = raw_c
    elif clip_dir is not None:
        cmeta, carrays = load_clip(Path(clip_dir).resolve())
        if upstream_contact_prov is None:
            upstream_contact_prov = cmeta.get("contact_provenance")
        if (
            "contact" in carrays
            and list(cmeta["hands"]) == hand_sides
            and list(cmeta.get("objects", ())) == free_entity_ids
            and carrays["contact"].shape[0] == len(frames)
        ):
            contact_arr = np.asarray(carrays["contact"], dtype=np.int8)

    records = [{"mesh": obj["mesh"], "review": front["artifacts"][f"support_review_{obj['id']}"]}
               for obj in front.get("objects", ()) if obj.get("mesh_source") == "reviewed_static_support"]
    reviews = _support_reviews(records, object_ids=free_entity_ids, worktop_id=worktop_id,
                               clip_sha=prov.get("clip_json_sha256"), z_shift=prov.get("world_z_shift_m"),
                               n_frames=len(frames))
    for name, review in reviews.items():
        if (scene_entities[name]["kind"] != "static"
                or front["assembly_notes"]["reviewed_static_supports"][name]["review"] != front["artifacts"][f"support_review_{name}"]
                or assets_by_id[name]["sha256"] != review["mesh_sha256"]
                or not np.all(T_world_object[all_obj_ids.index(name)] == review["T_world_object"])):
            raise ValueError(f"{name}: reviewed support differs from the bound scene")
    if set(reviews) != set(front.get("assembly_notes", {}).get("reviewed_static_supports", {})):
        raise ValueError("Reviewed static support missing from the bound scene")
    articulated_children_s2 = None
    art_rec = prov.get("articulated_mechanisms") if isinstance(prov, Mapping) else None
    if not (isinstance(art_rec, Mapping) and art_rec.get("path")):
        rprov = front.get("recon_provenance") if isinstance(front.get("recon_provenance"), Mapping) else {}
        art_rec = rprov.get("articulated_mechanisms") if isinstance(rprov, Mapping) else None
    if isinstance(art_rec, Mapping) and art_rec.get("path"):
        try:
            from pass1.frontend.articulated_mocap import load_articulated_children_for_stage2
        except ImportError:
            from frontend.articulated_mocap import load_articulated_children_for_stage2

        articulated_children_s2 = load_articulated_children_for_stage2(
            art_rec,
            parse_obj_fn=_parse_obj_vertices_faces,
            checked_fn=checked,
            read_json_fn=read_json,
        )
    from harness.pass1_loader import resolve_hand_reference_provenance

    hand_3d_gt_available = bool(resolve_hand_reference_provenance(manifest=front)["hand_3d_gt_available"])
    entity_phases, _, _ = infer_entity_phases_and_load_groups(
        reviewed_supports=reviews,
        object_ids=free_entity_ids,
        object_poses=obj_poses_free,
        object_vertices=obj_vertices,
        object_faces=obj_faces,
        hand_sides=hand_sides,
        hand_keypoints_21=hand_kp_21,
        timestamps=times,
        worktop_id=worktop_id,
        contact=contact_arr,
        contact_provenance=upstream_contact_prov if isinstance(upstream_contact_prov, str) else None,
        enforce_ballistic_physics=True,
        repair_unphysical_ballistic=not hand_3d_gt_available,
        weak_hand_prior=not hand_3d_gt_available,
        articulated_children=articulated_children_s2,
    )

    # Build reviewed_frames covering every phase boundary plus evenly spaced interior checkpoints.
    reviewed_set = {int(frames[0]), int(frames[-1])}
    for row in entity_phases.values():
        for ph in row["phases"]:
            reviewed_set.add(int(ph["source_frames"][0]))
            reviewed_set.add(int(ph["source_frames"][1]))
    stride = max(1, len(frames) // 16)
    for f in frames[::stride]:
        reviewed_set.add(int(f))
    reviewed_frames = sorted(reviewed_set)

    fm_sha = sha(fm_path)
    video_sha = str(front["source"]["video_sha256"])
    semantic_doc = {
        "schema": SEMANTIC_SCHEMA,
        "frontend_manifest_sha256": fm_sha,
        "source_video_sha256": video_sha,
        "reviewed_frames": reviewed_frames,
        "entities": entity_phases,
    }
    # Strictly validate against protected phase_interactions.validate before writing!
    validate_semantic(
        semantic_doc,
        frontend_sha256=fm_sha,
        video_sha256=video_sha,
        frames=frames.tolist(),
        entities=scene_entities,
        hands=hand_sides,
        observed_frames=set(reviewed_frames),
    )

    scope = {
        "frontend": fm_sha,
        "source": video_sha,
        "deployment": sha(dep_path),
    }
    state = initial_state(scope)
    state["spec"]["semantic_spec"]["entities"] = copy.deepcopy(entity_phases)
    if isinstance(authoring_edits, Mapping):
        for channel in ("mesh_edits", "object_edits", "hand_edits"):
            if channel in authoring_edits and authoring_edits[channel]:
                state["spec"][channel] = copy.deepcopy(authoring_edits[channel])
    validate_spec(state["spec"], entities=list(scene_entities), hands=hand_sides)

    semantic_path = out / "VIDEO_SEMANTIC_SPEC.json"
    state_path = out / "AUTHORING_STATE.json"
    write_json(semantic_path, semantic_doc)
    write_json(state_path, state)

    return {
        "semantic_path": str(semantic_path),
        "state_path": str(state_path),
        "semantic_sha256": _semantic_digest(semantic_doc),
        "state_ref": authoring_digest(state),
        "semantic": semantic_doc,
        "state": state,
    }
