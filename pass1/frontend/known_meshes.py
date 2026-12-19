#!/usr/bin/env python3
"""Optional --known-meshes asset override helper for the RGB pipeline.

When --known-meshes is omitted (default None), this module is never invoked and
the existing RGB pipeline runs 100% identically. When explicitly requested, it:
  1. Validates a JSON mapping {entity_or_role: "/abs/path/to/mesh.obj"} (or rich
     per-entity dict with optional sha256/scale_to_m/units/require_watertight),
     checking SHA-256 integrity, OBJ topology, watertightness, and bounding-box
     sanity.
  2. Rewrites the frontend COMMAND_PLAN.json to skip SAM-3D mesh synthesis
     (mesh_<entity>) ONLY for overridden entities while keeping Pi3 camera,
     EgoHand, SAM3 masks, and 6D pose estimation (joint_solve) intact.
  3. Stages verified known .obj assets + compatible layout.json / MESH_BINDING.json
     before bind_joint_inputs and stamps canonical mesh_source='known_asset_override'
     provenance into FRONTEND_MANIFEST.json.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Collection

import numpy as np

SCHEMA = "known_mesh_override.v1"
MESH_SOURCE = "known_asset_override"
ENTITY_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_MESH_BYTES = 128 * 1024 * 1024
UNIT_SCALES_TO_M: dict[str, float] = {"m": 1.0, "cm": 0.01, "mm": 0.001}
ALLOWED_ENTRY_KEYS = {"path", "sha256", "scale_to_m", "units", "require_watertight"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant not allowed: {token}")

    return json.loads(path.read_text(), parse_constant=_reject_constant)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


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
    """Load and validate a --known-meshes JSON mapping {entity: '/abs/path/to/mesh.obj'}."""
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"Known meshes manifest not found: {mpath}")
    raw = _read_json(mpath)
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
            extra = set(entry) - ALLOWED_ENTRY_KEYS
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
            "mesh_source": MESH_SOURCE,
            "scale_to_m": entry_scale,
            "units": entry_units,
            **stats,
        }

    return {
        "schema": SCHEMA,
        "mesh_source": MESH_SOURCE,
        "manifest_path": str(mpath),
        "manifest_sha256": _sha256(mpath),
        "overridden_entities": sorted(validated_entities),
        "entities": validated_entities,
    }


def extract_hint_entities(hints: dict[str, Any]) -> list[str] | None:
    """Return declared object/entity IDs from a hints document, or None if not declared."""
    if isinstance(hints.get("scene_entities"), dict) and hints["scene_entities"]:
        return sorted(hints["scene_entities"])
    objs = (hints.get("reconstruction") or {}).get("objects")
    if isinstance(objs, list) and objs:
        roles = [row["role"] for row in objs if isinstance(row, dict) and isinstance(row.get("role"), str)]
        if roles:
            return sorted(set(roles))
    return None


def apply_known_meshes_to_plan(
    plan: dict[str, Any],
    validated: dict[str, Any],
    frontend_root: str | Path,
    *,
    python_executable: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Return a copy of COMMAND_PLAN skipping SAM-3D jobs for overridden entities."""
    updated = copy.deepcopy(plan)
    overridden = set(validated["overridden_entities"])
    skipped_sam3d_jobs: list[str] = []
    stages = updated.get("stages", [])
    new_stages: list[dict[str, Any]] = []
    helper_python = python_executable or sys.executable
    inserted_stage = False

    for stage in stages:
        if stage.get("name") == "rgb_models":
            original_jobs = list(stage.get("model_jobs", []))
            if not original_jobs and "--jobs" in stage.get("argv", []):
                idx = stage["argv"].index("--jobs")
                original_jobs = [j for j in stage["argv"][idx + 1].split(",") if j]

            kept_jobs: list[str] = []
            for job in original_jobs:
                if job.startswith("mesh_") and job[len("mesh_") :] in overridden:
                    skipped_sam3d_jobs.append(job)
                else:
                    kept_jobs.append(job)

            stage["model_jobs"] = kept_jobs
            if "--jobs" in stage.get("argv", []):
                idx = stage["argv"].index("--jobs")
                stage["argv"][idx + 1] = ",".join(kept_jobs)
            if kept_jobs:
                new_stages.append(stage)
            new_stages.append(
                {
                    "name": "stage_known_meshes",
                    "argv": [
                        str(helper_python),
                        "-B",
                        str(Path(__file__).resolve()),
                        "stage",
                        "--root",
                        str(Path(frontend_root).resolve()),
                        "--known-meshes",
                        str(validated["manifest_path"]),
                    ],
                    "pythonpath": str(Path(__file__).resolve().parents[1]),
                    "cwd": str(Path(__file__).resolve().parent),
                    "overridden_entities": sorted(overridden),
                    "skipped_sam3d_jobs": list(skipped_sam3d_jobs),
                    "mesh_source": MESH_SOURCE,
                }
            )
            inserted_stage = True
        else:
            new_stages.append(stage)

    if not inserted_stage:
        # Insert right before bind_joint_inputs if rgb_models was absent (e.g. components mode).
        bind_idx = next((i for i, s in enumerate(new_stages) if s.get("name") == "bind_joint_inputs"), len(new_stages))
        new_stages.insert(
            bind_idx,
            {
                "name": "stage_known_meshes",
                "argv": [
                    str(helper_python),
                    "-B",
                    str(Path(__file__).resolve()),
                    "stage",
                    "--root",
                    str(Path(frontend_root).resolve()),
                    "--known-meshes",
                    str(validated["manifest_path"]),
                ],
                "pythonpath": str(Path(__file__).resolve().parents[1]),
                "cwd": str(Path(__file__).resolve().parent),
                "overridden_entities": sorted(overridden),
                "skipped_sam3d_jobs": list(skipped_sam3d_jobs),
                "mesh_source": MESH_SOURCE,
            },
        )

    updated["stages"] = new_stages
    updated["known_meshes"] = {
        "schema": SCHEMA,
        "mesh_source": MESH_SOURCE,
        "manifest_path": validated["manifest_path"],
        "manifest_sha256": validated["manifest_sha256"],
        "overridden_entities": validated["overridden_entities"],
        "skipped_sam3d_jobs": skipped_sam3d_jobs,
    }
    return updated, skipped_sam3d_jobs


def _write_scaled_obj(src: Path, dst: Path, scale_to_m: float) -> None:
    if math.isclose(scale_to_m, 1.0, rel_tol=1e-12, abs_tol=0.0):
        shutil.copyfile(src, dst)
        return
    out_lines: list[str] = []
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            parts = line.split()
            x, y, z = (float(parts[1]) * scale_to_m, float(parts[2]) * scale_to_m, float(parts[3]) * scale_to_m)
            suffix = (" " + " ".join(parts[4:])) if len(parts) > 4 else ""
            out_lines.append(f"v {x:.12g} {y:.12g} {z:.12g}{suffix}")
        else:
            out_lines.append(line)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def stage_known_meshes(frontend_root: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    """Stage validated known .obj meshes + layout.json + MESH_BINDING.json before bind_joint_inputs."""
    root = Path(frontend_root).resolve()
    hints = _read_json(root / "inputs/HINTS.json")
    expected = extract_hint_entities(hints)
    validated = validate_known_meshes(manifest_path, expected_entities=expected)

    prompts = {row["role"]: row for row in hints["reconstruction"]["objects"]}
    mesh_anchors = hints.get("registration", {}).get("mesh_anchors", {})
    staged: dict[str, Any] = {}

    for entity, info in validated["entities"].items():
        anchor = mesh_anchors.get(entity, prompts[entity])
        frame = int(anchor["frame"])
        folder = root / "rgb" / f"segment_{entity}" / "masks" / f"frame_{frame:06d}_masks"
        folder.mkdir(parents=True, exist_ok=True)

        mesh_name = f"{entity}.obj"
        dest_mesh = folder / mesh_name
        _write_scaled_obj(Path(info["path"]), dest_mesh, float(info["scale_to_m"]))

        layout_path = folder / "layout.json"
        layout = {
            "schema": "known_mesh_layout_v1",
            "mesh_source": MESH_SOURCE,
            "objects": [
                {
                    "mesh_obj": mesh_name,
                    "local_to_scene": {
                        "matrix_4x4_row_major": np.eye(4, dtype=np.float64).ravel().tolist(),
                    },
                }
            ],
        }
        _write_json(layout_path, layout)

        binding_path = folder / "MESH_BINDING.json"
        binding = {
            "schema": "joint_rgb_mesh_source_frame_v1",
            "entity": entity,
            "source_frame": frame,
            "mesh_sha256": _sha256(dest_mesh),
            "layout_sha256": _sha256(layout_path),
            "mesh_source": MESH_SOURCE,
            "source_mesh_path": info["path"],
            "source_mesh_sha256": info["sha256"],
            "known_meshes_manifest_sha256": validated["manifest_sha256"],
        }
        _write_json(binding_path, binding)
        staged[entity] = {
            "entity": entity,
            "source_frame": frame,
            "mesh_path": str(dest_mesh),
            "mesh_sha256": binding["mesh_sha256"],
            "layout_path": str(layout_path),
            "layout_sha256": binding["layout_sha256"],
            "binding_path": str(binding_path),
            "mesh_source": MESH_SOURCE,
        }

    receipt = {
        "schema": "known_meshes_staged.v1",
        "mesh_source": MESH_SOURCE,
        "manifest": validated,
        "staged": staged,
    }
    _write_json(root / "inputs/KNOWN_MESHES_STAGED.json", receipt)
    return receipt


def stamp_frontend_manifest(
    frontend_root: str | Path,
    validated: dict[str, Any],
    skipped_sam3d_jobs: list[str],
) -> dict[str, Any]:
    """Record canonical known_asset_override provenance into FRONTEND_MANIFEST.json."""
    root = Path(frontend_root).resolve()
    manifest_path = root / "FRONTEND_MANIFEST.json"
    manifest = _read_json(manifest_path)
    overridden = set(validated["overridden_entities"])

    if isinstance(manifest.get("objects"), list):
        for obj in manifest["objects"]:
            if isinstance(obj, dict) and obj.get("id") in overridden:
                obj["mesh_source"] = MESH_SOURCE
                obj["known_mesh_override"] = validated["entities"][obj["id"]]
            elif isinstance(obj, dict):
                obj.setdefault("mesh_source", "sam3d")

    all_objects = [obj.get("id") for obj in manifest.get("objects", []) if isinstance(obj, dict)]
    if all_objects and set(all_objects) <= overridden:
        top_mesh_source = MESH_SOURCE
    elif overridden:
        top_mesh_source = MESH_SOURCE if not all_objects else "mixed_known_asset_override_and_sam3d"
    else:
        top_mesh_source = "sam3d"

    manifest["mesh_source"] = top_mesh_source
    manifest["known_meshes"] = {
        "schema": SCHEMA,
        "mesh_source": MESH_SOURCE,
        "manifest_path": validated["manifest_path"],
        "manifest_sha256": validated["manifest_sha256"],
        "overridden_entities": validated["overridden_entities"],
        "skipped_sam3d_jobs": list(skipped_sam3d_jobs),
        "entities": validated["entities"],
    }
    if (root / "COMMAND_PLAN.json").is_file():
        manifest["plan_sha256"] = _sha256(root / "COMMAND_PLAN.json")
    _write_json(manifest_path, manifest)
    return manifest


def register_with_known_meshes(args: argparse.Namespace) -> int:
    """Wrap frontend registration to validate, skip overridden SAM-3D jobs, stage meshes, and stamp provenance."""
    pipeline_root = Path(__file__).resolve().parents[1]
    if str(pipeline_root) not in sys.path:
        sys.path.insert(0, str(pipeline_root))
    import reconstruct
    from frontend import run as frontend_run

    hints_doc = _read_json(args.hints.resolve())
    expected = extract_hint_entities(hints_doc)
    validated = validate_known_meshes(args.known_meshes, expected_entities=expected)

    plan_args = argparse.Namespace(
        video=args.video,
        output=args.output,
        deployment=args.deployment,
        hints=args.hints,
        components=args.components,
        plan_only=True,
        prepare_only=False,
    )
    rc = reconstruct.register(plan_args)
    if rc:
        return rc

    output = args.output.resolve()
    dep = _read_json(output / "inputs/DEPLOYMENT.json")
    plan = _read_json(output / "COMMAND_PLAN.json")
    updated_plan, skipped_jobs = apply_known_meshes_to_plan(
        plan,
        validated,
        output,
        python_executable=dep.get("frontend_python", sys.executable),
    )
    _write_json(output / "COMMAND_PLAN.json", updated_plan)
    manifest = stamp_frontend_manifest(output, validated, skipped_jobs)
    if args.plan_only:
        return 0
    code = frontend_run.execute(updated_plan, output, manifest)
    stamp_frontend_manifest(output, validated, skipped_jobs)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="Validate a --known-meshes JSON manifest")
    v.add_argument("--known-meshes", required=True, type=Path)
    v.add_argument("--require-watertight", action="store_true")

    s = sub.add_parser("stage", help="Stage verified known .obj meshes into a frontend workspace")
    s.add_argument("--root", required=True, type=Path)
    s.add_argument("--known-meshes", required=True, type=Path)

    r = sub.add_parser("register", help="Run frontend registration with optional known-mesh overrides")
    for key in ("video", "deployment", "hints", "output", "known-meshes"):
        r.add_argument("--" + key, required=True, type=Path)
    r.add_argument("--components", type=Path, default=None)
    r.add_argument("--plan-only", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        result = validate_known_meshes(args.known_meshes, require_watertight=args.require_watertight)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.cmd == "stage":
        result = stage_known_meshes(args.root, args.known_meshes)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    return register_with_known_meshes(args)


if __name__ == "__main__":
    raise SystemExit(main())
