#!/usr/bin/env python3
"""Fast pure-rigid Pass-1 geometry preflight (CoACD + T=0 settling + non-hand native sweep).

Runs the exact SSOT Pass-1 non-hand geometry gates in ~15-30 seconds before spending
minutes on Sharpa hand retargeting, 28-DoF optimization, real-RGB video encoding, and
reference preview rendering:
  1. World-up alignment, metric mesh staging (byte-identical to `mocap_frontend`, so
     any CoACD decompositions warm the shared collision cache for full Pass 1),
     support-plane height resolution, and deterministic phase/initial-support inference.
  2. Pure-rigid MuJoCo scene assembly via `scene_adapter.adapter.add_entities` (exact
     CoACD decomposition/cache, volume-density/explicit inertia, worktop analytic plane,
     contact solver defaults, and `physics_contact_profile`).
  3. Frozen `core/frozen/export_original_reset.calibrate_initial_state` T=0 settling.
  4. SSOT `scene_adapter.settled_reference.synchronize_formal_reset` opening lock/blend.
  5. Exact full-timeline non-hand MuJoCo `penetration_sweep` on the native physics clock
     using `authoring_adapter.native_scene.resolve_non_hand_penetration_limit`.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401

from core.sim.passive_joints import (
    apply_reference_passive_joints,
    discover_model_passive_scalar_joints,
    resolve_reference_passive_joints,
)
from authoring_adapter.native_scene import (
    interpolate_pose,
    native_clock,
    resolve_non_hand_penetration_limit,
)
from frontend.components import artifact, checked, read as read_json, sha
from frontend.known_meshes import inspect_obj_mesh
from frontend.mocap_frontend import (
    _choose_worktop_entity_id,
    _fill_invalid_poses,
    _parse_obj_vertices_faces,
    _support_reviews,
    _validate_entity_id,
    _write_scaled_obj_file,
    _write_worktop_obj,
    assert_not_egodex,
    discover_scene_config,
    infer_entity_phases_and_load_groups,
    resolve_mocap_meshes,
    resolve_support_height_m,
)
from frontend.real_rgb_bridge import probe_real_rgb_calibrations
from frontend.run import write as write_json
from library.common import load_clip
from library.model import set_free
from library.phase_interactions import compile_phases
from measurement_adapter import export_original_reset as _frozen_reset_mod
from scene_adapter.adapter import (
    COLLISION_CACHE_DIR_ENV,
    ConversionQualityError,
    Inputs,
    add_entities,
    check_initial_support,
    fmt,
    resolve_collision_cache_root,
)
from scene_adapter.area_contact_profile import (
    PHYSICS_CONTACT_PROFILES,
    ensure_multiccd_disabled,
    normalize_physics_contact_profile,
)
from scene_adapter.settled_reference import synchronize_formal_reset
from scene_adapter.surface_solver import validate_native_options

try:
    from pass1._internal.world_up_frame import (
        VALID_SOURCE_UP_AXIS_MODES,
        apply_world_rigid_transform_to_points,
        apply_world_rigid_transform_to_poses,
        infer_world_up_axis_from_cameras,
        is_identity_transform,
        normalize_up_axis_spec,
        transform_to_z_up,
        up_axis_from_coordinate_frame_label,
        validate_rigid_se3_transform,
    )
    from pass1.scene_adapter.auto_mechanism_discovery import (
        VALID_AMBIGUOUS_POLICIES,
        discover_articulated_mechanisms,
        load_articulated_mechanisms_arg as _load_articulated_mechanisms_arg,
        resolve_deployment_mass_priors,
        seed_missing_parent_masses,
        verify_compiled_articulated_mechanisms,
    )
    from pass1.scene_adapter.mechanism_fit import compute_relative_trajectory
    from pass1.frontend.articulated_mocap import fold_articulated_mocap_objects
    from pass1.frontend.support_graph import (
        resolve_opening_initial_supports,
        topological_calibration_order,
    )
except ImportError:
    from _internal.world_up_frame import (
        VALID_SOURCE_UP_AXIS_MODES,
        apply_world_rigid_transform_to_points,
        apply_world_rigid_transform_to_poses,
        infer_world_up_axis_from_cameras,
        is_identity_transform,
        normalize_up_axis_spec,
        transform_to_z_up,
        up_axis_from_coordinate_frame_label,
        validate_rigid_se3_transform,
    )
    from scene_adapter.auto_mechanism_discovery import (
        VALID_AMBIGUOUS_POLICIES,
        discover_articulated_mechanisms,
        load_articulated_mechanisms_arg as _load_articulated_mechanisms_arg,
        resolve_deployment_mass_priors,
        seed_missing_parent_masses,
        verify_compiled_articulated_mechanisms,
    )
    from scene_adapter.mechanism_fit import compute_relative_trajectory
    from frontend.articulated_mocap import fold_articulated_mocap_objects
    from frontend.support_graph import (
        resolve_opening_initial_supports,
        topological_calibration_order,
    )

PREFLIGHT_SCHEMA = "pass1.geometry_preflight.v1"
PREFLIGHT_HAND_PLACEHOLDER_BODY = "preflight_hand_placeholder"


def normalize_collision_cache_dir(cache_dir: str | Path | None) -> Path | None:
    """Validate and resolve optional collision cache directory up front (fail-fast)."""
    if cache_dir is None:
        return None
    text = str(cache_dir).strip()
    if not text:
        raise ValueError("collision_cache_dir must be a non-empty path when provided")
    return Path(text).expanduser().resolve()


@contextlib.contextmanager
def scoped_collision_cache_dir(cache_dir: str | Path | None):
    """Temporarily bind `SPLINE_COLLISION_CACHE_DIR` for a run without leaking env state."""
    resolved = normalize_collision_cache_dir(cache_dir)
    if resolved is None:
        yield None
        return
    previous = os.environ.get(COLLISION_CACHE_DIR_ENV)
    os.environ[COLLISION_CACHE_DIR_ENV] = str(resolved)
    try:
        yield resolved
    finally:
        if previous is None:
            os.environ.pop(COLLISION_CACHE_DIR_ENV, None)
        else:
            os.environ[COLLISION_CACHE_DIR_ENV] = previous


def _load_object_meshes_arg(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"--object-meshes file not found: {resolved}")
    data = read_json(resolved)
    if not isinstance(data, dict) or not data:
        raise ValueError("--object-meshes must be a nonempty JSON mapping {entity_id: path_or_spec}")
    return data


def _load_real_rgb_config_arg(raw: str | Path | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("{"):
        data = json.loads(text)
    else:
        resolved = Path(text).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"--real-rgb-config file not found: {resolved}")
        data = read_json(resolved)
    if not isinstance(data, dict) or not data:
        raise ValueError("--real-rgb-config must decode to a non-empty JSON object")
    return data


def _run_non_hand_penetration_sweep(
    model,
    document: Mapping[str, Any],
    products: Mapping[str, Any],
    mapping: Mapping[str, Any],
) -> dict[str, Any]:
    """Run exact native-clock non-hand MuJoCo penetration sweep using SSOT limits."""
    import mujoco

    sweep_data = mujoco.MjData(model)
    source_clock = np.asarray(products["time_s"], dtype=np.float64)
    source_frames = np.asarray(products["frames"], dtype=int)
    clock = native_clock(source_clock, float(model.opt.timestep))

    fit = products["fit"]
    fit_ids = list(map(str, fit["object_ids"]))
    object_joints: dict[str, int] = {}
    interp_tracks: dict[str, np.ndarray] = {}
    owners: dict[int, str] = {}
    static_entities: set[str] = {"environment"}

    for name, row in mapping.items():
        body_id = model.body(row["body_name"]).id
        if row["kind"] == "free":
            object_joints[name] = int(model.body_jntadr[body_id])
            asset_id = document["entities"][name]["asset_id"]
            interp_tracks[name] = interpolate_pose(
                source_clock, clock, fit["T_world_object"][fit_ids.index(asset_id)]
            )
        elif row["kind"] == "static":
            static_entities.add(name)
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            ancestor = int(model.geom_bodyid[geom])
            while ancestor and ancestor != body_id:
                ancestor = int(model.body_parentid[ancestor])
            if ancestor == body_id:
                owners[geom] = name

    for geom in range(model.ngeom):
        if geom not in owners and (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            owners[geom] = "environment"

    policy = document["reference_refinement"]
    expected_pj = discover_model_passive_scalar_joints(model)
    pj_names, pj_pos_src, pj_qadrs = resolve_reference_passive_joints(
        model,
        products,
        expected_names=expected_pj,
        expected_frames=len(source_clock),
        strict=True,
    )
    interp_passive = (
        np.column_stack(
            [np.interp(clock, source_clock, pj_pos_src[:, col]) for col in range(len(pj_names))]
        ).astype(np.float64)
        if pj_qadrs
        else np.empty((len(clock), 0), dtype=np.float64)
    )
    closest: dict[tuple[int, int], dict[str, Any]] = {}
    worst_static_gap_m: float | None = None
    worst_object_object_gap_m: float | None = None

    for idx, t_s in enumerate(clock):
        for name, joint_id in object_joints.items():
            set_free(model, sweep_data, joint_id, interp_tracks[name][idx], native=True)
        if pj_qadrs:
            apply_reference_passive_joints(model, sweep_data, pj_qadrs, interp_passive[idx])
        mujoco.mj_kinematics(model, sweep_data)
        mujoco.mj_comPos(model, sweep_data)
        mujoco.mj_collision(model, sweep_data)

        src_frame = int(source_frames[int(np.argmin(np.abs(source_clock - float(t_s))))])
        for contact in sweep_data.contact[: sweep_data.ncon]:
            g1, g2 = int(contact.geom[0]), int(contact.geom[1])
            a, b = (g1, g2) if g1 <= g2 else (g2, g1)
            if contact.dist >= 0.0 or a not in owners or b not in owners:
                continue
            owner_a, owner_b = owners[a], owners[b]
            limit = resolve_non_hand_penetration_limit(owner_a, owner_b, static_entities, policy)
            if limit is None:
                continue
            dist = float(contact.dist)
            is_static_pair = (owner_a in static_entities) or (owner_b in static_entities)
            if is_static_pair:
                if worst_static_gap_m is None or dist < worst_static_gap_m:
                    worst_static_gap_m = dist
            else:
                if worst_object_object_gap_m is None or dist < worst_object_object_gap_m:
                    worst_object_object_gap_m = dist
            prev = closest.get((a, b))
            if prev is None or dist < prev["signed_gap_m"]:
                closest[(a, b)] = {
                    "reference_time_s": float(t_s),
                    "source_frame": src_frame,
                    "signed_gap_m": dist,
                    "limit_m": float(limit),
                    "geoms": [model.geom(a).name, model.geom(b).name],
                    "entities": [owner_a, owner_b],
                    "pair_kind": "object_static" if is_static_pair else "object_object",
                }

    rows = list(closest.values())
    for row in rows:
        row["excess_m"] = max(0.0, -row["signed_gap_m"] - row["limit_m"])
    rows.sort(key=lambda r: (-r["excess_m"], r["signed_gap_m"], tuple(r["entities"])))
    failures = [row for row in rows if row["excess_m"] > 0.0]
    max_excess = max((row["excess_m"] for row in rows), default=0.0)
    max_pen = max((-row["signed_gap_m"] for row in rows), default=0.0)
    return {
        "passed": bool(max_excess <= 0.0),
        "native_samples": int(len(clock)),
        "passive_joint_names": list(pj_names),
        "max_penetration_m": float(max_pen),
        "max_excess_m": float(max_excess),
        "worst_static_gap_m": worst_static_gap_m,
        "worst_object_object_gap_m": worst_object_object_gap_m,
        "failure_count": int(len(failures)),
        "failures": failures,
        "pairs": rows,
    }


def run_geometry_preflight(
    clip_dir: str | Path,
    deployment_path: str | Path,
    out_dir: str | Path,
    *,
    scene_config: str | Path | None = None,
    object_meshes: Mapping[str, Any] | None = None,
    articulated_mechanisms: str | Sequence[Mapping[str, Any]] | None = None,
    ambiguous_mechanism_policy: str = "keep_free_with_receipt",
    support_height_m: float | None = None,
    source_up_axis: str = "auto",
    real_rgb_config: Mapping[str, Any] | None = None,
    physics_contact_profile: str | None = None,
    collision_cache_dir: str | Path | None = None,
    coacd_workers: int | None = None,
) -> dict[str, Any]:
    """Run fast pure-rigid Pass-1 geometry preflight without hand retargeting or rendering."""
    import mujoco

    if physics_contact_profile is not None and physics_contact_profile not in PHYSICS_CONTACT_PROFILES:
        raise ValueError(
            f"Unsupported physics_contact_profile={physics_contact_profile!r}; "
            f"expected one of {PHYSICS_CONTACT_PROFILES}"
        )
    if ambiguous_mechanism_policy not in VALID_AMBIGUOUS_POLICIES:
        raise ValueError(
            f"Unsupported ambiguous_mechanism_policy={ambiguous_mechanism_policy!r}; "
            f"expected one of {VALID_AMBIGUOUS_POLICIES}"
        )
    normalized_cache_dir = normalize_collision_cache_dir(collision_cache_dir)

    started = time.monotonic()
    cdir = Path(clip_dir).resolve()
    dep_path = Path(deployment_path).resolve()
    out = Path(out_dir).resolve()
    if out.exists():
        raise FileExistsError(f"Preflight output directory already exists: {out}")

    clip_meta, clip_arrays = load_clip(cdir)
    assert_not_egodex(clip_meta)

    if real_rgb_config is not None:
        if not isinstance(real_rgb_config, Mapping):
            raise ValueError(f"real_rgb_config must be a mapping or None, got {type(real_rgb_config).__name__}")
        if real_rgb_config.get("T_world_from_calib") is not None:
            raise ValueError(
                "real_rgb_config['T_world_from_calib'] is not allowed in run_geometry_preflight; "
                "specify alignment via clip_meta.source.T_world_source and vertical axis via source_up_axis."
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

    raw_up_req = source_up_axis
    if raw_up_req == "auto" and isinstance(real_rgb_config, Mapping) and real_rgb_config.get("source_up_axis") is not None:
        raw_up_req = real_rgb_config.get("source_up_axis")
    if raw_up_req == "auto" and clip_meta.get("source_up_axis") is not None:
        raw_up_req = clip_meta.get("source_up_axis")
    up_axis_req = normalize_up_axis_spec(raw_up_req, allow_auto=True)

    probed_real_cals = None
    if up_axis_req == "auto" and real_rgb_config is not None:
        probed_real_cals, _ = probe_real_rgb_calibrations(
            real_rgb_config,
            clip_meta=clip_meta,
            clip_arrays=clip_arrays,
            T_world_from_calib=T_ws,
        )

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
            diag = infer_world_up_axis_from_cameras(cams_for_infer, roles_by_view=roles_for_infer)
            resolved_up_axis = str(diag["resolved_up_axis"])
            up_resolution_basis = str(diag["resolution_basis"])
        else:
            resolved_up_axis = "+z"
            up_resolution_basis = "default_z_up"

    T_up_align = transform_to_z_up(resolved_up_axis)
    applied_up_rotation = not is_identity_transform(T_up_align)

    deployment = read_json(dep_path)
    backend = deployment.get("backend", deployment)
    config = backend.get("scene_adapter", backend)
    for req_key in ("physics", "collision", "initial_calibration", "reference_refinement"):
        if req_key not in config:
            raise ValueError(f"Deployment backend.scene_adapter missing required section: {req_key!r}")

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
    frames = np.arange(n_frames, dtype=np.int64)

    resolved_scene_cfg = discover_scene_config(cdir, scene_config)
    scene_cfg_data = read_json(resolved_scene_cfg) if resolved_scene_cfg is not None else None
    mesh_sources = resolve_mocap_meshes(
        cdir,
        clip_meta,
        scene_config_data=scene_cfg_data,
        object_meshes=object_meshes,
    )

    out.mkdir(parents=True, exist_ok=False)
    assets_dir = out / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    staged_mesh_paths: dict[str, Path] = {}
    object_vertices: dict[str, np.ndarray] = {}
    object_faces: dict[str, np.ndarray] = {}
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
                _write_scaled_obj_file(tmp_obj, dest_obj, float(msrc["scale_to_m"]))
        else:
            _write_scaled_obj_file(msrc["source_path"], dest_obj, float(msrc["scale_to_m"]))
        verts, faces = _parse_obj_vertices_faces(dest_obj.read_text(encoding="utf-8", errors="replace"))
        staged_mesh_paths[oid] = dest_obj.resolve()
        object_vertices[oid] = verts
        object_faces[oid] = faces
        if msrc.get("mass_kg") is not None:
            object_masses[oid] = float(msrc["mass_kg"])

    raw_obj_poses = np.asarray(clip_arrays["object_pose"], dtype=np.float64)
    raw_obj_valid = (
        np.asarray(clip_arrays["object_valid"], dtype=bool)
        if "object_valid" in clip_arrays
        else np.ones((n_frames, len(object_ids)), dtype=bool)
    )
    clean_obj_poses = np.stack(
        [_fill_invalid_poses(raw_obj_poses[:, oi], raw_obj_valid[:, oi]) for oi in range(len(object_ids))],
        axis=1,
    )
    hand_kp_21_world = np.asarray(clip_arrays["keypoints"], dtype=np.float64).copy()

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

    shifted_obj_poses = clean_obj_poses.copy()
    shifted_obj_poses[:, :, 2, 3] += z_shift
    hand_kp_21_world[:, :, :, 2] += z_shift

    raw_contact_arr = np.asarray(clip_arrays["contact"], dtype=np.int8) if "contact" in clip_arrays else None
    auto_mech_report_rec: dict[str, Any] | None = None
    mech_spec_rec: dict[str, Any] | None = None
    ambiguous_mech_pairs: list[dict[str, Any]] = []
    if isinstance(articulated_mechanisms, str):
        if articulated_mechanisms.strip().lower() != "auto":
            raise ValueError(
                f"Unsupported articulated_mechanisms string {articulated_mechanisms!r}; expected 'auto'"
            )
        phys_cfg = config.get("physics") or {}
        priors = resolve_deployment_mass_priors(phys_cfg)
        poses_map = {oid: shifted_obj_poses[:, oi] for oi, oid in enumerate(object_ids)}
        meshes_map = {oid: (object_vertices[oid], object_faces[oid]) for oid in object_ids}
        auto_report = discover_articulated_mechanisms(
            poses_map,
            meshes_by_obj=meshes_map,
            explicit_masses_kg=object_masses,
            density_kg_m3=priors["density_kg_m3"] if priors["default_mass_mode"] != "fixed" else None,
            mass_clamp_kg=priors["mass_clamp_kg"],
            fallback_mass_kg=priors["fallback_mass_kg"],
        )
        try:
            from pass1.scene_adapter.rigid_attachment import discover_rigid_attachments
        except ImportError:
            from scene_adapter.rigid_attachment import discover_rigid_attachments
        claimed_1dof_children = [
            str(m["child_id"]) for m in auto_report["mechanism_spec"]["articulated_mechanisms"]
        ]
        claimed_1dof_parents = [
            str(m["parent_id"]) for m in auto_report["mechanism_spec"]["articulated_mechanisms"]
        ]
        rigid_attach_report = discover_rigid_attachments(
            object_ids,
            shifted_obj_poses,
            meshes_by_obj=meshes_map,
            timestamps=pts_s,
            z_table_m=0.0,
            contact=raw_contact_arr,
            hand_keypoints_21=hand_kp_21_world,
            claimed_children=claimed_1dof_children,
            claimed_parents=claimed_1dof_parents,
            physics_cfg=phys_cfg,
        )
        auto_report["rigid_attachments"] = rigid_attach_report
        if rigid_attach_report["attachment_specs"]:
            auto_report["mechanism_spec"]["articulated_mechanisms"].extend(
                rigid_attach_report["attachment_specs"]
            )
            attached_keys = {
                (str(r["parent_id"]), str(r["child_id"])) for r in rigid_attach_report["attachment_specs"]
            }
            auto_report["ambiguous_pairs"] = [
                p for p in auto_report["ambiguous_pairs"]
                if (str(p.get("parent_id")), str(p.get("child_id"))) not in attached_keys
                and (str(p.get("child_id")), str(p.get("parent_id"))) not in attached_keys
            ]
        auto_report_path = out / "AUTO_MECHANISM_REPORT.json"
        mech_spec_path = out / "MECHANISM_SPEC.json"
        serializable_report = {
            k: v for k, v in auto_report.items() if k != "accepted_high_conf"
        }
        serializable_report["accepted_high_conf"] = [
            {k: v for k, v in r.items() if k != "fit"} for r in auto_report["accepted_high_conf"]
        ]
        write_json(auto_report_path, serializable_report)
        write_json(mech_spec_path, auto_report["mechanism_spec"])
        auto_mech_report_rec = artifact(auto_report_path)
        mech_spec_rec = artifact(mech_spec_path)
        ambiguous_mech_pairs = list(auto_report["ambiguous_pairs"])
        if ambiguous_mech_pairs and ambiguous_mechanism_policy == "fail_closed":
            pairs_lbl = [f"{p['parent_id']}->{p['child_id']}" for p in ambiguous_mech_pairs]
            raise ValueError(
                f"Ambiguous articulated mechanism candidates {pairs_lbl} require adjudication "
                f"(ambiguous_mechanism_policy='fail_closed'); inspect {auto_report_path}"
            )
        raw_articulated_decls = list(auto_report["mechanism_spec"]["articulated_mechanisms"])
    else:
        raw_articulated_decls = (
            list(articulated_mechanisms)
            if articulated_mechanisms is not None
            else list(clip_meta.get("articulated_mechanisms") or ())
        )
    pre_fold_object_ids = list(object_ids)
    pre_fold_poses = shifted_obj_poses
    parts_by_parent: dict[str, list[dict[str, Any]]] = {}
    child_tracks_by_parent: dict[str, list[dict[str, Any]]] = {}
    passive_joint_names: list[str] = []
    passive_joint_positions: np.ndarray | None = None
    articulated_fold_records: list[dict[str, Any]] = []
    contact_arr = raw_contact_arr
    if raw_articulated_decls:
        seed_missing_parent_masses(
            raw_articulated_decls,
            object_masses,
            object_vertices=object_vertices,
            object_faces=object_faces,
            physics_cfg=config.get("physics"),
        )
        folded = fold_articulated_mocap_objects(
            object_ids=pre_fold_object_ids,
            shifted_obj_poses=pre_fold_poses,
            raw_obj_valid=raw_obj_valid,
            staged_mesh_paths=staged_mesh_paths,
            object_vertices=object_vertices,
            object_faces=object_faces,
            object_masses=object_masses,
            contact_arr=raw_contact_arr,
            declarations=raw_articulated_decls,
        )
        object_ids = list(folded["top_object_ids"])
        shifted_obj_poses = folded["top_obj_poses"]
        raw_obj_valid = folded["top_obj_valid"]
        contact_arr = folded["merged_contact"]
        object_masses.update(folded["parent_total_masses"])
        parts_by_parent = folded["parts_by_parent"]
        child_tracks_by_parent = folded["child_tracks_by_parent"]
        passive_joint_names = list(folded["passive_joint_names"])
        passive_joint_positions = folded["passive_joint_positions"]
        articulated_fold_records = list(folded["records"])

    records = (scene_cfg_data or {}).get("reviewed_static_supports", [])
    if records and scene_config is None:
        raise ValueError("Reviewed static geometry requires an explicit scene_config")
    reviews = _support_reviews(
        records,
        object_ids=object_ids,
        worktop_id=worktop_id,
        clip_sha=sha(cdir / "clip.json"),
        z_shift=z_shift,
        n_frames=n_frames,
        archive=assets_dir,
    )
    all_entity_ids = [*object_ids, *reviews, worktop_id]
    for (name, review), entry in zip(reviews.items(), records, strict=True):
        target = assets_dir / f"{name}.obj"
        shutil.copyfile(checked(entry["mesh"]), target)
        stats = inspect_obj_mesh(target, scale_to_m=1.0)
        if stats["sha256"] != review["mesh_sha256"] or not stats["watertight"]:
            raise ValueError(f"{name}: expected the reviewed, watertight metric mesh")
        verts, faces = _parse_obj_vertices_faces(target.read_text(encoding="utf-8", errors="replace"))
        staged_mesh_paths[name] = target.resolve()
        object_vertices[name] = verts
        object_faces[name] = faces

    static_poses = np.asarray([row["T_world_object"] for row in reviews.values()] + [np.eye(4)], dtype=np.float64)
    static_tracks = np.broadcast_to(static_poses, (n_frames, len(static_poses), 4, 4))
    scene_tracks = np.concatenate([shifted_obj_poses, static_tracks], axis=1)

    workspace_pts_list: list[np.ndarray] = [hand_kp_21_world.reshape(-1, 3)]
    for oi, oid in enumerate(pre_fold_object_ids):
        v = object_vertices[oid]
        lo, hi = v.min(axis=0), v.max(axis=0)
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        poses_oi = pre_fold_poses[:, oi]
        posed_corners = np.einsum("tij,cj->tci", poses_oi[:, :3, :3], corners) + poses_oi[:, None, :3, 3]
        workspace_pts_list.append(posed_corners.reshape(-1, 3))
    for ri, rname in enumerate(reviews.keys()):
        v = object_vertices[rname]
        lo, hi = v.min(axis=0), v.max(axis=0)
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        poses_oi = static_tracks[:, ri]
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
    object_faces[worktop_id] = worktop_faces

    upstream_contact_prov = clip_meta.get("contact_provenance")
    entity_phases, _, _ = infer_entity_phases_and_load_groups(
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
        articulated_children=child_tracks_by_parent or None,
    )

    entities_kind = {oid: "free" for oid in object_ids}
    for name in reviews:
        entities_kind[name] = "static"
    entities_kind[worktop_id] = "static"
    opening_by_ent = {oid: entity_phases[oid]["phases"][0] for oid in object_ids}
    resolved_supports, _ = resolve_opening_initial_supports(entities_kind, opening_by_ent)

    displacements = [
        float(np.linalg.norm(shifted_obj_poses[:, oi, :3, 3] - shifted_obj_poses[0, oi, :3, 3], axis=-1).max())
        for oi in range(len(object_ids))
    ]
    primary_obj = object_ids[int(np.argmax(displacements))]

    physics = copy.deepcopy(config["physics"])
    if physics_contact_profile is not None:
        physics["physics_contact_profile"] = physics_contact_profile
    contact_profile = normalize_physics_contact_profile(
        physics.get("physics_contact_profile")
        or (config.get("robot_embodiment") or {}).get("physics_contact_profile")
    )
    dep_entity_cfg = config.get("entities") or {}
    dep_masses = physics.get("entity_mass_kg") or {}

    entities_doc: dict[str, dict[str, Any]] = {}
    for oid in object_ids:
        spec = copy.deepcopy(dep_entity_cfg.get(oid, {}))
        sup = resolved_supports[oid]
        spec.update(
            asset_id=oid,
            kind="free",
            role="manipulated" if oid == primary_obj else "workpiece",
            initial_support={
                "mode": sup["mode"],
                "support_body_names": [f"rgb_entity_{s}" for s in sup["support_entities"]],
            },
        )
        if oid in object_masses:
            spec["mass_kg"] = float(object_masses[oid])
        elif "mass_kg" not in spec:
            if oid in dep_masses:
                spec["mass_kg"] = dep_masses[oid]
            elif physics.get("default_mass_mode") != "volume_density":
                if "default_mass_kg" not in physics:
                    raise ValueError(f"Declare entity_mass_kg[{oid!r}] or default_mass_kg in physics")
                spec["mass_kg"] = physics["default_mass_kg"]
        if oid in parts_by_parent:
            spec["parts"] = copy.deepcopy(parts_by_parent[oid])
        entities_doc[oid] = spec
    for name in reviews:
        rev_spec = copy.deepcopy(dep_entity_cfg.get(name, {}))
        rev_spec.update(
            asset_id=name,
            kind="static",
            role="context",
            collision_representation="mesh",
            initial_support={"mode": "static", "support_body_names": []},
        )
        entities_doc[name] = rev_spec
    worktop_spec = copy.deepcopy(dep_entity_cfg.get(worktop_id, {}))
    worktop_spec.update(
        asset_id=worktop_id,
        kind="static",
        role="work_surface",
        collision_representation="support_plane",
        initial_support={"mode": "static", "support_body_names": []},
    )
    entities_doc[worktop_id] = worktop_spec

    document: dict[str, Any] = {
        "run_root": str(out),
        "hands": [],
        "physics": physics,
        "collision": copy.deepcopy(config["collision"]),
        "entities": entities_doc,
        "initial_calibration": copy.deepcopy(config["initial_calibration"]),
        "reference_refinement": copy.deepcopy(config["reference_refinement"]),
    }
    if "reference_config" in config:
        document["reference_config"] = copy.deepcopy(config["reference_config"])
    resource_state = (deployment.get("compute_resources") or {}).get("state_dir")
    if resource_state:
        document["collision_cache_root"] = str(Path(resource_state).resolve().parent / ".coacd_cache")

    # T_world_object shape is (M, N, 4, 4), matching scene_adapter/adapter.py contract.
    T_world_object = np.transpose(scene_tracks, (1, 0, 2, 3)).copy()
    asset_objects: list[dict[str, Any]] = []
    for eid in all_entity_ids:
        a_entry: dict[str, Any] = {
            "id": eid,
            "path": str(staged_mesh_paths[eid]),
            "sha256": sha(staged_mesh_paths[eid]),
        }
        if eid in parts_by_parent:
            a_entry["parts"] = copy.deepcopy(parts_by_parent[eid])
        asset_objects.append(a_entry)
    products: dict[str, Any] = {
        "support_plane_world": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
        "semantic_plane_entity": worktop_id,
        "assets": {"objects": asset_objects},
        "fit": {
            "object_ids": np.asarray(all_entity_ids),
            "T_world_object": T_world_object,
            "T_world_object_raw": T_world_object.copy(),
        },
        "hands": {},
        "frames": frames,
        "time_s": pts_s,
        "semantic_vertices": {eid: object_vertices[eid] for eid in all_entity_ids},
        "entity_phases": copy.deepcopy(entity_phases),
        "phase_interaction_contract": compile_phases(
            {"entities": entity_phases}, frames.tolist(), pts_s.tolist()
        ),
    }
    if passive_joint_names and passive_joint_positions is not None:
        products["passive_joint_names"] = list(passive_joint_names)
        products["passive_joint_positions"] = np.ascontiguousarray(passive_joint_positions, dtype=np.float64)

    inputs = Inputs(document, dep_path.parent)
    model_folder = out / "model_source"
    (model_folder / "assets").mkdir(parents=True, exist_ok=True)

    tree = ET.Element("mujoco", model="geometry_preflight_scene")
    ET.SubElement(tree, "compiler", angle="radian")
    validate_native_options(physics.get("native_options"))
    ET.SubElement(tree, "option", **{k: str(v) for k, v in physics["native_options"].items()})
    if contact_profile == "sharpa_area_contact_v1":
        ensure_multiccd_disabled(tree)
    elif contact_profile == "sharpa_se_pyrua_r49.v1":
        from hardware.profile_loader import apply_solver_defaults_to_tree

        apply_solver_defaults_to_tree(tree, profile_id="sharpa_se_pyrua_r49.v1")
    for tag in ("default", "asset", "worldbody", "contact", "equality", "actuator"):
        ET.SubElement(tree, tag)
    ET.SubElement(tree.find("worldbody"), "body", name=PREFLIGHT_HAND_PLACEHOLDER_BODY, pos="0 0 10")

    with scoped_collision_cache_dir(normalized_cache_dir):
        resolved_cache_root = resolve_collision_cache_root(inputs)
        mapping, dynamics, collisions = add_entities(
            inputs,
            products,
            tree,
            model_folder,
            support_entity="source_support",
            coacd_workers=coacd_workers,
        )

    fit_ids = list(map(str, products["fit"]["object_ids"]))
    for entity, spec in document["entities"].items():
        pose = products["fit"]["T_world_object"][fit_ids.index(spec["asset_id"]), 0]
        body = tree.find(".//body[@name='%s']" % mapping[entity]["body_name"])
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).reshape(9))
        body.set("pos", fmt(pose[:3, 3]))
        body.set("quat", fmt(quat))

    try:
        from pass1.scene_adapter.passive_equilibrium import calibrate_passive_joint_equilibrium_xml
    except ImportError:
        from scene_adapter.passive_equilibrium import calibrate_passive_joint_equilibrium_xml
    eq_audit = calibrate_passive_joint_equilibrium_xml(tree, model_folder, document, products, mapping)
    if eq_audit.get("joints"):
        write_json(model_folder / "PASSIVE_EQUILIBRIUM_AUDIT.json", eq_audit)
        dynamics["_passive_joint_equilibrium"] = eq_audit

    model_path = model_folder / "scene.xml"
    ET.indent(tree)
    ET.ElementTree(tree).write(model_path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(model_path))

    failures: list[dict[str, Any]] = []
    initial_support_passed = True
    try:
        initial_support_report = check_initial_support(inputs, products)
    except ConversionQualityError as exc:
        initial_support_passed = False
        initial_support_report = exc.quality_check
        failures.append({"stage": "initial_support_check", "reason": str(exc)})

    data = mujoco.MjData(model)
    for entity, spec in document["entities"].items():
        if mapping[entity]["kind"] != "free":
            continue
        body_id = model.body(mapping[entity]["body_name"]).id
        joint_id = int(model.body_jntadr[body_id])
        pose = products["fit"]["T_world_object"][fit_ids.index(spec["asset_id"]), 0]
        set_free(model, data, joint_id, pose, native=True)
    expected_pj_t0 = discover_model_passive_scalar_joints(model)
    _, pj_pos_t0, pj_qadrs_t0 = resolve_reference_passive_joints(
        model,
        products,
        expected_names=expected_pj_t0,
        expected_frames=len(products["frames"]),
        strict=True,
    )
    if pj_qadrs_t0:
        apply_reference_passive_joints(model, data, pj_qadrs_t0, pj_pos_t0[0])
    mujoco.mj_forward(model, data)

    calibration = copy.deepcopy(document["initial_calibration"])
    calibration.pop("adjacent_hand_body_pairs", None)
    calibration["hand_body_names"] = [PREFLIGHT_HAND_PLACEHOLDER_BODY]
    cal_entries = {
        name: {
            "body_name": mapping[name]["body_name"],
            "kind": spec.get("kind"),
            "initial_support": spec["initial_support"],
        }
        for name, spec in document["entities"].items()
    }
    calibration["entities"] = {
        name: {
            "body_name": cal_entries[name]["body_name"],
            "initial_support": cal_entries[name]["initial_support"],
        }
        for name in topological_calibration_order(cal_entries)
    }

    cal_passed = False
    opening_sync_report: dict[str, Any] = {}
    if initial_support_passed:
        try:
            cal_report = _frozen_reset_mod.calibrate_initial_state(model, data, calibration)
            cal_passed = True
            opening_sync_report = synchronize_formal_reset(
                model, data, document, products, mapping, calibration
            )
            initial_calibration_report = {"passed": True, **cal_report}
        except _frozen_reset_mod.InitialCalibrationError as exc:
            initial_calibration_report = exc.report()
            failures.append({"stage": "initial_calibration", "reason": str(exc)})
    else:
        initial_calibration_report = {
            "passed": False,
            "skipped": True,
            "reason": "Skipped because initial_support_check failed",
        }

    sweep = _run_non_hand_penetration_sweep(model, document, products, mapping)
    if not sweep["passed"]:
        failures.append(
            {
                "stage": "non_hand_native_sweep",
                "reason": (
                    f"Non-hand native penetration sweep exceeded limits "
                    f"(max_excess_m={sweep['max_excess_m']:.6f}, failures={sweep['failure_count']})"
                ),
                "max_excess_m": sweep["max_excess_m"],
                "failure_count": sweep["failure_count"],
            }
        )

    articulated_compile_verify: dict[str, Any] = {"passed": True, "mechanisms": [], "failures": []}
    if articulated_fold_records:
        q_ref_by_j: dict[str, np.ndarray] = {}
        t_pc_src_by_j: dict[str, np.ndarray] = {}
        joint_fold_records: list[dict[str, Any]] = []
        rigid_fold_records: list[dict[str, Any]] = []
        pre_idx = {oid: i for i, oid in enumerate(pre_fold_object_ids)}
        for rec in articulated_fold_records:
            jname = rec.get("joint_name")
            if not jname or str(rec.get("joint_type")) == "rigid_attached":
                rigid_fold_records.append(rec)
                continue
            jname = str(jname)
            col_i = passive_joint_names.index(jname)
            q_ref_by_j[jname] = np.asarray(passive_joint_positions[:, col_i], dtype=np.float64)
            p_tr = pre_fold_poses[:, pre_idx[str(rec["parent_id"])]]
            c_tr = pre_fold_poses[:, pre_idx[str(rec["child_id"])]]
            t_pc_src_by_j[jname] = compute_relative_trajectory(p_tr, c_tr)
            joint_fold_records.append(rec)
        if joint_fold_records:
            articulated_compile_verify = verify_compiled_articulated_mechanisms(
                model,
                mechanism_records=joint_fold_records,
                q_ref_by_joint=q_ref_by_j,
                T_parent_child_source_by_joint=t_pc_src_by_j,
                initial_data=data if cal_passed else None,
                run_mobility_check=True,
                run_settle_check=bool(cal_passed),
            )
        if rigid_fold_records:
            rigid_checks = []
            d_rk = mujoco.MjData(model)
            mujoco.mj_resetData(model, d_rk)
            mujoco.mj_kinematics(model, d_rk)
            for rec in rigid_fold_records:
                p_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"rgb_entity_{rec['parent_id']}"))
                c_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(rec["body_name"])))
                ok_rb = p_bid >= 0 and c_bid >= 0 and int(model.body_parentid[c_bid]) == p_bid and int(model.body_jntnum[c_bid]) == 0
                rigid_checks.append({"body_name": rec["body_name"], "parent_id": rec["parent_id"], "passed": bool(ok_rb)})
                if not ok_rb:
                    articulated_compile_verify["passed"] = False
                    articulated_compile_verify["failures"].append(
                        {"body_name": rec["body_name"], "reason": "rigid_attached_body_compile_mismatch"}
                    )
            articulated_compile_verify["rigid_attachments"] = rigid_checks
        if not articulated_compile_verify["passed"]:
            failures.append(
                {
                    "stage": "articulated_compile_verification",
                    "reason": (
                        "Post-compile articulated mechanism verification failed: "
                        f"{articulated_compile_verify['failures']}"
                    ),
                }
            )

    passed = bool(
        initial_support_passed
        and cal_passed
        and sweep["passed"]
        and articulated_compile_verify["passed"]
    )
    collision_summary = {
        name: {
            "method": entry.get("method"),
            "part_count": entry.get("part_count"),
            "reused": entry.get("reused"),
            "cache_key": entry.get("cache_key"),
        }
        for name, entry in collisions.items()
    }
    receipt: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "status": "preflight_passed" if passed else "preflight_failed",
        "passed": passed,
        "clip_dir": str(cdir),
        "deployment": artifact(dep_path),
        "physics_contact_profile": contact_profile,
        "world_up_alignment": {
            "requested_mode": up_axis_req,
            "resolved_up_axis": resolved_up_axis,
            "resolution_basis": up_resolution_basis,
            "applied_rotation": bool(applied_up_rotation),
        },
        "support_height_m": float(z_table),
        "support_height_source": support_source,
        "collision_cache_root": None if resolved_cache_root is None else str(resolved_cache_root),
        "entities": {
            name: {
                "kind": spec["kind"],
                "role": spec["role"],
                "initial_support": spec["initial_support"],
                "mass_kg": dynamics.get(name, {}).get("mass_kg"),
            }
            for name, spec in entities_doc.items()
        },
        "collision_summary": collision_summary,
        "initial_support_check": initial_support_report,
        "initial_calibration": initial_calibration_report,
        "opening_reference_sync": opening_sync_report,
        "non_hand_native_sweep": sweep,
        "articulated_mechanisms": articulated_fold_records,
        "articulated_compile_verification": articulated_compile_verify,
        "auto_mechanism_report": auto_mech_report_rec,
        "mechanism_spec": mech_spec_rec,
        "ambiguous_mechanism_pairs": ambiguous_mech_pairs,
        "failures": failures,
        "wall_seconds": float(time.monotonic() - started),
    }
    write_json(out / "GEOMETRY_PREFLIGHT_RECEIPT.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, type=Path, help="Canonical operation_library_v1 mocap clip directory")
    parser.add_argument("--deployment", required=True, type=Path, help="Path to DEPLOYMENT.json")
    parser.add_argument("--out", required=True, type=Path, help="Fresh preflight output directory")
    parser.add_argument("--scene-config", type=Path, default=None, help="Optional scene config.json")
    parser.add_argument("--object-meshes", type=Path, default=None, help="Optional object meshes JSON")
    parser.add_argument(
        "--articulated-mechanisms",
        type=str,
        default=None,
        help="Optional 'auto', JSON path, or inline JSON list declaring 1-DoF parent-child articulated mechanisms",
    )
    parser.add_argument(
        "--ambiguous-mechanism-policy",
        choices=list(VALID_AMBIGUOUS_POLICIES),
        default="keep_free_with_receipt",
        help="How to handle AMBIGUOUS pairs under --articulated-mechanisms auto (default: keep_free_with_receipt)",
    )
    parser.add_argument("--support-height-m", type=float, default=None, help="Optional explicit support Z height")
    parser.add_argument("--real-rgb-config", type=str, default=None, help="Optional real RGB config for camera up-axis inference")
    parser.add_argument(
        "--source-up-axis",
        choices=list(VALID_SOURCE_UP_AXIS_MODES),
        default="auto",
        help="World vertical up axis of the input mocap clip (default: auto)",
    )
    parser.add_argument(
        "--physics-contact-profile",
        choices=list(PHYSICS_CONTACT_PROFILES),
        default=None,
        help="Optional target physics contact profile",
    )
    parser.add_argument(
        "--collision-cache-dir",
        type=Path,
        default=None,
        help="Optional explicit shared CoACD collision cache directory",
    )
    parser.add_argument(
        "--coacd-workers",
        type=int,
        default=None,
        help="Optional bounded CoACD worker count",
    )
    args = parser.parse_args(argv)

    result = run_geometry_preflight(
        args.clip,
        args.deployment,
        args.out,
        scene_config=args.scene_config,
        object_meshes=_load_object_meshes_arg(args.object_meshes),
        articulated_mechanisms=_load_articulated_mechanisms_arg(args.articulated_mechanisms),
        ambiguous_mechanism_policy=args.ambiguous_mechanism_policy,
        support_height_m=args.support_height_m,
        source_up_axis=args.source_up_axis,
        real_rgb_config=_load_real_rgb_config_arg(args.real_rgb_config),
        physics_contact_profile=args.physics_contact_profile,
        collision_cache_dir=args.collision_cache_dir,
        coacd_workers=args.coacd_workers,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
