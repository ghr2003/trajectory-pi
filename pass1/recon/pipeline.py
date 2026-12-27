"""Clean 6-stage reconstruction orchestrator for Track 2 (rgbd) and Track 3 (monocular_rgb).

Pipeline stages:
  A. Scene geometry + Z-up tabletop alignment (``scene_geometry.py``)
  B. Open-vocabulary object discovery + SAM3 video masks + deterministic overlap dedup (``object_discovery.py``)
  C. 3D asset builder: supplied CAD bypass | Hunyuan3D-2.1/TRELLIS.2 + CoACD SSOT (``asset_builder.py``)
  D. 6-DoF rigid tracking + 1-DoF articulated discovery & mechanism_fit SSOT (``pose_tracker.py``)
  E. HaWoR hand recovery + depth/global-scale & object-centric contact alignment (``hand_contact_aligner.py``)
  F. Strictly read-only pure-object MuJoCo verification (``scene_verifier.py``) + on-demand white-box
     Scene Prelude Agent with sandboxed Blender 4.5 geometry editing (``scene_prelude_agent.py``)
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pass1.intake.inspect import InputCapabilities
from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    ReconPolicyConfig,
    resolve_physics_gate_params_from_deployment,
)
from pass1.intake.router import TrackDecision
from pass1.recon.asset_auditor import apply_asset_audit_rebuilds
from pass1.recon.asset_builder import ensure_final_coacd_hulls, run_asset_builder_stage
from pass1.recon.contracts import BuiltObjectAsset, ObjectDiscoveryArtifact, RECON_BUNDLE_SCHEMA, SceneGeometryArtifact
from pass1.recon.frame_selector import apply_best_frame_overrides
from pass1.recon.hand_contact_aligner import run_hand_contact_stage
from pass1.recon.object_discovery import run_object_discovery_stage
from pass1.recon.pose_tracker import run_pose_tracking_stage
from pass1.recon.scene_geometry import run_scene_geometry_stage
from pass1.recon.scene_ops import SceneEditState, scale_object_geometry_and_mechanisms
from pass1.recon.scene_prelude_agent import run_scene_prelude_repair
from pass1.recon.trajectory_feasibility import project_trajectories_above_worktop


def _list_frame_paths(frames_dir: Path, expected_count: int) -> list[Path]:
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("*.png"))
    if len(frame_paths) != int(expected_count):
        raise ValueError(
            f"Frame count mismatch under {frames_dir}: found {len(frame_paths)} images vs expected {expected_count}"
        )
    return frame_paths


def _preload_json_mapping(raw: str | Path | Mapping[str, Any] | None, *, label: str) -> Mapping[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return raw
    p = Path(raw).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"{label} file not found: {p}")

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"{label} contains non-standard JSON constant {token!r}")

    parsed = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{label} must contain a JSON object, got {type(parsed).__name__}")
    return parsed


def run_reconstruction(
    *,
    capabilities: InputCapabilities,
    track_decision: TrackDecision,
    deployment: Mapping[str, Any],
    out_dir: str | Path,
    supplied_meshes: str | Path | Mapping[str, Any] | None = None,
    object_prompts: Sequence[Mapping[str, Any]] | None = None,
    hand_sides: Sequence[str] | None = None,
    support_height_m: float | None = None,
    max_frames: int | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    vlm_config: Mapping[str, Any] | None = None,
    vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    frame_selector_vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    asset_audit_vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    deployment_path: str | Path | None = None,
    stop_after_stage_b: bool = False,
    resume_from_stage_c: bool = False,
    best_frames_json: str | Path | Mapping[str, Any] | None = None,
    stop_after_stage_c: bool = False,
    resume_from_stage_d: bool = False,
    asset_audit_json: str | Path | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Stages A->F cleanly (with optional Stage-B / Stage-C pause & resume) and return ``recon_bundle``."""
    del support_height_m
    if stop_after_stage_b and stop_after_stage_c:
        raise ValueError("stop_after_stage_b and stop_after_stage_c are mutually exclusive")
    if resume_from_stage_c and resume_from_stage_d:
        raise ValueError("resume_from_stage_c and resume_from_stage_d are mutually exclusive")
    if stop_after_stage_b and (resume_from_stage_c or resume_from_stage_d):
        raise ValueError("stop_after_stage_b and resume_from_stage_c/resume_from_stage_d are mutually exclusive")
    if stop_after_stage_c and resume_from_stage_d:
        raise ValueError("stop_after_stage_c and resume_from_stage_d are mutually exclusive")
    if stop_after_stage_b and (best_frames_json is not None or asset_audit_json is not None):
        raise ValueError("best_frames_json / asset_audit_json cannot be combined with stop_after_stage_b")
    if stop_after_stage_c and asset_audit_json is not None:
        raise ValueError("asset_audit_json cannot be combined with stop_after_stage_c")
    if resume_from_stage_d and best_frames_json is not None:
        raise ValueError("best_frames_json cannot be combined with resume_from_stage_d (Stage C already ran)")

    preloaded_best_frames = _preload_json_mapping(best_frames_json, label="best_frames_json")
    preloaded_asset_audit = _preload_json_mapping(asset_audit_json, label="asset_audit_json")

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    stage_a_dir = out / "stage_a_scene_geom"
    stage_b_dir = out / "stage_b_discovery"
    stage_c_dir = out / "stage_c_assets"

    if resume_from_stage_c or resume_from_stage_d:
        t0 = time.monotonic()
        sg_json = stage_a_dir / "SCENE_GEOMETRY.json"
        od_json = stage_b_dir / "OBJECT_DISCOVERY.json"
        if not sg_json.is_file():
            raise FileNotFoundError(f"Cannot resume: missing {sg_json}")
        if not od_json.is_file():
            raise FileNotFoundError(f"Cannot resume: missing {od_json}")
        scene_geom = SceneGeometryArtifact.from_dict(json.loads(sg_json.read_text(encoding="utf-8")))
        discovery = ObjectDiscoveryArtifact.from_dict(json.loads(od_json.read_text(encoding="utf-8")))
        _list_frame_paths(Path(scene_geom.frames_dir), scene_geom.frame_count)
        timings["stage_ab_resume_load_s"] = round(time.monotonic() - t0, 3)
    else:
        # Stage A: Scene Geometry
        t0 = time.monotonic()
        scene_geom = run_scene_geometry_stage(
            capabilities=capabilities,
            track_decision=track_decision,
            deployment=deployment,
            out_dir=stage_a_dir,
            policy=policy,
            max_frames=max_frames,
        )
        timings["stage_a_scene_geom_s"] = round(time.monotonic() - t0, 3)

        # Stage B: Open-Vocabulary Object Discovery + SAM3 Propagation + Deterministic Overlap Dedup + Contact Sheets
        t0 = time.monotonic()
        stage_b_kwargs: dict[str, Any] = {
            "scene_geom": scene_geom,
            "deployment": deployment,
            "out_dir": stage_b_dir,
            "object_prompts": object_prompts,
            "hand_sides": hand_sides,
            "policy": policy,
        }
        if stop_after_stage_b:
            stage_b_kwargs["skip_inline_vlm"] = True
        elif preloaded_best_frames is None and (frame_selector_vlm_runner is not None or vlm_config is not None):
            stage_b_kwargs["vlm_config"] = vlm_config
            stage_b_kwargs["vlm_runner"] = frame_selector_vlm_runner
        discovery = run_object_discovery_stage(**stage_b_kwargs)
        timings["stage_b_discovery_s"] = round(time.monotonic() - t0, 3)

        if stop_after_stage_b:
            fs_manifest_p = stage_b_dir / "frame_selector" / "FRAME_SELECTOR_MANIFEST.json"
            return {
                "schema": RECON_BUNDLE_SCHEMA,
                "status": "stopped_after_stage_b",
                "track": track_decision.track,
                "scene_geometry_json": str(stage_a_dir / "SCENE_GEOMETRY.json"),
                "object_discovery_json": str(stage_b_dir / "OBJECT_DISCOVERY.json"),
                "frame_selector_manifest": str(fs_manifest_p) if fs_manifest_p.is_file() else None,
                "stage_timings_s": timings,
            }

    if preloaded_best_frames is not None:
        t0 = time.monotonic()
        frame_paths = _list_frame_paths(Path(scene_geom.frames_dir), scene_geom.frame_count)
        discovery = apply_best_frame_overrides(
            discovery_dir=stage_b_dir,
            frame_paths=frame_paths,
            selections_doc=preloaded_best_frames,
            discovery=discovery,
        )
        timings["stage_b_frame_override_s"] = round(time.monotonic() - t0, 3)

    if resume_from_stage_d:
        t0 = time.monotonic()
        pre_ba_json = stage_c_dir / "BUILT_ASSETS_PRE_AUDIT.json"
        ba_json = pre_ba_json if (preloaded_asset_audit is not None and pre_ba_json.is_file()) else (stage_c_dir / "BUILT_ASSETS.json")
        if not ba_json.is_file():
            raise FileNotFoundError(f"Cannot resume from Stage D: missing {ba_json}")
        raw_assets = json.loads(ba_json.read_text(encoding="utf-8"))
        if not isinstance(raw_assets, list):
            raise ValueError(f"{ba_json.name} must contain a JSON list, got {type(raw_assets).__name__}")
        assets = [BuiltObjectAsset.from_dict(item) for item in raw_assets]
        timings["stage_c_resume_load_s"] = round(time.monotonic() - t0, 3)
    else:
        # Stage C: 3D Asset Builder (Supplied CAD bypass | Hunyuan3D-2.1/TRELLIS.2 + CoACD SSOT + Audit Cards)
        t0 = time.monotonic()
        stage_c_kwargs: dict[str, Any] = {
            "scene_geom": scene_geom,
            "discovery": discovery,
            "track_decision": track_decision,
            "deployment": deployment,
            "out_dir": stage_c_dir,
            "supplied_meshes": supplied_meshes,
            "policy": policy,
            "blender_bin": blender_bin,
        }
        if stop_after_stage_c:
            stage_c_kwargs["skip_inline_vlm"] = True
        elif preloaded_asset_audit is None and (asset_audit_vlm_runner is not None or vlm_config is not None):
            stage_c_kwargs["vlm_config"] = vlm_config
            stage_c_kwargs["vlm_runner"] = asset_audit_vlm_runner
        assets = run_asset_builder_stage(**stage_c_kwargs)
        timings["stage_c_assets_s"] = round(time.monotonic() - t0, 3)

        if stop_after_stage_c:
            aa_manifest_p = stage_c_dir / "asset_audit" / "ASSET_AUDIT_MANIFEST.json"
            return {
                "schema": RECON_BUNDLE_SCHEMA,
                "status": "stopped_after_stage_c",
                "track": track_decision.track,
                "scene_geometry_json": str(stage_a_dir / "SCENE_GEOMETRY.json"),
                "object_discovery_json": str(stage_b_dir / "OBJECT_DISCOVERY.json"),
                "built_assets_json": str(stage_c_dir / "BUILT_ASSETS.json"),
                "asset_audit_manifest": str(aa_manifest_p) if aa_manifest_p.is_file() else None,
                "stage_timings_s": timings,
            }

    if preloaded_asset_audit is not None:
        t0 = time.monotonic()
        assets, _audit_applied = apply_asset_audit_rebuilds(
            assets_dir=stage_c_dir,
            assets=assets,
            audit_doc=preloaded_asset_audit,
            deployment=deployment,
            policy=policy,
            blender_bin=blender_bin,
            track=str(track_decision.track),
            scene_geom=scene_geom,
            discovery=discovery,
        )
        timings["stage_c_asset_audit_rebuild_s"] = round(time.monotonic() - t0, 3)

    # Stage D: 6-DoF Rigid Tracking + 1-DoF Articulated mechanism_fit / tournament SSOT
    t0 = time.monotonic()
    pose_tracks = run_pose_tracking_stage(
        scene_geom=scene_geom,
        discovery=discovery,
        assets=assets,
        deployment=deployment,
        out_dir=out / "stage_d_pose_tracks",
        policy=policy,
    )
    timings["stage_d_pose_tracks_s"] = round(time.monotonic() - t0, 3)

    # Stage E: HaWoR Hand Recovery + Depth/Global-Scale & Object-Centric Contact Alignment
    t0 = time.monotonic()
    eff_hand_sides = list(hand_sides) if hand_sides else (list(discovery.hand_sides) if discovery.hand_sides else None)
    hand_art, global_scale = run_hand_contact_stage(
        scene_geom=scene_geom,
        assets=assets,
        pose_tracks=pose_tracks,
        track_decision=track_decision,
        deployment=deployment,
        out_dir=out / "stage_e_hand_contact",
        hand_sides=eff_hand_sides,
        policy=policy,
    )
    timings["stage_e_hand_contact_s"] = round(time.monotonic() - t0, 3)

    # Load unified arrays & apply coherent Track-3 global scale via SSOT scale_object_geometry_and_mechanisms
    with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
        T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)
        timestamps_s = np.asarray(cz["timestamps_s"], dtype=np.float64)
        K = np.asarray(cz["K"], dtype=np.float64)
    with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
        depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
    with np.load(pose_tracks.tracks_npz_path, allow_pickle=False) as pz:
        T_wo = np.asarray(pz["T_world_object"], dtype=np.float64)
        T_wo_rigid_raw = (
            np.asarray(pz["orig_T_world_object_rigid"], dtype=np.float64)
            if "orig_T_world_object_rigid" in pz
            else T_wo.copy()
        )
        obs_mask = np.asarray(pz["object_observed_mask"], dtype=bool)
        obj_conf = np.asarray(pz["object_confidence"], dtype=np.float64)
    with np.load(hand_art.hands_npz_path, allow_pickle=False) as hz:
        hand_kp_world = np.asarray(hz["hand_keypoints_21_world"], dtype=np.float64)
        hand_kp_world_pre_contact = (
            np.asarray(hz["hand_keypoints_21_world_pre_contact"], dtype=np.float64)
            if "hand_keypoints_21_world_pre_contact" in hz
            else hand_kp_world.copy()
        )
        hands_valid = np.asarray(hz["hands_valid"], dtype=bool)
        hand_conf = np.asarray(hz["hand_confidence"], dtype=np.float64)

    pj_names = list(pose_tracks.passive_joint_names)
    pj_pos: np.ndarray | None = None
    if pose_tracks.passive_joint_positions_npz and Path(pose_tracks.passive_joint_positions_npz).is_file():
        with np.load(pose_tracks.passive_joint_positions_npz, allow_pickle=False) as pjz:
            pj_pos = np.asarray(pjz["passive_joint_positions"], dtype=np.float64).copy()

    articulated_parts_final = copy.deepcopy(pose_tracks.articulated_parts_by_parent)
    object_meshes_final: dict[str, str] = {}
    object_mesh_sources: dict[str, str] = {}
    object_coacd_hulls_final: dict[str, list[str]] = {}
    object_masses_final: dict[str, float] = {}
    child_coacd_hulls_final: dict[str, dict[str, list[str]]] = {}
    orig_whole_mesh_paths: dict[str, str] = {}
    orig_whole_coacd_hulls: dict[str, list[str]] = {}
    apply_mono_scale = track_decision.track == "monocular_rgb" and abs(global_scale - 1.0) > 1e-4

    if apply_mono_scale:
        T_wc = T_wc.copy()
        T_wc[:, :3, 3] *= global_scale
        T_wo = T_wo.copy()
        T_wo[:, :, :3, 3] *= global_scale
        T_wo_rigid_raw = T_wo_rigid_raw.copy()
        T_wo_rigid_raw[:, :, :3, 3] *= global_scale
        depth_maps = depth_maps * global_scale

    scaled_dir = out / "stage_e_scaled_meshes"
    for a in assets:
        oid = a.entity_id
        artic_meta = (pose_tracks.per_object_metrics.get(oid) or {}).get("articulated_fit")
        switched_to_base = (
            isinstance(artic_meta, Mapping)
            and bool(artic_meta.get("base_mesh_path"))
            and Path(str(artic_meta["base_mesh_path"])).is_file()
        )
        parent_src_mesh = Path(str(artic_meta["base_mesh_path"])).resolve() if switched_to_base else Path(a.mesh_path).resolve()

        if apply_mono_scale and a.mesh_source != "supplied_cad_mesh":
            scaled = scale_object_geometry_and_mechanisms(
                oid=oid,
                scale=global_scale,
                mesh_source=a.mesh_source,
                parent_mesh_path=parent_src_mesh,
                parent_coacd_hulls=[],
                articulated_parts=articulated_parts_final.get(oid),
                child_coacd_hulls=None,
                passive_joint_names=pj_names,
                passive_joint_positions=pj_pos,
                out_dir=scaled_dir,
                deployment=deployment,
            )
            object_meshes_final[oid] = scaled["mesh_path"]
            if oid in articulated_parts_final:
                articulated_parts_final[oid] = scaled["articulated_parts"]
            if scaled["passive_joint_positions"] is not None:
                pj_pos = scaled["passive_joint_positions"]

            # Also scale the original whole mesh so lossless articulated->rigid reversion stays in global_scale!
            if switched_to_base:
                orig_scaled = scale_object_geometry_and_mechanisms(
                    oid=f"{oid}_orig_whole",
                    scale=global_scale,
                    mesh_source=a.mesh_source,
                    parent_mesh_path=Path(a.mesh_path).resolve(),
                    parent_coacd_hulls=[],
                    articulated_parts=None,
                    child_coacd_hulls=None,
                    passive_joint_names=(),
                    passive_joint_positions=None,
                    out_dir=scaled_dir / "orig_whole",
                    deployment=deployment,
                )
                orig_whole_mesh_paths[oid] = orig_scaled["mesh_path"]
            else:
                orig_whole_mesh_paths[oid] = scaled["mesh_path"]
        else:
            object_meshes_final[oid] = str(parent_src_mesh)
            orig_whole_mesh_paths[oid] = str(Path(a.mesh_path).resolve())

        object_mesh_sources[oid] = a.mesh_source

    # R8 SSOT: Run convex collision decomposition ONCE per finalized, post-scale visual mesh right
    # before Stage F / Stage 3 (zero premature Stage-C CoACD, deduplicated across orig_whole/parent,
    # automatically hitting R7.19 exact-convex fastpath or shared CoACD cache).
    (
        object_coacd_hulls_final,
        orig_whole_coacd_hulls,
        child_coacd_hulls_final,
        object_masses_final,
    ) = ensure_final_coacd_hulls(
        object_ids=[a.entity_id for a in assets],
        object_meshes_final=object_meshes_final,
        orig_whole_mesh_paths=orig_whole_mesh_paths,
        articulated_parts_final=articulated_parts_final,
        deployment=deployment,
        out_dir=out,
        policy=policy,
    )

    # Load Stage-B masks for 2D reprojection anti-cheat guard & Blender split DP fitting
    from pass1.frontend.components import sha as _file_sha
    from pass1.recon.scene_prelude_agent import _bool_array_sha256

    obj_masks_by_id: dict[str, np.ndarray] = {}
    obj_mask_refs: dict[str, dict[str, Any]] = {}
    for d in discovery.objects:
        mp = Path(d.mask_npz_path).resolve()
        if mp.is_file():
            with np.load(mp, allow_pickle=False) as mz:
                arr_m = np.asarray(mz["masks"], dtype=bool)
                obj_masks_by_id[d.entity_id] = arr_m
            obj_mask_refs[d.entity_id] = {
                "path": str(mp),
                "sha256": _file_sha(mp),
                "key": "masks",
                "array_sha256": _bool_array_sha256(arr_m),
            }
    depth_npz_p = Path(scene_geom.depth_maps_npz).resolve()
    depth_maps_ref: dict[str, Any] | None = (
        {
            "path": str(depth_npz_p),
            "sha256": _file_sha(depth_npz_p),
            "key": "depth_m",
            "scale": float(global_scale) if apply_mono_scale else 1.0,
        }
        if depth_npz_p.is_file()
        else None
    )

    # White-box bounded metric worktop non-penetration projection (post global_scale, pre Stage F)
    phys_gate = resolve_physics_gate_params_from_deployment(deployment)
    T_wo, worktop_proj_receipt = project_trajectories_above_worktop(
        T_wo,
        pose_tracks.object_ids,
        object_meshes_final,
        timestamps_s,
        articulated_parts_by_parent=articulated_parts_final,
        passive_joint_names=pj_names,
        passive_joint_positions=pj_pos,
        obj_masks_by_id=obj_masks_by_id,
        T_world_camera=T_wc,
        K=K,
        phys=phys_gate,
        policy=policy,
    )
    projected_oids_set = set(worktop_proj_receipt.get("projected_oids") or ())
    if projected_oids_set:
        T_wo_rigid_raw = T_wo_rigid_raw.copy()
        for oi, oid in enumerate(pose_tracks.object_ids):
            if oid in projected_oids_set and not articulated_parts_final.get(oid):
                T_wo_rigid_raw[oi] = T_wo[oi].copy()

    orig_T_wo_rigid = {
        oid: T_wo_rigid_raw[oi].copy() for oi, oid in enumerate(pose_tracks.object_ids)
    }
    initial_T_wo_by_oid = {
        oid: T_wo[oi].copy() for oi, oid in enumerate(pose_tracks.object_ids)
    }

    init_state = SceneEditState(
        object_ids=list(pose_tracks.object_ids),
        object_meshes=object_meshes_final,
        object_coacd_hulls=object_coacd_hulls_final,
        object_mesh_sources=object_mesh_sources,
        object_masses_kg=object_masses_final,
        T_world_object=T_wo,
        object_observed_mask=obs_mask,
        object_confidence=obj_conf,
        timestamps_s=timestamps_s,
        K=K,
        T_world_camera=T_wc,
        image_size_wh=list(scene_geom.image_size_wh),
        articulated_parts_by_parent=articulated_parts_final,
        child_coacd_hulls=child_coacd_hulls_final,
        passive_joint_names=pj_names,
        passive_joint_positions=pj_pos,
        orig_whole_mesh_paths=orig_whole_mesh_paths,
        orig_whole_coacd_hulls=orig_whole_coacd_hulls,
        orig_T_wo_rigid=orig_T_wo_rigid,
        initial_T_wo_by_oid=initial_T_wo_by_oid,
        frames_dir=str(scene_geom.frames_dir),
        depth_maps=(None if depth_maps_ref is not None else depth_maps),
        depth_maps_ref=depth_maps_ref,
        obj_masks_by_id=obj_masks_by_id,
        obj_mask_refs=obj_mask_refs,
        hand_keypoints_21_world=hand_kp_world,
        hand_keypoints_21_world_pre_contact=hand_kp_world_pre_contact,
        hands_valid=hands_valid,
        has_contact_span=bool(hand_art.has_contact_span),
        track=str(track_decision.track),
    )

    recon_meta_ckpt = {
        "video_path": scene_geom.video_path,
        "fps": scene_geom.fps,
        "hand_sides": list(hand_art.hand_sides),
        "support_plane_observed": scene_geom.support_plane_observed,
        "support_plane_details": {
            "backend": scene_geom.backend_name,
            "inliers": scene_geom.support_plane_inliers,
            "residual_m": scene_geom.support_plane_residual_m,
        },
        "track_decision": track_decision.to_dict(),
        "partial_asset_elevations": list(track_decision.partial_asset_elevations),
        "skipped_stages": list(track_decision.skipped_stages),
        "stage_timings_s": dict(timings),
        "recon_metadata": {
            "scene_geom_backend": scene_geom.backend_name,
            "discovery_backend": discovery.discovery_backend,
            "segmentation_backend": discovery.segmentation_backend,
            "tracker_backend": pose_tracks.tracker_backend,
            "hand_backend": hand_art.hand_backend,
            "global_scale_applied": hand_art.global_scale_applied,
            "global_scale_basis": hand_art.global_scale_basis,
            "worktop_projection": worktop_proj_receipt,
        },
    }

    # Stage F: Strictly read-only pure-object MuJoCo verifier + on-demand Scene Prelude Agent
    t0 = time.monotonic()
    stage_f_dir = out / "stage_f_physics_verify"
    final_state, physics_report = run_scene_prelude_repair(
        init_state,
        deployment=deployment,
        out_dir=stage_f_dir,
        policy=policy,
        blender_bin=blender_bin,
        vlm_config=vlm_config,
        vlm_runner=vlm_runner,
        deployment_path=deployment_path,
        recon_meta=recon_meta_ckpt,
    )
    timings["stage_f_physics_verify_s"] = round(time.monotonic() - t0, 3)
    timings["total_recon_s"] = round(sum(timings.values()), 3)

    ckpt_file = stage_f_dir / "STAGE_F_CHECKPOINT.json"
    recon_summary = {
        "schema": RECON_BUNDLE_SCHEMA,
        "track": track_decision.track,
        "scene_geometry": scene_geom.to_dict(),
        "discovery": discovery.to_dict(),
        "pose_tracks": pose_tracks.to_dict(),
        "hand_contact": hand_art.to_dict(),
        "worktop_projection": worktop_proj_receipt,
        "physics_verification": physics_report,
        "stage_f_checkpoint": str(ckpt_file) if ckpt_file.is_file() else None,
        "stage_timings_s": timings,
    }
    (out / "RECON_SUMMARY.json").write_text(json.dumps(recon_summary, indent=2) + "\n", encoding="utf-8")

    return {
        "schema": RECON_BUNDLE_SCHEMA,
        "track": str(track_decision.track),
        "video_path": scene_geom.video_path,
        "fps": scene_geom.fps,
        "timestamps_s": final_state.timestamps_s,
        "image_size_wh": list(final_state.image_size_wh),
        "K": final_state.K,
        "T_world_camera": final_state.T_world_camera,
        "object_ids": list(final_state.object_ids),
        "object_meshes": dict(final_state.object_meshes),
        "object_coacd_hulls": {k: list(v) for k, v in final_state.object_coacd_hulls.items()},
        "object_mesh_sources": dict(final_state.object_mesh_sources),
        "object_masses_kg": dict(final_state.object_masses_kg),
        "T_world_object": final_state.T_world_object,
        "object_observed_mask": final_state.object_observed_mask,
        "object_confidence": final_state.object_confidence,
        "hand_sides": list(hand_art.hand_sides),
        "hand_keypoints_21_world": (
            final_state.hand_keypoints_21_world
            if final_state.hand_keypoints_21_world is not None
            else hand_kp_world
        ),
        "hand_keypoints_21_world_pre_contact": (
            final_state.hand_keypoints_21_world_pre_contact
            if final_state.hand_keypoints_21_world_pre_contact is not None
            else hand_kp_world_pre_contact
        ),
        "hands_valid": hands_valid,
        "hand_confidence": hand_conf,
        "passive_joint_names": list(final_state.passive_joint_names),
        "passive_joint_positions": final_state.passive_joint_positions,
        "articulated_parts_by_parent": final_state.articulated_parts_by_parent,
        "support_plane_observed": scene_geom.support_plane_observed,
        "support_plane_details": recon_meta_ckpt["support_plane_details"],
        "physics_verification": physics_report,
        "stage_f_checkpoint": str(ckpt_file) if ckpt_file.is_file() else None,
        "stage_timings_s": timings,
        "recon_metadata": recon_meta_ckpt["recon_metadata"],
    }
