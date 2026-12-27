"""Modular Track-2 (RGB-D) and Track-3 (Monocular RGB) 3D scene reconstruction & physical verification."""
from __future__ import annotations

from .asset_auditor import (
    ASSET_AUDIT_MANIFEST_SCHEMA,
    ASSET_AUDIT_RESULT_SCHEMA,
    apply_asset_audit_rebuilds,
    audit_assets_with_vlm,
    build_asset_audit_cards,
    compute_observed_cloud_pca_extents,
)
from .asset_builder import run_asset_builder_stage
from .contracts import (
    BuiltObjectAsset,
    DiscoveredObject,
    HandContactArtifact,
    ObjectDiscoveryArtifact,
    ObjectPoseTracksArtifact,
    PhysicsVerificationReport,
    SceneGeometryArtifact,
)
from .blender_mesh_editor import (
    BlenderMeshEditError,
    BlenderScriptSecurityError,
    audit_blender_script_ast,
    resolve_blender_bin,
    run_blender_mesh_edit,
    run_blender_mesh_split,
)
from .frame_selector import (
    FRAME_SELECTOR_MANIFEST_SCHEMA,
    FRAME_SELECTOR_RESULT_SCHEMA,
    apply_best_frame_overrides,
    build_object_contact_sheets,
    export_rgba_cutout,
    sample_candidate_frames,
    select_best_frames_with_vlm,
    select_fallback_best_frame,
)
from .hand_contact_aligner import (
    anchor_hands_to_rgbd_depth,
    estimate_robust_global_scale_from_hands_and_depth,
    refine_hand_object_contact_whitebox,
    run_hand_contact_stage,
    sync_hands_to_final_recon_scene,
)
from .object_discovery import deduplicate_discovered_mask_candidates, run_object_discovery_stage
from .physics_verifier import (
    ASSET_PROBE_REPORT_SCHEMA,
    AssetProbeConfig,
    URDFTopologyError,
    convert_urdf_to_mujoco_package,
    probe_mesh_cavity,
    run_standalone_asset_probes,
)
from .pipeline import run_reconstruction
from .pose_tracker import run_pose_tracking_stage
from .scene_geometry import (
    DepthSanityError,
    build_z_up_world_from_camera_plane,
    fit_tabletop_plane_ransac,
    run_scene_geometry_stage,
    stabilize_monocular_depth_temporally,
    unproject_depth_to_points,
    validate_metric_depth_maps,
)
from .scene_ops import SceneEditState, SceneOpError, scale_object_geometry_and_mechanisms
from .scene_prelude_agent import run_scene_prelude_repair
from .scene_verifier import verify_pure_object_scene

__all__ = [
    "ASSET_AUDIT_MANIFEST_SCHEMA",
    "ASSET_AUDIT_RESULT_SCHEMA",
    "ASSET_PROBE_REPORT_SCHEMA",
    "AssetProbeConfig",
    "BlenderMeshEditError",
    "BlenderScriptSecurityError",
    "BuiltObjectAsset",
    "DepthSanityError",
    "DiscoveredObject",
    "FRAME_SELECTOR_MANIFEST_SCHEMA",
    "FRAME_SELECTOR_RESULT_SCHEMA",
    "HandContactArtifact",
    "ObjectDiscoveryArtifact",
    "ObjectPoseTracksArtifact",
    "PhysicsVerificationReport",
    "SceneEditState",
    "SceneGeometryArtifact",
    "SceneOpError",
    "URDFTopologyError",
    "anchor_hands_to_rgbd_depth",
    "apply_asset_audit_rebuilds",
    "apply_best_frame_overrides",
    "audit_assets_with_vlm",
    "audit_blender_script_ast",
    "build_asset_audit_cards",
    "build_object_contact_sheets",
    "build_z_up_world_from_camera_plane",
    "compute_observed_cloud_pca_extents",
    "convert_urdf_to_mujoco_package",
    "deduplicate_discovered_mask_candidates",
    "estimate_robust_global_scale_from_hands_and_depth",
    "export_rgba_cutout",
    "fit_tabletop_plane_ransac",
    "probe_mesh_cavity",
    "refine_hand_object_contact_whitebox",
    "resolve_blender_bin",
    "run_asset_builder_stage",
    "run_blender_mesh_edit",
    "run_blender_mesh_split",
    "run_hand_contact_stage",
    "run_object_discovery_stage",
    "run_pose_tracking_stage",
    "run_reconstruction",
    "run_scene_geometry_stage",
    "run_scene_prelude_repair",
    "run_standalone_asset_probes",
    "sample_candidate_frames",
    "scale_object_geometry_and_mechanisms",
    "select_best_frames_with_vlm",
    "select_fallback_best_frame",
    "stabilize_monocular_depth_temporally",
    "sync_hands_to_final_recon_scene",
    "unproject_depth_to_points",
    "validate_metric_depth_maps",
    "verify_pure_object_scene",
]
