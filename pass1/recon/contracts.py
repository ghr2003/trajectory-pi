"""Single-source-of-truth (SSOT) stage contracts for Track 2 (rgbd) and Track 3 (monocular_rgb) reconstruction.

Stages:
  A. SceneGeometryArtifact   (metric RGB-D or VGGT + MoGe-2 Z-up tabletop world frame)
  B. ObjectDiscoveryArtifact (open-vocab VLM/motion discovery + SAM3 per-frame masks)
  C. BuiltObjectAsset        (supplied CAD bypass | Hunyuan3D-2.1/TRELLIS.2 + CoACD SSOT | 2-part articulated)
  D. ObjectPoseTracksArtifact(6-DoF rigid tracking + 1-DoF articulated mechanism_fit SSOT)
  E. HandContactArtifact     (HaWoR 21-kp + depth/global-scale & object-centric contact alignment)
  F. PhysicsVerificationReport(Same-source pure-object MuJoCo Verifier + on-demand Scene Prelude Agent)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping


def _strict_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_name} must be an integer (not bool), got {val!r}")
    return int(val)


def _strict_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name} must be a finite number (not bool), got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{field_name} must be finite, got {val!r}")
    return fv

RECON_BUNDLE_SCHEMA = "pass1.recon.scene_bundle.v1"
SCENE_GEOM_SCHEMA = "pass1.recon.scene_geometry.v1"
DISCOVERY_SCHEMA = "pass1.recon.object_discovery.v1"
ASSETS_SCHEMA = "pass1.recon.built_assets.v1"
POSE_TRACKS_SCHEMA = "pass1.recon.pose_tracks.v1"
HAND_CONTACT_SCHEMA = "pass1.recon.hand_contact.v1"
PHYSICS_VERIFICATION_SCHEMA = "pass1.recon.physics_verification.v1"


@dataclass
class SceneGeometryArtifact:
    video_path: str
    frames_dir: str
    depth_maps_npz: str
    fps: float
    frame_count: int
    image_size_wh: tuple[int, int]
    K: list[list[float]]  # 3x3
    T_world_camera_npz: str  # contains T_world_camera (N, 4, 4) & timestamps_s (N,)
    depth_source: str  # "metric_rgbd_sensor" | "monocular_estimated"
    depth_unit_validated: bool
    median_depth_m: float
    valid_depth_pixel_ratio: float
    support_plane_observed: bool
    support_plane_inliers: int
    support_plane_residual_m: float
    backend_name: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = SCENE_GEOM_SCHEMA
        return d

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "SceneGeometryArtifact":
        if not isinstance(doc, Mapping):
            raise ValueError(f"SceneGeometryArtifact payload must be a mapping, got {type(doc).__name__}")
        schema = doc.get("schema")
        if schema is not None and str(schema) != SCENE_GEOM_SCHEMA:
            raise ValueError(f"Unexpected SceneGeometryArtifact schema {schema!r}; expected {SCENE_GEOM_SCHEMA!r}")
        size_raw = doc["image_size_wh"]
        if not isinstance(size_raw, (list, tuple)) or len(size_raw) != 2:
            raise ValueError(f"Invalid image_size_wh in SceneGeometryArtifact: {size_raw!r}")
        return cls(
            video_path=str(doc["video_path"]),
            frames_dir=str(doc["frames_dir"]),
            depth_maps_npz=str(doc["depth_maps_npz"]),
            fps=_strict_float(doc["fps"], "fps"),
            frame_count=_strict_int(doc["frame_count"], "frame_count"),
            image_size_wh=(
                _strict_int(size_raw[0], "image_size_wh[0]"),
                _strict_int(size_raw[1], "image_size_wh[1]"),
            ),
            K=[[_strict_float(x, "K") for x in row] for row in doc["K"]],
            T_world_camera_npz=str(doc["T_world_camera_npz"]),
            depth_source=str(doc["depth_source"]),
            depth_unit_validated=bool(doc["depth_unit_validated"]),
            median_depth_m=_strict_float(doc["median_depth_m"], "median_depth_m"),
            valid_depth_pixel_ratio=_strict_float(doc["valid_depth_pixel_ratio"], "valid_depth_pixel_ratio"),
            support_plane_observed=bool(doc["support_plane_observed"]),
            support_plane_inliers=_strict_int(doc["support_plane_inliers"], "support_plane_inliers"),
            support_plane_residual_m=_strict_float(doc["support_plane_residual_m"], "support_plane_residual_m"),
            backend_name=str(doc["backend_name"]),
            notes=[str(x) for x in (doc.get("notes") or ())],
        )


VALID_GEOMETRY_ROUTES: frozenset[str] = frozenset({"neural_3d", "parametric_blender"})


@dataclass
class DiscoveredObject:
    entity_id: str
    description: str
    kinematic_type: str  # "rigid" | "articulated_1dof"
    mask_npz_path: str  # contains masks (N, H, W) bool & observed_mask (N,) bool
    best_frame_idx: int
    cutout_rgba_path: str
    bbox_xyxy: list[float]
    observed_frame_count: int
    part_descriptions: list[str] = field(default_factory=list)
    part_mask_npz_paths: dict[str, str] = field(default_factory=dict)
    part_cutout_rgba_paths: dict[str, str] = field(default_factory=dict)
    part_best_frame_indices: dict[str, int] = field(default_factory=dict)
    geometry_route: str = "neural_3d"  # "neural_3d" | "parametric_blender"
    parametric_bpy_script: str | None = None

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "DiscoveredObject":
        if not isinstance(doc, Mapping):
            raise ValueError(f"DiscoveredObject payload must be a mapping, got {type(doc).__name__}")
        raw_route = str(doc.get("geometry_route") or "neural_3d").strip().lower()
        route = raw_route if raw_route in VALID_GEOMETRY_ROUTES else "neural_3d"
        raw_script = doc.get("parametric_bpy_script")
        script = str(raw_script) if (route == "parametric_blender" and isinstance(raw_script, str) and raw_script.strip()) else None
        if route == "parametric_blender" and script is None:
            route = "neural_3d"
        return cls(
            entity_id=str(doc["entity_id"]),
            description=str(doc["description"]),
            kinematic_type=str(doc["kinematic_type"]),
            mask_npz_path=str(doc["mask_npz_path"]),
            best_frame_idx=_strict_int(doc["best_frame_idx"], "best_frame_idx"),
            cutout_rgba_path=str(doc["cutout_rgba_path"]),
            bbox_xyxy=[_strict_float(x, "bbox_xyxy") for x in doc["bbox_xyxy"]],
            observed_frame_count=_strict_int(doc["observed_frame_count"], "observed_frame_count"),
            part_descriptions=[str(x) for x in (doc.get("part_descriptions") or ())],
            part_mask_npz_paths={str(k): str(v) for k, v in (doc.get("part_mask_npz_paths") or {}).items()},
            part_cutout_rgba_paths={str(k): str(v) for k, v in (doc.get("part_cutout_rgba_paths") or {}).items()},
            part_best_frame_indices={
                str(k): _strict_int(v, f"part_best_frame_indices[{k!r}]")
                for k, v in (doc.get("part_best_frame_indices") or {}).items()
            },
            geometry_route=route,
            parametric_bpy_script=script,
        )


@dataclass
class ObjectDiscoveryArtifact:
    objects: list[DiscoveredObject]
    hand_sides: list[str]
    discovery_backend: str
    segmentation_backend: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = DISCOVERY_SCHEMA
        return d

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "ObjectDiscoveryArtifact":
        if not isinstance(doc, Mapping):
            raise ValueError(f"ObjectDiscoveryArtifact payload must be a mapping, got {type(doc).__name__}")
        schema = doc.get("schema")
        if schema is not None and str(schema) != DISCOVERY_SCHEMA:
            raise ValueError(f"Unexpected ObjectDiscoveryArtifact schema {schema!r}; expected {DISCOVERY_SCHEMA!r}")
        return cls(
            objects=[DiscoveredObject.from_dict(item) for item in (doc.get("objects") or ())],
            hand_sides=[str(x) for x in (doc.get("hand_sides") or ())],
            discovery_backend=str(doc["discovery_backend"]),
            segmentation_backend=str(doc["segmentation_backend"]),
            notes=[str(x) for x in (doc.get("notes") or ())],
        )


@dataclass
class BuiltObjectAsset:
    entity_id: str
    mesh_path: str
    mesh_source: str  # "supplied_cad_mesh" | "hunyuan3d21_generated" | "trellis2_generated" | "rgbd_partial_hull" | "blender_rebuilt_from_rgb_audit"
    kinematic_type: str
    coacd_hull_paths: list[str]
    scale_factor_applied: float
    metric_scale_basis: str
    watertight: bool
    bbox_extents_m: list[float]
    urdf_path: str | None = None
    part_mesh_paths: dict[str, str] = field(default_factory=dict)
    joint_spec: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "BuiltObjectAsset":
        if not isinstance(doc, Mapping):
            raise ValueError(f"BuiltObjectAsset payload must be a mapping, got {type(doc).__name__}")
        raw_eid = doc.get("entity_id")
        if not isinstance(raw_eid, str) or not raw_eid.strip():
            raise ValueError(f"BuiltObjectAsset.entity_id must be a non-empty string, got {raw_eid!r}")
        raw_hulls = doc.get("coacd_hull_paths")
        if raw_hulls is None:
            hulls_list: list[str] = []
        elif isinstance(raw_hulls, (list, tuple)):
            hulls_list = [str(x) for x in raw_hulls]
        else:
            raise ValueError(
                f"BuiltObjectAsset.coacd_hull_paths must be a list/tuple (not {type(raw_hulls).__name__})"
            )
        raw_bbox = doc.get("bbox_extents_m")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 3:
            raise ValueError(f"BuiltObjectAsset.bbox_extents_m must be a 3-element list, got {raw_bbox!r}")
        raw_parts = doc.get("part_mesh_paths")
        if raw_parts is None:
            parts_map: dict[str, str] = {}
        elif isinstance(raw_parts, Mapping):
            parts_map = {str(k): str(v) for k, v in raw_parts.items()}
        else:
            raise ValueError(
                f"BuiltObjectAsset.part_mesh_paths must be a mapping or None, got {type(raw_parts).__name__}"
            )
        js = doc.get("joint_spec")
        if js is not None and not isinstance(js, Mapping):
            raise ValueError(f"BuiltObjectAsset.joint_spec must be a mapping or None, got {type(js).__name__}")
        return cls(
            entity_id=raw_eid,
            mesh_path=str(doc["mesh_path"]),
            mesh_source=str(doc["mesh_source"]),
            kinematic_type=str(doc["kinematic_type"]),
            coacd_hull_paths=hulls_list,
            scale_factor_applied=_strict_float(doc["scale_factor_applied"], "scale_factor_applied"),
            metric_scale_basis=str(doc["metric_scale_basis"]),
            watertight=bool(doc["watertight"]),
            bbox_extents_m=[_strict_float(x, "bbox_extents_m") for x in raw_bbox],
            urdf_path=str(doc["urdf_path"]) if doc.get("urdf_path") is not None else None,
            part_mesh_paths=parts_map,
            joint_spec=dict(js) if isinstance(js, Mapping) else None,
        )


@dataclass
class ObjectPoseTracksArtifact:
    object_ids: list[str]
    tracks_npz_path: str  # T_world_object (M,N,4,4), object_observed_mask (M,N), object_confidence (M,N)
    tracker_backend: str
    passive_joint_names: list[str] = field(default_factory=list)
    passive_joint_positions_npz: str | None = None
    articulated_parts_by_parent: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    per_object_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = POSE_TRACKS_SCHEMA
        return d


@dataclass
class HandContactArtifact:
    hand_sides: list[str]
    hands_npz_path: str  # hand_keypoints_21_world (N,H,21,3), hands_valid (H,N), hand_confidence (H,N)
    hand_backend: str
    global_scale_applied: float
    global_scale_basis: str
    global_scale_rejected_outlier_frames: int
    contact_residuals_m: dict[str, float]
    has_contact_span: bool
    contact_frame_count: int
    contact_opt_converged: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = HAND_CONTACT_SCHEMA
        return d


@dataclass
class PhysicsVerificationReport:
    hard_passed: bool
    hard_failures: list[str]
    advisory_warnings: list[str]
    has_contact_span: bool
    physics_steps: int
    physics_gate_params: dict[str, Any]
    per_object_probes: dict[str, dict[str, Any]] = field(default_factory=dict)
    t0_contacts: list[dict[str, Any]] = field(default_factory=list)
    t0_settle: dict[str, Any] = field(default_factory=dict)
    traj_250hz: dict[str, Any] = field(default_factory=dict)
    reproj_2d: dict[str, Any] = field(default_factory=dict)
    ops_log: list[dict[str, Any]] = field(default_factory=list)
    scene_agent_cost: dict[str, Any] | None = None
    scene_agent_unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = PHYSICS_VERIFICATION_SCHEMA
        return d
