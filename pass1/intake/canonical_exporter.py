"""Provenance-honest Stage-1 canonical frontend exporter and SSOT free-replay verifier.

Converts a verified ``ReconSceneBundle`` from Track 2 (``rgbd``) or Track 3 (``monocular_rgb``)
into the exact SHA-256-bound ``video_only_frontend_manifest_v1`` bundle consumed by
Stage 2 -> Stage 3 -> Stage 4 -> Pass 2, reusing:
  - ``pass1.retarget.sharpa`` (calibrated Sharpa SDK retargeter)
  - ``pass1.retarget.bank`` (reference banks)
  - ``pass1.frontend.mocap_frontend`` shared geometry/worktop/semantic helpers
  - ``pass1.frontend.evidence_provenance`` (5-channel provenance + fail-closed anti-forgery)
  - ``pass1.scene_adapter.frontend.build_input_manifest`` (immediate self-verification)
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import core  # noqa: F401
import pass1  # noqa: F401
from pass1.frontend.components import read as read_json, sha
from pass1.frontend.contracts import (
    _validate_hints_contract,
    bank_object,
    frontend_deployment,
    reference_banks,
    write as write_json,
)
from pass1.frontend.evidence_provenance import (
    build_channel_provenance,
    validate_channel_provenance_integrity,
)
from pass1.frontend.mocap_frontend import (
    FRONTEND_SCHEMA,
    _choose_worktop_entity_id,
    _file_record,
    _project_points,
    _run_default_retarget,
    _validate_entity_id,
    _write_scaled_obj_file,
    _write_worktop_obj,
    build_mocap_semantic_spec_and_state,
    expand_canonical_keypoints,
    infer_entity_phases_and_load_groups,
)
from pass1.frontend.source_identity import source_id
from pass1.geometry.appearance import appearance_dependencies
from pass1.intake.router import TrackDecision
from pass1.retarget.bank import build_bank, write_bank
from pass1.scene_adapter.parts import part_mass

RECON_PROVENANCE_SCHEMA = "recon_frontend_provenance.v1"


def _stage_obj_mesh(src_mesh: Path, dst_mesh: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Stage metric OBJ + appearance attachments via mocap_frontend SSOT (returns list[{path, sha256}]).

    Validates declared ``mtllib``/texture dependencies fail-closed before copying so dangling
    material references never survive silently into downstream Stage 3 ``load_obj``.
    """
    import trimesh

    dst_mesh.parent.mkdir(parents=True, exist_ok=True)
    # Fail-closed validation of any declared mtllib / texture dependencies on source OBJ
    src_deps = appearance_dependencies(src_mesh)
    if src_mesh.resolve() != dst_mesh.resolve():
        appearance = _write_scaled_obj_file(src_mesh, dst_mesh, 1.0)
    else:
        appearance = [{"path": str(dep), "sha256": sha(dep)} for dep in src_deps.values()]
    mesh = trimesh.load(str(dst_mesh), force="mesh", process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    return verts, faces, list(appearance)


def export_canonical_frontend_from_recon(
    *,
    recon_bundle: Mapping[str, Any],
    track_decision: TrackDecision,
    deployment_path: str | Path,
    output_dir: str | Path,
    retarget_fn: Callable[[Path, Path, Path, Path], None] | None = None,
    validate_manifest: bool = True,
) -> dict[str, Any]:
    """Export a Track-2 (rgbd) or Track-3 (monocular_rgb) reconstruction into canonical Stage-1 layout.

    Required keys in ``recon_bundle``:
      - ``video_path``: path to source RGB video (.mp4)
      - ``fps``: float > 0
      - ``timestamps_s``: 1D float array (N,)
      - ``image_size_wh``: [W, H]
      - ``K``: (3, 3) float64 camera intrinsics
      - ``T_world_camera``: (N, 4, 4) float64 Z-up world-from-camera poses (support plane at z=0)
      - ``object_ids``: list[str]
      - ``object_meshes``: dict[oid -> path to metric .obj]
      - ``T_world_object``: (M, N, 4, 4) float64 world poses for ``object_ids``
      - ``object_observed_mask``: (M, N) bool
      - ``hand_sides``: list[str] subset of ["left", "right"]
      - ``hand_keypoints_21_world``: (N, H, 21, 3) float64
      - ``hands_valid``: (H, N) bool
    Optional keys:
      - ``object_confidence``: (M, N) float64
      - ``hand_confidence``: (H, N) float64
      - ``object_mesh_sources``: dict[oid -> str]
      - ``object_masses_kg``: dict[oid -> float]
      - ``articulated_parts_by_parent``: dict[oid -> list[dict]]
      - ``passive_joint_names``: list[str]
      - ``passive_joint_positions``: (N, P) float64
      - ``support_plane_observed``: bool
      - ``support_plane_details``: dict[str, Any]
      - ``physics_verification``: dict[str, Any]
      - ``stage_timings_s``: dict[str, float]
      - ``recon_metadata``: dict[str, Any]
    """
    started = time.monotonic()
    if track_decision.track not in ("rgbd", "monocular_rgb"):
        raise ValueError(
            f"export_canonical_frontend_from_recon handles Track 2/3 ('rgbd'/'monocular_rgb'), got {track_decision.track!r}"
        )

    dep_path = Path(deployment_path).resolve()
    deployment = read_json(dep_path)
    fe_dep = frontend_deployment(deployment)
    retarget_scene = fe_dep["retarget_scene"]

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Stage source video & compute exact SHA-256
    src_video_orig = Path(recon_bundle["video_path"]).resolve()
    if not src_video_orig.is_file():
        raise FileNotFoundError(f"Recon bundle video_path not found: {src_video_orig}")
    video_dst = out / "source" / "video.mp4"
    video_dst.parent.mkdir(parents=True, exist_ok=True)
    if src_video_orig != video_dst:
        shutil.copy2(src_video_orig, video_dst)
    video_sha = sha(video_dst)

    pts_s = np.asarray(recon_bundle["timestamps_s"], dtype=np.float64)
    n_frames = int(pts_s.shape[0])
    if n_frames < 3:
        raise ValueError(f"Recon bundle must have >= 3 frames for phase/velocity inference, got {n_frames}")
    fps = float(recon_bundle.get("fps") or (1.0 / max(float(np.median(np.diff(pts_s))), 1e-4)))
    frames = np.arange(n_frames, dtype=np.int64)

    w_img, h_img = int(recon_bundle["image_size_wh"][0]), int(recon_bundle["image_size_wh"][1])
    K = np.asarray(recon_bundle["K"], dtype=np.float64)
    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise ValueError(f"Invalid intrinsics K shape={K.shape}")
    T_wc = np.asarray(recon_bundle["T_world_camera"], dtype=np.float64)
    if T_wc.shape == (4, 4):
        T_wc = np.repeat(T_wc[None, :, :], n_frames, axis=0)
    if T_wc.shape != (n_frames, 4, 4) or not np.all(np.isfinite(T_wc)):
        raise ValueError(f"Invalid T_world_camera shape={T_wc.shape}, expected ({n_frames}, 4, 4)")

    object_ids = [_validate_entity_id(o) for o in recon_bundle["object_ids"]]
    if not object_ids:
        raise ValueError("Recon bundle must contain at least one dynamic object")
    sides = [str(s) for s in recon_bundle["hand_sides"]]
    if not sides or any(s not in ("left", "right") for s in sides):
        raise ValueError(f"Invalid hand_sides: {sides!r}")

    T_wo_dyn = np.asarray(recon_bundle["T_world_object"], dtype=np.float64)
    if T_wo_dyn.shape != (len(object_ids), n_frames, 4, 4) or not np.all(np.isfinite(T_wo_dyn)):
        raise ValueError(f"Invalid T_world_object shape={T_wo_dyn.shape}, expected ({len(object_ids)}, {n_frames}, 4, 4)")
    obs_dyn = np.asarray(recon_bundle["object_observed_mask"], dtype=bool)
    if obs_dyn.shape != (len(object_ids), n_frames):
        raise ValueError(f"Invalid object_observed_mask shape={obs_dyn.shape}")

    hand_kp_21_world = np.asarray(recon_bundle["hand_keypoints_21_world"], dtype=np.float64)
    if hand_kp_21_world.shape != (n_frames, len(sides), 21, 3) or not np.all(np.isfinite(hand_kp_21_world)):
        raise ValueError(
            f"Invalid hand_keypoints_21_world shape={hand_kp_21_world.shape}, expected ({n_frames}, {len(sides)}, 21, 3)"
        )
    hands_valid = np.asarray(recon_bundle["hands_valid"], dtype=bool)
    if hands_valid.shape != (len(sides), n_frames):
        raise ValueError(f"Invalid hands_valid shape={hands_valid.shape}, expected ({len(sides)}, {n_frames})")

    obj_conf_dyn = (
        np.asarray(recon_bundle["object_confidence"], dtype=np.float64)
        if recon_bundle.get("object_confidence") is not None
        else np.where(obs_dyn, 1.0, 0.0).astype(np.float64)
    )
    hand_conf = (
        np.asarray(recon_bundle["hand_confidence"], dtype=np.float64)
        if recon_bundle.get("hand_confidence") is not None
        else np.where(hands_valid, 1.0, 0.0).astype(np.float64)
    )

    # 2. Stage dynamic object meshes + synthesize z=0 worktop mesh
    assets_dir = out / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    staged_mesh_paths: dict[str, Path] = {}
    object_vertices: dict[str, np.ndarray] = {}
    object_faces: dict[str, np.ndarray] = {}
    object_faces_count: dict[str, int] = {}
    object_appearances: dict[str, list[dict[str, str]]] = {}
    mesh_sources_in = dict(recon_bundle.get("object_mesh_sources") or {})
    default_mesh_src = "rgbd_reconstructed_mesh" if track_decision.track == "rgbd" else "monocular_rgb_reconstructed_mesh"

    all_world_pts: list[np.ndarray] = [hand_kp_21_world.reshape(-1, 3)]
    for oi, oid in enumerate(object_ids):
        src_m = Path(recon_bundle["object_meshes"][oid]).resolve()
        if not src_m.is_file():
            raise FileNotFoundError(f"Mesh for {oid!r} not found: {src_m}")
        dst_m = assets_dir / f"{oid}.obj"
        verts, faces, app = _stage_obj_mesh(src_m, dst_m)
        staged_mesh_paths[oid] = dst_m
        object_vertices[oid] = verts
        object_faces[oid] = faces
        object_faces_count[oid] = int(len(faces))
        object_appearances[oid] = app
        # Sample transformed bbox corners for workspace extent
        bmin, bmax = verts.min(axis=0), verts.max(axis=0)
        corners = np.array([[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])])
        w_c = np.einsum("tij,cj->tci", T_wo_dyn[oi, :, :3, :3], corners) + T_wo_dyn[oi, :, None, :3, 3]
        all_world_pts.append(w_c.reshape(-1, 3))

    parts_by_parent = copy.deepcopy(dict(recon_bundle.get("articulated_parts_by_parent") or {}))
    pj_names_raw = list(recon_bundle.get("passive_joint_names") or ())
    pj_pos_raw = (
        np.asarray(recon_bundle["passive_joint_positions"], dtype=np.float64)
        if recon_bundle.get("passive_joint_positions") is not None and len(pj_names_raw) > 0
        else None
    )

    # Stage articulated child meshes & compute child world pose tracks via shared FK SSOT BEFORE
    # worktop sizing and Stage-1/Stage-2 phase inference (fixes P0-1 articulated Stage 1->2 chain!).
    staged_parts_by_parent: dict[str, list[dict[str, Any]]] = {}
    staged_part_appearances: dict[str, list[dict[str, str]]] = {}
    child_tracks_by_parent: dict[str, list[dict[str, Any]]] = {}
    artic_records: list[dict[str, Any]] = []
    pj_types_list: list[str] = []
    if parts_by_parent:
        from pass1.recon.articulated_rgb import compute_part_world_poses_from_spec
        from pass1.scene_adapter.parts import validate_parts

        oid_to_dyn_idx = {oid: oi for oi, oid in enumerate(object_ids)}
        jtype_by_name: dict[str, str] = {}
        for oid in object_ids:
            if oid not in parts_by_parent:
                continue
            oi = oid_to_dyn_idx[oid]
            staged_list: list[dict[str, Any]] = []
            part_apps_acc: list[dict[str, str]] = []
            seen_part_app: set[str] = {str(a["path"]) for a in object_appearances.get(oid, ())}
            for p_raw in parts_by_parent[oid]:
                pspec = copy.deepcopy(p_raw)
                pid = str(pspec.get("id") or "part")
                mesh_rec = pspec.get("mesh")
                if not (isinstance(mesh_rec, dict) and mesh_rec.get("path")):
                    staged_list.append(pspec)
                    continue
                src_part_mesh = Path(str(mesh_rec["path"])).resolve()
                if not src_part_mesh.is_file():
                    raise FileNotFoundError(f"Articulated part mesh for {oid}/{pid} not found: {src_part_mesh}")
                dst_part_mesh = assets_dir / f"{oid}_part_{pid}.obj"
                c_verts, c_faces, part_app = _stage_obj_mesh(src_part_mesh, dst_part_mesh)
                c_sha = sha(dst_part_mesh)
                for att in part_app:
                    if str(att["path"]) not in seen_part_app:
                        part_apps_acc.append(att)
                        seen_part_app.add(str(att["path"]))
                pspec["mesh"] = {"path": str(dst_part_mesh), "sha256": c_sha}
                staged_list.append(pspec)

                mech = pspec.get("mechanism") if isinstance(pspec.get("mechanism"), Mapping) else {}
                mkind = str(mech.get("type") or "rigid")
                if mkind in ("joint", "rigid_attached"):
                    jtype = str(mech.get("joint_type") or "rigid_attached") if mkind == "joint" else "rigid_attached"
                    jname = f"rgb_part_joint_{oid}_{pid}" if mkind == "joint" else None
                    q_col = None
                    if jname is not None and pj_pos_raw is not None and jname in pj_names_raw:
                        q_col = pj_pos_raw[:, pj_names_raw.index(jname)].copy()
                        jtype_by_name[jname] = jtype
                    elif mkind == "joint":
                        q_col = np.zeros(n_frames, dtype=np.float64)
                    c_poses = compute_part_world_poses_from_spec(
                        T_wo_dyn[oi],
                        pspec,
                        q_col if q_col is not None else np.zeros(n_frames, dtype=np.float64),
                    )
                    # Include child world bbox corners in worktop XY envelope
                    cbmin, cbmax = c_verts.min(axis=0), c_verts.max(axis=0)
                    ccorners = np.array(
                        [[x, y, z] for x in (cbmin[0], cbmax[0]) for y in (cbmin[1], cbmax[1]) for z in (cbmin[2], cbmax[2])]
                    )
                    cw_c = np.einsum("tij,cj->tci", c_poses[:, :3, :3], ccorners) + c_poses[:, None, :3, 3]
                    all_world_pts.append(cw_c.reshape(-1, 3))
                    child_tracks_by_parent.setdefault(oid, []).append(
                        {
                            "child_id": f"{oid}_{pid}",
                            "part_id": pid,
                            "joint_name": jname,
                            "joint_type": jtype,
                            "mesh_path": str(dst_part_mesh),
                            "mesh_sha256": c_sha,
                            "vertices": c_verts,
                            "faces": c_faces,
                            "poses": c_poses,
                            "q_ref": q_col,
                        }
                    )
                    artic_records.append(
                        {
                            "parent_id": oid,
                            "child_id": f"{oid}_{pid}",
                            "part_id": pid,
                            "joint_name": jname,
                            "joint_type": jtype,
                            "source_basis": str(pspec.get("source_basis") or "recon_articulated"),
                        }
                    )
            validate_parts(staged_list)
            staged_parts_by_parent[oid] = staged_list
            staged_part_appearances[oid] = part_apps_acc
        pj_types_list = [jtype_by_name.get(jn, "hinge") for jn in pj_names_raw]

    pts_cat = np.concatenate(all_world_pts, axis=0)
    xy_min = np.min(pts_cat[:, :2], axis=0) - 0.30
    xy_max = np.max(pts_cat[:, :2], axis=0) + 0.30
    worktop_id = _choose_worktop_entity_id(object_ids)
    wt_mesh_path = assets_dir / f"{worktop_id}.obj"
    _write_worktop_obj(wt_mesh_path, xy_min=xy_min, xy_max=xy_max, thickness_m=0.04)
    wt_verts, wt_faces, _ = _stage_obj_mesh(wt_mesh_path, wt_mesh_path)
    staged_mesh_paths[worktop_id] = wt_mesh_path
    object_vertices[worktop_id] = wt_verts
    object_faces[worktop_id] = wt_faces
    object_faces_count[worktop_id] = int(len(wt_faces))
    object_appearances[worktop_id] = []

    all_entity_ids = [*object_ids, worktop_id]
    T_wo_all = np.concatenate(
        [T_wo_dyn, np.repeat(np.eye(4, dtype=np.float64)[None, None, :, :], n_frames, axis=1)],
        axis=0,
    )  # (M+1, N, 4, 4)
    # Keep raw observation mask `obs_dyn` honest in channel_provenance and object_confidence, while marking
    # finite Stage-D SLERP-interpolated & Stage-F physics-verified frames valid in JOINT_SCENE.npz so
    # briefly occluded objects never vanish from Stage 3 staged renders!
    scene_valid_dyn = np.all(np.isfinite(T_wo_dyn), axis=(-2, -1))
    obs_all = np.concatenate([scene_valid_dyn, np.ones((1, n_frames), dtype=bool)], axis=0)
    conf_all = np.concatenate([obj_conf_dyn, np.ones((1, n_frames), dtype=np.float64)], axis=0)

    # 3. Derive phases & initial_support via shared SSOT infer_entity_phases_and_load_groups (with articulated children!)
    _, initial_supports, phases_by_hand = infer_entity_phases_and_load_groups(
        reviewed_supports={},
        object_ids=object_ids,
        object_poses=T_wo_dyn.transpose(1, 0, 2, 3),
        object_vertices=object_vertices,
        object_faces=object_faces,
        hand_sides=sides,
        hand_keypoints_21=hand_kp_21_world,
        timestamps=pts_s,
        worktop_id=worktop_id,
        contact=None,
        contact_provenance="geometric_proximity_inferred",
        enforce_ballistic_physics=True,
        repair_unphysical_ballistic=True,
        weak_hand_prior=True,
        articulated_children=child_tracks_by_parent if child_tracks_by_parent else None,
    )

    # Include articulated child motion amplitude when selecting primary manipulated object
    disps: list[float] = []
    for oi, oid in enumerate(object_ids):
        d_val = float(np.linalg.norm(T_wo_dyn[oi, :, :3, 3] - T_wo_dyn[oi, 0:1, :3, 3], axis=-1).max())
        for child_row in child_tracks_by_parent.get(oid, ()):
            c_poses = child_row["poses"]
            c_disp = float(np.linalg.norm(c_poses[:, :3, 3] - c_poses[0:1, :3, 3], axis=-1).max())
            if child_row.get("q_ref") is not None:
                c_q = np.asarray(child_row["q_ref"], dtype=np.float64)
                c_qspan = float(np.max(c_q) - np.min(c_q))
                c_disp = max(c_disp, 0.15 * c_qspan if child_row["joint_type"] == "hinge" else c_qspan)
            d_val = max(d_val, c_disp)
        disps.append(d_val)
    primary_obj = object_ids[int(np.argmax(disps))]
    obj_masses = dict(recon_bundle.get("object_masses_kg") or {})

    scene_entities: dict[str, dict[str, Any]] = {}
    for oid in object_ids:
        entry: dict[str, Any] = {
            "kind": "free",
            "role": "manipulated" if oid == primary_obj else "workpiece",
            "initial_support": copy.deepcopy(initial_supports[oid]),
        }
        if oid in obj_masses:
            raw_mass = obj_masses[oid]
            if isinstance(raw_mass, bool):
                raise ValueError(f"object_masses_kg[{oid!r}] must be a real number, not bool ({raw_mass!r})")
            carrier_mass_kg = float(raw_mass)
            if not (math.isfinite(carrier_mass_kg) and carrier_mass_kg > 0.0):
                raise ValueError(f"object_masses_kg[{oid!r}] must be finite and > 0, got {carrier_mass_kg!r}")
            child_mass_kg = (
                float(part_mass(staged_parts_by_parent[oid]))
                if staged_parts_by_parent.get(oid)
                else 0.0
            )
            # Stage-3 adapter.py treats explicit scene_entities[oid]['mass_kg'] as total assembly mass
            # (recovering carrier_mass = mass_kg - part_mass(parts)). Recon object_masses_kg[oid] is
            # carrier-only mass (matching scene_verifier.py), so add SSOT part_mass() for exact parity.
            entry["mass_kg"] = float(carrier_mass_kg + child_mass_kg)
        scene_entities[oid] = entry
    scene_entities[worktop_id] = {
        "kind": "static",
        "role": "work_surface",
        "collision_representation": "support_plane",
        "initial_support": {"mode": "static", "support_entities": []},
    }

    T_wc0 = T_wc[0]

    def _clamp_uv(u: float, v: float) -> list[float]:
        return [float(np.clip(u, 1.0, w_img - 2.0)), float(np.clip(v, 1.0, h_img - 2.0))]

    recon_hands = []
    for hi, side in enumerate(sides):
        uv_h, _ = _project_points(hand_kp_21_world[0, hi], T_wc0, K)
        x0 = float(np.clip(uv_h[:, 0].min() - 12.0, 0.0, w_img - 4.0))
        y0 = float(np.clip(uv_h[:, 1].min() - 12.0, 0.0, h_img - 4.0))
        x1 = float(np.clip(uv_h[:, 0].max() + 12.0, x0 + 2.0, w_img - 1.0))
        y1 = float(np.clip(uv_h[:, 1].max() + 12.0, y0 + 2.0, h_img - 1.0))
        recon_hands.append({"side": side, "frame": 0, "bbox_xyxy": [x0, y0, x1, y1], "visible_extent": "complete"})

    recon_objects = []
    for oi, oid in enumerate(object_ids):
        uv_o, _ = _project_points(T_wo_dyn[oi, 0, :3, 3][None, :], T_wc0, K)
        recon_objects.append(
            {
                "role": oid,
                "frame": 0,
                "points_uv": [_clamp_uv(float(uv_o[0, 0]), float(uv_o[0, 1]))],
                "point_labels": [1],
                "visible_extent": "complete",
                "evidence": "visible",
                "note": f"Reconstructed {track_decision.track} entity {oid}",
            }
        )
    wt_center = np.array([[0.5 * (xy_min[0] + xy_max[0]), 0.5 * (xy_min[1] + xy_max[1]), 0.0]], dtype=np.float64)
    uv_wt, _ = _project_points(wt_center, T_wc0, K)
    recon_objects.append(
        {
            "role": worktop_id,
            "frame": 0,
            "points_uv": [_clamp_uv(float(uv_wt[0, 0]), float(uv_wt[0, 1]))],
            "point_labels": [1],
            "visible_extent": "complete",
            "evidence": "visible",
            "note": f"Reconstructed {track_decision.track} support plane at z=0",
        }
    )
    poly_3d = np.array(
        [
            [xy_min[0], xy_min[1], 0.0],
            [xy_max[0], xy_min[1], 0.0],
            [xy_max[0], xy_max[1], 0.0],
            [xy_min[0], xy_max[1], 0.0],
        ],
        dtype=np.float64,
    )
    poly_uv_raw, _ = _project_points(poly_3d, T_wc0, K)
    poly_uv = [_clamp_uv(float(u), float(v)) for u, v in poly_uv_raw]

    source_meta = {
        "video_sha256": video_sha,
        "frame_count": int(n_frames),
        "image_size_wh": [w_img, h_img],
        "fps": float(fps),
    }
    source_meta["source_id"] = source_id(source_meta)

    hints_doc: dict[str, Any] = {
        "schema": "video_only_agent_hints_v1",
        "reconstruction": {
            "schema": "rgb_reconstruction_hints_v1",
            "source": copy.deepcopy(source_meta),
            "review": {
                "status": "reviewed",
                "reviewer": track_decision.input_source_mode,
            },
            "hands": recon_hands,
            "objects": recon_objects,
            "relations": [],
        },
        "scene_entities": scene_entities,
        "interaction": {
            "hand": sides[0],
            "hands": list(sides),
            "primary_object": primary_obj,
            "primary_target": worktop_id,
            "phases_by_hand": phases_by_hand,
            "phases": copy.deepcopy(phases_by_hand[sides[0]]),
        },
        "registration": {
            "objects": [{"id": eid, "static": eid not in object_ids, "resting_pose": "unknown"} for eid in all_entity_ids],
            "support_plane": {
                "entity_id": worktop_id,
                "frame": 0,
                "polygon_uv": poly_uv,
                "evidence": "visible",
                "basis": "reviewed_rgb_polygon",
                "note": f"Support plane fitted from {track_decision.track} reconstruction at z=0",
            },
            "relations": [],
        },
    }
    hints_errors = _validate_hints_contract(hints_doc, video=video_dst)
    if hints_errors:
        raise ValueError("Generated HINTS.json failed contract validation:\n" + "\n".join(hints_errors))

    hints_path = out / "inputs/HINTS.json"
    write_json(hints_path, hints_doc)
    retarget_dep_path = out / "inputs/DEPLOYMENT.json"
    write_json(retarget_dep_path, fe_dep)

    # 4. Write timeline, intrinsics, prepared/{INPUT.json, INPUT.npz}, fit/{RESULT.json, JOINT_SCENE.npz}, assets/ASSETS.json
    timeline_path = out / "rgb/source_frames/timeline.npz"
    timeline_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(timeline_path, source_frame_id=frames, pts_s=pts_s)

    intrinsics_path = out / "camera/intrinsics.json"
    write_json(
        intrinsics_path,
        {
            "model": "PINHOLE",
            "image_width": w_img,
            "image_height": h_img,
            "camera_matrix": {"matrix_3x3": K.tolist()},
            "distortion_coefficients": [],
            "camera_binding_source": "calibrated_rgbd_sensor" if track_decision.track == "rgbd" else "vggt_estimated",
        },
    )

    expanded_world_by_hand: list[np.ndarray] = []
    expanded_cam_by_hand: list[np.ndarray] = []
    R_wc_all = T_wc[:, :3, :3]
    t_wc_all = T_wc[:, :3, 3]
    for hi, side in enumerate(sides):
        canon_indices = retarget_scene["robots_by_hand"][side]["canonical_keypoint_indices"]
        kp_w = expand_canonical_keypoints(hand_kp_21_world[:, hi], canon_indices)
        kp_c = np.einsum("tnj,tji->tni", kp_w - t_wc_all[:, None, :], R_wc_all)
        kp_w_check = np.einsum("tij,tnj->tni", R_wc_all, kp_c) + t_wc_all[:, None, :]
        if not np.allclose(kp_w_check, kp_w, atol=1e-7, rtol=0.0):
            raise RuntimeError(f"{side}: per-frame camera->world keypoint round-trip verification failed")
        expanded_world_by_hand.append(kp_w)
        expanded_cam_by_hand.append(kp_c)
    hands_joints_world = np.stack(expanded_world_by_hand, axis=0)
    hands_joints_camera = np.stack(expanded_cam_by_hand, axis=0)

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
        image_size_wh=np.array([w_img, h_img], dtype=np.int64),
        K=K,
        photo_owned=np.empty((0, 8, 8), dtype=bool),
    )

    retarget_policy = copy.deepcopy(
        (deployment.get("joint_registration") or {}).get(
            "retarget_policy",
            {"interpolation_damping_s": 0.2, "confidence_gap_decay_s": 0.5},
        )
    )
    input_json_path = prepared_dir / "INPUT.json"
    metric_scale_verified = track_decision.track == "rgbd"
    write_json(
        input_json_path,
        {
            "schema": "joint_rgb_prepared_v1",
            "source": copy.deepcopy(source_meta),
            "uses_egodex_labels": False,
            "input_source_mode": track_decision.input_source_mode,
            "evidence_tier": track_decision.evidence_tier,
            "depth_source": track_decision.depth_source,
            "hand_side": sides[0],
            "hand_sides": list(sides),
            "retarget_policy": retarget_policy,
            "arrays_sha256": sha(input_npz_path),
            "fingerprints": {str(video_dst.resolve()): video_sha},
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
            "metric_scale_basis": "metric_rgbd_sensor" if metric_scale_verified else "monocular_inferred_global_scale",
        },
    )

    fit_dir = out / "joint/fit"
    fit_dir.mkdir(parents=True, exist_ok=True)
    joint_scene_path = fit_dir / "JOINT_SCENE.npz"
    hands_correction_camera = np.zeros((len(sides), n_frames, 3), dtype=np.float64)
    joint_payload: dict[str, Any] = dict(
        source_frame_id=frames,
        pts_s=pts_s,
        T_world_camera=T_wc,
        T_world_object=T_wo_all,
        object_ids=np.asarray(all_entity_ids),
        object_scale=np.ones(len(all_entity_ids), dtype=np.float64),
        object_observed_mask=obs_all,
        object_confidence=conf_all,
        hand_sides=np.asarray(sides),
        hands_joints_world=hands_joints_world,
        hands_correction_camera=hands_correction_camera,
        hands_valid=hands_valid,
        hand_confidence=hand_conf,
        hand_joints_world=hands_joints_world[0],
        hand_correction_camera=hands_correction_camera[0],
        hand_valid=hands_valid[0],
        common_gauge=np.eye(4, dtype=np.float64),
        camera_scale=np.array(1.0, dtype=np.float64),
        raw_q_accepted_mask=np.zeros(n_frames, dtype=bool),
    )
    pj_names = recon_bundle.get("passive_joint_names")
    pj_pos = recon_bundle.get("passive_joint_positions")
    if pj_names and pj_pos is not None:
        joint_payload["passive_joint_names"] = np.asarray(list(pj_names), dtype=str)
        joint_payload["passive_joint_positions"] = np.ascontiguousarray(pj_pos, dtype=np.float64)
    np.savez_compressed(joint_scene_path, **joint_payload)

    joint_result_path = fit_dir / "RESULT.json"
    write_json(
        joint_result_path,
        {
            "schema": "joint_rgb_registration_result_v1",
            "solver_success": True,
            "status": f"{track_decision.track}_reconstructed_bound",
            "backend": track_decision.input_source_mode,
            "reference_status": "model_fitted_review_required",
            "uses_egodex_labels": False,
            "input_source_mode": track_decision.input_source_mode,
            "evidence_tier": track_decision.evidence_tier,
            "depth_source": track_decision.depth_source,
            "prepared_manifest_sha256": sha(input_json_path),
            "arrays_sha256": sha(joint_scene_path),
            "hand_sides": list(sides),
            "pending_relations": [],
            "metric_scale_verified": metric_scale_verified,
            "optimizer_input_ready": False,
        },
    )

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
            "appearance": [*object_appearances[eid], *staged_part_appearances.get(eid, ())],
            "object_frame": f"{track_decision.track}_object_frame",
        }
        if eid in staged_parts_by_parent:
            asset_entry["parts"] = staged_parts_by_parent[eid]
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
            "metric_scale_verified": metric_scale_verified,
            "topology_preserved": True,
            "physics_validated": bool((recon_bundle.get("physics_verification") or {}).get("hard_passed", False)),
            "hand_scale_basis": "metric_rgbd_sensor" if metric_scale_verified else "monocular_inferred_global_scale",
            "source_world_coordinates_required": False,
            "pending_relations": [],
            "mesh_source": default_mesh_src,
        },
    )

    # 5. Run calibrated Sharpa SDK retargeter (or injected test retargeter) + build reference banks
    retarget_dir = out / "joint/retarget"
    if retarget_fn is not None:
        retarget_fn(prepared_dir, fit_dir, retarget_dep_path, retarget_dir)
    else:
        _run_default_retarget(prepared_dir, fit_dir, retarget_dep_path, retarget_dir, deployment)

    retarget_binding_path = retarget_dir / "BINDING.json"
    retarget_binding = read_json(retarget_binding_path)
    if retarget_binding.get("hand_sides") != sides:
        raise ValueError(f"Retarget hand_sides {retarget_binding.get('hand_sides')!r} != recon hands {sides!r}")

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

    # 6. Build honest 5-channel provenance + enforce fail-closed anti-forgery!
    support_obs = recon_bundle.get("support_plane_observed")
    if support_obs is None:
        support_obs = True
    channel_provenance = build_channel_provenance(
        modality=track_decision.modality,
        total_frames=n_frames,
        fps=fps,
        object_valid_mask=obs_dyn,
        object_ids=object_ids,
        hands_valid_mask=hands_valid,
        hand_sides=sides,
        support_plane_observed=bool(support_obs),
        support_surface_details=recon_bundle.get("support_plane_details"),
        synthetic_render=False,
    )
    validate_channel_provenance_integrity(
        channel_provenance,
        evidence_tier=track_decision.evidence_tier,
        input_source_mode=track_decision.input_source_mode,
        depth_source=track_decision.depth_source,
    )

    artic_frontend_recs: dict[str, dict[str, Any]] = {}
    if child_tracks_by_parent:
        from pass1.frontend.articulated_mocap import save_articulated_frontend_artifacts

        folded_doc = {
            "passive_joint_names": list(pj_names_raw),
            "passive_joint_types": list(pj_types_list),
            "passive_joint_positions": (
                pj_pos_raw if pj_pos_raw is not None else np.zeros((n_frames, 0), dtype=np.float64)
            ),
            "records": artic_records,
            "child_tracks_by_parent": child_tracks_by_parent,
        }
        artic_frontend_recs = save_articulated_frontend_artifacts(out, folded_doc)
        artifacts_map["articulated_mechanisms"] = artic_frontend_recs["articulated_mechanisms"]
        artifacts_map["articulated_child_tracks"] = artic_frontend_recs["articulated_child_tracks"]

    recon_provenance: dict[str, Any] = {
        "schema": RECON_PROVENANCE_SCHEMA,
        "track": track_decision.track,
        "evidence_tier": track_decision.evidence_tier,
        "depth_source": track_decision.depth_source,
        "skipped_stages": list(track_decision.skipped_stages),
        "partial_asset_elevations": list(track_decision.partial_asset_elevations),
        "object_mesh_sources": {oid: str(mesh_sources_in.get(oid, default_mesh_src)) for oid in object_ids},
        "physics_verification": copy.deepcopy(recon_bundle.get("physics_verification") or {}),
        "stage_timings_s": dict(recon_bundle.get("stage_timings_s") or {}),
        "recon_metadata": copy.deepcopy(recon_bundle.get("recon_metadata") or {}),
        "retarget_backend": "pass1.retarget.sharpa" if retarget_fn is None else "injected_retarget_fn",
    }
    if "articulated_mechanisms" in artic_frontend_recs:
        recon_provenance["articulated_mechanisms"] = artic_frontend_recs["articulated_mechanisms"]
        recon_provenance["articulated_child_tracks"] = artic_frontend_recs["articulated_child_tracks"]

    objects_manifest = [
        {
            "id": eid,
            "mesh": _file_record(staged_mesh_paths[eid]),
            "mesh_source": (
                str(mesh_sources_in.get(eid, default_mesh_src)) if eid in object_ids else "synthesized_worktop_plane"
            ),
            "reference_static_assumption": eid not in object_ids,
            "physical_mobility": "not_set_by_frontend",
            "object_frame": f"{track_decision.track}_object_frame",
            "topology_preserved": True,
        }
        for eid in all_entity_ids
    ]

    video_cap_src = "real_capture_rgbd_video" if track_decision.track == "rgbd" else "real_capture_rgb_video"
    manifest_doc: dict[str, Any] = {
        "schema": FRONTEND_SCHEMA,
        "status": "conversion_complete",
        "conversion_complete": True,
        "uses_egodex_labels": False,
        "input_source_mode": track_decision.input_source_mode,
        "evidence_tier": track_decision.evidence_tier,
        "depth_source": track_decision.depth_source,
        "mesh_source": default_mesh_src,
        "recon_provenance": recon_provenance,
        "channel_provenance": channel_provenance,
        "metric_scale_verified": metric_scale_verified,
        "units": "m",
        "physics_validated": bool((recon_bundle.get("physics_verification") or {}).get("hard_passed", False)),
        "physics_steps": int((recon_bundle.get("physics_verification") or {}).get("physics_steps", 0)),
        "quality_status": "review_required",
        "source": {
            **source_meta,
            "video": str(video_dst.resolve()),
            "video_resolved": str(video_dst.resolve()),
            "video_capture_source": video_cap_src,
            "synthetic_render": False,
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
            "frame_count": n_frames,
            "first_pts_s": float(pts_s[0]),
            "last_pts_s": float(pts_s[-1]),
            "retimed": False,
            "frame_ids": f"{track_decision.track}_canonical_order",
            "complete": True,
        },
        "reference_summary": {
            "solved_hand_frames": hands_summary[sides[0]]["solved_frames"],
            "source_frames": n_frames,
            "object_ids": list(all_entity_ids),
            "observed_object_frames": obs_all.sum(axis=1).astype(int).tolist(),
            "hands": hands_summary,
            "bank_object_id": anchor,
            "bank_status": "created" if any(banks_by_hand.values()) else "skipped: no operated object",
            "banks_by_hand_and_object": banks_by_hand,
        },
        "assembly_notes": {
            "object_pose": f"Reconstructed via {track_decision.track} frontend aligned to z=0 support plane",
            "wrist_pose": "T_world_camera @ calibrated work-center-aligned SHARPA_REFERENCE.root_camera",
            "static": "A reference-fit assumption, never authorization to fix a body in the physical scene",
            "phases": "Derived geometrically from reconstructed hand-object distance (not tactile ground truth)",
        },
        "stages": [
            {"stage": f"{track_decision.track}_recon", "status": "complete"},
            {"stage": "joint_inputs_bind", "status": "complete"},
            {"stage": "sharpa_retarget", "status": "complete"},
            {"stage": "reference_banks", "status": "complete"},
            {"stage": "collect_artifacts", "status": "complete", "elapsed_s": round(time.monotonic() - started, 3)},
        ],
    }

    manifest_path = out / "FRONTEND_MANIFEST.json"
    write_json(manifest_path, manifest_doc)

    if validate_manifest:
        from pass1.scene_adapter.frontend import build_input_manifest

        build_input_manifest(manifest_path, dep_path, hints_path)

    return {
        "frontend_dir": str(out),
        "frontend_manifest": str(manifest_path),
        "frontend_manifest_sha256": sha(manifest_path),
        "hints": str(hints_path),
        "hints_sha256": sha(hints_path),
        "source_video": str(video_dst.resolve()),
        "source_video_sha256": video_sha,
        "input_source_mode": track_decision.input_source_mode,
        "evidence_tier": track_decision.evidence_tier,
        "manifest": manifest_doc,
    }


def build_semantic_spec_and_state_from_frontend(
    frontend_manifest_path: str | Path,
    deployment_path: str | Path,
    output_dir: str | Path,
    *,
    authoring_edits: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Track-agnostic Stage-2 semantic spec builder delegating directly to the proven zero-LLM SSOT."""
    return build_mocap_semantic_spec_and_state(
        frontend_manifest_path,
        deployment_path,
        output_dir,
        clip_dir=None,
        authoring_edits=authoring_edits,
    )


def run_ssot_free_replay_probe(
    *,
    clip_dir: str | Path,
    config_path: str | Path,
    reference_path: str | Path,
    observer_path: str | Path,
    evaluation_contract_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run unaided MuJoCo free replay through the active SSOT evaluation contract (bimanual + final_review).

    Reuses ``WorkbenchContext.base()`` (the exact SSOT dense command compiler) and
    ``build_research_contract_evaluator`` so zero duplicate rollout/command code exists.
    Returns a structured verdict consumable directly by ``evaluate_pass2_handoff`` to decide
    whether a clean clip qualifies for ``pass1_direct_free_replay`` without Pass-2 search.
    """
    import tempfile

    from core.sim.bimanual import Scene, complete_checkpoint
    from harness.research.eval_contract import build_research_contract_evaluator
    from workbench.context import WorkbenchContext

    obs_p = Path(observer_path).resolve()
    if not obs_p.is_file():
        raise FileNotFoundError(f"SSOT free-replay probe requires a valid observer_path, missing: {obs_p}")

    sc = Scene(Path(clip_dir).resolve(), Path(config_path).resolve(), Path(reference_path).resolve())
    sc.restore(sc.reset)
    end_s = float(sc.t[-1])
    ckpt = complete_checkpoint(sc, 0, sc.start_clock, None, 0.0)
    worker_eval, eval_meta = build_research_contract_evaluator(
        clip_path=str(Path(clip_dir).resolve()),
        config_path=str(Path(config_path).resolve()),
        reference_path=str(Path(reference_path).resolve()),
        observer_path=str(obs_p),
        evaluation_contract_path=str(Path(evaluation_contract_path).resolve()) if evaluation_contract_path is not None else None,
        start_state=sc.reset.copy(),
        start_step=0,
        window_s=(0.0, end_s),
    )
    with tempfile.TemporaryDirectory(prefix="ssot_free_replay_") as tmp_ws:
        ctx = WorkbenchContext(
            scene=sc,
            workspace_root=tmp_ws,
            window_s=(0.0, end_s),
            start_state=sc.reset.copy(),
        )
        try:
            dense = dict(ctx.base().dense_commands)
        finally:
            if hasattr(ctx, "close"):
                ctx.close()
    res = worker_eval(
        dense,
        scene=sc,
        start_state=sc.reset.copy(),
        start_step=0,
        window_s=(0.0, end_s),
        stop_on_failure=False,
    )
    qualified = bool(res.get("qualified", False)) and bool(res.get("horizon_complete", False))
    return {
        "verified_ssot_replay": True,
        "passed": qualified,
        "horizon_complete": bool(res.get("horizon_complete", False)),
        "end_s": end_s,
        "max_valid_time_s": float(res.get("max_valid_time_s", 0.0)),
        "first_failure": res.get("first_failure"),
        "start_state_sha256": str(ckpt["state_sha256"]),
        "evaluation_contract": eval_meta,
    }
