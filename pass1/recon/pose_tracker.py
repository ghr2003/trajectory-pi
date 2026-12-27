"""Stage D: 6-DoF rigid object tracking + 1-DoF articulated mechanism fitting (SSOT).

Supports:
  - Rigid 6-DoF tracking via isolated ``backends/pose_track_worker.py`` in ``pose_track`` env
    (``foundationpose`` when pretrained weights + nvdiffrast are present, OR white-box
    ``open3d_multiscale_rgbd_icp`` with FPFH/PCA global init + temporal SE(3) smoothing).
  - Articulated 1-DoF objects: tracks base & moving part poses, then calls the repository's
    existing ``pass1/scene_adapter/mechanism_fit.py`` SSOT (``classify_and_fit_mechanism``,
    ``project_fit_q_ref_to_full_timeline``, ``build_part_spec_from_fit``) — zero duplicate solvers!
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pass1.frontend.components import sha
from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    ReconPolicyConfig,
)
from pass1.recon.articulated_rgb import discover_and_fit_articulated_rgb
from pass1.recon.asset_builder import estimate_mass_from_visual_mesh
from pass1.recon.contracts import (
    BuiltObjectAsset,
    DiscoveredObject,
    ObjectDiscoveryArtifact,
    ObjectPoseTracksArtifact,
    SceneGeometryArtifact,
)
from pass1.recon.frame_selector import select_fallback_best_frame
from pass1.recon.symmetry_gauge import canonicalize_so2_unobservable_spin
from pass1.recon.trajectory_feasibility import sanitize_isolated_tracking_glitches
from pass1.scene_adapter.collision_fidelity import load_obj_mesh
from pass1.scene_adapter.mechanism_fit import (
    build_part_spec_from_fit,
    classify_and_fit_mechanism,
    project_fit_q_ref_to_full_timeline,
)


def _load_pose_track_npz(
    out_npz: Path,
    *,
    fallback_backend: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    with np.load(out_npz, allow_pickle=False) as z:
        T_wo = np.asarray(z["T_world_object"], dtype=np.float64)
        obs = np.asarray(z["observed_mask"], dtype=bool)
        conf = np.asarray(z["confidence"], dtype=np.float64)
        used_backend = str(z["tracker_backend"].item()) if "tracker_backend" in z else fallback_backend
        metrics = json.loads(str(z["metrics_json"].item())) if "metrics_json" in z else {}
    return T_wo, obs, conf, used_backend, metrics


def _run_pose_track_worker_batch(
    items: Sequence[Mapping[str, Any]],
    *,
    scene_geom: SceneGeometryArtifact,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig,
    batch_json_path: Path,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]]:
    """Invoke pose_track_worker.py ONCE in --batch-json mode (single GPU model + RGB/depth load)."""
    if not items:
        return []
    recon_cfg = deployment.get("recon") if isinstance(deployment.get("recon"), Mapping) else {}
    pose_py = str(recon_cfg.get("pose_track_python") or sys.executable)
    backend = str(recon_cfg.get("pose_track_backend") or policy.pose_tracker_backend or "foundationpose").strip().lower()
    worker_script = Path(__file__).resolve().parent / "backends" / "pose_track_worker.py"

    payload: list[dict[str, Any]] = []
    out_paths: list[Path] = []
    for item in items:
        mesh_p = Path(item["mesh_path"])
        mask_p = Path(item["mask_npz_path"])
        out_p = Path(item["out_npz"])
        init_f = item.get("init_frame")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_paths.append(out_p)
        payload.append(
            {
                "mesh": str(mesh_p),
                "mask_npz": str(mask_p),
                "out_npz": str(out_p),
                "init_frame": int(init_f) if init_f is not None and int(init_f) >= 0 else None,
            }
        )

    batch_json_path.parent.mkdir(parents=True, exist_ok=True)
    batch_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cmd = [
        pose_py,
        "-B",
        str(worker_script),
        "--frames-dir",
        scene_geom.frames_dir,
        "--depth-npz",
        scene_geom.depth_maps_npz,
        "--camera-npz",
        scene_geom.T_world_camera_npz,
        "--batch-json",
        str(batch_json_path),
        "--backend",
        backend,
        "--max-ang-vel",
        f"{float(policy.pose_track_max_ang_vel_rad_s):.6f}",
        "--max-step-rot",
        f"{float(policy.pose_track_max_step_rot_rad):.6f}",
    ]
    if recon_cfg.get("foundationpose_src"):
        cmd.extend(["--fpose-src", str(recon_cfg["foundationpose_src"])])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600 * len(items))
    missing = [str(p) for p in out_paths if not p.is_file()]
    if proc.returncode != 0 or missing:
        raise RuntimeError(
            f"pose_track_worker ({backend}) batch failed (exit {proc.returncode}, missing={missing}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return [_load_pose_track_npz(out_p, fallback_backend=backend) for out_p in out_paths]


def _track_single_mesh_sequence(
    *,
    mesh_path: Path,
    mask_npz_path: Path,
    scene_geom: SceneGeometryArtifact,
    out_npz: Path,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig,
    init_frame: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    return _run_pose_track_worker_batch(
        [
            {
                "mesh_path": mesh_path,
                "mask_npz_path": mask_npz_path,
                "out_npz": out_npz,
                "init_frame": init_frame,
            }
        ],
        scene_geom=scene_geom,
        deployment=deployment,
        policy=policy,
        batch_json_path=out_npz.with_suffix(".batch.json"),
    )[0]


_DEFAULT_TRACK_SINGLE_MESH_SEQUENCE = _track_single_mesh_sequence


def _track_mesh_sequences_batch(
    items: Sequence[Mapping[str, Any]],
    *,
    scene_geom: SceneGeometryArtifact,
    deployment: Mapping[str, Any],
    policy: ReconPolicyConfig,
    work_dir: Path,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]]:
    """Track all rigid & articulated part mesh sequences in one single-load worker batch."""
    if not items:
        return []
    if _track_single_mesh_sequence is not _DEFAULT_TRACK_SINGLE_MESH_SEQUENCE:
        return [
            _track_single_mesh_sequence(
                mesh_path=Path(item["mesh_path"]),
                mask_npz_path=Path(item["mask_npz_path"]),
                scene_geom=scene_geom,
                out_npz=Path(item["out_npz"]),
                deployment=deployment,
                policy=policy,
                init_frame=item.get("init_frame"),
            )
            for item in items
        ]
    return _run_pose_track_worker_batch(
        items,
        scene_geom=scene_geom,
        deployment=deployment,
        policy=policy,
        batch_json_path=work_dir / "pose_track_batch.json",
    )


def _choose_base_and_child_parts(
    part_names: Sequence[str],
    part_tracks: Mapping[str, np.ndarray],
    both_obs: np.ndarray,
) -> tuple[str, str]:
    """Select stationary/base part vs moving child part by explicit base hint or lower world motion amplitude."""
    p0, p1 = part_names[0], part_names[1]
    base_tokens = ("base", "body", "bottom", "frame", "housing", "chassis")
    p0_base = any(tok in p0.lower() for tok in base_tokens)
    p1_base = any(tok in p1.lower() for tok in base_tokens)
    if p0_base and not p1_base:
        return p0, p1
    if p1_base and not p0_base:
        return p1, p0

    def _motion_energy(T_seq: np.ndarray) -> float:
        sub = T_seq[both_obs]
        t_disp = float(np.max(np.linalg.norm(sub[:, :3, 3] - sub[0:1, :3, 3], axis=-1)))
        R0_T = sub[0, :3, :3].T
        traces = np.einsum("ij,tji->t", R0_T, sub[:, :3, :3])
        angles = np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0))
        return t_disp + 0.1 * float(np.max(angles))

    e0 = _motion_energy(part_tracks[p0])
    e1 = _motion_energy(part_tracks[p1])
    return (p0, p1) if e0 <= e1 else (p1, p0)


def run_pose_tracking_stage(
    *,
    scene_geom: SceneGeometryArtifact,
    discovery: ObjectDiscoveryArtifact,
    assets: Sequence[BuiltObjectAsset],
    deployment: Mapping[str, Any],
    out_dir: str | Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> ObjectPoseTracksArtifact:
    """Track every rigid & articulated object in Z-up tabletop world coordinates."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    disc_by_id = {d.entity_id: d for d in discovery.objects}

    object_ids: list[str] = []
    T_list: list[np.ndarray] = []
    T_rigid_list: list[np.ndarray] = []
    obs_list: list[np.ndarray] = []
    conf_list: list[np.ndarray] = []
    per_obj_metrics: dict[str, dict[str, Any]] = {}
    used_backends: set[str] = set()

    passive_joint_names: list[str] = []
    passive_joint_cols: list[np.ndarray] = []
    articulated_parts_by_parent: dict[str, list[dict[str, Any]]] = {}

    with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
        depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
    with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
        T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)
        timestamps_s = (
            np.asarray(cz["timestamps_s"], dtype=np.float64)
            if "timestamps_s" in cz
            else np.arange(len(T_wc), dtype=np.float64) / 30.0
        )
    K_mat = np.asarray(scene_geom.K, dtype=np.float64)

    # Collect ALL rigid & explicit 2-part articulated sequences into ONE single-load worker batch
    batch_items: list[dict[str, Any]] = []
    rigid_item_idx: dict[str, int] = {}
    part_item_idx: dict[tuple[str, str], int] = {}
    for asset in assets:
        oid = asset.entity_id
        disc: DiscoveredObject = disc_by_id[oid]
        rigid_item_idx[oid] = len(batch_items)
        batch_items.append(
            {
                "mesh_path": Path(asset.mesh_path),
                "mask_npz_path": Path(disc.mask_npz_path),
                "out_npz": out / f"track_{oid}.npz",
                "init_frame": int(disc.best_frame_idx),
            }
        )
        if asset.kinematic_type == "articulated_1dof" and len(asset.part_mesh_paths) >= 2:
            for pn in list(asset.part_mesh_paths.keys())[:2]:
                part_mask_p = Path(disc.part_mask_npz_paths[pn])
                rec_pf = (disc.part_best_frame_indices or {}).get(pn)
                part_init_f: int | None = None
                if part_mask_p.is_file():
                    with np.load(part_mask_p, allow_pickle=False) as pmz:
                        pmasks = np.asarray(pmz["masks"], dtype=bool)
                        pobs = np.asarray(pmz["observed_mask"], dtype=bool) if "observed_mask" in pmz else None
                    if (
                        isinstance(rec_pf, int)
                        and not isinstance(rec_pf, bool)
                        and 0 <= rec_pf < len(pmasks)
                        and int(pmasks[rec_pf].sum()) > 0
                    ):
                        part_init_f = int(rec_pf)
                    else:
                        part_init_f, _ = select_fallback_best_frame(pmasks, pobs)
                elif isinstance(rec_pf, int) and not isinstance(rec_pf, bool) and rec_pf >= 0:
                    part_init_f = int(rec_pf)
                part_item_idx[(oid, pn)] = len(batch_items)
                batch_items.append(
                    {
                        "mesh_path": Path(asset.part_mesh_paths[pn]),
                        "mask_npz_path": part_mask_p,
                        "out_npz": out / f"track_{oid}__part_{pn}.npz",
                        "init_frame": part_init_f,
                    }
                )

    batch_results = _track_mesh_sequences_batch(
        batch_items,
        scene_geom=scene_geom,
        deployment=deployment,
        policy=policy,
        work_dir=out,
    )

    for asset in assets:
        oid = asset.entity_id
        disc = disc_by_id[oid]
        object_ids.append(oid)

        T_wo, obs, conf, used_bk, metrics = batch_results[rigid_item_idx[oid]]
        v_mesh, _ = load_obj_mesh(Path(asset.mesh_path))
        if len(v_mesh) > 0:
            c_mesh = 0.5 * (v_mesh.min(axis=0) + v_mesh.max(axis=0))
            mesh_radius_m = float(np.max(np.linalg.norm(v_mesh - c_mesh[None, :], axis=-1)))
        else:
            mesh_radius_m = 0.05
        T_wo, obs, glitch_rec = sanitize_isolated_tracking_glitches(
            T_wo,
            obs,
            timestamps_s,
            mesh_radius_m,
            policy=policy,
        )
        metrics["glitch_sanitization"] = glitch_rec

        T_list.append(T_wo)
        T_rigid_list.append(T_wo.copy())
        obs_list.append(obs)
        conf_list.append(conf)
        used_backends.add(used_bk)
        per_obj_metrics[oid] = metrics

        # Path 1: Explicit 2-part articulated masks already provided by Stage B -> mechanism_fit.py SSOT
        if asset.kinematic_type == "articulated_1dof" and len(asset.part_mesh_paths) >= 2:
            pnames = list(asset.part_mesh_paths.keys())[:2]
            tracked_parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for pn in pnames:
                T_p, obs_p, _, _, _ = batch_results[part_item_idx[(oid, pn)]]
                tracked_parts[pn] = (T_p, obs_p)
            both_obs = np.where(tracked_parts[pnames[0]][1] & tracked_parts[pnames[1]][1])[0]
            if len(both_obs) >= 5:
                base_name, child_name = _choose_base_and_child_parts(
                    pnames,
                    {pn: tracked_parts[pn][0] for pn in pnames},
                    both_obs,
                )
                T_base, obs_b = tracked_parts[base_name]
                T_child, _obs_c = tracked_parts[child_name]
                fit_res = classify_and_fit_mechanism(T_base[both_obs], T_child[both_obs])
                if fit_res.get("status") == "fitted":
                    fit = fit_res["fit"]
                    q_full = project_fit_q_ref_to_full_timeline(len(T_wo), both_obs, fit["q_ref"])
                    # Exact SSOT joint naming matching pass1/scene_adapter/parts.py:143 & articulated_mocap.py:337
                    jname = f"rgb_part_joint_{oid}_{child_name}"
                    passive_joint_names.append(jname)
                    passive_joint_cols.append(q_full)
                    child_mesh_p = Path(asset.part_mesh_paths[child_name]).resolve()
                    # R8: defer CoACD until post-Stage-E ensure_final_coacd_hulls; use zero-CoACD visual mass provisionally.
                    child_hulls: list[str] = []
                    child_mass_kg = estimate_mass_from_visual_mesh(child_mesh_p, deployment)
                    part_spec = build_part_spec_from_fit(
                        part_id=child_name,
                        fit=fit,
                        mesh_path=str(child_mesh_p),
                        mesh_sha256=sha(child_mesh_p),
                        mass_kg=child_mass_kg,
                        source_basis=f"recon_two_part_mechanism_fit_{fit_res['selected']}",
                    )
                    articulated_parts_by_parent[oid] = [part_spec]
                    # Bind parent body trajectory to the fitted base part pose so parent+child form a coherent kinematic pair
                    T_list[-1] = T_base
                    obs_list[-1] = obs_b
                    per_obj_metrics[oid]["articulated_fit"] = {
                        "selected": fit_res["selected"],
                        "base_part": base_name,
                        "child_part": child_name,
                        "base_mesh_path": str(Path(asset.part_mesh_paths[base_name]).resolve()),
                        "child_coacd_hulls": child_hulls,
                        "joint_name": jname,
                        "child_mass_kg": round(child_mass_kg, 5),
                        "fit_report": fit["fit_report"],
                    }

        # Path 2: Pure-RGB automatic 1-DoF articulation discovery & 3-way tournament (rigid vs hinge vs slide)
        if oid not in articulated_parts_by_parent and bool(policy.artic_rgb_enabled):
            with np.load(disc.mask_npz_path, allow_pickle=False) as mz:
                obj_masks = np.asarray(mz["masks"], dtype=bool)
            artic_res = discover_and_fit_articulated_rgb(
                oid=oid,
                whole_mesh_path=Path(asset.mesh_path),
                T_wo_rigid=T_wo,
                obs_rigid=obs,
                masks=obj_masks,
                depth_maps=depth_maps,
                K=K_mat,
                T_wc=T_wc,
                init_frame=int(disc.best_frame_idx),
                kinematic_hint=str(asset.kinematic_type),
                out_dir=out,
                deployment=deployment,
                policy=policy,
            )
            if artic_res.get("status") == "articulated":
                jname = str(artic_res["joint_name"])
                passive_joint_names.append(jname)
                passive_joint_cols.append(np.asarray(artic_res["q_ref"], dtype=np.float64))
                articulated_parts_by_parent[oid] = [artic_res["part_spec"]]
                T_list[-1] = np.asarray(artic_res["T_base"], dtype=np.float64)
                per_obj_metrics[oid]["articulated_fit"] = {
                    "selected": artic_res["selected"],
                    "base_part": artic_res["base_part"],
                    "child_part": artic_res["child_part"],
                    "base_mesh_path": artic_res["base_mesh_path"],
                    "child_mesh_path": artic_res["child_mesh_path"],
                    "child_coacd_hulls": artic_res["child_coacd_hulls"],
                    "joint_name": jname,
                    "child_mass_kg": artic_res["child_mass_kg"],
                    "chamfer_ratio": artic_res["chamfer_ratio"],
                    "loss_ratio": artic_res["loss_ratio"],
                    "fit_report": artic_res["part_spec"]["mechanism"]["fit_report"],
                }
            else:
                per_obj_metrics[oid]["articulated_rgb_screen"] = {
                    k: v for k, v in artic_res.items() if k not in ("q_ref", "T_base", "part_spec")
                }

        # Rigid untextured SO(2) gauge canonicalization: always canonicalize the rigid fallback track
        # (`T_rigid_list[-1]`) so Scene Prelude rigid-reversion never leaks unobservable axial spin,
        # and apply to the active track (`T_list[-1]`) strictly for rigid objects (never articulated parts).
        if bool(policy.so2_symmetry_enabled):
            T_rig_clean, sym_rec = canonicalize_so2_unobservable_spin(
                Path(asset.mesh_path),
                T_rigid_list[-1],
                policy=policy,
            )
            if sym_rec.get("applied"):
                T_rigid_list[-1] = T_rig_clean
                if oid not in articulated_parts_by_parent:
                    T_list[-1] = T_rig_clean.copy()
                else:
                    sym_rec = {
                        **sym_rec,
                        "applied_to_active_track": False,
                        "applied_to_rigid_fallback": True,
                    }
            per_obj_metrics[oid]["so2_symmetry_gauge"] = sym_rec

    T_all = np.stack(T_list, axis=0)  # (M, N, 4, 4)
    T_rigid_all = np.stack(T_rigid_list, axis=0)  # (M, N, 4, 4)
    obs_all = np.stack(obs_list, axis=0)  # (M, N)
    conf_all = np.stack(conf_list, axis=0)  # (M, N)

    tracks_npz = out / "object_pose_tracks.npz"
    np.savez_compressed(
        tracks_npz,
        object_ids=np.asarray(object_ids),
        T_world_object=T_all,
        orig_T_world_object_rigid=T_rigid_all,
        object_observed_mask=obs_all,
        object_confidence=conf_all,
    )

    pj_npz: str | None = None
    if passive_joint_names:
        pj_path = out / "passive_joints.npz"
        np.savez_compressed(
            pj_path,
            passive_joint_names=np.asarray(passive_joint_names),
            passive_joint_positions=np.stack(passive_joint_cols, axis=1),  # (N, P)
        )
        pj_npz = str(pj_path)

    art = ObjectPoseTracksArtifact(
        object_ids=object_ids,
        tracks_npz_path=str(tracks_npz),
        tracker_backend=",".join(sorted(used_backends)) or "unknown",
        passive_joint_names=passive_joint_names,
        passive_joint_positions_npz=pj_npz,
        articulated_parts_by_parent=articulated_parts_by_parent,
        per_object_metrics=per_obj_metrics,
    )
    (out / "POSE_TRACKS.json").write_text(json.dumps(art.to_dict(), indent=2) + "\n", encoding="utf-8")
    return art
