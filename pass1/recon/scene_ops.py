"""Immutable SceneEditState, shared scaling SSOT, and 8 white-box atomic scene repair ops.

All operations return ``(new_state, receipt)`` without mutating the caller's ``SceneEditState``
so the Scene Prelude Agent can cleanly evaluate and rollback any regressing step.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import trimesh

from pass1.frontend.components import sha
from pass1.frontend.support_graph import DEFAULT_SUPPORT_CLEARANCE_M
from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    ReconPolicyConfig,
    resolve_physics_gate_params_from_deployment,
)
from pass1.recon.articulated_rgb import (
    compute_part_world_poses_from_spec,
    fit_1dof_articulation_for_split_meshes,
)
from pass1.recon.asset_builder import compute_mass_from_coacd_hulls
from pass1.recon.blender_mesh_editor import (
    BlenderMeshEditError,
    BlenderScriptSecurityError,
    run_blender_mesh_edit,
    run_blender_mesh_split,
)
from pass1.recon.scene_verifier import (
    _rasterize_mesh_silhouette,
    _rot_geodesic_rad,
    build_pure_object_scene_xml,
    compute_reprojection_coverage,
    detect_t0_hand_held_objects,
    run_pure_object_settle,
)
from pass1.scene_adapter.collision_fidelity import load_obj_mesh
from pass1.scene_adapter.settled_reference import _robust_tail_anchor


class SceneOpError(ValueError):
    """Raised when an atomic scene operation violates physical, CAD, or contract invariants."""


def _rescale_obj_mesh(src_path: Path, scale: float, dst_path: Path) -> Path:
    m = trimesh.load(str(src_path), force="mesh", process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(list(m.geometry.values()))
    m.vertices = np.asarray(m.vertices, dtype=np.float64) * float(scale)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(dst_path))
    return dst_path.resolve()


def scale_object_geometry_and_mechanisms(
    *,
    oid: str,
    scale: float,
    mesh_source: str,
    parent_mesh_path: str | Path,
    parent_coacd_hulls: Sequence[str | Path],
    articulated_parts: Sequence[Mapping[str, Any]] | None,
    child_coacd_hulls: Mapping[str, Sequence[str | Path]] | None,
    passive_joint_names: Sequence[str],
    passive_joint_positions: np.ndarray | None,
    out_dir: str | Path,
    deployment: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Single SSOT for coherent positive uniform scaling of parent mesh, CoACD hulls, articulated parts, masses, and slide joints.

    Shared identically by ``pipeline.py`` (Track-3 global_scale) and ``scene_ops.adjust_object_transform``.
    Hard-locks CAD assets (``mesh_source == "supplied_cad_mesh"``).
    """
    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise SceneOpError(f"Uniform scale must be finite and positive, got {scale!r}")
    if str(mesh_source) == "supplied_cad_mesh" and not math.isclose(s, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise SceneOpError(f"CAD hard lock: cannot rescale supplied_cad_mesh {oid!r} (scale={s})")

    dst_dir = Path(out_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    sp = _rescale_obj_mesh(Path(parent_mesh_path).resolve(), s, dst_dir / f"{oid}.obj")
    scaled_hulls: list[str] = []
    for hi, hp in enumerate(parent_coacd_hulls):
        hp_p = Path(hp)
        if hp_p.is_file():
            sh_p = _rescale_obj_mesh(hp_p, s, dst_dir / f"{oid}_hull_{hi:03d}.obj")
            scaled_hulls.append(str(sh_p))
    parent_mass_kg = compute_mass_from_coacd_hulls(scaled_hulls, deployment)

    parts_out = copy.deepcopy(list(articulated_parts or ()))
    child_hulls_out: dict[str, list[str]] = {}
    pj_pos_out = None if passive_joint_positions is None else np.asarray(passive_joint_positions, dtype=np.float64).copy()

    for pspec in parts_out:
        pid = str(pspec.get("id") or "part")
        mesh_rec = pspec.get("mesh")
        if isinstance(mesh_rec, dict) and mesh_rec.get("path") and Path(str(mesh_rec["path"])).is_file():
            cp_scaled = _rescale_obj_mesh(Path(str(mesh_rec["path"])).resolve(), s, dst_dir / f"{oid}_{pid}.obj")
            mesh_rec["path"] = str(cp_scaled)
            mesh_rec["sha256"] = sha(cp_scaled)

        sc_chulls: list[str] = []
        for chi, chp in enumerate((child_coacd_hulls or {}).get(pid) or ()):
            chp_p = Path(chp)
            if chp_p.is_file():
                sch_p = _rescale_obj_mesh(chp_p, s, dst_dir / f"{oid}_{pid}_hull_{chi:03d}.obj")
                sc_chulls.append(str(sch_p))
        child_hulls_out[pid] = sc_chulls

        if isinstance(pspec.get("T_object_part"), list):
            T_op = np.asarray(pspec["T_object_part"], dtype=np.float64)
            if T_op.shape == (4, 4):
                T_op[:3, 3] *= s
                pspec["T_object_part"] = T_op.tolist()

        mech_rec = pspec.get("mechanism")
        if isinstance(mech_rec, dict):
            if sc_chulls:
                mech_rec["mass_kg"] = compute_mass_from_coacd_hulls(sc_chulls, deployment)
            if isinstance(mech_rec.get("pos"), list) and len(mech_rec["pos"]) == 3:
                mech_rec["pos"] = [float(x) * s for x in mech_rec["pos"]]
            if mech_rec.get("joint_type") == "slide":
                if isinstance(mech_rec.get("range"), list) and len(mech_rec["range"]) == 2:
                    mech_rec["range"] = [float(x) * s for x in mech_rec["range"]]
                jname = f"rgb_part_joint_{oid}_{pid}"
                if pj_pos_out is not None and jname in passive_joint_names:
                    col_idx = list(passive_joint_names).index(jname)
                    pj_pos_out[:, col_idx] *= s

    return {
        "mesh_path": str(sp),
        "coacd_hulls": scaled_hulls,
        "mass_kg": float(parent_mass_kg),
        "articulated_parts": parts_out,
        "child_coacd_hulls": child_hulls_out,
        "passive_joint_positions": pj_pos_out,
    }


@dataclass
class SceneEditState:
    """Self-contained synchronized state snapshot for Stage-F pure-object verification and white-box scene repair."""

    object_ids: list[str]
    object_meshes: dict[str, str]
    object_coacd_hulls: dict[str, list[str]]
    object_mesh_sources: dict[str, str]
    object_masses_kg: dict[str, float]
    T_world_object: np.ndarray  # (M, N, 4, 4)
    object_observed_mask: np.ndarray  # (M, N) bool
    object_confidence: np.ndarray  # (M, N) float64
    timestamps_s: np.ndarray  # (N,)
    K: np.ndarray  # (3, 3)
    T_world_camera: np.ndarray  # (N, 4, 4) post-global_scale
    image_size_wh: list[int]
    articulated_parts_by_parent: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    child_coacd_hulls: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    passive_joint_names: list[str] = field(default_factory=list)
    passive_joint_positions: np.ndarray | None = None  # (N, P)
    orig_whole_mesh_paths: dict[str, str] = field(default_factory=dict)
    orig_whole_coacd_hulls: dict[str, list[str]] = field(default_factory=dict)
    orig_T_wo_rigid: dict[str, np.ndarray] = field(default_factory=dict)
    initial_T_wo_by_oid: dict[str, np.ndarray] = field(default_factory=dict)
    articulated_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    frames_dir: str | None = None
    depth_maps: np.ndarray | None = None  # (N, H, W), optional lazy-loaded read-only array
    depth_maps_ref: dict[str, Any] | None = None  # {"path": str, "sha256": str, "key": str, "scale": float}
    obj_masks_by_id: dict[str, np.ndarray] = field(default_factory=dict)
    obj_mask_refs: dict[str, dict[str, Any]] = field(default_factory=dict)  # {oid: {"path", "sha256", "key"}}
    hand_keypoints_21_world: np.ndarray | None = None
    hand_keypoints_21_world_pre_contact: np.ndarray | None = None
    hands_valid: np.ndarray | None = None
    has_contact_span: bool = True
    track: str = "monocular_rgb"
    baseline_reproj: dict[str, dict[str, Any]] = field(default_factory=dict)
    cumulative_scale_by_oid: dict[str, float] = field(default_factory=dict)
    confirmed_rigid_topology: dict[str, str] = field(default_factory=dict)
    locked_static_oids: list[str] = field(default_factory=list)
    ops_log: list[dict[str, Any]] = field(default_factory=list)

    def load_depth_maps(self) -> np.ndarray | None:
        """Return metric depth maps, lazily verifying SHA-256 and loading from ``depth_maps_ref`` on demand."""
        if self.depth_maps is not None:
            return self.depth_maps
        ref = self.depth_maps_ref
        if not isinstance(ref, Mapping) or not ref.get("path"):
            return None
        ref_p = Path(str(ref["path"])).resolve()
        if not ref_p.is_file():
            raise SceneOpError(f"depth_maps_ref file missing: {ref_p}")
        exp_sha = str(ref.get("sha256") or "").strip().lower()
        if len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha):
            raise SceneOpError(f"depth_maps_ref missing valid 64-hex sha256 for {ref_p}: {exp_sha!r}")
        from pass1.frontend.components import sha as _file_sha

        actual_sha = _file_sha(ref_p)
        if actual_sha != exp_sha:
            raise SceneOpError(
                f"depth_maps_ref SHA-256 mismatch for {ref_p}: expected {exp_sha[:16]}, got {actual_sha[:16]}"
            )
        key = str(ref.get("key") or "depth_m")
        scale = float(ref.get("scale", 1.0))
        with np.load(ref_p, allow_pickle=False) as dz:
            if key not in dz:
                raise SceneOpError(f"depth_maps_ref key {key!r} missing in {ref_p}")
            arr = np.asarray(dz[key], dtype=np.float64)
        if not math.isclose(scale, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            arr = arr * scale
        self.depth_maps = arr
        return self.depth_maps

    def clone(self) -> "SceneEditState":
        return SceneEditState(
            object_ids=list(self.object_ids),
            object_meshes=dict(self.object_meshes),
            object_coacd_hulls={k: list(v) for k, v in self.object_coacd_hulls.items()},
            object_mesh_sources=dict(self.object_mesh_sources),
            object_masses_kg=dict(self.object_masses_kg),
            T_world_object=self.T_world_object.copy(),
            object_observed_mask=self.object_observed_mask.copy(),
            object_confidence=self.object_confidence.copy(),
            timestamps_s=self.timestamps_s.copy(),
            K=self.K.copy(),
            T_world_camera=self.T_world_camera.copy(),
            image_size_wh=list(self.image_size_wh),
            articulated_parts_by_parent=copy.deepcopy(self.articulated_parts_by_parent),
            child_coacd_hulls=copy.deepcopy(self.child_coacd_hulls),
            passive_joint_names=list(self.passive_joint_names),
            passive_joint_positions=(
                None if self.passive_joint_positions is None else self.passive_joint_positions.copy()
            ),
            orig_whole_mesh_paths=dict(self.orig_whole_mesh_paths),
            orig_whole_coacd_hulls={k: list(v) for k, v in self.orig_whole_coacd_hulls.items()},
            orig_T_wo_rigid={k: v.copy() for k, v in self.orig_T_wo_rigid.items()},
            initial_T_wo_by_oid={k: v.copy() for k, v in self.initial_T_wo_by_oid.items()},
            articulated_cache=copy.deepcopy(self.articulated_cache),
            frames_dir=self.frames_dir,
            depth_maps=self.depth_maps,  # read-only shared array
            depth_maps_ref=copy.deepcopy(self.depth_maps_ref) if self.depth_maps_ref is not None else None,
            obj_masks_by_id=dict(self.obj_masks_by_id),
            obj_mask_refs=copy.deepcopy(self.obj_mask_refs),
            hand_keypoints_21_world=self.hand_keypoints_21_world,
            hand_keypoints_21_world_pre_contact=self.hand_keypoints_21_world_pre_contact,
            hands_valid=self.hands_valid,
            has_contact_span=bool(self.has_contact_span),
            track=str(self.track),
            baseline_reproj=copy.deepcopy(self.baseline_reproj),
            cumulative_scale_by_oid=dict(self.cumulative_scale_by_oid),
            confirmed_rigid_topology=dict(self.confirmed_rigid_topology),
            locked_static_oids=list(self.locked_static_oids),
            ops_log=copy.deepcopy(self.ops_log),
        )


def validate_scene_edit_state(state: SceneEditState) -> None:
    """Assert strict structural & numerical consistency across all synchronized SceneEditState fields."""
    m = len(state.object_ids)
    ts = np.asarray(state.timestamps_s, dtype=np.float64)
    if ts.ndim != 1 or len(ts) < 1 or not bool(np.all(np.isfinite(ts))):
        raise SceneOpError(f"timestamps_s must be non-empty 1D finite array, got shape={ts.shape}")
    if len(ts) >= 2 and not bool(np.all(np.diff(ts) > 0.0)):
        raise SceneOpError("timestamps_s must be strictly increasing")
    n = int(len(ts))
    if m < 1:
        raise SceneOpError("SceneEditState must contain at least 1 object")
    if len(set(state.object_ids)) != m:
        raise SceneOpError(f"Duplicate object_ids in SceneEditState: {state.object_ids}")
    if state.T_world_object.shape != (m, n, 4, 4) or not np.all(np.isfinite(state.T_world_object)):
        raise SceneOpError(f"T_world_object invalid shape/finiteness: {state.T_world_object.shape}")
    bottom_ref = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    bottom_err = float(np.max(np.abs(np.asarray(state.T_world_object[:, :, 3, :], dtype=np.float64) - bottom_ref[None, None, :])))
    if bottom_err > 1e-4:
        raise SceneOpError(
            f"T_world_object homogeneous bottom rows must be [0,0,0,1] (err={bottom_err:.4g})"
        )
    R = np.asarray(state.T_world_object[:, :, :3, :3], dtype=np.float64)
    RtR = np.einsum("mnji,mnjk->mnik", R, R)
    ortho_err = float(np.max(np.abs(RtR - np.eye(3, dtype=np.float64)[None, None, :, :])))
    det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
    if ortho_err > 1e-2 or det_err > 1e-2:
        raise SceneOpError(
            f"T_world_object rotation matrices must belong to SO(3) (ortho_err={ortho_err:.4g}, det_err={det_err:.4g})"
        )
    if state.object_observed_mask.shape != (m, n):
        raise SceneOpError(f"object_observed_mask shape {state.object_observed_mask.shape} != {(m, n)}")
    if state.object_confidence.shape != (m, n):
        raise SceneOpError(f"object_confidence shape {state.object_confidence.shape} != {(m, n)}")
    for oid in state.object_ids:
        if oid not in state.object_meshes or not Path(state.object_meshes[oid]).is_file():
            raise SceneOpError(f"Missing visual mesh file for {oid!r}")
        if oid not in state.object_coacd_hulls or not state.object_coacd_hulls[oid]:
            raise SceneOpError(f"Missing CoACD hulls for {oid!r}")
    if state.passive_joint_names:
        if (
            state.passive_joint_positions is None
            or state.passive_joint_positions.shape != (n, len(state.passive_joint_names))
            or not np.all(np.isfinite(state.passive_joint_positions))
        ):
            raise SceneOpError("passive_joint_positions shape/finiteness mismatch with passive_joint_names")
    elif state.passive_joint_positions is not None and state.passive_joint_positions.shape[1] != 0:
        raise SceneOpError("passive_joint_positions non-empty while passive_joint_names is empty")


def _exact_passive_joint_names_for_oid(state: SceneEditState, oid: str) -> set[str]:
    """Return the exact passive joint names owned by ``oid`` from ``articulated_parts_by_parent`` (never prefix-match!)."""
    owned: set[str] = set()
    for pspec in state.articulated_parts_by_parent.get(oid) or ():
        pid = str(pspec.get("id") or "").strip()
        if pid:
            owned.add(f"rgb_part_joint_{oid}_{pid}")
    return owned


def _recompute_has_contact_span(
    state: SceneEditState,
    hand_band_m: float | None = None,
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> bool:
    """Recompute boolean contact span between valid hands and surviving objects AND articulated child parts."""
    eff_band_m = (
        float(policy.scene_verifier_unheld_hand_clearance_m)
        if hand_band_m is None
        else float(hand_band_m)
    )
    if state.hand_keypoints_21_world is None or state.hands_valid is None:
        return bool(state.has_contact_span)
    kp = np.asarray(state.hand_keypoints_21_world, dtype=np.float64)
    hv = np.asarray(state.hands_valid, dtype=bool)
    n = int(state.T_world_object.shape[1])
    if kp.ndim != 4 or kp.shape[0] != n or hv.ndim != 2 or hv.shape[1] != n:
        return bool(state.has_contact_span)
    tip_idx = [4, 8, 12, 16, 20]
    pj_names = list(state.passive_joint_names or ())
    pj_pos = state.passive_joint_positions

    for oi, oid in enumerate(state.object_ids):
        v, _ = load_obj_mesh(Path(state.object_meshes[oid]))
        v_lo, v_hi = np.min(v, axis=0), np.max(v, axis=0)
        child_specs: list[tuple[Mapping[str, Any], np.ndarray, np.ndarray, str]] = []
        for pspec in state.articulated_parts_by_parent.get(oid) or ():
            mrec = pspec.get("mesh")
            if isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file():
                cv, _ = load_obj_mesh(Path(str(mrec["path"])))
                pid = str(pspec.get("id") or "part")
                child_specs.append((pspec, np.min(cv, axis=0), np.max(cv, axis=0), f"rgb_part_joint_{oid}_{pid}"))

        for hi in range(min(kp.shape[1], hv.shape[0])):
            for t in np.where(hv[hi])[0]:
                tips_w = kp[t, hi, tip_idx]
                fin = np.all(np.isfinite(tips_w), axis=-1)
                if not np.any(fin):
                    continue
                tips_f = tips_w[fin]
                T_p = state.T_world_object[oi, t]
                R = T_p[:3, :3]
                p = T_p[:3, 3]
                tips_l = (tips_f - p[None, :]) @ R
                clamped = np.clip(tips_l, v_lo[None, :], v_hi[None, :])
                if float(np.min(np.linalg.norm(tips_l - clamped, axis=-1))) <= eff_band_m:
                    return True
                for pspec, c_lo, c_hi, jname in child_specs:
                    qt = 0.0
                    if pj_pos is not None and jname in pj_names:
                        qt = float(pj_pos[t, pj_names.index(jname)])
                    T_c = compute_part_world_poses_from_spec(T_p, pspec, np.array([qt], dtype=np.float64))
                    ctips_l = (tips_f - T_c[:3, 3][None, :]) @ T_c[:3, :3]
                    cclamped = np.clip(ctips_l, c_lo[None, :], c_hi[None, :])
                    if float(np.min(np.linalg.norm(ctips_l - cclamped, axis=-1))) <= eff_band_m:
                        return True
    return False


def _find_opening_stationary_end_idx(
    track: np.ndarray,
    *,
    stat_pos_tol: float,
    stat_rot_tol: float,
) -> int:
    """SSOT contiguous opening stationary rest prefix end index shared by settle_supported_objects & t0_smooth."""
    if len(track) <= 1 or not bool(np.all(np.isfinite(track[0]))):
        return 0
    T_raw0 = track[0]
    disp_all = np.linalg.norm(track[:, :3, 3] - T_raw0[:3, 3][None, :], axis=-1)
    rest_end_idx = 0
    for k in range(1, len(track)):
        if not bool(np.all(np.isfinite(track[k]))):
            break
        rot_k = _rot_geodesic_rad(track[k, :3, :3], T_raw0[:3, :3])
        if float(disp_all[k]) <= stat_pos_tol and rot_k <= stat_rot_tol:
            rest_end_idx = k
        else:
            break
    return rest_end_idx


# ---------------------------------------------------------------------------
# Atomic Op 1: settle_supported_objects
# ---------------------------------------------------------------------------

def settle_supported_objects(
    state: SceneEditState,
    *,
    object_ids: Sequence[str] | None = None,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Adopt native 3 s damped MuJoCo settled t=0 poses for environment-supported objects with C1 prefix blend."""
    validate_scene_edit_state(state)
    phys = resolve_physics_gate_params_from_deployment(deployment)
    T0_map = {oid: state.T_world_object[oi, 0] for oi, oid in enumerate(state.object_ids)}
    pj_q0 = (
        state.passive_joint_positions[0]
        if (state.passive_joint_positions is not None and len(state.passive_joint_positions) > 0)
        else None
    )
    held_t0 = detect_t0_hand_held_objects(
        object_ids=state.object_ids,
        object_meshes=state.object_meshes,
        T_world_object=state.T_world_object,
        hand_keypoints_21_world=state.hand_keypoints_21_world,
        hands_valid=state.hands_valid,
        articulated_parts_by_parent=state.articulated_parts_by_parent,
        passive_joint_names=state.passive_joint_names,
        passive_joint_positions=state.passive_joint_positions,
        timestamps_s=state.timestamps_s,
        support_search_distance_m=phys.initial_support_search_distance_m,
        stationary_position_tolerance_m=phys.stationary_position_tolerance_m,
        stationary_rotation_tolerance_rad=phys.stationary_rotation_tolerance_rad,
        opening_window_s=phys.initial_settle_damping_time_s,
    )
    target_set = set(state.object_ids) if object_ids is None else set(str(x) for x in object_ids)
    unknown = target_set - set(state.object_ids)
    if unknown:
        raise SceneOpError(f"Unknown object_ids in settle_supported_objects: {sorted(unknown)}")
    fixed_set = held_t0 | (set(state.object_ids) - target_set)

    settle = run_pure_object_settle(
        object_ids=state.object_ids,
        object_meshes=state.object_meshes,
        object_coacd_hulls=state.object_coacd_hulls,
        T_world_object_t0=T0_map,
        deployment=deployment,
        phys=phys,
        object_masses_kg=state.object_masses_kg,
        articulated_parts_by_parent=state.articulated_parts_by_parent,
        child_coacd_hulls=state.child_coacd_hulls,
        passive_joint_names=state.passive_joint_names,
        passive_joint_q0=pj_q0,
        hand_held_object_ids=fixed_set,
    )
    if not settle["finite_ok"]:
        raise SceneOpError("Pure-object settle became non-finite; cannot adopt settled poses")

    new_state = state.clone()
    clock = np.asarray(new_state.timestamps_s, dtype=np.float64) - float(new_state.timestamps_s[0])
    blend_dur = float(phys.initial_settle_damping_time_s)
    stat_pos_tol = float(phys.stationary_position_tolerance_m)
    stat_rot_tol = float(phys.stationary_rotation_tolerance_rad)
    applied_deltas: dict[str, dict[str, Any]] = {}

    for oi, oid in enumerate(new_state.object_ids):
        if oid in fixed_set:
            continue
        T_settled = settle["settled_poses"][oid]
        track = new_state.T_world_object[oi]
        T_raw0 = track[0].copy()
        t_delta = T_settled[:3, 3] - T_raw0[:3, 3]
        r_delta = Rotation.from_matrix(T_settled[:3, :3] @ T_raw0[:3, :3].T).as_rotvec()

        # Lock the contiguous opening stationary rest prefix [0..rest_end_idx] strictly to T_settled
        # (SSOT matching settled_reference.py::synchronize_formal_reset using DEPLOYMENT stationary
        # tolerances), then blend the boundary delta via C1 half-cosine over blend_dur.
        rest_end_idx = _find_opening_stationary_end_idx(
            track,
            stat_pos_tol=stat_pos_tol,
            stat_rot_tol=stat_rot_tol,
        )

        full_clip_held = rest_end_idx >= len(track) - 1
        locked_count = rest_end_idx + 1
        if full_clip_held:
            track[:] = T_settled
        else:
            blend_start_s = float(clock[rest_end_idx])
            if blend_dur > 0.0 and locked_count > 1:
                tail_mask = clock[:locked_count] >= (blend_start_s - blend_dur - 1e-12)
                tail_mask[-1] = True
                anchor = _robust_tail_anchor(track[:locked_count][tail_mask])
            else:
                anchor = track[rest_end_idx].copy()
            track[:locked_count] = T_settled
            if blend_dur > 0.0 and locked_count < len(track):
                tail_clock = clock[locked_count:]
                phase = np.clip((tail_clock - blend_start_s) / blend_dur, 0.0, 1.0)
                w_hold = 0.5 * (1.0 + np.cos(np.pi * phase))
                active = w_hold > 0.0
                if np.any(active):
                    t_delta_b = T_settled[:3, 3] - anchor[:3, 3]
                    r_delta_b = Rotation.from_matrix(T_settled[:3, :3] @ anchor[:3, :3].T).as_rotvec()
                    active_idx = np.flatnonzero(active) + locked_count
                    w_act = w_hold[active]
                    track[active_idx, :3, 3] += w_act[:, None] * t_delta_b[None, :]
                    track[active_idx, :3, :3] = (
                        Rotation.from_rotvec(w_act[:, None] * r_delta_b[None, :]).as_matrix()
                        @ track[active_idx, :3, :3]
                    )
            track[0] = T_settled

        applied_deltas[oid] = {
            "trans_m": round(float(np.linalg.norm(t_delta)), 6),
            "rot_rad": round(float(np.linalg.norm(r_delta)), 6),
            "full_clip_held": bool(full_clip_held),
            "stationary_frames_locked": int(locked_count),
            "opening_stationary_end_s": round(float(clock[rest_end_idx]), 6),
        }

    receipt = {
        "op": "settle_supported_objects",
        "settled_objects": sorted(applied_deltas.keys()),
        "fixed_objects": sorted(fixed_set),
        "applied_deltas": applied_deltas,
        "max_settle_pen_m": settle["max_settle_pen_m"],
    }
    new_state.ops_log.append(receipt)
    validate_scene_edit_state(new_state)
    return new_state, receipt


def _parse_finite_vec3(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (str, bytes, Mapping)):
        raise SceneOpError(f"{name} must be a 3-element numeric sequence, got {type(raw).__name__}")
    try:
        seq = list(raw)
    except TypeError as exc:
        raise SceneOpError(f"{name} must be a 3-element numeric sequence") from exc
    if len(seq) != 3 or any(isinstance(v, (bool, np.bool_)) for v in seq):
        raise SceneOpError(f"{name} must have exactly 3 non-bool numeric elements")
    try:
        arr = np.asarray([float(v) for v in seq], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SceneOpError(f"{name} contains non-numeric value") from exc
    if not bool(np.all(np.isfinite(arr))):
        raise SceneOpError(f"{name} must be finite")
    return arr


def _parse_finite_float(raw: Any, name: str) -> float:
    if isinstance(raw, (bool, np.bool_)) or raw is None:
        raise SceneOpError(f"{name} must be a finite number, got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise SceneOpError(f"{name} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(val):
        raise SceneOpError(f"{name} must be finite, got {raw!r}")
    return val


def _resolve_immutable_baseline_track(
    state: SceneEditState,
    new_state: SceneEditState,
    oid: str,
    oi: int,
) -> np.ndarray:
    """Return (and lazily lock) the immutable initial world-pose baseline track for both rigid & articulated objects."""
    exp_shape = state.T_world_object[oi].shape
    base = state.initial_T_wo_by_oid.get(oid)
    if base is not None and np.asarray(base).shape == exp_shape:
        arr = np.asarray(base, dtype=np.float64)
        if oid not in new_state.initial_T_wo_by_oid:
            new_state.initial_T_wo_by_oid[oid] = arr.copy()
        return arr
    if not state.articulated_parts_by_parent.get(oid) and oid in state.orig_T_wo_rigid:
        raw_t = np.asarray(state.orig_T_wo_rigid[oid], dtype=np.float64)
        if raw_t.shape == exp_shape:
            new_state.initial_T_wo_by_oid[oid] = raw_t.copy()
            return raw_t
    locked = state.T_world_object[oi].copy()
    new_state.initial_T_wo_by_oid[oid] = locked.copy()
    return locked


def _find_unoccluded_frames(
    state: SceneEditState,
    oid: str,
    candidate_frames: Sequence[int] | None,
    *,
    policy: ReconPolicyConfig,
) -> tuple[list[int], str | None]:
    """SSOT filter returning unoccluded visible frames for ``oid`` within ``candidate_frames`` (or skip reason)."""
    n_frames = int(state.T_world_object.shape[1])
    masks_oid = state.obj_masks_by_id.get(oid)
    masks_b = np.asarray(masks_oid, dtype=bool) if masks_oid is not None else None
    if masks_b is not None and (
        masks_b.ndim != 3 or masks_b.shape[0] != n_frames or masks_b.shape[1] <= 0 or masks_b.shape[2] <= 0
    ):
        return [], f"mask_shape_mismatch:{list(masks_b.shape)}"
    if masks_b is None:
        return [], None

    areas = masks_b.reshape(n_frames, -1).sum(axis=1)
    nz = areas[areas > 0]
    if len(nz) == 0:
        return [], None

    med_area = float(np.median(nz))
    other_union = np.zeros_like(masks_b, dtype=bool)
    for o_other, m_other in state.obj_masks_by_id.items():
        if o_other != oid and m_other is not None and m_other.shape == masks_b.shape:
            other_union |= np.asarray(m_other, dtype=bool)

    min_area_ratio = float(policy.scene_ops_lock_static_min_area_ratio)
    max_other_ov = float(policy.scene_ops_lock_static_max_other_overlap)
    pool = (
        range(n_frames)
        if candidate_frames is None
        else sorted({int(t) for t in candidate_frames if 0 <= int(t) < n_frames})
    )
    unocc_frames: list[int] = []
    for t in pool:
        if int(areas[t]) > 0 and float(areas[t]) >= min_area_ratio * med_area:
            ov_frac = float(np.sum(masks_b[t] & other_union[t])) / float(max(1, int(areas[t])))
            if ov_frac < max_other_ov:
                unocc_frames.append(t)
    if not unocc_frames:
        return [], "no_unoccluded_frames"
    return unocc_frames, None


def _check_unoccluded_reproj_guard(
    state: SceneEditState,
    new_state: SceneEditState,
    oid: str,
    oi: int,
    *,
    policy: ReconPolicyConfig,
    baseline_track: np.ndarray | None = None,
    candidate_frames: Sequence[int] | None = None,
    frame_weights: np.ndarray | None = None,
    precomputed_unocc: tuple[list[int], str | None] | None = None,
    coverage_key: str = "after_coverage",
    by_frame_key: str = "after_by_frame",
    error_prefix: str = "Refusing trajectory edit",
) -> dict[str, Any]:
    """SSOT anti-cheat 2D SAM3 reprojection guard over unoccluded frames (shared by lock_object_static & window edits).

    Compares the edited trajectory against ``max(current, immutable_baseline)`` for BOTH rigid and articulated
    objects so multi-turn edits cannot cumulatively creep away from the observed RGB silhouette. When
    ``frame_weights`` is supplied, filters to unoccluded active frames first and then focuses on the
    relative high-weight subset (``w >= 0.5 * w_max_visible``, always including the peak-weight visible frame)
    so neither occluded-plateau + visible-ramp bypasses nor wide-ramp mean dilution can occur.
    """
    n_frames = int(state.T_world_object.shape[1])
    if precomputed_unocc is not None:
        unocc_frames, skip_reason = precomputed_unocc
    else:
        unocc_frames, skip_reason = _find_unoccluded_frames(state, oid, candidate_frames, policy=policy)
    if not unocc_frames:
        return {"checked": False, "skipped_reason": skip_reason} if skip_reason else {"checked": False}

    eval_pool = list(unocc_frames)
    peak_vis_frame: int | None = None
    if frame_weights is not None and len(frame_weights) == n_frames:
        w_max_vis = max(float(frame_weights[t]) for t in unocc_frames)
        hi_vis = [t for t in unocc_frames if float(frame_weights[t]) >= 0.5 * w_max_vis - 1e-12]
        if hi_vis:
            eval_pool = hi_vis
        peak_vis_frame = max(eval_pool, key=lambda t: float(frame_weights[t]))

    if len(eval_pool) <= 5:
        check_frames = list(eval_pool)
    else:
        picks = np.linspace(0, len(eval_pool) - 1, 5).round().astype(int)
        check_frames = sorted({eval_pool[int(i)] for i in picks})
        if peak_vis_frame is not None and peak_vis_frame not in check_frames:
            check_frames = sorted(set(check_frames) | {peak_vis_frame})

    orig_cov_cur, orig_by_f = _object_coverage_on_frames(state, oi, state.T_world_object[oi], check_frames)
    orig_cov = orig_cov_cur
    base_arr = baseline_track
    if base_arr is None:
        base_arr = _resolve_immutable_baseline_track(state, new_state, oid, oi)
    if base_arr is not None and base_arr.shape == state.T_world_object[oi].shape:
        orig_cov_base, _ = _object_coverage_on_frames(state, oi, base_arr, check_frames)
        orig_cov = max(orig_cov, orig_cov_base)

    after_cov, after_by_f = _object_coverage_on_frames(
        new_state, oi, new_state.T_world_object[oi], check_frames
    )
    min_ratio = float(policy.scene_verifier_min_rel_reproj_coverage_ratio)
    min_orig_cov = float(policy.scene_ops_lock_static_min_orig_cov)
    guard = {
        "checked": True,
        "keyframes": check_frames,
        "orig_coverage": round(orig_cov, 4),
        coverage_key: round(after_cov, 4),
        "min_required_ratio": round(min_ratio, 4),
        "orig_by_frame": orig_by_f,
        by_frame_key: after_by_f,
    }
    if orig_cov > min_orig_cov and after_cov < min_ratio * orig_cov:
        raise SceneOpError(
            f"{error_prefix} for {oid!r}: unoccluded 2D coverage collapsed "
            f"from {orig_cov:.3f} to {after_cov:.3f} (< {min_ratio:.2f} * {orig_cov:.3f}) "
            f"over keyframes {check_frames}"
        )
    return guard


def _object_assembly_min_z_per_frame(
    state: SceneEditState,
    oid: str,
    track_n44: np.ndarray,
) -> np.ndarray | None:
    """Compute exact per-frame world minimum Z across parent mesh and all valid articulated child meshes (SSOT)."""
    mp = Path(state.object_meshes[oid])
    if not mp.is_file():
        return None
    v_loc, _ = load_obj_mesh(mp)
    n_frames = int(track_n44.shape[0])
    if len(v_loc) == 0 or n_frames == 0:
        return None

    z_min = np.full(n_frames, np.nan, dtype=np.float64)
    fin_p = np.all(np.isfinite(track_n44), axis=(1, 2))
    if bool(np.any(fin_p)):
        Tp = track_n44[fin_p]
        z_min[fin_p] = np.min(v_loc @ Tp[:, 2, :3].T, axis=0) + Tp[:, 2, 3]

    pj_names = list(state.passive_joint_names or ())
    pj_pos = state.passive_joint_positions
    for p_idx, pspec in enumerate(state.articulated_parts_by_parent.get(oid) or ()):
        if not isinstance(pspec, Mapping):
            continue
        mrec = pspec.get("mesh")
        if not (isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file()):
            continue
        cv, _ = load_obj_mesh(Path(str(mrec["path"])))
        if len(cv) == 0:
            continue
        pid = str(pspec.get("id") or f"part_{p_idx}")
        jname = f"rgb_part_joint_{oid}_{pid}"
        q_col = (
            np.asarray(pj_pos[:, pj_names.index(jname)], dtype=np.float64)
            if (pj_pos is not None and pj_pos.ndim == 2 and pj_pos.shape[0] == n_frames and jname in pj_names)
            else None
        )
        for ti in range(n_frames):
            if not bool(fin_p[ti]):
                continue
            qv = float(q_col[ti]) if (q_col is not None and ti < len(q_col)) else 0.0
            if not math.isfinite(qv):
                continue
            try:
                Tc = compute_part_world_poses_from_spec(
                    track_n44[ti], pspec, np.array([qv], dtype=np.float64)
                )
            except (KeyError, TypeError, ValueError):
                continue
            if not bool(np.all(np.isfinite(Tc))):
                continue
            zc = float(np.min(cv @ Tc[2, :3])) + float(Tc[2, 3])
            z_min[ti] = zc if not math.isfinite(float(z_min[ti])) else min(float(z_min[ti]), zc)
    return z_min


def _build_window_cosine_weights(
    clock: np.ndarray,
    *,
    window_t_start_s: float | None,
    window_t_end_s: float | None,
    taper_s: float | None,
    default_taper_s: float,
) -> tuple[np.ndarray, float, float, float]:
    """SSOT C1 raised-cosine window weight builder shared by adjust_object_transform and lock_object_rest_window."""
    total_s = float(clock[-1])
    t_start = _parse_finite_float(window_t_start_s, "window_t_start_s")
    t_end = _parse_finite_float(window_t_end_s, "window_t_end_s")
    if t_start < -1e-4 or t_end < t_start - 1e-6 or t_end > total_s + 1e-4:
        raise SceneOpError(
            f"Invalid window [{t_start:.4f}, {t_end:.4f}]s outside clip span [0.0, {total_s:.4f}]s"
        )
    t_start = max(0.0, min(t_start, total_s))
    t_end = max(t_start, min(t_end, total_s))

    min_taper = min(max(float(default_taper_s), 1e-4), max(total_s, 1e-4)) if total_s > 0.0 else 1e-4
    if taper_s is None:
        eff_taper = max(float(default_taper_s), 1e-4)
    else:
        eff_taper = _parse_finite_float(taper_s, "taper_s")
        if eff_taper <= 0.0 or eff_taper < min_taper - 1e-9:
            raise SceneOpError(
                f"taper_s={eff_taper:.4f}s must be >= {min_taper:.4f}s (DEPLOYMENT settle_damping_time_s)"
            )

    w = np.zeros(len(clock), dtype=np.float64)
    in_plat = (clock >= t_start - 1e-9) & (clock <= t_end + 1e-9)
    w[in_plat] = 1.0
    in_up = (clock > t_start - eff_taper) & (clock < t_start - 1e-9)
    if np.any(in_up):
        w[in_up] = 0.5 * (1.0 + np.cos(np.pi * (t_start - clock[in_up]) / eff_taper))
    in_dn = (clock > t_end + 1e-9) & (clock < t_end + eff_taper)
    if np.any(in_dn):
        w[in_dn] = 0.5 * (1.0 + np.cos(np.pi * (clock[in_dn] - t_end) / eff_taper))
    return w, t_start, t_end, eff_taper


def _check_windowed_reproj_and_occluded_guards(
    state: SceneEditState,
    new_state: SceneEditState,
    oid: str,
    oi: int,
    *,
    baseline_track: np.ndarray,
    active_list: list[int],
    frame_weights: np.ndarray,
    phys: Any,
    policy: ReconPolicyConfig,
    coverage_key: str,
    by_frame_key: str,
    error_prefix: str,
    occluded_error_prefix: str | None = None,
    allow_verified_anchor_snap: bool = False,
    allow_carrier_occluded_ride: bool = False,
) -> dict[str, Any]:
    """SSOT partitioned guard covering every active frame (unoccluded 2D SAM3 + occluded physical bounds)."""
    occ_prefix = occluded_error_prefix if occluded_error_prefix is not None else f"{error_prefix} (occluded)"
    unocc_active, skip_reason = _find_unoccluded_frames(state, oid, active_list, policy=policy)
    reproj_guard = _check_unoccluded_reproj_guard(
        state,
        new_state,
        oid,
        oi,
        policy=policy,
        baseline_track=baseline_track,
        candidate_frames=active_list,
        frame_weights=frame_weights,
        precomputed_unocc=(unocc_active, skip_reason),
        coverage_key=coverage_key,
        by_frame_key=by_frame_key,
        error_prefix=error_prefix,
    )
    track = new_state.T_world_object[oi]
    unocc_set = set(unocc_active)
    occ_idx = [i for i in active_list if i not in unocc_set]
    has_verified_unocc_plateau = bool(
        allow_verified_anchor_snap
        and reproj_guard.get("checked")
        and any(float(frame_weights[t]) >= 1.0 - 1e-12 for t in unocc_active)
    )
    if occ_idx:
        if has_verified_unocc_plateau:
            reproj_guard["occluded_bounds_checked"] = True
            reproj_guard["occluded_snapped_to_verified_anchor"] = True
            reproj_guard["occluded_frame_count"] = int(len(occ_idx))
        elif allow_carrier_occluded_ride:
            reproj_guard["occluded_bounds_checked"] = True
            reproj_guard["occluded_carrier_ride"] = True
            reproj_guard["occluded_frame_count"] = int(len(occ_idx))
        else:
            occ_arr = np.asarray(occ_idx, dtype=np.int64)
            max_cum_trans = float(np.max(np.linalg.norm(track[occ_arr, :3, 3] - baseline_track[occ_arr, :3, 3], axis=-1)))
            max_cum_rot = max(_rot_geodesic_rad(track[k, :3, :3], baseline_track[k, :3, :3]) for k in occ_idx)
            max_occ_trans = float(phys.initial_support_search_distance_m)
            max_occ_rot = float(policy.pose_track_max_step_rot_rad)
            if max_cum_trans > max_occ_trans + 1e-9:
                raise SceneOpError(
                    f"{occ_prefix} for {oid!r}: cumulative translation {max_cum_trans:.4f}m "
                    f"exceeds DEPLOYMENT support_search_distance_m={max_occ_trans:.4f}m"
                )
            if max_cum_rot > max_occ_rot + 1e-9:
                raise SceneOpError(
                    f"{occ_prefix} for {oid!r}: cumulative rotation {max_cum_rot:.4f}rad "
                    f"exceeds policy bound {max_occ_rot:.4f}rad"
                )
            reproj_guard["occluded_bounds_checked"] = True
            reproj_guard["occluded_frame_count"] = int(len(occ_idx))
            reproj_guard["max_cum_trans_m"] = round(max_cum_trans, 6)
            reproj_guard["max_cum_rot_rad"] = round(max_cum_rot, 6)
    return reproj_guard


# ---------------------------------------------------------------------------
# Atomic Op 2: adjust_object_transform
# ---------------------------------------------------------------------------

def adjust_object_transform(
    state: SceneEditState,
    oid: str,
    *,
    dpos_m: Sequence[float] = (0.0, 0.0, 0.0),
    drot_xyz_rad: Sequence[float] = (0.0, 0.0, 0.0),
    uniform_scale: float = 1.0,
    frame_scope: str = "all",
    window_t_start_s: float | None = None,
    window_t_end_s: float | None = None,
    taper_s: float | None = None,
    deployment: Mapping[str, Any] | None = None,
    out_dir: str | Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Apply bounded rigid offset and/or non-CAD uniform scale to one object.

    ``frame_scope`` modes:
      - ``"all"``: constant rigid transform across all frames (required for ``uniform_scale != 1.0``).
      - ``"t0_smooth"``: holds rigid offset across the contiguous opening stationary rest prefix (SSOT with
        ``settle_supported_objects``) then decays via C1 half-cosine over ``initial_settle_damping_time_s``.
      - ``"window"``: C1 raised-cosine rigid offset over ``[window_t_start_s, window_t_end_s]`` with smooth
        cosine ramps of duration ``taper_s`` (>= ``initial_settle_damping_time_s``), forbidden on ``mocap``
        and guarded by an in-window unoccluded 2D SAM3 reprojection coverage check against ``orig_T_wo_rigid``.
    """
    validate_scene_edit_state(state)
    if oid not in state.object_ids:
        raise SceneOpError(f"Unknown object_id: {oid!r}")
    if frame_scope not in ("all", "t0_smooth", "window"):
        raise SceneOpError(f"frame_scope must be 'all', 't0_smooth', or 'window', got {frame_scope!r}")

    dp = _parse_finite_vec3(dpos_m, "dpos_m")
    dr = _parse_finite_vec3(drot_xyz_rad, "drot_xyz_rad")
    sc = _parse_finite_float(uniform_scale, "uniform_scale")
    if sc <= 0.0:
        raise SceneOpError(f"uniform_scale must be positive, got {sc}")

    has_scale = not math.isclose(sc, 1.0, rel_tol=1e-9, abs_tol=1e-9)
    if has_scale and frame_scope != "all":
        raise SceneOpError(f"uniform_scale != 1.0 is mutually exclusive with frame_scope={frame_scope!r}")
    if has_scale and (state.object_mesh_sources.get(oid) == "supplied_cad_mesh" or state.track == "mocap"):
        raise SceneOpError(f"CAD/Mocap hard lock: cannot rescale {oid!r}")
    if frame_scope == "window" and state.track == "mocap":
        raise SceneOpError(f"Mocap hard lock: frame_scope='window' is forbidden on mocap track for {oid!r}")
    if frame_scope != "window" and any(v is not None for v in (window_t_start_s, window_t_end_s, taper_s)):
        raise SceneOpError("window_t_start_s, window_t_end_s, and taper_s are only valid with frame_scope='window'")

    new_state = state.clone()
    oi = new_state.object_ids.index(oid)

    if has_scale:
        prev_cum = float(new_state.cumulative_scale_by_oid.get(oid, 1.0))
        next_cum = prev_cum * sc
        lo_s, hi_s = float(policy.scene_ops_max_scale_ratio[0]), float(policy.scene_ops_max_scale_ratio[1])
        if next_cum < lo_s or next_cum > hi_s:
            raise SceneOpError(
                f"Cumulative scale {next_cum:.4f} for {oid!r} outside policy bounds [{lo_s:.2f}, {hi_s:.2f}]"
            )
        step_dir = Path(out_dir).resolve() / f"op_{len(new_state.ops_log):02d}_scale_{oid}"
        scaled = scale_object_geometry_and_mechanisms(
            oid=oid,
            scale=sc,
            mesh_source=new_state.object_mesh_sources.get(oid, "generated"),
            parent_mesh_path=new_state.object_meshes[oid],
            parent_coacd_hulls=new_state.object_coacd_hulls[oid],
            articulated_parts=new_state.articulated_parts_by_parent.get(oid),
            child_coacd_hulls=new_state.child_coacd_hulls.get(oid),
            passive_joint_names=new_state.passive_joint_names,
            passive_joint_positions=new_state.passive_joint_positions,
            out_dir=step_dir,
            deployment=deployment,
        )
        new_state.object_meshes[oid] = scaled["mesh_path"]
        new_state.object_coacd_hulls[oid] = scaled["coacd_hulls"]
        new_state.object_masses_kg[oid] = scaled["mass_kg"]
        if oid in new_state.articulated_parts_by_parent:
            new_state.articulated_parts_by_parent[oid] = scaled["articulated_parts"]
            new_state.child_coacd_hulls[oid] = scaled["child_coacd_hulls"]
        if scaled["passive_joint_positions"] is not None:
            new_state.passive_joint_positions = scaled["passive_joint_positions"]
        new_state.cumulative_scale_by_oid[oid] = round(next_cum, 6)

    R_delta = Rotation.from_euler("xyz", dr, degrees=False).as_matrix()
    rvec_delta = Rotation.from_matrix(R_delta).as_rotvec()
    rot_mag = float(np.linalg.norm(rvec_delta))
    track = new_state.T_world_object[oi]
    baseline_track = _resolve_immutable_baseline_track(state, new_state, oid, oi)
    window_receipt_extra: dict[str, Any] = {}

    if frame_scope == "all":
        phys = resolve_physics_gate_params_from_deployment(deployment)
        # Guard against detaching any sustained clean worktop-resting span (in current OR immutable baseline
        # track, across parent + articulated child meshes) via a rigid vertical lift — even when combined with
        # uniform_scale != 1.0 (e.g., uniform_scale=1.0001 + dpos_z=+50mm cannot bypass!).
        has_rigid_delta = float(np.linalg.norm(dp)) > 1e-12 or rot_mag > 1e-12
        if has_rigid_delta and len(track) >= 3:
            z_cur = _object_assembly_min_z_per_frame(state, oid, state.T_world_object[oi])
            z_base = _object_assembly_min_z_per_frame(state, oid, baseline_track)
            z_scale_only = _object_assembly_min_z_per_frame(new_state, oid, track) if has_scale else z_cur
            wt_spans: list[tuple[int, int]] = []
            clock_all = np.asarray(new_state.timestamps_s, dtype=np.float64) - float(new_state.timestamps_s[0])
            if z_cur is not None:
                lo_wt = -float(phys.static_penetration_limit_m) - 1e-9
                hi_wt = float(DEFAULT_SUPPORT_CLEARANCE_M) + 1e-9
                clean_wt = np.isfinite(z_cur) & (z_cur >= lo_wt) & (z_cur <= hi_wt)
                if z_base is not None:
                    clean_wt = clean_wt | (np.isfinite(z_base) & (z_base >= lo_wt) & (z_base <= hi_wt))
                sustain_s = max(0.0, float(phys.initial_settle_sustain_s))
                i_w = 0
                while i_w < len(clean_wt):
                    if not bool(clean_wt[i_w]):
                        i_w += 1
                        continue
                    j_w = i_w + 1
                    while j_w < len(clean_wt) and bool(clean_wt[j_w]):
                        j_w += 1
                    if (j_w - i_w) >= 3 and float(clock_all[j_w - 1] - clock_all[i_w]) >= sustain_s - 1e-9:
                        wt_spans.append((i_w, j_w - 1))
                    i_w = j_w
            track[:, :3, 3] += dp[None, :]
            if rot_mag > 1e-12:
                track[:, :3, :3] = np.einsum("ij,tjk->tik", R_delta, track[:, :3, :3])
            if wt_spans:
                z_after = _object_assembly_min_z_per_frame(new_state, oid, track)
                if z_after is not None:
                    for ws, we in wt_spans:
                        seg_after = z_after[ws : we + 1]
                        fin_a = seg_after[np.isfinite(seg_after)]
                        if len(fin_a) == 0:
                            continue
                        med_after = float(np.median(fin_a))
                        if med_after <= float(DEFAULT_SUPPORT_CLEARANCE_M) + 1e-9:
                            continue
                        if has_scale and z_scale_only is not None:
                            seg_sc = z_scale_only[ws : we + 1]
                            fin_sc = seg_sc[np.isfinite(seg_sc)]
                            if len(fin_sc) > 0 and med_after <= float(np.median(fin_sc)) + 1e-6:
                                continue
                        seg_b = z_cur[ws : we + 1]
                        fin_b = seg_b[np.isfinite(seg_b)]
                        med_before = float(np.median(fin_b)) if len(fin_b) > 0 else 0.0
                        raise SceneOpError(
                            f"Refusing frame_scope='all' transform for {oid!r}: detaches sustained worktop-resting "
                            f"span t={float(clock_all[ws]):.2f}..{float(clock_all[we]):.2f}s "
                            f"(z_min: {med_before * 1000.0:.1f}mm -> {med_after * 1000.0:.1f}mm > "
                            f"{float(DEFAULT_SUPPORT_CLEARANCE_M) * 1000.0:.1f}mm) off the worktop; "
                            f"use frame_scope='t0_smooth'/'window' or lock_object_rest_window for localized edits, "
                            f"or edit an oversized supporting container mesh with Blender"
                        )
        else:
            track[:, :3, 3] += dp[None, :]
            if rot_mag > 1e-12:
                track[:, :3, :3] = np.einsum("ij,tjk->tik", R_delta, track[:, :3, :3])
    elif frame_scope == "t0_smooth":
        phys = resolve_physics_gate_params_from_deployment(deployment)
        clock = np.asarray(new_state.timestamps_s, dtype=np.float64) - float(new_state.timestamps_s[0])
        dur = max(float(phys.initial_settle_damping_time_s), 1e-4)
        rest_end_idx = _find_opening_stationary_end_idx(
            track,
            stat_pos_tol=float(phys.stationary_position_tolerance_m),
            stat_rot_tol=float(phys.stationary_rotation_tolerance_rad),
        )
        blend_start_s = float(clock[rest_end_idx])
        w = np.zeros(len(clock), dtype=np.float64)
        w[: rest_end_idx + 1] = 1.0
        if rest_end_idx + 1 < len(clock):
            tail_clock = clock[rest_end_idx + 1 :]
            phase = np.clip((tail_clock - blend_start_s) / dur, 0.0, 1.0)
            w[rest_end_idx + 1 :] = 0.5 * (1.0 + np.cos(np.pi * phase))
        active = w > 0.0
        if np.any(active):
            idx = np.flatnonzero(active)
            wa = w[idx]
            track[idx, :3, 3] += wa[:, None] * dp[None, :]
            if rot_mag > 1e-12:
                track[idx, :3, :3] = (
                    Rotation.from_rotvec(wa[:, None] * rvec_delta[None, :]).as_matrix() @ track[idx, :3, :3]
                )
        if (
            rest_end_idx < len(track) - 1
            and oid in new_state.locked_static_oids
            and (float(np.linalg.norm(dp)) > 1e-12 or rot_mag > 1e-12)
        ):
            new_state.locked_static_oids.remove(oid)
        new_state.has_contact_span = _recompute_has_contact_span(new_state, policy=policy)
        window_receipt_extra = {
            "stationary_frames_held": int(rest_end_idx + 1),
            "opening_stationary_end_s": round(blend_start_s, 6),
        }
    else:
        phys = resolve_physics_gate_params_from_deployment(deployment)
        clock = np.asarray(new_state.timestamps_s, dtype=np.float64) - float(new_state.timestamps_s[0])
        w, t_start, t_end, eff_taper = _build_window_cosine_weights(
            clock,
            window_t_start_s=window_t_start_s,
            window_t_end_s=window_t_end_s,
            taper_s=taper_s,
            default_taper_s=float(phys.initial_settle_damping_time_s),
        )

        trans_mag = float(np.linalg.norm(dp))
        max_ramp_lin_vel = 0.5 * math.pi * trans_mag / eff_taper
        if max_ramp_lin_vel > float(policy.scene_ops_window_max_lin_vel_m_s) + 1e-9:
            raise SceneOpError(
                f"Windowed translation ramp linear speed {max_ramp_lin_vel:.3f}m/s exceeds "
                f"policy bound {float(policy.scene_ops_window_max_lin_vel_m_s):.3f}m/s; increase taper_s or reduce dpos"
            )

        max_ramp_ang_vel = 0.5 * math.pi * rot_mag / eff_taper
        if max_ramp_ang_vel > float(policy.pose_track_max_ang_vel_rad_s) + 1e-9:
            raise SceneOpError(
                f"Windowed rotation ramp angular speed {max_ramp_ang_vel:.3f}rad/s exceeds "
                f"policy bound {float(policy.pose_track_max_ang_vel_rad_s):.3f}rad/s; increase taper_s or reduce drot"
            )

        active = w > 0.0
        if not bool(np.any(active)):
            raise SceneOpError(
                f"Window [{t_start:.4f}, {t_end:.4f}]s with taper_s={eff_taper:.4f}s covers zero trajectory frames"
            )
        idx = np.flatnonzero(active)
        wa = w[idx]
        track[idx, :3, 3] += wa[:, None] * dp[None, :]
        if rot_mag > 1e-12:
            track[idx, :3, :3] = (
                Rotation.from_rotvec(wa[:, None] * rvec_delta[None, :]).as_matrix() @ track[idx, :3, :3]
            )

        active_list = [int(i) for i in idx]
        reproj_guard = _check_windowed_reproj_and_occluded_guards(
            state,
            new_state,
            oid,
            oi,
            baseline_track=baseline_track,
            active_list=active_list,
            frame_weights=w,
            phys=phys,
            policy=policy,
            coverage_key="edited_coverage",
            by_frame_key="edited_by_frame",
            error_prefix="Refusing windowed transform",
            occluded_error_prefix="Refusing occluded windowed transform",
        )

        new_state.has_contact_span = _recompute_has_contact_span(new_state, policy=policy)
        if oid in new_state.locked_static_oids and (trans_mag > 1e-12 or rot_mag > 1e-12):
            new_state.locked_static_oids.remove(oid)
        window_receipt_extra = {
            "window_t_start_s": round(t_start, 6),
            "window_t_end_s": round(t_end, 6),
            "taper_s": round(eff_taper, 6),
            "active_frame_count": int(len(idx)),
            "reproj_guard": reproj_guard,
        }

    receipt = {
        "op": "adjust_object_transform",
        "oid": oid,
        "dpos_m": [round(float(x), 6) for x in dp.tolist()],
        "drot_xyz_rad": [round(float(x), 6) for x in dr.tolist()],
        "uniform_scale": round(sc, 6),
        "frame_scope": frame_scope,
        **window_receipt_extra,
    }
    new_state.ops_log.append(receipt)
    validate_scene_edit_state(new_state)
    return new_state, receipt


# ---------------------------------------------------------------------------
# Atomic Op 3: set_object_articulation_mode (bidirectional lossless)
# ---------------------------------------------------------------------------

def set_object_articulation_mode(
    state: SceneEditState,
    oid: str,
    *,
    mode: str,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Losslessly toggle one object between ``'rigid'`` and ``'articulated'`` modes."""
    validate_scene_edit_state(state)
    if oid not in state.object_ids:
        raise SceneOpError(f"Unknown object_id: {oid!r}")
    mode_l = str(mode).strip().lower()
    if mode_l not in ("rigid", "articulated"):
        raise SceneOpError(f"mode must be 'rigid' or 'articulated', got {mode!r}")

    new_state = state.clone()
    oi = new_state.object_ids.index(oid)
    currently_artic = bool(new_state.articulated_parts_by_parent.get(oid))

    if mode_l == "rigid":
        if oid in new_state.locked_static_oids:
            new_state.locked_static_oids = [x for x in new_state.locked_static_oids if x != oid]
        new_state.confirmed_rigid_topology.pop(oid, None)
        if not currently_artic:
            receipt = {"op": "set_object_articulation_mode", "oid": oid, "mode": "rigid", "changed": False}
            new_state.ops_log.append(receipt)
            return new_state, receipt

        # Snapshot current articulated state into articulated_cache for lossless round-trip!
        owned_joints = _exact_passive_joint_names_for_oid(new_state, oid)
        parts_saved = copy.deepcopy(new_state.articulated_parts_by_parent.pop(oid, []))
        chulls_saved = copy.deepcopy(new_state.child_coacd_hulls.pop(oid, {}))
        saved_jnames: list[str] = []
        saved_jcols: list[np.ndarray] = []
        keep_indices: list[int] = []
        for idx, jn in enumerate(new_state.passive_joint_names):
            if jn in owned_joints:
                saved_jnames.append(jn)
                if new_state.passive_joint_positions is not None:
                    saved_jcols.append(new_state.passive_joint_positions[:, idx].copy())
            else:
                keep_indices.append(idx)

        new_state.articulated_cache[oid] = {
            "base_mesh_path": new_state.object_meshes[oid],
            "base_coacd_hulls": list(new_state.object_coacd_hulls[oid]),
            "base_T_wo": new_state.T_world_object[oi].copy(),
            "initial_T_wo": new_state.initial_T_wo_by_oid.get(oid, new_state.T_world_object[oi]).copy(),
            "parts": parts_saved,
            "child_coacd_hulls": chulls_saved,
            "joint_names": saved_jnames,
            "joint_cols": saved_jcols,
            "cumulative_scale": float(new_state.cumulative_scale_by_oid.get(oid, 1.0)),
        }
        new_state.passive_joint_names = [new_state.passive_joint_names[i] for i in keep_indices]
        if new_state.passive_joint_positions is not None:
            if keep_indices:
                new_state.passive_joint_positions = new_state.passive_joint_positions[:, keep_indices]
            else:
                new_state.passive_joint_positions = None

        # Restore original whole-object mesh, CoACD hulls, mass, and rigid 6-DoF track, resetting cumulative_scale to 1.0
        if oid in new_state.orig_whole_mesh_paths and Path(new_state.orig_whole_mesh_paths[oid]).is_file():
            new_state.object_meshes[oid] = new_state.orig_whole_mesh_paths[oid]
        if oid in new_state.orig_whole_coacd_hulls and new_state.orig_whole_coacd_hulls[oid]:
            new_state.object_coacd_hulls[oid] = list(new_state.orig_whole_coacd_hulls[oid])
        if oid in new_state.orig_T_wo_rigid and new_state.orig_T_wo_rigid[oid].shape == new_state.T_world_object[oi].shape:
            new_state.T_world_object[oi] = new_state.orig_T_wo_rigid[oid].copy()
        new_state.cumulative_scale_by_oid[oid] = 1.0
        new_state.object_masses_kg[oid] = compute_mass_from_coacd_hulls(new_state.object_coacd_hulls[oid], deployment)

        # Apply the same SSOT bounded worktop non-penetration projection to the restored rigid track
        # (pipeline.py only projected the articulated track prior to Stage F, leaving orig_T_wo_rigid raw).
        worktop_proj_rec: dict[str, Any] | None = None
        if new_state.track != "mocap":
            from pass1.recon.trajectory_feasibility import project_trajectories_above_worktop

            phys_gate = resolve_physics_gate_params_from_deployment(deployment)
            sub_T, worktop_proj_rec = project_trajectories_above_worktop(
                new_state.T_world_object[oi : oi + 1],
                [oid],
                {oid: new_state.object_meshes[oid]},
                new_state.timestamps_s,
                articulated_parts_by_parent={},
                passive_joint_names=[],
                passive_joint_positions=None,
                obj_masks_by_id={oid: new_state.obj_masks_by_id[oid]} if oid in new_state.obj_masks_by_id else None,
                T_world_camera=new_state.T_world_camera,
                K=new_state.K,
                phys=phys_gate,
                policy=policy,
            )
            new_state.T_world_object[oi] = sub_T[0]
        # Synchronize immutable baseline to the canonical restored rigid track (prevents stale articulated base from blocking valid rigid edits)
        new_state.initial_T_wo_by_oid[oid] = new_state.T_world_object[oi].copy()

        receipt = {
            "op": "set_object_articulation_mode",
            "oid": oid,
            "mode": "rigid",
            "changed": True,
            "removed_joints": saved_jnames,
            "worktop_projection": worktop_proj_rec,
        }
        new_state.ops_log.append(receipt)
        validate_scene_edit_state(new_state)
        return new_state, receipt

    # mode_l == "articulated"
    new_state.confirmed_rigid_topology.pop(oid, None)
    if currently_artic:
        receipt = {"op": "set_object_articulation_mode", "oid": oid, "mode": "articulated", "changed": False}
        new_state.ops_log.append(receipt)
        return new_state, receipt

    cached = new_state.articulated_cache.get(oid)
    if not cached:
        raise SceneOpError(
            f"No cached articulated decomposition exists for {oid!r}; use edit_or_split_mesh_with_blender(mode='split') first."
        )
    new_state.object_meshes[oid] = str(cached["base_mesh_path"])
    new_state.object_coacd_hulls[oid] = list(cached["base_coacd_hulls"])
    new_state.T_world_object[oi] = np.asarray(cached["base_T_wo"], dtype=np.float64).copy()
    new_state.initial_T_wo_by_oid[oid] = np.asarray(
        cached.get("initial_T_wo", cached["base_T_wo"]), dtype=np.float64
    ).copy()
    new_state.cumulative_scale_by_oid[oid] = float(cached.get("cumulative_scale", 1.0))
    new_state.object_masses_kg[oid] = compute_mass_from_coacd_hulls(new_state.object_coacd_hulls[oid], deployment)
    new_state.articulated_parts_by_parent[oid] = copy.deepcopy(cached["parts"])
    new_state.child_coacd_hulls[oid] = copy.deepcopy(cached["child_coacd_hulls"])
    for jn, jcol in zip(cached["joint_names"], cached["joint_cols"], strict=True):
        new_state.passive_joint_names.append(jn)
        col_2d = np.asarray(jcol, dtype=np.float64).reshape(-1, 1)
        if new_state.passive_joint_positions is None:
            new_state.passive_joint_positions = col_2d
        else:
            new_state.passive_joint_positions = np.concatenate([new_state.passive_joint_positions, col_2d], axis=1)

    receipt = {
        "op": "set_object_articulation_mode",
        "oid": oid,
        "mode": "articulated",
        "changed": True,
        "restored_joints": list(cached["joint_names"]),
    }
    new_state.ops_log.append(receipt)
    validate_scene_edit_state(new_state)
    return new_state, receipt


# ---------------------------------------------------------------------------
# Atomic Op 4: drop_duplicate_object
# ---------------------------------------------------------------------------

def drop_duplicate_object(
    state: SceneEditState,
    oid: str,
    *,
    duplicate_of: str,
    reason: str,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Atomically drop a duplicate object after verifying genuine spatial or 2D mask overlap with ``duplicate_of``."""
    validate_scene_edit_state(state)
    if oid not in state.object_ids:
        raise SceneOpError(f"Unknown oid to drop: {oid!r}")
    if duplicate_of not in state.object_ids or duplicate_of == oid:
        raise SceneOpError(f"duplicate_of must be another existing object_id, got {duplicate_of!r}")
    if len(state.object_ids) <= 1:
        raise SceneOpError("Cannot drop the sole remaining object in the scene")
    if state.object_mesh_sources.get(oid) == "supplied_cad_mesh" or state.track == "mocap":
        raise SceneOpError(f"CAD/Mocap hard lock: cannot drop supplied/mocap object {oid!r}")

    # Evidence guard: require genuine 2D mask overlap OR true 3D volumetric overlap (never mere adjacency gap!)
    has_2d_evidence = False
    has_2d_masks = False
    evidence_detail: dict[str, Any] = {}
    ma = state.obj_masks_by_id.get(oid)
    mb = state.obj_masks_by_id.get(duplicate_of)
    if ma is not None and mb is not None and ma.shape == mb.shape and int(np.sum(ma)) > 0 and int(np.sum(mb)) > 0:
        has_2d_masks = True
        inter = int(np.sum(ma & mb))
        union = int(np.sum(ma | mb))
        min_a = max(1, min(int(np.sum(ma)), int(np.sum(mb))))
        iou = float(inter) / float(max(1, union))
        cont = float(inter) / float(min_a)
        evidence_detail["mask_iou"] = round(iou, 4)
        evidence_detail["mask_containment"] = round(cont, 4)
        if iou >= 0.30 or cont >= 0.50:
            has_2d_evidence = True

    oi_a = state.object_ids.index(oid)
    oi_b = state.object_ids.index(duplicate_of)
    va, _ = load_obj_mesh(Path(state.object_meshes[oid]))
    vb, _ = load_obj_mesh(Path(state.object_meshes[duplicate_of]))
    Ta = state.T_world_object[oi_a, 0]
    Tb = state.T_world_object[oi_b, 0]
    va_w = (va @ Ta[:3, :3].T) + Ta[:3, 3][None, :]
    vb_w = (vb @ Tb[:3, :3].T) + Tb[:3, 3][None, :]
    lo_a, hi_a = va_w.min(axis=0), va_w.max(axis=0)
    lo_b, hi_b = vb_w.min(axis=0), vb_w.max(axis=0)
    gap_vec = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    aabb_gap = float(np.linalg.norm(gap_vec))
    ov_dims = np.maximum(0.0, np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b))
    vol_ov = float(np.prod(ov_dims))
    vol_a = float(np.prod(np.maximum(hi_a - lo_a, 1e-9)))
    vol_b = float(np.prod(np.maximum(hi_b - lo_b, 1e-9)))
    vol_overlap_ratio = vol_ov / max(min(vol_a, vol_b), 1e-12)
    evidence_detail["t0_aabb_gap_m"] = round(aabb_gap, 5)
    evidence_detail["t0_3d_aabb_overlap_ratio"] = round(vol_overlap_ratio, 4)
    has_3d_evidence = bool(aabb_gap <= 1e-6 and vol_overlap_ratio >= 0.15)

    # If 2D masks are available and disjoint (near-zero overlap), do NOT drop merely from 3D overlap/adjacency!
    if has_2d_masks:
        has_evidence = has_2d_evidence or (has_3d_evidence and float(evidence_detail.get("mask_containment", 0.0)) >= 0.15)
    else:
        has_evidence = has_3d_evidence

    if not has_evidence:
        raise SceneOpError(
            f"Refusing to drop {oid!r} as duplicate of {duplicate_of!r}: no 2D mask or 3D spatial overlap ({evidence_detail})"
        )

    new_state = state.clone()
    owned_joints = _exact_passive_joint_names_for_oid(new_state, oid)
    keep_obj_idx = [i for i, x in enumerate(new_state.object_ids) if x != oid]
    new_state.object_ids = [new_state.object_ids[i] for i in keep_obj_idx]
    new_state.T_world_object = new_state.T_world_object[keep_obj_idx]
    new_state.object_observed_mask = new_state.object_observed_mask[keep_obj_idx]
    new_state.object_confidence = new_state.object_confidence[keep_obj_idx]

    for dct in (
        new_state.object_meshes,
        new_state.object_coacd_hulls,
        new_state.object_mesh_sources,
        new_state.object_masses_kg,
        new_state.articulated_parts_by_parent,
        new_state.child_coacd_hulls,
        new_state.orig_whole_mesh_paths,
        new_state.orig_whole_coacd_hulls,
        new_state.orig_T_wo_rigid,
        new_state.initial_T_wo_by_oid,
        new_state.articulated_cache,
        new_state.obj_masks_by_id,
        new_state.obj_mask_refs,
        new_state.baseline_reproj,
        new_state.cumulative_scale_by_oid,
        new_state.confirmed_rigid_topology,
    ):
        dct.pop(oid, None)
    if oid in new_state.locked_static_oids:
        new_state.locked_static_oids = [x for x in new_state.locked_static_oids if x != oid]

    keep_j = [i for i, jn in enumerate(new_state.passive_joint_names) if jn not in owned_joints]
    removed_j = [jn for jn in new_state.passive_joint_names if jn in owned_joints]
    new_state.passive_joint_names = [new_state.passive_joint_names[i] for i in keep_j]
    if new_state.passive_joint_positions is not None:
        new_state.passive_joint_positions = (
            new_state.passive_joint_positions[:, keep_j] if keep_j else None
        )

    new_state.has_contact_span = _recompute_has_contact_span(new_state, policy=policy)
    receipt = {
        "op": "drop_duplicate_object",
        "oid": oid,
        "duplicate_of": duplicate_of,
        "reason": str(reason),
        "evidence": evidence_detail,
        "removed_joints": removed_j,
        "has_contact_span_after": new_state.has_contact_span,
    }
    new_state.ops_log.append(receipt)
    validate_scene_edit_state(new_state)
    return new_state, receipt


# ---------------------------------------------------------------------------
# Atomic Op 5: edit_or_split_mesh_with_blender
# ---------------------------------------------------------------------------

def edit_or_split_mesh_with_blender(
    state: SceneEditState,
    oid: str,
    *,
    mode: str,
    bpy_script: str,
    reason: str,
    part_id: str | None = None,
    joint_spec: Mapping[str, Any] | None = None,
    deployment: Mapping[str, Any] | None = None,
    out_dir: str | Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Edit or split a non-CAD mesh via sandboxed Blender 4.5+ and refresh CoACD, masses, and 1-DoF kinematics."""
    validate_scene_edit_state(state)
    if oid not in state.object_ids:
        raise SceneOpError(f"Unknown object_id: {oid!r}")
    mesh_source = state.object_mesh_sources.get(oid, "generated")
    if mesh_source == "supplied_cad_mesh" or state.track == "mocap":
        raise SceneOpError(
            f"CAD/Mocap hard lock: edit_or_split_mesh_with_blender forbidden for {oid!r} "
            f"(mesh_source={mesh_source!r}, track={state.track!r})"
        )
    mode_l = str(mode).strip().lower()
    if mode_l not in ("edit", "split"):
        raise SceneOpError(f"mode must be 'edit' or 'split', got {mode!r}")

    new_state = state.clone()
    step_dir = Path(out_dir).resolve() / f"op_{len(new_state.ops_log):02d}_blender_{mode_l}_{oid}"
    step_dir.mkdir(parents=True, exist_ok=True)

    try:
        if mode_l == "edit":
            if part_id is None:
                in_obj = Path(new_state.object_meshes[oid]).resolve()
                out_obj = step_dir / f"{oid}_edited.obj"
                res = run_blender_mesh_edit(
                    in_obj,
                    out_obj,
                    bpy_script,
                    deployment=deployment,
                    policy=policy,
                    blender_bin=blender_bin,
                    mesh_source=mesh_source,
                    track=new_state.track,
                    coacd_out_dir=step_dir / "coacd",
                    entity_id=oid,
                )
                new_state.object_meshes[oid] = res["out_obj"]
                new_state.object_coacd_hulls[oid] = list(res["coacd_hull_paths"])
                new_state.object_masses_kg[oid] = compute_mass_from_coacd_hulls(res["coacd_hull_paths"], deployment)
            else:
                parts = new_state.articulated_parts_by_parent.get(oid) or []
                match_idx = next((i for i, p in enumerate(parts) if str(p.get("id")) == str(part_id)), None)
                if match_idx is None:
                    raise SceneOpError(f"Articulated part_id {part_id!r} not found under {oid!r}")
                pspec = parts[match_idx]
                mrec = pspec.get("mesh")
                if not (isinstance(mrec, dict) and mrec.get("path") and Path(str(mrec["path"])).is_file()):
                    raise SceneOpError(f"Articulated part {oid}:{part_id} has no valid mesh path")
                out_obj = step_dir / f"{oid}_{part_id}_edited.obj"
                res = run_blender_mesh_edit(
                    Path(str(mrec["path"])).resolve(),
                    out_obj,
                    bpy_script,
                    deployment=deployment,
                    policy=policy,
                    blender_bin=blender_bin,
                    mesh_source=mesh_source,
                    track=new_state.track,
                    coacd_out_dir=step_dir / "coacd",
                    entity_id=f"{oid}_{part_id}",
                )
                mrec["path"] = res["out_obj"]
                mrec["sha256"] = sha(Path(res["out_obj"]))
                new_state.child_coacd_hulls.setdefault(oid, {})[str(part_id)] = list(res["coacd_hull_paths"])
                if isinstance(pspec.get("mechanism"), dict):
                    pspec["mechanism"]["mass_kg"] = compute_mass_from_coacd_hulls(res["coacd_hull_paths"], deployment)

            receipt = {
                "op": "edit_or_split_mesh_with_blender",
                "oid": oid,
                "mode": "edit",
                "part_id": part_id,
                "reason": str(reason),
                "hygiene": res["hygiene"],
                "advisories": res["advisories"],
                "out_obj": res["out_obj"],
            }
            new_state.ops_log.append(receipt)
            validate_scene_edit_state(new_state)
            return new_state, receipt

        # mode_l == "split"
        if not isinstance(joint_spec, Mapping):
            raise SceneOpError("mode='split' requires joint_spec dict with joint_type, axis, pos")
        # Invariant: orig_whole_mesh_paths[oid] ALWAYS stores the unscaled (scale=1.0) whole mesh.
        # - Rigid -> split: split the CURRENT mesh (which already reflects cumulative_scale & any prior Blender edits)
        #   WITHOUT overwriting orig_whole_mesh_paths[oid] (unless missing).
        # - Articulated -> re-split: rescale the unscaled orig_whole_mesh_paths[oid] ONCE by cumulative_scale (never scale^2!).
        is_currently_artic = bool(new_state.articulated_parts_by_parent.get(oid))
        if not is_currently_artic:
            in_obj = Path(new_state.object_meshes[oid]).resolve()
            cum_s_cur = float(new_state.cumulative_scale_by_oid.get(oid, 1.0))
            if oid not in new_state.orig_whole_mesh_paths:
                if not math.isclose(cum_s_cur, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                    unscaled_p = _rescale_obj_mesh(in_obj, 1.0 / cum_s_cur, step_dir / f"{oid}_orig_unscaled.obj")
                    new_state.orig_whole_mesh_paths[oid] = str(unscaled_p)
                else:
                    new_state.orig_whole_mesh_paths[oid] = str(in_obj)
            if oid not in new_state.orig_whole_coacd_hulls:
                if not math.isclose(cum_s_cur, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                    new_state.orig_whole_coacd_hulls[oid] = [
                        str(_rescale_obj_mesh(Path(hp), 1.0 / cum_s_cur, step_dir / f"{oid}_orig_hull_{hi:03d}.obj"))
                        for hi, hp in enumerate(new_state.object_coacd_hulls.get(oid) or ())
                        if Path(hp).is_file()
                    ]
                else:
                    new_state.orig_whole_coacd_hulls[oid] = list(new_state.object_coacd_hulls[oid])
        else:
            raw_whole = Path(new_state.orig_whole_mesh_paths.get(oid) or new_state.object_meshes[oid]).resolve()
            cum_s = float(new_state.cumulative_scale_by_oid.get(oid, 1.0))
            if not math.isclose(cum_s, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                in_obj = _rescale_obj_mesh(raw_whole, cum_s, step_dir / f"{oid}_scaled_whole.obj")
            else:
                in_obj = raw_whole
        base_out = step_dir / f"{oid}_base.obj"
        moving_out = step_dir / f"{oid}_moving.obj"
        split_res = run_blender_mesh_split(
            in_obj,
            base_out,
            moving_out,
            bpy_script,
            deployment=deployment,
            policy=policy,
            blender_bin=blender_bin,
            mesh_source=mesh_source,
            track=new_state.track,
            coacd_out_dir=step_dir / "coacd",
            entity_id=oid,
        )
        oi = new_state.object_ids.index(oid)
        _resolve_immutable_baseline_track(state, new_state, oid, oi)
        masks_oid = new_state.obj_masks_by_id.get(oid)
        if masks_oid is None:
            masks_oid = np.zeros((new_state.T_world_object.shape[1], 1, 1), dtype=bool)
        loaded_depth = new_state.load_depth_maps()
        depth_arr = (
            loaded_depth
            if loaded_depth is not None
            else np.zeros((new_state.T_world_object.shape[1], masks_oid.shape[1], masks_oid.shape[2]), dtype=np.float64)
        )
        fit = fit_1dof_articulation_for_split_meshes(
            oid=oid,
            base_mesh_path=split_res["base_out_obj"],
            child_mesh_path=split_res["moving_out_obj"],
            T_base=new_state.T_world_object[oi],
            obs_mask=new_state.object_observed_mask[oi],
            masks=masks_oid,
            depth_maps=depth_arr,
            K=new_state.K,
            T_wc=new_state.T_world_camera,
            joint_spec=joint_spec,
            out_dir=step_dir / "fit_1dof",
            deployment=deployment or {},
            policy=policy,
            base_coacd_hulls=split_res["base_coacd_hull_paths"],
            child_coacd_hulls=split_res["moving_coacd_hull_paths"],
        )

        # Strip ONLY prior passive joints explicitly owned by oid (never prefix-match sibling oids!)
        owned_joints = _exact_passive_joint_names_for_oid(new_state, oid)
        keep_j = [i for i, jn in enumerate(new_state.passive_joint_names) if jn not in owned_joints]
        new_state.passive_joint_names = [new_state.passive_joint_names[i] for i in keep_j]
        if new_state.passive_joint_positions is not None:
            new_state.passive_joint_positions = new_state.passive_joint_positions[:, keep_j] if keep_j else None

        new_state.object_meshes[oid] = fit["base_mesh_path"]
        new_state.object_coacd_hulls[oid] = list(fit["base_coacd_hulls"])
        new_state.object_masses_kg[oid] = float(fit["base_mass_kg"])
        new_state.articulated_parts_by_parent[oid] = [fit["part_spec"]]
        new_state.child_coacd_hulls[oid] = {fit["child_part"]: list(fit["child_coacd_hulls"])}
        new_state.confirmed_rigid_topology.pop(oid, None)
        new_state.passive_joint_names.append(fit["joint_name"])
        q_col = np.asarray(fit["q_ref"], dtype=np.float64).reshape(-1, 1)
        if new_state.passive_joint_positions is None:
            new_state.passive_joint_positions = q_col
        else:
            new_state.passive_joint_positions = np.concatenate([new_state.passive_joint_positions, q_col], axis=1)

        receipt = {
            "op": "edit_or_split_mesh_with_blender",
            "oid": oid,
            "mode": "split",
            "reason": str(reason),
            "joint_name": fit["joint_name"],
            "joint_type": fit["selected"],
            "base_mass_kg": fit["base_mass_kg"],
            "child_mass_kg": fit["child_mass_kg"],
            "fit_metrics": fit["fit_metrics"],
            "advisories": split_res["advisories"],
        }
        new_state.ops_log.append(receipt)
        validate_scene_edit_state(new_state)
        return new_state, receipt
    except (BlenderScriptSecurityError, BlenderMeshEditError) as exc:
        raise SceneOpError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Atomic Op 6: render_scene_comparison (strictly read-only, single or multi-frame)
# ---------------------------------------------------------------------------

def _render_mujoco_views(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    T_wc_t: np.ndarray,
    K: np.ndarray,
    img_w: int,
    img_h: int,
    scene_center: np.ndarray,
    scene_radius: float,
    max_width: int = 640,
    min_width: int = 320,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Render (camera_view_rgb, overview_rgb, backend_used) with guaranteed renderer.close() cleanup."""
    import mujoco as mj

    render_w = min(int(max_width), max(int(min_width), int(img_w)))
    render_h = max(180, int(round(render_w * (img_h / max(float(img_w), 1.0)))))
    cam_pos = T_wc_t[:3, 3]
    cam_fwd = T_wc_t[:3, 2]
    has_named_cam = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "rgb_cam")) >= 0

    last_err: Exception | None = None
    for gl_backend in (os.environ.get("MUJOCO_GL"), "egl", "osmesa"):
        if not gl_backend:
            continue
        prev = os.environ.get("MUJOCO_GL")
        os.environ["MUJOCO_GL"] = gl_backend
        renderer = None
        try:
            renderer = mj.Renderer(model, height=render_h, width=render_w)
            # 1. Exact 6-DoF pinhole camera view matching RGB frame (including camera roll!)
            if has_named_cam:
                renderer.update_scene(data, camera="rgb_cam")
                cam_img = renderer.render().copy()
                rel = cam_pos - scene_center
                base_az = float(np.degrees(math.atan2(rel[1], rel[0])))
            else:
                cam_cv = mj.MjvCamera()
                cam_cv.type = mj.mjtCamera.mjCAMERA_FREE
                look_dist = max(0.25, float(np.linalg.norm(scene_center - cam_pos)))
                lookat = cam_pos + cam_fwd * look_dist
                cam_cv.lookat[:] = lookat
                cam_cv.distance = look_dist
                rel = cam_pos - lookat
                horiz = max(1e-6, float(np.hypot(rel[0], rel[1])))
                base_az = float(np.degrees(math.atan2(rel[1], rel[0])))
                cam_cv.azimuth = base_az
                cam_cv.elevation = float(np.degrees(math.atan2(rel[2], horiz)))
                renderer.update_scene(data, camera=cam_cv)
                cam_img = renderer.render().copy()

            # 2. Elevated 3/4 overview inspecting worktop clearance & inter-object gaps
            cam_ov = mj.MjvCamera()
            cam_ov.type = mj.mjtCamera.mjCAMERA_FREE
            cam_ov.lookat[:] = scene_center
            cam_ov.distance = max(0.45, float(scene_radius) * 3.2)
            cam_ov.azimuth = base_az + 45.0
            cam_ov.elevation = -32.0
            renderer.update_scene(data, camera=cam_ov)
            ov_img = renderer.render().copy()
            return cam_img, ov_img, f"mujoco_{gl_backend}"
        except Exception as exc:
            last_err = exc
        finally:
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass
            if prev is None:
                os.environ.pop("MUJOCO_GL", None)
            else:
                os.environ["MUJOCO_GL"] = prev

    # Pure-CPU fallback panel when headless GL is unavailable (e.g., restricted sandbox)
    blank = np.full((render_h, render_w, 3), 240, dtype=np.uint8)
    im_fb = Image.fromarray(blank)
    draw = ImageDraw.Draw(im_fb)
    draw.text((12, 12), f"GL unavailable ({type(last_err).__name__ if last_err else 'none'})", fill=(180, 30, 30))
    arr = np.asarray(im_fb, dtype=np.uint8)
    return arr, arr.copy(), "cpu_fallback"


def select_structural_comparison_frames(state: SceneEditState) -> list[int]:
    """Select chronological ``[0, peak_frame, end_frame]`` keyframes maximizing 3D motion / 2D mask-extent visibility."""
    n_frames = int(state.T_world_object.shape[1])
    if n_frames <= 1:
        return [0]
    if n_frames == 2:
        return [0, 1]

    end_f = n_frames - 1
    interior = list(range(1, end_f))
    scores = np.zeros(n_frames, dtype=np.float64)

    for oi, oid in enumerate(state.object_ids):
        disp = np.linalg.norm(
            state.T_world_object[oi, :, :3, 3] - state.T_world_object[oi, 0:1, :3, 3],
            axis=-1,
        )
        max_d = float(np.max(disp))
        if max_d > 1e-4:
            scores += disp / max_d

        masks = state.obj_masks_by_id.get(oid)
        if masks is not None and len(masks) == n_frames:
            masks_b = np.asarray(masks, dtype=bool)
            m0 = masks_b[0]
            a0 = max(1, int(np.sum(m0)))
            ys0, xs0 = np.nonzero(m0)
            diag0 = math.hypot(float(xs0.max() - xs0.min() + 1), float(ys0.max() - ys0.min() + 1)) if len(ys0) > 0 else 1.0
            for t in interior:
                mt = masks_b[t]
                ys, xs = np.nonzero(mt)
                if len(ys) == 0:
                    continue
                diag_t = math.hypot(float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))
                scores[t] += abs(diag_t - diag0) / max(diag0, 1.0)
                scores[t] += float(np.sum(mt ^ m0)) / float(a0)

    if state.passive_joint_positions is not None and state.passive_joint_positions.shape[0] == n_frames and state.passive_joint_positions.shape[1] > 0:
        dq = np.abs(state.passive_joint_positions - state.passive_joint_positions[0:1, :])
        q_tot = np.sum(dq, axis=1)
        q_max = float(np.max(q_tot))
        if q_max > 1e-6:
            scores += q_tot / q_max

    peak_f = int(max(interior, key=lambda t: float(scores[t]))) if float(np.max(scores[interior])) > 1e-9 else (n_frames // 2)
    return sorted({0, peak_f, end_f})


def _render_single_comparison_row(
    state: SceneEditState,
    *,
    frame_idx: int,
    deployment: Mapping[str, Any] | None,
    phys: Any,
    max_width: int,
    min_width: int,
    include_time_label: bool,
) -> tuple[np.ndarray, str]:
    import mujoco as mj
    from pass1.recon.scene_verifier import _set_model_state_at_frame

    n_frames = int(state.T_world_object.shape[1])
    t = int(np.clip(frame_idx, 0, max(0, n_frames - 1)))
    T_frame = {oid: state.T_world_object[oi, t] for oi, oid in enumerate(state.object_ids)}
    pj_q = state.passive_joint_positions[t] if (state.passive_joint_positions is not None and n_frames > t) else None
    img_w, img_h = int(state.image_size_wh[0]), int(state.image_size_wh[1])
    fovy_deg = float(np.degrees(2.0 * math.atan2(0.5 * img_h, max(float(state.K[1, 1]), 1.0))))
    xml, meta = build_pure_object_scene_xml(
        object_ids=state.object_ids,
        object_meshes=state.object_meshes,
        object_coacd_hulls=state.object_coacd_hulls,
        T_world_object_t0=T_frame,
        deployment=deployment,
        phys=phys,
        object_masses_kg=state.object_masses_kg,
        articulated_parts_by_parent=state.articulated_parts_by_parent,
        child_coacd_hulls=state.child_coacd_hulls,
        fixed_object_ids=set(),
        include_visual_geoms=True,
        include_worktop=True,
        camera_extrinsic_wc=state.T_world_camera[t],
        camera_fovy_deg=fovy_deg,
    )
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    _set_model_state_at_frame(
        model,
        data,
        meta,
        object_ids=state.object_ids,
        T_poses=T_frame,
        passive_joint_names=state.passive_joint_names,
        passive_joint_q=pj_q,
    )

    centers = np.stack([T_frame[oid][:3, 3] for oid in state.object_ids], axis=0)
    scene_center = np.mean(centers, axis=0)
    scene_radius = max(0.15, float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))))

    cam_rgb, ov_rgb, backend = _render_mujoco_views(
        model,
        data,
        T_wc_t=state.T_world_camera[t],
        K=state.K,
        img_w=img_w,
        img_h=img_h,
        scene_center=scene_center,
        scene_radius=scene_radius,
        max_width=max_width,
        min_width=min_width,
    )

    ph, pw = cam_rgb.shape[:2]
    rgb_panel = np.full((ph, pw, 3), 230, dtype=np.uint8)
    if state.frames_dir and Path(state.frames_dir).is_dir():
        f_list = sorted(Path(state.frames_dir).glob("*.jpg")) or sorted(Path(state.frames_dir).glob("*.png"))
        if t < len(f_list):
            rgb_im = Image.open(f_list[t]).convert("RGB").resize((pw, ph))
            rgb_panel = np.asarray(rgb_im, dtype=np.uint8)

    banner_h = 26
    strip = np.full((ph + banner_h, pw * 3, 3), 24, dtype=np.uint8)
    strip[banner_h:, 0:pw] = rgb_panel
    strip[banner_h:, pw : 2 * pw] = cam_rgb
    strip[banner_h:, 2 * pw : 3 * pw] = ov_rgb
    out_im = Image.fromarray(strip)
    draw = ImageDraw.Draw(out_im)
    if include_time_label:
        ts_val = float(state.timestamps_s[t] - state.timestamps_s[0]) if len(state.timestamps_s) > t else float(t) / 30.0
        tag = f"t={ts_val:.2f}s / f={t}"
        draw.text((8, 6), f"RGB {tag}", fill=(240, 240, 240))
        draw.text((pw + 8, 6), f"MuJoCo Cam {tag} ({backend})", fill=(240, 240, 240))
        draw.text((2 * pw + 8, 6), f"MuJoCo 3/4 {tag}", fill=(240, 240, 240))
    else:
        draw.text((8, 6), f"RGB frame {t}", fill=(240, 240, 240))
        draw.text((pw + 8, 6), f"MuJoCo Camera View ({backend})", fill=(240, 240, 240))
        draw.text((2 * pw + 8, 6), "MuJoCo 3/4 Overview", fill=(240, 240, 240))
    return np.asarray(out_im, dtype=np.uint8), backend


def render_scene_comparison(
    state: SceneEditState,
    *,
    frame_idx: int = 0,
    frame_indices: Sequence[int] | None = None,
    out_dir: str | Path,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Strictly read-only 3-panel visual comparison (single frame PNG, or 2-3 frame stacked JPEG strip)."""
    del policy
    validate_scene_edit_state(state)
    n_frames = int(state.T_world_object.shape[1])
    phys = resolve_physics_gate_params_from_deployment(deployment)
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    resolved_frames: list[int] = []
    if frame_indices is not None:
        for raw_f in frame_indices:
            cf = int(np.clip(int(raw_f), 0, max(0, n_frames - 1)))
            if cf not in resolved_frames:
                resolved_frames.append(cf)
            if len(resolved_frames) >= 3:
                break

    if len(resolved_frames) <= 1:
        t = resolved_frames[0] if resolved_frames else int(np.clip(frame_idx, 0, max(0, n_frames - 1)))
        row_arr, backend = _render_single_comparison_row(
            state,
            frame_idx=t,
            deployment=deployment,
            phys=phys,
            max_width=640,
            min_width=320,
            include_time_label=False,
        )
        out_im = Image.fromarray(row_arr)
        png_path = out_p / f"scene_compare_f{t:04d}_step{len(state.ops_log):02d}.png"
        out_im.save(png_path)
        return {
            "op": "render_scene_comparison",
            "frame_idx": t,
            "frame_indices": [t],
            "image_path": str(png_path),
            "backend": backend,
            "size_wh": [int(out_im.width), int(out_im.height)],
        }

    rows: list[np.ndarray] = []
    backend = "cpu_fallback"
    for tf in resolved_frames:
        row_arr, backend = _render_single_comparison_row(
            state,
            frame_idx=tf,
            deployment=deployment,
            phys=phys,
            max_width=420,
            min_width=280,
            include_time_label=True,
        )
        rows.append(row_arr)
    stacked = np.concatenate(rows, axis=0)
    out_im = Image.fromarray(stacked)
    jpg_path = out_p / f"scene_compare_multi_step{len(state.ops_log):02d}.jpg"
    out_im.save(jpg_path, format="JPEG", quality=88, optimize=True)
    return {
        "op": "render_scene_comparison",
        "frame_idx": resolved_frames[0],
        "frame_indices": resolved_frames,
        "image_path": str(jpg_path),
        "backend": backend,
        "size_wh": [int(out_im.width), int(out_im.height)],
    }


# ---------------------------------------------------------------------------
# Atomic Op 7: lock_object_static (with anti-cheat unoccluded 2D reproj guard)
# ---------------------------------------------------------------------------

def _object_coverage_on_frames(
    state: SceneEditState,
    oi: int,
    T_obj_seq: np.ndarray,
    frames: Sequence[int],
) -> tuple[float, dict[str, float]]:
    oid = state.object_ids[oi]
    masks = np.asarray(state.obj_masks_by_id[oid], dtype=bool)
    img_h, img_w = int(masks.shape[1]), int(masks.shape[2])
    v_loc, f_loc = load_obj_mesh(Path(state.object_meshes[oid]))
    pj_names = list(state.passive_joint_names or ())
    pj_pos = state.passive_joint_positions

    child_meshes: list[tuple[Mapping[str, Any], np.ndarray, np.ndarray, str]] = []
    for pspec in state.articulated_parts_by_parent.get(oid) or ():
        mrec = pspec.get("mesh")
        if isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file():
            cv, cf = load_obj_mesh(Path(str(mrec["path"])))
            pid = str(pspec.get("id") or "part")
            child_meshes.append((pspec, cv, cf, f"rgb_part_joint_{oid}_{pid}"))

    covs: list[float] = []
    by_f: dict[str, float] = {}
    for t in frames:
        Tt = T_obj_seq[t]
        vw = (v_loc @ Tt[:3, :3].T) + Tt[:3, 3][None, :]
        proj_m = _rasterize_mesh_silhouette(vw, f_loc, state.T_world_camera[t], state.K, img_h, img_w)
        for pspec, cv, cf, jname in child_meshes:
            qt = 0.0
            if pj_pos is not None and jname in pj_names:
                qt = float(pj_pos[t, pj_names.index(jname)])
            Tc = compute_part_world_poses_from_spec(Tt, pspec, np.array([qt], dtype=np.float64))
            cvw = (cv @ Tc[:3, :3].T) + Tc[:3, 3][None, :]
            proj_m |= _rasterize_mesh_silhouette(cvw, cf, state.T_world_camera[t], state.K, img_h, img_w)
        gt_m = masks[t]
        cov = float(np.sum(proj_m & gt_m)) / float(max(1, int(np.sum(gt_m))))
        covs.append(cov)
        by_f[str(t)] = round(cov, 4)
    return (float(np.mean(covs)) if covs else 0.0), by_f


def lock_object_static(
    state: SceneEditState,
    oid: str,
    *,
    anchor_frame: int = 0,
    settle_first: bool = True,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Lock a stationary support/background object to a single world pose across all frames (preserving passive joints).

    Forbidden on ``track == "mocap"``; allowed on ``rgbd`` and ``monocular_rgb`` (including ``supplied_cad_mesh``
    because mesh geometry is untouched). Protected by an anti-cheat unoccluded-frame 2D reprojection guard
    that refuses to freeze genuinely moving objects.
    """
    validate_scene_edit_state(state)
    if oid not in state.object_ids:
        raise SceneOpError(f"Unknown object_id: {oid!r}")
    if state.track == "mocap":
        raise SceneOpError(f"Mocap hard lock: lock_object_static is forbidden on mocap track for {oid!r}")

    n_frames = int(state.T_world_object.shape[1])
    af = int(anchor_frame)
    if af < 0 or af >= n_frames:
        raise SceneOpError(f"anchor_frame {af} out of range [0, {n_frames - 1}]")

    oi = state.object_ids.index(oid)
    phys = resolve_physics_gate_params_from_deployment(deployment)
    T_anchor = state.T_world_object[oi, af].copy()
    settled_used = False
    settle_trans_drift = 0.0
    settle_rot_drift = 0.0
    settle_note: str | None = None

    if bool(settle_first) and af == 0:
        T0_map = {o: state.T_world_object[idx, 0] for idx, o in enumerate(state.object_ids)}
        pj_q0 = (
            state.passive_joint_positions[0]
            if (state.passive_joint_positions is not None and len(state.passive_joint_positions) > 0)
            else None
        )
        settle = run_pure_object_settle(
            object_ids=state.object_ids,
            object_meshes=state.object_meshes,
            object_coacd_hulls=state.object_coacd_hulls,
            T_world_object_t0=T0_map,
            deployment=deployment,
            phys=phys,
            object_masses_kg=state.object_masses_kg,
            articulated_parts_by_parent=state.articulated_parts_by_parent,
            child_coacd_hulls=state.child_coacd_hulls,
            passive_joint_names=state.passive_joint_names,
            passive_joint_q0=pj_q0,
            hand_held_object_ids=set(state.object_ids) - {oid},
        )
        T_s = settle["settled_poses"].get(oid) if settle.get("finite_ok") else None
        if T_s is not None and bool(np.all(np.isfinite(T_s))):
            td = float(np.linalg.norm(T_s[:3, 3] - T_anchor[:3, 3]))
            rd = _rot_geodesic_rad(T_s[:3, :3], T_anchor[:3, :3])
            settle_trans_drift = td
            settle_rot_drift = rd
            if (
                td <= float(policy.traj_worktop_proj_max_lift_m)
                and rd <= float(policy.pose_track_max_step_rot_rad)
                and float((settle.get("per_object_max_settle_pen_m") or {}).get(oid, settle.get("max_settle_pen_m", 0.0)))
                <= float(phys.static_penetration_limit_m)
            ):
                T_anchor = T_s.copy()
                settled_used = True
            else:
                settle_note = f"settle_drift_exceeded_bounds(td={td:.4f}m,rd={rd:.4f}rad)"
        else:
            settle_note = "settle_nonfinite"

    new_state = state.clone()
    new_state.T_world_object[oi, :] = T_anchor

    # Anti-cheat visible-frame 2D reprojection guard on unoccluded keyframes (SSOT helper)
    reproj_guard = _check_unoccluded_reproj_guard(
        state,
        new_state,
        oid,
        oi,
        policy=policy,
        candidate_frames=None,
        coverage_key="locked_coverage",
        by_frame_key="locked_by_frame",
        error_prefix="Refusing to lock moving object static",
    )

    new_state.has_contact_span = _recompute_has_contact_span(new_state, policy=policy)
    if oid not in new_state.locked_static_oids:
        new_state.locked_static_oids.append(oid)

    receipt = {
        "op": "lock_object_static",
        "oid": oid,
        "anchor_frame": af,
        "settle_first": bool(settle_first),
        "settled_pose_used": settled_used,
        "settle_trans_drift_m": round(settle_trans_drift, 6),
        "settle_rot_drift_rad": round(settle_rot_drift, 6),
        "settle_note": settle_note,
        "reproj_guard": reproj_guard,
        "has_contact_span_after": new_state.has_contact_span,
    }
    new_state.ops_log.append(receipt)
    validate_scene_edit_state(new_state)
    return new_state, receipt


# ---------------------------------------------------------------------------
# Atomic Op 7b: lock_object_rest_window (windowed physical rest lock)
# ---------------------------------------------------------------------------

def _validate_se3_matrices(mats: np.ndarray, label: str) -> np.ndarray:
    """Validate finite rigid SE(3) matrix ``(4,4)`` or batch ``(T,4,4)`` (SO(3) + bottom row ``[0,0,0,1]``)."""
    arr = np.asarray(mats, dtype=np.float64)
    if arr.ndim not in (2, 3) or arr.shape[-2:] != (4, 4) or not bool(np.all(np.isfinite(arr))):
        raise SceneOpError(f"{label} must be finite SE(3) matrix/batch, got shape={arr.shape}")
    batch = arr[None, :, :] if arr.ndim == 2 else arr
    bottom_ref = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    bottom_err = float(np.max(np.abs(batch[:, 3, :] - bottom_ref[None, :])))
    if bottom_err > 1e-4:
        raise SceneOpError(f"{label} homogeneous bottom row must be [0,0,0,1] (err={bottom_err:.4g})")
    R = batch[:, :3, :3]
    RtR = np.einsum("nji,njk->nik", R, R)
    ortho_err = float(np.max(np.abs(RtR - np.eye(3, dtype=np.float64)[None, :, :])))
    det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
    if ortho_err > 1e-2 or det_err > 1e-2:
        raise SceneOpError(
            f"{label} rotation matrices must belong to SO(3) (ortho_err={ortho_err:.4g}, det_err={det_err:.4g})"
        )
    return arr


def _se3_inv(T: np.ndarray) -> np.ndarray:
    """Exact closed-form SE(3) inverse ``[R^T, -R^T t; 0, 1]`` for a validated rigid transform."""
    R = np.asarray(T[:3, :3], dtype=np.float64)
    t = np.asarray(T[:3, 3], dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ t)
    return out


def _resolve_carrier_world_poses_and_mesh(
    state: SceneEditState,
    carrier_id: str,
    *,
    subject_oid: str,
) -> tuple[np.ndarray, Path, str]:
    """Resolve ``(T_world_carrier (T,4,4), mesh_path, canonical_carrier_id)`` via exact SSOT kinematics.

    Supports rigid carriers (``"<oid>"``) and articulated child carriers (``"<oid>:<part_id>"``).
    Forbids self-attachment (``parent_oid == subject_oid``).
    """
    if not isinstance(carrier_id, str):
        raise SceneOpError("carrier_id must be a non-empty string or null")
    raw = carrier_id.strip()
    if not raw:
        raise SceneOpError("carrier_id must be a non-empty string or null")
    if ":" in raw:
        parent_oid, part_id = raw.split(":", 1)
        parent_oid = parent_oid.strip()
        part_id = part_id.strip()
        if parent_oid == subject_oid:
            raise SceneOpError(f"Cannot attach {subject_oid!r} to its own child part {raw!r}")
        if parent_oid not in state.object_ids:
            raise SceneOpError(f"Unknown carrier parent object_id {parent_oid!r} in carrier_id={raw!r}")
        pi = state.object_ids.index(parent_oid)
        matched_spec: Mapping[str, Any] | None = None
        for pspec in state.articulated_parts_by_parent.get(parent_oid) or ():
            if isinstance(pspec, Mapping) and str(pspec.get("id") or "").strip() == part_id:
                matched_spec = pspec
                break
        if matched_spec is None:
            raise SceneOpError(f"Unknown articulated carrier part {part_id!r} on {parent_oid!r}")
        T_parent = np.asarray(state.T_world_object[pi], dtype=np.float64)
        try:
            T_op_raw = np.asarray(matched_spec.get("T_object_part", np.eye(4)), dtype=np.float64).reshape(4, 4)
        except Exception as exc:
            raise SceneOpError(f"Invalid T_object_part shape for carrier {raw!r}: {exc}") from exc
        T_op = _validate_se3_matrices(T_op_raw, f"T_object_part for carrier {raw!r}")
        mech = matched_spec.get("mechanism") if isinstance(matched_spec.get("mechanism"), Mapping) else {}
        mtype = str(mech.get("type") or "rigid")
        if mtype == "joint":
            from pass1.recon.articulated_rgb import compute_part_world_poses

            jname = f"rgb_part_joint_{parent_oid}_{part_id}"
            if jname not in state.passive_joint_names or state.passive_joint_positions is None:
                raise SceneOpError(f"Missing passive_joint_positions track for articulated carrier {raw!r}")
            jidx = state.passive_joint_names.index(jname)
            q_seq = np.asarray(state.passive_joint_positions[:, jidx], dtype=np.float64)
            jtype = str(mech.get("joint_type") or "hinge")
            try:
                jaxis = np.asarray(mech.get("axis") if mech.get("axis") is not None else [0.0, 0.0, 1.0], dtype=np.float64).reshape(3)
                jpos = np.asarray(mech.get("pos") if mech.get("pos") is not None else [0.0, 0.0, 0.0], dtype=np.float64).reshape(3)
                T_carrier = compute_part_world_poses(T_parent, T_op, jaxis, jpos, jtype, q_seq)
            except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
                raise SceneOpError(f"Invalid articulated carrier kinematics for {raw!r}: {exc}") from exc
        else:
            T_carrier = T_parent @ T_op[None, :, :]
        canonical = f"{parent_oid}:{part_id}"
        T_carrier_valid = _validate_se3_matrices(T_carrier, f"carrier poses for {canonical!r}")
        mrec = matched_spec.get("mesh")
        mpath_s = mrec.get("path") if isinstance(mrec, Mapping) else mrec
        mpath = Path(str(mpath_s or "")).resolve()
        if not mpath.is_file():
            raise SceneOpError(f"Carrier mesh file missing for {raw!r}: {mpath}")
        return T_carrier_valid, mpath, canonical

    if raw == subject_oid:
        raise SceneOpError(f"Cannot attach {subject_oid!r} to itself as carrier_id")
    if raw not in state.object_ids:
        raise SceneOpError(f"Unknown carrier_id {raw!r}; expected an object_id or '<oid>:<part_id>'")
    ci = state.object_ids.index(raw)
    T_carrier_valid = _validate_se3_matrices(state.T_world_object[ci].copy(), f"carrier poses for {raw!r}")
    mpath = Path(str(state.object_meshes.get(raw) or "")).resolve()
    if not mpath.is_file():
        raise SceneOpError(f"Carrier mesh file missing for {raw!r}: {mpath}")
    return T_carrier_valid, mpath, raw


def _aabb_gap_3d_m(
    mesh_a_path: Path,
    T_a: np.ndarray,
    mesh_b_path: Path,
    T_b: np.ndarray,
) -> float:
    """Exact 3D world-space AABB gap between two meshes (0.0 when overlapping/touching)."""
    va, _ = load_obj_mesh(mesh_a_path)
    vb, _ = load_obj_mesh(mesh_b_path)
    if va.size == 0 or vb.size == 0:
        return float("inf")
    wa = (va @ T_a[:3, :3].T) + T_a[:3, 3][None, :]
    wb = (vb @ T_b[:3, :3].T) + T_b[:3, 3][None, :]
    gap_xyz = np.maximum(0.0, np.maximum(wa.min(axis=0) - wb.max(axis=0), wb.min(axis=0) - wa.max(axis=0)))
    return float(np.linalg.norm(gap_xyz))


def lock_object_rest_window(
    state: SceneEditState,
    oid: str,
    *,
    window_t_start_s: float,
    window_t_end_s: float,
    anchor_t_s: float | None = None,
    dpos_m: Sequence[float] = (0.0, 0.0, 0.0),
    taper_s: float | None = None,
    settle_in_mujoco: bool = True,
    carrier_id: str | None = None,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Lock an object to one physically settled resting pose across a sub-window ``[window_t_start_s, window_t_end_s]``.

    Windowed generalization of ``lock_object_static`` for pre-pickup or post-placement rest intervals:
      - ``carrier_id=None``: holds ``oid`` stationary in world frame (e.g., resting on the worktop or inside
        a stationary box whose lid subsequently closes and occludes it).
      - ``carrier_id="<oid>"`` or ``"<oid>:<part_id>"``: holds ``oid`` rigidly at rest in the carrier's
        local frame (``T_world_obj(t) = T_world_carrier(t) @ T_carrier_obj`` — e.g., an object placed inside
        an open sliding drawer ``drawer_0:sliding_tray`` that is subsequently pushed shut while occluding it).
    Applies optional pre-settle ``dpos_m`` (e.g., pinhole camera-ray drop), optionally settles ``oid``
    alone under native MuJoCo gravity at the unoccluded anchor frame (holding all other objects fixed
    at that frame), blends with C1 half-cosine SE(3) transitions at interior boundaries, and enforces the
    exact SSOT unoccluded 2D SAM3 reprojection + occluded cumulative deviation + C1 ramp speed guards.
    Forbidden on ``track == "mocap"``.
    """
    validate_scene_edit_state(state)
    if oid not in state.object_ids:
        raise SceneOpError(f"Unknown object_id: {oid!r}")
    if state.track == "mocap":
        raise SceneOpError(f"Mocap hard lock: lock_object_rest_window is forbidden on mocap track for {oid!r}")

    oi = state.object_ids.index(oid)
    phys = resolve_physics_gate_params_from_deployment(deployment)
    dp = _parse_finite_vec3(dpos_m, "dpos_m")
    if float(np.linalg.norm(dp)) > float(phys.initial_support_search_distance_m) + 1e-9:
        raise SceneOpError(
            f"Pre-settle dpos_m magnitude {float(np.linalg.norm(dp)):.4f}m exceeds "
            f"DEPLOYMENT support_search_distance_m={float(phys.initial_support_search_distance_m):.4f}m"
        )

    carrier_poses: np.ndarray | None = None
    carrier_mesh_p: Path | None = None
    canonical_carrier: str | None = None
    if carrier_id is not None:
        carrier_poses, carrier_mesh_p, canonical_carrier = _resolve_carrier_world_poses_and_mesh(
            state, carrier_id, subject_oid=oid
        )

    clock = np.asarray(state.timestamps_s, dtype=np.float64) - float(state.timestamps_s[0])
    total_s = float(clock[-1])
    w, t_start, t_end, eff_taper = _build_window_cosine_weights(
        clock,
        window_t_start_s=window_t_start_s,
        window_t_end_s=window_t_end_s,
        taper_s=taper_s,
        default_taper_s=float(phys.initial_settle_damping_time_s),
    )
    plat_idx = np.flatnonzero((clock >= t_start - 1e-9) & (clock <= t_end + 1e-9))
    if len(plat_idx) == 0:
        raise SceneOpError(f"Rest window [{t_start:.4f}, {t_end:.4f}]s covers zero plateau frames")

    # Select unoccluded anchor frame inside the plateau using SSOT _find_unoccluded_frames + spatial medoid
    # (in carrier-local frame when carrier_id is set so moving carriers pick a true unoccluded anchor cleanly).
    if anchor_t_s is not None:
        at_s = _parse_finite_float(anchor_t_s, "anchor_t_s")
        if at_s < t_start - 1e-4 or at_s > t_end + 1e-4:
            raise SceneOpError(f"anchor_t_s={at_s:.4f}s outside rest window [{t_start:.4f}, {t_end:.4f}]s")
        af = int(plat_idx[int(np.argmin(np.abs(clock[plat_idx] - at_s)))])
    else:
        unocc_plat, _ = _find_unoccluded_frames(state, oid, [int(i) for i in plat_idx], policy=policy)
        pool = unocc_plat if unocc_plat else [int(i) for i in plat_idx]
        if carrier_poses is not None:
            pts_pool = np.asarray(
                [
                    (_se3_inv(carrier_poses[f]) @ state.T_world_object[oi, f])[:3, 3]
                    for f in pool
                ],
                dtype=np.float64,
            )
        else:
            pts_pool = state.T_world_object[oi, pool, :3, 3]
        med_p = np.median(pts_pool, axis=0)
        af = int(pool[int(np.argmin(np.linalg.norm(pts_pool - med_p[None, :], axis=-1)))])

    T_seed = state.T_world_object[oi, af].copy()
    T_seed[:3, 3] += dp
    T_target = T_seed.copy()

    settled_used = False
    settle_trans_drift = 0.0
    settle_rot_drift = 0.0
    settle_max_pen = 0.0
    if bool(settle_in_mujoco):
        T_af_map = {o: state.T_world_object[idx_o, af].copy() for idx_o, o in enumerate(state.object_ids)}
        T_af_map[oid] = T_seed.copy()
        pj_q_af = (
            state.passive_joint_positions[af]
            if (state.passive_joint_positions is not None and af < len(state.passive_joint_positions))
            else None
        )
        settle = run_pure_object_settle(
            object_ids=state.object_ids,
            object_meshes=state.object_meshes,
            object_coacd_hulls=state.object_coacd_hulls,
            T_world_object_t0=T_af_map,
            deployment=deployment,
            phys=phys,
            object_masses_kg=state.object_masses_kg,
            articulated_parts_by_parent=state.articulated_parts_by_parent,
            child_coacd_hulls=state.child_coacd_hulls,
            passive_joint_names=state.passive_joint_names,
            passive_joint_q0=pj_q_af,
            hand_held_object_ids=set(state.object_ids) - {oid},
        )
        T_s = settle["settled_poses"].get(oid) if settle.get("finite_ok") else None
        if T_s is None or not bool(np.all(np.isfinite(T_s))):
            raise SceneOpError(f"lock_object_rest_window MuJoCo settle failed (non-finite) for {oid!r} at f={af}")
        settle_trans_drift = float(np.linalg.norm(T_s[:3, 3] - T_seed[:3, 3]))
        settle_rot_drift = _rot_geodesic_rad(T_s[:3, :3], T_seed[:3, :3])
        settle_max_pen = float((settle.get("per_object_max_settle_pen_m") or {}).get(oid, settle.get("max_settle_pen_m", 0.0)))
        end_lv = settle.get("end_lin_vel_m_s")
        end_av = settle.get("end_ang_vel_rad_s")
        if settle_trans_drift > float(phys.initial_support_search_distance_m) + 1e-9:
            raise SceneOpError(
                f"lock_object_rest_window settle drift {settle_trans_drift:.4f}m exceeded "
                f"support_search_distance_m={float(phys.initial_support_search_distance_m):.4f}m for {oid!r}"
            )
        if settle_rot_drift > float(policy.pose_track_max_step_rot_rad) + 1e-9:
            raise SceneOpError(
                f"lock_object_rest_window settle rotation {settle_rot_drift:.4f}rad exceeded "
                f"policy bound {float(policy.pose_track_max_step_rot_rad):.4f}rad for {oid!r}"
            )
        if settle_max_pen > float(phys.static_penetration_limit_m) + 1e-9:
            raise SceneOpError(
                f"lock_object_rest_window settle penetration {settle_max_pen * 1000.0:.2f}mm exceeded "
                f"static limit {float(phys.static_penetration_limit_m) * 1000.0:.2f}mm for {oid!r}"
            )
        if end_lv is not None and float(end_lv) > float(phys.initial_settle_linear_speed_tol_m_s) + 1e-9:
            raise SceneOpError(
                f"lock_object_rest_window did not come to rest (end_lin_vel={float(end_lv):.4f}m/s) for {oid!r}"
            )
        if end_av is not None and float(end_av) > float(phys.initial_settle_angular_speed_tol_rad_s) + 1e-9:
            raise SceneOpError(
                f"lock_object_rest_window did not come to rest (end_ang_vel={float(end_av):.4f}rad/s) for {oid!r}"
            )
        T_target = T_s.copy()
        settled_used = True

    # Anti-cheat physical proximity guard when attaching to a carrier: forbid attaching oid to a distant
    # unrelated body that cannot physically support oid at the anchor frame.
    carrier_anchor_gap_m: float | None = None
    T_carrier_obj: np.ndarray | None = None
    if carrier_poses is not None and carrier_mesh_p is not None and canonical_carrier is not None:
        oid_mesh_p = Path(str(state.object_meshes[oid])).resolve()
        carrier_anchor_gap_m = _aabb_gap_3d_m(oid_mesh_p, T_target, carrier_mesh_p, carrier_poses[af])
        if carrier_anchor_gap_m > float(phys.initial_support_search_distance_m) + 1e-9:
            raise SceneOpError(
                f"Refusing carrier attachment {oid!r}->{canonical_carrier!r}: 3D AABB gap "
                f"{carrier_anchor_gap_m:.4f}m at anchor f={af} exceeds DEPLOYMENT "
                f"support_search_distance_m={float(phys.initial_support_search_distance_m):.4f}m"
            )
        T_carrier_obj = _se3_inv(carrier_poses[af]) @ T_target

    new_state = state.clone()
    old_track = state.T_world_object[oi]
    track = new_state.T_world_object[oi]
    baseline_track = _resolve_immutable_baseline_track(state, new_state, oid, oi)

    # Unconditionally bound final T_target against immutable baseline_track[af] so multi-turn dpos_m calls
    # can NEVER creep the anchor pose outside physical support_search_distance_m / max_step_rot_rad.
    anchor_cum_trans = float(np.linalg.norm(T_target[:3, 3] - baseline_track[af, :3, 3]))
    anchor_cum_rot = _rot_geodesic_rad(T_target[:3, :3], baseline_track[af, :3, :3])
    if anchor_cum_trans > float(phys.initial_support_search_distance_m) + 1e-9:
        raise SceneOpError(
            f"Refusing rest-window lock for {oid!r}: anchor cumulative translation {anchor_cum_trans:.4f}m "
            f"exceeds DEPLOYMENT support_search_distance_m={float(phys.initial_support_search_distance_m):.4f}m"
        )
    if anchor_cum_rot > float(policy.pose_track_max_step_rot_rad) + 1e-9:
        raise SceneOpError(
            f"Refusing rest-window lock for {oid!r}: anchor cumulative rotation {anchor_cum_rot:.4f}rad "
            f"exceeds policy bound {float(policy.pose_track_max_step_rot_rad):.4f}rad"
        )

    idx = np.flatnonzero(w > 0.0)
    for k in idx:
        wk = float(w[k])
        T_des_k = (carrier_poses[k] @ T_carrier_obj) if (carrier_poses is not None and T_carrier_obj is not None) else T_target
        if wk >= 1.0 - 1e-12:
            track[k] = T_des_k
        else:
            p_tgt = T_des_k[:3, 3]
            R_tgt = T_des_k[:3, :3]
            track[k, :3, 3] = (1.0 - wk) * old_track[k, :3, 3] + wk * p_tgt
            rvec_k = Rotation.from_matrix(R_tgt @ old_track[k, :3, :3].T).as_rotvec()
            track[k, :3, :3] = Rotation.from_rotvec(wk * rvec_k).as_matrix() @ old_track[k, :3, :3]

    # C1 speed guard:
    # - When carrier_id is unset, check all weight-changing ramp edges (plateau is constant -> speed 0).
    # - When carrier_id is set, check EVERY active edge (ramps AND interior plateau) so a teleporting
    #   or noisy carrier trajectory can NEVER bypass C1 linear/angular velocity bounds!
    if carrier_poses is not None:
        check_edges = [k for k in range(len(clock) - 1) if w[k] > 1e-12 or w[k + 1] > 1e-12]
    else:
        check_edges = [k for k in range(len(clock) - 1) if abs(float(w[k + 1] - w[k])) > 1e-12]
    if check_edges:
        lin_bound = float(policy.scene_ops_window_max_lin_vel_m_s)
        ang_bound = float(policy.pose_track_max_ang_vel_rad_s)
        for k in check_edges:
            dt = max(float(clock[k + 1] - clock[k]), 1e-6)
            in_full_plateau = bool(w[k] >= 1.0 - 1e-12 and w[k + 1] >= 1.0 - 1e-12)
            old_lv = float(np.linalg.norm(old_track[k + 1, :3, 3] - old_track[k, :3, 3])) / dt
            new_lv = float(np.linalg.norm(track[k + 1, :3, 3] - track[k, :3, 3])) / dt
            eff_lin_cap = lin_bound if in_full_plateau else max(lin_bound, old_lv)
            if new_lv > eff_lin_cap + 1e-6:
                seg_lbl = "carrier plateau" if in_full_plateau else "ramp"
                raise SceneOpError(
                    f"lock_object_rest_window {seg_lbl} linear speed {new_lv:.3f}m/s at f={k}->{k + 1} "
                    f"exceeds policy bound {lin_bound:.3f}m/s; increase taper_s or adjust window bounds"
                )
            old_av = _rot_geodesic_rad(old_track[k, :3, :3], old_track[k + 1, :3, :3]) / dt
            new_av = _rot_geodesic_rad(track[k, :3, :3], track[k + 1, :3, :3]) / dt
            eff_ang_cap = ang_bound if in_full_plateau else max(ang_bound, old_av)
            if new_av > eff_ang_cap + 1e-6:
                seg_lbl = "carrier plateau" if in_full_plateau else "ramp"
                raise SceneOpError(
                    f"lock_object_rest_window {seg_lbl} angular speed {new_av:.3f}rad/s at f={k}->{k + 1} "
                    f"exceeds policy bound {ang_bound:.3f}rad/s; increase taper_s or adjust window bounds"
                )

    active_list = [int(i) for i in idx]
    reproj_guard = _check_windowed_reproj_and_occluded_guards(
        state,
        new_state,
        oid,
        oi,
        baseline_track=baseline_track,
        active_list=active_list,
        frame_weights=w,
        phys=phys,
        policy=policy,
        coverage_key="locked_coverage",
        by_frame_key="locked_by_frame",
        error_prefix="Refusing rest-window lock",
        allow_verified_anchor_snap=True,
        allow_carrier_occluded_ride=bool(carrier_poses is not None),
    )

    new_state.has_contact_span = _recompute_has_contact_span(new_state, policy=policy)
    if canonical_carrier is None and t_start <= 1e-6 and t_end >= total_s - 1e-6:
        if oid not in new_state.locked_static_oids:
            new_state.locked_static_oids.append(oid)
    elif oid in new_state.locked_static_oids:
        new_state.locked_static_oids.remove(oid)

    receipt = {
        "op": "lock_object_rest_window",
        "oid": oid,
        "carrier_id": canonical_carrier,
        "carrier_anchor_gap_m": round(carrier_anchor_gap_m, 6) if carrier_anchor_gap_m is not None else None,
        "window_t_start_s": round(t_start, 6),
        "window_t_end_s": round(t_end, 6),
        "anchor_frame": af,
        "anchor_t_s": round(float(clock[af]), 6),
        "dpos_m": [round(float(x), 6) for x in dp.tolist()],
        "taper_s": round(eff_taper, 6),
        "settle_in_mujoco": bool(settle_in_mujoco),
        "settled_pose_used": settled_used,
        "settle_trans_drift_m": round(settle_trans_drift, 6),
        "settle_rot_drift_rad": round(settle_rot_drift, 6),
        "settle_max_pen_m": round(settle_max_pen, 6),
        "active_frame_count": int(len(idx)),
        "reproj_guard": reproj_guard,
        "has_contact_span_after": new_state.has_contact_span,
    }
    new_state.ops_log.append(receipt)
    validate_scene_edit_state(new_state)
    return new_state, receipt


# ---------------------------------------------------------------------------
# Atomic Op 8: confirm_rigid_topology
# ---------------------------------------------------------------------------

def confirm_rigid_topology(
    state: SceneEditState,
    oid: str,
    *,
    reason: str = "visually_confirmed_rigid",
) -> tuple[SceneEditState, dict[str, Any]]:
    """Explicitly confirm that a flagged object is genuinely rigid (clears structural articulation review)."""
    validate_scene_edit_state(state)
    if oid not in state.object_ids:
        raise SceneOpError(f"Unknown object_id: {oid!r}")
    new_state = state.clone()
    clean_reason = str(reason or "visually_confirmed_rigid").strip() or "visually_confirmed_rigid"
    new_state.confirmed_rigid_topology[oid] = clean_reason
    receipt = {
        "op": "confirm_rigid_topology",
        "oid": oid,
        "reason": clean_reason,
    }
    new_state.ops_log.append(receipt)
    validate_scene_edit_state(new_state)
    return new_state, receipt


__all__ = [
    "SceneEditState",
    "SceneOpError",
    "adjust_object_transform",
    "confirm_rigid_topology",
    "drop_duplicate_object",
    "edit_or_split_mesh_with_blender",
    "lock_object_rest_window",
    "lock_object_static",
    "render_scene_comparison",
    "scale_object_geometry_and_mechanisms",
    "select_structural_comparison_frames",
    "set_object_articulation_mode",
    "settle_supported_objects",
    "validate_scene_edit_state",
]
