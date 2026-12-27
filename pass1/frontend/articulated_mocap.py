"""Modular articulated mechanism folding for optional Mocap Pass-1 frontends.

Converts declared 1-DoF parent-child articulated pairs (e.g. a hinged or sliding sub-body
present as separate tracked rigid bodies in a canonical mocap clip) into:
1. ``pass1.scene_adapter.parts`` child part specifications mounted onto the parent entity
   in ``ASSETS.json``;
2. Aligned per-frame passive joint reference trajectories ``passive_joint_names`` and
   ``passive_joint_positions`` (using exact MuJoCo joint names ``rgb_part_joint_<parent>_<part_id>``);
3. Folded top-level free entity lists/poses/contacts (merging child hand-contact evidence
   onto the parent entity so Pass-1 phase inference recognizes interaction with articulated
   child links);
4. Persisted read-only child surface geometry tracks so Stage-2 semantic phase inference
   can query both parent and child link geometry identically without altering rigid clips.

Zero category/object whitelists, zero hidden magic numbers, strictly fail-closed.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pass1.scene_adapter.mechanism_fit import (
    build_part_spec_from_fit,
    classify_and_fit_mechanism,
    project_fit_q_ref_to_full_timeline,
)
from pass1.scene_adapter.parts import validate_parts
from pass1.scene_adapter.track_observability import inclusive_ranges_to_mask


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_nonneg(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number, got {val!r}")
    out = float(val)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{label} must be a finite non-negative number, got {val!r}")
    return out


def _finite_pos(val: Any, label: str) -> float:
    out = _finite_nonneg(val, label)
    if out <= 0.0:
        raise ValueError(f"{label} must be strictly positive, got {val!r}")
    return out


def normalize_articulated_declarations(
    raw_declarations: Sequence[Mapping[str, Any]] | None,
    *,
    object_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Validate and normalize articulated parent-child mechanism declarations against clip objects."""
    if not raw_declarations:
        return []
    if not isinstance(raw_declarations, Sequence) or isinstance(raw_declarations, (str, bytes)):
        raise ValueError("articulated_mechanisms must be a sequence of mechanism declaration dicts")
    obj_set = set(object_ids)
    seen_children: set[str] = set()
    seen_part_ids: dict[str, set[str]] = {}
    parents_used: set[str] = set()
    normalized: list[dict[str, Any]] = []

    for idx, raw in enumerate(raw_declarations):
        if not isinstance(raw, Mapping):
            raise ValueError(f"articulated_mechanisms[{idx}] must be a JSON object")
        parent_id = str(raw.get("parent_id") or "").strip()
        child_id = str(raw.get("child_id") or "").strip()
        if not parent_id or parent_id not in obj_set:
            raise ValueError(f"articulated_mechanisms[{idx}]: unknown parent_id {parent_id!r} not in {sorted(obj_set)}")
        if not child_id or child_id not in obj_set:
            raise ValueError(f"articulated_mechanisms[{idx}]: unknown child_id {child_id!r} not in {sorted(obj_set)}")
        if parent_id == child_id:
            raise ValueError(f"articulated_mechanisms[{idx}]: parent_id and child_id must differ ({parent_id!r})")
        if child_id in seen_children:
            raise ValueError(f"articulated_mechanisms[{idx}]: duplicate child_id {child_id!r} (tree requires unique parent)")
        part_id = str(raw.get("part_id") or child_id).strip()
        if not part_id:
            raise ValueError(f"articulated_mechanisms[{idx}]: empty part_id")
        if part_id in seen_part_ids.setdefault(parent_id, set()):
            raise ValueError(f"articulated_mechanisms[{idx}]: duplicate part_id {part_id!r} on parent {parent_id!r}")
        seen_part_ids[parent_id].add(part_id)
        seen_children.add(child_id)
        parents_used.add(parent_id)

        entry = copy.deepcopy(dict(raw))
        entry["parent_id"] = parent_id
        entry["child_id"] = child_id
        entry["part_id"] = part_id
        normalized.append(entry)

    # Disallow chained parent-is-also-child (unsupported by single-level parts.add_parts).
    chained = parents_used & seen_children
    if chained:
        raise ValueError(
            f"Multi-level articulated chains {sorted(chained)} are not supported by single-level parts assembly"
        )
    return normalized


def fold_articulated_mocap_objects(
    *,
    object_ids: Sequence[str],
    shifted_obj_poses: np.ndarray,
    raw_obj_valid: np.ndarray,
    staged_mesh_paths: Mapping[str, Path],
    object_vertices: Mapping[str, np.ndarray],
    object_faces: Mapping[str, np.ndarray],
    object_masses: Mapping[str, float],
    contact_arr: np.ndarray | None,
    declarations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fold declared 1-DoF child links onto parent entities and build passive joint references.

    Returns a clean dictionary with folded top-level object lists/arrays, per-parent ``parts``
    specs (validated by ``parts.validate_parts``), aligned ``passive_joint_names`` /
    ``passive_joint_positions`` / ``passive_joint_types``, updated ``parent_total_masses``,
    and child world tracks for phase inference & visualization.
    """
    norm_decls = normalize_articulated_declarations(declarations, object_ids=object_ids)
    n_frames = int(shifted_obj_poses.shape[0])
    oid_to_idx = {oid: i for i, oid in enumerate(object_ids)}
    child_ids = {d["child_id"] for d in norm_decls}
    top_object_ids = [oid for oid in object_ids if oid not in child_ids]
    if not top_object_ids:
        raise ValueError("Articulated folding cannot eliminate all top-level parent entities")

    top_indices = [oid_to_idx[oid] for oid in top_object_ids]
    top_obj_poses = np.ascontiguousarray(shifted_obj_poses[:, top_indices], dtype=np.float64)
    top_obj_valid = np.ascontiguousarray(raw_obj_valid[:, top_indices], dtype=bool)

    merged_contact: np.ndarray | None = None
    if contact_arr is not None:
        c_raw = np.asarray(contact_arr, dtype=np.int8)
        if c_raw.ndim == 3 and c_raw.shape[0] == n_frames and c_raw.shape[2] == len(object_ids):
            merged_contact = c_raw[:, :, top_indices].copy()

    parts_by_parent: dict[str, list[dict[str, Any]]] = {}
    child_tracks_by_parent: dict[str, list[dict[str, Any]]] = {}
    passive_joint_names: list[str] = []
    passive_joint_types: list[str] = []
    passive_q_cols: list[np.ndarray] = []
    parent_total_masses: dict[str, float] = {
        oid: float(object_masses[oid]) for oid in top_object_ids if oid in object_masses
    }
    fold_records: list[dict[str, Any]] = []

    for decl in norm_decls:
        parent_id = decl["parent_id"]
        child_id = decl["child_id"]
        part_id = decl["part_id"]
        pi = oid_to_idx[parent_id]
        ci = oid_to_idx[child_id]
        p_poses = shifted_obj_poses[:, pi]
        c_poses = shifted_obj_poses[:, ci]

        # Merge child contact flags into parent top-level contact column when available.
        if merged_contact is not None:
            top_pi = top_object_ids.index(parent_id)
            c_col = np.asarray(contact_arr, dtype=np.int8)[:, :, ci]
            p_col = merged_contact[:, :, top_pi]
            # 1 overrides 0 and -1; 0 overrides -1 when parent had unknown (-1) and child had explicit 0.
            merged = np.where((p_col == 1) | (c_col == 1), 1, np.where((p_col == 0) | (c_col == 0), 0, -1))
            merged_contact[:, :, top_pi] = merged.astype(np.int8)

        expected_jtype = decl.get("joint_type")
        is_rigid_attached = str(expected_jtype or "").strip() == "rigid_attached"

        child_mass_raw = decl.get("mass_kg", object_masses.get(child_id))
        if child_mass_raw is None:
            raise ValueError(
                f"Articulated child {child_id!r} requires explicit positive mass_kg "
                "(provide in articulated_mechanisms[].mass_kg or object_meshes[child_id].mass_kg)"
            )
        child_mass = _finite_pos(child_mass_raw, f"{child_id}.mass_kg")

        # Parent entity mass_kg in Pass 1 adapter is total assembly mass (carrier_mass = mass - part_mass).
        if parent_id in parent_total_masses:
            if not bool(decl.get("parent_mass_includes_parts", False)):
                parent_total_masses[parent_id] = float(parent_total_masses[parent_id]) + child_mass
            elif parent_total_masses[parent_id] <= child_mass:
                raise ValueError(
                    f"Parent {parent_id!r} mass_kg={parent_total_masses[parent_id]} must exceed "
                    f"child {child_id!r} mass_kg={child_mass}"
                )

        child_mesh_path = Path(staged_mesh_paths[child_id]).resolve()
        child_mesh_sha = _sha256_file(child_mesh_path)

        if is_rigid_attached:
            from pass1.scene_adapter.mechanism_fit import compute_relative_trajectory
            from pass1.scene_adapter.rigid_attachment import (
                compute_canonical_rigid_relative_pose,
                mesh_com_local,
            )
            rel_all = compute_relative_trajectory(p_poses, c_poses)
            if decl.get("T_object_part") is not None:
                t_pc0 = np.asarray(decl["T_object_part"], dtype=np.float64)
                if t_pc0.shape != (4, 4) or not np.isfinite(t_pc0).all():
                    raise ValueError(f"Invalid rigid_attached T_object_part for {parent_id}->{child_id}")
            else:
                c_com_loc = mesh_com_local(
                    np.asarray(object_vertices[child_id], dtype=np.float64),
                    np.asarray(object_faces[child_id], dtype=np.int64),
                )
                t_pc0, _, _ = compute_canonical_rigid_relative_pose(rel_all, c_com_loc)
            source_basis = str(
                decl.get("source_basis")
                or f"rigidly attached static sub-part from mocap relative SE(3) track ({parent_id} -> {child_id})"
            )
            part_spec = {
                "id": part_id,
                "behavior": "rigid",
                "role": str(decl.get("role") or "working_surface"),
                "source_basis": source_basis,
                "T_object_part": t_pc0.tolist(),
                "mesh": {"path": str(child_mesh_path), "sha256": child_mesh_sha},
                "mechanism": {
                    "type": "rigid_attached",
                    "mass_kg": child_mass,
                    "exclude_parent_collision": bool(decl.get("exclude_parent_collision", True)),
                },
            }
            if decl.get("rgba") is not None:
                part_spec["rgba"] = list(decl["rgba"])
            parts_by_parent.setdefault(parent_id, []).append(part_spec)
            child_tracks_by_parent.setdefault(parent_id, []).append(
                {
                    "child_id": child_id,
                    "part_id": part_id,
                    "joint_name": None,
                    "joint_type": "rigid_attached",
                    "mesh_path": str(child_mesh_path),
                    "mesh_sha256": child_mesh_sha,
                    "vertices": np.asarray(object_vertices[child_id], dtype=np.float64),
                    "faces": np.asarray(object_faces[child_id], dtype=np.int64),
                    "poses": np.ascontiguousarray(c_poses, dtype=np.float64),
                    "q_ref": None,
                }
            )
            fold_records.append(
                {
                    "parent_id": parent_id,
                    "child_id": child_id,
                    "part_id": part_id,
                    "joint_name": None,
                    "body_name": f"rgb_part_{parent_id}_{part_id}",
                    "joint_type": "rigid_attached",
                    "T_object_part": t_pc0.tolist(),
                    "mass_kg": child_mass,
                    "exclude_parent_collision": bool(part_spec["mechanism"]["exclude_parent_collision"]),
                    "child_mesh": {"path": str(child_mesh_path), "sha256": child_mesh_sha},
                }
            )
            continue

        # Fit 1-DoF mechanism from world-shifted poses (relative SE(3) is invariant to rigid world shift).
        # Honor SSOT fit_observable_frame_ranges when certified by Layer-A observability audit so
        # discovery and folding ALWAYS fit on the exact same observable frame domain.
        fit_kwargs: dict[str, Any] = {}
        if decl.get("min_hinge_rad") is not None:
            fit_kwargs["min_hinge_rad"] = _finite_pos(decl["min_hinge_rad"], f"{child_id}.min_hinge_rad")
        if decl.get("min_slide_m") is not None:
            fit_kwargs["min_slide_m"] = _finite_pos(decl["min_slide_m"], f"{child_id}.min_slide_m")
        if decl.get("consensus_angle_rad") is not None:
            fit_kwargs["consensus_angle_rad"] = _finite_pos(
                decl["consensus_angle_rad"], f"{child_id}.consensus_angle_rad"
            )
        obs_ranges = decl.get("fit_observable_frame_ranges")
        if obs_ranges is not None:
            obs_mask = inclusive_ranges_to_mask(obs_ranges, n_frames)
            obs_idx = np.flatnonzero(obs_mask)
            if len(obs_idx) < 3:
                raise ValueError(
                    f"Insufficient fit_observable_frame_ranges ({len(obs_idx)} frames) for {parent_id} -> {child_id}"
                )
            fit_res = classify_and_fit_mechanism(p_poses[obs_idx], c_poses[obs_idx], **fit_kwargs)
        else:
            obs_idx = None
            fit_res = classify_and_fit_mechanism(p_poses, c_poses, **fit_kwargs)
        if fit_res.get("status") != "fitted":
            raise ValueError(
                f"Failed to fit 1-DoF articulated mechanism for {parent_id} -> {child_id}: {fit_res.get('errors')}"
            )
        fit = fit_res["fit"]
        if expected_jtype is not None and str(expected_jtype) != str(fit["joint_type"]):
            raise ValueError(
                f"Declared joint_type={expected_jtype!r} for {parent_id}->{child_id} "
                f"disagrees with geometric fit {fit['joint_type']!r}"
            )
        if obs_idx is not None:
            q_ref = project_fit_q_ref_to_full_timeline(n_frames, obs_idx, np.asarray(fit["q_ref"], dtype=np.float64))
        else:
            q_ref = np.asarray(fit["q_ref"], dtype=np.float64)
        if q_ref.shape != (n_frames,) or not np.isfinite(q_ref).all():
            raise ValueError(f"Invalid fitted q_ref shape/finiteness for {parent_id}->{child_id}")

        source_basis = str(
            decl.get("source_basis")
            or f"1-DoF geometric fit from mocap relative SE(3) track ({parent_id} -> {child_id})"
        )
        part_spec = build_part_spec_from_fit(
            part_id,
            fit,
            mesh_path=str(child_mesh_path),
            mesh_sha256=child_mesh_sha,
            mass_kg=child_mass,
            source_basis=source_basis,
            role=str(decl.get("role") or "working_surface"),
            stiffness=_finite_nonneg(decl.get("stiffness", 0.0), f"{child_id}.stiffness"),
            damping=_finite_nonneg(decl.get("damping", 0.0), f"{child_id}.damping"),
            range_pad=_finite_nonneg(decl.get("range_pad", 0.0), f"{child_id}.range_pad"),
            exclude_parent_collision=bool(decl.get("exclude_parent_collision", True)),
            rgba=decl.get("rgba"),
        )
        if decl.get("frictionloss") is not None:
            part_spec["mechanism"]["frictionloss"] = _finite_nonneg(decl["frictionloss"], f"{child_id}.frictionloss")
        if decl.get("armature") is not None:
            part_spec["mechanism"]["armature"] = _finite_nonneg(decl["armature"], f"{child_id}.armature")
        if decl.get("passive_dynamics_calibration") is not None:
            part_spec["mechanism"]["passive_dynamics_calibration"] = str(decl["passive_dynamics_calibration"])

        parts_by_parent.setdefault(parent_id, []).append(part_spec)

        joint_name = f"rgb_part_joint_{parent_id}_{part_id}"
        passive_joint_names.append(joint_name)
        passive_joint_types.append(str(fit["joint_type"]))
        passive_q_cols.append(q_ref)

        child_tracks_by_parent.setdefault(parent_id, []).append(
            {
                "child_id": child_id,
                "part_id": part_id,
                "joint_name": joint_name,
                "joint_type": str(fit["joint_type"]),
                "mesh_path": str(child_mesh_path),
                "mesh_sha256": child_mesh_sha,
                "vertices": np.asarray(object_vertices[child_id], dtype=np.float64),
                "faces": np.asarray(object_faces[child_id], dtype=np.int64),
                "poses": np.ascontiguousarray(c_poses, dtype=np.float64),
                "q_ref": q_ref,
            }
        )
        fold_records.append(
            {
                "parent_id": parent_id,
                "child_id": child_id,
                "part_id": part_id,
                "joint_name": joint_name,
                "body_name": f"rgb_part_{parent_id}_{part_id}",
                "joint_type": str(fit["joint_type"]),
                "observed_range": [float(fit["observed_range"][0]), float(fit["observed_range"][1])],
                "applied_range": list(part_spec["mechanism"]["range"]),
                "mass_kg": child_mass,
                "damping": float(part_spec["mechanism"]["damping"]),
                "frictionloss": float(part_spec["mechanism"].get("frictionloss", 0.0)),
                "armature": float(part_spec["mechanism"].get("armature", 0.0)),
                "stiffness": float(part_spec["mechanism"]["stiffness"]),
                "exclude_parent_collision": bool(part_spec["mechanism"]["exclude_parent_collision"]),
                "passive_dynamics_calibration": part_spec["mechanism"].get("passive_dynamics_calibration", "unmeasured"),
                "fit_report": dict(fit["fit_report"]),
                **({"fit_observable_frame_ranges": list(obs_ranges)} if obs_ranges is not None else {}),
                "child_mesh": {"path": str(child_mesh_path), "sha256": child_mesh_sha},
            }
        )

    for parent_id, plist in parts_by_parent.items():
        validate_parts(plist)

    passive_joint_positions = (
        np.column_stack(passive_q_cols).astype(np.float64)
        if passive_q_cols
        else np.empty((n_frames, 0), dtype=np.float64)
    )
    return {
        "top_object_ids": top_object_ids,
        "child_object_ids": sorted(child_ids),
        "top_obj_poses": top_obj_poses,
        "top_obj_valid": top_obj_valid,
        "merged_contact": merged_contact,
        "parts_by_parent": parts_by_parent,
        "child_tracks_by_parent": child_tracks_by_parent,
        "passive_joint_names": passive_joint_names,
        "passive_joint_types": passive_joint_types,
        "passive_joint_positions": passive_joint_positions,
        "parent_total_masses": parent_total_masses,
        "records": fold_records,
    }


def child_motion_breaks_stationarity(
    children: Sequence[Mapping[str, Any]],
    start_idx: int,
    end_idx: int,
    *,
    stationary_pos_m: float,
    stationary_rot_rad: float,
) -> bool:
    """Return True if any articulated child passive joint moves beyond stationary bounds in ``[start_idx, end_idx]``."""
    for child in children:
        raw_q = child.get("q_ref")
        if raw_q is None:
            continue
        q_ref = np.asarray(raw_q, dtype=np.float64)[start_idx : end_idx + 1]
        if len(q_ref) < 2:
            continue
        q_disp = float(np.max(np.abs(q_ref - q_ref[0])))
        jtype = str(child.get("joint_type") or "hinge")
        limit = float(stationary_pos_m) if jtype == "slide" else float(stationary_rot_rad)
        if q_disp > limit:
            return True
    return False


def closest_articulated_region_load_groups(
    hand_kp_span: np.ndarray,
    parent_poses_span: np.ndarray,
    parent_sidx: Mapping[str, Any],
    children_with_sidx: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    region_keypoints: Mapping[str, Sequence[int]],
    query_fn: Any,
    start_idx: int,
    end_idx: int,
    contact_band_m: float | None = None,
    max_regions: int = 3,
) -> list[list[str]]:
    """Select contacting regions across parent and articulated child surfaces using the same SSOT distance band as rigid spans."""
    region_names = list(region_keypoints.keys())
    n_span = len(hand_kp_span)
    min_dists: dict[str, np.ndarray] = {r: np.full(n_span, np.inf, dtype=np.float64) for r in region_names}

    # Evaluate parent surface
    for ti in range(n_span):
        R_p = parent_poses_span[ti, :3, :3]
        t_p = parent_poses_span[ti, :3, 3]
        for rname, kp_ids in region_keypoints.items():
            pts_loc = (hand_kp_span[ti, list(kp_ids)] - t_p[None, :]) @ R_p
            d_val, _ = query_fn(pts_loc, parent_sidx)
            if d_val < min_dists[rname][ti]:
                min_dists[rname][ti] = float(d_val)

    # Evaluate every articulated child surface at its actual world pose
    for child, c_sidx in children_with_sidx:
        c_poses = np.asarray(child["poses"], dtype=np.float64)[start_idx : end_idx + 1]
        for ti in range(n_span):
            R_c = c_poses[ti, :3, :3]
            t_c = c_poses[ti, :3, 3]
            for rname, kp_ids in region_keypoints.items():
                pts_loc = (hand_kp_span[ti, list(kp_ids)] - t_c[None, :]) @ R_c
                d_val, _ = query_fn(pts_loc, c_sidx)
                if d_val < min_dists[rname][ti]:
                    min_dists[rname][ti] = float(d_val)

    med_by_region = {r: float(np.median(arr)) for r, arr in min_dists.items()}
    ranked = sorted(region_names, key=lambda r: (med_by_region[r], r))
    # Match mocap_frontend._analyze_hand_span_geometry SSOT band when contact_band_m is not explicitly overridden.
    closest_d = med_by_region[ranked[0]]
    cutoff = float(contact_band_m) if contact_band_m is not None else min(0.036, max(0.022, closest_d + 0.012))
    active = [r for r in ranked if med_by_region[r] <= cutoff]
    if not active:
        active = ranked[:1]
    return [active[: max(1, int(max_regions))]]


def save_articulated_frontend_artifacts(
    out_dir: Path,
    folded: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Persist SHA-256-bound articulated metadata and child pose tracks for Stage-2 phase inference."""
    import json

    inputs_dir = Path(out_dir) / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    npz_path = inputs_dir / "ARTICULATED_CHILD_TRACKS.npz"
    arrays: dict[str, np.ndarray] = {
        "passive_joint_names": np.asarray(folded["passive_joint_names"], dtype=str),
        "passive_joint_positions": np.ascontiguousarray(folded["passive_joint_positions"], dtype=np.float64),
    }
    child_meta: list[dict[str, Any]] = []
    idx = 0
    for parent_id, children in sorted(folded["child_tracks_by_parent"].items()):
        for child in children:
            pkey = f"child_poses_{idx}"
            arrays[pkey] = np.ascontiguousarray(child["poses"], dtype=np.float64)
            qkey: str | None = None
            if child.get("q_ref") is not None:
                qkey = f"child_qref_{idx}"
                arrays[qkey] = np.ascontiguousarray(child["q_ref"], dtype=np.float64)
            child_meta.append(
                {
                    "parent_id": parent_id,
                    "child_id": child["child_id"],
                    "part_id": child["part_id"],
                    "joint_name": child.get("joint_name"),
                    "joint_type": child["joint_type"],
                    "mesh": {"path": child["mesh_path"], "sha256": child["mesh_sha256"]},
                    "poses_key": pkey,
                    "q_ref_key": qkey,
                }
            )
            idx += 1
    np.savez_compressed(npz_path, **arrays)
    npz_sha = _sha256_file(npz_path)

    meta_path = inputs_dir / "ARTICULATED_MECHANISMS.json"
    meta_doc = {
        "schema": "mocap_articulated_mechanisms.v1",
        "passive_joint_names": list(folded["passive_joint_names"]),
        "passive_joint_types": list(folded["passive_joint_types"]),
        "records": copy.deepcopy(folded["records"]),
        "child_tracks": child_meta,
        "arrays": {"path": str(npz_path.resolve()), "sha256": npz_sha, "bytes": int(npz_path.stat().st_size)},
    }
    meta_path.write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "articulated_mechanisms": {
            "path": str(meta_path.resolve()),
            "sha256": _sha256_file(meta_path),
            "bytes": int(meta_path.stat().st_size),
        },
        "articulated_child_tracks": {
            "path": str(npz_path.resolve()),
            "sha256": npz_sha,
            "bytes": int(npz_path.stat().st_size),
        },
    }


def load_articulated_children_for_stage2(
    meta_record: Mapping[str, Any],
    *,
    parse_obj_fn: Any,
    checked_fn: Any,
    read_json_fn: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Reload hash-verified articulated child geometry & pose tracks for Stage-2 semantic phase inference."""
    meta_path = checked_fn(meta_record)
    doc = read_json_fn(meta_path)
    if doc.get("schema") != "mocap_articulated_mechanisms.v1":
        raise ValueError(f"Unsupported articulated mechanisms schema: {doc.get('schema')!r}")
    npz_path = checked_fn(doc["arrays"])
    out: dict[str, list[dict[str, Any]]] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for row in doc.get("child_tracks") or ():
            mpath = checked_fn(row["mesh"])
            verts, faces = parse_obj_fn(mpath.read_text(encoding="utf-8", errors="replace"))
            q_key = row.get("q_ref_key")
            j_name = row.get("joint_name")
            out.setdefault(str(row["parent_id"]), []).append(
                {
                    "child_id": str(row["child_id"]),
                    "part_id": str(row["part_id"]),
                    "joint_name": None if j_name is None else str(j_name),
                    "joint_type": str(row["joint_type"]),
                    "vertices": verts,
                    "faces": faces,
                    "poses": np.asarray(z[row["poses_key"]], dtype=np.float64),
                    "q_ref": None if q_key is None else np.asarray(z[q_key], dtype=np.float64),
                }
            )
    return out


__all__ = [
    "child_motion_breaks_stationarity",
    "closest_articulated_region_load_groups",
    "fold_articulated_mocap_objects",
    "load_articulated_children_for_stage2",
    "normalize_articulated_declarations",
    "save_articulated_frontend_artifacts",
]
