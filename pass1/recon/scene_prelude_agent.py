"""On-demand white-box Scene Prelude Agent for Stage-F pure-object geometric & physical closure.

Key invariants:
  - **0 LLM calls on clean scenes**: If ``verify_pure_object_scene`` passes on turn 0, returns immediately.
  - **Sole verdict authority**: Only host ``scene_verifier.verify_pure_object_scene(...).hard_passed``
    can certify a scene; the LLM never self-certifies.
  - **Zero-secret remote portability**: Serializes ``SceneEditState`` into ``STAGE_F_CHECKPOINT.{json,npz}``
    so either in-process VLM OR local Mac Codex-subscription SSH orchestration (``cli/scene_prelude_host.py``)
    can drive the exact same white-box repair loop with identical prompts, parsers, and ops.
  - **Honest fallback**: If VLM is disabled or unavailable on the current host, records
    ``scene_agent_unavailable_reason``, tries 1 deterministic ``settle_supported_objects`` pass
    (kept only if it strictly improves ``cost_tuple``), and delegates final pass/reject strictly
    to ``verify_pure_object_scene``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.recon.scene_ops import (
    SceneEditState,
    SceneOpError,
    adjust_object_transform,
    confirm_rigid_topology,
    drop_duplicate_object,
    edit_or_split_mesh_with_blender,
    lock_object_rest_window,
    lock_object_static,
    render_scene_comparison,
    select_structural_comparison_frames,
    set_object_articulation_mode,
    settle_supported_objects,
    validate_scene_edit_state,
)
from pass1.recon.scene_verifier import compute_reprojection_coverage, verify_pure_object_scene
from verifier.llm_bridge_client import (
    check_vlm_availability,
    extract_json_object,
    invoke_vlm_request,
)
from verifier.provider_auth import DEFAULT_PROVIDER, normalize_provider, resolve_codex_credential_path

SCENE_PRELUDE_CHECKPOINT_SCHEMA = "pass1.recon.scene_prelude_checkpoint.v1"

ALLOWED_PRELUDE_OPS: frozenset[str] = frozenset(
    {
        "settle_supported_objects",
        "adjust_object_transform",
        "set_object_articulation_mode",
        "drop_duplicate_object",
        "edit_or_split_mesh_with_blender",
        "lock_object_static",
        "lock_object_rest_window",
        "confirm_rigid_topology",
        "render_scene_comparison",
        "abort_unfixable",
    }
)

STRUCTURAL_PRELUDE_OPS: frozenset[str] = frozenset(
    {
        "set_object_articulation_mode",
        "edit_or_split_mesh_with_blender",
        "lock_object_static",
        "lock_object_rest_window",
        "confirm_rigid_topology",
        "render_scene_comparison",
    }
)

SCENE_PRELUDE_SYSTEM_PROMPT = """\
You are a white-box 3D scene physics & geometry repair engineer preparing pure-object MuJoCo scenes before robotic hand retargeting.

Inspect the attached 3-panel visual comparison (RGB frame | MuJoCo Camera View | MuJoCo 3/4 Overview — stacked vertically across multiple frames t0 / t_peak / t_end when multi-frame inspection is active) together with the exact MuJoCo verification report (`hard_failures`, `structural_articulation_review`, `t0_contacts`, `t0_settle`, `traj_250hz`, `traj_gravity`, `passive_joint_mobility`, `per_object_probes`, `reproj_2d`, `objects_summary`).

Your ONLY goal is to make the host's read-only MuJoCo verifier (`verify_pure_object_scene`) pass ALL hard gates (`hard_passed == true`) AND resolve any flagged `structural_articulation_review` items while staying visually faithful to the RGB input (never collapsing 2D mask coverage).
When `traj_gravity` reports `unexplained_levitation` (an object suspended above a grounded support with no hand nearby and violating Newtonian free-fall), `unforced_rest_drift` (an unheld object resting on a stationary support that subsequently drifts or tilts due to occlusion/tracking noise), OR `unsettled_rest_plateau` (a mid-clip unheld resting object hovering > 10 mm above the true MuJoCo collision floor or tilting unstably — e.g., after editing a supporting container's mesh height/floor):
- If the object barely moves across the entire clip (`max_clip_xy_disp_m` small, e.g., a stationary box/container/base with Z tracking drift), prefer `lock_object_static` (with `settle_first: true`) first — fixing a drifting container eliminates downstream collisions and phantom airborne grasps cleanly.
- If a genuinely moved object floats above a grounded support (`nearest_support_below`), fails `unsettled_rest_plateau`, OR drifts/tilts during a pre-pickup / post-placement rest span (including when later occluded by a closing lid or another object — check `enclosing_unheld_span_s` or `full_unforced_span_s`!), prefer `lock_object_rest_window` over the FULL unheld rest span (passing `dpos_m: nearest_support_below.suggested_ray_dpos_m` when floating and `settle_in_mujoco: true`) — this lands the object flush on the true MuJoCo support surface AND eliminates occlusion drift/tilt across the entire rest window in ONE atomic op! Note: if you subsequently edit a supporting container mesh with Blender, re-run `lock_object_rest_window(..., settle_in_mujoco: true)` on any contained resting object flagged by `unsettled_rest_plateau`.
- For short localized mid-motion collisions while a hand is actively moving the object, use `adjust_object_transform` with `frame_scope: "window"`.

You have 9 white-box atomic operations (plus `abort_unfixable`; emit EXACTLY ONE JSON action per turn):
1. `settle_supported_objects`:
   args: `{"object_ids": ["oid1", ...]}` (optional; omit or null to settle all environment-supported objects).
   Use when objects float above the worktop or a lower support (e.g., stacked lid on box after box height edits) or drift/tilt during the 3 s settle check.
2. `adjust_object_transform`:
   args: `{"oid": "...", "dpos_m": [dx, dy, dz], "drot_xyz_rad": [rx, ry, rz], "uniform_scale": 1.0, "frame_scope": "all" | "t0_smooth" | "window", "window_t_start_s": null | float, "window_t_end_s": null | float, "taper_s": null | float}`.
   Use for small rigid pose corrections or non-CAD uniform scaling (within policy bounds). CAD objects (`supplied_cad_mesh`) CANNOT be scaled. `uniform_scale != 1.0` requires `frame_scope: "all"`. Never use rigid `frame_scope: "all"` vertical lifts on an object that rests on the worktop during part of the clip (refused automatically because it detaches the worktop-resting span into mid-air; use `t0_smooth`/`window` or edit an oversized supporting container height instead).
   Use `frame_scope: "window"` (with `window_t_start_s`, `window_t_end_s` in seconds from clip start `[0, duration_s]`, and optional `taper_s >= 0.2`) for localized mid-clip trajectory misalignments (e.g., an object clipping a container rim during lift/insertion or sinking during occlusion) WITHOUT disturbing validated `t=0` resting supports; guarded by an in-window unoccluded 2D SAM3 reprojection check against the original track.
3. `set_object_articulation_mode`:
   args: `{"oid": "...", "mode": "rigid" | "articulated"}`.
   Use `"rigid"` when a rigid object was falsely auto-split into 2 articulated parts (reverts cleanly to whole rigid mesh & 6-DoF track). Use `"articulated"` to restore a cached split.
4. `drop_duplicate_object`:
   args: `{"oid": "...", "duplicate_of": "...", "reason": "..."}`.
   Use ONLY when two discovered objects are clearly duplicate segmentations of the exact same physical object overlapping in 2D/3D (never drop CAD assets or unique real objects).
5. `edit_or_split_mesh_with_blender`:
   args: `{"oid": "...", "mode": "edit" | "split", "bpy_script": "<python code>", "part_id": null | "<child_part_id>", "joint_spec": null | {"joint_type": "hinge"|"slide", "axis": [ax,ay,az], "pos": [px,py,pz], "range": [lo,hi], "part_id": "moving_part"}, "reason": "..."}`.
   Use on non-CAD AI-generated meshes (`mesh_source != "supplied_cad_mesh"`) when geometry itself is wrong:
   - hollow out a solid/sealed container cavity (`cavity_sealed`)
   - flatten a bumpy/curved underside so an object stops rolling on the worktop
   - thin bloated walls/plates/bases that cause unavoidable inter-object overlap
   - split a single-piece articulated object (e.g., cabinet/drawer/laptop/box lid extending across frames in the multi-frame strip) cleanly into `(base_obj, moving_obj)` with `mode="split"` and `joint_spec`
   Blender script contract (STRICT AST SANDBOX):
   - Allowed imports ONLY: `bpy`, `bmesh`, `math`, `mathutils`, `numpy`. NO `os`, `sys`, `open`, `bpy.ops.wm`, `getattr`, dunders, or numpy file I/O.
   - Use explicit for-loops or list comprehensions (`[v.co.z for v in ...]`); NO generator expressions (`min(v.co.z for v in ...)`) or `match/case`.
   - Coordinates are metric metres in the object's local frame (Y forward, Z up, exact identity import/export).
   - For `mode="edit"`: define `def edit_mesh(obj):` that mutates `obj` in place (or returns the replacement MESH object).
   - For `mode="split"`: define `def split_mesh(obj):` that returns `(base_obj, moving_obj)` as two distinct MESH objects.
6. `lock_object_static`:
   args: `{"oid": "...", "anchor_frame": 0, "settle_first": true}`.
   Use when a clearly stationary support/background object (e.g., cabinet housing, table tray, resting container) suffers noisy tracking drift or worktop dip across ALL frames. Forbidden on `mocap` track; guarded by an unoccluded-frame 2D reprojection check that refuses to freeze genuinely moving objects.
7. `lock_object_rest_window`:
   args: `{"oid": "...", "window_t_start_s": float, "window_t_end_s": float, "anchor_t_s": null | float, "dpos_m": [0, 0, 0], "taper_s": null | float, "settle_in_mujoco": true, "carrier_id": null | "<oid>" | "<oid>:<part_id>"}`.
   Use when an object is at rest on a support during a sub-window `[window_t_start_s, window_t_end_s]` (e.g., resting inside a box/container after placement while occluded, resting on the worktop before pickup, OR resting inside a moving carrier such as a sliding drawer `"drawer_0:sliding_tray"` or tray `"tray_0"` that subsequently moves/closes while occluding it — pass `carrier_id` so the object rides rigidly in the carrier's local frame!). Optionally shifts the unoccluded anchor pose by `dpos_m` (use `suggested_ray_dpos_m` when floating), settles the object alone in MuJoCo onto its physical support (`settle_in_mujoco: true`), and holds that settled pose (in world or carrier frame) across the rest window with smooth C1 blends at interior boundaries. Forbidden on `mocap`; guarded by unoccluded 2D SAM3 reprojection + carrier proximity + occluded cumulative bounds + C1 ramp speed limits.
   Also note: if `passive_joint_mobility_blocked` fails on a split/articulated joint (e.g. a hinge/slide colliding with `worktop` or base across part of its declared `range`), tighten `joint_spec.range` or adjust the split geometry/pivot so the joint sweeps cleanly across its full range without colliding.
8. `confirm_rigid_topology`:
   args: `{"oid": "...", "reason": "..."}`.
   Use when `structural_articulation_review` flagged an object for multi-frame silhouette divergence, AND visual inspection of the multi-frame strip confirms the object is genuinely a rigid body (not an opening drawer/lid/door).
9. `render_scene_comparison`:
   args: `{"frame_idx": 0}` or `{"frame_indices": [0, peak_f, end_f]}`.
   Read-only inspection of another frame or 2-3 frame strip when needed.
10. `abort_unfixable`:
   args: `{"reason": "..."}`.
   Use ONLY if the scene is fundamentally unfixable within policy bounds.

Return ONLY one valid JSON object:
{
  "op": "<one of the 10 op names above>",
  "args": { ... },
  "rationale": "<concise 1-2 sentence diagnosis explaining why this single op fixes the reported hard_failures or resolves structural_articulation_review>"
}
"""


def _canonical_op_signature(op: str, args: Mapping[str, Any]) -> str:
    return json.dumps({"op": op, "args": args}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def write_physics_verification_report(output_dir: str | Path, report: Mapping[str, Any]) -> Path:
    """Atomically write an already-verified ``PHYSICS_VERIFICATION.json`` report without re-running physics."""
    out = Path(output_dir).resolve()
    return _write_json_atomic(out / "PHYSICS_VERIFICATION.json", report)


def compute_scene_state_verify_digest(
    state: SceneEditState,
    *,
    deployment: Mapping[str, Any] | None,
    policy: ReconPolicyConfig,
) -> str:
    """Cryptographic SHA-256 binding every input affecting ``verify_pure_object_scene`` (tamper-proof reuse)."""
    import hashlib
    from pass1.frontend.components import sha as _file_sha
    from pass1.intake.policy import resolve_physics_gate_params_from_deployment

    h = hashlib.sha256()
    h.update(b"pass1.recon.scene_verify_digest.v1\0")
    phys = resolve_physics_gate_params_from_deployment(deployment)
    meta = {
        "object_ids": list(state.object_ids),
        "object_masses_kg": {k: float(v) for k, v in sorted(state.object_masses_kg.items())},
        "object_mesh_sources": dict(sorted(state.object_mesh_sources.items())),
        "image_size_wh": list(state.image_size_wh),
        "passive_joint_names": list(state.passive_joint_names),
        "articulated_parts_by_parent": state.articulated_parts_by_parent,
        "confirmed_rigid_topology": dict(sorted(state.confirmed_rigid_topology.items())),
        "locked_static_oids": list(state.locked_static_oids),
        "has_contact_span": bool(state.has_contact_span),
        "track": str(state.track),
        "baseline_reproj": state.baseline_reproj,
        "ops_log": state.ops_log,
        "deployment": dict(deployment or {}),
        "phys": phys.to_dict(),
        "policy": policy.to_dict(),
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    for oid in state.object_ids:
        mp = Path(state.object_meshes[oid])
        h.update(f"mesh:{oid}:{_file_sha(mp) if mp.is_file() else 'MISSING'}".encode("ascii"))
        for hp_s in state.object_coacd_hulls.get(oid) or ():
            hp = Path(hp_s)
            h.update(f"hull:{oid}:{_file_sha(hp) if hp.is_file() else 'MISSING'}".encode("ascii"))
        for pid, c_hulls in sorted((state.child_coacd_hulls.get(oid) or {}).items()):
            for ch_s in c_hulls or ():
                ch = Path(ch_s)
                h.update(f"chull:{oid}:{pid}:{_file_sha(ch) if ch.is_file() else 'MISSING'}".encode("ascii"))
        for pspec in state.articulated_parts_by_parent.get(oid) or ():
            pm_raw = pspec.get("mesh")
            pm_s = pm_raw.get("path") if isinstance(pm_raw, Mapping) else pm_raw
            if pm_s:
                pm_p = Path(str(pm_s))
                h.update(f"pmesh:{oid}:{_file_sha(pm_p) if pm_p.is_file() else 'MISSING'}".encode("ascii"))
    for name, arr in (
        ("T_wo", state.T_world_object),
        ("obs", state.object_observed_mask),
        ("conf", state.object_confidence),
        ("ts", state.timestamps_s),
        ("K", state.K),
        ("T_wc", state.T_world_camera),
        ("pj", state.passive_joint_positions),
        ("hkp", state.hand_keypoints_21_world),
        ("hv", state.hands_valid),
    ):
        if arr is None:
            h.update(f"arr:{name}:NONE".encode("ascii"))
        else:
            a_c = np.ascontiguousarray(arr)
            h.update(f"arr:{name}:{a_c.dtype}:{a_c.shape}:".encode("ascii"))
            h.update(a_c.tobytes())
    for oid in sorted(state.obj_masks_by_id):
        m_c = np.ascontiguousarray(state.obj_masks_by_id[oid], dtype=bool)
        h.update(f"mraw:{oid}:{m_c.shape}:".encode("ascii"))
        h.update(m_c.tobytes())
    return h.hexdigest()


def _bool_array_sha256(arr: np.ndarray) -> str:
    import hashlib

    a_c = np.ascontiguousarray(arr, dtype=bool)
    h = hashlib.sha256()
    h.update(f"bool:{a_c.shape}:".encode("ascii"))
    h.update(a_c.tobytes())
    return h.hexdigest()


def _resolve_or_persist_static_sidecar(
    state: SceneEditState,
    out: Path,
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    """Ensure read-only ``depth_maps`` and ``obj_masks`` live in verified external refs (never duplicated in ckpt npz)."""
    import hashlib
    from pass1.frontend.components import sha as _file_sha

    depth_ref: dict[str, Any] | None = None
    if isinstance(state.depth_maps_ref, Mapping) and state.depth_maps_ref.get("path"):
        dp = Path(str(state.depth_maps_ref["path"])).resolve()
        if dp.is_file():
            depth_ref = {
                "path": str(dp),
                "sha256": str(state.depth_maps_ref.get("sha256") or _file_sha(dp)),
                "key": str(state.depth_maps_ref.get("key") or "depth_m"),
                "scale": float(state.depth_maps_ref.get("scale", 1.0)),
            }
        elif state.depth_maps is None:
            depth_ref = copy.deepcopy(dict(state.depth_maps_ref))

    mask_refs: dict[str, dict[str, Any]] = {}
    for oid in state.obj_masks_by_id:
        r = state.obj_mask_refs.get(oid)
        if isinstance(r, Mapping) and r.get("path"):
            mp = Path(str(r["path"])).resolve()
            if mp.is_file():
                cur_arr_sha = _bool_array_sha256(state.obj_masks_by_id[oid])
                recorded_arr_sha = str(r.get("array_sha256") or "").strip().lower()
                if recorded_arr_sha and recorded_arr_sha != cur_arr_sha:
                    # In-memory mask diverged from external ref -> fall through to content-addressed sidecar
                    continue
                mask_refs[oid] = {
                    "path": str(mp),
                    "sha256": str(r.get("sha256") or _file_sha(mp)),
                    "key": str(r.get("key") or "masks"),
                    "array_sha256": cur_arr_sha,
                }

    # For pure in-memory states (or in-memory mutated masks), persist static arrays ONCE
    # into a content-addressed immutable sidecar so subsequent checkpoint / BEST saves stay < 0.5 MB.
    sidecar_arrays: dict[str, np.ndarray] = {}
    need_depth_sidecar = depth_ref is None and state.depth_maps is not None
    if need_depth_sidecar:
        sidecar_arrays["depth_m"] = np.asarray(state.depth_maps, dtype=np.float32)
    need_mask_oids = [oid for oid in sorted(state.obj_masks_by_id) if oid not in mask_refs]
    for idx, oid in enumerate(need_mask_oids):
        sidecar_arrays[f"obj_mask_{idx}"] = np.asarray(state.obj_masks_by_id[oid], dtype=bool)

    if sidecar_arrays:
        sh = hashlib.sha256()
        for k in sorted(sidecar_arrays):
            arr = np.ascontiguousarray(sidecar_arrays[k])
            sh.update(f"{k}:{arr.dtype}:{arr.shape}:".encode("ascii"))
            sh.update(arr.tobytes())
        sidecar_p = (out / f"STAGE_F_STATIC_{sh.hexdigest()[:16]}.npz").resolve()
        if not sidecar_p.is_file():
            tmp_npz = out / f".tmp_static_{sh.hexdigest()[:12]}.npz"
            np.savez_compressed(tmp_npz, **sidecar_arrays)
            tmp_npz.replace(sidecar_p)
        sidecar_sha = _file_sha(sidecar_p)
        if need_depth_sidecar:
            depth_ref = {
                "path": str(sidecar_p),
                "sha256": sidecar_sha,
                "key": "depth_m",
                "scale": 1.0,
            }
        for idx, oid in enumerate(need_mask_oids):
            mask_refs[oid] = {
                "path": str(sidecar_p),
                "sha256": sidecar_sha,
                "key": f"obj_mask_{idx}",
                "array_sha256": _bool_array_sha256(state.obj_masks_by_id[oid]),
            }
    return depth_ref, mask_refs


def save_scene_edit_checkpoint(
    state: SceneEditState,
    checkpoint_dir: str | Path,
    *,
    deployment_path: str | Path | None = None,
    recon_meta: Mapping[str, Any] | None = None,
    json_filename: str = "STAGE_F_CHECKPOINT.json",
    npz_filename: str = "STAGE_F_CHECKPOINT.npz",
) -> Path:
    """Persist a slim ``SceneEditState`` checkpoint (mutable state in ``.npz`` <0.5 MB; static depth/masks via SHA-256 refs)."""
    out = Path(checkpoint_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / npz_filename
    json_path = out / json_filename

    depth_ref, mask_refs = _resolve_or_persist_static_sidecar(state, out)
    if depth_ref is not None:
        state.depth_maps_ref = copy.deepcopy(depth_ref)
    for oid, mref in mask_refs.items():
        state.obj_mask_refs[oid] = copy.deepcopy(mref)

    arrays: dict[str, np.ndarray] = {
        "T_world_object": np.asarray(state.T_world_object, dtype=np.float64),
        "object_observed_mask": np.asarray(state.object_observed_mask, dtype=bool),
        "object_confidence": np.asarray(state.object_confidence, dtype=np.float64),
        "timestamps_s": np.asarray(state.timestamps_s, dtype=np.float64),
        "K": np.asarray(state.K, dtype=np.float64),
        "T_world_camera": np.asarray(state.T_world_camera, dtype=np.float64),
    }
    if state.passive_joint_positions is not None:
        arrays["passive_joint_positions"] = np.asarray(state.passive_joint_positions, dtype=np.float64)
    if state.hand_keypoints_21_world is not None:
        arrays["hand_keypoints_21_world"] = np.asarray(state.hand_keypoints_21_world, dtype=np.float64)
    if state.hand_keypoints_21_world_pre_contact is not None:
        arrays["hand_keypoints_21_world_pre_contact"] = np.asarray(
            state.hand_keypoints_21_world_pre_contact, dtype=np.float64
        )
    if state.hands_valid is not None:
        arrays["hands_valid"] = np.asarray(state.hands_valid, dtype=bool)

    orig_rigid_keys: dict[str, str] = {}
    for idx, (oid, arr) in enumerate(state.orig_T_wo_rigid.items()):
        key = f"orig_rigid_{idx}"
        arrays[key] = np.asarray(arr, dtype=np.float64)
        orig_rigid_keys[oid] = key

    initial_wo_keys: dict[str, str] = {}
    for idx, (oid, arr) in enumerate(state.initial_T_wo_by_oid.items()):
        key = f"initial_wo_{idx}"
        arrays[key] = np.asarray(arr, dtype=np.float64)
        initial_wo_keys[oid] = key

    artic_cache_meta: dict[str, Any] = {}
    for idx, (oid, rec) in enumerate(state.articulated_cache.items()):
        base_key = f"acache_base_{idx}"
        arrays[base_key] = np.asarray(rec["base_T_wo"], dtype=np.float64)
        init_key: str | None = None
        if rec.get("initial_T_wo") is not None:
            init_key = f"acache_init_{idx}"
            arrays[init_key] = np.asarray(rec["initial_T_wo"], dtype=np.float64)
        jcol_keys: list[str] = []
        for ji, jc in enumerate(rec.get("joint_cols") or ()):
            jk = f"acache_jcol_{idx}_{ji}"
            arrays[jk] = np.asarray(jc, dtype=np.float64)
            jcol_keys.append(jk)
        artic_cache_meta[oid] = {
            "base_mesh_path": rec["base_mesh_path"],
            "base_coacd_hulls": list(rec["base_coacd_hulls"]),
            "base_T_wo_key": base_key,
            "initial_T_wo_key": init_key,
            "parts": rec["parts"],
            "child_coacd_hulls": rec["child_coacd_hulls"],
            "joint_names": list(rec.get("joint_names") or ()),
            "joint_col_keys": jcol_keys,
            "cumulative_scale": float(rec.get("cumulative_scale", 1.0)),
        }

    tmp_npz = out / f".tmp_{npz_filename}"
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    meta_doc: dict[str, Any] = {
        "schema": SCENE_PRELUDE_CHECKPOINT_SCHEMA,
        "npz_path": str(npz_path),
        "deployment_path": str(Path(deployment_path).resolve()) if deployment_path else None,
        "object_ids": list(state.object_ids),
        "object_meshes": dict(state.object_meshes),
        "object_coacd_hulls": {k: list(v) for k, v in state.object_coacd_hulls.items()},
        "object_mesh_sources": dict(state.object_mesh_sources),
        "object_masses_kg": {k: float(v) for k, v in state.object_masses_kg.items()},
        "image_size_wh": list(state.image_size_wh),
        "articulated_parts_by_parent": state.articulated_parts_by_parent,
        "child_coacd_hulls": state.child_coacd_hulls,
        "passive_joint_names": list(state.passive_joint_names),
        "orig_whole_mesh_paths": dict(state.orig_whole_mesh_paths),
        "orig_whole_coacd_hulls": {k: list(v) for k, v in state.orig_whole_coacd_hulls.items()},
        "orig_rigid_keys": orig_rigid_keys,
        "initial_wo_keys": initial_wo_keys,
        "mask_keys": {},
        "depth_maps_ref": depth_ref,
        "obj_mask_refs": mask_refs,
        "artic_cache_meta": artic_cache_meta,
        "frames_dir": state.frames_dir,
        "has_contact_span": bool(state.has_contact_span),
        "track": str(state.track),
        "baseline_reproj": state.baseline_reproj,
        "cumulative_scale_by_oid": dict(state.cumulative_scale_by_oid),
        "confirmed_rigid_topology": dict(state.confirmed_rigid_topology),
        "locked_static_oids": list(state.locked_static_oids),
        "ops_log": state.ops_log,
        "recon_meta": dict(recon_meta or {}),
    }
    _write_json_atomic(json_path, meta_doc)
    return json_path


def load_scene_edit_checkpoint(checkpoint_json: str | Path) -> tuple[SceneEditState, dict[str, Any]]:
    """Reload a ``SceneEditState`` and checkpoint metadata from ``STAGE_F_CHECKPOINT.json`` (lazy depth_maps)."""
    from pass1.frontend.components import sha as _file_sha

    jp = Path(checkpoint_json).resolve()
    doc = json.loads(jp.read_text(encoding="utf-8"))
    raw_npz = Path(doc["npz_path"])
    npz_p = (raw_npz if raw_npz.is_absolute() else (jp.parent / raw_npz)).resolve()
    with np.load(npz_p, allow_pickle=False) as z:
        T_wo = np.asarray(z["T_world_object"], dtype=np.float64)
        obs = np.asarray(z["object_observed_mask"], dtype=bool)
        conf = np.asarray(z["object_confidence"], dtype=np.float64)
        ts = np.asarray(z["timestamps_s"], dtype=np.float64)
        K = np.asarray(z["K"], dtype=np.float64)
        T_wc = np.asarray(z["T_world_camera"], dtype=np.float64)
        pj_pos = np.asarray(z["passive_joint_positions"], dtype=np.float64) if "passive_joint_positions" in z else None
        # Legacy inline depth_maps fallback (old checkpoints); slim checkpoints keep depth_maps=None + depth_maps_ref.
        depth_maps = np.asarray(z["depth_maps"], dtype=np.float64) if "depth_maps" in z else None
        hand_kp = (
            np.asarray(z["hand_keypoints_21_world"], dtype=np.float64) if "hand_keypoints_21_world" in z else None
        )
        hand_kp_pre = (
            np.asarray(z["hand_keypoints_21_world_pre_contact"], dtype=np.float64)
            if "hand_keypoints_21_world_pre_contact" in z
            else None
        )
        hands_valid = np.asarray(z["hands_valid"], dtype=bool) if "hands_valid" in z else None

        orig_rigid = {
            oid: np.asarray(z[k], dtype=np.float64) for oid, k in (doc.get("orig_rigid_keys") or {}).items()
        }
        initial_wo = {
            oid: np.asarray(z[k], dtype=np.float64) for oid, k in (doc.get("initial_wo_keys") or {}).items()
        }
        obj_masks = {oid: np.asarray(z[k], dtype=bool) for oid, k in (doc.get("mask_keys") or {}).items()}
        artic_cache: dict[str, dict[str, Any]] = {}
        for oid, rec in (doc.get("artic_cache_meta") or {}).items():
            base_arr = np.asarray(z[rec["base_T_wo_key"]], dtype=np.float64)
            init_key = rec.get("initial_T_wo_key")
            init_arr = np.asarray(z[init_key], dtype=np.float64) if (init_key and init_key in z) else base_arr.copy()
            artic_cache[oid] = {
                "base_mesh_path": rec["base_mesh_path"],
                "base_coacd_hulls": list(rec["base_coacd_hulls"]),
                "base_T_wo": base_arr,
                "initial_T_wo": init_arr,
                "parts": rec["parts"],
                "child_coacd_hulls": rec["child_coacd_hulls"],
                "joint_names": list(rec.get("joint_names") or ()),
                "joint_cols": [np.asarray(z[jk], dtype=np.float64) for jk in (rec.get("joint_col_keys") or ())],
                "cumulative_scale": float(rec.get("cumulative_scale", 1.0)),
            }

    depth_maps_ref = copy.deepcopy(dict(doc["depth_maps_ref"])) if isinstance(doc.get("depth_maps_ref"), Mapping) else None
    if isinstance(depth_maps_ref, dict) and depth_maps_ref.get("path"):
        raw_dp = Path(str(depth_maps_ref["path"]))
        if not raw_dp.is_absolute():
            depth_maps_ref["path"] = str((jp.parent / raw_dp).resolve())
    valid_oids = set(doc["object_ids"])
    obj_mask_refs: dict[str, dict[str, Any]] = {}
    verified_shas: dict[Path, str] = {}
    for oid, mref in (doc.get("obj_mask_refs") or {}).items():
        if oid not in valid_oids or not isinstance(mref, Mapping) or not mref.get("path"):
            continue
        raw_mp = Path(str(mref["path"]))
        mp = (raw_mp if raw_mp.is_absolute() else (jp.parent / raw_mp)).resolve()
        if not mp.is_file():
            raise FileNotFoundError(f"Checkpoint obj_mask_ref missing for {oid}: {mp}")
        exp_sha = str(mref.get("sha256") or "").strip().lower()
        if len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha):
            raise ValueError(f"Checkpoint obj_mask_ref missing valid 64-hex sha256 for {oid} ({mp}): {exp_sha!r}")
        act_sha = verified_shas.get(mp)
        if act_sha is None:
            act_sha = _file_sha(mp)
            verified_shas[mp] = act_sha
        if act_sha != exp_sha:
            raise ValueError(
                f"Checkpoint obj_mask_ref SHA-256 mismatch for {oid} ({mp}): expected {exp_sha[:16]}, got {act_sha[:16]}"
            )
        key = str(mref.get("key") or "masks")
        if oid not in obj_masks:
            with np.load(mp, allow_pickle=False) as mz:
                obj_masks[oid] = np.asarray(mz[key], dtype=bool)
        obj_mask_refs[oid] = {
            "path": str(mp),
            "sha256": exp_sha,
            "key": key,
            "array_sha256": _bool_array_sha256(obj_masks[oid]),
        }

    state = SceneEditState(
        object_ids=list(doc["object_ids"]),
        object_meshes=dict(doc["object_meshes"]),
        object_coacd_hulls={k: list(v) for k, v in doc["object_coacd_hulls"].items()},
        object_mesh_sources=dict(doc["object_mesh_sources"]),
        object_masses_kg={k: float(v) for k, v in doc["object_masses_kg"].items()},
        T_world_object=T_wo,
        object_observed_mask=obs,
        object_confidence=conf,
        timestamps_s=ts,
        K=K,
        T_world_camera=T_wc,
        image_size_wh=list(doc["image_size_wh"]),
        articulated_parts_by_parent=doc.get("articulated_parts_by_parent") or {},
        child_coacd_hulls=doc.get("child_coacd_hulls") or {},
        passive_joint_names=list(doc.get("passive_joint_names") or ()),
        passive_joint_positions=pj_pos,
        orig_whole_mesh_paths=dict(doc.get("orig_whole_mesh_paths") or {}),
        orig_whole_coacd_hulls={k: list(v) for k, v in (doc.get("orig_whole_coacd_hulls") or {}).items()},
        orig_T_wo_rigid=orig_rigid,
        initial_T_wo_by_oid=initial_wo,
        articulated_cache=artic_cache,
        frames_dir=doc.get("frames_dir"),
        depth_maps=depth_maps,
        depth_maps_ref=depth_maps_ref,
        obj_masks_by_id=obj_masks,
        obj_mask_refs=obj_mask_refs,
        hand_keypoints_21_world=hand_kp,
        hand_keypoints_21_world_pre_contact=hand_kp_pre,
        hands_valid=hands_valid,
        has_contact_span=bool(doc.get("has_contact_span", True)),
        track=str(doc.get("track") or "monocular_rgb"),
        baseline_reproj=doc.get("baseline_reproj") or {},
        cumulative_scale_by_oid=dict(doc.get("cumulative_scale_by_oid") or {}),
        confirmed_rigid_topology=dict(doc.get("confirmed_rigid_topology") or {}),
        locked_static_oids=list(doc.get("locked_static_oids") or ()),
        ops_log=list(doc.get("ops_log") or ()),
    )
    return state, doc


def summarize_state_for_prelude_agent(state: SceneEditState) -> dict[str, Any]:
    """Build compact white-box per-object geometry & pose summary for the Scene Prelude Agent."""
    import trimesh

    objects_summary: list[dict[str, Any]] = []
    for oi, oid in enumerate(state.object_ids):
        m = trimesh.load(str(state.object_meshes[oid]), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        v = np.asarray(m.vertices, dtype=np.float64)
        T0 = state.T_world_object[oi, 0]
        vw = (v @ T0[:3, :3].T) + T0[:3, 3][None, :]
        track_oi = state.T_world_object[oi]
        xy_disp = float(np.linalg.norm(track_oi[:, :2, 3] - T0[None, :2, 3], axis=-1).max())
        z_disp = float(np.abs(track_oi[:, 2, 3] - T0[2, 3]).max())
        parts_info = []
        for pspec in state.articulated_parts_by_parent.get(oid) or ():
            mech = pspec.get("mechanism") or {}
            parts_info.append(
                {
                    "part_id": pspec.get("id"),
                    "joint_type": mech.get("joint_type"),
                    "range": mech.get("range"),
                    "axis": mech.get("axis"),
                    "pos": mech.get("pos"),
                }
            )
        objects_summary.append(
            {
                "oid": oid,
                "mesh_source": state.object_mesh_sources.get(oid, "generated"),
                "cad_locked": state.object_mesh_sources.get(oid) == "supplied_cad_mesh",
                "mass_kg": round(float(state.object_masses_kg.get(oid, 0.0)), 4),
                "coacd_hull_count": len(state.object_coacd_hulls.get(oid) or ()),
                "local_bbox_min_m": [round(float(x), 4) for x in v.min(axis=0).tolist()],
                "local_bbox_max_m": [round(float(x), 4) for x in v.max(axis=0).tolist()],
                "world_t0_pos_m": [round(float(x), 4) for x in T0[:3, 3].tolist()],
                "world_t0_bbox_min_m": [round(float(x), 4) for x in vw.min(axis=0).tolist()],
                "world_t0_bbox_max_m": [round(float(x), 4) for x in vw.max(axis=0).tolist()],
                "max_clip_xy_disp_m": round(xy_disp, 4),
                "max_clip_abs_dz_m": round(z_disp, 4),
                "articulated_parts": parts_info,
                "can_restore_cached_articulation": oid in state.articulated_cache,
                "cumulative_scale": float(state.cumulative_scale_by_oid.get(oid, 1.0)),
                "locked_static": oid in state.locked_static_oids,
                "confirmed_rigid": state.confirmed_rigid_topology.get(oid),
            }
        )
    return {
        "track": state.track,
        "n_frames": int(state.T_world_object.shape[1]),
        "duration_s": round(float(state.timestamps_s[-1] - state.timestamps_s[0]), 4) if len(state.timestamps_s) >= 1 else 0.0,
        "objects": objects_summary,
        "ops_applied_so_far": len(state.ops_log),
    }


def build_scene_prelude_prompt(
    *,
    state_summary: Mapping[str, Any],
    verify_report: Mapping[str, Any],
    turn_idx: int,
    max_turns: int,
    history: Sequence[Mapping[str, Any]],
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> str:
    """Construct the structured user prompt for one Scene Prelude Agent turn."""
    compact_report = {
        "hard_passed": verify_report.get("hard_passed"),
        "hard_failures": verify_report.get("hard_failures"),
        "advisory_warnings": verify_report.get("advisory_warnings"),
        "t0_contacts": verify_report.get("t0_contacts"),
        "t0_settle": verify_report.get("t0_settle"),
        "traj_250hz": verify_report.get("traj_250hz"),
        "traj_gravity": verify_report.get("traj_gravity"),
        "passive_joint_mobility": verify_report.get("passive_joint_mobility"),
        "reproj_2d": verify_report.get("reproj_2d"),
        "structural_articulation_review": verify_report.get("structural_articulation_review"),
        "per_object_probes": verify_report.get("per_object_probes"),
        "cost_tuple": verify_report.get("cost_tuple"),
    }
    payload = {
        "turn": f"{turn_idx + 1}/{max_turns}",
        "policy_bounds": {
            "scale_ratio_bounds": list(policy.scene_ops_max_scale_ratio),
            "blender_bbox_ratio_bounds": list(policy.scene_ops_blender_bbox_ratio_bounds),
            "blender_max_faces": int(policy.scene_ops_blender_max_faces),
            "min_rel_reproj_coverage_ratio": float(policy.scene_verifier_min_rel_reproj_coverage_ratio),
        },
        "objects_summary": state_summary,
        "verification_report": compact_report,
        "recent_history": list(history[-6:]),
    }
    return (
        "Inspect the attached 3-panel scene comparison image and the exact verification report below.\n"
        "Choose ONE white-box repair action JSON to resolve the hard_failures cleanly.\n\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )


def parse_prelude_action(raw_text: str) -> dict[str, Any]:
    """Parse and validate a single Scene Prelude Agent JSON action."""
    doc = extract_json_object(raw_text)
    op = str(doc.get("op") or "").strip()
    if op not in ALLOWED_PRELUDE_OPS:
        raise ValueError(f"Unsupported Scene Prelude op {op!r}; expected one of {sorted(ALLOWED_PRELUDE_OPS)}")
    args = doc.get("args")
    if args is None:
        args = {}
    if not isinstance(args, Mapping):
        raise ValueError(f"Scene Prelude op {op!r} 'args' must be a JSON object")
    rationale = str(doc.get("rationale") or "").strip()
    return {"op": op, "args": dict(args), "rationale": rationale}


def execute_prelude_action(
    state: SceneEditState,
    action: Mapping[str, Any],
    *,
    deployment: Mapping[str, Any] | None,
    out_dir: str | Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
) -> tuple[SceneEditState, dict[str, Any], dict[str, Any] | None]:
    """Execute one validated Scene Prelude action and return ``(next_state, op_receipt, render_receipt)``."""
    op = str(action["op"])
    args = dict(action.get("args") or {})
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    if op == "settle_supported_objects":
        new_state, receipt = settle_supported_objects(
            state,
            object_ids=args.get("object_ids"),
            deployment=deployment,
            policy=policy,
        )
        return new_state, receipt, None

    if op == "adjust_object_transform":
        raw_scale = args.get("uniform_scale")
        new_state, receipt = adjust_object_transform(
            state,
            str(args["oid"]),
            dpos_m=args.get("dpos_m") if args.get("dpos_m") is not None else (0.0, 0.0, 0.0),
            drot_xyz_rad=args.get("drot_xyz_rad") if args.get("drot_xyz_rad") is not None else (0.0, 0.0, 0.0),
            uniform_scale=1.0 if raw_scale is None else raw_scale,
            frame_scope=str(args.get("frame_scope") or "all"),
            window_t_start_s=args.get("window_t_start_s"),
            window_t_end_s=args.get("window_t_end_s"),
            taper_s=args.get("taper_s"),
            deployment=deployment,
            out_dir=out_p,
            policy=policy,
        )
        return new_state, receipt, None

    if op == "set_object_articulation_mode":
        new_state, receipt = set_object_articulation_mode(
            state,
            str(args["oid"]),
            mode=str(args["mode"]),
            deployment=deployment,
            policy=policy,
        )
        return new_state, receipt, None

    if op == "drop_duplicate_object":
        new_state, receipt = drop_duplicate_object(
            state,
            str(args["oid"]),
            duplicate_of=str(args["duplicate_of"]),
            reason=str(args.get("reason") or action.get("rationale") or "duplicate_object"),
            policy=policy,
        )
        return new_state, receipt, None

    if op == "edit_or_split_mesh_with_blender":
        new_state, receipt = edit_or_split_mesh_with_blender(
            state,
            str(args["oid"]),
            mode=str(args.get("mode") or "edit"),
            bpy_script=str(args["bpy_script"]),
            part_id=args.get("part_id"),
            joint_spec=args.get("joint_spec"),
            reason=str(args.get("reason") or action.get("rationale") or "blender_mesh_repair"),
            deployment=deployment,
            out_dir=out_p,
            policy=policy,
            blender_bin=blender_bin,
        )
        return new_state, receipt, None

    if op == "lock_object_static":
        raw_sf = args.get("settle_first")
        if raw_sf is None:
            settle_first_v = True
        elif isinstance(raw_sf, bool):
            settle_first_v = raw_sf
        else:
            raise SceneOpError(f"settle_first must be a boolean or null, got {type(raw_sf).__name__}: {raw_sf!r}")
        new_state, receipt = lock_object_static(
            state,
            str(args["oid"]),
            anchor_frame=int(args.get("anchor_frame", 0)),
            settle_first=settle_first_v,
            deployment=deployment,
            policy=policy,
        )
        return new_state, receipt, None

    if op == "lock_object_rest_window":
        raw_sim = args.get("settle_in_mujoco")
        if raw_sim is None:
            settle_in_mj = True
        elif isinstance(raw_sim, bool):
            settle_in_mj = raw_sim
        else:
            raise SceneOpError(f"settle_in_mujoco must be a boolean or null, got {type(raw_sim).__name__}: {raw_sim!r}")
        raw_cid = args.get("carrier_id")
        if raw_cid is not None and not isinstance(raw_cid, str):
            raise SceneOpError(f"carrier_id must be a string or null, got {type(raw_cid).__name__}: {raw_cid!r}")
        new_state, receipt = lock_object_rest_window(
            state,
            str(args["oid"]),
            window_t_start_s=args["window_t_start_s"],
            window_t_end_s=args["window_t_end_s"],
            anchor_t_s=args.get("anchor_t_s"),
            dpos_m=args.get("dpos_m") if args.get("dpos_m") is not None else (0.0, 0.0, 0.0),
            taper_s=args.get("taper_s"),
            settle_in_mujoco=settle_in_mj,
            carrier_id=raw_cid,
            deployment=deployment,
            policy=policy,
        )
        return new_state, receipt, None

    if op == "confirm_rigid_topology":
        new_state, receipt = confirm_rigid_topology(
            state,
            str(args["oid"]),
            reason=str(args.get("reason") or action.get("rationale") or "visually_confirmed_rigid"),
        )
        return new_state, receipt, None

    if op == "render_scene_comparison":
        render_rec = render_scene_comparison(
            state,
            frame_idx=int(args.get("frame_idx", 0)),
            frame_indices=args.get("frame_indices"),
            out_dir=out_p,
            deployment=deployment,
            policy=policy,
        )
        return state, render_rec, render_rec

    if op == "abort_unfixable":
        return state, {"op": "abort_unfixable", "reason": str(args.get("reason") or "aborted")}, None

    raise SceneOpError(f"Unknown prelude op: {op!r}")


def _verify_state(
    state: SceneEditState,
    *,
    deployment: Mapping[str, Any] | None,
    output_dir: Path | None,
    policy: ReconPolicyConfig,
    scene_agent_cost: Mapping[str, Any] | None = None,
    scene_agent_unavailable_reason: str | None = None,
    cavity_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    return verify_pure_object_scene(
        object_ids=state.object_ids,
        object_meshes=state.object_meshes,
        T_world_object=state.T_world_object,
        deployment=deployment,
        output_dir=output_dir,
        object_coacd_hulls=state.object_coacd_hulls,
        object_masses_kg=state.object_masses_kg,
        articulated_parts_by_parent=state.articulated_parts_by_parent,
        child_coacd_hulls=state.child_coacd_hulls,
        passive_joint_names=state.passive_joint_names,
        passive_joint_positions=state.passive_joint_positions,
        timestamps_s=state.timestamps_s,
        hand_keypoints_21_world=state.hand_keypoints_21_world,
        hands_valid=state.hands_valid,
        obj_masks_by_id=state.obj_masks_by_id,
        T_world_camera=state.T_world_camera,
        K=state.K,
        baseline_reproj=state.baseline_reproj,
        has_contact_span=state.has_contact_span,
        ops_log=state.ops_log,
        scene_agent_cost=scene_agent_cost,
        scene_agent_unavailable_reason=scene_agent_unavailable_reason,
        confirmed_rigid_topology=state.confirmed_rigid_topology,
        cavity_cache_dir=cavity_cache_dir,
        policy=policy,
    )


def _cost_tuple_of(report: Mapping[str, Any]) -> tuple[float, ...]:
    ct = report.get("cost_tuple")
    if isinstance(ct, (list, tuple)) and ct:
        vals = tuple(float(x) for x in ct)
        if len(vals) == 5:
            # Normalize legacy 5-tuple (hard, t0_pen, settle, traj_pen, -min_rel_cov) to canonical 6-tuple
            return (vals[0], vals[1], vals[2], vals[3], 0.0, vals[4])
        return vals
    return (float(len(report.get("hard_failures") or ())), 999.0, 999.0, 999.0, 999.0, 0.0)


def _prelude_rank_key(report: Mapping[str, Any]) -> tuple[float, ...]:
    """Monotonic ranking key: hard_failures count -> unresolved structural review flags -> physics residuals."""
    ct = _cost_tuple_of(report)
    n_flagged = float(len(((report.get("structural_articulation_review") or {}).get("flagged_oids") or ())))
    return (ct[0], n_flagged, *ct[1:])


def _structural_review_needed(report: Mapping[str, Any]) -> bool:
    return bool(((report.get("structural_articulation_review") or {}).get("needed", False)))


def evaluate_prelude_step_acceptance(
    prev_report: Mapping[str, Any],
    cand_report: Mapping[str, Any],
    op_name: str,
) -> tuple[bool, str]:
    """Shared SSOT step acceptance/rollback policy used identically by scene_prelude_agent and scene_prelude_cli."""
    cand_failures = [str(f) for f in (cand_report.get("hard_failures") or ())]
    if any(f.startswith("reproj_2d_coverage_collapsed:") for f in cand_failures):
        return False, "rolled_back_reproj_collapse"

    # Structural topology ops may require a follow-up settle/transform turn; best_state/STAGE_F_BEST_CHECKPOINT
    # preserves the monotonic fallback floor so compound repairs are never prematurely rolled back.
    if str(op_name) in STRUCTURAL_PRELUDE_OPS:
        return True, "accepted"

    if bool(cand_report.get("hard_passed")):
        return True, "accepted"

    prev_failures = list(prev_report.get("hard_failures") or ())
    prev_cost = _cost_tuple_of(prev_report)
    cand_cost = _cost_tuple_of(cand_report)
    if len(cand_failures) > len(prev_failures) or (
        len(cand_failures) == len(prev_failures) and cand_cost > prev_cost
    ):
        return False, "rolled_back_worsened_state"
    return True, "accepted"


def run_scene_prelude_repair(
    state: SceneEditState,
    *,
    deployment: Mapping[str, Any] | None,
    out_dir: str | Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    vlm_config: Mapping[str, Any] | None = None,
    vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    deployment_path: str | Path | None = None,
    recon_meta: Mapping[str, Any] | None = None,
) -> tuple[SceneEditState, dict[str, Any]]:
    """Run Stage-F pure-object verification and on-demand white-box Scene Prelude Agent repair."""
    validate_scene_edit_state(state)
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    # Remove any stale Stage-F checkpoints from a prior run in this directory (preserving content-addressed .cavity_probe_cache)
    # so a clean turn-0 pass never reports a leftover checkpoint and restore-best never loads a prior run's state.
    for stale_name in (
        "STAGE_F_CHECKPOINT.json",
        "STAGE_F_CHECKPOINT.npz",
        "STAGE_F_BEST_CHECKPOINT.json",
        "STAGE_F_BEST_CHECKPOINT.npz",
        "STAGE_F_LAST_VERIFY.json",
    ):
        stale_p = out_p / stale_name
        if stale_p.is_file():
            try:
                stale_p.unlink()
            except OSError:
                pass
    started = time.monotonic()

    cur_state = state.clone()
    # Capture immutable initial 2D reprojection baseline BEFORE any edits
    if not cur_state.baseline_reproj and cur_state.obj_masks_by_id:
        cur_state.baseline_reproj = compute_reprojection_coverage(
            object_ids=cur_state.object_ids,
            object_meshes=cur_state.object_meshes,
            T_world_object=cur_state.T_world_object,
            obj_masks_by_id=cur_state.obj_masks_by_id,
            T_world_camera=cur_state.T_world_camera,
            K=cur_state.K,
            articulated_parts_by_parent=cur_state.articulated_parts_by_parent,
            passive_joint_names=cur_state.passive_joint_names,
            passive_joint_positions=cur_state.passive_joint_positions,
        )

    cost_ledger: dict[str, Any] = {
        "llm_turns": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "wall_s": 0.0,
        "ops_attempted": 0,
        "ops_accepted": 0,
        "ops_rolled_back": 0,
    }

    init_report = _verify_state(
        cur_state,
        deployment=deployment,
        output_dir=out_p,
        policy=policy,
        scene_agent_cost=cost_ledger,
    )
    init_needs_review = _structural_review_needed(init_report)
    if init_report["hard_passed"] and not init_needs_review:
        cost_ledger["wall_s"] = round(time.monotonic() - started, 3)
        init_report["scene_agent_cost"] = dict(cost_ledger)
        (out_p / "PHYSICS_VERIFICATION.json").write_text(
            json.dumps(init_report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return cur_state, init_report

    # Always save checkpoint when initial verify fails OR structural articulation review is needed
    # so local Mac Codex-subscription orchestration (scene_prelude_host.py) can attach remotely!
    save_scene_edit_checkpoint(cur_state, out_p, deployment_path=deployment_path, recon_meta=recon_meta)

    non_object_failures = {
        "zero_hand_object_contact_span",
        "non_finite_hand_keypoints",
        "empty_object_list",
        "nonfinite_object_poses",
        "nonfinite_passive_joint_positions",
    }
    if init_report["hard_failures"] and all(str(f) in non_object_failures for f in init_report["hard_failures"]):
        cost_ledger["wall_s"] = round(time.monotonic() - started, 3)
        init_report["scene_agent_cost"] = dict(cost_ledger)
        init_report["scene_agent_unavailable_reason"] = "only_non_object_failures_present"
        (out_p / "PHYSICS_VERIFICATION.json").write_text(
            json.dumps(init_report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return cur_state, init_report

    vcfg = dict(vlm_config or {})
    provider = normalize_provider(vcfg.get("provider"), fallback=DEFAULT_PROVIDER)
    model_id = str(vcfg.get("model") or "").strip()
    thinking = str(vcfg.get("thinking") or "medium").strip() or "medium"

    if not policy.scene_agent_enabled:
        unavail_reason: str | None = "scene_agent_disabled_by_policy"
        vlm_ready = False
    elif vlm_runner is not None:
        unavail_reason = None
        vlm_ready = True
    else:
        vlm_ready, _transport, unavail_reason = check_vlm_availability(
            provider=provider,
            bridge_path=vcfg.get("bridge_path"),
            node_bin=vcfg.get("node_bin"),
            credential_path=vcfg.get("credential_path"),
            auth_path=vcfg.get("auth_path"),
            base_url=vcfg.get("base_url"),
            env_overrides=vcfg.get("env_overrides"),
        )
        if vlm_ready and not model_id:
            vlm_ready = False
            unavail_reason = "scene_agent_model_not_configured"

    # Deterministic fallback when VLM is disabled/unavailable:
    # - If physics already passed (only structural review advisory), keep state untouched & preserve checkpoint.
    # - Otherwise try 1 clean environment settle pass!
    if not vlm_ready:
        best_state = cur_state
        best_report = init_report
        if not init_report["hard_passed"]:
            try:
                settled_state, _ = settle_supported_objects(cur_state, deployment=deployment, policy=policy)
                settled_report = _verify_state(
                    settled_state,
                    deployment=deployment,
                    output_dir=None,
                    policy=policy,
                    scene_agent_cost=cost_ledger,
                    scene_agent_unavailable_reason=unavail_reason,
                )
                if _prelude_rank_key(settled_report) < _prelude_rank_key(best_report):
                    best_state = settled_state
                    best_report = settled_report
                    cost_ledger["ops_attempted"] += 1
                    cost_ledger["ops_accepted"] += 1
            except SceneOpError:
                pass
        cost_ledger["wall_s"] = round(time.monotonic() - started, 3)
        final_report = copy.deepcopy(best_report)
        final_report["ops_log"] = list(best_state.ops_log)
        final_report["scene_agent_cost"] = dict(cost_ledger)
        final_report["scene_agent_unavailable_reason"] = unavail_reason
        write_physics_verification_report(out_p, final_report)
        save_scene_edit_checkpoint(best_state, out_p, deployment_path=deployment_path, recon_meta=recon_meta)
        return best_state, final_report

    def _render_comparison_for_state(st: SceneEditState, rep: Mapping[str, Any]) -> dict[str, Any]:
        use_multi = _structural_review_needed(rep) or any(
            str(f).startswith(
                (
                    "traj_250hz_",
                    "unexplained_levitation:",
                    "unforced_rest_drift:",
                    "unsettled_rest_plateau:",
                    "passive_joint_mobility_blocked:",
                )
            )
            for f in (rep.get("hard_failures") or ())
        )
        if use_multi and int(st.T_world_object.shape[1]) >= 2:
            return render_scene_comparison(
                st,
                frame_indices=select_structural_comparison_frames(st),
                out_dir=out_p,
                deployment=deployment,
                policy=policy,
            )
        return render_scene_comparison(st, frame_idx=0, out_dir=out_p, deployment=deployment, policy=policy)

    # Interactive VLM repair loop (bounded by policy.scene_agent_max_turns)
    max_turns = max(1, int(policy.scene_agent_max_turns))
    cur_report = init_report
    best_state = cur_state.clone()
    best_report = copy.deepcopy(init_report)
    render_rec = _render_comparison_for_state(cur_state, cur_report)
    latest_img_path = render_rec["image_path"]
    seen_sigs: set[str] = set()
    history: list[dict[str, Any]] = []

    for turn_idx in range(max_turns):
        summary = summarize_state_for_prelude_agent(cur_state)
        user_prompt = build_scene_prelude_prompt(
            state_summary=summary,
            verify_report=cur_report,
            turn_idx=turn_idx,
            max_turns=max_turns,
            history=history,
            policy=policy,
        )
        req: dict[str, Any] = {
            "provider": provider,
            "model": model_id or ("gpt-6.3-astra" if provider == "openai-codex" else "gpt-5.4"),
            "thinking": thinking,
            "system_prompt": SCENE_PRELUDE_SYSTEM_PROMPT,
            "user_text": user_prompt,
            "images": [{"path": latest_img_path}],
        }
        cred = resolve_codex_credential_path(provider, vcfg.get("credential_path"))
        if cred:
            req["credential_path"] = cred
        for opt_k in ("auth_path", "models_path", "base_url", "api"):
            if vcfg.get(opt_k):
                req[opt_k] = vcfg[opt_k]

        try:
            raw_res = (
                vlm_runner(req)
                if vlm_runner is not None
                else invoke_vlm_request(
                    req,
                    bridge_path=vcfg.get("bridge_path"),
                    node_bin=vcfg.get("node_bin"),
                    timeout_s=float(vcfg.get("timeout_s") or 180.0),
                    env_overrides=vcfg.get("env_overrides"),
                )
            )
        except Exception as exc:
            history.append({"turn": turn_idx + 1, "error": f"vlm_call_failed:{exc}"})
            break

        cost_ledger["llm_turns"] += 1
        usage = raw_res.get("usage") if isinstance(raw_res.get("usage"), Mapping) else {}
        cost_ledger["input_tokens"] += int(usage.get("input", 0) or 0)
        cost_ledger["output_tokens"] += int(usage.get("output", 0) or 0)
        cost_ledger["total_tokens"] += int(usage.get("totalTokens", 0) or 0)

        try:
            action = parse_prelude_action(str(raw_res.get("text") or ""))
        except Exception as exc:
            history.append({"turn": turn_idx + 1, "error": f"invalid_action_json:{exc}"})
            continue

        if action["op"] == "abort_unfixable":
            history.append({"turn": turn_idx + 1, "op": "abort_unfixable", "rationale": action["rationale"]})
            break

        sig = _canonical_op_signature(action["op"], action["args"])
        if sig in seen_sigs and action["op"] != "render_scene_comparison":
            history.append(
                {
                    "turn": turn_idx + 1,
                    "op": action["op"],
                    "status": "rejected_duplicate_action",
                    "note": "Identical (op, args) already attempted; choose a different repair.",
                }
            )
            continue
        seen_sigs.add(sig)
        cost_ledger["ops_attempted"] += 1

        try:
            cand_state, op_rec, opt_render = execute_prelude_action(
                cur_state,
                action,
                deployment=deployment,
                out_dir=out_p,
                policy=policy,
                blender_bin=blender_bin,
            )
        except Exception as exc:
            cost_ledger["ops_rolled_back"] += 1
            history.append(
                {
                    "turn": turn_idx + 1,
                    "op": action["op"],
                    "status": "op_error_rolled_back",
                    "error": str(exc)[:400],
                }
            )
            continue

        if opt_render is not None:
            latest_img_path = opt_render["image_path"]
            cost_ledger["ops_accepted"] += 1
            history.append({"turn": turn_idx + 1, "op": action["op"], "status": "rendered", "frame_idx": opt_render["frame_idx"]})
            continue

        cand_report = _verify_state(
            cand_state,
            deployment=deployment,
            output_dir=None,
            policy=policy,
            scene_agent_cost=cost_ledger,
            cavity_cache_dir=out_p / ".cavity_probe_cache",
        )
        accepted, reason_tag = evaluate_prelude_step_acceptance(cur_report, cand_report, action["op"])
        if not accepted:
            cost_ledger["ops_rolled_back"] += 1
            history.append(
                {
                    "turn": turn_idx + 1,
                    "op": action["op"],
                    "status": reason_tag,
                    "hard_failures": cand_report["hard_failures"],
                    "cost_tuple": cand_report["cost_tuple"],
                }
            )
            continue

        # Accept step & update best_state when strictly better (or completely clean)
        cur_state = cand_state
        cur_report = cand_report
        seen_sigs.clear()
        seen_sigs.add(sig)
        cost_ledger["ops_accepted"] += 1
        cand_needs_review = _structural_review_needed(cand_report)
        if _prelude_rank_key(cand_report) < _prelude_rank_key(best_report) or (
            cand_report["hard_passed"] and not cand_needs_review
        ):
            best_state = cand_state.clone()
            best_report = copy.deepcopy(cand_report)

        history.append(
            {
                "turn": turn_idx + 1,
                "op": action["op"],
                "status": "accepted",
                "hard_passed": cand_report["hard_passed"],
                "structural_review_needed": cand_needs_review,
                "hard_failures": cand_report["hard_failures"],
                "cost_tuple": cand_report["cost_tuple"],
            }
        )
        save_scene_edit_checkpoint(best_state, out_p, deployment_path=deployment_path, recon_meta=recon_meta)

        if cand_report["hard_passed"] and not cand_needs_review:
            break

        render_rec = _render_comparison_for_state(cur_state, cur_report)
        latest_img_path = render_rec["image_path"]

    cost_ledger["wall_s"] = round(time.monotonic() - started, 3)
    final_report = copy.deepcopy(best_report)
    final_report["ops_log"] = list(best_state.ops_log)
    final_report["scene_agent_cost"] = dict(cost_ledger)
    write_physics_verification_report(out_p, final_report)
    save_scene_edit_checkpoint(best_state, out_p, deployment_path=deployment_path, recon_meta=recon_meta)
    return best_state, final_report


__all__ = [
    "ALLOWED_PRELUDE_OPS",
    "SCENE_PRELUDE_CHECKPOINT_SCHEMA",
    "SCENE_PRELUDE_SYSTEM_PROMPT",
    "STRUCTURAL_PRELUDE_OPS",
    "build_scene_prelude_prompt",
    "compute_scene_state_verify_digest",
    "evaluate_prelude_step_acceptance",
    "execute_prelude_action",
    "load_scene_edit_checkpoint",
    "parse_prelude_action",
    "run_scene_prelude_repair",
    "save_scene_edit_checkpoint",
    "summarize_state_for_prelude_agent",
    "write_physics_verification_report",
]
