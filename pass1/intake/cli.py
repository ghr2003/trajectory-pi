"""Unified thin CLI facade for Pass-1 three-track intake, routing, reconstruction, and Pass-2 handoff.

Usage:
  python -m pass1.intake --input <video.mp4 | rgbd_dir | mocap_clip_dir> \
      --deployment <DEPLOYMENT.json> --out <OUT_DIR> \
      [--track auto|mocap|rgbd|monocular_rgb] [--meshes <dir_or_json>] \
      [--camera <camera.json>] [--machine <MACHINE.json>] [--force-pass2] [--dry-run]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import core  # noqa: F401
import pass1  # noqa: F401
from pass1.frontend.contracts import read as read_json, write as write_json
from pass1.intake.canonical_exporter import (
    build_semantic_spec_and_state_from_frontend,
    export_canonical_frontend_from_recon,
)
from pass1.intake.inspect import MESH_SUFFIXES, inspect_input
from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    ReconPolicyConfig,
    resolve_physics_gate_params_from_deployment,
)
from pass1.intake.router import (
    INTAKE_RECEIPT_SCHEMA,
    HandoffDecision,
    TrackDecision,
    evaluate_pass2_handoff,
    resolve_pass1_track,
)


def _validate_object_prompts(
    raw_prompts: Any,
    *,
    source: str = "object_prompts",
) -> list[dict[str, Any]]:
    """Fail-closed validation for open-vocabulary object prompts (CLI --prompts-json and API)."""
    if isinstance(raw_prompts, Mapping):
        if "objects" not in raw_prompts:
            raise ValueError(
                f"{source}: mapping payload must contain an 'objects' list key, got keys {sorted(raw_prompts.keys())}"
            )
        items = raw_prompts["objects"]
    else:
        items = raw_prompts
    if not isinstance(items, (list, tuple)) or isinstance(items, (str, bytes)):
        raise ValueError(f"{source}: expected a JSON list of prompt dicts, got {type(items).__name__}")
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{source}[{idx}]: expected object prompt mapping, got {type(item).__name__}")
        eid = item.get("entity_id")
        desc = item.get("description")
        if not (isinstance(eid, str) and eid.strip()) and not (isinstance(desc, str) and desc.strip()):
            raise ValueError(f"{source}[{idx}]: prompt requires non-empty string 'entity_id' or 'description'")
        validated.append(dict(item))
    if not validated:
        raise ValueError(f"{source}: must contain at least one object prompt")
    return validated


def _validate_hand_sides(hand_sides: Sequence[str] | None) -> list[str] | None:
    """Fail-closed validation for participating hand sides (non-empty unique subset of {'left', 'right'})."""
    if hand_sides is None:
        return None
    if isinstance(hand_sides, (str, bytes)) or not isinstance(hand_sides, Sequence):
        raise ValueError(f"hand_sides must be a sequence of 'left'/'right', got {type(hand_sides).__name__}")
    norm = [str(s).strip().lower() for s in hand_sides]
    if not norm or any(not s for s in norm):
        raise ValueError(f"hand_sides must be non-empty without blank tokens, got {list(hand_sides)!r}")
    invalid = [s for s in norm if s not in ("left", "right")]
    if invalid:
        raise ValueError(f"Invalid hand_sides {invalid!r}; allowed values are 'left' and 'right'")
    if len(set(norm)) != len(norm):
        raise ValueError(f"Duplicate entries in hand_sides: {norm!r}")
    return norm


def _resolve_profiles_from_deployment(
    dep_doc: Mapping[str, Any] | None,
    physics_contact_profile: str | None,
    retarget_constraints_profile: str | None,
) -> tuple[str | None, str | None]:
    """Resolve optional Stage-3/4 hardware profiles ONLY from DEPLOYMENT.json hardware_twin_profile (never hardcoded!)."""
    backend = dep_doc.get("backend") if isinstance(dep_doc, Mapping) and isinstance(dep_doc.get("backend"), Mapping) else {}
    sa = backend.get("scene_adapter") if isinstance(backend.get("scene_adapter"), Mapping) else {}
    htp = sa.get("hardware_twin_profile") if isinstance(sa.get("hardware_twin_profile"), Mapping) else {}
    eff_phys = physics_contact_profile
    if eff_phys is None:
        raw_p = htp.get("physics_contact_profile")
        if isinstance(raw_p, str) and raw_p.strip():
            eff_phys = raw_p.strip()
    eff_ret = retarget_constraints_profile
    if eff_ret is None:
        raw_r = htp.get("retarget_constraints_profile")
        if isinstance(raw_r, str) and raw_r.strip():
            eff_ret = raw_r.strip()
    return eff_phys, eff_ret


def run_intake(
    *,
    input_path: str | Path,
    deployment_path: str | Path,
    out_dir: str | Path,
    requested_track: str = "auto",
    meshes: str | Path | Mapping[str, Any] | None = None,
    camera_meta: str | Path | Mapping[str, Any] | None = None,
    support_height_m: float | None = None,
    machine_path: str | Path | None = None,
    articulated_mechanisms: str | list[dict[str, Any]] | None = None,
    object_prompts: Sequence[Mapping[str, Any]] | None = None,
    hand_sides: Sequence[str] | None = None,
    max_frames: int | None = None,
    stage3_mode: str | None = None,
    allow_hand_draft_diagnostics: bool | None = None,
    physics_contact_profile: str | None = None,
    retarget_constraints_profile: str | None = None,
    force_pass2: bool = False,
    skip_pass2_freeze: bool = False,
    dry_run: bool = False,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    vlm_config: Mapping[str, Any] | None = None,
    stop_after_stage_b: bool = False,
    resume_from_stage_c: bool = False,
    best_frames_json: str | Path | Mapping[str, Any] | None = None,
    stop_after_stage_c: bool = False,
    resume_from_stage_d: bool = False,
    asset_audit_json: str | Path | Mapping[str, Any] | None = None,
    defer_finalize_on_structural_review: bool = False,
) -> dict[str, Any]:
    """Execute Level-1 routing, selected Pass-1 track, Level-2 physical gate, and optional Pass-2 freeze."""
    started = time.monotonic()
    if stop_after_stage_b and stop_after_stage_c:
        raise ValueError("--stop-after-stage-b and --stop-after-stage-c are mutually exclusive")
    if resume_from_stage_c and resume_from_stage_d:
        raise ValueError("--resume-from-stage-c and --resume-from-stage-d are mutually exclusive")
    if stop_after_stage_b and (resume_from_stage_c or resume_from_stage_d):
        raise ValueError("--stop-after-stage-b and --resume-from-stage-c/--resume-from-stage-d are mutually exclusive")
    if stop_after_stage_c and resume_from_stage_d:
        raise ValueError("--stop-after-stage-c and --resume-from-stage-d are mutually exclusive")
    if stop_after_stage_b and (best_frames_json is not None or asset_audit_json is not None):
        raise ValueError("--best-frames-json / --asset-audit-json cannot be combined with --stop-after-stage-b")
    if stop_after_stage_c and asset_audit_json is not None:
        raise ValueError("--asset-audit-json cannot be combined with --stop-after-stage-c")
    if resume_from_stage_d and best_frames_json is not None:
        raise ValueError("--best-frames-json cannot be combined with --resume-from-stage-d")
    if stage3_mode is not None:
        from pass1.bimanual_reference import VALID_STAGE3_MODES

        if stage3_mode not in VALID_STAGE3_MODES:
            raise ValueError(f"Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}")
        if allow_hand_draft_diagnostics is True and stage3_mode != "geometric_init_v1":
            raise ValueError(
                "allow_hand_draft_diagnostics=True is only permitted when stage3_mode=='geometric_init_v1'"
            )
    validated_prompts = (
        _validate_object_prompts(object_prompts, source="object_prompts") if object_prompts is not None else None
    )
    validated_hand_sides = _validate_hand_sides(hand_sides)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    dep_p = Path(deployment_path).resolve()
    dep_doc = read_json(dep_p) if dep_p.is_file() else {}
    phys_params = resolve_physics_gate_params_from_deployment(dep_doc)
    eff_phys_profile, eff_retarget_profile = _resolve_profiles_from_deployment(
        dep_doc, physics_contact_profile, retarget_constraints_profile
    )

    # 1. Level-1 lightweight zero-inference capability inspection + deterministic routing
    caps = inspect_input(
        input_path,
        meshes=meshes,
        camera_meta=camera_meta,
        support_height_m=support_height_m,
    )
    track_decision: TrackDecision = resolve_pass1_track(caps, requested_track=requested_track)
    # Fail-fast upfront validation of track-default stage3_mode and Stage-B/C pause/resume flags (before dry_run or GPU recon).
    if track_decision.track == "mocap" and (
        stop_after_stage_b
        or resume_from_stage_c
        or best_frames_json is not None
        or stop_after_stage_c
        or resume_from_stage_d
        or asset_audit_json is not None
    ):
        raise ValueError(
            "--stop-after-stage-b/--stop-after-stage-c/--resume-from-stage-c/--resume-from-stage-d/"
            "--best-frames-json/--asset-audit-json apply only to rgbd/monocular_rgb tracks"
        )
    if allow_hand_draft_diagnostics is True and stage3_mode is None and track_decision.track == "mocap":
        raise ValueError(
            "allow_hand_draft_diagnostics=True is only permitted when stage3_mode=='geometric_init_v1' "
            "(mocap track defaults to 'privileged_rehearsal'; pass stage3_mode='geometric_init_v1' explicitly)"
        )

    receipt: dict[str, Any] = {
        "schema": INTAKE_RECEIPT_SCHEMA,
        "status": "dry_run" if dry_run else "running",
        "capabilities": caps.to_dict(),
        "track_decision": track_decision.to_dict(),
        "physics_gate_params": phys_params.to_dict(),
        "resolved_profiles": {
            "physics_contact_profile": eff_phys_profile,
            "retarget_constraints_profile": eff_retarget_profile,
        },
        "policy": policy.to_dict(),
        "handoff_decision": None,
        "outputs": {},
        "elapsed_s": 0.0,
    }
    receipt_path = out / "INTAKE_ROUTING_RECEIPT.json"

    if dry_run:
        receipt["elapsed_s"] = round(time.monotonic() - started, 3)
        write_json(receipt_path, receipt)
        return receipt

    # 2. Dispatch to selected track
    if track_decision.track == "mocap":
        from pass1.tools.prepare_mocap_pass1 import prepare_mocap_pass1

        def _normalize_mocap_mesh_to_obj(src_path: Path, stem: str) -> str:
            if src_path.suffix.lower() == ".obj":
                return str(src_path)
            import trimesh

            norm_dir = out / "mocap_supplied_meshes"
            norm_dir.mkdir(parents=True, exist_ok=True)
            dst_obj = norm_dir / f"{stem}.obj"
            mesh = trimesh.load(str(src_path), force="mesh", process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
            mesh.export(str(dst_obj))
            return str(dst_obj)

        obj_meshes_arg = None
        if isinstance(meshes, Mapping):
            obj_meshes_arg = {
                str(k): _normalize_mocap_mesh_to_obj(Path(v).resolve(), str(k))
                for k, v in meshes.items()
            }
        elif meshes is not None:
            mp = Path(meshes).resolve()
            if mp.is_file() and mp.suffix.lower() == ".json":
                raw_map = read_json(mp)
                obj_meshes_arg = {
                    str(k): _normalize_mocap_mesh_to_obj(Path(v).resolve(), str(k))
                    for k, v in raw_map.items()
                }
            elif mp.is_file() and mp.suffix.lower() in MESH_SUFFIXES:
                obj_meshes_arg = {mp.stem: _normalize_mocap_mesh_to_obj(mp, mp.stem)}
            elif mp.is_dir():
                obj_meshes_arg = {
                    f.stem: _normalize_mocap_mesh_to_obj(f.resolve(), f.stem)
                    for f in sorted(mp.iterdir())
                    if f.is_file() and f.suffix.lower() in MESH_SUFFIXES
                }

        eff_mocap_s3 = stage3_mode or "privileged_rehearsal"
        eff_mocap_allow_diag = (
            bool(allow_hand_draft_diagnostics)
            if allow_hand_draft_diagnostics is not None
            else (eff_mocap_s3 == "geometric_init_v1")
        )
        if eff_mocap_allow_diag and eff_mocap_s3 != "geometric_init_v1":
            raise ValueError("allow_hand_draft_diagnostics=True is only permitted when stage3_mode=='geometric_init_v1'")
        eff_artic_arg = articulated_mechanisms if articulated_mechanisms is not None else "auto"

        mocap_dir = out / "mocap_pass1"
        mocap_out = prepare_mocap_pass1(
            input_path,
            dep_p,
            mocap_dir,
            object_meshes=obj_meshes_arg,
            articulated_mechanisms=eff_artic_arg,
            support_height_m=support_height_m,
            stage3_mode=eff_mocap_s3,
            physics_contact_profile=eff_phys_profile,
            retarget_constraints_profile=eff_retarget_profile,
            allow_hand_draft_diagnostics=eff_mocap_allow_diag,
            machine_path=Path(machine_path).resolve() if machine_path else None,
            skip_pass2_freeze=bool(skip_pass2_freeze or machine_path is None),
        )
        mocap_failed = mocap_out.get("status") == "grounding_failed"
        mocap_phys_receipt = (
            {
                "hard_passed": False,
                "hard_failures": [str(mocap_out.get("reason") or "mocap_stage3_grounding_failed")],
                "has_contact_span": True,
            }
            if mocap_failed
            else None
        )
        handoff = evaluate_pass2_handoff(
            track="mocap",
            physics_receipt=mocap_phys_receipt,
            free_replay_result=None,
            force_pass2=force_pass2,
            policy=policy,
        )
        receipt["handoff_decision"] = handoff.to_dict()
        receipt["outputs"] = mocap_out
        receipt["status"] = "grounding_failed" if mocap_failed else "complete"
        receipt["elapsed_s"] = round(time.monotonic() - started, 3)
        write_json(receipt_path, receipt)
        return receipt

    # Track 2 (rgbd) or Track 3 (monocular_rgb): run modular pass1.recon 6-stage pipeline
    from pass1.recon.pipeline import run_reconstruction

    recon_dir = out / "recon"
    recon_bundle = run_reconstruction(
        capabilities=caps,
        track_decision=track_decision,
        deployment=dep_doc,
        out_dir=recon_dir,
        supplied_meshes=meshes,
        object_prompts=validated_prompts,
        hand_sides=validated_hand_sides,
        support_height_m=support_height_m,
        max_frames=max_frames,
        policy=policy,
        blender_bin=blender_bin,
        vlm_config=vlm_config,
        deployment_path=dep_p,
        stop_after_stage_b=stop_after_stage_b,
        resume_from_stage_c=resume_from_stage_c,
        best_frames_json=best_frames_json,
        stop_after_stage_c=stop_after_stage_c,
        resume_from_stage_d=resume_from_stage_d,
        asset_audit_json=asset_audit_json,
    )
    receipt["outputs"]["recon_dir"] = str(recon_dir)
    if stop_after_stage_b or recon_bundle.get("status") == "stopped_after_stage_b":
        receipt["status"] = "stopped_after_stage_b"
        receipt["outputs"]["scene_geometry_json"] = recon_bundle.get("scene_geometry_json")
        receipt["outputs"]["object_discovery_json"] = recon_bundle.get("object_discovery_json")
        receipt["outputs"]["frame_selector_manifest"] = recon_bundle.get("frame_selector_manifest")
        receipt["outputs"]["stage_timings_s"] = recon_bundle.get("stage_timings_s")
        receipt["elapsed_s"] = round(time.monotonic() - started, 3)
        write_json(receipt_path, receipt)
        return receipt
    if stop_after_stage_c or recon_bundle.get("status") == "stopped_after_stage_c":
        receipt["status"] = "stopped_after_stage_c"
        receipt["outputs"]["scene_geometry_json"] = recon_bundle.get("scene_geometry_json")
        receipt["outputs"]["object_discovery_json"] = recon_bundle.get("object_discovery_json")
        receipt["outputs"]["built_assets_json"] = recon_bundle.get("built_assets_json")
        receipt["outputs"]["asset_audit_manifest"] = recon_bundle.get("asset_audit_manifest")
        receipt["outputs"]["stage_timings_s"] = recon_bundle.get("stage_timings_s")
        receipt["elapsed_s"] = round(time.monotonic() - started, 3)
        write_json(receipt_path, receipt)
        return receipt
    if recon_bundle.get("stage_f_checkpoint"):
        receipt["outputs"]["stage_f_checkpoint"] = recon_bundle["stage_f_checkpoint"]
    phys_ver = recon_bundle.get("physics_verification") if isinstance(recon_bundle.get("physics_verification"), Mapping) else {}
    struct_rev_needed = bool(
        (phys_ver.get("structural_articulation_review") or {}).get("needed", False)
        if isinstance(phys_ver.get("structural_articulation_review"), Mapping)
        else False
    )
    if defer_finalize_on_structural_review and struct_rev_needed and recon_bundle.get("stage_f_checkpoint"):
        handoff: HandoffDecision = evaluate_pass2_handoff(
            track=track_decision.track,
            physics_receipt=phys_ver,
            free_replay_result=None,
            force_pass2=force_pass2,
            policy=policy,
        )
        receipt["handoff_decision"] = handoff.to_dict()
        receipt["outputs"]["physics_verification"] = phys_ver
        receipt["outputs"]["stage_timings_s"] = recon_bundle.get("stage_timings_s")
        receipt["status"] = "rejected_pre_pass2" if handoff.route == "rejected_pre_pass2" else "awaiting_scene_prelude"
        receipt["elapsed_s"] = round(time.monotonic() - started, 3)
        write_json(receipt_path, receipt)
        return receipt
    return finalize_verified_recon_bundle(
        recon_bundle=recon_bundle,
        track_decision=track_decision,
        deployment_path=dep_p,
        out_dir=out,
        machine_path=machine_path,
        stage3_mode=stage3_mode,
        allow_hand_draft_diagnostics=allow_hand_draft_diagnostics,
        physics_contact_profile=eff_phys_profile,
        retarget_constraints_profile=eff_retarget_profile,
        force_pass2=force_pass2,
        skip_pass2_freeze=skip_pass2_freeze,
        policy=policy,
        receipt=receipt,
        started=started,
    )


def finalize_verified_recon_bundle(
    *,
    recon_bundle: Mapping[str, Any],
    track_decision: TrackDecision,
    deployment_path: str | Path,
    out_dir: str | Path,
    machine_path: str | Path | None = None,
    stage3_mode: str | None = None,
    allow_hand_draft_diagnostics: bool | None = None,
    physics_contact_profile: str | None = None,
    retarget_constraints_profile: str | None = None,
    force_pass2: bool = False,
    skip_pass2_freeze: bool = False,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    receipt: dict[str, Any] | None = None,
    started: float | None = None,
) -> dict[str, Any]:
    """Run Level-2 handoff gate -> canonical Stage-1 export -> Stage 2 -> Stage 3 -> optional Stage-4 freeze."""
    t_start = time.monotonic() if started is None else float(started)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dep_p = Path(deployment_path).resolve()
    dep_doc = read_json(dep_p) if dep_p.is_file() else {}
    eff_phys_profile, eff_retarget_profile = _resolve_profiles_from_deployment(
        dep_doc, physics_contact_profile, retarget_constraints_profile
    )
    receipt_path = out / "INTAKE_ROUTING_RECEIPT.json"
    if receipt is None:
        phys_params = resolve_physics_gate_params_from_deployment(dep_doc)
        receipt = {
            "schema": INTAKE_RECEIPT_SCHEMA,
            "status": "running",
            "track_decision": track_decision.to_dict(),
            "physics_gate_params": phys_params.to_dict(),
            "resolved_profiles": {
                "physics_contact_profile": eff_phys_profile,
                "retarget_constraints_profile": eff_retarget_profile,
            },
            "policy": policy.to_dict(),
            "handoff_decision": None,
            "outputs": {},
            "elapsed_s": 0.0,
        }

    handoff: HandoffDecision = evaluate_pass2_handoff(
        track=track_decision.track,
        physics_receipt=recon_bundle.get("physics_verification"),
        free_replay_result=None,
        force_pass2=force_pass2,
        policy=policy,
    )
    receipt["handoff_decision"] = handoff.to_dict()
    receipt["outputs"]["physics_verification"] = recon_bundle.get("physics_verification")
    receipt["outputs"]["stage_timings_s"] = recon_bundle.get("stage_timings_s")

    if handoff.route == "rejected_pre_pass2":
        receipt["status"] = "rejected_pre_pass2"
        receipt["elapsed_s"] = round(time.monotonic() - t_start, 3)
        write_json(receipt_path, receipt)
        return receipt

    # Clear derived Stage-1..4 output dirs before exporting so re-runs (--resume-from-stage-c)
    # and Phase-4 Scene Prelude finalize calls are strictly idempotent without hitting immutable
    # hardlink/directory FileExistsError on frontend/joint/bank or run/PLAN.json.
    for derived_sub in ("frontend", "authoring", "run", "draft", "pass2_bridge"):
        sub_p = out / derived_sub
        if sub_p.is_symlink() or sub_p.is_file():
            sub_p.unlink()
        elif sub_p.is_dir():
            shutil.rmtree(sub_p)

    # Re-synchronize non-mocap hands against final Stage-F verified objects (single SSOT exit gate)
    # so any Stage-F object translations/settling/Blender edits never leave hands stranded at stale Stage-E poses.
    recon_bundle = dict(recon_bundle)
    if track_decision.track != "mocap":
        from pass1.recon.hand_contact_aligner import sync_hands_to_final_recon_scene

        hand_sync_rec = sync_hands_to_final_recon_scene(
            recon_bundle,
            track=track_decision.track,
            policy=policy,
        )
        receipt["outputs"]["hand_final_sync"] = hand_sync_rec

    # 3. Export canonical Stage-1 FRONTEND_MANIFEST.json (provenance-honest + anti-forgery checked)
    frontend_dir = out / "frontend"
    fe_res = export_canonical_frontend_from_recon(
        recon_bundle=recon_bundle,
        track_decision=track_decision,
        deployment_path=dep_p,
        output_dir=frontend_dir,
    )
    receipt["outputs"]["frontend"] = {
        "frontend_dir": fe_res["frontend_dir"],
        "frontend_manifest": fe_res["frontend_manifest"],
        "hints": fe_res["hints"],
    }

    # 4. Deterministic Stage-2 semantic spec + Stage-3 grounding & publish
    stage2_dir = out / "authoring"
    s2_res = build_semantic_spec_and_state_from_frontend(
        fe_res["frontend_manifest"],
        dep_p,
        stage2_dir,
    )
    receipt["outputs"]["stage2"] = s2_res

    from pass1 import semantic_pass1

    eff_stage3_mode = stage3_mode or handoff.stage3_mode or "geometric_init_v1"
    eff_allow_diag = (
        bool(allow_hand_draft_diagnostics)
        if allow_hand_draft_diagnostics is not None
        else (eff_stage3_mode == "geometric_init_v1")
    )
    if eff_allow_diag and eff_stage3_mode != "geometric_init_v1":
        raise ValueError("allow_hand_draft_diagnostics=True is only permitted when stage3_mode=='geometric_init_v1'")

    fm_path = Path(fe_res["frontend_manifest"]).resolve()
    hints_path = Path(fe_res["hints"]).resolve()
    semantic_path = Path(s2_res["semantic_path"]).resolve()
    state_path = Path(s2_res["state_path"]).resolve()

    run_dir = out / "run"
    draft_dir = out / "draft"
    cache_dir = out / "model_cache"
    draft_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    init_doc = semantic_pass1.initialize(fm_path, dep_p, run_dir)
    bound_files = init_doc["inputs"]
    ground_kwargs: dict[str, Any] = {
        "stage3_mode": eff_stage3_mode,
        "allow_hand_draft_diagnostics": eff_allow_diag,
        "enable_collision_fidelity_escalation": bool(policy.stage_f_coacd_escalation_enabled),
    }
    if eff_phys_profile is not None:
        ground_kwargs["physics_contact_profile"] = eff_phys_profile
    if eff_retarget_profile is not None:
        ground_kwargs["retarget_constraints_profile"] = eff_retarget_profile
    grounding = semantic_pass1.ground(
        fm_path,
        dep_p,
        hints_path,
        semantic_path,
        state_path,
        draft_dir,
        cache_dir,
        **ground_kwargs,
    )
    if not bool(grounding.get("hard_gate_passed", False)) or grounding.get("status") != "preview_ready":
        receipt["outputs"]["stage3"] = {
            "run_dir": str(run_dir),
            "draft_dir": str(draft_dir),
            "stage3_mode": eff_stage3_mode,
            "allow_hand_draft_diagnostics": eff_allow_diag,
            "grounding_status": grounding.get("status"),
            "hard_gate_passed": bool(grounding.get("hard_gate_passed", False)),
            "reason": grounding.get("reason") or "Stage 3 grounding hard gate failed",
        }
        receipt["status"] = "grounding_failed"
        receipt["elapsed_s"] = round(time.monotonic() - t_start, 3)
        write_json(receipt_path, receipt)
        return receipt

    pub_res = semantic_pass1.publish(
        run_dir,
        bound_files,
        draft_dir,
        s2_res["semantic_sha256"],
        s2_res["state_ref"],
        stage3_mode=eff_stage3_mode,
    )
    req_rec = pub_res["trajectory_request"]
    request_path = Path(req_rec["path"] if isinstance(req_rec, Mapping) else req_rec).resolve()
    receipt["outputs"]["stage3"] = {
        "run_dir": str(run_dir),
        "draft_dir": str(draft_dir),
        "stage3_mode": eff_stage3_mode,
        "allow_hand_draft_diagnostics": eff_allow_diag,
        "trajectory_request": str(request_path),
    }

    # 5. Optional Stage-4 Pass-2 freeze if --machine provided (forwards identical profiles to Stage 4!)
    if machine_path is not None and not skip_pass2_freeze:
        from pass1.tools.prepare_mocap_pass1 import _run_prepare_from_pass1

        pass2_dir = out / "pass2_bridge"
        p2_res = _run_prepare_from_pass1(
            request_path,
            dep_p,
            Path(machine_path).resolve(),
            pass2_dir,
            draft_dir=draft_dir,
            stage3_mode=eff_stage3_mode,
            allow_hand_draft_diagnostics=eff_allow_diag,
            physics_contact_profile=eff_phys_profile,
            retarget_constraints_profile=eff_retarget_profile,
        )
        receipt["outputs"]["pass2_freeze"] = p2_res

    receipt["status"] = "complete"
    receipt["elapsed_s"] = round(time.monotonic() - t_start, 3)
    write_json(receipt_path, receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pass-1 three-track intake & routing CLI (mocap | rgbd | monocular_rgb).")
    ap.add_argument("--input", required=True, help="Path to mocap clip dir, RGB-D capture dir, or RGB video file.")
    ap.add_argument("--deployment", required=True, help="Path to DEPLOYMENT.json.")
    ap.add_argument("--out", required=True, help="Output directory.")
    ap.add_argument("--track", default="auto", choices=("auto", "mocap", "rgbd", "monocular_rgb"))
    ap.add_argument("--meshes", default=None, help="Optional pre-supplied mesh file, directory, or JSON map.")
    ap.add_argument("--camera", default=None, help="Optional camera intrinsics/extrinsics JSON.")
    ap.add_argument("--prompts-json", default=None, help="Optional JSON list/object of open-vocabulary object_prompts.")
    ap.add_argument("--hand-sides", default=None, help="Optional comma-separated participating hands (e.g. 'right' or 'left,right').")
    ap.add_argument("--support-height-m", type=float, default=None, help="Optional known support plane height in metres.")
    ap.add_argument("--machine", default=None, help="Optional MACHINE.json to freeze Pass-2 store automatically.")
    ap.add_argument("--max-frames", type=int, default=None, help="Optional max frame cap for RGB/RGB-D reconstruction.")
    ap.add_argument("--stage3-mode", default=None, help="Optional Stage-3 mode override (e.g. geometric_init_v1 or privileged_rehearsal).")
    ap.add_argument("--allow-hand-draft-diagnostics", dest="allow_hand_draft_diagnostics", action="store_true", default=None,
                    help="Allow Stage-3 hand draft diagnostics under geometric_init_v1 (default True under geometric_init_v1).")
    ap.add_argument("--no-allow-hand-draft-diagnostics", dest="allow_hand_draft_diagnostics", action="store_false",
                    help="Disable Stage-3 hand draft diagnostics.")
    ap.add_argument("--physics-contact-profile", default=None, help="Optional Stage-3/4 physics contact profile override.")
    ap.add_argument("--retarget-constraints-profile", default=None, help="Optional Stage-3/4 retarget constraints profile override.")
    ap.add_argument("--articulated-mechanisms", default=None, help="Optional Track-1 articulated mechanisms mode/path (default 'auto').")
    ap.add_argument("--force-pass2", action="store_true", help="Always admit to Pass-2 (skip direct free-replay fast path).")
    ap.add_argument("--skip-pass2-freeze", action="store_true", help="Stop after Stage-3 TRAJECTORY_REQUEST.json.")
    ap.add_argument("--dry-run", action="store_true", help="Inspect capabilities and emit Level-1 routing receipt only.")
    ap.add_argument("--no-scene-agent", action="store_true", help="Disable on-demand Stage-F Scene Prelude Agent.")
    ap.add_argument("--scene-agent-max-turns", type=int, default=None, help="Override Stage-F Scene Prelude max turns.")
    ap.add_argument("--no-frame-selector-vlm", action="store_true", help="Disable Stage-B VLM frame selector (use deterministic fallback).")
    ap.add_argument("--frame-selector-max-candidates", type=int, default=None, help="Override Stage-B contact sheet candidate frame budget.")
    ap.add_argument("--no-asset-audit-vlm", action="store_true", help="Disable Stage-C VLM asset geometry audit.")
    ap.add_argument("--stop-after-stage-b", action="store_true", help="Stop after Stage A+B and emit contact sheets for external VLM selection.")
    ap.add_argument("--resume-from-stage-c", action="store_true", help="Resume from persisted Stage A+B artifacts under --out/recon.")
    ap.add_argument("--best-frames-json", default=None, help="Optional JSON file overriding Stage-B selected best_frame_idx per target before Stage C.")
    ap.add_argument("--stop-after-stage-c", action="store_true", help="Stop after Stage C and emit 4-panel asset audit cards for external VLM review.")
    ap.add_argument("--resume-from-stage-d", action="store_true", help="Resume from persisted Stage A..C artifacts under --out/recon.")
    ap.add_argument("--asset-audit-json", default=None, help="Optional JSON file with Stage-C VLM asset audit decisions/Blender rebuild scripts before Stage D.")
    ap.add_argument(
        "--defer-finalize-on-structural-review",
        action="store_true",
        help="Pause before Stage-1..4 export when Stage F flags structural_articulation_review with a saved checkpoint.",
    )
    ap.add_argument("--blender-bin", default=None, help="Optional headless Blender 4.5+ binary path.")
    ap.add_argument("--vlm-provider", default=None, help="Optional VLM provider for Stage-F Scene Prelude Agent.")
    ap.add_argument("--vlm-model", default=None, help="Optional VLM model id for Stage-F Scene Prelude Agent.")
    ap.add_argument("--vlm-base-url", default=None, help="Optional OpenAI-compatible base URL for Stage-F Scene Prelude Agent.")
    ap.add_argument("--vlm-thinking", default=None, help="Optional reasoning effort (low|medium|high) for Scene Prelude Agent.")
    args = ap.parse_args(argv)

    prompts_arg = None
    if args.prompts_json is not None:
        raw_pr = read_json(Path(args.prompts_json).resolve())
        prompts_arg = _validate_object_prompts(raw_pr, source=f"--prompts-json ({args.prompts_json})")
    hand_sides_arg = None
    if args.hand_sides is not None:
        raw_tokens = [s.strip().lower() for s in args.hand_sides.split(",")]
        hand_sides_arg = _validate_hand_sides(raw_tokens)

    policy_overrides: dict[str, Any] = {}
    if args.no_scene_agent:
        policy_overrides["scene_agent_enabled"] = False
    if args.scene_agent_max_turns is not None:
        policy_overrides["scene_agent_max_turns"] = max(1, int(args.scene_agent_max_turns))
    if args.no_frame_selector_vlm:
        policy_overrides["frame_selector_vlm_enabled"] = False
    if args.frame_selector_max_candidates is not None:
        policy_overrides["frame_selector_max_candidates"] = max(1, int(args.frame_selector_max_candidates))
    if args.no_asset_audit_vlm:
        policy_overrides["asset_audit_vlm_enabled"] = False
    eff_policy = dataclasses.replace(DEFAULT_RECON_POLICY, **policy_overrides) if policy_overrides else DEFAULT_RECON_POLICY

    vlm_cfg: dict[str, Any] | None = None
    if any(getattr(args, k, None) for k in ("vlm_provider", "vlm_model", "vlm_base_url", "vlm_thinking")):
        vlm_cfg = {}
        if args.vlm_provider:
            vlm_cfg["provider"] = args.vlm_provider
        if args.vlm_model:
            vlm_cfg["model"] = args.vlm_model
        if args.vlm_base_url:
            vlm_cfg["base_url"] = args.vlm_base_url
        if args.vlm_thinking:
            vlm_cfg["thinking"] = args.vlm_thinking

    res = run_intake(
        input_path=args.input,
        deployment_path=args.deployment,
        out_dir=args.out,
        requested_track=args.track,
        meshes=args.meshes,
        camera_meta=args.camera,
        support_height_m=args.support_height_m,
        machine_path=args.machine,
        articulated_mechanisms=args.articulated_mechanisms,
        object_prompts=prompts_arg,
        hand_sides=hand_sides_arg,
        max_frames=args.max_frames,
        stage3_mode=args.stage3_mode,
        allow_hand_draft_diagnostics=args.allow_hand_draft_diagnostics,
        physics_contact_profile=args.physics_contact_profile,
        retarget_constraints_profile=args.retarget_constraints_profile,
        force_pass2=args.force_pass2,
        skip_pass2_freeze=args.skip_pass2_freeze,
        dry_run=args.dry_run,
        policy=eff_policy,
        blender_bin=args.blender_bin,
        vlm_config=vlm_cfg,
        stop_after_stage_b=args.stop_after_stage_b,
        resume_from_stage_c=args.resume_from_stage_c,
        best_frames_json=args.best_frames_json,
        stop_after_stage_c=args.stop_after_stage_c,
        resume_from_stage_d=args.resume_from_stage_d,
        asset_audit_json=args.asset_audit_json,
        defer_finalize_on_structural_review=args.defer_finalize_on_structural_review,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("status") in ("complete", "dry_run", "stopped_after_stage_b", "stopped_after_stage_c") else 2


if __name__ == "__main__":
    raise SystemExit(main())
