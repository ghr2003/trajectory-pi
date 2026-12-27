"""Freeze a second-pass run from verified Pass-1 products on their compute host."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ROOT = REPO_ROOT
CODE = REPO_ROOT
LIBRARY = REPO_ROOT / "core" / "sim"
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401

from pass1._internal.wrist_constraints import VALID_RETARGET_CONSTRAINTS_PROFILES  # noqa: E402
from pass1.deployment_policy import deployment_policy_body as _deployment_policy_body  # noqa: E402
from pass1.scene_adapter.area_contact_profile import PHYSICS_CONTACT_PROFILES  # noqa: E402
from library.common import arrays, sha256
from library.coupling_modes import load_contract
from library.phase_interactions import PHASE_SCHEMA, interaction_spans, lanes
from trajectory_harness.repair.files import publish, read
from trajectory_protocol.bindings import digest
from trajectory_protocol.scene_identity import resolve_request_identity
from trajectory_protocol.tool_policy import allowed_tools
from verifier.provider_auth import validate_controller_model_config  # noqa: E402


def checked(record, base):
    path = (base / record["path"]).resolve(strict=True)
    if not path.is_file() or sha256(path) != record["sha256"]:
        raise ValueError(f"Changed Pass-1 artifact: {path}")
    return path


def ref(name):
    return {"$document": name}


def file_ref(path):
    return {"$file": str(path)}


def published_receipts(request_path, deployment_path):
    request = read(request_path)
    if request["status"] != "awaiting_agent_trajectory":
        raise ValueError("Pass 1 has not published a trajectory request")
    bundle_path = checked(request["bundle"], request_path.parent)
    preparation_path = checked(request["preparation"], request_path.parent)
    preview = checked(request["reference_video"], request_path.parent)
    source = checked(request["source_video"], request_path.parent)
    bundle, preparation = read(bundle_path), read(preparation_path)
    if preparation["status"] != "preparation_complete" or preparation["reference_bundle"] != request["bundle"]:
        raise ValueError("Preparation and published bundle differ")
    declared_s3_modes = {
        m for m in (
            request.get("stage3_mode"),
            bundle.get("stage3_mode"),
            preparation.get("stage3_mode"),
        )
        if m is not None
    }
    if len(declared_s3_modes) > 1:
        raise ValueError(f"Conflicting stage3_mode across request/bundle/preparation: {sorted(declared_s3_modes)}")
    is_geometric_init_declared = ("geometric_init_v1" in declared_s3_modes)
    artifacts = bundle["artifacts"]
    for key, record in artifacts.items():
        if key == "privileged_preview" and record is None and is_geometric_init_declared:
            continue
        checked(record, bundle_path.parent)
    if is_geometric_init_declared:
        if artifacts.get("privileged_preview") is not None:
            raise ValueError("geometric_init_v1 bundle must declare privileged_preview=None")
        if request.get("privileged_rehearsal_video") is not None:
            raise ValueError("geometric_init_v1 request must not attach privileged_rehearsal_video")
    deployment_ref = preparation["deployment"]
    orig_deployment_path = checked(deployment_ref, preparation_path.parent)
    if (not deployment_path.is_file() or
            bundle["sources"]["deployment"] != deployment_ref or
            _deployment_policy_body(orig_deployment_path) != _deployment_policy_body(deployment_path)):
        raise ValueError("Deployment differs from the published Pass-1 inputs")
    front_path = checked(preparation["frontend_manifest"], preparation_path.parent)
    front = read(front_path)
    if (front["status"] != "conversion_complete" or front.get("uses_egodex_labels") is not False or
            front["source"]["video_sha256"] != request["source_video"]["sha256"] or
            bundle["sources"]["frontend_manifest"] != preparation["frontend_manifest"]):
        raise ValueError("A completed, byte-bound RGB-only frontend is required")
    if preparation["formal_reset"] != artifacts["formal_reset"]:
        raise ValueError("Preparation and bundle bind different formal resets")
    reset_path = checked(artifacts["formal_reset"], bundle_path.parent)
    reset = read(reset_path)
    coupling_path = checked(artifacts["coupling_contract"], bundle_path.parent)
    coupling, values = load_contract(
        dict(artifacts["coupling_contract"], path=str(coupling_path)),
        model_hash=bundle["compiled_model_sha256"],
    )
    coupling_mode = coupling.get("rehearsal_mode")
    if coupling_mode is not None and declared_s3_modes and coupling_mode not in declared_s3_modes:
        raise ValueError(
            f"Coupling rehearsal_mode {coupling_mode!r} conflicts with declared stage3_mode {sorted(declared_s3_modes)}"
        )
    is_geometric_init = is_geometric_init_declared or coupling_mode == "geometric_init_v1"
    declared_global_plans = {
        p for p in (
            request.get("global_hand_plan"),
            bundle.get("global_hand_plan"),
            preparation.get("global_hand_plan"),
        )
        if p is not None
    }
    if len(declared_global_plans) > 1:
        raise ValueError(f"Conflicting global_hand_plan across request/bundle/preparation: {sorted(declared_global_plans)}")
    is_auto_geometry_declared = ("auto_geometry" in declared_global_plans)
    is_staging_director_declared = ("staging_director" in declared_global_plans)
    has_geo_coupling_fields = (
        coupling_mode is not None
        or any(
            k in coupling
            for k in (
                "geometric_init_verified",
                "unaided_execution_verified",
                "reference_fidelity_verified",
            )
        )
    )
    if is_geometric_init and (is_auto_geometry_declared or has_geo_coupling_fields):
        if (
            coupling.get("rehearsal_mode") != "geometric_init_v1"
            or coupling.get("geometric_init_verified") is not True
            or coupling.get("unaided_execution_verified") is not False
            or coupling.get("reference_fidelity_verified") != "unknown"
        ):
            raise ValueError(
                "geometric_init_v1 coupling contract must verify geometric_init_verified=True, "
                "unaided_execution_verified=False, and reference_fidelity_verified='unknown'"
            )
    clip = checked(artifacts["clip"], bundle_path.parent)
    reference = checked(artifacts["reference"], bundle_path.parent)
    if (coupling["formal_reset"] != artifacts["formal_reset"] or coupling["clip"] != artifacts["clip"] or
            coupling["reference"] != artifacts["reference"] or
            coupling["geometry_contract"] != artifacts["whole_hand_contract"] or
            coupling["hands"] != request["participating_hands"] or coupling["hands"] != bundle["hands"] or
            coupling["entities"] != bundle["objects"] or not coupling["entities"]):
        raise ValueError("Coupling evidence does not describe this reference, reset and ordered scene")
    config = read(checked(artifacts["config"], bundle_path.parent))
    if config["formal_reset"] != artifacts["formal_reset"] or config["coupling_contract"] != artifacts["coupling_contract"]:
        raise ValueError("Executable scene does not bind the published reset and coupling contract")
    if [row["side"] for row in config["model"]["hands"]] != coupling["hands"]:
        raise ValueError("Compiled hand order differs from the published reference")
    model = checked(preparation["model"], preparation_path.parent)
    option = ET.parse(model).getroot().find("option")
    if option is None:
        raise ValueError("Published model must record its native timestep")
    dt = float(option.attrib["timestep"])
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Published model timestep must be positive and finite")

    # Load clip trajectory clock for preview timeline, evidence-layer clock, and V3.1 synced-keypoint checks.
    traj_path = clip.with_name("trajectory.npz")
    clip_doc = read(clip)
    if not traj_path.is_file() or sha256(traj_path) != clip_doc.get("trajectory_sha256"):
        raise ValueError("Clip trajectory.npz hash mismatch")
    clip_source_frames = None
    clock_sha256 = None
    with np.load(traj_path, allow_pickle=False) as traj_z:
        if "source_frame" in traj_z.files:
            clip_source_frames = np.asarray(traj_z["source_frame"], dtype=np.int64)
        ch = hashlib.sha256()
        for ck in ("timestamps", "source_frame"):
            if ck in traj_z.files:
                arr_c = np.ascontiguousarray(traj_z[ck])
                ch.update(ck.encode("utf-8"))
                ch.update(str(arr_c.shape).encode("utf-8"))
                ch.update(arr_c.dtype.str.encode("utf-8"))
                ch.update(arr_c.tobytes())
        clock_sha256 = ch.hexdigest()

    # Validate optional reference_preview receipt & timeline frame integrity when bound on request.
    if isinstance(request.get("reference_preview"), dict):
        preview_receipt_path = checked(request["reference_preview"], request_path.parent)
        preview_receipt = read(preview_receipt_path)
        if (
            preview_receipt.get("bundle") != request["bundle"]
            or preview_receipt.get("video") != request["reference_video"]
            or (preview_receipt.get("original") or {}).get("sha256") != request["source_video"]["sha256"]
        ):
            raise ValueError("reference_preview does not match published bundle, video, or source video")
        if preview_receipt.get("hands") is not None and list(preview_receipt["hands"]) != list(bundle["hands"]):
            raise ValueError("reference_preview hand order differs from published ReferenceBundle")
        tl = preview_receipt.get("timeline")
        if isinstance(tl, list) and tl:
            tl_frames = []
            for row in tl:
                if not isinstance(row, dict) or isinstance(row.get("source_frame"), bool) or not isinstance(row.get("source_frame"), int):
                    raise ValueError("reference_preview timeline entries require integer source_frame")
                tl_frames.append(int(row["source_frame"]))
            if any(tl_frames[i] > tl_frames[i + 1] for i in range(len(tl_frames) - 1)):
                raise ValueError("reference_preview timeline source_frame is not monotonic")
            if clip_source_frames is not None and len(clip_source_frames) > 0:
                valid_sf_set = set(int(f) for f in clip_source_frames.tolist())
                if any(f not in valid_sf_set for f in tl_frames):
                    raise ValueError("reference_preview timeline source_frames differ from clip trajectory source_frame")
                if (is_auto_geometry_declared or is_staging_director_declared) and (
                    tl_frames[0] != int(clip_source_frames[0])
                    or tl_frames[-1] != int(clip_source_frames[-1])
                ):
                    raise ValueError("Global reference_preview timeline must span clip first and last source_frame")

    # Validate bound authoring state, scene spec, video semantic spec, and grounding when present on request.
    auth_doc = None
    if isinstance(request.get("authoring_state"), dict):
        auth_path = checked(request["authoring_state"], request_path.parent)
        auth_doc = read(auth_path)
        if isinstance(request.get("state_ref"), str) and request["state_ref"]:
            from authoring_adapter.state import digest as _authoring_digest
            if _authoring_digest(auth_doc) != request["state_ref"]:
                raise ValueError("Published authoring_state digest does not match request state_ref")
    if isinstance(request.get("scene_authoring_spec"), dict):
        spec_path = checked(request["scene_authoring_spec"], request_path.parent)
        spec_doc = read(spec_path)
        if auth_doc is not None and spec_doc != auth_doc.get("spec"):
            raise ValueError("Published scene_authoring_spec differs from authoring_state.spec")
    if isinstance(request.get("video_semantic_spec"), dict):
        vss_path = checked(request["video_semantic_spec"], request_path.parent)
        vss_doc = read(vss_path)
        if (
            vss_doc.get("frontend_manifest_sha256") != preparation["frontend_manifest"]["sha256"]
            or vss_doc.get("source_video_sha256") != request["source_video"]["sha256"]
        ):
            raise ValueError("Published video_semantic_spec source binding differs from frontend/video")
    if isinstance(request.get("semantic_grounding"), dict):
        g_path = checked(request["semantic_grounding"], request_path.parent)
        g_doc = read(g_path)
        if g_doc.get("hard_gate_passed") is not True:
            raise ValueError("Published semantic_grounding did not pass hard gate")
        if isinstance(request.get("state_ref"), str) and g_doc.get("state_ref") != request["state_ref"]:
            raise ValueError("Published semantic_grounding state_ref differs from request state_ref")

    # Fail closed on tampered task_criteria / task_criteria_revision when bound on request.
    for tc_field in ("task_criteria", "task_criteria_revision"):
        if isinstance(request.get(tc_field), dict):
            tc_path = checked(request[tc_field], request_path.parent)
            tc_doc = read(tc_path)
            from trajectory_harness.repair.shadow_task_evaluator import validate_task_criteria_v1
            validate_task_criteria_v1(tc_doc)

    # Validate independent Stage 3 three-layer evidence file (REQUIRED for auto_geometry and staging_director).
    evidence_layers_path = None
    evidence_layers_doc = None
    if is_auto_geometry_declared and not isinstance(request.get("stage3_evidence_layers"), dict):
        raise ValueError("auto_geometry trajectory request requires bound stage3_evidence_layers")
    if is_staging_director_declared and not isinstance(request.get("stage3_evidence_layers"), dict):
        raise ValueError("staging_director trajectory request requires bound stage3_evidence_layers")
    if isinstance(request.get("stage3_evidence_layers"), dict):
        evidence_layers_path = checked(request["stage3_evidence_layers"], request_path.parent)
        evidence_layers_doc = read(evidence_layers_path)
        if evidence_layers_doc.get("schema") != "pass1.stage3_evidence_layers.v1":
            raise ValueError(f"Unsupported stage3_evidence_layers schema: {evidence_layers_doc.get('schema')!r}")
        for layer_key in ("global_kinematic_reference", "formal_t0_unaided_verification", "synthetic_start_local_diagnostics"):
            if not isinstance(evidence_layers_doc.get(layer_key), dict):
                raise ValueError(f"stage3_evidence_layers missing required layer {layer_key!r}")
        syn_layer = evidence_layers_doc["synthetic_start_local_diagnostics"]
        if syn_layer.get("unaided_dynamics_certified") is not False:
            raise ValueError("synthetic_start_local_diagnostics must declare unaided_dynamics_certified=False")
        t0_layer = evidence_layers_doc["formal_t0_unaided_verification"]
        if t0_layer.get("status") == "not_run" and (t0_layer.get("ran") is not False or t0_layer.get("passed") is True):
            raise ValueError("formal_t0_unaided_verification with status='not_run' cannot claim ran or passed")
        ev_bindings = evidence_layers_doc.get("bindings")
        if is_auto_geometry_declared:
            if not isinstance(ev_bindings, dict):
                raise ValueError("auto_geometry stage3_evidence_layers requires bindings object")
            pub_q_ev = evidence_layers_doc.get("publication_qualification")
            if not isinstance(pub_q_ev, dict) or pub_q_ev.get("llm_review_token_used") is not False:
                raise ValueError("auto_geometry stage3_evidence_layers requires publication_qualification with llm_review_token_used=False")
            if not isinstance(ev_bindings.get("bundle"), dict) or not ev_bindings.get("compiled_model_sha256") or not ev_bindings.get("formal_reset_state_sha256"):
                raise ValueError("auto_geometry stage3_evidence_layers bindings missing bundle/model/reset digests")
            if not isinstance(ev_bindings.get("production_config"), dict):
                raise ValueError("auto_geometry stage3_evidence_layers bindings missing production_config")
        if is_staging_director_declared:
            if not isinstance(ev_bindings, dict):
                raise ValueError("staging_director stage3_evidence_layers requires bindings object")
            pub_q_ev = evidence_layers_doc.get("publication_qualification")
            if (
                not isinstance(pub_q_ev, dict)
                or pub_q_ev.get("llm_review_token_used") is not True
                or pub_q_ev.get("hand_draft_is_visual_semantic_only") is not True
                or pub_q_ev.get("unaided_execution_verified") is not False
            ):
                raise ValueError(
                    "staging_director stage3_evidence_layers requires publication_qualification with "
                    "llm_review_token_used=True, hand_draft_is_visual_semantic_only=True, and unaided_execution_verified=False"
                )
            if not isinstance(ev_bindings.get("bundle"), dict) or not ev_bindings.get("compiled_model_sha256") or not ev_bindings.get("formal_reset_state_sha256"):
                raise ValueError("staging_director stage3_evidence_layers bindings missing bundle/model/reset digests")
        if isinstance(ev_bindings, dict):
            if isinstance(ev_bindings.get("bundle"), dict) and ev_bindings["bundle"].get("sha256") != request["bundle"]["sha256"]:
                raise ValueError("stage3_evidence_layers bundle binding mismatch")
            if ev_bindings.get("compiled_model_sha256") and ev_bindings["compiled_model_sha256"] != bundle["compiled_model_sha256"]:
                raise ValueError("stage3_evidence_layers compiled_model_sha256 mismatch")
            if ev_bindings.get("formal_reset_state_sha256") and ev_bindings["formal_reset_state_sha256"] != reset["state_sha256"]:
                raise ValueError("stage3_evidence_layers formal_reset_state_sha256 mismatch")
            if ev_bindings.get("clock_sha256") and clock_sha256 and ev_bindings["clock_sha256"] != clock_sha256:
                raise ValueError("stage3_evidence_layers clock_sha256 mismatch")
            prod_cfg = ev_bindings.get("production_config")
            if isinstance(prod_cfg, dict):
                if request.get("stage3_mode") and prod_cfg.get("stage3_mode") != request["stage3_mode"]:
                    raise ValueError("stage3_evidence_layers stage3_mode mismatch")
                if request.get("global_hand_plan") and prod_cfg.get("global_hand_plan") != request["global_hand_plan"]:
                    raise ValueError("stage3_evidence_layers global_hand_plan mismatch")

    # Validate Plan C deterministic auto-geometry publication check (REQUIRED for auto_geometry, forbidden under staging_director).
    auto_geo_check_path = None
    if is_auto_geometry_declared and not isinstance(request.get("auto_geometry_publication_check"), dict):
        raise ValueError("auto_geometry trajectory request requires bound auto_geometry_publication_check")
    if is_staging_director_declared and request.get("auto_geometry_publication_check") is not None:
        raise ValueError("staging_director trajectory request must not reuse auto_geometry_publication_check")
    if isinstance(request.get("auto_geometry_publication_check"), dict):
        auto_geo_check_path = checked(request["auto_geometry_publication_check"], request_path.parent)
        ag_doc = read(auto_geo_check_path)
        if (
            ag_doc.get("schema") != "pass1.auto_geometry_publication_check.v1"
            or ag_doc.get("passed") is not True
            or ag_doc.get("llm_review_token_used") is not False
            or ag_doc.get("bundle_sha256") != request["bundle"]["sha256"]
            or ag_doc.get("compiled_model_sha256") != bundle["compiled_model_sha256"]
            or ag_doc.get("formal_reset_state_sha256") != reset["state_sha256"]
        ):
            raise ValueError("auto_geometry_publication_check failed integrity verification")
        if isinstance(request.get("state_ref"), str) and ag_doc.get("state_ref") != request["state_ref"]:
            raise ValueError("auto_geometry_publication_check state_ref mismatch")
        if is_auto_geometry_declared:
            if isinstance(request.get("reference_preview"), dict) and ag_doc.get("preview_receipt_sha256") != request["reference_preview"].get("sha256"):
                raise ValueError("auto_geometry_publication_check preview_receipt_sha256 mismatch")
            if isinstance(request.get("reference_video"), dict) and ag_doc.get("preview_video_sha256") != request["reference_video"].get("sha256"):
                raise ValueError("auto_geometry_publication_check preview_video_sha256 mismatch")
            if request.get("stage3_mode") and ag_doc.get("stage3_mode") != request["stage3_mode"]:
                raise ValueError("auto_geometry_publication_check stage3_mode mismatch")

    # Validate M1 staging_director publication check (REQUIRED for staging_director, independent of auto_geometry).
    staging_director_check_path = None
    if is_auto_geometry_declared and request.get("staging_director_publication_check") is not None:
        raise ValueError("auto_geometry trajectory request must not reuse staging_director_publication_check")
    if is_staging_director_declared and not isinstance(request.get("staging_director_publication_check"), dict):
        raise ValueError("staging_director trajectory request requires bound staging_director_publication_check")
    if isinstance(request.get("staging_director_publication_check"), dict):
        staging_director_check_path = checked(request["staging_director_publication_check"], request_path.parent)
        sd_doc = read(staging_director_check_path)
        sd_hard = sd_doc.get("hard_checks") if isinstance(sd_doc.get("hard_checks"), dict) else {}
        if (
            sd_doc.get("schema") != "pass1.staging_director_publication_check.v1"
            or sd_doc.get("passed") is not True
            or sd_doc.get("global_hand_plan") != "staging_director"
            or sd_doc.get("hand_draft_only") is not True
            or sd_doc.get("llm_review_token_used") is not True
            or not isinstance(sd_doc.get("review_token"), str)
            or not sd_doc["review_token"].strip()
            or sd_doc.get("bundle_sha256") != request["bundle"]["sha256"]
            or sd_doc.get("compiled_model_sha256") != bundle["compiled_model_sha256"]
            or sd_doc.get("formal_reset_state_sha256") != reset["state_sha256"]
            or sd_hard.get("finite_values") is not True
            or sd_hard.get("joint_limits_ok") is not True
            or sd_hard.get("scene_and_reset_hard_verified") is not True
            or sd_hard.get("t0_hand_configuration_unchanged") is not True
            or sd_hard.get("object_and_clock_verified") is not True
        ):
            raise ValueError("staging_director_publication_check failed integrity verification")
        if isinstance(request.get("state_ref"), str) and sd_doc.get("state_ref") != request["state_ref"]:
            raise ValueError("staging_director_publication_check state_ref mismatch")
        if is_staging_director_declared:
            if isinstance(request.get("reference_preview"), dict) and sd_doc.get("preview_receipt_sha256") != request["reference_preview"].get("sha256"):
                raise ValueError("staging_director_publication_check preview_receipt_sha256 mismatch")
            if isinstance(request.get("reference_video"), dict) and sd_doc.get("preview_video_sha256") != request["reference_video"].get("sha256"):
                raise ValueError("staging_director_publication_check preview_video_sha256 mismatch")
            if request.get("stage3_mode") and sd_doc.get("stage3_mode") != request["stage3_mode"]:
                raise ValueError("staging_director_publication_check stage3_mode mismatch")

    # Validate optional non-binding STAGE3_OVERVIEW (.json + .md), KEY_PROCESS_WINDOWS, and INTENT_PRIOR.
    stage3_overview_paths = None
    if is_staging_director_declared and not isinstance(request.get("stage3_overview"), dict):
        raise ValueError("staging_director trajectory request requires bound stage3_overview")
    if isinstance(request.get("stage3_overview"), dict):
        ov_rec = request["stage3_overview"]
        if not isinstance(ov_rec.get("json"), dict) or not isinstance(ov_rec.get("md"), dict):
            raise ValueError("stage3_overview must bind both json and md artifacts")
        ov_json_p = checked(ov_rec["json"], request_path.parent)
        ov_md_p = checked(ov_rec["md"], request_path.parent)
        ov_doc = read(ov_json_p)
        if (
            ov_doc.get("schema") != "pass1.stage3_overview.v1"
            or ov_doc.get("non_binding") is not True
            or ov_doc.get("authoritative_for_acceptance") is not False
        ):
            raise ValueError("STAGE3_OVERVIEW.json must declare schema='pass1.stage3_overview.v1', non_binding=True, authoritative_for_acceptance=False")
        for sec_k in (
            "objective_physics_and_frozen_contract_facts",
            "source_video_interaction_process_summary",
            "cross_embodiment_adaptation_notes_and_limitations",
        ):
            if not isinstance(ov_doc.get(sec_k), dict):
                raise ValueError(f"STAGE3_OVERVIEW.json missing required section {sec_k!r}")
        stage3_overview_paths = dict(json=ov_json_p, md=ov_md_p)

    key_process_windows_path = None
    if isinstance(request.get("key_process_windows"), dict):
        key_process_windows_path = checked(request["key_process_windows"], request_path.parent)
        kpw_doc = read(key_process_windows_path)
        if kpw_doc.get("schema") != "pass1.key_process_windows.v1" or not isinstance(kpw_doc.get("windows"), list):
            raise ValueError("key_process_windows failed schema validation")
    elif request.get("key_process_windows") is not None:
        raise ValueError("key_process_windows must be an artifact reference object when supplied")

    intent_prior_paths = None
    if isinstance(request.get("intent_prior"), dict):
        ip_rec = request["intent_prior"]
        if not isinstance(ip_rec.get("json"), dict) or not isinstance(ip_rec.get("npz"), dict):
            raise ValueError("intent_prior must bind both json and npz artifacts")
        ip_json_p = checked(ip_rec["json"], request_path.parent)
        ip_npz_p = checked(ip_rec["npz"], request_path.parent)
        ip_meta = read(ip_json_p)
        if ip_meta.get("schema") != "intent_prior.v1":
            raise ValueError("intent_prior JSON must declare schema='intent_prior.v1'")
        if ip_meta.get("non_binding") is not True:
            raise ValueError("intent_prior JSON must declare non_binding=True")
        if ip_meta.get("arrays_sha256") != sha256(ip_npz_p):
            raise ValueError("intent_prior arrays_sha256 differs from pinned INTENT_PRIOR.npz")
        intent_prior_paths = dict(json=ip_json_p, npz=ip_npz_p)
    elif request.get("intent_prior") is not None:
        raise ValueError("intent_prior must be a JSON object linking json and npz artifacts")

    obj_ev_path = None
    if isinstance(request.get("object_interaction_evidence"), dict):
        obj_ev_path = checked(request["object_interaction_evidence"], request_path.parent)

    # V3.1: Verify optional Stage-2 synced human inputs (100% backward compatible with legacy bundles).
    from bimanual_reference import load_and_verify_synced_human_inputs
    ref_timestamps = arrays(reference)["timestamps"]
    synced_human_inputs = load_and_verify_synced_human_inputs(
        bundle_path,
        reference_npz_path=reference,
        expected_hands=bundle["hands"],
        expected_source_frames=clip_source_frames,
        expected_timestamps=ref_timestamps,
    )

    identity = resolve_request_identity(request_path, LIBRARY)
    return dict(request=request, source=source, preview=preview, bundle=bundle_path,
                preparation=preparation_path, reset=reset, reset_path=reset_path,
                coupling=coupling, coupling_path=coupling_path, values=values, config=config,
                clip=clip, reference=reference, model=model, dt=dt, identity=identity,
                config_path=checked(artifacts["config"], bundle_path.parent),
                geometry=checked(artifacts["whole_hand_contract"], bundle_path.parent),
                input_manifest=checked(bundle["sources"]["input_manifest"], bundle_path.parent),
                frontend_manifest=front_path, frontend=front,
                evidence_layers_path=evidence_layers_path,
                evidence_layers=evidence_layers_doc,
                auto_geometry_check_path=auto_geo_check_path,
                staging_director_check_path=staging_director_check_path,
                stage3_overview_paths=stage3_overview_paths,
                key_process_windows_path=key_process_windows_path,
                intent_prior_paths=intent_prior_paths,
                object_interaction_evidence_path=obj_ev_path,
                synced_human_inputs=synced_human_inputs)


def _safe_float(val):
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _round_opt(val, ndigits=4):
    fv = _safe_float(val)
    return round(fv, ndigits) if fv is not None else None


def _try_read_ref(record, base):
    if not isinstance(record, dict) or not record.get("path"):
        return None, None
    try:
        path = (base / record["path"]).resolve(strict=True)
        if path.is_file():
            return read(path), str(path)
    except Exception:
        pass
    return None, None


def extract_rehearsal_failure_handoff(request_path, bound):
    """Extract a compact, label-free Stage 3 rehearsal failure handoff card (<=10 items), or None if clean/absent."""
    request_path = Path(request_path).resolve()
    req_dir = request_path.parent
    request_doc = bound.get("request") or {}
    coupling = bound.get("coupling") or {}
    phase_entities = ((coupling.get("phase_interaction_contract") or {}).get("entities") or {})

    review = None
    trace_ref = None
    if isinstance(coupling.get("reference_contact_review"), dict):
        review = coupling["reference_contact_review"]
        if bound.get("coupling_path") is not None:
            trace_ref = str(bound["coupling_path"])

    grounding_doc, grounding_path_str = _try_read_ref(request_doc.get("semantic_grounding"), req_dir)
    if isinstance(grounding_doc, dict) and isinstance(grounding_doc.get("rehearsal"), dict):
        g_rev = grounding_doc["rehearsal"]
        if review is None or (len(g_rev.get("failures") or ()) > len(review.get("failures") or ())):
            review = g_rev
            trace_ref = grounding_path_str or trace_ref
        elif trace_ref is None and grounding_path_str:
            trace_ref = grounding_path_str

    # Check optional sibling Stage-3 rehearsal failure receipts on disk next to request/grounding/authoring_state.
    candidate_failure_paths = [
        req_dir / "FAILURE.json",
        req_dir / "STAGE3_REHEARSAL.json",
    ]
    if grounding_path_str:
        g_parent = Path(grounding_path_str).parent
        candidate_failure_paths.extend([
            g_parent / "FAILURE.json",
            g_parent / "scene/reference/privileged_preview/FAILURE.json",
        ])
    _, auth_path_str = _try_read_ref(request_doc.get("authoring_state"), req_dir)
    if auth_path_str:
        a_parent = Path(auth_path_str).parent
        candidate_failure_paths.extend([
            a_parent / "FAILURE.json",
            a_parent / "STAGE3_REHEARSAL.json",
        ])
    for fp in candidate_failure_paths:
        if review is not None and review.get("passed") is False:
            break
        try:
            if fp.is_file():
                fdoc = read(fp)
                f_rev = fdoc.get("reference_contact_review") if isinstance(fdoc, dict) else None
                if isinstance(f_rev, dict):
                    if review is None or f_rev.get("passed") is False:
                        review = f_rev
                        trace_ref = str(fp.resolve())
        except Exception:
            continue

    if not isinstance(review, dict):
        return None

    def _declared_load_groups(entity, time_s):
        phases = phase_entities.get(str(entity)) or ()
        groups = []
        for ph in phases:
            if not isinstance(ph, dict):
                continue
            rt = ph.get("reference_times_s") or ()
            if time_s is not None and len(rt) == 2:
                if not (float(rt[0]) - 0.05 <= float(time_s) <= float(rt[1]) + 0.05):
                    continue
            for hi in (ph.get("hand_interactions") or ()):
                if isinstance(hi, dict) and hi.get("load_groups"):
                    groups.append(dict(
                        hand=str(hi.get("hand") or ""),
                        role=str(hi.get("role") or ""),
                        load_groups=[list(g) for g in hi["load_groups"]],
                    ))
        return groups[:4]

    items = []
    seen_keys = set()

    def _add_item(*, entity, time_s, failure_kind, declared_groups, delta, source_frame=None):
        t_r = _round_opt(time_s, 4)
        ent_s = str(entity) if entity is not None else None
        fk_s = str(failure_kind or "rehearsal_failure")
        dedup = (ent_s, fk_s, round(t_r, 3) if t_r is not None else None)
        if dedup in seen_keys:
            return
        seen_keys.add(dedup)
        clean_delta = {k: v for k, v in (delta or {}).items() if v is not None}
        items.append(dict(
            entity=ent_s,
            time_s=t_r,
            failure_kind=fk_s,
            declared_load_groups=list(declared_groups or ()),
            ref_vs_actual_delta=clean_delta,
            source_frame=int(source_frame) if isinstance(source_frame, (int, float)) and not isinstance(source_frame, bool) else None,
        ))

    # 1. Lift-off feasibility probes.
    for row in (review.get("liftoff_feasibility") or ()):
        if not isinstance(row, dict):
            continue
        missing_lg = list(row.get("unaided_missing_load_groups") or ())
        failed = (row.get("passed") is False) or bool(row.get("zero_load_no_separation")) or bool(missing_lg)
        if not failed:
            continue
        ent = row.get("entity")
        t_s = row.get("release_time_s", row.get("probe_start_s"))
        ref_lift = _round_opt(row.get("ref_lift_m"), 4)
        act_lift = _round_opt(row.get("unaided_actual_lift_m"), 4)
        lift_delta = round(act_lift - ref_lift, 4) if (ref_lift is not None and act_lift is not None) else None
        groups = [
            dict(hand=str(g.get("hand") or ""), unloaded_regions=list(g.get("regions") or ()), peak_force_n=_round_opt(g.get("peak_force_n"), 3))
            for g in missing_lg if isinstance(g, dict)
        ] or _declared_load_groups(ent, t_s)
        _add_item(
            entity=ent,
            time_s=t_s,
            failure_kind="unaided_liftoff_infeasible" if row.get("passed") is False else "unloaded_liftoff_grasp",
            declared_groups=groups,
            delta=dict(
                ref_lift_m=ref_lift,
                actual_lift_m=act_lift,
                lift_delta_m=lift_delta,
                end_pos_error_m=_round_opt(row.get("unaided_end_pos_error_m"), 4),
                pos_error_limit_m=_round_opt(row.get("unaided_pos_error_limit_m"), 4),
                zero_load_no_separation=bool(row.get("zero_load_no_separation", False)),
            ),
            source_frame=row.get("source_frame"),
        )

    # 2. Supported contact probes.
    for row in (review.get("supported_contact_feasibility") or ()):
        if not isinstance(row, dict):
            continue
        if row.get("passed") is not False and row.get("meets_threshold") is not False:
            continue
        ent = row.get("entity")
        t_s = row.get("onset_time_s", row.get("probe_start_s"))
        _add_item(
            entity=ent,
            time_s=t_s,
            failure_kind="unaided_supported_contact_infeasible",
            declared_groups=_declared_load_groups(ent, t_s),
            delta=dict(
                max_pos_error_m=_round_opt(row.get("unaided_max_pos_error_m"), 4),
                pos_error_limit_m=_round_opt(row.get("unaided_pos_error_limit_m"), 4),
                max_rot_error_rad=_round_opt(row.get("unaided_max_rot_error_rad"), 4),
                hand_contact_fraction=_round_opt(row.get("unaided_hand_contact_fraction"), 3),
                min_contact_fraction=_round_opt(row.get("unaided_min_contact_fraction"), 3),
            ),
            source_frame=row.get("source_frame"),
        )

    # 3. Release stability probes.
    for row in (review.get("release_stability_feasibility") or ()):
        if not isinstance(row, dict) or row.get("passed") is not False:
            continue
        ent = row.get("entity")
        t_s = row.get("release_time_s", row.get("probe_start_s"))
        _add_item(
            entity=ent,
            time_s=t_s,
            failure_kind="unaided_release_unstable",
            declared_groups=_declared_load_groups(ent, t_s),
            delta=dict(
                end_pos_error_m=_round_opt(row.get("unaided_end_pos_error_m"), 4),
                pos_error_limit_m=_round_opt(row.get("unaided_pos_error_limit_m"), 4),
                end_rot_error_rad=_round_opt(row.get("unaided_end_rot_error_rad"), 4),
                post_release_hand_contact_steps=row.get("unaided_post_release_hand_contact_steps"),
            ),
            source_frame=row.get("source_frame"),
        )

    # 4. Explicit failures list.
    for frow in (review.get("failures") or ()):
        if not isinstance(frow, dict):
            continue
        ent = frow.get("entity")
        t_s = frow.get("reference_time_s", frow.get("time_s"))
        fk = frow.get("reason") or frow.get("stage") or "rehearsal_failure"
        missing_lg = list(frow.get("unaided_missing_load_groups") or ())
        groups = [
            dict(hand=str(g.get("hand") or ""), unloaded_regions=list(g.get("regions") or ()), peak_force_n=_round_opt(g.get("peak_force_n"), 3))
            for g in missing_lg if isinstance(g, dict)
        ] or _declared_load_groups(ent, t_s)
        ref_lift = _round_opt(frow.get("ref_lift_m"), 4)
        act_lift = _round_opt(frow.get("unaided_actual_lift_m"), 4)
        lift_delta = round(act_lift - ref_lift, 4) if (ref_lift is not None and act_lift is not None) else None
        _add_item(
            entity=ent,
            time_s=t_s,
            failure_kind=fk,
            declared_groups=groups,
            delta=dict(
                ref_lift_m=ref_lift,
                actual_lift_m=act_lift,
                lift_delta_m=lift_delta,
                end_pos_error_m=_round_opt(frow.get("unaided_end_pos_error_m", frow.get("position_error_m")), 4),
                pos_error_limit_m=_round_opt(frow.get("unaided_pos_error_limit_m", frow.get("limit_m")), 4),
                max_rot_error_rad=_round_opt(frow.get("unaided_max_rot_error_rad", frow.get("rotation_error_rad")), 4),
                hand_contact_fraction=_round_opt(frow.get("unaided_hand_contact_fraction"), 3),
            ),
            source_frame=frow.get("source_frame"),
        )

    # 5. Full-episode open-loop unaided rollout diagnostic (surfaces where unaided Pass-1 first exceeds bounds!).
    unaided_diag = review.get("unaided_rollout_diagnostic")
    if isinstance(unaided_diag, dict):
        for ent, drow in unaided_diag.items():
            if not isinstance(drow, dict):
                continue
            phases_d = list(drow.get("phases") or ())
            for field_key, fk_name in (
                ("first_pos_exceed_s", "unaided_pos_exceed"),
                ("first_rot_exceed_s", "unaided_rot_exceed"),
                ("first_stationary_exceed_s", "unaided_stationary_exceed"),
            ):
                t_ex = _safe_float(drow.get(field_key))
                if t_ex is None:
                    continue
                matched_ph = next(
                    (
                        ph for ph in phases_d
                        if isinstance(ph, dict)
                        and len(ph.get("reference_times_s") or ()) == 2
                        and float(ph["reference_times_s"][0]) - 1e-4 <= t_ex <= float(ph["reference_times_s"][1]) + 1e-4
                    ),
                    None,
                )
                delta_d = dict(first_exceed_s=round(t_ex, 4))
                if isinstance(matched_ph, dict):
                    delta_d["phase_max_pos_err_mm"] = _round_opt(matched_ph.get("max_pos_err_mm"), 1)
                    delta_d["phase_max_rot_err_rad"] = _round_opt(matched_ph.get("max_rot_err_rad"), 3)
                    delta_d["phase_hand_contact_fraction"] = copy.deepcopy(matched_ph.get("hand_contact_fraction"))
                _add_item(
                    entity=ent,
                    time_s=t_ex,
                    failure_kind=fk_name,
                    declared_groups=_declared_load_groups(ent, t_ex),
                    delta=delta_d,
                )
            for ph in phases_d:
                if not isinstance(ph, dict) or not ph.get("hands"):
                    continue
                hcf = ph.get("hand_contact_fraction") or {}
                unloaded_hands = [
                    str(h) for h in ph["hands"]
                    if isinstance(hcf.get(h), (int, float)) and float(hcf[h]) < 0.1
                ]
                if unloaded_hands:
                    rt_ph = ph.get("reference_times_s") or ()
                    t_lo = _safe_float(rt_ph[0]) if len(rt_ph) >= 1 else None
                    _add_item(
                        entity=ent,
                        time_s=t_lo,
                        failure_kind="unloaded_grasp_region",
                        declared_groups=_declared_load_groups(ent, t_lo),
                        delta=dict(
                            unloaded_hands=unloaded_hands,
                            phase_window_s=list(rt_ph) if len(rt_ph) == 2 else None,
                            phase_hand_contact_fraction=copy.deepcopy(hcf),
                            phase_max_pos_err_mm=_round_opt(ph.get("max_pos_err_mm"), 1),
                        ),
                    )

    items.sort(key=lambda r: (r["time_s"] is None, r["time_s"] if r["time_s"] is not None else 0.0, str(r.get("entity") or ""), r["failure_kind"]))
    items = items[:10]

    rehearsal_passed = bool(review.get("passed", False))
    if not items and rehearsal_passed:
        return None
    if not items:
        return dict(
            schema="pass1.rehearsal_failure_handoff.v1",
            rehearsal_passed=False,
            first_failure_entity=None,
            first_failure_time_s=None,
            failure_kind="rehearsal_failed",
            declared_load_groups=[],
            ref_vs_actual_delta={},
            source_frame=None,
            trace_ref=trace_ref,
            items=[],
        )

    first = items[0]
    return dict(
        schema="pass1.rehearsal_failure_handoff.v1",
        rehearsal_passed=rehearsal_passed,
        first_failure_entity=first["entity"],
        first_failure_time_s=first["time_s"],
        failure_kind=first["failure_kind"],
        declared_load_groups=first["declared_load_groups"],
        ref_vs_actual_delta=first["ref_vs_actual_delta"],
        source_frame=first["source_frame"],
        trace_ref=trace_ref,
        items=items,
    )


class _LightweightContactScene:
    """Minimal weakref-capable container for object contact discovery fallback."""


def _clean_inline(val, *, max_len=None):
    if not isinstance(val, str):
        return ""
    text = " ".join(val.split()).strip()
    if max_len is not None and len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def _norm_zero(val):
    return 0.0 if val == 0.0 else val


def _format_bbox_local_mm(points_m):
    """Compute a finite local-frame bounding box in mm as `(structured_dict, compact_text)`."""
    valid = []
    for pt in (points_m or ()):
        if not isinstance(pt, (list, tuple)) or len(pt) != 3:
            continue
        coords = [_safe_float(c) for c in pt]
        if all(c is not None for c in coords):
            valid.append(coords)
    if not valid:
        return None, None
    lo_m = [min(p[i] for p in valid) for i in range(3)]
    hi_m = [max(p[i] for p in valid) for i in range(3)]
    lo_mm = [_norm_zero(round(v * 1000.0, 1)) for v in lo_m]
    hi_mm = [_norm_zero(round(v * 1000.0, 1)) for v in hi_m]
    lo_i = [int(round(v * 1000.0)) for v in lo_m]
    hi_i = [int(round(v * 1000.0)) for v in hi_m]
    text = f"[{lo_i[0]}..{hi_i[0]},{lo_i[1]}..{hi_i[1]},{lo_i[2]}..{hi_i[2]}]"
    return dict(min=lo_mm, max=hi_mm), text


def _build_lightweight_contact_scene(bound):
    """Build a minimal MuJoCo contact-query scene from bound receipts when full Scene load is unavailable."""
    try:
        import mujoco
        import numpy as np

        model_path = bound.get("model")
        config = bound.get("config") or {}
        coupling = bound.get("coupling")
        values = bound.get("values")
        if not model_path or not isinstance(coupling, dict) or not isinstance(values, dict):
            return None
        m = mujoco.MjModel.from_xml_path(str(model_path))
        model_cfg = config.get("model") or {}

        def _descendants(root_id):
            out = [int(root_id)]
            for bid in range(1, m.nbody):
                if bid == root_id:
                    continue
                cur = bid
                while cur > 0 and cur != root_id:
                    cur = int(m.body_parentid[cur])
                if cur == root_id:
                    out.append(int(bid))
            return out

        free_objs = []
        for row in (model_cfg.get("objects") or ()):
            if not isinstance(row, dict):
                continue
            oid = row.get("id")
            bname = row.get("body")
            if not oid or not bname:
                continue
            bid = int(m.body(bname).id)
            free_jnt = row.get("free_joint")
            free_id = int(m.joint(free_jnt).id) if free_jnt else None
            free_objs.append(dict(id=str(oid), body_id=bid, body_ids=_descendants(bid), free_id=free_id))

        observed = list(free_objs)
        seen = {o["id"] for o in observed}
        for row in (model_cfg.get("observed_static_entities") or ()):
            if not isinstance(row, dict):
                continue
            oid = row.get("id")
            bname = row.get("body")
            if not oid or not bname or str(oid) in seen:
                continue
            bid = int(m.body(bname).id)
            observed.append(dict(id=str(oid), body_id=bid, body_ids=_descendants(bid), free_id=None))
            seen.add(str(oid))

        if not free_objs:
            return None

        binding = _LightweightContactScene()
        binding.objects = free_objs
        sc = _LightweightContactScene()
        sc.m = m
        sc.b = binding
        sc.observed_entities = observed
        sc.coupling_contract = coupling
        sc.coupling_arrays = values

        reset_doc = bound.get("reset")
        reset_path = bound.get("reset_path")
        if isinstance(reset_doc, dict) and reset_path is not None and isinstance(reset_doc.get("arrays"), dict):
            try:
                arr_path = (Path(reset_path).parent / reset_doc["arrays"]["path"]).resolve(strict=True)
                saved = arrays(arr_path)
                state = np.asarray(saved.get("integration_state"), dtype=np.float64)
                if (state.shape == (mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION),)
                        and np.isfinite(state).all()):
                    sc.reset = state
            except Exception:
                pass
        return sc
    except Exception:
        return None


def discover_object_contact_pairs_for_bound(bound, *, scene=None):
    """Best-effort label-free discovery of physical object-object contact pairs from reference geometry."""
    try:
        from library.object_contacts import bind_object_contact_pairs
    except Exception:
        return []
    if scene is not None:
        try:
            pairs = bind_object_contact_pairs(scene)
            return list(pairs) if isinstance(pairs, (list, tuple)) else []
        except Exception:
            return []
    loaded_scene = None
    try:
        from library.bimanual import Scene

        clip_path = bound.get("clip")
        config_path = bound.get("config_path")
        reference_path = bound.get("reference")
        if clip_path and config_path and reference_path:
            loaded_scene = Scene(Path(clip_path).parent, config_path, reference_path)
    except Exception:
        loaded_scene = _build_lightweight_contact_scene(bound)
    if loaded_scene is None:
        return []
    try:
        pairs = bind_object_contact_pairs(loaded_scene)
        return list(pairs) if isinstance(pairs, (list, tuple)) else []
    except Exception:
        return []


def format_contact_pair_relation(pair):
    """Format one discovered physical object-object contact pair into a source-labeled factual record."""
    if not isinstance(pair, dict):
        return None
    wid = _clean_inline(pair.get("working_entity"))
    tid = _clean_inline(pair.get("target_entity"))
    if not wid or not tid:
        return None

    clean_intervals = []
    interval_tokens = []
    for row in (pair.get("intervals_s") or ()):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            continue
        lo, hi = _safe_float(row[0]), _safe_float(row[1])
        if lo is None or hi is None:
            continue
        lo_r, hi_r = _norm_zero(round(lo, 4)), _norm_zero(round(hi, 4))
        clean_intervals.append([lo_r, hi_r])
        interval_tokens.append(f"{lo:.2f}..{hi:.2f}s")

    stroke_m = _safe_float(pair.get("ref_tangential_stroke_m"))
    stroke_mm = _norm_zero(round(stroke_m * 1000.0, 1)) if stroke_m is not None else None

    witnesses = pair.get("working_witnesses_local_m") or ()
    work_pt = pair.get("working_point_local_m")
    work_pt_mm = None
    if isinstance(work_pt, (list, tuple)) and len(work_pt) == 3:
        coords = [_safe_float(c) for c in work_pt]
        if all(c is not None for c in coords):
            work_pt_mm = [_norm_zero(round(c * 1000.0, 1)) for c in coords]

    bbox_pts = list(witnesses) if witnesses else ([work_pt] if work_pt is not None else [])
    working_bbox_struct, working_bbox_text = _format_bbox_local_mm(bbox_pts)
    target_path_bbox_struct, _ = _format_bbox_local_mm(pair.get("ref_work_in_target_m") or ())

    is_static_target = bool(pair.get("is_static_target", False))
    motion_active = bool(pair.get("motion_active", False))

    details = []
    if interval_tokens:
        iv_str = ", ".join(interval_tokens[:4])
        if len(interval_tokens) > 4:
            iv_str += f", +{len(interval_tokens) - 4} more"
        details.append(f"active=[{iv_str}]")
    if stroke_mm is not None:
        details.append(f"ref_working_travel={stroke_mm:.1f}mm")
    if working_bbox_text is not None:
        details.append(f"working_bbox_local_mm={working_bbox_text}")
    if is_static_target:
        details.append("target_kind=static")

    body = f"{wid}->{tid}" + (f" {', '.join(details)}" if details else "")
    summary = f"Physical object-object contact [source: inferred_from_reference_geometry]: {body}."

    record = dict(
        source="inferred_from_reference_geometry",
        kind="physical_object_contact",
        id=str(pair.get("id") or f"obj_contact:{wid}:{tid}"),
        working_entity=wid,
        target_entity=tid,
        is_static_target=is_static_target,
        intervals_s=clean_intervals,
        ref_working_travel_mm=stroke_mm,
        motion_active=motion_active,
        summary=summary,
    )
    if work_pt_mm is not None:
        record["working_point_local_mm"] = work_pt_mm
    if working_bbox_struct is not None:
        record["working_bbox_local_mm"] = working_bbox_struct
    if target_path_bbox_struct is not None:
        record["target_path_bbox_local_mm"] = target_path_bbox_struct
    return record


def format_declared_relation(rel, *, default_source="stage1_visual_relation"):
    """Format one declared Stage-1/authoring entity relation into a source-labeled factual record."""
    if not isinstance(rel, dict):
        return None
    outer_source = _clean_inline(rel.get("source"))
    raw = rel["relation"] if isinstance(rel.get("relation"), dict) else rel
    if not isinstance(raw, dict):
        return None

    subject = _clean_inline(raw.get("subject"))
    predicate = _clean_inline(raw.get("relation") or raw.get("kind") or raw.get("predicate"))
    obj_end = _clean_inline(raw.get("object") or raw.get("target"))
    phase = _clean_inline(raw.get("phase"))
    evidence = _clean_inline(raw.get("evidence"))
    note = _clean_inline(raw.get("note"), max_len=120).replace('"', "'")
    source = _clean_inline(raw.get("source")) or outer_source or default_source

    if not subject or not obj_end or (not predicate and not note):
        return None

    core = f"{subject} {predicate} {obj_end}" if predicate else f"{subject}->{obj_end}"
    meta_parts = []
    if phase:
        meta_parts.append(f"phase={phase}")
    if evidence:
        meta_parts.append(f"evidence={evidence}")
    if note:
        meta_parts.append(f'note="{note}"')
    suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
    summary = f"Declared entity relation [source: {source}]: {core}{suffix}."

    record = dict(
        source=source,
        kind="declared_entity_relation",
        subject=subject,
        relation=predicate,
        object=obj_end,
        summary=summary,
    )
    if phase:
        record["phase"] = phase
    if evidence:
        record["evidence"] = evidence
    if note:
        record["note"] = note
    return record


def extract_element_relations(request_path, bound, *, input_manifest_doc=None, contact_pairs=None, scene=None):
    """Collect deduplicated, explicitly source-labeled physical contact and Stage-1 entity relations."""
    req_dir = Path(request_path).resolve().parent if request_path is not None else None
    request_doc = bound.get("request") if isinstance(bound.get("request"), dict) else {}

    if input_manifest_doc is None and bound.get("input_manifest") is not None:
        try:
            input_manifest_doc = read(bound["input_manifest"])
        except Exception:
            input_manifest_doc = {}
    if not isinstance(input_manifest_doc, dict):
        input_manifest_doc = {}

    prep_path = Path(bound["preparation"]).resolve() if bound.get("preparation") is not None else None
    prep_doc = {}
    if prep_path is not None and prep_path.is_file():
        try:
            prep_doc = read(prep_path)
        except Exception:
            prep_doc = {}

    frontend_doc = bound.get("frontend") if isinstance(bound.get("frontend"), dict) else None
    frontend_path = Path(bound["frontend_manifest"]).resolve() if bound.get("frontend_manifest") is not None else None
    if frontend_doc is None:
        if frontend_path is not None and frontend_path.is_file():
            try:
                frontend_doc = read(frontend_path)
            except Exception:
                frontend_doc = {}
        elif prep_path is not None and isinstance(prep_doc.get("frontend_manifest"), dict):
            f_doc, f_str = _try_read_ref(prep_doc.get("frontend_manifest"), prep_path.parent)
            frontend_doc = f_doc if isinstance(f_doc, dict) else {}
            frontend_path = Path(f_str) if f_str else None
        else:
            frontend_doc = {}

    input_mode = str(frontend_doc.get("input_source_mode") or "")
    is_mocap = input_mode == "optional_mocap_frontend"
    default_stage1_source = (
        "stage1_authoring_relation"
        if input_mode in ("optional_mocap_frontend", "rgbd_frontend")
        else "stage1_visual_relation"
    )

    results = []

    # 1. Auto-discovered physical object-object contact interactions [source: inferred_from_reference_geometry].
    raw_pairs = list(contact_pairs) if contact_pairs is not None else discover_object_contact_pairs_for_bound(bound, scene=scene)
    sorted_pairs = sorted(
        (p for p in raw_pairs if isinstance(p, dict)),
        key=lambda p: (str(p.get("working_entity") or ""), str(p.get("target_entity") or "")),
    )
    seen_contacts = set()
    for pair in sorted_pairs:
        formatted = format_contact_pair_relation(pair)
        if formatted is None:
            continue
        ckey = (formatted["working_entity"], formatted["target_entity"])
        if ckey in seen_contacts:
            continue
        seen_contacts.add(ckey)
        results.append(formatted)
        if len(seen_contacts) >= 8:
            break

    # 2. Declared Stage-1 / authoring entity relations from INPUT_MANIFEST / VIDEO_SEMANTIC_SPEC / FRONTEND_MANIFEST / HINTS.
    declared_sources = []
    intent_doc = input_manifest_doc.get("intent") if isinstance(input_manifest_doc.get("intent"), dict) else {}
    if isinstance(intent_doc.get("relations"), list):
        declared_sources.append((intent_doc["relations"], default_stage1_source))
    if isinstance(input_manifest_doc.get("relations"), list):
        declared_sources.append((input_manifest_doc["relations"], default_stage1_source))

    # Optional VIDEO_SEMANTIC_SPEC.json relations.
    sem_candidates = []
    if req_dir is not None:
        sem_candidates.append((request_doc.get("video_semantic_spec"), req_dir))
    if prep_path is not None:
        sem_candidates.append((prep_doc.get("video_semantic_spec"), prep_path.parent))
    if bound.get("input_manifest") is not None:
        sem_candidates.append((input_manifest_doc.get("video_semantic_spec"), Path(bound["input_manifest"]).resolve().parent))
    for ref_rec, base_dir in sem_candidates:
        sem_doc, _ = _try_read_ref(ref_rec, base_dir)
        if isinstance(sem_doc, dict) and isinstance(sem_doc.get("relations"), list) and sem_doc["relations"]:
            declared_sources.append((sem_doc["relations"], "stage1_authoring_relation"))
            break

    # FRONTEND_MANIFEST.json relations / pending_relations.
    if isinstance(frontend_doc.get("relations"), list):
        declared_sources.append((frontend_doc["relations"], default_stage1_source))
    if isinstance(frontend_doc.get("pending_relations"), list):
        declared_sources.append((frontend_doc["pending_relations"], default_stage1_source))

    # Fallback HINTS.json reconstruction.relations for legacy INPUT_MANIFESTs without intent.relations.
    hints_candidates = []
    if bound.get("input_manifest") is not None:
        hints_candidates.append((input_manifest_doc.get("hints"), Path(bound["input_manifest"]).resolve().parent))
    if prep_path is not None:
        hints_candidates.append((prep_doc.get("hints"), prep_path.parent))
    if frontend_path is not None and isinstance(frontend_doc.get("artifacts"), dict):
        hints_candidates.append((frontend_doc["artifacts"].get("hints"), frontend_path.parent))
    for ref_rec, base_dir in hints_candidates:
        hints_doc, _ = _try_read_ref(ref_rec, base_dir)
        if isinstance(hints_doc, dict):
            recon = hints_doc.get("reconstruction")
            if isinstance(recon, dict) and isinstance(recon.get("relations"), list) and recon["relations"]:
                reviewer = (recon.get("review") or {}).get("reviewer") if isinstance(recon.get("review"), dict) else None
                h_source = "stage1_authoring_relation" if (is_mocap or reviewer in ("optional_mocap_frontend", "pass1_intake_canonical")) else "stage1_visual_relation"
                declared_sources.append((recon["relations"], h_source))
            break

    seen_declared = set()
    for rel_list, fallback_src in declared_sources:
        for rel in rel_list:
            formatted = format_declared_relation(rel, default_source=fallback_src)
            if formatted is None:
                continue
            dkey = (
                formatted["subject"],
                formatted["relation"],
                formatted["object"],
                formatted.get("phase", ""),
            )
            if dkey in seen_declared:
                continue
            seen_declared.add(dkey)
            results.append(formatted)
            if len(seen_declared) >= 12:
                break
        if len(seen_declared) >= 12:
            break

    return results


def synthesize_task_goal(description, element_relations=()):
    """Combine base Pass-1 description with source-labeled factual element-relation clauses."""
    base = (
        f"{description} From the unaided formal reset, reproduce every published object pose track "
        "for the full reference clock under native physics and preserve physical stability."
    )
    clauses = [
        row["summary"]
        for row in (element_relations or ())
        if isinstance(row, dict) and isinstance(row.get("summary"), str) and row["summary"].strip()
    ]
    if not clauses:
        return base
    return base + "\n" + "\n".join(clauses)


def _extract_bound_task_criteria(request_path, bound, field_name):
    """Safely load, hash-verify, and validate an optional `pass1.task_criteria.v1` binding."""
    request_doc = bound.get("request") if isinstance(bound.get("request"), dict) else {}
    rec = request_doc.get(field_name)
    if not isinstance(rec, dict):
        return None
    req_dir = Path(request_path).resolve().parent
    doc, path_str = _try_read_ref(rec, req_dir)
    if not isinstance(doc, dict) or path_str is None:
        return None
    expected_sha = rec.get("sha256")
    if isinstance(expected_sha, str) and expected_sha:
        try:
            if sha256(Path(path_str)) != expected_sha:
                return None
        except Exception:
            return None
    try:
        from trajectory_harness.repair.shadow_task_evaluator import validate_task_criteria_v1
        return validate_task_criteria_v1(doc)
    except Exception:
        return None


def extract_shadow_task_criteria(request_path, bound):
    """Safely load and validate optional Pass-1 Stage-2 frozen `pass1.task_criteria.v1` for blind shadow evaluation."""
    return _extract_bound_task_criteria(request_path, bound, "task_criteria")


def extract_shadow_task_criteria_revision(request_path, bound):
    """Safely load and validate optional Pass-1 Stage-3 revised `pass1.task_criteria.v1` for side-by-side shadow evaluation."""
    return _extract_bound_task_criteria(request_path, bound, "task_criteria_revision")


STRATEGY_HANDOFF_SCHEMA = "pass1.cross_morphology_strategy_handoff.v1"
STRATEGY_HANDOFF_MAX_BYTES = 2048
STRATEGY_HANDOFF_MAX_BULLETS = 8
STRATEGY_HANDOFF_QUESTION_KEYS = (
    "must_preserve_demo_effects",
    "preferred_target_hand_hypotheses",
    "refutation_native_evidence",
)
_STRATEGY_HANDOFF_ALLOWED_KEYS = frozenset({
    "schema",
    "advisory_only",
    "binding",
    "must_verify_with_native_replay",
    *STRATEGY_HANDOFF_QUESTION_KEYS,
})


def _strategy_handoff_serialized_bytes(doc):
    return len((json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def _validate_and_normalize_strategy_handoff(raw):
    """Validate and normalize an optional, strictly non-binding Pass-1 strategy handoff sheet."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("strategy_handoff must be a JSON object")
    unknown = sorted(set(raw) - _STRATEGY_HANDOFF_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"Unsupported strategy_handoff keys: {unknown}")
    if "schema" in raw and raw["schema"] != STRATEGY_HANDOFF_SCHEMA:
        raise ValueError(f"Unsupported strategy_handoff schema: {raw['schema']!r}")
    if "advisory_only" in raw and raw["advisory_only"] is not True:
        raise ValueError("strategy_handoff.advisory_only must be True")
    if "binding" in raw and raw["binding"] is not False:
        raise ValueError("strategy_handoff.binding must be False")
    if "must_verify_with_native_replay" in raw and raw["must_verify_with_native_replay"] is not True:
        raise ValueError("strategy_handoff.must_verify_with_native_replay must be True")

    normalized_lists = {}
    for key in STRATEGY_HANDOFF_QUESTION_KEYS:
        val = raw.get(key)
        if val is None:
            normalized_lists[key] = []
            continue
        if not isinstance(val, list):
            raise ValueError(f"strategy_handoff.{key} must be a list of strings")
        cleaned = []
        seen = set()
        for item in val:
            if not isinstance(item, str):
                raise ValueError(f"strategy_handoff.{key} entries must be strings")
            text = " ".join(item.split()).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            cleaned.append(text)
            if len(cleaned) >= STRATEGY_HANDOFF_MAX_BULLETS:
                break
        normalized_lists[key] = cleaned

    if not any(normalized_lists.values()):
        return None

    doc = {
        "schema": STRATEGY_HANDOFF_SCHEMA,
        "advisory_only": True,
        "binding": False,
        "must_verify_with_native_replay": True,
        "must_preserve_demo_effects": normalized_lists["must_preserve_demo_effects"],
        "preferred_target_hand_hypotheses": normalized_lists["preferred_target_hand_hypotheses"],
        "refutation_native_evidence": normalized_lists["refutation_native_evidence"],
    }

    while _strategy_handoff_serialized_bytes(doc) > STRATEGY_HANDOFF_MAX_BYTES:
        overshoot = _strategy_handoff_serialized_bytes(doc) - STRATEGY_HANDOFF_MAX_BYTES
        longest = None
        for key in STRATEGY_HANDOFF_QUESTION_KEYS:
            for idx, text in enumerate(doc[key]):
                blen = len(text.encode("utf-8"))
                if longest is None or blen > longest[0]:
                    longest = (blen, key, idx, text)
        if longest is None:
            return None
        _, key, idx, text = longest
        if len(text) > 32:
            cut = max(6, min(len(text) - 20, (overshoot + 3) // 2 + 4))
            target_len = max(16, len(text) - cut)
            doc[key][idx] = text[:target_len].rstrip() + "..."
        else:
            drop_key = max(STRATEGY_HANDOFF_QUESTION_KEYS, key=lambda k: len(doc[k]))
            if doc[drop_key]:
                doc[drop_key].pop()
            if not any(doc[k] for k in STRATEGY_HANDOFF_QUESTION_KEYS):
                return None
    return doc


def load_optional_strategy_handoff(request_path, explicit_path=None):
    """Load optional out-of-band STRATEGY_HANDOFF.json from an explicit path or request sibling."""
    if explicit_path is not None:
        handoff_path = Path(explicit_path).resolve(strict=True)
        return _validate_and_normalize_strategy_handoff(read(handoff_path))
    sibling = Path(request_path).resolve().parent / "STRATEGY_HANDOFF.json"
    if sibling.is_file():
        return _validate_and_normalize_strategy_handoff(read(sibling))
    return None


PASS1_RISK_CLUES_SCHEMA = "pass1.risk_clues.v1"
PASS1_RISK_CLUES_FILENAME = "PASS1_RISK_CLUES.json"


def _validate_and_normalize_pass1_risk_clues(raw):
    """Validate and normalize an optional, strictly non-binding dual-bucket Pass-1 risk clues document."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("pass1_risk_clues must be a JSON object")
    if raw.get("schema") != PASS1_RISK_CLUES_SCHEMA:
        raise ValueError(f"Unsupported pass1_risk_clues schema: {raw.get('schema')!r}")
    if raw.get("advisory_only") is not True:
        raise ValueError("pass1_risk_clues.advisory_only must be True")
    if raw.get("binding") is not False:
        raise ValueError("pass1_risk_clues.binding must be False")
    if raw.get("hard_gate") is not False:
        raise ValueError("pass1_risk_clues.hard_gate must be False")

    ref_clues = raw.get("reference_driven_clues")
    if not isinstance(ref_clues, dict):
        raise ValueError("pass1_risk_clues.reference_driven_clues must be a JSON object")
    if "proves_unaided_grasp_feasibility" in ref_clues and ref_clues["proves_unaided_grasp_feasibility"] is not False:
        raise ValueError("pass1_risk_clues.reference_driven_clues.proves_unaided_grasp_feasibility must be False")
    raw_summary = ref_clues.get("summary_lines")
    if raw_summary is not None:
        if not isinstance(raw_summary, list) or not all(isinstance(item, str) for item in raw_summary):
            raise ValueError("pass1_risk_clues.reference_driven_clues.summary_lines must be a list of strings")

    unaided = raw.get("unaided_short_window_measured")
    if not isinstance(unaided, dict):
        raise ValueError("pass1_risk_clues.unaided_short_window_measured must be a JSON object")
    raw_windows = unaided.get("windows")
    if raw_windows is not None and not isinstance(raw_windows, list):
        raise ValueError("pass1_risk_clues.unaided_short_window_measured.windows must be a list")

    doc = copy.deepcopy(raw)
    doc["schema"] = PASS1_RISK_CLUES_SCHEMA
    doc["advisory_only"] = True
    doc["binding"] = False
    doc["hard_gate"] = False
    doc["reference_driven_clues"]["proves_unaided_grasp_feasibility"] = False
    if raw_summary is not None:
        doc["reference_driven_clues"]["summary_lines"] = [
            " ".join(item.split()).strip() for item in raw_summary if " ".join(item.split()).strip()
        ]
    else:
        doc["reference_driven_clues"]["summary_lines"] = []
    if raw_windows is None:
        doc["unaided_short_window_measured"]["windows"] = []
    # Reject NaN/Infinity values cleanly.
    json.dumps(doc, ensure_ascii=False, allow_nan=False)
    return doc


def load_optional_pass1_risk_clues(request_path, explicit_path=None):
    """Load optional out-of-band PASS1_RISK_CLUES.json from an explicit path or request sibling."""
    if explicit_path is not None:
        clues_path = Path(explicit_path).resolve(strict=True)
        return _validate_and_normalize_pass1_risk_clues(read(clues_path))
    sibling = Path(request_path).resolve().parent / PASS1_RISK_CLUES_FILENAME
    if sibling.is_file():
        return _validate_and_normalize_pass1_risk_clues(read(sibling))
    return None


def _resolve_and_validate_profiles(
    *,
    physics_contact_profile,
    retarget_constraints_profile,
    req_doc,
    prep_doc,
    config,
    policies,
    model_xml_path,
):
    htp_cfg = policies.get("hardware_twin_profile")
    if htp_cfg is not None:
        if not isinstance(htp_cfg, dict):
            raise ValueError("backend.scene_adapter.hardware_twin_profile must be a JSON object")
        if htp_cfg.get("physics_contact_profile") is not None and htp_cfg["physics_contact_profile"] not in PHYSICS_CONTACT_PROFILES:
            raise ValueError(f"Unsupported hardware_twin_profile.physics_contact_profile: {htp_cfg['physics_contact_profile']!r}")
        if htp_cfg.get("retarget_constraints_profile") is not None and htp_cfg["retarget_constraints_profile"] not in VALID_RETARGET_CONSTRAINTS_PROFILES:
            raise ValueError(f"Unsupported hardware_twin_profile.retarget_constraints_profile: {htp_cfg['retarget_constraints_profile']!r}")

    cfg_physics_profile = (
        (config.get("physics") or {}).get("physics_contact_profile")
        if isinstance(config.get("physics"), dict)
        else None
    )
    declared_physics = {
        src: val
        for src, val in (
            ("request", req_doc.get("physics_contact_profile")),
            ("preparation", prep_doc.get("physics_contact_profile")),
            ("scene_config", cfg_physics_profile),
        )
        if val is not None
    }
    declared_retarget = {
        src: val
        for src, val in (
            ("request", req_doc.get("retarget_constraints_profile")),
            ("preparation", prep_doc.get("retarget_constraints_profile")),
        )
        if val is not None
    }

    eff_physics_contact_profile = (
        physics_contact_profile
        or req_doc.get("physics_contact_profile")
        or prep_doc.get("physics_contact_profile")
        or cfg_physics_profile
    )
    eff_retarget_constraints_profile = (
        retarget_constraints_profile
        or req_doc.get("retarget_constraints_profile")
        or prep_doc.get("retarget_constraints_profile")
    )
    if (
        isinstance(htp_cfg, dict)
        and eff_physics_contact_profile is not None
        and eff_physics_contact_profile == htp_cfg.get("physics_contact_profile")
        and eff_retarget_constraints_profile is None
    ):
        eff_retarget_constraints_profile = htp_cfg.get("retarget_constraints_profile")

    if eff_physics_contact_profile is not None:
        if eff_physics_contact_profile not in PHYSICS_CONTACT_PROFILES:
            raise ValueError(f"Unsupported physics_contact_profile: {eff_physics_contact_profile!r}")
        for src, val in declared_physics.items():
            if val != eff_physics_contact_profile:
                raise ValueError(
                    f"Requested physics_contact_profile={eff_physics_contact_profile!r} conflicts with compiled {src}={val!r}"
                )
        if model_xml_path is not None and Path(model_xml_path).is_file():
            scene_root = ET.parse(model_xml_path).getroot()
            flag_el = scene_root.find("./option/flag")
            multiccd_val = flag_el.get("multiccd") if flag_el is not None else None
            has_r49_mesh = any(
                "elastomer_HB1_" in (m.get("name") or "") and (m.get("name") or "").endswith("_col")
                for m in scene_root.findall("./asset/mesh")
            )
            if eff_physics_contact_profile == "sharpa_se_pyrua_r49.v1" and (multiccd_val != "enable" or not has_r49_mesh):
                raise ValueError(
                    "Requested physics_contact_profile='sharpa_se_pyrua_r49.v1' conflicts with compiled scene.xml "
                    f"(multiccd={multiccd_val!r}, has_r49_elastomer_mesh={has_r49_mesh})"
                )
            if eff_physics_contact_profile == "baseline_v1" and has_r49_mesh:
                raise ValueError(
                    "Requested physics_contact_profile='baseline_v1' conflicts with compiled scene.xml containing R49 elastomer meshes"
                )
    if eff_retarget_constraints_profile is not None:
        if eff_retarget_constraints_profile not in VALID_RETARGET_CONSTRAINTS_PROFILES:
            raise ValueError(f"Unsupported retarget_constraints_profile: {eff_retarget_constraints_profile!r}")
        for src, val in declared_retarget.items():
            if val != eff_retarget_constraints_profile:
                raise ValueError(
                    f"Requested retarget_constraints_profile={eff_retarget_constraints_profile!r} conflicts with compiled {src}={val!r}"
                )
    return eff_physics_contact_profile, eff_retarget_constraints_profile, htp_cfg


def make_graph(
    request_path,
    deployment_path,
    machine,
    manifest,
    *,
    physics_contact_profile=None,
    retarget_constraints_profile=None,
):
    from trajectory_protocol.tool_policy import allowed_tools

    allowed_tools(machine)
    frozen_tools = list(dict.fromkeys(machine['repair']['tool_allowlist']))
    bound = published_receipts(request_path, deployment_path)
    config, coupling, values = (bound[key] for key in ("config", "coupling", "values"))
    deployment = read(deployment_path)
    policies = deployment["backend"]["scene_adapter"]
    policy = policies["reference_config"]["reference_evaluation"]
    if config["reference_evaluation"] != policy:
        raise ValueError("Pass-1 reproduction policy differs from the bound deployment")
    pos_target = policy.get("position_target_m", policy["position_tolerance_m"])
    rot_target = policy.get("rotation_target_rad", policy["rotation_tolerance_rad"])
    for target, limit in ((pos_target, policy["position_tolerance_m"]),
                          (rot_target, policy["rotation_tolerance_rad"])):
        if type(target) not in (int, float) or not math.isfinite(target) or not 0 < target <= limit:
            raise ValueError("Pose optimization targets must be positive and inside acceptance tolerances")
    duration = float(values["reference_time_s"][-1])
    reference_time = arrays(bound["reference"])["timestamps"]
    if (float(reference_time[0]) != 0 or float(reference_time[-1]) != duration or
            float(values["reference_time_s"][0]) != 0 or duration <= 0):
        raise ValueError("Reference and coupling must share the full zero-based source clock")
    dt = bound["dt"]
    steps = math.ceil(math.nextafter(duration / dt, -math.inf))
    native_end = steps * dt
    roundoff = steps * math.ulp(max(native_end, duration))
    max_log_speedup = policies["optimizer_policy"]["max_log_speedup"]
    max_rate, min_rate = math.exp(max_log_speedup), math.exp(-max_log_speedup)
    pause_s = .2
    simulation_steps = config["simulation"]["max_steps"]
    timing = dict(order="preserve", duration_min_s=duration/max_rate-roundoff,
                  duration_max_s=min(simulation_steps*dt, native_end/min_rate+pause_s+roundoff),
                  allow_pause=True, max_pause_s=pause_s, min_rate=min_rate, max_rate=max_rate)
    replay_reserve = math.floor(math.nextafter(timing["duration_max_s"]/dt, math.inf))
    verification_stride = max(1, round(.1/dt))
    verification_prefix_steps = [*range(verification_stride, steps, verification_stride), steps]
    window = dict(reference_start_s=0., reference_end_s=duration)
    hands, entities = coupling["hands"], coupling["entities"]
    phase_contract = coupling['phase_interaction_contract']
    if phase_contract['schema'] != PHASE_SCHEMA or set(phase_contract['entities']) != set(entities):
        raise ValueError('The active Release requires a published orthogonal phase contract')
    contact_intervals = {}
    for entity in entities:
        for span in interaction_spans(phase_contract['entities'][entity]):
            interaction = span['interaction']
            for group in interaction['load_groups']:
                for region in group:
                    lane = interaction['hand'], region, entity
                    contact_intervals.setdefault(lane, []).append(span['reference_times_s'])
    contacts = [dict(id=f'coupling_{hand}_{region}_{entity}', hand=hand, region=region,
                     entity=entity, intervals_s=contact_intervals[hand, region, entity])
                for hand, region, entity in lanes(phase_contract)]
    bounds = policies['reference_refinement']
    tol_keys = ["position_tolerance_m", "rotation_tolerance_rad"]
    for extra in ("stationary_position_tolerance_m", "stationary_rotation_tolerance_rad"):
        if extra in policy:
            tol_keys.append(extra)
    tolerances = {entity: {key: policy[key] for key in tol_keys}
                  for entity in entities}
    conditions = []
    weights = {}
    paired = {}
    for entity, limits in tolerances.items():
        role = coupling["capture_entities"][entity]["role"]
        weight = 1. if role in ("manipulated","workpiece","task_object") else .5
        angular_scale = coupling["policy"]["evaluation"]["release_angular_velocity_tolerance_rad_s"]
        for kind, use in (("object","native_only"),("estimated","objective")):
            weights[f"{kind}:{entity}:angular_velocity_world"] = dict(
                normalization_scale=angular_scale,weight=weight,role=use)
        for metric, unit, limit, target in (
                (f"object:{entity}:position_error","m",limits["position_tolerance_m"],pos_target),
                (f"object:{entity}:rotation_error","rad",limits["rotation_tolerance_rad"],rot_target)):
            conditions.append(dict(metric=metric, unit=unit, comparison="le", value=limit,
                                   reducer="max", window=window, minimum_coverage=1.,
                                   threshold_source=policy["policy_basis"]))
            weights[metric] = dict(normalization_scale=target, target_value=target, weight=weight, role="objective")
            paired[metric] = dict(unit=unit, absolute_tolerance=limit)
    passive_joint_names = list(coupling.get("passive_joint_names") or ())
    passive_joints_contract = {}
    if passive_joint_names:
        scene_root = ET.parse(bound["model"]).getroot()
        jtype_by_name = {
            str(el.get("name") or ""): str(el.get("type") or "hinge")
            for el in scene_root.findall(".//joint")
            if el.get("name")
        }
        for jname in passive_joint_names:
            if jname not in jtype_by_name:
                raise ValueError(f"Published passive joint {jname!r} missing from compiled scene XML")
            jtype = jtype_by_name[jname]
            if jtype == "slide":
                unit, limit, target = "m", float(policy["position_tolerance_m"]), float(pos_target)
            elif jtype == "hinge":
                unit, limit, target = "rad", float(policy["rotation_tolerance_rad"]), float(rot_target)
            else:
                raise ValueError(f"Unsupported passive joint type {jtype!r} for {jname!r}")
            passive_joints_contract[jname] = dict(tolerance=limit, enforce=True)
            metric = f"joint:{jname}:position_error"
            conditions.append(dict(metric=metric, unit=unit, comparison="le", value=limit,
                                   reducer="max", window=window, minimum_coverage=1.,
                                   threshold_source=policy["policy_basis"]))
            weights[metric] = dict(normalization_scale=target, target_value=target, weight=1.0, role="objective")
            paired[metric] = dict(unit=unit, absolute_tolerance=limit)
    for relation in contacts:
        weights[f"surface:{relation['id']}:load"] = dict(
            normalization_scale=coupling["policy"]["evaluation"]["contact_force_n"],weight=1.,role="objective")

    numerical = copy.deepcopy(machine["repair"]["budget"])
    def box(radius):
        return dict(lower=[-radius]*3,upper=[radius]*3)

    # Only per-window translation/rotation bounds constrain `allowed_changes.control_permissions`.
    # Cross-window `max_cumulative_*_drift_*` fields in `repair_wrist_bounds` are observational
    # advisory references (`cumulative_drift_enforcement = "advisory_only"`), never a hidden hard gate.
    repair_wrist_bounds = policies.get("repair_wrist_bounds") if isinstance(policies.get("repair_wrist_bounds"), dict) else {}
    window_pos_bound = float(repair_wrist_bounds.get("window_translation_bound_m", .06))
    window_rot_bound = float(repair_wrist_bounds.get("window_rotation_bound_rad", .40))
    controls, basis = [], {}
    for row in config["model"]["hands"]:
        side = row["side"]
        joints = []
        for name, lo, hi in zip(row["joint_names"], row["limits"]["lower"], row["limits"]["upper"], strict=True):
            span = min(max(bounds["max_joint_delta_rad"], .6), hi-lo)
            joints.append(dict(joint=name,lower_rad=-span,upper_rad=span,independent=True))
            weights[f"control:{name}:tracking_error"] = dict(
                normalization_scale=config["simulation"]["max_tracking_error_rad"], weight=1., role="native_only")
        # A unit synergy is still limited by its underlying joint permissions.
        coefficient_bound = math.hypot(*(joint["upper_rad"] for joint in joints))
        components = min(policy["joint_basis_components"],len(joints))
        basis[side] = dict(components=components,rank_tolerance=policy["joint_basis_rank_tolerance"],
                           temporal_basis_count=numerical["representation_policy"]["temporal_basis_count"]["wrist_position"],
                           coefficient_bounds_rad=[dict(lower=-coefficient_bound,upper=coefficient_bound)]*components)
        position = box(max(bounds["wrist_translation_bound_m"], window_pos_bound))
        rotation = box(max(bounds["wrist_rotation_bound_rad"], window_rot_bound))
        controls.append(dict(hand=side,object_ids=list(entities),wrist_translation_m=position,wrist_rotation_rad=rotation,
                             object_local_translation_m=position,object_local_rotation_rad=rotation,joints=joints,
                             contact_offsets=[]))
    weights["penetration:observed_hand_contacts:max_depth"] = dict(
        normalization_scale=bounds["penetration_tolerance_m"],weight=1.,role="native_only")
    numerical["objective_policy"]["metrics"] = weights
    numerical["representation_policy"]["joint_basis_by_hand"] = basis
    input_manifest_doc = read(bound["input_manifest"])
    description = input_manifest_doc["intent"]["description"]
    element_relations = extract_element_relations(request_path, bound, input_manifest_doc=input_manifest_doc)
    goal = synthesize_task_goal(description, element_relations)
    identity = bound["identity"]
    run_key = digest(dict(request=sha256(request_path),release=manifest["release_id"],output=machine["repair"]["source_config"]))
    limits = {name:None for name in (
        "candidate_steps","native_steps","native_verifications","max_model_turns","max_tool_calls","max_jobs",
        "max_input_tokens","max_output_tokens","max_elapsed_s","max_provider_cost")}
    raw_cost_cap = ((machine.get("repair") or {}).get("budget") or {}).get("max_provider_cost")
    if raw_cost_cap is not None:
        if isinstance(raw_cost_cap, bool) or not isinstance(raw_cost_cap, (int, float)) or not math.isfinite(float(raw_cost_cap)) or float(raw_cost_cap) < 0:
            raise ValueError(f"Invalid repair.budget.max_provider_cost: {raw_cost_cap!r}")
        limits["max_provider_cost"] = float(raw_cost_cap)
    if numerical.get("mode") != "meter_only":
        raise ValueError("The generic machine must explicitly select meter_only or supply a separately frozen budget policy")
    lock = deployment_path.parent/"dependencies/LOCK_MANIFEST.json"
    files_map = manifest.get("files") or {}
    if lock.is_file():
        if "dependencies/LOCK_MANIFEST.json" not in files_map or sha256(lock) != files_map["dependencies/LOCK_MANIFEST.json"]:
            raise ValueError("Dependency lock differs from the immutable Release")
    elif "dependencies/LOCK_MANIFEST.json" in files_map:
        raise ValueError("Dependency lock differs from the immutable Release")
    else:
        lock = deployment_path.parent/"RELEASE_MANIFEST.json"
    rehearsal_handoff = extract_rehearsal_failure_handoff(request_path, bound)
    shadow_task_criteria = extract_shadow_task_criteria(request_path, bound)
    shadow_task_criteria_revision = extract_shadow_task_criteria_revision(request_path, bound)
    quality_review_doc = dict(
        preparation=file_ref(bound["preparation"]),
        reference_preview=file_ref(bound["preview"]),
        rehearsal_failure_handoff=rehearsal_handoff,
        scope="Published Pass-1 review; physical task and human review remain pending.",
    )
    if shadow_task_criteria is not None:
        quality_review_doc["shadow_task_criteria_ref"] = ref("shadow_task_criteria")
    if shadow_task_criteria_revision is not None:
        quality_review_doc["shadow_task_criteria_revision_ref"] = ref("shadow_task_criteria_revision")
    req_doc = bound.get("request") if isinstance(bound.get("request"), dict) else {}
    is_geometric_init = (
        req_doc.get("stage3_mode") == "geometric_init_v1"
        or coupling.get("rehearsal_mode") == "geometric_init_v1"
    )
    if req_doc.get("global_hand_plan") is not None:
        quality_review_doc["global_hand_plan"] = req_doc["global_hand_plan"]
    if req_doc.get("retarget_mode") is not None:
        quality_review_doc["retarget_mode"] = req_doc["retarget_mode"]
    if req_doc.get("stage3_mode") is not None or is_geometric_init:
        quality_review_doc["stage3_mode"] = req_doc.get("stage3_mode") or "geometric_init_v1"
    prep_doc = read(bound["preparation"])
    eff_physics_contact_profile, eff_retarget_constraints_profile, htp_cfg = _resolve_and_validate_profiles(
        physics_contact_profile=physics_contact_profile,
        retarget_constraints_profile=retarget_constraints_profile,
        req_doc=req_doc,
        prep_doc=prep_doc,
        config=config,
        policies=policies,
        model_xml_path=bound.get("model"),
    )
    if eff_physics_contact_profile is not None:
        quality_review_doc["physics_contact_profile"] = eff_physics_contact_profile
    if eff_retarget_constraints_profile is not None:
        quality_review_doc["retarget_constraints_profile"] = eff_retarget_constraints_profile
    for qual_key in (
        "scene_and_reset_hard_verified",
        "global_hand_kinematics_verified",
        "global_hand_geometry_verified",
        "hand_refinement_status",
    ):
        if qual_key in req_doc:
            quality_review_doc[qual_key] = req_doc[qual_key]
        elif qual_key in coupling:
            quality_review_doc[qual_key] = coupling[qual_key]
    if "hand_draft_only" in req_doc:
        quality_review_doc["hand_draft_only"] = bool(req_doc["hand_draft_only"])
    if isinstance(req_doc.get("hand_draft_diagnostics"), dict):
        quality_review_doc["hand_draft_diagnostics"] = copy.deepcopy(req_doc["hand_draft_diagnostics"])
    if isinstance(req_doc.get("publication_qualification"), dict):
        quality_review_doc["publication_qualification"] = copy.deepcopy(req_doc["publication_qualification"])
    # Forward compact evidence_preflight / evidence_tier provenance from Pass-1 into Pass-2 quality_review (SSOT fail-closed on forgery).
    from pass1.frontend.evidence_provenance import (
        enforce_manifest_provenance_integrity as _enforce_ev_integrity,
        summarize_evidence_preflight as _build_ev_preflight,
    )
    _front_manifest_doc = None
    _fm_ref = prep_doc.get("frontend_manifest") if isinstance(prep_doc, dict) else None
    if isinstance(_fm_ref, dict) and _fm_ref.get("path"):
        _fm_p = Path(bound["preparation"]).resolve().parent / _fm_ref["path"]
        if _fm_p.is_file():
            _front_manifest_doc = read(_fm_p)
    _enforce_ev_integrity(_front_manifest_doc, request_doc=req_doc if isinstance(req_doc, dict) else None)
    _ev_pre = _build_ev_preflight(manifest_doc=_front_manifest_doc, request_doc=req_doc)
    if isinstance(_ev_pre, dict):
        quality_review_doc["evidence_preflight"] = _ev_pre
        if _ev_pre.get("evidence_tier"):
            quality_review_doc["evidence_tier"] = _ev_pre["evidence_tier"]
    if bound.get("staging_director_check_path") is not None:
        quality_review_doc["staging_director_publication_check"] = file_ref(bound["staging_director_check_path"])
    if isinstance(bound.get("stage3_overview_paths"), dict):
        quality_review_doc["stage3_overview"] = dict(
            json=file_ref(bound["stage3_overview_paths"]["json"]),
            md=file_ref(bound["stage3_overview_paths"]["md"]),
        )
    if isinstance(bound.get("evidence_layers"), dict):
        quality_review_doc["formal_t0_unaided_verification"] = copy.deepcopy(
            bound["evidence_layers"].get("formal_t0_unaided_verification")
        )
        if bound.get("evidence_layers_path") is not None:
            quality_review_doc["stage3_evidence_layers"] = file_ref(bound["evidence_layers_path"])
    synced_info = bound.get("synced_human_inputs") if isinstance(bound.get("synced_human_inputs"), dict) else {}
    synced_summary = dict(
        status=synced_info.get("status", "unavailable"),
        sync_status=synced_info.get("sync_status", "unavailable_legacy_bundle"),
        keypoints_synced_verified=bool(synced_info.get("keypoints_synced_verified", False)),
        legacy_bundle=bool(synced_info.get("legacy_bundle", True)),
    )
    if isinstance(synced_info.get("metadata"), dict) and synced_info["metadata"].get("array_sha256"):
        synced_summary["array_sha256"] = copy.deepcopy(synced_info["metadata"]["array_sha256"])

    dep_manifest_doc = dict(
        bundle=file_ref(bound["bundle"]),
        preparation=file_ref(bound["preparation"]),
        geometry=file_ref(bound["geometry"]),
        coupling=file_ref(bound["coupling_path"]),
        formal_reset=file_ref(bound["reset_path"]),
        synced_human_inputs=synced_summary,
    )
    if bound.get("evidence_layers_path") is not None:
        dep_manifest_doc["stage3_evidence_layers"] = file_ref(bound["evidence_layers_path"])
    if bound.get("auto_geometry_check_path") is not None:
        dep_manifest_doc["auto_geometry_publication_check"] = file_ref(bound["auto_geometry_check_path"])
    if bound.get("staging_director_check_path") is not None:
        dep_manifest_doc["staging_director_publication_check"] = file_ref(bound["staging_director_check_path"])
    if isinstance(bound.get("stage3_overview_paths"), dict):
        dep_manifest_doc["stage3_overview"] = dict(
            json=file_ref(bound["stage3_overview_paths"]["json"]),
            md=file_ref(bound["stage3_overview_paths"]["md"]),
        )
    if bound.get("key_process_windows_path") is not None:
        dep_manifest_doc["key_process_windows"] = file_ref(bound["key_process_windows_path"])
    if isinstance(bound.get("intent_prior_paths"), dict):
        dep_manifest_doc["intent_prior"] = dict(
            json=file_ref(bound["intent_prior_paths"]["json"]),
            npz=file_ref(bound["intent_prior_paths"]["npz"]),
        )
    if bound.get("object_interaction_evidence_path") is not None:
        dep_manifest_doc["object_interaction_evidence"] = file_ref(bound["object_interaction_evidence_path"])

    hand_prior_doc = dict(
        reference=file_ref(bound["reference"]),
        synced_human_inputs_verified=synced_summary["keypoints_synced_verified"],
        synced_human_inputs_status=synced_summary["sync_status"],
    )
    coupling_evidence_doc = dict(
        status=(
            "geometric_init_unmeasured_forces"
            if is_geometric_init
            else "privileged_reference_observation"
        ),
        stage3_mode="geometric_init_v1" if is_geometric_init else req_doc.get("stage3_mode", "privileged_rehearsal"),
        geometric_init_verified=coupling.get("geometric_init_verified"),
        unaided_execution_verified=coupling.get("unaided_execution_verified", False),
        reference_fidelity_verified=coupling.get("reference_fidelity_verified"),
        unmeasured_channels=list(coupling.get("unmeasured_channels") or ()),
        channel_measurement_status=copy.deepcopy(coupling.get("channel_measurement_status")),
        contract=file_ref(bound["coupling_path"]),
        phase_interaction_contract=phase_contract,
        whole_surface_relations=contacts,
        element_relations=element_relations,
    )
    coupling_evidence_status = coupling_evidence_doc["status"]
    reference_uncertainties = (
        ["Geometric initialization provides unmeasured contact forces. Independent native replay measures execution."]
        if is_geometric_init
        else ["Privileged contact loads describe rehearsal. Independent native replay measures execution."]
    )
    wrist_limits_cfg = policies.get("wrist_physical_limits") if isinstance(policies.get("wrist_physical_limits"), dict) else {}
    wrist_profile_mode = str(wrist_limits_cfg.get("mode", "floating_wrist_unlimited"))
    physical_limits = []
    if wrist_profile_mode == "floating_wrist_bounded":
        max_force_n = float(wrist_limits_cfg["max_force_norm_n"])
        max_torque_nm = float(wrist_limits_cfg["max_torque_norm_nm"])
        if not (math.isfinite(max_force_n) and max_force_n > 0 and math.isfinite(max_torque_nm) and max_torque_nm > 0):
            raise ValueError("wrist_physical_limits requires positive finite max_force_norm_n and max_torque_norm_nm")
        limit_basis = str(wrist_limits_cfg.get("basis") or policy["policy_basis"])
        for side in hands:
            physical_limits.append(dict(
                metric=f"wrist:{side}:force_norm", unit="N", comparison="le", value=max_force_n,
                reducer="max", window=window, minimum_coverage=1., threshold_source=limit_basis,
            ))
            physical_limits.append(dict(
                metric=f"wrist:{side}:torque_norm", unit="N*m", comparison="le", value=max_torque_nm,
                reducer="max", window=window, minimum_coverage=1., threshold_source=limit_basis,
            ))
        wrist_limit_metrics = [row["metric"] for row in physical_limits]
        limit_source_refs = [ref("policy_provenance")]
        physics_scope_statement = (
            "Native unaided simulation with force-limited 6-DoF floating wrists bounded by frozen "
            "wrist force/torque limits; engineering safety envelope, not measured hardware certification."
        )
    elif wrist_profile_mode == "floating_wrist_unlimited":
        wrist_limit_metrics = []
        limit_source_refs = []
        physics_scope_statement = (
            "Native unaided simulation with floating wrists; no hardware load or task-effect claims "
            "beyond the frozen measurements."
        )
    else:
        raise ValueError(f"Unsupported wrist_physical_limits.mode: {wrist_profile_mode!r}")

    policy_provenance_doc = dict(policy=policy,deployment=file_ref(deployment_path),source="Published RGB Pass-1 contract")
    if repair_wrist_bounds:
        rwb_meta = copy.deepcopy(repair_wrist_bounds)
        rwb_meta.setdefault("cumulative_drift_enforcement", "advisory_only")
        rwb_meta.setdefault(
            "enforcement_note",
            "Only per-window window_translation_bound_m and window_rotation_bound_rad constrain allowed_changes; "
            "cross-window max_cumulative_*_drift_* values are observational advisory references only and do not impose a hidden hard gate.",
        )
        policy_provenance_doc["repair_wrist_bounds"] = rwb_meta
    if wrist_limits_cfg:
        policy_provenance_doc["wrist_physical_limits"] = copy.deepcopy(wrist_limits_cfg)
    if eff_physics_contact_profile is not None:
        policy_provenance_doc["physics_contact_profile"] = eff_physics_contact_profile
    if eff_retarget_constraints_profile is not None:
        policy_provenance_doc["retarget_constraints_profile"] = eff_retarget_constraints_profile
    if isinstance(htp_cfg, dict) and eff_physics_contact_profile == htp_cfg.get("physics_contact_profile"):
        policy_provenance_doc["hardware_twin_profile"] = copy.deepcopy(htp_cfg)

    docs = {
        "request": {"$json":str(request_path)},
        "source": dict(uses_egodex_labels=False,source_video=file_ref(bound["source"]),
                       reference_video=file_ref(bound["preview"])),
        "scene": {"$json":str(checked(read(bound["bundle"])["artifacts"]["config"], bound["bundle"].parent))},
        "reference_tracks": dict(clip=file_ref(bound["clip"]),trajectory=file_ref(bound["clip"].with_name("trajectory.npz"))),
        "hand_prior": hand_prior_doc,
        "dependency_lock": dict(lock=file_ref(lock)),
        "dependency_manifest": dep_manifest_doc,
        "coupling_evidence": coupling_evidence_doc,
        "quality_review": quality_review_doc,
        "policy_provenance": policy_provenance_doc,
        "episode_set": dict(episodes=[dict(request=file_ref(request_path),hands=hands,entities=entities)]),
        "task_target": dict(schema="trajectory.task_target.v1",task_description=goal,published_request_ref=ref("request"),
                            quality_review_ref=ref("quality_review"),source_evidence_refs=[ref("source"),ref("coupling_evidence")]),
        "reference_intent": dict(schema="trajectory.reference_intent.v2",reference_id="reference_"+run_key[:20],revision=1,
                                 source_video_ref=ref("source"),published_request_ref=ref("request"),scene_ref=ref("scene"),
                                 entities=entities,object_tracks_ref=ref("reference_tracks"),task_relations=[goal],
                                 contact_hypotheses=[ref("coupling_evidence")],hand_motion_prior_ref=ref("hand_prior"),
                                 timing_policy=timing,uncertainties=reference_uncertainties,
                                 authoring_receipt_ref=ref("quality_review"),dependency_manifest_ref=ref("dependency_manifest")),
        "native_contract": dict(schema="bimanual.reference_tracking.v1",entities=tolerances,contact_relations=[],
                                coupling_relations=contacts,phase_interaction_contract=phase_contract,
                                contact_basis="Whole-object regional contact with independent support and grasp load requirements.",
                                source_basis=policy["policy_basis"],progress_resolution_s=dt,error_resolution=policy["error_resolution"],
                                ranking=dict(mode="lexicographic"),integration_measure="reference",
                                **({"passive_joints": passive_joints_contract} if passive_joints_contract else {})),
        "evaluation": dict(schema="trajectory.evaluation_contract.v3",objective_scope="reference_reproduction",
                           task_target_ref=ref("task_target"),entities=entities,
                           contact_relations=[r["id"] for r in contacts],task_conditions=conditions,
                           physical_limits=physical_limits,semantic_observers=[],timing_policy=timing,native_contract_ref=ref("native_contract"),
                           recovery_policy=dict(enabled=False,physical_limits_never_relaxed=True,
                               max_recovery_actual_s=.12,min_stable_actual_s=.24,allowed_reference_intervals=[],
                               allowed_metrics=[]),
                           comparison_policy=dict(formal_keys=[
                               dict(metric=f"tracking:{metric}",direction=direction,resolution=resolution)
                               for metric,direction,resolution in (
                                   ("qualified_progress_s","maximize",dt),("worst_error_ratio","minimize",policy["error_resolution"]),
                                   ("mean_error_ratio","minimize",policy["error_resolution"]))],
                               integration_measure="reference_time",
                               qualification="Unaided full-clock world-frame pose, expected support, and sustained grasp group loads"),
                           task_end=dict(**window,require_full_reference_coverage=True,
                                         terminal_condition_ids=[row["metric"] for row in conditions]),
                           measurement_requirements=["dense_object_poses","native_every_step_numerical_safety","native_wrist_wrench"]),
        "numerical_policy": numerical,
        "physics_profile": dict(schema="trajectory.physics_profile.v1",physics_identity=identity["physics_identity"],
                                mode=wrist_profile_mode,limit_source_refs=limit_source_refs,wrist_limit_metrics=wrist_limit_metrics,
                                wrench_quantiles=[.5,.95,.99,1.],scope_statement=physics_scope_statement),
        "controller_policy": dict(schema="trajectory.controller_policy.v1",mode="agent",model_config=machine["model"],
                                  context_config=machine["context"],tool_allowlist=frozen_tools,
                                  policy_provenance_ref=ref("policy_provenance")),
        "allowed_changes": dict(schema="trajectory.allowed_changes.v1",request_artifact_ids=[{"$artifact_id":"request"}],
                                published_motion_prior_refs=[ref("reference_intent")],reference_revision_fields=[],
                                allowed_generators=["spline_mpc","dense_direct"],
                                control_permissions=controls),
        "budget_account_policy": dict(schema="trajectory.budget_account_policy.v1",mode="meter_only",account_id="account_"+run_key[:20],
                                      limits=limits,meter_definitions={name:f"Run-local durable meter for {name}." for name in limits},
                                      initial_consumed={},historical_usage_ref=None,user_pause_policy="count_elapsed",
                                      final_replay_native_steps_reserved=replay_reserve),
        "selection_policy": dict(schema="trajectory.selection_policy.v1",
                                 execution_mode="sim_commit_verified",
                                 verification_prefix_steps=verification_prefix_steps,
                                 rule_strategy=None,paired_diagnostics=dict(
                                     sampling_categories=["gpu_best","contact_critical","random_sample","search_sample"],
                                     top_k=numerical["representative_limit"],native_promotions_default=numerical["full_promotions"],
                                     native_promotions_on_disagreement=max(numerical["full_promotions"],24),false_pass_fraction_threshold=0.,
                                     metric_tolerances=paired)),
        "final_review_policy": dict(schema="trajectory.final_review_policy.v1",human_review_required=policy["human_review_required"],
                                    blind_review=True,objective_independent=True),
        "source_manifest": dict(schema="trajectory.experiment_sources.v1",release_id=manifest["release_id"],
                                scene_identity=identity["scene_identity"],physics_identity=identity["physics_identity"],
                                initial_state_sha256=bound["reset"]["state_sha256"],asset_refs=[ref("dependency_manifest")],
                                dependency_lock_ref=ref("dependency_lock"),
                                measurement_definition_refs=[ref("native_contract"),ref("coupling_evidence")],
                                source_provenance_ref=ref("source")),
    }
    if shadow_task_criteria is not None:
        docs["shadow_task_criteria"] = shadow_task_criteria
    if shadow_task_criteria_revision is not None:
        docs["shadow_task_criteria_revision"] = shadow_task_criteria_revision
    if isinstance(bound.get("stage3_overview_paths"), dict):
        ov_json_p = bound["stage3_overview_paths"]["json"]
        ov_md_p = bound["stage3_overview_paths"]["md"]
        ov_doc_val = copy.deepcopy(read(ov_json_p))
        ov_doc_val["json_file"] = {"$file": str(ov_json_p)}
        ov_doc_val["md_file"] = {"$file": str(ov_md_p)}
        docs["stage3_overview"] = ov_doc_val
        docs["source_manifest"]["asset_refs"].append(ref("stage3_overview"))
    if bound.get("key_process_windows_path") is not None:
        kpw_p = bound["key_process_windows_path"]
        kpw_doc_val = copy.deepcopy(read(kpw_p))
        kpw_doc_val["file"] = {"$file": str(kpw_p)}
        docs["key_process_windows"] = kpw_doc_val
        docs["source_manifest"]["asset_refs"].append(ref("key_process_windows"))
    if isinstance(bound.get("intent_prior_paths"), dict):
        ip_json_p = bound["intent_prior_paths"]["json"]
        ip_npz_p = bound["intent_prior_paths"]["npz"]
        ip_doc_val = copy.deepcopy(read(ip_json_p))
        ip_doc_val["arrays_path"] = str(ip_npz_p)
        ip_doc_val["json_file"] = {"$file": str(ip_json_p)}
        ip_doc_val["npz_file"] = {"$file": str(ip_npz_p)}
        docs["intent_prior"] = ip_doc_val
        docs["source_manifest"]["asset_refs"].append(ref("intent_prior"))
    docs["experiment_protocol"] = dict(
        schema="trajectory.experiment_protocol.v1",experiment_id="experiment_"+run_key[:20],protocol_revision=1,
        **{key+"_ref":ref(value) for key,value in dict(
            episode_set="episode_set",task_target="task_target",evaluation_contract="evaluation",
            initial_motion_prior="reference_intent",numerical_policy="numerical_policy",physics_profile="physics_profile",
            controller_policy="controller_policy",allowed_changes="allowed_changes",budget_account_policy="budget_account_policy",
            selection_policy="selection_policy",final_review_policy="final_review_policy",source_manifest="source_manifest").items()})
    return dict(task_description=goal,documents=docs), bound["source"]


def verified_deployment(deployment):
    manifest = read(deployment.parent/"RELEASE_MANIFEST.json")
    files_map = manifest.get("files") or {}
    if "DEPLOYMENT.json" not in files_map or files_map["DEPLOYMENT.json"] != sha256(deployment):
        raise ValueError("Deployment has changed since installation")
    dep_doc = read(deployment)
    rel_meta = dep_doc.get("hypothesis_repair_release")
    if isinstance(rel_meta, dict):
        for key in ("release_id", "catalog_digest", "protocol_digest"):
            if key in rel_meta and rel_meta[key] != manifest.get(key):
                raise ValueError("Deployment hypothesis_repair_release mismatch with RELEASE_MANIFEST.json")
    return manifest


def check_mujoco_version_parity(
    machine_doc: dict,
    *,
    allow_mismatch: bool = False,
) -> tuple[str, dict]:
    """Fail-fast check ensuring local Pass-2 worker_python matches the Pass-1 compiler MuJoCo version."""
    import mujoco

    compiler_ver = str(mujoco.__version__)
    compiler_py = str(sys.executable)
    repair = machine_doc.get("repair") if isinstance(machine_doc.get("repair"), dict) else {}
    compute = machine_doc.get("compute") if isinstance(machine_doc.get("compute"), dict) else {}
    ssh = machine_doc.get("ssh") if isinstance(machine_doc.get("ssh"), dict) else {}

    source_field = None
    worker_py_raw = None
    for field_name, cand in (
        ("repair.worker_python", repair.get("worker_python")),
        ("compute.python", compute.get("python")),
        ("python", machine_doc.get("python")),
        ("ssh.worker_python", ssh.get("worker_python")),
        ("ssh.python", ssh.get("python")),
    ):
        if isinstance(cand, str) and cand.strip():
            source_field = field_name
            worker_py_raw = cand.strip()
            break

    parity_doc: dict = {
        "compiler_python": compiler_py,
        "compiler_mujoco_version": compiler_ver,
        "worker_python": worker_py_raw,
        "worker_python_source": source_field,
        "worker_mujoco_version": None,
        "allow_mismatch_override": bool(allow_mismatch),
    }

    if not worker_py_raw:
        parity_doc["status"] = "skipped_unconfigured"
        return compiler_ver, parity_doc

    if "${" in worker_py_raw:
        parity_doc["status"] = "skipped_template_placeholder"
        return compiler_ver, parity_doc

    if "/" in worker_py_raw or Path(worker_py_raw).is_absolute():
        wp = Path(worker_py_raw)
        if not wp.is_file() or not os.access(wp, os.X_OK):
            parity_doc["status"] = "skipped_remote_host"
            return compiler_ver, parity_doc
        probe_exe = str(wp)
    else:
        found = shutil.which(worker_py_raw)
        if not found:
            parity_doc["status"] = "skipped_remote_host"
            return compiler_ver, parity_doc
        probe_exe = found

    parity_doc["resolved_worker_python"] = probe_exe
    try:
        proc = subprocess.run(
            [probe_exe, "-c", "import mujoco; print(mujoco.__version__)"],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except Exception as exc:
        parity_doc["error"] = str(exc)
        if allow_mismatch:
            parity_doc["status"] = "probe_failed_allowed_override"
            return compiler_ver, parity_doc
        raise RuntimeError(
            f"MuJoCo version parity probe failed for worker_python={probe_exe!r} "
            f"(compiler={compiler_py!r} uses mujoco=={compiler_ver}): {exc}"
        ) from exc

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        parity_doc["error"] = f"exit={proc.returncode}:{err_tail}"
        if allow_mismatch:
            parity_doc["status"] = "probe_failed_allowed_override"
            return compiler_ver, parity_doc
        raise RuntimeError(
            f"MuJoCo version parity probe failed (exit {proc.returncode}) for worker_python={probe_exe!r} "
            f"(compiler={compiler_py!r} uses mujoco=={compiler_ver}): {err_tail}"
        )

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    worker_ver = lines[-1] if lines else ""
    parity_doc["worker_mujoco_version"] = worker_ver
    if worker_ver == compiler_ver:
        parity_doc["status"] = "verified"
        return compiler_ver, parity_doc

    if allow_mismatch:
        parity_doc["status"] = "mismatch_allowed_override"
        return compiler_ver, parity_doc

    raise RuntimeError(
        f"MuJoCo version parity mismatch: Pass-1 compiler ({compiler_py}) has mujoco=={compiler_ver}, "
        f"while Pass-2 worker ({probe_exe}, from {source_field}) has mujoco=={worker_ver}. "
        f"Align environments or pass --allow-mujoco-version-mismatch to override explicitly."
    )


def _prepare_protocol_store_and_freeze(
    *,
    out: Path,
    video: Path,
    documents_path: Path,
    manifest: dict,
    machine_input_path: Path,
    deployment_path: Path,
    pipeline_root: str,
    compiler_mujoco_version: str | None = None,
    mujoco_version_parity: dict | None = None,
) -> Path:
    from trajectory_protocol.bindings import canonical, file_digest
    from trajectory_protocol.validation import validate

    store_dir = out / "store"
    store_dir.mkdir(parents=True, exist_ok=False)
    documents = read(documents_path)
    refs: dict[str, dict] = {}
    active: set[str] = set()
    paths: dict[str, str] = {}

    def resolve_doc_node(value, base=None):
        cur_base = documents_path.resolve().parent if base is None else base
        if isinstance(value, list):
            return [resolve_doc_node(v, cur_base) for v in value]
        if not isinstance(value, dict):
            return value
        if set(value) == {"$document"}:
            return materialize_document(value["$document"])
        if set(value) == {"$artifact_id"}:
            return materialize_document(value["$artifact_id"])["artifact_id"]
        if set(value) == {"$file"}:
            fpath = (cur_base / value["$file"]).resolve()
            return dict(path=str(fpath), sha256=file_digest(fpath))
        if set(value) == {"$json"}:
            fpath = (cur_base / value["$json"]).resolve()
            return resolve_doc_node(read(fpath), fpath.parent)
        resolved = {k: resolve_doc_node(v, cur_base) for k, v in value.items()}
        if resolved.get("schema") == "trajectory.evaluation_contract.v3":
            resolved["contract_digest"] = digest({k: v for k, v in resolved.items() if k != "contract_digest"})
        return resolved

    def materialize_document(name: str) -> dict:
        if name in refs:
            return refs[name]
        if name in active:
            raise ValueError("Cyclic document graph: " + name)
        active.add(name)
        value = resolve_doc_node(documents["documents"][name])
        if isinstance(value.get("schema"), str) and value["schema"].startswith("trajectory."):
            validate(value, value["schema"])
        doc_path = store_dir / "input" / f"{name}.json"
        publish(doc_path, value)
        fsha = file_digest(doc_path)
        aid = "art_" + hashlib.sha256(f"{fsha}:{doc_path.name}:document:{name}".encode("utf-8")).hexdigest()[:24]
        refs[name] = dict(artifact_id=aid, sha256=fsha, schema=value.get("schema", "unversioned"))
        paths[name] = str(doc_path)
        active.remove(name)
        return refs[name]

    for doc_name in documents["documents"]:
        materialize_document(doc_name)

    video_res = video.resolve()
    vsha = file_digest(video_res)
    v_aid = "art_" + hashlib.sha256(f"{vsha}:{video_res.name}:source-reference".encode("utf-8")).hexdigest()[:24]
    refs["video"] = dict(artifact_id=v_aid, sha256=vsha, schema="source")
    inputs: dict[str, str] = {
        "video": str(video_res),
        v_aid: str(video_res),
    }
    for doc_name, doc_info in refs.items():
        if doc_name == "video":
            continue
        doc_abs = str(Path(paths[doc_name]).resolve())
        aid = str(doc_info["artifact_id"])
        inputs[aid] = doc_abs
        inputs[doc_name] = aid
    scene_model_path = ((resolve_doc_node(documents["documents"].get("scene")) or {}).get("model") or {}).get("scene")
    if isinstance(scene_model_path, str) and scene_model_path:
        inputs.setdefault("mjcf_path", scene_model_path)

    source_task_id = f"task_{manifest['release_id'][:12]}"
    ledger_db = store_dir / "repair" / "ledger" / "state.sqlite3"
    ledger_db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(ledger_db), timeout=30.0) as db:
        db.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                seq INTEGER NOT NULL,
                state_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                task_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                event_json TEXT NOT NULL,
                PRIMARY KEY (task_id, seq)
            );
            CREATE TABLE IF NOT EXISTS requests (
                scope TEXT NOT NULL,
                id TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                response_json TEXT NOT NULL,
                PRIMARY KEY (scope, id)
            );
            CREATE TABLE IF NOT EXISTS artifacts (
                task_id TEXT NOT NULL,
                artifact_id TEXT NOT NULL,
                artifact_json TEXT NOT NULL,
                PRIMARY KEY (task_id, artifact_id)
            );
            """
        )
        for tid in ("task_default", source_task_id):
            db.execute(
                "INSERT OR IGNORE INTO tasks (id, revision, seq, state_json) VALUES (?, 0, 0, ?)",
                (tid, canonical({"task_id": tid, "artifacts": {}}).decode("utf-8")),
            )
            for doc_name, doc_info in refs.items():
                art_path = video_res if doc_name == "video" else Path(paths[doc_name]).resolve()
                art_record = {
                    "artifact_id": doc_info["artifact_id"],
                    "path": str(art_path),
                    "sha256": doc_info["sha256"],
                    "size_bytes": art_path.stat().st_size,
                    "origin": "source" if doc_name == "video" else "user",
                    "dependencies": [],
                    "metadata": {"schema": doc_info.get("schema"), "name": doc_name},
                }
                db.execute(
                    "INSERT OR REPLACE INTO artifacts (task_id, artifact_id, artifact_json) VALUES (?, ?, ?)",
                    (tid, doc_info["artifact_id"], canonical(art_record).decode("utf-8")),
                )

    publish(store_dir / "ARTIFACTS.json", refs)

    protocol = read(store_dir / "input" / "experiment_protocol.json")
    validate(protocol, "trajectory.experiment_protocol.v1")
    proto_bytes = canonical(protocol)
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()
    proto_art_path = store_dir / "repair" / "artifacts" / "experiment_protocol" / f"{proto_sha}.json"
    publish(proto_art_path, proto_bytes)
    frozen_ref = dict(
        artifact_id=refs["experiment_protocol"]["artifact_id"],
        sha256=proto_sha,
        schema=protocol.get("schema", "experiment_protocol"),
    )

    numerical = read(store_dir / "input" / "numerical_policy.json")
    validate(numerical, "BudgetPolicy")
    policy = read(store_dir / "input" / "budget_account_policy.json")
    controller = read(store_dir / "input" / "controller_policy.json")
    target = read(store_dir / "input" / "task_target.json")

    frozen_machine = read(machine_input_path)
    frozen_machine["pipeline_root"] = str(Path(pipeline_root))
    frozen_machine["inputs"] = dict(inputs)
    frozen_machine["model"] = controller["model_config"]
    frozen_machine["context"] = controller["context_config"]
    frozen_machine["goal"] = documents["task_description"]
    frozen_machine["repair"]["daemon"] = {"native_workers": numerical["native_parallel_workers"]}
    if not isinstance(frozen_machine["repair"].get("loop_policy"), dict) or any(
        v is None for v in frozen_machine["repair"]["loop_policy"].values()
    ):
        if deployment_path.is_file():
            frozen_machine["repair"]["loop_policy"] = read(deployment_path)["repair"]["loop_policy"]
    frozen_machine["repair"].update(
        tool_allowlist=controller["tool_allowlist"],
        experiment_protocol_ref=frozen_ref,
        budget_account=policy,
        budget=numerical,
        source_config=str((store_dir / "DOMAIN.json").resolve()),
        frozen_task_description=target["task_description"],
        default_pipeline="hypothesis_repair",
    )
    frozen_machine["repair"]["input_artifact_ids"] = {
        **inputs,
        **frozen_machine["repair"].get("input_artifact_ids", {}),
    }
    domain_cfg = dict(
        run_root=str(store_dir),
        pipeline_root=str(Path(pipeline_root)),
        task_id="task_default",
        inputs=inputs,
        release={k: manifest[k] for k in ("release_id", "catalog_digest", "protocol_digest")},
        repair=dict(
            default_pipeline="hypothesis_repair",
            tool_allowlist=controller["tool_allowlist"],
            experiment_protocol_ref=frozen_ref,
            budget_account=policy,
            budget=numerical,
            source_config=str((store_dir / "DOMAIN.json").resolve()),
            frozen_task_description=target["task_description"],
            input_artifact_ids=dict(inputs),
            loop_policy=frozen_machine["repair"].get("loop_policy"),
        ),
        goal=documents["task_description"],
        source_task_id=source_task_id,
    )
    publish(store_dir / "DOMAIN.json", domain_cfg)
    frozen_machine["repair"].pop("evaluation_artifact_id", None)
    frozen_machine["repair"].pop("timing_policy_source", None)
    if compiler_mujoco_version is None or mujoco_version_parity is None:
        compiler_mujoco_version, mujoco_version_parity = check_mujoco_version_parity(
            frozen_machine,
            allow_mismatch=True,
        )
    frozen_machine["compiler_mujoco_version"] = str(compiler_mujoco_version)
    frozen_machine["mujoco_version_parity"] = dict(mujoco_version_parity)
    run_machine_path = out / "RUN_MACHINE.json"
    publish(run_machine_path, frozen_machine)
    return run_machine_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("request","deployment","machine","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--strategy-handoff",type=Path,default=None,
                        help="Optional non-binding Pass-1 cross-morphology strategy handoff JSON")
    parser.add_argument("--pass1-risk-clues",type=Path,default=None,
                        help="Optional non-binding dual-bucket Pass-1 risk clues JSON")
    parser.add_argument("--physics-contact-profile", default=None, choices=list(PHYSICS_CONTACT_PROFILES),
                        help="Optional explicit physics_contact_profile (e.g. sharpa_se_pyrua_r49.v1)")
    parser.add_argument("--retarget-constraints-profile", default=None, choices=list(VALID_RETARGET_CONSTRAINTS_PROFILES),
                        help="Optional explicit retarget_constraints_profile (e.g. kinematic_bounded_v1)")
    parser.add_argument("--max-provider-cost", type=float, default=None,
                        help="Optional hard USD provider cost cap frozen into Pass-2 budget limits (default: None / unbounded)")
    parser.add_argument("--allow-mujoco-version-mismatch", action="store_true",
                        help="Explicitly override fail-fast MuJoCo version parity check between Pass-1 compiler and Pass-2 worker_python")
    args = parser.parse_args()
    request, deployment, template = (getattr(args, key).resolve(strict=True)
                                      for key in ("request","deployment","machine"))
    manifest = verified_deployment(deployment)
    manifest_path = deployment.parent / "RELEASE_MANIFEST.json"
    machine = read(template)
    compiler_mujoco_version, mujoco_version_parity = check_mujoco_version_parity(
        machine,
        allow_mismatch=bool(args.allow_mujoco_version_mismatch),
    )
    model_cfg = machine.get("model") or {}
    validate_controller_model_config(
        model_cfg,
        has_custom_models_path=bool(machine.get("models_path") or machine.get("has_custom_models_path")),
    )
    if args.max_provider_cost is not None:
        if not math.isfinite(float(args.max_provider_cost)) or float(args.max_provider_cost) < 0:
            raise ValueError(f"--max-provider-cost must be a non-negative finite number, got {args.max_provider_cost!r}")
        machine.setdefault("repair", {}).setdefault("budget", {})["max_provider_cost"] = float(args.max_provider_cost)
    remote = Path(manifest["remote_root"])
    machine["release"] = dict(manifest_path=str(manifest_path),**{key:manifest[key]
                              for key in ("release_id","catalog_digest","protocol_digest","remote_root")})
    if (remote / "harness" / "rpc_server.py").is_file() or (
        (REPO_ROOT / "harness" / "rpc_server.py").is_file() and not (remote / "harness" / "src").is_dir()
    ):
        dep_target = remote / "DEPLOYMENT.json"
        machine["compute"].update(
            source_root=str(remote),
            pipeline_root=str(remote / "pass1"),
            deployment=str(dep_target if dep_target.is_file() else deployment),
        )
    else:
        machine["compute"].update(
            source_root=str(remote / "harness/src"),
            pipeline_root=str(remote / "pipeline"),
            deployment=str(remote / "DEPLOYMENT.json"),
        )
    out = args.output.resolve()
    from trajectory_protocol.adoption import CAUSAL_LOOP_DEFAULTS
    from trajectory_protocol.schemas import LOOP_POLICY
    from trajectory_protocol.validation import validate
    loop_policy = dict(CAUSAL_LOOP_DEFAULTS, **read(deployment)["repair"]["loop_policy"])
    validate(loop_policy, LOOP_POLICY)
    machine["repair"].update(source_config=str(out/"store/DOMAIN.json"),input_artifact_ids={},
                             loop_policy=loop_policy)
    machine["repair"].pop("recovery_context",None)
    graph, video = make_graph(
        request,
        deployment,
        machine,
        manifest,
        physics_contact_profile=args.physics_contact_profile,
        retarget_constraints_profile=args.retarget_constraints_profile,
    )
    handoff = (graph.get("documents", {}).get("quality_review") or {}).get("rehearsal_failure_handoff")
    if handoff is not None:
        machine["repair"]["rehearsal_failure_handoff"] = handoff
    else:
        machine["repair"].pop("rehearsal_failure_handoff", None)
    strategy_handoff = load_optional_strategy_handoff(request, explicit_path=args.strategy_handoff)
    if strategy_handoff is not None:
        machine["repair"]["strategy_handoff"] = strategy_handoff
    else:
        machine["repair"].pop("strategy_handoff", None)
    pass1_risk_clues = load_optional_pass1_risk_clues(request, explicit_path=args.pass1_risk_clues)
    if pass1_risk_clues is not None:
        machine["repair"]["pass1_risk_clues"] = pass1_risk_clues
    else:
        machine["repair"].pop("pass1_risk_clues", None)
    out.mkdir(parents=True,exist_ok=False)
    documents = publish(out/"DOCUMENTS.json",graph)
    machine_input = publish(out/"TEMPLATE_MACHINE.json",machine)
    _prepare_protocol_store_and_freeze(
        out=out,
        video=video,
        documents_path=documents,
        manifest=manifest,
        machine_input_path=machine_input,
        deployment_path=deployment,
        pipeline_root=machine["compute"]["pipeline_root"],
        compiler_mujoco_version=compiler_mujoco_version,
        mujoco_version_parity=mujoco_version_parity,
    )
    # Materialize verified non-binding Stage 3 overview, key process windows, and read-only INTENT_PRIOR
    # into the prepared Pass 2 workspace so ctx.intent() and reviewers discover them deterministically.
    req_doc_main = read(request)
    for aux_dest_dir in (out, out / "store", out / "store" / "input"):
        if not aux_dest_dir.is_dir():
            continue
        is_store_input = aux_dest_dir == (out / "store" / "input")
        if isinstance(req_doc_main.get("stage3_overview"), dict):
            ov = req_doc_main["stage3_overview"]
            if isinstance(ov.get("json"), dict) and not is_store_input:
                shutil.copyfile(checked(ov["json"], request.parent), aux_dest_dir / "STAGE3_OVERVIEW.json")
            if isinstance(ov.get("md"), dict):
                shutil.copyfile(checked(ov["md"], request.parent), aux_dest_dir / "STAGE3_OVERVIEW.md")
        if isinstance(req_doc_main.get("key_process_windows"), dict) and not is_store_input:
            shutil.copyfile(checked(req_doc_main["key_process_windows"], request.parent), aux_dest_dir / "KEY_PROCESS_WINDOWS.json")
        if isinstance(req_doc_main.get("intent_prior"), dict):
            ip = req_doc_main["intent_prior"]
            if isinstance(ip.get("json"), dict) and isinstance(ip.get("npz"), dict):
                if not is_store_input:
                    shutil.copyfile(checked(ip["json"], request.parent), aux_dest_dir / "INTENT_PRIOR.json")
                shutil.copyfile(checked(ip["npz"], request.parent), aux_dest_dir / "INTENT_PRIOR.npz")


if __name__ == "__main__":
    main()
