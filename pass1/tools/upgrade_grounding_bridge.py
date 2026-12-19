"""Upgrade an existing Pass-1 grounding manifest & bridge into an isolated directory without mutating source files."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401

from pass1._internal.wrist_constraints import VALID_RETARGET_CONSTRAINTS_PROFILES  # noqa: E402
from pass1.bimanual_reference import VALID_STAGE3_MODES  # noqa: E402
from pass1.grounding_gate import GroundingHardGateError, evaluate_grounding_hard_gate  # noqa: E402
from pass1.scene_adapter.adapter import convert  # noqa: E402
from pass1.scene_adapter.area_contact_profile import PHYSICS_CONTACT_PROFILES  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _ref(path: Path) -> dict[str, str]:
    p = path.resolve()
    return {"path": str(p), "sha256": _sha256(p)}


def _resolve_ref_dict(record: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    out = copy.deepcopy(record)
    raw = Path(str(record["path"]))
    resolved = raw if raw.is_absolute() else (base_dir / raw).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Referenced artifact not found: {resolved}")
    if _sha256(resolved) != record["sha256"]:
        raise ValueError(f"Artifact sha256 mismatch: {resolved}")
    out["path"] = str(resolved)
    return out


def _resolve_refs_recursive(node: Any, source_base: Path) -> Any:
    if isinstance(node, list):
        return [_resolve_refs_recursive(item, source_base) for item in node]
    if isinstance(node, dict):
        if "path" in node and "sha256" in node and isinstance(node["path"], str) and isinstance(node["sha256"], str):
            raw = Path(node["path"])
            resolved = raw if raw.is_absolute() else (source_base / raw).resolve()
            out = {k: _resolve_refs_recursive(v, source_base) for k, v in node.items()}
            out["path"] = str(resolved)
            return out
        return {k: _resolve_refs_recursive(v, source_base) for k, v in node.items()}
    return node


def upgrade_grounding_and_bridge(
    *,
    input_manifest: Path,
    request_path: Path,
    output_grounding_dir: Path,
    output_bridge_dir: Path | None = None,
    deployment: Path | None = None,
    machine: Path | None = None,
    physics_contact_profile: str = "sharpa_area_contact_v1",
    retarget_constraints_profile: str = "kinematic_bounded_v1",
    retarget_mode: str = "contact_28dof",
    stage3_mode: str | None = None,
    model_cache: Path | None = None,
    allow_hand_draft_diagnostics: bool | None = None,
    render_preview: bool | None = None,
) -> dict[str, Any]:
    if physics_contact_profile not in PHYSICS_CONTACT_PROFILES:
        raise ValueError(f"Unsupported physics_contact_profile {physics_contact_profile!r}")
    if retarget_constraints_profile not in VALID_RETARGET_CONSTRAINTS_PROFILES:
        raise ValueError(f"Unsupported retarget_constraints_profile {retarget_constraints_profile!r}")

    src_manifest_path = input_manifest.resolve(strict=True)
    src_request_path = request_path.resolve(strict=True)
    src_manifest = _read_json(src_manifest_path)
    src_request = _read_json(src_request_path)

    src_prep_ref = _resolve_ref_dict(src_request["preparation"], src_request_path.parent)
    src_prep_path = Path(src_prep_ref["path"])
    src_prep = _read_json(src_prep_path)

    dep_path = deployment.resolve(strict=True) if deployment is not None else Path(
        _resolve_ref_dict(src_prep["deployment"], src_prep_path.parent)["path"]
    )
    dep_ref = _ref(dep_path)

    effective_stage3_mode = (
        stage3_mode
        or src_request.get("stage3_mode")
        or src_prep.get("stage3_mode")
        or "privileged_rehearsal"
    )
    if effective_stage3_mode not in VALID_STAGE3_MODES:
        raise ValueError(f"Unsupported stage3_mode {effective_stage3_mode!r}")

    def _detect_allow_hand_draft(doc: Any) -> bool | None:
        if not isinstance(doc, dict):
            return None
        diag = doc.get("hand_draft_diagnostics")
        if isinstance(diag, dict) and isinstance(diag.get("allow_hand_draft_diagnostics"), bool):
            return bool(diag["allow_hand_draft_diagnostics"])
        if isinstance(doc.get("allow_hand_draft_diagnostics"), bool):
            return bool(doc["allow_hand_draft_diagnostics"])
        return None

    detected_allow = _detect_allow_hand_draft(src_request)
    if detected_allow is None:
        detected_allow = _detect_allow_hand_draft(src_prep)
    if allow_hand_draft_diagnostics is None:
        eff_allow_draft = bool(detected_allow) and effective_stage3_mode == "geometric_init_v1"
    else:
        if allow_hand_draft_diagnostics and effective_stage3_mode != "geometric_init_v1":
            raise ValueError("allow_hand_draft_diagnostics=True is only permitted under stage3_mode='geometric_init_v1'")
        eff_allow_draft = bool(allow_hand_draft_diagnostics)

    out_grounding = output_grounding_dir.resolve()
    if out_grounding.exists() and any(out_grounding.iterdir()):
        raise FileExistsError(f"--output-grounding-dir must be empty or fresh: {out_grounding}")
    out_grounding.mkdir(parents=True, exist_ok=True)
    out_scene = out_grounding / "scene"

    source_base = src_manifest_path.parent
    raw_run_root = src_manifest.get("run_root")
    if isinstance(raw_run_root, str) and raw_run_root:
        rr = Path(raw_run_root)
        source_run_root = rr if rr.is_absolute() else (source_base / rr).resolve()
    else:
        source_run_root = source_base.resolve()

    upgraded_manifest = _resolve_refs_recursive(copy.deepcopy(src_manifest), source_base)
    upgraded_manifest["run_root"] = str(out_grounding)
    upgraded_manifest["reused_observations_root"] = str(source_run_root)
    upgraded_manifest["deployment"] = dep_ref
    physics_cfg = dict(upgraded_manifest.get("physics") or {})
    physics_cfg["physics_contact_profile"] = physics_contact_profile
    upgraded_manifest["physics"] = physics_cfg
    upgraded_manifest_path = _write_json(out_grounding / "INPUT_MANIFEST.json", upgraded_manifest)

    cache_dir = model_cache.resolve() if model_cache is not None else (out_grounding / "model_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    receipt = convert(
        upgraded_manifest_path,
        out_scene,
        model_cache=cache_dir,
        stage3_mode=effective_stage3_mode,
        retarget_mode=retarget_mode,
        retarget_constraints_profile=retarget_constraints_profile,
        allow_hand_draft_diagnostics=eff_allow_draft,
    )

    geom_calib_path = out_scene / "GEOMETRY_CALIBRATION.json"
    geom_calib_doc = _read_json(geom_calib_path) if geom_calib_path.is_file() else {}
    new_draft_diag = receipt.get("hand_draft_diagnostics")
    if not isinstance(new_draft_diag, dict) and isinstance(geom_calib_doc.get("hand_draft_diagnostics"), dict):
        new_draft_diag = geom_calib_doc["hand_draft_diagnostics"]

    new_bundle_ref = receipt["reference_bundle"]
    new_bundle_path = Path(_resolve_ref_dict(new_bundle_ref, out_scene)["path"])
    new_bundle = _read_json(new_bundle_path)
    coupling_ref = _resolve_ref_dict(new_bundle["artifacts"]["coupling_contract"], new_bundle_path.parent)
    coupling_doc = _read_json(Path(coupling_ref["path"]))
    refinement_doc: dict[str, Any] | None = None
    if isinstance(receipt.get("reference_refinement"), dict):
        ref_ref = _resolve_ref_dict(receipt["reference_refinement"], out_scene)
        refinement_doc = _read_json(Path(ref_ref["path"]))
    gate = evaluate_grounding_hard_gate(
        stage3_mode=effective_stage3_mode,
        scene=receipt,
        bundle=new_bundle,
        coupling=coupling_doc,
        refinement=refinement_doc,
        allow_hand_draft_diagnostics=eff_allow_draft,
    )
    if not gate["hard_gate_passed"]:
        fail_doc = {
            "schema": "pass1.upgrade_grounding_gate_failure.v1",
            "status": "hard_gate_failed",
            "stage3_mode": effective_stage3_mode,
            "receipt_stage3_mode": receipt.get("stage3_mode"),
            "allow_hand_draft_diagnostics": eff_allow_draft,
            "reason": gate["fail_reason"],
            "rehearsal": gate["rehearsal"],
            "scene_and_reset_hard_verified": gate["scene_and_reset_hard_verified"],
            "joint_limits_ok": gate["joint_limits_ok"],
            "joint_position_failures": gate["joint_position_failures"],
        }
        _write_json(out_grounding / "GROUNDING_GATE_FAILURE.json", fail_doc)
        raise GroundingHardGateError(
            gate["fail_reason"] or "Upgraded grounding failed Pass 1 Stage 3 hard gate",
            gate_result=gate,
        )
    raw_auth_prep = src_prep.get("authoring_state")
    if isinstance(raw_auth_prep, dict) and "path" in raw_auth_prep and "sha256" in raw_auth_prep:
        auth_state_ref = _resolve_ref_dict(raw_auth_prep, src_prep_path.parent)
    else:
        auth_inline = raw_auth_prep if isinstance(raw_auth_prep, dict) else upgraded_manifest["authoring_state"]
        auth_state_ref = _ref(_write_json(out_grounding / "AUTHORING_STATE.json", auth_inline))

    prep_doc = dict(
        status="preparation_complete",
        stage3_mode=effective_stage3_mode,
        retarget_mode=retarget_mode,
        physics_contact_profile=physics_contact_profile,
        retarget_constraints_profile=retarget_constraints_profile,
        reference_bundle=new_bundle_ref,
        deployment=dep_ref,
        hints=receipt["hints"],
        source_video_sha256=new_bundle["source_video_sha256"],
        formal_reset=receipt["formal_reset"],
        model=receipt["model"],
        compiled_model_sha256=receipt["compiled_model_sha256"],
        measurement_inputs=receipt["measurement_inputs"],
        native_compilations=receipt.get("native_compilations", 1),
        frontend_manifest=upgraded_manifest["frontend_manifest"],
        video_semantic_spec=upgraded_manifest["video_semantic_spec"],
        authoring_state=auth_state_ref,
        run_root=str(out_grounding),
    )
    if isinstance(src_prep.get("scene_authoring_spec"), dict):
        prep_doc["scene_authoring_spec"] = _resolve_ref_dict(src_prep["scene_authoring_spec"], src_prep_path.parent)
    if "state_ref" in src_prep:
        prep_doc["state_ref"] = src_prep["state_ref"]
    for meta_key in ("global_hand_plan", "publication_qualification", "hand_draft_only", "hand_draft_diagnostics"):
        if meta_key in src_prep:
            prep_doc[meta_key] = copy.deepcopy(src_prep[meta_key])
    for draft_flag_key in (
        "global_hand_kinematics_verified",
        "global_hand_geometry_verified",
        "scene_and_reset_hard_verified",
    ):
        if eff_allow_draft:
            prep_doc[draft_flag_key] = gate[draft_flag_key]
        elif draft_flag_key in receipt:
            prep_doc[draft_flag_key] = copy.deepcopy(receipt[draft_flag_key])
        elif isinstance(geom_calib_doc, dict) and draft_flag_key in geom_calib_doc:
            prep_doc[draft_flag_key] = copy.deepcopy(geom_calib_doc[draft_flag_key])
    if isinstance(new_draft_diag, dict):
        prep_doc["hand_draft_diagnostics"] = copy.deepcopy(new_draft_diag)
    for opt_key in (
        "task_criteria",
        "task_criteria_revision",
        "key_process_windows",
        "object_interaction_evidence",
        "semantic_grounding",
        "strategy_handoff",
        "pass1_risk_clues",
    ):
        val = src_prep.get(opt_key)
        if isinstance(val, dict) and "path" in val and "sha256" in val:
            prep_doc[opt_key] = _resolve_ref_dict(val, src_prep_path.parent)
        elif val is not None:
            prep_doc[opt_key] = _resolve_refs_recursive(copy.deepcopy(val), src_prep_path.parent)
    for nested_key in ("stage3_overview", "intent_prior"):
        if isinstance(src_prep.get(nested_key), dict):
            prep_doc[nested_key] = _resolve_refs_recursive(copy.deepcopy(src_prep[nested_key]), src_prep_path.parent)
    if "reference_layers" in new_bundle:
        prep_doc["reference_layers"] = new_bundle["reference_layers"]

    raw_auth_req = src_request.get("authoring_state")
    if isinstance(raw_auth_req, dict) and "path" in raw_auth_req and "sha256" in raw_auth_req:
        req_auth_ref = _resolve_ref_dict(raw_auth_req, src_request_path.parent)
    else:
        req_auth_ref = auth_state_ref

    req_doc = dict(
        status="awaiting_agent_trajectory",
        stage3_mode=effective_stage3_mode,
        retarget_mode=retarget_mode,
        physics_contact_profile=physics_contact_profile,
        retarget_constraints_profile=retarget_constraints_profile,
        participating_hands=list(upgraded_manifest["hands"]),
        source_video=_resolve_ref_dict(src_request["source_video"], src_request_path.parent),
        reference_video=_resolve_ref_dict(src_request["reference_video"], src_request_path.parent),
        bundle=new_bundle_ref,
        preparation=None,
        video_semantic_spec=upgraded_manifest["video_semantic_spec"],
        authoring_state=req_auth_ref,
    )
    if "state_ref" in src_request:
        req_doc["state_ref"] = src_request["state_ref"]
    for meta_key in ("global_hand_plan", "publication_qualification", "hand_draft_only", "hand_draft_diagnostics"):
        if meta_key in src_request:
            req_doc[meta_key] = copy.deepcopy(src_request[meta_key])
    for draft_flag_key in (
        "global_hand_kinematics_verified",
        "global_hand_geometry_verified",
        "scene_and_reset_hard_verified",
    ):
        if eff_allow_draft:
            req_doc[draft_flag_key] = gate[draft_flag_key]
        elif draft_flag_key in receipt:
            req_doc[draft_flag_key] = copy.deepcopy(receipt[draft_flag_key])
        elif isinstance(geom_calib_doc, dict) and draft_flag_key in geom_calib_doc:
            req_doc[draft_flag_key] = copy.deepcopy(geom_calib_doc[draft_flag_key])
    if isinstance(new_draft_diag, dict):
        req_doc["hand_draft_diagnostics"] = copy.deepcopy(new_draft_diag)
    if isinstance(src_request.get("scene_authoring_spec"), dict):
        req_doc["scene_authoring_spec"] = _resolve_ref_dict(src_request["scene_authoring_spec"], src_request_path.parent)
    eff_render_preview = isinstance(src_request.get("reference_preview"), dict) if render_preview is None else bool(render_preview)
    if eff_render_preview:
        pass1_dir = str(REPO_ROOT / "pass1")
        if pass1_dir not in sys.path:
            sys.path.append(pass1_dir)
        from pass1.bimanual_preview import render_reference

        preview_dir = out_grounding / "preview"
        preview_receipt = render_reference(Path(new_bundle_ref["path"]), preview_dir)
        new_preview_receipt_ref = _ref(preview_dir / "PREVIEW_RECEIPT.json")
        new_reference_video_ref = _ref(Path(preview_receipt["video"]["path"]))
        req_doc["reference_preview"] = new_preview_receipt_ref
        req_doc["reference_video"] = new_reference_video_ref
        prep_doc["preview"] = new_preview_receipt_ref
        prep_doc["reference_preview"] = new_preview_receipt_ref
        if (
            effective_stage3_mode != "geometric_init_v1"
            and isinstance(preview_receipt.get("privileged_rehearsal"), dict)
            and isinstance(preview_receipt["privileged_rehearsal"].get("video"), dict)
        ):
            req_doc["privileged_rehearsal_video"] = _ref(
                Path(preview_receipt["privileged_rehearsal"]["video"]["path"])
            )
    for opt_key in (
        "task_criteria",
        "task_criteria_revision",
        "key_process_windows",
        "object_interaction_evidence",
        "semantic_grounding",
        "strategy_handoff",
        "pass1_risk_clues",
    ):
        val = src_request.get(opt_key)
        if isinstance(val, dict) and "path" in val and "sha256" in val:
            req_doc[opt_key] = _resolve_ref_dict(val, src_request_path.parent)
        elif val is not None:
            req_doc[opt_key] = _resolve_refs_recursive(copy.deepcopy(val), src_request_path.parent)
    for nested_key in ("stage3_overview", "intent_prior"):
        if isinstance(src_request.get(nested_key), dict):
            req_doc[nested_key] = _resolve_refs_recursive(copy.deepcopy(src_request[nested_key]), src_request_path.parent)

    raw_formal_reset = receipt["formal_reset"]
    if isinstance(raw_formal_reset, dict) and isinstance(raw_formal_reset.get("state_sha256"), str):
        formal_reset_state_sha256 = raw_formal_reset["state_sha256"]
    else:
        formal_reset_doc = _read_json(Path(raw_formal_reset["path"]))
        formal_reset_state_sha256 = formal_reset_doc["state_sha256"]

    def _rebind_stage3_artifact(raw_ref: Any, base_dir: Path, filename: str) -> dict[str, str] | None:
        if not (isinstance(raw_ref, dict) and "path" in raw_ref and "sha256" in raw_ref):
            return None
        resolved_ref = _resolve_ref_dict(raw_ref, base_dir)
        doc = _read_json(Path(resolved_ref["path"]))
        if isinstance(doc, dict):
            doc["upgraded_from_source"] = resolved_ref
            if filename == "STAGE3_EVIDENCE_LAYERS.json":
                bindings = doc.setdefault("bindings", {})
                if isinstance(bindings, dict):
                    bindings["bundle"] = new_bundle_ref
                    bindings["compiled_model_sha256"] = receipt["compiled_model_sha256"]
                    bindings["formal_reset_state_sha256"] = formal_reset_state_sha256
                    prod_cfg = bindings.get("production_config")
                    if isinstance(prod_cfg, dict):
                        prod_cfg["stage3_mode"] = req_doc["stage3_mode"]
                        if "global_hand_plan" in req_doc:
                            prod_cfg["global_hand_plan"] = req_doc["global_hand_plan"]
            else:
                doc["bundle_sha256"] = new_bundle_ref["sha256"]
                doc["compiled_model_sha256"] = receipt["compiled_model_sha256"]
                doc["formal_reset_state_sha256"] = formal_reset_state_sha256
                if isinstance(req_doc.get("reference_preview"), dict):
                    doc["preview_receipt_sha256"] = req_doc["reference_preview"]["sha256"]
                    doc["preview_video_sha256"] = req_doc["reference_video"]["sha256"]
                if "stage3_mode" in doc:
                    doc["stage3_mode"] = req_doc["stage3_mode"]
        return _ref(_write_json(out_grounding / filename, doc))

    for s3_key, s3_file in (
        ("stage3_evidence_layers", "STAGE3_EVIDENCE_LAYERS.json"),
        ("auto_geometry_publication_check", "AUTO_GEOMETRY_PUBLICATION_CHECK.json"),
        ("staging_director_publication_check", "STAGING_DIRECTOR_PUBLICATION_CHECK.json"),
    ):
        rebound_req = _rebind_stage3_artifact(src_request.get(s3_key), src_request_path.parent, s3_file)
        if rebound_req is not None:
            req_doc[s3_key] = rebound_req
            if s3_key in src_prep:
                prep_doc[s3_key] = rebound_req
        elif s3_key in src_prep:
            rebound_prep = _rebind_stage3_artifact(src_prep.get(s3_key), src_prep_path.parent, s3_file)
            if rebound_prep is not None:
                prep_doc[s3_key] = rebound_prep

    new_prep_path = _write_json(out_grounding / "PREPARATION.json", prep_doc)
    req_doc["preparation"] = _ref(new_prep_path)
    if "reference_layers" in new_bundle:
        req_doc["reference_layers"] = new_bundle["reference_layers"]
    if effective_stage3_mode == "geometric_init_v1":
        req_doc["privileged_rehearsal_video"] = None
        req_doc["privileged_preview"] = new_bundle["artifacts"].get("privileged_preview")
    new_req_path = _write_json(out_grounding / "TRAJECTORY_REQUEST.json", req_doc)

    bridge_result: dict[str, Any] | None = None
    if output_bridge_dir is not None:
        if machine is None:
            raise ValueError("--machine is required when --output-bridge-dir is provided")
        m_path = machine.resolve(strict=True)
        out_bridge = output_bridge_dir.resolve()
        cmd = [
            sys.executable,
            "-B",
            str(REPO_ROOT / "pass1" / "tools" / "prepare_from_pass1.py"),
            "--request",
            str(new_req_path),
            "--deployment",
            str(dep_path),
            "--machine",
            str(m_path),
            "--output",
            str(out_bridge),
            "--physics-contact-profile",
            physics_contact_profile,
            "--retarget-constraints-profile",
            retarget_constraints_profile,
        ]
        for cli_flag, key_name, fallback_name in (
            ("--strategy-handoff", "strategy_handoff", "STRATEGY_HANDOFF.json"),
            ("--pass1-risk-clues", "pass1_risk_clues", "PASS1_RISK_CLUES.json"),
        ):
            raw_opt = req_doc.get(key_name)
            opt_path: Path | None = None
            if isinstance(raw_opt, dict) and isinstance(raw_opt.get("path"), str):
                cand_opt = Path(raw_opt["path"])
                if cand_opt.is_file():
                    opt_path = cand_opt
            elif (src_request_path.parent / fallback_name).is_file():
                opt_path = (src_request_path.parent / fallback_name).resolve()
            if opt_path is not None:
                cmd.extend([cli_flag, str(opt_path)])
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        bridge_result = {
            "output_bridge_dir": str(out_bridge),
            "run_machine": str(out_bridge / "RUN_MACHINE.json"),
            "documents": str(out_bridge / "DOCUMENTS.json"),
            "domain": str(out_bridge / "store" / "DOMAIN.json"),
        }

    summary = {
        "schema": "pass1.upgrade_grounding_bridge_receipt.v1",
        "source_input_manifest": _ref(src_manifest_path),
        "source_request": _ref(src_request_path),
        "physics_contact_profile": physics_contact_profile,
        "retarget_constraints_profile": retarget_constraints_profile,
        "retarget_mode": retarget_mode,
        "stage3_mode": effective_stage3_mode,
        "allow_hand_draft_diagnostics": eff_allow_draft,
        "hard_gate_passed": True,
        "rehearsal": gate["rehearsal"],
        "render_preview": eff_render_preview,
        "output_grounding_dir": str(out_grounding),
        "input_manifest": _ref(upgraded_manifest_path),
        "adapter_receipt": _ref(out_scene / "ADAPTER_RECEIPT.json"),
        "preparation": _ref(new_prep_path),
        "trajectory_request": _ref(new_req_path),
        "bridge": bridge_result,
    }
    _write_json(out_grounding / "UPGRADE_RECEIPT.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True, type=Path, help="Read-only source Pass-1 INPUT_MANIFEST.json")
    parser.add_argument("--request", required=True, type=Path, help="Read-only source Pass-1 TRAJECTORY_REQUEST.json")
    parser.add_argument("--output-grounding-dir", required=True, type=Path, help="Fresh isolated output grounding dir")
    parser.add_argument("--output-bridge-dir", type=Path, default=None, help="Fresh output dir for prepare_from_pass1.py")
    parser.add_argument("--deployment", type=Path, default=None, help="Path to DEPLOYMENT.json (defaults to source preparation deployment)")
    parser.add_argument("--machine", type=Path, default=None, help="Machine JSON template for prepare_from_pass1.py")
    parser.add_argument(
        "--physics-contact-profile",
        default="sharpa_area_contact_v1",
        choices=list(PHYSICS_CONTACT_PROFILES),
        help="Target physics contact profile (default: sharpa_area_contact_v1; supports sharpa_se_pyrua_r49.v1)",
    )
    parser.add_argument(
        "--retarget-constraints-profile",
        default="kinematic_bounded_v1",
        choices=list(VALID_RETARGET_CONSTRAINTS_PROFILES),
        help="Target retarget constraints profile (default: kinematic_bounded_v1)",
    )
    parser.add_argument("--retarget-mode", default="contact_28dof", help="Pass-1 hand retarget_mode (default: contact_28dof)")
    parser.add_argument("--stage3-mode", default=None, choices=list(VALID_STAGE3_MODES), help="Optional Stage 3 mode override")
    parser.add_argument("--model-cache", type=Path, default=None, help="Optional MuJoCo geometry cache dir")
    parser.add_argument(
        "--allow-hand-draft-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override auto-detected allow_hand_draft_diagnostics under geometric_init_v1",
    )
    parser.add_argument(
        "--render-preview",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Re-render reference preview for upgraded bundle (defaults to True when source request binds reference_preview)",
    )
    args = parser.parse_args(argv)

    result = upgrade_grounding_and_bridge(
        input_manifest=args.input_manifest,
        request_path=args.request,
        output_grounding_dir=args.output_grounding_dir,
        output_bridge_dir=args.output_bridge_dir,
        deployment=args.deployment,
        machine=args.machine,
        physics_contact_profile=args.physics_contact_profile,
        retarget_constraints_profile=args.retarget_constraints_profile,
        retarget_mode=args.retarget_mode,
        stage3_mode=args.stage3_mode,
        model_cache=args.model_cache,
        allow_hand_draft_diagnostics=args.allow_hand_draft_diagnostics,
        render_preview=args.render_preview,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
