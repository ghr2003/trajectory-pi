#!/usr/bin/env python3
"""Optional thin Mocap -> Pass 1 (Stage 1->2->3->4) & Pass 2 protocol bridge CLI.

Reuses the existing battle-tested Pass 1 & Pass 2 infrastructure without duplicating
CoACD, Sharpa SDK retargeting, T=0 calibration, privileged rehearsal, preview
rendering, or Pass 2 freezing:
  1. Stage 1 (`frontend.mocap_frontend.build_mocap_frontend`):
     Converts a verified non-EgoDex canonical mocap clip (TACO/GRAB) into a
     SHA-256-bound `FRONTEND_MANIFEST.json`, `inputs/HINTS.json`, virtual
     `source/video.mp4`, and calibrated Sharpa SDK retarget (`pass1.retarget.sharpa`).
  2. Stage 2 (`frontend.mocap_frontend.build_mocap_semantic_spec_and_state`):
     Deterministically derives `VIDEO_SEMANTIC_SPEC.json` and `AUTHORING_STATE.json`
     with 0 LLM tokens and zero task/object hardcoding.
  3. Stage 3 (`semantic_pass1.initialize` + `semantic_pass1.ground` + `semantic_pass1.publish`):
     Runs native MuJoCo assembly, CoACD decomposition/cache, `calibrate_initial_state`,
     `penetration_sweep`, privileged rehearsal (`COUPLING_CONTRACT.json`), reference
     preview video rendering, and publishes `TRAJECTORY_REQUEST.json`.
  4. Stage 4 (optional `tools/prepare_from_pass1.py` when `--machine` is provided and
     `--skip-pass2-freeze` is omitted):
     Freezes the standard Pass 2 protocol store + `RUN_MACHINE.json` consumable
     directly by `pipeline.py prepare / start`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

VALID_STAGE3_MODES = ("privileged_rehearsal", "geometric_init_v1")
VALID_RETARGET_MODES = ("auto", "contact_28dof", "legacy_video")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401

from frontend.components import artifact, read as read_json, sha
from frontend.mocap_frontend import (
    DEFAULT_IMAGE_SIZE_WH,
    INPUT_SOURCE_MODE,
    build_mocap_frontend,
    build_mocap_semantic_spec_and_state,
)
try:
    from pass1._internal.world_up_frame import VALID_SOURCE_UP_AXIS_MODES
    from pass1._internal.wrist_constraints import VALID_RETARGET_CONSTRAINTS_PROFILES
    from pass1.scene_adapter.area_contact_profile import PHYSICS_CONTACT_PROFILES
    from pass1.scene_adapter.auto_mechanism_discovery import (
        VALID_AMBIGUOUS_POLICIES,
        load_articulated_mechanisms_arg as _load_articulated_mechanisms_arg,
    )
except ImportError:
    from _internal.world_up_frame import VALID_SOURCE_UP_AXIS_MODES
    from _internal.wrist_constraints import VALID_RETARGET_CONSTRAINTS_PROFILES
    from scene_adapter.area_contact_profile import PHYSICS_CONTACT_PROFILES
    from scene_adapter.auto_mechanism_discovery import (
        VALID_AMBIGUOUS_POLICIES,
        load_articulated_mechanisms_arg as _load_articulated_mechanisms_arg,
    )
from pass1.frontend.contracts import write as write_json
try:
    from pass1.tools.geometry_preflight import (
        normalize_collision_cache_dir,
        run_geometry_preflight,
        scoped_collision_cache_dir,
    )
except ImportError:
    from tools.geometry_preflight import (
        normalize_collision_cache_dir,
        run_geometry_preflight,
        scoped_collision_cache_dir,
    )


def _parse_image_size(raw: str) -> tuple[int, int]:
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"--image-size must be WxH (e.g. 640x480), got {raw!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0 or (w % 2) != 0 or (h % 2) != 0:
        raise ValueError(f"--image-size dimensions must be positive even integers, got {raw!r}")
    return (w, h)


def _load_object_meshes_arg(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"--object-meshes file not found: {resolved}")
    data = read_json(resolved)
    if not isinstance(data, dict) or not data:
        raise ValueError("--object-meshes must be a nonempty JSON mapping {entity_id: path_or_spec}")
    return data


def _load_real_rgb_config_arg(raw: str | Path | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("{"):
        data = json.loads(text)
    else:
        resolved = Path(text).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"--real-rgb-config file not found: {resolved}")
        data = read_json(resolved)
    if not isinstance(data, dict) or not data:
        raise ValueError("--real-rgb-config must decode to a non-empty JSON object")
    return data


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _run_prepare_from_pass1(
    request_path: Path,
    deployment_path: Path,
    machine_path: Path,
    pass2_out: Path,
    *,
    draft_dir: Path | None = None,
    stage3_mode: str | None = None,
    allow_hand_draft_diagnostics: bool | None = None,
    physics_contact_profile: str | None = None,
    retarget_constraints_profile: str | None = None,
) -> dict[str, Any]:
    tool = Path(__file__).resolve().with_name("prepare_from_pass1.py")
    if not tool.is_file():
        raise FileNotFoundError(f"prepare_from_pass1.py not found at {tool}")
    dep_orig = Path(deployment_path).resolve()
    eff_dep = dep_orig
    mach_doc: dict[str, Any] = {}
    try:
        raw_mach = json.loads(Path(machine_path).read_text(encoding="utf-8"))
        if isinstance(raw_mach, dict):
            mach_doc = raw_mach
    except (OSError, json.JSONDecodeError):
        mach_doc = {}
    # Stage-4 prepare_from_pass1 requires a release-bound DEPLOYMENT.json adjacent to RELEASE_MANIFEST.json.
    # If caller passed a working host Pass-1 deployment outside the release dir, resolve compute.deployment from
    # MACHINE.json and route through upgrade_grounding_bridge.py so cryptographic release binding holds cleanly.
    if not (eff_dep.parent / "RELEASE_MANIFEST.json").is_file():
        comp_cfg = mach_doc.get("compute") if isinstance(mach_doc.get("compute"), Mapping) else {}
        cand_dep_raw = comp_cfg.get("deployment") if isinstance(comp_cfg, Mapping) else None
        if cand_dep_raw:
            cand_dep = Path(str(cand_dep_raw)).resolve()
            if cand_dep.is_file() and (cand_dep.parent / "RELEASE_MANIFEST.json").is_file():
                eff_dep = cand_dep

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    repo_root_str = str(Path(__file__).resolve().parents[2])
    comp_env = (mach_doc.get("compute") or {}).get("environment") if isinstance(mach_doc.get("compute"), Mapping) else None
    if isinstance(comp_env, Mapping):
        for ek, ev in comp_env.items():
            if not isinstance(ek, str) or ev is None:
                continue
            if ek == "PYTHONPATH":
                existing_pp = env.get("PYTHONPATH", "")
                parts = [p for p in [repo_root_str, existing_pp, str(ev)] if p]
                env["PYTHONPATH"] = os.pathsep.join(parts)
            elif ek not in env:
                env[ek] = str(ev)

    input_manifest_p = (Path(draft_dir).resolve() / "scene/INPUT_MANIFEST.json") if draft_dir is not None else None
    upgrade_tool = Path(__file__).resolve().with_name("upgrade_grounding_bridge.py")
    use_upgrade_bridge = (
        eff_dep != dep_orig
        and input_manifest_p is not None
        and input_manifest_p.is_file()
        and upgrade_tool.is_file()
    )
    if use_upgrade_bridge:
        out_grounding = Path(pass2_out).resolve() / "grounding_pyrua"
        out_bridge = Path(pass2_out).resolve() / "bridge_pyrua"
        cmd = [
            sys.executable,
            "-B",
            str(upgrade_tool),
            "--input-manifest",
            str(input_manifest_p),
            "--request",
            str(request_path),
            "--output-grounding-dir",
            str(out_grounding),
            "--output-bridge-dir",
            str(out_bridge),
            "--deployment",
            str(eff_dep),
            "--machine",
            str(machine_path),
        ]
        if stage3_mode is not None:
            cmd.extend(["--stage3-mode", str(stage3_mode)])
        if allow_hand_draft_diagnostics is True:
            cmd.append("--allow-hand-draft-diagnostics")
        elif allow_hand_draft_diagnostics is False:
            cmd.append("--no-allow-hand-draft-diagnostics")
        if physics_contact_profile is not None:
            cmd.extend(["--physics-contact-profile", physics_contact_profile])
        if retarget_constraints_profile is not None:
            cmd.extend(["--retarget-constraints-profile", retarget_constraints_profile])
        completed = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                f"upgrade_grounding_bridge.py failed (exit {completed.returncode}):\n"
                f"STDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-2000:]}"
            )
        run_machine = out_bridge / "RUN_MACHINE.json"
        store_domain = out_bridge / "store/DOMAIN.json"
        return {
            "status": "frozen",
            "mode": "upgrade_grounding_bridge",
            "output": str(Path(pass2_out).resolve()),
            "run_machine": artifact(run_machine),
            "domain_config": artifact(store_domain),
        }

    cmd = [
        sys.executable,
        "-B",
        str(tool),
        "--request",
        str(request_path),
        "--deployment",
        str(eff_dep),
        "--machine",
        str(machine_path),
        "--output",
        str(pass2_out),
    ]
    if physics_contact_profile is not None:
        cmd.extend(["--physics-contact-profile", physics_contact_profile])
    if retarget_constraints_profile is not None:
        cmd.extend(["--retarget-constraints-profile", retarget_constraints_profile])
    completed = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"prepare_from_pass1.py failed (exit {completed.returncode}):\n"
            f"STDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-2000:]}"
        )
    run_machine = pass2_out / "RUN_MACHINE.json"
    store_domain = pass2_out / "store/DOMAIN.json"
    return {
        "status": "frozen",
        "mode": "prepare_from_pass1",
        "output": str(pass2_out.resolve()),
        "run_machine": artifact(run_machine),
        "domain_config": artifact(store_domain),
    }


def prepare_mocap_pass1(
    clip_dir: str | Path,
    deployment_path: str | Path,
    out_dir: str | Path,
    *,
    scene_config: str | Path | None = None,
    object_meshes: Mapping[str, Any] | None = None,
    articulated_mechanisms: str | list[dict[str, Any]] | None = None,
    ambiguous_mechanism_policy: str = "keep_free_with_receipt",
    support_height_m: float | None = None,
    image_size_wh: tuple[int, int] = DEFAULT_IMAGE_SIZE_WH,
    real_rgb_config: Mapping[str, Any] | None = None,
    source_up_axis: str = "auto",
    stage3_mode: str = "privileged_rehearsal",
    retarget_mode: str | None = None,
    physics_contact_profile: str | None = None,
    retarget_constraints_profile: str | None = None,
    allow_hand_draft_diagnostics: bool = False,
    machine_path: str | Path | None = None,
    skip_pass2_freeze: bool = False,
    frontend_only: bool = False,
    geometry_preflight_only: bool = False,
    collision_cache_dir: str | Path | None = None,
    model_cache: str | Path | None = None,
    prefer_mujoco_render: bool = True,
    retarget_fn: Callable[[Path, Path, Path, Path], None] | None = None,
    render_video_fn: Callable[..., dict[str, Any]] | None = None,
    ground_fn: Callable[..., dict[str, Any]] | None = None,
    publish_fn: Callable[..., dict[str, Any]] | None = None,
    freeze_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Orchestrate Stage 1 -> Stage 2 -> Stage 3 -> optional Stage 4 for a canonical mocap clip."""
    import semantic_pass1

    if stage3_mode not in VALID_STAGE3_MODES:
        raise ValueError(f"Unsupported stage3_mode={stage3_mode!r}; expected one of {VALID_STAGE3_MODES}")
    if retarget_mode is not None and retarget_mode not in VALID_RETARGET_MODES:
        raise ValueError(f"Unsupported retarget_mode={retarget_mode!r}; expected one of {VALID_RETARGET_MODES}")
    if physics_contact_profile is not None and physics_contact_profile not in PHYSICS_CONTACT_PROFILES:
        raise ValueError(
            f"Unsupported physics_contact_profile={physics_contact_profile!r}; "
            f"expected one of {PHYSICS_CONTACT_PROFILES}"
        )
    if retarget_constraints_profile is not None and retarget_constraints_profile not in VALID_RETARGET_CONSTRAINTS_PROFILES:
        raise ValueError(
            f"Unsupported retarget_constraints_profile={retarget_constraints_profile!r}; "
            f"expected one of {VALID_RETARGET_CONSTRAINTS_PROFILES}"
        )
    if ambiguous_mechanism_policy not in VALID_AMBIGUOUS_POLICIES:
        raise ValueError(
            f"Unsupported ambiguous_mechanism_policy={ambiguous_mechanism_policy!r}; "
            f"expected one of {VALID_AMBIGUOUS_POLICIES}"
        )
    if allow_hand_draft_diagnostics and stage3_mode != "geometric_init_v1":
        raise ValueError("allow_hand_draft_diagnostics=True is only permitted when stage3_mode=='geometric_init_v1'")
    if geometry_preflight_only and frontend_only:
        raise ValueError("--geometry-preflight-only cannot be combined with --frontend-only")
    normalized_cache_dir = normalize_collision_cache_dir(collision_cache_dir)
    if geometry_preflight_only:
        return run_geometry_preflight(
            clip_dir,
            deployment_path,
            out_dir,
            scene_config=scene_config,
            object_meshes=object_meshes,
            articulated_mechanisms=articulated_mechanisms,
            ambiguous_mechanism_policy=ambiguous_mechanism_policy,
            support_height_m=support_height_m,
            source_up_axis=source_up_axis,
            real_rgb_config=real_rgb_config,
            physics_contact_profile=physics_contact_profile,
            collision_cache_dir=normalized_cache_dir,
        )

    started = time.monotonic()
    cdir = Path(clip_dir).resolve()
    dep = Path(deployment_path).resolve()
    out = Path(out_dir).resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)

    # Stage 1: Mocap -> standard FRONTEND_MANIFEST.json + HINTS.json + source/video.mp4 + Sharpa retarget.
    frontend_dir = out / "frontend"
    stage1 = build_mocap_frontend(
        cdir,
        dep,
        frontend_dir,
        scene_config=scene_config,
        object_meshes=object_meshes,
        articulated_mechanisms=articulated_mechanisms,
        ambiguous_mechanism_policy=ambiguous_mechanism_policy,
        support_height_m=support_height_m,
        image_size_wh=image_size_wh,
        retarget_fn=retarget_fn,
        render_video_fn=render_video_fn,
        prefer_mujoco_render=prefer_mujoco_render,
        validate_manifest=True,
        real_rgb_config=real_rgb_config,
        source_up_axis=source_up_axis,
    )
    fm_path = Path(stage1["frontend_manifest"]).resolve()
    hints_path = Path(stage1["hints"]).resolve()

    # Stage 2: Deterministic zero-LLM VIDEO_SEMANTIC_SPEC.json + AUTHORING_STATE.json.
    authoring_dir = out / "authoring"
    stage2 = build_mocap_semantic_spec_and_state(
        fm_path,
        dep,
        authoring_dir,
        clip_dir=cdir,
    )
    semantic_path = Path(stage2["semantic_path"]).resolve()
    state_path = Path(stage2["state_path"]).resolve()

    summary: dict[str, Any] = {
        "schema": "mocap_pass1_receipt.v1",
        "input_source_mode": INPUT_SOURCE_MODE,
        "uses_egodex_labels": False,
        "llm_tokens_spent": 0,
        "stage3_mode": stage3_mode,
        "retarget_mode": retarget_mode,
        "physics_contact_profile": physics_contact_profile,
        "retarget_constraints_profile": retarget_constraints_profile,
        "allow_hand_draft_diagnostics": bool(allow_hand_draft_diagnostics),
        "clip_dir": str(cdir),
        "deployment": artifact(dep),
        "frontend_manifest": artifact(fm_path),
        "hints": artifact(hints_path),
        "source_video": artifact(stage1["source_video"]),
        "video_semantic_spec": artifact(semantic_path),
        "authoring_state": artifact(state_path),
        "semantic_sha256": stage2["semantic_sha256"],
        "state_ref": stage2["state_ref"],
        "mocap_provenance": stage1["mocap_provenance"],
    }
    if stage1.get("mocap_provenance", {}).get("auto_mechanism_report"):
        summary["auto_mechanism_report"] = stage1["mocap_provenance"]["auto_mechanism_report"]
        summary["mechanism_spec"] = stage1["mocap_provenance"].get("mechanism_spec")
        summary["ambiguous_mechanism_pairs"] = stage1["mocap_provenance"].get("ambiguous_mechanism_pairs", [])
    if stage1.get("real_rgb_alignment"):
        summary["real_rgb_alignment"] = artifact(stage1["real_rgb_alignment"])
        summary["composite_mode"] = stage1.get("composite_mode")
        summary["primary_view_id"] = stage1.get("primary_view_id")
        summary["same_camera_contract_valid"] = bool(stage1.get("same_camera_contract_valid", False))

    if frontend_only:
        summary["status"] = "frontend_and_semantics_ready"
        summary["wall_seconds"] = time.monotonic() - started
        write_json(out / "MOCAP_PASS1_RECEIPT.json", summary)
        return summary

    # Stage 3: Reuse semantic_pass1.initialize + ground + publish (CoACD, T=0 calibration, rehearsal, preview).
    run_dir = out / "run"
    init_doc = semantic_pass1.initialize(fm_path, dep, run_dir)
    bound_files = init_doc["inputs"]

    draft_dir = out / "draft"
    draft_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(model_cache).resolve() if model_cache is not None else (out / "model_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    run_ground = ground_fn if ground_fn is not None else semantic_pass1.ground
    ground_kwargs: dict[str, Any] = {}
    if _accepts_kwarg(run_ground, "stage3_mode") and (ground_fn is None or stage3_mode != "privileged_rehearsal"):
        ground_kwargs["stage3_mode"] = stage3_mode
    if retarget_mode is not None and _accepts_kwarg(run_ground, "retarget_mode"):
        ground_kwargs["retarget_mode"] = retarget_mode
    if physics_contact_profile is not None:
        if not _accepts_kwarg(run_ground, "physics_contact_profile"):
            raise TypeError("ground_fn does not accept physics_contact_profile")
        ground_kwargs["physics_contact_profile"] = physics_contact_profile
    if retarget_constraints_profile is not None:
        if not _accepts_kwarg(run_ground, "retarget_constraints_profile"):
            raise TypeError("ground_fn does not accept retarget_constraints_profile")
        ground_kwargs["retarget_constraints_profile"] = retarget_constraints_profile
    if allow_hand_draft_diagnostics:
        if not _accepts_kwarg(run_ground, "allow_hand_draft_diagnostics"):
            raise TypeError("ground_fn does not accept allow_hand_draft_diagnostics=True")
        ground_kwargs["allow_hand_draft_diagnostics"] = True
    with scoped_collision_cache_dir(normalized_cache_dir) as resolved_cache_dir:
        if resolved_cache_dir is not None:
            summary["collision_cache_dir"] = str(resolved_cache_dir)
        grounding = run_ground(fm_path, dep, hints_path, semantic_path, state_path, draft_dir, cache_dir, **ground_kwargs)
    summary["grounding_status"] = grounding.get("status")
    summary["hard_gate_passed"] = bool(grounding.get("hard_gate_passed", False))
    if (draft_dir / "GROUNDING.json").is_file():
        summary["grounding"] = artifact(draft_dir / "GROUNDING.json")

    if not summary["hard_gate_passed"] or grounding.get("status") != "preview_ready":
        summary["status"] = "grounding_failed"
        summary["reason"] = grounding.get("reason") or "Stage 3 grounding/rehearsal hard gate failed"
        geom_cal = draft_dir / "scene/GEOMETRY_CALIBRATION.json"
        if geom_cal.is_file():
            summary["geometry_calibration"] = artifact(geom_cal)
        rehearsal_fail = draft_dir / "scene/reference/privileged_preview/FAILURE.json"
        if rehearsal_fail.is_file():
            summary["rehearsal_failure"] = artifact(rehearsal_fail)
        summary["wall_seconds"] = time.monotonic() - started
        write_json(out / "MOCAP_PASS1_RECEIPT.json", summary)
        return summary

    run_publish = publish_fn if publish_fn is not None else semantic_pass1.publish
    publish_kwargs: dict[str, Any] = {}
    if _accepts_kwarg(run_publish, "stage3_mode") and (publish_fn is None or stage3_mode != "privileged_rehearsal"):
        publish_kwargs["stage3_mode"] = stage3_mode
    published = run_publish(
        run_dir,
        bound_files,
        draft_dir,
        stage2["semantic_sha256"],
        stage2["state_ref"],
        **publish_kwargs,
    )
    request_rec = published["trajectory_request"]
    request_path = Path(request_rec["path"]).resolve()
    summary["status"] = "awaiting_agent_trajectory"
    summary["trajectory_request"] = request_rec
    if (draft_dir / "PREPARATION.json").is_file():
        summary["preparation"] = artifact(draft_dir / "PREPARATION.json")
    if published.get("result", {}).get("reference_video"):
        summary["reference_video"] = published["result"]["reference_video"]

    # Stage 4 (optional): Freeze Pass 2 protocol store + RUN_MACHINE.json via prepare_from_pass1.py.
    if machine_path is not None and not skip_pass2_freeze:
        m_path = Path(machine_path).resolve()
        if not m_path.is_file():
            raise FileNotFoundError(f"--machine file not found: {m_path}")
        pass2_dir = out / "pass2"
        run_freeze = freeze_fn if freeze_fn is not None else _run_prepare_from_pass1
        freeze_kwargs: dict[str, Any] = {}
        if physics_contact_profile is not None:
            if not _accepts_kwarg(run_freeze, "physics_contact_profile"):
                raise TypeError("freeze_fn does not accept physics_contact_profile")
            freeze_kwargs["physics_contact_profile"] = physics_contact_profile
        if retarget_constraints_profile is not None:
            if not _accepts_kwarg(run_freeze, "retarget_constraints_profile"):
                raise TypeError("freeze_fn does not accept retarget_constraints_profile")
            freeze_kwargs["retarget_constraints_profile"] = retarget_constraints_profile
        if _accepts_kwarg(run_freeze, "draft_dir"):
            freeze_kwargs["draft_dir"] = draft_dir
        if _accepts_kwarg(run_freeze, "stage3_mode"):
            freeze_kwargs["stage3_mode"] = stage3_mode
        if _accepts_kwarg(run_freeze, "allow_hand_draft_diagnostics"):
            freeze_kwargs["allow_hand_draft_diagnostics"] = allow_hand_draft_diagnostics
        summary["pass2"] = run_freeze(request_path, dep, m_path, pass2_dir, **freeze_kwargs)
        summary["status"] = "pass2_ready"

    summary["wall_seconds"] = time.monotonic() - started
    write_json(out / "MOCAP_PASS1_RECEIPT.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, type=Path, help="Canonical operation_library_v1 mocap clip directory")
    parser.add_argument("--deployment", required=True, type=Path, help="Path to DEPLOYMENT.json")
    parser.add_argument("--out", required=True, type=Path, help="Fresh output directory")
    parser.add_argument(
        "--scene-config",
        type=Path,
        default=None,
        help="Optional TACO/GRAB scene config.json (auto-discovered from sibling scenes/<clip>/config.json when omitted)",
    )
    parser.add_argument(
        "--object-meshes",
        type=Path,
        default=None,
        help="Optional JSON mapping {entity_id: '/abs/path/mesh.obj' | {path, scale_to_m, units, mass_kg}}",
    )
    parser.add_argument(
        "--articulated-mechanisms",
        type=str,
        default=None,
        help="Optional 'auto', JSON path, or inline JSON list declaring 1-DoF parent-child articulated mechanisms",
    )
    parser.add_argument(
        "--ambiguous-mechanism-policy",
        choices=list(VALID_AMBIGUOUS_POLICIES),
        default="keep_free_with_receipt",
        help="How to handle AMBIGUOUS pairs under --articulated-mechanisms auto (default: keep_free_with_receipt)",
    )
    parser.add_argument(
        "--support-height-m",
        type=float,
        default=None,
        help="Optional explicit worktop plane Z height in raw mocap coordinates (derived automatically if omitted)",
    )
    parser.add_argument(
        "--image-size",
        type=str,
        default=f"{DEFAULT_IMAGE_SIZE_WH[0]}x{DEFAULT_IMAGE_SIZE_WH[1]}",
        help="Virtual camera render resolution WxH (default 640x480)",
    )
    parser.add_argument(
        "--real-rgb-config",
        type=str,
        default=None,
        help="Optional path to JSON file or inline JSON object configuring real RGB alignment (OakInk2 or TACO)",
    )
    parser.add_argument(
        "--source-up-axis",
        choices=list(VALID_SOURCE_UP_AXIS_MODES),
        default="auto",
        help="World vertical up axis of the input mocap clip (default: auto; measures real camera extrinsics when available)",
    )
    parser.add_argument(
        "--stage3-mode",
        choices=list(VALID_STAGE3_MODES),
        default="privileged_rehearsal",
        help="Pass 1 Stage 3 grounding mode (default: privileged_rehearsal; or geometric_init_v1)",
    )
    parser.add_argument(
        "--retarget-mode",
        choices=list(VALID_RETARGET_MODES),
        default=None,
        help="Optional Pass 1 hand retargeting mode forwarded to semantic_pass1.ground (auto, contact_28dof, legacy_video)",
    )
    parser.add_argument(
        "--physics-contact-profile",
        choices=list(PHYSICS_CONTACT_PROFILES),
        default=None,
        help="Optional target physics contact profile forwarded natively through Stage 3 & Stage 4 (e.g. sharpa_se_pyrua_r49.v1)",
    )
    parser.add_argument(
        "--retarget-constraints-profile",
        choices=list(VALID_RETARGET_CONSTRAINTS_PROFILES),
        default=None,
        help="Optional target retarget constraints profile forwarded natively through Stage 3 & Stage 4 (e.g. demo2skill_finger_first_v1)",
    )
    parser.add_argument(
        "--allow-hand-draft-diagnostics",
        action="store_true",
        help="Downgrade hand-draft kinematic/penetration bounds to diagnostics under stage3_mode='geometric_init_v1'",
    )
    parser.add_argument(
        "--machine",
        type=Path,
        default=None,
        help="Optional machine.json template; if given (and --skip-pass2-freeze omitted), runs prepare_from_pass1.py",
    )
    parser.add_argument(
        "--skip-pass2-freeze",
        action="store_true",
        help="Stop after publishing Pass 1 TRAJECTORY_REQUEST.json without invoking prepare_from_pass1.py",
    )
    parser.add_argument(
        "--frontend-only",
        action="store_true",
        help="Stop after Stage 1 FRONTEND_MANIFEST.json and Stage 2 VIDEO_SEMANTIC_SPEC.json + AUTHORING_STATE.json",
    )
    parser.add_argument(
        "--geometry-preflight-only",
        action="store_true",
        help="Run fast pure-rigid CoACD + T=0 settling + non-hand penetration preflight only (skips hand retargeting & rendering)",
    )
    parser.add_argument(
        "--collision-cache-dir",
        type=Path,
        default=None,
        help="Optional explicit shared CoACD collision cache directory (forwarded cleanly without leaking env state)",
    )
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=None,
        help="Optional compiled MuJoCo geometry cache directory (default <out>/model_cache)",
    )
    parser.add_argument(
        "--no-mujoco-render",
        action="store_true",
        help="Disable MuJoCo offscreen GL rendering for virtual source/video.mp4 and use deterministic PIL 3D projection",
    )
    args = parser.parse_args(argv)

    result = prepare_mocap_pass1(
        args.clip,
        args.deployment,
        args.out,
        scene_config=args.scene_config,
        object_meshes=_load_object_meshes_arg(args.object_meshes),
        articulated_mechanisms=_load_articulated_mechanisms_arg(args.articulated_mechanisms),
        ambiguous_mechanism_policy=args.ambiguous_mechanism_policy,
        support_height_m=args.support_height_m,
        image_size_wh=_parse_image_size(args.image_size),
        real_rgb_config=_load_real_rgb_config_arg(args.real_rgb_config),
        source_up_axis=args.source_up_axis,
        stage3_mode=args.stage3_mode,
        retarget_mode=args.retarget_mode,
        physics_contact_profile=args.physics_contact_profile,
        retarget_constraints_profile=args.retarget_constraints_profile,
        allow_hand_draft_diagnostics=bool(args.allow_hand_draft_diagnostics),
        machine_path=args.machine,
        skip_pass2_freeze=args.skip_pass2_freeze,
        frontend_only=args.frontend_only,
        geometry_preflight_only=args.geometry_preflight_only,
        collision_cache_dir=args.collision_cache_dir,
        model_cache=args.model_cache,
        prefer_mujoco_render=not args.no_mujoco_render,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return (
        0
        if result["status"] in ("preflight_passed", "frontend_and_semantics_ready", "awaiting_agent_trajectory", "pass2_ready")
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
