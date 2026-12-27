"""Single-command local Mac Codex-subscription orchestrator for zero-secret remote GPU Pass-1.

Keeps ZERO OAuth credentials, ZERO API keys, and ZERO ``pi/node_modules`` on the remote GPU server:
  1. Remote Stage A + B (``python -m pass1.intake --stop-after-stage-b``): runs VGGT/MoGe + SAM3
     and renders compact per-object contact sheets + ``FRAME_SELECTOR_MANIFEST.json``.
  2. Local VLM Frame Selection: pulls contact sheets over SSH, runs 1 batched local Codex/OpenAI VLM
     call via ``pass1.recon.frame_selector.select_best_frames_with_vlm`` (strictly fail-closed to
     deterministic fallback on any error), and atomically pushes ``BEST_FRAMES_VLM.json`` to remote.
  3. Remote Stage C..F + Stage 1..4 (``python -m pass1.intake --resume-from-stage-c --best-frames-json ...``):
     runs Hunyuan3D-2.1, CoACD, FoundationPose, HaWoR, and read-only Stage-F MuJoCo verification.
  4. On-Demand Stage-F Prelude Host: if Stage F rejects or flags structural articulation review
     with a saved ``STAGE_F_CHECKPOINT.json``, seamlessly delegates to ``cli.scene_prelude_host``
     (zero LLM calls when Stage F passes cleanly on the first try).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from cli.scene_prelude_host import (
    _scp_pull,
    _validate_positive_int,
    _validate_positive_timeout_s,
    _validate_remote_env,
    _validate_ssh_host,
    orchestrate_remote_scene_prelude,
)
from pass1.intake.policy import DEFAULT_RECON_POLICY
from pass1.recon.asset_auditor import (
    _accept_all_audit_result,
    audit_assets_with_vlm,
    validate_remote_audit_card_path,
)
from pass1.recon.frame_selector import (
    _fallback_selection_result,
    _safe_filename_token,
    select_best_frames_with_vlm,
    validate_remote_manifest_path,
    validate_remote_sheet_path,
)
from verifier.provider_auth import DEFAULT_PROVIDER, normalize_provider, resolve_codex_credential_path

PASS1_REMOTE_HOST_RESULT_SCHEMA = "pass1.recon.pass1_remote_host_result.v1"


def _validate_remote_abs_posix(raw_path: str, *, label: str) -> str:
    if not isinstance(raw_path, str) or any(ord(c) < 32 or ord(c) == 127 for c in raw_path):
        raise ValueError(f"{label} contains unsafe characters: {raw_path!r}")
    s = raw_path.strip()
    p = PurePosixPath(s)
    if not s or not p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{label} must be an absolute POSIX path without '..': {raw_path!r}")
    return str(p)


def _validate_remote_recon_dir(raw_recon_dir: Any, safe_remote_out: str) -> str:
    """Verify remote_recon_dir from receipt stays strictly within safe_remote_out."""
    if not raw_recon_dir:
        return str(PurePosixPath(safe_remote_out) / "recon")
    cand = PurePosixPath(_validate_remote_abs_posix(str(raw_recon_dir), label="remote_recon_dir"))
    root = PurePosixPath(safe_remote_out)
    try:
        cand.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"remote_recon_dir {str(cand)!r} escapes remote_out {str(root)!r}") from exc
    return str(cand)


def _scp_push(host: str, local_src: Path, remote_dst: str, timeout_s: float = 60.0) -> str:
    """Safely stream local_src bytes to remote_dst atomically via quoted SSH stdin."""
    safe_host = _validate_ssh_host(host)
    try:
        safe_dst = _validate_remote_abs_posix(remote_dst, label="remote_dst")
    except ValueError as exc:
        raise ValueError(f"Unsafe remote push path ({exc}): {remote_dst!r}") from exc
    if str(remote_dst).strip().endswith("/"):
        raise ValueError(f"Unsafe remote push path (trailing slash): {remote_dst!r}")
    dst_posix = PurePosixPath(safe_dst)
    if not dst_posix.name:
        raise ValueError(f"Unsafe remote push path (missing filename): {remote_dst!r}")
    parent_str = str(dst_posix.parent)
    tmp_remote = str(dst_posix.with_name(f".{dst_posix.name}.tmp"))
    payload = Path(local_src).read_bytes()
    remote_cmd = (
        f"mkdir -p -- {shlex.quote(parent_str)} && "
        f"cat > {shlex.quote(tmp_remote)} && "
        f"mv -f -- {shlex.quote(tmp_remote)} {shlex.quote(str(dst_posix))}"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "--", safe_host, remote_cmd],
        input=payload,
        capture_output=True,
        timeout=float(timeout_s),
        check=False,
    )
    if proc.returncode != 0:
        err_txt = proc.stderr.decode("utf-8", errors="replace")[-600:]
        raise RuntimeError(f"SSH atomic file push failed for {safe_host}:{remote_dst}: {err_txt}")
    return str(dst_posix)


def _ssh_intake(
    *,
    host: str,
    remote_python: str,
    remote_release_dir: str,
    remote_out: str,
    cli_args: Sequence[str],
    remote_env: Mapping[str, str] | None = None,
    timeout_s: float = 3600.0,
) -> dict[str, Any]:
    """Run remote ``python -B -m pass1.intake`` and pull authoritative ``INTAKE_ROUTING_RECEIPT.json``."""
    safe_host = _validate_ssh_host(host)
    safe_out = _validate_remote_abs_posix(remote_out, label="remote_out")
    clean_env = _validate_remote_env(remote_env)
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in clean_env.items())
    arg_str = " ".join(shlex.quote(str(a)) for a in cli_args)
    remote_cmd = (
        f"cd {shlex.quote(remote_release_dir)} && "
        f"{env_prefix + ' ' if env_prefix else ''}"
        f"PYTHONPATH=. {shlex.quote(remote_python)} -B -m pass1.intake {arg_str}"
    )
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=10",
            "--",
            safe_host,
            remote_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=float(timeout_s),
        check=False,
    )
    # pass1.intake exits 0 (complete/dry_run/stopped_after_stage_b) or 2 (rejected_pre_pass2/awaiting_scene_prelude/grounding_failed).
    if proc.returncode not in (0, 2):
        raise RuntimeError(
            f"Remote pass1.intake failed with unexpected exit code {proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    receipt_remote = str(PurePosixPath(safe_out) / "INTAKE_ROUTING_RECEIPT.json")
    with tempfile.TemporaryDirectory(prefix="pass1_receipt_") as tmp_s:
        local_rec = Path(tmp_s) / "INTAKE_ROUTING_RECEIPT.json"
        try:
            _scp_pull(safe_host, receipt_remote, local_rec, timeout_s=60.0)
        except Exception as exc:
            raise RuntimeError(
                f"Remote pass1.intake (exit={proc.returncode}) did not produce {receipt_remote}: {exc}\n"
                f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
            ) from exc
        return json.loads(local_rec.read_text(encoding="utf-8"))


def orchestrate_remote_pass1(
    *,
    host: str,
    remote_python: str,
    remote_release_dir: str,
    remote_input: str,
    remote_deployment: str,
    remote_out: str,
    track: str = "auto",
    remote_meshes: str | None = None,
    remote_camera: str | None = None,
    remote_prompts_json: str | None = None,
    hand_sides: str | None = None,
    support_height_m: float | None = None,
    remote_machine: str | None = None,
    max_frames: int | None = None,
    stage3_mode: str | None = None,
    force_pass2: bool = False,
    skip_pass2_freeze: bool = False,
    remote_blender_bin: str | None = None,
    remote_coacd_cache_dir: str | None = None,
    remote_extra_env: Mapping[str, str] | None = None,
    provider: str = DEFAULT_PROVIDER,
    model: str = "gpt-6.3-astra",
    frame_selector_thinking: str = "medium",
    asset_audit_thinking: str = "medium",
    prelude_thinking: str = "medium",
    node_bin: str | None = None,
    credential_path: str | None = None,
    auth_path: str | None = None,
    base_url: str | None = None,
    enable_frame_selector_vlm: bool = True,
    frame_selector_max_candidates: int = 8,
    enable_asset_audit_vlm: bool = True,
    enable_scene_prelude: bool = True,
    scene_agent_max_turns: int = 8,
    local_artifacts_dir: str | Path | None = None,
    stage_ab_timeout_s: float = 1800.0,
    stage_c_timeout_s: float = 1800.0,
    stage_cf_timeout_s: float = 3600.0,
    prelude_op_timeout_s: float = 300.0,
    finalize_timeout_s: float = 1200.0,
    frame_selector_vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    asset_audit_vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Orchestrate full zero-secret remote Pass-1: Stage A+B -> VLM Frame Select -> Stage C -> VLM Asset Audit -> Stage D..F -> Prelude."""
    eff_stage_ab_timeout_s = _validate_positive_timeout_s(stage_ab_timeout_s, label="stage_ab_timeout_s")
    eff_stage_c_timeout_s = _validate_positive_timeout_s(stage_c_timeout_s, label="stage_c_timeout_s")
    eff_stage_cf_timeout_s = _validate_positive_timeout_s(stage_cf_timeout_s, label="stage_cf_timeout_s")
    eff_prelude_op_timeout_s = _validate_positive_timeout_s(prelude_op_timeout_s, label="prelude_op_timeout_s")
    eff_finalize_timeout_s = _validate_positive_timeout_s(finalize_timeout_s, label="finalize_timeout_s")
    eff_scene_agent_max_turns = _validate_positive_int(scene_agent_max_turns, label="scene_agent_max_turns")

    total_started = time.monotonic()
    safe_host = _validate_ssh_host(host)
    safe_remote_out = _validate_remote_abs_posix(remote_out, label="remote_out")
    prov = normalize_provider(provider)
    cred = resolve_codex_credential_path(prov, credential_path)

    remote_env: dict[str, str] = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if remote_coacd_cache_dir:
        remote_env["SPLINE_COLLISION_CACHE_DIR"] = remote_coacd_cache_dir
    if remote_blender_bin:
        remote_env["SPLINE_BLENDER_BIN"] = remote_blender_bin
    if remote_extra_env:
        remote_env.update(_validate_remote_env(remote_extra_env))
    remote_env = _validate_remote_env(remote_env)

    base_args: list[str] = [
        "--input",
        str(remote_input),
        "--deployment",
        str(remote_deployment),
        "--out",
        safe_remote_out,
        "--track",
        str(track),
        "--frame-selector-max-candidates",
        str(max(1, int(frame_selector_max_candidates))),
    ]
    if remote_meshes:
        base_args.extend(["--meshes", str(remote_meshes)])
    if remote_camera:
        base_args.extend(["--camera", str(remote_camera)])
    if remote_prompts_json:
        base_args.extend(["--prompts-json", str(remote_prompts_json)])
    if hand_sides:
        base_args.extend(["--hand-sides", str(hand_sides)])
    if support_height_m is not None:
        base_args.extend(["--support-height-m", str(support_height_m)])
    if max_frames is not None:
        base_args.extend(["--max-frames", str(int(max_frames))])
    if stage3_mode:
        base_args.extend(["--stage3-mode", str(stage3_mode)])
    if remote_blender_bin:
        base_args.extend(["--blender-bin", str(remote_blender_bin)])

    wall_timings: dict[str, float] = {}
    ab_receipt: dict[str, Any] | None = None
    frame_selection_result: dict[str, Any] | None = None
    stage_c_receipt: dict[str, Any] | None = None
    asset_audit_result: dict[str, Any] | None = None
    remote_best_frames_path: str | None = None
    remote_asset_audit_path: str | None = None
    remote_recon_dir = str(PurePosixPath(safe_remote_out) / "recon")

    if enable_frame_selector_vlm:
        # Phase 1: Remote Stage A + Stage B (renders contact sheets & persists SCENE_GEOMETRY.json + OBJECT_DISCOVERY.json)
        t0 = time.monotonic()
        ab_args = list(base_args) + ["--stop-after-stage-b", "--no-scene-agent"]
        ab_receipt = _ssh_intake(
            host=safe_host,
            remote_python=remote_python,
            remote_release_dir=remote_release_dir,
            remote_out=safe_remote_out,
            cli_args=ab_args,
            remote_env=remote_env,
            timeout_s=eff_stage_ab_timeout_s,
        )
        wall_timings["phase1_stage_ab_s"] = round(time.monotonic() - t0, 3)

        if ab_receipt.get("status") != "stopped_after_stage_b":
            raise RuntimeError(
                f"Phase 1 expected status='stopped_after_stage_b', got {ab_receipt.get('status')!r}"
            )

        remote_manifest_path = (ab_receipt.get("outputs") or {}).get("frame_selector_manifest")
        if not remote_manifest_path:
            raise RuntimeError("Phase 1 did not emit outputs.frame_selector_manifest")
        remote_recon_dir = _validate_remote_recon_dir(
            (ab_receipt.get("outputs") or {}).get("recon_dir"), safe_remote_out
        )
        remote_disc_dir = str(PurePosixPath(remote_recon_dir) / "stage_b_discovery")
        safe_remote_fs_manifest = validate_remote_manifest_path(
            str(remote_manifest_path),
            str(PurePosixPath(remote_disc_dir) / "frame_selector"),
        )

        # Phase 2: Local VLM Best-Frame Selection (1 batched call, zero remote secrets)
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="pass1_frame_select_") as tmp_s:
            tmp_dir = Path(tmp_s)
            local_manifest_p = _scp_pull(safe_host, safe_remote_fs_manifest, tmp_dir / "FRAME_SELECTOR_MANIFEST.json")
            manifest = json.loads(local_manifest_p.read_text(encoding="utf-8"))

            local_sheet_overrides: dict[str, Path] = {}
            local_fs_scene_ctx: Path | None = None
            raw_fs_scene_ctx = manifest.get("scene_context_path")
            if isinstance(raw_fs_scene_ctx, str) and raw_fs_scene_ctx.strip():
                # Security boundary: path traversal / directory escape ALWAYS hard-fails!
                safe_remote_fs_ctx = validate_remote_sheet_path(raw_fs_scene_ctx, remote_disc_dir)
                fs_ctx_ext = PurePosixPath(safe_remote_fs_ctx).suffix or ".jpg"
                try:
                    local_fs_scene_ctx = _scp_pull(
                        safe_host, safe_remote_fs_ctx, tmp_dir / f"fs_scene_context_f0{fs_ctx_ext}"
                    )
                except Exception:
                    local_fs_scene_ctx = None
            sheet_fetch_error: str | None = None
            target_meta_by_key: dict[str, tuple[int, str]] = {}
            for idx, target in enumerate(manifest.get("targets") or ()):
                raw_tkey = target.get("target_key") if isinstance(target, Mapping) else None
                if not isinstance(raw_tkey, str) or not raw_tkey.strip():
                    sheet_fetch_error = f"contact_sheet_target_key_missing:index_{idx}"
                    break
                tkey = raw_tkey
                tkind = str(target.get("kind") or "object")
                target_meta_by_key[tkey] = (idx, tkind)
                raw_sheet = target.get("sheet_path")
                if not isinstance(raw_sheet, str) or not raw_sheet.strip():
                    sheet_fetch_error = f"contact_sheet_path_missing:{tkey}"
                    break
                # Security boundary: path traversal / directory escape ALWAYS hard-fails!
                safe_remote_sheet = validate_remote_sheet_path(raw_sheet, remote_disc_dir)
                ext = PurePosixPath(safe_remote_sheet).suffix or ".jpg"
                try:
                    local_sheet = _scp_pull(safe_host, safe_remote_sheet, tmp_dir / f"sheet_{idx:02d}{ext}")
                except Exception as exc:
                    sheet_fetch_error = f"contact_sheet_fetch_failed:{tkey}:{str(exc)[:180]}"
                    break
                local_sheet_overrides[tkey] = local_sheet

            fs_policy = dataclasses.replace(
                DEFAULT_RECON_POLICY,
                frame_selector_vlm_enabled=True,
                frame_selector_max_candidates=max(1, int(frame_selector_max_candidates)),
            )
            vlm_cfg: dict[str, Any] = {
                "provider": prov,
                "model": str(model),
                "thinking": str(frame_selector_thinking),
            }
            if node_bin:
                vlm_cfg["node_bin"] = str(node_bin)
            if cred:
                vlm_cfg["credential_path"] = cred
            if auth_path:
                vlm_cfg["auth_path"] = str(auth_path)
            if base_url:
                vlm_cfg["base_url"] = str(base_url)

            if sheet_fetch_error is not None:
                frame_selection_result = _fallback_selection_result(
                    manifest,
                    status="fallback_error",
                    reason=sheet_fetch_error,
                    wall_s=time.monotonic() - t0,
                )
            else:
                frame_selection_result = select_best_frames_with_vlm(
                    manifest,
                    sheet_path_overrides=local_sheet_overrides,
                    scene_context_override=local_fs_scene_ctx,
                    policy=fs_policy,
                    vlm_config=vlm_cfg,
                    vlm_runner=frame_selector_vlm_runner,
                )

            local_best_p = tmp_dir / "BEST_FRAMES_VLM.json"
            local_best_p.write_text(
                json.dumps(frame_selection_result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            if local_artifacts_dir is not None:
                art_dir = Path(local_artifacts_dir).resolve()
                art_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_manifest_p, art_dir / "FRAME_SELECTOR_MANIFEST.json")
                shutil.copy2(local_best_p, art_dir / "BEST_FRAMES_VLM.json")
                if local_fs_scene_ctx is not None and local_fs_scene_ctx.is_file():
                    shutil.copy2(local_fs_scene_ctx, art_dir / f"fs_scene_context_f0{local_fs_scene_ctx.suffix}")
                for tkey, sp in local_sheet_overrides.items():
                    idx_t, kind_t = target_meta_by_key.get(tkey, (0, "object"))
                    safe_name = _safe_filename_token(tkey.replace("::", "__"))
                    shutil.copy2(sp, art_dir / f"sheet_{idx_t:02d}_{kind_t}_{safe_name}{sp.suffix}")

            remote_best_frames_path = str(
                PurePosixPath(remote_disc_dir) / "frame_selector" / "BEST_FRAMES_VLM.json"
            )
            _scp_push(safe_host, local_best_p, remote_best_frames_path)
        wall_timings["phase2_vlm_frame_select_s"] = round(time.monotonic() - t0, 3)

    if enable_asset_audit_vlm:
        # Phase 3a: Remote Stage C (generates meshes & renders 4-panel asset audit cards, then pauses before Stage D)
        t0 = time.monotonic()
        if remote_best_frames_path is not None:
            sc_args = list(base_args) + [
                "--resume-from-stage-c",
                "--best-frames-json",
                remote_best_frames_path,
                "--stop-after-stage-c",
                "--no-scene-agent",
            ]
        else:
            sc_args = list(base_args) + [
                "--no-frame-selector-vlm",
                "--stop-after-stage-c",
                "--no-scene-agent",
            ]
        stage_c_receipt = _ssh_intake(
            host=safe_host,
            remote_python=remote_python,
            remote_release_dir=remote_release_dir,
            remote_out=safe_remote_out,
            cli_args=sc_args,
            remote_env=remote_env,
            timeout_s=eff_stage_c_timeout_s,
        )
        wall_timings["phase3a_stage_c_s"] = round(time.monotonic() - t0, 3)

        if stage_c_receipt.get("status") != "stopped_after_stage_c":
            raise RuntimeError(
                f"Stage-C pause expected status='stopped_after_stage_c', got {stage_c_receipt.get('status')!r}"
            )
        remote_recon_dir = _validate_remote_recon_dir(
            (stage_c_receipt.get("outputs") or {}).get("recon_dir") or remote_recon_dir, safe_remote_out
        )
        remote_assets_dir = str(PurePosixPath(remote_recon_dir) / "stage_c_assets")
        remote_aa_manifest_path = (stage_c_receipt.get("outputs") or {}).get("asset_audit_manifest")

        # Phase 3b: Local VLM Visual Asset Audit (1 batched call across all non-CAD meshes; zero remote secrets)
        if remote_aa_manifest_path:
            safe_remote_aa_manifest = validate_remote_manifest_path(
                str(remote_aa_manifest_path),
                str(PurePosixPath(remote_assets_dir) / "asset_audit"),
            )
            t0 = time.monotonic()
            with tempfile.TemporaryDirectory(prefix="pass1_asset_audit_") as tmp_s:
                tmp_dir = Path(tmp_s)
                local_aa_man_p = _scp_pull(
                    safe_host, safe_remote_aa_manifest, tmp_dir / "ASSET_AUDIT_MANIFEST.json"
                )
                aa_manifest = json.loads(local_aa_man_p.read_text(encoding="utf-8"))
                aa_targets = list(aa_manifest.get("targets") or ())
                if aa_targets:
                    local_card_overrides: dict[str, Path] = {}
                    local_scene_ctx: Path | None = None
                    raw_scene_ctx = aa_manifest.get("scene_context_path")
                    if isinstance(raw_scene_ctx, str) and raw_scene_ctx.strip():
                        # Path traversal / directory escape ALWAYS hard-fails!
                        safe_remote_ctx = validate_remote_audit_card_path(raw_scene_ctx, remote_assets_dir)
                        ctx_ext = PurePosixPath(safe_remote_ctx).suffix or ".jpg"
                        try:
                            local_scene_ctx = _scp_pull(
                                safe_host, safe_remote_ctx, tmp_dir / f"scene_context_f0{ctx_ext}"
                            )
                        except Exception:
                            local_scene_ctx = None
                    card_fetch_error: str | None = None
                    card_idx_by_eid: dict[str, int] = {}
                    for idx, target in enumerate(aa_targets):
                        raw_eid = target.get("entity_id") if isinstance(target, Mapping) else None
                        if not isinstance(raw_eid, str) or not raw_eid.strip():
                            card_fetch_error = f"audit_target_entity_id_missing:index_{idx}"
                            break
                        eid = raw_eid
                        card_idx_by_eid[eid] = idx
                        raw_card = target.get("card_path")
                        if not isinstance(raw_card, str) or not raw_card.strip():
                            card_fetch_error = f"audit_card_path_missing:{eid}"
                            break
                        safe_remote_card = validate_remote_audit_card_path(raw_card, remote_assets_dir)
                        ext = PurePosixPath(safe_remote_card).suffix or ".jpg"
                        try:
                            local_card = _scp_pull(safe_host, safe_remote_card, tmp_dir / f"audit_{idx:02d}{ext}")
                        except Exception as exc:
                            card_fetch_error = f"audit_card_fetch_failed:{eid}:{str(exc)[:180]}"
                            break
                        local_card_overrides[eid] = local_card

                    aa_policy = dataclasses.replace(DEFAULT_RECON_POLICY, asset_audit_vlm_enabled=True)
                    aa_vlm_cfg: dict[str, Any] = {
                        "provider": prov,
                        "model": str(model),
                        "thinking": str(asset_audit_thinking),
                    }
                    if node_bin:
                        aa_vlm_cfg["node_bin"] = str(node_bin)
                    if cred:
                        aa_vlm_cfg["credential_path"] = cred
                    if auth_path:
                        aa_vlm_cfg["auth_path"] = str(auth_path)
                    if base_url:
                        aa_vlm_cfg["base_url"] = str(base_url)

                    if card_fetch_error is not None:
                        asset_audit_result = _accept_all_audit_result(
                            aa_manifest,
                            status="fallback_error",
                            reason=card_fetch_error,
                            wall_s=time.monotonic() - t0,
                        )
                    else:
                        asset_audit_result = audit_assets_with_vlm(
                            aa_manifest,
                            card_path_overrides=local_card_overrides,
                            scene_context_override=local_scene_ctx,
                            policy=aa_policy,
                            vlm_config=aa_vlm_cfg,
                            vlm_runner=asset_audit_vlm_runner,
                        )

                    local_aa_res_p = tmp_dir / "ASSET_AUDIT_VLM.json"
                    local_aa_res_p.write_text(
                        json.dumps(
                            asset_audit_result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    if local_artifacts_dir is not None:
                        art_dir = Path(local_artifacts_dir).resolve()
                        art_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(local_aa_man_p, art_dir / "ASSET_AUDIT_MANIFEST.json")
                        shutil.copy2(local_aa_res_p, art_dir / "ASSET_AUDIT_VLM.json")
                        if local_scene_ctx is not None and local_scene_ctx.is_file():
                            shutil.copy2(local_scene_ctx, art_dir / f"scene_context_f0{local_scene_ctx.suffix}")
                        for eid, cp in local_card_overrides.items():
                            idx_c = card_idx_by_eid.get(eid, 0)
                            shutil.copy2(cp, art_dir / f"audit_{idx_c:02d}_{_safe_filename_token(eid)}{cp.suffix}")

                    remote_asset_audit_path = str(
                        PurePosixPath(remote_assets_dir) / "asset_audit" / "ASSET_AUDIT_VLM.json"
                    )
                    _scp_push(safe_host, local_aa_res_p, remote_asset_audit_path)
                else:
                    asset_audit_result = {
                        "schema": "pass1.recon.asset_audit_result.v1",
                        "status": "empty_targets",
                        "decisions": {},
                        "usage": {},
                        "wall_s": 0.0,
                    }
            wall_timings["phase3b_vlm_asset_audit_s"] = round(time.monotonic() - t0, 3)

        # Phase 3c: Remote Stage D..F (+ Blender rebuilds if any + Stage 1..4)
        cf_args = list(base_args) + ["--resume-from-stage-d", "--no-scene-agent"]
        if remote_asset_audit_path is not None:
            cf_args.extend(["--asset-audit-json", remote_asset_audit_path])
    elif remote_best_frames_path is not None:
        # Frame selector enabled, asset audit disabled: resume Stage C..F in one SSH call.
        cf_args = list(base_args) + [
            "--resume-from-stage-c",
            "--best-frames-json",
            remote_best_frames_path,
            "--no-asset-audit-vlm",
            "--no-scene-agent",
        ]
    else:
        # Both Stage-B frame selector and Stage-C asset audit disabled: single SSH call Stage A..F.
        cf_args = list(base_args) + ["--no-frame-selector-vlm", "--no-asset-audit-vlm", "--no-scene-agent"]

    if enable_scene_prelude:
        cf_args.append("--defer-finalize-on-structural-review")
    if remote_machine:
        cf_args.extend(["--machine", str(remote_machine)])
    if force_pass2:
        cf_args.append("--force-pass2")
    if skip_pass2_freeze:
        cf_args.append("--skip-pass2-freeze")

    t0 = time.monotonic()
    cf_receipt = _ssh_intake(
        host=safe_host,
        remote_python=remote_python,
        remote_release_dir=remote_release_dir,
        remote_out=safe_remote_out,
        cli_args=cf_args,
        remote_env=remote_env,
        timeout_s=eff_stage_cf_timeout_s,
    )
    wall_timings["phase3_stage_c_to_f_s"] = round(time.monotonic() - t0, 3)

    # Phase 4: On-Demand Local-VLM Stage-F Scene Prelude Host
    # Triggers when Stage F failed hard gates OR paused awaiting multi-frame structural articulation review.
    prelude_res: dict[str, Any] | None = None
    final_status = str(cf_receipt.get("status") or "")
    cf_outputs = cf_receipt.get("outputs") or {}
    remote_ckpt = cf_outputs.get("stage_f_checkpoint")
    phys_ver = cf_outputs.get("physics_verification") if isinstance(cf_outputs.get("physics_verification"), Mapping) else {}
    struct_rev_needed = bool(
        (phys_ver.get("structural_articulation_review") or {}).get("needed", False)
        if isinstance(phys_ver.get("structural_articulation_review"), Mapping)
        else False
    )
    if enable_scene_prelude and remote_ckpt and (
        final_status in ("rejected_pre_pass2", "awaiting_scene_prelude") or struct_rev_needed
    ):
        cf_recon_dir = _validate_remote_recon_dir(
            cf_outputs.get("recon_dir") or remote_recon_dir, safe_remote_out
        )
        safe_remote_ckpt = validate_remote_manifest_path(
            str(remote_ckpt),
            str(PurePosixPath(cf_recon_dir) / "stage_f_physics_verify"),
        )
        t0 = time.monotonic()
        prelude_res = orchestrate_remote_scene_prelude(
            host=safe_host,
            remote_python=remote_python,
            remote_release_dir=remote_release_dir,
            remote_checkpoint=safe_remote_ckpt,
            remote_deployment=str(remote_deployment),
            remote_blender_bin=remote_blender_bin,
            remote_coacd_cache_dir=remote_coacd_cache_dir,
            remote_extra_env=remote_extra_env,
            provider=prov,
            model=str(model),
            thinking=str(prelude_thinking),
            node_bin=node_bin,
            credential_path=cred,
            auth_path=auth_path,
            base_url=base_url,
            max_turns=eff_scene_agent_max_turns,
            op_timeout_s=eff_prelude_op_timeout_s,
            finalize_intake_out=safe_remote_out,
            finalize_machine=remote_machine,
            finalize_stage3_mode=stage3_mode,
            finalize_force_pass2=bool(force_pass2),
            finalize_skip_pass2_freeze=bool(skip_pass2_freeze),
            finalize_timeout_s=eff_finalize_timeout_s,
        )
        wall_timings["phase4_stage_f_prelude_s"] = round(time.monotonic() - t0, 3)
        fin = prelude_res.get("finalize") if isinstance(prelude_res.get("finalize"), Mapping) else None
        if isinstance(fin, Mapping) and fin.get("status"):
            final_status = str(fin["status"])
        elif bool(prelude_res.get("hard_passed")):
            final_status = "prelude_passed"
        else:
            final_status = "prelude_failed"

    wall_timings["total_wall_s"] = round(time.monotonic() - total_started, 3)
    return {
        "schema": PASS1_REMOTE_HOST_RESULT_SCHEMA,
        "host": safe_host,
        "remote_out": safe_remote_out,
        "final_status": final_status,
        "wall_timings_s": wall_timings,
        "phase1_stage_ab": ab_receipt,
        "phase2_frame_selection": frame_selection_result,
        "phase3a_stage_c": stage_c_receipt,
        "phase3b_asset_audit": asset_audit_result,
        "phase3_stage_cf": cf_receipt,
        "phase4_scene_prelude": prelude_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Single-command zero-secret local Codex orchestrator for remote GPU Pass-1."
    )
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote-python", required=True)
    ap.add_argument("--release-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--deployment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--track", default="auto", choices=("auto", "rgbd", "monocular_rgb"))
    ap.add_argument("--meshes", default=None)
    ap.add_argument("--camera", default=None)
    ap.add_argument("--prompts-json", default=None)
    ap.add_argument("--hand-sides", default=None)
    ap.add_argument("--support-height-m", type=float, default=None)
    ap.add_argument("--machine", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--stage3-mode", default=None)
    ap.add_argument("--force-pass2", action="store_true")
    ap.add_argument("--skip-pass2-freeze", action="store_true")
    ap.add_argument("--blender-bin", default=None)
    ap.add_argument("--coacd-cache-dir", default=None)
    ap.add_argument("--provider", default=DEFAULT_PROVIDER)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--frame-selector-thinking", default="medium")
    ap.add_argument("--asset-audit-thinking", default="medium")
    ap.add_argument("--prelude-thinking", default="medium")
    ap.add_argument("--node-bin", default=None)
    ap.add_argument("--credential-path", default=None)
    ap.add_argument("--auth-path", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--no-frame-selector-vlm", action="store_true")
    ap.add_argument("--frame-selector-max-candidates", type=int, default=8)
    ap.add_argument("--no-asset-audit-vlm", action="store_true")
    ap.add_argument("--no-scene-prelude", action="store_true")
    ap.add_argument("--scene-agent-max-turns", type=int, default=8)
    ap.add_argument("--local-artifacts-dir", default=None)
    ap.add_argument("--stage-ab-timeout-s", type=float, default=1800.0)
    ap.add_argument("--stage-c-timeout-s", type=float, default=1800.0)
    ap.add_argument("--stage-cf-timeout-s", type=float, default=3600.0)
    ap.add_argument("--prelude-op-timeout-s", type=float, default=300.0)
    ap.add_argument("--finalize-timeout-s", type=float, default=1200.0)
    args = ap.parse_args(argv)

    res = orchestrate_remote_pass1(
        host=args.host,
        remote_python=args.remote_python,
        remote_release_dir=args.release_dir,
        remote_input=args.input,
        remote_deployment=args.deployment,
        remote_out=args.out,
        track=args.track,
        remote_meshes=args.meshes,
        remote_camera=args.camera,
        remote_prompts_json=args.prompts_json,
        hand_sides=args.hand_sides,
        support_height_m=args.support_height_m,
        remote_machine=args.machine,
        max_frames=args.max_frames,
        stage3_mode=args.stage3_mode,
        force_pass2=args.force_pass2,
        skip_pass2_freeze=args.skip_pass2_freeze,
        remote_blender_bin=args.blender_bin,
        remote_coacd_cache_dir=args.coacd_cache_dir,
        provider=args.provider,
        model=args.model,
        frame_selector_thinking=args.frame_selector_thinking,
        asset_audit_thinking=args.asset_audit_thinking,
        prelude_thinking=args.prelude_thinking,
        node_bin=args.node_bin,
        credential_path=args.credential_path,
        auth_path=args.auth_path,
        base_url=args.base_url,
        enable_frame_selector_vlm=not args.no_frame_selector_vlm,
        frame_selector_max_candidates=args.frame_selector_max_candidates,
        enable_asset_audit_vlm=not args.no_asset_audit_vlm,
        enable_scene_prelude=not args.no_scene_prelude,
        scene_agent_max_turns=args.scene_agent_max_turns,
        local_artifacts_dir=args.local_artifacts_dir,
        stage_ab_timeout_s=args.stage_ab_timeout_s,
        stage_c_timeout_s=args.stage_c_timeout_s,
        stage_cf_timeout_s=args.stage_cf_timeout_s,
        prelude_op_timeout_s=args.prelude_op_timeout_s,
        finalize_timeout_s=args.finalize_timeout_s,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("final_status") in ("complete", "prelude_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
