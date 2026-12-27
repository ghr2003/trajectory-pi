"""Stateless pure-Python remote CLI for Stage-F Scene Prelude inspection, white-box repair, and finalization.

Designed to execute on a GPU server with ZERO API keys, ZERO OAuth tokens, and ZERO ``pi/node_modules``,
driven over SSH by the local Codex-subscription orchestrator (``cli/scene_prelude_host.py``).

Subcommands:
  - ``verify-and-render``: reload ``STAGE_F_CHECKPOINT.json``, run read-only ``verify_pure_object_scene``
    + ``render_scene_comparison``, and print JSON receipt to stdout.
  - ``apply-op``: apply one white-box ``scene_ops`` action JSON, verify with ``verify_pure_object_scene``,
    roll back automatically on ``SceneOpError`` or 2D reprojection collapse, persist checkpoint on accept,
    render updated comparison image, and print JSON receipt.
  - ``finalize``: take a verified ``STAGE_F_CHECKPOINT.json`` and run canonical Stage-1 export -> Stage 2
    -> Stage 3 (``geometric_init_v1``) -> optional Stage-4 Pass-2 freeze.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from pass1.frontend.components import read as read_json
from pass1.intake.policy import DEFAULT_RECON_POLICY
from pass1.recon.scene_ops import (
    SceneOpError,
    render_scene_comparison,
    select_structural_comparison_frames,
)
from pass1.recon.scene_prelude_agent import (
    _cost_tuple_of,
    _prelude_rank_key,
    _structural_review_needed,
    _verify_state,
    compute_scene_state_verify_digest,
    evaluate_prelude_step_acceptance,
    execute_prelude_action,
    load_scene_edit_checkpoint,
    parse_prelude_action,
    save_scene_edit_checkpoint,
    summarize_state_for_prelude_agent,
    write_physics_verification_report,
)


def _load_deployment(ckpt_doc: Mapping[str, Any], explicit_deployment: str | None) -> tuple[dict[str, Any], Path | None]:
    dep_raw = explicit_deployment or ckpt_doc.get("deployment_path")
    if dep_raw and Path(str(dep_raw)).is_file():
        dp = Path(str(dep_raw)).resolve()
        return read_json(dp), dp
    return {}, None


_LAST_VERIFY_SCHEMA = "pass1.recon.stage_f_last_verify.v1"


def _best_checkpoint_paths(out_dir: Path) -> tuple[Path, Path]:
    return out_dir / "STAGE_F_BEST_CHECKPOINT.json", out_dir / "STAGE_F_BEST_CHECKPOINT.npz"


def _cavity_cache_dir(out_dir: Path) -> Path:
    return out_dir / ".cavity_probe_cache"


def _record_last_verified_report(out_dir: Path, state_digest: str, report: Mapping[str, Any]) -> None:
    p = out_dir / "STAGE_F_LAST_VERIFY.json"
    tmp = out_dir / ".STAGE_F_LAST_VERIFY.json.tmp"
    tmp.write_text(
        json.dumps(
            {"schema": _LAST_VERIFY_SCHEMA, "state_digest": state_digest, "report": dict(report)},
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


def _try_load_verified_report_for_state(
    out_dir: Path,
    state: Any,
    *,
    deployment: Mapping[str, Any],
    policy: Any,
) -> tuple[dict[str, Any] | None, str]:
    """Return cached verify report ONLY when the cryptographic digest of every mesh/hull/array/policy matches."""
    digest = compute_scene_state_verify_digest(state, deployment=deployment, policy=policy)
    p = out_dir / "STAGE_F_LAST_VERIFY.json"
    if not p.is_file():
        return None, digest
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if (
            isinstance(doc, dict)
            and doc.get("schema") == _LAST_VERIFY_SCHEMA
            and doc.get("state_digest") == digest
            and isinstance(doc.get("report"), dict)
            and "hard_passed" in doc["report"]
            and "cost_tuple" in doc["report"]
        ):
            return doc["report"], digest
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return None, digest


def _save_best_checkpoint(
    state: Any,
    out_dir: Path,
    *,
    rank_key: tuple[float, ...],
    cost_tuple: tuple[float, ...],
    deployment_path: Path | None,
    recon_meta: Mapping[str, Any] | None,
) -> None:
    save_scene_edit_checkpoint(
        state,
        out_dir,
        deployment_path=deployment_path,
        recon_meta={
            **dict(recon_meta or {}),
            "_best_cost_tuple": list(cost_tuple),
            "_best_rank_key": list(rank_key),
        },
        json_filename="STAGE_F_BEST_CHECKPOINT.json",
        npz_filename="STAGE_F_BEST_CHECKPOINT.npz",
    )


def _maybe_update_best_checkpoint(
    state: Any,
    report: Mapping[str, Any],
    out_dir: Path,
    *,
    deployment_path: Path | None,
    recon_meta: Mapping[str, Any] | None,
) -> tuple[float, ...]:
    cur_rank = _prelude_rank_key(report)
    cur_cost = _cost_tuple_of(report)
    best_json, _ = _best_checkpoint_paths(out_dir)
    if best_json.is_file():
        try:
            bdoc = json.loads(best_json.read_text(encoding="utf-8"))
            rm = bdoc.get("recon_meta") or {}
            prev_rank = tuple(float(x) for x in (rm.get("_best_rank_key") or ()))
            if len(prev_rank) == 6:
                # Normalize legacy 6-element rank_key (hard, n_flagged, t0_pen, settle, traj_pen, -min_rel_cov)
                # to canonical 7-element rank_key inserting 0.0 for max_lev_gap_m before -min_rel_cov.
                prev_rank = (*prev_rank[:5], 0.0, prev_rank[5])
            if not prev_rank:
                prev_ct = tuple(float(x) for x in (rm.get("_best_cost_tuple") or ()))
                if len(prev_ct) == 5:
                    prev_ct = (prev_ct[0], prev_ct[1], prev_ct[2], prev_ct[3], 0.0, prev_ct[4])
                if prev_ct:
                    prev_rank = (prev_ct[0], 0.0, *prev_ct[1:])
            if prev_rank and prev_rank <= cur_rank:
                return prev_rank
        except Exception:
            pass
    _save_best_checkpoint(
        state,
        out_dir,
        rank_key=cur_rank,
        cost_tuple=cur_cost,
        deployment_path=deployment_path,
        recon_meta=recon_meta,
    )
    return cur_rank


def _render_cli_comparison(
    state: Any,
    report: Mapping[str, Any],
    *,
    frame_idx: int,
    multi_frame: bool,
    out_dir: Path,
    deployment: Mapping[str, Any],
    policy: Any,
) -> dict[str, Any]:
    use_multi = (
        bool(multi_frame)
        or _structural_review_needed(report)
        or any(
            str(f).startswith(
                (
                    "traj_250hz_",
                    "unexplained_levitation:",
                    "unforced_rest_drift:",
                    "unsettled_rest_plateau:",
                    "passive_joint_mobility_blocked:",
                )
            )
            for f in (report.get("hard_failures") or ())
        )
    )
    if use_multi and int(state.T_world_object.shape[1]) >= 2:
        return render_scene_comparison(
            state,
            frame_indices=select_structural_comparison_frames(state),
            out_dir=out_dir,
            deployment=deployment,
            policy=policy,
        )
    return render_scene_comparison(
        state,
        frame_idx=int(frame_idx),
        out_dir=out_dir,
        deployment=deployment,
        policy=policy,
    )


def _rebuild_track_decision(track: str, rmeta: Mapping[str, Any]) -> Any:
    from pass1.intake.router import TrackDecision

    raw_td = rmeta.get("track_decision")
    if isinstance(raw_td, Mapping) and raw_td.get("track"):
        return TrackDecision(
            track=str(raw_td["track"]),
            requested_track=str(raw_td.get("requested_track") or raw_td["track"]),
            evidence_tier=str(raw_td.get("evidence_tier") or raw_td["track"]),
            modality=str(raw_td.get("modality") or ("rgbd" if raw_td["track"] == "rgbd" else "rgb")),
            input_source_mode=str(
                raw_td.get("input_source_mode")
                or ("rgbd_frontend" if raw_td["track"] == "rgbd" else "monocular_rgb_frontend")
            ),
            depth_source=str(
                raw_td.get("depth_source")
                or ("metric_rgbd_sensor" if raw_td["track"] == "rgbd" else "monocular_estimated")
            ),
            skipped_stages=tuple(str(x) for x in (raw_td.get("skipped_stages") or ())),
            partial_asset_elevations=tuple(str(x) for x in (raw_td.get("partial_asset_elevations") or ())),
            rationale=str(raw_td.get("rationale") or "resumed_from_verified_scene_prelude_checkpoint"),
        )
    tr = str(track or "monocular_rgb")
    is_rgbd = tr == "rgbd"
    return TrackDecision(
        track=tr,
        requested_track=tr,
        evidence_tier=tr,
        modality="rgbd" if is_rgbd else ("mocap" if tr == "mocap" else "rgb"),
        input_source_mode="rgbd_frontend" if is_rgbd else ("optional_mocap_frontend" if tr == "mocap" else "monocular_rgb_frontend"),
        depth_source="metric_rgbd_sensor" if is_rgbd else ("none_mocap" if tr == "mocap" else "monocular_estimated"),
        skipped_stages=tuple(str(x) for x in (rmeta.get("skipped_stages") or ())),
        partial_asset_elevations=tuple(str(x) for x in (rmeta.get("partial_asset_elevations") or ())),
        rationale="resumed_from_verified_scene_prelude_checkpoint",
    )


def cmd_verify_and_render(args: argparse.Namespace) -> int:
    ckpt_p = Path(args.checkpoint).resolve()
    state, ckpt_doc = load_scene_edit_checkpoint(ckpt_p)
    dep, dep_p = _load_deployment(ckpt_doc, args.deployment)
    out_dir = ckpt_p.parent
    policy = DEFAULT_RECON_POLICY

    report = _verify_state(
        state,
        deployment=dep,
        output_dir=out_dir,
        policy=policy,
        cavity_cache_dir=_cavity_cache_dir(out_dir),
    )
    _record_last_verified_report(
        out_dir,
        compute_scene_state_verify_digest(state, deployment=dep, policy=policy),
        report,
    )
    _maybe_update_best_checkpoint(
        state,
        report,
        out_dir,
        deployment_path=dep_p,
        recon_meta=ckpt_doc.get("recon_meta"),
    )
    render_rec = _render_cli_comparison(
        state,
        report,
        frame_idx=int(args.frame_idx),
        multi_frame=bool(getattr(args, "multi_frame", False)),
        out_dir=out_dir,
        deployment=dep,
        policy=policy,
    )
    out = {
        "status": "ok",
        "checkpoint": str(ckpt_p),
        "hard_passed": bool(report["hard_passed"]),
        "report": report,
        "image_path": render_rec["image_path"],
        "render_backend": render_rec["backend"],
        "state_summary": summarize_state_for_prelude_agent(state),
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


def cmd_apply_op(args: argparse.Namespace) -> int:
    ckpt_p = Path(args.checkpoint).resolve()
    state, ckpt_doc = load_scene_edit_checkpoint(ckpt_p)
    dep, dep_p = _load_deployment(ckpt_doc, args.deployment)
    out_dir = ckpt_p.parent
    policy = DEFAULT_RECON_POLICY

    raw_op_text = Path(args.op_json_file).read_text(encoding="utf-8") if args.op_json_file else str(args.op_json or "")
    action = parse_prelude_action(raw_op_text)

    if action["op"] == "abort_unfixable":
        cached_rep, st_dig = _try_load_verified_report_for_state(out_dir, state, deployment=dep, policy=policy)
        if cached_rep is not None:
            report = cached_rep
            write_physics_verification_report(out_dir, report)
        else:
            report = _verify_state(
                state,
                deployment=dep,
                output_dir=out_dir,
                policy=policy,
                cavity_cache_dir=_cavity_cache_dir(out_dir),
            )
            _record_last_verified_report(out_dir, st_dig, report)
        print(
            json.dumps(
                {
                    "status": "aborted",
                    "accepted": False,
                    "hard_passed": bool(report["hard_passed"]),
                    "report": report,
                    "state_summary": summarize_state_for_prelude_agent(state),
                },
                ensure_ascii=False,
            )
        )
        return 0

    try:
        cand_state, op_rec, opt_render = execute_prelude_action(
            state,
            action,
            deployment=dep,
            out_dir=out_dir,
            policy=policy,
            blender_bin=args.blender_bin,
        )
    except (SceneOpError, Exception) as exc:
        cached_rep, st_dig = _try_load_verified_report_for_state(out_dir, state, deployment=dep, policy=policy)
        if cached_rep is not None:
            report = cached_rep
        else:
            report = _verify_state(
                state,
                deployment=dep,
                output_dir=None,
                policy=policy,
                cavity_cache_dir=_cavity_cache_dir(out_dir),
            )
            _record_last_verified_report(out_dir, st_dig, report)
        print(
            json.dumps(
                {
                    "status": "op_error_rolled_back",
                    "accepted": False,
                    "error": str(exc),
                    "hard_passed": bool(report["hard_passed"]),
                    "report": report,
                    "state_summary": summarize_state_for_prelude_agent(state),
                },
                ensure_ascii=False,
            )
        )
        return 0

    if opt_render is not None:
        cached_rep, st_dig = _try_load_verified_report_for_state(out_dir, state, deployment=dep, policy=policy)
        if cached_rep is not None:
            report = cached_rep
        else:
            report = _verify_state(
                state,
                deployment=dep,
                output_dir=None,
                policy=policy,
                cavity_cache_dir=_cavity_cache_dir(out_dir),
            )
            _record_last_verified_report(out_dir, st_dig, report)
        print(
            json.dumps(
                {
                    "status": "rendered",
                    "accepted": True,
                    "op_receipt": op_rec,
                    "hard_passed": bool(report["hard_passed"]),
                    "report": report,
                    "image_path": opt_render["image_path"],
                    "state_summary": summarize_state_for_prelude_agent(state),
                },
                ensure_ascii=False,
            )
        )
        return 0

    prev_report, prev_digest = _try_load_verified_report_for_state(out_dir, state, deployment=dep, policy=policy)
    if prev_report is None:
        prev_report = _verify_state(
            state,
            deployment=dep,
            output_dir=None,
            policy=policy,
            cavity_cache_dir=_cavity_cache_dir(out_dir),
        )
        _record_last_verified_report(out_dir, prev_digest, prev_report)
    _maybe_update_best_checkpoint(
        state,
        prev_report,
        out_dir,
        deployment_path=dep_p,
        recon_meta=ckpt_doc.get("recon_meta"),
    )
    prev_cost = _cost_tuple_of(prev_report)

    cand_report = _verify_state(
        cand_state,
        deployment=dep,
        output_dir=None,
        policy=policy,
        cavity_cache_dir=_cavity_cache_dir(out_dir),
    )
    cand_cost = _cost_tuple_of(cand_report)
    accepted, reason_tag = evaluate_prelude_step_acceptance(prev_report, cand_report, action["op"])
    if not accepted:
        print(
            json.dumps(
                {
                    "status": reason_tag,
                    "accepted": False,
                    "op_receipt": op_rec,
                    "rejected_hard_failures": cand_report["hard_failures"],
                    "rejected_cost_tuple": list(cand_cost),
                    "hard_passed": bool(prev_report["hard_passed"]),
                    "cost_tuple": list(prev_cost),
                    "report": prev_report,
                    "state_summary": summarize_state_for_prelude_agent(state),
                },
                ensure_ascii=False,
            )
        )
        return 0

    # Persist already-verified cand_report & slim checkpoint (zero redundant 3rd verify pass).
    final_report = cand_report
    write_physics_verification_report(out_dir, final_report)
    save_scene_edit_checkpoint(
        cand_state,
        out_dir,
        deployment_path=dep_p,
        recon_meta=ckpt_doc.get("recon_meta"),
    )
    _record_last_verified_report(
        out_dir,
        compute_scene_state_verify_digest(cand_state, deployment=dep, policy=policy),
        final_report,
    )
    _maybe_update_best_checkpoint(
        cand_state,
        final_report,
        out_dir,
        deployment_path=dep_p,
        recon_meta=ckpt_doc.get("recon_meta"),
    )
    render_rec = _render_cli_comparison(
        cand_state,
        final_report,
        frame_idx=int(args.frame_idx),
        multi_frame=bool(getattr(args, "multi_frame", False)),
        out_dir=out_dir,
        deployment=dep,
        policy=policy,
    )
    print(
        json.dumps(
            {
                "status": "accepted",
                "accepted": True,
                "op_receipt": op_rec,
                "hard_passed": bool(final_report["hard_passed"]),
                "cost_tuple": list(_cost_tuple_of(final_report)),
                "report": final_report,
                "image_path": render_rec["image_path"],
                "state_summary": summarize_state_for_prelude_agent(cand_state),
            },
            ensure_ascii=False,
        )
    )
    return 0


def cmd_restore_best(args: argparse.Namespace) -> int:
    """Restore STAGE_F_BEST_CHECKPOINT back to STAGE_F_CHECKPOINT if it has strictly better cost_tuple."""
    ckpt_p = Path(args.checkpoint).resolve()
    out_dir = ckpt_p.parent
    cur_state, ckpt_doc = load_scene_edit_checkpoint(ckpt_p)
    dep, dep_p = _load_deployment(ckpt_doc, args.deployment)
    policy = DEFAULT_RECON_POLICY
    cur_report, cur_digest = _try_load_verified_report_for_state(out_dir, cur_state, deployment=dep, policy=policy)
    if cur_report is None:
        cur_report = _verify_state(
            cur_state,
            deployment=dep,
            output_dir=None,
            policy=policy,
            cavity_cache_dir=_cavity_cache_dir(out_dir),
        )
        _record_last_verified_report(out_dir, cur_digest, cur_report)
    cur_rank = _prelude_rank_key(cur_report)

    best_json, _ = _best_checkpoint_paths(out_dir)
    restored = False
    final_state = cur_state
    final_report = cur_report
    if best_json.is_file():
        best_state, best_doc = load_scene_edit_checkpoint(best_json)
        best_report = _verify_state(
            best_state,
            deployment=dep,
            output_dir=None,
            policy=policy,
            cavity_cache_dir=_cavity_cache_dir(out_dir),
        )
        if _prelude_rank_key(best_report) < cur_rank:
            clean_meta = {
                k: v
                for k, v in dict(best_doc.get("recon_meta") or {}).items()
                if k not in ("_best_cost_tuple", "_best_rank_key")
            }
            save_scene_edit_checkpoint(best_state, out_dir, deployment_path=dep_p, recon_meta=clean_meta)
            final_state = best_state
            final_report = best_report
            restored = True
    write_physics_verification_report(out_dir, final_report)
    _record_last_verified_report(
        out_dir,
        compute_scene_state_verify_digest(final_state, deployment=dep, policy=policy),
        final_report,
    )
    print(
        json.dumps(
            {
                "status": "restored_best" if restored else "kept_current",
                "restored": restored,
                "hard_passed": bool(final_report["hard_passed"]),
                "cost_tuple": list(_cost_tuple_of(final_report)),
                "report": final_report,
                "state_summary": summarize_state_for_prelude_agent(final_state),
            },
            ensure_ascii=False,
        )
    )
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    """Export verified checkpoint through Stage 1 -> Stage 2 -> Stage 3 -> optional Stage 4 freeze."""
    from pass1.intake.cli import finalize_verified_recon_bundle

    ckpt_p = Path(args.checkpoint).resolve()
    state, ckpt_doc = load_scene_edit_checkpoint(ckpt_p)
    dep, dep_p = _load_deployment(ckpt_doc, args.deployment)
    if dep_p is None:
        raise ValueError("finalize requires a valid --deployment path")
    policy = DEFAULT_RECON_POLICY
    out_dir = ckpt_p.parent

    # Independent tamper-proof final verification before Stage-1..3 export (accelerated by content-addressed cavity cache).
    report = _verify_state(
        state,
        deployment=dep,
        output_dir=out_dir,
        policy=policy,
        cavity_cache_dir=_cavity_cache_dir(out_dir),
    )
    rmeta = dict(ckpt_doc.get("recon_meta") or {})
    recon_bundle: dict[str, Any] = {
        "schema": "pass1.recon.bundle.v1",
        "track": str(state.track),
        "video_path": str(rmeta["video_path"]),
        "fps": float(rmeta["fps"]),
        "timestamps_s": state.timestamps_s,
        "image_size_wh": list(state.image_size_wh),
        "K": state.K,
        "T_world_camera": state.T_world_camera,
        "object_ids": list(state.object_ids),
        "object_meshes": dict(state.object_meshes),
        "object_coacd_hulls": {k: list(v) for k, v in state.object_coacd_hulls.items()},
        "object_mesh_sources": dict(state.object_mesh_sources),
        "object_masses_kg": dict(state.object_masses_kg),
        "T_world_object": state.T_world_object,
        "object_observed_mask": state.object_observed_mask,
        "object_confidence": state.object_confidence,
        "hand_sides": list(rmeta.get("hand_sides") or ()),
        "hand_keypoints_21_world": state.hand_keypoints_21_world,
        "hand_keypoints_21_world_pre_contact": state.hand_keypoints_21_world_pre_contact,
        "hands_valid": state.hands_valid,
        "hand_confidence": (
            state.hands_valid.astype(float) if state.hands_valid is not None else None
        ),
        "passive_joint_names": list(state.passive_joint_names),
        "passive_joint_positions": state.passive_joint_positions,
        "articulated_parts_by_parent": state.articulated_parts_by_parent,
        "support_plane_observed": bool(rmeta.get("support_plane_observed", True)),
        "support_plane_details": dict(rmeta.get("support_plane_details") or {}),
        "physics_verification": report,
        "stage_timings_s": dict(rmeta.get("stage_timings_s") or {}),
        "recon_metadata": dict(rmeta.get("recon_metadata") or {}),
    }

    td = _rebuild_track_decision(state.track, rmeta)
    res = finalize_verified_recon_bundle(
        recon_bundle=recon_bundle,
        track_decision=td,
        deployment_path=dep_p,
        out_dir=Path(args.intake_out).resolve(),
        machine_path=Path(args.machine).resolve() if args.machine else None,
        stage3_mode=args.stage3_mode,
        allow_hand_draft_diagnostics=args.allow_hand_draft_diagnostics,
        physics_contact_profile=args.physics_contact_profile,
        retarget_constraints_profile=args.retarget_constraints_profile,
        force_pass2=bool(args.force_pass2),
        skip_pass2_freeze=bool(args.skip_pass2_freeze),
        policy=policy,
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("status") == "complete" else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stateless pure-Python Stage-F Scene Prelude remote worker CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_vr = sub.add_parser("verify-and-render")
    p_vr.add_argument("--checkpoint", required=True)
    p_vr.add_argument("--deployment", default=None)
    p_vr.add_argument("--frame-idx", type=int, default=0)
    p_vr.add_argument("--multi-frame", action="store_true")

    p_op = sub.add_parser("apply-op")
    p_op.add_argument("--checkpoint", required=True)
    p_op.add_argument("--deployment", default=None)
    p_op.add_argument("--op-json", default=None)
    p_op.add_argument("--op-json-file", default=None)
    p_op.add_argument("--blender-bin", default=None)
    p_op.add_argument("--frame-idx", type=int, default=0)
    p_op.add_argument("--multi-frame", action="store_true")

    p_rb = sub.add_parser("restore-best")
    p_rb.add_argument("--checkpoint", required=True)
    p_rb.add_argument("--deployment", default=None)

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--checkpoint", required=True)
    p_fin.add_argument("--intake-out", required=True)
    p_fin.add_argument("--deployment", required=True)
    p_fin.add_argument("--machine", default=None)
    p_fin.add_argument("--stage3-mode", default="geometric_init_v1")
    p_fin.add_argument(
        "--allow-hand-draft-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p_fin.add_argument("--physics-contact-profile", default=None)
    p_fin.add_argument("--retarget-constraints-profile", default=None)
    p_fin.add_argument("--force-pass2", action="store_true")
    p_fin.add_argument("--skip-pass2-freeze", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "verify-and-render":
        return cmd_verify_and_render(args)
    if args.cmd == "apply-op":
        return cmd_apply_op(args)
    if args.cmd == "restore-best":
        return cmd_restore_best(args)
    if args.cmd == "finalize":
        return cmd_finalize(args)
    raise ValueError(f"Unknown subcommand: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
