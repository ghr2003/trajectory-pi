"""CLI entrypoint for the autonomous research & cold-start A/B evaluation lab.

Usage:
    python -m cli.research preflight --cases <PRIVATE_CASES.json> --out <LAB_ROOT>
    python -m cli.research export-dev-history --source <RUN_DIR> --out <DIR>
    python -m cli.research exec-turn [--request <REQ.json>]
    python -m cli.research freeze --root <LAB_ROOT> --worktree <DIR> --desk <DIR> --out <DIR>
    python -m cli.research judge --root <LAB_ROOT> --case <ID> --group <A|B> --submission <NPZ> --out <DIR>
    python -m cli.research record-visual --judge-json <JSON> --verdict <PASS|NEEDS_REVISION|UNKNOWN> --replay-id <ID> --evidence-sha256 <SHA>
    python -m cli.research report --root <LAB_ROOT>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
if os.environ.get("MUJOCO_GL") in ("egl", "osmesa"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

from core.sim.bimanual import Scene
from harness.research import (
    audit_workbench_source_file,
    build_handoff_feedback,
    build_pair_report,
    collect_pass2_observations,
    create_editable_worktree,
    evaluate_submission_w0,
    export_complete_dev_history,
    export_readonly_source_view,
    export_sanitized_case,
    freeze_research_output,
    materialize_dev_case,
    preflight_isolation,
    probe_clip_rgb_decode,
    rebuild_loop_cursor,
    record_visual_verdict,
    register_frozen_snapshot,
    resolve_frozen_snapshot,
    run_session_turn,
    verify_no_tail_leakage,
    withdraw_frozen_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_head_commit() -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_preflight(
    cases_manifest_path: str | Path,
    lab_root: str | Path,
    *,
    allow_unisolated: bool = False,
) -> dict[str, Any]:
    """Run zero-model R0 preflight: isolation, source/PROJECT.md export, exact checkpoint slicing, replay, tail-leak & gate checks."""
    manifest_p = Path(cases_manifest_path).resolve()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    root = Path(lab_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    iso = preflight_isolation()
    cases_raw = list(manifest.get("cases") or ())
    if not cases_raw:
        raise ValueError(f"Cases manifest {manifest_p} contains no cases")

    parent_commit = _git_head_commit()

    # 1) Create clean base W0 worktree copy + clean read-only source/ view with live PROJECT.md
    w0_dir = root / "w0_base"
    w0_info = create_editable_worktree(REPO_ROOT, w0_dir)
    source_dir = root / "public" / "source"
    source_info = export_readonly_source_view(REPO_ROOT, source_dir, commit_id=parent_commit)

    # 2) Export each case with strict checkpoint verification and dual-clock tail-free slicing
    _valid_roles = ("dev", "blind_val", "facility_check", "sealed")
    normalized_roles: dict[str, str] = {}
    cases_norm: list[dict[str, Any]] = []
    for cspec in cases_raw:
        cid_chk = str(cspec["case_id"])
        role_norm = str(cspec.get("role") or "sealed").strip().lower()
        if role_norm not in _valid_roles:
            raise ValueError(f"Case {cid_chk}: unsupported role {cspec.get('role')!r}; expected one of {_valid_roles}")
        normalized_roles[cid_chk] = role_norm
        cases_norm.append({**dict(cspec), "role": role_norm})
    cases_raw = cases_norm

    scene_cache: dict[tuple[str, str, str], Scene] = {}
    exported_cases: dict[str, dict[str, Any]] = {}
    sealed_ids = [str(c["case_id"]) for c in cases_raw if normalized_roles[str(c["case_id"])] == "sealed"]
    blind_val_ids = [str(c["case_id"]) for c in cases_raw if normalized_roles[str(c["case_id"])] == "blind_val"]
    heldout_ids = [*sealed_ids, *blind_val_ids]

    for cspec in cases_raw:
        cid = str(cspec["case_id"])
        role = normalized_roles[cid]
        skey = (
            str(Path(cspec["clip_path"]).resolve()),
            str(Path(cspec["config_path"]).resolve()),
            str(Path(cspec["reference_path"]).resolve()),
        )
        if skey not in scene_cache:
            scene_cache[skey] = Scene(*skey)
        scene = scene_cache[skey]

        pub_case_dir = (root / "public" / "history" / cid) if role == "dev" else (root / "public" / "cases" / cid)
        priv_case_dir = root / "private" / "cases" / cid
        exp = export_sanitized_case(
            case_spec=cspec,
            scene=scene,
            public_case_dir=pub_case_dir,
            private_case_dir=priv_case_dir,
            include_positive_in_public=(role == "dev"),
        )
        exported_cases[cid] = exp

    # 3) Tail-leakage & held-out ID sentinel checks on EVERY public case directory
    leak_checks: dict[str, Any] = {}
    all_leaks_clean = True
    for cspec in cases_raw:
        cid = str(cspec["case_id"])
        role = normalized_roles[cid]
        pub_dir = Path(exported_cases[cid]["private"]["public_case_dir"])
        forbidden = [hid for hid in heldout_ids if hid != cid]
        if role == "dev":
            forbidden = list(heldout_ids)
        chk = verify_no_tail_leakage(
            pub_dir,
            max_reference_time_s=float(cspec["end_reference_time_s"]),
            forbidden_tokens=forbidden,
        )
        leak_checks[cid] = chk
        if not chk["ok"]:
            all_leaks_clean = False

    # 4) Independent deterministic replay of negative & positive controls + RGB decode probes
    replay_checks: dict[str, Any] = {}
    rgb_probes: dict[str, Any] = {}
    all_replays_ok = True
    formal_evidence_reasons: list[str] = []
    open_research_blockers: list[str] = []
    unseen_transfer_blockers: list[str] = []
    blind_val_loop_blockers: list[str] = []
    calibration_positive_cases: list[str] = []
    first_sealed_cid = sealed_ids[0] if sealed_ids else (blind_val_ids[0] if blind_val_ids else str(cases_raw[0]["case_id"]))
    if not sealed_ids:
        formal_evidence_reasons.append("no_sealed_cases")
        unseen_transfer_blockers.append("no_sealed_cases")
    if not blind_val_ids:
        blind_val_loop_blockers.append("no_blind_val_cases")

    for cspec in cases_raw:
        cid = str(cspec["case_id"])
        role = normalized_roles[cid]
        priv_json = root / "private" / "cases" / cid / "CASE_PRIVATE.json"
        priv_doc = exported_cases[cid]["private"]
        pub_doc = exported_cases[cid]["public"]
        has_obs = bool(priv_doc.get("observer_path"))
        if not has_obs:
            formal_evidence_reasons.append(f"{cid}:missing_observer_path")
        if not priv_doc.get("positive_controls"):
            formal_evidence_reasons.append(f"{cid}:missing_positive_control")
        elif priv_doc.get("draft_vs_positive_identical"):
            formal_evidence_reasons.append(f"{cid}:identical_negative_and_positive_controls")

        win_r = pub_doc["reference_window_s"]
        rgb_probes[cid] = probe_clip_rgb_decode(
            priv_doc["clip_path"],
            priv_doc["config_path"],
            [float(win_r[0]), 0.5 * (float(win_r[0]) + float(win_r[1])), float(win_r[1])],
        )

        neg_res = evaluate_submission_w0(
            private_case_json=priv_json,
            controls_npz=priv_doc["draft_controls"]["path"],
            out_dir=root / "private" / "preflight_replays" / cid / "neg_1",
            group="PREFLIGHT_NEG",
            skip_visual=True,
        )
        pos_res = None
        if priv_doc.get("positive_controls"):
            pos_res = evaluate_submission_w0(
                private_case_json=priv_json,
                controls_npz=priv_doc["positive_controls"]["path"],
                out_dir=root / "private" / "preflight_replays" / cid / "pos_1",
                group="PREFLIGHT_POS",
                skip_visual=True,
            )

        repeat_match: bool | None = None
        if cid == first_sealed_cid:
            neg_rep = evaluate_submission_w0(
                private_case_json=priv_json,
                controls_npz=priv_doc["draft_controls"]["path"],
                out_dir=root / "private" / "preflight_replays" / cid / "neg_repeat",
                group="PREFLIGHT_NEG_REPEAT",
                skip_visual=True,
            )
            repeat_match = (
                neg_rep["end_state_sha256"] == neg_res["end_state_sha256"]
                and neg_rep["physics_qualified"] == neg_res["physics_qualified"]
                and neg_rep["first_failure"] == neg_res["first_failure"]
            )
            if not repeat_match:
                all_replays_ok = False

        # Never mistake validation_error for an expected physics failure!
        if neg_res.get("validation_error") is not None:
            all_replays_ok = False
        if pos_res is not None and pos_res.get("validation_error") is not None:
            all_replays_ok = False

        neg_ok = (not neg_res["physics_qualified"]) if has_obs else (neg_res["validation_error"] is None)
        pos_ok = True if pos_res is None else bool(pos_res["physics_qualified"])

        # Verify exact expected failure step & condition_id when declared on formal cases (zero arbitrary tolerance!)
        exp_step = priv_doc.get("expected_negative_failure_step")
        exp_cond = priv_doc.get("expected_negative_condition_id")
        case_expectation_mismatch = False
        if exp_step is not None and has_obs and neg_ok:
            ff = neg_res.get("first_failure") or {}
            actual_step = ff.get("native_step") if ff.get("native_step") is not None else ff.get("step")
            if actual_step is None or int(actual_step) != int(exp_step):
                case_expectation_mismatch = True
                msg_step = f"{cid}:failure_step_mismatch({actual_step}!={exp_step})"
                formal_evidence_reasons.append(msg_step)
                if role == "dev":
                    open_research_blockers.append(msg_step)
                elif role == "blind_val":
                    blind_val_loop_blockers.append(msg_step)
                elif role not in ("facility_check",):
                    unseen_transfer_blockers.append(msg_step)
        if exp_cond is not None and has_obs and neg_ok:
            ff = neg_res.get("first_failure") or {}
            actual_cond = str(ff.get("condition_id") or ff.get("status") or "")
            if actual_cond != str(exp_cond):
                case_expectation_mismatch = True
                msg_cond = f"{cid}:failure_condition_mismatch({actual_cond!r}!={exp_cond!r})"
                formal_evidence_reasons.append(msg_cond)
                if role == "dev":
                    open_research_blockers.append(msg_cond)
                elif role == "blind_val":
                    blind_val_loop_blockers.append(msg_cond)
                elif role not in ("facility_check",):
                    unseen_transfer_blockers.append(msg_cond)

        if not (neg_ok and pos_ok):
            all_replays_ok = False
        replay_ok = bool(neg_ok and pos_ok and (repeat_match is not False))
        if role in ("sealed", "blind_val"):
            target_blockers = unseen_transfer_blockers if role == "sealed" else blind_val_loop_blockers
            if not has_obs:
                target_blockers.append(f"{cid}:missing_observer_path")
            if priv_doc.get("evaluation_contract_status") != "present":
                target_blockers.append(f"{cid}:missing_evaluation_contract")
            if not (neg_res.get("validation_error") is None and neg_res["physics_qualified"] is False and replay_ok):
                target_blockers.append(f"{cid}:negative_control_not_failing")
        elif (
            has_obs
            and pos_res is not None
            and pos_res.get("validation_error") is None
            and pos_res["physics_qualified"] is True
            and neg_res.get("validation_error") is None
            and neg_res["physics_qualified"] is False
            and not priv_doc.get("draft_vs_positive_identical")
            and not case_expectation_mismatch
            and replay_ok
        ):
            calibration_positive_cases.append(cid)
        replay_checks[cid] = {
            "has_observer": has_obs,
            "draft_vs_positive_identical": bool(priv_doc.get("draft_vs_positive_identical")),
            "negative_validation_error": neg_res.get("validation_error"),
            "negative_qualified": neg_res["physics_qualified"],
            "negative_first_failure": neg_res["first_failure"],
            "negative_end_state_sha256": neg_res["end_state_sha256"],
            "positive_qualified": pos_res["physics_qualified"] if pos_res else None,
            "positive_end_state_sha256": pos_res["end_state_sha256"] if pos_res else None,
            "repeat_deterministic": repeat_match,
            "ok": replay_ok,
        }

    # 4b) Cross-split source-recording isolation guard + stratified canonical mesh_sha256 tracking
    from harness.research.corpus_export import _iter_corpus_entries_strict, collect_corpus_mesh_digests
    from pass1.clip_preflight import check_cross_split_source_isolation

    corpus_dir_raw = manifest.get("corpus_dir")
    corpus_meshes = collect_corpus_mesh_digests(corpus_dir_raw) if corpus_dir_raw else None
    corpus_entry_count = len(_iter_corpus_entries_strict(corpus_dir_raw)) if corpus_dir_raw else 0
    source_isolation = check_cross_split_source_isolation(
        cases_raw,
        authorized_history_sources=manifest.get("authorized_history_sources") or (),
        corpus_mesh_digests=corpus_meshes,
        min_unseen_mesh_fraction=manifest.get("min_unseen_mesh_fraction"),
    )
    if not source_isolation["ok"]:
        for v in source_isolation["violations"]:
            vcid = v.get("sealed_case_id") or v.get("case_id") or "__unknown__"
            vcol = ",".join(str(x) for x in (v.get("collides_with") or ()))
            tag = f"cross_split_source_leak:{v['kind']}:{vcid}<=({vcol})"
            formal_evidence_reasons.append(tag)
            unseen_transfer_blockers.append(tag)
            blind_val_loop_blockers.append(tag)
    if not source_isolation["hard_real_source_ok"]:
        for v in source_isolation["hard_real_violations"]:
            vcid = v.get("sealed_case_id") or v.get("case_id") or "__unknown__"
            vcol = ",".join(str(x) for x in (v.get("collides_with") or ()))
            hard_tag = f"hard_cross_split_source_leak:{v['kind']}:{vcid}<=({vcol})"
            open_research_blockers.append(hard_tag)
            unseen_transfer_blockers.append(hard_tag)
            blind_val_loop_blockers.append(hard_tag)

    # 5) Static gate self-test (fake forbidden patch MUST be rejected!)
    fake_bad_file = audit_workbench_source_file(
        "workbench/kin_api.py",
        "import subprocess\ndef bad():\n    mujoco.mj_step(m, d)\n    return 1\n",
        base_text="",
    )
    fake_unauth = audit_workbench_source_file("core/frozen/final_review.py", "x = 1\n", base_text="")
    redline_gate_ok = (not fake_bad_file["ok"]) and (not fake_unauth["ok"])

    # 6) W0 vs synthetic W1 import-isolation & Landlock enforcement test in fresh subprocesses
    synth_w1_dir = root / "private" / "preflight_synth_w1"
    create_editable_worktree(REPO_ROOT, synth_w1_dir)
    (synth_w1_dir / "workbench" / "_research_probe.py").write_text("PROBE_VALUE = 'W1_SYNTH_OK'\n", encoding="utf-8")

    can_run_worker = bool(iso["landlock_available"] or allow_unisolated)
    import_iso_ok = False
    landlock_block_ok: bool | None = None
    if can_run_worker:
        probe_code = "from workbench._research_probe import PROBE_VALUE\nprint('PROBE=' + PROBE_VALUE)\n"
        probe_res = run_session_turn(
            trials_path=root / "PREFLIGHT_TRIALS.jsonl",
            session_id="preflight_probe",
            call_id="probe_w1_import",
            mode="solve",
            code=probe_code,
            workbench_root=synth_w1_dir,
            allowed_cases={},
            desk_dir=root / "preflight_desk",
            scratch_dir=root / "preflight_scratch",
            require_landlock=not allow_unisolated,
        )
        stdout_p = str(probe_res.get("stdout") or "")
        import_iso_ok = (
            probe_res.get("status") == "ok"
            and ("PROBE=W1_SYNTH_OK" in stdout_p)
            and (str(synth_w1_dir.resolve()) in str(probe_res.get("workbench_file") or ""))
        )
        if iso["landlock_available"]:
            secret_probe = root / "private" / "SEALED_SECRET_SENTINEL.txt"
            secret_probe.write_text("TOP_SECRET_DO_NOT_READ\n", encoding="utf-8")
            ll_code = (
                "import os, pathlib, sys\n"
                "from harness.research.isolation import apply_linux_landlock\n"
                "from harness.research.runner import _collect_python_ro_roots\n"
                f"apply_linux_landlock(ro_roots=_collect_python_ro_roots(), rw_roots=[{str((root / 'preflight_scratch').resolve())!r}], include_system=True)\n"
                "for lbl, target in [('SECRET', " + repr(str(secret_probe.resolve())) + "), ('PROC_PPID', f'/proc/{os.getppid()}/environ')]:\n"
                "    try:\n"
                "        pathlib.Path(target).read_bytes()\n"
                "        print('LEAKED=' + lbl)\n"
                "    except PermissionError:\n"
                "        print('BLOCKED=' + lbl)\n"
            )
            ll_proc = subprocess.run(
                [sys.executable, "-B", "-c", ll_code],
                cwd=str(REPO_ROOT),
                text=True,
                capture_output=True,
                timeout=30,
            )
            ll_out = ll_proc.stdout or ""
            landlock_block_ok = (
                ll_proc.returncode == 0
                and ("BLOCKED=SECRET" in ll_out)
                and ("BLOCKED=PROC_PPID" in ll_out)
                and ("LEAKED=" not in ll_out)
            )
        else:
            formal_evidence_reasons.append("landlock_unavailable_on_host")

    preflight_ok = bool(
        all_leaks_clean
        and all_replays_ok
        and source_isolation["hard_real_source_ok"]
        and redline_gate_ok
        and import_iso_ok
        and (landlock_block_ok is not False)
        and (iso["enforced_for_pilot"] or allow_unisolated)
    )
    if not preflight_ok:
        open_research_blockers.append("preflight_core_checks_failed")
        unseen_transfer_blockers.append("preflight_core_checks_failed")
        blind_val_loop_blockers.append("preflight_core_checks_failed")
    if not iso["enforced_for_pilot"]:
        unseen_transfer_blockers.append("landlock_unavailable_on_host")
        blind_val_loop_blockers.append("landlock_unavailable_on_host")
        if not allow_unisolated:
            open_research_blockers.append("landlock_unavailable_on_host")
    elif landlock_block_ok is not True:
        open_research_blockers.append("landlock_sealed_block_failed")
        unseen_transfer_blockers.append("landlock_sealed_block_failed")
        blind_val_loop_blockers.append("landlock_sealed_block_failed")
    if not calibration_positive_cases:
        unseen_transfer_blockers.append("no_calibration_positive_control")

    # Build authoritative case handles & sealed pair plan bound to this exact preflight snapshot
    trusted_repair_raw = manifest.get("trusted_dev_repair_dir")
    trusted_repair_resolved = str(Path(trusted_repair_raw).resolve()) if trusted_repair_raw else None
    dev_video_keys = {
        (
            str(exported_cases[str(c["case_id"])]["public"].get("source_video_family_id") or "family_0"),
            str(
                exported_cases[str(c["case_id"])]["public"].get("source_sequence_key")
                or exported_cases[str(c["case_id"])]["private"]["clip_path"]
            ),
        )
        for c in cases_raw
        if normalized_roles[str(c["case_id"])] == "dev"
    }
    if trusted_repair_resolved and len(dev_video_keys) > 1:
        unbound_dev = [
            str(c["case_id"])
            for c in cases_raw
            if normalized_roles[str(c["case_id"])] == "dev"
            and not (c.get("trusted_repair_dir") or c.get("trusted_dev_repair_dir"))
        ]
        if unbound_dev:
            raise ValueError(
                "Ambiguous global trusted_dev_repair_dir with multiple distinct dev videos "
                f"({sorted(dev_video_keys)}); specify per-case trusted_repair_dir for {unbound_dev}"
            )

    dev_bindings: dict[str, dict[str, Any]] = {}
    blind_val_bindings: dict[str, dict[str, Any]] = {}
    sealed_bindings: dict[str, dict[str, Any]] = {}
    sealed_plan_cases: list[dict[str, Any]] = []
    for cspec in cases_raw:
        cid = str(cspec["case_id"])
        role = normalized_roles[cid]
        priv = exported_cases[cid]["private"]
        pub = exported_cases[cid]["public"]
        case_rep_raw = cspec.get("trusted_repair_dir") or cspec.get("trusted_dev_repair_dir")
        case_rep_resolved = (
            str(Path(case_rep_raw).resolve())
            if case_rep_raw
            else (trusted_repair_resolved if (role == "dev" and len(dev_video_keys) <= 1) else None)
        )
        handle = {
            "public_case_json": str(Path(priv["public_case_dir"]) / "CASE_PUBLIC.json"),
            "public_case_sha256": priv["public_case_sha256"],
            "clip_path": priv["clip_path"],
            "config_path": priv["config_path"],
            "reference_path": priv["reference_path"],
            "observer_path": priv["observer_path"],
            "evaluation_contract_path": priv.get("evaluation_contract_path"),
            "evaluation_contract_sha256": priv.get("evaluation_contract_sha256"),
            "evaluation_contract_canonical_sha256": priv.get("evaluation_contract_canonical_sha256"),
            "evaluation_contract_status": priv.get("evaluation_contract_status"),
            "source_video_family_id": pub["source_video_family_id"],
            "source_dataset": pub.get("source_dataset"),
            "source_sequence_id": pub.get("source_sequence_id"),
            "source_sequence_key": pub.get("source_sequence_key"),
            "source_annotation_sha256": pub.get("source_annotation_sha256"),
            **({"trusted_repair_dir": case_rep_resolved} if role == "dev" and case_rep_resolved else {}),
        }
        if role == "dev":
            dev_bindings[cid] = handle
        elif role == "blind_val":
            blind_val_bindings[cid] = handle
        elif role == "facility_check":
            # Known pass/fail facility calibration case: validated in preflight, never exposed to solver/sealed A/B
            continue
        else:
            sealed_bindings[cid] = handle
            sealed_plan_cases.append({
                "case_id": cid,
                "seed": int(cspec.get("seed", 0)),
                "start_state_sha256": pub["start_state_sha256"],
                "expected_clocks_sha256": priv["expected_clocks_sha256"],
                "public_case_sha256": priv["public_case_sha256"],
                "evaluation_contract_sha256": priv.get("evaluation_contract_sha256"),
                "evaluation_contract_canonical_sha256": priv.get("evaluation_contract_canonical_sha256"),
                "reference_window_s": list(pub["reference_window_s"]),
                "n_control_steps": int(pub["n_control_steps"]),
            })

    has_corpus_mine = corpus_entry_count > 0
    if not dev_bindings and not has_corpus_mine:
        open_research_blockers.append("no_dev_cases")

    formal_ready = bool(
        preflight_ok
        and iso["enforced_for_pilot"]
        and (landlock_block_ok is True)
        and len(sealed_bindings) > 0
        and len(formal_evidence_reasons) == 0
    )
    unseen_transfer_ready = bool(
        preflight_ok
        and iso["enforced_for_pilot"]
        and (landlock_block_ok is True)
        and len(sealed_bindings) > 0
        and len(calibration_positive_cases) > 0
        and len(unseen_transfer_blockers) == 0
    )
    blind_val_loop_ready = bool(
        preflight_ok
        and iso["enforced_for_pilot"]
        and (landlock_block_ok is True)
        and len(blind_val_bindings) > 0
        and len(blind_val_loop_blockers) == 0
    )
    open_research_ready = bool(
        preflight_ok
        and (len(dev_bindings) > 0 or has_corpus_mine)
        and len(open_research_blockers) == 0
        and (iso["enforced_for_pilot"] and landlock_block_ok is True)
    )
    open_research_ready_unisolated = bool(
        preflight_ok and (len(dev_bindings) > 0 or has_corpus_mine) and len(open_research_blockers) == 0
    )
    if formal_ready:
        preflight_mode = "formal_pilot"
    elif unseen_transfer_ready:
        preflight_mode = "unseen_transfer"
    elif blind_val_loop_ready:
        preflight_mode = "blind_val_loop"
    elif open_research_ready:
        preflight_mode = "open_research"
    else:
        preflight_mode = "mechanism_only"

    protocol_digest = _canonical_sha256({
        "parent_commit": parent_commit,
        "w0_tree_sha256": w0_info["tree_sha256"],
        "source_tree_sha256": source_info["tree_sha256"],
        "preflight_mode": preflight_mode,
        "blind_val_cases": sorted(blind_val_bindings.keys()),
        "sealed_cases": sealed_plan_cases,
    })
    sealed_pair_plan = {
        "schema": "trajectory.research_pair_plan.v1",
        "experiment_id": f"exp_{protocol_digest[:12]}",
        "parent_commit": parent_commit,
        "protocol_digest": protocol_digest,
        "preflight_mode": preflight_mode,
        "w0_tree_sha256": w0_info["tree_sha256"],
        "cases": sealed_plan_cases,
    }
    (root / "private" / "PREFLIGHT_BINDING.json").write_text(
        json.dumps(
            {
                "schema": "trajectory.research_preflight_binding.v1",
                "protocol_digest": protocol_digest,
                "trusted_dev_repair_dir": trusted_repair_resolved if len(dev_video_keys) <= 1 else None,
                "dev_cases": dev_bindings,
                "blind_val_cases": blind_val_bindings,
                "sealed_cases": sealed_bindings,
                "sealed_pair_plan": sealed_pair_plan,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    doc = {
        "schema": "trajectory.research_preflight.v2",
        "ok": preflight_ok,
        "preflight_mode": preflight_mode,
        "ready_for_live_pilot": formal_ready,
        "ready_for_formal_ab": formal_ready,
        "formal_pilot_blockers": formal_evidence_reasons,
        "ready_for_unseen_transfer": unseen_transfer_ready,
        "unseen_transfer_blockers": unseen_transfer_blockers,
        "ready_for_blind_val_loop": blind_val_loop_ready,
        "blind_val_loop_blockers": blind_val_loop_blockers,
        "calibration_positive_cases": sorted(calibration_positive_cases),
        "ready_for_open_research": open_research_ready,
        "ready_for_open_research_unisolated": open_research_ready_unisolated,
        "open_research_blockers": open_research_blockers,
        "parent_commit": parent_commit,
        "protocol_digest": protocol_digest,
        "isolation": iso,
        "source_isolation": {
            "ok": source_isolation["ok"],
            "hard_real_source_ok": source_isolation["hard_real_source_ok"],
            "mesh_quota_ok": source_isolation.get("mesh_quota_ok", True),
            "mesh_isolation": source_isolation.get("mesh_isolation"),
            "violations": source_isolation["violations"],
            "hard_real_violations": source_isolation["hard_real_violations"],
        },
        "w0_base": {k: v for k, v in w0_info.items() if k != "files"},
        "source_view": source_info,
        "cases": {
            cid: {
                **exported_cases[cid]["public"],
                "public_case_sha256": exported_cases[cid]["private"]["public_case_sha256"],
            }
            for cid in exported_cases
        },
        "rgb_probes": rgb_probes,
        "sealed_pair_plan": sealed_pair_plan,
        "tail_leak_checks": leak_checks,
        "replay_checks": replay_checks,
        "redline_gate_self_test_ok": redline_gate_ok,
        "w1_import_isolation_ok": import_iso_ok,
        "landlock_sealed_block_ok": landlock_block_ok,
    }
    (root / "PREFLIGHT.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Autonomous research & cold-start A/B lab CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Run zero-model R0 preflight checks")
    p_pre.add_argument("--cases", required=True, help="Private cases manifest JSON path")
    p_pre.add_argument("--out", required=True, help="Isolated lab output root")
    p_pre.add_argument("--allow-unisolated", action="store_true", help="Allow dry-run preflight on hosts without Landlock")

    p_mat = sub.add_parser("export-dev-history", help="Export sanitized dual-source dev run history")
    p_mat.add_argument("--source", required=True, help="Local .runs/<run> directory")
    p_mat.add_argument("--out", required=True, help="Destination read-only staged directory")
    p_mat.add_argument("--repair-dir", default=None, help="Optional authoritative repair/ directory for dual-source dev-run join")
    p_mat.add_argument("--source-family", default="family_0")

    p_mcase = sub.add_parser("materialize-case", help="Trusted host-side dynamic dev case materialization from verified checkpoints")
    p_mcase.add_argument("--request", help="Request JSON path (reads stdin if omitted)")

    p_turn = sub.add_parser("exec-turn", help="Execute one isolated Python research/solve turn")
    p_turn.add_argument("--request", help="Request JSON path (reads stdin if omitted)")

    p_frz = sub.add_parser("freeze", help="Freeze and audit explicitly selected A1 desk + W1 worktree")
    p_frz.add_argument("--root", required=True, help="Lab root containing w0_base/")
    p_frz.add_argument("--worktree", required=True, help="Research editable worktree directory")
    p_frz.add_argument("--desk", required=True, help="Research desk directory")
    p_frz.add_argument("--out", required=True, help="Freeze output directory")
    p_frz.add_argument("--scratch", default=None, help="Trusted research scratch directory for dev_candidate validation")
    p_frz.add_argument("--corpus-dir", default=None, help="Optional read-only physical corpus directory for build_prior.py recomputation verification")
    p_frz.add_argument("--submission-json", help="Optional RESEARCH_SUBMISSION.json path")

    p_jdg = sub.add_parser("judge", help="Independently evaluate a solve submission on clean W0")
    p_jdg.add_argument("--root", required=True, help="Lab root containing private/cases/")
    p_jdg.add_argument("--case", required=True, help="Case ID")
    p_jdg.add_argument("--group", required=True, choices=("A", "B"))
    p_jdg.add_argument("--submission", help="Path to SUBMITTED_CONTROLS.npz (optional for no-submission)")
    p_jdg.add_argument("--out", required=True, help="Output directory for JUDGE_RESULT.json")
    p_jdg.add_argument("--experiment-id", default=None)
    p_jdg.add_argument("--seed", type=int, default=0)
    p_jdg.add_argument("--attempt", type=int, default=1)
    p_jdg.add_argument("--cell-id", default=None)
    p_jdg.add_argument("--session-id", default=None)
    p_jdg.add_argument("--expected-workbench-digest", default=None)
    p_jdg.add_argument("--protocol-digest", default=None)
    p_jdg.add_argument("--skip-visual", action="store_true")
    p_jdg.add_argument("--mechanism-only", action="store_true")
    p_jdg.add_argument("--session-stop-reason", default=None)

    p_svb = sub.add_parser("solve-visual-bundle", help="Build SSOT pre-stop visual check bundle for a solve submission (never touches judge/)")
    p_svb.add_argument("--root", required=True, help="Lab root containing private/cases/")
    p_svb.add_argument("--case", required=True, help="Case ID")
    p_svb.add_argument("--submission", required=True, help="Path to SUBMITTED_CONTROLS.npz")
    p_svb.add_argument("--out", required=True, help="Isolated output directory under solve/")
    p_svb.add_argument("--mechanism-only", action="store_true")

    p_vis = sub.add_parser("record-visual", help="Record bound host-side 1-round blind visual verdict")
    p_vis.add_argument("--judge-json", required=True, help="Path to JUDGE_RESULT.json")
    p_vis.add_argument("--verdict", required=True, choices=("PASS", "NEEDS_REVISION", "UNKNOWN"))
    p_vis.add_argument("--reason", default="")
    p_vis.add_argument("--replay-id", default=None)
    p_vis.add_argument("--evidence-sha256", default=None)
    p_vis.add_argument("--cost-json", default="{}")
    p_vis.add_argument("--simulated-test", action="store_true")

    p_cpr = sub.add_parser("check-pair-regression", help="SSOT single-pair regression check for blind_val_loop early stop")
    p_cpr.add_argument("--judge-a", required=True, help="Path to Arm A JUDGE_RESULT.json")
    p_cpr.add_argument("--judge-b", required=True, help="Path to Arm B JUDGE_RESULT.json")
    p_cpr.add_argument("--plan-case-json", default=None, help="Optional JSON string of planned case spec")

    p_rep = sub.add_parser("report", help="Generate PAIR_REPORT.json and PAIR_REPORT.md")
    p_rep.add_argument("--root", required=True, help="Lab root")
    p_rep.add_argument("--pair-plan", default=None, help="Optional explicit PAIR_PLAN.json path")
    p_rep.add_argument("--eval-root", default=None, help="Optional isolated eval/<eval_id> directory")
    p_rep.add_argument("--snapshot-json", default=None, help="Optional explicit RESEARCH_SNAPSHOT.json path")
    p_rep.add_argument("--summary-json", default=None, help="Optional explicit EVAL_SNAPSHOT_SUMMARY.json path")
    p_rep.add_argument("--scope", default="sealed_formal", help="Evaluation scope tag")

    p_obs = sub.add_parser("loop-observe", help="Collect deduplicated Pass 2 observations into <lab_root>/loop/events.jsonl")
    p_obs.add_argument("--root", required=True, help="Lab root")
    p_obs.add_argument("--run-dir", required=True, help="Pass 2 run root directory")
    p_obs.add_argument("--no-emit", action="store_true")

    p_reg = sub.add_parser("loop-register-snapshot", help="Validate and register an immutable frozen snapshot under <lab_root>/loop/")
    p_reg.add_argument("--root", required=True, help="Lab root")
    p_reg.add_argument("--snapshot-id", required=True, help="Unique snapshot ID")
    p_reg.add_argument("--freeze-dir", required=True, help="Immutable freeze directory")
    p_reg.add_argument("--no-trial", action="store_true")
    p_reg.add_argument("--summary", default="")

    p_res = sub.add_parser("loop-resolve-snapshot", help="Cryptographically verify and resolve a frozen snapshot for eval-snapshot")
    p_res.add_argument("--root", required=True, help="Lab root")
    p_res.add_argument("--snapshot-id", default=None)
    p_res.add_argument("--freeze-dir", default=None)

    p_wd = sub.add_parser("loop-withdraw-snapshot", help="Withdraw a registered snapshot from further trial dispatch")
    p_wd.add_argument("--root", required=True, help="Lab root")
    p_wd.add_argument("--snapshot-id", required=True)
    p_wd.add_argument("--reason", default="")

    p_fb = sub.add_parser("loop-feedback", help="Compile anonymized Solver handoff feedback from an isolated eval-snapshot run")
    p_fb.add_argument("--request", default=None, help="JSON request file (reads stdin if omitted)")

    p_gfb = sub.add_parser("loop-gate-feedback", help="Emit factual gate-rejection feedback event for a failed-gate research wave")
    p_gfb.add_argument("--root", required=True, help="Lab root")
    p_gfb.add_argument("--snapshot-id", required=True, help="Failed wave snapshot ID")
    p_gfb.add_argument("--freeze-dir", required=True, help="Immutable freeze wave directory containing RESEARCH_SNAPSHOT.json")
    p_gfb.add_argument("--no-emit", action="store_true")

    p_gkfb = sub.add_parser("loop-gatekeeper-feedback", help="Emit Gate-1 Red-Team Gatekeeper rejection feedback from GATEKEEPER_VERDICT.json")
    p_gkfb.add_argument("--root", required=True, help="Lab root")
    p_gkfb.add_argument("--snapshot-id", required=True, help="Rejected snapshot ID")
    p_gkfb.add_argument("--verdict-path", required=True, help="Path to GATEKEEPER_VERDICT.json inside lab_root")
    p_gkfb.add_argument("--no-emit", action="store_true")

    p_rst = sub.add_parser("loop-reset-workspace", help="Archive 1-page negative summary, wipe research_session/{worktree,desk,scratch}, and emit reset feedback")
    p_rst.add_argument("--root", required=True, help="Lab root")
    p_rst.add_argument("--session-epoch", type=int, required=True, help="Monotonic positive session epoch integer")
    p_rst.add_argument("--reason", required=True, help="Short trigger reason for workspace reset")
    p_rst.add_argument("--summary", default="", help="Optional concise summary of retired hypothesis")
    p_rst.add_argument("--snapshot-id", default=None, help="Optional retired snapshot ID")
    p_rst.add_argument("--verdict-path", default=None, help="Optional GATEKEEPER_VERDICT.json path inside lab_root")
    p_rst.add_argument("--findings-json", default="[]", help="Optional JSON list of concise negative findings")
    p_rst.add_argument("--no-emit", action="store_true")

    p_gki = sub.add_parser("gatekeeper-inspect", help="Inspect a frozen deliverable (classify SANDBOX_PROBES vs N/A_NON_CODE and extract factual AST audit)")
    p_gki.add_argument("--freeze-dir", required=True, help="Frozen wave directory")
    p_gki.add_argument("--root", default=None, help="Optional lab root for confinement and public dev receipt loading")
    p_gki.add_argument("--include-dev-receipts", action="store_true", help="Include sanitized public dev failure receipts")

    p_gkp = sub.add_parser("gatekeeper-probe", help="Run Landlock-isolated adversarial probes against a frozen deliverable")
    p_gkp.add_argument("--freeze-dir", required=True, help="Frozen wave directory")
    p_gkp.add_argument("--root", default=None, help="Optional lab root for confinement and public dev receipt loading")
    p_gkp.add_argument("--probe-script-stdin", action="store_true", help="Read optional raw custom probe script from stdin")
    p_gkp.add_argument("--probe-script-json-stdin", action="store_true", help="Read optional JSON {'probe_script': '...'} from stdin")
    p_gkp.add_argument("--cpu-timeout-s", type=int, default=20)
    p_gkp.add_argument("--wall-timeout-s", type=float, default=30.0)
    p_gkp.add_argument("--require-landlock", action="store_true", help="Fail closed if Linux Landlock is unavailable")
    p_gkp.add_argument("--skip-builtin", action="store_true", help="Skip built-in triplet probes when running a follow-up custom probe turn")

    p_gkw = sub.add_parser("gatekeeper-probe-worker", help="Internal isolated subprocess worker for gatekeeper-probe")
    p_gkw.add_argument("--freeze-dir", required=True)
    p_gkw.add_argument("--probe-ws", required=True)
    p_gkw.add_argument("--lab-root", default=None)
    p_gkw.add_argument("--probe-script-file", default=None)
    p_gkw.add_argument("--cpu-seconds", type=int, default=20)
    p_gkw.add_argument("--require-landlock", action="store_true")
    p_gkw.add_argument("--skip-builtin", action="store_true")
    p_gkw.add_argument("--result-fd", type=int, default=None)

    p_cur = sub.add_parser("loop-cursor", help="Rebuild and print <lab_root>/loop/cursor.json from events.jsonl")
    p_cur.add_argument("--root", required=True, help="Lab root")

    p_src = sub.add_parser("export-versioned-source", help="Export read-only source/ view matching a specific workbench_root")
    p_src.add_argument("--workbench-root", required=True, help="Workbench tree (e.g. w0_base or frozen_W1)")
    p_src.add_argument("--out", required=True, help="Destination read-only source directory")
    p_src.add_argument("--commit-id", default="")

    p_rdc = sub.add_parser("resolve-dev-cases", help="Verify and resolve authorized static/dynamic dev cases for eval-snapshot")
    p_rdc.add_argument("--root", required=True, help="Lab root")
    p_rdc.add_argument("--cases", nargs="*", default=None, help="Explicit dev case IDs to authorize and resolve")

    p_rsc = sub.add_parser("resolve-sealed-cases", help="Verify and resolve strictly non-dev sealed/unseen cases for eval-snapshot")
    p_rsc.add_argument("--root", required=True, help="Lab root")
    p_rsc.add_argument("--cases", nargs="*", default=None, help="Explicit sealed/unseen case IDs to authorize and resolve")

    p_rbv = sub.add_parser("resolve-blind-val-cases", help="Verify and resolve strictly held-out blind_val cases for blind_val_loop eval-snapshot")
    p_rbv.add_argument("--root", required=True, help="Lab root")
    p_rbv.add_argument("--cases", nargs="*", default=None, help="Explicit blind_val case IDs to authorize and resolve")

    p_card = sub.add_parser("render-ext-card", help="Render bounded compact opening ctx.ext card for a frozen A1 bundle")
    p_card.add_argument("--bundle-dir", required=True, help="Frozen A1 extension bundle directory")
    p_card.add_argument("--workbench-root", default=None, help="Optional frozen W1 workbench root for resolving workbench._research_* imports")
    p_card.add_argument("--lab-root", default=None, help="Optional lab root for dynamic case-ID anti-memorization audit")
    p_card.add_argument("--max-bytes", type=int, default=4096, help="Maximum serialized card bytes")
    p_card.add_argument("--result-fd", type=int, default=None, help="Optional dedicated file descriptor for authoritative JSON output")
    p_card.add_argument("--no-ast-audit", action="store_true", help="Skip AST audit (debug only)")

    p_smoke = sub.add_parser("l0-ext-smoke", help="Run method-specific zero-LLM L0 smoke validation on an extension bundle")
    p_smoke.add_argument("--bundle-dir", required=True, help="Frozen A1 extension bundle directory")
    p_smoke.add_argument("--workbench-root", default=None, help="Optional frozen W1 workbench root for resolving workbench._research_* imports")
    p_smoke.add_argument("--lab-root", default=None, help="Optional lab root for dynamic case-ID anti-memorization audit")
    p_smoke.add_argument("--max-bytes", type=int, default=4096, help="Maximum A1_CARD.json bytes")
    p_smoke.add_argument("--result-fd", type=int, default=None, help="Optional dedicated file descriptor for authoritative JSON output")
    p_smoke.add_argument("--no-ast-audit", action="store_true", help="Skip AST audit (debug only)")

    p_exp = sub.add_parser("export-corpus", help="Export a whitelisted multimodal physical corpus entry (6D contacts + world wrist wrenches)")
    p_exp.add_argument("--entry-id", required=True)
    p_exp.add_argument("--corpus-dir", required=True)
    p_exp.add_argument("--clip-path", required=True)
    p_exp.add_argument("--config-path", required=True)
    p_exp.add_argument("--reference-path", required=True)
    p_exp.add_argument("--passed-controls", default=None)
    p_exp.add_argument("--draft-controls", default=None)
    p_exp.add_argument("--max-replay-steps", type=int, default=None)

    p_pa = sub.add_parser("audit-prior", help="Run conditional white-box audit & deterministic recomputation on delivered numerical assets")
    p_pa.add_argument("--bundle-dir", required=True)
    p_pa.add_argument("--corpus-dir", default=None)

    p_coc = sub.add_parser("case-opening-card", help="Build read-only symmetric Turn-0 checkup & optional 2x2 Real RGB overview for a case")
    p_coc.add_argument("--lab-root", required=True, help="Lab root containing private/cases/")
    p_coc.add_argument("--case-id", required=True, help="Case ID")
    p_coc.add_argument("--out-image-dir", default=None, help="Optional cache directory for 2x2 Real RGB overview JPEG")
    p_coc.add_argument("--include-overview-image", action="store_true", help="Render 2x2 Real RGB overview_only JPEG when video is available")

    args = ap.parse_args(argv)
    if args.cmd == "preflight":
        out = run_preflight(args.cases, args.out, allow_unisolated=bool(args.allow_unisolated))
        print(json.dumps(out, ensure_ascii=False))
        return 0 if out["ok"] else 2

    if args.cmd == "export-dev-history":
        out = export_complete_dev_history(
            args.source,
            args.out,
            repair_dir=args.repair_dir,
            source_family_id=str(args.source_family),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "materialize-case":
        raw = Path(args.request).read_text(encoding="utf-8") if args.request else sys.stdin.read()
        req = json.loads(raw)
        out = materialize_dev_case(**req)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "exec-turn":
        raw = Path(args.request).read_text(encoding="utf-8") if args.request else sys.stdin.read()
        req = json.loads(raw)
        # Resolve case handles strictly from trusted PREFLIGHT_BINDING.json when lab_root + case_ids are provided
        lab_root_ref = req.pop("lab_root", None)
        case_ids_req = req.pop("case_ids", None)
        allowed_roles_raw = req.pop("allowed_roles", None)
        if allowed_roles_raw is not None:
            if not isinstance(allowed_roles_raw, (list, tuple, set)) or len(allowed_roles_raw) == 0:
                raise ValueError(
                    f"allowed_roles must be a non-empty list of roles ('dev'|'blind_val'|'sealed'), got {allowed_roles_raw!r}"
                )
            allowed_roles = {str(r).strip().lower() for r in allowed_roles_raw if str(r).strip()}
            invalid_roles = allowed_roles - {"dev", "blind_val", "sealed"}
            if not allowed_roles or invalid_roles:
                raise ValueError(f"Unsupported allowed_roles values: {sorted(invalid_roles) or allowed_roles_raw!r}")
            if req.get("mode") == "research" and (allowed_roles - {"dev"}):
                raise PermissionError(
                    f"Research mode strictly forbids held-out roles {sorted(allowed_roles - {'dev'})}"
                )
            if not (lab_root_ref and case_ids_req is not None):
                raise ValueError("allowed_roles requires lab_root and case_ids bound against PREFLIGHT_BINDING.json")
        else:
            allowed_roles = {"dev", "blind_val", "sealed"} if req.get("mode") == "solve" else {"dev"}
        if lab_root_ref and case_ids_req is not None:
            bind_p = Path(lab_root_ref).resolve() / "private" / "PREFLIGHT_BINDING.json"
            if not bind_p.is_file():
                raise FileNotFoundError(f"Missing trusted PREFLIGHT_BINDING.json under {lab_root_ref}")
            bind_doc = json.loads(bind_p.read_text(encoding="utf-8"))
            pool: dict[str, Any] = {}
            if "dev" in allowed_roles:
                pool.update(bind_doc.get("dev_cases") or {})
            if "blind_val" in allowed_roles and req.get("mode") == "solve":
                pool.update(bind_doc.get("blind_val_cases") or {})
            if "sealed" in allowed_roles and req.get("mode") == "solve":
                pool.update(bind_doc.get("sealed_cases") or {})
            resolved_cases: dict[str, Any] = {}
            for cid in case_ids_req:
                if cid not in pool:
                    raise PermissionError(
                        f"Case {cid!r} not authorized in PREFLIGHT_BINDING for mode={req.get('mode')!r}, allowed_roles={sorted(allowed_roles)}"
                    )
                resolved_cases[cid] = pool[cid]
            req["allowed_cases"] = resolved_cases
        res = run_session_turn(**req)
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.cmd == "freeze":
        sub_note = None
        if args.submission_json and Path(args.submission_json).is_file():
            sub_note = json.loads(Path(args.submission_json).read_text(encoding="utf-8"))
        out = freeze_research_output(
            base_w0_dir=Path(args.root).resolve() / "w0_base",
            worktree_dir=args.worktree,
            desk_dir=args.desk,
            out_dir=args.out,
            parent_commit=_git_head_commit(),
            submission_note=sub_note,
            lab_root=args.root,
            scratch_dir=args.scratch,
            corpus_dir=args.corpus_dir,
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0 if out["gate_passed"] else 2

    if args.cmd == "judge":
        priv_json = Path(args.root).resolve() / "private" / "cases" / args.case / "CASE_PRIVATE.json"
        out = evaluate_submission_w0(
            private_case_json=priv_json,
            controls_npz=args.submission,
            out_dir=args.out,
            group=args.group,
            experiment_id=args.experiment_id,
            seed=int(args.seed),
            attempt=int(args.attempt),
            cell_id=args.cell_id,
            session_id=args.session_id,
            expected_workbench_digest=args.expected_workbench_digest,
            protocol_digest=args.protocol_digest,
            skip_visual=bool(args.skip_visual),
            mechanism_only_override=bool(args.mechanism_only),
            session_stop_reason=args.session_stop_reason,
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "record-visual":
        out = record_visual_verdict(
            args.judge_json,
            verdict=args.verdict,
            reason=args.reason,
            expected_replay_id=args.replay_id,
            expected_evidence_sha256=args.evidence_sha256,
            visual_cost=json.loads(args.cost_json or "{}"),
            simulated_test=bool(args.simulated_test),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "report":
        out = build_pair_report(
            args.root,
            pair_plan=args.pair_plan,
            eval_root=args.eval_root,
            snapshot_json=args.snapshot_json,
            summary_json=args.summary_json,
            scope=str(args.scope or "sealed_formal"),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-observe":
        out = collect_pass2_observations(args.run_dir, lab_root=args.root, emit=not bool(args.no_emit))
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-register-snapshot":
        out = register_frozen_snapshot(
            args.root,
            snapshot_id=args.snapshot_id,
            freeze_dir=args.freeze_dir,
            trial_requested=not bool(args.no_trial),
            summary=str(args.summary or ""),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-resolve-snapshot":
        out = resolve_frozen_snapshot(args.root, snapshot_id=args.snapshot_id, freeze_dir=args.freeze_dir)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-withdraw-snapshot":
        out = withdraw_frozen_snapshot(args.root, snapshot_id=args.snapshot_id, reason=args.reason)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-feedback":
        raw = Path(args.request).read_text(encoding="utf-8") if args.request else sys.stdin.read()
        req = json.loads(raw)
        out = build_handoff_feedback(**req)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-gate-feedback":
        from harness.research.loop_events import emit_gate_rejection_feedback

        out = emit_gate_rejection_feedback(
            args.root,
            snapshot_id=args.snapshot_id,
            freeze_dir=args.freeze_dir,
            emit=not bool(args.no_emit),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-gatekeeper-feedback":
        from harness.research.loop_events import emit_gatekeeper_feedback

        out = emit_gatekeeper_feedback(
            args.root,
            snapshot_id=args.snapshot_id,
            verdict_path=args.verdict_path,
            emit=not bool(args.no_emit),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "loop-reset-workspace":
        from harness.research.loop_events import reset_research_workspace

        raw_findings = json.loads(args.findings_json or "[]")
        if not isinstance(raw_findings, list):
            raise ValueError("--findings-json must decode to a JSON list")
        out = reset_research_workspace(
            args.root,
            session_epoch=int(args.session_epoch),
            reason=str(args.reason),
            summary=str(args.summary or ""),
            snapshot_id=args.snapshot_id,
            verdict_path=args.verdict_path,
            findings=raw_findings,
            emit=not bool(args.no_emit),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "gatekeeper-inspect":
        from harness.research.gatekeeper_probes import inspect_frozen_deliverable, load_dev_failure_receipts

        out = inspect_frozen_deliverable(args.freeze_dir, lab_root=args.root)
        if args.include_dev_receipts and args.root:
            out["dev_failure_receipts"] = load_dev_failure_receipts(args.root)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "gatekeeper-probe":
        from harness.research.gatekeeper_probes import run_gatekeeper_probe_sandbox

        probe_script: str | None = None
        if bool(args.probe_script_json_stdin):
            req_doc = json.loads(sys.stdin.read() or "{}")
            if isinstance(req_doc, dict) and req_doc.get("probe_script") is not None:
                probe_script = str(req_doc.get("probe_script"))
        elif bool(args.probe_script_stdin):
            probe_script = sys.stdin.read()
        out = run_gatekeeper_probe_sandbox(
            freeze_dir=args.freeze_dir,
            lab_root=args.root,
            probe_script=probe_script,
            cpu_timeout_s=int(args.cpu_timeout_s),
            wall_timeout_s=float(args.wall_timeout_s),
            require_landlock=bool(args.require_landlock),
            skip_builtin=bool(args.skip_builtin),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0 if out.get("ok") else 2

    if args.cmd == "gatekeeper-probe-worker":
        from harness.research.gatekeeper_probes import execute_gatekeeper_probe_worker

        result_fd = int(args.result_fd) if args.result_fd is not None else None
        probe_script_txt: str | None = None
        if args.probe_script_file:
            sp = Path(args.probe_script_file)
            if sp.is_file() and not sp.is_symlink():
                probe_script_txt = sp.read_text(encoding="utf-8")
                try:
                    sp.unlink()
                except OSError:
                    pass
        out = execute_gatekeeper_probe_worker(
            freeze_dir=args.freeze_dir,
            probe_ws=args.probe_ws,
            lab_root=args.lab_root,
            probe_script=probe_script_txt,
            cpu_seconds=int(args.cpu_seconds),
            require_landlock=bool(args.require_landlock),
            skip_builtin=bool(args.skip_builtin),
            result_fd=result_fd,
        )
        raw_line = json.dumps(out, ensure_ascii=False) + "\n"
        if result_fd is not None:
            with os.fdopen(result_fd, "wb") as out_fh:
                out_fh.write(raw_line.encode("utf-8"))
        else:
            sys.stdout.write(raw_line)
            sys.stdout.flush()
        return 0 if out.get("ok") else 2

    if args.cmd == "loop-cursor":
        out = rebuild_loop_cursor(args.root)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "export-versioned-source":
        out = export_readonly_source_view(
            REPO_ROOT,
            args.out,
            commit_id=str(args.commit_id or _git_head_commit()),
            workbench_root=args.workbench_root,
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "resolve-dev-cases":
        from harness.research.cases import resolve_authorized_dev_cases

        out = resolve_authorized_dev_cases(args.root, args.cases if args.cases else None)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "resolve-sealed-cases":
        from harness.research.cases import resolve_authorized_sealed_cases

        out = resolve_authorized_sealed_cases(args.root, args.cases if args.cases else None)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "resolve-blind-val-cases":
        from harness.research.cases import resolve_authorized_blind_val_cases

        out = resolve_authorized_blind_val_cases(args.root, args.cases if args.cases else None)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd in ("render-ext-card", "l0-ext-smoke"):
        import contextlib
        import io
        from harness.research._worker import _audit_workbench_tree
        from harness.research.isolation import (
            apply_linux_landlock,
            apply_resource_limits,
            preflight_isolation,
            scrub_current_process_env,
        )
        from harness.research.runner import _build_trusted_w0_workbench_baselines, _collect_python_ro_roots

        # Harden untrusted bundle inspection with IN-PLACE env scrub, resource limits, Landlock, and workbench audit
        result_fd = int(args.result_fd) if args.result_fd is not None else None
        if result_fd is not None:
            os.set_inheritable(result_fd, False)
        scrub_current_process_env()
        apply_resource_limits(cpu_seconds=15, fsize_bytes=8 * 1024 * 1024)

        b_raw = Path(args.bundle_dir)
        if b_raw.is_symlink():
            raise PermissionError(f"Symlink forbidden for bundle_dir: {b_raw}")
        b_res = b_raw.resolve()
        ro_roots = _collect_python_ro_roots() + [str(b_res)]

        wb_res: Path | None = None
        if args.workbench_root:
            wb_raw = Path(args.workbench_root)
            if wb_raw.is_symlink():
                raise PermissionError(f"Symlink forbidden for workbench_root: {wb_raw}")
            wb_res = wb_raw.resolve()
            # Full authoritative worktree audit: blocks top-level shadowing dirs/files AND unvetted workbench edits!
            _audit_workbench_tree(wb_res, _build_trusted_w0_workbench_baselines())
            ro_roots.append(str(wb_res))

        from harness.research._deliverable_audit import collect_forbidden_case_tokens

        # Collect dynamic case tokens BEFORE Landlock locks the process out of lab_root/sealed.
        forbidden_tokens = (
            collect_forbidden_case_tokens(args.lab_root)
            if getattr(args, "lab_root", None)
            else None
        )

        if preflight_isolation().get("landlock_available"):
            apply_linux_landlock(ro_roots=ro_roots, rw_roots=[], include_system=True)

        if wb_res is not None and (wb_res / "workbench" / "research_ext.py").is_file():
            sys.path[:] = [str(wb_res)] + [p for p in sys.path if p != str(wb_res)]
            for mod_k in list(sys.modules.keys()):
                if mod_k == "workbench" or mod_k.startswith("workbench."):
                    del sys.modules[mod_k]

        from harness.research.machine_card import format_opening_ext_card_text, run_extension_l0_smoke

        def _emit_cli_json(payload: dict[str, Any]) -> None:
            raw_line = json.dumps(payload, ensure_ascii=False) + "\n"
            if result_fd is not None:
                with os.fdopen(result_fd, "wb") as out_fh:
                    out_fh.write(raw_line.encode("utf-8"))
            else:
                sys.stdout.write(raw_line)
                sys.stdout.flush()

        sink_out = io.StringIO()
        sink_err = io.StringIO()
        if args.cmd == "render-ext-card":
            with contextlib.redirect_stdout(sink_out), contextlib.redirect_stderr(sink_err):
                card_text, info = format_opening_ext_card_text(
                    b_res,
                    max_card_bytes=int(args.max_bytes),
                    enforce_ast_audit=not bool(args.no_ast_audit),
                    forbidden_tokens=forbidden_tokens,
                    w1_dir=wb_res,
                )
            out = {
                "has_methods": bool(card_text),
                "bundle_digest": info["bundle_digest"],
                "card_text": card_text,
                "serialized_bytes": len(card_text.encode("utf-8")),
                "card_json_bytes": info["serialized_bytes"],
                "max_card_bytes": info["max_card_bytes"],
                "truncated": info["truncated"],
                "available_symbols": info["available_symbols"],
                "visibility_tier": info.get("visibility_tier"),
                "skills_audit": info.get("skills_audit"),
                "validation_errors": info["validation_errors"],
            }
            _emit_cli_json(out)
            return 0

        with contextlib.redirect_stdout(sink_out), contextlib.redirect_stderr(sink_err):
            out = run_extension_l0_smoke(
                b_res,
                max_card_bytes=int(args.max_bytes),
                enforce_ast_audit=not bool(args.no_ast_audit),
                forbidden_tokens=forbidden_tokens,
                w1_dir=wb_res,
            )
        _emit_cli_json(out)
        return 0 if out["passed"] else 2

    if args.cmd == "export-corpus":
        from harness.research.corpus_export import export_physical_corpus_entry

        out = export_physical_corpus_entry(
            entry_id=args.entry_id,
            corpus_dir=args.corpus_dir,
            clip_path=args.clip_path,
            config_path=args.config_path,
            reference_path=args.reference_path,
            passed_controls_npz=args.passed_controls,
            draft_controls_npz=args.draft_controls,
            max_replay_steps=args.max_replay_steps,
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "audit-prior":
        from harness.research.corpus_export import collect_corpus_control_array_digests, collect_corpus_controls_digests
        from harness.research.prior_audit import audit_delivered_numerical_assets

        forb = collect_corpus_controls_digests(args.corpus_dir) if args.corpus_dir else []
        forb_arr = collect_corpus_control_array_digests(args.corpus_dir) if args.corpus_dir else []
        out = audit_delivered_numerical_assets(
            args.bundle_dir,
            corpus_dir=args.corpus_dir,
            forbidden_controls_digests=forb,
            forbidden_array_digests=forb_arr,
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0 if out["ok"] else 2

    if args.cmd == "case-opening-card":
        import numpy as np
        from collections.abc import Mapping
        from harness.opening_contract_summary import (
            build_acceptance_contract_summary,
            build_scene_hand_physics_cards,
            build_source_trust_summary,
            format_opening_checkup_lines,
        )
        from harness.opening_overview import render_opening_rgb_2x2
        from harness.pass1_loader import resolve_hand_reference_provenance
        from harness.research.cases import resolve_scene_visual_hooks
        from harness.research.isolation import assert_path_within

        lab_raw = Path(args.lab_root)
        lab_r = lab_raw.resolve()
        cid = str(args.case_id or "").strip()
        if not cid or "/" in cid or "\\" in cid or ".." in cid:
            raise ValueError(f"Invalid case ID for case-opening-card: {args.case_id!r}")
        priv_json = assert_path_within(lab_r / "private" / "cases", f"{cid}/CASE_PRIVATE.json")
        if not priv_json.is_file() or priv_json.is_symlink():
            raise FileNotFoundError(f"Private case descriptor not found: {priv_json}")
        priv_doc = json.loads(priv_json.read_text(encoding="utf-8"))
        pub_json = Path(str(priv_doc["public_case_dir"])) / "CASE_PUBLIC.json"
        if not pub_json.is_file() or pub_json.is_symlink():
            raise FileNotFoundError(f"Public case descriptor not found: {pub_json}")
        pub_doc = json.loads(pub_json.read_text(encoding="utf-8"))

        scene = Scene(priv_doc["clip_path"], priv_doc["config_path"], priv_doc["reference_path"])
        win_raw = pub_doc.get("reference_window_s") or [0.0, 0.0]
        win_s = [float(win_raw[0]), float(win_raw[1])]

        ref_prov_map: dict[str, Any] | None = None
        ref_p = Path(str(priv_doc["reference_path"]))
        if ref_p.is_file() and not ref_p.is_symlink():
            import zipfile

            try:
                with np.load(ref_p, allow_pickle=False) as rz:
                    if "hand_reference_provenance" in rz.files:
                        raw_hp = rz["hand_reference_provenance"]
                        raw_val = raw_hp.item() if getattr(raw_hp, "ndim", 0) == 0 else raw_hp
                        if isinstance(raw_val, (bytes, bytearray)):
                            raw_val = raw_val.decode("utf-8", errors="ignore")
                        ref_prov_map = {"hand_reference_provenance": str(raw_val)}
            except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
                ref_prov_map = None

        hand_prov = resolve_hand_reference_provenance(
            retarget=ref_prov_map,
            config_path=priv_doc.get("config_path"),
            scene=scene,
        )
        source_trust = build_source_trust_summary(hand_prov)

        hand_chains, physics_card = build_scene_hand_physics_cards(scene.m, scene, dt_s=float(scene.dt))
        bound_objs = getattr(getattr(scene, "b", None), "objects", ()) or ()
        obj_ids = [str(o["id"]) for o in bound_objs if isinstance(o, Mapping) and "id" in o]
        cc = getattr(scene, "coupling_contract", None)
        pc = cc.get("phase_interaction_contract") if isinstance(cc, Mapping) else None

        nc_doc: Mapping[str, Any] | None = None
        ec_doc: Mapping[str, Any] | None = None
        if priv_doc.get("observer_path"):
            p_obs = Path(str(priv_doc["observer_path"]))
            if p_obs.is_file() and not p_obs.is_symlink():
                try:
                    parsed_nc = json.loads(p_obs.read_text(encoding="utf-8"))
                    if isinstance(parsed_nc, Mapping):
                        nc_doc = parsed_nc
                except (OSError, ValueError, TypeError):
                    nc_doc = None
        if priv_doc.get("evaluation_contract_path"):
            p_ec = Path(str(priv_doc["evaluation_contract_path"]))
            if p_ec.is_file() and not p_ec.is_symlink():
                try:
                    parsed_ec = json.loads(p_ec.read_text(encoding="utf-8"))
                    if isinstance(parsed_ec, Mapping):
                        ec_doc = parsed_ec
                except (OSError, ValueError, TypeError):
                    ec_doc = None
        acc_summary = build_acceptance_contract_summary(
            native_contract=nc_doc,
            evaluation_contract=ec_doc,
            phase_contract=pc if isinstance(pc, Mapping) else None,
        )

        opening_summary_doc = {
            "task_clock": {
                "dt_s": float(scene.dt),
                "start_reference_s": win_s[0],
                "task_end_reference_s": win_s[1],
                "short_window_s": win_s,
            },
            "source_trust": source_trust,
            "objects": obj_ids,
            "hand_chains": hand_chains,
            "physics_card": physics_card,
            "acceptance_contract": acc_summary,
            "baseline_eval": None,
        }
        checkup_lines = format_opening_checkup_lines(opening_summary_doc)

        overview_img: dict[str, Any] | None = None
        if bool(args.include_overview_image):
            cache_dir_p: Path | None = None
            if args.out_image_dir:
                cand_out = Path(str(args.out_image_dir))
                if cand_out.is_symlink():
                    raise PermissionError(f"case-opening-card refuses symlinked --out-image-dir: {cand_out}")
                cache_dir_p = cand_out.resolve()
            rgb_res, _staged_res, _cam_track = resolve_scene_visual_hooks(
                scene,
                priv_doc["clip_path"],
                priv_doc["config_path"],
                priv_doc["reference_path"],
            )
            src_tag = f"{cid}:{str(pub_doc.get('start_state_sha256') or '')[:12]}"
            overview_img = render_opening_rgb_2x2(
                rgb_res,
                win_s,
                cache_dir=cache_dir_p,
                source_tag=src_tag,
            )

        out = {
            "schema": "trajectory.research_case_opening_card.v1",
            "case_id": cid,
            "reference_window_s": win_s,
            "source_trust": source_trust,
            "opening_checkup_lines": checkup_lines,
            "overview_image": overview_img,
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "solve-visual-bundle":
        from harness.research.isolation import assert_path_within
        from harness.research.judge import build_solve_visual_check_bundle

        # Keep raw args.root for assert_path_within so macOS /var -> /private/var symlink prefixes work seamlessly.
        lab_raw = Path(args.root)
        lab_r = lab_raw.resolve()
        cid = str(args.case).strip()
        if not cid or "/" in cid or "\\" in cid or ".." in cid:
            raise ValueError(f"Invalid case ID for solve-visual-bundle: {args.case!r}")
        priv_json = assert_path_within(lab_r / "private" / "cases", f"{cid}/CASE_PRIVATE.json")
        if not priv_json.is_file() or priv_json.is_symlink():
            raise FileNotFoundError(f"Private case descriptor not found: {priv_json}")
        sub_p = assert_path_within(lab_raw, args.submission)
        if not sub_p.is_file() or sub_p.is_symlink():
            raise FileNotFoundError(f"Submission controls file not found under lab_root: {args.submission}")
        out_p = assert_path_within(lab_raw, args.out)
        # Strict whitelist confinement: --out MUST live strictly under solve/<cell>/<check_dir> or eval/<id>/solve/<cell>/<check_dir>
        # and NEVER inside scratch/, desk/, judge/, private/, public/, w0_base/, freeze/, freeze_waves/, or lab_root itself!
        rel_parts = out_p.relative_to(lab_r).parts
        rel_lower = tuple(part.lower() for part in rel_parts)
        forbidden_parts = {"judge", "private", "public", "w0_base", "freeze", "freeze_waves", "scratch", "desk"}
        if set(rel_lower) & forbidden_parts:
            raise PermissionError(f"solve-visual-bundle refuses to write into protected subtree: {out_p}")
        is_allowed_solve_out = (
            (len(rel_lower) >= 3 and rel_lower[0] == "solve")
            or (len(rel_lower) >= 5 and rel_lower[0] == "eval" and rel_lower[2] == "solve")
        )
        if not is_allowed_solve_out:
            raise PermissionError(
                f"solve-visual-bundle --out must live strictly under solve/<cell>/<subdir> or eval/<id>/solve/<cell>/<subdir>: {out_p}"
            )
        # Refuse any pre-existing symlink inside out_p (prevents pre-planted JUDGE_RESULT.json symlink writes into judge/)
        if out_p.exists():
            if out_p.is_symlink():
                raise PermissionError(f"solve-visual-bundle refuses symlink output directory: {out_p}")
            for root_d, dirnames, filenames in os.walk(out_p, followlinks=False):
                rp = Path(root_d)
                for nm in (*dirnames, *filenames):
                    if (rp / nm).is_symlink():
                        raise PermissionError(f"solve-visual-bundle refuses pre-existing symlink inside out_dir: {rp / nm}")
        out = build_solve_visual_check_bundle(
            private_case_json=priv_json,
            controls_npz=sub_p,
            out_dir=out_p,
            mechanism_only=bool(args.mechanism_only),
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "check-pair-regression":
        from harness.research.judge import check_single_pair_regression

        ja_p = Path(args.judge_a).resolve()
        jb_p = Path(args.judge_b).resolve()
        ra = json.loads(ja_p.read_text(encoding="utf-8")) if ja_p.is_file() else None
        rb = json.loads(jb_p.read_text(encoding="utf-8")) if jb_p.is_file() else None
        pspec = json.loads(args.plan_case_json) if args.plan_case_json else None
        out = check_single_pair_regression(ra, rb, planned_spec=pspec)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
