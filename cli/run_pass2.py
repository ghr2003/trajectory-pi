"""Clean Pass 2 CLI entrypoint: prepares SESSION.json + PROMPT.txt and optionally launches controller_guard."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Mapping

from cli.bootstrap_run import bootstrap_run
from cli.controller_guard import main as guard_main
from cli.replay_review import _scrub_blind_value, main as replay_review_main
from harness.verifier import _FORBIDDEN_BLIND_FINGER_COUNT_RE, _FORBIDDEN_BLIND_WORDS_RE, scrub_blind_text
from verifier.evidence_pack import sanitize_blind_mapping

REVISION_MARKER = "[INDEPENDENT_VISUAL_VERIFIER_REVISION]"

_BLIND_PATH_RE = re.compile(r"/(?:Users|root|home)/[^\s\"')\],;}]*")
_BLIND_LEAK_FRAGMENT_RE = re.compile(
    r"\b(?:run_id|version|version_tag|release_id|elapsed_s|elapsed_time_s|"
    r"demo_fidelity_verdict|human_review|automatic_pass|solver_rationale|"
    r"solver_notes|task_specific_rule|method_name|review_deviation_report)\b"
    r"(?:\s*[:=]\s*[^\s,;}\]]+)?",
    re.IGNORECASE,
)


def _sanitize_blind_text(value: Any) -> str:
    text = str(value or "")
    text = _BLIND_PATH_RE.sub("[REDACTED_PATH]", text)
    text = _BLIND_LEAK_FRAGMENT_RE.sub("[REDACTED]", text)
    return scrub_blind_text(text, feedback=True, replacement="[REDACTED]")

DEFAULT_PASS2_PROMPT = (
    "Synthesize and verify this video's Pass 2 trajectory from the committed head through task_end, meeting BOTH "
    "frozen EvaluationContract physics acceptance AND whole-hand visual fidelity to the Real RGB video "
    "(natural wrist posture, accurate contacts, faithful active/idle chain posture, and arm reachability when enforced). "
    "Before committing, verify drift_by_hand, smoothness, C0/C1 seam continuity, and 3-way visual alignment "
    "compare=('rgb', 'staged', 'sim'); rewind if upstream state compromises downstream physics or visual fidelity, "
    "and complete independent unassisted replay via finish."
)


def build_verifier_revision_prompt(
    base_prompt: str,
    verdict_doc: Mapping[str, Any],
    preview_path: str | Path | None = None,
) -> str:
    """Append a strictly blinded BLOCKING verifier revision directive onto the Pass-2 prompt."""
    clean_base = str(base_prompt or "")
    idx = clean_base.find(REVISION_MARKER)
    if idx != -1:
        clean_base = clean_base[:idx]
    clean_base = clean_base.rstrip()

    overall_status = _sanitize_blind_text(verdict_doc.get("overall_status") or "UNKNOWN").strip().upper() or "UNKNOWN"
    blocking: list[dict[str, Any]] = []
    earliest_t: float | None = None
    for raw_f in verdict_doc.get("findings") or ():
        if not isinstance(raw_f, Mapping):
            continue
        if str(raw_f.get("severity") or "").strip().upper() != "BLOCKING":
            continue
        tr = raw_f.get("time_range_s")
        t0, t1 = 0.0, 0.0
        has_valid_tr = False
        if isinstance(tr, (list, tuple)) and len(tr) >= 2:
            try:
                c0 = float(tr[0])
                c1 = float(tr[1])
                if math.isfinite(c0) and math.isfinite(c1):
                    t0 = c0
                    t1 = c1 if c1 >= c0 else c0
                    has_valid_tr = True
            except (TypeError, ValueError):
                pass
        if has_valid_tr and (earliest_t is None or t0 < earliest_t):
            earliest_t = t0
        raw_entry = {
            "time_range_s": [t0, t1],
            "objective_discrepancy": _sanitize_blind_text(raw_f.get("objective_discrepancy") or ""),
            "evidence_refs": [
                _sanitize_blind_text(r).strip()
                for r in (raw_f.get("evidence_refs") or ())
                if _sanitize_blind_text(r).strip()
            ],
        }
        blocking.append(_scrub_blind_value(sanitize_blind_mapping(raw_entry), feedback=True))

    payload: dict[str, Any] = {
        "overall_status": overall_status,
        "blocking_findings": blocking,
    }
    if preview_path is not None and str(preview_path).strip():
        payload["composite_preview_image"] = str(preview_path)

    lines = [
        clean_base,
        "",
        REVISION_MARKER,
        f"Independent visual review returned {overall_status} with {len(blocking)} BLOCKING finding(s).",
        (
            f"Rewind via rewind(before_reference_time_s={earliest_t:.6f}, ...) to the clean frontier checkpoint "
            "prior to the earliest BLOCKING window, resolve every discrepancy below while checking "
            "drift_by_hand, command-stream smoothness/jerk, C0/C1 seam continuity, and Panel 0 vs Panel 1/2 "
            "via ctx.show(cand, times_s=..., compare=('rgb', 'staged', 'sim')), then re-commit and finish."
            if earliest_t is not None
            else "Rewind to a clean frontier checkpoint before the compromised segment, resolve every discrepancy "
            "below while checking drift_by_hand, smoothness, seam continuity, and ctx.show 3-way alignment, then re-commit and finish."
        ),
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
    ]
    return "\n".join(lines).rstrip() + "\n"


def build_pass2_prompt(profile: dict[str, Any]) -> str:
    repair = profile.get("repair") if isinstance(profile.get("repair"), dict) else {}
    task = repair.get("frozen_task_description") or profile.get("goal")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Pass 2 preparation requires non-empty frozen_task_description or goal")
    parts = [DEFAULT_PASS2_PROMPT, f"Frozen task description:\n{task.strip()}"]
    recovery = repair.get("recovery_context")
    if isinstance(recovery, str) and recovery.strip():
        parts.append(f"Trusted recovery context:\n{recovery.strip()}")
    return "\n\n".join(parts) + "\n"


DEFAULT_PASS2_RELAY_CONTEXT_TOKENS = 200000


def _resolve_default_relay_context_tokens(cfg: Mapping[str, Any]) -> int:
    """Derive Pass-2 relay token watermark strictly below hard compaction headroom.

    On 272k models with ``maxInputTokens=244000`` (``effectiveInputTokens~235k``), this returns
    ``DEFAULT_PASS2_RELAY_CONTEXT_TOKENS`` (200k). On smaller ``context.maxInputTokens`` profiles
    (e.g. 200k), it subtracts the configured compaction reserves (``keepRecentTokens`` +
    ``summaryReserveTokens`` or ``safetyReserveTokens``) so graceful relay always fires before
    Pi SDK hard compaction.
    """
    ctx_cfg = cfg.get("context") if isinstance(cfg.get("context"), Mapping) else {}
    raw_max_in = ctx_cfg.get("maxInputTokens")
    if isinstance(raw_max_in, int) and not isinstance(raw_max_in, bool) and raw_max_in > 0:
        keep_r = ctx_cfg.get("keepRecentTokens")
        sum_r = ctx_cfg.get("summaryReserveTokens")
        saf_r = ctx_cfg.get("safetyReserveTokens")
        headroom = 0
        if isinstance(keep_r, int) and not isinstance(keep_r, bool) and keep_r > 0:
            headroom += keep_r
        if isinstance(sum_r, int) and not isinstance(sum_r, bool) and sum_r > 0:
            headroom += sum_r
        if headroom == 0 and isinstance(saf_r, int) and not isinstance(saf_r, bool) and saf_r > 0:
            headroom += saf_r
        if headroom > 0 and raw_max_in > headroom:
            return min(DEFAULT_PASS2_RELAY_CONTEXT_TOKENS, raw_max_in - headroom)
    return DEFAULT_PASS2_RELAY_CONTEXT_TOKENS


def _parse_relay_max_turns(raw: Any) -> int | None:
    if raw is None or raw is False or raw == 0:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("", "0", "none", "null", "off", "disabled"):
            return None
        try:
            val = int(norm)
        except ValueError as exc:
            raise SystemExit(f"Invalid relay_max_turns value: {raw!r}") from exc
    elif isinstance(raw, int):
        val = raw
    else:
        raise SystemExit(f"Invalid relay_max_turns value: {raw!r}")
    if val <= 0:
        raise SystemExit(f"relay_max_turns must be >= 1 or 0/null to disable, got {raw!r}")
    return int(val)


def _parse_relay_context_tokens(raw: Any) -> int | None:
    if raw is None or raw is False or raw == 0:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("", "0", "none", "null", "off", "disabled"):
            return None
        try:
            val = int(norm)
        except ValueError as exc:
            raise SystemExit(f"Invalid relay_context_tokens value: {raw!r}") from exc
    elif isinstance(raw, int):
        val = raw
    else:
        raise SystemExit(f"Invalid relay_context_tokens value: {raw!r}")
    if val <= 0:
        raise SystemExit(f"relay_context_tokens must be >= 1 or 0/null to disable, got {raw!r}")
    return int(val)


def _resolve_rel_path_str(raw: Any, base_dir: Path) -> Any:
    if not isinstance(raw, str) or not raw.strip():
        return raw
    expanded = os.path.expanduser(raw.strip())
    p = Path(expanded)
    if p.is_absolute():
        return str(p)
    cand = (base_dir / p).resolve()
    if "/" not in expanded and "\\" not in expanded and not cand.exists():
        return raw
    return str(cand)


def _build_relay_session_config(
    cur_cfg: Mapping[str, Any],
    *,
    base_run_dir: Path,
    prev_ctrl_dir: Path,
    relay_ctrl_dir: Path,
    prev_handoff_path: Path | None,
    relay_reason: str,
    hop: int,
) -> dict[str, Any]:
    relay_cfg = copy.deepcopy(dict(cur_cfg))
    relay_cfg["root"] = str(base_run_dir)
    relay_cfg["run_root"] = "."
    relay_cfg["parent_run_dir"] = str(base_run_dir)
    relay_cfg["controller_lock_path"] = str(base_run_dir / ".controller.lock")
    relay_cfg["restore_from_head"] = True
    relay_cfg.pop("restore_episode_id", None)
    relay_cfg.pop("alternating_focus", None)

    for key in (
        "python",
        "node_path",
        "codex_auth_path",
        "auth_path",
        "models_path",
        "budget_account_path",
        "online_visual_verifier_python",
        "pipeline_root",
    ):
        if key in relay_cfg:
            relay_cfg[key] = _resolve_rel_path_str(relay_cfg[key], prev_ctrl_dir)
    if isinstance(relay_cfg.get("online_visual_verifier_command"), list) and relay_cfg["online_visual_verifier_command"]:
        cmd0 = relay_cfg["online_visual_verifier_command"][0]
        if isinstance(cmd0, str) and ("/" in cmd0 or cmd0.strip().startswith("~")):
            relay_cfg["online_visual_verifier_command"][0] = _resolve_rel_path_str(cmd0, prev_ctrl_dir)
    if isinstance(relay_cfg.get("release"), dict) and relay_cfg["release"].get("manifest_path"):
        relay_cfg["release"]["manifest_path"] = _resolve_rel_path_str(
            relay_cfg["release"]["manifest_path"], prev_ctrl_dir
        )
    if isinstance(relay_cfg.get("repair"), dict) and relay_cfg["repair"].get("worker_python"):
        relay_cfg["repair"]["worker_python"] = _resolve_rel_path_str(
            relay_cfg["repair"]["worker_python"], prev_ctrl_dir
        )

    relay_cfg["relay_metadata"] = {
        "controller_id": relay_ctrl_dir.name,
        "parent_run_dir": str(base_run_dir),
        "previous_controller_dir": str(prev_ctrl_dir),
        "previous_handoff_path": str(prev_handoff_path) if prev_handoff_path else None,
        "handoff_reason": str(relay_reason or ""),
        "hop": int(hop),
    }
    return relay_cfg


def prepare_pass2_run(
    run_dir: str | Path,
    *,
    profile: dict[str, Any],
    stop_after_reference_s: float | None = None,
) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(json.dumps(profile))
    cfg["root"] = str(root)
    cfg["run_root"] = str(root)
    if stop_after_reference_s is not None:
        cfg["stop_after_reference_s"] = float(stop_after_reference_s)
        if isinstance(cfg.get("repair"), dict):
            cfg["repair"]["stop_after_reference_s"] = float(stop_after_reference_s)
    if cfg.get("online_visual_verifier") is None:
        cfg["online_visual_verifier"] = True
    if cfg.get("midrun_visual_check") is None:
        cfg["midrun_visual_check"] = True
    cfg["relay_max_turns"] = _parse_relay_max_turns(cfg.get("relay_max_turns"))
    if "relay_context_tokens" in cfg:
        cfg["relay_context_tokens"] = _parse_relay_context_tokens(cfg.get("relay_context_tokens"))
    else:
        cfg["relay_context_tokens"] = _resolve_default_relay_context_tokens(cfg)
    if cfg.get("online_visual_verifier") is True and "max_online_verifier_attempts" not in cfg:
        cfg["max_online_verifier_attempts"] = 2
    prompt_text = build_pass2_prompt(cfg)
    (root / "PROMPT.txt").write_text(prompt_text, encoding="utf-8")
    session_path = root / "SESSION.json"
    session_path.write_text(json.dumps(cfg, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")

    boot_cfg = json.loads(json.dumps(cfg))
    boot_cfg["run_root"] = str(root)
    bootstrap_info = bootstrap_run(boot_cfg, skip_python_check=True)
    return {
        "run_dir": str(root),
        "session_path": str(session_path),
        "prompt_path": str(root / "PROMPT.txt"),
        "bootstrap": bootstrap_info,
    }


def _invoke_guard(guard_argv: list[str]) -> int:
    try:
        guard_main(guard_argv)
        return 0
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        raise


def _invoke_guard_with_relays(
    initial_guard_argv: list[str],
    *,
    session_file: Path,
    node_bin: str | None = None,
    max_relay_hops: int = 16,
) -> int:
    if int(max_relay_hops) < 0:
        raise SystemExit("--max-relay-hops must be >= 0")
    rc = _invoke_guard(initial_guard_argv)
    if rc != 0:
        return rc

    base_run_dir = session_file.parent.resolve()
    cur_session_file = session_file.resolve()
    for hop in range(int(max_relay_hops) + 1):
        cur_ctrl_dir = cur_session_file.parent
        ctrl_path = cur_ctrl_dir / "CONTROLLER.json"
        if not ctrl_path.is_file():
            return 0
        try:
            ctrl_doc = json.loads(ctrl_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Corrupt CONTROLLER.json after controller exit: {exc}") from exc
        if not isinstance(ctrl_doc, Mapping):
            return 0
        relay_requested = ctrl_doc.get("relay_requested") is True
        relay_reason = str(ctrl_doc.get("relay_reason") or "").strip()
        if not (relay_requested and relay_reason != "stop_after_reference_s_reached"):
            return 0
        if hop >= int(max_relay_hops):
            raise SystemExit(
                f"Exceeded max_relay_hops={int(max_relay_hops)} with relay_requested=True "
                f"(relay_reason={relay_reason!r}); refusing to treat unfinished relay run as complete"
            )

        relay_idx = hop + 1
        while (base_run_dir / "controllers" / f"relay_{relay_idx:02d}").exists():
            relay_idx += 1
        relay_ctrl_dir = base_run_dir / "controllers" / f"relay_{relay_idx:02d}"
        relay_ctrl_dir.mkdir(parents=True, exist_ok=False)

        raw_handoff = ctrl_doc.get("session_handoff_path")
        prev_handoff_path: Path | None = None
        if isinstance(raw_handoff, str) and raw_handoff.strip():
            cand_h = Path(raw_handoff.strip())
            if not cand_h.is_absolute():
                cand_h = (cur_ctrl_dir / cand_h).resolve()
            if cand_h.is_file():
                prev_handoff_path = cand_h
        if prev_handoff_path is None:
            fallback_h = cur_ctrl_dir / "SESSION_HANDOFF.json"
            if fallback_h.is_file():
                prev_handoff_path = fallback_h

        cur_cfg = json.loads(cur_session_file.read_text(encoding="utf-8"))
        relay_cfg = _build_relay_session_config(
            cur_cfg,
            base_run_dir=base_run_dir,
            prev_ctrl_dir=cur_ctrl_dir,
            relay_ctrl_dir=relay_ctrl_dir,
            prev_handoff_path=prev_handoff_path,
            relay_reason=relay_reason,
            hop=hop + 1,
        )
        relay_session_file = relay_ctrl_dir / "SESSION.json"
        relay_session_file.write_text(
            json.dumps(relay_cfg, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        base_prompt_p = base_run_dir / "PROMPT.txt"
        if base_prompt_p.is_file():
            (relay_ctrl_dir / "PROMPT.txt").write_text(base_prompt_p.read_text(encoding="utf-8"), encoding="utf-8")

        relay_argv = ["--session", str(relay_session_file)]
        if prev_handoff_path is not None and prev_handoff_path.is_file():
            relay_argv.extend(["--relay-handoff", str(prev_handoff_path)])
        if node_bin:
            relay_argv.extend(["--node", node_bin])
        rc = _invoke_guard(relay_argv)
        if rc != 0:
            return rc
        cur_session_file = relay_session_file
    return 0


def _resolve_stop_after_reference_s(args_stop: float | None, sess_cfg: dict[str, Any]) -> float | None:
    raw: Any = args_stop
    if raw is None:
        raw = sess_cfg.get("stop_after_reference_s")
    if raw is None and isinstance(sess_cfg.get("repair"), dict):
        raw = sess_cfg["repair"].get("stop_after_reference_s")
    return float(raw) if raw is not None else None


def _run_post_pass2_review(
    run_dir: Path,
    *,
    sess_cfg: dict[str, Any] | None = None,
    review_subdir: str,
    stop_after_s: float | None = None,
    final_review: bool = False,
    node_bin: str | None = None,
    skip_verifier: bool = False,
    overwrite: bool = False,
) -> Path:
    ssh_cfg = sess_cfg.get("ssh") if isinstance(sess_cfg, dict) and isinstance(sess_cfg.get("ssh"), dict) else None
    if ssh_cfg and ssh_cfg.get("host"):
        remote_run_dir = ssh_cfg.get("remote_run_dir") or ssh_cfg.get("run_dir")
        if not remote_run_dir and ssh_cfg.get("config"):
            remote_run_dir = str(PurePosixPath(str(ssh_cfg["config"])).parent)
        if not remote_run_dir:
            raise SystemExit("Remote --review requires ssh.remote_run_dir or ssh.config in SESSION.json")
        review_argv = [
            "--ssh-host",
            str(ssh_cfg["host"]),
            "--remote-run-dir",
            str(remote_run_dir),
            "--local-out-dir",
            str((run_dir / "outputs" / review_subdir).resolve()),
            "--output-subdir",
            review_subdir,
        ]
        remote_py = ssh_cfg.get("worker_python") or ssh_cfg.get("python")
        if remote_py:
            review_argv.extend(["--remote-python", str(remote_py)])
        remote_src = ssh_cfg.get("source_root") or ssh_cfg.get("remote_source_root")
        if remote_src:
            review_argv.extend(["--remote-source-root", str(remote_src)])
    else:
        review_argv = ["--run-dir", str(run_dir), "--output-subdir", review_subdir]
    if stop_after_s is not None:
        review_argv.extend(["--stop-after-s", str(float(stop_after_s))])
    if final_review:
        review_argv.append("--final-review")
    if node_bin:
        review_argv.extend(["--node", node_bin])
    if skip_verifier:
        review_argv.append("--skip-verifier")
    if overwrite:
        review_argv.append("--overwrite")
    replay_review_main(review_argv)
    return (run_dir / "outputs" / review_subdir).resolve()


def _verdict_has_blocking_revision(verdict_doc: Mapping[str, Any] | None) -> bool:
    if not isinstance(verdict_doc, Mapping):
        return False
    if str(verdict_doc.get("overall_status") or "").strip().upper() != "NEEDS_REVISION":
        return False
    return any(
        isinstance(f, Mapping) and str(f.get("severity") or "").strip().upper() == "BLOCKING"
        for f in (verdict_doc.get("findings") or ())
    )


def _run_review_with_revisions(
    run_dir: Path,
    *,
    session_file: Path,
    prompt_file: Path,
    sess_cfg: dict[str, Any],
    review_subdir: str,
    stop_after_s: float | None,
    final_review: bool = False,
    node_bin: str | None,
    skip_verifier: bool,
    max_verifier_revisions: int,
    max_relay_hops: int = 16,
) -> None:
    out_dir = _run_post_pass2_review(
        run_dir,
        sess_cfg=sess_cfg,
        review_subdir=review_subdir,
        stop_after_s=stop_after_s,
        final_review=final_review,
        node_bin=node_bin,
        skip_verifier=skip_verifier,
        overwrite=False,
    )
    if skip_verifier or max_verifier_revisions <= 0:
        return

    for _rev in range(max_verifier_revisions):
        verdict_path = out_dir / "INDEPENDENT_VERIFIER_VERDICT.json"
        if not verdict_path.is_file():
            break
        verdict_doc = json.loads(verdict_path.read_text(encoding="utf-8"))
        if not _verdict_has_blocking_revision(verdict_doc):
            break
        preview_cand = out_dir / "REVIEW_TRIPTYCH_PREVIEW.png"
        base_prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.is_file() else build_pass2_prompt(sess_cfg)
        prompt_file.write_text(
            build_verifier_revision_prompt(
                base_prompt,
                verdict_doc,
                preview_path=preview_cand if preview_cand.is_file() else None,
            ),
            encoding="utf-8",
        )
        ctrl_root = run_dir / "controllers"
        existing_relays = sorted(ctrl_root.glob("relay_*")) if ctrl_root.is_dir() else []
        if existing_relays:
            latest_relay_dir = existing_relays[-1]
            latest_sess = latest_relay_dir / "SESSION.json"
            cur_cfg = json.loads((latest_sess if latest_sess.is_file() else session_file).read_text(encoding="utf-8"))
            relay_idx = len(existing_relays) + 1
            while (ctrl_root / f"relay_{relay_idx:02d}").exists():
                relay_idx += 1
            rev_ctrl_dir = ctrl_root / f"relay_{relay_idx:02d}"
            rev_ctrl_dir.mkdir(parents=True, exist_ok=False)
            prev_h = latest_relay_dir / "SESSION_HANDOFF.json"
            rev_cfg = _build_relay_session_config(
                cur_cfg,
                base_run_dir=run_dir,
                prev_ctrl_dir=latest_relay_dir,
                relay_ctrl_dir=rev_ctrl_dir,
                prev_handoff_path=prev_h if prev_h.is_file() else None,
                relay_reason="verifier_revision",
                hop=relay_idx,
            )
            rev_session_file = rev_ctrl_dir / "SESSION.json"
            rev_session_file.write_text(
                json.dumps(rev_cfg, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            rev_prompt_file = rev_ctrl_dir / "PROMPT.txt"
            rev_prompt_file.write_text(prompt_file.read_text(encoding="utf-8"), encoding="utf-8")
            launch_argv = ["--session", str(rev_session_file), "--prompt-file", str(rev_prompt_file)]
            target_session = rev_session_file
        else:
            launch_argv = ["--session", str(session_file), "--resume", "--prompt-file", str(prompt_file)]
            target_session = session_file
        if node_bin:
            launch_argv.extend(["--node", node_bin])
        rc = _invoke_guard_with_relays(
            launch_argv,
            session_file=target_session,
            node_bin=node_bin,
            max_relay_hops=max_relay_hops,
        )
        if rc != 0:
            raise SystemExit(rc)
        out_dir = _run_post_pass2_review(
            run_dir,
            sess_cfg=json.loads(session_file.read_text(encoding="utf-8")),
            review_subdir=review_subdir,
            stop_after_s=stop_after_s,
            final_review=final_review,
            node_bin=node_bin,
            skip_verifier=skip_verifier,
            overwrite=True,
        )

    final_verdict_path = out_dir / "INDEPENDENT_VERIFIER_VERDICT.json"
    if not final_verdict_path.is_file():
        raise SystemExit(
            f"Verifier revision loop exhausted without INDEPENDENT_VERIFIER_VERDICT.json: {final_verdict_path}"
        )
    try:
        final_doc = json.loads(final_verdict_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Corrupt INDEPENDENT_VERIFIER_VERDICT.json after revisions: {exc}") from exc
    if not isinstance(final_doc, Mapping):
        raise SystemExit(f"Invalid INDEPENDENT_VERIFIER_VERDICT.json structure: {final_verdict_path}")
    final_status = str(final_doc.get("overall_status") or "").strip().upper()
    has_blocking = _verdict_has_blocking_revision(final_doc) or any(
        isinstance(f, Mapping) and str(f.get("severity") or "").strip().upper() == "BLOCKING"
        for f in (final_doc.get("findings") or ())
    )
    if final_status != "PASS" or has_blocking:
        raise SystemExit(
            f"Visual verifier failed to pass after {max_verifier_revisions} revision cycle(s): "
            f"overall_status={final_status!r}, has_blocking={has_blocking}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare and run Pass 2 controller via cli.controller_guard.")
    parser.add_argument("--run-dir", required=True, help="Pass 2 run directory")
    parser.add_argument("--config", default=None, help="Machine/session profile JSON (defaults to <run-dir>/SESSION.json)")
    parser.add_argument("--stop-after-reference-s", type=float, default=None, help="Optional reference stop horizon in seconds")
    parser.add_argument("--node", default=None, help="Explicit Node.js >=22.19 executable (or set NODE_BIN)")
    parser.add_argument("--resume", action="store_true", help="Resume an existing Pass 2 run")
    parser.add_argument("--prepare-only", action="store_true", help="Write SESSION.json/PROMPT.txt and initialize run without launching Node")
    parser.add_argument("--review", action="store_true", help="Run cli.replay_review after controller_guard completes")
    parser.add_argument("--review-subdir", default="review_15s", help="Output subdir under <run-dir>/outputs/ for --review")
    parser.add_argument("--review-skip-verifier", action="store_true", help="Pass --skip-verifier to post-run cli.replay_review")
    parser.add_argument(
        "--review-final-review",
        action="store_true",
        help="Also execute/download FINAL_REVIEW.json during --review (automatically enabled when stop_after_s is None)",
    )
    parser.add_argument(
        "--max-relay-hops",
        type=int,
        default=16,
        help="Max automatic --resume relay hops when CONTROLLER.json exits with relay_requested=True (default: 16)",
    )
    parser.add_argument(
        "--max-verifier-revisions",
        type=int,
        default=0,
        help="Max closed-loop resume revision cycles when post-run verifier returns NEEDS_REVISION (default: 0)",
    )
    parser.add_argument(
        "--online-visual-verifier",
        action="store_true",
        help="Explicitly enable Pi pre-finish online_visual_verifier gate in SESSION.json (default: true)",
    )
    parser.add_argument(
        "--no-online-visual-verifier",
        action="store_true",
        help="Disable Pi pre-finish online_visual_verifier gate in SESSION.json (offline/test compatibility)",
    )
    parser.add_argument(
        "--no-midrun-visual-check",
        action="store_true",
        help="Disable Layer 1 pre-commit midrun_visual_check gate in SESSION.json (offline/test compatibility)",
    )
    parser.add_argument(
        "--relay-max-turns",
        default=None,
        help="Optional per-controller turn limit (positive int, or 0/null/none/off/disabled; default: null)",
    )
    parser.add_argument(
        "--relay-context-tokens",
        default=None,
        help=f"Optional context-token relay watermark (positive int, or 0/null/none/off/disabled; default: {DEFAULT_PASS2_RELAY_CONTEXT_TOKENS})",
    )
    parser.add_argument(
        "--max-online-verifier-attempts",
        type=int,
        default=None,
        help="Override config.max_online_verifier_attempts (default when enabled: 2)",
    )
    args = parser.parse_args(argv)
    if args.max_relay_hops < 0:
        raise SystemExit("--max-relay-hops must be >= 0")
    if args.max_verifier_revisions < 0:
        raise SystemExit("--max-verifier-revisions must be >= 0")
    if args.max_online_verifier_attempts is not None and args.max_online_verifier_attempts < 0:
        raise SystemExit("--max-online-verifier-attempts must be >= 0")
    if args.online_visual_verifier and args.no_online_visual_verifier:
        raise SystemExit("Cannot specify both --online-visual-verifier and --no-online-visual-verifier")
    parsed_relay_turns = _parse_relay_max_turns(args.relay_max_turns) if args.relay_max_turns is not None else None
    parsed_relay_tokens = (
        _parse_relay_context_tokens(args.relay_context_tokens)
        if args.relay_context_tokens is not None
        else None
    )

    run_dir = Path(args.run_dir).resolve()
    session_file = run_dir / "SESSION.json"
    prompt_file = run_dir / "PROMPT.txt"
    bootstrap_marker = run_dir / "BOOTSTRAP_COMPLETE.json"

    if args.resume:
        if args.prepare_only:
            raise SystemExit("--resume cannot be combined with --prepare-only")
        if (
            args.online_visual_verifier
            or args.no_online_visual_verifier
            or args.no_midrun_visual_check
            or args.relay_max_turns is not None
            or args.relay_context_tokens is not None
            or args.max_online_verifier_attempts is not None
        ):
            raise SystemExit(
                "--resume cannot be combined with --online-visual-verifier, --no-online-visual-verifier, "
                "--no-midrun-visual-check, --relay-max-turns, --relay-context-tokens, or --max-online-verifier-attempts; "
                "update SESSION.json explicitly before resuming"
            )
        if not (session_file.is_file() and prompt_file.is_file() and bootstrap_marker.is_file()):
            raise SystemExit(
                f"Cannot --resume in {run_dir}: missing SESSION.json, PROMPT.txt, or BOOTSTRAP_COMPLETE.json"
            )
        guard_argv = ["--session", str(session_file), "--resume"]
        if args.node:
            guard_argv.extend(["--node", args.node])
        rc = _invoke_guard_with_relays(
            guard_argv,
            session_file=session_file,
            node_bin=args.node,
            max_relay_hops=args.max_relay_hops,
        )
        if rc != 0:
            raise SystemExit(rc)
        if args.review:
            sess_cfg = json.loads(session_file.read_text(encoding="utf-8"))
            stop_s = _resolve_stop_after_reference_s(args.stop_after_reference_s, sess_cfg)
            eff_final_review = bool(args.review_final_review or stop_s is None)
            _run_review_with_revisions(
                run_dir,
                session_file=session_file,
                prompt_file=prompt_file,
                sess_cfg=sess_cfg,
                review_subdir=args.review_subdir,
                stop_after_s=stop_s,
                final_review=eff_final_review,
                node_bin=args.node,
                skip_verifier=args.review_skip_verifier,
                max_verifier_revisions=args.max_verifier_revisions,
                max_relay_hops=args.max_relay_hops,
            )
        return

    cfg_path = Path(args.config).resolve() if args.config else session_file
    if not cfg_path.is_file():
        raise SystemExit(f"Missing session/profile config: {cfg_path}")
    profile = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.no_online_visual_verifier:
        profile["online_visual_verifier"] = False
    elif args.online_visual_verifier:
        profile["online_visual_verifier"] = True
    if args.no_midrun_visual_check:
        profile["midrun_visual_check"] = False
    if args.relay_max_turns is not None:
        profile["relay_max_turns"] = parsed_relay_turns
    if args.relay_context_tokens is not None:
        profile["relay_context_tokens"] = parsed_relay_tokens
    if args.max_online_verifier_attempts is not None:
        profile["max_online_verifier_attempts"] = int(args.max_online_verifier_attempts)
    prep = prepare_pass2_run(run_dir, profile=profile, stop_after_reference_s=args.stop_after_reference_s)
    if args.prepare_only:
        if args.review:
            raise SystemExit("--review cannot be combined with --prepare-only")
        print(json.dumps(prep, indent=2))
        return

    session_p = Path(prep["session_path"])
    guard_argv = ["--session", str(session_p)]
    if args.node:
        guard_argv.extend(["--node", args.node])
    rc = _invoke_guard_with_relays(
        guard_argv,
        session_file=session_p,
        node_bin=args.node,
        max_relay_hops=args.max_relay_hops,
    )
    if rc != 0:
        raise SystemExit(rc)
    if args.review:
        sess_cfg = json.loads(session_p.read_text(encoding="utf-8"))
        stop_s = _resolve_stop_after_reference_s(args.stop_after_reference_s, sess_cfg)
        eff_final_review = bool(args.review_final_review or stop_s is None)
        _run_review_with_revisions(
            run_dir,
            session_file=session_p,
            prompt_file=Path(prep["prompt_path"]),
            sess_cfg=sess_cfg,
            review_subdir=args.review_subdir,
            stop_after_s=stop_s,
            final_review=eff_final_review,
            node_bin=args.node,
            skip_verifier=args.review_skip_verifier,
            max_verifier_revisions=args.max_verifier_revisions,
            max_relay_hops=args.max_relay_hops,
        )


if __name__ == "__main__":
    main()
