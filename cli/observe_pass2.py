"""Read-only telemetry observer for an active Pass 2 run directory."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _hop_sort_key(path: Path) -> tuple[int, str]:
    name = path.name
    m_num = name.rsplit("_", 1)[-1]
    if m_num.isdigit():
        return (int(m_num), name)
    return (10**9, name)


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if f == f and f != float("inf") and f != float("-inf"):
            return f
    return None


def _replay_accepted_receipts(hop_dirs: list[tuple[str, Path]]) -> dict[str, Any]:
    """Replay accepted commit and rewind receipts across all Pi hops (excluding previews/rejected/uncommitted)."""
    seen_event_keys: set[tuple[str, Any]] = set()
    commit_events: list[dict[str, Any]] = []
    rewind_events: list[dict[str, Any]] = []
    seen_rewinds: set[tuple[Any, Any, Any, Any]] = set()
    max_committed_s: float | None = None

    for hop_id, pi_d in hop_dirs:
        r_p = pi_d / "context" / "RECEIPTS.jsonl"
        if not r_p.is_file() or r_p.is_symlink():
            continue
        raw = r_p.read_text(encoding="utf-8", errors="replace")
        complete = raw if raw.endswith("\n") else raw.rpartition("\n")[0]
        for line in complete.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            apply_doc = row.get("apply") if isinstance(row.get("apply"), dict) else {}
            if apply_doc.get("applied") is not True:
                continue
            rec = row.get("receipt") if isinstance(row.get("receipt"), dict) else {}
            ev_id = str(rec.get("event_id") or "")
            led_rev = rec.get("ledger_revision")
            ev_key = (ev_id, led_rev)
            if ev_id and ev_key in seen_event_keys:
                continue
            if ev_id:
                seen_event_keys.add(ev_key)

            # Extract authoritative facts container (cache_delta for commits, cache_snapshot for rewinds)
            container = (
                rec.get("cache_delta")
                if isinstance(rec.get("cache_delta"), dict)
                else (rec.get("cache_snapshot") if isinstance(rec.get("cache_snapshot"), dict) else {})
            )
            facts = container.get("facts") if isinstance(container.get("facts"), dict) else {}
            gs = facts.get("goal_state") if isinstance(facts.get("goal_state"), dict) else {}
            hs = gs.get("hook_state") if isinstance(gs.get("hook_state"), dict) else {}
            eh = facts.get("execution_head") if isinstance(facts.get("execution_head"), dict) else {}

            # 1) Accepted commit event (strictly requires committed == True; excludes commit=False previews)
            if rec.get("committed") is True:
                ex_ev = rec.get("execution_event") if isinstance(rec.get("execution_event"), dict) else {}
                act_end = ex_ev.get("actual_end") if isinstance(ex_ev.get("actual_end"), dict) else {}
                eh_start = eh.get("start_ref") if isinstance(eh.get("start_ref"), dict) else {}
                ref_s = (
                    _as_finite_float(act_end.get("reference_time_s"))
                    if _as_finite_float(act_end.get("reference_time_s")) is not None
                    else (
                        _as_finite_float(eh_start.get("reference_time_s"))
                        if _as_finite_float(eh_start.get("reference_time_s")) is not None
                        else _as_finite_float(gs.get("physics_qualified_progress_s"))
                    )
                )
                if ref_s is not None:
                    max_committed_s = ref_s if max_committed_s is None else max(max_committed_s, ref_s)
                lc = hs.get("last_commit") if isinstance(hs.get("last_commit"), dict) else {}
                commit_events.append({
                    "hop": hop_id,
                    "event_id": ev_id or None,
                    "ledger_revision": led_rev,
                    "head_revision": rec.get("head_revision"),
                    "reference_time_s": round(ref_s, 6) if ref_s is not None else None,
                    "reference_time_range": lc.get("reference_time_range"),
                    "candidate_id": lc.get("candidate_id") or eh.get("branch_id"),
                    "batch_ref": lc.get("batch_ref"),
                    "timestamp_utc": lc.get("timestamp_utc") or row.get("received_at"),
                })

            # 2) Accepted rewind event
            last_dec = hs.get("last_decision") if isinstance(hs.get("last_decision"), dict) else {}
            last_rw = hs.get("last_rewind") if isinstance(hs.get("last_rewind"), dict) else {}
            if last_dec.get("decision_kind") == "rewind" and last_rw:
                rw_sig = (
                    last_rw.get("from_head_revision"),
                    last_rw.get("to_head_revision"),
                    last_rw.get("new_head_reference_time_s"),
                    last_rw.get("timestamp_utc"),
                )
                if rw_sig not in seen_rewinds:
                    seen_rewinds.add(rw_sig)
                    rewind_events.append({
                        "hop": hop_id,
                        "event_id": ev_id or None,
                        "ledger_revision": led_rev,
                        "from_head_revision": last_rw.get("from_head_revision"),
                        "to_head_revision": last_rw.get("to_head_revision"),
                        "before_reference_time_s": _as_finite_float(last_rw.get("before_reference_time_s")),
                        "new_head_reference_time_s": _as_finite_float(last_rw.get("new_head_reference_time_s")),
                        "reason": str(last_rw.get("reason") or "")[:400],
                        "timestamp_utc": last_rw.get("timestamp_utc") or row.get("received_at"),
                    })

    return {
        "commit_events": commit_events,
        "rewind_events": rewind_events,
        "max_committed_progress_s": round(max_committed_s, 6) if max_committed_s is not None else None,
        "had_rewind": len(rewind_events) > 0,
    }


def _parse_iso_utc_epoch(raw_ts: Any) -> float | None:
    """Parse ISO-8601 timestamp (including fractional seconds and timezone offsets) into UTC epoch seconds."""
    if not isinstance(raw_ts, str):
        return None
    s = raw_ts.strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    except Exception:
        return None


def _finish_unit_key(path_s: str) -> str:
    """Group DELIVERY.json and sibling replay/FINAL_REVIEW.json under the same finish attempt directory."""
    if not path_s:
        return ""
    p = Path(path_s)
    if p.name == "FINAL_REVIEW.json" and p.parent.name == "replay":
        return str(p.parent.parent)
    return str(p.parent)


def _extract_final_review_outcome(rep: dict[str, Any]) -> str | None:
    if not isinstance(rep, dict) or not rep:
        return None
    obj_out = str(rep.get("objective_outcome") or "").strip().lower()
    if obj_out == "passed":
        return "passed"
    if obj_out in ("failed", "rejected"):
        return "failed"
    passed = rep.get("qualified") if "qualified" in rep else rep.get("passed")
    if passed is True:
        return "passed"
    if passed is False:
        return "failed"
    return None


def _extract_delivery_signals(rep: dict[str, Any]) -> set[str]:
    """Collect all explicit outcome signals inside a DELIVERY.json to detect internal contradictions fail-closed."""
    signals: set[str] = set()
    if not isinstance(rep, dict) or not rep:
        return signals
    if isinstance(rep.get("objective_passed"), bool):
        signals.add("passed" if rep["objective_passed"] else "failed")
    fr = rep.get("final_review")
    if isinstance(fr, dict):
        fr_out = _extract_final_review_outcome(fr)
        if fr_out is not None:
            signals.add(fr_out)
    # Always inspect explicit negative status/delivered flags so contradictions with objective_passed=True fail closed (R2-P1-2)
    status_s = str(rep.get("status") or "").strip().lower()
    if rep.get("delivered") is False or status_s in ("failed", "rejected"):
        signals.add("failed")
    elif not signals and (rep.get("delivered") is True or status_s == "delivered"):
        signals.add("passed")
    return signals


def _summarize_final_and_verdicts(
    root: Path,
    final_items: list[dict[str, Any]],
    delivery_items: list[dict[str, Any]],
    verdict_items: list[dict[str, Any]],
    *,
    current_head_s: float | None,
    max_committed_s: float | None,
    had_rewind: bool,
) -> dict[str, Any]:
    """Summarize independent replay, verifier blocking findings, and authoritative joint pass state."""
    replay_status = "not_run"
    units: dict[str, dict[str, Any]] = {}

    def _ensure_unit(path_s: str) -> dict[str, Any]:
        uk = _finish_unit_key(path_s) or path_s
        u = units.get(uk)
        if u is None:
            u = {"unit_key": uk, "signals": set(), "iso_epochs": [], "mtimes": []}
            units[uk] = u
        return u

    for item in delivery_items:
        path_s = str(item.get("path") or "")
        rep = item.get("report") if isinstance(item.get("report"), dict) else {}
        u = _ensure_unit(path_s)
        u["signals"].update(_extract_delivery_signals(rep))
        ep = _parse_iso_utc_epoch(rep.get("finished_at_utc") or rep.get("recorded_at_utc"))
        if ep is not None:
            u["iso_epochs"].append(ep)
        p = Path(path_s) if path_s else None
        if p is not None and p.is_file():
            u["mtimes"].append(float(p.stat().st_mtime))

    for item in final_items:
        path_s = str(item.get("path") or "")
        rep = item.get("report") if isinstance(item.get("report"), dict) else {}
        u = _ensure_unit(path_s)
        out_st = _extract_final_review_outcome(rep)
        if out_st is not None:
            u["signals"].add(out_st)
        ep = _parse_iso_utc_epoch(rep.get("finished_at_utc") or rep.get("recorded_at_utc"))
        if ep is not None:
            u["iso_epochs"].append(ep)
        p = Path(path_s) if path_s else None
        if p is not None and p.is_file():
            u["mtimes"].append(float(p.stat().st_mtime))

    ranked_units: list[tuple[tuple[float, float, str], str]] = []
    for uk, u in units.items():
        sigs: set[str] = u["signals"]
        if not sigs:
            continue
        # Fail-closed on any contradiction between DELIVERY.json, embedded final_review, and sibling FINAL_REVIEW.json.
        unit_outcome = "failed" if len(sigs) > 1 else next(iter(sigs))
        max_mtime = max(u["mtimes"]) if u["mtimes"] else 0.0
        # Unified UTC epoch timeline: parsed ISO timestamp if present, otherwise file mtime in identical UTC epoch units.
        primary_epoch = max(u["iso_epochs"]) if u["iso_epochs"] else max_mtime
        ranked_units.append(((primary_epoch, max_mtime, uk), unit_outcome))

    if ranked_units:
        ranked_units.sort(key=lambda kv: kv[0])
        replay_status = ranked_units[-1][1]

    # Order verdicts chronologically by mtime (tie-breaking on path) so latest verdict reflects post-rewind re-finishes (P2-3)
    ordered_verdicts = sorted(
        verdict_items,
        key=lambda it: (
            Path(str(it["path"])).stat().st_mtime if Path(str(it["path"])).is_file() else 0.0,
            str(it["path"]),
        ),
    )
    blocking_findings_by_verdict: list[tuple[str, list[dict[str, Any]], list[list[float]]]] = []
    verifier_statuses: list[str] = []
    for item in ordered_verdicts:
        rep = item.get("report") if isinstance(item.get("report"), dict) else {}
        if not rep:
            continue
        st = str(rep.get("overall_status") or rep.get("verdict") or "UNKNOWN").upper()
        verifier_statuses.append(st)
        rel_p = Path(str(item["path"])).relative_to(root).as_posix()
        cur_findings: list[dict[str, Any]] = []
        cur_windows: list[list[float]] = []
        for f in rep.get("findings") or ():
            if not isinstance(f, dict):
                continue
            sev = str(f.get("severity") or "").upper()
            if sev == "BLOCKING":
                tr = f.get("time_range_s")
                tr_norm: list[float] | None = None
                if isinstance(tr, list) and len(tr) == 2:
                    t0, t1 = _as_finite_float(tr[0]), _as_finite_float(tr[1])
                    if t0 is not None and t1 is not None:
                        tr_norm = [round(t0, 6), round(t1, 6)]
                        cur_windows.append(tr_norm)
                cur_findings.append({
                    "rel_path": rel_p,
                    "severity": sev,
                    "time_range_s": tr_norm,
                    "objective_discrepancy": str(f.get("objective_discrepancy") or f.get("summary") or "")[:500],
                    "evidence_refs": list(f.get("evidence_refs") or ())[:8],
                })
        blocking_findings_by_verdict.append((st, cur_findings, cur_windows))

    had_prior_blocking = any(s in ("NEEDS_REVISION", "BLOCK", "FAIL", "REJECTED") for s in verifier_statuses)
    latest_verdict = verifier_statuses[-1] if verifier_statuses else "NOT_RUN"
    if latest_verdict in ("NEEDS_REVISION", "BLOCK", "FAIL", "REJECTED"):
        verifier_status = "NEEDS_REVISION"
    elif latest_verdict == "PASS":
        verifier_status = "PASS"
    else:
        verifier_status = latest_verdict

    # Report active blocking findings/windows from the latest verdict only (avoid contradicting joint_pass=True after re-finish)
    blocking_findings = blocking_findings_by_verdict[-1][1] if blocking_findings_by_verdict else []
    blocking_windows_s = blocking_findings_by_verdict[-1][2] if blocking_findings_by_verdict else []

    rewound_below_peak = bool(
        had_rewind
        and current_head_s is not None
        and max_committed_s is not None
        and current_head_s < max_committed_s - 1e-6
    )
    if verifier_status == "NEEDS_REVISION" or replay_status == "failed" or rewound_below_peak:
        joint_pass: bool | None = False
    elif replay_status == "passed" and verifier_status == "PASS":
        joint_pass = True
    else:
        joint_pass = False if (verifier_status != "NOT_RUN" or replay_status != "not_run") else None

    return {
        "finish_replay_status": replay_status,
        "independent_verifier_status": verifier_status,
        "had_prior_blocking_verdict": had_prior_blocking,
        "joint_pass": joint_pass,
        "blocking_windows_s": blocking_windows_s,
        "blocking_findings": blocking_findings,
    }


def snapshot(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    jobs = root / "repair" / "jobs"
    latest = max(jobs.glob("repair_job_*"), key=lambda item: item.stat().st_mtime, default=None) if jobs.is_dir() else None
    iter_data = None
    if latest:
        iterations = [p for p in latest.glob("ITERATION_*") if p.name.rsplit("_", 1)[-1].isdigit()]
        last = max(iterations, key=lambda item: int(item.name.rsplit("_", 1)[-1]), default=None)
        if last:
            results = sorted(last.glob("RESULT_GENERATION_*.json"), key=lambda item: item.stat().st_mtime)
            prog = _read_json(last / "PROGRESS.json")
            res = _read_json(results[-1]) if results else {}
            iter_data = {
                "loop_iteration": int(last.name.rsplit("_", 1)[-1]),
                "path": str(last),
                "status": prog.get("status", res.get("status")),
                "progress": {
                    k: v
                    for k, v in prog.items()
                    if k
                    in {
                        "status",
                        "loop_iteration",
                        "iteration",
                        "generation",
                        "steps",
                        "candidate_steps",
                        "native_verifications",
                        "native_steps",
                        "head",
                        "repair_beam",
                        "gpu_memory_measurement",
                        "error",
                        "phase",
                        "qualified_progress_s",
                        "control_revision",
                        "updated_unix_s",
                    }
                },
                "result_path": str(results[-1]) if results else None,
            }

    event_log = next((p for p in (root / "daemon" / "DAEMON_EVENTS.jsonl", root / "EVENTS.jsonl") if p.is_file()), None)
    balance: dict[Any, str] = {}
    pids: dict[Any, str] = {}
    events: Counter[str] = Counter()
    budget_during_jobs = 0
    outstanding_calls: set[Any] = set()
    if event_log:
        recorded = event_log.read_text(encoding="utf-8")
        complete = recorded if recorded.endswith("\n") else recorded.rpartition("\n")[0]
        for line in complete.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            event = row["event"]
            payload = row.get("payload", {})
            events[event] += 1
            if event == "started":
                pids[payload.get("pid")] = "started"
                balance.clear()
                outstanding_calls.clear()
            elif event == "stopped":
                pids[payload.get("pid")] = "stopped"
            elif event == "request":
                method = payload.get("method")
                balance[payload.get("id")] = method
                if method == "call":
                    outstanding_calls.add(payload.get("id"))
            elif event == "response":
                method = balance.pop(payload.get("id"), None)
                if method == "budget":
                    events["budget_responses"] += 1
                    if outstanding_calls:
                        budget_during_jobs += 1
                outstanding_calls.discard(payload.get("id"))

    goal_path = next((p for p in (root / "GOAL_STATE.json", root / "repair" / "GOAL_STATE.json") if p.is_file()), None)
    goal_doc = _read_json(goal_path) if goal_path else {}

    # Discover root pi/ plus all controllers/relay_*/pi hops without conflating max historical time with active head!
    pi_hops: list[dict[str, Any]] = []
    hop_dirs: list[tuple[str, Path]] = []
    if (root / "pi").is_dir():
        hop_dirs.append(("hop_00_root", root / "pi"))
    ctrl_dir = root / "controllers"
    if ctrl_dir.is_dir():
        for sub in sorted(ctrl_dir.iterdir(), key=_hop_sort_key):
            if sub.is_dir() and not sub.is_symlink() and (sub / "pi").is_dir():
                hop_dirs.append((sub.name, sub / "pi"))

    latest_working_doc: dict[str, Any] = {}
    latest_working_path: Path | None = None
    best_ledger_rev: int = -1
    max_historical_progress_s: float | None = None
    for hop_id, pi_d in hop_dirs:
        w_p = pi_d / "context" / "WORKING.json"
        r_p = pi_d / "context" / "RECEIPTS.jsonl"
        w_doc = _read_json(w_p)
        facts = w_doc.get("facts") if isinstance(w_doc.get("facts"), dict) else {}
        gs_h = facts.get("goal_state") if isinstance(facts.get("goal_state"), dict) else {}
        prog_s = _as_finite_float(gs_h.get("physics_qualified_progress_s"))
        if prog_s is not None:
            max_historical_progress_s = max(prog_s, max_historical_progress_s) if max_historical_progress_s is not None else prog_s
        n_receipts = 0
        if r_p.is_file():
            raw_r = r_p.read_text(encoding="utf-8", errors="replace")
            complete_r = raw_r if raw_r.endswith("\n") else raw_r.rpartition("\n")[0]
            n_receipts = sum(1 for ln in complete_r.splitlines() if ln.strip())
        raw_rev = w_doc.get("ledger_revision")
        rev_int = int(raw_rev) if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) else None
        pi_hops.append({
            "hop": hop_id,
            "working_path": str(w_p) if w_p.is_file() else None,
            "receipts_path": str(r_p) if r_p.is_file() else None,
            "receipt_lines": n_receipts,
            "ledger_revision": rev_int,
            "head_revision": gs_h.get("head_revision"),
            "physics_qualified_progress_s": prog_s,
            "delivery_status": gs_h.get("delivery_status"),
        })
        if w_p.is_file() and gs_h:
            if rev_int is not None and rev_int >= best_ledger_rev:
                best_ledger_rev = rev_int
                latest_working_doc = w_doc
                latest_working_path = w_p
            elif latest_working_path is None:
                latest_working_doc = w_doc
                latest_working_path = w_p

    receipt_replay = _replay_accepted_receipts(hop_dirs)
    replayed_max_s = receipt_replay["max_committed_progress_s"]
    if replayed_max_s is not None:
        max_historical_progress_s = (
            max(float(max_historical_progress_s), float(replayed_max_s))
            if max_historical_progress_s is not None
            else float(replayed_max_s)
        )

    working_path = root / "pi" / "context" / "WORKING.json"
    working_doc = _read_json(working_path)
    active_working_path = latest_working_path if latest_working_path is not None else working_path
    active_working_doc = latest_working_doc if latest_working_path is not None else working_doc
    working_summary = None
    current_head_s: float | None = None
    solver_hypotheses: list[dict[str, Any]] = []
    if active_working_path.is_file():
        facts = active_working_doc.get("facts") if isinstance(active_working_doc.get("facts"), dict) else {}
        gs = facts.get("goal_state") if isinstance(facts.get("goal_state"), dict) else {}
        eh = facts.get("execution_head") if isinstance(facts.get("execution_head"), dict) else {}
        eh_start = eh.get("start_ref") if isinstance(eh.get("start_ref"), dict) else {}
        current_head_s = _as_finite_float(gs.get("physics_qualified_progress_s"))
        if isinstance(gs.get("solver_hypotheses"), list):
            solver_hypotheses = [dict(h) for h in gs["solver_hypotheses"] if isinstance(h, dict)]
        max_committed_s = (
            round(max_historical_progress_s, 6)
            if max_historical_progress_s is not None
            else (round(current_head_s, 6) if current_head_s is not None else None)
        )
        working_summary = {
            "path": str(active_working_path),
            "bytes": active_working_path.stat().st_size,
            "ledger_revision": active_working_doc.get("ledger_revision"),
            "head_revision": gs.get("head_revision"),
            "physics_qualified_progress_s": gs.get("physics_qualified_progress_s"),
            "current_head_progress_s": round(current_head_s, 6) if current_head_s is not None else None,
            "max_committed_progress_s": max_committed_s,
            "max_historical_progress_s": max_committed_s,
            "had_rewind": bool(receipt_replay["had_rewind"]),
            "delivery_status": gs.get("delivery_status"),
            "active_branch_id": eh.get("branch_id") or gs.get("active_branch_id"),
            "start_state_digest": eh_start.get("state_sha256") or gs.get("head_state_sha256"),
        }
    else:
        max_committed_s = round(max_historical_progress_s, 6) if max_historical_progress_s is not None else None

    final_paths = sorted(root.rglob("FINAL_REVIEW.json"))
    delivery_paths = sorted(root.rglob("DELIVERY.json"))
    deviation_paths = sorted(root.rglob("REVIEW_DEVIATION_REPORT.json"))
    verifier_paths = sorted(root.rglob("INDEPENDENT_VERIFIER_VERDICT.json"))
    final_items = [
        {
            "path": str(path),
            "report": _read_json(path),
            "videos": [str(item) for item in sorted(path.parent.rglob("*.mp4"))],
        }
        for path in final_paths
    ]
    delivery_items = [{"path": str(path), "report": _read_json(path)} for path in delivery_paths]
    verdict_items = [{"path": str(path), "report": _read_json(path)} for path in verifier_paths]
    verdict_summary = _summarize_final_and_verdicts(
        root,
        final_items,
        delivery_items,
        verdict_items,
        current_head_s=current_head_s,
        max_committed_s=max_committed_s,
        had_rewind=bool(receipt_replay["had_rewind"]),
    )
    return {
        "run_dir": str(root),
        "active_job": latest.name if latest else None,
        "iteration": iter_data,
        "goal_state": goal_doc if goal_doc else None,
        "working_memory": working_summary,
        "receipt_timeline": {
            "commit_events": receipt_replay["commit_events"],
            "rewind_events": receipt_replay["rewind_events"],
            "current_head_progress_s": round(current_head_s, 6) if current_head_s is not None else None,
            "max_committed_progress_s": max_committed_s,
            "had_rewind": bool(receipt_replay["had_rewind"]),
        },
        "outcome_summary": verdict_summary,
        "solver_hypotheses": solver_hypotheses,
        "pi_hops": pi_hops,
        "daemon": {
            "path": str(event_log) if event_log else None,
            "pids": pids,
            "event_counts": dict(events),
            "budget_responses_during_rpc": budget_during_jobs,
        },
        "final": final_items,
        "deliveries": delivery_items,
        "review_deviations": [{"path": str(path), "report": _read_json(path)} for path in deviation_paths],
        "independent_verdicts": verdict_items,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect active Pass 2 run telemetry read-only.")
    parser.add_argument("run_dir", help="Path to Pass 2 run root directory")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    args = parser.parse_args(argv)
    snap = snapshot(args.run_dir)
    print(json.dumps(snap, ensure_ascii=False, allow_nan=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
