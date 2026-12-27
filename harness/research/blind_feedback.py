"""Aggregate-only, zero-case-leakage feedback builder for ``blind_val_loop`` research evaluations.

Security & scientific invariants:
- Strictly accepts ONLY ``scope == "blind_val_loop"`` where EVERY evaluated case is bound in
  ``private/PREFLIGHT_BINDING.json["blind_val_cases"]`` (never ``dev_cases``, never ``sealed_cases``).
- Emits strictly aggregate cross-task statistics (paired win/loss/regression counts, Arm A vs Arm B
  mean/median turn & time efficiency, deliverable adoption summary, and anonymized physics/visual
  failure-mode histograms).
- NEVER leaks case IDs, source sequence IDs, family IDs, entity/object names, reference windows,
  per-case timestamps, visual_reason prose, per-case rows, or ``turns/*_TIMELINE.md`` files into
  the researcher sandbox (``public/research_feedback/``) or ``loop/events.jsonl``.
- Runs a fail-closed leak sentinel before atomically writing ``BLIND_FEEDBACK.{json,md}``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from statistics import median
from typing import Any, Mapping, Sequence

BLIND_VAL_FEEDBACK_SCHEMA = "trajectory.research_blind_val_feedback.v1"
_SAFE_CONDITION_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_STOP_REASON_RE = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")


def _load_binding_doc(root: Path) -> Mapping[str, Any] | None:
    bind_p = root / "private" / "PREFLIGHT_BINDING.json"
    if not bind_p.is_file() or bind_p.is_symlink():
        return None
    try:
        doc = json.loads(bind_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return doc if isinstance(doc, Mapping) else None


def is_blind_val_feedback_allowed(
    root: Path,
    scope: str,
    case_ids: Sequence[str],
    pair_report: Mapping[str, Any],
) -> bool:
    """Fail-closed check: return True STRICTLY when every case is an authorized ``blind_val`` case."""
    if str(scope or "").strip().lower() != "blind_val_loop":
        return False
    if pair_report.get("is_dev_eval") is True:
        return False
    if not case_ids:
        return False
    bind_doc = _load_binding_doc(root)
    if not bind_doc:
        return False
    blind_set = set((bind_doc.get("blind_val_cases") or {}).keys())
    dev_set = set((bind_doc.get("dev_cases") or {}).keys())
    sealed_set = set((bind_doc.get("sealed_cases") or {}).keys())
    if not blind_set:
        return False
    for cid in case_ids:
        if not cid or cid in dev_set or cid in sealed_set or cid not in blind_set:
            return False
    return True


def _collect_heldout_leak_tokens(root: Path, case_ids: Sequence[str]) -> set[str]:
    """Collect all sensitive blind_val & sealed identifiers that MUST NEVER appear in blind feedback."""
    tokens: set[str] = set()

    def _add(raw: Any) -> None:
        if isinstance(raw, str):
            s = raw.strip()
            has_alpha = any(ch.isalpha() for ch in s)
            if (has_alpha and len(s) >= 3) or (not has_alpha and len(s) >= 5):
                tokens.add(s)

    for cid in case_ids:
        _add(cid)
    bind_doc = _load_binding_doc(root)
    if bind_doc:
        for bucket_name in ("blind_val_cases", "sealed_cases"):
            bucket = bind_doc.get(bucket_name)
            if not isinstance(bucket, Mapping):
                continue
            for cid, meta in bucket.items():
                _add(cid)
                if isinstance(meta, Mapping):
                    _add(meta.get("source_sequence_id"))
                    _add(meta.get("source_sequence_key"))
                    _add(meta.get("source_video_family_id"))
    return tokens


def _finite_nums(values: Sequence[Any]) -> list[float]:
    out: list[float] = []
    for v in values:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out.append(float(v))
    return out


def _dist_stats(values: Sequence[Any]) -> dict[str, Any]:
    nums = _finite_nums(values)
    if not nums:
        return {"n": 0, "mean": None, "median": None}
    return {
        "n": len(nums),
        "mean": round(sum(nums) / len(nums), 4),
        "median": round(float(median(nums)), 4),
    }


def _extract_turns(cost: Mapping[str, Any] | None) -> float | None:
    if not isinstance(cost, Mapping):
        return None
    val = cost.get("turns_completed")
    if val is None:
        val = cost.get("model_calls")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _extract_llm_wait_s(cost: Mapping[str, Any] | None) -> float | None:
    if not isinstance(cost, Mapping):
        return None
    tb = cost.get("timing_breakdown")
    if isinstance(tb, Mapping):
        stages = tb.get("orchestrator_stages")
        if isinstance(stages, Mapping):
            val = stages.get("llm_wait_s")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return float(val)
    return None


def _sanitize_condition_label(first_failure: Any, forbidden_lower: set[str]) -> str | None:
    if not isinstance(first_failure, Mapping) or not first_failure:
        return None
    raw = str(first_failure.get("condition_id") or first_failure.get("status") or "").strip()
    if not raw or raw.lower() == "none":
        return None
    # Strip any entity suffix (e.g., 'condition_code:entity_id' -> 'condition_code') before histogramming.
    if ":" in raw:
        raw = raw.split(":", 1)[0].strip()
    low = raw.lower()
    if not raw or not _SAFE_CONDITION_RE.fullmatch(raw) or any(tok in low for tok in forbidden_lower):
        return "physics_condition_other"
    return raw


def _sanitize_stop_reason(cost: Mapping[str, Any] | None, forbidden_lower: set[str]) -> str | None:
    if not isinstance(cost, Mapping):
        return None
    raw = str(cost.get("stop_reason") or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if not _SAFE_STOP_REASON_RE.fullmatch(raw) or any(tok in low for tok in forbidden_lower):
        return "other"
    return raw


def _summarize_arm_metrics(
    entries: Sequence[Mapping[str, Any]],
    side: str,
    forbidden_lower: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    cost_k = f"{side}_cost"
    use_k = f"{side}_usage"
    err_k = f"{side}_errors"
    ff_k = f"{side}_first_failure"
    vis_k = f"{side}_visual"
    phys_k = f"{side}_physics"

    turns_vals = [_extract_turns(e.get(cost_k)) for e in entries]
    llm_wait_vals = [_extract_llm_wait_s(e.get(cost_k)) for e in entries]
    wall_vals = [(e.get(cost_k) or {}).get("wall_s") for e in entries]
    cand_vals = [(e.get(cost_k) or {}).get("controlled_candidates") for e in entries]
    step_vals = [(e.get(cost_k) or {}).get("controlled_steps") for e in entries]
    help_vals = [(e.get(use_k) or {}).get("help_query_count") for e in entries]
    first_eval_vals = [(e.get(use_k) or {}).get("first_eval_turn") for e in entries]
    err_counts = [(e.get(err_k) or {}).get("error_count") for e in entries]

    eff = {
        "physics_passed_count": sum(1 for e in entries if e.get(phys_k) is True),
        "visual_passed_count": sum(1 for e in entries if str(e.get(vis_k) or "").upper() == "PASS"),
        "turns": _dist_stats(turns_vals),
        "llm_wait_s": _dist_stats(llm_wait_vals),
        "wall_s": _dist_stats(wall_vals),
        "controlled_candidates": _dist_stats(cand_vals),
        "controlled_steps": _dist_stats(step_vals),
        "help_queries": _dist_stats(help_vals),
        "first_eval_turn": _dist_stats(first_eval_vals),
        "python_error_turns": _dist_stats(err_counts),
    }

    phys_conds: dict[str, int] = {}
    vis_hist: dict[str, int] = {}
    stop_hist: dict[str, int] = {}
    total_err_turns = 0
    for e in entries:
        cond = _sanitize_condition_label(e.get(ff_k), forbidden_lower)
        if cond:
            phys_conds[cond] = phys_conds.get(cond, 0) + 1
        vv = str(e.get(vis_k) or "NOT_RUN").strip().upper()
        if vv not in ("PASS", "NEEDS_REVISION", "UNKNOWN", "NOT_RUN", "MISSING"):
            vv = "OTHER"
        vis_hist[vv] = vis_hist.get(vv, 0) + 1
        sr = _sanitize_stop_reason(e.get(cost_k), forbidden_lower)
        if sr:
            stop_hist[sr] = stop_hist.get(sr, 0) + 1
        ec = (e.get(err_k) or {}).get("error_count")
        if isinstance(ec, (int, float)) and not isinstance(ec, bool):
            total_err_turns += int(ec)

    fail_modes = {
        "physics_failure_conditions": dict(sorted(phys_conds.items())),
        "visual_verdicts": dict(sorted(vis_hist.items())),
        "stop_reasons": dict(sorted(stop_hist.items())),
        "total_python_error_turns": total_err_turns,
    }
    return eff, fail_modes


def _metric_delta(b_stat: Mapping[str, Any], a_stat: Mapping[str, Any]) -> float | None:
    bm, am = b_stat.get("mean"), a_stat.get("mean")
    if isinstance(bm, (int, float)) and isinstance(am, (int, float)):
        return round(float(bm) - float(am), 4)
    return None


def _assert_zero_blind_leakage(serialized_text: str, forbidden_tokens: set[str], label: str) -> None:
    low = serialized_text.lower()
    for tok in sorted(forbidden_tokens):
        tlow = tok.lower()
        if len(tlow) >= 5:
            if tlow in low:
                raise PermissionError(f"Blind-val feedback leak sentinel blocked {label}: leaked token {tok!r}")
        elif len(tlow) >= 3:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(tlow)}(?![A-Za-z0-9])", low):
                raise PermissionError(f"Blind-val feedback leak sentinel blocked {label}: leaked token {tok!r}")
    for forbidden_key in ("visual_reason", "per_case_briefs", "turns/", "early_stop_case_id"):
        if forbidden_key in serialized_text:
            raise PermissionError(f"Blind-val feedback leak sentinel blocked {label}: forbidden field {forbidden_key!r}")


def build_blind_val_aggregate_feedback(
    *,
    lab_root: str | Path,
    eval_id: str,
    snapshot_id: str,
    pair_key: str,
    verdict: str,
    pairing_valid: bool,
    offline: bool,
    mechanism_only: bool,
    case_ids: Sequence[str],
    per_case_entries: Sequence[Mapping[str, Any]],
    counts: Mapping[str, int],
    n_regressions: int,
    a1_files: Sequence[str],
    wb_files: Sequence[str],
    wb_symbols: Sequence[str],
    usage_summary: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Build strictly aggregate, case-blind feedback (JSON + Markdown) verified by a fail-closed leak sentinel."""
    root = Path(lab_root).resolve()
    forbidden_tokens = _collect_heldout_leak_tokens(root, case_ids)
    forbidden_lower = {t.lower() for t in forbidden_tokens if len(t) >= 3}

    evaluated_entries = [e for e in per_case_entries if str(e.get("outcome") or "") != "skipped_early_stop"]
    n_skipped_early = len(per_case_entries) - len(evaluated_entries)

    eff_a, fail_a = _summarize_arm_metrics(evaluated_entries, "A", forbidden_lower)
    eff_b, fail_b = _summarize_arm_metrics(evaluated_entries, "B", forbidden_lower)
    both_passed_entries = [e for e in evaluated_entries if str(e.get("outcome") or "") == "both_passed"]
    bp_a, _ = _summarize_arm_metrics(both_passed_entries, "A", forbidden_lower)
    bp_b, _ = _summarize_arm_metrics(both_passed_entries, "B", forbidden_lower)

    deltas_all = {
        "mean_turns_delta": _metric_delta(eff_b["turns"], eff_a["turns"]),
        "mean_llm_wait_s_delta": _metric_delta(eff_b["llm_wait_s"], eff_a["llm_wait_s"]),
        "mean_wall_s_delta": _metric_delta(eff_b["wall_s"], eff_a["wall_s"]),
        "mean_candidates_delta": _metric_delta(eff_b["controlled_candidates"], eff_a["controlled_candidates"]),
        "mean_help_queries_delta": _metric_delta(eff_b["help_queries"], eff_a["help_queries"]),
        "mean_first_eval_turn_delta": _metric_delta(eff_b["first_eval_turn"], eff_a["first_eval_turn"]),
    }
    deltas_both_passed = {
        "n_pairs": len(both_passed_entries),
        "mean_turns_delta": _metric_delta(bp_b["turns"], bp_a["turns"]),
        "mean_llm_wait_s_delta": _metric_delta(bp_b["llm_wait_s"], bp_a["llm_wait_s"]),
        "mean_wall_s_delta": _metric_delta(bp_b["wall_s"], bp_a["wall_s"]),
        "mean_candidates_delta": _metric_delta(bp_b["controlled_candidates"], bp_a["controlled_candidates"]),
    }

    b_read_count = sum(1 for e in evaluated_entries if (e.get("B_usage") or {}).get("read") is True)
    b_called_count = sum(1 for e in evaluated_entries if (e.get("B_usage") or {}).get("imported_or_called") is True)
    ext_adopt = dict(usage_summary.get("ext_adoption") or {})
    delivered_skills = [str(s) for s in (ext_adopt.get("delivered_skills") or ()) if str(s).strip()]
    skills_read_counts = {
        str(k): int(v or 0)
        for k, v in (ext_adopt.get("skills_read_counts") or {}).items()
    }
    unused_delivered_skills = [str(s) for s in (ext_adopt.get("unused_delivered_skills") or ()) if str(s).strip()]
    skill_retirement_candidates = [
        dict(item)
        for item in (ext_adopt.get("skill_retirement_candidates") or ())
        if isinstance(item, Mapping)
    ]

    doc: dict[str, Any] = {
        "schema": BLIND_VAL_FEEDBACK_SCHEMA,
        "eval_id": str(eval_id),
        "snapshot_id": str(snapshot_id),
        "scope": "blind_val_loop",
        "blind_case_isolation": True,
        "offline": bool(offline),
        "mechanism_only": bool(mechanism_only),
        "capability_gain_proven": False,
        "pair_key": str(pair_key),
        "verdict": str(verdict),
        "pairing_valid": bool(pairing_valid),
        "n_blind_cases": len(set(case_ids)),
        "n_paired_evaluations": len(evaluated_entries),
        "n_skipped_early_stop": int(n_skipped_early),
        "early_stopped_on_regression": bool(n_skipped_early > 0),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "n_regressions": int(n_regressions),
        "delivered_a1_files": list(a1_files),
        "delivered_workbench_files": list(wb_files),
        "delivered_workbench_symbols": list(wb_symbols),
        "usage_summary": {
            "observable_cases": int(usage_summary.get("observable_cases") or 0),
            "B_read_count": b_read_count,
            "B_called_count": b_called_count,
            "any_B_read": usage_summary.get("any_B_read"),
            "any_B_imported_or_called": usage_summary.get("any_B_imported_or_called"),
            "any_B_benefited": bool(usage_summary.get("any_B_benefited")),
            "ext_adoption": ext_adopt,
            "delivered_skills": delivered_skills,
            "skills_read_counts": dict(sorted(skills_read_counts.items())),
            "unused_delivered_skills": unused_delivered_skills,
            "skill_retirement_candidates": skill_retirement_candidates,
        },
        "aggregate_efficiency": {
            "arm_A": eff_a,
            "arm_B": eff_b,
            "B_minus_A_all_pairs": deltas_all,
            "B_minus_A_both_passed": deltas_both_passed,
        },
        "anonymized_failure_modes": {
            "arm_A": fail_a,
            "arm_B": fail_b,
        },
    }

    md_lines = [
        f"# Blind Validation Aggregate Feedback (`{eval_id}`)",
        "",
        "- **Isolation Policy**: Strictly blind validation split (`scope=blind_val_loop`). Case IDs, object/task names, per-case windows, visual prose, and solver timelines are intentionally withheld to prevent test-set overfitting.",
        f"- **Snapshot**: `{snapshot_id}` (`a1={list(a1_files)}`, `wb={list(wb_files)}`, `symbols={list(wb_symbols)}`)",
        f"- **Verdict**: `{verdict}` | **Blind Pairs Evaluated**: `{len(evaluated_entries)}/{len(per_case_entries)}` across `{len(set(case_ids))}` unseen tasks (skipped_early_stop=`{n_skipped_early}`) | **Regressions**: `{int(n_regressions)}`",
        f"- **Paired Counts**: `{json.dumps(doc['counts'], sort_keys=True)}`",
        f"- **Deliverable Usage**: `B_read={b_read_count}/{len(evaluated_entries)}`, `B_called={b_called_count}/{len(evaluated_entries)}`, `ext_calls={ext_adopt.get('total_ext_calls', 0)}`, `ext_errors={ext_adopt.get('total_ext_errors', 0)}`, `methods={ext_adopt.get('methods_called', [])}`",
        *(
            [
                f"- **Skills Adoption (diagnostic only, promotion_weight=0.0)**: `delivered={delivered_skills}`, `read_counts={json.dumps(dict(sorted(skills_read_counts.items())), sort_keys=True)}`, `unused={unused_delivered_skills}`, `retirement_candidates={json.dumps(skill_retirement_candidates, sort_keys=True)}`"
            ]
            if delivered_skills
            else []
        ),
        "",
        "## Aggregate Efficiency (Arm A Baseline vs Arm B Candidate)",
        "",
        "| Metric | Arm A (mean / median) | Arm B (mean / median) | B - A (mean delta) |",
        "|---|---|---|---|",
        f"| Turns | `{eff_a['turns']['mean']}` / `{eff_a['turns']['median']}` | `{eff_b['turns']['mean']}` / `{eff_b['turns']['median']}` | `{deltas_all['mean_turns_delta']}` |",
        f"| LLM Wait (s) | `{eff_a['llm_wait_s']['mean']}` / `{eff_a['llm_wait_s']['median']}` | `{eff_b['llm_wait_s']['mean']}` / `{eff_b['llm_wait_s']['median']}` | `{deltas_all['mean_llm_wait_s_delta']}` |",
        f"| Wall (s) | `{eff_a['wall_s']['mean']}` / `{eff_a['wall_s']['median']}` | `{eff_b['wall_s']['mean']}` / `{eff_b['wall_s']['median']}` | `{deltas_all['mean_wall_s_delta']}` |",
        f"| Candidates | `{eff_a['controlled_candidates']['mean']}` / `{eff_a['controlled_candidates']['median']}` | `{eff_b['controlled_candidates']['mean']}` / `{eff_b['controlled_candidates']['median']}` | `{deltas_all['mean_candidates_delta']}` |",
        f"| 1st Eval Turn | `{eff_a['first_eval_turn']['mean']}` / `{eff_a['first_eval_turn']['median']}` | `{eff_b['first_eval_turn']['mean']}` / `{eff_b['first_eval_turn']['median']}` | `{deltas_all['mean_first_eval_turn_delta']}` |",
        f"| Help Queries | `{eff_a['help_queries']['mean']}` / `{eff_a['help_queries']['median']}` | `{eff_b['help_queries']['mean']}` / `{eff_b['help_queries']['median']}` | `{deltas_all['mean_help_queries_delta']}` |",
        "",
        f"- **Both-Passed Pairs Only (`n={len(both_passed_entries)}`)**: `turns_delta={deltas_both_passed['mean_turns_delta']}`, `llm_wait_s_delta={deltas_both_passed['mean_llm_wait_s_delta']}`, `wall_s_delta={deltas_both_passed['mean_wall_s_delta']}`, `cands_delta={deltas_both_passed['mean_candidates_delta']}`",
        "",
        "## Anonymized Cross-Task Failure Modes",
        "",
        f"- **Arm A physics conditions**: `{json.dumps(fail_a['physics_failure_conditions'], sort_keys=True)}` | **visual**: `{json.dumps(fail_a['visual_verdicts'], sort_keys=True)}` | **py_errors**: `{fail_a['total_python_error_turns']}`",
        f"- **Arm B physics conditions**: `{json.dumps(fail_b['physics_failure_conditions'], sort_keys=True)}` | **visual**: `{json.dumps(fail_b['visual_verdicts'], sort_keys=True)}` | **py_errors**: `{fail_b['total_python_error_turns']}`",
        "",
    ]
    md_text = "\n".join(md_lines)

    # Fail-closed leak sentinel before returning anything destined for researcher sandbox!
    _assert_zero_blind_leakage(json.dumps(doc, sort_keys=True, ensure_ascii=False), forbidden_tokens, "BLIND_FEEDBACK.json")
    _assert_zero_blind_leakage(md_text, forbidden_tokens, "BLIND_FEEDBACK.md")
    return doc, md_text


def summarize_blind_feedback_for_event(blind_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Compact case-blind summary attached to ``loop/events.jsonl`` and wave audit notes."""
    eff = blind_doc.get("aggregate_efficiency") if isinstance(blind_doc.get("aggregate_efficiency"), Mapping) else {}
    arm_a = eff.get("arm_A") if isinstance(eff.get("arm_A"), Mapping) else {}
    arm_b = eff.get("arm_B") if isinstance(eff.get("arm_B"), Mapping) else {}
    d_all = eff.get("B_minus_A_all_pairs") if isinstance(eff.get("B_minus_A_all_pairs"), Mapping) else {}
    f_b = (blind_doc.get("anonymized_failure_modes") or {}).get("arm_B") if isinstance(blind_doc.get("anonymized_failure_modes"), Mapping) else {}
    us_b = blind_doc.get("usage_summary") if isinstance(blind_doc.get("usage_summary"), Mapping) else {}
    out_summary: dict[str, Any] = {
        "n_blind_cases": int(blind_doc.get("n_blind_cases") or 0),
        "n_paired_evaluations": int(blind_doc.get("n_paired_evaluations") or 0),
        "n_regressions": int(blind_doc.get("n_regressions") or 0),
        "mean_turns_A": (arm_a.get("turns") or {}).get("mean"),
        "mean_turns_B": (arm_b.get("turns") or {}).get("mean"),
        "mean_turns_delta": d_all.get("mean_turns_delta"),
        "mean_llm_wait_s_delta": d_all.get("mean_llm_wait_s_delta"),
        "mean_candidates_delta": d_all.get("mean_candidates_delta"),
        "arm_B_physics_failure_conditions": dict((f_b or {}).get("physics_failure_conditions") or {}),
        "arm_B_visual_verdicts": dict((f_b or {}).get("visual_verdicts") or {}),
    }
    if us_b.get("delivered_skills"):
        out_summary["delivered_skills"] = list(us_b.get("delivered_skills") or ())
        out_summary["skills_read_counts"] = dict(us_b.get("skills_read_counts") or {})
        out_summary["unused_delivered_skills"] = list(us_b.get("unused_delivered_skills") or ())
        out_summary["skill_retirement_candidates"] = list(us_b.get("skill_retirement_candidates") or ())
    return out_summary


__all__ = [
    "BLIND_VAL_FEEDBACK_SCHEMA",
    "build_blind_val_aggregate_feedback",
    "is_blind_val_feedback_allowed",
    "summarize_blind_feedback_for_event",
]
