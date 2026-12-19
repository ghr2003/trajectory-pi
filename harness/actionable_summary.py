"""Single-source-of-truth one-line actionable progress & evidence-remediation summary.

Shared by ``execute_commit`` receipts, ``evaluate_finish_preflight``, ``ctx.goal.status()``,
and ``internal_repair_read`` so every surface gives identical progress, remaining step count,
per-goal missing evidence, accurate unverified reusable ``(batch_ref, candidate_id)`` hints,
and cross-prefix seam status.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .task_clock import REFERENCE_TIME_EPS_S


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def find_reusable_prefixes_for_goal(
    goal: Mapping[str, Any],
    head_prefixes: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Locate committed prefixes covering ``goal`` that still need visual/contact evidence,
    in chronological order.

    When ``goal['unverified_commit_revisions']`` is populated (from authoritative
    ``_evaluate_goal_trackers``), already-verified prefixes are filtered out so Solver is
    always pointed directly at the unverified prefix(es) rather than an already-verified suffix.
    """
    if not isinstance(goal, Mapping) or not head_prefixes:
        return []
    g_tr = goal.get("reference_time_range")
    has_range = isinstance(g_tr, (list, tuple)) and len(g_tr) == 2
    g0 = _finite_float_or_none(g_tr[0]) if has_range else None
    g1 = _finite_float_or_none(g_tr[1]) if has_range else None
    matched_revs = {
        int(r)
        for r in (goal.get("matched_commit_revisions") or ())
        if isinstance(r, int) and not isinstance(r, bool)
    }
    unverified_revs = {
        int(r)
        for r in (goal.get("unverified_commit_revisions") or ())
        if isinstance(r, int) and not isinstance(r, bool)
    }

    overlapping: list[tuple[int | None, dict[str, Any]]] = []
    prev_p1: float | None = None
    for idx, p in enumerate(head_prefixes):
        if not isinstance(p, Mapping) or p.get("superseded") is True:
            continue
        bref = str(p.get("batch_ref") or "").strip()
        cid = str(p.get("candidate_id") or "").strip()
        if not bref or not cid:
            continue
        sref = p.get("start_ref") if isinstance(p.get("start_ref"), Mapping) else {}
        aend = p.get("actual_end") if isinstance(p.get("actual_end"), Mapping) else {}
        p0 = _finite_float_or_none(sref.get("reference_time_s"))
        p1 = _finite_float_or_none(aend.get("reference_time_s"))
        if (
            (p0 is None or p1 is None)
            and isinstance(p.get("reference_time_range"), (list, tuple))
            and len(p["reference_time_range"]) == 2
        ):
            if p0 is None:
                p0 = _finite_float_or_none(p["reference_time_range"][0])
            if p1 is None:
                p1 = _finite_float_or_none(p["reference_time_range"][1])
        if p0 is None:
            if str(sref.get("kind") or "") == "formal_reset":
                p0 = 0.0
            elif prev_p1 is not None:
                p0 = prev_p1
        if p1 is not None:
            prev_p1 = p1
        rev_raw = p.get("head_revision") if p.get("head_revision") is not None else p.get("revision")
        rev_p = int(rev_raw) if (isinstance(rev_raw, int) and not isinstance(rev_raw, bool)) else (idx + 1)
        overlaps = False
        if g0 is not None and g1 is not None and p0 is not None and p1 is not None:
            overlaps = max(g0, p0) < min(g1, p1) - 1e-6 or (abs(g1 - g0) <= 1e-6 and p0 - 1e-6 <= g0 <= p1 + 1e-6)
        elif matched_revs and rev_p in matched_revs:
            overlaps = True
        elif not has_range:
            overlaps = True
        if overlaps:
            entry = {
                "batch_ref": bref,
                "candidate_id": cid,
                "head_revision": rev_p,
                "compiled_digest": str(p.get("compiled_digest") or "").strip() or None,
                "prefix_window_s": [round(p0, 6), round(p1, 6)] if (p0 is not None and p1 is not None) else None,
            }
            overlapping.append((rev_p, entry))

    if not overlapping:
        return []
    if unverified_revs:
        filtered = [ent for rev_p, ent in overlapping if rev_p in unverified_revs]
        if filtered:
            return filtered
    return [ent for _, ent in overlapping]


def find_reusable_prefix_for_goal(
    goal: Mapping[str, Any],
    head_prefixes: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any] | None:
    """Return the earliest chronological unverified committed prefix overlapping ``goal``."""
    sources = find_reusable_prefixes_for_goal(goal, head_prefixes)
    return sources[0] if sources else None


def format_goal_gap_detail(
    goal: Mapping[str, Any],
    head_prefixes: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build structured gap detail for an operational goal including reusable batch remediation."""
    missing = list(goal.get("triad_missing_parts") or ())
    if not missing:
        if not goal.get("triad_native_ok"):
            missing.append("native_sim")
        if not goal.get("triad_show_3way_ok"):
            missing.append("show_3way")
        if not goal.get("triad_contact_diff_ok"):
            missing.append("contact_diff")
    pva = str(goal.get("plan_vs_actual_status") or "")
    if pva == "divergent" and "contact_plan_alignment" not in missing:
        missing.append("contact_plan_alignment")
    reusable_list = (
        find_reusable_prefixes_for_goal(goal, head_prefixes)
        if (goal.get("triad_native_ok") and any(m in ("show_3way", "contact_diff") for m in missing) and pva != "divergent")
        else []
    )
    out: dict[str, Any] = {
        "goal_id": str(goal.get("goal_id") or ""),
        "status": str(goal.get("status") or ""),
        "missing": missing,
        "plan_vs_actual_status": pva or None,
        "reference_time_range": goal.get("reference_time_range"),
    }
    if reusable_list:
        out["reusable_evidence_source"] = reusable_list[0]
        if len(reusable_list) > 1:
            out["reusable_evidence_sources"] = reusable_list
    return out


def _format_seam_brief(seam_info: Mapping[str, Any] | None) -> str | None:
    if not isinstance(seam_info, Mapping) or seam_info.get("status") != "measured":
        return None
    kind = str(seam_info.get("seam_kind") or "seam")
    step = seam_info.get("seam_native_step")
    parts: list[str] = []
    jcmd = _finite_float_or_none(seam_info.get("seam_joint_step_delta_rad"))
    jacc = _finite_float_or_none(seam_info.get("seam_joint_qpos_acc_rad_s2"))
    wacc = _finite_float_or_none(seam_info.get("seam_wrist_lin_acc_m_s2"))
    if jcmd is not None:
        parts.append(f"cmd_delta={jcmd:.4f}rad")
    if jacc is not None:
        parts.append(f"qpos_acc={jacc:.1f}rad/s2")
    if wacc is not None:
        parts.append(f"wrist_acc={wacc:.1f}m/s2")
    step_s = f"@s{step}" if step is not None else ""
    body = ",".join(parts) if parts else "measured"
    return f"seam={kind}{step_s}({body})"


def format_actionable_progress_summary(
    *,
    progress_s: float,
    task_end_s: float | None,
    dt_s: float | None = None,
    active_goals: Sequence[Mapping[str, Any]] = (),
    head_prefixes: Sequence[Mapping[str, Any]] = (),
    seam_info: Mapping[str, Any] | None = None,
    pending_count: int = 0,
    ready: bool = False,
    extra_gaps: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render one crisp, factual line stating exact progress, missing steps, per-goal status,
    reusable unverified batch evidence paths, and cross-prefix seam summary.
    """
    parts: list[str] = []
    if pending_count > 0:
        parts.append(f"pending_executions={int(pending_count)}")
    if task_end_s is not None:
        rem_s = max(0.0, float(task_end_s) - float(progress_s))
        if rem_s > REFERENCE_TIME_EPS_S:
            rem_st = int(max(1, math.ceil(rem_s / dt_s - 1e-9))) if (dt_s is not None and dt_s > 0.0) else None
            st_s = f", short ~{rem_st} step{'s' if rem_st != 1 else ''}" if rem_st is not None else f", short {rem_s:.6f}s"
            parts.append(f"progress {float(progress_s):.6f}/{float(task_end_s):.6f}s{st_s}")
        else:
            parts.append(f"progress {float(progress_s):.6f}/{float(task_end_s):.6f}s (complete)")
    else:
        parts.append(f"progress {float(progress_s):.6f}s (task_end unconfigured)")

    if active_goals:
        g_bits: list[str] = []
        for g in active_goals:
            if not isinstance(g, Mapping) or g.get("status") == "superseded":
                continue
            gid = str(g.get("goal_id") or "?")
            if g.get("status") == "verified" and g.get("tri_evidence_complete") is True:
                g_bits.append(f"{gid}:ok")
            else:
                det = format_goal_gap_detail(g, head_prefixes)
                miss_s = ",".join(det["missing"]) if det["missing"] else str(det["status"] or "incomplete")
                reus_all = det.get("reusable_evidence_sources")
                reus = det.get("reusable_evidence_source")
                if isinstance(reus_all, list) and len(reus_all) > 1:
                    refs_str = ";".join(f"batch_ref={r['batch_ref']},cid={r['candidate_id']}" for r in reus_all)
                    g_bits.append(f"{gid}:missing[{miss_s}](reuse {refs_str})")
                elif isinstance(reus, Mapping):
                    g_bits.append(
                        f"{gid}:missing[{miss_s}](reuse batch_ref={reus['batch_ref']},cid={reus['candidate_id']})"
                    )
                else:
                    g_bits.append(f"{gid}:missing[{miss_s}]")
        if g_bits:
            parts.append("goals={" + "; ".join(g_bits) + "}")

    seam_s = _format_seam_brief(seam_info)
    if seam_s:
        parts.append(seam_s)

    if extra_gaps:
        parts.append("blocked=" + ",".join(str(gap.get("code") or "unknown") for gap in extra_gaps))

    prefix = "Ready for finish" if ready else "Next action"
    return f"{prefix}: {'; '.join(parts)}."


__all__ = [
    "find_reusable_prefix_for_goal",
    "find_reusable_prefixes_for_goal",
    "format_actionable_progress_summary",
    "format_goal_gap_detail",
]
