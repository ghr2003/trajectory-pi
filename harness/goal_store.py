"""Atomic persistence, interval evaluation, triad tracking, and Phase 0A compact summary."""
from __future__ import annotations

import copy
import fcntl
import os
from pathlib import Path
import json
import math
import tempfile
import threading
from typing import Any, Mapping, Sequence

from .task_clock import REFERENCE_TIME_EPS_S

from .goal_validation import (
    FIRST_PRINCIPLES_CLAUSE,
    GOAL_STATE_SCHEMA,
    VALID_DEMO_FIDELITY_VERDICTS,
    _PHYSICAL_VERIFICATION_TRUSTS,
    _finite_float_or_none,
    _utc_now,
)

_MEM_LOCK = threading.Lock()
_MAX_PROCESSED_EVENTS = 512
_MAX_RECENT_BATCHES = 16


def goal_state_path(run_root: Path | str) -> Path:
    return Path(run_root) / "repair" / "GOAL_STATE.json"


def _goal_lock_path(run_root: Path | str) -> Path:
    return Path(run_root) / "repair" / ".goal_state.lock"


def _default_goal_state(root_goal_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    info = dict(root_goal_info or {})
    task_end_s = _finite_float_or_none(info.get("task_end_reference_s"))
    stop_target_s = _finite_float_or_none(info.get("stop_after_reference_s"))
    if stop_target_s is None:
        stop_target_s = _finite_float_or_none(info.get("stop_target_s"))
    root_goal: dict[str, Any] = {
        "goal_id": "root",
        "immutable": True,
        "frozen_task_description": str(info.get("frozen_task_description") or ""),
        "first_principles_clause": str(info.get("first_principles_clause") or FIRST_PRINCIPLES_CLAUSE),
        "task_end_reference_s": task_end_s,
    }
    if stop_target_s is not None:
        root_goal["stop_after_reference_s"] = stop_target_s
        root_goal["stop_target_s"] = stop_target_s
    return {
        "schema": GOAL_STATE_SCHEMA,
        "task_id": str(info.get("task_id") or ""),
        "run_id": str(info.get("run_id") or ""),
        "head_revision": int(info.get("head_revision") or 0),
        "replay_event_seq": 0,
        "processed_event_ledger": [],
        "stop_target_s": stop_target_s,
        "stop_target_reached": False,
        "ready_for_finish": False,
        "finished": False,
        "root_goal": root_goal,
        "operational_goals": [],
        "solver_hypotheses": [],
        "harness_evidence": [],
        "execution_receipts": [],
        "physics_qualified_progress_s": float(info.get("physics_qualified_progress_s") or 0.0),
        "goal_evidence_progress": {
            "evidenced_goals": 0,
            "total_operational_goals": 0,
            "evidenced_goal_ids": [],
            "triad_verified_goals": 0,
            "triad_verified_goal_ids": [],
            "physical_covered_goals": 0,
            "all_goals_triad_verified": True,
        },
        "delivery_status": "in_progress",
        "hook_state": {
            "stop_reminders_by_state": {},
            "prefinish_review_prompted": False,
            "prefinish_review_state_key": None,
            "last_commit": None,
            "last_decision": None,
            "last_rewind": None,
            "last_batch": None,
            "recent_batches": [],
            "terminal_reached": False,
        },
        "updated_at_utc": _utc_now(),
    }


def _is_physical_evidence_entry(ev: Any) -> bool:
    if not isinstance(ev, Mapping) or ev.get("superseded"):
        return False
    if ev.get("committed") is False:
        return False
    kind = str(ev.get("evidence_kind") or "").strip()
    if kind in ("commit_dry_run", "show_visual", "show_compare_3way", "preaim_diff", "contact_diff"):
        return False
    trust = str(ev.get("source_trust") or "").strip()
    if trust not in _PHYSICAL_VERIFICATION_TRUSTS:
        return False
    grade = ev.get("evidence_grade")
    if grade is not None and str(grade).strip() != "authoritative_physical":
        return False
    return True


def _is_commit_evidence_entry(ev: Any) -> bool:
    if not _is_physical_evidence_entry(ev):
        return False
    kind = str(ev.get("evidence_kind") or "").strip()
    return kind in ("commit", "")


def _merge_intervals(intervals: Sequence[tuple[float, float]], *, tol: float = 1e-6) -> list[list[float]]:
    cleaned = sorted(
        (round(float(a), 6), round(float(b), 6))
        for a, b in intervals
        if math.isfinite(a) and math.isfinite(b) and b >= a - tol
    )
    if not cleaned:
        return []
    merged: list[list[float]] = [[cleaned[0][0], max(cleaned[0][0], cleaned[0][1])]]
    for a, b in cleaned[1:]:
        b_clamped = max(a, b)
        if a <= merged[-1][1] + tol:
            merged[-1][1] = round(max(merged[-1][1], b_clamped), 6)
        else:
            merged.append([a, b_clamped])
    return merged


def _intersect_interval(a0: float, a1: float, b0: float, b1: float) -> tuple[float, float] | None:
    lo = max(a0, b0)
    hi = min(a1, b1)
    if a1 > a0 + 1e-9 and b1 > b0 + 1e-9:
        if hi > lo + 1e-9:
            return (lo, hi)
        return None
    if hi >= lo - 1e-9:
        mid = round(0.5 * (lo + hi), 6)
        return (mid, mid)
    return None


def _intervals_cover_target(merged: Sequence[Sequence[float]], g0: float, g1: float, *, tol: float = 1e-6) -> bool:
    if not merged:
        return False
    if g1 <= g0 + 1e-9:
        return any(float(m[0]) - tol <= g0 <= float(m[1]) + tol for m in merged)
    covered_s = sum(max(0.0, float(m[1]) - float(m[0])) for m in merged)
    target_s = g1 - g0
    if covered_s + tol < target_s:
        return False
    return any(float(m[0]) <= g0 + tol and float(m[1]) >= g1 - tol for m in merged)


def _evidence_matches_commit(
    ev: Mapping[str, Any],
    commit_ev: Mapping[str, Any],
    receipt_links: Sequence[Mapping[str, Any]],
) -> bool:
    if not isinstance(ev, Mapping) or ev.get("superseded"):
        return False
    c_rev = commit_ev.get("head_revision")
    c_parent = commit_ev.get("parent_head_revision")
    c_cdig = str(commit_ev.get("compiled_digest") or "").strip()
    c_cid = str(commit_ev.get("candidate_id") or "").strip()
    c_bref = str(commit_ev.get("batch_ref") or "").strip()

    ev_cdig = str(ev.get("compiled_digest") or "").strip()
    ev_cid = str(ev.get("candidate_id") or "").strip()
    ev_bref = str(ev.get("batch_ref") or "").strip()

    if c_cdig and ev_cdig:
        if c_cdig != ev_cdig:
            return False
        if c_cid and ev_cid and c_cid != ev_cid:
            return False
    elif c_cid and ev_cid and c_cid == ev_cid:
        if c_bref and ev_bref and c_bref != ev_bref:
            return False
    else:
        return False

    ev_rev = ev.get("head_revision")
    ev_parent = ev.get("parent_head_revision")
    ev_linked = ev.get("linked_commit_head_revision")

    if ev_linked is not None and c_rev is not None and int(ev_linked) == int(c_rev):
        return True
    if ev_rev is not None and c_rev is not None and int(ev_rev) == int(c_rev):
        return True
    if c_parent is not None and ev_rev is not None and int(ev_rev) == int(c_parent):
        return True
    if c_parent is not None and ev_parent is not None and int(ev_parent) == int(c_parent):
        return True
    for r in receipt_links:
        if r.get("superseded"):
            continue
        if int(r.get("child_head_revision", -1)) != int(c_rev if c_rev is not None else -2):
            continue
        r_par = r.get("parent_head_revision")
        if r_par is not None and ev_rev is not None and int(ev_rev) == int(r_par):
            return True
    return False


def _normalize_show_columns(raw_cols: Any) -> list[str]:
    if raw_cols is None or isinstance(raw_cols, (str, bytes)):
        return []
    out: list[str] = []
    for c in raw_cols:
        tok = str(c).strip()
        if not tok:
            continue
        low = tok.lower()
        out.append("sim" if low in ("sim", "actual", "row", "candidate") else low)
    return out


def _show_times_aligned(times_s: Sequence[Any] | None, sampled_times_s: Sequence[Any] | None) -> bool:
    if sampled_times_s is None:
        return True
    s_vals = [_finite_float_or_none(t) for t in sampled_times_s]
    s_fin = [float(v) for v in s_vals if v is not None]
    if not s_fin:
        return False
    if not times_s:
        return True
    t_vals = [_finite_float_or_none(t) for t in times_s]
    t_fin = [float(v) for v in t_vals if v is not None]
    if not t_fin:
        return True
    return all(any(abs(sv - tv) <= 1e-4 for sv in s_fin) for tv in t_fin)


def _is_valid_3way_show_entry(ev: Mapping[str, Any]) -> bool:
    """Validate candidate-bound visual compare evidence (3-way under 3D mocap GT; RGB-vs-Sim under weak visual prior)."""
    if not isinstance(ev, Mapping) or ev.get("superseded"):
        return False
    if ev.get("evidence_kind") not in ("show_compare_3way", "show_visual") and ev.get("source_trust") != "visual_hypothesis":
        return False
    if ev.get("missing_times_s"):
        return False
    step_rng = ev.get("native_step_range")
    if not isinstance(step_rng, (list, tuple)) or len(step_rng) != 2:
        return False
    if not _show_times_aligned(ev.get("times_s"), ev.get("sampled_times_s")):
        return False
    cols = ev.get("columns") if ev.get("columns") is not None else ev.get("compare")
    norm_cols = _normalize_show_columns(cols)
    if len(norm_cols) != len(set(norm_cols)):
        return False
    # Weak visual prior (monocular RGB / RGB-D without 3D hand GT): Stage-3 hand panel is noisy & omitted;
    # strictly require complete Real RGB vs Candidate Sim comparison (optional 'top' / 'staged' allowed).
    if ev.get("hand_3d_gt_available") is False:
        if ev.get("is_rgb_sim_compare") is not True:
            return False
        if len(norm_cols) < 2 or not {"rgb", "sim"}.issubset(set(norm_cols)):
            return False
        return True
    if ev.get("is_three_way_compare") is not True:
        return False
    if ev.get("is_three_way_complete") is not True:
        return False
    if len(norm_cols) < 3 or not {"rgb", "staged", "sim"}.issubset(set(norm_cols)):
        return False
    return True


def _is_positive_preaim_diff_entry(ev: Mapping[str, Any]) -> bool:
    if not isinstance(ev, Mapping) or ev.get("superseded"):
        return False
    if ev.get("evidence_kind") not in ("preaim_diff", "contact_diff"):
        return False
    trust = str(ev.get("source_trust") or "").strip()
    if trust != "native_sim" or ev.get("evidence_grade") == "unmeasured":
        return False
    miss = ev.get("missing_count")
    extra = ev.get("unexpected_extra_count")
    if isinstance(miss, int) and not isinstance(miss, bool) and miss > 0:
        return False
    if isinstance(extra, int) and not isinstance(extra, bool) and extra > 0:
        return False
    est = ev.get("established_count")
    gap = ev.get("gap_satisfied_count")
    has_positive = (
        (isinstance(est, int) and not isinstance(est, bool) and est > 0)
        or (isinstance(gap, int) and not isinstance(gap, bool) and gap > 0)
    )
    if not has_positive:
        return False
    return ev.get("preaim_diff_ok") is True


def _evidence_covers_slice(
    ev: Mapping[str, Any],
    inter: tuple[float, float] | None,
    *,
    is_show: bool,
    tol_s: float = 1e-4,
) -> bool:
    """Require evidence timestamps / range to cover the committed goal slice ``inter``.

    For non-degenerate slices (``hi - lo > 2 * tol_s``), point samples use half-open
    ``(lo + tol_s, hi + tol_s]`` matching discrete simulation advancement ``(t_{k-1}, t_k]``.
    This guarantees a single sample on a shared boundary ``t = b`` between adjacent goals
    ``[a, b]`` and ``[b, c]`` can NEVER verify both goals at once, while still allowing a
    1-step terminal/fractional slice ``[t0, t1]`` verified at its post-step end ``t1``.
    """
    if inter is None:
        return True
    lo, hi = float(inter[0]), float(inter[1])
    if ev.get("time_scope_measured") is False:
        return False
    has_width = (hi - lo) > (2.0 * tol_s)

    def _pt_in_slice(pt: float) -> bool:
        if has_width:
            return (lo + tol_s) < pt <= (hi + tol_s)
        return (lo - tol_s) <= pt <= (hi + tol_s)

    raw_sampled = ev.get("sampled_times_s")
    if isinstance(raw_sampled, Sequence) and not isinstance(raw_sampled, (str, bytes)):
        pts = [v for v in (_finite_float_or_none(x) for x in raw_sampled) if v is not None]
        if pts:
            return any(_pt_in_slice(pt) for pt in pts)

    if is_show:
        raw_times = ev.get("times_s")
        if isinstance(raw_times, Sequence) and not isinstance(raw_times, (str, bytes)):
            pts = [v for v in (_finite_float_or_none(x) for x in raw_times) if v is not None]
            if pts:
                return any(_pt_in_slice(pt) for pt in pts)
        return False

    ev_tr = ev.get("reference_time_range")
    if isinstance(ev_tr, (list, tuple)) and len(ev_tr) == 2:
        d0 = _finite_float_or_none(ev_tr[0])
        d1 = _finite_float_or_none(ev_tr[1])
        if d0 is not None and d1 is not None:
            if d0 > d1:
                d0, d1 = d1, d0
            if has_width:
                if (d1 - d0) > tol_s:
                    return (min(d1, hi) - max(d0, lo)) > tol_s
                return _pt_in_slice(d0)
            return max(d0, lo) <= min(d1, hi) + tol_s
    return False


def _same_candidate_identity(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    a_cdig = str(a.get("compiled_digest") or "").strip()
    b_cdig = str(b.get("compiled_digest") or "").strip()
    a_cid = str(a.get("candidate_id") or "").strip()
    b_cid = str(b.get("candidate_id") or "").strip()
    if a_cdig and b_cdig:
        if a_cdig != b_cdig:
            return False
        if a_cid and b_cid and a_cid != b_cid:
            return False
        return True
    if a_cid and b_cid:
        return a_cid == b_cid
    return False


def _commit_contributes_to_goal(
    commit_ev: Mapping[str, Any],
    goal: Mapping[str, Any],
) -> tuple[bool, tuple[float, float] | None]:
    g_id = str(goal.get("goal_id") or "").strip()
    g_tr = goal.get("reference_time_range")
    has_range = isinstance(g_tr, (list, tuple)) and len(g_tr) == 2
    ev_tr = commit_ev.get("reference_time_range")
    if has_range:
        if not isinstance(ev_tr, (list, tuple)) or len(ev_tr) != 2:
            return False, None
        inter = _intersect_interval(float(g_tr[0]), float(g_tr[1]), float(ev_tr[0]), float(ev_tr[1]))
        if inter is None:
            return False, None
        return True, inter

    if str(commit_ev.get("goal_id") or "").strip() == g_id:
        return True, (float(ev_tr[0]), float(ev_tr[1])) if isinstance(ev_tr, (list, tuple)) and len(ev_tr) == 2 else None
    c_cid = str(commit_ev.get("candidate_id") or "").strip()
    c_cdig = str(commit_ev.get("compiled_digest") or "").strip()
    for lnk in goal.get("agent_links") or ():
        if not isinstance(lnk, Mapping):
            continue
        if (c_cid and str(lnk.get("candidate_id") or "").strip() == c_cid) or (
            c_cdig and str(lnk.get("compiled_digest") or "").strip() == c_cdig
        ):
            return True, (float(ev_tr[0]), float(ev_tr[1])) if isinstance(ev_tr, (list, tuple)) and len(ev_tr) == 2 else None
    return False, None


def _evaluate_goal_trackers(state: Mapping[str, Any], goal: dict[str, Any]) -> None:
    g_id = str(goal.get("goal_id") or "").strip()
    g_tr = goal.get("reference_time_range")
    has_range = isinstance(g_tr, (list, tuple)) and len(g_tr) == 2
    g0 = float(g_tr[0]) if has_range else 0.0
    g1 = float(g_tr[1]) if has_range else 0.0
    target_total_s = round(max(0.0, g1 - g0), 6) if has_range else None

    exp_cp = goal.get("expected_contact_plan_digest") or (
        goal.get("contact_plan").get("contact_plan_digest") if isinstance(goal.get("contact_plan"), Mapping) else None
    )
    exp_cp_s = str(exp_cp).strip() if exp_cp is not None and str(exp_cp).strip() else None

    ev_list = [e for e in (state.get("harness_evidence") or ()) if isinstance(e, Mapping) and not e.get("superseded")]
    receipts = [r for r in (state.get("execution_receipts") or ()) if isinstance(r, Mapping) and not r.get("superseded")]

    commits = [e for e in ev_list if _is_commit_evidence_entry(e)]
    shows = [
        e for e in ev_list
        if e.get("evidence_kind") in ("show_compare_3way", "show_visual") or e.get("source_trust") == "visual_hypothesis"
    ]
    diffs = [e for e in ev_list if e.get("evidence_kind") in ("preaim_diff", "contact_diff")]

    contrib_commits: list[tuple[Mapping[str, Any], tuple[float, float] | None]] = []
    seen_commit_keys: set[tuple[Any, ...]] = set()
    for c in commits:
        ckey = (
            c.get("head_revision"),
            str(c.get("candidate_id") or ""),
            str(c.get("compiled_digest") or ""),
            tuple(c.get("reference_time_range") or ()),
        )
        if ckey in seen_commit_keys:
            continue
        ok, inter = _commit_contributes_to_goal(c, goal)
        if ok:
            seen_commit_keys.add(ckey)
            contrib_commits.append((c, inter))

    raw_intervals = [inter for _, inter in contrib_commits if inter is not None]
    merged_cov = _merge_intervals(raw_intervals)
    covered_total_s = round(sum(max(0.0, float(m[1]) - float(m[0])) for m in merged_cov), 6)
    if has_range:
        if target_total_s is not None and target_total_s > 1e-9:
            cov_ratio = round(min(1.0, covered_total_s / target_total_s), 6)
        else:
            cov_ratio = 1.0 if _intervals_cover_target(merged_cov, g0, g1) else 0.0
        native_ok = _intervals_cover_target(merged_cov, g0, g1)
    else:
        cov_ratio = 1.0 if len(contrib_commits) > 0 else 0.0
        native_ok = len(contrib_commits) > 0

    if not merged_cov:
        goal["physics_covered_range_s"] = None
    elif len(merged_cov) == 1:
        goal["physics_covered_range_s"] = list(merged_cov[0])
    else:
        goal["physics_covered_range_s"] = [merged_cov[0][0], merged_cov[-1][1]] if covered_total_s > 0 else None
    goal["covered_intervals_s"] = merged_cov
    goal["covered_total_s"] = covered_total_s
    goal["target_total_s"] = target_total_s
    goal["coverage_ratio"] = cov_ratio

    show_intervals: list[tuple[float, float]] = []
    diff_intervals: list[tuple[float, float]] = []
    triad_intervals: list[tuple[float, float]] = []
    matched_revs: list[int] = []
    untimed_show_ok = False
    untimed_diff_ok = False
    untimed_triad_ok = False
    plan_mismatch = False
    saw_negative_diff = False
    saw_positive_diff = False
    saw_unmeasured_diff = False
    latest_diff_ev: Mapping[str, Any] | None = None
    latest_commit_ev: Mapping[str, Any] | None = None

    diff_order = {id(d): idx for idx, d in enumerate(diffs)}

    # [P1-C-01]: Negative preaim_diff on a candidate is NEVER erased by a later positive preaim_diff
    # on the SAME candidate; only a strictly new candidate on a later revision can supersede it.
    def _neg_diff_superseded(nd: Mapping[str, Any], pos_pool: Sequence[Mapping[str, Any]]) -> bool:
        nd_idx = diff_order.get(id(nd), -1)
        nd_rev = nd.get("head_revision")
        if nd_rev is None:
            return False
        nd_tr = nd.get("reference_time_range")
        nd_has_tr = isinstance(nd_tr, (list, tuple)) and len(nd_tr) == 2
        for pd in pos_pool:
            if _same_candidate_identity(nd, pd):
                continue
            pd_idx = diff_order.get(id(pd), -1)
            pd_rev = pd.get("head_revision")
            if pd_idx <= nd_idx or pd_rev is None or int(pd_rev) <= int(nd_rev):
                continue
            if nd_has_tr:
                pd_tr = pd.get("reference_time_range")
                if not (isinstance(pd_tr, (list, tuple)) and len(pd_tr) == 2):
                    continue
                if not (float(pd_tr[0]) <= float(nd_tr[0]) + 1e-6 and float(pd_tr[1]) >= float(nd_tr[1]) - 1e-6):
                    continue
            return True
        return False

    goal_pos_diffs_pool: list[Mapping[str, Any]] = []
    deferred_direct_neg_diffs: list[Mapping[str, Any]] = []

    unverified_revs: list[int] = []
    for c, inter in contrib_commits:
        latest_commit_ev = c
        c_rev = c.get("head_revision")
        if c_rev is not None:
            matched_revs.append(int(c_rev))
        c_cp = str(c.get("contact_plan_digest") or "").strip() or None
        c_shows = [
            s for s in shows
            if _evidence_matches_commit(s, c, receipts) and _evidence_covers_slice(s, inter, is_show=True)
        ]
        c_diffs = [
            d for d in diffs
            if _evidence_matches_commit(d, c, receipts) and _evidence_covers_slice(d, inter, is_show=False)
        ]

        def _neg_diff_applies_to_goal(d: Mapping[str, Any]) -> bool:
            d_cp = str(d.get("contact_plan_digest") or "").strip() or None
            plan_matches = (exp_cp_s is None) or (d_cp is None) or (d_cp == exp_cp_s)
            if not plan_matches:
                return False
            return (
                _evidence_covers_slice(d, inter, is_show=False)
                or d.get("time_scope_measured") is False
                or str(d.get("goal_id") or "").strip() == g_id
            )

        c_has_show = any(_is_valid_3way_show_entry(s) for s in c_shows)
        c_pos_diffs = [d for d in c_diffs if _is_positive_preaim_diff_entry(d)]
        c_neg_diffs = [d for d in c_diffs if not _is_positive_preaim_diff_entry(d) and _neg_diff_applies_to_goal(d)]

        same_cand_neg = [
            d for d in diffs
            if _same_candidate_identity(d, c)
            and not _is_positive_preaim_diff_entry(d)
            and _neg_diff_applies_to_goal(d)
        ]
        all_c_neg = c_neg_diffs + [d for d in same_cand_neg if d not in c_neg_diffs]
        c_active_neg_diffs = [nd for nd in all_c_neg if not _neg_diff_superseded(nd, c_pos_diffs)]

        if c_active_neg_diffs:
            for nd in c_active_neg_diffs:
                if str(nd.get("source_trust") or "") != "native_sim" or nd.get("evidence_grade") == "unmeasured":
                    saw_unmeasured_diff = True
                else:
                    saw_negative_diff = True
        if c_pos_diffs:
            saw_positive_diff = True
            goal_pos_diffs_pool.extend(c_pos_diffs)
        if c_diffs:
            latest_diff_ev = c_diffs[-1]

        c_plan_ok = True
        if exp_cp_s is not None:
            if c_cp is not None and c_cp != exp_cp_s:
                c_plan_ok = False
                plan_mismatch = True
            if c_pos_diffs:
                if not any(str(d.get("contact_plan_digest") or "").strip() == exp_cp_s for d in c_pos_diffs):
                    c_plan_ok = False
                    if any(d.get("contact_plan_digest") for d in c_pos_diffs):
                        plan_mismatch = True

        c_has_pos_diff = bool(c_pos_diffs) and not c_active_neg_diffs and c_plan_ok
        if not (c_has_show and c_has_pos_diff and c_plan_ok) and c.get("head_revision") is not None:
            unverified_revs.append(int(c["head_revision"]))
        if has_range and inter is not None:
            if c_has_show:
                show_intervals.append(inter)
            if c_has_pos_diff:
                diff_intervals.append(inter)
            if c_has_show and c_has_pos_diff and c_plan_ok:
                triad_intervals.append(inter)
        else:
            if c_has_show:
                untimed_show_ok = True
            if c_has_pos_diff:
                untimed_diff_ok = True
            if c_has_show and c_has_pos_diff and c_plan_ok:
                untimed_triad_ok = True

    direct_diffs = [d for d in diffs if str(d.get("goal_id") or "").strip() == g_id]
    for dd in direct_diffs:
        latest_diff_ev = dd
        dd_cp = str(dd.get("contact_plan_digest") or "").strip() or None
        if exp_cp_s is not None and dd_cp is not None and dd_cp != exp_cp_s:
            plan_mismatch = True
        if _is_positive_preaim_diff_entry(dd):
            saw_positive_diff = True
            goal_pos_diffs_pool.append(dd)
        else:
            deferred_direct_neg_diffs.append(dd)

    for dd in deferred_direct_neg_diffs:
        if _neg_diff_superseded(dd, goal_pos_diffs_pool):
            continue
        if str(dd.get("source_trust") or "") != "native_sim" or dd.get("evidence_grade") == "unmeasured":
            saw_unmeasured_diff = True
        else:
            saw_negative_diff = True

    if has_range:
        show_3way_ok = _intervals_cover_target(_merge_intervals(show_intervals), g0, g1)
        preaim_diff_ok = _intervals_cover_target(_merge_intervals(diff_intervals), g0, g1)
        triad_cov_ok = _intervals_cover_target(_merge_intervals(triad_intervals), g0, g1)
    else:
        show_3way_ok = untimed_show_ok
        preaim_diff_ok = untimed_diff_ok
        triad_cov_ok = untimed_triad_ok

    if saw_negative_diff:
        preaim_diff_ok = False
        triad_cov_ok = False

    tri_complete = bool(native_ok and show_3way_ok and preaim_diff_ok and triad_cov_ok and not plan_mismatch and not saw_negative_diff)
    missing_parts: list[str] = []
    if not native_ok:
        missing_parts.append("native_sim")
    if not show_3way_ok:
        missing_parts.append("show_3way")
    if not preaim_diff_ok:
        missing_parts.append("contact_diff")
    if plan_mismatch:
        missing_parts.append("contact_plan_alignment")

    goal["triad_native_ok"] = bool(native_ok)
    goal["triad_show_3way_ok"] = bool(show_3way_ok)
    goal["triad_contact_diff_ok"] = bool(preaim_diff_ok)
    goal["tri_evidence_complete"] = tri_complete
    goal["triad_missing_parts"] = list(missing_parts)
    goal["matched_commit_revisions"] = sorted(set(matched_revs))
    goal["unverified_commit_revisions"] = sorted(set(unverified_revs))

    if plan_mismatch or saw_negative_diff:
        pva = "divergent"
    elif preaim_diff_ok and saw_positive_diff:
        pva = "aligned"
    elif saw_unmeasured_diff or (len(contrib_commits) > 0 and not saw_positive_diff):
        pva = "unmeasured"
    else:
        pva = "pending"
    goal["plan_vs_actual_status"] = pva

    if goal.get("demo_fidelity_verdict") not in VALID_DEMO_FIDELITY_VERDICTS:
        goal["demo_fidelity_verdict"] = "pending_independent_review"

    actual_contact: dict[str, Any] = {
        "source_trust": str(latest_commit_ev.get("source_trust") or "unmeasured") if latest_commit_ev else "unmeasured",
        "latest_commit_revision": int(latest_commit_ev["head_revision"])
        if latest_commit_ev and latest_commit_ev.get("head_revision") is not None
        else None,
        "latest_contact_diff_artifact_id": str(latest_diff_ev.get("evidence_artifact_id") or "") if latest_diff_ev else None,
        "established_count": latest_diff_ev.get("established_count") if latest_diff_ev else None,
        "missing_count": latest_diff_ev.get("missing_count") if latest_diff_ev else None,
        "unexpected_extra_count": latest_diff_ev.get("unexpected_extra_count") if latest_diff_ev else None,
        "diff_passed": latest_diff_ev.get("diff_passed") if latest_diff_ev else None,
    }
    if latest_commit_ev and isinstance(latest_commit_ev.get("physical_facts"), Mapping):
        pf = latest_commit_ev["physical_facts"]
        dyn = pf.get("dynamics_summary") if isinstance(pf.get("dynamics_summary"), Mapping) else None
        if dyn is not None:
            actual_contact["contact_persistence_summary"] = copy.deepcopy(dyn.get("contact_persistence_summary"))
            actual_contact["load_summary"] = copy.deepcopy(dyn.get("load_summary"))
    goal["actual_contact"] = actual_contact

    cur_status = str(goal.get("status") or "pending").strip()
    if cur_status in ("superseded", "unresolved"):
        return
    if tri_complete:
        goal["status"] = "verified"
    elif cur_status == "verified":
        goal["status"] = "in_progress" if (covered_total_s > 0.0 or len(contrib_commits) > 0) else "pending"
    elif cur_status == "pending" and (covered_total_s > 0.0 or len(contrib_commits) > 0):
        goal["status"] = "in_progress"


def _recompute_progress_and_status(state: dict[str, Any]) -> None:
    op_goals = state.get("operational_goals") or []
    active_op_goals = [g for g in op_goals if isinstance(g, dict) and g.get("status") != "superseded"]
    for g in active_op_goals:
        _evaluate_goal_trackers(state, g)

    verified_ids = [
        str(g["goal_id"])
        for g in active_op_goals
        if g.get("status") == "verified" and g.get("tri_evidence_complete") is True
    ]
    physical_covered_ids = [
        str(g["goal_id"])
        for g in active_op_goals
        if (g.get("covered_total_s") or 0.0) > 0.0 or (g.get("triad_native_ok") is True)
    ]
    has_unresolved = any(g.get("status") == "unresolved" for g in active_op_goals)
    all_triad_verified = bool((not has_unresolved) and len(verified_ids) == len(active_op_goals))
    state["goal_evidence_progress"] = {
        "evidenced_goals": len(verified_ids),
        "total_operational_goals": len(active_op_goals),
        "evidenced_goal_ids": verified_ids,
        "triad_verified_goals": len(verified_ids),
        "triad_verified_goal_ids": verified_ids,
        "physical_covered_goals": len(physical_covered_ids),
        "all_goals_triad_verified": all_triad_verified,
    }

    hs = state.setdefault("hook_state", {})
    prog_s = float(_finite_float_or_none(state.get("physics_qualified_progress_s")) or 0.0)
    root_goal = state.get("root_goal") or {}
    task_end_s = _finite_float_or_none(root_goal.get("task_end_reference_s"))
    stop_target_s = _finite_float_or_none(root_goal.get("stop_after_reference_s"))
    if stop_target_s is None:
        stop_target_s = _finite_float_or_none(root_goal.get("stop_target_s"))
    state["stop_target_s"] = stop_target_s

    last_commit = hs.get("last_commit") if isinstance(hs.get("last_commit"), Mapping) else None
    last_commit_end_ref_s = prog_s
    if last_commit and last_commit.get("committed") is not False:
        lc_rng = last_commit.get("reference_time_range")
        if isinstance(lc_rng, (list, tuple)) and len(lc_rng) == 2:
            lc_end = _finite_float_or_none(lc_rng[1])
            if lc_end is not None:
                last_commit_end_ref_s = max(prog_s, lc_end)

    stop_reached = bool(stop_target_s is not None and last_commit_end_ref_s >= stop_target_s - REFERENCE_TIME_EPS_S)
    ready_fin = bool(task_end_s is not None and prog_s >= task_end_s - REFERENCE_TIME_EPS_S and all_triad_verified)
    finished = bool(hs.get("terminal_reached"))

    state["stop_target_reached"] = stop_reached
    state["ready_for_finish"] = ready_fin
    state["finished"] = finished

    if finished:
        state["delivery_status"] = "finished"
    elif ready_fin:
        state["delivery_status"] = "ready_for_finish"
    elif stop_reached:
        state["delivery_status"] = "stop_target_reached"
    else:
        state["delivery_status"] = "in_progress"


def _ensure_root_goal_metadata(state: dict[str, Any], root_goal_info: Mapping[str, Any] | None) -> None:
    if not isinstance(root_goal_info, Mapping):
        return
    # Older ledgers rounded progress to microseconds. Recover only from the same committed
    # decision, never by copying the goal's target time or a different rewind branch.
    decision_id = root_goal_info.get("head_decision_id")
    head_s = _finite_float_or_none(root_goal_info.get("head_reference_s"))
    last = (state.get("hook_state") or {}).get("last_commit")
    if (decision_id and head_s is not None and isinstance(last, Mapping)
            and last.get("committed") is True and last.get("decision_receipt_artifact_id") == decision_id
            and state.get("head_revision") == root_goal_info.get("head_revision")
            and state.get("physics_qualified_progress_s") == round(head_s, 6)):
        state["physics_qualified_progress_s"] = head_s
    if not state.get("task_id") and root_goal_info.get("task_id"):
        state["task_id"] = str(root_goal_info["task_id"])
    if not state.get("run_id") and root_goal_info.get("run_id"):
        state["run_id"] = str(root_goal_info["run_id"])
    rg = state.setdefault("root_goal", {})
    rg["goal_id"] = "root"
    rg["immutable"] = True
    if not rg.get("frozen_task_description") and root_goal_info.get("frozen_task_description"):
        rg["frozen_task_description"] = str(root_goal_info["frozen_task_description"])
    if not rg.get("first_principles_clause"):
        rg["first_principles_clause"] = str(root_goal_info.get("first_principles_clause") or FIRST_PRINCIPLES_CLAUSE)
    if root_goal_info.get("task_end_reference_s") is not None:
        info_te = _finite_float_or_none(root_goal_info.get("task_end_reference_s"))
        if info_te is not None:
            cur_te = _finite_float_or_none(rg.get("task_end_reference_s"))
            if cur_te is None:
                rg["task_end_reference_s"] = info_te
            elif abs(cur_te - info_te) > 1e-6:
                raise ValueError(
                    f"Conflicting root_goal.task_end_reference_s: stored={cur_te:.6f}s != authoritative={info_te:.6f}s"
                )
            elif cur_te != info_te and cur_te in (round(info_te, 6), float(f"{info_te:.6f}")):
                # Legacy ledgers rounded task_end_reference_s to 6 decimals; upgrade to authoritative float64.
                rg["task_end_reference_s"] = info_te
    if root_goal_info.get("task_end_source") and not rg.get("task_end_source"):
        rg["task_end_source"] = str(root_goal_info["task_end_source"])
    stop_val = _finite_float_or_none(root_goal_info.get("stop_after_reference_s"))
    if stop_val is None:
        stop_val = _finite_float_or_none(root_goal_info.get("stop_target_s"))
    if rg.get("stop_after_reference_s") is None and stop_val is not None:
        rg["stop_after_reference_s"] = stop_val
        rg["stop_target_s"] = stop_val
    elif rg.get("stop_after_reference_s") is not None and rg.get("stop_target_s") is None:
        rg["stop_target_s"] = _finite_float_or_none(rg.get("stop_after_reference_s"))


def _write_json_atomic_fsync(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _ensure_state_defaults(doc: dict[str, Any], root_goal_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    doc.setdefault("replay_event_seq", 0)
    doc.setdefault("processed_event_ledger", [])
    doc.setdefault("operational_goals", [])
    doc.setdefault("solver_hypotheses", [])
    doc.setdefault("harness_evidence", [])
    doc.setdefault("execution_receipts", [])
    hs = doc.setdefault("hook_state", {})
    hs.setdefault("stop_reminders_by_state", {})
    hs.setdefault("prefinish_review_prompted", False)
    hs.setdefault("prefinish_review_state_key", None)
    hs.setdefault("last_commit", None)
    hs.setdefault("last_decision", None)
    hs.setdefault("last_rewind", None)
    hs.setdefault("last_batch", None)
    hs.setdefault("recent_batches", [])
    hs.setdefault("terminal_reached", False)
    _ensure_root_goal_metadata(doc, root_goal_info)
    _recompute_progress_and_status(doc)
    return doc


def _read_disk_unlocked(path: Path, root_goal_info: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw_txt = path.read_text(encoding="utf-8")
    doc = json.loads(raw_txt)
    if not isinstance(doc, dict) or doc.get("schema") != GOAL_STATE_SCHEMA:
        raise ValueError(f"Invalid GOAL_STATE schema in {path}")
    return _ensure_state_defaults(doc, root_goal_info)


def _check_and_record_replay_event(
    state: dict[str, Any],
    *,
    action: str,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> bool:
    ledger = state.setdefault("processed_event_ledger", [])
    eid_s = str(event_id).strip() if event_id is not None and str(event_id).strip() else None
    seq_i = int(replay_event_seq) if replay_event_seq is not None and not isinstance(replay_event_seq, bool) else None
    if seq_i is not None and seq_i < 0:
        raise ValueError(f"replay_event_seq must be non-negative, got {replay_event_seq!r}")

    for item in ledger:
        if not isinstance(item, Mapping):
            continue
        if eid_s is not None and item.get("event_id") == eid_s:
            return True
        if seq_i is not None and item.get("replay_event_seq") == seq_i and item.get("action") == action:
            return True

    cur_seq = int(state.get("replay_event_seq") or 0)
    next_seq = max(cur_seq + 1, seq_i if seq_i is not None else cur_seq + 1)
    state["replay_event_seq"] = next_seq
    ledger.append({
        "event_id": eid_s,
        "replay_event_seq": next_seq,
        "action": action,
        "recorded_at_utc": _utc_now(),
    })
    if len(ledger) > _MAX_PROCESSED_EVENTS:
        del ledger[:-_MAX_PROCESSED_EVENTS]
    return False


def _mutate_goal_state(
    run_root: Path | str | None,
    mutator: Any,
    *,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    action: str = "mutate",
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> tuple[dict[str, Any], Any]:
    def _apply(cur: dict[str, Any]) -> Any:
        if replay_event_seq is not None or event_id is not None:
            already = _check_and_record_replay_event(
                cur, action=action, replay_event_seq=replay_event_seq, event_id=event_id,
            )
            if already:
                return {"idempotent_replay": True}
        else:
            cur["replay_event_seq"] = int(cur.get("replay_event_seq") or 0) + 1
        return mutator(cur)

    if run_root is None:
        with _MEM_LOCK:
            store = memory_store if memory_store is not None else {}
            cur = store.get("goal_state")
            if not isinstance(cur, dict) or cur.get("schema") != GOAL_STATE_SCHEMA:
                cur = _default_goal_state(root_goal_info)
            else:
                cur = copy.deepcopy(cur)
                _ensure_state_defaults(cur, root_goal_info)
            out_extra = _apply(cur)
            cur["updated_at_utc"] = _utc_now()
            _recompute_progress_and_status(cur)
            if memory_store is not None:
                memory_store["goal_state"] = copy.deepcopy(cur)
            return cur, out_extra

    path = goal_state_path(run_root)
    lock_path = _goal_lock_path(run_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            cur = _read_disk_unlocked(path, root_goal_info)
            if cur is None:
                cur = _default_goal_state(root_goal_info)
            out_extra = _apply(cur)
            cur["updated_at_utc"] = _utc_now()
            _recompute_progress_and_status(cur)
            _write_json_atomic_fsync(path, cur)
            return cur, out_extra
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def load_goal_state(
    run_root: Path | str | None,
    *,
    init_if_missing: bool = False,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if run_root is None:
        with _MEM_LOCK:
            cur = (memory_store or {}).get("goal_state") if isinstance(memory_store, dict) else None
            if isinstance(cur, dict) and cur.get("schema") == GOAL_STATE_SCHEMA:
                out = copy.deepcopy(cur)
                _ensure_state_defaults(out, root_goal_info)
                return out
            if not init_if_missing:
                return None
            out = _default_goal_state(root_goal_info)
            _recompute_progress_and_status(out)
            if isinstance(memory_store, dict):
                memory_store["goal_state"] = copy.deepcopy(out)
            return out

    path = goal_state_path(run_root)
    if not path.is_file():
        if not init_if_missing:
            return None
        state, _ = _mutate_goal_state(run_root, lambda _s: None, root_goal_info=root_goal_info, action="init")
        return state
    lock_path = _goal_lock_path(run_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            return _read_disk_unlocked(path, root_goal_info)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _active_digest_sets(state: Mapping[str, Any]) -> tuple[set[str], set[str], set[str], set[str]]:
    visual_digests: set[str] = set()
    preaim_digests: set[str] = set()
    pos_preaim_digests: set[str] = set()
    neg_preaim_digests: set[str] = set()
    for ev in state.get("harness_evidence") or ():
        if not isinstance(ev, Mapping) or ev.get("superseded"):
            continue
        cdig = str(ev.get("compiled_digest") or "").strip()
        if not cdig:
            continue
        if ev.get("source_trust") == "visual_hypothesis" or ev.get("evidence_kind") in ("show_compare_3way", "show_visual"):
            if _is_valid_3way_show_entry(ev):
                visual_digests.add(cdig)
        if ev.get("evidence_kind") in ("preaim_diff", "contact_diff"):
            preaim_digests.add(cdig)
            if _is_positive_preaim_diff_entry(ev):
                pos_preaim_digests.add(cdig)
            else:
                neg_preaim_digests.add(cdig)
    # [P1-C-01] Same-candidate negative diff cannot be hidden by a later positive diff in digest set
    pos_preaim_digests -= neg_preaim_digests
    return visual_digests, preaim_digests, pos_preaim_digests, neg_preaim_digests


def _compact_commit_pointer(rec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(rec, Mapping):
        return None
    out = {}
    for k in (
        "decision_kind",
        "committed",
        "head_revision",
        "parent_head_revision",
        "from_head_revision",
        "candidate_id",
        "compiled_digest",
        "batch_ref",
        "contact_plan_digest",
        "reference_time_range",
        "native_step_range",
        "decision_receipt_artifact_id",
        "timestamp_utc",
    ):
        if k in rec and rec[k] is not None:
            out[k] = copy.deepcopy(rec[k])
    return out


def _compact_batch_card(batch: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(batch, Mapping):
        return None
    compact_cands: list[dict[str, Any]] = []
    for c in (batch.get("candidates") or ())[:16]:
        if not isinstance(c, Mapping):
            continue
        compact_cands.append({
            k: copy.deepcopy(c[k])
            for k in (
                "candidate_id",
                "candidate_handle",
                "compiled_digest",
                "new_grasp_phase_detected",
                "new_grasp_phase_review_pending",
                "has_3way_show_evidence",
                "has_preaim_diff_evidence",
                "has_negative_preaim_diff",
            )
            if k in c
        })
    return {
        "batch_ref": str(batch.get("batch_ref") or ""),
        "head_revision": int(batch.get("head_revision") or 0),
        "start_state_digest": str(batch.get("start_state_digest") or ""),
        "backend": str(batch.get("backend") or "native"),
        "candidates": compact_cands,
        "superseded": bool(batch.get("superseded", False)),
    }


def compact_goal_state_summary(
    state: Mapping[str, Any] | None,
    *,
    head_prefixes: Sequence[Mapping[str, Any]] | None = None,
    dt_s: float | None = None,
) -> dict[str, Any] | None:
    """Phase 0A P0-1 compact goal_state summary (< 15 KB target for commit receipts & tool responses)."""
    if not isinstance(state, Mapping) or state.get("schema") != GOAL_STATE_SCHEMA:
        return None
    ev_list = list(state.get("harness_evidence") or ())
    active_ev = [e for e in ev_list if isinstance(e, Mapping) and not e.get("superseded")]
    counter_count = sum(1 for e in active_ev if e.get("is_counterexample"))
    receipts = [r for r in (state.get("execution_receipts") or ()) if isinstance(r, Mapping) and not r.get("superseded")]
    visual_digests, preaim_digests, pos_preaim_digests, neg_preaim_digests = _active_digest_sets(state)

    raw_hs = state.get("hook_state") or {}
    last_commit_c = _compact_commit_pointer(raw_hs.get("last_commit"))
    last_decision_c = _compact_commit_pointer(raw_hs.get("last_decision"))
    if last_decision_c is not None and last_commit_c is not None and last_decision_c == last_commit_c:
        last_decision_c = None

    compact_hs: dict[str, Any] = {
        "stop_reminders_by_state": copy.deepcopy(raw_hs.get("stop_reminders_by_state") or {}),
        "prefinish_review_prompted": bool(raw_hs.get("prefinish_review_prompted", False)),
        "prefinish_review_state_key": raw_hs.get("prefinish_review_state_key"),
        "last_commit": last_commit_c,
        "last_rewind": copy.deepcopy(raw_hs.get("last_rewind")),
        "last_batch": _compact_batch_card(raw_hs.get("last_batch")),
        "terminal_reached": bool(raw_hs.get("terminal_reached", False)),
    }
    if last_decision_c is not None:
        compact_hs["last_decision"] = last_decision_c

    compact_goals: list[dict[str, Any]] = []
    for g in state.get("operational_goals") or ():
        if not isinstance(g, Mapping) or g.get("status") == "superseded":
            continue
        compact_goals.append({
            "goal_id": g.get("goal_id"),
            "title": g.get("title"),
            "reference_time_range": copy.deepcopy(g.get("reference_time_range")),
            "status": g.get("status"),
            "demonstration_intent": copy.deepcopy(g.get("demonstration_intent")),
            "contact_plan": copy.deepcopy(g.get("contact_plan")),
            "actual_contact": copy.deepcopy(g.get("actual_contact")),
            "physics_covered_range_s": copy.deepcopy(g.get("physics_covered_range_s")),
            "coverage_ratio": g.get("coverage_ratio"),
            "tri_evidence_complete": bool(g.get("tri_evidence_complete", False)),
            "triad_native_ok": bool(g.get("triad_native_ok", False)),
            "triad_show_3way_ok": bool(g.get("triad_show_3way_ok", False)),
            "triad_contact_diff_ok": bool(g.get("triad_contact_diff_ok", False)),
            "triad_missing_parts": list(g.get("triad_missing_parts") or ()),
            "plan_vs_actual_status": g.get("plan_vs_actual_status"),
            "demo_fidelity_verdict": g.get("demo_fidelity_verdict", "pending_independent_review"),
        })

    latest_receipt_ptr = None
    if receipts:
        lr = receipts[-1]
        latest_receipt_ptr = {
            "parent_head_revision": lr.get("parent_head_revision"),
            "child_head_revision": lr.get("child_head_revision"),
            "candidate_id": lr.get("candidate_id"),
            "evidence_artifact_id": lr.get("evidence_artifact_id"),
            "decision_receipt_artifact_id": lr.get("decision_receipt_artifact_id"),
        }

    from .actionable_summary import format_actionable_progress_summary

    rg_map = state.get("root_goal") if isinstance(state.get("root_goal"), Mapping) else {}
    eff_prefixes: Sequence[Mapping[str, Any]]
    if head_prefixes is not None:
        eff_prefixes = head_prefixes
    else:
        eff_prefixes = [
            ev
            for ev in (state.get("harness_evidence") or ())
            if isinstance(ev, Mapping)
            and ev.get("evidence_kind") == "commit"
            and ev.get("superseded") is not True
        ]
    raw_active_goals = [
        g
        for g in (state.get("operational_goals") or ())
        if isinstance(g, Mapping) and g.get("status") != "superseded"
    ]
    actionable_line = format_actionable_progress_summary(
        progress_s=float(state.get("physics_qualified_progress_s") or 0.0),
        task_end_s=_finite_float_or_none(rg_map.get("task_end_reference_s")),
        dt_s=dt_s,
        active_goals=raw_active_goals,
        head_prefixes=eff_prefixes,
        ready=bool(state.get("ready_for_finish", False)),
    )
    out: dict[str, Any] = {
        "schema": GOAL_STATE_SCHEMA,
        "task_id": str(state.get("task_id") or ""),
        "run_id": str(state.get("run_id") or ""),
        "head_revision": int(state.get("head_revision") or 0),
        "replay_event_seq": int(state.get("replay_event_seq") or 0),
        "stop_target_s": state.get("stop_target_s"),
        "stop_target_reached": bool(state.get("stop_target_reached", False)),
        "ready_for_finish": bool(state.get("ready_for_finish", False)),
        "finished": bool(state.get("finished", False)),
        "actionable_summary": actionable_line,
        "root_goal": copy.deepcopy(state.get("root_goal") or {}),
        "operational_goals": compact_goals,
        "solver_hypotheses": copy.deepcopy(list(state.get("solver_hypotheses") or ())),
        "harness_evidence_total": len(ev_list),
        "harness_evidence_active_count": len(active_ev),
        "harness_evidence_superseded_count": len(ev_list) - len(active_ev),
        "counterexample_evidence_count": counter_count,
        "execution_receipts_count": len(receipts),
        "latest_execution_receipt": latest_receipt_ptr,
        "visual_evidence_digests": sorted(visual_digests)[-32:],
        "preaim_diff_digests": sorted(preaim_digests)[-32:],
        "positive_preaim_diff_digests": sorted(pos_preaim_digests)[-32:],
        "negative_preaim_diff_digests": sorted(neg_preaim_digests)[-32:],
        "physics_qualified_progress_s": float(state.get("physics_qualified_progress_s") or 0.0),
        "goal_evidence_progress": copy.deepcopy(state.get("goal_evidence_progress") or {}),
        "delivery_status": str(state.get("delivery_status") or "in_progress"),
        "hook_state": compact_hs,
        "updated_at_utc": str(state.get("updated_at_utc") or ""),
    }
    lc_full = raw_hs.get("last_commit")
    if isinstance(lc_full, Mapping) and lc_full.get("committed") is not False:
        lc_pf = lc_full.get("physical_facts")
        if isinstance(lc_pf, Mapping) and isinstance(lc_pf.get("dynamics_summary"), Mapping):
            out["committed_dynamics_summary"] = copy.deepcopy(dict(lc_pf["dynamics_summary"]))
    return out
