"""Harness-only authoritative evidence writers (never exposed to Solver ctx.goal)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

from .goal_store import (
    _MAX_RECENT_BATCHES,
    _active_digest_sets,
    _commit_contributes_to_goal,
    _evaluate_goal_trackers,
    _is_commit_evidence_entry,
    _is_valid_3way_show_entry,
    _mutate_goal_state,
    _normalize_show_columns,
    _show_times_aligned,
    compact_goal_state_summary,
)
from .goal_validation import (
    VALID_DEMO_FIDELITY_VERDICTS,
    _finite_float_or_none,
    _normalize_step_range,
    _normalize_time_range,
    _normalize_visual_refs,
    _recompute_contact_plan_digest,
    _utc_now,
    _validate_harness_evidence_entry,
)
from .verifier import VerifierVerdict, verdict_to_demo_fidelity_verdict


def record_independent_demo_review(
    run_root: Path | str | None,
    *,
    goal_id: str,
    verdict: str | VerifierVerdict,
    reviewer_id: str,
    evidence_refs: Sequence[Any] = (),
    notes: str | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Record an independent visual/human review verdict (never callable via Solver ctx.goal)."""
    gid = str(goal_id or "").strip()
    if not gid:
        raise ValueError("goal_id must be a non-empty string")
    if isinstance(verdict, VerifierVerdict):
        v_norm = verdict_to_demo_fidelity_verdict(verdict)
        if not evidence_refs:
            evidence_refs = [ref for f in verdict.findings for ref in f.evidence_refs]
    else:
        v_norm = str(verdict or "").strip()
    if v_norm not in VALID_DEMO_FIDELITY_VERDICTS:
        raise ValueError(f"Invalid demo_fidelity_verdict={v_norm!r}")
    rev_id = str(reviewer_id or "").strip()
    if not rev_id:
        raise ValueError("reviewer_id must be a non-empty string")

    def _mutate(state: dict[str, Any]) -> None:
        target = next((g for g in state["operational_goals"] if g.get("goal_id") == gid), None)
        if target is None:
            raise KeyError(f"Unknown operational goal_id={gid!r}")
        target["demo_fidelity_verdict"] = v_norm
        target["demo_fidelity_review"] = {
            "reviewer_id": rev_id,
            "verdict": v_norm,
            "evidence_refs": _normalize_visual_refs(evidence_refs),
            "notes": str(notes).strip() if notes else None,
            "reviewed_at_utc": _utc_now(),
        }
        target["updated_at_utc"] = _utc_now()

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_independent_demo_review",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def record_harness_evidence(
    run_root: Path | str | None,
    entry: Mapping[str, Any],
    *,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    validated = _validate_harness_evidence_entry(entry)

    def _mutate(state: dict[str, Any]) -> None:
        state["harness_evidence"].append(validated)

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_harness_evidence",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def record_show_visual_evidence(
    run_root: Path | str | None,
    *,
    candidate_id: str,
    compiled_digest: str,
    artifact_id: str = "",
    path: str | None = None,
    views: Sequence[str] = (),
    times_s: Sequence[float] = (),
    compare: Sequence[str] | bool | None = None,
    columns: Sequence[str] | None = None,
    sampled_times_s: Sequence[float] | None = None,
    missing_times_s: Sequence[Any] | None = None,
    camera_fallback: bool | None = None,
    is_three_way_complete: bool | None = None,
    hand_3d_gt_available: bool = True,
    goal_id: str | None = None,
    contact_plan_digest: str | None = None,
    head_revision: int = 0,
    parent_head_revision: int | None = None,
    start_state_digest: str = "",
    batch_ref: str = "",
    native_step_range: Sequence[int] | None = None,
    reference_time_range: Sequence[float] | None = None,
    source_trust: str = "visual_hypothesis",
    observation_source: str | None = None,
    evidence_grade: str | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    cdig = str(compiled_digest or "").strip()
    if not cdig:
        raise ValueError("record_show_visual_evidence requires non-empty compiled_digest")
    t_vals = [float(t) for t in times_s if _finite_float_or_none(t) is not None]
    s_vals_explicit = (
        [float(t) for t in sampled_times_s if _finite_float_or_none(t) is not None]
        if sampled_times_s is not None
        else None
    )
    s_vals = list(s_vals_explicit) if s_vals_explicit is not None else list(t_vals)
    if reference_time_range is not None:
        r_range = _normalize_time_range(reference_time_range)
    elif s_vals:
        r_range = [round(min(s_vals), 6), round(max(s_vals), 6)]
    elif t_vals:
        r_range = [round(min(t_vals), 6), round(max(t_vals), 6)]
    else:
        r_range = [0.0, 0.0]

    step_rng = _normalize_step_range(native_step_range)

    cols_list: list[str] = []
    if columns is not None and not isinstance(columns, (str, bytes)):
        cols_list = [str(c).strip() for c in columns if str(c).strip()]
    if compare is not None and not isinstance(compare, (bool, str, bytes)):
        cmp_list = [str(c).strip() for c in compare if str(c).strip()]
    else:
        cmp_list = list(cols_list)

    eff_cols = cols_list if cols_list else cmp_list
    norm_cols = _normalize_show_columns(eff_cols)
    cols_ok = (
        len(norm_cols) >= 3
        and len(norm_cols) == len(set(norm_cols))
        and {"rgb", "staged", "sim"}.issubset(set(norm_cols))
    )
    cols_rgb_sim_ok = (
        len(norm_cols) >= 2
        and len(norm_cols) == len(set(norm_cols))
        and {"rgb", "sim"}.issubset(set(norm_cols))
    )
    missing_list = [
        copy.deepcopy(dict(m)) if isinstance(m, Mapping) else m
        for m in (missing_times_s or ())
        if m is not None
    ]
    no_missing = len(missing_list) == 0
    times_aligned = _show_times_aligned(t_vals, s_vals_explicit)
    complete_flag_ok = is_three_way_complete is not False
    compare_requested = True if isinstance(compare, bool) and compare else bool(eff_cols)
    is_three_way = bool(
        compare_requested and cols_ok and (step_rng is not None) and no_missing and times_aligned and complete_flag_ok
    )
    is_rgb_sim = bool(
        compare_requested and cols_rgb_sim_ok and (step_rng is not None) and no_missing and times_aligned
    )

    par_rev = int(parent_head_revision) if parent_head_revision is not None else int(head_revision or 0)
    entry: dict[str, Any] = {
        "goal_id": str(goal_id).strip() if (goal_id and str(goal_id).strip()) else "visual_review",
        "contact_plan_digest": str(contact_plan_digest).strip() if contact_plan_digest and str(contact_plan_digest).strip() else None,
        "head_revision": int(head_revision or 0),
        "parent_head_revision": par_rev,
        "start_state_digest": str(start_state_digest or ""),
        "batch_ref": str(batch_ref or ""),
        "candidate_id": str(candidate_id or ""),
        "compiled_digest": cdig,
        "native_step_range": step_rng,
        "reference_time_range": r_range,
        "evidence_artifact_id": str(artifact_id or ""),
        "source_trust": str(source_trust or "visual_hypothesis"),
        "observation_source": observation_source,
        "evidence_grade": evidence_grade,
        "evidence_kind": "show_compare_3way" if is_three_way else "show_visual",
        "is_three_way_compare": is_three_way,
        "is_three_way_complete": bool(is_three_way_complete) if is_three_way_complete is not None else is_three_way,
        "is_rgb_sim_compare": is_rgb_sim,
        "hand_3d_gt_available": bool(hand_3d_gt_available),
        "views": [str(v) for v in views],
        "compare": cmp_list or None,
        "columns": cols_list or cmp_list or None,
        "sampled_times_s": [round(t, 4) for t in s_vals],
        "missing_times_s": missing_list if missing_times_s is not None else None,
        "camera_fallback": bool(camera_fallback) if camera_fallback is not None else None,
        "path": str(path) if path else None,
        "times_s": [round(t, 4) for t in t_vals],
    }
    validated = _validate_harness_evidence_entry(entry)
    valid_show_3way = _is_valid_3way_show_entry(validated)

    def _mutate(state: dict[str, Any]) -> None:
        state["harness_evidence"].append(validated)
        hs = state.get("hook_state") or {}
        batches_to_update = []
        if isinstance(hs.get("last_batch"), dict):
            batches_to_update.append(hs["last_batch"])
        for rb in hs.get("recent_batches") or ():
            if isinstance(rb, dict) and rb is not hs.get("last_batch"):
                batches_to_update.append(rb)
        if valid_show_3way:
            for bdoc in batches_to_update:
                for crow in bdoc.get("candidates") or ():
                    if isinstance(crow, dict) and str(crow.get("compiled_digest") or "") == cdig:
                        crow["has_3way_show_evidence"] = True
                        crow["new_grasp_phase_review_pending"] = False

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_show_visual_evidence",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def record_preaim_diff_evidence(
    run_root: Path | str | None,
    *,
    candidate_id: str,
    compiled_digest: str,
    contact_plan: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    contact_plan_digest: str | None = None,
    artifact_id: str = "",
    goal_id: str | None = None,
    head_revision: int = 0,
    parent_head_revision: int | None = None,
    start_state_digest: str = "",
    batch_ref: str = "",
    native_step_range: Sequence[int] | None = None,
    reference_time_range: Sequence[float] | None = None,
    sampled_times_s: Sequence[float] | None = None,
    source_trust: str = "kinematic_forecast",
    contact_diff_source_channel: str | None = None,
    observation_source: str | None = None,
    evidence_grade: str | None = None,
    established_count: int | None = None,
    loaded_established_count: int | None = None,
    missing_count: int | None = None,
    unexpected_extra_count: int | None = None,
    near_approach_count: int | None = None,
    gap_satisfied_count: int | None = None,
    diff_passed: bool | None = None,
    diff_digest: str | None = None,
    diff_summary: Mapping[str, Any] | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    cdig = str(compiled_digest or "").strip()
    if not cdig:
        raise ValueError("record_preaim_diff_evidence requires non-empty compiled_digest")

    eff_cp_digest = (
        str(contact_plan_digest).strip() if contact_plan_digest is not None and str(contact_plan_digest).strip() else None
    )
    if contact_plan is not None:
        recomputed_cp_digest = _recompute_contact_plan_digest(contact_plan)
        if eff_cp_digest is not None and recomputed_cp_digest is not None and eff_cp_digest != recomputed_cp_digest:
            raise ValueError(
                f"contact_plan_digest mismatch in record_preaim_diff_evidence: "
                f"explicit={eff_cp_digest!r} != recomputed={recomputed_cp_digest!r}"
            )
        if eff_cp_digest is None:
            eff_cp_digest = recomputed_cp_digest

    s_vals = (
        [round(float(t), 6) for t in sampled_times_s if _finite_float_or_none(t) is not None]
        if sampled_times_s is not None
        else None
    )
    if reference_time_range is not None:
        r_range = _normalize_time_range(reference_time_range)
        time_scope_measured = True
    elif s_vals:
        r_range = [round(min(s_vals), 6), round(max(s_vals), 6)]
        time_scope_measured = True
    else:
        r_range = [0.0, 0.0]
        time_scope_measured = False
    step_rng = _normalize_step_range(native_step_range)

    est_i = int(established_count) if established_count is not None and not isinstance(established_count, bool) else None
    loaded_est_i = (
        int(loaded_established_count)
        if loaded_established_count is not None and not isinstance(loaded_established_count, bool)
        else None
    )
    miss_i = int(missing_count) if missing_count is not None and not isinstance(missing_count, bool) else None
    extra_i = (
        int(unexpected_extra_count)
        if unexpected_extra_count is not None and not isinstance(unexpected_extra_count, bool)
        else None
    )
    near_app_i = (
        int(near_approach_count)
        if near_approach_count is not None and not isinstance(near_approach_count, bool)
        else None
    )
    gap_i = (
        int(gap_satisfied_count)
        if gap_satisfied_count is not None and not isinstance(gap_satisfied_count, bool)
        else None
    )

    trust_s = str(source_trust or "kinematic_forecast").strip()
    is_native_sim = trust_s == "native_sim"

    has_positive_contact = (est_i is not None and est_i > 0) or (gap_i is not None and gap_i > 0)
    if diff_passed is False:
        preaim_ok = False
    elif miss_i is not None and miss_i > 0:
        preaim_ok = False
    elif extra_i is not None and extra_i > 0:
        preaim_ok = False
    elif not is_native_sim:
        preaim_ok = False
    elif not has_positive_contact:
        preaim_ok = False
    elif diff_passed is True:
        preaim_ok = True
    else:
        preaim_ok = (miss_i is None or miss_i == 0) and (extra_i is None or extra_i == 0)

    is_counterexample = not preaim_ok
    par_rev = int(parent_head_revision) if parent_head_revision is not None else int(head_revision or 0)
    diff_dig_s = str(diff_digest).strip() if diff_digest is not None and str(diff_digest).strip() else None
    entry: dict[str, Any] = {
        "goal_id": str(goal_id).strip() if (goal_id and str(goal_id).strip()) else "preaim_diff_review",
        "contact_plan_digest": eff_cp_digest,
        "head_revision": int(head_revision or 0),
        "parent_head_revision": par_rev,
        "start_state_digest": str(start_state_digest or ""),
        "batch_ref": str(batch_ref or ""),
        "candidate_id": str(candidate_id or ""),
        "compiled_digest": cdig,
        "native_step_range": step_rng,
        "reference_time_range": r_range,
        "sampled_times_s": s_vals if s_vals else None,
        "time_scope_measured": time_scope_measured,
        "contact_diff_source_channel": str(contact_diff_source_channel).strip() if contact_diff_source_channel else None,
        "evidence_artifact_id": str(artifact_id or ""),
        "source_trust": trust_s,
        "observation_source": observation_source,
        "evidence_grade": evidence_grade,
        "evidence_kind": "preaim_diff",
        "established_count": est_i,
        "loaded_established_count": loaded_est_i,
        "missing_count": miss_i,
        "unexpected_extra_count": extra_i,
        "near_approach_count": near_app_i,
        "gap_satisfied_count": gap_i,
        "diff_passed": diff_passed,
        "diff_digest": diff_dig_s,
        "preaim_diff_ok": preaim_ok,
        "is_counterexample": is_counterexample,
        "diff_summary": copy.deepcopy(dict(diff_summary)) if isinstance(diff_summary, Mapping) else None,
    }
    validated = _validate_harness_evidence_entry(entry)

    def _mutate(state: dict[str, Any]) -> None:
        state["harness_evidence"].append(validated)
        hs = state.get("hook_state") or {}
        batches_to_update = []
        if isinstance(hs.get("last_batch"), dict):
            batches_to_update.append(hs["last_batch"])
        for rb in hs.get("recent_batches") or ():
            if isinstance(rb, dict) and rb is not hs.get("last_batch"):
                batches_to_update.append(rb)
        for bdoc in batches_to_update:
            for crow in bdoc.get("candidates") or ():
                if isinstance(crow, dict) and str(crow.get("compiled_digest") or "") == cdig:
                    if preaim_ok and not crow.get("has_negative_preaim_diff"):
                        crow["has_preaim_diff_evidence"] = True
                        crow["preaim_diff_ok"] = True
                        crow["new_grasp_phase_review_pending"] = False
                    elif not preaim_ok:
                        crow["has_preaim_diff_evidence"] = False
                        crow["has_negative_preaim_diff"] = True
                        crow["preaim_diff_ok"] = False

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_preaim_diff_evidence",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def record_batch_summary(
    run_root: Path | str | None,
    *,
    batch_ref: str,
    head_revision: int,
    start_state_digest: str,
    backend: str,
    candidates: Sequence[Mapping[str, Any]] | None = None,
    rows: Sequence[Mapping[str, Any]] | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    eff_candidates = candidates if candidates is not None else rows

    def _mutate(state: dict[str, Any]) -> None:
        visual_digests, _, pos_preaim_digests, neg_preaim_digests = _active_digest_sets(state)
        cand_rows: list[dict[str, Any]] = []
        for c in eff_candidates or ():
            if not isinstance(c, Mapping):
                continue
            cdig = str(c.get("compiled_digest") or "").strip()
            has_show = bool(c.get("has_3way_show_evidence") or (cdig and cdig in visual_digests))
            has_neg_diff = bool(cdig and cdig in neg_preaim_digests)
            has_pos_diff = bool((c.get("has_preaim_diff_evidence") or (cdig and cdig in pos_preaim_digests)) and not has_neg_diff)
            has_slice_trans = bool(c.get("slice_phase_transitions"))
            detected = bool(
                c.get("new_grasp_phase_detected")
                or c.get("new_grasp_phase_review_pending")
                or has_slice_trans
            )
            pending = bool(detected and not (has_show or has_pos_diff))
            cand_id = str(c.get("candidate_id") or c.get("cid") or "")
            chandle = str(c.get("candidate_handle") or "").strip() or None
            cand_row: dict[str, Any] = {
                "candidate_id": cand_id,
                "candidate_handle": chandle,
                "compiled_digest": cdig,
                "new_grasp_phase_detected": detected,
                "new_grasp_phase_review_pending": pending,
                "new_grasp_phases": copy.deepcopy(list(c.get("new_grasp_phases") or ())),
                "grasp_phase_evidence_card": copy.deepcopy(c.get("grasp_phase_evidence_card")),
                "has_3way_show_evidence": has_show,
                "has_preaim_diff_evidence": has_pos_diff,
                "has_negative_preaim_diff": has_neg_diff,
            }
            if c.get("slice_phase_transitions") is not None:
                cand_row["slice_phase_transitions"] = copy.deepcopy(c["slice_phase_transitions"])
            if c.get("slice_extrema_facts") is not None:
                cand_row["slice_extrema_facts"] = copy.deepcopy(c["slice_extrema_facts"])
            cand_rows.append(cand_row)
        batch_doc = {
            "batch_ref": str(batch_ref or ""),
            "head_revision": int(head_revision or 0),
            "start_state_digest": str(start_state_digest or ""),
            "backend": str(backend or "native"),
            "candidates": cand_rows,
            "superseded": False,
            "recorded_at_utc": _utc_now(),
        }
        hs = state.setdefault("hook_state", {})
        hs["last_batch"] = batch_doc
        recent = hs.setdefault("recent_batches", [])
        recent = [b for b in recent if isinstance(b, dict) and b.get("batch_ref") != batch_doc["batch_ref"]]
        recent.append(copy.deepcopy(batch_doc))
        if len(recent) > _MAX_RECENT_BATCHES:
            recent = recent[-_MAX_RECENT_BATCHES:]
        hs["recent_batches"] = recent

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_batch_summary",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def record_post_commit(
    run_root: Path | str | None,
    *,
    committed: bool,
    head_revision: int,
    physics_qualified_progress_s: float | None,
    candidate_id: str,
    compiled_digest: str,
    batch_ref: str = "",
    start_state_digest: str = "",
    contact_plan_digest: str | None = None,
    native_step_range: Sequence[int] | None = None,
    reference_time_range: Sequence[float] | None = None,
    evidence_artifact_id: str = "",
    goal_id: str | None = None,
    physical_facts: Mapping[str, Any] | None = None,
    decision_receipt_artifact_id: str | None = None,
    parent_head_revision: int | None = None,
    stop_after_reference_s: float | None = None,
    task_end_reference_s: float | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    r_range = _normalize_time_range(reference_time_range) if reference_time_range is not None else [0.0, 0.0]
    raw_ref_end = (
        _finite_float_or_none(reference_time_range[1])
        if isinstance(reference_time_range, Sequence) and not isinstance(reference_time_range, (str, bytes)) and len(reference_time_range) == 2
        else None
    )
    step_rng = _normalize_step_range(native_step_range)
    eff_goal_id = str(goal_id).strip() if (goal_id and str(goal_id).strip()) else ("commit_progress" if committed else "commit_preview")
    ev_entry = _validate_harness_evidence_entry({
        "goal_id": eff_goal_id,
        "contact_plan_digest": contact_plan_digest,
        "head_revision": int(head_revision),
        "parent_head_revision": int(parent_head_revision) if parent_head_revision is not None else None,
        "start_state_digest": str(start_state_digest or ""),
        "batch_ref": str(batch_ref or ""),
        "candidate_id": str(candidate_id or ""),
        "compiled_digest": str(compiled_digest or ""),
        "native_step_range": step_rng,
        "reference_time_range": r_range,
        "evidence_artifact_id": str(evidence_artifact_id or decision_receipt_artifact_id or ""),
        "source_trust": "native_sim",
        "evidence_kind": "commit" if committed else "commit_dry_run",
        "committed": bool(committed),
        "physical_facts": copy.deepcopy(dict(physical_facts)) if (committed and isinstance(physical_facts, Mapping)) else None,
        "decision_receipt_artifact_id": decision_receipt_artifact_id,
    })

    def _mutate(state: dict[str, Any]) -> None:
        if stop_after_reference_s is not None:
            stop_f = _finite_float_or_none(stop_after_reference_s)
            state.setdefault("root_goal", {})["stop_after_reference_s"] = stop_f
            state.setdefault("root_goal", {})["stop_target_s"] = stop_f
        if task_end_reference_s is not None:
            new_te = _finite_float_or_none(task_end_reference_s)
            if new_te is not None:
                rg = state.setdefault("root_goal", {})
                cur_te = _finite_float_or_none(rg.get("task_end_reference_s"))
                if cur_te is not None and abs(cur_te - new_te) > 1e-6:
                    raise ValueError(
                        f"Conflicting root_goal.task_end_reference_s: stored={cur_te:.6f}s != {new_te:.6f}s"
                    )
                rg["task_end_reference_s"] = new_te

        prior_head_rev = int(parent_head_revision) if parent_head_revision is not None else int(state.get("head_revision") or 0)
        if ev_entry.get("parent_head_revision") is None and committed:
            ev_entry["parent_head_revision"] = prior_head_rev

        state["harness_evidence"].append(ev_entry)
        hs = state.setdefault("hook_state", {})
        decision_rec = {
            "decision_kind": "commit" if committed else "commit_dry_run",
            "committed": bool(committed),
            "head_revision": int(head_revision),
            "parent_head_revision": prior_head_rev,
            "candidate_id": str(candidate_id or ""),
            "compiled_digest": str(compiled_digest or ""),
            "batch_ref": str(batch_ref or ""),
            "contact_plan_digest": str(contact_plan_digest).strip() if contact_plan_digest and str(contact_plan_digest).strip() else None,
            "reference_time_range": r_range,
            "native_step_range": step_rng,
            "decision_receipt_artifact_id": decision_receipt_artifact_id,
            "physical_facts": copy.deepcopy(dict(physical_facts)) if (committed and isinstance(physical_facts, Mapping)) else None,
            "timestamp_utc": _utc_now(),
        }
        hs["last_decision"] = decision_rec

        if not committed:
            return

        hs["last_commit"] = copy.deepcopy(decision_rec)
        state["head_revision"] = int(head_revision)
        prog_val = _finite_float_or_none(physics_qualified_progress_s)
        if prog_val is not None:
            # Keep the native reference clock intact. Six decimals are for display only.
            state["physics_qualified_progress_s"] = float(prog_val)
        elif raw_ref_end is not None:
            state["physics_qualified_progress_s"] = max(
                float(state.get("physics_qualified_progress_s") or 0.0),
                float(raw_ref_end),
            )
        elif r_range:
            state["physics_qualified_progress_s"] = max(
                float(state.get("physics_qualified_progress_s") or 0.0),
                float(r_range[1]),
            )

        cid_s = str(candidate_id or "").strip()
        cdig_s = str(compiled_digest or "").strip()
        bref_s = str(batch_ref or "").strip()
        child_rev = int(head_revision)

        receipt_rec = {
            "parent_head_revision": prior_head_rev,
            "child_head_revision": child_rev,
            "candidate_id": cid_s,
            "compiled_digest": cdig_s,
            "batch_ref": bref_s,
            "start_state_digest": str(start_state_digest or ""),
            "contact_plan_digest": decision_rec["contact_plan_digest"],
            "decision_receipt_artifact_id": decision_receipt_artifact_id,
            "evidence_artifact_id": str(evidence_artifact_id or decision_receipt_artifact_id or ""),
            "reference_time_range": r_range,
            "native_step_range": step_rng,
            "superseded": False,
            "recorded_at_utc": _utc_now(),
        }
        state.setdefault("execution_receipts", []).append(receipt_rec)

        for ev in state.get("harness_evidence") or ():
            if not isinstance(ev, dict) or ev.get("superseded"):
                continue
            if ev.get("evidence_kind") not in ("show_compare_3way", "show_visual", "preaim_diff", "contact_diff") and ev.get("source_trust") != "visual_hypothesis":
                continue
            ev_rev = ev.get("head_revision")
            if ev_rev is None or int(ev_rev) != prior_head_rev:
                continue
            ev_cdig = str(ev.get("compiled_digest") or "").strip()
            ev_cid = str(ev.get("candidate_id") or "").strip()
            ev_bref = str(ev.get("batch_ref") or "").strip()
            cand_match = False
            if cdig_s and ev_cdig:
                cand_match = cdig_s == ev_cdig
            elif cid_s and ev_cid and cid_s == ev_cid:
                cand_match = not bref_s or not ev_bref or bref_s == ev_bref
            if cand_match:
                ev["parent_head_revision"] = prior_head_rev
                ev["linked_commit_head_revision"] = child_rev
                if receipt_rec["evidence_artifact_id"]:
                    ev["linked_execution_artifact_id"] = receipt_rec["evidence_artifact_id"]

        for g in state.get("operational_goals") or ():
            if not isinstance(g, dict) or g.get("status") in ("superseded", "unresolved"):
                continue
            ok, _ = _commit_contributes_to_goal(ev_entry, g)
            if ok:
                g["updated_at_utc"] = _utc_now()

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_post_commit",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def _refresh_batch_card_triad_flags(bdoc: dict[str, Any], visual_digs: set[str], pos_digs: set[str], neg_digs: set[str]) -> None:
    """[P2-3]: Recompute retained batch candidate triad flags from surviving active evidence."""
    for crow in bdoc.get("candidates") or ():
        if not isinstance(crow, dict):
            continue
        cdig = str(crow.get("compiled_digest") or "").strip()
        has_show = bool(cdig and cdig in visual_digs)
        has_neg = bool(cdig and cdig in neg_digs)
        has_pos = bool(cdig and cdig in pos_digs and not has_neg)
        crow["has_3way_show_evidence"] = has_show
        crow["has_negative_preaim_diff"] = has_neg
        crow["has_preaim_diff_evidence"] = has_pos
        if "preaim_diff_ok" in crow:
            crow["preaim_diff_ok"] = has_pos if not has_neg else False
        detected = bool(crow.get("new_grasp_phase_detected") or crow.get("slice_phase_transitions"))
        crow["new_grasp_phase_review_pending"] = bool(detected and not (has_show or has_pos))


def record_post_rewind(
    run_root: Path | str | None,
    *,
    from_head_revision: int,
    to_head_revision: int,
    before_reference_time_s: float | None = None,
    reason: str = "",
    new_head_reference_time_s: float | None = None,
    target_reference_s: float | None = None,
    physics_qualified_progress_s: float | None = None,
    superseded_commits: Sequence[Mapping[str, Any]] = (),
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    raw_target = (
        physics_qualified_progress_s
        if physics_qualified_progress_s is not None
        else (
            target_reference_s
            if target_reference_s is not None
            else (new_head_reference_time_s if new_head_reference_time_s is not None else before_reference_time_s)
        )
    )
    target_t = _finite_float_or_none(raw_target)
    before_t = _finite_float_or_none(before_reference_time_s)
    sup_revs: set[int] = set()
    for c in superseded_commits:
        if not isinstance(c, Mapping):
            continue
        rv = c.get("revision") if c.get("revision") is not None else c.get("head_revision")
        if rv is not None and not isinstance(rv, bool):
            sup_revs.add(int(rv))
    sup_cids = {
        (str(c.get("candidate_id") or ""), str(c.get("batch_ref") or ""))
        for c in superseded_commits
        if isinstance(c, Mapping) and c.get("candidate_id")
    }
    sup_cdigs = {
        str(c.get("compiled_digest") or "").strip()
        for c in superseded_commits
        if isinstance(c, Mapping) and c.get("compiled_digest")
    }

    def _mutate(state: dict[str, Any]) -> None:
        superseded_count = 0
        invalidated_revs: set[int] = set(sup_revs)
        invalidated_revs.add(int(from_head_revision))
        invalidated_parent_revs: set[int] = set()
        invalidated_pairs: set[tuple[str, str]] = set(sup_cids)
        invalidated_digests: set[str] = set(sup_cdigs)

        for rc in state.get("execution_receipts") or ():
            if not isinstance(rc, dict) or rc.get("superseded"):
                continue
            rc_child = rc.get("child_head_revision")
            rc_tr = rc.get("reference_time_range") or [0.0, 0.0]
            rc_t0 = float(rc_tr[0]) if len(rc_tr) >= 1 else 0.0
            rc_t1 = float(rc_tr[1]) if len(rc_tr) >= 2 else 0.0
            rc_pair = (str(rc.get("candidate_id") or ""), str(rc.get("batch_ref") or ""))
            rc_dig = str(rc.get("compiled_digest") or "").strip()
            after_t = target_t is not None and (rc_t1 > target_t + 1e-9 or rc_t0 > target_t + 1e-9)
            if after_t or (rc_child in invalidated_revs) or (rc_pair in invalidated_pairs) or (rc_dig and rc_dig in invalidated_digests):
                rc["superseded"] = True
                if rc_child is not None:
                    invalidated_revs.add(int(rc_child))
                if rc.get("parent_head_revision") is not None:
                    invalidated_parent_revs.add(int(rc["parent_head_revision"]))
                if rc_pair[0]:
                    invalidated_pairs.add(rc_pair)
                if rc_dig:
                    invalidated_digests.add(rc_dig)

        for ev in state.get("harness_evidence") or ():
            if not isinstance(ev, dict) or ev.get("superseded"):
                continue
            ev_rev = ev.get("head_revision")
            ev_linked = ev.get("linked_commit_head_revision")
            ev_tr = ev.get("reference_time_range") or [0.0, 0.0]
            ev_t0 = float(ev_tr[0]) if len(ev_tr) >= 1 else 0.0
            ev_t1 = float(ev_tr[1]) if len(ev_tr) >= 2 else 0.0
            ev_pair = (str(ev.get("candidate_id") or ""), str(ev.get("batch_ref") or ""))
            ev_dig = str(ev.get("compiled_digest") or "").strip()
            after_target_time = target_t is not None and (ev_t1 > target_t + 1e-9 or ev_t0 > target_t + 1e-9)
            from_superseded_rev = (
                (ev_rev in invalidated_revs)
                or (ev_linked in invalidated_revs)
                or (ev_pair in invalidated_pairs)
                or (ev_dig and ev_dig in invalidated_digests)
            )
            if after_target_time or from_superseded_rev:
                ev["superseded"] = True
                superseded_count += 1

        if target_t is not None:
            state["physics_qualified_progress_s"] = float(target_t)

        state["head_revision"] = int(to_head_revision)
        hs = state.setdefault("hook_state", {})
        hs["terminal_reached"] = False
        hs["prefinish_review_prompted"] = False
        hs["prefinish_review_state_key"] = None

        surviving_commits = [
            ev for ev in (state.get("harness_evidence") or ())
            if isinstance(ev, Mapping) and _is_commit_evidence_entry(ev)
        ]
        if surviving_commits:
            latest_c = surviving_commits[-1]
            hs["last_commit"] = {
                "decision_kind": "commit",
                "committed": True,
                "head_revision": int(latest_c.get("head_revision") or 0),
                "parent_head_revision": latest_c.get("parent_head_revision"),
                "candidate_id": str(latest_c.get("candidate_id") or ""),
                "compiled_digest": str(latest_c.get("compiled_digest") or ""),
                "batch_ref": str(latest_c.get("batch_ref") or ""),
                "contact_plan_digest": latest_c.get("contact_plan_digest"),
                "reference_time_range": copy.deepcopy(latest_c.get("reference_time_range")),
                "native_step_range": copy.deepcopy(latest_c.get("native_step_range")),
                "decision_receipt_artifact_id": latest_c.get("decision_receipt_artifact_id"),
                "physical_facts": copy.deepcopy(latest_c.get("physical_facts")),
                "timestamp_utc": str(latest_c.get("recorded_at_utc") or _utc_now()),
            }
        else:
            hs["last_commit"] = None

        visual_digs, _, pos_digs, neg_digs = _active_digest_sets(state)
        surviving_batches: list[dict[str, Any]] = []
        for b in hs.get("recent_batches") or ():
            if not isinstance(b, dict):
                continue
            b_rev = b.get("head_revision")
            if b_rev in invalidated_revs or b_rev in invalidated_parent_revs:
                b["superseded"] = True
            else:
                _refresh_batch_card_triad_flags(b, visual_digs, pos_digs, neg_digs)
                surviving_batches.append(b)
        hs["recent_batches"] = surviving_batches[-_MAX_RECENT_BATCHES:]
        lb = hs.get("last_batch")
        if isinstance(lb, dict) and (lb.get("head_revision") in invalidated_revs or lb.get("head_revision") in invalidated_parent_revs):
            hs["last_batch"] = copy.deepcopy(surviving_batches[-1]) if surviving_batches else None
        elif isinstance(lb, dict):
            _refresh_batch_card_triad_flags(lb, visual_digs, pos_digs, neg_digs)

        for g in state.get("operational_goals") or ():
            if not isinstance(g, dict) or g.get("status") in ("superseded", "unresolved"):
                continue
            _evaluate_goal_trackers(state, g)
            g["updated_at_utc"] = _utc_now()

        rw_rec = {
            "from_head_revision": int(from_head_revision),
            "to_head_revision": int(to_head_revision),
            "before_reference_time_s": round(float(before_t), 6) if before_t is not None else None,
            "new_head_reference_time_s": round(float(target_t), 6) if target_t is not None else None,
            "reason": str(reason or ""),
            "superseded_count": superseded_count,
            "timestamp_utc": _utc_now(),
        }
        hs["last_rewind"] = rw_rec
        hs["last_decision"] = {
            "decision_kind": "rewind",
            "committed": False,
            "head_revision": int(to_head_revision),
            "from_head_revision": int(from_head_revision),
            "reference_time_range": [0.0, round(float(target_t), 6)] if target_t is not None else None,
            "reason": str(reason or ""),
            "timestamp_utc": _utc_now(),
        }

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_post_rewind",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def record_finish(
    run_root: Path | str | None,
    *,
    delivery_artifact_id: str = "",
    head_revision: int | None = None,
    physics_qualified_progress_s: float | None = None,
    objective_passed: bool | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    prog_val = _finite_float_or_none(physics_qualified_progress_s)

    def _mutate(state: dict[str, Any]) -> None:
        if head_revision is not None:
            state["head_revision"] = int(head_revision)
        if prog_val is not None:
            cur_p = float(state.get("physics_qualified_progress_s") or 0.0)
            state["physics_qualified_progress_s"] = max(cur_p, prog_val)
        hs = state.setdefault("hook_state", {})
        hs["terminal_reached"] = True
        hs["last_finish"] = {
            "delivery_artifact_id": str(delivery_artifact_id or ""),
            "objective_passed": objective_passed,
            "timestamp_utc": _utc_now(),
        }
        state["finished"] = True
        state["delivery_status"] = "finished"

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="record_finish",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def increment_stop_reminder(
    run_root: Path | str | None,
    *,
    state_key: str,
    reason: str = "",
    max_reminders: int = 1,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    skey = str(state_key or "default").strip() or "default"
    cap = max(1, int(max_reminders))

    def _mutate(state: dict[str, Any]) -> dict[str, Any]:
        hs = state.setdefault("hook_state", {})
        counts = hs.setdefault("stop_reminders_by_state", {})
        cur_count = int(counts.get(skey, 0) or 0)
        allowed = cur_count < cap
        if allowed:
            cur_count += 1
            counts[skey] = cur_count
        if len(counts) > 64:
            for old_k in list(counts.keys())[:-64]:
                if old_k != skey:
                    counts.pop(old_k, None)
        if reason:
            hs["last_stop_reminder_reason"] = str(reason)
        return {"allowed": allowed, "count": cur_count, "state_key": skey, "max_reminders": cap}

    state, meta = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="increment_stop_reminder",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return {
        "ok": True,
        **meta,
        "goal_state": compact_goal_state_summary(state),
    }


def mark_prefinish_review_prompted(
    run_root: Path | str | None,
    *,
    state_key: str = "",
    prompted: bool = True,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    skey = str(state_key or "").strip()

    def _mutate(state: dict[str, Any]) -> dict[str, Any]:
        hs = state.setdefault("hook_state", {})
        prev_prompted = bool(hs.get("prefinish_review_prompted", False))
        prev_key = str(hs.get("prefinish_review_state_key") or "")
        already = prev_prompted and (not skey or prev_key == skey)
        hs["prefinish_review_prompted"] = bool(prompted)
        if skey:
            hs["prefinish_review_state_key"] = skey
        return {
            "already_prompted": already,
            "prefinish_review_prompted": bool(hs["prefinish_review_prompted"]),
            "state_key": skey,
        }

    state, meta = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="mark_prefinish_review_prompted",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return {
        "ok": True,
        **meta,
        "goal_state": compact_goal_state_summary(state),
    }
