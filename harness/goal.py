"""Authoritative 3-layer Goal facade (`repair/GOAL_STATE.json`) & Solver-facing CRUD."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

from .goal_evidence import (
    increment_stop_reminder,
    mark_prefinish_review_prompted,
    record_batch_summary,
    record_finish,
    record_harness_evidence,
    record_independent_demo_review,
    record_post_commit,
    record_post_rewind,
    record_preaim_diff_evidence,
    record_show_visual_evidence,
)
from .goal_store import (
    _active_digest_sets,
    _evaluate_goal_trackers,
    _is_commit_evidence_entry,
    _is_positive_preaim_diff_entry,
    _is_valid_3way_show_entry,
    _mutate_goal_state,
    compact_goal_state_summary,
    goal_state_path,
    load_goal_state,
)
from .goal_validation import (
    DEMONSTRATION_INTENT_REQUIRED_FIELDS,
    FIRST_PRINCIPLES_CLAUSE,
    GOAL_STATE_SCHEMA,
    HARNESS_EVIDENCE_REQUIRED_FIELDS,
    VALID_DELIVERY_STATUSES,
    VALID_DEMO_FIDELITY_VERDICTS,
    VALID_EVIDENCE_GRADES,
    VALID_GOAL_STATUSES,
    VALID_HYPOTHESIS_STATUSES,
    VALID_OBSERVATION_SOURCES,
    VALID_PLAN_VS_ACTUAL_STATUSES,
    VALID_SOURCE_TRUSTS,
    _assert_no_forbidden_agent_keys,
    _normalize_contact_plan_layer,
    _normalize_demonstration_intent,
    _normalize_time_range,
    _normalize_visual_refs,
    _recompute_contact_plan_digest,
    _utc_now,
    canonical_contact_plan_digest,
    structured_goal_error,
)


def goal_status(
    run_root: Path | str | None,
    *,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    compact: bool = True,
) -> dict[str, Any]:
    state = load_goal_state(
        run_root,
        init_if_missing=True,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
    )
    assert state is not None
    return compact_goal_state_summary(state) if compact else state


def set_operational_goals(
    run_root: Path | str | None,
    goals: Sequence[Mapping[str, Any]],
    *,
    replace: bool = True,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(goals, Sequence) or isinstance(goals, (str, bytes)):
        raise TypeError("operational_goals must be a sequence of goal mappings")

    def _mutate(state: dict[str, Any]) -> None:
        existing_map = {
            str(g.get("goal_id")): dict(g)
            for g in (state.get("operational_goals") or ())
            if isinstance(g, Mapping) and g.get("goal_id")
        }
        seen_ids: set[str] = set()
        normalized: list[dict[str, Any]] = []
        now_s = _utc_now()
        for idx, raw in enumerate(goals):
            if not isinstance(raw, Mapping):
                raise TypeError(f"operational_goals[{idx}] must be a mapping")
            _assert_no_forbidden_agent_keys(raw)
            gid = str(raw.get("goal_id") or "").strip()
            if not gid:
                raise ValueError(f"operational_goals[{idx}].goal_id must be a non-empty string")
            if gid in seen_ids:
                raise ValueError(f"Duplicate goal_id {gid!r} in operational_goals")
            seen_ids.add(gid)
            title = str(raw.get("title") or raw.get("summary") or raw.get("description") or "").strip()
            if not title:
                raise ValueError(f"operational_goals[{idx}].title must be a non-empty string")
            status = str(raw.get("status") or "pending").strip()
            if status not in VALID_GOAL_STATUSES:
                raise ValueError(f"Invalid goal status {status!r}; expected one of {VALID_GOAL_STATUSES}")
            if "demo_fidelity_verdict" in raw:
                verdict_req = str(raw.get("demo_fidelity_verdict") or "").strip()
                if verdict_req != "pending_independent_review":
                    raise ValueError(
                        "Solver APIs cannot self-set demo_fidelity_verdict; independent review is required."
                    )
            ref_range = _normalize_time_range(raw.get("reference_time_range"))
            exp_cp = raw.get("expected_contact_plan_digest")
            if exp_cp is None:
                exp_cp = raw.get("contact_plan_digest")
            cp_layer = _normalize_contact_plan_layer(
                raw.get("contact_plan"),
                expected_digest=exp_cp,
                plan_id=raw.get("contact_plan_id"),
                summary=raw.get("contact_plan_summary"),
            )
            exp_cp_norm = cp_layer["contact_plan_digest"]

            vis_refs_arg = _normalize_visual_refs(raw.get("evidence_visual_refs"))
            raw_intent = raw.get("demonstration_intent")
            prev_goal = existing_map.get(gid)
            if raw_intent is not None:
                intent_layer = _normalize_demonstration_intent(
                    raw_intent,
                    fallback_title=title,
                    fallback_time_range=ref_range,
                    fallback_visual_refs=vis_refs_arg,
                    require_explicit=True,
                )
                if prev_goal is not None and prev_goal.get("demonstration_intent") != intent_layer:
                    prev_vis = set(
                        _normalize_visual_refs(
                            (prev_goal.get("demonstration_intent") or {}).get("inspected_visual_artifacts")
                        )
                    )
                    new_vis = set(vis_refs_arg) | set(intent_layer["inspected_visual_artifacts"])
                    if not (new_vis - prev_vis):
                        raise ValueError(
                            f"Modifying existing demonstration_intent for goal {gid!r} requires genuinely new "
                            "evidence_visual_refs / inspected_visual_artifacts."
                        )
            else:
                intent_layer = _normalize_demonstration_intent(
                    None,
                    fallback_title=title,
                    fallback_time_range=ref_range,
                    fallback_visual_refs=vis_refs_arg,
                    require_explicit=False,
                )

            entry: dict[str, Any] = {
                "goal_id": gid,
                "title": title,
                "reference_time_range": ref_range,
                "expected_contact_plan_digest": exp_cp_norm,
                "status": status,
                "demonstration_intent": intent_layer,
                "contact_plan": cp_layer,
                "actual_contact": copy.deepcopy(prev_goal.get("actual_contact"))
                if isinstance(prev_goal, Mapping) and isinstance(prev_goal.get("actual_contact"), Mapping)
                else {"source_trust": "unmeasured"},
                "demo_fidelity_verdict": "pending_independent_review",
                "updated_at_utc": now_s,
            }
            if prev_goal and isinstance(prev_goal.get("agent_links"), list):
                entry["agent_links"] = copy.deepcopy(prev_goal["agent_links"])
            if raw.get("note") or raw.get("notes"):
                entry["note"] = str(raw.get("note") or raw.get("notes")).strip()
            if status == "verified":
                _evaluate_goal_trackers(state, entry)
                if not entry.get("tri_evidence_complete"):
                    missing_p = entry.get("triad_missing_parts") or ["native_sim", "show_3way", "contact_diff"]
                    native_hint = "requires native_sim/measured physical evidence; " if not entry.get("triad_native_ok") else ""
                    raise ValueError(
                        f"Goal {gid!r} cannot be marked verified without complete candidate-level triad evidence "
                        f"({native_hint}missing={missing_p})."
                    )
            normalized.append(entry)
        if replace:
            state["operational_goals"] = normalized
        else:
            for item in normalized:
                existing_map[item["goal_id"]] = item
            state["operational_goals"] = list(existing_map.values())

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="set_operational_goals",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def update_goal(
    run_root: Path | str | None,
    goal_id: str,
    *,
    title: str | None = None,
    reference_time_range: Sequence[float] | None = None,
    expected_contact_plan_digest: str | None = None,
    contact_plan_digest: str | None = None,
    contact_plan_id: str | None = None,
    contact_plan: Mapping[str, Any] | None = None,
    demonstration_intent: Mapping[str, Any] | None = None,
    evidence_visual_refs: Sequence[Any] | None = None,
    status: str | None = None,
    note: str | None = None,
    notes: str | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    if extra_kwargs:
        _assert_no_forbidden_agent_keys(extra_kwargs)
        if "demo_fidelity_verdict" in extra_kwargs:
            raise ValueError("Solver APIs cannot self-set demo_fidelity_verdict; independent review is required.")
        raise ValueError(f"Unsupported update_goal fields: {sorted(extra_kwargs)}")
    gid = str(goal_id or "").strip()
    if not gid:
        raise ValueError("goal_id must be a non-empty string")
    eff_cp_dig = expected_contact_plan_digest if expected_contact_plan_digest is not None else contact_plan_digest
    eff_note = note if note is not None else notes
    vis_refs_list = _normalize_visual_refs(evidence_visual_refs)

    def _mutate(state: dict[str, Any]) -> None:
        target = next((g for g in state["operational_goals"] if g.get("goal_id") == gid), None)
        if target is None:
            raise KeyError(f"Unknown operational goal_id={gid!r}")
        range_or_plan_changed = False
        if title is not None:
            t_s = str(title).strip()
            if not t_s:
                raise ValueError("title must be non-empty")
            target["title"] = t_s
        if reference_time_range is not None:
            new_range = _normalize_time_range(reference_time_range)
            if new_range != target.get("reference_time_range"):
                range_or_plan_changed = True
            target["reference_time_range"] = new_range
        if eff_cp_dig is not None or contact_plan_id is not None or contact_plan is not None:
            old_cp = target.get("expected_contact_plan_digest")
            new_cp_layer = _normalize_contact_plan_layer(
                contact_plan if contact_plan is not None else target.get("contact_plan"),
                expected_digest=(
                    eff_cp_dig
                    if eff_cp_dig is not None
                    else (None if contact_plan is not None else target.get("expected_contact_plan_digest"))
                ),
                plan_id=contact_plan_id,
            )
            target["contact_plan"] = new_cp_layer
            target["expected_contact_plan_digest"] = new_cp_layer["contact_plan_digest"]
            if new_cp_layer["contact_plan_digest"] != old_cp:
                range_or_plan_changed = True
        if demonstration_intent is not None:
            prev_intent = target.get("demonstration_intent") if isinstance(target.get("demonstration_intent"), Mapping) else {}
            prev_vis_ordered = _normalize_visual_refs(prev_intent.get("inspected_visual_artifacts"))
            prev_vis_set = set(prev_vis_ordered)
            new_intent = _normalize_demonstration_intent(
                demonstration_intent,
                fallback_visual_refs=vis_refs_list,
                require_explicit=True,
            )
            # [P2-2]: Re-submitting an already inspected ref does NOT count as new visual evidence.
            new_vis_candidates = set(vis_refs_list) | set(new_intent["inspected_visual_artifacts"])
            has_genuinely_new_visual_ref = bool(new_vis_candidates - prev_vis_set)
            if not new_vis_candidates or (prev_intent and not has_genuinely_new_visual_ref):
                raise ValueError(
                    f"Modifying demonstration_intent for goal {gid!r} requires genuinely new "
                    "evidence_visual_refs or new inspected_visual_artifacts not previously recorded."
                )
            new_intent["inspected_visual_artifacts"] = list(
                dict.fromkeys([*prev_vis_ordered, *new_intent["inspected_visual_artifacts"], *vis_refs_list])
            )
            target["demonstration_intent"] = new_intent
            target["demo_fidelity_verdict"] = "pending_independent_review"
        elif range_or_plan_changed:
            target["demo_fidelity_verdict"] = "pending_independent_review"
            if vis_refs_list and isinstance(target.get("demonstration_intent"), dict):
                prev_vis = _normalize_visual_refs(target["demonstration_intent"].get("inspected_visual_artifacts"))
                target["demonstration_intent"]["inspected_visual_artifacts"] = list(dict.fromkeys([*prev_vis, *vis_refs_list]))
        elif vis_refs_list and isinstance(target.get("demonstration_intent"), dict):
            prev_vis = _normalize_visual_refs(target["demonstration_intent"].get("inspected_visual_artifacts"))
            target["demonstration_intent"]["inspected_visual_artifacts"] = list(dict.fromkeys([*prev_vis, *vis_refs_list]))

        if eff_note is not None:
            n_s = str(eff_note).strip()
            target["note"] = n_s if n_s else None

        _evaluate_goal_trackers(state, target)
        if status is not None:
            st = str(status).strip()
            if st not in VALID_GOAL_STATUSES:
                raise ValueError(f"Invalid goal status {st!r}; expected one of {VALID_GOAL_STATUSES}")
            if st == "verified" and not target.get("tri_evidence_complete"):
                missing_p = target.get("triad_missing_parts") or ["native_sim", "show_3way", "contact_diff"]
                native_hint = "requires native_sim/measured physical evidence; " if not target.get("triad_native_ok") else ""
                raise ValueError(
                    f"Goal {gid!r} cannot be marked verified without complete candidate-level triad evidence "
                    f"({native_hint}missing={missing_p})."
                )
            target["status"] = st
        elif range_or_plan_changed and target.get("status") == "verified" and not target.get("tri_evidence_complete"):
            target["status"] = "in_progress" if (target.get("covered_total_s") or 0.0) > 0.0 else "pending"

        target["updated_at_utc"] = _utc_now()

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="update_goal",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def add_hypothesis(
    run_root: Path | str | None,
    *,
    hypothesis_id: str,
    claim: str,
    goal_id: str | None = None,
    status: str = "active",
    evidence_refs: Sequence[Any] | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    if extra_kwargs:
        _assert_no_forbidden_agent_keys(extra_kwargs)
        raise ValueError(f"Unsupported add_hypothesis fields: {sorted(extra_kwargs)}")
    hid = str(hypothesis_id or "").strip()
    if not hid:
        raise ValueError("hypothesis_id must be a non-empty string")
    claim_s = str(claim or "").strip()
    if not claim_s:
        raise ValueError("claim must be a non-empty string")
    st = str(status or "active").strip()
    if st not in VALID_HYPOTHESIS_STATUSES:
        raise ValueError(f"Invalid hypothesis status {st!r}; expected one of {VALID_HYPOTHESIS_STATUSES}")
    gid = str(goal_id).strip() if goal_id is not None and str(goal_id).strip() else None

    def _mutate(state: dict[str, Any]) -> None:
        if gid is not None and not any(g.get("goal_id") == gid for g in state["operational_goals"]):
            raise KeyError(f"Unknown operational goal_id={gid!r} for hypothesis {hid!r}")
        now_s = _utc_now()
        row = {
            "hypothesis_id": hid,
            "goal_id": gid,
            "claim": claim_s,
            "status": st,
            "evidence_refs": copy.deepcopy(list(evidence_refs or ())),
            "updated_at_utc": now_s,
        }
        existing_idx = next((i for i, h in enumerate(state["solver_hypotheses"]) if h.get("hypothesis_id") == hid), None)
        if existing_idx is not None:
            state["solver_hypotheses"][existing_idx] = row
        else:
            state["solver_hypotheses"].append(row)

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="add_hypothesis",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def falsify_hypothesis(
    run_root: Path | str | None,
    hypothesis_id: str,
    *,
    reason: str | None = None,
    evidence_refs: Sequence[Any] | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    if extra_kwargs:
        _assert_no_forbidden_agent_keys(extra_kwargs)
        raise ValueError(f"Unsupported falsify_hypothesis fields: {sorted(extra_kwargs)}")
    hid = str(hypothesis_id or "").strip()
    if not hid:
        raise ValueError("hypothesis_id must be a non-empty string")

    def _mutate(state: dict[str, Any]) -> None:
        target = next((h for h in state["solver_hypotheses"] if h.get("hypothesis_id") == hid), None)
        if target is None:
            raise KeyError(f"Unknown hypothesis_id={hid!r}")
        target["status"] = "falsified"
        if reason is not None and str(reason).strip():
            target["falsification_reason"] = str(reason).strip()
        if evidence_refs is not None:
            merged = list(target.get("evidence_refs") or ())
            for item in evidence_refs:
                if item not in merged:
                    merged.append(copy.deepcopy(item))
            target["evidence_refs"] = merged
        target["updated_at_utc"] = _utc_now()

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="falsify_hypothesis",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


def attach_goal(
    run_root: Path | str | None,
    goal_id: str,
    *,
    candidate_id: str | None = None,
    compiled_digest: str | None = None,
    batch_ref: str | None = None,
    hypothesis_id: str | None = None,
    note: str | None = None,
    root_goal_info: Mapping[str, Any] | None = None,
    memory_store: dict[str, Any] | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    """Attach an Agent working note/candidate association to an L1 goal (never writes harness_evidence)."""
    if extra_kwargs:
        _assert_no_forbidden_agent_keys(extra_kwargs)
        raise ValueError(f"Unsupported attach_goal fields: {sorted(extra_kwargs)}")
    gid = str(goal_id or "").strip()
    if not gid:
        raise ValueError("goal_id must be a non-empty string")

    def _mutate(state: dict[str, Any]) -> None:
        target = next((g for g in state["operational_goals"] if g.get("goal_id") == gid), None)
        if target is None:
            raise KeyError(f"Unknown operational goal_id={gid!r}")
        links = target.setdefault("agent_links", [])
        links.append({
            "candidate_id": str(candidate_id).strip() if candidate_id else None,
            "compiled_digest": str(compiled_digest).strip() if compiled_digest else None,
            "batch_ref": str(batch_ref).strip() if batch_ref else None,
            "hypothesis_id": str(hypothesis_id).strip() if hypothesis_id else None,
            "note": str(note).strip() if note else None,
            "updated_at_utc": _utc_now(),
        })
        if target.get("status") == "pending":
            target["status"] = "in_progress"
        target["updated_at_utc"] = _utc_now()

    state, _ = _mutate_goal_state(
        run_root,
        _mutate,
        root_goal_info=root_goal_info,
        memory_store=memory_store,
        action="attach_goal",
        replay_event_seq=replay_event_seq,
        event_id=event_id,
    )
    return state


__all__ = [
    "DEMONSTRATION_INTENT_REQUIRED_FIELDS",
    "FIRST_PRINCIPLES_CLAUSE",
    "GOAL_STATE_SCHEMA",
    "HARNESS_EVIDENCE_REQUIRED_FIELDS",
    "VALID_DELIVERY_STATUSES",
    "VALID_DEMO_FIDELITY_VERDICTS",
    "VALID_EVIDENCE_GRADES",
    "VALID_GOAL_STATUSES",
    "VALID_HYPOTHESIS_STATUSES",
    "VALID_OBSERVATION_SOURCES",
    "VALID_PLAN_VS_ACTUAL_STATUSES",
    "VALID_SOURCE_TRUSTS",
    "_active_digest_sets",
    "_is_commit_evidence_entry",
    "_is_positive_preaim_diff_entry",
    "_is_valid_3way_show_entry",
    "_recompute_contact_plan_digest",
    "add_hypothesis",
    "attach_goal",
    "canonical_contact_plan_digest",
    "compact_goal_state_summary",
    "falsify_hypothesis",
    "goal_state_path",
    "goal_status",
    "increment_stop_reminder",
    "load_goal_state",
    "mark_prefinish_review_prompted",
    "record_batch_summary",
    "record_finish",
    "record_harness_evidence",
    "record_independent_demo_review",
    "record_post_commit",
    "record_post_rewind",
    "record_preaim_diff_evidence",
    "record_show_visual_evidence",
    "set_operational_goals",
    "structured_goal_error",
    "update_goal",
]
