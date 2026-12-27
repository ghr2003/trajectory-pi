"""Validation, normalization, and anti-self-verification schemas for 3-layer Goal state."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

GOAL_STATE_SCHEMA = "trajectory.goal_state.v1"

FIRST_PRINCIPLES_CLAUSE = (
    "Allowed: invent solving and control methods within physical/contract limits. "
    "Forbidden: invent new demonstration motions or fabricate physical evidence."
)

HARNESS_EVIDENCE_REQUIRED_FIELDS: tuple[str, ...] = (
    "goal_id",
    "contact_plan_digest",
    "head_revision",
    "start_state_digest",
    "batch_ref",
    "candidate_id",
    "compiled_digest",
    "native_step_range",
    "reference_time_range",
    "evidence_artifact_id",
    "source_trust",
)

DEMONSTRATION_INTENT_REQUIRED_FIELDS: tuple[str, ...] = (
    "source_video_time_range",
    "inspected_visual_artifacts",
    "expected_interaction_summary",
    "actor_roles",
    "uncertainty_notes",
)

VALID_SOURCE_TRUSTS: tuple[str, ...] = (
    "native_sim",
    "proxy",
    "visual_hypothesis",
    "kinematic_forecast",
    "physics_precheck",
    "local_preview_estimate",
    "measured",
    "unmeasured_geometric_only",
    "mujoco_forward",
    "incomplete_native_wrench",
    "mujoco_data",
    "native_observation",
)

VALID_OBSERVATION_SOURCES: tuple[str, ...] = (
    "native_sim",
    "measured",
    "visual_rgb",
    "visual_compare_3way",
    "kinematic_forecast",
    "physics_precheck",
    "local_preview_estimate",
    "proxy",
    "unmeasured_geometric_only",
    "mujoco_forward",
    "incomplete_native_wrench",
    "mujoco_data",
    "native_observation",
)

VALID_EVIDENCE_GRADES: tuple[str, ...] = (
    "authoritative_physical",
    "visual_evidence",
    "geometric_reference",
    "kinematic_estimate",
    "preview_only",
    "unmeasured",
)

VALID_GOAL_STATUSES: tuple[str, ...] = (
    "pending",
    "in_progress",
    "verified",
    "unresolved",
    "superseded",
)

VALID_HYPOTHESIS_STATUSES: tuple[str, ...] = (
    "active",
    "falsified",
    "confirmed",
)

VALID_DELIVERY_STATUSES: tuple[str, ...] = (
    "in_progress",
    "stop_target_reached",
    "ready_for_finish",
    "finished",
)

VALID_PLAN_VS_ACTUAL_STATUSES: tuple[str, ...] = (
    "aligned",
    "divergent",
    "unmeasured",
    "pending",
)

VALID_DEMO_FIDELITY_VERDICTS: tuple[str, ...] = (
    "pending_independent_review",
    "demo_fidelity_verified",
    "rejected",
)

_PHYSICAL_VERIFICATION_TRUSTS = frozenset(("native_sim", "measured"))
_NON_PHYSICAL_PROBE_TRUSTS = frozenset((
    "unmeasured_geometric_only",
    "mujoco_forward",
    "incomplete_native_wrench",
    "mujoco_data",
    "native_observation",
))
_AGENT_FORBIDDEN_FIELDS = frozenset((
    "harness_evidence",
    "execution_receipts",
    "root_goal",
    "physics_qualified_progress_s",
    "goal_evidence_progress",
    "delivery_status",
    "stop_target_reached",
    "ready_for_finish",
    "finished",
    "hook_state",
    "actual_contact",
    "physics_covered_range_s",
    "covered_intervals_s",
    "covered_total_s",
    "target_total_s",
    "coverage_ratio",
    "tri_evidence_complete",
    "triad_native_ok",
    "triad_show_3way_ok",
    "triad_contact_diff_ok",
    "triad_missing_parts",
    "matched_commit_revisions",
    "plan_vs_actual_status",
    "replay_event_seq",
    "processed_event_ledger",
))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def structured_goal_error(
    exc: BaseException | str,
    *,
    error_code: str | None = None,
    replay_event_seq: int | None = None,
    event_id: str | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if error_code is None:
        if isinstance(exc, KeyError):
            error_code = "goal_not_found"
        elif isinstance(exc, (ValueError, TypeError)):
            error_code = "goal_validation_error"
        elif isinstance(exc, OSError):
            error_code = "goal_persistence_error"
        else:
            error_code = "goal_write_error"
    return {
        "ok": False,
        "error_code": str(error_code),
        "error_message": str(exc),
        "replay_event_seq": replay_event_seq,
        "event_id": str(event_id) if event_id is not None else None,
        "context": copy.deepcopy(dict(context or {})),
    }


def _normalize_time_range(val: Any, *, field_name: str = "reference_time_range") -> list[float] | None:
    if val is None:
        return None
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{field_name} must be a 2-element [start_s, end_s] sequence, got {val!r}")
    t0 = _finite_float_or_none(val[0])
    t1 = _finite_float_or_none(val[1])
    if t0 is None or t1 is None:
        raise ValueError(f"{field_name} entries must be finite numbers, got {val!r}")
    if t1 < t0:
        raise ValueError(f"{field_name} end ({t1}) must be >= start ({t0})")
    return [round(t0, 6), round(t1, 6)]


def _normalize_step_range(val: Any) -> list[int] | None:
    if val is None:
        return None
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(
            f"native_step_range must be a 2-element [start_step, end_step] sequence or None, got {val!r}"
        )
    s0, s1 = val[0], val[1]
    if isinstance(s0, bool) or isinstance(s1, bool):
        raise ValueError(f"native_step_range entries must be integers, got {val!r}")
    i0, i1 = int(s0), int(s1)
    if i0 < 0 or i1 < 0 or i1 < i0:
        raise ValueError(f"native_step_range must satisfy 0 <= start <= end, got {val!r}")
    return [i0, i1]


def _normalize_visual_refs(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (str, bytes)):
        s = (val.decode("utf-8", errors="replace") if isinstance(val, bytes) else val).strip()
        return [s] if s else []
    if not isinstance(val, Sequence):
        raise ValueError(f"visual artifact refs must be a sequence, got {val!r}")
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        if isinstance(item, Mapping):
            tok = str(item.get("artifact_id") or item.get("path") or item.get("ref") or "").strip()
        else:
            tok = str(item or "").strip()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _normalize_demonstration_intent(
    raw_intent: Any,
    *,
    fallback_title: str = "",
    fallback_time_range: list[float] | None = None,
    fallback_visual_refs: Sequence[str] = (),
    require_explicit: bool = False,
) -> dict[str, Any]:
    if raw_intent is None:
        if require_explicit:
            raise ValueError("demonstration_intent must be a mapping with 5 required fields")
        intent = {
            "source_video_time_range": copy.deepcopy(fallback_time_range),
            "inspected_visual_artifacts": _normalize_visual_refs(fallback_visual_refs),
            "expected_interaction_summary": str(fallback_title or "").strip(),
            "actor_roles": {"primary": "manipulator"},
            "uncertainty_notes": "unreviewed_initial_intent",
        }
    else:
        if not isinstance(raw_intent, Mapping):
            raise ValueError(f"demonstration_intent must be a mapping, got {type(raw_intent).__name__}")
        missing = [k for k in DEMONSTRATION_INTENT_REQUIRED_FIELDS if k not in raw_intent]
        if missing:
            raise ValueError(f"demonstration_intent missing required fields: {missing}")
        src_range = _normalize_time_range(
            raw_intent.get("source_video_time_range"),
            field_name="demonstration_intent.source_video_time_range",
        )
        vis_refs = _normalize_visual_refs(raw_intent.get("inspected_visual_artifacts"))
        if not vis_refs and fallback_visual_refs:
            vis_refs = _normalize_visual_refs(fallback_visual_refs)
        summary = str(raw_intent.get("expected_interaction_summary") or "").strip()
        if not summary:
            raise ValueError("demonstration_intent.expected_interaction_summary must be a non-empty string")
        roles_raw = raw_intent.get("actor_roles")
        if isinstance(roles_raw, Mapping):
            if not roles_raw:
                raise ValueError("demonstration_intent.actor_roles must be non-empty")
            roles: Any = copy.deepcopy(dict(roles_raw))
        elif isinstance(roles_raw, Sequence) and not isinstance(roles_raw, (str, bytes)):
            roles = [str(r).strip() for r in roles_raw if str(r).strip()]
            if not roles:
                raise ValueError("demonstration_intent.actor_roles must be non-empty")
        else:
            roles_s = str(roles_raw or "").strip()
            if not roles_s:
                raise ValueError("demonstration_intent.actor_roles must be non-empty")
            roles = roles_s
        if raw_intent.get("uncertainty_notes") is None:
            raise ValueError("demonstration_intent.uncertainty_notes cannot be None")
        uncert = str(raw_intent.get("uncertainty_notes")).strip()
        intent = {
            "source_video_time_range": src_range,
            "inspected_visual_artifacts": vis_refs,
            "expected_interaction_summary": summary,
            "actor_roles": roles,
            "uncertainty_notes": uncert,
        }
    return intent


def canonical_contact_plan_digest(raw_plan: Any) -> str | None:
    """Single source of truth 64-hex SHA-256 contact-plan digest (delegates to ``workbench.contact_diff``)."""
    from workbench.contact_diff import compute_contact_plan_digest

    if raw_plan is None:
        return None
    return compute_contact_plan_digest(raw_plan)


def _recompute_contact_plan_digest(raw_plan: Any) -> str | None:
    """Recompute authoritative 64-hex contact-plan digest, failing closed on malformed plan schemas."""
    if raw_plan is None:
        return None
    if not isinstance(raw_plan, (Mapping, Sequence)) or isinstance(raw_plan, (str, bytes)):
        raise TypeError(f"contact_plan must be a mapping or sequence, got {type(raw_plan).__name__}")
    return canonical_contact_plan_digest(raw_plan)


def _normalize_contact_plan_layer(
    raw_plan: Any,
    *,
    expected_digest: str | None = None,
    plan_id: str | None = None,
    summary: Any = None,
) -> dict[str, Any]:
    recomputed = _recompute_contact_plan_digest(raw_plan)
    if isinstance(raw_plan, Mapping):
        explicit_dig = raw_plan.get("contact_plan_digest") or expected_digest
        if explicit_dig is not None and recomputed is not None and str(explicit_dig).strip() != recomputed:
            raise ValueError(
                f"contact_plan_digest mismatch: explicit={explicit_dig!r} != recomputed={recomputed!r}"
            )
        dig = recomputed or explicit_dig
        pid = raw_plan.get("contact_plan_id") or plan_id
        psumm = raw_plan.get("summary") if "summary" in raw_plan else summary
    else:
        if expected_digest is not None and recomputed is not None and str(expected_digest).strip() != recomputed:
            raise ValueError(
                f"contact_plan_digest mismatch: explicit={expected_digest!r} != recomputed={recomputed!r}"
            )
        dig = recomputed or expected_digest
        pid = plan_id
        psumm = summary
    dig_s = str(dig).strip() if dig is not None and str(dig).strip() else None
    pid_s = str(pid).strip() if pid is not None and str(pid).strip() else None
    out_cp: dict[str, Any] = {
        "contact_plan_digest": dig_s,
        "contact_plan_id": pid_s,
        "summary": copy.deepcopy(psumm) if psumm is not None else None,
    }
    if raw_plan is not None and recomputed is not None:
        from workbench.contact_diff import normalize_contact_plan

        norm_items = normalize_contact_plan(raw_plan).get("items") or []
        if norm_items:
            out_cp["items"] = copy.deepcopy(norm_items)
    return out_cp


def _derive_observation_and_grade(
    *,
    source_trust: str,
    evidence_kind: str | None,
    committed: bool | None,
    observation_source: str | None = None,
    evidence_grade: str | None = None,
) -> tuple[str, str]:
    obs_src = str(observation_source or "").strip()
    if not obs_src:
        if evidence_kind == "show_compare_3way":
            obs_src = "visual_compare_3way"
        elif evidence_kind == "show_visual":
            obs_src = "visual_rgb"
        else:
            obs_src = source_trust

    if committed is False or evidence_kind == "commit_dry_run" or source_trust in ("proxy", "local_preview_estimate"):
        grade = "preview_only"
    elif source_trust in _NON_PHYSICAL_PROBE_TRUSTS:
        grade = "unmeasured" if source_trust == "unmeasured_geometric_only" else "geometric_reference"
    elif evidence_kind in ("show_compare_3way", "show_visual") or source_trust == "visual_hypothesis":
        grade = "visual_evidence"
    elif evidence_kind in ("preaim_diff", "contact_diff"):
        if source_trust in _PHYSICAL_VERIFICATION_TRUSTS:
            grade = "authoritative_physical"
        elif source_trust in ("kinematic_forecast", "physics_precheck"):
            grade = "kinematic_estimate"
        else:
            grade = "geometric_reference"
    elif source_trust in _PHYSICAL_VERIFICATION_TRUSTS:
        grade = "authoritative_physical"
    else:
        grade = "kinematic_estimate"

    if evidence_grade is not None:
        req_grade = str(evidence_grade).strip()
        if req_grade not in VALID_EVIDENCE_GRADES:
            raise ValueError(f"Invalid evidence_grade={req_grade!r}; expected one of {VALID_EVIDENCE_GRADES}")
        if req_grade == "authoritative_physical" and grade != "authoritative_physical":
            raise ValueError(
                f"Non-physical source_trust={source_trust!r} / evidence_kind={evidence_kind!r} "
                "cannot be promoted to authoritative_physical."
            )
        grade = req_grade

    return obs_src, grade


def _assert_no_forbidden_agent_keys(payload: Mapping[str, Any]) -> None:
    bad = sorted(k for k in payload.keys() if k in _AGENT_FORBIDDEN_FIELDS)
    if bad:
        raise ValueError(
            f"ctx.goal cannot write harness-owned fields {bad}; "
            "only Level 1 operational_goals and Level 2 solver_hypotheses are writable."
        )


def _validate_harness_evidence_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise ValueError(f"harness_evidence entry must be a mapping, got {type(entry).__name__}")
    missing = [k for k in HARNESS_EVIDENCE_REQUIRED_FIELDS if k not in entry]
    if missing:
        raise ValueError(f"harness_evidence entry missing required fields: {missing}")
    goal_id = str(entry["goal_id"] or "").strip()
    if not goal_id:
        raise ValueError("harness_evidence.goal_id must be a non-empty string")
    source_trust = str(entry["source_trust"] or "").strip()
    if source_trust not in VALID_SOURCE_TRUSTS:
        raise ValueError(f"harness_evidence.source_trust={source_trust!r} not in {VALID_SOURCE_TRUSTS}")
    head_rev = entry["head_revision"]
    if isinstance(head_rev, bool) or not isinstance(head_rev, int) or head_rev < 0:
        raise ValueError(f"harness_evidence.head_revision must be non-negative int, got {head_rev!r}")
    cp_dig = entry["contact_plan_digest"]
    ref_range = _normalize_time_range(entry["reference_time_range"], field_name="reference_time_range")
    if ref_range is None:
        raise ValueError("harness_evidence.reference_time_range cannot be None")
    step_range = _normalize_step_range(entry["native_step_range"])
    obs_src, ev_grade = _derive_observation_and_grade(
        source_trust=source_trust,
        evidence_kind=entry.get("evidence_kind"),
        committed=entry.get("committed"),
        observation_source=entry.get("observation_source"),
        evidence_grade=entry.get("evidence_grade"),
    )
    out: dict[str, Any] = {
        "goal_id": goal_id,
        "contact_plan_digest": str(cp_dig).strip() if cp_dig is not None and str(cp_dig).strip() else None,
        "head_revision": int(head_rev),
        "start_state_digest": str(entry["start_state_digest"] or ""),
        "batch_ref": str(entry["batch_ref"] or ""),
        "candidate_id": str(entry["candidate_id"] or ""),
        "compiled_digest": str(entry["compiled_digest"] or ""),
        "native_step_range": step_range,
        "reference_time_range": ref_range,
        "evidence_artifact_id": str(entry["evidence_artifact_id"] or ""),
        "source_trust": source_trust,
        "observation_source": obs_src,
        "evidence_grade": ev_grade,
        "superseded": bool(entry.get("superseded", False)),
        "recorded_at_utc": str(entry.get("recorded_at_utc") or _utc_now()),
    }
    for extra_k in (
        "evidence_kind",
        "is_three_way_compare",
        "is_three_way_complete",
        "is_rgb_sim_compare",
        "hand_3d_gt_available",
        "views",
        "compare",
        "columns",
        "sampled_times_s",
        "missing_times_s",
        "camera_fallback",
        "path",
        "times_s",
        "committed",
        "parent_head_revision",
        "linked_commit_head_revision",
        "linked_execution_artifact_id",
        "established_count",
        "loaded_established_count",
        "missing_count",
        "unexpected_extra_count",
        "near_approach_count",
        "gap_satisfied_count",
        "diff_passed",
        "diff_digest",
        "preaim_diff_ok",
        "is_counterexample",
        "diff_summary",
        "physical_facts",
        "decision_receipt_artifact_id",
        "time_scope_measured",
        "contact_diff_source_channel",
    ):
        if extra_k in entry and entry[extra_k] is not None:
            out[extra_k] = copy.deepcopy(entry[extra_k])
    return out
