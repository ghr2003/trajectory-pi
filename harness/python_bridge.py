"""4-tool catalog schema, hardened GoalAdapter, and trusted Harness evidence auto-ingestion."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import core  # noqa: F401
from trajectory_protocol.bindings import digest

from . import goal as wg
from .ledger import read_strict_json

_STRING = {"type": "string", "minLength": 1}


def _obj(properties: dict[str, Any] | None = None, required: Sequence[str] = ()) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }


def catalog(config: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Authoritative 4-tool external Pi catalog (`python`, `commit`, `rewind`, `finish`)."""
    del config
    return [
        {
            "name": "python",
            "description": (
                "White-box Workbench Python sandbox (zero execution-head mutation; preloaded: ctx, np, mujoco, math, json, Rotation). "
                "Call print(ctx.help()), print(ctx.help('kin/')), or print(ctx.help(search=...)) for concise API lookup."
            ),
            "parameters": _obj(
                {
                    "code": dict(_STRING, description="Python workbench script."),
                    "window_s": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number", "minimum": 0.0}},
                    "timeout_s": {"type": "number", "minimum": 1, "maximum": 120},
                    "start_checkpoint_artifact_id": _STRING,
                    "episode_id": _STRING,
                    "base_source": {
                        "type": "string",
                        "enum": ["current", "stage3_local", "retained", "anchored", "nominal"],
                    },
                    "extra_independent_joints": {"type": "array", "items": {"type": "string"}},
                    "knot_times_s": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 6,
                        "items": {"type": "number", "minimum": 0.0},
                    },
                },
                required=("code",),
            ),
        },
        {
            "name": "commit",
            "description": (
                "Atomic gate advancing execution head via native admission + checkpoint binding "
                "(or commit=False dry-run preview without mutating head/last_commit)."
            ),
            "parameters": _obj(
                {
                    "candidate_handle": _STRING,
                    "batch_ref": _STRING,
                    "candidate_id": _STRING,
                    "checkpoint_id": _STRING,
                    "requested_prefix_steps": {"type": "integer", "minimum": 1},
                    "prefix_steps": {"type": "integer", "minimum": 1},
                    "expected_head_revision": {"type": "integer", "minimum": 0},
                    "commit": {"type": "boolean"},
                    "episode_id": _STRING,
                    "goal_id": _STRING,
                }
            ),
        },
        {
            "name": "rewind",
            "description": "Rewind committed execution head to latest clean checkpoint strictly before before_reference_time_s.",
            "parameters": _obj(
                {
                    "before_reference_time_s": {"type": "number", "minimum": 0.0},
                    "reason": _STRING,
                    "expected_head_revision": {"type": "integer", "minimum": 0},
                    "episode_id": _STRING,
                    "evidence_refs": {"type": "array", "items": _STRING},
                },
                required=("before_reference_time_s", "reason"),
            ),
        },
        {
            "name": "finish",
            "description": "Independent unassisted replay, verification, and delivery manifest at task_end.",
            "parameters": _obj(
                {
                    "request_artifact_id": _STRING,
                    "prefix_receipt_artifact_ids": {"type": "array", "items": _STRING},
                    "episode_id": _STRING,
                }
            ),
        },
    ]


class GoalAdapter:
    """Solver-facing Goal adapter injected into WorkbenchContext (blocks self-verification & forged evidence)."""

    def __init__(self, tools: Any):
        self._tools = tools

    def _root_info(self) -> dict[str, Any]:
        return self._tools._resolve_goal_root_info()

    def _compact(self, st: Mapping[str, Any] | None) -> dict[str, Any]:
        if callable(getattr(self._tools, "compact_goal_state", None)):
            return self._tools.compact_goal_state(st) or {}
        return wg.compact_goal_state_summary(st) or {}

    def status(self) -> dict[str, Any]:
        st = wg.load_goal_state(self._tools.root, init_if_missing=True, root_goal_info=self._root_info())
        return self._compact(st)

    def get(self, goal_id: str | None = None) -> dict[str, Any] | None:
        st = self.status()
        if goal_id is None:
            return st
        for g in st.get("operational_goals") or ():
            if g.get("goal_id") == goal_id:
                return g
        return None

    def set_operational_goals(self, goals: Sequence[Mapping[str, Any]], *, replace: bool = True) -> dict[str, Any]:
        st = wg.set_operational_goals(
            self._tools.root, goals, replace=replace, root_goal_info=self._root_info()
        )
        return self._compact(st)

    def update_goal(self, goal_id: str, **kwargs: Any) -> dict[str, Any]:
        st = wg.update_goal(self._tools.root, goal_id, root_goal_info=self._root_info(), **kwargs)
        return self._compact(st)

    def _resolve_target_goal_id(self, goal_id: str | None) -> str:
        if goal_id is not None and str(goal_id).strip():
            return str(goal_id).strip()
        st = self.status()
        active = [
            g for g in (st.get("operational_goals") or ())
            if isinstance(g, Mapping) and g.get("status") != "superseded" and g.get("goal_id")
        ]
        if len(active) == 1:
            return str(active[0]["goal_id"])
        raise ValueError("goal_id is required when updating operational goal intent/contact_plan")

    def update_intent(self, goal_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
        gid = self._resolve_target_goal_id(goal_id)
        vis_refs = kwargs.pop("evidence_visual_refs", None)
        raw_intent = kwargs.pop("demonstration_intent", None)
        if raw_intent is None:
            cur_goal = self.get(gid) or {}
            prev_intent = (
                dict(cur_goal.get("demonstration_intent") or {})
                if isinstance(cur_goal.get("demonstration_intent"), Mapping)
                else {}
            )
            intent_fields = (
                "source_video_time_range",
                "inspected_visual_artifacts",
                "expected_interaction_summary",
                "actor_roles",
                "uncertainty_notes",
            )
            merged_intent = dict(prev_intent)
            for k in intent_fields:
                if k in kwargs:
                    merged_intent[k] = kwargs.pop(k)
            if vis_refs is not None and "inspected_visual_artifacts" not in merged_intent:
                merged_intent["inspected_visual_artifacts"] = vis_refs
            raw_intent = merged_intent
        return self.update_goal(
            gid,
            demonstration_intent=raw_intent,
            evidence_visual_refs=vis_refs,
            **kwargs,
        )

    def update_contact_plan(self, contact_plan: Any, **kwargs: Any) -> dict[str, Any]:
        gid = kwargs.pop("goal_id", None)
        if gid is None and isinstance(contact_plan, Mapping):
            gid = contact_plan.get("goal_id")
        eff_gid = self._resolve_target_goal_id(gid)
        return self.update_goal(eff_gid, contact_plan=contact_plan, **kwargs)

    def add_hypothesis(self, **kwargs: Any) -> dict[str, Any]:
        st = wg.add_hypothesis(self._tools.root, root_goal_info=self._root_info(), **kwargs)
        return wg.compact_goal_state_summary(st) or {}

    def falsify_hypothesis(self, hypothesis_id: str, **kwargs: Any) -> dict[str, Any]:
        st = wg.falsify_hypothesis(self._tools.root, hypothesis_id, root_goal_info=self._root_info(), **kwargs)
        return wg.compact_goal_state_summary(st) or {}

    def attach_goal(self, goal_id: str, **kwargs: Any) -> dict[str, Any]:
        st = wg.attach_goal(self._tools.root, goal_id, root_goal_info=self._root_info(), **kwargs)
        return wg.compact_goal_state_summary(st) or {}


def ingest_workbench_python_evidence(
    tools: Any,
    ctx: Any,
    *,
    head_rev: int,
    start_state_digest: str,
    before_batches: int = 0,
    before_receipts: int = 0,
    before_diffs: int = 0,
    before_batch_seq: int | None = None,
    before_receipt_seq: int | None = None,
    before_diff_seq: int | None = None,
) -> dict[str, int]:
    """[P0-2]: Trusted Harness auto-records real ``eval_native`` / ``show`` / ``diff_contacts`` receipts."""
    root_info = tools._resolve_goal_root_info()
    counts = {"batches": 0, "shows": 0, "contact_diffs": 0}

    if before_batch_seq is not None and callable(getattr(ctx, "batches_since", None)):
        batch_hist = list(ctx.batches_since(before_batch_seq))
    elif before_batch_seq is not None:
        raw_batches = list(getattr(ctx, "_batch_history", ()) or ())
        if any(isinstance(b, Mapping) and b.get("_batch_seq") is not None for b in raw_batches):
            batch_hist = [
                b for b in raw_batches
                if isinstance(b, Mapping) and b.get("_batch_seq") is not None and int(b["_batch_seq"]) >= int(before_batch_seq)
            ]
        else:
            batch_hist = raw_batches[before_batches:]
    else:
        batch_hist = list(getattr(ctx, "_batch_history", ()) or ())[before_batches:]
    rollouts_by_cid = getattr(ctx, "_rollouts_by_cid", {}) or {}
    batch_root = Path(getattr(ctx, "_batch_root", tools.root / "repair" / "workbench_batches"))
    recorded_batch_cands: dict[str, dict[str, Any]] = {}

    for bh in batch_hist:
        bref = str(bh.get("batch_ref") or "").strip() if isinstance(bh, Mapping) else ""
        if not bref:
            continue
        cand_entries: list[dict[str, Any]] = []
        if isinstance(bh.get("candidates"), Sequence):
            for c in bh["candidates"]:
                if isinstance(c, Mapping):
                    cand_entries.append(dict(c))
        if not cand_entries:
            for row in rollouts_by_cid.values():
                if getattr(row, "batch_ref", None) == bref:
                    cand_entries.append({
                        "candidate_id": getattr(row, "cid", ""),
                        "compiled_digest": getattr(row, "compiled_digest", ""),
                        "qualified": bool(getattr(row, "qualified", False)),
                        "horizon_complete": bool(getattr(row, "horizon_complete", False)),
                        "max_valid_time_s": getattr(row, "max_valid_time_s", None),
                        "window_s": getattr(row, "window_s", None),
                    })
        if not cand_entries:
            hp = batch_root / bref / "BATCH_HANDLE.json"
            if hp.is_file():
                try:
                    hdoc = read_strict_json(hp)
                    for cid_k, sm in (hdoc.get("scalar_index") or {}).items():
                        if isinstance(sm, Mapping):
                            cand_entries.append({
                                "candidate_id": str(sm.get("cid") or cid_k),
                                "compiled_digest": str(sm.get("compiled_digest") or ""),
                                "window_s": sm.get("window_s"),
                            })
                except (OSError, ValueError):
                    pass
        for c in cand_entries:
            cid_k = str(c.get("candidate_id") or c.get("cid") or "").strip()
            if cid_k:
                recorded_batch_cands[cid_k] = {"batch_ref": bref, "candidate_id": cid_k, **c}
        wg.record_batch_summary(
            tools.root,
            batch_ref=bref,
            head_revision=head_rev,
            start_state_digest=start_state_digest,
            backend="native",
            candidates=cand_entries,
            root_goal_info=root_info,
        )
        counts["batches"] += 1

    def _rget(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    raw_shows = getattr(ctx, "_show_receipts", None)
    if not isinstance(raw_shows, list):
        raw_shows = getattr(ctx, "_receipts", ()) or ()
    if before_receipt_seq is not None and callable(getattr(ctx, "show_receipts_since", None)) and isinstance(getattr(ctx, "_show_receipts", None), list):
        show_list = list(ctx.show_receipts_since(before_receipt_seq))
        if not show_list and raw_shows:
            # Support test mocks that append dicts directly to _show_receipts without receipt_seq
            show_list = [r for r in list(raw_shows)[before_receipts:] if _rget(r, "receipt_seq") is None]
    elif before_receipt_seq is not None and any(_rget(r, "receipt_seq") is not None for r in raw_shows):
        show_list = [
            r for r in raw_shows
            if _rget(r, "receipt_seq") is not None and int(_rget(r, "receipt_seq")) >= int(before_receipt_seq)
        ]
    else:
        show_list = list(raw_shows)[before_receipts:]
    for rec in show_list:
        rcid = str(_rget(rec, "candidate_id") or "").strip()
        rcdig = str(_rget(rec, "compiled_digest") or "").strip()
        if not rcdig and rcid and rcid in rollouts_by_cid:
            rcdig = str(getattr(rollouts_by_cid[rcid], "compiled_digest", None) or "").strip()
        if not rcdig:
            continue
        r_obj = rollouts_by_cid.get(rcid)
        bref = str(_rget(rec, "batch_ref") or getattr(r_obj, "batch_ref", None) or (recorded_batch_cands.get(rcid) or {}).get("batch_ref") or "")
        raw_sr = _rget(rec, "native_step_range")
        if isinstance(raw_sr, (list, tuple)) and len(raw_sr) == 2:
            step_range = [int(raw_sr[0]), int(raw_sr[1])]
        else:
            n_steps = getattr(r_obj, "native_steps", None)
            if n_steps is None and bref:
                hp = tools._find_batch_handle_path(bref)
                if hp is not None:
                    try:
                        hdoc = read_strict_json(hp)
                        cdir = Path(str(((hdoc.get("scalar_index") or {}).get(rcid) or {}).get("candidate_dir") or (hp.parent / "candidates" / rcid)))
                        meta_p = cdir / "STEP_SERIES_META.json"
                        if meta_p.is_file():
                            n_steps = int(read_strict_json(meta_p).get("n_steps") or 0) or None
                    except (OSError, ValueError, TypeError):
                        pass
            rec_times = _rget(rec, "times_s")
            step_range = (
                [0, int(n_steps)]
                if isinstance(n_steps, int) and n_steps > 0
                else ([0, len(rec_times)] if (rec_times is not None and len(rec_times) > 0) else None)
            )
        _t_raw = _rget(rec, "times_s")
        _s_raw = _rget(rec, "sampled_times_s")
        _m_raw = _rget(rec, "missing_times_s")
        from harness.pass1_loader import resolve_hand_reference_provenance_for_tools

        _hand_prov = resolve_hand_reference_provenance_for_tools(tools, scene=getattr(ctx, "_scene", None))
        wg.record_show_visual_evidence(
            tools.root,
            candidate_id=rcid or "unknown",
            compiled_digest=rcdig,
            artifact_id=str(_rget(rec, "artifact_id") or ""),
            path=str(_rget(rec, "path") or "") or None,
            views=list(_rget(rec, "views") or ()),
            times_s=list(_t_raw) if _t_raw is not None else [],
            compare=list(_rget(rec, "compare") or ()),
            columns=list(_rget(rec, "columns") or ()),
            sampled_times_s=list(_s_raw) if _s_raw is not None else [],
            missing_times_s=list(_m_raw) if _m_raw is not None else [],
            camera_fallback=_rget(rec, "camera_fallback"),
            is_three_way_complete=_rget(rec, "is_three_way_complete"),
            hand_3d_gt_available=bool(_hand_prov["hand_3d_gt_available"]),
            contact_plan_digest=_rget(rec, "contact_plan_digest"),
            head_revision=head_rev,
            start_state_digest=start_state_digest,
            batch_ref=bref,
            native_step_range=step_range,
        )
        counts["shows"] += 1

    if before_diff_seq is not None and callable(getattr(ctx, "contact_diffs_since", None)):
        diff_list = list(ctx.contact_diffs_since(before_diff_seq))
    else:
        raw_diffs = list(getattr(ctx, "_contact_diff_receipts", ()) or ())
        if before_diff_seq is not None and any(isinstance(d, Mapping) and d.get("_diff_seq") is not None for d in raw_diffs):
            diff_list = [
                d for d in raw_diffs
                if isinstance(d, Mapping) and d.get("_diff_seq") is not None and int(d["_diff_seq"]) >= int(before_diff_seq)
            ]
        else:
            diff_list = raw_diffs[before_diffs:]
    for drec in diff_list:
        if not isinstance(drec, Mapping):
            continue
        # Only physically simulated, explicitly candidate-bound contact diffs may enter
        # candidate contact evidence. Unbound show('actual'), unevaluated Candidate shows,
        # staged/geometric diagnostics, and orphan diffs without an explicit compiled_digest
        # are NEVER attributed to another candidate (no blind sole_cand fallback).
        if drec.get("sim_measured") is not True:
            continue
        if drec.get("source") == "show" and drec.get("sim_bound_candidate") is not True:
            continue
        summary_m = drec.get("summary") if isinstance(drec.get("summary"), Mapping) else {}
        dcdig = str(drec.get("compiled_digest") or summary_m.get("compiled_digest") or "").strip()
        dcid = str(drec.get("candidate_id") or summary_m.get("candidate_id") or "").strip()
        if not dcdig and dcid and dcid in rollouts_by_cid:
            dcdig = str(getattr(rollouts_by_cid[dcid], "compiled_digest", None) or "").strip()
        if not dcdig:
            continue
        r_obj = rollouts_by_cid.get(dcid)
        bref = str(drec.get("batch_ref") or getattr(r_obj, "batch_ref", None) or (recorded_batch_cands.get(dcid) or {}).get("batch_ref") or "")
        miss_cnt = drec.get("missing_count")
        if miss_cnt is None:
            miss_cnt = drec.get("n_missing_planned")
        if miss_cnt is None and "missing" in drec:
            miss_cnt = len(drec.get("missing") or ())
        if miss_cnt is None and "missing_planned" in drec:
            miss_cnt = len(drec.get("missing_planned") or ())
        if miss_cnt is None and "missing_planned_count" in summary_m:
            miss_cnt = summary_m.get("missing_planned_count")

        extra_cnt = drec.get("unexpected_extra_count")
        if extra_cnt is None:
            extra_cnt = drec.get("n_unplanned_active")
        if extra_cnt is None and "unexpected_extra" in drec:
            extra_cnt = len(drec.get("unexpected_extra") or ())
        if extra_cnt is None and "unplanned_active" in drec:
            extra_cnt = len(drec.get("unplanned_active") or ())
        if extra_cnt is None and "unplanned_active_count" in summary_m:
            extra_cnt = summary_m.get("unplanned_active_count")

        est_cnt = drec.get("established_count")
        if est_cnt is None:
            est_cnt = drec.get("n_established")
        if est_cnt is None and "established" in drec:
            est_cnt = len(drec.get("established") or ())
        if est_cnt is None and "load_bearing" in drec:
            est_cnt = len(drec.get("load_bearing") or ())

        loaded_cnt = drec.get("loaded_established_count")
        if loaded_cnt is None:
            loaded_cnt = drec.get("n_load_bearing")
        if loaded_cnt is None and "load_bearing" in drec:
            loaded_cnt = len(drec.get("load_bearing") or ())

        gap_cnt = drec.get("gap_satisfied_count")
        if gap_cnt is None:
            gap_cnt = drec.get("n_near_gap")
        if gap_cnt is None and "near_gap" in drec:
            gap_cnt = len(drec.get("near_gap") or ())

        sim_times = drec.get("sim_sampled_times_s") or drec.get("sampled_times_s")
        ref_tr = drec.get("reference_time_range")
        if ref_tr is None and isinstance(sim_times, Sequence) and not isinstance(sim_times, (str, bytes)) and len(sim_times) > 0:
            t_floats = [float(x) for x in sim_times if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if t_floats:
                ref_tr = [min(t_floats), max(t_floats)]

        src_trust = str(drec.get("source_trust") or "").strip()
        if not src_trust:
            src_trust = "native_sim" if (drec.get("sim_measured") is True) else "kinematic_forecast"
        if drec.get("sim_measured") is not True:
            src_trust = "unmeasured_geometric_only"

        diff_passed = drec.get("diff_passed")
        if diff_passed is None and miss_cnt is not None and extra_cnt is not None:
            has_pos = (
                (est_cnt is not None and int(est_cnt) > 0)
                or (gap_cnt is not None and int(gap_cnt) > 0)
            )
            diff_passed = (
                src_trust == "native_sim"
                and int(miss_cnt) == 0
                and int(extra_cnt) == 0
                and has_pos
            )
        elif src_trust != "native_sim":
            diff_passed = False
        wg.record_preaim_diff_evidence(
            tools.root,
            candidate_id=dcid or "unknown",
            compiled_digest=dcdig,
            contact_plan=drec.get("contact_plan"),
            contact_plan_digest=drec.get("contact_plan_digest") or summary_m.get("contact_plan_digest"),
            artifact_id=str(drec.get("artifact_id") or ("art_cdiff_" + digest(dict(drec))[:16])),
            goal_id=drec.get("goal_id"),
            head_revision=head_rev,
            start_state_digest=start_state_digest,
            batch_ref=bref,
            native_step_range=drec.get("native_step_range"),
            reference_time_range=ref_tr,
            sampled_times_s=sim_times if isinstance(sim_times, Sequence) and not isinstance(sim_times, (str, bytes)) else None,
            source_trust=src_trust,
            contact_diff_source_channel=str(drec.get("source_channel") or "") or None,
            established_count=est_cnt,
            loaded_established_count=loaded_cnt,
            missing_count=miss_cnt,
            unexpected_extra_count=extra_cnt,
            near_approach_count=drec.get("near_approach_count"),
            gap_satisfied_count=gap_cnt,
            diff_passed=diff_passed,
            diff_digest=drec.get("diff_digest"),
            diff_summary=drec.get("diff_summary") or summary_m or None,
            root_goal_info=root_info,
        )
        counts["contact_diffs"] += 1

    return counts
