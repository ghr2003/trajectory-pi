"""Minimal pass1.task_criteria.v1 validator extracted for Pass 1."""
from __future__ import annotations

import copy
import math
from typing import Any
import numpy as np

TASK_CRITERIA_SCHEMA = "pass1.task_criteria.v1"
CRITERION_KINDS = frozenset({
    "pair_contact_and_slide", "relative_pose_alignment", "support_stability",
    "impact_or_impulse_event", "sustained_transport_clearance",
})
PAIR_CRITERION_KINDS = frozenset({"pair_contact_and_slide", "relative_pose_alignment", "impact_or_impulse_event"})
SINGLE_ENTITY_CRITERION_KINDS = frozenset({"support_stability", "sustained_transport_clearance"})
THRESHOLD_SPECS: dict[str, dict[str, tuple[str, str]]] = {
    "pair_contact_and_slide": {
        "min_contact_force_coverage": ("contact_force_coverage", "ge"), "min_longest_contact_s": ("longest_contact_s", "ge"),
        "min_force_slide_mm": ("force_slide_mm", "ge"), "min_force_slide_ratio": ("force_slide_ratio", "ge"),
        "min_working_slide_ratio": ("working_slide_ratio", "ge"), "min_debounced_loaded_reversals": ("debounced_loaded_reversals", "ge"),
        "max_p90_gap_mm": ("p90_gap_mm", "le"), "max_median_gap_mm": ("median_gap_mm", "le"),
        "min_working_region_load_fraction": ("working_region_load_fraction", "ge"),
        "min_capped_motion_coverage": ("capped_motion_coverage", "ge"),
        "min_debounced_capped_motion_coverage": ("debounced_capped_motion_coverage", "ge"),
        "min_working_capped_motion_coverage": ("working_capped_motion_coverage", "ge"),
    },
    "relative_pose_alignment": {
        "max_min_horizontal_dist_m": ("min_horizontal_dist_m", "le"), "max_min_3d_dist_m": ("min_3d_dist_m", "le"),
        "min_height_above_b_m": ("max_height_above_b_m", "ge"), "max_height_above_b_m": ("max_height_above_b_m", "le"),
        "min_mean_height_above_b_m": ("mean_height_above_b_m", "ge"), "max_mean_height_above_b_m": ("mean_height_above_b_m", "le"),
        "min_tilt_from_vertical_rad": ("max_tilt_from_vertical_rad", "ge"), "max_tilt_from_vertical_rad": ("max_tilt_from_vertical_rad", "le"),
        "max_rel_pos_err_m": ("max_rel_pos_err_m", "le"), "max_rel_rot_err_rad": ("max_rel_rot_err_rad", "le"),
    },
    "support_stability": {
        "max_pos_err_m": ("max_pos_err_m", "le"), "max_rot_err_rad": ("max_rot_err_rad", "le"),
        "max_angvel_rad_s": ("max_angvel_rad_s", "le"), "max_linvel_m_s": ("max_linvel_m_s", "le"),
        "max_support_normal_force_n": ("max_support_normal_force_n", "le"),
        "max_support_force_weight_ratio": ("max_support_force_weight_ratio", "le"),
        "min_hand_contact_fraction": ("hand_contact_fraction", "ge"),
        "max_post_settle_linvel_m_s": ("post_settle_max_linvel_m_s", "le"),
        "max_post_settle_angvel_rad_s": ("post_settle_max_angvel_rad_s", "le"),
        "max_late_recontact_force_n": ("late_recontact_max_force_n", "le"),
        "max_late_recontact_impulse_ns": ("late_recontact_impulse_n_s", "le"),
    },
    "impact_or_impulse_event": {
        "min_peak_contact_force_n": ("peak_contact_force_n", "ge"),
        "min_contact_event_count": ("contact_event_count", "ge"),
        "min_total_normal_impulse_ns": ("total_normal_impulse_ns", "ge"),
        "max_min_gap_mm": ("min_gap_mm", "le"),
    },
    "sustained_transport_clearance": {
        "max_support_contact_fraction": ("support_contact_fraction", "le"),
        "max_support_contact_force_n": ("max_support_contact_force_n", "le"),
        "min_height_above_support_m": ("min_height_above_support_m", "ge"),
    },
}
THRESHOLD_PARAM_KEYS: dict[str, frozenset[str]] = {"support_stability": frozenset({"entity_weight_n"})}


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, bool) and math.isfinite(float(val))


def _clean_float(val: Any) -> float:
    fv = float(val)
    return 0.0 if fv == 0.0 else fv


def _nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def validate_task_criteria_v1(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise ValueError(f"{TASK_CRITERIA_SCHEMA} must be a JSON object, got {type(doc).__name__}")
    if doc.get("schema") != TASK_CRITERIA_SCHEMA:
        raise ValueError(f"Expected schema == {TASK_CRITERIA_SCHEMA!r}, got {doc.get('schema')!r}")
    frames = doc.get("reviewed_rgb_frames")
    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError("reviewed_rgb_frames must be a non-empty list")
    norm_frames = []
    for idx, entry in enumerate(frames):
        if not isinstance(entry, dict):
            raise ValueError(f"reviewed_rgb_frames[{idx}] must be an object")
        has_fi = "frame_index" in entry and entry["frame_index"] is not None
        has_ts = "time_s" in entry and entry["time_s"] is not None
        if not has_fi and not has_ts:
            raise ValueError(f"reviewed_rgb_frames[{idx}] must include frame_index or time_s")
        ne = dict(entry)
        if has_fi:
            if type(entry["frame_index"]) is not int or entry["frame_index"] < 0:
                raise ValueError(f"reviewed_rgb_frames[{idx}].frame_index must be >= 0 int")
        if has_ts:
            if not _is_finite_number(entry["time_s"]) or float(entry["time_s"]) < 0.0:
                raise ValueError(f"reviewed_rgb_frames[{idx}].time_s must be >= 0 finite")
            ne["time_s"] = _clean_float(entry["time_s"])
        if not _nonempty_str(entry.get("observation")):
            raise ValueError(f"reviewed_rgb_frames[{idx}].observation must be non-empty")
        ne["observation"] = entry["observation"].strip()
        norm_frames.append(ne)
    raw_criteria = doc.get("criteria")
    if not isinstance(raw_criteria, list) or len(raw_criteria) == 0:
        raise ValueError("criteria must be a non-empty list")
    seen_ids, norm_criteria = set(), []
    for idx, item in enumerate(raw_criteria):
        if not isinstance(item, dict) or not _nonempty_str(item.get("criterion_id")):
            raise ValueError(f"criteria[{idx}].criterion_id must be a non-empty string")
        cid = item["criterion_id"].strip()
        if cid in seen_ids:
            raise ValueError(f"Duplicate criterion_id: {cid!r}")
        seen_ids.add(cid)
        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in CRITERION_KINDS:
            raise ValueError(f"criteria[{idx}].kind={kind!r} is unsupported")
        win = item.get("window_s")
        if not isinstance(win, (list, tuple)) or len(win) != 2 or not all(_is_finite_number(x) for x in win):
            raise ValueError(f"criteria[{idx}].window_s must be 2 finite numbers")
        s0, s1 = _clean_float(win[0]), _clean_float(win[1])
        if not (s1 > s0):
            raise ValueError(f"criteria[{idx}].window_s requires end_s > start_s")
        ents = item.get("entities")
        if not isinstance(ents, (list, tuple)) or not ents or any(not _nonempty_str(e) for e in ents):
            raise ValueError(f"criteria[{idx}].entities must be non-empty strings")
        n_ents = [e.strip() for e in ents]
        if kind in PAIR_CRITERION_KINDS and len(n_ents) != 2:
            raise ValueError(f"criteria[{idx}] kind={kind!r} requires 2 entities")
        if kind in SINGLE_ENTITY_CRITERION_KINDS and len(n_ents) != 1:
            raise ValueError(f"criteria[{idx}] kind={kind!r} requires 1 entity")
        th = item.get("thresholds")
        if not isinstance(th, dict) or not th:
            raise ValueError(f"criteria[{idx}].thresholds must be non-empty")
        allowed_checks, allowed_params = THRESHOLD_SPECS[kind], THRESHOLD_PARAM_KEYS.get(kind, frozenset())
        norm_th, chk = {}, 0
        for tk, tv in th.items():
            if not isinstance(tk, str) or (tk not in allowed_checks and tk not in allowed_params) or not _is_finite_number(tv):
                raise ValueError(f"criteria[{idx}].thresholds[{tk!r}] invalid")
            fv = _clean_float(tv)
            if tk == "entity_weight_n" and fv <= 0.0:
                raise ValueError("entity_weight_n must be positive")
            if tk in allowed_checks:
                chk += 1
            norm_th[tk] = fv
        if chk == 0:
            raise ValueError(f"criteria[{idx}].thresholds needs a checkable threshold")
        ev = item.get("source_frame_evidence")
        if isinstance(ev, str):
            if not ev.strip():
                raise ValueError("empty source_frame_evidence")
            norm_ev = ev.strip()
        elif isinstance(ev, list) and ev:
            norm_ev = []
            for ev_i in ev:
                if isinstance(ev_i, str) and ev_i.strip():
                    norm_ev.append(ev_i.strip())
                elif type(ev_i) is int and ev_i >= 0:
                    norm_ev.append(ev_i)
                elif isinstance(ev_i, dict) and ev_i:
                    norm_ev.append(copy.deepcopy(ev_i))
                else:
                    raise ValueError("invalid source_frame_evidence item")
        else:
            raise ValueError("source_frame_evidence must be non-empty")
        if not _nonempty_str(item.get("rationale")):
            raise ValueError("rationale must be non-empty")
        req = item.get("required", True)
        if type(req) is not bool:
            raise ValueError("required must be bool")
        ni = copy.deepcopy(item)
        ni.update(criterion_id=cid, kind=kind, window_s=[s0, s1], entities=n_ents, thresholds=norm_th,
                  source_frame_evidence=norm_ev, rationale=item["rationale"].strip(), required=req,
                  working_region=item.get("working_region").strip() if isinstance(item.get("working_region"), str) else None,
                  reference_baseline=copy.deepcopy(item.get("reference_baseline")) if item.get("reference_baseline") is not None else None)
        norm_criteria.append(ni)
    out = copy.deepcopy(doc)
    out["schema"] = TASK_CRITERIA_SCHEMA
    out["reviewed_rgb_frames"] = norm_frames
    out["criteria"] = norm_criteria
    return out
