"""SSOT preflight alignment between NativeContractEvaluator, finish tool output, and frozen FINAL_REVIEW.

This module delegates directly to ``core.frozen.final_review.phase_review`` and frozen
``evaluation.json`` ``physical_limits`` so candidates that are mathematically guaranteed to fail
independent ``FINAL_REVIEW.json`` are surfaced immediately during ``eval_native`` rather than
only after commit + full replay + blind visual review.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


_WRIST_FIELD_BY_SUFFIX: dict[str, tuple[str, str]] = {
    "force_norm": ("force_norm_n", "N"),
    "torque_norm": ("torque_norm_nm", "N*m"),
}


def _finite_float(value: Any) -> float | None:
    """Return finite float, strictly rejecting bool, None, NaN, and Inf."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.number)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def _to_numpy_2d(value: Any) -> np.ndarray:
    arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    if arr.ndim >= 1 and arr.shape[0] == 1:
        arr = arr[0]
    return np.asarray(arr)


def _metric_span_meta(
    contract: Mapping[str, Any],
    grace_s: float,
) -> dict[str, dict[str, Any]]:
    """Map every metric emitted by ``phase_review`` to exact core bounds and component condition IDs."""
    from core.frozen.phase_interactions import (
        _bimanual_overlap_segments,
        core_bounds,
        hand_load_conditions,
        interaction_spans,
    )

    meta: dict[str, dict[str, Any]] = {}
    entities = contract.get("entities") or {}
    for entity, phases in entities.items():
        bm_spans: list[dict[str, Any]] = []
        bm_cond_ids: list[list[str]] = []
        for span in interaction_spans(phases):
            role = span["interaction"]["role"]
            lo, hi = float(span["reference_times_s"][0]), float(span["reference_times_s"][1])
            c_lo, c_hi = core_bounds(span, grace_s)
            c_lo_f, c_hi_f = float(c_lo), float(c_hi)
            conds = hand_load_conditions(entity, span)
            cond_ids = [cid for cid, _ in conds]
            if role == "bimanual_grasp":
                bm_spans.append(span)
                bm_cond_ids.append(cond_ids)
            for cid in cond_ids:
                meta[cid] = {
                    "kind": "pointwise",
                    "bounds": (c_lo_f, c_hi_f, lo, hi),
                    "source_cids": [cid],
                }
                meta[f"{cid}:coverage"] = {
                    "kind": "coverage",
                    "bounds": (c_lo_f, c_hi_f, lo, hi),
                    "source_cids": [cid],
                }
            if role == "grasp" and cond_ids:
                grasp_prefix = cond_ids[0].rsplit(":", 1)[0]
                meta[f"{grasp_prefix}:simultaneous_coverage"] = {
                    "kind": "simultaneous_coverage",
                    "bounds": (c_lo_f, c_hi_f, lo, hi),
                    "source_cids": list(cond_ids),
                }
        if bm_spans:
            for lo, hi, active_indices in _bimanual_overlap_segments(bm_spans):
                c_lo, c_hi = core_bounds({"reference_times_s": [lo, hi]}, grace_s)
                seg_ordinals = sorted({
                    p
                    for idx in active_indices
                    for p in bm_spans[idx]["phase_indices"]
                    if float(phases[p]["reference_times_s"][1]) > lo + 1e-12
                    and float(phases[p]["reference_times_s"][0]) < hi - 1e-12
                })
                seg_ordinal = seg_ordinals[0] if seg_ordinals else bm_spans[active_indices[0]]["phase_indices"][0]
                hand_groups = [bm_cond_ids[idx] for idx in active_indices if bm_cond_ids[idx]]
                meta[f"phase:{entity}:{seg_ordinal}:bimanual_grasp:opposition"] = {
                    "kind": "bimanual_opposition",
                    "bounds": (float(c_lo), float(c_hi), float(lo), float(hi)),
                    "hand_groups": hand_groups,
                    "source_cids": [cid for g in hand_groups for cid in g],
                }
        stat_ranges = [
            (float(ph["reference_times_s"][0]), float(ph["reference_times_s"][1]), idx == len(phases) - 1)
            for idx, ph in enumerate(phases)
            if ph.get("stationary")
        ]
        if stat_ranges:
            s_lo = min(r[0] for r in stat_ranges)
            s_hi = max(r[1] for r in stat_ranges)
            for suffix in ("position_error", "rotation_error"):
                meta[f"phase:{entity}:stationary:{suffix}"] = {
                    "kind": "stationary",
                    "bounds": (s_lo, s_hi, s_lo, s_hi),
                    "stat_ranges": stat_ranges,
                    "source_cids": [f"object:{entity}:{suffix}"],
                }
        for idx, ph in enumerate(phases):
            if ph.get("ballistic"):
                lo, hi = float(ph["reference_times_s"][0]), float(ph["reference_times_s"][1])
                c_lo, c_hi = core_bounds(ph, grace_s)
                cid = f"phase:{entity}:{idx}:ballistic"
                meta[cid] = {
                    "kind": "pointwise",
                    "bounds": (float(c_lo), float(c_hi), lo, hi),
                    "source_cids": [cid],
                }
    return meta


def _earliest_irreversible_coverage_step(
    core_idx: np.ndarray,
    sat_core: np.ndarray,
    cutoff: float,
) -> int:
    """Return earliest local step in ``core_idx`` where achieving ``cutoff`` becomes impossible."""
    n = int(core_idx.size)
    if n == 0:
        return 0
    cum_sat = np.cumsum(np.asarray(sat_core, dtype=np.int64))
    rem = (n - 1) - np.arange(n, dtype=np.int64)
    needed = float(cutoff) * float(n) - 1e-12
    irrev = np.flatnonzero((cum_sat + rem) < needed)
    if irrev.size > 0:
        return int(core_idx[int(irrev[0])])
    return int(core_idx[0])


def _resolve_phase_violation_step(
    *,
    meta_entry: Mapping[str, Any],
    row: Mapping[str, Any],
    clock: np.ndarray,
    cond_by_id: Mapping[str, Mapping[str, Any]],
) -> int:
    """Compute exact earliest step causing failure or unknown status (prevents checkpoint poisoning)."""
    kind = str(meta_entry["kind"])
    c_lo, c_hi, _, _ = meta_entry["bounds"]
    if kind == "stationary":
        mask = np.zeros(clock.shape[0], dtype=bool)
        for lo, hi, is_last in meta_entry.get("stat_ranges") or ():
            mask |= (clock >= lo) & ((clock <= hi) if is_last else (clock < hi))
    else:
        mask = (clock >= c_lo) & (clock <= c_hi)
    core_idx = np.flatnonzero(mask)
    if core_idx.size == 0:
        return 0

    is_unknown = row.get("passed") is None
    source_cids = list(meta_entry.get("source_cids") or ())

    if is_unknown:
        known_all = np.ones(core_idx.size, dtype=bool)
        for cid in source_cids:
            c = cond_by_id.get(cid)
            if c is not None:
                known_all &= np.asarray(c["known"], dtype=bool)[core_idx]
        bad = np.flatnonzero(~known_all)
        return int(core_idx[int(bad[0])]) if bad.size > 0 else int(core_idx[0])

    if kind == "coverage":
        cid = source_cids[0]
        c = cond_by_id.get(cid)
        if c is not None:
            thr = next((x for x in c["thresholds"] if x is not None), 0.0)
            sat_core = np.asarray(c["values"], dtype=np.float64)[core_idx] >= float(thr)
            cutoff = float(row.get("threshold") or 0.0)
            return _earliest_irreversible_coverage_step(core_idx, sat_core, cutoff)
        return int(core_idx[0])

    if kind == "simultaneous_coverage":
        sat_list = []
        for cid in source_cids:
            c = cond_by_id.get(cid)
            if c is not None:
                thr = next((x for x in c["thresholds"] if x is not None), 0.0)
                sat_list.append(np.asarray(c["values"], dtype=np.float64)[core_idx] >= float(thr))
        if sat_list:
            sat_core = np.logical_and.reduce(sat_list)
            cutoff = float(row.get("threshold") or 0.0)
            return _earliest_irreversible_coverage_step(core_idx, sat_core, cutoff)
        return int(core_idx[0])

    if kind == "bimanual_opposition":
        hand_sats = []
        for group in meta_entry.get("hand_groups") or ():
            g_sats = []
            for cid in group:
                c = cond_by_id.get(cid)
                if c is not None:
                    thr = next((x for x in c["thresholds"] if x is not None), 0.0)
                    g_sats.append(np.asarray(c["values"], dtype=np.float64)[core_idx] >= float(thr))
            if g_sats:
                hand_sats.append(np.logical_and.reduce(g_sats))
        if len(hand_sats) >= 2:
            sat_core = np.sum(np.stack(hand_sats, axis=0), axis=0) >= 2
        else:
            sat_core = np.zeros(core_idx.size, dtype=bool)
        cutoff = float(row.get("threshold") or 0.0)
        return _earliest_irreversible_coverage_step(core_idx, sat_core, cutoff)

    # Pointwise (ballistic / stationary / hand_load minimum): earliest failing step inside core.
    ok_all = np.ones(core_idx.size, dtype=bool)
    for cid in source_cids:
        c = cond_by_id.get(cid)
        if c is not None:
            ok_all &= np.asarray(c["ok"], dtype=bool)[core_idx]
    bad = np.flatnonzero(~ok_all)
    return int(core_idx[int(bad[0])]) if bad.size > 0 else int(core_idx[0])


def evaluate_contained_phase_review(
    arrays: Mapping[str, Any],
    spec: Mapping[str, Any],
    trace_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run frozen ``phase_review`` on ``arrays`` and enforce ONLY spans fully contained in the slice.

    Partial prefixes (span ends past ``clock[-1]``) and cross-seam continuations (span core starts
    before ``clock[0]``) are never falsely failed here; only spans whose entire ``span_core``
    interval lies inside ``[clock[0], clock[-1]]`` can produce blocking ``failed_conditions`` or
    ``unknown_conditions``.
    """
    contract = (spec.get("config") or {}).get("phase_interaction_contract")
    if not isinstance(contract, Mapping) or not contract.get("entities") or not trace_rows:
        return {"status": "skipped", "contained_conditions": [], "failed_conditions": [], "unknown_conditions": []}

    raw_cids = arrays.get("condition_ids")
    cids = [str(c) for c in (raw_cids.tolist() if hasattr(raw_cids, "tolist") else (raw_cids or ()))]
    if not cids:
        return {"status": "skipped", "contained_conditions": [], "failed_conditions": [], "unknown_conditions": []}

    required_keys = (
        "condition_active",
        "condition_known",
        "condition_values",
        "condition_thresholds",
        "condition_ok",
        "reference_times_s",
    )
    if any(arrays.get(k) is None for k in required_keys):
        return {"status": "skipped", "contained_conditions": [], "failed_conditions": [], "unknown_conditions": []}

    clock = np.asarray(_to_numpy_2d(arrays["reference_times_s"]), dtype=np.float64).reshape(-1)
    if clock.size == 0 or not np.all(np.isfinite(clock)):
        return {"status": "skipped", "contained_conditions": [], "failed_conditions": [], "unknown_conditions": []}

    act_np = np.asarray(_to_numpy_2d(arrays["condition_active"]), dtype=bool)
    known_np = np.asarray(_to_numpy_2d(arrays["condition_known"]), dtype=bool)
    vals_np = np.asarray(_to_numpy_2d(arrays["condition_values"]), dtype=np.float64)
    thrs_np = np.asarray(_to_numpy_2d(arrays["condition_thresholds"]), dtype=np.float64)
    ok_np = np.asarray(_to_numpy_2d(arrays["condition_ok"]), dtype=bool)

    grace_s = _finite_float((spec.get("phase_evaluation") or {}).get("contact_transition_grace_s", 0.0))
    if grace_s is None:
        grace_s = 0.0

    conditions: list[dict[str, Any]] = []
    cond_by_id: dict[str, dict[str, Any]] = {}
    for ci, cid in enumerate(cids):
        if ci >= act_np.shape[-1]:
            continue
        thr_col = thrs_np[:, ci]
        c_row = {
            "condition_id": cid,
            "active": act_np[:, ci],
            "known": known_np[:, ci],
            "values": vals_np[:, ci],
            "thresholds": [float(v) if math.isfinite(float(v)) else None for v in thr_col],
            "ok": ok_np[:, ci],
        }
        conditions.append(c_row)
        cond_by_id[cid] = c_row

    from core.frozen.final_review import phase_review

    try:
        rows = phase_review(conditions, contract, clock, grace_s)
    except ValueError as exc:
        return {
            "status": "error",
            "error": f"frozen phase_review rejected condition inputs: {exc}",
            "contained_conditions": [],
            "failed_conditions": [],
            "unknown_conditions": [],
        }

    span_meta = _metric_span_meta(contract, grace_s)
    ref_start_s = float(clock[0])
    ref_end_s = float(clock[-1])
    tol = 1e-9

    contained: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    for row in rows:
        metric = str(row["metric"])
        m_entry = span_meta.get(metric)
        if m_entry is None:
            continue
        c_lo, c_hi, span_lo, span_hi = m_entry["bounds"]
        if not (ref_start_s <= c_lo + tol and ref_end_s >= c_hi - tol):
            continue
        if m_entry["kind"] == "stationary":
            core_mask = np.zeros(clock.shape[0], dtype=bool)
            for lo, hi, is_last in m_entry.get("stat_ranges") or ():
                core_mask |= (clock >= lo) & ((clock <= hi) if is_last else (clock < hi))
        else:
            core_mask = (clock >= c_lo) & (clock <= c_hi)
        if not np.any(core_mask):
            continue

        viol_step = _resolve_phase_violation_step(
            meta_entry=m_entry,
            row=row,
            clock=clock,
            cond_by_id=cond_by_id,
        )
        entry = {
            "metric": metric,
            "status": row.get("status"),
            "value": _finite_float(row.get("value")),
            "threshold": _finite_float(row.get("threshold")),
            "comparison": row.get("comparison"),
            "unit": row.get("unit"),
            "passed": row.get("passed"),
            "span_reference_s": [round(span_lo, 6), round(span_hi, 6)],
            "core_reference_s": [round(c_lo, 6), round(c_hi, 6)],
            "first_violation_step": viol_step,
            "source": "frozen_phase_review",
        }
        contained.append(entry)
        if row.get("passed") is False or row.get("passed") is None:
            tr = trace_rows[min(viol_step, len(trace_rows) - 1)]
            obs = tr.get("observation") if isinstance(tr.get("observation"), Mapping) else {}
            ref_t = _finite_float(tr.get("reference_time_s"))
            if ref_t is None:
                ref_t = float(clock[min(viol_step, clock.size - 1)])
            act_t = _finite_float(obs.get("time_s"))
            if act_t is None:
                act_t = 0.0
            nat_step = int(tr.get("native_step", viol_step))
            val = entry["value"]
            thr = entry["threshold"]
            cmp_op = str(row.get("comparison") or "ge")
            unit = str(row.get("unit") or "")
            val_str = f"{val:.4f}" if val is not None else "unknown"
            thr_str = f"{thr:.4f}" if thr is not None else str(thr)
            is_unk = row.get("passed") is None
            detail_entry = {
                **entry,
                "local_step": viol_step,
                "step_index": viol_step,
                "native_step": nat_step,
                "reference_time_s": round(ref_t, 6),
                "actual_time_s": round(act_t, 6),
                "reason": (
                    f"{metric} returned unknown in frozen phase_review over [{span_lo:.3f}..{span_hi:.3f}s] "
                    f"(first unknown at step={viol_step}, ref_t={ref_t:.4f}s)"
                    if is_unk
                    else (
                        f"{metric} failed frozen phase_review over [{span_lo:.3f}..{span_hi:.3f}s] "
                        f"(core [{c_lo:.3f}..{c_hi:.3f}s], irreversible at step={viol_step}): "
                        f"value={val_str} (require {cmp_op} {thr_str} {unit})".strip()
                    )
                ),
            }
            if is_unk:
                unknown.append(detail_entry)
            else:
                failed.append(detail_entry)

    return {
        "status": "available",
        "contained_conditions": contained,
        "failed_conditions": failed,
        "unknown_conditions": unknown,
    }


def evaluate_physical_limits_preflight(
    trace_rows: Sequence[Mapping[str, Any]],
    physical_limits: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Check frozen ``evaluation.json`` ``physical_limits`` directly on native ``trace_rows``.

    Only enforces monotonic upper-bound ``max`` predicates (``le`` / ``lt``) on observed
    ``wrist:<side>:force_norm`` and ``wrist:<side>:torque_norm`` samples inside the predicate's
    reference window: once a sample exceeds the bound, the full-window ``max`` is mathematically
    guaranteed to fail ``FINAL_REVIEW.json``.
    """
    wrist_max_force: dict[str, float] = {}
    wrist_max_torque: dict[str, float] = {}

    if not trace_rows:
        return {
            "status": "skipped",
            "failed_conditions": [],
            "wrist_max_force_by_hand": wrist_max_force,
            "wrist_max_torque_by_hand": wrist_max_torque,
        }

    for row in trace_rows:
        if not isinstance(row, Mapping):
            continue
        obs = row.get("observation") if isinstance(row.get("observation"), Mapping) else {}
        hands = obs.get("hands") if isinstance(obs.get("hands"), Mapping) else {}
        for side, hdata in hands.items():
            if not isinstance(hdata, Mapping):
                continue
            ww = hdata.get("weld_wrench") if isinstance(hdata.get("weld_wrench"), Mapping) else None
            if not ww or ww.get("status") != "known":
                continue
            fn = _finite_float(ww.get("force_norm_n"))
            if fn is not None:
                cur = wrist_max_force.get(str(side))
                if cur is None or fn > cur:
                    wrist_max_force[str(side)] = fn
            tn = _finite_float(ww.get("torque_norm_nm"))
            if tn is not None:
                cur = wrist_max_torque.get(str(side))
                if cur is None or tn > cur:
                    wrist_max_torque[str(side)] = tn

    if not physical_limits:
        return {
            "status": "available",
            "failed_conditions": [],
            "wrist_max_force_by_hand": {k: round(v, 6) for k, v in wrist_max_force.items()},
            "wrist_max_torque_by_hand": {k: round(v, 6) for k, v in wrist_max_torque.items()},
        }

    failed: list[dict[str, Any]] = []
    for pred in physical_limits:
        if not isinstance(pred, Mapping):
            continue
        metric = str(pred.get("metric") or "")
        parts = metric.split(":")
        if len(parts) != 3 or parts[0] != "wrist" or parts[2] not in _WRIST_FIELD_BY_SUFFIX:
            continue
        reducer = str(pred.get("reducer") or "")
        comparison = str(pred.get("comparison") or "")
        if reducer != "max" or comparison not in ("le", "lt"):
            continue
        limit = _finite_float(pred.get("value"))
        if limit is None:
            continue
        side = parts[1]
        field, default_unit = _WRIST_FIELD_BY_SUFFIX[parts[2]]
        unit = str(pred.get("unit") or default_unit)
        win = pred.get("window") if isinstance(pred.get("window"), Mapping) else {}
        w_start_raw = _finite_float(win.get("reference_start_s"))
        w_end_raw = _finite_float(win.get("reference_end_s"))
        w_start = w_start_raw if w_start_raw is not None else -math.inf
        w_end = w_end_raw if w_end_raw is not None else math.inf

        first_bad_idx: int | None = None
        first_bad_val: float | None = None
        peak_val: float | None = None
        peak_idx: int | None = None
        for idx, row in enumerate(trace_rows):
            if not isinstance(row, Mapping):
                continue
            ref_t = _finite_float(row.get("reference_time_s"))
            if ref_t is None:
                continue
            if not (w_start - 1e-12 <= ref_t <= w_end + 1e-12):
                continue
            obs = row.get("observation") if isinstance(row.get("observation"), Mapping) else {}
            hands = obs.get("hands") if isinstance(obs.get("hands"), Mapping) else {}
            hdata = hands.get(side) if isinstance(hands.get(side), Mapping) else {}
            ww = hdata.get("weld_wrench") if isinstance(hdata.get("weld_wrench"), Mapping) else None
            if not ww or ww.get("status") != "known":
                continue
            v = _finite_float(ww.get(field))
            if v is None:
                continue
            if peak_val is None or v > peak_val:
                peak_val = v
                peak_idx = idx
            violated = (v > limit) if comparison == "le" else (v >= limit)
            if violated and first_bad_idx is None:
                first_bad_idx = idx
                first_bad_val = v

        if first_bad_idx is not None and peak_val is not None:
            tr = trace_rows[first_bad_idx]
            obs = tr.get("observation") if isinstance(tr.get("observation"), Mapping) else {}
            ref_t = _finite_float(tr.get("reference_time_s")) or 0.0
            act_t = _finite_float(obs.get("time_s")) or 0.0
            nat_step = int(tr.get("native_step", first_bad_idx))
            peak_ref_t = (
                _finite_float(trace_rows[peak_idx].get("reference_time_s"))
                if peak_idx is not None
                else None
            )
            if peak_ref_t is None:
                peak_ref_t = ref_t
            failed.append({
                "metric": metric,
                "status": "known",
                "value": round(peak_val, 6),
                "first_violation_value": round(float(first_bad_val), 6),
                "threshold": limit,
                "comparison": comparison,
                "unit": unit,
                "passed": False,
                "local_step": first_bad_idx,
                "step_index": first_bad_idx,
                "first_violation_step": first_bad_idx,
                "native_step": nat_step,
                "reference_time_s": round(ref_t, 6),
                "peak_reference_time_s": round(peak_ref_t, 6),
                "actual_time_s": round(act_t, 6),
                "source": "frozen_physical_limits",
                "reason": (
                    f"{metric} exceeded frozen physical limit at step={first_bad_idx} "
                    f"(ref_t={ref_t:.4f}s): first={float(first_bad_val):.4g} {unit}, "
                    f"peak={peak_val:.4g} {unit} at ref_t={peak_ref_t:.4f}s (limit {comparison} {limit:g} {unit})"
                ),
            })

    return {
        "status": "available",
        "failed_conditions": failed,
        "wrist_max_force_by_hand": {k: round(v, 6) for k, v in wrist_max_force.items()},
        "wrist_max_torque_by_hand": {k: round(v, 6) for k, v in wrist_max_torque.items()},
    }


def summarize_final_review_failures(final_review_doc: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract compact JSON-safe failed/unknown conditions from frozen ``FINAL_REVIEW.json``."""
    if not isinstance(final_review_doc, Mapping):
        return {
            "failed_conditions": [],
            "unknown_conditions": [],
            "flags": {},
        }
    failed: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    for cond in final_review_doc.get("conditions") or ():
        if not isinstance(cond, Mapping):
            continue
        passed = cond.get("passed")
        if passed is True:
            continue
        item = {
            "metric": cond.get("metric"),
            "value": _finite_float(cond.get("value")),
            "threshold": _finite_float(cond.get("threshold")),
            "comparison": cond.get("comparison"),
            "unit": cond.get("unit"),
            "status": cond.get("status"),
            "passed": passed,
        }
        if passed is False:
            failed.append(item)
        else:
            unknown.append(item)
    flags = {
        k: final_review_doc.get(k)
        for k in ("full_reference_coverage", "duration_within_bounds", "tracking_qualified")
        if k in final_review_doc
    }
    return {
        "failed_conditions": failed,
        "unknown_conditions": unknown,
        "flags": flags,
    }


__all__ = [
    "evaluate_contained_phase_review",
    "evaluate_physical_limits_preflight",
    "summarize_final_review_failures",
]
