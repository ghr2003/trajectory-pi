"""Prefix slice telemetry, extrema enrichment (P1-1), and partial-prefix tail isolation (P1-2)."""
from __future__ import annotations

import copy
import gzip
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _has_dynamics_sources(physical_facts: Mapping[str, Any] | None) -> bool:
    if not isinstance(physical_facts, Mapping):
        return False
    sm = physical_facts.get("smoothness")
    if isinstance(sm, Mapping):
        by_hand = sm.get("by_hand")
        if isinstance(by_hand, Mapping):
            for hv in by_hand.values():
                if isinstance(hv, Mapping) and any(_finite_float(v) is not None for v in hv.values()):
                    return True
    ct = physical_facts.get("contact_telemetry")
    if isinstance(ct, Mapping):
        for k in ("normal_load_shares", "persistence_and_slide", "by_object", "global_region_ratios"):
            sub = ct.get(k)
            if isinstance(sub, Mapping) and bool(sub):
                return True
    for k in ("wrist_max_force_n", "palm_table_max_force_n"):
        if _finite_float(physical_facts.get(k)) is not None:
            return True
    return False


def _build_committed_dynamics_summary(physical_facts: Mapping[str, Any] | None) -> dict[str, Any]:
    pf = physical_facts if isinstance(physical_facts, Mapping) else {}
    sm = pf.get("smoothness") if isinstance(pf.get("smoothness"), Mapping) else {}
    ct = pf.get("contact_telemetry") if isinstance(pf.get("contact_telemetry"), Mapping) else {}

    by_hand_sm = sm.get("by_hand") if isinstance(sm.get("by_hand"), Mapping) else {}
    hand_sm_out: dict[str, dict[str, Any]] = {}
    qpos_acc_peaks: list[float] = []
    cmd_acc_peaks: list[float] = []
    for side, hval in sorted(by_hand_sm.items()):
        if not isinstance(hval, Mapping):
            continue
        entry: dict[str, Any] = {}
        for k in (
            "status",
            "path_length_ratio",
            "actual_path_length_m",
            "wrist_qpos_lin_acc_peak_m_s2",
            "wrist_qpos_ang_vel_peak_rad_s",
            "wrist_cmd_lin_acc_peak_m_s2",
            "joint_cmd_step_delta_peak_rad",
            "joint_cmd_step_delta_p99_rad",
            "joint_cmd_step_delta_peak",
            "joint_qpos_acc_peak_rad_s2",
            "joint_qpos_acc_p99_rad_s2",
            "joint_qpos_acc_peak",
        ):
            if k in hval and hval[k] is not None:
                entry[k] = copy.deepcopy(hval[k])
        if _finite_float(entry.get("wrist_qpos_lin_acc_peak_m_s2")) is not None:
            qpos_acc_peaks.append(float(entry["wrist_qpos_lin_acc_peak_m_s2"]))
        if _finite_float(entry.get("wrist_cmd_lin_acc_peak_m_s2")) is not None:
            cmd_acc_peaks.append(float(entry["wrist_cmd_lin_acc_peak_m_s2"]))
        if entry:
            hand_sm_out[str(side)] = entry

    smoothness_summary = {
        "by_hand": hand_sm_out,
        "seam": copy.deepcopy(sm.get("seam")) if isinstance(sm.get("seam"), Mapping) else {"status": "unavailable"},
        "max_wrist_qpos_lin_acc_peak_m_s2": round(max(qpos_acc_peaks), 4) if qpos_acc_peaks else "unmeasured",
        "max_wrist_cmd_lin_acc_peak_m_s2": round(max(cmd_acc_peaks), 4) if cmd_acc_peaks else "unmeasured",
    }

    nls = ct.get("normal_load_shares") if isinstance(ct.get("normal_load_shares"), Mapping) else {}
    load_by_obj: dict[str, dict[str, Any]] = {}
    for oid, oval in sorted(nls.items()):
        if not isinstance(oval, Mapping):
            continue
        load_by_obj[str(oid)] = {
            "object_load_sum_n": oval.get("object_load_sum_n"),
            "object_share_of_total": oval.get("object_share_of_total"),
        }

    load_summary: dict[str, Any] = {
        "wrist_max_force_n": pf.get("wrist_max_force_n", "unmeasured"),
        "palm_table_max_force_n": pf.get("palm_table_max_force_n", "unmeasured"),
        "by_object": load_by_obj,
    }
    if isinstance(pf.get("wrist_max_force_by_hand"), Mapping):
        load_summary["wrist_max_force_by_hand"] = dict(pf["wrist_max_force_by_hand"])

    ps_raw = ct.get("persistence_and_slide") if isinstance(ct.get("persistence_and_slide"), Mapping) else {}
    persistence_by_obj: dict[str, dict[str, Any]] = {}
    for oid, omap in sorted(ps_raw.items()):
        if not isinstance(omap, Mapping):
            continue
        by_reg = omap.get("by_region") if isinstance(omap.get("by_region"), Mapping) else {}
        max_contig_s: float | None = None
        max_frac: float | None = None
        max_slide_mm: float | None = None
        max_cop_mm: float | None = None
        seen_pair_reversals: dict[tuple[str, str], int] = {}
        saw_reversals = False
        for rk, rval in sorted(by_reg.items()):
            if not isinstance(rval, Mapping):
                continue
            cs = _finite_float(rval.get("max_contiguous_active_s"))
            if cs is not None:
                max_contig_s = cs if max_contig_s is None else max(max_contig_s, cs)
            af = _finite_float(rval.get("active_fraction"))
            if af is not None:
                max_frac = af if max_frac is None else max(max_frac, af)
            smm = _finite_float(rval.get("loaded_slide_mm"))
            slide_valid = (
                rval.get("loaded_slide_source") == "tangential_relative_velocity_world_m_s"
                or rval.get("tangential_velocity_known") is True
            )
            if slide_valid and smm is not None:
                max_slide_mm = smm if max_slide_mm is None else max(max_slide_mm, smm)
            cmm = _finite_float(rval.get("cop_migration_mm"))
            if cmm is not None:
                max_cop_mm = cmm if max_cop_mm is None else max(max_cop_mm, cmm)
            rev = rval.get("debounced_loaded_reversals")
            if isinstance(rev, int) and not isinstance(rev, bool):
                h_part = str(rk).split(":", 1)[0] if ":" in str(rk) else str(rk)
                pair_k = (h_part, str(oid))
                seen_pair_reversals[pair_k] = max(seen_pair_reversals.get(pair_k, 0), rev)
                saw_reversals = True
        persistence_by_obj[str(oid)] = {
            "max_active_fraction": round(max_frac, 4) if max_frac is not None else "unmeasured",
            "max_contiguous_active_s": round(max_contig_s, 6) if max_contig_s is not None else "unmeasured",
            "max_loaded_slide_mm": round(max_slide_mm, 4) if max_slide_mm is not None else "unmeasured",
            "max_cop_migration_mm": round(max_cop_mm, 4) if max_cop_mm is not None else "unmeasured",
            "total_debounced_loaded_reversals": sum(seen_pair_reversals.values()) if saw_reversals else "unmeasured",
        }

    return {
        "schema": "trajectory.committed_dynamics_summary.v1",
        "source_trust": "native_sim",
        "smoothness_summary": smoothness_summary,
        "load_summary": load_summary,
        "contact_persistence_summary": persistence_by_obj,
    }


def _compute_prefix_contact_forces(
    step_series: Mapping[str, Any] | None,
    *,
    prefix_steps: int,
) -> dict[str, Any]:
    """Compute scalar force peaks strictly over ``[:prefix_steps]`` of ``step_series['contact_table']``."""
    if not isinstance(step_series, Mapping) or prefix_steps <= 0:
        return {}
    ct = step_series.get("contact_table")
    if not isinstance(ct, Mapping):
        return {}
    offsets = np.asarray(ct.get("step_offsets", ()), dtype=np.int64)
    if offsets.size < 2:
        return {}
    eff_end = min(int(prefix_steps), int(offsets.size) - 1)
    c_end = int(offsets[eff_end])
    fns = np.asarray(ct.get("normal_force_n", ()), dtype=np.float64)[:c_end]
    if fns.size == 0:
        return {}
    hsides = list(ct.get("hand_side") or ())[:c_end]
    hregs = list(ct.get("hand_region") or ())[:c_end]
    oents = list(ct.get("obj_entity") or ())[:c_end]
    by_hand: dict[str, float] = {}
    palm_table_max: float | None = None
    all_max: float | None = None
    for idx in range(int(fns.size)):
        fn = _finite_float(fns[idx])
        if fn is None:
            continue
        all_max = fn if all_max is None else max(all_max, fn)
        hs = str(hsides[idx]) if idx < len(hsides) else ""
        if hs:
            by_hand[hs] = round(max(by_hand.get(hs, fn), fn), 4)
        hr = str(hregs[idx]).lower() if idx < len(hregs) else ""
        oe = str(oents[idx]).lower() if idx < len(oents) else ""
        if "palm" in hr and ("table" in oe or "floor" in oe or "ground" in oe):
            palm_table_max = fn if palm_table_max is None else max(palm_table_max, fn)
    out: dict[str, Any] = {}
    if all_max is not None:
        out["wrist_max_force_n"] = round(all_max, 4)
    if by_hand:
        out["wrist_max_force_by_hand"] = by_hand
    if palm_table_max is not None:
        out["palm_table_max_force_n"] = round(palm_table_max, 4)
    return out


def _load_prev_prefix_boundary_rows(tools: Any, head: Mapping[str, Any] | None) -> list[dict[str, Any]] | None:
    """Load up to the last 2 committed rows from the immediately preceding committed prefix for seam smoothness."""
    if not isinstance(head, Mapping):
        return None
    prefixes = head.get("prefixes") or ()
    if not prefixes:
        return None
    last_p = prefixes[-1]
    if not isinstance(last_p, Mapping):
        return None

    # 1) Try native/states.jsonl.gz in committed prefix directory (read only tail lines)
    cand_dirs: list[Path] = []
    for k in ("native_dir", "prefix_dir"):
        raw = last_p.get(k)
        if isinstance(raw, str) and raw.strip():
            cand_dirs.append(Path(raw.strip()))
    rec_ref = last_p.get("receipt_ref")
    if isinstance(rec_ref, Mapping) and rec_ref.get("artifact_id") and callable(getattr(tools, "resolve", None)):
        try:
            rp = tools.resolve(str(rec_ref["artifact_id"]))
            if rp is not None:
                cand_dirs.append(Path(rp).parent / "native")
                cand_dirs.append(Path(rp).parent)
        except Exception:
            pass
    for cdir in cand_dirs:
        for fname in ("trace.jsonl.gz", "states.jsonl.gz"):
            gz = cdir / fname
            if gz.is_file():
                try:
                    tail_lines: list[str] = []
                    with gzip.open(gz, "rt", encoding="utf-8") as fh:
                        for line in fh:
                            if line.strip():
                                tail_lines.append(line)
                                if len(tail_lines) > 3:
                                    tail_lines.pop(0)
                    if tail_lines:
                        return [json.loads(ln) for ln in tail_lines]
                except (OSError, ValueError):
                    pass

    # 2) Fallback: committed prefix's persisted STEP_SERIES (strictly [:n_steps][-3:])
    bref = str(last_p.get("batch_ref") or "").strip()
    cid = str(last_p.get("candidate_id") or "").strip()
    c_steps = last_p.get("new_native_steps")
    if c_steps is None:
        c_steps = last_p.get("committed_steps")
    if c_steps is None:
        s_ns = (last_p.get("start_ref") or {}).get("native_step") if isinstance(last_p.get("start_ref"), Mapping) else None
        e_ns = (last_p.get("actual_end") or {}).get("native_step") if isinstance(last_p.get("actual_end"), Mapping) else None
        if isinstance(s_ns, int) and isinstance(e_ns, int) and not isinstance(s_ns, bool) and not isinstance(e_ns, bool) and e_ns > s_ns:
            c_steps = e_ns - s_ns
    if bref and cid and isinstance(c_steps, int) and not isinstance(c_steps, bool) and c_steps > 0 and callable(getattr(tools, "_find_batch_handle_path", None)):
        try:
            from workbench._step_series import _step_series_to_trace_rows, load_step_series
            from .ledger import read_strict_json

            hp = tools._find_batch_handle_path(bref)
            if hp is not None and hp.is_file():
                hdoc = read_strict_json(hp)
                smeta = (hdoc.get("scalar_index") or {}).get(cid) or {}
                cdir = Path(str(smeta.get("candidate_dir") or (hp.parent / "candidates" / cid)))
                if (cdir / "STEP_SERIES.npz").is_file() and (cdir / "STEP_SERIES_META.json").is_file():
                    ss = load_step_series(cdir)
                    # T+1 trajectory has c_steps + 1 state rows when starting from step 0..c_steps
                    n_end = min(int(c_steps) + 1, int(ss.get("n_steps") or 0))
                    if n_end > 0:
                        rows_all = _step_series_to_trace_rows(ss, n_end)
                        return rows_all[-3:]
        except Exception:
            pass
    return None


def _extract_commit_physical_facts(
    admitted: Mapping[str, Any],
    *,
    prefix_steps: int | None,
    step_series: Mapping[str, Any] | None = None,
    dense_controls: Mapping[str, Any] | None = None,
    ref_tracks: Mapping[str, Any] | None = None,
    phase_contract: Mapping[str, Any] | None = None,
    prev_boundary_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute strict ``[0, commit_steps]`` prefix physical facts via ``workbench.telemetry``.

    [P1-2]: NEVER copy full-window ``row_meta`` force/penetration peaks when ``is_partial=True``.
    """
    pre_tel = admitted.get("telemetry") if isinstance(admitted.get("telemetry"), Mapping) else None
    from .execution_ops import resolve_commit_control_steps

    raw_ctrl_steps = admitted.get("control_steps")
    explicit_ctrl_steps = (
        int(raw_ctrl_steps)
        if isinstance(raw_ctrl_steps, int) and not isinstance(raw_ctrl_steps, bool) and raw_ctrl_steps >= 1
        else None
    )
    if explicit_ctrl_steps is None and isinstance(dense_controls, Mapping):
        resolved_dense = resolve_commit_control_steps({}, dense=dense_controls)
        if isinstance(resolved_dense, int) and not isinstance(resolved_dense, bool) and resolved_dense >= 1:
            explicit_ctrl_steps = int(resolved_dense)
    total_steps = admitted.get("total_candidate_steps") or admitted.get("total_steps")
    if total_steps is None and isinstance(step_series, Mapping):
        total_steps = step_series.get("n_steps")
        if total_steps is None and isinstance(step_series.get("reference_times_s"), (list, tuple, Sequence, np.ndarray)):
            total_steps = len(step_series["reference_times_s"])
    if total_steps is None and isinstance(pre_tel, Mapping):
        total_steps = pre_tel.get("total_candidate_steps") or pre_tel.get("total_steps")
    if total_steps is None:
        total_steps = admitted.get("native_steps")
    effective_total = explicit_ctrl_steps if explicit_ctrl_steps is not None else total_steps
    is_partial = (
        prefix_steps is not None
        and effective_total is not None
        and int(prefix_steps) < int(effective_total)
    )

    out: dict[str, Any] = {}
    smoothness_val: dict[str, Any] = {}
    contact_tel_val: dict[str, Any] = {}
    slice_mode = "full_candidate"

    if is_partial:
        assert prefix_steps is not None
        eff_prefix = int(prefix_steps)
        rt_ref = step_series.get("reference_times_s") if isinstance(step_series, Mapping) else None
        has_t_plus_1_states = (
            explicit_ctrl_steps is not None
            and rt_ref is not None
            and len(rt_ref) == int(explicit_ctrl_steps) + 1
        )
        eff_state_len = min(len(rt_ref), eff_prefix + 1) if (has_t_plus_1_states and rt_ref is not None) else eff_prefix
        has_ss = rt_ref is not None and len(rt_ref) >= eff_state_len
        pre_tel_matches = (
            pre_tel is not None
            and not prev_boundary_rows
            and int(pre_tel.get("commit_steps") or 0) == eff_state_len
            and (phase_contract is None or (isinstance(step_series, Mapping) and "phase_contract" in step_series))
            and (ref_tracks is None or (isinstance(step_series, Mapping) and "pass1_hand_tracks" in step_series))
        )
        if pre_tel_matches and pre_tel is not None:
            recomp = dict(pre_tel)
        elif has_ss:
            from workbench.telemetry import slice_step_series_and_compute_telemetry

            assert isinstance(step_series, Mapping)
            ss_in = dict(step_series)
            if ref_tracks is not None and "pass1_hand_tracks" not in ss_in:
                ss_in["pass1_hand_tracks"] = ref_tracks
            if phase_contract is not None and "phase_contract" not in ss_in:
                ss_in["phase_contract"] = phase_contract
            recomp = slice_step_series_and_compute_telemetry(
                ss_in,
                eff_state_len,
                include_lookahead_tail=False,
                prev_boundary_rows=prev_boundary_rows,
            )
        else:
            recomp = None

        prefix_forces = _compute_prefix_contact_forces(step_series, prefix_steps=eff_state_len)
        for k in ("wrist_max_force_n", "palm_table_max_force_n", "wrist_max_force_by_hand", "max_self_pen_mm", "max_obj_table_pen_mm"):
            rval = recomp.get(k) if recomp is not None else None
            r_missing = rval is None or rval == "unmeasured" or (isinstance(rval, Mapping) and not rval)
            if not r_missing:
                out[k] = copy.deepcopy(rval)
            elif k in prefix_forces and prefix_forces[k] is not None:
                out[k] = copy.deepcopy(prefix_forces[k])
            else:
                out[k] = "unmeasured"

        if recomp is not None:
            slice_mode = str(recomp.get("slice_mode") or "recomputed_prefix")
            smoothness_val = copy.deepcopy(recomp.get("smoothness") or {})
            contact_tel_val = copy.deepcopy(recomp.get("contact_telemetry") or {})
            if recomp.get("committed_window_s") is not None:
                out["committed_window_s"] = copy.deepcopy(recomp["committed_window_s"])
            if admitted.get("window_s") is not None:
                out["candidate_window_s"] = copy.deepcopy(admitted["window_s"])
            if effective_total is not None and eff_prefix < int(effective_total):
                rt_arr = (step_series or {}).get("reference_times_s") if isinstance(step_series, Mapping) else ()
                c_end_s = float(out["committed_window_s"][1]) if out.get("committed_window_s") else 0.0
                cand_end_s = float(rt_arr[-1]) if (rt_arr is not None and len(rt_arr)) else c_end_s
                out["future_tail_preview"] = {
                    "committed": False,
                    "status": "uncommitted_future_tail",
                    "start_s": c_end_s,
                    "end_s": cand_end_s,
                    "remaining_steps": int(int(effective_total) - eff_prefix),
                }
        else:
            slice_mode = "unmeasured_partial_prefix"
            out["unmeasured_reason"] = "partial_prefix_without_step_series"
            smoothness_val = {"status": "unmeasured", "unmeasured_reason": "partial_prefix_without_step_series", "by_hand": {}}
            contact_tel_val = {"status": "unmeasured", "unmeasured_reason": "partial_prefix_without_step_series"}
    else:
        for k in ("wrist_max_force_n", "palm_table_max_force_n", "wrist_max_force_by_hand", "max_self_pen_mm", "max_obj_table_pen_mm"):
            val = pre_tel.get(k) if (pre_tel is not None and pre_tel.get(k) is not None) else admitted.get(k)
            if val is not None:
                out[k] = copy.deepcopy(val)
        if isinstance(admitted.get("smoothness"), Mapping):
            smoothness_val = copy.deepcopy(dict(admitted["smoothness"]))
        elif pre_tel is not None and isinstance(pre_tel.get("smoothness"), Mapping):
            smoothness_val = copy.deepcopy(dict(pre_tel["smoothness"]))
        if isinstance(admitted.get("contact_telemetry"), Mapping):
            contact_tel_val = copy.deepcopy(dict(admitted["contact_telemetry"]))
        elif pre_tel is not None and isinstance(pre_tel.get("contact_telemetry"), Mapping):
            contact_tel_val = copy.deepcopy(dict(pre_tel["contact_telemetry"]))
        if isinstance(admitted.get("window_s"), (list, tuple)) and len(admitted["window_s"]) == 2:
            out["committed_window_s"] = [float(admitted["window_s"][0]), float(admitted["window_s"][1])]
        if prev_boundary_rows and isinstance(step_series, Mapping) and prefix_steps is not None and int(prefix_steps) > 0:
            from workbench.telemetry import slice_step_series_and_compute_telemetry

            ss_in_full = dict(step_series)
            if ref_tracks is not None and "pass1_hand_tracks" not in ss_in_full:
                ss_in_full["pass1_hand_tracks"] = ref_tracks
            if phase_contract is not None and "phase_contract" not in ss_in_full:
                ss_in_full["phase_contract"] = phase_contract
            rt_full = step_series.get("reference_times_s")
            full_state_len = (
                len(rt_full)
                if (explicit_ctrl_steps is not None and rt_full is not None and len(rt_full) == int(explicit_ctrl_steps) + 1)
                else int(prefix_steps)
            )
            recomp_seam = slice_step_series_and_compute_telemetry(
                ss_in_full,
                full_state_len,
                include_lookahead_tail=False,
                prev_boundary_rows=prev_boundary_rows,
            )
            if isinstance(recomp_seam.get("smoothness"), Mapping):
                smoothness_val = copy.deepcopy(dict(recomp_seam["smoothness"]))

    out["slice_mode"] = slice_mode
    if smoothness_val:
        out["smoothness"] = smoothness_val
    if contact_tel_val:
        out["contact_telemetry"] = contact_tel_val
    if _has_dynamics_sources(out):
        out["dynamics_summary"] = _build_committed_dynamics_summary(out)
    return out


def _compact_physical_facts_for_receipt(pf: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep compact key physical extrema & dynamics summary while shedding verbose arrays."""
    if not isinstance(pf, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k in (
        "slice_mode",
        "unmeasured_reason",
        "committed_window_s",
        "candidate_window_s",
        "future_tail_preview",
        "dynamics_summary",
        "wrist_max_force_n",
        "palm_table_max_force_n",
        "max_self_pen_mm",
        "max_obj_table_pen_mm",
    ):
        if k in pf and pf[k] is not None:
            out[k] = copy.deepcopy(pf[k])
    return out


def _primary_contact_evolution_for_hand(
    step_series: Mapping[str, Any] | None,
    *,
    hand: str,
    prefix_steps: int,
) -> Any:
    if not isinstance(step_series, Mapping) or prefix_steps <= 0:
        return "unmeasured"
    ct = step_series.get("contact_table")
    if not isinstance(ct, Mapping):
        return "unmeasured"
    offsets = np.asarray(ct.get("step_offsets", ()), dtype=np.int64)
    if offsets.size < 2:
        return "unmeasured"
    ref_times = np.asarray(step_series.get("reference_times_s", step_series.get("times_s", ())), dtype=np.float64)
    hsides = list(ct.get("hand_side") or ())
    hregs = list(ct.get("hand_region") or ())
    fns = np.asarray(ct.get("normal_force_n", ()), dtype=np.float64)
    eff_end = min(int(prefix_steps), int(offsets.size) - 1)
    start_reg: str | None = None
    end_reg: str | None = None
    peak_reg: str | None = None
    peak_fn: float = -1.0
    peak_t: float | None = None
    for ti in range(eff_end):
        step_reg: str | None = None
        step_best_fn = -1.0
        for ci in range(int(offsets[ti]), int(offsets[ti + 1])):
            hs = str(hsides[ci]) if ci < len(hsides) else ""
            if hs != hand:
                continue
            fn = _finite_float(fns[ci]) if ci < fns.size else None
            fn_val = fn if fn is not None else 0.0
            reg = str(hregs[ci]) if ci < len(hregs) and hregs[ci] else "contact"
            if fn_val >= step_best_fn:
                step_best_fn = fn_val
                step_reg = reg
            if fn_val > peak_fn:
                peak_fn = fn_val
                peak_reg = reg
                peak_t = float(ref_times[ti]) if ti < ref_times.size else None
        if step_reg is not None:
            if start_reg is None:
                start_reg = step_reg
            end_reg = step_reg
    if peak_reg is None:
        return "unmeasured"
    return {
        "start_region": start_reg or "none",
        "peak_region": peak_reg,
        "peak_normal_force_n": round(max(0.0, peak_fn), 4),
        "peak_ref_time_s": round(peak_t, 6) if peak_t is not None else None,
        "end_region": end_reg or "none",
    }


def enrich_slice_extrema_facts(
    raw_extrema: Mapping[str, Any] | None,
    *,
    slice_tel: Mapping[str, Any],
    step_series: Mapping[str, Any] | None,
    prefix_steps: int,
) -> dict[str, Any]:
    """[P1-1]: Ensure ``by_hand[hand]`` exports ``max_wrist_pos_drift``, ``max_wrist_rot_drift``, ``primary_contact_evolution``."""
    out = copy.deepcopy(dict(raw_extrema)) if isinstance(raw_extrema, Mapping) else {}
    by_hand = out.setdefault("by_hand", {})
    drift_by_hand = slice_tel.get("wrist_drift_vs_pass1") or {}
    win = list(slice_tel.get("committed_window_s") or (0.0, 0.0))
    end_t = round(float(win[1]), 6) if len(win) == 2 else 0.0

    hand_keys = sorted(set(by_hand.keys()) | set(drift_by_hand.keys()))
    for hand in hand_keys:
        entry = by_hand.setdefault(str(hand), {})
        if not isinstance(entry, dict):
            entry = {}
            by_hand[str(hand)] = entry
        d_info = drift_by_hand.get(hand) if isinstance(drift_by_hand.get(hand), Mapping) else {}
        if "max_wrist_pos_drift" not in entry:
            pos_mm = _finite_float(d_info.get("wrist_pos_drift_mm"))
            entry["max_wrist_pos_drift"] = (
                {"value_mm": round(pos_mm, 3), "ref_time_s": end_t}
                if pos_mm is not None
                else "unmeasured"
            )
        if "max_wrist_rot_drift" not in entry:
            rot_deg = _finite_float(d_info.get("wrist_rot_drift_deg"))
            entry["max_wrist_rot_drift"] = (
                {"value_deg": round(rot_deg, 3), "ref_time_s": end_t}
                if rot_deg is not None
                else "unmeasured"
            )
        if "primary_contact_evolution" not in entry:
            entry["primary_contact_evolution"] = _primary_contact_evolution_for_hand(
                step_series,
                hand=str(hand),
                prefix_steps=int(prefix_steps),
            )
        elif isinstance(entry.get("primary_contact_evolution"), list):
            segs = [s for s in entry["primary_contact_evolution"] if isinstance(s, Mapping)]
            if segs:
                entry["primary_contact_evolution_intervals"] = copy.deepcopy(segs)
                best_seg = max(segs, key=lambda s: float(_finite_float(s.get("peak_force_n")) or 0.0))
                entry["primary_contact_evolution"] = {
                    "start_region": str(segs[0].get("primary_region") or "none"),
                    "peak_region": str(best_seg.get("primary_region") or "none"),
                    "peak_normal_force_n": round(float(_finite_float(best_seg.get("peak_force_n")) or 0.0), 4),
                    "peak_ref_time_s": best_seg.get("end_time_s") if best_seg.get("end_time_s") is not None else best_seg.get("start_time_s"),
                    "end_region": str(segs[-1].get("primary_region") or "none"),
                }
            else:
                entry["primary_contact_evolution"] = _primary_contact_evolution_for_hand(
                    step_series,
                    hand=str(hand),
                    prefix_steps=int(prefix_steps),
                )
    return out


def resolve_commit_slice_review(
    tools: Any,
    gs: Mapping[str, Any],
    commit_slice_req: Mapping[str, Any],
) -> dict[str, Any]:
    """Strictly slice ``[0, commit_steps]`` and emit phase transitions + zero-threshold extrema."""
    from . import goal as wg
    from .execution_ops import _load_candidate_dense_controls, resolve_commit_control_steps
    from .ledger import read_strict_json
    from workbench.telemetry import detect_slice_phase_transitions_and_extrema, load_step_series, slice_step_series_and_compute_telemetry

    req = dict(commit_slice_req) if isinstance(commit_slice_req, Mapping) else {}
    eff_bref = str(req.get("batch_ref") or "").strip()
    eff_cid = str(req.get("candidate_id") or "").strip()
    eff_handle = str(req.get("candidate_handle") or "").strip()
    eff_cdig = str(req.get("compiled_digest") or "").strip()
    req_ckpt = str(req.get("checkpoint_id") or "").strip()

    raw_prefix = req.get("requested_prefix_steps")
    if raw_prefix is None:
        raw_prefix = req.get("prefix_steps")
    explicit_prefix = int(raw_prefix) if (raw_prefix is not None and not isinstance(raw_prefix, bool)) else None

    snap = tools.ledger.snapshot()
    head = tools.ledger.head(snap)
    head_rev = int(head.get("revision") or gs.get("head_revision") or 0)

    if not eff_bref and (eff_handle or eff_cid):
        res_bref, res_cid = tools._resolve_batch_and_cid_by_handle(eff_handle or eff_cid)
        eff_bref = eff_bref or res_bref
        eff_cid = eff_cid or res_cid

    handle_doc: dict[str, Any] = {}
    batch_row: dict[str, Any] = {}
    step_series: dict[str, Any] | None = None
    phase_contract: dict[str, Any] | None = None
    cand_dir_resolved: Path | None = None
    if eff_bref:
        hp = tools._find_batch_handle_path(eff_bref)
        if hp is not None and hp.is_file():
            handle_doc = read_strict_json(hp)
            bdir = hp.parent
            rows_l = list(handle_doc.get("rows") or ())
            if not rows_l:
                rows_p = bdir / str(handle_doc.get("rows_json") or "ROWS.json")
                if rows_p.is_file():
                    rdoc = read_strict_json(rows_p)
                    rows_l = rdoc if isinstance(rdoc, list) else list((rdoc or {}).get("rows") or ())
            for r in rows_l:
                if not isinstance(r, Mapping):
                    continue
                r_cid = str(r.get("candidate_id") or r.get("cid") or "")
                if (
                    (eff_cdig and str(r.get("compiled_digest") or "") == eff_cdig)
                    or (eff_cid and r_cid == eff_cid)
                    or (eff_handle and str(r.get("candidate_handle") or "") == eff_handle)
                ):
                    batch_row = dict(r)
                    break
            eff_cid = eff_cid or str(batch_row.get("candidate_id") or batch_row.get("cid") or "")
            eff_cdig = eff_cdig or str(batch_row.get("compiled_digest") or "")
            scalar_meta = (handle_doc.get("scalar_index") or {}).get(eff_cid) or {}
            eff_cdig = eff_cdig or str(scalar_meta.get("compiled_digest") or "")
            if eff_cid:
                cdir = Path(str(scalar_meta.get("candidate_dir") or batch_row.get("candidate_dir") or (bdir / "candidates" / eff_cid)))
                cand_dir_resolved = cdir
                if (cdir / "STEP_SERIES.npz").is_file() and (cdir / "STEP_SERIES_META.json").is_file():
                    step_series = load_step_series(cdir)
                elif (bdir / "STEP_SERIES.npz").is_file() and (bdir / "STEP_SERIES_META.json").is_file():
                    step_series = load_step_series(bdir)
                elif isinstance(batch_row.get("step_series"), dict):
                    step_series = batch_row["step_series"]
            phase_contract = handle_doc.get("phase_contract") if isinstance(handle_doc.get("phase_contract"), dict) else None

    dense_meta = {"candidate_dir": str(cand_dir_resolved)} if cand_dir_resolved is not None else batch_row
    dense = _load_candidate_dense_controls(tools, eff_bref, eff_cid, dense_meta)
    req_prefix = resolve_commit_control_steps(
        batch_row,
        dense=dense,
        step_series=step_series,
        requested_prefix_steps=explicit_prefix,
        checkpoint_id=req_ckpt or None,
    )
    ctrl_len: int | None = None
    if isinstance(dense, Mapping) and dense.get("actuator_target") is not None and hasattr(dense["actuator_target"], "__len__"):
        ctrl_len = int(len(dense["actuator_target"]))

    if phase_contract is None and isinstance(step_series, Mapping):
        pc = step_series.get("phase_contract")
        if isinstance(pc, dict):
            phase_contract = pc
    if phase_contract is None:
        pc_cfg = (tools.config.get("repair") or {}).get("phase_contract") or tools.config.get("phase_contract")
        if isinstance(pc_cfg, dict):
            phase_contract = pc_cfg

    active_ev = [e for e in (gs.get("harness_evidence") or ()) if isinstance(e, Mapping) and not e.get("superseded")]

    def _for_cand(ev: Mapping[str, Any]) -> bool:
        ev_cdig = str(ev.get("compiled_digest") or "").strip()
        ev_cid = str(ev.get("candidate_id") or "").strip()
        ev_bref = str(ev.get("batch_ref") or "").strip()
        if eff_cdig and ev_cdig:
            if ev_cdig != eff_cdig:
                return False
            if eff_cid and ev_cid and eff_cid != ev_cid:
                return False
            return True
        if eff_cid and ev_cid and eff_cid == ev_cid:
            return not eff_bref or not ev_bref or eff_bref == ev_bref
        return False

    has_show_3way = any(wg._is_valid_3way_show_entry(e) and _for_cand(e) for e in active_ev)
    has_pos_diff = any(wg._is_positive_preaim_diff_entry(e) and _for_cand(e) for e in active_ev)
    has_neg_diff = any(
        e.get("evidence_kind") in ("preaim_diff", "contact_diff")
        and not wg._is_positive_preaim_diff_entry(e)
        and _for_cand(e)
        for e in active_ev
    )
    if has_neg_diff:
        has_pos_diff = False

    slice_window_s = None
    slice_transitions: list[dict[str, Any]] = []
    slice_extrema: dict[str, Any] | None = None
    if step_series is not None and req_prefix is not None:
        ss_in = dict(step_series)
        if phase_contract is not None and "phase_contract" not in ss_in:
            ss_in["phase_contract"] = phase_contract
        ref_arr_sr = step_series.get("reference_times_s")
        ref_len_sr = int(len(ref_arr_sr)) if (ref_arr_sr is not None and hasattr(ref_arr_sr, "__len__")) else 0
        if ctrl_len is not None and ref_len_sr == ctrl_len + 1:
            state_slice_len = min(ref_len_sr, int(req_prefix) + 1)
        else:
            state_slice_len = int(req_prefix)
        prev_boundary_rows = _load_prev_prefix_boundary_rows(tools, head)
        slice_tel = slice_step_series_and_compute_telemetry(
            ss_in,
            state_slice_len,
            include_lookahead_tail=False,
            prev_boundary_rows=prev_boundary_rows,
        )
        analysis = detect_slice_phase_transitions_and_extrema(slice_tel, phase_contract=phase_contract)
        slice_window_s = analysis.get("slice_window_s") or slice_tel.get("committed_window_s")
        slice_transitions = list(analysis.get("slice_phase_transitions") or ())
        slice_extrema = enrich_slice_extrema_facts(
            analysis.get("slice_extrema_facts"),
            slice_tel=slice_tel,
            step_series=ss_in,
            prefix_steps=state_slice_len,
        )

    review_pending = bool(slice_transitions and not (has_show_3way or has_pos_diff))
    return {
        "schema": "trajectory.commit_slice_review.v1",
        "resolved": step_series is not None,
        "head_revision": head_rev,
        "batch_ref": eff_bref,
        "candidate_id": eff_cid,
        "compiled_digest": eff_cdig,
        "requested_prefix_steps": req_prefix,
        "slice_window_s": slice_window_s,
        "slice_phase_transitions": slice_transitions,
        "slice_extrema_facts": slice_extrema,
        "has_3way_show_evidence": has_show_3way,
        "has_positive_preaim_diff": has_pos_diff,
        "has_negative_preaim_diff": has_neg_diff,
        "review_pending": review_pending,
        "dedup_key": f"{head_rev}:{eff_cdig}:{req_prefix}",
    }
