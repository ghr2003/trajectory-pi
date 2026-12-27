"""Lightweight visual-first pre-commit mid-run check (PyRUA ``core/checks.py`` style)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

from core.review.closeup_roi import (
    DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
    DEFAULT_CLOSEUP_HEADLIGHT_GAIN,
    DEFAULT_CLOSEUP_TILE_WH,
    DEFAULT_COMMAND_SPIKE_FLOOR_RAD,
    DEFAULT_COMMAND_SPIKE_RATIO,
    DEFAULT_EVENT_DEDUP_S,
    DEFAULT_INTERACTIVE_MAX_RENDER_DIM,
    DEFAULT_WRIST_DRIFT_MIN_M,
    MAX_RENDER_DIM,
    build_closeup_provenance_record,
    camera_azimuth_deg_from_pose,
    compute_aligned_roi_crop_box,
    decode_native_rgb_frame,
    draw_status_placeholder_tile,
    finalize_closeup_provenance,
    lookup_camera_frame,
    render_camera_matched_sim_crop,
    render_free_camera_tile,
    rescale_intrinsics_for_resize,
    resolve_bimanual_focus_targets,
)
from harness.verifier import (
    _FORBIDDEN_BLIND_FINGER_COUNT_RE,
    _FORBIDDEN_BLIND_WORDS_RE,
    _scan_blind_value,
    scrub_blind_text,
)
from verifier.adapter import (
    _extract_json_object,
    _resolve_credential_path,
    _resolve_node_executable,
)
from verifier.evidence_pack import (
    build_entity_anonymizer,
    make_anonymous_id,
    sanitize_blind_mapping,
)
from verifier.provider_auth import redact_secret_text
from workbench.contact_diff import DEFAULT_LOAD_BEARING_FORCE_N

_VALID_MIDRUN_STATUSES = frozenset({"PASS", "BLOCK", "UNKNOWN"})
_BLIND_PATH_RE = re.compile(r"/(?:Users|root|home)/[^\s\"')\],;}]*")
# Generous hang-guard timeout for single multimodal check (no aggressive 10 s premature kills);
# callers override explicitly via config midrun_visual_check_timeout_ms.
DEFAULT_MIDRUN_CHECK_TIMEOUT_S = 90.0
DEFAULT_MIDRUN_THINKING = "medium"
# Below 1 us (< 0.00025 * dt at 250 Hz), slice has zero duration -> single keyframe.
_SLICE_DEGENERATE_EPS_S = 1e-6

MIDRUN_SYSTEM_PROMPT = """\
You are an independent, strictly read-only pre-commit visual trajectory reviewer.
Inspect the attached slice keyframe overview image and optional native-resolution ROI close-up sheet (Real RGB anchor vs Candidate Sim, plus supplementary views explicitly labeled `sim-only`) together with the compact blinded diagnostics summary.

Judge ONLY what this slice actually covers (later slices handle later phases). Rely primarily on what is clearly visible in Real RGB vs Candidate Sim:
1. `wrist_orientation`: Compare Candidate Sim wrist orientation and elevation against the Real RGB anchor. Block ONLY clear severe wrist inversion, extreme unnatural twist, or visible tabletop interpenetration.
2. `chain_posture_fidelity`: Inspect ALL kinematic chains (both active contact chains and non-contact idle chains) in Candidate Sim vs Real RGB. Block ONLY if any active or idle chain visibly diverges into an unnatural posture compared with Real RGB.
3. `contact_topology`: During active object interaction in this slice, verify Candidate Sim matches Real RGB's contact placement. Block clear missed contact, wrong-side contact, or severe interpenetration. Do NOT block pre-contact transit slices simply because contact has not begun yet.
4. `arm_reachability`: ONLY when `arm_reachability_violations.enforced` is `true` and `status` is `"measured"`, check `arm_reachability_violations.total_new_violation_frames` (ignore immutable t=0 baseline clearance offsets) and block when `total_new_violation_frames > 0`. When `enforced` is `false` or `status` is `"unmeasured"` (floating-hand scene without robot arm joints), skip `arm_reachability` completely and judge strictly by visual fidelity to Real RGB.

Decision Rule (visual-first, anti-deadlock, occlusion-honest):
- Supplementary views labeled `sim-only` show only simulation geometry (opaque letter badges `A`, `B`, `C`, ... anchor each articulated chain to `contact_zone_*`) and NEVER prove Real RGB contact correspondence.
- If the real human hand or active contact region in Real RGB is clearly occluded, out of view, or missing/failed so correspondence cannot be verified (and no unambiguous blocking defect is visible elsewhere), return `"UNKNOWN"` with a concise reason in `objective_discrepancy`. Do NOT guess `"PASS"` from `sim-only` panels.
- Otherwise, if the images do not clearly show a major defect and (`arm_reachability_violations.enforced` is not `true` or `total_new_violation_frames == 0`), return `"PASS"`.
- Output ONLY one valid JSON object matching the schema below; refer only to anonymized IDs (`chain_*`, `entity_*`, `left`, `right`).

Required JSON Schema:
{
  "status": "PASS | BLOCK | UNKNOWN",
  "blocking_axes": ["wrist_orientation | arm_reachability | chain_posture_fidelity | contact_topology"],
  "objective_discrepancy": "<concise objective visual/kinematic finding, occlusion reason when UNKNOWN, or 'none' when PASS>"
}
"""


def _scrub_midrun_text(value: Any, *, feedback: bool = False) -> str:
    text = str(value or "")
    text = _BLIND_PATH_RE.sub("[REDACTED_PATH]", text)
    return scrub_blind_text(text, feedback=feedback, replacement="[REDACTED]")


def _scrub_midrun_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else "unmeasured"
    if isinstance(value, Mapping):
        clean: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if _FORBIDDEN_BLIND_WORDS_RE.search(ks) or _FORBIDDEN_BLIND_FINGER_COUNT_RE.search(ks):
                ks = "redacted_key"
            clean[ks] = _scrub_midrun_value(v)
        return clean
    if isinstance(value, (list, tuple)):
        return [_scrub_midrun_value(item) for item in value]
    return _scrub_midrun_text(value)


def summarize_diagnostics_for_midrun(diagnostics: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build a strictly blinded, noise-filtered diagnostic summary for visual-first mid-run review."""
    empty_arm = {
        "by_side": {},
        "total_violation_frames": 0,
        "total_new_violation_frames": 0,
        "same_frame": False,
        "enforced": False,
        "status": "unmeasured",
    }
    empty_drift = {
        "chains": [],
        "worst_idle_chain": None,
        "worst_active_chain": None,
        "contact_partition_status": "unmeasured",
        "status": "unmeasured",
    }
    if not isinstance(diagnostics, Mapping) or not diagnostics:
        return {
            "schema": "trajectory.eval_diagnostics.v1",
            "status": "unmeasured",
            "arm_reachability_violations": empty_arm,
            "all_chain_posture_drift": empty_drift,
            "contact_load_summary": {"by_object": {}, "status": "unmeasured"},
            "in_hand_stability": {"by_object": {}, "by_hand": {}, "status": "unmeasured"},
        }

    arm_raw = diagnostics.get("arm_reachability_violations")
    if isinstance(arm_raw, Mapping):
        arm_out = dict(arm_raw)
        if "total_new_violation_frames" not in arm_out:
            arm_out["total_new_violation_frames"] = int(arm_out.get("total_violation_frames", 0) or 0)
        if "enforced" not in arm_out:
            arm_out["enforced"] = bool(arm_out.get("status") == "measured")
        if "same_frame" not in arm_out:
            arm_out["same_frame"] = bool(arm_out["enforced"])
    else:
        arm_out = dict(empty_arm)

    drift_raw = diagnostics.get("all_chain_posture_drift")
    if isinstance(drift_raw, Mapping):
        chains_out = [
            {
                "chain_id": str(ch.get("chain_id") or ""),
                "side": str(ch.get("side") or ""),
                "is_in_contact": ch.get("is_in_contact", "unmeasured"),
                "mean_joint_drift_deg": ch.get("mean_joint_drift_deg", "unmeasured"),
                "max_joint_drift_deg": ch.get("max_joint_drift_deg", "unmeasured"),
                "endpoint_dir_angle_deg": ch.get("endpoint_dir_angle_deg", "unmeasured"),
            }
            for ch in (drift_raw.get("chains") or ())
            if isinstance(ch, Mapping)
        ]
        drift_out = {
            "chains": chains_out,
            "worst_idle_chain": dict(drift_raw["worst_idle_chain"])
            if isinstance(drift_raw.get("worst_idle_chain"), Mapping)
            else None,
            "worst_active_chain": dict(drift_raw["worst_active_chain"])
            if isinstance(drift_raw.get("worst_active_chain"), Mapping)
            else None,
            "contact_partition_status": drift_raw.get("contact_partition_status", "unmeasured"),
            "status": drift_raw.get("status", "unmeasured"),
        }
    else:
        drift_out = dict(empty_drift)

    cls_raw = diagnostics.get("contact_load_summary")
    ihs_raw = diagnostics.get("in_hand_stability")
    raw_cls_by_obj = cls_raw.get("by_object") if isinstance(cls_raw, Mapping) else None
    raw_ihs_by_obj = ihs_raw.get("by_object") if isinstance(ihs_raw, Mapping) else None
    all_obj_keys: set[str] = set()
    if isinstance(raw_cls_by_obj, Mapping):
        all_obj_keys.update(str(k) for k in raw_cls_by_obj.keys())
    if isinstance(raw_ihs_by_obj, Mapping):
        all_obj_keys.update(str(k) for k in raw_ihs_by_obj.keys())
    shared_emap = build_entity_anonymizer(sorted(all_obj_keys)) if all_obj_keys else {}

    anon_by_obj: dict[str, Any] = {}
    if isinstance(cls_raw, Mapping):
        if isinstance(raw_cls_by_obj, Mapping) and raw_cls_by_obj:
            for oid, oval in sorted(raw_cls_by_obj.items()):
                eanon = shared_emap.get(str(oid), str(oid))
                anon_by_obj[eanon] = (
                    {k: v for k, v in oval.items() if k != "region_ratios"}
                    if isinstance(oval, Mapping)
                    else oval
                )
        cls_out = {"by_object": anon_by_obj, "status": cls_raw.get("status", "unmeasured")}
    else:
        cls_out = {"by_object": {}, "status": "unmeasured"}

    anon_ihs_obj: dict[str, Any] = {}
    if isinstance(ihs_raw, Mapping):
        if isinstance(raw_ihs_by_obj, Mapping) and raw_ihs_by_obj:
            for oid, oval in sorted(raw_ihs_by_obj.items()):
                eanon = shared_emap.get(str(oid), str(oid))
                anon_ihs_obj[eanon] = dict(oval) if isinstance(oval, Mapping) else oval
        ihs_out = {
            "by_object": anon_ihs_obj,
            "by_hand": dict(ihs_raw.get("by_hand") or {}) if isinstance(ihs_raw.get("by_hand"), Mapping) else {},
            "status": ihs_raw.get("status", "unmeasured"),
        }
    else:
        ihs_out = {"by_object": {}, "by_hand": {}, "status": "unmeasured"}

    summary = {
        "schema": "trajectory.eval_diagnostics.v1",
        "arm_reachability_violations": arm_out,
        "all_chain_posture_drift": drift_out,
        "contact_load_summary": cls_out,
        "in_hand_stability": ihs_out,
    }
    clean = _scrub_midrun_value(sanitize_blind_mapping(summary))
    _scan_blind_value(clean, field_path="midrun_diagnostics")
    return clean


def select_slice_keyframe_times(window_s: tuple[float, float]) -> list[float]:
    """Select start, midpoint, and end timestamps for a proposed commit slice."""
    t0, t1 = float(window_s[0]), float(window_s[1])
    if not (math.isfinite(t0) and math.isfinite(t1)):
        raise ValueError(f"Non-finite slice window_s: {window_s!r}")
    if t1 <= t0 + _SLICE_DEGENERATE_EPS_S:
        return [round(t0, 6)]
    return [round(t0, 6), round(0.5 * (t0 + t1), 6), round(t1, 6)]


def _infer_image_mime_type(path: Path | None = None, b64_str: str | None = None, explicit: str | None = None) -> str:
    if explicit and str(explicit).strip().lower().startswith("image/"):
        return str(explicit).strip().lower()
    if path is not None:
        suf = path.suffix.lower()
        if suf in (".jpg", ".jpeg"):
            return "image/jpeg"
        if suf == ".png":
            return "image/png"
        if suf == ".webp":
            return "image/webp"
    if b64_str:
        s = str(b64_str).strip()
        if s.startswith("/9j/"):
            return "image/jpeg"
        if s.startswith("iVBOR"):
            return "image/png"
    return "image/png"


def select_slice_event_keyframes(
    window_s: tuple[float, float],
    *,
    step_series: Mapping[str, Any] | None = None,
    n_slice: int | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    max_keyframes: int = 5,
    rgb_valid_info: Mapping[str, Any] | None = None,
    camera_track: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Select slice-bounded overview & physics-event keyframes strictly within `[t0, t1]` (`[:n_slice]`).

    Detects contact onset, contact load peak, per-side wrist drift peak, and command/pose spike
    (including tail peaks near `t1`) purely from slice-local telemetry without hardcoded timestamps.
    """
    import numpy as np

    t0, t1 = float(window_s[0]), float(window_s[1])
    if not (math.isfinite(t0) and math.isfinite(t1)):
        raise ValueError(f"Non-finite slice window_s: {window_s!r}")
    if t1 < t0:
        t0, t1 = t1, t0
    if t1 <= t0 + _SLICE_DEGENERATE_EPS_S:
        return [{"time_s": round(t0, 6), "reason": "slice_start", "side": None}]

    from core.review.evidence_keyframes import (
        extract_object_motion_series_from_step_series,
        select_unified_evidence_keyframes,
    )

    contact_series: dict[str, Any] | None = None
    object_motion_series: dict[str, Any] | None = None
    drift_peaks: list[dict[str, Any]] = []
    extra_events: list[dict[str, Any]] = []

    if isinstance(step_series, Mapping) and step_series.get("reference_times_s") is not None:
        rt_all = np.asarray(step_series["reference_times_s"], dtype=np.float64).reshape(-1)
        limit = int(rt_all.size) if n_slice is None else max(1, min(int(rt_all.size), int(n_slice)))
        rt = rt_all[:limit]
        in_win = np.isfinite(rt) & (rt >= t0 - 1e-6) & (rt <= t1 + 1e-6)
        object_motion_series = extract_object_motion_series_from_step_series(step_series, limit=limit)

        # 1) Contact series strictly inside [:limit]
        ctab = step_series.get("contact_table")
        if isinstance(ctab, Mapping) and rt.size > 0:
            offsets = np.asarray(ctab.get("step_offsets", ()), dtype=np.int64).reshape(-1)
            forces = np.asarray(ctab.get("normal_force_n", ()), dtype=np.float64).reshape(-1)
            hsides = ctab.get("hand_side") or ()
            oents = ctab.get("obj_entity") or ()
            static_set = set(str(s) for s in (step_series.get("static_entities") or ())) | {"table", "floor", "world", "env"}
            if offsets.size >= limit + 1 and forces.size >= int(offsets[limit]):
                step_f = np.zeros((limit,), dtype=np.float64)
                side_f: dict[str, np.ndarray] = {}
                for ti in range(limit):
                    if not in_win[ti]:
                        continue
                    s0, s1 = int(offsets[ti]), int(offsets[ti + 1])
                    for ci in range(s0, s1):
                        oe = str(oents[ci]) if ci < len(oents) else ""
                        if oe in static_set:
                            continue
                        fv = float(forces[ci]) if math.isfinite(float(forces[ci])) else 0.0
                        if fv <= 0.0:
                            continue
                        step_f[ti] += fv
                        hs = str(hsides[ci]).strip().lower() if ci < len(hsides) else ""
                        if hs in ("left", "right"):
                            if hs not in side_f:
                                side_f[hs] = np.zeros((limit,), dtype=np.float64)
                            side_f[hs][ti] += fv
                dom_sides = [
                    (max(side_f.keys(), key=lambda s: float(side_f[s][ti])) if side_f and step_f[ti] > 0.0 else None)
                    for ti in range(limit)
                ]
                contact_series = {
                    "times_s": rt,
                    "total_force_n": step_f,
                    "dominant_side": dom_sides,
                }

        # 2) Per-side wrist drift peak strictly inside [:limit] (bimanual aware!)
        wks = step_series.get("wrist_kinematics_steps")
        p1 = step_series.get("pass1_hand_tracks")
        if isinstance(wks, Mapping) and isinstance(p1, Mapping) and rt.size > 0:
            side_drifts: list[tuple[float, float, str]] = []
            for side in sorted(wks.keys()):
                wmap = wks.get(side)
                ref_map = p1.get(side)
                if not (isinstance(wmap, Mapping) and isinstance(ref_map, Mapping)):
                    continue
                wpos = wmap.get("wrist_qpos_pos")
                rpos = ref_map.get("pos_m") if ref_map.get("pos_m") is not None else ref_map.get("wrist_pos_m")
                rtimes = ref_map.get("times_s")
                if wpos is None or rpos is None or rtimes is None:
                    continue
                wp = np.asarray(wpos, dtype=np.float64)[:limit]
                rp = np.asarray(rpos, dtype=np.float64)
                rt_ref = np.asarray(rtimes, dtype=np.float64).reshape(-1)
                if wp.ndim != 2 or wp.shape[0] != limit or rp.ndim != 2 or rt_ref.size == 0 or rp.shape[0] != rt_ref.size:
                    continue
                ref_interp = np.stack([np.interp(rt, rt_ref, rp[:, d]) for d in range(3)], axis=-1)
                err_m = np.linalg.norm(wp - ref_interp, axis=-1)
                valid_e = in_win & np.isfinite(err_m)
                if np.any(valid_e):
                    v_idx = np.flatnonzero(valid_e)
                    pk_i = int(v_idx[int(np.argmax(err_m[v_idx]))])
                    side_drifts.append((float(err_m[pk_i]), float(rt[pk_i]), str(side).strip().lower()))
            side_drifts.sort(key=lambda x: x[0], reverse=True)
            for rank_s, (err_val, t_pk, side_lbl) in enumerate(side_drifts):
                if err_val >= float(DEFAULT_WRIST_DRIFT_MIN_M):
                    drift_peaks.append({
                        "time_s": float(t_pk),
                        "reason": f"wrist_drift_peak_{side_lbl}",
                        "side": side_lbl if side_lbl in ("left", "right") else None,
                        "priority": 3 + rank_s,
                        "protected": rank_s == 0,
                    })

        # 3) Command / pose step-delta spike strictly masked to window [t0, t1]
        sc_raw = step_series.get("state_ctrl")
        if sc_raw is not None and rt.size >= 3:
            sc_arr = np.asarray(sc_raw, dtype=np.float64)[:limit]
            if sc_arr.ndim == 2 and sc_arr.shape[0] >= 3 and sc_arr.shape[1] > 0:
                du = np.max(np.abs(np.diff(sc_arr, axis=0)), axis=1)
                win_du = in_win[:-1] & in_win[1:] & np.isfinite(du)
                if np.any(win_du):
                    med_du = float(np.median(du[win_du]))
                    max_i = int(np.nanargmax(np.where(win_du, du, -1.0)))
                    max_du = float(du[max_i])
                    if max_du > max(float(DEFAULT_COMMAND_SPIKE_FLOOR_RAD), float(DEFAULT_COMMAND_SPIKE_RATIO) * med_du):
                        t_sp = float(rt[min(limit - 1, max_i + 1)])
                        extra_events.append({
                            "time_s": float(t_sp),
                            "reason": "command_spike_peak",
                            "side": None,
                            "priority": 4,
                            "protected": True,
                        })

    # 4) Diagnostics-provided wrist drift peak fallback strictly inside [t0, t1]
    if isinstance(diagnostics, Mapping):
        for key in ("wrist_drift_vs_video", "wrist_drift_vs_pass1"):
            dm = diagnostics.get(key)
            if not isinstance(dm, Mapping):
                continue
            for side_k, sdoc in sorted(dm.items()):
                if not isinstance(sdoc, Mapping):
                    continue
                pt = sdoc.get("wrist_pos_drift_time_s")
                if isinstance(pt, (int, float)) and not isinstance(pt, bool) and math.isfinite(float(pt)):
                    if t0 - 1e-6 <= float(pt) <= t1 + 1e-6:
                        slbl = str(side_k).strip().lower()
                        drift_peaks.append({
                            "time_s": float(pt),
                            "reason": f"wrist_drift_peak_{slbl}",
                            "side": slbl if slbl in ("left", "right") else None,
                            "priority": 3,
                            "protected": True,
                        })

    return select_unified_evidence_keyframes(
        (t0, t1),
        contact_series=contact_series,
        object_motion_series=object_motion_series,
        drift_peaks=drift_peaks,
        extra_events=extra_events,
        max_frames=max(3, int(max_keyframes)),
        include_boundaries=True,
        start_reason="slice_start",
        end_reason="slice_end",
        mid_reason="slice_mid",
        min_sep_divisor=10.0,
        min_sep_cap_s=0.08,
        load_bearing_force_n=float(DEFAULT_LOAD_BEARING_FORCE_N),
        event_dedup_s=float(DEFAULT_EVENT_DEDUP_S),
        always_include_side_key=True,
        rgb_valid_info=rgb_valid_info,
        camera_track=camera_track,
    )


def render_midrun_closeup_sheet(
    *,
    model: Any,
    binding: Any | None,
    ref_times_slice: Any,
    states_int_slice: Any,
    keyframes: Sequence[Mapping[str, Any]],
    rgb_resolver: Callable[[float], Any] | None,
    staged_resolver: Callable[[float], Mapping[str, Any] | None] | None,
    camera_track: Mapping[str, Any] | None,
    out_path: str | Path,
    max_rows: int = 3,
    embodiment_spec: Mapping[str, Any] | None = None,
    region_map: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Render blinded native-res ROI close-up sheet for slice event keyframes via shared `core.review.closeup_roi`.

    Anchors ROI on reference/Stage-3 state when `staged_resolver` is available so a drifted candidate
    cannot pull the close-up away from the real human hand, supports distinct bimanual focus targets,
    explicitly labels supplementary sim views `sim-only`, and NEVER upscales thumbnails as native.
    """
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    rt = np.asarray(ref_times_slice, dtype=np.float64).reshape(-1)
    si = np.asarray(states_int_slice, dtype=np.float64)
    if rt.size == 0 or si.ndim != 2 or si.shape[0] == 0:
        return None

    prio_map = {
        "contact_onset": 0,
        "contact_load_peak": 1,
        "command_spike_peak": 2,
        "slice_mid": 5,
        "slice_end": 6,
        "slice_start": 7,
    }

    def _kf_prio(k: Mapping[str, Any]) -> tuple[int, float]:
        r = str(k.get("reason") or "")
        if r.startswith("wrist_drift_peak"):
            return (1, float(k.get("time_s", 0.0)))
        return (prio_map.get(r, 4), float(k.get("time_s", 0.0)))

    picked_kfs = sorted(keyframes, key=_kf_prio)[: max(1, int(max_rows))]
    picked_kfs.sort(key=lambda k: float(k["time_s"]))

    tile_w, tile_h = DEFAULT_CLOSEUP_TILE_WH
    hdr_h = 22
    banner_h = 26
    font = ImageFont.load_default()
    rd_sim = mujoco.MjData(model)
    rd_anchor = mujoco.MjData(model)
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)

    row_strips: list[Image.Image] = []
    provenance_rows: list[dict[str, Any]] = []
    video_path = getattr(rgb_resolver, "video_path", None) if callable(rgb_resolver) else None

    for kf in picked_kfs:
        if len(row_strips) >= max(1, int(max_rows)):
            break
        ts = float(kf["time_s"])
        reason = str(kf.get("reason") or "event")
        pref_side = kf.get("side")
        idx = max(0, min(int(si.shape[0]) - 1, int(np.argmin(np.abs(rt - ts)))))
        st_sim = np.asarray(si[idx], dtype=np.float64).reshape(-1)

        mujoco.mj_resetData(model, rd_sim)
        mujoco.mj_setState(model, rd_sim, st_sim, int(mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_forward(model, rd_sim)

        # Anchor-first framing: use reference/Stage-3 state when available so drifted candidate never steals ROI!
        anchor_data = rd_sim
        if callable(staged_resolver):
            try:
                st_snap = staged_resolver(ts)
                if isinstance(st_snap, Mapping) and st_snap.get("integration_state") is not None:
                    mujoco.mj_resetData(model, rd_anchor)
                    mujoco.mj_setState(
                        model,
                        rd_anchor,
                        np.asarray(st_snap["integration_state"], dtype=np.float64).reshape(-1),
                        int(mujoco.mjtState.mjSTATE_INTEGRATION),
                    )
                    mujoco.mj_forward(model, rd_anchor)
                    anchor_data = rd_anchor
            except Exception:
                anchor_data = rd_sim

        # Decode genuine native RGB frame (NEVER upscale 384x216 thumbnail!)
        rgb_doc: dict[str, Any]
        if video_path is not None and Path(video_path).is_file():
            rgb_doc = decode_native_rgb_frame(video_path, ts, camera_track=camera_track)
        elif callable(rgb_resolver):
            raw_r = rgb_resolver(ts)
            cam_lk = lookup_camera_frame(camera_track, ts)
            if isinstance(raw_r, Mapping):
                rgb_doc = dict(raw_r)
                for ck, cv in cam_lk.items():
                    rgb_doc.setdefault(ck, cv)
            elif raw_r is not None:
                im_r = raw_r.convert("RGB") if isinstance(raw_r, Image.Image) else Image.fromarray(np.asarray(raw_r, dtype=np.uint8)[..., :3])
                cwh_exp = cam_lk.get("camera_size_wh")
                is_small = bool(
                    cwh_exp is not None
                    and int(cwh_exp[0]) > 0
                    and int(cwh_exp[1]) > 0
                    and (int(im_r.width) < int(cwh_exp[0]) * 0.5 or int(im_r.height) < int(cwh_exp[1]) * 0.5)
                )
                rgb_doc = {
                    **cam_lk,
                    "status": "non_native_input" if is_small else "delivered",
                    "delivered": True,
                    "is_native": not is_small,
                    "rgb": np.ascontiguousarray(np.asarray(im_r, dtype=np.uint8)),
                    "width": int(im_r.width),
                    "height": int(im_r.height),
                    "native_wh": [int(im_r.width), int(im_r.height)],
                }
            else:
                rgb_doc = {**cam_lk, "status": "unavailable", "delivered": False, "is_native": False, "rgb": None}
        else:
            cam_lk = lookup_camera_frame(camera_track, ts)
            rgb_doc = {**cam_lk, "status": "unavailable", "delivered": False, "is_native": False, "rgb": None}

        cam_status = str(rgb_doc.get("camera_status") or "missing_camera")
        cam_err_s = rgb_doc.get("camera_time_error_s")
        T_wc = rgb_doc.get("T_world_camera")
        K_mat = rgb_doc.get("K")
        is_nat = bool(rgb_doc.get("is_native")) and bool(rgb_doc.get("delivered")) and rgb_doc.get("rgb") is not None
        nat_rgb = rgb_doc.get("rgb") if is_nat else None
        nat_wh = (int(nat_rgb.shape[1]), int(nat_rgb.shape[0])) if nat_rgb is not None else rgb_doc.get("camera_size_wh")
        # P0-2 fix: decode_native_rgb_frame already updated camera_size_wh to (w_out, h_out),
        # so rescaling here ONLY runs for external raw dicts whose camera_size_wh genuinely differs from nat_wh.
        if K_mat is not None and nat_wh is not None:
            cwh = rgb_doc.get("camera_size_wh")
            if cwh is not None and (int(cwh[0]) != int(nat_wh[0]) or int(cwh[1]) != int(nat_wh[1])):
                K_mat = rescale_intrinsics_for_resize(K_mat, (int(cwh[0]), int(cwh[1])), (int(nat_wh[0]), int(nat_wh[1])))

        focus_targets = resolve_bimanual_focus_targets(
            model,
            anchor_data,
            preferred_sides=[str(pref_side)] if pref_side in ("left", "right") else None,
            binding=binding,
        )
        # Keep total rows bounded within max_rows while preserving distinct bimanual sides when space permits
        slots_left = max(1, int(max_rows) - len(row_strips))
        for ft in focus_targets[:slots_left]:
            ctr_w = np.asarray(ft["center_world_m"], dtype=np.float64)
            rad_m = float(ft["radius_m"])
            flbl = str(ft["focus_label"])
            roi_info = (
                compute_aligned_roi_crop_box(
                    ctr_w,
                    rad_m,
                    T_wc,
                    K_mat,
                    int(nat_wh[0]),
                    int(nat_wh[1]),
                    target_wh=(tile_w, tile_h),
                )
                if (T_wc is not None and K_mat is not None and nat_wh is not None)
                else {"valid": False, "crop_box_xyxy": None, "norm_box": None, "K_crop": None}
            )
            crop_box = roi_info.get("crop_box_xyxy")
            norm_box = roi_info.get("norm_box")

            # Panel 0: Native RGB crop (NEVER upscale non-native fallback!)
            if nat_rgb is not None and roi_info["valid"] and crop_box is not None:
                x0, y0, x1, y1 = crop_box
                rgb_tile = Image.fromarray(nat_rgb[y0:y1, x0:x1]).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                rgb_hdr = f"t={ts:.2f}s | rgb_crop [{flbl}] ({reason})"
            elif nat_rgb is not None:
                import core  # noqa: F401
                from library.review_triptych import _letterbox_image

                rgb_tile = _letterbox_image(Image.fromarray(nat_rgb, "RGB"), tile_w, tile_h)
                unproj_lbl = "roi_out_of_view" if cam_status == "aligned" else cam_status
                rgb_hdr = f"t={ts:.2f}s | rgb_full [{unproj_lbl}]"
            elif rgb_doc.get("status") in ("thumbnail_fallback", "non_native_input"):
                rgb_tile = draw_status_placeholder_tile(
                    tile_w, tile_h, time_s=ts, status_tag="NON_NATIVE_FALLBACK", detail="downscaled input not upscaled"
                )
                rgb_hdr = f"t={ts:.2f}s | NON_NATIVE_FALLBACK"
            else:
                rgb_tile = draw_status_placeholder_tile(
                    tile_w, tile_h, time_s=ts, status_tag="RGB_DECODE_FAILED", detail=f"status={rgb_doc.get('status')}"
                )
                rgb_hdr = f"t={ts:.2f}s | RGB_DECODE_FAILED"

            # Panel 1: Camera-matched Candidate Sim crop on exact shared norm_box
            if T_wc is not None and K_mat is not None and nat_wh is not None and norm_box is not None:
                sim_crop = render_camera_matched_sim_crop(
                    model,
                    rd_sim,
                    T_world_camera=T_wc,
                    K_native=K_mat,
                    native_wh=(int(nat_wh[0]), int(nat_wh[1])),
                    norm_box=norm_box,
                    out_wh=(tile_w, tile_h),
                    max_render_dim=min(MAX_RENDER_DIM, DEFAULT_INTERACTIVE_MAX_RENDER_DIM),
                    scene_option=opt,
                    headlight_gain=DEFAULT_CLOSEUP_HEADLIGHT_GAIN,
                    brightness_gain=DEFAULT_CLOSEUP_BRIGHTNESS_GAIN,
                )
                sim_tile = sim_crop["image"]
                sim_hdr = f"t={ts:.2f}s | sim_crop [{flbl}] (cam-matched)"
            else:
                sim_tile = render_free_camera_tile(
                    model,
                    rd_sim,
                    lookat=ctr_w,
                    distance=max(0.28, 2.3 * rad_m),
                    azimuth=camera_azimuth_deg_from_pose(T_wc, ctr_w),
                    elevation=-24.0,
                    out_wh=(tile_w, tile_h),
                    scene_option=opt,
                )
                unproj_sim_lbl = "roi_out_of_view" if cam_status == "aligned" else cam_status
                sim_hdr = f"t={ts:.2f}s | sim_focus [{unproj_sim_lbl}, sim-only]"

            # Panel 2: Supplementary oblique sim-only view (explicitly labeled sim-only, consistent lighting!)
            ob_dist = max(0.26, 2.1 * rad_m)
            ob_az = camera_azimuth_deg_from_pose(T_wc, ctr_w) + 65.0
            ob_el = -20.0
            oblique_tile = render_free_camera_tile(
                model,
                rd_sim,
                lookat=ctr_w,
                distance=ob_dist,
                azimuth=ob_az,
                elevation=ob_el,
                out_wh=(tile_w, tile_h),
                scene_option=opt,
            )
            if embodiment_spec and region_map:
                from core.review.zone_overlay import annotate_oblique_zone_markers

                ft_side = str(ft.get("side") or "").strip()
                oblique_tile = annotate_oblique_zone_markers(
                    oblique_tile,
                    model,
                    rd_sim,
                    lookat=ctr_w,
                    distance=ob_dist,
                    azimuth=ob_az,
                    elevation=ob_el,
                    embodiment_spec=embodiment_spec,
                    region_map=region_map,
                    focus_sides=[ft_side] if ft_side in ("left", "right") else None,
                )
            oblique_hdr = f"t={ts:.2f}s | sim_oblique [{flbl}] (sim-only)"

            strip = Image.new("RGB", (3 * tile_w, hdr_h + tile_h), (18, 20, 26))
            draw = ImageDraw.Draw(strip)
            for ci, (hdr_txt, pnl) in enumerate(((rgb_hdr, rgb_tile), (sim_hdr, sim_tile), (oblique_hdr, oblique_tile))):
                ox = ci * tile_w
                draw.text((ox + 6, 5), _scrub_midrun_text(hdr_txt), fill=(228, 234, 245), font=font)
                strip.paste(pnl, (ox, hdr_h))
            row_strips.append(strip)
            provenance_rows.append(build_closeup_provenance_record(
                ref_time_s=ts,
                source_frame=rgb_doc.get("frame_index"),
                source_pts_s=rgb_doc.get("source_pts_s"),
                crop_box_xyxy=crop_box,
                norm_box=norm_box,
                native_wh=nat_wh,
                is_native_rgb=bool(is_nat),
                rgb_status=str(rgb_doc.get("status") or "unavailable"),
                camera_status=cam_status,
                camera_time_error_s=cam_err_s,
                entity=_scrub_midrun_text(flbl),
                focus_label=_scrub_midrun_text(flbl),
                reason=_scrub_midrun_text(reason),
                K_crop=roi_info.get("K_crop"),
            ))

    if not row_strips:
        return None

    total_w = row_strips[0].width
    total_h = banner_h + sum(im.height for im in row_strips)
    sheet = Image.new("RGB", (total_w, total_h), (14, 16, 22))
    draw_s = ImageDraw.Draw(sheet)
    draw_s.text(
        (8, 6),
        "Native ROI close-ups (sim_oblique is sim-only; use UNKNOWN only if primary real RGB interaction is persistently unobservable)",
        fill=(235, 210, 140),
        font=font,
    )
    y_cur = banner_h
    for st_im in row_strips:
        sheet.paste(st_im, (0, y_cur))
        y_cur += st_im.height

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=90)
    raw_bytes = buf.getvalue()
    out_p = Path(out_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    provenance_rows = [finalize_closeup_provenance(prow, image_sha256=sha) for prow in provenance_rows]
    return {
        "path": str(out_p),
        "sha256": sha,
        "mime_type": "image/jpeg",
        "bytes": len(raw_bytes),
        "wire_b64": base64.b64encode(raw_bytes).decode("ascii"),
        "provenance": provenance_rows,
    }


def build_midrun_user_prompt(
    *,
    anonymous_id: str,
    slice_window_s: tuple[float, float],
    diagnostics_summary: Mapping[str, Any],
    image_labels: Sequence[str],
    closeup_provenance: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "anonymous_id": str(anonymous_id),
        "slice_window_s": [round(float(slice_window_s[0]), 4), round(float(slice_window_s[1]), 4)],
        "attached_images": [{"image_ref": str(lbl), "order": idx} for idx, lbl in enumerate(image_labels)],
        "diagnostics": _scrub_midrun_value(sanitize_blind_mapping(dict(diagnostics_summary))),
    }
    if closeup_provenance:
        payload["closeup_provenance"] = _scrub_midrun_value(
            [sanitize_blind_mapping(dict(p)) for p in closeup_provenance]
        )
    _scan_blind_value(payload, field_path="midrun_user_payload")
    return (
        "Inspect the attached slice keyframe overview and any native ROI close-up sheet "
        "(Real RGB vs Candidate Sim; panels labeled sim-only are supplementary simulation views only) "
        "and the blinded summary below, then return ONLY the compact JSON verdict.\n\n"
        + json.dumps(payload, indent=2, sort_keys=True)
    )


def build_midrun_check_bundle(
    *,
    slice_window_s: tuple[float, float],
    image_paths: Sequence[str | Path] = (),
    images_b64: Sequence[str] = (),
    image_mime_types: Sequence[str] = (),
    image_labels: Sequence[str] = (),
    diagnostics: Mapping[str, Any] | None = None,
    anonymous_id: str | None = None,
    closeup_provenance: Sequence[Mapping[str, Any]] | None = None,
    candidate_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and blind-validate a visual-first pre-commit mid-run check bundle."""
    aid = str(anonymous_id or make_anonymous_id("mid"))
    _scan_blind_value(aid, field_path="anonymous_id")
    t0, t1 = float(slice_window_s[0]), float(slice_window_s[1])
    if not (math.isfinite(t0) and math.isfinite(t1) and t1 >= t0):
        raise ValueError(f"Invalid slice_window_s={slice_window_s!r}")

    resolved_paths: list[str] = []
    encoded_images: list[str] = []
    mime_types: list[str] = []
    explicit_mimes = list(image_mime_types or ())
    for idx_p, raw_p in enumerate(image_paths):
        p = Path(str(raw_p))
        if not p.is_file():
            raise FileNotFoundError(f"Mid-run keyframe image missing on disk: {p}")
        resolved_paths.append(str(p.resolve()))
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        encoded_images.append(b64)
        exp_m = explicit_mimes[idx_p] if idx_p < len(explicit_mimes) else None
        mime_types.append(_infer_image_mime_type(path=p, b64_str=b64, explicit=exp_m))
    base_off = len(resolved_paths)
    for idx_b, raw_b64 in enumerate(images_b64):
        b_str = str(raw_b64 or "").strip()
        if b_str:
            encoded_images.append(b_str)
            m_idx = base_off + idx_b
            exp_m = explicit_mimes[m_idx] if m_idx < len(explicit_mimes) else None
            mime_types.append(_infer_image_mime_type(b64_str=b_str, explicit=exp_m))
    if not encoded_images:
        raise ValueError("Mid-run visual check requires at least one keyframe comparison image")

    diag_summary = summarize_diagnostics_for_midrun(diagnostics)
    if image_labels and len(image_labels) == len(encoded_images):
        labels = tuple(_scrub_midrun_text(lbl) for lbl in image_labels)
    else:
        labels = tuple(f"keyframe_{i + 1}" for i in range(len(encoded_images)))
    clean_prov = (
        _scrub_midrun_value([sanitize_blind_mapping(dict(p)) for p in closeup_provenance])
        if closeup_provenance
        else []
    )
    user_text = build_midrun_user_prompt(
        anonymous_id=aid,
        slice_window_s=(t0, t1),
        diagnostics_summary=diag_summary,
        image_labels=labels,
        closeup_provenance=clean_prov if clean_prov else None,
    )
    bundle_out: dict[str, Any] = {
        "schema": "trajectory.midrun_check_bundle.v1",
        "status": "ready",
        "anonymous_id": aid,
        "slice_window_s": [round(t0, 6), round(t1, 6)],
        "image_paths": resolved_paths,
        "images_b64": encoded_images,
        "image_mime_types": mime_types,
        "image_labels": list(labels),
        "closeup_provenance": clean_prov,
        "diagnostics_summary": diag_summary,
        "system_prompt": MIDRUN_SYSTEM_PROMPT,
        "user_text": user_text,
    }
    if isinstance(candidate_binding, Mapping):
        bundle_out["candidate_binding"] = dict(candidate_binding)
    return bundle_out


def parse_midrun_response(raw_text: str) -> dict[str, Any]:
    """Parse and validate compact mid-run check JSON verdict (PASS | BLOCK | UNKNOWN)."""
    doc = _extract_json_object(raw_text)
    status = str(doc.get("status") or "").strip().upper()
    if status not in _VALID_MIDRUN_STATUSES:
        raise ValueError(f"Unsupported mid-run check status: {status!r}")
    raw_axes = doc.get("blocking_axes")
    if raw_axes is None:
        raw_axes = []
    if not isinstance(raw_axes, list):
        raise ValueError("Mid-run check 'blocking_axes' must be a JSON array")
    axes = [_scrub_midrun_text(a, feedback=True).strip() for a in raw_axes if _scrub_midrun_text(a, feedback=True).strip()]
    disc = _scrub_midrun_text(doc.get("objective_discrepancy") or "", feedback=True).strip()
    if status == "BLOCK" and not disc:
        raise ValueError("Mid-run BLOCK verdict requires non-empty objective_discrepancy")
    if status == "PASS" and axes:
        status = "BLOCK"
        if not disc or disc.lower() == "none":
            disc = f"Blocking axes reported: {', '.join(axes)}"
    if status == "UNKNOWN" and not disc:
        disc = "Real demonstration contact occluded or unverifiable"
    return {
        "status": status,
        "blocking_axes": axes,
        "objective_discrepancy": disc or "none",
    }


def _invoke_midrun_bridge_subprocess(
    payload: Mapping[str, Any],
    *,
    node_bin: str | Path | None = None,
    bridge_path: str | Path | None = None,
    timeout_s: float = DEFAULT_MIDRUN_CHECK_TIMEOUT_S,
) -> dict[str, Any]:
    eff_timeout_s = float(timeout_s)
    if not math.isfinite(eff_timeout_s) or eff_timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
    bp = Path(bridge_path).resolve() if bridge_path else (Path(__file__).resolve().parents[1] / "pi" / "llm_bridge.mjs")
    if not bp.is_file():
        raise FileNotFoundError(f"LLM bridge script missing: {bp}")
    env = os.environ.copy()
    if any(env.get(k) for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")):
        env.setdefault("NODE_USE_ENV_PROXY", "1")
    proc = subprocess.run(
        [_resolve_node_executable(node_bin), str(bp)],
        input=json.dumps(dict(payload)),
        capture_output=True,
        text=True,
        env=env,
        timeout=eff_timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = redact_secret_text(proc.stderr.strip() or proc.stdout.strip() or f"exit_code={proc.returncode}")
        raise RuntimeError(f"llm_bridge failed ({proc.returncode}): {err_msg}")
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError("llm_bridge produced empty stdout")
    return json.loads(stdout.splitlines()[-1])


def run_midrun_visual_check(
    bundle: Mapping[str, Any],
    *,
    bridge_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    provider: str = "openai-codex",
    model: str = "gpt-6.3-astra",
    thinking: str = DEFAULT_MIDRUN_THINKING,
    node_bin: str | Path | None = None,
    bridge_path: str | Path | None = None,
    credential_path: str | Path | None = None,
    auth_path: str | Path | None = None,
    models_path: str | Path | None = None,
    base_url: str | None = None,
    api: str | None = None,
    timeout_s: float = DEFAULT_MIDRUN_CHECK_TIMEOUT_S,
) -> dict[str, Any]:
    """Execute isolated read-only mid-run visual check."""
    t0 = time.monotonic()
    try:
        img_paths = list(bundle.get("image_paths") or ())
        img_b64s = list(bundle.get("images_b64") or ())
        mimes = list(bundle.get("image_mime_types") or ())
        images_payload: list[dict[str, str]] = []
        for p_raw in img_paths:
            p = Path(str(p_raw))
            if not p.is_file():
                raise FileNotFoundError(f"Mid-run image missing: {p}")
            images_payload.append({"path": str(p.resolve())})
        # Include any additional inline images_b64 beyond image_paths (or all images_b64 when image_paths is empty).
        start_b64 = len(img_paths) if img_paths else 0
        for idx_b in range(start_b64, len(img_b64s)):
            s = str(img_b64s[idx_b] or "").strip()
            if s:
                exp_m = str(mimes[idx_b]) if idx_b < len(mimes) else None
                images_payload.append({"data": s, "mimeType": _infer_image_mime_type(b64_str=s, explicit=exp_m)})
        if not images_payload:
            raise ValueError("Mid-run visual check requires at least one keyframe image")

        user_text = str(bundle.get("user_text") or "").strip()
        if not user_text:
            raise ValueError("Mid-run bundle missing user_text")
        _scan_blind_value(user_text, field_path="midrun_user_text")

        request: dict[str, Any] = {
            "provider": str(provider),
            "model": str(model),
            "thinking": str(thinking),
            "system_prompt": str(bundle.get("system_prompt") or MIDRUN_SYSTEM_PROMPT),
            "user_text": user_text,
            "images": images_payload,
        }
        cred_p = _resolve_credential_path(credential_path, provider=str(provider))
        if cred_p:
            request["credential_path"] = cred_p
        if auth_path:
            request["auth_path"] = str(Path(auth_path).expanduser().resolve())
        if models_path:
            request["models_path"] = str(Path(models_path).expanduser().resolve())
        if isinstance(base_url, str) and base_url.strip():
            request["base_url"] = base_url.strip()
        if isinstance(api, str) and api.strip():
            request["api"] = api.strip()

        raw_res = (
            bridge_runner(request)
            if bridge_runner is not None
            else _invoke_midrun_bridge_subprocess(
                request,
                node_bin=node_bin,
                bridge_path=bridge_path,
                timeout_s=timeout_s,
            )
        )
        verdict = parse_midrun_response(str(raw_res.get("text") or ""))
        verdict["latency_s"] = round(time.monotonic() - t0, 4)
        return verdict
    except Exception as exc:
        return {
            "status": "BLOCK",
            "blocking_axes": ["verifier_error"],
            "objective_discrepancy": _scrub_midrun_text(f"Mid-run visual check error ({type(exc).__name__}: {exc})"),
            "latency_s": round(time.monotonic() - t0, 4),
        }


def _load_diagnostics_for_candidate(
    admitted: Mapping[str, Any],
    step_series: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    for src in (admitted.get("diagnostics"), admitted.get("eval_diagnostics"), (step_series or {}).get("diagnostics")):
        if isinstance(src, Mapping):
            return src
    cdir_raw = admitted.get("candidate_dir")
    if cdir_raw:
        cdir = Path(str(cdir_raw))
        for fname in ("DIAGNOSTICS.json", "EVAL_DIAGNOSTICS.json", "METRICS.json"):
            fp = cdir / fname
            if fp.is_file():
                try:
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(doc, Mapping):
                        if isinstance(doc.get("diagnostics"), Mapping):
                            return doc["diagnostics"]
                        if doc.get("schema") == "trajectory.eval_diagnostics.v1" or "all_chain_posture_drift" in doc:
                            return doc
                except (OSError, ValueError):
                    pass
    if any(k in admitted for k in ("arm_reachability_violations", "all_chain_posture_drift")):
        return admitted
    return None


def prepare_midrun_bundle_from_tools(
    tools: Any,
    commit_slice_request: Mapping[str, Any],
    *,
    slice_review: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render start/midpoint/end slice keyframes and assemble a blinded mid-run check bundle."""
    import numpy as np
    from workbench.renderer import DEFAULT_COMPARE_PANEL_SIZE, PersistentRenderer

    try:
        admitted, step_series = tools._resolve_candidate_for_commit(commit_slice_request)
    except Exception as exc:
        return {"status": "skipped", "reason": f"candidate_unavailable:{type(exc).__name__}"}

    model, _scene = tools._load_model_and_scene()
    if model is None:
        return {"status": "skipped", "reason": "model_unavailable"}
    if not isinstance(step_series, Mapping) or step_series.get("reference_times_s") is None:
        return {"status": "skipped", "reason": "step_series_unavailable"}

    ref_times = np.asarray(step_series["reference_times_s"], dtype=np.float64).reshape(-1)
    if ref_times.size == 0:
        return {"status": "skipped", "reason": "step_series_empty"}

    req_prefix = commit_slice_request.get("requested_prefix_steps") or commit_slice_request.get("prefix_steps")
    if req_prefix is None and isinstance(slice_review, Mapping):
        req_prefix = slice_review.get("requested_prefix_steps")
    n_avail = int(ref_times.size)
    try:
        n_slice = max(1, min(n_avail, int(req_prefix) + 1)) if req_prefix is not None else n_avail
    except (TypeError, ValueError):
        n_slice = n_avail

    win_raw = slice_review.get("slice_window_s") if isinstance(slice_review, Mapping) else None
    if isinstance(win_raw, (list, tuple)) and len(win_raw) == 2:
        t0, t1 = float(win_raw[0]), max(float(win_raw[0]), float(win_raw[1]))
    else:
        t0, t1 = float(ref_times[0]), float(ref_times[min(n_avail - 1, n_slice - 1)])
        t1 = max(t0, t1)

    # Compute slice-scoped diagnostics BEFORE event keyframe selection so partial prefixes NEVER see tail events.
    if n_slice < n_avail:
        from workbench._arm_alignment import make_worker_arm_reachability_fn
        from workbench._step_series import slice_step_series_prefix
        from workbench.telemetry import build_eval_diagnostics, slice_step_series_and_compute_telemetry

        sliced_ss = slice_step_series_prefix(step_series, n_slice)
        sliced_tel = slice_step_series_and_compute_telemetry(step_series, n_slice)
        model_meta_slice: Mapping[str, Any] | None = None
        try:
            from core.sim.model_meta import extract_model_meta

            model_meta_slice = extract_model_meta(model, binding=(getattr(_scene, "b", None) if _scene is not None else None))
        except Exception:
            model_meta_slice = None
        ref_tracks_slice = step_series.get("pass1_hand_tracks") if isinstance(step_series.get("pass1_hand_tracks"), Mapping) else None
        arm_fn = make_worker_arm_reachability_fn(_scene, ref_tracks=ref_tracks_slice, model_meta=model_meta_slice)
        diag: Mapping[str, Any] | None = build_eval_diagnostics(
            first_failure={"status": "none"},
            step_series=sliced_ss,
            telemetry=sliced_tel,
            model=model,
            model_meta=model_meta_slice,
            ref_tracks=ref_tracks_slice,
            arm_reachability_fn=arm_fn,
        )
    else:
        sliced_ss = step_series
        diag = _load_diagnostics_for_candidate(admitted, step_series)

    # P1-6 fix: initialize each visual cache independently (never skip camera_track/staged_resolver when rgb_resolver is pre-cached!).
    if getattr(tools, "_scene_sources", None) is not None:
        clip_dir, cfg_p, ref_p = (Path(p) for p in tools._scene_sources)
        if getattr(tools, "_rgb_resolver_cache", None) is None:
            tools._rgb_resolver_cache = tools._build_rgb_resolver(clip_dir, cfg_p)
        if getattr(tools, "_camera_track_cache", None) is None:
            try:
                from library.review_triptych import _try_load_camera_track
                tools._camera_track_cache = _try_load_camera_track(clip_dir, cfg_p)
            except Exception:
                tools._camera_track_cache = None
        if getattr(tools, "_staged_resolver_cache", None) is None and _scene is not None:
            try:
                tools._staged_resolver_cache = tools._build_staged_snapshot_resolver(_scene, clip_dir, ref_p)
            except Exception:
                tools._staged_resolver_cache = None

    rgb_resolver = getattr(tools, "_rgb_resolver_cache", None)
    staged_resolver = getattr(tools, "_staged_resolver_cache", None)
    camera_track = getattr(tools, "_camera_track_cache", None)

    from core.review.evidence_keyframes import load_rgb_valid_info_for_video
    rgb_valid_info = load_rgb_valid_info_for_video(getattr(rgb_resolver, "video_path", None))

    event_kfs = select_slice_event_keyframes(
        (t0, t1),
        step_series=sliced_ss,
        n_slice=n_slice,
        diagnostics=diag,
        max_keyframes=6,
        rgb_valid_info=rgb_valid_info,
        camera_track=camera_track,
    )
    kf_times = [float(kf["time_s"]) for kf in event_kfs]

    si, sc = step_series.get("state_integration"), step_series.get("state_ctrl")
    if si is None and admitted.get("candidate_dir"):
        states_npz = Path(str(admitted["candidate_dir"])) / "STATES.npz"
        if states_npz.is_file():
            try:
                with np.load(states_npz, allow_pickle=False) as doc:
                    si = doc["state_integration"] if "state_integration" in doc else si
                    sc = doc["state_ctrl"] if "state_ctrl" in doc else sc
            except Exception:
                pass
    si_arr = np.asarray(si, dtype=np.float64) if si is not None else None
    sc_arr = np.asarray(sc, dtype=np.float64) if sc is not None else None
    if not (isinstance(si_arr, np.ndarray) and si_arr.ndim == 2 and si_arr.shape[0] > 0):
        return {"status": "skipped", "reason": "integration_states_unavailable"}

    rt_slice = ref_times[:n_slice]
    si_slice = si_arr[: min(int(si_arr.shape[0]), n_slice)]
    rows: list[dict[str, Any]] = []
    for t_q in kf_times:
        idx = max(0, min(int(si_slice.shape[0]) - 1, int(np.argmin(np.abs(rt_slice - float(t_q))))))
        sim_snap: dict[str, Any] = {"time_s": float(rt_slice[idx]), "integration_state": np.asarray(si_slice[idx], dtype=np.float64)}
        if isinstance(sc_arr, np.ndarray) and sc_arr.ndim == 2 and idx < sc_arr.shape[0] and sc_arr.shape[1] == int(model.nu) > 0:
            sim_snap["ctrl"] = np.asarray(sc_arr[idx], dtype=np.float64)
        rows.append({"time_s": float(rt_slice[idx]), "sim": sim_snap})

    renderer = getattr(getattr(tools, "_runtime_cache", None), "_renderer", None)
    if renderer is None:
        if getattr(tools, "_renderer", None) is None:
            tools._renderer = PersistentRenderer()
        renderer = tools._renderer

    out_dir = Path(tools.root) / "outputs" / "midrun_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    cdig_full = str(admitted.get("compiled_digest") or commit_slice_request.get("compiled_digest") or "cand")
    cdig = cdig_full[:16]
    out_png = out_dir / f"midrun_{cdig}_{n_slice}.png"
    compare_cols = ("rgb", "sim", "top") if callable(rgb_resolver) else ("sim", "top")
    try:
        renderer.render_compare_sheet(
            model=model,
            rows=rows,
            compare=compare_cols,
            scale="manipulation",
            focus="auto",
            collision=False,
            width=int(DEFAULT_COMPARE_PANEL_SIZE[0]),
            height=int(DEFAULT_COMPARE_PANEL_SIZE[1]),
            out_path=out_png,
            rgb_resolver=rgb_resolver,
            camera_track=camera_track,
        )
    except Exception as exc:
        return {
            "status": "error",
            "reason": f"render_failed:{type(exc).__name__}",
            "objective_discrepancy": _scrub_midrun_text(f"Mid-run keyframe render failed: {exc}"),
        }

    bundle_img_paths: list[Path] = [out_png]
    bundle_img_mimes: list[str] = ["image/png"]
    bundle_img_labels: list[str] = ["slice_overview"]
    closeup_prov: list[dict[str, Any]] = []
    closeup_error: str | None = None

    # Attach native-resolution ROI close-up sheet when real RGB video is available for this scene.
    zone_overlay_fallback: str | None = None
    if callable(rgb_resolver):
        try:
            mr_emb_spec: Mapping[str, Any] | None = None
            mr_region_map: dict[str, str] = {}
            try:
                from cli.replay_review import _resolve_embodiment_spec
                from verifier.evidence_pack import compute_embodiment_proportions

                cfg_hint = None
                if callable(getattr(tools, "_resolve_scene_sources", None)):
                    src_tuple = tools._resolve_scene_sources()
                    if isinstance(src_tuple, (list, tuple)) and len(src_tuple) >= 2 and src_tuple[1]:
                        cfg_hint = src_tuple[1]
                if cfg_hint is None:
                    cfg_hint = getattr(tools, "config_path", None)
                search_root = Path(getattr(tools, "root", out_dir))
                mr_emb_spec = _resolve_embodiment_spec(search_root, cfg_hint)
                if not mr_emb_spec and search_root != out_dir:
                    mr_emb_spec = _resolve_embodiment_spec(out_dir, cfg_hint)
                if mr_emb_spec:
                    _, mr_region_map = compute_embodiment_proportions(mr_emb_spec, model=model)
            except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
                mr_emb_spec = None
                mr_region_map = {}
                zone_overlay_fallback = _scrub_midrun_text(f"{type(exc).__name__}: {exc}")
            cu_res = render_midrun_closeup_sheet(
                model=model,
                binding=(getattr(_scene, "b", None) if _scene is not None else None),
                ref_times_slice=rt_slice,
                states_int_slice=si_slice,
                keyframes=event_kfs,
                rgb_resolver=rgb_resolver,
                staged_resolver=staged_resolver,
                camera_track=camera_track,
                out_path=out_dir / f"midrun_{cdig}_{n_slice}_closeup.jpg",
                max_rows=3,
                embodiment_spec=mr_emb_spec,
                region_map=mr_region_map,
            )
            if cu_res is not None and Path(cu_res["path"]).is_file():
                bundle_img_paths.append(Path(cu_res["path"]))
                bundle_img_mimes.append(str(cu_res.get("mime_type") or "image/jpeg"))
                bundle_img_labels.append("native_roi_closeup")
                closeup_prov = list(cu_res.get("provenance") or ())
        except Exception as exc:
            closeup_error = _scrub_midrun_text(f"{type(exc).__name__}: {exc}")

    bundle = build_midrun_check_bundle(
        slice_window_s=(t0, t1),
        image_paths=bundle_img_paths,
        image_mime_types=bundle_img_mimes,
        image_labels=bundle_img_labels,
        diagnostics=diag,
        closeup_provenance=closeup_prov,
        candidate_binding={
            "compiled_digest": cdig_full,
            "candidate_id": str(admitted.get("cid") or commit_slice_request.get("candidate_id") or ""),
            "requested_prefix_steps": int(req_prefix) if req_prefix is not None else None,
            "n_slice": int(n_slice),
            "slice_window_s": [round(t0, 6), round(t1, 6)],
            "event_keyframes": event_kfs,
        },
    )
    if closeup_error is not None:
        bundle["closeup_error"] = closeup_error
    if zone_overlay_fallback is not None:
        bundle["zone_overlay_fallback"] = zone_overlay_fallback
    return bundle


__all__ = [
    "DEFAULT_MIDRUN_CHECK_TIMEOUT_S",
    "DEFAULT_MIDRUN_THINKING",
    "MIDRUN_SYSTEM_PROMPT",
    "build_midrun_check_bundle",
    "build_midrun_user_prompt",
    "parse_midrun_response",
    "prepare_midrun_bundle_from_tools",
    "render_midrun_closeup_sheet",
    "run_midrun_visual_check",
    "select_slice_event_keyframes",
    "select_slice_keyframe_times",
    "summarize_diagnostics_for_midrun",
]
