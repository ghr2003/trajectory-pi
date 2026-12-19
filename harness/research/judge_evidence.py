"""Trusted judge replay diagnostics, physics-event keyframe selection, and native-RGB ROI close-up rendering.

Strictly read-only and task/embodiment-agnostic: never modifies simulation state or model physics,
uses exact OpenCV camera projection for native-resolution RGB close-ups, and keeps supplementary
sim viewpoints clearly labeled so occluded human contacts still fail closed as UNKNOWN.
"""
from __future__ import annotations

import base64
import hashlib
import io
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.review.closeup_roi import (
    DEFAULT_CLOSEUP_BRIGHTNESS_GAIN as _CLOSEUP_BRIGHTNESS_GAIN,
    DEFAULT_CLOSEUP_HEADLIGHT_GAIN as _CLOSEUP_HEADLIGHT_GAIN,
    DEFAULT_CLOSEUP_TILE_WH,
    DEFAULT_EVENT_DEDUP_S,
    DEFAULT_ROI_MAX_RADIUS_M as _ROI_MAX_RADIUS_M,
    DEFAULT_ROI_MIN_CROP_PX as _ROI_MIN_CROP_PX,
    DEFAULT_ROI_MIN_RADIUS_M as _ROI_MIN_RADIUS_M,
    MAX_RENDER_DIM,
    build_closeup_provenance_record,
    camera_azimuth_deg_from_pose as _camera_azimuth_deg_from_pose,
    compute_aligned_roi_crop_box,
    decode_native_rgb_frame,
    draw_status_placeholder_tile,
    estimate_anchor_focus_3d,
    finalize_closeup_provenance,
    project_world_points_to_image,
    render_camera_matched_sim_crop,
    render_free_camera_tile,
    resolve_bimanual_focus_targets,
)
from core.sim.bimanual import Scene
from harness.pass1_loader import load_pass1_tracks_from_scene, load_video_tracks_from_scene
from workbench.contact_diff import DEFAULT_LOAD_BEARING_FORCE_N
from workbench.telemetry import (
    build_candidate_step_series,
    build_contact_lookup,
    build_eval_diagnostics,
    compute_segment_telemetry,
)

_CLOSEUP_TILE_W, _CLOSEUP_TILE_H = DEFAULT_CLOSEUP_TILE_WH
_CLOSEUP_HEADER_H = 24
_CLOSEUP_BANNER_H = 28


def _row_hand_object_contact_stats(row: Mapping[str, Any]) -> tuple[float, np.ndarray | None, float]:
    """Single canonical hand-object contact extractor for keyframes & close-up visual framing."""
    f_tot, ctr, spread, _side = _row_hand_object_contact_stats_with_side(row)
    return f_tot, ctr, spread


def _row_hand_object_contact_stats_with_side(
    row: Mapping[str, Any],
) -> tuple[float, np.ndarray | None, float, str | None]:
    """Extract hand-object contact total force, force-weighted center, spread, and dominant hand side."""
    obs = row.get("observation") if isinstance(row.get("observation"), Mapping) else row
    contacts = obs.get("contacts") if isinstance(obs, Mapping) else None
    if not isinstance(contacts, Sequence):
        return 0.0, None, 0.0, None
    total_f = 0.0
    per_side_f = {"left": 0.0, "right": 0.0}
    pts: list[np.ndarray] = []
    wts: list[float] = []
    for c in contacts:
        if not isinstance(c, Mapping):
            continue
        owners = c.get("owners") or ()
        if len(owners) != 2:
            continue
        o_strs = [str(x).lower() for x in owners]
        has_obj = any(s.startswith("object:") for s in o_strs)
        hand_toks = [
            s for s in o_strs
            if s in ("left", "right", "left_hand", "right_hand") or s.startswith("hand:")
        ]
        if not (has_obj and hand_toks):
            continue
        nf = c.get("normal_force_n")
        if not isinstance(nf, (int, float)) or isinstance(nf, bool) or not math.isfinite(float(nf)):
            continue
        f_val = max(0.0, float(nf))
        total_f += f_val
        ht = hand_toks[0]
        if "left" in ht:
            per_side_f["left"] += f_val
        elif "right" in ht:
            per_side_f["right"] += f_val
        pos = c.get("position_world_m") or c.get("pos_world") or c.get("pos") or c.get("position")
        if pos is not None:
            try:
                p3 = np.asarray(pos, dtype=np.float64).reshape(3)
                if np.all(np.isfinite(p3)):
                    pts.append(p3)
                    wts.append(max(f_val, 1e-3))
            except Exception:
                pass
    dom_side: str | None = None
    if per_side_f["left"] > 0.0 or per_side_f["right"] > 0.0:
        dom_side = "left" if per_side_f["left"] >= per_side_f["right"] else "right"
    if not pts:
        return total_f, None, 0.0, dom_side
    arr = np.stack(pts, axis=0)
    w_arr = np.asarray(wts, dtype=np.float64)
    center = np.sum(arr * w_arr[:, None], axis=0) / max(1e-9, float(np.sum(w_arr)))
    spread = float(np.max(np.linalg.norm(arr - center[None, :], axis=1))) if len(arr) > 1 else 0.0
    return total_f, center, spread, dom_side


def _row_hand_object_force_and_center(row: Mapping[str, Any]) -> tuple[float, np.ndarray | None]:
    f_tot, ctr, _ = _row_hand_object_contact_stats(row)
    return f_tot, ctr


def compute_trusted_replay_diagnostics(
    *,
    scene: Scene,
    trace_rows: Sequence[Mapping[str, Any]],
    states_int: np.ndarray | None,
    first_failure: Mapping[str, Any] | None = None,
    start_step: int = 0,
) -> dict[str, Any]:
    """Compute real non-null physical diagnostics & dual-reference wrist drift directly from trusted W0 replay."""
    rows = list(trace_rows or ())
    if not rows:
        return {
            "schema": "trajectory.research_contact_diff_advisory.v1",
            "advisory_only": True,
            "replaces_independent_verdict": False,
            "n_trace_rows": 0,
            "first_failure": dict(first_failure) if isinstance(first_failure, Mapping) else {"status": "none"},
            "contact_load_summary": None,
            "slip_vec": None,
            "in_hand_stability": None,
            "wrist_drift_vs_pass1": {},
            "wrist_drift_vs_video": {},
            "telemetry_error": None,
        }

    tel_err: str | None = None
    tel: dict[str, Any] = {}
    diag: dict[str, Any] = {}
    try:
        cc = getattr(scene, "coupling_contract", None)
        pc = cc.get("phase_interaction_contract") if isinstance(cc, Mapping) else None
        ref_tracks = load_pass1_tracks_from_scene(scene) or None
        video_ref_tracks = load_video_tracks_from_scene(scene) or None
        lookup = build_contact_lookup(scene)
        tel = compute_segment_telemetry(
            rows,
            ref_tracks=ref_tracks,
            phase_contract=pc if isinstance(pc, Mapping) else None,
            video_ref_tracks=video_ref_tracks,
            lookup=lookup,
        )
        ss = build_candidate_step_series(
            rows,
            ref_tracks=ref_tracks,
            phase_contract=pc if isinstance(pc, Mapping) else None,
            lookup=lookup,
            start_step=int(start_step),
            state_integration=states_int if isinstance(states_int, np.ndarray) else None,
        )
        eff_meta = None
        try:
            from core.sim.model_meta import extract_model_meta

            eff_meta = extract_model_meta(scene.m, binding=getattr(scene, "b", None))
        except Exception:
            eff_meta = None
        diag = build_eval_diagnostics(
            first_failure=first_failure,
            trace_rows=rows,
            step_series=ss,
            telemetry=tel,
            model=scene.m,
            model_meta=eff_meta,
            ref_tracks=ref_tracks,
        )
    except Exception as exc:
        tel_err = f"{type(exc).__name__}: {exc}"

    return {
        "schema": "trajectory.research_contact_diff_advisory.v1",
        "advisory_only": True,
        "replaces_independent_verdict": False,
        "n_trace_rows": len(rows),
        "first_failure": dict(first_failure) if isinstance(first_failure, Mapping) else {"status": "none"},
        "contact_load_summary": diag.get("contact_load_summary"),
        "slip_vec": diag.get("slip_vec"),
        "in_hand_stability": diag.get("in_hand_stability"),
        "wrist_drift_vs_pass1": tel.get("wrist_drift_vs_pass1") or {},
        "wrist_drift_vs_video": tel.get("wrist_drift_vs_video") or {},
        "palm_table_max_force_n": tel.get("palm_table_max_force_n"),
        "max_self_pen_mm": tel.get("max_self_pen_mm"),
        "max_obj_table_pen_mm": tel.get("max_obj_table_pen_mm"),
        "telemetry_error": tel_err,
    }


def select_evidence_keyframes(
    win_s: tuple[float, float],
    *,
    trace_rows: Sequence[Mapping[str, Any]] = (),
    diagnostics: Mapping[str, Any] | None = None,
    max_overview_frames: int = 6,
) -> list[dict[str, Any]]:
    """Select window overview anchors plus physics-event keyframes (contact onset, peak load, peak wrist drift)."""
    t0, t1 = float(win_s[0]), float(win_s[1])
    if not (math.isfinite(t0) and math.isfinite(t1)):
        raise ValueError(f"win_s endpoints must be finite, got {win_s!r}")
    if t1 < t0:
        t0, t1 = t1, t0
    dur = max(0.0, t1 - t0)
    # Smoothly scaled temporal separation for visual overview de-duplication (never masks >25% of short windows)
    min_sep = max(0.004, min(0.08, dur / 8.0))

    candidates: list[tuple[int, float, str, str | None]] = [
        (0, round(t0, 6), "window_start", None),
        (0, round(t1, 6), "window_end", None),
    ]

    # Physics-driven event detection from trusted trace_rows (zero hardcoded task timestamps)
    rows = list(trace_rows or ())
    if rows:
        timed_samples: list[tuple[float, int, float, str | None]] = []
        for orig_idx, r in enumerate(rows):
            if not isinstance(r, Mapping):
                continue
            obs = r.get("observation") if isinstance(r.get("observation"), Mapping) else r
            rt = r.get("reference_time_s")
            if rt is None and isinstance(obs, Mapping):
                rt = obs.get("reference_time_s", obs.get("time_s"))
            if not (isinstance(rt, (int, float)) and not isinstance(rt, bool) and math.isfinite(float(rt))):
                continue
            t_val = float(rt)
            if t_val < t0 - 1e-6 or t_val > t1 + 1e-6:
                continue
            f_val, _ctr, _sp, d_side = _row_hand_object_contact_stats_with_side(r)
            timed_samples.append((t_val, orig_idx, float(f_val), d_side))

        if timed_samples:
            timed_samples.sort(key=lambda item: (item[0], item[1]))
            t_arr = np.asarray([s[0] for s in timed_samples], dtype=np.float64)
            f_arr = np.asarray([s[2] for s in timed_samples], dtype=np.float64)
            s_arr = [s[3] for s in timed_samples]
            above = f_arr >= float(DEFAULT_LOAD_BEARING_FORCE_N)
            if np.any(above):
                # 1) Contact onset: first true < thr -> >= thr transition (also catches re-grasps after release)
                if len(above) >= 2:
                    trans = np.flatnonzero(above[1:] & (~above[:-1])) + 1
                    if trans.size > 0:
                        ti = int(trans[0])
                        candidates.append((1, round(float(t_arr[ti]), 6), "contact_onset", s_arr[ti]))
                # 2) Peak hand-object contact load
                above_idx = np.flatnonzero(above)
                peak_i = int(above_idx[int(np.argmax(f_arr[above_idx]))])
                candidates.append((2, round(float(t_arr[peak_i]), 6), "contact_load_peak", s_arr[peak_i]))

    # 3) Per-side peak wrist drift timestamps (prefer raw_video ref when measured, fallback to stage3_retarget)
    if isinstance(diagnostics, Mapping):
        per_side_peaks: list[tuple[float, float, str, str | None]] = []
        for key, lbl in (("wrist_drift_vs_video", "video_wrist_drift_peak"), ("wrist_drift_vs_pass1", "stage3_wrist_drift_peak")):
            dm = diagnostics.get(key)
            if not isinstance(dm, Mapping):
                continue
            found_any = False
            for side_key, side_doc in dm.items():
                if not isinstance(side_doc, Mapping):
                    continue
                pmm = side_doc.get("wrist_pos_drift_mm")
                pt = side_doc.get("wrist_pos_drift_time_s")
                if (
                    isinstance(pmm, (int, float))
                    and not isinstance(pmm, bool)
                    and isinstance(pt, (int, float))
                    and not isinstance(pt, bool)
                    and math.isfinite(float(pmm))
                    and math.isfinite(float(pt))
                    and t0 - 1e-6 <= float(pt) <= t1 + 1e-6
                ):
                    sk = str(side_key).strip().lower()
                    side_lbl = "left" if "left" in sk else ("right" if "right" in sk else None)
                    per_side_peaks.append((float(pmm), float(pt), lbl, side_lbl))
                    found_any = True
            if found_any:
                break
        # Order highest-drift side first so bimanual drift side is always captured in close-ups
        per_side_peaks.sort(key=lambda item: (-item[0], item[1]))
        for rank_i, (_pmm, pt, lbl, side_lbl) in enumerate(per_side_peaks):
            candidates.append((3 if rank_i == 0 else 4, round(pt, 6), lbl, side_lbl))

    # Window midpoint as fallback overview anchor
    candidates.append((5, round(0.5 * (t0 + t1), 6), "window_mid", None))

    chosen: list[dict[str, Any]] = []
    event_dedup_s = min(min_sep, float(DEFAULT_EVENT_DEDUP_S))
    for _prio, ts, reason, side_lbl in sorted(candidates, key=lambda x: (x[0], x[1])):
        if len(chosen) >= max(3, int(max_overview_frames)):
            break
        if any(abs(ts - float(c["time_s"])) < 1e-5 for c in chosen):
            continue
        if reason not in ("window_start", "window_end"):
            sep_lim = min_sep if reason == "window_mid" else event_dedup_s
            if any(abs(ts - float(c["time_s"])) < sep_lim for c in chosen):
                continue
        entry: dict[str, Any] = {"time_s": float(ts), "reason": reason}
        if side_lbl in ("left", "right"):
            entry["side"] = side_lbl
        chosen.append(entry)

    chosen.sort(key=lambda c: float(c["time_s"]))
    return chosen


def _estimate_interaction_focus_3d(
    scene: Scene,
    state_int: np.ndarray,
    trace_row: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, float]:
    """Estimate 3D interaction center and visual-framing radius purely from MuJoCo state & measured contacts.

    Note: Returned radius is strictly for camera close-up framing (never used in physics gates or scoring).
    """
    if trace_row is not None:
        f_tot, ctr_tr, spread_tr = _row_hand_object_contact_stats(trace_row)
        if ctr_tr is not None and f_tot >= float(DEFAULT_LOAD_BEARING_FORCE_N):
            return ctr_tr, float(np.clip(spread_tr + 0.11, _ROI_MIN_RADIUS_M, _ROI_MAX_RADIUS_M))

    rm = scene.m
    rd = mujoco.MjData(rm)
    mujoco.mj_resetData(rm, rd)
    mujoco.mj_setState(rm, rd, np.asarray(state_int, dtype=np.float64).reshape(-1), int(mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_forward(rm, rd)

    # Check live MuJoCo hand-object contacts first
    hand_bodies: set[int] = set()
    obj_bodies: set[int] = set()
    for h in getattr(scene.b, "hands", ()) or ():
        for bid in h.get("body_ids") or ():
            hand_bodies.add(int(bid))
        if h.get("root_body_id") is not None:
            hand_bodies.add(int(h["root_body_id"]))
    for o in getattr(scene.b, "objects", ()) or ():
        for bid in o.get("body_ids") or ():
            obj_bodies.add(int(bid))

    c_pts: list[np.ndarray] = []
    for ci in range(int(rd.ncon)):
        con = rd.contact[ci]
        b1 = int(rm.geom_bodyid[int(con.geom1)])
        b2 = int(rm.geom_bodyid[int(con.geom2)])
        if (b1 in hand_bodies and b2 in obj_bodies) or (b2 in hand_bodies and b1 in obj_bodies):
            p3 = np.asarray(con.pos, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(p3)):
                c_pts.append(p3)
    if c_pts:
        arr = np.stack(c_pts, axis=0)
        ctr = np.mean(arr, axis=0)
        spread = float(np.max(np.linalg.norm(arr - ctr[None, :], axis=1))) if len(arr) > 1 else 0.0
        return ctr, float(np.clip(spread + 0.11, _ROI_MIN_RADIUS_M, _ROI_MAX_RADIUS_M))

    # Fallback: closest hand-body to dynamic object-body pair midpoint
    h_pts = [np.asarray(rd.xpos[bid], dtype=np.float64) for bid in sorted(hand_bodies) if np.all(np.isfinite(rd.xpos[bid]))]
    o_pts = [np.asarray(rd.xpos[bid], dtype=np.float64) for bid in sorted(obj_bodies) if np.all(np.isfinite(rd.xpos[bid]))]
    if h_pts and o_pts:
        h_arr = np.stack(h_pts, axis=0)
        o_arr = np.stack(o_pts, axis=0)
        dists = np.linalg.norm(h_arr[:, None, :] - o_arr[None, :, :], axis=-1)
        hi, oi = np.unravel_index(int(np.argmin(dists)), dists.shape)
        dmin = float(dists[hi, oi])
        ctr = 0.5 * (h_arr[hi] + o_arr[oi])
        return ctr, float(np.clip(0.5 * dmin + 0.12, _ROI_MIN_RADIUS_M, _ROI_MAX_RADIUS_M))

    if h_pts:
        return np.mean(np.stack(h_pts, axis=0), axis=0), 0.16
    return np.asarray(rm.stat.center, dtype=np.float64).copy(), 0.18


def _compute_roi_crop_box(
    center_world: np.ndarray,
    radius_m: float,
    T_world_camera: np.ndarray | None,
    K: np.ndarray | None,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    """Delegate 4:3 native-pixel crop box calculation to shared ``core.review.closeup_roi``."""
    res = compute_aligned_roi_crop_box(
        center_world,
        radius_m,
        T_world_camera,
        K,
        img_w,
        img_h,
        target_wh=(_CLOSEUP_TILE_W, _CLOSEUP_TILE_H),
        min_crop_px=_ROI_MIN_CROP_PX,
    )
    return res["crop_box_xyxy"] if res["valid"] else None


def render_closeup_evidence_sheet(
    *,
    scene: Scene,
    dense: Mapping[str, np.ndarray],
    states_int: np.ndarray | None,
    keyframes: Sequence[Mapping[str, Any]],
    trace_rows: Sequence[Mapping[str, Any]],
    video_path: Path | None,
    camera_track: Mapping[str, Any] | None,
    out_dir: Path,
    max_closeup_rows: int = 3,
    staged_resolver: Any = None,
) -> dict[str, Any] | None:
    """Render native-resolution RGB ROI close-up + camera-matched sim crop + supplementary side/top sim close-ups."""
    if not isinstance(states_int, np.ndarray) or states_int.ndim != 2 or len(states_int) == 0:
        return None
    if video_path is None or not video_path.is_file():
        return None

    # Prioritize physics-event keyframes for close-up inspection (never hardcode timestamps)
    prio_order = {
        "contact_onset": 0,
        "contact_load_peak": 1,
        "video_wrist_drift_peak": 2,
        "stage3_wrist_drift_peak": 3,
        "window_mid": 4,
        "window_end": 5,
        "window_start": 6,
    }
    picked = sorted(keyframes, key=lambda k: (prio_order.get(str(k.get("reason")), 9), float(k["time_s"])))[: max(1, int(max_closeup_rows))]
    picked.sort(key=lambda k: float(k["time_s"]))

    ref_times_sim = np.asarray(dense["reference_time_s"], dtype=np.float64)
    valid_trace_pairs: list[tuple[float, Mapping[str, Any]]] = []
    for r in (trace_rows or ()):
        if not isinstance(r, Mapping):
            continue
        obs = r.get("observation") if isinstance(r.get("observation"), Mapping) else {}
        rt_raw = r.get("reference_time_s")
        if rt_raw is None:
            rt_raw = obs.get("reference_time_s", obs.get("time_s"))
        if isinstance(rt_raw, (int, float)) and not isinstance(rt_raw, bool) and math.isfinite(float(rt_raw)):
            valid_trace_pairs.append((float(rt_raw), r))
    row_times = np.asarray([p[0] for p in valid_trace_pairs], dtype=np.float64) if valid_trace_pairs else np.array([], dtype=np.float64)

    import core  # noqa: F401
    from library.review_triptych import _letterbox_image

    font = ImageFont.load_default()
    row_strips: list[Image.Image] = []
    closeup_meta: list[dict[str, Any]] = []
    rd_tmp = mujoco.MjData(scene.m)
    rd_anchor = mujoco.MjData(scene.m)

    max_rows_cap = max(1, int(max_closeup_rows))
    for kf in picked:
        if len(row_strips) >= max_rows_cap:
            break
        ts = float(kf["time_s"])
        reason = str(kf.get("reason") or "keyframe")
        pref_side = kf.get("side")
        k_i = int(np.argmin(np.abs(ref_times_sim[: len(states_int)] - ts)))
        st_vec = states_int[k_i]
        tr_row = None
        if row_times.size > 0:
            tr_idx = int(np.argmin(np.abs(row_times - ts)))
            tr_row = valid_trace_pairs[tr_idx][1]

        rgb_doc = decode_native_rgb_frame(video_path, ts, camera_track=camera_track)
        cam_status = str(rgb_doc.get("camera_status") or "missing_camera")
        cam_err_s = rgb_doc.get("camera_time_error_s")
        T_wc = rgb_doc.get("T_world_camera")
        K_mat = rgb_doc.get("K")

        # Anchor-first focus: use Stage 3 / reference human hand when staged_resolver is available
        # so a drifted candidate hand cannot pull the ROI away from the real human hand in RGB.
        mujoco.mj_resetData(scene.m, rd_tmp)
        mujoco.mj_setState(scene.m, rd_tmp, np.asarray(st_vec, dtype=np.float64).reshape(-1), int(mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_forward(scene.m, rd_tmp)

        anchor_data = rd_tmp
        if callable(staged_resolver):
            try:
                st_snap = staged_resolver(ts)
                if isinstance(st_snap, Mapping) and st_snap.get("integration_state") is not None:
                    mujoco.mj_resetData(scene.m, rd_anchor)
                    mujoco.mj_setState(
                        scene.m,
                        rd_anchor,
                        np.asarray(st_snap["integration_state"], dtype=np.float64).reshape(-1),
                        int(mujoco.mjtState.mjSTATE_INTEGRATION),
                    )
                    mujoco.mj_forward(scene.m, rd_anchor)
                    anchor_data = rd_anchor
            except Exception:
                anchor_data = rd_tmp

        focus_targets = resolve_bimanual_focus_targets(
            scene.m,
            anchor_data,
            preferred_sides=[str(pref_side)] if pref_side in ("left", "right") else None,
            binding=getattr(scene, "b", None),
            trace_row=tr_row,
        )
        slots = max(1, max_rows_cap - len(row_strips))
        for ft in focus_targets[:slots]:
            ctr_w = np.asarray(ft["center_world_m"], dtype=np.float64)
            rad_m = float(ft["radius_m"])
            focus_lbl = str(ft.get("focus_label") or "auto")
            focus_side = ft.get("side")

            roi_info: dict[str, Any] = {"valid": False, "crop_box_xyxy": None, "norm_box": None, "K_crop": None}
            nat_w, nat_h = 0, 0
            if rgb_doc.get("delivered") and rgb_doc.get("rgb") is not None:
                nat_rgb = rgb_doc["rgb"]
                nat_h, nat_w = int(nat_rgb.shape[0]), int(nat_rgb.shape[1])
                roi_info = compute_aligned_roi_crop_box(
                    ctr_w,
                    rad_m,
                    T_wc,
                    K_mat,
                    nat_w,
                    nat_h,
                    target_wh=(_CLOSEUP_TILE_W, _CLOSEUP_TILE_H),
                    min_crop_px=_ROI_MIN_CROP_PX,
                )
                fallback_status_lbl = "roi_out_of_view" if (cam_status == "aligned" and not roi_info["valid"]) else cam_status
                if roi_info["valid"] and roi_info["crop_box_xyxy"] is not None:
                    x0, y0, x1, y1 = roi_info["crop_box_xyxy"]
                    rgb_crop_im = Image.fromarray(nat_rgb[y0:y1, x0:x1]).resize(
                        (_CLOSEUP_TILE_W, _CLOSEUP_TILE_H), Image.Resampling.LANCZOS
                    )
                    rgb_panel_hdr = f"t={ts:.2f}s | rgb_crop [{focus_lbl}] ({reason})"
                else:
                    rgb_crop_im = _letterbox_image(Image.fromarray(nat_rgb, "RGB"), _CLOSEUP_TILE_W, _CLOSEUP_TILE_H)
                    rgb_panel_hdr = f"t={ts:.2f}s | rgb_full [{focus_lbl}] ({fallback_status_lbl})"
            else:
                fallback_status_lbl = "rgb_decode_failed" if cam_status == "aligned" else cam_status
                rgb_crop_im = draw_status_placeholder_tile(
                    _CLOSEUP_TILE_W,
                    _CLOSEUP_TILE_H,
                    time_s=ts,
                    status_tag="RGB_DECODE_FAILED",
                    detail=f"status={rgb_doc.get('status')}",
                )
                rgb_panel_hdr = f"t={ts:.2f}s | RGB_DECODE_FAILED [{focus_lbl}]"

            crop_box = roi_info["crop_box_xyxy"]
            norm_box = roi_info["norm_box"]

            # Panel 1: Camera-matched native-resolution sim crop via shared core.review.closeup_roi
            cam_matched = False
            if T_wc is not None and K_mat is not None and norm_box is not None and nat_w > 0 and nat_h > 0:
                sim_res = render_camera_matched_sim_crop(
                    scene.m,
                    rd_tmp,
                    T_world_camera=T_wc,
                    K_native=K_mat,
                    native_wh=(nat_w, nat_h),
                    norm_box=norm_box,
                    out_wh=(_CLOSEUP_TILE_W, _CLOSEUP_TILE_H),
                    max_render_dim=MAX_RENDER_DIM,
                    headlight_gain=_CLOSEUP_HEADLIGHT_GAIN,
                    brightness_gain=_CLOSEUP_BRIGHTNESS_GAIN,
                )
                sim_crop_im = sim_res["image"]
                cam_matched = True
                sim_panel_hdr = f"t={ts:.2f}s | sim_crop [{focus_lbl}] (cam-matched)"
            else:
                base_az = _camera_azimuth_deg_from_pose(T_wc, ctr_w)
                sim_crop_im = render_free_camera_tile(
                    scene.m,
                    rd_tmp,
                    lookat=ctr_w,
                    distance=max(0.28, 2.3 * rad_m),
                    azimuth=base_az,
                    elevation=-24.0,
                    out_wh=(_CLOSEUP_TILE_W, _CLOSEUP_TILE_H),
                    headlight_gain=_CLOSEUP_HEADLIGHT_GAIN,
                    brightness_gain=_CLOSEUP_BRIGHTNESS_GAIN,
                )
                sim_panel_hdr = f"t={ts:.2f}s | sim_focus [{focus_lbl}] ({fallback_status_lbl}, sim-only)"

            # Panel 2 & 3: Supplementary sim-only close-ups (oblique side + high top)
            base_az = _camera_azimuth_deg_from_pose(T_wc, ctr_w)
            cam_dist = max(0.26, 2.1 * rad_m)
            sim_side_im = render_free_camera_tile(
                scene.m,
                rd_tmp,
                lookat=ctr_w,
                distance=cam_dist,
                azimuth=base_az + 65.0,
                elevation=-18.0,
                out_wh=(_CLOSEUP_TILE_W, _CLOSEUP_TILE_H),
                headlight_gain=_CLOSEUP_HEADLIGHT_GAIN,
                brightness_gain=_CLOSEUP_BRIGHTNESS_GAIN,
            )
            sim_top_im = render_free_camera_tile(
                scene.m,
                rd_tmp,
                lookat=ctr_w,
                distance=cam_dist,
                azimuth=base_az,
                elevation=-62.0,
                out_wh=(_CLOSEUP_TILE_W, _CLOSEUP_TILE_H),
                headlight_gain=_CLOSEUP_HEADLIGHT_GAIN,
                brightness_gain=_CLOSEUP_BRIGHTNESS_GAIN,
            )

            # Compose 4-column row with clean anonymous header bars
            row_w = 4 * _CLOSEUP_TILE_W
            row_h = _CLOSEUP_HEADER_H + _CLOSEUP_TILE_H
            strip = Image.new("RGB", (row_w, row_h), (18, 20, 26))
            draw = ImageDraw.Draw(strip)
            headers = [
                rgb_panel_hdr,
                sim_panel_hdr,
                f"t={ts:.2f}s | sim_side [{focus_lbl}] (sim-only)",
                f"t={ts:.2f}s | sim_top [{focus_lbl}] (sim-only)",
            ]
            panels = [rgb_crop_im, sim_crop_im, sim_side_im, sim_top_im]
            for idx, (hdr, panel) in enumerate(zip(headers, panels)):
                ox = idx * _CLOSEUP_TILE_W
                draw.text((ox + 8, 6), hdr, fill=(225, 232, 245), font=font)
                strip.paste(panel, (ox, _CLOSEUP_HEADER_H))
            row_strips.append(strip)
            prov = build_closeup_provenance_record(
                ref_time_s=ts,
                source_frame=rgb_doc.get("frame_index"),
                source_pts_s=rgb_doc.get("source_pts_s"),
                crop_box_xyxy=crop_box,
                norm_box=norm_box,
                native_wh=(nat_w, nat_h) if nat_w > 0 and nat_h > 0 else None,
                is_native_rgb=bool(rgb_doc.get("is_native")),
                rgb_status=str(rgb_doc.get("status") or "unavailable"),
                camera_status=cam_status,
                camera_time_error_s=cam_err_s,
                entity=focus_lbl,
                focus_label=focus_lbl,
                reason=reason,
                K_crop=roi_info.get("K_crop"),
            )
            closeup_meta.append({
                "time_s": round(ts, 6),
                "reason": reason,
                "focus_label": focus_lbl,
                "side": focus_side,
                "native_wh": [nat_w, nat_h] if nat_w > 0 and nat_h > 0 else None,
                "camera_matched": bool(cam_matched),
                "camera_status": cam_status,
                "camera_time_error_s": cam_err_s,
                "roi_box_xyxy": list(crop_box) if crop_box is not None else None,
                "norm_box": list(norm_box) if norm_box is not None else None,
                "focus_center_world_m": [round(float(v), 4) for v in ctr_w],
                "focus_radius_m": round(float(rad_m), 4),
                "provenance": prov,
            })

    if not row_strips:
        return None

    total_w = row_strips[0].width
    total_h = _CLOSEUP_BANNER_H + sum(im.height for im in row_strips)
    sheet = Image.new("RGB", (total_w, total_h), (14, 16, 22))
    draw_s = ImageDraw.Draw(sheet)
    draw_s.text(
        (10, 7),
        "Native-resolution ROI close-ups (sim_side & sim_top are sim-only; use UNKNOWN only if primary real RGB interaction is persistently unobservable)",
        fill=(235, 210, 140),
        font=font,
    )
    y_cur = _CLOSEUP_BANNER_H
    for st_im in row_strips:
        sheet.paste(st_im, (0, y_cur))
        y_cur += st_im.height

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=90)
    raw_bytes = buf.getvalue()
    out_path = (Path(out_dir).resolve() / "BLIND_CLOSEUP_00.jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    for row_m in closeup_meta:
        if isinstance(row_m.get("provenance"), Mapping):
            row_m["provenance"] = finalize_closeup_provenance(row_m["provenance"], image_sha256=sha)
    return {
        "path": str(out_path),
        "sha256": sha,
        "bytes": len(raw_bytes),
        "mime_type": "image/jpeg",
        "times_s": [float(m["time_s"]) for m in closeup_meta],
        "wire_b64": base64.b64encode(raw_bytes).decode("ascii"),
        "closeup_rows": closeup_meta,
    }


__all__ = [
    "compute_trusted_replay_diagnostics",
    "render_closeup_evidence_sheet",
    "select_evidence_keyframes",
]
