"""Single Source of Truth (SSOT) for decoupled visual-evidence keyframe selection.

Design invariants:
- High-risk physics event slots (`contact_onset`, `contact_load_peak`, per-side
  `wrist_drift_peak`, `command_spike_peak`) preserve exact `event_dedup_s` precision
  so closely spaced critical events are never masked.
- Active object-motion zero-coverage invariant (zero magic coverage-ratio constants):
  whenever dynamic objects or passive articulated mechanisms undergo non-trivial
  displacement (`>= min_motion_m`, default 10 mm — well above ~1 mm MuJoCo resting
  solver jitter) over an active motion span `(t_move_start, t_move_end)` and ZERO
  already-selected keyframes fall strictly inside that open span, allocate one slot
  to the exact 50%-cumulative-displacement midpoint (`object_motion_mid`), evicting
  ONLY the lowest-priority non-protected frame (never evicting window boundaries,
  `contact_onset`, `contact_load_peak`, primary drift peak, or `command_spike_peak`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from core.sim.passive_joints import DEFAULT_MIN_OBJECT_MOTION_M
from .closeup_roi import DEFAULT_CAMERA_TRACK_TOL_S, DEFAULT_EVENT_DEDUP_S

# Quantile bounds on cumulative surface-equivalent motion CDF defining active span [t_move_start, t_move_end].
DEFAULT_ACTIVE_MOTION_QUANTILES: tuple[float, float] = (0.05, 0.95)
# Protected event reasons that active-motion coverage injection MUST NEVER evict.
_PROTECTED_EVENT_REASONS: frozenset[str] = frozenset({
    "window_start",
    "window_end",
    "slice_start",
    "slice_end",
    "contact_onset",
    "contact_load_peak",
    "command_spike_peak",
})


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (bool, np.bool_)) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _compute_active_motion_interval(
    object_motion_series: Mapping[str, Any] | None,
    t0: float,
    t1: float,
    *,
    min_motion_m: float = DEFAULT_MIN_OBJECT_MOTION_M,
    quantiles: tuple[float, float] = DEFAULT_ACTIVE_MOTION_QUANTILES,
) -> dict[str, float] | None:
    """Derive active object/mechanism motion span `(t_move_start, t_move_end)` and 50% CDF midpoint `t_move_mid`."""
    if not isinstance(object_motion_series, Mapping):
        return None
    raw_t = object_motion_series.get("times_s")
    if raw_t is None:
        return None
    times = np.asarray(raw_t, dtype=np.float64).reshape(-1)
    if times.size < 2:
        return None
    in_w = np.isfinite(times) & (times >= t0 - 1e-6) & (times <= t1 + 1e-6)
    idx = np.flatnonzero(in_w)
    if idx.size < 2:
        return None

    t_w = times[idx]
    # Ensure strictly monotonic order
    order = np.argsort(t_w, kind="mergesort")
    idx = idx[order]
    t_w = t_w[order]

    step_disp = np.zeros((t_w.size - 1,), dtype=np.float64)
    has_non_trivial_entity = False

    # Option A: Pre-computed cumulative displacement curve `cum_disp_m`
    raw_cum = object_motion_series.get("cum_disp_m")
    if raw_cum is not None:
        cum = np.asarray(raw_cum, dtype=np.float64).reshape(-1)
        if cum.size == times.size:
            cw = cum[idx]
            fin_c = cw[np.isfinite(cw)]
            if fin_c.size >= 2 and float(fin_c[-1] - fin_c[0]) >= float(min_motion_m):
                d_cum = np.diff(cw)
                valid = np.isfinite(d_cum) & (d_cum > 0.0)
                step_disp = np.where(valid, np.maximum(step_disp, d_cum), step_disp)
                has_non_trivial_entity = True

    # Option B: Per-object 3D world position curves `positions_m: {entity: (T, 3)}`
    # Gate each entity on spatial envelope span >= min_motion_m BEFORE summing per-step arc length
    # so high-frequency sub-millimeter resting solver jitter can NEVER accumulate into false motion.
    pos_map = object_motion_series.get("positions_m")
    if isinstance(pos_map, Mapping):
        for raw_p in pos_map.values():
            arr = np.asarray(raw_p, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] == times.size and arr.shape[1] >= 3:
                pw = arr[idx, :3]
                fin_rows = np.all(np.isfinite(pw), axis=1)
                if int(np.sum(fin_rows)) < 2:
                    continue
                pw_fin = pw[fin_rows]
                net_span = float(np.max(np.linalg.norm(pw_fin - pw_fin[0:1], axis=1)))
                bbox_span = float(np.linalg.norm(np.ptp(pw_fin, axis=0)))
                if max(net_span, bbox_span) < float(min_motion_m):
                    continue
                dp = np.linalg.norm(np.diff(pw, axis=0), axis=1)
                valid = np.isfinite(dp) & (dp > 0.0)
                step_disp = step_disp + np.where(valid, dp, 0.0)
                has_non_trivial_entity = True

    # Option C: Per-joint passive mechanism curves `passive_disp_m: {joint: (T,)}` (surface-equivalent meters)
    pj_map = object_motion_series.get("passive_disp_m")
    if isinstance(pj_map, Mapping):
        for raw_q in pj_map.values():
            arr = np.asarray(raw_q, dtype=np.float64).reshape(-1)
            if arr.size == times.size:
                qw = arr[idx]
                qw_fin = qw[np.isfinite(qw)]
                if qw_fin.size < 2 or float(np.ptp(qw_fin)) < float(min_motion_m):
                    continue
                dq = np.abs(np.diff(qw))
                valid = np.isfinite(dq) & (dq > 0.0)
                step_disp = step_disp + np.where(valid, dq, 0.0)
                has_non_trivial_entity = True

    if not has_non_trivial_entity:
        return None

    cum_disp = np.concatenate([np.zeros((1,), dtype=np.float64), np.cumsum(step_disp)])
    total_disp = float(cum_disp[-1])
    if not math.isfinite(total_disp) or total_disp < float(min_motion_m):
        return None

    cdf = cum_disp / total_disp
    q_lo, q_hi = float(quantiles[0]), float(quantiles[1])
    t_move_start = float(np.interp(q_lo, cdf, t_w))
    t_move_mid = float(np.interp(0.50, cdf, t_w))
    t_move_end = float(np.interp(q_hi, cdf, t_w))
    if not (math.isfinite(t_move_start) and math.isfinite(t_move_mid) and math.isfinite(t_move_end)):
        return None
    if t_move_end <= t_move_start + 1e-6:
        return None
    return {
        "t_move_start": t_move_start,
        "t_move_mid": t_move_mid,
        "t_move_end": t_move_end,
        "total_disp_m": total_disp,
    }


def extract_object_motion_series_from_states(
    model: mujoco.MjModel,
    binding: Any | None,
    ref_times_s: Any,
    states_int: Any,
    win_s: tuple[float, float] | None = None,
    *,
    max_eval_samples: int = 180,
) -> dict[str, Any] | None:
    """Extract dynamic object + passive articulated joint surface-equivalent motion curves from MuJoCo states."""
    if model is None or ref_times_s is None or states_int is None:
        return None
    rt = np.asarray(ref_times_s, dtype=np.float64).reshape(-1)
    si = np.asarray(states_int, dtype=np.float64)
    if si.ndim != 2 or rt.size < 2 or si.shape[0] < 2:
        return None
    n_avail = min(int(rt.size), int(si.shape[0]))
    rt = rt[:n_avail]
    si = si[:n_avail]

    if win_s is not None:
        t0, t1 = float(min(win_s[0], win_s[1])), float(max(win_s[0], win_s[1]))
        mask = np.isfinite(rt) & (rt >= t0 - 1e-6) & (rt <= t1 + 1e-6)
        idx = np.flatnonzero(mask)
    else:
        idx = np.flatnonzero(np.isfinite(rt))
    if idx.size < 2:
        return None

    # Uniformly subsample dense rollout states (keeps extraction < 2 ms even on 8,000-step clips)
    if idx.size > int(max_eval_samples):
        pick = np.linspace(0, int(idx.size) - 1, int(max_eval_samples), dtype=np.int64)
        idx = idx[np.unique(pick)]

    # Identify dynamic object root bodies and passive hinge/slide joints directly from binding / MjModel
    hand_bodies: set[int] = set()
    obj_root_bids: dict[str, int] = {}
    obj_all_bodies: set[int] = set()
    if binding is not None:
        for h in getattr(binding, "hands", ()) or ():
            if isinstance(h, Mapping):
                for b in h.get("body_ids") or ():
                    hand_bodies.add(int(b))
                if h.get("root_body_id") is not None:
                    hand_bodies.add(int(h["root_body_id"]))
        for o in getattr(binding, "objects", ()) or ():
            if isinstance(o, Mapping):
                oid = str(o.get("id") or o.get("name") or "")
                bids = [int(b) for b in (o.get("body_ids") or ()) if 0 < int(b) < int(model.nbody)]
                if bids:
                    obj_root_bids[oid or f"body_{bids[0]}"] = bids[0]
                    obj_all_bodies.update(bids)

    if not obj_root_bids:
        for jid in range(int(model.njnt)):
            bid = int(model.jnt_bodyid[jid])
            if bid <= 0 or bid in hand_bodies:
                continue
            if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                obj_root_bids[bname] = bid
                obj_all_bodies.add(bid)

    # Identify passive articulated hinge/slide joints not driven by any actuator and not belonging to hands
    actuated_jids: set[int] = set()
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            actuated_jids.add(int(model.actuator_trnid[aid, 0]))

    # Helper: collect all descendant body IDs of a passive hinge child body so subtree lever rbound is accurate
    def _subtree_bodies(root_b: int) -> set[int]:
        out_b: set[int] = {root_b}
        changed = True
        while changed:
            changed = False
            for cand_b in range(1, int(model.nbody)):
                if cand_b not in out_b and int(model.body_parentid[cand_b]) in out_b:
                    out_b.add(cand_b)
                    changed = True
        return out_b

    passive_joints: list[tuple[str, int, float]] = []
    for jid in range(int(model.njnt)):
        jtype = int(model.jnt_type[jid])
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        if jid in actuated_jids:
            continue
        bid = int(model.jnt_bodyid[jid])
        if bid <= 0 or bid in hand_bodies:
            continue
        qadr = int(model.jnt_qposadr[jid])
        # Convert hinge radians to surface-equivalent meters via descendant subtree bounding radius (0.1 m lever fallback)
        if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
            sub_bs = _subtree_bodies(bid)
            rbound = max(
                (float(model.geom_rbound[g]) for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) in sub_bs),
                default=0.0,
            )
            scale_m = rbound if (math.isfinite(rbound) and rbound > 1e-4) else 0.1
        else:
            scale_m = 1.0
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        passive_joints.append((jname, qadr, float(scale_m)))

    if not obj_root_bids and not passive_joints:
        return None

    rd = mujoco.MjData(model)
    n_s = int(idx.size)
    ts_out = rt[idx].copy()
    positions_m: dict[str, np.ndarray] = {oid: np.empty((n_s, 3), dtype=np.float64) for oid in obj_root_bids}
    passive_disp_m: dict[str, np.ndarray] = {jn: np.empty((n_s,), dtype=np.float64) for jn, _, _ in passive_joints}

    for k, row_i in enumerate(idx.tolist()):
        mujoco.mj_resetData(model, rd)
        mujoco.mj_setState(model, rd, si[row_i], int(mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_kinematics(model, rd)
        for oid, bid in obj_root_bids.items():
            positions_m[oid][k] = rd.xpos[bid]
        for jn, qadr, scale_m in passive_joints:
            passive_disp_m[jn][k] = float(rd.qpos[qadr]) * scale_m

    return {
        "times_s": ts_out,
        "positions_m": positions_m,
        "passive_disp_m": passive_disp_m,
    }


def extract_object_motion_series_from_step_series(
    step_series: Mapping[str, Any] | None,
    *,
    limit: int | None = None,
) -> dict[str, Any] | None:
    """Extract object motion series strictly from `step_series[:limit]` (never reads past slice horizon)."""
    if not isinstance(step_series, Mapping):
        return None
    raw_t = step_series.get("reference_times_s")
    if raw_t is None:
        return None
    rt_all = np.asarray(raw_t, dtype=np.float64).reshape(-1)
    if rt_all.size < 2:
        return None
    n_lim = int(rt_all.size) if limit is None else max(1, min(int(rt_all.size), int(limit)))
    if n_lim < 2:
        return None
    rt = rt_all[:n_lim]
    obj_poses = step_series.get("objects_poses")
    static_set = set(str(s) for s in (step_series.get("static_entities") or ())) | {"table", "floor", "world", "env"}
    positions_m: dict[str, np.ndarray] = {}
    if isinstance(obj_poses, Mapping):
        for oid, doc in obj_poses.items():
            if str(oid) in static_set or not isinstance(doc, Mapping):
                continue
            raw_p = doc.get("actual_pos_m")
            if raw_p is None:
                raw_p = doc.get("pos_m")
            if raw_p is None:
                continue
            arr = np.asarray(raw_p, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= n_lim and arr.shape[1] >= 3:
                positions_m[str(oid)] = arr[:n_lim, :3]

    # Also read passive articulated joints in step_series[:n_lim] (handles fixed-base articulated mechanisms like laptops!)
    passive_disp_m: dict[str, np.ndarray] = {}
    pj_series = step_series.get("passive_joints")
    if isinstance(pj_series, Mapping):
        for jname, jdoc in pj_series.items():
            if not isinstance(jdoc, Mapping):
                continue
            raw_q = jdoc.get("actual_qpos")
            if raw_q is None:
                raw_q = jdoc.get("qpos")
            if raw_q is None:
                continue
            q_arr = np.asarray(raw_q, dtype=np.float64).reshape(-1)
            if q_arr.size >= n_lim:
                jtype = str(jdoc.get("joint_type") or "hinge").strip().lower()
                scale_raw = jdoc.get("lever_m") or jdoc.get("rbound_m")
                scale_m = float(scale_raw) if isinstance(scale_raw, (int, float)) and not isinstance(scale_raw, bool) and math.isfinite(float(scale_raw)) and float(scale_raw) > 1e-4 else (1.0 if "slide" in jtype else 0.1)
                passive_disp_m[str(jname)] = q_arr[:n_lim] * scale_m

    if not positions_m and not passive_disp_m:
        return None
    return {"times_s": rt, "positions_m": positions_m, "passive_disp_m": passive_disp_m}


def load_rgb_valid_info_for_video(video_path: str | Path | None) -> dict[str, Any] | None:
    """Load sibling ``REAL_RGB_ALIGNMENT.json`` primary-view validity mask for hardware-drop-aware snapping."""
    if video_path is None:
        return None
    if isinstance(video_path, str) and not video_path.strip():
        return None
    vp = Path(video_path)
    if not str(vp).strip():
        return None
    align_p = vp.parent / "REAL_RGB_ALIGNMENT.json"
    try:
        if align_p.is_symlink() or not align_p.is_file():
            return None
        doc = json.loads(align_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(doc, Mapping):
        return None
    raw_vm = doc.get("primary_view_valid_mask")
    if not isinstance(raw_vm, list) or not raw_vm or not all(isinstance(x, bool) for x in raw_vm):
        return None
    fps = _finite_float(doc.get("fps"))
    if fps is None or fps <= 0.0:
        return None
    vm = [bool(x) for x in raw_vm]
    return {
        "valid_mask": vm,
        "fps": float(fps),
        "n_frames": int(len(vm)),
        "all_valid": all(vm),
    }


def _snap_keyframes_to_valid_rgb(
    chosen: list[dict[str, Any]],
    t0: float,
    t1: float,
    *,
    rgb_valid_info: Mapping[str, Any] | None,
    camera_track: Mapping[str, Any] | None,
    max_snap_s: float,
    min_sep_s: float,
    active_motion_bounds: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Snap keyframes landing on brief single/two-frame camera drops to nearest valid RGB frame within ``max_snap_s``.

    Preserves exact RGB/Staged/Sim temporal synchronization by moving the keyframe timestamp itself,
    never substituting mismatched frames. Genuine RGB blackouts exceeding ``max_snap_s`` remain unsnapped
    so the judge honestly sees ``UNKNOWN / MISSING REAL RGB FRAME``. For ``object_motion_mid``, restricts
    snapping strictly inside ``active_motion_bounds`` so the Active Object-Motion Zero-Coverage Invariant
    can never be violated.
    """
    if not chosen or not isinstance(rgb_valid_info, Mapping):
        return chosen
    if rgb_valid_info.get("all_valid") is True:
        return chosen
    raw_vm = rgb_valid_info.get("valid_mask")
    fps = _finite_float(rgb_valid_info.get("fps"))
    if (
        not isinstance(raw_vm, Sequence)
        or isinstance(raw_vm, (str, bytes))
        or len(raw_vm) == 0
        or not all(isinstance(x, (bool, np.bool_)) for x in raw_vm)
    ):
        return chosen
    if fps is None or fps <= 0.0:
        return chosen
    max_snap = _finite_float(max_snap_s)
    if max_snap is None or max_snap <= 0.0:
        return chosen

    vm = np.asarray([bool(x) for x in raw_vm], dtype=bool)
    n_vm = int(vm.size)

    # Build aligned (times, frame_indices, is_valid) grid using camera_track when available (exact match to decoder),
    # safely filtering non-finite/non-integer entries and sorting monotonically before zero-anchoring.
    cand_t: np.ndarray
    cand_valid: np.ndarray
    use_ct = False
    if isinstance(camera_track, Mapping):
        raw_ct_t = camera_track.get("times")
        raw_ct_f = camera_track.get("frames")
        if (
            raw_ct_t is not None
            and raw_ct_f is not None
            and not isinstance(raw_ct_t, (str, bytes))
            and not isinstance(raw_ct_f, (str, bytes))
        ):
            try:
                t_seq = list(raw_ct_t)
                f_seq = list(raw_ct_f)
            except TypeError:
                t_seq, f_seq = [], []
            if len(t_seq) > 0 and len(t_seq) == len(f_seq):
                pairs: list[tuple[float, int]] = []
                for tv, fv in zip(t_seq, f_seq):
                    tf = _finite_float(tv)
                    if tf is None or fv is None or isinstance(fv, (bool, np.bool_)):
                        continue
                    fi_val: int | None = None
                    if isinstance(fv, (int, np.integer)):
                        fi_val = int(fv)
                    elif isinstance(fv, (float, np.floating)):
                        ff = float(fv)
                        if math.isfinite(ff) and ff.is_integer():
                            fi_val = int(ff)
                    if fi_val is not None:
                        pairs.append((tf, fi_val))
                if pairs:
                    pairs.sort(key=lambda item: item[0])
                    t_base = float(pairs[0][0])
                    cand_t = np.asarray([p[0] - t_base for p in pairs], dtype=np.float64)
                    cand_valid = np.array([bool(0 <= p[1] < n_vm and vm[p[1]]) for p in pairs], dtype=bool)
                    use_ct = True
    if not use_ct:
        cand_t = np.arange(n_vm, dtype=np.float64) / float(fps)
        cand_valid = vm

    # Strict window bounds after 6-decimal rounding so snapped frames never fall outside [t0, t1]
    t_rounded = np.round(cand_t, 6)
    in_window_valid = cand_valid & (t_rounded >= round(t0, 6)) & (t_rounded <= round(t1, 6))
    valid_ts = cand_t[in_window_valid]
    if valid_ts.size == 0:
        return chosen

    out = [dict(c) for c in chosen]
    for i, entry in enumerate(out):
        ts = float(entry["time_s"])
        ci = int(np.argmin(np.abs(cand_t - ts)))
        if abs(float(cand_t[ci]) - ts) <= max(float(DEFAULT_CAMERA_TRACK_TOL_S), float(max_snap)):
            if bool(cand_valid[ci]):
                continue
        else:
            continue
        # Keyframe lands on a dropped RGB frame: find nearest valid frame within max_snap_s without colliding
        pool = valid_ts
        if entry.get("reason") == "object_motion_mid" and active_motion_bounds is not None:
            am_lo, am_hi = float(active_motion_bounds[0]), float(active_motion_bounds[1])
            pool_mask = (np.round(pool, 6) > am_lo) & (np.round(pool, 6) < am_hi)
            pool = pool[pool_mask]
            if pool.size == 0:
                continue
        diffs = np.abs(pool - ts)
        near_idx = np.flatnonzero(diffs <= float(max_snap) + 1e-9)
        if near_idx.size == 0:
            continue
        order = near_idx[np.argsort(diffs[near_idx], kind="mergesort")]
        other_ts = [float(out[j]["time_s"]) for j in range(len(out)) if j != i]
        for v_idx in order.tolist():
            t_cand = round(float(pool[v_idx]), 6)
            if t_cand < round(t0, 6) or t_cand > round(t1, 6):
                continue
            if all(abs(t_cand - ot) >= max(1e-5, float(min_sep_s)) for ot in other_ts):
                entry["time_s"] = t_cand
                break

    out.sort(key=lambda c: float(c["time_s"]))
    return out


def select_unified_evidence_keyframes(
    win_s: tuple[float, float],
    *,
    contact_series: Mapping[str, Any] | None = None,
    object_motion_series: Mapping[str, Any] | None = None,
    drift_peaks: Sequence[Mapping[str, Any]] = (),
    extra_events: Sequence[Mapping[str, Any]] = (),
    max_frames: int = 6,
    include_boundaries: bool = True,
    start_reason: str = "window_start",
    end_reason: str = "window_end",
    mid_reason: str = "window_mid",
    min_sep_divisor: float = 8.0,
    min_sep_cap_s: float = 0.08,
    load_bearing_force_n: float = 0.5,
    event_dedup_s: float = DEFAULT_EVENT_DEDUP_S,
    min_object_motion_m: float = DEFAULT_MIN_OBJECT_MOTION_M,
    always_include_side_key: bool = False,
    rgb_valid_info: Mapping[str, Any] | None = None,
    camera_track: Mapping[str, Any] | None = None,
    max_rgb_snap_s: float = DEFAULT_CAMERA_TRACK_TOL_S,
) -> list[dict[str, Any]]:
    """SSOT decoupled keyframe selector shared across judge, mid-run, and replay-review pipelines.

    1. Preserves all high-risk physics event slots (`contact_onset`, `contact_load_peak`,
       per-side `wrist_drift_peak`, `command_spike_peak`) with exact `event_dedup_s` separation.
    2. Enforces the Active Object-Motion Zero-Coverage Invariant: if significant object or
       passive-mechanism motion occurs over `(t_move_start, t_move_end)` and zero chosen frames
       fall strictly inside it, injects the 50%-cumulative-displacement midpoint (`object_motion_mid`)
       by replacing only the lowest-priority non-protected frame.
    """
    t0, t1 = float(win_s[0]), float(win_s[1])
    if not (math.isfinite(t0) and math.isfinite(t1)):
        raise ValueError(f"win_s endpoints must be finite, got {win_s!r}")
    if t1 < t0:
        t0, t1 = t1, t0
    dur = max(0.0, t1 - t0)
    min_sep = max(0.004, min(float(min_sep_cap_s), dur / max(1.0, float(min_sep_divisor))))
    eff_event_dedup = min(min_sep, float(event_dedup_s))

    # Candidate tuple: (priority, time_s, reason, side_label, is_protected)
    candidates: list[tuple[int, float, str, str | None, bool]] = []
    if include_boundaries:
        candidates.append((0, round(t0, 6), str(start_reason), None, True))
        candidates.append((0, round(t1, 6), str(end_reason), None, True))

    # 1) Contact onset & load peak from normalized contact_series (filter finite, sort monotonically,
    # detect true force rising edge on full sorted series BEFORE window filtering so NaN gaps and
    # pre-window sustained contacts never fabricate false contact_onset!)
    if isinstance(contact_series, Mapping) and contact_series.get("times_s") is not None:
        t_raw = np.asarray(contact_series["times_s"], dtype=np.float64).reshape(-1)
        f_raw = np.asarray(contact_series.get("total_force_n", ()), dtype=np.float64).reshape(-1)
        s_raw = list(contact_series.get("dominant_side") or ())
        n_c = min(int(t_raw.size), int(f_raw.size))
        if n_c > 0:
            fin_idx = np.flatnonzero(np.isfinite(t_raw[:n_c]))
            if fin_idx.size > 0:
                order = np.argsort(t_raw[fin_idx], kind="mergesort")
                sorted_idx = fin_idx[order]
                t_c = t_raw[sorted_idx]
                f_c = np.where(np.isfinite(f_raw[sorted_idx]), f_raw[sorted_idx], 0.0)
                s_c = [s_raw[int(i)] if int(i) < len(s_raw) else None for i in sorted_idx.tolist()]
                in_w = (t_c >= t0 - 1e-6) & (t_c <= t1 + 1e-6)
                active_full = f_c >= float(load_bearing_force_n)
                above_in_w = in_w & active_full
                if np.any(above_in_w):
                    if t_c.size >= 2:
                        trans = np.flatnonzero(active_full[1:] & (~active_full[:-1])) + 1
                        trans_in_w = trans[in_w[trans]]
                        if trans_in_w.size > 0:
                            ti = int(trans_in_w[0])
                            candidates.append((1, round(float(t_c[ti]), 6), "contact_onset", s_c[ti], True))
                    ab_idx = np.flatnonzero(above_in_w)
                    pk_i = int(ab_idx[int(np.argmax(f_c[ab_idx]))])
                    candidates.append((2, round(float(t_c[pk_i]), 6), "contact_load_peak", s_c[pk_i], True))

    # 2) Pre-ranked drift peaks (rank 0 is protected primary drift; rank >= 1 is replaceable if needed)
    for rank_i, dp in enumerate(drift_peaks or ()):
        if not isinstance(dp, Mapping):
            continue
        pt = _finite_float(dp.get("time_s"))
        if pt is None or pt < t0 - 1e-6 or pt > t1 + 1e-6:
            continue
        prio = int(dp.get("priority", 3 if rank_i == 0 else 4))
        reason = str(dp.get("reason") or "wrist_drift_peak")
        side_raw = dp.get("side")
        side_lbl = str(side_raw).strip().lower() if isinstance(side_raw, str) and side_raw.strip() else None
        if side_lbl not in ("left", "right"):
            side_lbl = None
        is_prot = bool(dp.get("protected", rank_i == 0 and prio <= 3))
        candidates.append((prio, round(pt, 6), reason, side_lbl, is_prot))

    # 3) Extra domain events (e.g. command_spike_peak, window_end when boundaries=False)
    for ev in (extra_events or ()):
        if not isinstance(ev, Mapping):
            continue
        pt = _finite_float(ev.get("time_s"))
        if pt is None or pt < t0 - 1e-6 or pt > t1 + 1e-6:
            continue
        prio = int(ev.get("priority", 4))
        reason = str(ev.get("reason") or "event")
        side_raw = ev.get("side")
        side_lbl = str(side_raw).strip().lower() if isinstance(side_raw, str) and side_raw.strip() else None
        if side_lbl not in ("left", "right"):
            side_lbl = None
        is_prot = bool(ev.get("protected", reason in _PROTECTED_EVENT_REASONS))
        candidates.append((prio, round(pt, 6), reason, side_lbl, is_prot))

    # 4) Fallback geometric midpoint anchor
    candidates.append((5, round(0.5 * (t0 + t1), 6), str(mid_reason), None, False))

    cap = max(3 if include_boundaries else 1, int(max_frames))
    chosen: list[dict[str, Any]] = []
    chosen_meta: list[tuple[int, bool]] = []  # parallel (priority, is_protected)

    for prio, ts, reason, side_lbl, is_prot in sorted(candidates, key=lambda x: (x[0], x[1])):
        if len(chosen) >= cap:
            break
        if any(abs(ts - float(c["time_s"])) < 1e-5 for c in chosen):
            continue
        if reason not in (start_reason, end_reason):
            sep_lim = min_sep if reason in (mid_reason, "window_end", "slice_end") else eff_event_dedup
            if sep_lim > 0.0 and any(abs(ts - float(c["time_s"])) < sep_lim for c in chosen):
                continue
        entry: dict[str, Any] = {"time_s": float(ts), "reason": reason}
        if side_lbl in ("left", "right"):
            entry["side"] = side_lbl
        elif always_include_side_key:
            entry["side"] = None
        chosen.append(entry)
        chosen_meta.append((prio, bool(is_prot)))

    # 5) Active Object-Motion Zero-Coverage Invariant (zero magic ratios!)
    motion = _compute_active_motion_interval(
        object_motion_series,
        t0,
        t1,
        min_motion_m=min_object_motion_m,
    )
    active_motion_bounds: tuple[float, float] | None = None
    if motion is not None:
        m_start = motion["t_move_start"]
        m_mid = round(motion["t_move_mid"], 6)
        m_end = motion["t_move_end"]
        # Endpoint guard prevents a frame lying right on t_move_start / t_move_end from falsely counting as interior coverage
        edge_margin = min(eff_event_dedup, 0.05 * (m_end - m_start))
        active_motion_bounds = (m_start + edge_margin, m_end - edge_margin)
        covered = any(
            (m_start + edge_margin) < float(c["time_s"]) < (m_end - edge_margin)
            for c in chosen
        )
        if not covered and not any(abs(m_mid - float(c["time_s"])) < eff_event_dedup for c in chosen):
            motion_entry: dict[str, Any] = {"time_s": float(m_mid), "reason": "object_motion_mid"}
            if always_include_side_key:
                motion_entry["side"] = None
            if len(chosen) < cap:
                chosen.append(motion_entry)
                chosen_meta.append((2, True))
            else:
                # Replace ONLY the lowest-priority non-protected frame (highest prio number; tie-break closest to another frame)
                replaceable = [i for i, (_p, prot) in enumerate(chosen_meta) if not prot]
                if replaceable:
                    def _evict_key(i: int) -> tuple[int, float]:
                        ti = float(chosen[i]["time_s"])
                        nearest = min(
                            (abs(ti - float(chosen[j]["time_s"])) for j in range(len(chosen)) if j != i),
                            default=dur,
                        )
                        # Higher priority number evicted first; among equal priority, evict the most redundant (smallest gap to neighbor)
                        return (chosen_meta[i][0], -nearest)

                    victim_idx = max(replaceable, key=_evict_key)
                    chosen[victim_idx] = motion_entry
                    chosen_meta[victim_idx] = (2, True)

    chosen.sort(key=lambda c: float(c["time_s"]))
    if rgb_valid_info is not None:
        chosen = _snap_keyframes_to_valid_rgb(
            chosen,
            t0,
            t1,
            rgb_valid_info=rgb_valid_info,
            camera_track=camera_track,
            max_snap_s=max_rgb_snap_s,
            min_sep_s=eff_event_dedup,
            active_motion_bounds=active_motion_bounds,
        )
    return chosen


__all__ = [
    "DEFAULT_ACTIVE_MOTION_QUANTILES",
    "DEFAULT_MIN_OBJECT_MOTION_M",
    "extract_object_motion_series_from_states",
    "extract_object_motion_series_from_step_series",
    "load_rgb_valid_info_for_video",
    "select_unified_evidence_keyframes",
]
