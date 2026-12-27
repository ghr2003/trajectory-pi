"""Blinded objective evidence-pack builder (telemetry extraction + event-aligned composite triptychs)."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
import secrets
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from harness.verifier import VerificationBundle, validate_blind_bundle
from workbench.telemetry import UNMEASURED

_FORBIDDEN_DROP_KEYS = frozenset({
    "run_id",
    "version",
    "version_tag",
    "release_id",
    "solver_rationale",
    "solver_notes",
    "elapsed_s",
    "elapsed_time_s",
    "task_specific_rule",
    "method_name",
    "human_review",
    "automatic_pass",
    "demo_fidelity_verdict",
    "review_deviation_report",
})

_ZONE_ALPHA = "abcdefghijklmnopqrstuvwxyz"


def _finite_or_unmeasured(val: Any, *, digits: int = 4) -> float | str:
    if val is None or isinstance(val, bool) or val == UNMEASURED:
        return UNMEASURED
    try:
        f = float(val)
    except (TypeError, ValueError):
        return UNMEASURED
    if not math.isfinite(f):
        return UNMEASURED
    return round(f, digits)


def _stats_summary(arr: np.ndarray, *, digits: int = 4) -> dict[str, float | str]:
    if arr.size == 0:
        return {"mean": UNMEASURED, "p95": UNMEASURED, "p99": UNMEASURED, "peak": UNMEASURED}
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"mean": UNMEASURED, "p95": UNMEASURED, "p99": UNMEASURED, "peak": UNMEASURED}
    return {
        "mean": round(float(np.mean(fin)), digits),
        "p95": round(float(np.percentile(fin, 95.0)), digits),
        "p99": round(float(np.percentile(fin, 99.0)), digits),
        "peak": round(float(np.max(fin)), digits),
    }


def make_anonymous_id(prefix: str = "cand") -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def build_region_anonymizer(region_names: Sequence[str], *, base_region: str | None = None) -> dict[str, str]:
    """Map raw surface/region identifiers to opaque non-anatomical contact_zone_* labels."""
    mapping: dict[str, str] = {}
    art_idx = 0
    for raw in region_names:
        key = str(raw).strip()
        if not key or key in mapping:
            continue
        if base_region is not None and key == base_region:
            mapping[key] = "contact_zone_base"
        else:
            suffix = _ZONE_ALPHA[art_idx] if art_idx < len(_ZONE_ALPHA) else f"z{art_idx}"
            mapping[key] = f"contact_zone_{suffix}"
            art_idx += 1
    return mapping


def build_entity_anonymizer(entity_ids: Sequence[str]) -> dict[str, str]:
    """Map raw entity identifiers deterministically to opaque entity_1..entity_N labels."""
    mapping: dict[str, str] = {}
    for raw in sorted({str(e).strip() for e in entity_ids if str(e).strip()}):
        mapping[raw] = f"entity_{len(mapping) + 1}"
    return mapping


def compute_embodiment_proportions(
    embodiment_spec: Mapping[str, Any] | None = None,
    *,
    model: Any = None,
    region_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Derive objective cross-morphology geometric proportions with zero anatomical nouns.

    Returns `(embodiment_proportions_dict, raw_to_anon_region_map)`.
    """
    hands_raw = (embodiment_spec or {}).get("hands") if isinstance(embodiment_spec, Mapping) else None
    if not isinstance(hands_raw, Mapping) or not hands_raw:
        return {"status": UNMEASURED}, dict(region_map or {})

    first_side = next(iter(hands_raw))
    hand_cfg = hands_raw[first_side]
    surfaces = hand_cfg.get("contact_surfaces") if isinstance(hand_cfg, Mapping) else None
    if not isinstance(surfaces, Mapping) or not surfaces:
        return {"status": UNMEASURED}, dict(region_map or {})

    # Collect contact_surfaces keys across ALL hands (preserving first-seen order) so asymmetric
    # cross-hand keys never silently drop markers or zone telemetry on the second hand.
    merged_surfaces: dict[str, Mapping[str, Any]] = {}
    root_body_by_key: dict[str, str] = {}
    for _sk, h_cfg in hands_raw.items():
        if not isinstance(h_cfg, Mapping):
            continue
        h_surfs = h_cfg.get("contact_surfaces")
        if not isinstance(h_surfs, Mapping):
            continue
        h_root = str(h_cfg.get("root_body") or "")
        for k, s_val in h_surfs.items():
            ks = str(k)
            if ks not in merged_surfaces:
                merged_surfaces[ks] = s_val if isinstance(s_val, Mapping) else {}
                root_body_by_key[ks] = h_root

    base_key: str | None = None
    ordered_keys = list(merged_surfaces.keys())
    for k in ordered_keys:
        surf = merged_surfaces.get(k) or {}
        if not surf.get("collision_links"):
            base_key = str(k)
            break

    anon_map = dict(region_map) if region_map else build_region_anonymizer(ordered_keys, base_region=base_key)
    root_body = str(hand_cfg.get("root_body") or "")

    # Compute link-chain lengths from MuJoCo model if available; otherwise count structural segments.
    chain_lengths_mm: dict[str, float] = {}
    segment_counts: dict[str, int] = {}
    pad_geom_counts: dict[str, int] = {}

    import mujoco  # local import keeps lightweight inspection fast

    for raw_k in ordered_keys:
        surf = merged_surfaces.get(raw_k) or {}
        anon_k = anon_map.get(str(raw_k), f"contact_zone_{len(anon_map)}")
        anon_map[str(raw_k)] = anon_k
        links = surf.get("collision_links") or {}
        segment_counts[anon_k] = 1 + len(links)
        pads = surf.get("pad_collision_geom_names") or surf.get("collision_geom_names") or ()
        pad_geom_counts[anon_k] = len(pads)

        eff_root_body = root_body_by_key.get(raw_k) or root_body
        if model is not None and eff_root_body:
            root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, eff_root_body)
            tip_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(surf.get("body") or ""))
            if root_bid >= 0 and tip_bid >= 0:
                total_m = 0.0
                cur = int(tip_bid)
                visited: set[int] = set()
                while cur > 0 and cur != int(root_bid) and cur not in visited:
                    visited.add(cur)
                    total_m += float(np.linalg.norm(model.body_pos[cur]))
                    cur = int(model.body_parentid[cur])
                chain_lengths_mm[anon_k] = round(total_m * 1000.0, 2)

    art_lengths = [v for k, v in chain_lengths_mm.items() if k != "contact_zone_base" and v > 0.0]
    median_len = float(np.median(art_lengths)) if art_lengths else None

    zones_summary: dict[str, Any] = {}
    for raw_k in ordered_keys:
        anon_k = anon_map[str(raw_k)]
        seg_n = segment_counts[anon_k]
        if anon_k == "contact_zone_base":
            role = "base_support"
        elif seg_n <= 4:
            role = "opposing_short_chain"
        else:
            role = "multi_segment_chain"
        entry: dict[str, Any] = {
            "segment_count": seg_n,
            "pad_geom_count": pad_geom_counts[anon_k],
            "geometric_role": role,
        }
        if anon_k != "contact_zone_base" and anon_k.startswith("contact_zone_"):
            entry["visual_marker"] = anon_k.removeprefix("contact_zone_").upper()[:2]
        if anon_k in chain_lengths_mm and median_len:
            entry["chain_length_mm"] = chain_lengths_mm[anon_k]
            entry["ratio_to_median_chain"] = round(chain_lengths_mm[anon_k] / median_len, 3)
        elif anon_k in chain_lengths_mm:
            entry["chain_length_mm"] = chain_lengths_mm[anon_k]
        zones_summary[anon_k] = entry

    profile = (embodiment_spec or {}).get("physics_contact_profile") or "baseline_v1"
    out = {
        "hand_sides": sorted(str(s) for s in hands_raw.keys()),
        "physics_contact_profile": str(profile),
        "articulated_zone_count": sum(1 for k in zones_summary if k != "contact_zone_base"),
        "zones": zones_summary,
    }
    return out, anon_map


def _rot_matrices_to_quats_wxyz(mats: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) rotation matrices to hemisphere-aligned (N, 4) wxyz quaternions."""
    n = mats.shape[0]
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)
    xyzw = Rotation.from_matrix(mats).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:4], xyzw[:, :3]], axis=-1)
    for i in range(1, n):
        if float(np.dot(wxyz[i - 1], wxyz[i])) < 0.0:
            wxyz[i] = -wxyz[i]
    return wxyz


def _interp_se3_trajectory(
    src_t: np.ndarray,
    src_mats: np.ndarray,
    dst_t: np.ndarray,
) -> np.ndarray:
    """Interpolate SE(3) (M, 4, 4) poses onto dst_t (N,) via linear pos + SO(3) SLERP."""
    if src_t.size == 0 or src_mats.shape[0] == 0 or dst_t.size == 0:
        return np.zeros((dst_t.size, 4, 4), dtype=np.float64)
    if src_t.size == 1:
        return np.repeat(src_mats[:1], dst_t.size, axis=0)
    idx_hi = np.searchsorted(src_t, dst_t, side="right")
    idx_lo = np.clip(idx_hi - 1, 0, src_t.size - 2)
    idx_hi = idx_lo + 1
    dt = np.maximum(src_t[idx_hi] - src_t[idx_lo], 1e-12)
    alpha = np.clip((dst_t - src_t[idx_lo]) / dt, 0.0, 1.0)

    p0 = src_mats[idx_lo, :3, 3]
    p1 = src_mats[idx_hi, :3, 3]
    pos = (1.0 - alpha[:, None]) * p0 + alpha[:, None] * p1

    q_src = _rot_matrices_to_quats_wxyz(src_mats[:, :3, :3])
    q0 = q_src[idx_lo]
    q1 = q_src[idx_hi]
    dots = np.sum(q0 * q1, axis=-1)
    q1 = np.where((dots < 0.0)[:, None], -q1, q1)
    dots = np.clip(np.abs(dots), -1.0, 1.0)
    theta = np.arccos(dots)
    sin_t = np.sin(theta)
    small = sin_t < 1e-6
    w0 = np.where(small, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / np.where(small, 1.0, sin_t))
    w1 = np.where(small, alpha, np.sin(alpha * theta) / np.where(small, 1.0, sin_t))
    q = w0[:, None] * q0 + w1[:, None] * q1
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    xyzw = np.concatenate([q[:, 1:4], q[:, 0:1]], axis=-1)
    rots = Rotation.from_quat(xyzw).as_matrix()

    out = np.repeat(np.eye(4, dtype=np.float64)[None], dst_t.size, axis=0)
    out[:, :3, :3] = rots
    out[:, :3, 3] = pos
    return out


_MIN_VALID_DT_S = 1e-6


def _so3_ang_vel_and_acc(mats: np.ndarray, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 3D angular velocity norm and 3D angular acceleration norm via SO(3) log over valid dt > 1e-6 s."""
    n = min(int(mats.shape[0]), int(t_s.size))
    if n < 3:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    mats = mats[:n]
    t_s = t_s[:n]
    dt = np.diff(t_s)
    valid_v = np.isfinite(dt) & (dt > _MIN_VALID_DT_S)
    if not np.any(valid_v):
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    safe_dt = np.where(valid_v, dt, 1.0)
    r_prev = mats[:-1, :3, :3]
    r_next = mats[1:, :3, :3]
    r_rel = np.einsum("nji,njk->nik", r_prev, r_next)
    rotvecs = Rotation.from_matrix(r_rel).as_rotvec()  # body-frame delta rotvec
    # Express in world frame so consecutive steps share a consistent inertial frame
    omega_world = np.einsum("nij,nj->ni", r_prev, rotvecs) / safe_dt[:, None]
    omega_norms = np.linalg.norm(omega_world[valid_v], axis=-1)
    valid_a = valid_v[:-1] & valid_v[1:]
    if not np.any(valid_a):
        return omega_norms, np.zeros((0,), dtype=np.float64)
    dt_mid = 0.5 * (dt[:-1][valid_a] + dt[1:][valid_a])
    alpha_world = (omega_world[1:][valid_a] - omega_world[:-1][valid_a]) / dt_mid[:, None]
    return omega_norms, np.linalg.norm(alpha_world, axis=-1)


def _compute_wrist_drift_metrics(
    exec_mats: np.ndarray,
    ref_mats: np.ndarray,
    times_s: np.ndarray,
    *,
    num_subwindows: int = 3,
) -> dict[str, Any]:
    """Compute position/SO(3) rotation drift, twist/tilt decomposition, and path-length ratio."""
    if exec_mats.shape[0] < 2 or ref_mats.shape[0] != exec_mats.shape[0]:
        return {"status": UNMEASURED}

    pos_err_mm = np.linalg.norm(exec_mats[:, :3, 3] - ref_mats[:, :3, 3], axis=-1) * 1000.0
    r_err = np.einsum("nji,njk->nik", ref_mats[:, :3, :3], exec_mats[:, :3, :3])
    rotvec_local = Rotation.from_matrix(r_err).as_rotvec()
    rot_err_deg = np.degrees(np.linalg.norm(rotvec_local, axis=-1))
    axial_twist_deg = np.degrees(np.abs(rotvec_local[:, 2]))
    tilt_deg = np.degrees(np.linalg.norm(rotvec_local[:, :2], axis=-1))

    def _window_stats(sl: slice) -> dict[str, Any]:
        e_p = exec_mats[sl, :3, 3]
        r_p = ref_mats[sl, :3, 3]
        e_path = float(np.sum(np.linalg.norm(np.diff(e_p, axis=0), axis=-1))) if e_p.shape[0] >= 2 else 0.0
        r_path = float(np.sum(np.linalg.norm(np.diff(r_p, axis=0), axis=-1))) if r_p.shape[0] >= 2 else 0.0
        path_ratio: float | str = round(e_path / r_path, 4) if r_path > 1e-6 else UNMEASURED
        return {
            "pos_drift_mm": {
                **_stats_summary(pos_err_mm[sl], digits=2),
                "final": round(float(pos_err_mm[sl][-1]), 2) if pos_err_mm[sl].size else UNMEASURED,
            },
            "rot_drift_deg": {
                **_stats_summary(rot_err_deg[sl], digits=2),
                "final": round(float(rot_err_deg[sl][-1]), 2) if rot_err_deg[sl].size else UNMEASURED,
            },
            "axial_twist_deg": {
                "mean": round(float(np.mean(axial_twist_deg[sl])), 2),
                "peak": round(float(np.max(axial_twist_deg[sl])), 2),
            },
            "tilt_deg": {
                "mean": round(float(np.mean(tilt_deg[sl])), 2),
                "peak": round(float(np.max(tilt_deg[sl])), 2),
            },
            "path_length_ratio": path_ratio,
        }

    overall = _window_stats(slice(0, exec_mats.shape[0]))
    subwindows: list[dict[str, Any]] = []
    n = exec_mats.shape[0]
    k = max(1, min(num_subwindows, n // 4))
    edges = np.linspace(0, n, k + 1, dtype=int)
    for idx in range(k):
        i0, i1 = int(edges[idx]), int(edges[idx + 1])
        if i1 - i0 < 2:
            continue
        subwindows.append({
            "time_range_s": [round(float(times_s[i0]), 3), round(float(times_s[i1 - 1]), 3)],
            **_window_stats(slice(i0, i1)),
        })
    return {
        "status": "measured",
        "overall": overall,
        "subwindows": subwindows,
    }


def _infer_joint_hand_slices(
    n_joints: int,
    hand_order: Sequence[str],
    joint_names: Sequence[str] | None,
) -> dict[str, list[int]]:
    """Map each hand side to its joint column indices without hardcoding robot joint counts."""
    if n_joints <= 0 or not hand_order:
        return {}
    names = [str(n) for n in (joint_names or ())]
    if len(names) == n_joints:
        by_side: dict[str, list[int]] = {str(h): [] for h in hand_order}
        for ji, jn in enumerate(names):
            jl = jn.lower()
            matched = None
            for side in hand_order:
                sl = str(side).lower()
                if jl.startswith(f"{sl}_") or jl.startswith(f"{sl}:") or f"_{sl}_" in jl:
                    matched = str(side)
                    break
            if matched is not None:
                by_side[matched].append(ji)
        if all(len(v) > 0 for v in by_side.values()):
            return by_side
    if len(hand_order) == 1:
        return {str(hand_order[0]): list(range(n_joints))}
    if n_joints % len(hand_order) == 0:
        stride = n_joints // len(hand_order)
        return {str(h): list(range(hi * stride, (hi + 1) * stride)) for hi, h in enumerate(hand_order)}
    return {}


def _locate_joint_peak(
    mat: np.ndarray,
    *,
    step_indices: np.ndarray,
    actual_time_s: np.ndarray,
    ref_time_s: np.ndarray,
    joint_names: Sequence[str] | None,
    hand_order: Sequence[str],
    hand_slices: Mapping[str, list[int]],
    seam_steps: set[int],
    value_key: str,
    p99_key: str,
    digits: int,
    native_step_offset: int = 0,
) -> dict[str, Any]:
    """Locate exact peak + P99 joint spike provenance globally and per hand (zero arbitrary thresholds)."""
    if mat.ndim != 2 or mat.size == 0:
        return {"status": UNMEASURED}
    abs_m = np.abs(mat)
    fin_m = np.isfinite(abs_m)
    if not np.any(fin_m):
        return {"status": UNMEASURED}
    names = [str(n) for n in (joint_names or ())]

    def _side_for_col(col_idx: int) -> str:
        for side, cols in hand_slices.items():
            if col_idx in cols:
                return str(side)
        return str(hand_order[0]) if len(hand_order) == 1 else "unknown"

    def _summarize_cols(cols: list[int] | None) -> dict[str, Any]:
        sub = abs_m[:, cols] if cols is not None else abs_m
        sub_fin = np.isfinite(sub)
        if not np.any(sub_fin):
            return {"status": UNMEASURED}
        safe = np.where(sub_fin, sub, -1.0)
        flat_idx = int(np.argmax(safe))
        r_idx, c_rel = divmod(flat_idx, safe.shape[1])
        c_abs = int(cols[c_rel]) if cols is not None else int(c_rel)
        local_step = int(step_indices[r_idx])
        nat_step = int(native_step_offset + local_step)
        act_t = float(actual_time_s[local_step]) if local_step < len(actual_time_s) else math.nan
        ref_t = float(ref_time_s[local_step]) if local_step < len(ref_time_s) else act_t
        per_step_any = np.any(sub_fin, axis=-1)
        per_step_max = np.max(np.where(sub_fin, sub, -np.inf), axis=-1)
        per_step_fin = per_step_max[per_step_any]
        pk_val = float(safe[r_idx, c_rel])
        p99_val = float(np.percentile(per_step_fin, 99)) if per_step_fin.size else pk_val
        is_seam = bool(local_step <= 1 or any(abs(nat_step - ss) <= 1 for ss in seam_steps))
        return {
            value_key: round(pk_val, digits),
            p99_key: round(p99_val, digits),
            "hand": _side_for_col(c_abs),
            "joint_index": c_abs,
            "joint_name": names[c_abs] if c_abs < len(names) else f"joint_{c_abs}",
            "local_step": local_step,
            "native_step": nat_step,
            "actual_time_s": round(act_t, 6) if math.isfinite(act_t) else UNMEASURED,
            "reference_time_s": round(ref_t, 6) if math.isfinite(ref_t) else UNMEASURED,
            "is_seam": is_seam,
        }

    res = _summarize_cols(None)
    by_hand: dict[str, Any] = {}
    for side in hand_order:
        cols = hand_slices.get(str(side))
        if cols:
            by_hand[str(side)] = _summarize_cols(cols)
    if by_hand:
        res["by_hand"] = by_hand
    return res


def _compute_dual_smoothness(
    *,
    time_s: np.ndarray,
    actual_time_s: np.ndarray | None = None,
    q_actual: np.ndarray | None,
    hand_pose: np.ndarray | None,
    joint_cmd: np.ndarray | None,
    wrist_cmd: np.ndarray | None,
    hand_order: Sequence[str],
    joint_names: Sequence[str] | None = None,
    seam_steps: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute Peak & P99 smoothness + exact spike provenance on both command stream and executed qpos."""
    out: dict[str, Any] = {}
    has_act = actual_time_s is not None and actual_time_s.size >= 3
    if not has_act and time_s.size < 3:
        return {"status": UNMEASURED}
    # Always prefer physical simulation clock actual_time_s when valid (>= 3 samples), even if
    # transitions (T rows) and rollout (T+1 rows) differ by 1 row — never fall back to fractional
    # reference_time_s or crash on mismatched array lengths.
    eff_act = actual_time_s if has_act else time_s
    dt_raw = np.diff(eff_act)
    dt_pos = dt_raw[np.isfinite(dt_raw) & (dt_raw > _MIN_VALID_DT_S)]
    dt_mean = float(np.median(dt_pos)) if dt_pos.size else 0.004
    seam_set = {int(s) for s in (seam_steps or ())}

    cmd_info: dict[str, Any] = {}
    if joint_cmd is not None and joint_cmd.ndim == 2 and joint_cmd.shape[0] >= 3:
        n_jc = min(int(joint_cmd.shape[0]), int(eff_act.size))
        jc_al = joint_cmd[:n_jc]
        dq_cmd = np.abs(np.diff(jc_al, axis=0))
        cmd_info["joint_cmd_step_delta_rad"] = _stats_summary(dq_cmd.reshape(-1), digits=5)
        cmd_slices = _infer_joint_hand_slices(int(jc_al.shape[1]), hand_order, joint_names)
        cmd_info["joint_cmd_step_delta_peak"] = _locate_joint_peak(
            dq_cmd,
            step_indices=np.arange(1, n_jc, dtype=np.int64),
            actual_time_s=eff_act[:n_jc],
            ref_time_s=time_s[: min(n_jc, int(time_s.size))],
            joint_names=joint_names,
            hand_order=hand_order,
            hand_slices=cmd_slices,
            seam_steps=seam_set,
            value_key="value_rad",
            p99_key="p99_rad",
            digits=6,
        )
    else:
        cmd_info["joint_cmd_step_delta_rad"] = UNMEASURED
        cmd_info["joint_cmd_step_delta_peak"] = {"status": UNMEASURED}

    n_wc = min(int(wrist_cmd.shape[0]), int(eff_act.size)) if (wrist_cmd is not None and wrist_cmd.ndim >= 3) else 0
    if wrist_cmd is not None and n_wc >= 4:
        t_cmd = eff_act[:n_wc]
        dt_cmd_raw = np.diff(t_cmd)
        valid_wc_v = np.isfinite(dt_cmd_raw) & (dt_cmd_raw > _MIN_VALID_DT_S)
        valid_wc_a = valid_wc_v[:-1] & valid_wc_v[1:]
        safe_dt_wc = np.where(valid_wc_v, dt_cmd_raw, 1.0)
        dt_mid_wc = 0.5 * (dt_cmd_raw[:-1][valid_wc_a] + dt_cmd_raw[1:][valid_wc_a]) if np.any(valid_wc_a) else np.zeros((0,), dtype=np.float64)
        per_hand_cmd: dict[str, Any] = {}
        for hi, side in enumerate(hand_order):
            if hi >= wrist_cmd.shape[1]:
                continue
            mats = wrist_cmd[:n_wc, hi]
            dp = np.diff(mats[:, :3, 3], axis=0)
            vel = dp / safe_dt_wc[:, None]
            acc = (
                np.linalg.norm((vel[1:][valid_wc_a] - vel[:-1][valid_wc_a]) / dt_mid_wc[:, None], axis=-1)
                if np.any(valid_wc_a)
                else np.zeros((0,), dtype=np.float64)
            )
            r_rel = np.einsum("nji,njk->nik", mats[:-1, :3, :3], mats[1:, :3, :3])
            drot = np.linalg.norm(Rotation.from_matrix(r_rel).as_rotvec(), axis=-1)
            _, ang_acc = _so3_ang_vel_and_acc(mats, t_cmd)
            per_hand_cmd[str(side)] = {
                "pos_step_delta_m": _stats_summary(np.linalg.norm(dp, axis=-1), digits=6),
                "rot_step_delta_rad": _stats_summary(drot, digits=6),
                "lin_acc_m_s2": _stats_summary(acc, digits=3),
                "ang_acc_rad_s2": _stats_summary(ang_acc, digits=3),
            }
        cmd_info["per_hand_wrist"] = per_hand_cmd
    else:
        cmd_info["per_hand_wrist"] = UNMEASURED

    exec_info: dict[str, Any] = {}
    n_q = min(int(q_actual.shape[0]), int(eff_act.size)) if (q_actual is not None and q_actual.ndim == 2) else 0
    if q_actual is not None and n_q >= 4:
        t_q = eff_act[:n_q]
        t_q_ref = time_s[: min(n_q, int(time_s.size))]
        qa_al = q_actual[:n_q]
        dt_q_raw = np.diff(t_q)
        valid_q_v = np.isfinite(dt_q_raw) & (dt_q_raw > _MIN_VALID_DT_S)
        valid_q_a = valid_q_v[:-1] & valid_q_v[1:]
        safe_dt_q = np.where(valid_q_v, dt_q_raw, 1.0)
        jvel = np.diff(qa_al, axis=0) / safe_dt_q[:, None]
        if np.any(valid_q_a):
            dt_mid_q = 0.5 * (dt_q_raw[:-1][valid_q_a] + dt_q_raw[1:][valid_q_a])
            jacc_valid = (jvel[1:][valid_q_a] - jvel[:-1][valid_q_a]) / dt_mid_q[:, None]
            valid_step_indices = np.arange(1, n_q - 1, dtype=np.int64)[valid_q_a]
            exec_info["joint_vel_rad_s"] = _stats_summary(np.abs(jvel[valid_q_v]).reshape(-1), digits=3)
            exec_info["joint_acc_rad_s2"] = _stats_summary(np.abs(jacc_valid).reshape(-1), digits=3)
            exec_slices = _infer_joint_hand_slices(int(qa_al.shape[1]), hand_order, joint_names)
            exec_info["joint_qpos_acc_peak"] = _locate_joint_peak(
                jacc_valid,
                step_indices=valid_step_indices,
                actual_time_s=t_q,
                ref_time_s=t_q_ref,
                joint_names=joint_names,
                hand_order=hand_order,
                hand_slices=exec_slices,
                seam_steps=seam_set,
                value_key="value_rad_s2",
                p99_key="p99_rad_s2",
                digits=3,
            )
        else:
            exec_info["joint_vel_rad_s"] = _stats_summary(np.abs(jvel[valid_q_v]).reshape(-1), digits=3) if np.any(valid_q_v) else UNMEASURED
            exec_info["joint_acc_rad_s2"] = UNMEASURED
            exec_info["joint_qpos_acc_peak"] = {"status": UNMEASURED}
    else:
        exec_info["joint_vel_rad_s"] = UNMEASURED
        exec_info["joint_acc_rad_s2"] = UNMEASURED
        exec_info["joint_qpos_acc_peak"] = {"status": UNMEASURED}

    n_h = min(int(hand_pose.shape[0]), int(eff_act.size)) if (hand_pose is not None and hand_pose.ndim >= 3) else 0
    if hand_pose is not None and n_h >= 4:
        t_h = eff_act[:n_h]
        dt_h_raw = np.diff(t_h)
        valid_h_v = np.isfinite(dt_h_raw) & (dt_h_raw > _MIN_VALID_DT_S)
        valid_h_a = valid_h_v[:-1] & valid_h_v[1:]
        safe_dt_h = np.where(valid_h_v, dt_h_raw, 1.0)
        dt_mid_h = 0.5 * (dt_h_raw[:-1][valid_h_a] + dt_h_raw[1:][valid_h_a]) if np.any(valid_h_a) else np.zeros((0,), dtype=np.float64)
        per_hand_exec: dict[str, Any] = {}
        for hi, side in enumerate(hand_order):
            if hi >= hand_pose.shape[1]:
                continue
            mats = hand_pose[:n_h, hi]
            vel = np.diff(mats[:, :3, 3], axis=0) / safe_dt_h[:, None]
            acc = (
                np.linalg.norm((vel[1:][valid_h_a] - vel[:-1][valid_h_a]) / dt_mid_h[:, None], axis=-1)
                if np.any(valid_h_a)
                else np.zeros((0,), dtype=np.float64)
            )
            _, ang_acc = _so3_ang_vel_and_acc(mats, t_h)
            per_hand_exec[str(side)] = {
                "lin_acc_m_s2": _stats_summary(acc, digits=3),
                "ang_acc_rad_s2": _stats_summary(ang_acc, digits=3),
            }
        exec_info["per_hand_wrist"] = per_hand_exec
    else:
        exec_info["per_hand_wrist"] = UNMEASURED

    out["dt_s"] = round(dt_mean, 6)
    out["seam_steps"] = sorted(seam_set)
    out["command_stream"] = cmd_info
    out["executed_qpos"] = exec_info
    return out


def _infer_region_from_body_or_geom(
    body_name: str,
    geom_name: str,
    region_map: Mapping[str, str],
) -> tuple[str, bool]:
    """Infer anonymized contact zone and whether the contact is distal pad vs proximal/medial link."""
    text = f"{body_name} {geom_name}".lower()
    is_distal = ("_dp" in text) or ("fingertip" in text) or ("_pad_" in text)
    for raw_k, anon_k in region_map.items():
        if raw_k.lower() in text:
            return anon_k, is_distal
    return "contact_zone_other", is_distal


def _summarize_trace_contacts(
    trace_rows: Sequence[Mapping[str, Any]],
    *,
    entity_map: Mapping[str, str],
    region_map: Mapping[str, str],
    hand_order: Sequence[str],
    sample_stride: int = 1,
) -> dict[str, Any]:
    """Summarize per-hand, per-entity, per-zone contact loads from raw trace observations."""
    if not trace_rows:
        return {"status": UNMEASURED}

    # Accumulators keyed by (side, entity_anon)
    pair_frames: dict[tuple[str, str], int] = {}
    pair_total_force: dict[tuple[str, str], float] = {}
    pair_zone_force: dict[tuple[str, str, str], list[float]] = {}
    pair_zone_distal: dict[tuple[str, str, str], float] = {}
    pair_zone_nondistal: dict[tuple[str, str, str], float] = {}
    pair_distal_force: dict[tuple[str, str], float] = {}
    pair_nondistal_force: dict[tuple[str, str], float] = {}
    hand_series: dict[str, list[tuple[float, float]]] = {str(s): [] for s in hand_order}
    known_art_zones = sorted(
        {
            str(v)
            for v in region_map.values()
            if str(v).startswith("contact_zone_") and str(v) != "contact_zone_base"
        }
    )

    n_sampled = 0
    for idx in range(0, len(trace_rows), max(1, sample_stride)):
        row = trace_rows[idx]
        obs = row.get("observation") if isinstance(row.get("observation"), Mapping) else row
        if not isinstance(obs, Mapping):
            continue
        n_sampled += 1
        t_ref = float(row.get("reference_time_s", obs.get("time_s", 0.0)))
        contacts = obs.get("contacts") or ()
        step_hand_force = {str(s): 0.0 for s in hand_order}
        seen_pair_step: set[tuple[str, str]] = set()
        step_zone_sum: dict[tuple[str, str, str], float] = {}

        for c in contacts:
            if not isinstance(c, Mapping):
                continue
            owners = c.get("owners") or ()
            if len(owners) != 2:
                continue
            fn = float(c.get("normal_force_n", 0.0) or 0.0)
            if not math.isfinite(fn) or fn <= 0.0:
                continue
            o0, o1 = str(owners[0]), str(owners[1])
            hand_idx: int | None = None
            ent_raw: str | None = None
            if o0 in hand_order and o1 not in hand_order:
                hand_idx, ent_raw = 0, o1
            elif o1 in hand_order and o0 not in hand_order:
                hand_idx, ent_raw = 1, o0
            else:
                continue

            side = str(owners[hand_idx])
            step_hand_force[side] = step_hand_force.get(side, 0.0) + fn
            if not ent_raw:
                continue
            ent_norm = ent_raw.removeprefix("object:")
            if ent_norm in ("environment", "world", "table", "worktop"):
                continue
            ent_anon = entity_map.get(ent_norm, entity_map.get(ent_raw, ent_norm))
            bodies = c.get("bodies") or ()
            geoms = c.get("geoms") or ()
            bname = str(bodies[hand_idx]) if hand_idx < len(bodies) else ""
            gname = str(geoms[hand_idx]) if hand_idx < len(geoms) else ""
            zone_anon, is_distal = _infer_region_from_body_or_geom(bname, gname, region_map)

            pk = (side, ent_anon)
            seen_pair_step.add(pk)
            pair_total_force[pk] = pair_total_force.get(pk, 0.0) + fn
            if is_distal:
                pair_distal_force[pk] = pair_distal_force.get(pk, 0.0) + fn
            else:
                pair_nondistal_force[pk] = pair_nondistal_force.get(pk, 0.0) + fn
            zk = (side, ent_anon, zone_anon)
            step_zone_sum[zk] = step_zone_sum.get(zk, 0.0) + fn
            if is_distal:
                pair_zone_distal[zk] = pair_zone_distal.get(zk, 0.0) + fn
            else:
                pair_zone_nondistal[zk] = pair_zone_nondistal.get(zk, 0.0) + fn

        for pk in seen_pair_step:
            pair_frames[pk] = pair_frames.get(pk, 0) + 1
        for zk, fsum in step_zone_sum.items():
            pair_zone_force.setdefault(zk, []).append(fsum)
        for s, tot in step_hand_force.items():
            hand_series.setdefault(s, []).append((t_ref, tot))

    if n_sampled == 0:
        return {"status": UNMEASURED}

    per_hand_entity: dict[str, Any] = {}
    for (side, ent_anon), total_f in sorted(pair_total_force.items()):
        active_n = pair_frames.get((side, ent_anon), 0)
        dist_f = pair_distal_force.get((side, ent_anon), 0.0)
        nondist_f = pair_nondistal_force.get((side, ent_anon), 0.0)
        zones: dict[str, Any] = {}
        for (zs, ze, zname), vals in sorted(pair_zone_force.items()):
            if zs == side and ze == ent_anon:
                arr = np.asarray(vals, dtype=np.float64)
                z_sum = float(np.sum(arr))
                zd_f = pair_zone_distal.get((zs, ze, zname), 0.0)
                znd_f = pair_zone_nondistal.get((zs, ze, zname), 0.0)
                zones[zname] = {
                    "force_share_pct": round(100.0 * z_sum / max(total_f, 1e-9), 2),
                    "active_frame_pct_of_pair": round(100.0 * arr.size / max(active_n, 1), 2),
                    "mean_force_n": round(float(np.mean(arr)), 3),
                    "peak_force_n": round(float(np.max(arr)), 3),
                    "distal_pad_share_pct": round(100.0 * zd_f / max(z_sum, 1e-9), 2),
                    "non_distal_link_share_pct": round(100.0 * znd_f / max(z_sum, 1e-9), 2),
                }
        zero_load_zones = [z for z in known_art_zones if z not in zones]
        pair_entry: dict[str, Any] = {
            "active_frame_pct": round(100.0 * active_n / n_sampled, 2),
            "mean_total_force_when_active_n": round(total_f / max(active_n, 1), 3),
            "distal_pad_force_share_pct": round(100.0 * dist_f / max(total_f, 1e-9), 2),
            "non_distal_link_force_share_pct": round(100.0 * nondist_f / max(total_f, 1e-9), 2),
            "zones": zones,
        }
        if known_art_zones:
            pair_entry["zero_load_articulated_zones"] = zero_load_zones
        per_hand_entity[f"{side}->{ent_anon}"] = pair_entry

    return {
        "status": "measured",
        "sampled_steps": n_sampled,
        "per_hand_entity": per_hand_entity,
        "_hand_force_series": hand_series,
    }


def _compute_post_commit_tail(
    *,
    commit_end_s: float,
    tail_rows: Sequence[Mapping[str, Any]] | None,
    precommit_hand_series: Mapping[str, Sequence[tuple[float, float]]],
    entity_map: Mapping[str, str],
    hand_order: Sequence[str],
    tail_object_pose_err: Mapping[str, Any] | None = None,
    frozen_task_end_s: float | None = None,
    uncovered_reference_s: float | None = None,
) -> dict[str, Any]:
    """Measure post-commit load stability and object error trend without hardcoded thresholds."""
    if not tail_rows:
        at_frozen_end = (
            frozen_task_end_s is not None
            and math.isfinite(float(frozen_task_end_s))
            and float(commit_end_s) >= float(frozen_task_end_s) - 1e-6
            and (uncovered_reference_s is None or float(uncovered_reference_s) <= 1e-6)
        )
        if at_frozen_end:
            return {
                "status": "not_applicable",
                "reason": "reached_frozen_task_end_no_post_end_contract",
                "commit_end_s": round(float(commit_end_s), 6),
                "frozen_task_end_s": round(float(frozen_task_end_s), 6),
            }
        return {"status": UNMEASURED}

    tail_times: list[float] = []
    tail_hand_forces: dict[str, list[float]] = {str(s): [] for s in hand_order}
    tail_obj_err_max_mm: dict[str, float] = {}
    tail_obj_err_max_deg: dict[str, float] = {}

    for row in tail_rows:
        obs = row.get("observation") if isinstance(row.get("observation"), Mapping) else row
        if not isinstance(obs, Mapping):
            continue
        t_ref = float(row.get("reference_time_s", obs.get("time_s", 0.0)))
        if t_ref <= commit_end_s + 1e-9:
            continue
        tail_times.append(t_ref)
        step_f = {str(s): 0.0 for s in hand_order}
        for c in obs.get("contacts") or ():
            if not isinstance(c, Mapping):
                continue
            owners = c.get("owners") or ()
            if len(owners) != 2:
                continue
            fn = float(c.get("normal_force_n", 0.0) or 0.0)
            if not math.isfinite(fn) or fn <= 0.0:
                continue
            o0, o1 = str(owners[0]), str(owners[1])
            if o0 in hand_order and o1 not in hand_order:
                step_f[o0] += fn
            elif o1 in hand_order and o0 not in hand_order:
                step_f[o1] += fn
        for s in hand_order:
            tail_hand_forces[str(s)].append(step_f[str(s)])

        objs = obs.get("objects") or {}
        if isinstance(objs, Mapping):
            for raw_eid, ostate in objs.items():
                if not isinstance(ostate, Mapping):
                    continue
                eid = entity_map.get(str(raw_eid), str(raw_eid))
                pe = _finite_or_unmeasured(ostate.get("position_error_m"))
                re = _finite_or_unmeasured(ostate.get("rotation_error_deg"))
                if isinstance(pe, float):
                    tail_obj_err_max_mm[eid] = max(tail_obj_err_max_mm.get(eid, 0.0), pe * 1000.0)
                if isinstance(re, float):
                    tail_obj_err_max_deg[eid] = max(tail_obj_err_max_deg.get(eid, 0.0), re)

    if not tail_times:
        return {"status": UNMEASURED}

    per_hand_trend: dict[str, Any] = {}
    for s in hand_order:
        sk = str(s)
        pre_vals = [f for t, f in precommit_hand_series.get(sk, ()) if t >= commit_end_s - 0.5]
        pre_mean = float(np.mean(pre_vals)) if pre_vals else None
        t_vals = np.asarray(tail_hand_forces.get(sk, ()), dtype=np.float64)
        if t_vals.size == 0:
            continue
        t_min = float(np.min(t_vals))
        t_end = float(t_vals[-1])
        t_mean = float(np.mean(t_vals))
        ratio: float | str = round(t_min / pre_mean, 4) if (pre_mean is not None and pre_mean > 0.1) else UNMEASURED
        per_hand_trend[sk] = {
            "precommit_0p5s_mean_force_n": round(pre_mean, 3) if pre_mean is not None else UNMEASURED,
            "tail_mean_force_n": round(t_mean, 3),
            "tail_min_force_n": round(t_min, 3),
            "tail_end_force_n": round(t_end, 3),
            "min_to_precommit_force_ratio": ratio,
        }

    obj_tail: dict[str, Any] = {}
    if tail_object_pose_err:
        obj_tail = {entity_map.get(str(k), str(k)): v for k, v in tail_object_pose_err.items()}
    else:
        for eid in sorted(set(tail_obj_err_max_mm) | set(tail_obj_err_max_deg)):
            obj_tail[eid] = {
                "max_pos_err_mm": round(tail_obj_err_max_mm.get(eid, 0.0), 2),
                "max_rot_err_deg": round(tail_obj_err_max_deg.get(eid, 0.0), 2),
            }

    return {
        "status": "measured",
        "commit_end_reference_s": round(commit_end_s, 4),
        "tail_end_reference_s": round(float(tail_times[-1]), 4),
        "tail_duration_s": round(float(tail_times[-1]) - commit_end_s, 4),
        "per_hand_load_trend": per_hand_trend,
        "tail_object_pose_errors": obj_tail if obj_tail else UNMEASURED,
    }


def extract_kinematic_and_contact_facts(
    *,
    transitions: Mapping[str, Any] | None = None,
    rollout: Mapping[str, Any] | None = None,
    retarget: Mapping[str, Any] | None = None,
    trace_rows: Sequence[Mapping[str, Any]] | None = None,
    tail_rows: Sequence[Mapping[str, Any]] | None = None,
    entity_ids: Sequence[str] = (),
    region_map: Mapping[str, str] | None = None,
    object_pose_errors: Mapping[str, Any] | None = None,
    tail_object_pose_errors: Mapping[str, Any] | None = None,
    contact_sample_stride: int = 5,
    reference_window_s: tuple[float, float] | None = None,
    frozen_task_end_s: float | None = None,
    uncovered_reference_s: float | None = None,
    seam_steps: Sequence[int] | None = None,
    hand_reference_provenance: Any | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Extract strictly objective, anonymized physical and kinematic telemetry.

    Returns `(facts_dict, raw_to_anon_entity_map)`.
    """
    raw_hand_order = transitions["hand_order"] if (transitions is not None and "hand_order" in transitions) else None
    hand_order = (
        tuple(str(x) for x in raw_hand_order)
        if raw_hand_order is not None and len(raw_hand_order) > 0
        else ("left", "right")
    )
    if not entity_ids and retarget is not None and "synced_entity_ids" in retarget:
        entity_ids = [str(x) for x in retarget["synced_entity_ids"]]
    entity_map = build_entity_anonymizer(entity_ids)
    rmap = dict(region_map or {})

    time_src = rollout if (rollout is not None and "reference_time_s" in rollout) else transitions
    time_s = (
        np.asarray(time_src["reference_time_s"], dtype=np.float64).reshape(-1)
        if (time_src is not None and "reference_time_s" in time_src)
        else np.zeros((0,), dtype=np.float64)
    )
    if time_s.size == 0 and transitions is not None and "time_s" in transitions:
        time_s = np.asarray(transitions["time_s"], dtype=np.float64).reshape(-1)
    act_src = rollout if (rollout is not None and "time_s" in rollout) else transitions
    actual_time_s = (
        np.asarray(act_src["time_s"], dtype=np.float64).reshape(-1)
        if (act_src is not None and "time_s" in act_src)
        else time_s
    )
    raw_jnames = None
    if retarget is not None and "joint_names" in retarget:
        raw_jnames = [str(x) for x in retarget["joint_names"]]
    elif transitions is not None and "joint_names" in transitions:
        raw_jnames = [str(x) for x in transitions["joint_names"]]

    q_actual = np.asarray(rollout["q_actual"], dtype=np.float64) if (rollout and "q_actual" in rollout) else None
    hand_pose = np.asarray(rollout["hand_pose"], dtype=np.float64) if (rollout and "hand_pose" in rollout) else None
    joint_cmd = np.asarray(transitions["joint_command_rad"], dtype=np.float64) if (transitions and "joint_command_rad" in transitions) else None
    wrist_cmd = np.asarray(transitions["wrist_command_world"], dtype=np.float64) if (transitions and "wrist_command_world" in transitions) else None

    if reference_window_s is not None:
        t0, t1 = float(reference_window_s[0]), float(reference_window_s[1])
    elif time_s.size:
        t0, t1 = float(time_s[0]), float(time_s[-1])
    else:
        t0, t1 = 0.0, 0.0

    # Wrist drift vs raw RGB video anchor (ONLY when optical 3D hand mocap GT exists; NEVER mislabel monocular/RGB-D hand guesses as ground truth!)
    from harness.pass1_loader import resolve_hand_reference_provenance

    prov_info = resolve_hand_reference_provenance(
        retarget=retarget,
        manifest=hand_reference_provenance if isinstance(hand_reference_provenance, (Mapping, str)) else None,
    )
    hand_3d_gt_available = bool(prov_info["hand_3d_gt_available"])

    wrist_drift: dict[str, Any] = {}
    stage3_vs_rgb: dict[str, Any] = {}
    if not hand_3d_gt_available:
        wrist_drift = {
            "status": "unmeasured_no_3d_hand_mocap_gt",
            "anchor_source": "panel0_real_rgb_2d_only",
            "hand_reference_provenance": str(prov_info["provenance"]),
            "note": (
                "No 3D optical motion-capture hand ground truth exists for this input; upstream 3D hand tracks "
                "are noisy monocular/RGB-D estimates rather than ground truth. Audit wrist posture, reach, "
                "contact placement, and withdrawal strictly from Panel 0 (Real RGB) vs Panel 1 (Candidate Sim) "
                "visual evidence and executed contact telemetry."
            ),
        }
    elif retarget is not None and "timestamps" in retarget:
        ref_t = np.asarray(retarget["timestamps"], dtype=np.float64).reshape(-1)
        # Prefer raw human video wrist pose as ground-truth anchor; fallback to wrist_synced / root_pose
        anchor_key = "root_pose_video" if "root_pose_video" in retarget else ("wrist_synced" if "wrist_synced" in retarget else "root_pose")
        ref_poses_raw = np.asarray(retarget[anchor_key], dtype=np.float64)
        stage3_poses = np.asarray(retarget["root_pose"], dtype=np.float64) if "root_pose" in retarget else None

        if hand_pose is not None and time_s.size >= 2 and ref_t.size >= 2:
            for hi, side in enumerate(hand_order):
                if hi >= hand_pose.shape[1] or hi >= ref_poses_raw.shape[1]:
                    continue
                interp_ref = _interp_se3_trajectory(ref_t, ref_poses_raw[:, hi], time_s)
                wrist_drift[side] = {
                    "anchor_source": "raw_rgb_video" if anchor_key == "root_pose_video" else "synced_reference",
                    **_compute_wrist_drift_metrics(hand_pose[:, hi], interp_ref, time_s),
                }
                if stage3_poses is not None and anchor_key == "root_pose_video":
                    mask = (ref_t >= t0 - 1e-6) & (ref_t <= t1 + 1e-6)
                    if int(np.sum(mask)) >= 2:
                        stage3_vs_rgb[side] = _compute_wrist_drift_metrics(
                            stage3_poses[mask, hi],
                            ref_poses_raw[mask, hi],
                            ref_t[mask],
                        )
    if not wrist_drift:
        wrist_drift = {"status": UNMEASURED}

    smoothness = _compute_dual_smoothness(
        time_s=time_s,
        actual_time_s=actual_time_s,
        q_actual=q_actual,
        hand_pose=hand_pose,
        joint_cmd=joint_cmd,
        wrist_cmd=wrist_cmd,
        hand_order=hand_order,
        joint_names=raw_jnames,
        seam_steps=seam_steps,
    )

    # Contact summary from trace rows
    raw_contact_summary = _summarize_trace_contacts(
        trace_rows or (),
        entity_map=entity_map,
        region_map=rmap,
        hand_order=hand_order,
        sample_stride=contact_sample_stride,
    )
    hand_series = raw_contact_summary.pop("_hand_force_series", {})

    # Object tracking errors (from explicit precomputed raw stats or trace observations)
    anon_obj_errs: dict[str, Any] | str
    if object_pose_errors:
        anon_obj_errs = {
            entity_map.get(str(k), str(k)): v
            for k, v in object_pose_errors.items()
        }
    elif trace_rows:
        per_ent_pe: dict[str, list[float]] = {}
        per_ent_re: dict[str, list[float]] = {}
        for idx in range(0, len(trace_rows), max(1, contact_sample_stride)):
            obs = trace_rows[idx].get("observation") if isinstance(trace_rows[idx].get("observation"), Mapping) else trace_rows[idx]
            objs = obs.get("objects") if isinstance(obs, Mapping) else None
            if not isinstance(objs, Mapping):
                continue
            for raw_eid, ostate in objs.items():
                if not isinstance(ostate, Mapping):
                    continue
                eanon = entity_map.get(str(raw_eid), str(raw_eid))
                pe = _finite_or_unmeasured(ostate.get("position_error_m"))
                re = _finite_or_unmeasured(ostate.get("rotation_error_deg"))
                if isinstance(pe, float):
                    per_ent_pe.setdefault(eanon, []).append(pe * 1000.0)
                if isinstance(re, float):
                    per_ent_re.setdefault(eanon, []).append(re)
        if per_ent_pe or per_ent_re:
            anon_obj_errs = {}
            for eid in sorted(set(per_ent_pe) | set(per_ent_re)):
                pe_arr = np.asarray(per_ent_pe.get(eid, ()), dtype=np.float64)
                re_arr = np.asarray(per_ent_re.get(eid, ()), dtype=np.float64)
                anon_obj_errs[eid] = {
                    "pos_err_mm": _stats_summary(pe_arr, digits=2),
                    "rot_err_deg": _stats_summary(re_arr, digits=2),
                }
        else:
            anon_obj_errs = UNMEASURED
    else:
        anon_obj_errs = UNMEASURED

    post_commit_tail = _compute_post_commit_tail(
        commit_end_s=t1,
        tail_rows=tail_rows,
        precommit_hand_series=hand_series,
        entity_map=entity_map,
        hand_order=hand_order,
        tail_object_pose_err=tail_object_pose_errors,
        frozen_task_end_s=frozen_task_end_s,
        uncovered_reference_s=uncovered_reference_s,
    )

    facts: dict[str, Any] = {
        "window_s": [round(t0, 4), round(t1, 4)],
        "windowed_wrist_kinematics": wrist_drift,
        "upstream_stage3_vs_raw_rgb": stage3_vs_rgb if stage3_vs_rgb else UNMEASURED,
        "smoothness_dual_caliber": smoothness,
        "contact_load_distribution": raw_contact_summary,
        "object_tracking_errors": anon_obj_errs,
        "post_commit_tail": post_commit_tail,
    }
    return facts, entity_map


def _detect_active_roi_boxes(
    panel_1: Image.Image,
    panel_2: Image.Image,
    *,
    crop_w: int = 160,
    crop_h: int = 120,
    max_rois: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Find up to `max_rois` spatial bounding boxes around active hands/manipulated regions."""
    w, h = panel_2.size
    cw = min(crop_w, w)
    ch = min(crop_h, h)

    # Compare dark-gray/foreground robot & object regions across left and right workspace halves
    arr2 = np.asarray(panel_2, dtype=np.float32)
    arr1 = np.asarray(panel_1, dtype=np.float32)
    # Background floor/table in MuJoCo render has nearly uniform mid-olive/black; look for contrast/edges
    gx = np.abs(np.diff(arr2.mean(axis=-1), axis=1, prepend=arr2[:, :1].mean(axis=-1)))
    gy = np.abs(np.diff(arr2.mean(axis=-1), axis=0, prepend=arr2[:1, :].mean(axis=-1)))
    sal = gx + gy + 0.5 * np.mean(np.abs(arr2 - arr1), axis=-1)

    boxes: list[tuple[int, int, int, int]] = []
    half_splits = [(0, w // 2), (w // 2, w)] if max_rois >= 2 else [(0, w)]
    for x_start, x_end in half_splits:
        sub = sal[:, x_start:x_end]
        if sub.size == 0 or float(np.max(sub)) <= 1e-3:
            cx, cy = (x_start + x_end) // 2, h // 2
        else:
            # Weighted centroid of top-salience pixels
            thresh = float(np.percentile(sub, 92.0))
            ys, xs = np.where(sub >= thresh)
            if ys.size == 0:
                cx, cy = (x_start + x_end) // 2, h // 2
            else:
                cx = x_start + int(np.median(xs))
                cy = int(np.median(ys))
        x0 = max(0, min(w - cw, cx - cw // 2))
        y0 = max(0, min(h - ch, cy - ch // 2))
        boxes.append((x0, y0, x0 + cw, y0 + ch))
    return boxes[:max_rois]


def _select_triptych_sample_times(
    t0: float,
    t1: float,
    *,
    num_samples: int = 6,
    event_times_s: Sequence[float] = (),
) -> list[float]:
    if t1 <= t0 + 1e-6:
        return [t0]
    base = np.linspace(t0, t1, max(2, num_samples)).tolist()
    merged = sorted({round(min(t1, max(t0, float(t))), 3) for t in [*base, *event_times_s]})
    if len(merged) <= num_samples:
        return merged
    idxs = np.linspace(0, len(merged) - 1, num_samples, dtype=int)
    return [merged[int(i)] for i in idxs]


def _map_ref_time_to_triptych_frame(
    ts_ref: float,
    *,
    t0: float,
    t1: float,
    fps: float,
    n_frames: int,
    reference_to_actual_time_map: tuple[Sequence[float], Sequence[float]] | None = None,
    actual_window_s: tuple[float, float] | None = None,
) -> int:
    """Map target ``reference_time_s`` to exact ``REVIEW_TRIPTYCH.mp4`` frame position along ``actual_time_s``."""
    fps_val = float(fps) if (isinstance(fps, (int, float)) and math.isfinite(float(fps)) and float(fps) > 0.0) else 30.0
    if not (isinstance(ts_ref, (int, float)) and math.isfinite(float(ts_ref))):
        return 0
    ts_f = float(ts_ref)
    t0_f = float(t0) if math.isfinite(float(t0)) else 0.0
    t1_f = float(t1) if math.isfinite(float(t1)) else t0_f

    t_act: float | None = None
    act_origin = 0.0
    act_end: float | None = None

    if reference_to_actual_time_map is not None:
        raw_ref, raw_act = reference_to_actual_time_map
        ref_arr = np.asarray(raw_ref, dtype=np.float64).reshape(-1)
        act_arr = np.asarray(raw_act, dtype=np.float64).reshape(-1)
        if (
            ref_arr.size >= 2
            and ref_arr.size == act_arr.size
            and bool(np.all(np.isfinite(ref_arr)))
            and bool(np.all(np.isfinite(act_arr)))
            and bool(np.all(np.diff(ref_arr) >= -1e-9))
            and bool(np.all(np.diff(act_arr) >= -1e-9))
        ):
            act_origin = float(act_arr[0])
            act_end = float(act_arr[-1])
            if ts_f <= float(ref_arr[0]) + 1e-9:
                t_act = float(act_arr[0])
            elif ts_f >= float(ref_arr[-1]) - 1e-9:
                t_act = float(act_arr[-1])
            else:
                # Collapse constant-reference plateaus cleanly (first at start, last at end, midpoint in interior)
                uniq_ref: list[float] = []
                uniq_act: list[float] = []
                start_k = 0
                n_pts = int(ref_arr.size)
                while start_k < n_pts:
                    end_k = start_k
                    while end_k + 1 < n_pts and abs(float(ref_arr[end_k + 1]) - float(ref_arr[start_k])) <= 1e-9:
                        end_k += 1
                    uniq_ref.append(float(ref_arr[start_k]))
                    if start_k == 0:
                        uniq_act.append(float(act_arr[start_k]))
                    elif end_k == n_pts - 1:
                        uniq_act.append(float(act_arr[end_k]))
                    else:
                        uniq_act.append(0.5 * (float(act_arr[start_k]) + float(act_arr[end_k])))
                    start_k = end_k + 1
                if len(uniq_ref) >= 2:
                    t_act = float(np.interp(ts_f, np.asarray(uniq_ref, dtype=np.float64), np.asarray(uniq_act, dtype=np.float64)))
                else:
                    t_act = float(act_arr[0])

    if t_act is None and actual_window_s is not None:
        a0, a1 = float(actual_window_s[0]), float(actual_window_s[1])
        if math.isfinite(a0) and math.isfinite(a1) and a1 > a0 + 1e-9 and t1_f > t0_f + 1e-9:
            alpha = min(1.0, max(0.0, (ts_f - t0_f) / (t1_f - t0_f)))
            t_act = a0 + alpha * (a1 - a0)
            act_origin = a0
            act_end = a1

    if t_act is not None:
        # Match review_triptych.py exact frame grid:
        # Full videos always start at 0.0 (duration ~= act_end); cropped sub-window videos start at act_origin.
        if n_frames > 0 and act_end is not None and act_end > 1e-9:
            full_from_zero = (
                act_origin > 0.5 / fps_val
                and n_frames > 1
                and ((n_frames - 1) / fps_val) >= (act_end - 0.5 / fps_val)
            )
            grid_origin = 0.0 if full_from_zero else act_origin
            rel_end = max(0.0, act_end - grid_origin)
            if rel_end > 1e-9:
                grid = np.array([min(rel_end, i / fps_val) for i in range(n_frames)], dtype=np.float64)
                grid[-1] = rel_end
                return int(np.argmin(np.abs(grid - (t_act - grid_origin))))
        fidx = int(round((t_act - act_origin) * fps_val))
    else:
        fidx = int(round((ts_f - t0_f) * fps_val)) if t0_f > 0.0 and (n_frames / fps_val) < (t1_f - 0.5) else int(round(ts_f * fps_val))
    if n_frames > 0:
        return max(0, min(n_frames - 1, fidx))
    return max(0, fidx)


def build_composite_triptych_images(
    *,
    output_dir: str | Path,
    anonymous_id: str,
    triptych_video_path: str | Path | None = None,
    triptych_frames: Sequence[Mapping[str, Any]] | None = None,
    reference_window_s: tuple[float, float] = (0.0, 1.0),
    reference_to_actual_time_map: tuple[Sequence[float], Sequence[float]] | None = None,
    actual_window_s: tuple[float, float] | None = None,
    num_samples: int = 4,
    frames_per_sheet: int = 2,
    event_times_s: Sequence[float] = (),
    header_height_px: int = 66,
    include_staged_panel: bool = True,
) -> list[str]:
    """Build blinded, event-aligned comparison sheets with 2x zoomed active ROI crops.

    Strips original video headers (which may carry raw object/run labels) and draws clean
    anonymized panel bars:
    - ``include_staged_panel=True`` (3D mocap GT): ``Panel 0: Real RGB | Panel 1: Stage 3 Ref | Panel 2: Candidate Sim``
    - ``include_staged_panel=False`` (weak visual prior): ``Panel 0: Real RGB | Panel 1: Candidate Sim``
    """
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    t0, t1 = float(reference_window_s[0]), float(reference_window_s[1])
    target_ts = _select_triptych_sample_times(t0, t1, num_samples=num_samples, event_times_s=event_times_s)

    extracted: list[dict[str, Any]] = []
    if triptych_frames:
        for item in triptych_frames:
            img = item.get("image")
            if img is None and item.get("path"):
                img = Image.open(str(item["path"])).convert("RGB")
            if img is not None:
                extracted.append({
                    "t_s": float(item.get("t_s", t0)),
                    "image": img.convert("RGB"),
                })
    elif triptych_video_path is not None and Path(triptych_video_path).is_file():
        import cv2  # lazy import so non-video tests run in environments without cv2

        cap = cv2.VideoCapture(str(triptych_video_path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if fps <= 0.0:
                fps = 30.0
            for ts in target_ts:
                fidx = _map_ref_time_to_triptych_frame(
                    ts,
                    t0=t0,
                    t1=t1,
                    fps=fps,
                    n_frames=n_frames,
                    reference_to_actual_time_map=reference_to_actual_time_map,
                    actual_window_s=actual_window_s,
                )
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                extracted.append({"t_s": ts, "image": Image.fromarray(rgb)})
        finally:
            cap.release()

    if not extracted:
        return []

    font = ImageFont.load_default()
    rows: list[Image.Image] = []
    for item in extracted:
        full_img: Image.Image = item["image"]
        w, h = full_img.size
        crop_top = min(header_height_px, max(0, h // 4)) if h > 220 else 0
        body = full_img.crop((0, crop_top, w, h))
        bw, bh = body.size
        pw = bw // 3
        p0 = body.crop((0, 0, pw, bh))
        p1 = body.crop((pw, 0, 2 * pw, bh))
        p2 = body.crop((2 * pw, 0, 3 * pw, bh))

        roi_boxes = _detect_active_roi_boxes(
            p1 if include_staged_panel else p2,
            p2,
            crop_w=max(120, pw // 2),
            crop_h=max(90, (bh * 2) // 3),
            max_rois=2,
        )
        t_val = float(item["t_s"])
        if include_staged_panel:
            panels_spec = (
                (f"t={t_val:.2f}s | Panel 0: Real RGB (Anchor)", p0),
                ("Panel 1: Stage 3 Ref (May Have Artifacts)", p1),
                ("Panel 2: Candidate Sim", p2),
            )
        else:
            panels_spec = (
                (f"t={t_val:.2f}s | Panel 0: Real RGB (Anchor)", p0),
                ("Panel 1: Candidate Sim", p2),
            )
        n_cols = len(panels_spec)
        roi_h = bh // 2
        row_h = 22 + bh + 18 + roi_h
        row_img = Image.new("RGB", (n_cols * pw, row_h), (16, 18, 24))
        draw = ImageDraw.Draw(row_img)

        for ci, (lbl, tile) in enumerate(panels_spec):
            x0 = ci * pw
            draw.rectangle([x0, 0, x0 + pw - 1, 21], fill=(28, 32, 42))
            draw.text((x0 + 6, 4), lbl, fill=(232, 236, 244), font=font)
            row_img.paste(tile, (x0, 22))
            # Draw subtle ROI indicator boxes on full panel + paste 2x zoomed crops side-by-side below
            half_w = pw // 2
            y_roi_bar = 22 + bh
            draw.rectangle([x0, y_roi_bar, x0 + pw - 1, y_roi_bar + 17], fill=(24, 28, 36))
            draw.text((x0 + 6, y_roi_bar + 3), "Zoomed Active ROI (L / R regions)", fill=(180, 210, 245), font=font)
            for ri, box in enumerate(roi_boxes):
                zoomed = tile.crop(box).resize((half_w if ri == 0 else (pw - half_w), roi_h), Image.Resampling.BILINEAR)
                row_img.paste(zoomed, (x0 + (0 if ri == 0 else half_w), y_roi_bar + 18))
                draw.rectangle(
                    [x0 + box[0], 22 + box[1], x0 + box[2], 22 + box[3]],
                    outline=(255, 200, 80) if ri == 0 else (90, 220, 255),
                    width=1,
                )
        rows.append(row_img)

    out_paths: list[str] = []
    stride = max(1, frames_per_sheet)
    for sheet_idx, start in enumerate(range(0, len(rows), stride)):
        chunk = rows[start : start + stride]
        sheet_w = max(r.width for r in chunk)
        sheet_h = sum(r.height for r in chunk) + max(0, len(chunk) - 1) * 8
        sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 12, 16))
        y_cur = 0
        for r in chunk:
            sheet.paste(r, (0, y_cur))
            y_cur += r.height + 8
        p = out_p / f"{anonymous_id}_sheet_{sheet_idx + 1:02d}.png"
        sheet.save(p, format="PNG", compress_level=3)
        out_paths.append(str(p))
    return out_paths


def sanitize_blind_mapping(obj: Any) -> Any:
    """Recursively strip forbidden leakage keys from telemetry dictionaries."""
    if isinstance(obj, Mapping):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if ks.lower() in _FORBIDDEN_DROP_KEYS:
                continue
            clean[ks] = sanitize_blind_mapping(v)
        return clean
    if isinstance(obj, (list, tuple)):
        return [sanitize_blind_mapping(x) for x in obj]
    return obj


def load_verified_closeup_manifest(
    out_dir: str | Path,
    *,
    expected_include_staged_panel: bool | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Load and cryptographically verify pre-rendered native-res ROI close-ups under ``out_dir/blind_closeups``.

    P0-4 fail-closed invariants:
    - Rejects non-list / `str` / `bytes` payloads, unsafe filenames, and symlinks.
    - Requires a valid 64-hex SHA-256 on EVERY image and verifies disk bytes match.
    - Recomputes and verifies `evidence_digest` and `image_sha256` membership on EVERY provenance row.
    - When ``expected_include_staged_panel`` is specified, rejects stale manifests whose panel mode disagrees.
    """
    import re
    from core.review.closeup_roi import verify_closeup_provenance_record

    out_root = Path(out_dir).resolve()
    raw_cu_dir = out_root / "blind_closeups"
    if raw_cu_dir.is_symlink():
        raise ValueError(f"Symlink prohibited for close-up directory: {raw_cu_dir}")
    if not raw_cu_dir.is_dir():
        return [], []
    cu_dir = raw_cu_dir.resolve()
    if not cu_dir.is_relative_to(out_root):
        raise ValueError(f"Close-up directory escapes out_dir: {cu_dir}")
    manifest_p = cu_dir / "BLIND_CLOSEUP_MANIFEST.json"
    if manifest_p.is_symlink():
        raise ValueError(f"Symlink prohibited for close-up manifest: {manifest_p}")
    if not manifest_p.is_file():
        return [], []
    doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"Invalid close-up manifest format: {manifest_p}")
    if expected_include_staged_panel is not None:
        manifest_staged = bool(doc.get("include_staged_panel", True))
        if manifest_staged != bool(expected_include_staged_panel):
            return [], []
    images_meta = doc.get("images")
    if not isinstance(images_meta, list):
        raise ValueError(f"Invalid images list in close-up manifest: {manifest_p}")

    safe_name_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    hex64_re = re.compile(r"^[0-9a-f]{64}$")

    verified_paths: list[str] = []
    verified_shas: set[str] = set()
    for item in images_meta:
        if not isinstance(item, Mapping):
            raise ValueError(f"Invalid image entry in close-up manifest: {item!r}")
        rel = str(item.get("rel_path") or "").strip()
        exp_sha = str(item.get("sha256") or "").strip().lower()
        if not safe_name_re.match(rel) or rel in (".", ".."):
            raise ValueError(f"Unsafe close-up image rel_path in manifest: {rel!r}")
        if not hex64_re.match(exp_sha):
            raise ValueError(f"Missing or malformed 64-hex sha256 for close-up image {rel!r}")
        raw_p = cu_dir / rel
        if raw_p.is_symlink():
            raise ValueError(f"Symlink prohibited for close-up image: {raw_p}")
        img_p = raw_p.resolve()
        if not img_p.is_relative_to(cu_dir) or not img_p.is_file():
            raise FileNotFoundError(f"Referenced close-up image missing: {img_p}")
        actual_sha = hashlib.sha256(img_p.read_bytes()).hexdigest().lower()
        if actual_sha != exp_sha:
            raise ValueError(f"Close-up image SHA-256 mismatch for {rel}: {actual_sha} != {exp_sha}")
        verified_paths.append(str(img_p))
        verified_shas.add(actual_sha)

    raw_rows = doc.get("provenance")
    if raw_rows is None:
        raw_rows = []
    if not isinstance(raw_rows, list):
        raise ValueError(f"Invalid provenance list in close-up manifest: {manifest_p}")
    clean_rows: list[dict[str, Any]] = []
    for r in raw_rows:
        if not isinstance(r, Mapping):
            raise ValueError(f"Invalid provenance row in close-up manifest: {r!r}")
        if not verify_closeup_provenance_record(r):
            raise ValueError("Close-up provenance evidence_digest mismatch (tampered or corrupt record)")
        r_sha = str(r.get("image_sha256") or "").strip().lower()
        if not hex64_re.match(r_sha) or r_sha not in verified_shas:
            raise ValueError(f"Close-up provenance image_sha256 {r_sha!r} does not match any verified image")
        clean_rows.append(sanitize_blind_mapping(dict(r)))
    return verified_paths, clean_rows


def build_blind_bundle(
    *,
    anonymous_id: str | None = None,
    reference_window_s: tuple[float, float],
    composite_triptych_images: Sequence[str],
    kinematic_and_contact_facts: Mapping[str, Any],
    embodiment_proportions: Mapping[str, Any],
) -> VerificationBundle:
    """Construct and strictly validate a blinded VerificationBundle."""
    aid = anonymous_id or make_anonymous_id()
    bundle = VerificationBundle(
        anonymous_id=str(aid),
        reference_window_s=(float(reference_window_s[0]), float(reference_window_s[1])),
        composite_triptych_images=tuple(str(p) for p in composite_triptych_images),
        kinematic_and_contact_facts=sanitize_blind_mapping(dict(kinematic_and_contact_facts)),
        embodiment_proportions=sanitize_blind_mapping(dict(embodiment_proportions)),
    )
    return validate_blind_bundle(bundle)


__all__ = [
    "build_blind_bundle",
    "build_composite_triptych_images",
    "build_entity_anonymizer",
    "build_region_anonymizer",
    "compute_embodiment_proportions",
    "extract_kinematic_and_contact_facts",
    "load_verified_closeup_manifest",
    "make_anonymous_id",
    "sanitize_blind_mapping",
]
