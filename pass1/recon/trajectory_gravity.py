"""Read-only first-principles trajectory Newtonian audit (Laws 1 & 2) for Stage-F verification (SSOT).

Enforces both Newtonian rigid-body laws across the entire trajectory (not just ``t=0``):
  - **Law 2 (Gravity / Anti-Levitation)**: Every unsupported free rigid body at every frame must either
    have at least one genuinely finite valid human hand within monocular reach
    (``policy.scene_verifier_unheld_hand_clearance_m``, respecting ``policy.scene_verifier_hand_dropout_grace_s``),
    OR follow genuine Newtonian free-fall (``z_CoM''(t) = -g``), verified via SSOT
    ``support_graph.evaluate_ballistic_phase_residual`` against ``phys.stationary_position_tolerance_m``.
  - **Law 1 (Zero-Force Static Inertia / Unforced Rest Stability)**: Once an unheld rigid body settles to
    rest on a stationary grounded support (for ``>= phys.initial_settle_sustain_s`` within
    ``phys.stationary_position_tolerance_m`` & ``phys.stationary_rotation_tolerance_rad``) with NO hand and
    NO moving neighboring body within contact proximity (and no active articulated child joint motion), it
    cannot subsequently drift beyond ``phys.object_translation_bound_m`` or ``phys.object_rotation_bound_rad``
    (e.g., partial-occlusion pose corruption or tapered edit drift inside a closed container).

Strictly read-only; NEVER mutates input state.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from core.frozen.phase_interactions import REHEARSAL_SUPPORT_UPWARD_Z_MIN
from pass1.frontend.mocap_frontend import (
    _build_object_surface_index,
    _debounce_bool_1d,
    _query_closest_to_surface,
)
from pass1.frontend.support_graph import (
    DEFAULT_INITIAL_SUPPORT_CLEARANCE_M,
    DEFAULT_SUPPORT_CLEARANCE_M,
    evaluate_ballistic_phase_residual,
    precompute_support_geometry,
)
from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    PhysicsGateParams,
    ReconPolicyConfig,
)
from pass1.recon.articulated_rgb import compute_part_world_poses_from_spec
from pass1.scene_adapter.collision_fidelity import load_obj_mesh


def _rot_geodesic_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = float(np.trace(np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)))
    return float(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))


def _aabb_min_dist_3d(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray) -> float:
    gap = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    return float(np.linalg.norm(gap))


def _body_instantaneous_moving_mask(
    poses: np.ndarray,
    valid: np.ndarray,
    ts: np.ndarray,
    *,
    lin_speed_tol_m_s: float,
    ang_speed_tol_rad_s: float,
) -> np.ndarray:
    """True at frames where body ``poses`` moves faster than DEPLOYMENT settle speed tolerances."""
    n = len(ts)
    moving = np.zeros(n, dtype=bool)
    for ti in range(n - 1):
        if not (bool(valid[ti]) and bool(valid[ti + 1])):
            continue
        dt = max(float(ts[ti + 1] - ts[ti]), 1e-6)
        lin_v = float(np.linalg.norm(poses[ti + 1, :3, 3] - poses[ti, :3, 3])) / dt
        ang_v = _rot_geodesic_rad(poses[ti, :3, :3], poses[ti + 1, :3, :3]) / dt
        if lin_v > lin_speed_tol_m_s or ang_v > ang_speed_tol_rad_s:
            moving[ti] = True
            moving[ti + 1] = True
    return moving


def _child_joint_moving_mask(
    child_entries: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], np.ndarray, np.ndarray, np.ndarray | None]],
    ts: np.ndarray,
    *,
    lin_speed_tol_m_s: float,
    ang_speed_tol_rad_s: float,
) -> np.ndarray:
    n = len(ts)
    moving = np.zeros(n, dtype=bool)
    for pspec, _sidx, _lo, _hi, q_col in child_entries:
        if q_col is None or len(q_col) != n:
            continue
        jtype = str(((pspec.get("mechanism") or {}).get("joint_type")) or "hinge").strip().lower()
        tol = lin_speed_tol_m_s if jtype == "slide" else ang_speed_tol_rad_s
        for ti in range(n - 1):
            q0, q1 = float(q_col[ti]), float(q_col[ti + 1])
            if not (math.isfinite(q0) and math.isfinite(q1)):
                continue
            dt = max(float(ts[ti + 1] - ts[ti]), 1e-6)
            if abs(q1 - q0) / dt > tol:
                moving[ti] = True
                moving[ti + 1] = True
    return moving


def _find_rest_medoid_frame(poses: np.ndarray, idxs: Sequence[int]) -> int:
    """Return the observed frame index inside ``idxs`` closest to the componentwise median position."""
    pts = poses[list(idxs), :3, 3]
    med_p = np.median(pts, axis=0)
    best_pos = int(np.argmin(np.linalg.norm(pts - med_p[None, :], axis=-1)))
    return int(idxs[best_pos])


def _audit_unforced_rest_drift_for_object(
    *,
    oi: int,
    oid: str,
    n_frames: int,
    ts: np.ndarray,
    T_oi: np.ndarray,
    unheld_oi: np.ndarray,
    min_hd_oi: np.ndarray,
    grounded_oi: np.ndarray,
    body_valid_tm: np.ndarray,
    poses_all_mt: np.ndarray,
    owner_oi_by_body: Sequence[int],
    pair_contact: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    body_moving_tm: np.ndarray,
    child_moving_oi: np.ndarray,
    support_clearance_m: float,
    phys: PhysicsGateParams,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Enforce Newton's 1st Law on contiguous unheld, un-pushed, grounded rest spans for one object.

    Returns ``(rest_drift_violations, stationary_plateaus)`` where ``stationary_plateaus`` lists every
    non-drifting stationary rest plateau (``rest_start >= 0``) so ``verify_pure_object_scene`` can audit
    native MuJoCo passive equilibrium on every plateau not already settled by ``t0_settle``.
    """
    n_total = poses_all_mt.shape[0]
    stat_pos_tol = float(phys.stationary_position_tolerance_m)
    stat_rot_tol = float(phys.stationary_rotation_tolerance_rad)
    sustain_s = max(0.0, float(phys.initial_settle_sustain_s))
    pos_bound_m = float(phys.object_translation_bound_m)
    rot_bound_rad = float(phys.object_rotation_bound_rad)

    # Mark frames free of hand contact, moving-neighbor contact, and active articulated child motion
    unforced = unheld_oi & body_valid_tm[:, oi] & (~child_moving_oi)
    for ti in range(n_frames):
        if not bool(unforced[ti]):
            continue
        lo_i = aabb_min[ti, oi]
        hi_i = aabb_max[ti, oi]
        for bk in range(n_total):
            if owner_oi_by_body[bk] == oi or not bool(body_valid_tm[ti, bk]):
                continue
            if not bool(body_moving_tm[ti, bk]):
                continue
            near = (
                bool(pair_contact[ti, oi, bk])
                or bool(pair_contact[ti, bk, oi])
                or _aabb_min_dist_3d(lo_i, hi_i, aabb_min[ti, bk], aabb_max[ti, bk]) <= support_clearance_m
            )
            if near:
                unforced[ti] = False
                break

    # Partition into contiguous unforced spans
    raw_spans: list[tuple[int, int]] = []
    idx = 0
    while idx < n_frames:
        if not bool(unforced[idx]):
            idx += 1
            continue
        j = idx + 1
        while j < n_frames and bool(unforced[j]):
            j += 1
        if (j - idx) >= 3:
            raw_spans.append((idx, j - 1))
        idx = j

    # Exclude slow-creeping neighbor carries (neighbor moves > stationary tol across contact frames in span)
    clean_spans: list[tuple[int, int]] = []
    for u0, u1 in raw_spans:
        span_ok = np.ones(u1 - u0 + 1, dtype=bool)
        for bk in range(n_total):
            if owner_oi_by_body[bk] == oi:
                continue
            contact_ts: list[int] = []
            for ti in range(u0, u1 + 1):
                if not bool(body_valid_tm[ti, bk]):
                    continue
                if (
                    bool(pair_contact[ti, oi, bk])
                    or bool(pair_contact[ti, bk, oi])
                    or _aabb_min_dist_3d(aabb_min[ti, oi], aabb_max[ti, oi], aabb_min[ti, bk], aabb_max[ti, bk])
                    <= support_clearance_m
                ):
                    contact_ts.append(ti)
            if len(contact_ts) >= 2:
                p_bk = poses_all_mt[bk, contact_ts, :3, 3]
                med_bk = np.median(p_bk, axis=0)
                bk_disp = float(np.max(np.linalg.norm(p_bk - med_bk[None, :], axis=-1)))
                bk_r0 = poses_all_mt[bk, contact_ts[0], :3, :3]
                bk_rot = max(_rot_geodesic_rad(poses_all_mt[bk, t, :3, :3], bk_r0) for t in contact_ts)
                if bk_disp > stat_pos_tol or bk_rot > stat_rot_tol:
                    for t in contact_ts:
                        span_ok[t - u0] = False
        k = 0
        m_len = len(span_ok)
        while k < m_len:
            if not bool(span_ok[k]):
                k += 1
                continue
            k2 = k + 1
            while k2 < m_len and bool(span_ok[k2]):
                k2 += 1
            if (k2 - k) >= 3:
                clean_spans.append((u0 + k, u0 + k2 - 1))
            k = k2

    out: list[dict[str, Any]] = []
    plateaus: list[dict[str, Any]] = []
    for u0, u1 in clean_spans:
        # Trim trailing sustain_s ONLY when u1 < n_frames - 1 is immediately followed by an external contact
        # (absorbs 1-3 frame monocular hand-vs-object depth synchronization lag right at pickup onset).
        eval_end = u1
        if u1 < n_frames - 1 and sustain_s > 0.0:
            cutoff_t = float(ts[u1]) - sustain_s
            while eval_end > u0 and float(ts[eval_end]) > cutoff_t + 1e-9:
                eval_end -= 1
        if (eval_end - u0 + 1) < 3:
            continue

        # Locate the earliest grounded settled rest window (>= 3 frames & >= sustain_s) satisfying ALL THREE
        # DEPLOYMENT stationary/settle invariants:
        #   1. Within stationary_position_tolerance_m & stationary_rotation_tolerance_rad of medoid,
        #   2. Full pairwise diameter <= stationary tolerances (prevents 2x-diameter steady sliding),
        #   3. Net endpoint speed <= initial_settle_linear_speed_tol_m_s & initial_settle_angular_speed_tol_rad_s
        #      (rejects constant-velocity sliding while tolerating zero-mean 30Hz monocular frame jitter!).
        lin_speed_tol = float(phys.initial_settle_linear_speed_tol_m_s)
        ang_speed_tol = float(phys.initial_settle_angular_speed_tol_rad_s)
        rest_start: int | None = None
        plat_end: int | None = None
        for r0 in range(u0, eval_end - 1):
            if not bool(grounded_oi[r0]):
                continue
            # Minimal r1 satisfying >= 3 frames and >= sustain_s
            r1 = r0 + 2
            while r1 <= eval_end and (float(ts[r1] - ts[r0]) < sustain_s - 1e-9):
                r1 += 1
            if r1 > eval_end:
                break
            if not bool(np.all(grounded_oi[r0 : r1 + 1])):
                continue
            dt_win = max(float(ts[r1] - ts[r0]), 1e-6)
            net_lin_v = float(np.linalg.norm(T_oi[r1, :3, 3] - T_oi[r0, :3, 3])) / dt_win
            if net_lin_v > lin_speed_tol:
                continue
            net_ang_v = _rot_geodesic_rad(T_oi[r0, :3, :3], T_oi[r1, :3, :3]) / dt_win
            if net_ang_v > ang_speed_tol:
                continue
            win_idxs = list(range(r0, r1 + 1))
            pts_win = T_oi[r0 : r1 + 1, :3, 3]
            pair_dists = np.linalg.norm(pts_win[:, None, :] - pts_win[None, :, :], axis=-1)
            if float(np.max(pair_dists)) > stat_pos_tol:
                continue
            med_f = _find_rest_medoid_frame(T_oi, win_idxs)
            p_med = T_oi[med_f, :3, 3]
            R_med = T_oi[med_f, :3, :3]
            pos_ok = float(np.max(np.linalg.norm(pts_win - p_med[None, :], axis=-1))) <= stat_pos_tol
            if not pos_ok:
                continue
            rot_ok = max(_rot_geodesic_rad(T_oi[k, :3, :3], R_med) for k in win_idxs) <= stat_rot_tol
            if not rot_ok:
                continue
            pair_rot_ok = all(
                _rot_geodesic_rad(T_oi[a, :3, :3], T_oi[b, :3, :3]) <= stat_rot_tol
                for i_a, a in enumerate(win_idxs)
                for b in win_idxs[i_a + 1 :]
            )
            if not pair_rot_ok:
                continue
            rest_start = r0
            plat_end = r1
            while plat_end + 1 <= eval_end and bool(grounded_oi[plat_end + 1]):
                kn = plat_end + 1
                if (
                    float(np.linalg.norm(T_oi[kn, :3, 3] - p_med)) <= stat_pos_tol
                    and _rot_geodesic_rad(T_oi[kn, :3, :3], R_med) <= stat_rot_tol
                ):
                    plat_end = kn
                else:
                    break
            break

        if rest_start is None or plat_end is None:
            continue

        anchor_f = _find_rest_medoid_frame(T_oi, list(range(rest_start, plat_end + 1)))
        p_anc = T_oi[anchor_f, :3, 3]
        R_anc = T_oi[anchor_f, :3, :3]

        eval_idxs = list(range(rest_start, eval_end + 1))
        pos_errs = np.linalg.norm(T_oi[eval_idxs, :3, 3] - p_anc[None, :], axis=-1)
        worst_pos_off = int(np.argmax(pos_errs))
        max_pos_drift = float(pos_errs[worst_pos_off])
        worst_pos_f = eval_idxs[worst_pos_off]

        rot_errs = [_rot_geodesic_rad(T_oi[k, :3, :3], R_anc) for k in eval_idxs]
        worst_rot_off = int(np.argmax(rot_errs))
        max_rot_drift = float(rot_errs[worst_rot_off])
        worst_rot_f = eval_idxs[worst_rot_off]

        finite_hds = min_hd_oi[rest_start : eval_end + 1]
        finite_hds = finite_hds[np.isfinite(finite_hds)]
        min_hd_span = float(np.min(finite_hds)) if len(finite_hds) else float("inf")

        if max_pos_drift <= pos_bound_m and max_rot_drift <= rot_bound_rad:
            plateaus.append(
                {
                    "oid": oid,
                    "frame_start": int(rest_start),
                    "frame_end": int(eval_end),
                    "t_start_s": round(float(ts[rest_start]), 4),
                    "t_end_s": round(float(ts[eval_end]), 4),
                    "full_unforced_span_s": [round(float(ts[u0]), 4), round(float(ts[u1]), 4)],
                    "anchor_frame": int(anchor_f),
                    "anchor_t_s": round(float(ts[anchor_f]), 4),
                    "min_hand_dist_m": round(float(min_hd_span), 4) if math.isfinite(min_hd_span) else None,
                }
            )
            continue

        out.append(
            {
                "oid": oid,
                "frame_start": int(rest_start),
                "frame_end": int(eval_end),
                "t_start_s": round(float(ts[rest_start]), 4),
                "t_end_s": round(float(ts[eval_end]), 4),
                "full_unforced_span_s": [round(float(ts[u0]), 4), round(float(ts[u1]), 4)],
                "anchor_frame": int(anchor_f),
                "anchor_t_s": round(float(ts[anchor_f]), 4),
                "max_pos_drift_m": round(float(max_pos_drift), 5),
                "max_rot_drift_rad": round(float(max_rot_drift), 5),
                "worst_pos_t_s": round(float(ts[worst_pos_f]), 4),
                "worst_rot_t_s": round(float(ts[worst_rot_f]), 4),
                "pos_bound_m": float(pos_bound_m),
                "rot_bound_rad": float(rot_bound_rad),
                "min_hand_dist_m": round(float(min_hd_span), 4) if math.isfinite(min_hd_span) else None,
            }
        )
    return out, plateaus


def _is_valid_so3(R: np.ndarray, tol: float = 1e-2) -> bool:
    arr = np.asarray(R, dtype=np.float64)
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return False
    ortho_err = float(np.max(np.abs(arr.T @ arr - np.eye(3, dtype=np.float64))))
    det_err = abs(float(np.linalg.det(arr)) - 1.0)
    return ortho_err <= tol and det_err <= tol


def _normalize_timestamps(
    timestamps_s: Sequence[float] | np.ndarray | None,
    n_frames: int,
) -> np.ndarray:
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64)
    if timestamps_s is not None:
        arr = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
        if len(arr) == n_frames and bool(np.all(np.isfinite(arr))):
            if n_frames == 1 or bool(np.all(np.diff(arr) > 1e-9)):
                return arr - float(arr[0])
    return np.arange(n_frames, dtype=np.float64) / 30.0


def _local_aabb_min_dist(pts_local: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    clamped = np.clip(pts_local, lo[None, :], hi[None, :])
    return float(np.min(np.linalg.norm(pts_local - clamped, axis=-1)))


def _hand_to_object_surface_dist(
    *,
    hand_pts_world: np.ndarray,
    T_parent: np.ndarray,
    parent_sidx: Mapping[str, Any],
    parent_lo: np.ndarray,
    parent_hi: np.ndarray,
    child_entries: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], np.ndarray, np.ndarray, np.ndarray | None]],
    frame_idx: int,
    fast_reject_m: float,
) -> float:
    """Exact closest surface distance from valid hand keypoints to parent + articulated child meshes.

    Uses the exact mathematical lower bound ``dist(p, AABB(M)) <= dist(p, M)`` in local coordinates
    to skip expensive triangle queries whenever all keypoints are guaranteed farther than ``fast_reject_m``.
    """
    fin = np.all(np.isfinite(hand_pts_world), axis=-1)
    if not bool(np.any(fin)):
        return float("inf")
    pts_w = hand_pts_world[fin]

    best_d = float("inf")
    if bool(np.all(np.isfinite(T_parent))) and _is_valid_so3(T_parent[:3, :3]):
        pts_l = (pts_w - T_parent[:3, 3][None, :]) @ T_parent[:3, :3]
        d_lb = _local_aabb_min_dist(pts_l, parent_lo, parent_hi)
        if d_lb <= fast_reject_m:
            d_surf, _ = _query_closest_to_surface(pts_l, parent_sidx)
            if math.isfinite(d_surf):
                best_d = min(best_d, float(d_surf))
        else:
            best_d = min(best_d, d_lb)

    for pspec, c_sidx, c_lo, c_hi, q_col in child_entries:
        qv = float(q_col[frame_idx]) if (q_col is not None and frame_idx < len(q_col)) else 0.0
        try:
            T_c = compute_part_world_poses_from_spec(T_parent, pspec, np.array([qv], dtype=np.float64))
        except (KeyError, TypeError, ValueError):
            continue
        if not (bool(np.all(np.isfinite(T_c))) and _is_valid_so3(T_c[:3, :3])):
            continue
        c_pts_l = (pts_w - T_c[:3, 3][None, :]) @ T_c[:3, :3]
        c_lb = _local_aabb_min_dist(c_pts_l, c_lo, c_hi)
        if c_lb <= fast_reject_m and c_lb < best_d:
            d_c, _ = _query_closest_to_surface(c_pts_l, c_sidx)
            if math.isfinite(d_c):
                best_d = min(best_d, float(d_c))
        else:
            best_d = min(best_d, c_lb)
    return float(best_d)


def _raycast_downward_triangles_z(
    origins: np.ndarray,
    verts_w: np.ndarray,
    faces: np.ndarray,
    *,
    z_upper_slack_m: float = 1e-4,
    min_support_normal_z: float = float(REHEARSAL_SUPPORT_UPWARD_Z_MIN),
) -> list[float]:
    """Exact pure-NumPy vertical downward ray ``(0, 0, -1)`` intersection with load-bearing mesh triangles.

    Avoids optional ``rtree`` / ``pyembree`` dependencies completely:
      - Filters triangles by XY AABB overlap against ``origins``.
      - Filters by load-bearing surface normal ``|n_z| / ||n|| >= min_support_normal_z`` (reusing frozen
        ``REHEARSAL_SUPPORT_UPWARD_Z_MIN`` so vertical or steep slanted container walls are never captured).
      - Uses strict below-origin bound ``z_hit <= origin_z + z_upper_slack_m`` (default ``1e-4 m`` epsilon)
        so walls rising above the floating object's bottom cannot falsely zero out the vertical gap.
    """
    if len(origins) == 0 or len(verts_w) == 0 or len(faces) == 0:
        return []
    ox_min, oy_min = float(np.min(origins[:, 0])), float(np.min(origins[:, 1]))
    ox_max, oy_max = float(np.max(origins[:, 0])), float(np.max(origins[:, 1]))

    v0 = verts_w[faces[:, 0]]
    v1 = verts_w[faces[:, 1]]
    v2 = verts_w[faces[:, 2]]
    tri_xmin = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tri_xmax = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tri_ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    tri_ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    e1 = v1 - v0
    e2 = v2 - v0
    e1x, e1y = e1[:, 0], e1[:, 1]
    e2x, e2y = e2[:, 0], e2[:, 1]
    det = e1x * e2y - e1y * e2x
    n_vec = np.cross(e1, e2)
    n_mag = np.linalg.norm(n_vec, axis=-1)
    load_bearing = (n_mag > 1e-12) & (
        np.abs(n_vec[:, 2]) >= float(min_support_normal_z) * np.maximum(n_mag, 1e-12)
    )

    cand = (
        (tri_xmax >= ox_min - 1e-9)
        & (tri_xmin <= ox_max + 1e-9)
        & (tri_ymax >= oy_min - 1e-9)
        & (tri_ymin <= oy_max + 1e-9)
        & (np.abs(det) > 1e-12)
        & load_bearing
    )
    if not bool(np.any(cand)):
        return []

    v0 = v0[cand]
    e1x, e1y = e1x[cand], e1y[cand]
    e2x, e2y = e2x[cand], e2y[cand]
    inv_det = 1.0 / det[cand]
    z0, z1, z2 = v0[:, 2], v1[cand, 2], v2[cand, 2]

    hits: list[float] = []
    for r in origins:
        dx = float(r[0]) - v0[:, 0]
        dy = float(r[1]) - v0[:, 1]
        u = (dx * e2y - dy * e2x) * inv_det
        v = (e1x * dy - e1y * dx) * inv_det
        inside = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7)
        if not bool(np.any(inside)):
            continue
        z_hit = (1.0 - u[inside] - v[inside]) * z0[inside] + u[inside] * z1[inside] + v[inside] * z2[inside]
        below = z_hit <= float(r[2]) + float(z_upper_slack_m)
        if bool(np.any(below)):
            hits.append(float(np.max(z_hit[below])))
    return hits


def _find_nearest_support_below(
    *,
    oi: int,
    t_rep: int,
    oids: Sequence[str],
    all_ids: Sequence[str],
    owner_oi_by_body: Sequence[int],
    poses_all_mt: np.ndarray,
    body_valid_tm: np.ndarray,
    verts_full_all: Mapping[str, np.ndarray],
    faces_full_all: Mapping[str, np.ndarray],
    grounded_all: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    z_min_oi_rep: float,
    T_world_camera: np.ndarray | None,
    max_ray_dpos_m: float,
) -> dict[str, Any]:
    """Read-only downward raycast to identify the nearest grounded load-bearing surface below a floating object."""
    oid = oids[oi]
    best_entity = "worktop"
    best_gap = max(0.0, float(z_min_oi_rep))

    T_oi = poses_all_mt[oi, t_rep]
    v_oi = verts_full_all[oid]
    vw_oi = (v_oi @ T_oi[:3, :3].T) + T_oi[:3, 3][None, :]
    z_bot = float(np.min(vw_oi[:, 2]))
    bot_pts = vw_oi[vw_oi[:, 2] <= z_bot + 0.005]
    if len(bot_pts) > 32:
        step = max(1, len(bot_pts) // 32)
        origins = bot_pts[::step][:32]
    else:
        origins = bot_pts

    if len(origins) > 0:
        lo_i = aabb_min[t_rep, oi]
        hi_i = aabb_max[t_rep, oi]
        for bk, bname in enumerate(all_ids):
            owner_bk = owner_oi_by_body[bk]
            if owner_bk == oi or not bool(grounded_all[t_rep, bk]) or not bool(body_valid_tm[t_rep, bk]):
                continue
            lo_j = aabb_min[t_rep, bk]
            hi_j = aabb_max[t_rep, bk]
            if float(lo_j[2]) >= float(lo_i[2]):
                continue
            ox = min(float(hi_i[0]), float(hi_j[0])) - max(float(lo_i[0]), float(lo_j[0]))
            oy = min(float(hi_i[1]), float(hi_j[1])) - max(float(lo_i[1]), float(lo_j[1]))
            if ox <= 0.0 or oy <= 0.0:
                continue
            vj = verts_full_all[bname]
            fj = faces_full_all[bname]
            if len(vj) == 0 or len(fj) == 0:
                continue
            T_bk = poses_all_mt[bk, t_rep]
            vw_j = (vj @ T_bk[:3, :3].T) + T_bk[:3, 3][None, :]
            z_hits = _raycast_downward_triangles_z(origins, vw_j, fj)
            if len(z_hits) >= max(1, int(math.ceil(0.25 * len(origins)))):
                sup_z = float(max(z_hits))
                gap_j = max(0.0, float(z_bot - sup_z))
                if gap_j < best_gap - 1e-6:
                    best_gap = gap_j
                    best_entity = str(oids[owner_bk])

    out: dict[str, Any] = {
        "entity": best_entity,
        "vertical_gap_m": round(float(best_gap), 5),
        "suggested_vertical_dpos_m": [0.0, 0.0, round(-float(best_gap), 5)],
    }
    if (
        T_world_camera is not None
        and best_gap > 1e-6
        and t_rep < len(T_world_camera)
        and bool(np.all(np.isfinite(T_world_camera[t_rep])))
    ):
        p_cam = np.asarray(T_world_camera[t_rep, :3, 3], dtype=np.float64)
        p_obj = np.asarray(T_oi[:3, 3], dtype=np.float64)
        ray = p_obj - p_cam
        ray_norm = float(np.linalg.norm(ray))
        if ray_norm > 1e-6:
            u = ray / ray_norm
            if float(u[2]) < -0.15:
                dpos_ray = (-float(best_gap) / float(u[2])) * u
                if float(np.linalg.norm(dpos_ray)) <= float(max_ray_dpos_m) + 1e-9:
                    out["suggested_ray_dpos_m"] = [round(float(x), 5) for x in dpos_ray.tolist()]
    return out


def audit_trajectory_gravity_support(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    T_world_object: np.ndarray,
    timestamps_s: Sequence[float] | np.ndarray | None,
    hand_keypoints_21_world: np.ndarray | None,
    hands_valid: np.ndarray | None,
    phys: PhysicsGateParams,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_positions: np.ndarray | None = None,
    T_world_camera: np.ndarray | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Audit full trajectory for Newtonian gravity violations (unexplained mid-air levitation).

    Strictly read-only. Reuses Stage-3 SSOT support geometry (``support_graph.precompute_support_geometry``)
    and Newtonian free-fall minimax test (``support_graph.evaluate_ballistic_phase_residual``).
    """
    oids = [str(o) for o in object_ids]
    T_arr = np.asarray(T_world_object, dtype=np.float64)
    n_obj = len(oids)
    n_frames = int(T_arr.shape[1]) if T_arr.ndim == 4 else 0

    support_clearance_m = float(DEFAULT_SUPPORT_CLEARANCE_M)
    initial_support_clearance_m = float(DEFAULT_INITIAL_SUPPORT_CLEARANCE_M)
    unheld_clearance_m = float(policy.scene_verifier_unheld_hand_clearance_m)
    dropout_grace_s = max(0.0, float(policy.scene_verifier_hand_dropout_grace_s))
    stat_pos_tol_m = float(phys.stationary_position_tolerance_m)
    gravity_mag = abs(float(phys.gravity[2]))

    base_meta = {
        "support_clearance_m": support_clearance_m,
        "initial_support_clearance_m": initial_support_clearance_m,
        "unheld_hand_clearance_m": unheld_clearance_m,
        "hand_dropout_grace_s": dropout_grace_s,
        "ballistic_residual_tol_m": stat_pos_tol_m,
        "rest_drift_pos_bound_m": float(phys.object_translation_bound_m),
        "rest_drift_rot_bound_rad": float(phys.object_rotation_bound_rad),
        "gravity_m_s2": gravity_mag,
    }
    if n_obj == 0 or n_frames < 3:
        return {
            "checked": False,
            "reason": "insufficient_frames_or_objects",
            "violations": [],
            "rest_drift_violations": [],
            "rest_plateaus": [],
            **base_meta,
        }
    if hand_keypoints_21_world is None or hands_valid is None:
        return {
            "checked": False,
            "reason": "no_hand_tracks",
            "violations": [],
            "rest_drift_violations": [],
            "rest_plateaus": [],
            **base_meta,
        }

    kp = np.asarray(hand_keypoints_21_world, dtype=np.float64)
    hv = np.asarray(hands_valid, dtype=bool)
    if (
        kp.ndim != 4
        or kp.shape[0] != n_frames
        or kp.shape[2] < 1
        or kp.shape[3] != 3
        or hv.ndim != 2
        or hv.shape[1] != n_frames
    ):
        return {
            "checked": False,
            "reason": "hand_shape_mismatch",
            "violations": [],
            "rest_drift_violations": [],
            "rest_plateaus": [],
            **base_meta,
        }

    n_hands = min(int(kp.shape[1]), int(hv.shape[0]))
    if n_hands == 0:
        return {
            "checked": False,
            "reason": "no_valid_hand_frames",
            "violations": [],
            "rest_drift_violations": [],
            "rest_plateaus": [],
            **base_meta,
        }
    # Effective hand validity requires BOTH hands_valid=True AND at least one finite 3D keypoint,
    # so all-NaN placeholder hands or corrupt NaN frames never blind the gravity audit.
    kp_has_finite = np.any(np.all(np.isfinite(kp[:, :n_hands]), axis=-1), axis=-1).T  # (n_hands, n_frames)
    hv_eff = hv[:n_hands] & kp_has_finite
    ever_valid_hands = [hi for hi in range(n_hands) if bool(np.any(hv_eff[hi]))]
    if not ever_valid_hands:
        return {
            "checked": False,
            "reason": "no_valid_hand_frames",
            "violations": [],
            "rest_drift_violations": [],
            "rest_plateaus": [],
            **base_meta,
        }
    if gravity_mag <= 1e-6:
        return {
            "checked": False,
            "reason": "zero_gravity",
            "violations": [],
            "rest_drift_violations": [],
            "rest_plateaus": [],
            **base_meta,
        }

    ts = _normalize_timestamps(timestamps_s, n_frames)
    pj_names = list(passive_joint_names or ())
    pj_arr = np.asarray(passive_joint_positions, dtype=np.float64) if passive_joint_positions is not None else None

    # Load meshes & build SSOT surface indices (parent + virtual articulated child support bodies)
    all_ids: list[str] = list(oids)
    reserved_names: set[str] = set(oids)
    owner_oi_by_body: list[int] = list(range(n_obj))
    verts_full_all: dict[str, np.ndarray] = {}
    faces_full_all: dict[str, np.ndarray] = {}
    verts_sub_all: dict[str, np.ndarray] = {}
    surface_indices_all: dict[str, dict[str, Any]] = {}
    parent_aabb_local: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    child_entries_by_oid: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any], np.ndarray, np.ndarray, np.ndarray | None]]] = {}
    child_virtual_records: list[tuple[int, str, np.ndarray, np.ndarray]] = []  # (owner_oi, vname, T_c_n44, valid_n)

    for oi, oid in enumerate(oids):
        mp = Path(str(object_meshes.get(oid) or ""))
        if not mp.is_file():
            return {"checked": False, "reason": f"missing_mesh:{oid}", "violations": [], "rest_drift_violations": [], "rest_plateaus": [], **base_meta}
        try:
            v, f = load_obj_mesh(mp)
        except (OSError, ValueError):
            return {"checked": False, "reason": f"unreadable_mesh:{oid}", "violations": [], "rest_drift_violations": [], "rest_plateaus": [], **base_meta}
        if len(v) == 0 or not bool(np.all(np.isfinite(v))):
            return {"checked": False, "reason": f"empty_or_nonfinite_mesh:{oid}", "violations": [], "rest_drift_violations": [], "rest_plateaus": [], **base_meta}
        verts_full_all[oid] = v
        faces_full_all[oid] = f
        step = max(1, len(v) // 1024)
        verts_sub_all[oid] = v[::step]
        surface_indices_all[oid] = _build_object_surface_index(v, f, max_points=1024)
        parent_aabb_local[oid] = (np.min(v, axis=0), np.max(v, axis=0))

        c_entries: list[tuple[Mapping[str, Any], Mapping[str, Any], np.ndarray, np.ndarray, np.ndarray | None]] = []
        for p_idx, pspec in enumerate((articulated_parts_by_parent or {}).get(oid) or ()):
            if not isinstance(pspec, Mapping):
                continue
            mrec = pspec.get("mesh")
            if not (isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file()):
                continue
            try:
                cv, cf = load_obj_mesh(Path(str(mrec["path"])))
            except (OSError, ValueError):
                continue
            if len(cv) == 0 or not bool(np.all(np.isfinite(cv))):
                continue
            pid = str(pspec.get("id") or f"part_{p_idx}")
            jname = f"rgb_part_joint_{oid}_{pid}"
            q_col: np.ndarray | None = None
            if pj_arr is not None and pj_arr.ndim == 2 and pj_arr.shape[0] == n_frames and jname in pj_names:
                q_col = np.asarray(pj_arr[:, pj_names.index(jname)], dtype=np.float64)
            c_step = max(1, len(cv) // 1024)
            c_sidx = _build_object_surface_index(cv, cf, max_points=1024)
            c_entries.append((pspec, c_sidx, np.min(cv, axis=0), np.max(cv, axis=0), q_col))

            # Register child mesh as a virtual support body owned by parent oi (for transitive grounding & raycast)
            vname = f"__child__{oi}_{p_idx}_{pid}"
            while vname in verts_full_all or vname in reserved_names:
                vname = f"{vname}_x"
            reserved_names.add(vname)
            q_vec = q_col if q_col is not None else np.zeros(n_frames, dtype=np.float64)
            T_c_all = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n_frames, axis=0)
            c_valid = np.zeros(n_frames, dtype=bool)
            for ti in range(n_frames):
                T_p = T_arr[oi, ti]
                if not (bool(np.all(np.isfinite(T_p))) and _is_valid_so3(T_p[:3, :3])):
                    continue
                if not math.isfinite(float(q_vec[ti])):
                    continue
                try:
                    T_ci = compute_part_world_poses_from_spec(T_p, pspec, np.array([float(q_vec[ti])], dtype=np.float64))
                except (KeyError, TypeError, ValueError):
                    continue
                if bool(np.all(np.isfinite(T_ci))) and _is_valid_so3(T_ci[:3, :3]):
                    T_c_all[ti] = T_ci
                    c_valid[ti] = True
            if bool(np.any(c_valid)):
                verts_full_all[vname] = cv
                faces_full_all[vname] = cf
                verts_sub_all[vname] = cv[::c_step]
                surface_indices_all[vname] = c_sidx
                child_virtual_records.append((oi, vname, T_c_all, c_valid))
        child_entries_by_oid[oid] = c_entries

    n_total = n_obj + len(child_virtual_records)
    poses_all_mt = np.empty((n_total, n_frames, 4, 4), dtype=np.float64)
    poses_all_mt[:n_obj] = T_arr
    body_valid_tm = np.ones((n_frames, n_total), dtype=bool)
    for oi in range(n_obj):
        for ti in range(n_frames):
            T_ti = T_arr[oi, ti]
            if not (bool(np.all(np.isfinite(T_ti))) and _is_valid_so3(T_ti[:3, :3])):
                body_valid_tm[ti, oi] = False
                poses_all_mt[oi, ti] = np.eye(4, dtype=np.float64)
    for c_off, (owner_oi, vname, T_c_all, c_valid) in enumerate(child_virtual_records):
        bk = n_obj + c_off
        all_ids.append(vname)
        owner_oi_by_body.append(owner_oi)
        poses_all_mt[bk] = T_c_all
        body_valid_tm[:, bk] = c_valid

    # Precompute SSOT support geometry in (T, n_total, 4, 4) layout expected by support_graph.py
    poses_tm = np.transpose(poses_all_mt, (1, 0, 2, 3))
    support_geom = precompute_support_geometry(
        object_ids=all_ids,
        object_poses=poses_tm,
        verts_sub=verts_sub_all,
        surface_indices=surface_indices_all,
        support_clearance_m=support_clearance_m,
        initial_support_clearance_m=initial_support_clearance_m,
        upward_z_min=float(REHEARSAL_SUPPORT_UPWARD_Z_MIN),
    )
    pair_contact = support_geom["pair_contact"]  # (T, n_total, n_total)
    aabb_min = support_geom["aabb_min"]          # (T, n_total, 3)
    aabb_max = support_geom["aabb_max"]          # (T, n_total, 3)
    com_local_by_oid = {oid: support_geom["meshes"][oi].com_local for oi, oid in enumerate(oids)}

    # Tier 1 worktop contact (reusing already NaN/SO(3)-sanitized parent & virtual child poses),
    # debounced identically to Stage-3.
    on_worktop = np.zeros((n_frames, n_obj), dtype=bool)
    z_min_mat = np.zeros((n_frames, n_obj), dtype=np.float64)
    for oi, oid in enumerate(oids):
        vs = verts_sub_all[oid]
        T_obj = poses_all_mt[oi]
        z_min = np.min(vs @ T_obj[:, 2, :3].T, axis=0) + T_obj[:, 2, 3]
        for bk in range(n_obj, n_total):
            if owner_oi_by_body[bk] != oi:
                continue
            vmask = body_valid_tm[:, bk]
            if not bool(np.any(vmask)):
                continue
            cv_sub = verts_sub_all[all_ids[bk]]
            T_c = poses_all_mt[bk, vmask]
            z_c = np.min(cv_sub @ T_c[:, 2, :3].T, axis=0) + T_c[:, 2, 3]
            z_min[vmask] = np.minimum(z_min[vmask], z_c)
        z_min_mat[:, oi] = z_min
        ow = (z_min <= support_clearance_m) & body_valid_tm[:, oi]
        if bool(body_valid_tm[0, oi]) and float(z_min[0]) <= initial_support_clearance_m:
            ow[0] = True
        on_worktop[:, oi] = _debounce_bool_1d(ow, min_run=2)

    # Transitive static + object-on-object (including grounded articulated child!) upward grounding
    grounded_all = np.zeros((n_frames, n_total), dtype=bool)
    grounded_all[:, :n_obj] = on_worktop
    for ti in range(n_frames):
        changed = True
        while changed:
            changed = False
            # Propagate parent grounding to its valid articulated child support bodies
            for bk in range(n_obj, n_total):
                if not grounded_all[ti, bk] and body_valid_tm[ti, bk] and grounded_all[ti, owner_oi_by_body[bk]]:
                    grounded_all[ti, bk] = True
                    changed = True
            for oi in range(n_obj):
                if grounded_all[ti, oi] or not body_valid_tm[ti, oi]:
                    continue
                for bk in range(n_total):
                    if owner_oi_by_body[bk] == oi:
                        continue
                    if grounded_all[ti, bk] and body_valid_tm[ti, bk] and bool(pair_contact[ti, oi, bk]):
                        grounded_all[ti, oi] = True
                        changed = True
                        break

    # Precompute nearest genuinely finite valid frame index per ever-valid hand for dropout protection
    valid_frames_by_hand = {hi: np.flatnonzero(hv_eff[hi]) for hi in ever_valid_hands}

    def _hand_dist_at(hi: int, oi: int, ti: int) -> float:
        oid = oids[oi]
        p_lo, p_hi = parent_aabb_local[oid]
        return _hand_to_object_surface_dist(
            hand_pts_world=kp[ti, hi],
            T_parent=T_arr[oi, ti],
            parent_sidx=surface_indices_all[oid],
            parent_lo=p_lo,
            parent_hi=p_hi,
            child_entries=child_entries_by_oid[oid],
            frame_idx=ti,
            fast_reject_m=unheld_clearance_m,
        )

    # Precompute instantaneous motion masks across all bodies (for moving-neighbor exclusion in Law 1)
    body_moving_tm = np.zeros((n_frames, n_total), dtype=bool)
    for bk in range(n_total):
        body_moving_tm[:, bk] = _body_instantaneous_moving_mask(
            poses_all_mt[bk],
            body_valid_tm[:, bk],
            ts,
            lin_speed_tol_m_s=float(phys.initial_settle_linear_speed_tol_m_s),
            ang_speed_tol_rad_s=float(phys.initial_settle_angular_speed_tol_rad_s),
        )

    violations: list[dict[str, Any]] = []
    rest_drift_violations: list[dict[str, Any]] = []
    rest_plateaus: list[dict[str, Any]] = []
    for oi, oid in enumerate(oids):
        unheld_oi = np.zeros(n_frames, dtype=bool)
        unheld_unsupported = np.zeros(n_frames, dtype=bool)
        min_hd_per_frame = np.full(n_frames, float("inf"), dtype=np.float64)

        for ti in range(n_frames):
            if not bool(body_valid_tm[ti, oi]):
                continue
            visible_now = [hi for hi in ever_valid_hands if bool(hv_eff[hi, ti])]
            if not visible_now:
                continue

            possibly_held = False
            best_d = float("inf")
            for hi in ever_valid_hands:
                if bool(hv_eff[hi, ti]):
                    d_hi = _hand_dist_at(hi, oi, ti)
                    if d_hi <= unheld_clearance_m:
                        possibly_held = True
                        break
                    if math.isfinite(d_hi):
                        best_d = min(best_d, d_hi)
                elif dropout_grace_s > 0.0:
                    # Participating hand dropped detection at ti: check nearest finite valid frames within grace
                    vidx = valid_frames_by_hand[hi]
                    pos = int(np.searchsorted(vidx, ti))
                    for adj_pos in (pos - 1, pos):
                        if 0 <= adj_pos < len(vidx):
                            t_adj = int(vidx[adj_pos])
                            if abs(float(ts[t_adj] - ts[ti])) <= dropout_grace_s + 1e-9:
                                d_adj = _hand_dist_at(hi, oi, t_adj)
                                if d_adj <= unheld_clearance_m:
                                    possibly_held = True
                                    break
                    if possibly_held:
                        break
            if not possibly_held:
                unheld_oi[ti] = True
                min_hd_per_frame[ti] = best_d
                if not bool(grounded_all[ti, oi]):
                    unheld_unsupported[ti] = True

        # Compute JSON-safe clip XY displacement strictly over finite frames
        xy_pts = T_arr[oi, :, :2, 3]
        fin_xy = np.all(np.isfinite(xy_pts), axis=-1)
        if bool(np.any(fin_xy)):
            xy_valid = xy_pts[fin_xy]
            max_xy_disp = float(np.linalg.norm(xy_valid - xy_valid[0:1], axis=-1).max())
        else:
            max_xy_disp = 0.0

        # Law 2: Unexplained mid-air levitation audit
        i = 0
        while i < n_frames:
            if not unheld_unsupported[i]:
                i += 1
                continue
            j = i + 1
            while j < n_frames and unheld_unsupported[j]:
                j += 1
            s, e = i, j - 1
            i = j
            if (e - s + 1) < 3:
                continue

            seg_poses = T_arr[oi, s : e + 1]
            seg_ts = ts[s : e + 1]
            minimax_resid, dt_s, obs_dz, _freefall_dz = evaluate_ballistic_phase_residual(
                seg_poses=seg_poses,
                seg_timestamps=seg_ts,
                com_local=com_local_by_oid[oid],
                gravity_m_s2=gravity_mag,
            )
            if minimax_resid <= stat_pos_tol_m:
                continue

            seg_z = z_min_mat[s : e + 1, oi]
            med_z = float(np.median(seg_z))
            t_rep = s + int(np.argmin(np.abs(seg_z - med_z)))
            sup_info = _find_nearest_support_below(
                oi=oi,
                t_rep=t_rep,
                oids=oids,
                all_ids=all_ids,
                owner_oi_by_body=owner_oi_by_body,
                poses_all_mt=poses_all_mt,
                body_valid_tm=body_valid_tm,
                verts_full_all=verts_full_all,
                faces_full_all=faces_full_all,
                grounded_all=grounded_all,
                aabb_min=aabb_min,
                aabb_max=aabb_max,
                z_min_oi_rep=float(z_min_mat[t_rep, oi]),
                T_world_camera=T_world_camera,
                max_ray_dpos_m=float(phys.initial_support_search_distance_m),
            )
            finite_hds = min_hd_per_frame[s : e + 1]
            finite_hds = finite_hds[np.isfinite(finite_hds)]
            min_hd_span = float(np.min(finite_hds)) if len(finite_hds) else float("inf")

            # Report enclosing contiguous unheld span (guides lock_object_rest_window across post-placement occlusion)
            u_lo, u_hi = s, e
            while u_lo > 0 and bool(unheld_oi[u_lo - 1]):
                u_lo -= 1
            while u_hi + 1 < n_frames and bool(unheld_oi[u_hi + 1]):
                u_hi += 1

            violations.append(
                {
                    "oid": oid,
                    "frame_start": int(s),
                    "frame_end": int(e),
                    "t_start_s": round(float(ts[s]), 4),
                    "t_end_s": round(float(ts[e]), 4),
                    "enclosing_unheld_span_s": [round(float(ts[u_lo]), 4), round(float(ts[u_hi]), 4)],
                    "duration_s": round(float(dt_s), 4),
                    "median_z_min_m": round(float(med_z), 5),
                    "max_z_min_m": round(float(np.max(seg_z)), 5),
                    "vertical_gap_m": float(sup_info["vertical_gap_m"]),
                    "min_hand_dist_m": round(float(min_hd_span), 4) if math.isfinite(min_hd_span) else None,
                    "ballistic_residual_m": round(float(minimax_resid), 5),
                    "observed_vertical_range_m": round(float(obs_dz), 5),
                    "max_clip_xy_disp_m": round(float(max_xy_disp), 5),
                    "nearest_support_below": sup_info,
                }
            )

        # Law 1: Unforced static inertia / post-rest drift audit
        child_mov_oi = _child_joint_moving_mask(
            child_entries_by_oid[oid],
            ts,
            lin_speed_tol_m_s=float(phys.initial_settle_linear_speed_tol_m_s),
            ang_speed_tol_rad_s=float(phys.initial_settle_angular_speed_tol_rad_s),
        )
        rd_oi, pl_oi = _audit_unforced_rest_drift_for_object(
            oi=oi,
            oid=oid,
            n_frames=n_frames,
            ts=ts,
            T_oi=poses_all_mt[oi],
            unheld_oi=unheld_oi,
            min_hd_oi=min_hd_per_frame,
            grounded_oi=grounded_all[:, oi],
            body_valid_tm=body_valid_tm,
            poses_all_mt=poses_all_mt,
            owner_oi_by_body=owner_oi_by_body,
            pair_contact=pair_contact,
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            body_moving_tm=body_moving_tm,
            child_moving_oi=child_mov_oi,
            support_clearance_m=support_clearance_m,
            phys=phys,
        )
        rest_drift_violations.extend(rd_oi)
        rest_plateaus.extend(pl_oi)

    return {
        "checked": True,
        "n_violations": len(violations),
        "violations": violations,
        "n_rest_drift_violations": len(rest_drift_violations),
        "rest_drift_violations": rest_drift_violations,
        "rest_plateaus": rest_plateaus,
        **base_meta,
    }


__all__ = ["audit_trajectory_gravity_support"]
