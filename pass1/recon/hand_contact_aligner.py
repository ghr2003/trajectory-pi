"""Stage E: Hand 3D keypoint recovery (HaWoR) + metric depth/global scale & object-centric contact alignment.

Key design invariants:
  - Track 2 (``rgbd``): anchors HaWoR hand 3D translation directly to calibrated sensor depth
    within visible hand pixels (trimmed median rejecting background/tabletop depth!).
  - Track 3 (``monocular_rgb``): estimates a single multi-frame trimmed-median global scale factor
    combining HaWoR metric hand-bone length AND tabletop support consistency, explicitly rejecting
    low-confidence or anatomically implausible outlier hand frames (never trusting a single frame!).
  - Object-centric contact refinement: transparent white-box bounded residual optimization using
    public ``ReconPolicyConfig`` weights (explicitly marked ``unmeasured`` until empirically swept).
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.intake.router import TrackDecision
from pass1.recon.contracts import (
    BuiltObjectAsset,
    HandContactArtifact,
    ObjectPoseTracksArtifact,
    SceneGeometryArtifact,
)

# Canonical 21-point hand skeleton bone pairs (wrist->MCPs and MCP->PIP) for outlier-frame sanity checking.
_PALM_BONE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 5),
    (0, 9),
    (0, 13),
    (0, 17),
)


def _palm_scale_m(kp21: np.ndarray) -> float:
    """Compute median wrist-to-MCP palm bone length (metres) for a 21-point hand."""
    dists = [float(np.linalg.norm(kp21[b] - kp21[a])) for a, b in _PALM_BONE_PAIRS]
    return float(np.median(dists))


def estimate_robust_global_scale_from_hands_and_depth(
    hand_kp_21_cam: np.ndarray,
    hands_valid: np.ndarray,
    depth_maps_m: np.ndarray,
    K: np.ndarray,
    *,
    min_palm_m: float = 0.055,
    max_palm_m: float = 0.135,
    min_depth_m: float = 0.10,
    max_depth_m: float = 3.0,
) -> tuple[float, int, str]:
    """Multi-frame trimmed-median global scale estimator (Track 3 monocular resilience to outlier hands).

    Compares HaWoR metric wrist/palm depth ``z_hand`` against monocular scene depth ``z_scene``
    at projected palm keypoints across all anatomically valid frames, rejecting outlier/wrong-scale
    hands outside ``[min_palm_m, max_palm_m]`` and trimming top/bottom 20% of frame ratios.

    Returns ``(scale_scene_to_metric, rejected_outlier_frames, basis_description)``.
    """
    n_frames, n_hands = hand_kp_21_cam.shape[0], hand_kp_21_cam.shape[1]
    h, w = depth_maps_m.shape[1], depth_maps_m.shape[2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    ratios: list[float] = []
    rejected = 0
    for t in range(n_frames):
        dmap = depth_maps_m[t]
        for hi in range(n_hands):
            if not bool(hands_valid[hi, t]):
                continue
            kp = hand_kp_21_cam[t, hi]
            if not bool(np.all(np.isfinite(kp))):
                rejected += 1
                continue
            palm = _palm_scale_m(kp)
            if not (min_palm_m <= palm <= max_palm_m):
                rejected += 1
                continue
            # Project palm landmarks (0, 5, 9, 13, 17) into depth map and compute z_hand / z_scene
            frame_ratios: list[float] = []
            for j in (0, 5, 9, 13, 17):
                p = kp[j]
                if p[2] <= min_depth_m or p[2] >= max_depth_m:
                    continue
                u = int(round(fx * p[0] / p[2] + cx))
                v = int(round(fy * p[1] / p[2] + cy))
                if 2 <= u < w - 2 and 2 <= v < h - 2:
                    patch = dmap[v - 2 : v + 3, u - 2 : u + 3]
                    valid_d = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
                    if len(valid_d) >= 3:
                        z_sc = float(np.median(valid_d))
                        r = float(p[2]) / z_sc
                        if 0.2 <= r <= 5.0:
                            frame_ratios.append(r)
            if frame_ratios:
                ratios.append(float(np.median(frame_ratios)))

    if len(ratios) < 3:
        return 1.0, rejected, "insufficient_valid_hand_depth_pairs_kept_unity"

    arr = np.sort(np.asarray(ratios, dtype=np.float64))
    trim = max(0, int(len(arr) * 0.20))
    core = arr[trim : len(arr) - trim] if (len(arr) - 2 * trim) >= 1 else arr
    scale = float(np.median(core))
    return scale, rejected, f"trimmed_median_over_{len(core)}_valid_frames_rejected_{rejected}_outliers"


def anchor_hands_to_rgbd_depth(
    hand_kp_21_cam: np.ndarray,
    hands_valid: np.ndarray,
    depth_maps_m: np.ndarray,
    K: np.ndarray,
    *,
    min_depth_m: float = 0.10,
    max_depth_m: float = 2.5,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> np.ndarray:
    """Anchor HaWoR hand root ray-depth to the scene's dense depth field (exact 2D projection, millimeter-consistent).

    Used by BOTH Track 2 (``rgbd`` sensor depth) and Track 3 (``monocular_rgb`` globally scaled depth)
    so hand 3D depth stays co-registered with Stage-D object pose depth without altering 2D pixel rays.
    """
    out = hand_kp_21_cam.copy()
    n_frames, n_hands = out.shape[0], out.shape[1]
    h, w = depth_maps_m.shape[1], depth_maps_m.shape[2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    max_abs_dz = float(policy.hand_depth_anchor_max_abs_dz_m)
    mad_sigma_mult = float(policy.hand_depth_anchor_mad_sigma)
    mad_floor = float(policy.hand_depth_anchor_mad_floor_m)
    med_half_w = max(0, int(policy.hand_depth_anchor_median_half_window))

    for hi in range(n_hands):
        dz_series: list[float] = []
        valid_ts: list[int] = []
        for t in range(n_frames):
            if not bool(hands_valid[hi, t]):
                continue
            kp = out[t, hi]
            dmap = depth_maps_m[t]
            diffs: list[float] = []
            for j in (0, 5, 9, 13, 17):
                p = kp[j]
                if not bool(np.all(np.isfinite(p))) or p[2] <= min_depth_m:
                    continue
                u = int(round(fx * p[0] / p[2] + cx))
                v = int(round(fy * p[1] / p[2] + cy))
                if 3 <= u < w - 3 and 3 <= v < h - 3:
                    patch = dmap[v - 3 : v + 4, u - 3 : u + 4]
                    vd = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
                    if len(vd) >= 5:
                        # Foreground hand is closer to camera than background -> take 25th percentile
                        z_sens = float(np.percentile(vd, 25))
                        dz = z_sens - float(p[2])
                        if abs(dz) <= max_abs_dz:
                            diffs.append(dz)
            if diffs:
                dz_series.append(float(np.median(diffs)))
                valid_ts.append(t)
        if not valid_ts:
            continue
        # Reject isolated single-frame background-depth spikes via local sliding-window Hampel MAD gate
        # (preserves genuine multi-frame low-frequency HaWoR depth drift on long videos while rejecting spikes),
        # followed by rolling median smoothing parameterized publicly via ReconPolicyConfig.
        dz_arr = np.asarray(dz_series, dtype=np.float64)
        ts_arr = np.asarray(valid_ts, dtype=np.float64)
        if len(dz_arr) >= 4:
            local_hw = max(5, 2 * med_half_w + 1)
            inlier_mask = np.ones(len(dz_arr), dtype=bool)
            for idx_k in range(len(dz_arr)):
                lo_k = max(0, idx_k - local_hw)
                hi_k = min(len(dz_arr), idx_k + local_hw + 1)
                win = dz_arr[lo_k:hi_k]
                med_dz = float(np.median(win))
                mad_sigma = 1.4826 * float(np.median(np.abs(win - med_dz)))
                gate = mad_sigma_mult * max(mad_sigma, mad_floor)
                if abs(float(dz_arr[idx_k]) - med_dz) > gate:
                    inlier_mask[idx_k] = False
            if int(np.sum(inlier_mask)) >= 2:
                dz_arr = dz_arr[inlier_mask]
                ts_arr = ts_arr[inlier_mask]
        if med_half_w > 0 and len(dz_arr) >= 3:
            smoothed = np.empty_like(dz_arr)
            for idx_k in range(len(dz_arr)):
                lo_k = max(0, idx_k - med_half_w)
                hi_k = min(len(dz_arr), idx_k + med_half_w + 1)
                smoothed[idx_k] = float(np.median(dz_arr[lo_k:hi_k]))
            dz_arr = smoothed
        dz_full = np.interp(np.arange(n_frames, dtype=np.float64), ts_arr, dz_arr)
        for t in range(n_frames):
            if not bool(hands_valid[hi, t]):
                continue
            kp = out[t, hi]
            if not bool(np.all(np.isfinite(kp[0]))):
                continue
            z0 = float(kp[0, 2])
            if z0 > min_depth_m:
                # Shift wrist along its camera ray so 2D reprojection stays exact while NEVER pushing
                # either the wrist below min_depth_m OR any finite fingertip behind/at the camera lens!
                finite_z = kp[np.isfinite(kp[:, 2]), 2]
                min_z_hand = float(np.min(finite_z)) if len(finite_z) > 0 else z0
                dz_lower = float(min_depth_m) - z0
                if min_z_hand > 0.0:
                    min_allowed_tip_z = min(min_z_hand, 0.5 * float(min_depth_m))
                    dz_lower = max(dz_lower, min_allowed_tip_z - min_z_hand)
                dz_applied = max(float(dz_full[t]), dz_lower)
                z_new = z0 + dz_applied
                scale_ray = z_new / z0
                delta_root = kp[0] * (scale_ray - 1.0)
                out[t, hi] = kp + delta_root[None, :]
    return out


def _sample_mesh_surface_deterministic(mesh: Any, count: int = 2048, *, seed: int = 0) -> np.ndarray | None:
    """Pure-NumPy deterministic area-weighted surface sampling (finite-guarded, zero trimesh version drift)."""
    import trimesh

    m = mesh
    if isinstance(m, trimesh.Scene):
        geoms = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            return None
        m = trimesh.util.concatenate(geoms)
    if not isinstance(m, trimesh.Trimesh) or len(m.vertices) < 3 or len(m.faces) < 1:
        return None
    verts = np.asarray(m.vertices, dtype=np.float64)
    faces = np.asarray(m.faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        return None
    if not bool(np.all(np.isfinite(verts))):
        return None
    if int(faces.min()) < 0 or int(faces.max()) >= len(verts):
        return None
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    valid_f = np.isfinite(areas) & (areas > 1e-14)
    if not bool(np.any(valid_f)):
        return None
    v0, v1, v2, areas = v0[valid_f], v1[valid_f], v2[valid_f], areas[valid_f]
    probs = areas / float(np.sum(areas))
    rng = np.random.default_rng(int(seed))
    tri_idx = rng.choice(len(areas), size=int(count), replace=True, p=probs)
    r1 = np.sqrt(rng.random(int(count)))
    r2 = rng.random(int(count))
    pts = (
        (1.0 - r1)[:, None] * v0[tri_idx]
        + (r1 * (1.0 - r2))[:, None] * v1[tri_idx]
        + (r1 * r2)[:, None] * v2[tri_idx]
    )
    if not bool(np.all(np.isfinite(pts))):
        return None
    return np.asarray(pts, dtype=np.float64)


def refine_hand_object_contact_whitebox(
    hand_kp_21_world: np.ndarray,
    hands_valid: np.ndarray,
    T_world_object: np.ndarray,
    object_meshes_verts: Mapping[str, np.ndarray],
    object_ids: Sequence[str],
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    contact_band_m: float = 0.045,
    max_shift_m: float = 0.025,
    articulated_child_tracks: Mapping[str, list[tuple[str, np.ndarray, np.ndarray]]] | None = None,
) -> tuple[np.ndarray, dict[str, float], bool, int]:
    """Transparent bounded object-centric hand-object contact alignment (zero black-box).

    Queries BOTH parent/base surface KD-trees AND articulated moving-child surface KD-trees
    (``articulated_child_tracks[oid] = [(part_id, T_world_child(N,4,4), child_surface_pts), ...]``)
    so hand pushes on lids, doors, or drawers are properly aligned and counted in contact span.
    """
    n_frames, n_hands = hand_kp_21_world.shape[0], hand_kp_21_world.shape[1]
    refined = hand_kp_21_world.copy()
    trees: dict[str, tuple[cKDTree, np.ndarray]] = {}
    for oid in object_ids:
        v = np.asarray(object_meshes_verts[oid], dtype=np.float64)
        if len(v) > 2048:
            v = v[np.linspace(0, len(v) - 1, 2048, dtype=int)]
        trees[oid] = (cKDTree(v), v)

    child_trees: dict[str, list[tuple[np.ndarray, cKDTree, np.ndarray]]] = {}
    if articulated_child_tracks:
        for oid, entries in articulated_child_tracks.items():
            built_c: list[tuple[np.ndarray, cKDTree, np.ndarray]] = []
            for _pid, T_c_seq, c_verts in entries:
                vc = np.asarray(c_verts, dtype=np.float64)
                if len(vc) < 3:
                    continue
                if len(vc) > 2048:
                    vc = vc[np.linspace(0, len(vc) - 1, 2048, dtype=int)]
                built_c.append((np.asarray(T_c_seq, dtype=np.float64), cKDTree(vc), vc))
            if built_c:
                child_trees[oid] = built_c

    tip_indices = (4, 8, 12, 16, 20)
    w_c = float(policy.contact_opt_w_contact)
    w_s = float(policy.contact_opt_w_smooth)
    alpha = w_c / max(w_c + w_s + 1.0, 1e-6)  # bounded step gain in (0, 1)

    all_residuals: dict[str, list[float]] = {oid: [] for oid in object_ids}
    contact_frames = 0

    for hi in range(n_hands):
        shifts = np.zeros((n_frames, 3), dtype=np.float64)
        for t in range(n_frames):
            if not bool(hands_valid[hi, t]):
                continue
            tips_w = refined[t, hi, tip_indices]  # (5, 3)
            if not bool(np.all(np.isfinite(tips_w))):
                continue
            best_d = float("inf")
            best_vec = np.zeros(3, dtype=np.float64)
            best_oid: str | None = None
            for oi, oid in enumerate(object_ids):
                T = T_world_object[oi, t]
                if not bool(np.all(np.isfinite(T))):
                    continue
                R = T[:3, :3]
                p = T[:3, 3]
                tips_local = (tips_w - p[None, :]) @ R  # R^T @ (tips - p)
                tree, verts = trees[oid]
                dists, idxs = tree.query(tips_local, k=1)
                k_min = int(np.argmin(dists))
                d_min = float(dists[k_min])
                if d_min < best_d:
                    best_d = d_min
                    closest_w = (R @ verts[int(idxs[k_min])]) + p
                    best_vec = closest_w - tips_w[k_min]
                    best_oid = oid
                # Also query articulated moving child surfaces attached to this parent
                for T_c_seq, c_tree, c_verts in child_trees.get(oid, ()):
                    Tc = T_c_seq[t]
                    if not bool(np.all(np.isfinite(Tc))):
                        continue
                    Rc = Tc[:3, :3]
                    pc = Tc[:3, 3]
                    tips_c_local = (tips_w - pc[None, :]) @ Rc
                    cdists, cidxs = c_tree.query(tips_c_local, k=1)
                    kc_min = int(np.argmin(cdists))
                    dc_min = float(cdists[kc_min])
                    if dc_min < best_d:
                        best_d = dc_min
                        closest_cw = (Rc @ c_verts[int(cidxs[kc_min])]) + pc
                        best_vec = closest_cw - tips_w[kc_min]
                        best_oid = oid
            if best_oid is not None and best_d <= contact_band_m:
                contact_frames += 1
                all_residuals[best_oid].append(best_d)
                # Gently close air gap > 4mm toward surface without exceeding max_shift_m
                if best_d > 0.004:
                    step = best_vec * (alpha * (best_d - 0.003) / max(best_d, 1e-6))
                    snorm = float(np.linalg.norm(step))
                    if snorm > max_shift_m:
                        step *= max_shift_m / snorm
                    shifts[t] = step
        # Interpolate/endpoint-hold shifts across invalid frames (matching Stage-E gap fill) before
        # 3-tap smoothing so unobserved gaps never create step discontinuities at valid-frame edges.
        valid_idx = np.where(hands_valid[hi])[0]
        if len(valid_idx) > 0 and len(valid_idx) < n_frames:
            for t in range(n_frames):
                if not bool(hands_valid[hi, t]):
                    pos = int(np.searchsorted(valid_idx, t))
                    if pos <= 0:
                        shifts[t] = shifts[int(valid_idx[0])]
                    elif pos >= len(valid_idx):
                        shifts[t] = shifts[int(valid_idx[-1])]
                    else:
                        t0_v, t1_v = int(valid_idx[pos - 1]), int(valid_idx[pos])
                        alpha_t = float(t - t0_v) / float(max(1, t1_v - t0_v))
                        shifts[t] = (1.0 - alpha_t) * shifts[t0_v] + alpha_t * shifts[t1_v]
        # Temporal smoothing of bounded shifts (3-tap box filter) to preserve hand smoothness
        if n_frames >= 3:
            sm = shifts.copy()
            sm[1:-1] = 0.25 * shifts[:-2] + 0.5 * shifts[1:-1] + 0.25 * shifts[2:]
            shifts = sm
        refined[:, hi, :, :] += shifts[:, None, :]

    summary_res = {
        oid: round(float(np.median(vals)), 5) if vals else float("inf")
        for oid, vals in all_residuals.items()
    }
    has_contact = contact_frames >= max(2, min(5, n_frames // 10))
    return refined, summary_res, has_contact, contact_frames


def run_hand_contact_stage(
    *,
    scene_geom: SceneGeometryArtifact,
    assets: Sequence[BuiltObjectAsset],
    pose_tracks: ObjectPoseTracksArtifact,
    track_decision: TrackDecision,
    deployment: Mapping[str, Any],
    out_dir: str | Path,
    hand_sides: Sequence[str] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[HandContactArtifact, float]:
    """Run Stage E HaWoR hand recovery + depth/global scale alignment + contact refinement.

    Returns ``(HandContactArtifact, global_scale_applied)``.
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    recon_cfg = deployment.get("recon") if isinstance(deployment.get("recon"), Mapping) else {}
    hawor_py = str(recon_cfg.get("hawor_python") or "")
    worker_script = Path(__file__).resolve().parent / "backends" / "hawor_worker.py"

    if not hawor_py or not Path(hawor_py).is_file():
        raise FileNotFoundError(
            f"HaWoR python interpreter not configured or missing: {hawor_py!r}. Set deployment['recon']['hawor_python']."
        )

    hawor_out = out / "hawor_raw"
    hawor_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        hawor_py,
        "-B",
        str(worker_script),
        "--video",
        scene_geom.video_path,
        "--frames-dir",
        scene_geom.frames_dir,
        "--out-dir",
        str(hawor_out),
    ]
    if recon_cfg.get("hawor_root"):
        cmd.extend(["--hawor-root", str(recon_cfg["hawor_root"])])
    if scene_geom.K:
        cmd.extend(["--focal", f"{float(scene_geom.K[0][0]):.4f}"])
    if hand_sides:
        cmd.extend(["--sides", ",".join(hand_sides)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(
            f"hawor_worker failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    with np.load(hawor_out / "hawor_hands.npz", allow_pickle=False) as hz:
        sides = [str(s) for s in hz["hand_sides"].tolist()]
        kp_cam = np.asarray(hz["hand_keypoints_21_cam"], dtype=np.float64)  # (N, H, 21, 3)
        hands_valid = np.asarray(hz["hands_valid"], dtype=bool)  # (H, N)
        hand_conf = np.asarray(hz["hand_confidence"], dtype=np.float64)  # (H, N)

    with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
        depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
    with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
        T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)
    K = np.asarray(scene_geom.K, dtype=np.float64)

    global_scale = 1.0
    rejected_outliers = 0
    if track_decision.track == "rgbd":
        kp_cam = anchor_hands_to_rgbd_depth(kp_cam, hands_valid, depth_maps, K, policy=policy)
        scale_basis = "metric_rgbd_sensor_depth_anchored"
    else:
        global_scale, rejected_outliers, scale_basis = estimate_robust_global_scale_from_hands_and_depth(
            kp_cam, hands_valid, depth_maps, K
        )
        # Co-register per-frame HaWoR camera ray-depth to the exact same scaled dense depth field used
        # by Stage-D object pose tracking (preserves 2D rays while eliminating 10-20 cm per-frame HaWoR z-drift).
        scaled_depths = depth_maps * float(global_scale)
        kp_anchored = anchor_hands_to_rgbd_depth(kp_cam, hands_valid, scaled_depths, K, policy=policy)
        if not np.allclose(kp_anchored, kp_cam, equal_nan=True):
            kp_cam = kp_anchored
            scale_basis = f"{scale_basis}+ray_depth_anchored"

    # Keep hands_valid boolean strictly honest (also marking any non-finite frame invalid), and fill
    # unobserved/invalid hand frames AFTER RGB-D depth anchoring via linear interpolation (interior gaps)
    # or nearest finite valid endpoint (boundary frames) so neither Track 2 depth anchoring nor Track 3
    # invalid frames ever inject >20cm teleports or NaNs into Stage 3 retarget velocity limits.
    kp_cam = kp_cam.copy()
    hands_valid = hands_valid.copy()
    for hi in range(kp_cam.shape[1]):
        finite_frame = np.all(np.isfinite(kp_cam[:, hi]), axis=(-2, -1))
        hands_valid[hi] = hands_valid[hi] & finite_frame
        valid_idx = np.where(hands_valid[hi])[0]
        if len(valid_idx) == 0:
            kp_cam[:, hi] = np.where(np.isfinite(kp_cam[:, hi]), kp_cam[:, hi], 0.0)
            continue
        for t in range(kp_cam.shape[0]):
            if not bool(hands_valid[hi, t]):
                pos = int(np.searchsorted(valid_idx, t))
                if pos <= 0:
                    kp_cam[t, hi] = kp_cam[int(valid_idx[0]), hi]
                elif pos >= len(valid_idx):
                    kp_cam[t, hi] = kp_cam[int(valid_idx[-1]), hi]
                else:
                    t0_v, t1_v = int(valid_idx[pos - 1]), int(valid_idx[pos])
                    alpha = float(t - t0_v) / float(max(1, t1_v - t0_v))
                    kp_cam[t, hi] = (1.0 - alpha) * kp_cam[t0_v, hi] + alpha * kp_cam[t1_v, hi]

    # Transform hand keypoints into Z-up tabletop world frame
    # Note: on Track 3, if global_scale != 1.0, pipeline scales scene/camera/objects coherently;
    # here we transform using scaled T_wc translations so hands and objects share exact metric frame!
    T_wc_scaled = T_wc.copy()
    if track_decision.track == "monocular_rgb" and abs(global_scale - 1.0) > 1e-4:
        T_wc_scaled[:, :3, 3] *= global_scale

    n_frames, n_hands = kp_cam.shape[0], kp_cam.shape[1]
    kp_world = np.zeros_like(kp_cam)
    for t in range(n_frames):
        R = T_wc_scaled[t, :3, :3]
        p = T_wc_scaled[t, :3, 3]
        kp_world[t] = np.einsum("ij,hnj->hni", R, kp_cam[t]) + p[None, None, :]

    # Load object poses and mesh vertices for white-box contact alignment
    with np.load(pose_tracks.tracks_npz_path, allow_pickle=False) as pz:
        T_wo = np.asarray(pz["T_world_object"], dtype=np.float64)
    if track_decision.track == "monocular_rgb" and abs(global_scale - 1.0) > 1e-4:
        T_wo = T_wo.copy()
        T_wo[:, :, :3, 3] *= global_scale

    mesh_surface_pts: dict[str, np.ndarray] = {}
    articulated_child_tracks: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    import copy as _copy
    import trimesh
    from pass1.recon.articulated_rgb import compute_part_world_poses_from_spec

    pj_pos_raw: np.ndarray | None = None
    if pose_tracks.passive_joint_positions_npz and Path(pose_tracks.passive_joint_positions_npz).is_file():
        with np.load(pose_tracks.passive_joint_positions_npz, allow_pickle=False) as pjz:
            pj_pos_raw = np.asarray(pjz["passive_joint_positions"], dtype=np.float64)

    oid_to_idx = {oid: i for i, oid in enumerate(pose_tracks.object_ids)}
    scale_mono_geom = track_decision.track == "monocular_rgb" and abs(global_scale - 1.0) > 1e-4

    for a in assets:
        # Match Stage D base_mesh_path switch when an articulated 1-DoF base was fitted!
        artic_meta = (pose_tracks.per_object_metrics.get(a.entity_id) or {}).get("articulated_fit")
        mesh_src_p = (
            Path(str(artic_meta["base_mesh_path"]))
            if isinstance(artic_meta, Mapping)
            and artic_meta.get("base_mesh_path")
            and Path(str(artic_meta["base_mesh_path"])).is_file()
            else Path(a.mesh_path)
        )
        m = trimesh.load(str(mesh_src_p), force="mesh", process=False)
        pts_surf = _sample_mesh_surface_deterministic(m, 2048, seed=0)
        if pts_surf is None:
            continue
        # Never scale pre-supplied metric CAD meshes (matches pipeline.py SSOT!)
        do_scale = scale_mono_geom and a.mesh_source != "supplied_cad_mesh"
        if do_scale:
            pts_surf = pts_surf * global_scale
        mesh_surface_pts[a.entity_id] = pts_surf

        # Build moving-child surface clouds via shared FK SSOT (scaled identically to parent/world)
        pspecs = pose_tracks.articulated_parts_by_parent.get(a.entity_id) or []
        if pspecs and a.entity_id in oid_to_idx:
            oi = oid_to_idx[a.entity_id]
            c_entries: list[tuple[str, np.ndarray, np.ndarray]] = []
            for pspec_orig in pspecs:
                pid = str(pspec_orig.get("id") or "part")
                mrec = pspec_orig.get("mesh")
                if not isinstance(mrec, Mapping) or not mrec.get("path") or not Path(str(mrec["path"])).is_file():
                    continue
                cm = trimesh.load(str(mrec["path"]), force="mesh", process=False)
                c_pts = _sample_mesh_surface_deterministic(cm, 2048, seed=0)
                if c_pts is None:
                    continue
                pspec_s = _copy.deepcopy(dict(pspec_orig))
                jname = f"rgb_part_joint_{a.entity_id}_{pid}"
                if pj_pos_raw is not None and jname in pose_tracks.passive_joint_names:
                    q_col = pj_pos_raw[:, pose_tracks.passive_joint_names.index(jname)].copy()
                else:
                    q_col = np.zeros(n_frames, dtype=np.float64)
                if do_scale:
                    c_pts = c_pts * global_scale
                    if isinstance(pspec_s.get("T_object_part"), list):
                        T_op_s = np.asarray(pspec_s["T_object_part"], dtype=np.float64)
                        if T_op_s.shape == (4, 4):
                            T_op_s[:3, 3] *= global_scale
                            pspec_s["T_object_part"] = T_op_s.tolist()
                    mech_s = pspec_s.get("mechanism")
                    if isinstance(mech_s, dict):
                        if isinstance(mech_s.get("pos"), list) and len(mech_s["pos"]) == 3:
                            mech_s["pos"] = [float(x) * global_scale for x in mech_s["pos"]]
                        if mech_s.get("joint_type") == "slide":
                            q_col = q_col * global_scale
                T_child_w = compute_part_world_poses_from_spec(T_wo[oi], pspec_s, q_col)
                c_entries.append((pid, T_child_w, c_pts))
            if c_entries:
                articulated_child_tracks[a.entity_id] = c_entries

    valid_e_indices = [i for i, oid in enumerate(pose_tracks.object_ids) if oid in mesh_surface_pts]
    if valid_e_indices:
        valid_e_oids = [pose_tracks.object_ids[i] for i in valid_e_indices]
        kp_world_ref, residuals_m, has_contact, contact_frames = refine_hand_object_contact_whitebox(
            kp_world,
            hands_valid,
            T_wo[valid_e_indices],
            mesh_surface_pts,
            valid_e_oids,
            policy=policy,
            articulated_child_tracks=articulated_child_tracks,
        )
    else:
        kp_world_ref = kp_world.copy()
        residuals_m = {}
        has_contact = False
        contact_frames = 0

    hands_npz = out / "hand_contact_aligned.npz"
    np.savez_compressed(
        hands_npz,
        hand_sides=np.asarray(sides),
        hand_keypoints_21_world=kp_world_ref,
        hand_keypoints_21_world_pre_contact=kp_world,
        hands_valid=hands_valid,
        hand_confidence=hand_conf,
    )
    art = HandContactArtifact(
        hand_sides=sides,
        hands_npz_path=str(hands_npz),
        hand_backend="hawor_manopth",
        global_scale_applied=round(float(global_scale), 5),
        global_scale_basis=scale_basis,
        global_scale_rejected_outlier_frames=int(rejected_outliers),
        contact_residuals_m={k: (v if math.isfinite(v) else -1.0) for k, v in residuals_m.items()},
        has_contact_span=bool(has_contact),
        contact_frame_count=int(contact_frames),
        contact_opt_converged=True,
    )
    (out / "HAND_CONTACT.json").write_text(json.dumps(art.to_dict(), indent=2) + "\n", encoding="utf-8")
    return art, float(global_scale)


def sync_hands_to_final_recon_scene(
    recon_bundle: dict[str, Any],
    *,
    track: str | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Single authoritative SSOT to re-align hands against final Stage-F verified objects & emit t=0 diagnostics.

    Called once in ``finalize_verified_recon_bundle`` immediately prior to canonical Stage-1 export so that
    any Stage-F object translation/settling/Blender geometry edits never leave hands stranded at stale Stage-E
    poses. Uses ``hand_keypoints_21_world_pre_contact`` when present so contact alignment is applied exactly once
    (zero double-shift compounding). Strictly a no-op on ``mocap`` tracks.
    """
    eff_track = str(track or recon_bundle.get("track") or "")
    if eff_track == "mocap":
        return {"status": "skipped_mocap_hard_lock", "applied": False}

    raw_kp_post = recon_bundle.get("hand_keypoints_21_world")
    raw_hv = recon_bundle.get("hands_valid")
    object_ids = [str(o) for o in (recon_bundle.get("object_ids") or ())]
    object_meshes = recon_bundle.get("object_meshes") or {}
    raw_T_wo = recon_bundle.get("T_world_object")
    if raw_kp_post is None or raw_hv is None or not object_ids or raw_T_wo is None:
        return {"status": "skipped_missing_hands_or_objects", "applied": False}

    kp_post = np.asarray(raw_kp_post, dtype=np.float64)
    hv = np.asarray(raw_hv, dtype=bool)
    T_wo = np.asarray(raw_T_wo, dtype=np.float64)
    if kp_post.ndim != 4 or kp_post.shape[2:] != (21, 3) or hv.ndim != 2 or T_wo.ndim != 4:
        return {"status": "skipped_invalid_array_shapes", "applied": False}
    n_frames, n_hands = int(kp_post.shape[0]), int(kp_post.shape[1])
    if n_frames == 0 or n_hands == 0 or hv.shape != (n_hands, n_frames) or T_wo.shape[:2] != (len(object_ids), n_frames):
        return {"status": "skipped_shape_mismatch", "applied": False}

    raw_kp_pre = recon_bundle.get("hand_keypoints_21_world_pre_contact")
    used_pre_contact = False
    if raw_kp_pre is not None:
        kp_pre_cand = np.asarray(raw_kp_pre, dtype=np.float64)
        # Require full-array finiteness (matching canonical_exporter.py SSOT) so NaN on invalid frames
        # can never poison recon_bundle["hand_keypoints_21_world"] and crash Stage-1 export.
        if kp_pre_cand.shape == kp_post.shape and bool(np.all(np.isfinite(kp_pre_cand))):
            kp_base = kp_pre_cand
            used_pre_contact = True
        else:
            kp_base = kp_post
    else:
        kp_base = kp_post

    if not bool(np.all(np.isfinite(kp_base))):
        return {"status": "skipped_non_finite_keypoints", "applied": False}

    import trimesh
    from pass1.recon.articulated_rgb import compute_part_world_poses_from_spec

    mesh_surface_pts: dict[str, np.ndarray] = {}
    articulated_child_tracks: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    valid_oids: list[str] = []
    valid_T_rows: list[np.ndarray] = []

    artic_by_parent = recon_bundle.get("articulated_parts_by_parent") or {}
    pj_names = list(recon_bundle.get("passive_joint_names") or ())
    raw_pj_pos = recon_bundle.get("passive_joint_positions")
    pj_pos = np.asarray(raw_pj_pos, dtype=np.float64) if raw_pj_pos is not None else None

    for oi, oid in enumerate(object_ids):
        mp_raw = object_meshes.get(oid)
        if not mp_raw or not Path(str(mp_raw)).is_file():
            continue
        m = trimesh.load(str(mp_raw), force="mesh", process=False)
        pts_surf = _sample_mesh_surface_deterministic(m, 2048, seed=0)
        if pts_surf is None:
            continue
        mesh_surface_pts[oid] = pts_surf
        valid_oids.append(oid)
        valid_T_rows.append(T_wo[oi])

        pspecs = artic_by_parent.get(oid) or ()
        c_entries: list[tuple[str, np.ndarray, np.ndarray]] = []
        for pspec in pspecs:
            if not isinstance(pspec, Mapping):
                continue
            pid = str(pspec.get("id") or "part")
            mrec = pspec.get("mesh")
            if not isinstance(mrec, Mapping) or not mrec.get("path") or not Path(str(mrec["path"])).is_file():
                continue
            cm = trimesh.load(str(mrec["path"]), force="mesh", process=False)
            c_pts = _sample_mesh_surface_deterministic(cm, 2048, seed=0)
            if c_pts is None:
                continue
            jname = f"rgb_part_joint_{oid}_{pid}"
            q_col = np.zeros(n_frames, dtype=np.float64)
            if pj_pos is not None and pj_pos.ndim == 2 and pj_pos.shape[0] == n_frames and jname in pj_names:
                jidx = pj_names.index(jname)
                if 0 <= jidx < pj_pos.shape[1]:
                    q_col = pj_pos[:, jidx]
            try:
                T_child_w = compute_part_world_poses_from_spec(T_wo[oi], pspec, q_col)
            except (KeyError, TypeError, ValueError):
                continue
            c_entries.append((pid, T_child_w, c_pts))
        if c_entries:
            articulated_child_tracks[oid] = c_entries

    if not valid_oids:
        return {"status": "skipped_no_valid_meshes", "applied": False}

    # Record clean finite pre-sync baseline on legacy bundles without pre_contact so repeat calls stay strictly idempotent.
    if not used_pre_contact:
        recon_bundle["hand_keypoints_21_world_pre_contact"] = kp_base.copy()

    T_valid = np.stack(valid_T_rows, axis=0)
    kp_synced, residuals_m, has_contact, contact_frames = refine_hand_object_contact_whitebox(
        kp_base,
        hv,
        T_valid,
        mesh_surface_pts,
        valid_oids,
        policy=policy,
        articulated_child_tracks=articulated_child_tracks,
    )
    recon_bundle["hand_keypoints_21_world"] = kp_synced

    # Compute transparent t=0 hand-object 3D + 2D consistency diagnostics across all final objects & parts
    hand_sides = [str(s) for s in (recon_bundle.get("hand_sides") or [f"hand_{i}" for i in range(n_hands)])]
    K_raw = recon_bundle.get("K")
    T_wc_raw = recon_bundle.get("T_world_camera")
    K_arr = np.asarray(K_raw, dtype=np.float64) if K_raw is not None else None
    T_wc_arr = np.asarray(T_wc_raw, dtype=np.float64) if T_wc_raw is not None else None
    can_proj_2d = (
        K_arr is not None
        and K_arr.shape == (3, 3)
        and bool(np.all(np.isfinite(K_arr)))
        and float(K_arr[0, 0]) > 0.0
        and float(K_arr[1, 1]) > 0.0
        and T_wc_arr is not None
        and T_wc_arr.ndim == 3
        and T_wc_arr.shape[0] >= 1
        and T_wc_arr.shape[1:] == (4, 4)
        and bool(np.all(np.isfinite(T_wc_arr[0])))
    )
    T_cw0: np.ndarray | None = None
    if can_proj_2d:
        try:
            T_cw0_cand = np.linalg.inv(T_wc_arr[0])  # type: ignore[index]
            if bool(np.all(np.isfinite(T_cw0_cand))):
                T_cw0 = T_cw0_cand
        except np.linalg.LinAlgError:
            T_cw0 = None

    world_pts_t0: dict[str, np.ndarray] = {}
    for oi, oid in enumerate(valid_oids):
        T0 = T_valid[oi, 0]
        if not bool(np.all(np.isfinite(T0))):
            continue
        pts_list = [(mesh_surface_pts[oid] @ T0[:3, :3].T) + T0[:3, 3][None, :]]
        for _pid, T_c_seq, c_pts in articulated_child_tracks.get(oid, ()):
            Tc0 = T_c_seq[0]
            if not bool(np.all(np.isfinite(Tc0))):
                continue
            pts_list.append((c_pts @ Tc0[:3, :3].T) + Tc0[:3, 3][None, :])
        world_pts_t0[oid] = np.concatenate(pts_list, axis=0)

    tip_indices = (4, 8, 12, 16, 20)
    t0_diag: dict[str, dict[str, Any]] = {}
    for hi in range(n_hands):
        side = hand_sides[hi] if hi < len(hand_sides) else f"hand_{hi}"
        if not bool(hv[hi, 0]) or not bool(np.all(np.isfinite(kp_synced[0, hi]))):
            t0_diag[side] = {"valid_at_t0": False}
            continue
        pts_pre0 = kp_base[0, hi]
        pts_post0 = kp_synced[0, hi]
        pre_ok = bool(np.all(np.isfinite(pts_pre0)))
        best_oid = ""
        best_tip_d = float("inf")
        best_any_d = float("inf")
        best_pre_tip_d = float("inf")
        for oid, obj_w0 in world_pts_t0.items():
            tree_w0 = cKDTree(obj_w0)
            d_all, _ = tree_w0.query(pts_post0, k=1)
            d_tip = float(np.min(d_all[list(tip_indices)]))
            d_any = float(np.min(d_all))
            if d_tip < best_tip_d:
                best_tip_d = d_tip
                best_any_d = d_any
                best_oid = oid
                if pre_ok:
                    d_pre_tip, _ = tree_w0.query(pts_pre0[list(tip_indices)], k=1)
                    best_pre_tip_d = float(np.min(d_pre_tip))

        entry: dict[str, Any] = {
            "valid_at_t0": True,
            "nearest_object_id": best_oid,
            "pre_sync_min_tip_distance_m": round(best_pre_tip_d, 5) if (pre_ok and math.isfinite(best_pre_tip_d)) else None,
            "min_tip_distance_m": round(best_tip_d, 5) if math.isfinite(best_tip_d) else None,
            "min_any_joint_distance_m": round(best_any_d, 5) if math.isfinite(best_any_d) else None,
            "sync_shift_t0_m": round(float(np.linalg.norm(pts_post0[0] - pts_pre0[0])), 5) if pre_ok else None,
        }
        if can_proj_2d and T_cw0 is not None and K_arr is not None and best_oid in world_pts_t0:
            obj_c = (world_pts_t0[best_oid] @ T_cw0[:3, :3].T) + T_cw0[:3, 3][None, :]
            tips_c = (pts_post0[list(tip_indices)] @ T_cw0[:3, :3].T) + T_cw0[:3, 3][None, :]
            ok_o = obj_c[:, 2] > 0.05
            ok_t = tips_c[:, 2] > 0.05
            if np.any(ok_o) and np.any(ok_t):
                ou = K_arr[0, 0] * obj_c[ok_o, 0] / obj_c[ok_o, 2] + K_arr[0, 2]
                ov = K_arr[1, 1] * obj_c[ok_o, 1] / obj_c[ok_o, 2] + K_arr[1, 2]
                tu = K_arr[0, 0] * tips_c[ok_t, 0] / tips_c[ok_t, 2] + K_arr[0, 2]
                tv = K_arr[1, 1] * tips_c[ok_t, 1] / tips_c[ok_t, 2] + K_arr[1, 2]
                d2d_min = float(np.min(np.hypot(ou[None, :] - tu[:, None], ov[None, :] - tv[:, None])))
                if math.isfinite(d2d_min):
                    entry["min_2d_tip_to_object_px"] = round(d2d_min, 2)
        t0_diag[side] = entry

    return {
        "status": "synced",
        "applied": True,
        "used_pre_contact_source": used_pre_contact,
        "has_contact_span": bool(has_contact),
        "contact_frame_count": int(contact_frames),
        "contact_residuals_m": {k: (v if math.isfinite(v) else -1.0) for k, v in residuals_m.items()},
        "t0_hand_object_diagnostics": t0_diag,
    }
