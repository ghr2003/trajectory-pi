"""White-box mocap track observability & event-level causal excitation audit (Layer-A).

Design guarantees:
- Strictly read-only diagnostic audit: NEVER mutates, smooths, or overwrites raw source poses,
  and NEVER creates downstream evaluation/bridge exemption loopholes.
- Zero dataset, category, or object-name hardcoding; zero arbitrary hidden magic constants.
- NaN/Inf safe across every pose operation: non-finite poses are masked out before any
  ``Rotation.from_matrix`` or ``cKDTree`` call.
- Eliminates synthetic/simulation/deadband false positives via the **Stationary-Peer Live Sensor
  Noise Witness**: a contiguous exact numerical zero-order-hold (ZOH) run is flagged as
  ``sensor_zoh_dropout`` ONLY when another *stationary* object in the exact same time window
  exhibits live sub-millimeter sensor micro-jitter (proving a noisy optical sensor source rather
  than noiseless simulation or global deadband filtering) AND the target itself exhibits live
  sensor noise outside its ZOH runs.
- Local stationary-plateau anchoring for dropout-boundary excursions preserves bimodal resting
  plateaus (e.g. a real hinge resting at 45 deg before ZOH) while isolating unforced occlusion
  drifts adjacent to ZOH boundaries.
- Event-level Newtonian causal excitation checks (Cause 1: hand proximity/contact; Cause 2:
  actively forced or macroscopically moving third-object surface contact; Cause 3: parent
  CoM/external-actor inertial or gravity-tilt forcing; Cause 4: directional motion already
  underway at t=0) protect ballistic/inertial hinges while exposing unforced glitches and
  zero-SNR optical jitter.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .mechanism_fit import compute_relative_trajectory


TRACK_OBSERVABILITY_AUDIT_SCHEMA = "pass1.track_observability_audit.v1"


@dataclass(frozen=True)
class TrackObservabilityConfig:
    """Publicly auditable physical & numerical bounds for track observability and causal forcing.

    Every parameter maps to an explicit numerical precision floor, an existing SSOT tolerance, or
    a stated physical/kinematic derivation:
    - ``zoh_pos_eps_m = 1e-9``, ``zoh_rot_eps_rad = 1e-9``: numerical equality tolerance for
      exact repeated 4x4 poses (4+ orders of magnitude below real optical tracking noise).
    - ``min_zoh_duration_s = 0.25``, ``min_zoh_run_frames = 5``: minimum sustained freeze length
      (>= 1/4 s and >= 5 steps) distinguishing tracker lockout from isolated single-frame repeats.
    - ``live_noise_pos_min_m = 1e-6``, ``live_noise_rot_min_rad = 1e-6``: sub-millimeter /
      sub-milliradian floor identifying active optical sensor micro-jitter on stationary peers.
    - ``peer_stationary_max_disp_m = 0.010``, ``peer_stationary_max_rot_rad = 5 deg``: shared
      with ``RigidAttachmentConfig.max_rel_pos_max_m / max_rel_rot_max_rad`` so a moving object
      in a noiseless synthetic animation can never act as a stationary sensor-noise witness.
    - ``peer_live_step_min_fraction = 0.80``, ``target_live_step_min_fraction = 0.20``: a live
      optical tracker updates on virtually every frame (>= 80% on stationary peer; >= 20% on
      target outside ZOH runs to rule out globally quantized/deadbanded targets).
    - ``max_inter_zoh_flicker_s = 1.0``: maximum brief re-acquisition flicker (< 1 s) strictly
      trapped between two proven ZOH dropout runs of the same object.
    - ``precursor_window_s = 0.50``, ``min_plateau_duration_s = 0.50``: 0.5 s Newtonian impulse
      precursor & calm stationary-plateau window (matches typical human contact-to-motion lead
      and exceeds transient pre-occlusion drift spikes while remaining shorter than steady rests).
    - ``hand_contact_reach_m = 0.060``: conservative hand-keypoint-to-surface proximity envelope
      (40 mm ``RigidAttachmentConfig.hand_clear_distance_m`` + 20 mm keypoint-to-skin margin).
    - ``other_object_contact_gap_m = 0.020``: shared with ``AutoMechanismDiscoveryConfig.max_surface_gap_p99_m``.
    - ``parent_forcing_disp_m = 0.020``, ``parent_forcing_rot_rad = 5 deg``: shared with
      ``RigidAttachmentConfig`` co-motion displacement / tilt bounds.
    - ``boundary_baseline_pos_m = 0.006``, ``boundary_baseline_rot_rad = 3 deg``: shared with
      ``RigidAttachmentConfig`` Gate-2 rigid noise bounds.
    - ``static_body_step_pos_m = 0.003``, ``static_body_step_rot_rad = 1 deg``: per-step calm
      parent stationarity bounds (half of Gate-2 pos bound / one-third of Gate-2 rot bound).
    - ``plateau_inlier_quantile = 0.90``: robust plateau spread quantile (tolerates isolated
      1-frame optical jitter inside a calm resting plateau without masking sustained ramps).
    - ``max_boundary_walk_s = 5.0``: upper horizon for walking back/forward from a ZOH boundary
      to locate the preceding/following calm stationary plateau or ballistic push onset.
    - ``monotonic_step_eps_rad = 1e-3``, ``monotonic_step_eps_m = 1e-4``: unit-separated minimum
      monotonic step floors (~0.06 deg for hinges, 0.1 mm for slides) for onset/exit backtracking.
    - ``excursion_margin_ratio = 0.50``: half of ``min_excitation``; by triangle inequality, any
      unforced trajectory without a certified excursion outside ``+-0.5 * min_excitation`` has
      strictly ``< min_excitation`` causal span.
    - ``cause4_min_progress_ratio = 0.50``, ``cause4_min_directionality_ratio = 0.50``: Cause-4
      initial motion must progress monotonically toward ``q_med`` by >= ``0.5 * min_excitation``
      and >= 50% of its initial peak-to-peak span (blocks zero-mean stationary noise hijack).
    - ``min_rest_segment_frames = 10``: minimum contiguous calm unhanded frames per rest segment
      for estimating ``within_rest_noise_span`` (matches ``RigidAttachmentConfig.min_unhanded_static_noise_frames``).
    - ``min_observable_fraction = 0.60``: fail-closed minimum observable coverage (majority of
      trajectory must be genuinely observed before certifying HIGH_CONF or rigid_attached).
    """

    # Exact numerical ZOH detection
    zoh_pos_eps_m: float = 1e-9
    zoh_rot_eps_rad: float = 1e-9
    min_zoh_duration_s: float = 0.25
    min_zoh_run_frames: int = 5

    # Stationary-peer live sensor noise witness (prevents simulation / deadband false positives)
    live_noise_pos_min_m: float = 1e-6
    live_noise_rot_min_rad: float = 1e-6
    peer_stationary_max_disp_m: float = 0.010
    peer_stationary_max_rot_rad: float = math.radians(5.0)
    peer_live_step_min_fraction: float = 0.80
    target_live_step_min_fraction: float = 0.20

    # Brief live flicker island strictly trapped between two proven ZOH runs of the same object
    max_inter_zoh_flicker_s: float = 1.0

    # Event-level Newtonian forcing witnesses & local-plateau dropout-boundary walk
    precursor_window_s: float = 0.50
    min_plateau_duration_s: float = 0.50
    plateau_inlier_quantile: float = 0.90
    hand_contact_reach_m: float = 0.060
    other_object_contact_gap_m: float = 0.020
    parent_forcing_disp_m: float = 0.020
    parent_forcing_rot_rad: float = math.radians(5.0)
    boundary_baseline_pos_m: float = 0.006
    boundary_baseline_rot_rad: float = math.radians(3.0)
    static_body_step_pos_m: float = 0.003
    static_body_step_rot_rad: float = math.radians(1.0)
    max_boundary_walk_s: float = 5.0

    # Gate-4 causal excitation & within-rest noise SNR
    monotonic_step_eps_rad: float = 1e-3
    monotonic_step_eps_m: float = 1e-4
    excursion_margin_ratio: float = 0.50
    cause4_min_progress_ratio: float = 0.50
    cause4_min_directionality_ratio: float = 0.50
    min_rest_segment_frames: int = 10

    # Minimum observable fraction required before accepting HIGH_CONF or rigid_attached
    min_observable_fraction: float = 0.60

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def has_effective_forcing_channels(
    contact: np.ndarray | None,
    hand_keypoints_21: np.ndarray | None,
) -> bool:
    """SSOT predicate checking whether genuine non-empty forcing observations are available.

    Rejects empty arrays, all-``-1`` unlabelled contact sentinels, and all-``NaN`` keypoint arrays
    so absent forcing data can never impersonate confirmed unhanded stillness.
    """
    if contact is not None:
        c_arr = np.asarray(contact)
        if c_arr.size > 0 and bool(np.any(c_arr >= 0)):
            return True
    if hand_keypoints_21 is not None:
        k_arr = np.asarray(hand_keypoints_21, dtype=np.float64)
        if k_arr.size > 0 and k_arr.shape[-1] == 3:
            pts = k_arr.reshape(-1, 3)
            if bool(np.any(np.all(np.isfinite(pts), axis=1))):
                return True
    return False


def _finite_pose_mask(poses: np.ndarray) -> np.ndarray:
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        return np.zeros(len(arr), dtype=bool)
    return np.all(np.isfinite(arr), axis=(1, 2))


def _step_deltas(
    poses: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return NaN-safe consecutive step deltas ``(dp_m, da_rad)`` of length ``max(0, T - 1)``.

    Steps where either endpoint is non-finite or marked invalid receive ``(np.inf, np.inf)`` so
    ``Rotation.from_matrix`` never sees NaN/Inf matrices and invalid steps never trigger ZOH.
    """
    arr = np.asarray(poses, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    fin = _finite_pose_mask(arr)
    if valid_mask is not None and len(valid_mask) == n:
        fin = fin & np.asarray(valid_mask, dtype=bool)
    step_ok = fin[:-1] & fin[1:]
    dp = np.full(n - 1, np.inf, dtype=np.float64)
    da = np.full(n - 1, np.inf, dtype=np.float64)
    ok_idx = np.flatnonzero(step_ok)
    if len(ok_idx) > 0:
        dp[ok_idx] = np.linalg.norm(arr[ok_idx + 1, :3, 3] - arr[ok_idx, :3, 3], axis=1)
        dR = np.einsum("tij,tkj->tik", arr[ok_idx + 1, :3, :3], arr[ok_idx, :3, :3])
        da[ok_idx] = np.linalg.norm(Rotation.from_matrix(dR).as_rotvec(), axis=1)
    return dp, da


def compute_stationary_body_mask(
    poses: np.ndarray,
    *,
    max_step_pos_m: float,
    max_step_rot_rad: float,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """SSOT boolean mask of frames where a rigid body is locally stationary (NaN-safe).

    Shared by ``track_observability.py`` and ``rigid_attachment.py`` so both use one exact
    stationarity definition with zero code duplication.
    """
    arr = np.asarray(poses, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=bool)
    fin = _finite_pose_mask(arr)
    if valid_mask is not None and len(valid_mask) == n:
        fin = fin & np.asarray(valid_mask, dtype=bool)
    if n == 1:
        return fin.copy()
    dp, da = _step_deltas(arr, valid_mask=fin)
    step_st = np.isfinite(dp) & np.isfinite(da) & (dp <= float(max_step_pos_m)) & (da <= float(max_step_rot_rad))
    out = np.zeros(n, dtype=bool)
    out[0] = bool(step_st[0])
    out[-1] = bool(step_st[-1])
    if n > 2:
        out[1:-1] = step_st[:-1] & step_st[1:]
    out &= fin
    return out


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``[(start, end), ...]`` index intervals where ``mask`` is True."""
    m = np.asarray(mask, dtype=bool).reshape(-1)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, val in enumerate(m):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(m) - 1))
    return runs


def mask_to_inclusive_ranges(mask: np.ndarray) -> list[list[int]]:
    """Convert boolean frame mask into compact JSON-serializable inclusive ``[[start, end], ...]``."""
    return [[int(s), int(e)] for s, e in _contiguous_true_runs(mask)]


def inclusive_ranges_to_mask(ranges: Sequence[Sequence[int]], n_frames: int) -> np.ndarray:
    """Reconstruct boolean frame mask of length ``n_frames`` from inclusive ``[[start, end], ...]``."""
    n = int(n_frames)
    mask = np.zeros(n, dtype=bool)
    for item in ranges:
        if len(item) != 2:
            raise ValueError(f"Expected [start, end] frame range, got {item!r}")
        s, e = int(item[0]), int(item[1])
        if s < 0 or e >= n or e < s:
            raise ValueError(f"Frame range [{s}, {e}] out of bounds for n_frames={n}")
        mask[s : e + 1] = True
    return mask


def _resolve_timestamps(n_frames: int, timestamps: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Return monotonic timestamp array ``t[n_frames]`` and median frame step ``dt_s``."""
    if timestamps is not None and len(timestamps) == n_frames:
        t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if n_frames >= 2 and bool(np.all(np.isfinite(t))):
            diffs = np.diff(t)
            pos = diffs[diffs > 1e-9]
            dt = float(np.median(pos)) if len(pos) > 0 else (1.0 / 30.0)
            return t, dt
        if n_frames == 1 and bool(np.all(np.isfinite(t))):
            return t, 1.0 / 30.0
    dt = 1.0 / 30.0
    return np.arange(n_frames, dtype=np.float64) * dt, dt


def compute_unhanded_mask(
    *,
    child_idx: int | None,
    child_poses: np.ndarray,
    child_pts_local: np.ndarray | None,
    contact: np.ndarray | None,
    hand_keypoints_21: np.ndarray | None,
    clear_dist_m: float,
    use_surface_proximity_when_contact_present: bool = False,
) -> np.ndarray:
    """SSOT boolean mask of frames where ``child`` has NO hand contact / proximity (NaN-safe).

    Non-finite object pose frames are marked ``False`` (cannot be confirmed unhanded).
    When explicit binary ``contact`` labels are present (non-negative entries), marks frames with
    ``contact[:, :, child_idx] == 1`` as handed. When ``use_surface_proximity_when_contact_present``
    is True (used by causal forcing checks so unlabelled near-contacts cannot slip through) or when
    explicit contact labels are absent, also checks 3D hand-keypoint distance to the child surface
    points (or child origin if surface points are omitted).
    """
    poses = np.asarray(child_poses, dtype=np.float64)
    n = len(poses)
    mask = _finite_pose_mask(poses)
    has_explicit_contact = False
    if (
        contact is not None
        and child_idx is not None
        and contact.ndim == 3
        and contact.shape[0] == n
        and 0 <= child_idx < contact.shape[2]
    ):
        c_col = contact[:, :, child_idx]
        if c_col.size > 0 and bool(np.any(c_col >= 0)):
            has_explicit_contact = True
            mask &= np.all(c_col != 1, axis=1)

    need_kp_check = (not has_explicit_contact) or bool(use_surface_proximity_when_contact_present)
    if (
        need_kp_check
        and hand_keypoints_21 is not None
        and len(hand_keypoints_21) == n
        and np.asarray(hand_keypoints_21).size > 0
    ):
        pts_l = None if child_pts_local is None else np.asarray(child_pts_local, dtype=np.float64)
        for t in range(n):
            if not mask[t]:
                continue
            kps = np.asarray(hand_keypoints_21[t], dtype=np.float64).reshape(-1, 3)
            if len(kps) == 0:
                continue
            finite = np.all(np.isfinite(kps), axis=1)
            if not np.any(finite):
                continue
            kf = kps[finite]
            R = poses[t, :3, :3]
            p = poses[t, :3, 3]
            if pts_l is not None and len(pts_l) > 0:
                pts_w = pts_l @ R.T + p[None, :]
                dmin = float(cKDTree(pts_w).query(kf, k=1)[0].min())
            else:
                dmin = float(np.min(np.linalg.norm(kf - p[None, :], axis=1)))
            if dmin < float(clear_dist_m):
                mask[t] = False
    return mask


def audit_track_observability(
    object_ids: Sequence[str],
    object_poses: np.ndarray | Mapping[str, np.ndarray],
    *,
    object_valid: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    config: TrackObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Audit per-object track observability (upstream validity + peer-witnessed ZOH dropouts).

    Returns a dictionary containing both JSON-serializable audit fields AND in-memory boolean masks
    under ``_masks_by_obj`` (stripped cleanly by ``serialize_observability_audit``).
    """
    cfg = config if config is not None else TrackObservabilityConfig()
    oids = [str(o) for o in object_ids]
    if isinstance(object_poses, Mapping):
        if not oids:
            oids = sorted(str(k) for k in object_poses.keys())
        n_frames = min(int(np.asarray(object_poses[oid]).shape[0]) for oid in oids) if oids else 0
        poses_arr = (
            np.stack([np.asarray(object_poses[oid], dtype=np.float64)[:n_frames] for oid in oids], axis=1)
            if oids and n_frames > 0
            else np.zeros((0, len(oids), 4, 4), dtype=np.float64)
        )
    else:
        poses_arr = np.asarray(object_poses, dtype=np.float64)
        n_frames = int(poses_arr.shape[0]) if poses_arr.ndim == 4 else 0

    n_obj = len(oids)
    t_arr, dt_s = _resolve_timestamps(n_frames, timestamps)
    min_run_steps = max(int(cfg.min_zoh_run_frames), int(math.ceil(float(cfg.min_zoh_duration_s) / max(dt_s, 1e-6))))

    if object_valid is not None and np.asarray(object_valid).shape == (n_frames, n_obj):
        up_valid = np.asarray(object_valid, dtype=bool).copy()
    else:
        up_valid = np.ones((n_frames, n_obj), dtype=bool)
    # Mark non-finite poses as upstream invalid BEFORE any rotation math
    if n_frames > 0 and n_obj > 0:
        finite_pose = np.all(np.isfinite(poses_arr), axis=(2, 3))
        up_valid &= finite_pose

    live_step_list: list[np.ndarray] = []
    zoh_step_list: list[np.ndarray] = []
    for oi in range(n_obj):
        dp, da = (
            _step_deltas(poses_arr[:, oi], valid_mask=up_valid[:, oi])
            if n_frames >= 2
            else (np.zeros(0), np.zeros(0))
        )
        fin_step = np.isfinite(dp) & np.isfinite(da)
        live_step_list.append(
            fin_step & ((dp >= float(cfg.live_noise_pos_min_m)) | (da >= float(cfg.live_noise_rot_min_rad)))
        )
        zoh_step_list.append(
            fin_step & (dp <= float(cfg.zoh_pos_eps_m)) & (da <= float(cfg.zoh_rot_eps_rad))
        )

    def _stationary_noisy_peer_for_window(target_oi: int, s_frame: int, e_frame: int) -> str | None:
        """Return peer object_id proving live noisy optical tracking during [s_frame, e_frame]."""
        if e_frame <= s_frame:
            return None
        for pj in range(n_obj):
            if pj == target_oi:
                continue
            if not bool(np.all(up_valid[s_frame : e_frame + 1, pj])):
                continue
            p_win = poses_arr[s_frame : e_frame + 1, pj]
            # Peer must be physically stationary over this window (eliminates synthetic moving peers!)
            disp_max = float(np.max(np.linalg.norm(p_win[:, :3, 3] - p_win[0, :3, 3], axis=1)))
            if disp_max > float(cfg.peer_stationary_max_disp_m):
                continue
            r_rel = np.einsum("tij,jk->tik", p_win[:, :3, :3], p_win[0, :3, :3].T)
            rot_max = float(np.max(np.linalg.norm(Rotation.from_matrix(r_rel).as_rotvec(), axis=1)))
            if rot_max > float(cfg.peer_stationary_max_rot_rad):
                continue
            # Yet peer still has continuous sub-millimeter / sub-milliradian optical micro-jitter!
            live_frac = float(np.mean(live_step_list[pj][s_frame:e_frame]))
            if live_frac >= float(cfg.peer_live_step_min_fraction):
                return oids[pj]
        return None

    per_object_audit: dict[str, dict[str, Any]] = {}
    masks_by_obj: dict[str, dict[str, np.ndarray]] = {}
    any_noisy_peer_witness = False

    for oi, oid in enumerate(oids):
        zoh_mask = np.zeros(n_frames, dtype=bool)
        flicker_mask = np.zeros(n_frames, dtype=bool)
        zoh_runs_doc: list[dict[str, Any]] = []
        flicker_runs_doc: list[dict[str, Any]] = []

        if n_frames >= 2:
            step_valid = up_valid[:-1, oi] & up_valid[1:, oi]
            cand_zoh_steps = zoh_step_list[oi] & step_valid
            non_zoh_steps = (~cand_zoh_steps) & step_valid
            target_live_frac = (
                float(np.mean(live_step_list[oi][non_zoh_steps])) if bool(np.any(non_zoh_steps)) else 0.0
            )
            if target_live_frac >= float(cfg.target_live_step_min_fraction):
                for s_step, e_step in _contiguous_true_runs(cand_zoh_steps):
                    run_len = e_step - s_step + 1
                    if run_len < min_run_steps:
                        continue
                    f_start = s_step + 1
                    f_end = e_step + 1
                    peer_id = _stationary_noisy_peer_for_window(oi, s_step, f_end)
                    if peer_id is None:
                        continue
                    any_noisy_peer_witness = True
                    zoh_mask[f_start : f_end + 1] = True
                    zoh_runs_doc.append(
                        {
                            "frame_range": [int(f_start), int(f_end)],
                            "time_range_s": [round(float(t_arr[f_start]), 4), round(float(t_arr[f_end]), 4)],
                            "n_frames": int(f_end - f_start + 1),
                            "stationary_noisy_peer": peer_id,
                        }
                    )

            # Bridge tiny live flicker islands strictly trapped between two proven ZOH runs of SAME object
            zoh_frame_runs = _contiguous_true_runs(zoh_mask)
            for idx_r in range(len(zoh_frame_runs) - 1):
                gap_s = zoh_frame_runs[idx_r][1] + 1
                gap_e = zoh_frame_runs[idx_r + 1][0] - 1
                if gap_e >= gap_s:
                    gap_dur_s = float(t_arr[gap_e] - t_arr[gap_s]) + dt_s
                    if gap_dur_s <= float(cfg.max_inter_zoh_flicker_s):
                        flicker_mask[gap_s : gap_e + 1] = True
                        flicker_runs_doc.append(
                            {
                                "frame_range": [int(gap_s), int(gap_e)],
                                "time_range_s": [round(float(t_arr[gap_s]), 4), round(float(t_arr[gap_e]), 4)],
                                "n_frames": int(gap_e - gap_s + 1),
                                "duration_s": round(gap_dur_s, 4),
                            }
                        )

        base_obs = up_valid[:, oi] & (~zoh_mask) & (~flicker_mask)
        masks_by_obj[oid] = {
            "upstream_valid": up_valid[:, oi],
            "sensor_zoh_dropout": zoh_mask,
            "inter_zoh_flicker": flicker_mask,
            "base_observable": base_obs,
        }
        per_object_audit[oid] = {
            "n_frames_total": int(n_frames),
            "n_upstream_invalid": int(np.sum(~up_valid[:, oi])),
            "n_sensor_zoh_dropout": int(np.sum(zoh_mask)),
            "n_inter_zoh_flicker": int(np.sum(flicker_mask)),
            "n_base_observable": int(np.sum(base_obs)),
            "base_observable_fraction": round(float(np.mean(base_obs)) if n_frames > 0 else 1.0, 6),
            "zoh_dropout_runs": zoh_runs_doc,
            "inter_zoh_flicker_runs": flicker_runs_doc,
        }

    # Read-only diagnostic: detect synchronized all-object freezes (kept out of zoh_mask to preserve
    # zero false positives on noiseless simulation / global deadband clips, but surfaced for audit).
    simultaneous_freeze_runs: list[dict[str, Any]] = []
    if n_obj >= 2 and n_frames >= 2:
        all_zoh_steps = np.ones(n_frames - 1, dtype=bool)
        any_prior_live_noise = False
        for oi in range(n_obj):
            step_v = up_valid[:-1, oi] & up_valid[1:, oi]
            all_zoh_steps &= zoh_step_list[oi] & step_v
            if bool(np.any(live_step_list[oi] & step_v)):
                any_prior_live_noise = True
        if any_prior_live_noise:
            for s_step, e_step in _contiguous_true_runs(all_zoh_steps):
                if (e_step - s_step + 1) >= min_run_steps:
                    f_s, f_e = s_step + 1, e_step + 1
                    simultaneous_freeze_runs.append(
                        {
                            "frame_range": [int(f_s), int(f_e)],
                            "time_range_s": [round(float(t_arr[f_s]), 4), round(float(t_arr[f_e]), 4)],
                            "n_frames": int(f_e - f_s + 1),
                        }
                    )

    return {
        "schema": TRACK_OBSERVABILITY_AUDIT_SCHEMA,
        "config": cfg.to_dict(),
        "n_frames_total": int(n_frames),
        "dt_median_s": round(float(dt_s), 6),
        "min_zoh_run_steps": int(min_run_steps),
        "is_noisy_sensor_source": bool(any_noisy_peer_witness),
        "simultaneous_all_object_freeze_runs": simultaneous_freeze_runs,
        "objects": per_object_audit,
        "_masks_by_obj": masks_by_obj,
        "_timestamps": t_arr,
    }


def serialize_observability_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable view of an observability audit (strips private numpy masks)."""
    return {k: v for k, v in audit.items() if not str(k).startswith("_")}


def _points_min_distance_frame(
    pose_a: np.ndarray,
    pts_a_local: np.ndarray | None,
    pose_b: np.ndarray,
    pts_b_local: np.ndarray | None,
    gap_bound_m: float,
) -> float:
    """Fast AABB-screened exact minimum 3D surface distance between two objects at one finite frame."""
    if not (bool(np.all(np.isfinite(pose_a))) and bool(np.all(np.isfinite(pose_b)))):
        return float("inf")
    aR, ap = pose_a[:3, :3], pose_a[:3, 3]
    bR, bp = pose_b[:3, :3], pose_b[:3, 3]
    if pts_a_local is not None and pts_b_local is not None and len(pts_a_local) > 0 and len(pts_b_local) > 0:
        aw = pts_a_local @ aR.T + ap[None, :]
        bw = pts_b_local @ bR.T + bp[None, :]
        gx = max(float(aw[:, 0].min() - bw[:, 0].max()), float(bw[:, 0].min() - aw[:, 0].max()), 0.0)
        gy = max(float(aw[:, 1].min() - bw[:, 1].max()), float(bw[:, 1].min() - aw[:, 1].max()), 0.0)
        gz = max(float(aw[:, 2].min() - bw[:, 2].max()), float(bw[:, 2].min() - aw[:, 2].max()), 0.0)
        aabb_gap = math.sqrt(gx * gx + gy * gy + gz * gz)
        if aabb_gap > float(gap_bound_m):
            return aabb_gap
        return float(cKDTree(bw).query(aw, k=1)[0].min())
    return float(np.linalg.norm(ap - bp))


def _body_com_world_disp(
    poses_win: np.ndarray,
    pts_local: np.ndarray | None,
) -> tuple[float, float]:
    """Return ``(max_com_disp_m, max_rot_rad)`` over finite frames in ``poses_win`` (origin-invariant)."""
    fin = _finite_pose_mask(poses_win)
    if int(np.sum(fin)) < 2:
        return 0.0, 0.0
    pw = poses_win[fin]
    if pts_local is not None and len(pts_local) > 0:
        com_l = np.mean(np.asarray(pts_local, dtype=np.float64), axis=0)
    else:
        com_l = np.zeros(3, dtype=np.float64)
    com_w = np.einsum("tij,j->ti", pw[:, :3, :3], com_l) + pw[:, :3, 3]
    disp = float(np.max(np.linalg.norm(com_w - com_w[0:1], axis=1)))
    r_rel = np.einsum("tij,jk->tik", pw[:, :3, :3], pw[0, :3, :3].T)
    rot = float(np.max(np.linalg.norm(Rotation.from_matrix(r_rel).as_rotvec(), axis=1)))
    return disp, rot


def _interval_has_physical_forcing(
    *,
    start_idx: int,
    end_idx: int,
    timestamps: np.ndarray,
    parent_poses: np.ndarray,
    child_poses: np.ndarray,
    parent_pts_local: np.ndarray | None,
    child_pts_local: np.ndarray | None,
    unhanded_child_strict: np.ndarray,
    unhanded_parent_strict: np.ndarray | None,
    other_objects: Sequence[tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]],
    cfg: TrackObservabilityConfig,
) -> tuple[bool, list[str]]:
    """Check exhaustive Newtonian forcing witnesses across ``[t(start) - precursor, t(end)]``.

    - Cause 1: Hand contact or proximity to child.
    - Cause 3: Parent inertial / gravity-tilt forcing (origin-invariant parent CoM displacement
      or rotation backed by external forcing on parent: hand or actively moving third object).
      Untouched stationary parent rotational jitter in place cannot certify Cause 3.
    - Cause 2: Actively forced or macroscopically moving third object contacting child (checked
      every finite frame via fast AABB screening + exact cKDTree; untouched stationary neighbors
      cannot impart work).
    """
    n = len(timestamps)
    if n == 0 or end_idx < start_idx:
        return False, []
    t_lo = float(timestamps[start_idx]) - float(cfg.precursor_window_s)
    win_start = int(np.searchsorted(timestamps, t_lo, side="left"))
    win_start = max(0, min(win_start, start_idx))
    win_end = min(n - 1, max(end_idx, start_idx))

    reasons: list[str] = []

    # Cause 1: Hand contact or surface proximity to child (only on finite child frames)
    c_fin_win = _finite_pose_mask(child_poses[win_start : win_end + 1])
    if bool(np.any(c_fin_win & (~unhanded_child_strict[win_start : win_end + 1]))):
        reasons.append("cause1_hand_contact_or_proximity")

    # Cause 3: Parent inertial / gravity-tilt forcing (measured at parent geometric CoM!)
    p_win = parent_poses[win_start : win_end + 1]
    if not reasons and len(p_win) >= 2:
        p_disp, p_rot = _body_com_world_disp(p_win, parent_pts_local)
        if p_disp >= float(cfg.parent_forcing_disp_m) or p_rot >= float(cfg.parent_forcing_rot_rad):
            p_fin_win = _finite_pose_mask(p_win)
            parent_externally_forced = (
                unhanded_parent_strict is None
                or bool(np.any(p_fin_win & (~unhanded_parent_strict[win_start : win_end + 1])))
            )
            # Without external contact, only genuine macroscopic CoM translation (e.g. freefall /
            # rolling >= parent_forcing_disp_m) certifies parent forcing — NEVER pure in-place jitter!
            parent_macro_translation = p_disp >= float(cfg.parent_forcing_disp_m)
            if not parent_externally_forced and not parent_macro_translation and other_objects:
                for _, o_poses, o_pts, o_unh in other_objects:
                    o_win = o_poses[win_start : win_end + 1]
                    o_disp, o_rot = _body_com_world_disp(o_win, o_pts)
                    o_fin = _finite_pose_mask(o_win)
                    o_hand_forced = o_unh is not None and bool(np.any(o_fin & (~o_unh[win_start : win_end + 1])))
                    # By Newton's laws, a motionless third object (e.g. a stationary container resting
                    # beneath parent while a hand approaches its rim) cannot impart momentum to parent.
                    o_moving = (o_disp >= float(cfg.parent_forcing_disp_m)) or (
                        o_hand_forced and o_rot >= float(cfg.parent_forcing_rot_rad)
                    )
                    if not o_moving:
                        continue
                    for k in range(win_start, win_end + 1):
                        d_min = _points_min_distance_frame(
                            parent_poses[k], parent_pts_local, o_poses[k], o_pts, float(cfg.other_object_contact_gap_m)
                        )
                        if d_min <= float(cfg.other_object_contact_gap_m):
                            parent_externally_forced = True
                            break
                    if parent_externally_forced:
                        break
            if parent_externally_forced or parent_macro_translation:
                reasons.append(f"cause3_parent_motion(com_disp={p_disp:.4f}m,rot={math.degrees(p_rot):.2f}deg)")

    # Cause 2: Actively moving third object contacting child (every finite frame!)
    if not reasons and other_objects:
        for oi_id, o_poses, o_pts, o_unh in other_objects:
            o_win = o_poses[win_start : win_end + 1]
            o_disp, o_rot = _body_com_world_disp(o_win, o_pts)
            o_fin = _finite_pose_mask(o_win)
            o_hand_forced = o_unh is not None and bool(np.any(o_fin & (~o_unh[win_start : win_end + 1])))
            # Stationary third object cannot impart work to drive a previously stationary child!
            o_active = bool(
                (o_disp >= float(cfg.parent_forcing_disp_m))
                or (o_hand_forced and o_rot >= float(cfg.parent_forcing_rot_rad))
            )
            if not o_active:
                continue
            hit = False
            for k in range(win_start, win_end + 1):
                d_min = _points_min_distance_frame(
                    child_poses[k], child_pts_local, o_poses[k], o_pts, float(cfg.other_object_contact_gap_m)
                )
                if d_min <= float(cfg.other_object_contact_gap_m):
                    hit = True
                    break
            if hit:
                reasons.append(f"cause2_active_third_object_contact({oi_id})")
                break

    return bool(reasons), reasons


def _is_calm_relative_plateau(
    rel_obs: np.ndarray,
    com_obs: np.ndarray,
    idx_slice: np.ndarray,
    cfg: TrackObservabilityConfig,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Check whether relative poses on ``idx_slice`` form a locally stationary plateau.

    Returns ``(is_calm, R_anchor, com_anchor)`` using robust quantile spread so isolated 1-frame
    optical jitter inside a calm plateau is tolerated while sustained drifts are rejected.
    """
    R_seg = rel_obs[idx_slice, :3, :3]
    c_seg = com_obs[idx_slice]
    R_anc = Rotation.from_matrix(R_seg).mean().as_matrix()
    c_anc = np.median(c_seg, axis=0)
    rot_dev = np.linalg.norm(
        Rotation.from_matrix(np.einsum("tij,kj->tik", R_seg, R_anc)).as_rotvec(),
        axis=1,
    )
    pos_dev = np.linalg.norm(c_seg - c_anc[None, :], axis=1)
    q = float(cfg.plateau_inlier_quantile)
    calm = (
        float(np.quantile(rot_dev, q)) <= float(cfg.boundary_baseline_rot_rad)
        and float(np.median(rot_dev)) <= 0.5 * float(cfg.boundary_baseline_rot_rad)
        and float(np.quantile(pos_dev, q)) <= float(cfg.boundary_baseline_pos_m)
        and float(np.median(pos_dev)) <= 0.5 * float(cfg.boundary_baseline_pos_m)
    )
    return bool(calm), R_anc, c_anc


def _build_other_object_witnesses(
    *,
    parent_id: str,
    child_id: str,
    object_ids: Sequence[str],
    poses_by_obj: Mapping[str, np.ndarray],
    n_frames: int,
    surface_pts_by_obj: Mapping[str, np.ndarray] | None,
    contact: np.ndarray | None,
    hand_keypoints_21: np.ndarray | None,
    cfg: TrackObservabilityConfig,
) -> list[tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]]:
    other_objs: list[tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
    oids_list = [str(o) for o in object_ids]
    for oi_idx, oid in enumerate(oids_list):
        if oid in (parent_id, child_id) or oid not in poses_by_obj:
            continue
        o_poses = np.asarray(poses_by_obj[oid], dtype=np.float64)[:n_frames]
        o_pts = None if surface_pts_by_obj is None else surface_pts_by_obj.get(oid)
        o_unh = compute_unhanded_mask(
            child_idx=oi_idx,
            child_poses=o_poses,
            child_pts_local=o_pts,
            contact=contact[:n_frames] if contact is not None else None,
            hand_keypoints_21=hand_keypoints_21[:n_frames] if hand_keypoints_21 is not None else None,
            clear_dist_m=float(cfg.hand_contact_reach_m),
            use_surface_proximity_when_contact_present=True,
        )
        other_objs.append((oid, o_poses, o_pts, o_unh))
    return other_objs


def audit_pair_causal_observability(
    *,
    parent_id: str,
    child_id: str,
    object_ids: Sequence[str],
    poses_by_obj: Mapping[str, np.ndarray],
    observability_audit: Mapping[str, Any],
    child_com_local: np.ndarray | None = None,
    surface_pts_by_obj: Mapping[str, np.ndarray] | None = None,
    contact: np.ndarray | None = None,
    hand_keypoints_21: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    config: TrackObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Compute SSOT pair-level observable mask, including dropout-boundary unforced excursions.

    Strictly scoped & NaN-safe:
    - Boundary excursion walking ONLY runs adjacent to already-proven ``sensor_zoh_dropout`` runs
      AND ONLY when effective forcing channels are present.
    - Uses **local stationary-plateau anchoring** (never a global Fréchet mean) so bimodal hinges
      calmly resting at a secondary angle before ZOH are NEVER truncated, while unforced pre-/post-
      ZOH occlusion drifts departing from a local stationary plateau are cleanly isolated.
    """
    cfg = config if config is not None else TrackObservabilityConfig()
    p_poses = np.asarray(poses_by_obj[parent_id], dtype=np.float64)
    c_poses = np.asarray(poses_by_obj[child_id], dtype=np.float64)
    n_frames = min(len(p_poses), len(c_poses))
    t_arr, dt_s = _resolve_timestamps(
        n_frames, timestamps if timestamps is not None else observability_audit.get("_timestamps")
    )

    p_fin = _finite_pose_mask(p_poses[:n_frames])
    c_fin = _finite_pose_mask(c_poses[:n_frames])
    pair_fin = p_fin & c_fin

    masks_map = observability_audit.get("_masks_by_obj") or {}
    p_m = masks_map.get(parent_id)
    c_m = masks_map.get(child_id)
    if p_m is not None and c_m is not None:
        base_obs = (
            np.asarray(p_m["base_observable"][:n_frames], dtype=bool)
            & np.asarray(c_m["base_observable"][:n_frames], dtype=bool)
            & pair_fin
        )
        dropout_union = (
            np.asarray(p_m["sensor_zoh_dropout"][:n_frames], dtype=bool)
            | np.asarray(c_m["sensor_zoh_dropout"][:n_frames], dtype=bool)
            | np.asarray(p_m["inter_zoh_flicker"][:n_frames], dtype=bool)
            | np.asarray(c_m["inter_zoh_flicker"][:n_frames], dtype=bool)
        )
    else:
        base_obs = pair_fin.copy()
        dropout_union = np.zeros(n_frames, dtype=bool)

    boundary_unforced_mask = np.zeros(n_frames, dtype=bool)
    boundary_events: list[dict[str, Any]] = []

    plat_frames = max(
        int(cfg.min_zoh_run_frames),
        int(math.ceil(float(cfg.min_plateau_duration_s) / max(dt_s, 1e-6))),
    )
    has_forcing = has_effective_forcing_channels(contact, hand_keypoints_21)
    obs_idx_all = np.flatnonzero(base_obs)
    if bool(np.any(dropout_union)) and has_forcing and len(obs_idx_all) >= plat_frames:
        # Compute relative poses STRICTLY on finite base-observable frames (NaN-safe!)
        rel_obs = compute_relative_trajectory(p_poses[obs_idx_all], c_poses[obs_idx_all])
        com = (
            np.zeros(3, dtype=np.float64)
            if child_com_local is None
            else np.asarray(child_com_local, dtype=np.float64).reshape(3)
        )
        com_obs = np.einsum("tij,j->ti", rel_obs[:, :3, :3], com) + rel_obs[:, :3, 3]
        frame_to_obs = np.full(n_frames, -1, dtype=np.int64)
        frame_to_obs[obs_idx_all] = np.arange(len(obs_idx_all), dtype=np.int64)

        oids_list = [str(o) for o in object_ids]
        p_idx = oids_list.index(parent_id) if parent_id in oids_list else None
        c_idx = oids_list.index(child_id) if child_id in oids_list else None
        p_pts = None if surface_pts_by_obj is None else surface_pts_by_obj.get(parent_id)
        c_pts = None if surface_pts_by_obj is None else surface_pts_by_obj.get(child_id)
        unhanded_child_strict = compute_unhanded_mask(
            child_idx=c_idx,
            child_poses=c_poses[:n_frames],
            child_pts_local=c_pts,
            contact=contact[:n_frames] if contact is not None else None,
            hand_keypoints_21=hand_keypoints_21[:n_frames] if hand_keypoints_21 is not None else None,
            clear_dist_m=float(cfg.hand_contact_reach_m),
            use_surface_proximity_when_contact_present=True,
        )
        unhanded_parent_strict = compute_unhanded_mask(
            child_idx=p_idx,
            child_poses=p_poses[:n_frames],
            child_pts_local=p_pts,
            contact=contact[:n_frames] if contact is not None else None,
            hand_keypoints_21=hand_keypoints_21[:n_frames] if hand_keypoints_21 is not None else None,
            clear_dist_m=float(cfg.hand_contact_reach_m),
            use_surface_proximity_when_contact_present=True,
        )
        other_objs = _build_other_object_witnesses(
            parent_id=parent_id,
            child_id=child_id,
            object_ids=oids_list,
            poses_by_obj=poses_by_obj,
            n_frames=n_frames,
            surface_pts_by_obj=surface_pts_by_obj,
            contact=contact,
            hand_keypoints_21=hand_keypoints_21,
            cfg=cfg,
        )

        for d_start, d_end in _contiguous_true_runs(dropout_union):
            # 1) Backward pre-dropout excursion walk using local stationary-plateau anchoring.
            #    Iteratively checks calm plateaus backward within max_boundary_walk_s so BOTH
            #    single-stage ramps AND multi-stage unforced pre-ZOH stalls (e.g. jump->stall->jump)
            #    are isolated, while immediately stopping at any physically forced transition (thus
            #    preserving bimodal resting plateaus after a hand push).
            if d_start > 0 and base_obs[d_start - 1]:
                win_start_lim = d_start - 1
                while (
                    win_start_lim > 0
                    and base_obs[win_start_lim - 1]
                    and float(t_arr[d_start] - t_arr[win_start_lim - 1])
                    <= float(cfg.max_boundary_walk_s) + float(cfg.min_plateau_duration_s)
                ):
                    win_start_lim -= 1
                avail = d_start - win_start_lim
                if avail >= plat_frames:
                    best_unforced_event: dict[str, Any] | None = None
                    first_forced_event: dict[str, Any] | None = None
                    search_end = d_start - 1
                    while search_end >= win_start_lim + plat_frames - 1:
                        # Find nearest calm plateau ending at or before search_end (stepping past current plateau)
                        anchor_found: tuple[int, np.ndarray, np.ndarray] | None = None
                        for p_end in range(search_end, win_start_lim + plat_frames - 2, -1):
                            if p_end < d_start - 1 and float(t_arr[d_start] - t_arr[p_end + 1]) > float(cfg.max_boundary_walk_s):
                                break
                            p_obs = frame_to_obs[p_end - plat_frames + 1 : p_end + 1]
                            calm, r_anc, c_anc = _is_calm_relative_plateau(rel_obs, com_obs, p_obs, cfg)
                            if calm:
                                anchor_found = (p_end, r_anc, c_anc)
                                break
                        if anchor_found is None:
                            break
                        p_end, r_anc, c_anc = anchor_found
                        # Compute deviation from this calm plateau anchor across [scan_start .. d_start - 1]
                        scan_start = max(win_start_lim, p_end - plat_frames + 1)
                        cand_frames = np.arange(scan_start, d_start, dtype=int)
                        cand_obs = frame_to_obs[cand_frames]
                        c_rot = np.linalg.norm(
                            Rotation.from_matrix(np.einsum("tij,kj->tik", rel_obs[cand_obs, :3, :3], r_anc)).as_rotvec(),
                            axis=1,
                        )
                        c_pos = np.linalg.norm(com_obs[cand_obs] - c_anc[None, :], axis=1)
                        c_dev = (c_rot > float(cfg.boundary_baseline_rot_rad)) | (c_pos > float(cfg.boundary_baseline_pos_m))
                        tail_start_rel = int(p_end + 1 - scan_start)
                        if tail_start_rel < len(c_dev) and bool(np.any(c_dev[tail_start_rel:])):
                            first_dev = tail_start_rel + int(np.flatnonzero(c_dev[tail_start_rel:])[0])
                            while first_dev > 0 and bool(c_dev[first_dev - 1]):
                                first_dev -= 1
                            exc_start = int(cand_frames[first_dev])
                            forced, f_reasons = _interval_has_physical_forcing(
                                start_idx=exc_start,
                                end_idx=d_start - 1,
                                timestamps=t_arr,
                                parent_poses=p_poses[:n_frames],
                                child_poses=c_poses[:n_frames],
                                parent_pts_local=p_pts,
                                child_pts_local=c_pts,
                                unhanded_child_strict=unhanded_child_strict,
                                unhanded_parent_strict=unhanded_parent_strict,
                                other_objects=other_objs,
                                cfg=cfg,
                            )
                            ev_doc = {
                                "side": "pre_dropout",
                                "frame_range": [int(exc_start), int(d_start - 1)],
                                "time_range_s": [round(float(t_arr[exc_start]), 4), round(float(t_arr[d_start - 1]), 4)],
                                "max_rot_dev_deg": round(float(np.degrees(np.max(c_rot[first_dev:]))), 2),
                                "max_pos_dev_m": round(float(np.max(c_pos[first_dev:])), 5),
                                "physically_forced": bool(forced),
                                "forcing_witnesses": f_reasons,
                                "excluded_as_unforced_excursion": bool(not forced),
                            }
                            if forced:
                                if first_forced_event is None and best_unforced_event is None:
                                    first_forced_event = ev_doc
                                break
                            best_unforced_event = ev_doc
                        # Step strictly backward past this calm plateau's contiguous same-state span
                        # to check if this plateau itself was an unforced brief stall before ZOH.
                        next_end = p_end - 1
                        while next_end >= win_start_lim + plat_frames - 1:
                            o_k = frame_to_obs[next_end]
                            rk = float(np.linalg.norm(Rotation.from_matrix(rel_obs[o_k, :3, :3] @ r_anc.T).as_rotvec()))
                            pk = float(np.linalg.norm(com_obs[o_k] - c_anc))
                            if rk <= float(cfg.boundary_baseline_rot_rad) and pk <= float(cfg.boundary_baseline_pos_m):
                                next_end -= 1
                            else:
                                break
                        search_end = next_end
                    if best_unforced_event is not None:
                        es = int(best_unforced_event["frame_range"][0])
                        boundary_unforced_mask[es:d_start] = True
                        boundary_events.append(best_unforced_event)
                    elif first_forced_event is not None:
                        boundary_events.append(first_forced_event)

            # 2) Forward post-dropout recovery walk (exact symmetric local-plateau anchor)
            if d_end + 1 < n_frames and base_obs[d_end + 1]:
                win_end_lim = d_end + 1
                while (
                    win_end_lim + 1 < n_frames
                    and base_obs[win_end_lim + 1]
                    and float(t_arr[win_end_lim + 1] - t_arr[d_end])
                    <= float(cfg.max_boundary_walk_s) + float(cfg.min_plateau_duration_s)
                ):
                    win_end_lim += 1
                avail = win_end_lim - d_end
                if avail >= plat_frames:
                    best_unforced_post: dict[str, Any] | None = None
                    first_forced_post: dict[str, Any] | None = None
                    search_start = d_end + 1
                    while search_start <= win_end_lim - plat_frames + 1:
                        anchor_found_post: tuple[int, np.ndarray, np.ndarray] | None = None
                        for p_start in range(search_start, win_end_lim - plat_frames + 2):
                            if p_start > d_end + 1 and float(t_arr[p_start - 1] - t_arr[d_end]) > float(cfg.max_boundary_walk_s):
                                break
                            p_obs = frame_to_obs[p_start : p_start + plat_frames]
                            calm, r_anc, c_anc = _is_calm_relative_plateau(rel_obs, com_obs, p_obs, cfg)
                            if calm:
                                anchor_found_post = (p_start, r_anc, c_anc)
                                break
                        if anchor_found_post is None:
                            break
                        p_start, r_anc, c_anc = anchor_found_post
                        scan_end = min(win_end_lim, p_start + plat_frames - 1)
                        cand_frames = np.arange(d_end + 1, scan_end + 1, dtype=int)
                        cand_obs = frame_to_obs[cand_frames]
                        c_rot = np.linalg.norm(
                            Rotation.from_matrix(np.einsum("tij,kj->tik", rel_obs[cand_obs, :3, :3], r_anc)).as_rotvec(),
                            axis=1,
                        )
                        c_pos = np.linalg.norm(com_obs[cand_obs] - c_anc[None, :], axis=1)
                        c_dev = (c_rot > float(cfg.boundary_baseline_rot_rad)) | (c_pos > float(cfg.boundary_baseline_pos_m))
                        head_end_rel = int(p_start - (d_end + 1))
                        if head_end_rel > 0 and bool(np.any(c_dev[:head_end_rel])):
                            last_dev = int(np.flatnonzero(c_dev[:head_end_rel])[-1])
                            while last_dev + 1 < len(c_dev) and bool(c_dev[last_dev + 1]):
                                last_dev += 1
                            exc_end = int(cand_frames[last_dev])
                            forced, f_reasons = _interval_has_physical_forcing(
                                start_idx=d_end + 1,
                                end_idx=exc_end,
                                timestamps=t_arr,
                                parent_poses=p_poses[:n_frames],
                                child_poses=c_poses[:n_frames],
                                parent_pts_local=p_pts,
                                child_pts_local=c_pts,
                                unhanded_child_strict=unhanded_child_strict,
                                unhanded_parent_strict=unhanded_parent_strict,
                                other_objects=other_objs,
                                cfg=cfg,
                            )
                            ev_doc = {
                                "side": "post_dropout",
                                "frame_range": [int(d_end + 1), int(exc_end)],
                                "time_range_s": [round(float(t_arr[d_end + 1]), 4), round(float(t_arr[exc_end]), 4)],
                                "max_rot_dev_deg": round(float(np.degrees(np.max(c_rot[: last_dev + 1]))), 2),
                                "max_pos_dev_m": round(float(np.max(c_pos[: last_dev + 1])), 5),
                                "physically_forced": bool(forced),
                                "forcing_witnesses": f_reasons,
                                "excluded_as_unforced_excursion": bool(not forced),
                            }
                            if forced:
                                if first_forced_post is None and best_unforced_post is None:
                                    first_forced_post = ev_doc
                                break
                            best_unforced_post = ev_doc
                        next_start = p_start + 1
                        while next_start <= win_end_lim - plat_frames + 1:
                            o_k = frame_to_obs[next_start]
                            rk = float(np.linalg.norm(Rotation.from_matrix(rel_obs[o_k, :3, :3] @ r_anc.T).as_rotvec()))
                            pk = float(np.linalg.norm(com_obs[o_k] - c_anc))
                            if rk <= float(cfg.boundary_baseline_rot_rad) and pk <= float(cfg.boundary_baseline_pos_m):
                                next_start += 1
                            else:
                                break
                        search_start = next_start
                    if best_unforced_post is not None:
                        ee = int(best_unforced_post["frame_range"][1])
                        boundary_unforced_mask[d_end + 1 : ee + 1] = True
                        boundary_events.append(best_unforced_post)
                    elif first_forced_post is not None:
                        boundary_events.append(first_forced_post)

    pair_obs = base_obs & (~boundary_unforced_mask)
    obs_frac = float(np.mean(pair_obs)) if n_frames > 0 else 1.0
    return {
        "n_frames_total": int(n_frames),
        "n_base_observable": int(np.sum(base_obs)),
        "n_boundary_unforced_excluded": int(np.sum(boundary_unforced_mask)),
        "n_pair_observable": int(np.sum(pair_obs)),
        "pair_observable_fraction": round(obs_frac, 6),
        "meets_min_observable_fraction": bool(obs_frac >= float(cfg.min_observable_fraction)),
        "boundary_events": boundary_events,
        "_pair_observable_mask": pair_obs,
        "_base_observable_mask": base_obs,
        "_boundary_unforced_mask": boundary_unforced_mask,
    }


def audit_1dof_causal_excitation(
    *,
    q_all: np.ndarray,
    joint_type: str,
    min_excitation: float,
    parent_id: str,
    child_id: str,
    object_ids: Sequence[str],
    poses_by_obj: Mapping[str, np.ndarray],
    pair_observable_mask: np.ndarray,
    surface_pts_by_obj: Mapping[str, np.ndarray] | None = None,
    contact: np.ndarray | None = None,
    hand_keypoints_21: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    config: TrackObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Event-level Gate-4 causal excitation & within-rest SNR audit for a fitted 1-DoF joint.

    Verifies THREE conditions on ``pair_observable_mask``:
    1. Observable coverage ``>= min_observable_fraction`` and observable travel ``>= min_excitation``.
    2. When effective forcing channels are present, causally-supported excursion episodes (Cause 1:
       hand proximity/contact; Cause 2: actively forced/moving third-object surface contact;
       Cause 3: parent CoM/external-actor forcing; Cause 4: directional motion already underway at
       t=0 toward ``q_med``) yield ``travel_causal >= min_excitation``.
    3. Excess causal travel above the part's own within-rest stationary sensor noise span reaches
       ``min_excitation`` (prevents zero-SNR optical jitter on small parts from masquerading as
       actuated 1-DoF travel while preserving multi-state hinges and ballistic coasts).
    """
    cfg = config if config is not None else TrackObservabilityConfig()
    q = np.asarray(q_all, dtype=np.float64).reshape(-1)
    n = len(q)
    obs = np.asarray(pair_observable_mask, dtype=bool).reshape(-1)
    if len(obs) != n or n == 0:
        return {
            "measured": False,
            "passed_high_conf": False,
            "reason": "empty_or_mismatched_q_series",
        }
    obs = obs & np.isfinite(q)
    t_arr, _ = _resolve_timestamps(n, timestamps)
    q_fin = q[np.isfinite(q)]
    travel_all = float(np.max(q_fin) - np.min(q_fin)) if len(q_fin) > 0 else 0.0
    obs_frac = float(np.mean(obs))
    if not bool(np.any(obs)):
        return {
            "measured": True,
            "passed_high_conf": False,
            "travel_all": round(travel_all, 6),
            "travel_observable": 0.0,
            "travel_causal": 0.0,
            "observable_fraction": 0.0,
            "reason": "no_observable_frames",
        }

    q_obs = q[obs]
    travel_obs = float(np.max(q_obs) - np.min(q_obs))
    if obs_frac < float(cfg.min_observable_fraction):
        return {
            "measured": True,
            "passed_high_conf": False,
            "travel_all": round(travel_all, 6),
            "travel_observable": round(travel_obs, 6),
            "travel_causal": 0.0,
            "observable_fraction": round(obs_frac, 6),
            "reason": f"insufficient_observable_coverage({obs_frac:.3f}<{cfg.min_observable_fraction:.2f})",
        }
    if travel_obs < float(min_excitation):
        return {
            "measured": True,
            "passed_high_conf": False,
            "travel_all": round(travel_all, 6),
            "travel_observable": round(travel_obs, 6),
            "travel_causal": round(travel_obs, 6),
            "observable_fraction": round(obs_frac, 6),
            "reason": f"observable_travel_below_threshold({travel_obs:.4f}<{min_excitation:.4f})",
        }

    if not has_effective_forcing_channels(contact, hand_keypoints_21):
        return {
            "measured": True,
            "hand_forcing_check": "unmeasured_no_hand_input",
            "passed_high_conf": True,
            "travel_all": round(travel_all, 6),
            "travel_observable": round(travel_obs, 6),
            "travel_causal": round(travel_obs, 6),
            "observable_fraction": round(obs_frac, 6),
            "episodes": [],
        }

    p_poses = np.asarray(poses_by_obj[parent_id], dtype=np.float64)[:n]
    c_poses = np.asarray(poses_by_obj[child_id], dtype=np.float64)[:n]
    oids_list = [str(o) for o in object_ids]
    p_idx = oids_list.index(parent_id) if parent_id in oids_list else None
    c_idx = oids_list.index(child_id) if child_id in oids_list else None
    p_pts = None if surface_pts_by_obj is None else surface_pts_by_obj.get(parent_id)
    c_pts = None if surface_pts_by_obj is None else surface_pts_by_obj.get(child_id)
    unhanded_child_strict = compute_unhanded_mask(
        child_idx=c_idx,
        child_poses=c_poses,
        child_pts_local=c_pts,
        contact=contact[:n] if contact is not None else None,
        hand_keypoints_21=hand_keypoints_21[:n] if hand_keypoints_21 is not None else None,
        clear_dist_m=float(cfg.hand_contact_reach_m),
        use_surface_proximity_when_contact_present=True,
    )
    unhanded_parent_strict = compute_unhanded_mask(
        child_idx=p_idx,
        child_poses=p_poses,
        child_pts_local=p_pts,
        contact=contact[:n] if contact is not None else None,
        hand_keypoints_21=hand_keypoints_21[:n] if hand_keypoints_21 is not None else None,
        clear_dist_m=float(cfg.hand_contact_reach_m),
        use_surface_proximity_when_contact_present=True,
    )
    other_objs = _build_other_object_witnesses(
        parent_id=parent_id,
        child_id=child_id,
        object_ids=oids_list,
        poses_by_obj=poses_by_obj,
        n_frames=n,
        surface_pts_by_obj=surface_pts_by_obj,
        contact=contact,
        hand_keypoints_21=hand_keypoints_21,
        cfg=cfg,
    )

    step_eps = float(cfg.monotonic_step_eps_rad) if str(joint_type) == "hinge" else float(cfg.monotonic_step_eps_m)
    q_med = float(np.median(q_obs))
    exc_margin = float(cfg.excursion_margin_ratio) * float(min_excitation)
    active_excursion = obs & (np.abs(q - q_med) >= exc_margin)

    # Start with all non-excursion observable frames as baseline causal set
    causal_mask = obs & (~active_excursion)
    episodes_doc: list[dict[str, Any]] = []
    for s_i, e_i in _contiguous_true_runs(active_excursion):
        # Symmetric monotonic walk backward (onset) and forward (exit) with unit-matched step_eps
        onset_i = s_i
        ep_sign = 1.0 if float(q[s_i] - q_med) >= 0.0 else -1.0
        while onset_i > 0 and obs[onset_i - 1]:
            if float(t_arr[s_i] - t_arr[onset_i - 1]) > float(cfg.max_boundary_walk_s):
                break
            dq_step = ep_sign * float(q[onset_i] - q[onset_i - 1])
            if dq_step > step_eps and abs(float(q[onset_i - 1] - q_med)) <= abs(float(q[onset_i] - q_med)):
                onset_i -= 1
            else:
                break
        end_i = e_i
        end_sign = 1.0 if float(q[e_i] - q_med) >= 0.0 else -1.0
        while end_i + 1 < n and obs[end_i + 1]:
            if float(t_arr[end_i + 1] - t_arr[e_i]) > float(cfg.max_boundary_walk_s):
                break
            dq_step = end_sign * float(q[end_i] - q[end_i + 1])
            if dq_step > step_eps and abs(float(q[end_i + 1] - q_med)) <= abs(float(q[end_i] - q_med)):
                end_i += 1
            else:
                break
        forced, witnesses = _interval_has_physical_forcing(
            start_idx=onset_i,
            end_idx=end_i,
            timestamps=t_arr,
            parent_poses=p_poses,
            child_poses=c_poses,
            parent_pts_local=p_pts,
            child_pts_local=c_pts,
            unhanded_child_strict=unhanded_child_strict,
            unhanded_parent_strict=unhanded_parent_strict,
            other_objects=other_objs,
            cfg=cfg,
        )
        # Cause 4: genuine DIRECTIONAL motion toward q_med already underway at t=0.
        # Comparing head vs tail medians inside [t0, t0 + precursor_window_s] with both magnitude
        # and directionality floors makes zero-mean stationary optical noise unable to hijack Cause 4.
        if not forced and float(t_arr[onset_i] - t_arr[0]) <= float(cfg.precursor_window_s):
            init_idx = np.flatnonzero(obs & (t_arr <= float(t_arr[0]) + float(cfg.precursor_window_s) + 1e-9))
            if len(init_idx) >= 2:
                k_head = max(1, min(3, len(init_idx) // 3))
                k_tail = max(1, min(5, len(init_idx) // 3))
                q_head = float(np.median(q[init_idx[:k_head]]))
                q_tail = float(np.median(q[init_idx[-k_tail:]]))
                init_ptp = float(np.max(q[init_idx]) - np.min(q[init_idx]))
                signed_progress = -ep_sign * (q_tail - q_head)
                min_prog = float(cfg.cause4_min_progress_ratio) * float(min_excitation)
                if signed_progress >= min_prog and signed_progress >= float(cfg.cause4_min_directionality_ratio) * init_ptp:
                    forced = True
                    witnesses = [f"cause4_initial_clip_motion(signed_progress={signed_progress:.4f},ptp={init_ptp:.4f})"]
        if forced:
            causal_mask[onset_i : end_i + 1] = True
        episodes_doc.append(
            {
                "frame_range": [int(onset_i), int(end_i)],
                "time_range_s": [round(float(t_arr[onset_i]), 4), round(float(t_arr[end_i]), 4)],
                "max_abs_dev": round(float(np.max(np.abs(q[s_i : e_i + 1] - q_med))), 5),
                "physically_forced": bool(forced),
                "forcing_witnesses": witnesses,
            }
        )

    # Measure within-rest stationary sensor noise span using SSOT stationary parent mask
    forced_episode_mask = np.zeros(n, dtype=bool)
    for ep in episodes_doc:
        if ep["physically_forced"]:
            fr_s, fr_e = int(ep["frame_range"][0]), int(ep["frame_range"][1])
            forced_episode_mask[fr_s : fr_e + 1] = True

    p_static = compute_stationary_body_mask(
        p_poses,
        max_step_pos_m=float(cfg.static_body_step_pos_m),
        max_step_rot_rad=float(cfg.static_body_step_rot_rad),
        valid_mask=obs,
    )
    rest_cand = obs & unhanded_child_strict & unhanded_parent_strict & p_static & (~forced_episode_mask)
    centered_rest_resids: list[np.ndarray] = []
    min_rest_len = max(2, int(cfg.min_rest_segment_frames))
    for rs, re in _contiguous_true_runs(rest_cand):
        seg_len = re - rs + 1
        if seg_len < min_rest_len:
            continue
        q_seg = q[rs : re + 1]
        # Exclude any ballistic/gravity-coasting segment with sustained net state shift
        k_edge = max(1, min(5, seg_len // 4))
        net_shift = abs(float(np.median(q_seg[-k_edge:]) - np.median(q_seg[:k_edge])))
        if net_shift >= exc_margin:
            continue
        centered_rest_resids.append(q_seg - float(np.median(q_seg)))

    if centered_rest_resids:
        pooled_res = np.concatenate(centered_rest_resids)
        within_rest_noise_span = float(np.quantile(pooled_res, 0.99) - np.quantile(pooled_res, 0.01))
    else:
        within_rest_noise_span = 0.0

    travel_causal = float(np.max(q[causal_mask]) - np.min(q[causal_mask])) if bool(np.any(causal_mask)) else 0.0
    excess_causal_travel = max(0.0, travel_causal - within_rest_noise_span)
    passed = (travel_causal >= float(min_excitation)) and (excess_causal_travel >= float(min_excitation))
    if travel_causal < float(min_excitation):
        fail_reason = f"causal_travel_below_threshold({travel_causal:.4f}<{min_excitation:.4f})"
    elif excess_causal_travel < float(min_excitation):
        fail_reason = (
            f"causal_excess_above_rest_noise_below_threshold("
            f"travel_causal={travel_causal:.4f},rest_noise_span={within_rest_noise_span:.4f},"
            f"excess={excess_causal_travel:.4f}<{min_excitation:.4f})"
        )
    else:
        fail_reason = None
    return {
        "measured": True,
        "hand_forcing_check": "evaluated",
        "joint_type": str(joint_type),
        "passed_high_conf": bool(passed),
        "travel_all": round(travel_all, 6),
        "travel_observable": round(travel_obs, 6),
        "travel_causal": round(travel_causal, 6),
        "within_rest_noise_span": round(within_rest_noise_span, 6),
        "excess_causal_travel": round(excess_causal_travel, 6),
        "observable_fraction": round(obs_frac, 6),
        "episodes": episodes_doc,
        "reason": fail_reason,
    }


__all__ = [
    "TRACK_OBSERVABILITY_AUDIT_SCHEMA",
    "TrackObservabilityConfig",
    "audit_1dof_causal_excitation",
    "audit_pair_causal_observability",
    "audit_track_observability",
    "compute_stationary_body_mask",
    "compute_unhanded_mask",
    "has_effective_forcing_channels",
    "inclusive_ranges_to_mask",
    "mask_to_inclusive_ranges",
    "serialize_observability_audit",
]
