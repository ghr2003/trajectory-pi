"""Three-stage Local <-> Remote Masked-GT quantitative probe for monocular RGB reconstruction (Stage 0 Go/No-Go).

Strictly separates inference-visible inputs from isolated post-hoc Ground Truth:
1. ``verify_blind_inputs_isolation``: audits ``inputs_blind/`` to guarantee zero GT files or symlinks.
2. ``evaluate_masked_gt_clip``: scores predicted object SE(3), reconstructed mesh vs GT mesh via SSOT
   ``core/sim/surface_metrics.py`` (exact RoDex ``F-5 / F-10 / CDx100``), 1-DoF ``q(t)`` error, base
   stationarity / moving-camera reprojection + gravity drift diagnostics, third-person 21-keypoint hand
   MPJPE & hand-object contact error, MuJoCo asset probe pass rate, occlusion ratio, and per-stage wall-clock.
3. ``summarize_stage0_batch`` & ``format_stage0_report_markdown``: produces auditable JSON + Markdown reports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.sim.surface_metrics import (
    SURFACE_SAMPLES,
    compare_surface_point_clouds,
    sample_mesh_surface_points,
)

STAGE0_REPORT_SCHEMA = "trajectory.rgb_recon.stage0_masked_gt_report.v1"
STAGE0_BLIND_MANIFEST_SCHEMA = "trajectory.rgb_recon.blind_inputs.v1"
STAGE0_GT_MANIFEST_SCHEMA = "trajectory.rgb_recon.gt_isolated.v1"

# Strict word-boundary patterns forbidden anywhere inside inputs_blind/ (防 GT 泄漏硬守卫)
_FORBIDDEN_BLIND_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gt_token", re.compile(r"(?:^|[._\-/])gt(?:[._\-/]|$)", re.IGNORECASE)),
    ("ground_truth", re.compile(r"ground[_\-\s]?truth", re.IGNORECASE)),
    ("trajectory_npz", re.compile(r"(?:^|[._\-/])trajectory\.npz$", re.IGNORECASE)),
    ("ref_poses", re.compile(r"(?:^|[._\-/])ref[_\-]?poses(?:[._\-/]|$)", re.IGNORECASE)),
    ("object_pose_gt", re.compile(r"object_pose_gt", re.IGNORECASE)),
    ("keypoints_gt", re.compile(r"keypoints_gt", re.IGNORECASE)),
)


@dataclass(frozen=True)
class Stage0MaskedGTConfig:
    """Public configuration for Stage-0 Masked-GT evaluation (zero magic pass/fail thresholds)."""

    surface_samples: int = SURFACE_SAMPLES
    contact_surface_samples: int = 256
    sample_seed: int = 0
    se3_orthonormal_tol: float = 1e-4
    # Stationarity & camera-motion diagnostic thresholds (audit-only descriptors, never hard-drop data)
    base_stationary_trans_m: float = 0.005
    base_stationary_rot_deg: float = 2.0
    camera_moving_trans_m: float = 0.005
    camera_moving_rot_deg: float = 1.0


def _as_bool_array(raw: Any, name: str) -> np.ndarray:
    """Strict boolean array coercion of any rank >= 1 (rejects strings/bytes/floats/ints/0D scalars)."""
    if isinstance(raw, (str, bytes)):
        raise TypeError(f"{name} must be a boolean array, got {type(raw).__name__}")
    arr = np.asarray(raw)
    if arr.ndim == 0:
        raise ValueError(f"{name} must have ndim >= 1, got 0D scalar")
    if arr.dtype == np.bool_:
        return arr.astype(bool, copy=False)
    if arr.dtype == object and all(isinstance(x, (bool, np.bool_)) for x in arr.flat):
        return np.asarray([bool(x) for x in arr.flat], dtype=bool).reshape(arr.shape)
    raise TypeError(f"{name} must contain booleans only, got dtype={arr.dtype}")


def _as_bool_mask(raw: Any, expected_len: int, name: str) -> np.ndarray:
    """Strict 1D boolean mask coercion: accepts bool/np.bool_ only (rejects strings like ['False'] or floats)."""
    arr = _as_bool_array(raw, name)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size != int(expected_len):
        raise ValueError(f"{name} length {arr.size} != expected {expected_len}")
    return arr


def _is_valid_se3(T: np.ndarray, *, tol: float = 1e-4) -> bool:
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4) or not bool(np.all(np.isfinite(arr))):
        return False
    # Strict homogeneous bottom row [0, 0, 0, 1] check (P1-9)
    if float(np.max(np.abs(arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)))) > tol:
        return False
    R = arr[:3, :3]
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > tol:
        return False
    return abs(float(np.linalg.det(R)) - 1.0) <= tol


def _se3_errors(
    T_pred: np.ndarray,
    T_gt: np.ndarray,
    valid_mask: np.ndarray,
    *,
    se3_tol: float = 1e-4,
    strict_pred_se3: bool = True,
) -> dict[str, Any]:
    """Compute per-frame translation (m) and geodesic rotation (deg) errors on valid frames."""
    pred = np.asarray(T_pred, dtype=np.float64)
    gt = np.asarray(T_gt, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[1:] != (4, 4):
        raise ValueError(f"Expected matching (T, 4, 4) pose arrays, got pred={pred.shape}, gt={gt.shape}")
    vm = _as_bool_mask(valid_mask, pred.shape[0], "valid_mask")

    pos_errs: list[float] = []
    rot_degs: list[float] = []
    expected_eval = 0
    invalid_pred = 0
    for i in np.flatnonzero(vm).tolist():
        if not _is_valid_se3(gt[i], tol=se3_tol):
            continue
        expected_eval += 1
        if not _is_valid_se3(pred[i], tol=se3_tol):
            invalid_pred += 1
            continue
        pos_errs.append(float(np.linalg.norm(pred[i, :3, 3] - gt[i, :3, 3])))
        R_rel = gt[i, :3, :3].T @ pred[i, :3, :3]
        ang_rad = float(Rotation.from_matrix(R_rel).magnitude())
        rot_degs.append(math.degrees(ang_rad))
    if strict_pred_se3 and invalid_pred > 0:
        raise ValueError(
            f"Invalid predicted SE(3) poses (NaN/Inf/reflection/non-orthonormal) on "
            f"{invalid_pred}/{expected_eval} observed GT-valid frames"
        )
    if not pos_errs:
        return {
            "n_valid_frames": 0,
            "expected_eval_frames": int(expected_eval),
            "invalid_pred_frames": int(invalid_pred),
            "valid_pred_coverage": round(0.0, 4) if expected_eval > 0 else None,
            "epos_mean_m": None,
            "epos_p95_m": None,
            "epos_max_m": None,
            "erot_mean_deg": None,
            "erot_p95_deg": None,
            "erot_max_deg": None,
        }
    pa = np.asarray(pos_errs, dtype=np.float64)
    ra = np.asarray(rot_degs, dtype=np.float64)
    return {
        "n_valid_frames": int(pa.size),
        "expected_eval_frames": int(expected_eval),
        "invalid_pred_frames": int(invalid_pred),
        "valid_pred_coverage": round(float(pa.size) / float(expected_eval), 4) if expected_eval > 0 else None,
        "epos_mean_m": round(float(np.mean(pa)), 6),
        "epos_p95_m": round(float(np.percentile(pa, 95)), 6),
        "epos_max_m": round(float(np.max(pa)), 6),
        "erot_mean_deg": round(float(np.mean(ra)), 4),
        "erot_p95_deg": round(float(np.percentile(ra, 95)), 4),
        "erot_max_deg": round(float(np.max(ra)), 4),
    }


def compute_cross_mesh_rodex_metrics(
    *,
    pred_mesh_path: str | Path,
    gt_mesh_path: str | Path,
    T_pred: np.ndarray,
    T_gt: np.ndarray,
    valid_mask: np.ndarray,
    n_points: int = SURFACE_SAMPLES,
    seed: int = 0,
    stride: int = 1,
    se3_tol: float = 1e-4,
    strict_pred_se3: bool = True,
) -> dict[str, Any]:
    """Compute exact RoDex-protocol ``F-5 / F-10 / CDx100`` between reconstructed asset mesh at ``T_pred`` and GT mesh at ``T_gt``."""
    pred_T = np.asarray(T_pred, dtype=np.float64)
    gt_T = np.asarray(T_gt, dtype=np.float64)
    if pred_T.shape != gt_T.shape or pred_T.ndim != 3 or pred_T.shape[1:] != (4, 4):
        raise ValueError(f"Expected matching (T, 4, 4) pose arrays, got pred={pred_T.shape}, gt={gt_T.shape}")
    vm = _as_bool_mask(valid_mask, pred_T.shape[0], "valid_mask")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride must be a positive int, got {stride!r}")

    pred_pts_local, _pred_scale = sample_mesh_surface_points(
        pred_mesh_path, n_points=n_points, seed=seed, return_scale=True
    )
    gt_pts_local, gt_scale = sample_mesh_surface_points(
        gt_mesh_path, n_points=n_points, seed=seed, return_scale=True
    )

    cand_idxs = np.flatnonzero(vm).tolist()[::stride]
    expected_eval = 0
    invalid_pred = 0
    idxs: list[int] = []
    for i in cand_idxs:
        if not _is_valid_se3(gt_T[i], tol=se3_tol):
            continue
        expected_eval += 1
        if not _is_valid_se3(pred_T[i], tol=se3_tol):
            invalid_pred += 1
            continue
        idxs.append(i)
    if strict_pred_se3 and invalid_pred > 0:
        raise ValueError(
            f"Invalid predicted SE(3) poses (NaN/Inf/reflection/non-orthonormal) on "
            f"{invalid_pred}/{expected_eval} surface-metric frames"
        )
    if not idxs:
        return {
            "frames_evaluated": 0,
            "expected_eval_frames": int(expected_eval),
            "invalid_pred_frames": int(invalid_pred),
            "valid_pred_coverage": round(0.0, 4) if expected_eval > 0 else None,
            "gt_distance_scale_m": round(float(gt_scale), 6),
            "f_5": None,
            "f_10": None,
            "cd_x100": None,
            "cd_mm": None,
        }

    per_frame: list[dict[str, float]] = []
    for i in idxs:
        p_w = pred_pts_local @ pred_T[i, :3, :3].T + pred_T[i, :3, 3][None, :]
        g_w = gt_pts_local @ gt_T[i, :3, :3].T + gt_T[i, :3, 3][None, :]
        per_frame.append(
            compare_surface_point_clouds(
                p_w,
                g_w,
                distance_scale_m=float(gt_scale),
                normalization="bbox_diagonal",
            )
        )

    return {
        "frames_evaluated": int(len(idxs)),
        "expected_eval_frames": int(expected_eval),
        "invalid_pred_frames": int(invalid_pred),
        "valid_pred_coverage": round(float(len(idxs)) / float(expected_eval), 4) if expected_eval > 0 else None,
        "gt_distance_scale_m": round(float(gt_scale), 6),
        "f_5": round(float(np.mean([r["f_5"] for r in per_frame])), 4),
        "f_10": round(float(np.mean([r["f_10"] for r in per_frame])), 4),
        "cd_x100": round(float(np.mean([r["cd_x100"] for r in per_frame])), 6),
        "cd_mm": round(float(np.mean([r["cd_mm"] for r in per_frame])), 4),
    }


def verify_blind_inputs_isolation(blind_dir: str | Path) -> dict[str, Any]:
    """Verify ``inputs_blind/`` contains zero GT files, zero symlinks, and strict schema hygiene."""
    root = Path(blind_dir)
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError(f"Blind inputs directory missing or symlink: {root}")
    violations: list[str] = []
    files_checked: list[str] = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            violations.append(f"symlink_forbidden:{rel}")
            continue
        if p.is_file():
            files_checked.append(rel)
            for label, rx in _FORBIDDEN_BLIND_REGEXES:
                if rx.search(rel):
                    violations.append(f"forbidden_gt_pattern:{label}:{rel}")
                    break
    return {
        "isolated": len(violations) == 0,
        "files_checked": files_checked,
        "violations": violations,
    }


def _evaluate_articulated_q_and_base(
    *,
    q_pred: np.ndarray | None,
    q_gt: np.ndarray | None,
    valid_mask: np.ndarray | None,
    base_T_gt: np.ndarray | None = None,
    camera_T_world: np.ndarray | None = None,
    bg_reproj_err_px: Sequence[float] | None = None,
    gravity_drift_deg: Sequence[float] | None = None,
    cfg: Stage0MaskedGTConfig,
    strict_pred: bool = True,
) -> dict[str, Any] | None:
    if q_pred is None or q_gt is None:
        return None
    qp = np.asarray(q_pred, dtype=np.float64).reshape(-1)
    qg = np.asarray(q_gt, dtype=np.float64).reshape(-1)
    if qp.size != qg.size:
        raise ValueError(f"Mismatched articulated q lengths: pred={qp.size}, gt={qg.size}")
    vm = np.ones(qp.size, dtype=bool) if valid_mask is None else _as_bool_mask(valid_mask, qp.size, "articulated.valid_mask")
    gt_ok = vm & np.isfinite(qg)
    pred_ok = np.isfinite(qp)
    expected_eval = int(np.sum(gt_ok))
    invalid_pred = int(np.sum(gt_ok & ~pred_ok))
    if strict_pred and invalid_pred > 0:
        raise ValueError(
            f"Invalid predicted articulated q(t) (NaN/Inf) on {invalid_pred}/{expected_eval} valid frames"
        )
    ok = gt_ok & pred_ok
    if not np.any(ok):
        return {
            "n_valid_frames": 0,
            "expected_eval_frames": expected_eval,
            "invalid_pred_frames": invalid_pred,
            "valid_pred_coverage": round(0.0, 4) if expected_eval > 0 else None,
            "q_mae_rad": None,
            "q_max_rad": None,
            "q_mae_deg": None,
        }
    err = np.abs(qp[ok] - qg[ok])

    # Determine provably stationary intervals of articulated base using FIRST valid SE(3) frame (P1-10)
    base_stationary_ratio: float | None = None
    if base_T_gt is not None:
        bt = np.asarray(base_T_gt, dtype=np.float64)
        if bt.ndim == 3 and bt.shape == (qp.size, 4, 4):
            valid_b = [i for i in range(bt.shape[0]) if _is_valid_se3(bt[i], tol=cfg.se3_orthonormal_tol)]
            if valid_b:
                ref_i = valid_b[0]
                ref_T = bt[ref_i]
                stat_hits = 0
                for i in valid_b:
                    dp = float(np.linalg.norm(bt[i, :3, 3] - ref_T[:3, 3]))
                    dr = math.degrees(float(Rotation.from_matrix(ref_T[:3, :3].T @ bt[i, :3, :3]).magnitude()))
                    if dp <= float(cfg.base_stationary_trans_m) and dr <= float(cfg.base_stationary_rot_deg):
                        stat_hits += 1
                base_stationary_ratio = round(float(stat_hits) / float(len(valid_b)), 4)

    # Check BOTH translation AND rotation across all valid camera SE(3) frames (P1-10)
    camera_moving: bool | None = None
    if camera_T_world is not None:
        ct = np.asarray(camera_T_world, dtype=np.float64)
        if ct.ndim == 3 and ct.shape[1:] == (4, 4):
            valid_c = [i for i in range(ct.shape[0]) if _is_valid_se3(ct[i], tol=cfg.se3_orthonormal_tol)]
            if len(valid_c) >= 2:
                ref_c = ct[valid_c[0]]
                max_c_trans = max(float(np.linalg.norm(ct[i, :3, 3] - ref_c[:3, 3])) for i in valid_c[1:])
                max_c_rot = max(
                    math.degrees(float(Rotation.from_matrix(ref_c[:3, :3].T @ ct[i, :3, :3]).magnitude()))
                    for i in valid_c[1:]
                )
                camera_moving = bool(
                    max_c_trans > float(cfg.camera_moving_trans_m)
                    or max_c_rot > float(cfg.camera_moving_rot_deg)
                )

    out: dict[str, Any] = {
        "n_valid_frames": int(np.sum(ok)),
        "expected_eval_frames": expected_eval,
        "invalid_pred_frames": invalid_pred,
        "valid_pred_coverage": round(float(np.sum(ok)) / float(expected_eval), 4) if expected_eval > 0 else None,
        "q_mae_rad": round(float(np.mean(err)), 6),
        "q_p95_rad": round(float(np.percentile(err, 95)), 6),
        "q_max_rad": round(float(np.max(err)), 6),
        "q_mae_deg": round(math.degrees(float(np.mean(err))), 4),
        "q_max_deg": round(math.degrees(float(np.max(err))), 4),
        "base_stationary_ratio": base_stationary_ratio,
        "camera_moving": camera_moving,
    }
    if bg_reproj_err_px is not None:
        arr_r = np.asarray(bg_reproj_err_px, dtype=np.float64).reshape(-1)
        fin = arr_r[np.isfinite(arr_r)]
        out["bg_reproj_err_px_median"] = round(float(np.median(fin)), 4) if fin.size else None
    if gravity_drift_deg is not None:
        arr_g = np.asarray(gravity_drift_deg, dtype=np.float64).reshape(-1)
        fin = arr_g[np.isfinite(arr_g)]
        out["gravity_drift_deg_max"] = round(float(np.max(fin)), 4) if fin.size else None
    return out


def _procrustes_align_3d(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Rigid + isotropic-scale Procrustes alignment of `(K, 3)` `pred` onto `gt` for PA-MPJPE diagnostic."""
    mu_p = pred.mean(axis=0, keepdims=True)
    mu_g = gt.mean(axis=0, keepdims=True)
    p0 = pred - mu_p
    g0 = gt - mu_g
    denom = float(np.sum(p0 * p0))
    if denom < 1e-12:
        return np.tile(mu_g, (pred.shape[0], 1))
    H = p0.T @ g0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt[-1, :] *= -1.0
        S[-1] *= -1.0
        R = Vt.T @ U.T
    scale = max(0.0, float(np.sum(S)) / denom)
    return scale * (p0 @ R.T) + mu_g


def _evaluate_hand_and_contact(
    *,
    hand_kp_pred: np.ndarray | None,
    hand_kp_gt: np.ndarray | None,
    hand_valid_mask: np.ndarray | None,
    gt_object_surface_fn: Any | None = None,
    pred_object_surface_fn: Any | None = None,
) -> dict[str, Any] | None:
    """Compute third-person 21-keypoint hand MPJPE / PA-MPJPE (mm) and hand-object contact distance error (mm)."""
    if hand_kp_pred is None or hand_kp_gt is None:
        return None
    hp = np.asarray(hand_kp_pred, dtype=np.float64)
    hg = np.asarray(hand_kp_gt, dtype=np.float64)
    if hp.shape != hg.shape or hp.ndim not in (3, 4) or hp.shape[-1] != 3:
        raise ValueError(f"Expected hand keypoints shape (T, 21, 3) or (T, H, 21, 3), got pred={hp.shape}, gt={hg.shape}")
    if hp.ndim == 3:
        hp = hp[:, None, :, :]
        hg = hg[:, None, :, :]
    T, H, J, _ = hp.shape
    gt_fin = np.all(np.isfinite(hg), axis=-1)
    pred_fin = np.all(np.isfinite(hp), axis=-1)
    if hand_valid_mask is None:
        gt_mask = gt_fin
    else:
        raw_vm = _as_bool_array(hand_valid_mask, "hand_gt.valid_mask")
        if raw_vm.ndim == 1 and raw_vm.shape == (T,):
            gt_mask = np.broadcast_to(raw_vm[:, None, None], (T, H, J))
        elif raw_vm.ndim == 2 and raw_vm.shape == (T, H):
            gt_mask = np.broadcast_to(raw_vm[:, :, None], (T, H, J))
        elif raw_vm.ndim == 2 and raw_vm.shape == (T, J):
            gt_mask = np.broadcast_to(raw_vm[:, None, :], (T, H, J))
        elif raw_vm.ndim == 3 and raw_vm.shape == (T, H, J):
            gt_mask = raw_vm
        else:
            raise ValueError(
                f"hand_gt.valid_mask shape {raw_vm.shape} incompatible with hand keypoints shape {(T, H, J)}"
            )
        gt_mask = gt_mask & gt_fin
    vm = gt_mask & pred_fin

    expected_hand_frames = 0
    invalid_pred_hand_frames = 0
    mpjpe_mm_list: list[float] = []
    pa_mpjpe_mm_list: list[float] = []
    contact_err_mm_list: list[float] = []
    for t in range(T):
        for h in range(H):
            if int(np.sum(gt_mask[t, h])) >= 4:
                expected_hand_frames += 1
                if int(np.sum(vm[t, h])) < 4:
                    invalid_pred_hand_frames += 1
                    continue
            else:
                continue
            m = vm[t, h]
            p_k = hp[t, h, m]
            g_k = hg[t, h, m]
            mpjpe_mm_list.append(float(np.mean(np.linalg.norm(p_k - g_k, axis=-1))) * 1000.0)
            p_al = _procrustes_align_3d(p_k, g_k)
            pa_mpjpe_mm_list.append(float(np.mean(np.linalg.norm(p_al - g_k, axis=-1))) * 1000.0)

            if callable(gt_object_surface_fn) and callable(pred_object_surface_fn):
                g_surf = gt_object_surface_fn(t)
                p_surf = pred_object_surface_fn(t)
                if g_surf is not None and p_surf is not None and len(g_surf) > 0 and len(p_surf) > 0:
                    d_gt, _ = cKDTree(g_surf).query(g_k, k=1)
                    d_pr, _ = cKDTree(p_surf).query(p_k, k=1)
                    contact_err_mm_list.append(float(abs(float(np.min(d_pr)) - float(np.min(d_gt)))) * 1000.0)

    return {
        "n_valid_hand_frames": int(len(mpjpe_mm_list)),
        "expected_hand_frames": int(expected_hand_frames),
        "invalid_pred_hand_frames": int(invalid_pred_hand_frames),
        "hand_valid_coverage": round(float(len(mpjpe_mm_list)) / float(expected_hand_frames), 4) if expected_hand_frames > 0 else None,
        "mpjpe_mean_mm": round(float(np.mean(mpjpe_mm_list)), 3) if mpjpe_mm_list else None,
        "mpjpe_p95_mm": round(float(np.percentile(mpjpe_mm_list, 95)), 3) if mpjpe_mm_list else None,
        "pa_mpjpe_mean_mm": round(float(np.mean(pa_mpjpe_mm_list)), 3) if pa_mpjpe_mm_list else None,
        "hand_object_contact_err_mean_mm": round(float(np.mean(contact_err_mm_list)), 3) if contact_err_mm_list else None,
        "hand_object_contact_err_p95_mm": round(float(np.percentile(contact_err_mm_list, 95)), 3) if contact_err_mm_list else None,
    }


def evaluate_masked_gt_clip(
    *,
    clip_id: str,
    blind_dir: str | Path,
    object_predictions: Mapping[str, Mapping[str, Any]],
    object_gt: Mapping[str, Mapping[str, Any]],
    asset_probe_reports: Mapping[str, Mapping[str, Any]] | None = None,
    articulated_prediction: Mapping[str, Any] | None = None,
    hand_prediction: Mapping[str, Any] | None = None,
    hand_gt: Mapping[str, Any] | None = None,
    stage_timings_s: Mapping[str, float] | None = None,
    config: Stage0MaskedGTConfig | None = None,
    allow_missing_predictions: bool = False,
    strict_pred_se3: bool = True,
) -> dict[str, Any]:
    """Post-hoc Masked-GT quantitative audit for one OakInk2 clip (zero GT leakage into inference inputs)."""
    cfg = config or Stage0MaskedGTConfig()
    iso_check = verify_blind_inputs_isolation(blind_dir)
    if not iso_check["isolated"]:
        raise PermissionError(f"Blind inputs isolation breached for {clip_id}: {iso_check['violations']}")

    per_object: dict[str, Any] = {}
    occlusion_ratios: list[float] = []
    detected_oids: list[str] = []
    missing_gt_objects: list[str] = []
    extra_predicted_objects = sorted(set(object_predictions.keys()) - set(object_gt.keys()))
    for oid in sorted(object_gt.keys()):
        gt_doc = object_gt[oid]
        T_gt = np.asarray(gt_doc["T_world_object"], dtype=np.float64)
        if T_gt.ndim != 3 or T_gt.shape[1:] != (4, 4) or len(T_gt) == 0:
            raise ValueError(f"Object {oid}: GT pose array must have shape (T>=1, 4, 4), got {T_gt.shape}")
        if oid not in object_predictions:
            if not allow_missing_predictions:
                raise KeyError(f"Clip {clip_id}: missing prediction for object {oid!r}")
            missing_gt_objects.append(oid)
            occlusion_ratios.append(1.0)
            per_object[oid] = {
                "detected": False,
                "frames_total": int(len(T_gt)),
                "observed_frames": 0,
                "occluded_ratio": 1.0,
                "se3_observed": None,
                "se3_all_gt_valid": None,
                "surface_rodex_observed": None,
                "asset_source": None,
            }
            continue
        detected_oids.append(oid)
        pred_doc = object_predictions[oid]

        T_pred = np.asarray(pred_doc["T_world_object"], dtype=np.float64)
        if T_pred.shape != T_gt.shape:
            raise ValueError(f"Object {oid}: pose shape mismatch pred={T_pred.shape} vs gt={T_gt.shape}")
        raw_obs = pred_doc.get("object_observed_mask")
        obs_mask = np.ones(len(T_pred), dtype=bool) if raw_obs is None else _as_bool_mask(raw_obs, len(T_pred), f"{oid}.object_observed_mask")
        raw_gtv = gt_doc.get("valid_mask")
        gt_valid = np.ones(len(T_gt), dtype=bool) if raw_gtv is None else _as_bool_mask(raw_gtv, len(T_gt), f"{oid}.valid_mask")

        occ_ratio = float(np.mean(~obs_mask))
        occlusion_ratios.append(occ_ratio)
        eval_mask = obs_mask & gt_valid

        se3_obs = _se3_errors(T_pred, T_gt, eval_mask, se3_tol=cfg.se3_orthonormal_tol, strict_pred_se3=strict_pred_se3)
        se3_all = _se3_errors(T_pred, T_gt, gt_valid, se3_tol=cfg.se3_orthonormal_tol, strict_pred_se3=False)
        surf_obs = compute_cross_mesh_rodex_metrics(
            pred_mesh_path=pred_doc["mesh_path"],
            gt_mesh_path=gt_doc["mesh_path"],
            T_pred=T_pred,
            T_gt=T_gt,
            valid_mask=eval_mask,
            n_points=cfg.surface_samples,
            seed=cfg.sample_seed,
            stride=pred_doc.get("eval_stride", 1),
            se3_tol=cfg.se3_orthonormal_tol,
            strict_pred_se3=strict_pred_se3,
        )
        per_object[oid] = {
            "detected": True,
            "frames_total": int(len(T_gt)),
            "observed_frames": int(np.sum(obs_mask)),
            "occluded_ratio": round(occ_ratio, 4),
            "se3_observed": se3_obs,
            "se3_all_gt_valid": se3_all,
            "surface_rodex_observed": surf_obs,
            "asset_source": pred_doc.get("asset_source"),
        }

    # Articulated 1-DoF q(t) audit (optional)
    artic_res: dict[str, Any] | None = None
    if articulated_prediction is not None:
        artic_res = _evaluate_articulated_q_and_base(
            q_pred=articulated_prediction.get("q_pred"),
            q_gt=articulated_prediction.get("q_gt"),
            valid_mask=articulated_prediction.get("valid_mask"),
            base_T_gt=articulated_prediction.get("base_T_gt"),
            camera_T_world=articulated_prediction.get("camera_T_world"),
            bg_reproj_err_px=articulated_prediction.get("bg_reproj_err_px"),
            gravity_drift_deg=articulated_prediction.get("gravity_drift_deg"),
            cfg=cfg,
            strict_pred=strict_pred_se3,
        )

    # Hand 21-keypoint & hand-object contact audit across ALL scene objects (union surface)
    hand_res: dict[str, Any] | None = None
    if hand_prediction is not None and hand_gt is not None:
        gt_surf_fn = None
        pr_surf_fn = None
        gt_mesh_entries: list[tuple[np.ndarray, np.ndarray]] = []
        pr_mesh_entries: list[tuple[np.ndarray, np.ndarray]] = []
        n_c = int(cfg.contact_surface_samples)
        for oid in sorted(object_gt.keys()):
            g_pts, _ = sample_mesh_surface_points(
                object_gt[oid]["mesh_path"], n_points=n_c, seed=cfg.sample_seed, return_scale=True
            )
            gt_mesh_entries.append((g_pts, np.asarray(object_gt[oid]["T_world_object"], dtype=np.float64)))
        for oid in detected_oids:
            p_pts, _ = sample_mesh_surface_points(
                object_predictions[oid]["mesh_path"], n_points=n_c, seed=cfg.sample_seed, return_scale=True
            )
            pr_mesh_entries.append((p_pts, np.asarray(object_predictions[oid]["T_world_object"], dtype=np.float64)))

        if gt_mesh_entries and pr_mesh_entries:
            def _union_surface(entries: list[tuple[np.ndarray, np.ndarray]], t: int) -> np.ndarray | None:
                clouds = []
                for pts, T_arr in entries:
                    if t < len(T_arr) and _is_valid_se3(T_arr[t], tol=cfg.se3_orthonormal_tol):
                        clouds.append(pts @ T_arr[t, :3, :3].T + T_arr[t, :3, 3][None, :])
                return np.vstack(clouds) if clouds else None

            gt_surf_fn = lambda t: _union_surface(gt_mesh_entries, t)
            pr_surf_fn = lambda t: _union_surface(pr_mesh_entries, t)

        hand_res = _evaluate_hand_and_contact(
            hand_kp_pred=hand_prediction.get("keypoints_world_m"),
            hand_kp_gt=hand_gt.get("keypoints_world_m"),
            hand_valid_mask=hand_gt.get("valid_mask"),
            gt_object_surface_fn=gt_surf_fn,
            pred_object_surface_fn=pr_surf_fn,
        )

    # MuJoCo asset probe pass rate
    probe_total = 0
    probe_passed = 0
    probe_summary: dict[str, Any] = {}
    if asset_probe_reports:
        for aid, rep in sorted(asset_probe_reports.items()):
            probe_total += 1
            ok_p = bool(rep.get("passed"))
            if ok_p:
                probe_passed += 1
            probe_summary[aid] = {
                "passed": ok_p,
                "settle": bool(((rep.get("probes") or {}).get("settle_probe") or {}).get("passed")),
                "cavity": bool(((rep.get("probes") or {}).get("cavity_probe") or {}).get("passed")),
                "articulation": bool(((rep.get("probes") or {}).get("articulation_probe") or {}).get("passed")),
                "advisories": list(rep.get("advisories") or ()),
            }

    timings: dict[str, float] = {}
    for k, v in (stage_timings_s or {}).items():
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"stage_timings_s[{k!r}] must be a non-negative finite number, got {v!r}")
        timings[str(k)] = round(float(v), 4)
    n_gt_obj = len(object_gt)
    n_det_obj = len(detected_oids)
    return {
        "schema": STAGE0_REPORT_SCHEMA,
        "clip_id": str(clip_id),
        "blind_isolation": iso_check,
        "n_gt_objects": n_gt_obj,
        "n_detected_objects": n_det_obj,
        "detection_recall": round(float(n_det_obj) / float(n_gt_obj), 4) if n_gt_obj > 0 else None,
        "missing_gt_objects": missing_gt_objects,
        "extra_predicted_objects": extra_predicted_objects,
        "objects": per_object,
        "articulated": artic_res,
        "hand": hand_res,
        "asset_probes": {
            "total": probe_total,
            "passed": probe_passed,
            "pass_rate": round(float(probe_passed) / float(probe_total), 4) if probe_total > 0 else None,
            "by_asset": probe_summary,
        },
        "mean_occluded_ratio": round(float(np.mean(occlusion_ratios)), 4) if occlusion_ratios else None,
        "stage_timings_s": timings,
        "total_wall_s": round(float(sum(timings.values())), 4) if timings else None,
        "config": asdict(cfg),
    }


def summarize_stage0_batch(clip_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Stage-0 Masked-GT clip reports into an auditable batch summary."""
    f5s: list[float] = []
    f10s: list[float] = []
    cds: list[float] = []
    epos: list[float] = []
    erot: list[float] = []
    q_deg: list[float] = []
    mpjpe: list[float] = []
    occ: list[float] = []
    probe_tot = 0
    probe_ok = 0
    gt_obj_tot = 0
    det_obj_tot = 0

    for rep in clip_reports:
        gt_obj_tot += int(rep.get("n_gt_objects") or len(rep.get("objects") or {}))
        det_obj_tot += int(rep.get("n_detected_objects") if rep.get("n_detected_objects") is not None else len(rep.get("objects") or {}))
        for odoc in (rep.get("objects") or {}).values():
            sr = odoc.get("surface_rodex_observed") or {}
            se = odoc.get("se3_observed") or {}
            if sr.get("f_5") is not None:
                f5s.append(float(sr["f_5"]))
            if sr.get("f_10") is not None:
                f10s.append(float(sr["f_10"]))
            if sr.get("cd_x100") is not None:
                cds.append(float(sr["cd_x100"]))
            if se.get("epos_mean_m") is not None:
                epos.append(float(se["epos_mean_m"]))
            if se.get("erot_mean_deg") is not None:
                erot.append(float(se["erot_mean_deg"]))
            if odoc.get("occluded_ratio") is not None:
                occ.append(float(odoc["occluded_ratio"]))
        art = rep.get("articulated") or {}
        if art.get("q_mae_deg") is not None:
            q_deg.append(float(art["q_mae_deg"]))
        hd = rep.get("hand") or {}
        if hd.get("mpjpe_mean_mm") is not None:
            mpjpe.append(float(hd["mpjpe_mean_mm"]))
        ap = rep.get("asset_probes") or {}
        probe_tot += int(ap.get("total") or 0)
        probe_ok += int(ap.get("passed") or 0)

    def _mean(vals: list[float], nd: int = 4) -> float | None:
        return round(float(np.mean(vals)), nd) if vals else None

    return {
        "schema": "trajectory.rgb_recon.stage0_batch_summary.v1",
        "n_clips": len(clip_reports),
        "aggregate": {
            "f_5_mean": _mean(f5s, 2),
            "f_10_mean": _mean(f10s, 2),
            "cd_x100_mean": _mean(cds, 4),
            "epos_mean_m": _mean(epos, 4),
            "erot_mean_deg": _mean(erot, 2),
            "q_mae_deg_mean": _mean(q_deg, 2),
            "hand_mpjpe_mean_mm": _mean(mpjpe, 2),
            "occluded_ratio_mean": _mean(occ, 4),
            "asset_probe_passed": probe_ok,
            "asset_probe_total": probe_tot,
            "asset_probe_pass_rate": round(float(probe_ok) / float(probe_tot), 4) if probe_tot > 0 else None,
            "objects_detected": det_obj_tot,
            "objects_gt_total": gt_obj_tot,
            "detection_recall": round(float(det_obj_tot) / float(gt_obj_tot), 4) if gt_obj_tot > 0 else None,
        },
        "clips": list(clip_reports),
    }


def format_stage0_report_markdown(batch_summary: Mapping[str, Any]) -> str:
    """Format a Stage-0 Masked-GT batch summary into a concise Markdown table for Go/No-Go review."""
    agg = batch_summary.get("aggregate") or {}
    lines = [
        "# Stage-0 Masked-GT Monocular RGB Reconstruction Quantification Report",
        "",
        "| Clip | Object | F-5 (%) | F-10 (%) | CD×100 | Pos Err (mm) | Rot Err (°) | q MAE (°) | Hand MPJPE (mm) | Occluded (%) | Probes | Wall (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for clip in batch_summary.get("clips") or ():
        cid = str(clip.get("clip_id", ""))
        art = clip.get("articulated") or {}
        hd = clip.get("hand") or {}
        ap = clip.get("asset_probes") or {}
        q_str = f"{art['q_mae_deg']:.2f}" if art.get("q_mae_deg") is not None else "-"
        h_str = f"{hd['mpjpe_mean_mm']:.1f}" if hd.get("mpjpe_mean_mm") is not None else "-"
        p_str = f"{ap.get('passed', 0)}/{ap.get('total', 0)}"
        w_str = f"{clip['total_wall_s']:.1f}" if clip.get("total_wall_s") is not None else "-"
        objs = clip.get("objects") or {}
        if not objs:
            lines.append(f"| `{cid}` | `(none)` | - | - | - | - | - | {q_str} | {h_str} | - | {p_str} | {w_str} |")
        for oid, odoc in sorted(objs.items()):
            if odoc.get("detected") is False:
                lines.append(f"| `{cid}` | `{oid}` | MISSING | MISSING | MISSING | - | - | {q_str} | {h_str} | 100.0% | {p_str} | {w_str} |")
                continue
            sr = odoc.get("surface_rodex_observed") or {}
            se = odoc.get("se3_observed") or {}
            f5 = f"{sr['f_5']:.2f}" if sr.get("f_5") is not None else "-"
            f10 = f"{sr['f_10']:.2f}" if sr.get("f_10") is not None else "-"
            cd = f"{sr['cd_x100']:.4f}" if sr.get("cd_x100") is not None else "-"
            pm = f"{float(se['epos_mean_m']) * 1000.0:.1f}" if se.get("epos_mean_m") is not None else "-"
            rm = f"{se['erot_mean_deg']:.2f}" if se.get("erot_mean_deg") is not None else "-"
            occ_s = f"{float(odoc.get('occluded_ratio') or 0.0) * 100.0:.1f}%"
            lines.append(f"| `{cid}` | `{oid}` | {f5} | {f10} | {cd} | {pm} | {rm} | {q_str} | {h_str} | {occ_s} | {p_str} | {w_str} |")
    lines.extend([
        "",
        "## Aggregate Summary",
        f"- **Clips evaluated**: {batch_summary.get('n_clips', 0)}",
        f"- **Mean F-5 / F-10 / CD×100**: {agg.get('f_5_mean')} / {agg.get('f_10_mean')} / {agg.get('cd_x100_mean')}",
        f"- **Mean SE(3) Pos / Rot Error**: {agg.get('epos_mean_m')} m / {agg.get('erot_mean_deg')}°",
        f"- **Mean Articulated q MAE**: {agg.get('q_mae_deg_mean')}°",
        f"- **Mean Hand 21-kp MPJPE**: {agg.get('hand_mpjpe_mean_mm')} mm",
        f"- **Mean Occluded Frame Ratio**: {agg.get('occluded_ratio_mean')}",
        f"- **MuJoCo Asset Probe Pass Rate**: {agg.get('asset_probe_passed')}/{agg.get('asset_probe_total')} ({agg.get('asset_probe_pass_rate')})",
        f"- **Object Detection Recall**: {agg.get('objects_detected')}/{agg.get('objects_gt_total')} ({agg.get('detection_recall')})",
    ])
    return "\n".join(lines) + "\n"


__all__ = [
    "STAGE0_BLIND_MANIFEST_SCHEMA",
    "STAGE0_GT_MANIFEST_SCHEMA",
    "STAGE0_REPORT_SCHEMA",
    "Stage0MaskedGTConfig",
    "compute_cross_mesh_rodex_metrics",
    "evaluate_masked_gt_clip",
    "format_stage0_report_markdown",
    "summarize_stage0_batch",
    "verify_blind_inputs_isolation",
]
