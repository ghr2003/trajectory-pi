"""Pure-geometry real RGB discovery, view ranking, alignment, and side-by-side export.

Bridges real multi-view RGB archives (TACO official zip sets and OakInk2 tar +
anno_preview pickles) onto canonical mocap timelines with zero hardcoded camera
serials, zero task/object assumptions, and explicit reporting of missing frames.

Key primitives:
  - ``parse_taco_calibration_json`` / ``parse_taco_calibration_entry``: parses
    ``K``, ``R``, ``T``, ``imgSize`` with explicit or automatic mm-vs-m translation
    normalization.
  - ``project_world_to_real_camera``: projects 3D world points through real
    camera intrinsics/extrinsics (static or per-frame) with optional distortion.
  - ``rank_allocentric_views``: ranks external cameras purely geometrically by
    projected workspace width fill (``fx * workspace_span_m / depth_z / img_width``)
    and frustum visibility from actual 3D object poses.
  - ``discover_taco_official_real_rgb`` / ``discover_oakink2_real_rgb``: discovers
    real RGB streams, preserves exact frame-ID mappings (including non-uniform
    3/4/5-frame OakInk2 hardware sync spacing), verifies timestamps, and records
    every missing/unmatched frame explicitly as ``unknown`` in ``valid_mask``.
  - ``compose_side_by_side_rgb_video`` & ``build_real_rgb_alignment_receipt``:
    renders synchronized multi-view side-by-side MP4 and writes the auditable
    ``REAL_RGB_ALIGNMENT.json`` receipt (schema ``trajectory.real_rgb_alignment.v1``).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import pickle
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

REAL_RGB_ALIGNMENT_SCHEMA = "trajectory.real_rgb_alignment.v1"
REAL_RGB_VIDEO_CAPTURE_SOURCE = "real_capture_rgb_video_with_mocap"
VALID_COMPOSITE_MODES = ("single_camera", "grid")

_UNIT_SCALES_TO_M: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
}

# Tabletop manipulation cameras in meters lie well inside 20 m of mocap origin,
# whereas millimeter translations are hundreds to thousands of mm (> 20).
_AUTO_MM_TRANSLATION_NORM_THRESHOLD = 20.0
_DEFAULT_SINGLE_POINT_SPAN_M = 0.30
_MIN_WORKSPACE_SPAN_M = 0.05
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_zip_member_bytes(zip_path: Path, entry: str) -> bytes:
    with zipfile.ZipFile(zip_path) as zf:
        return zf.read(entry)


def _is_ignored_archive_member(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return any(p == "__MACOSX" or p.startswith("._") or p == ".DS_Store" for p in parts)


def _to_numpy(value: Any, *, dtype: Any = np.float64) -> np.ndarray:
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _load_pickle_safely(source: str | Path | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        return source
    try:
        from library.adapters.mano_fk import load_pickle_compat  # type: ignore

        loaded = load_pickle_compat(source, encoding="latin1", prefer_native_torch=True)
    except Exception:
        if isinstance(source, (bytes, bytearray)):
            loaded = pickle.loads(bytes(source))
        else:
            with Path(source).open("rb") as fh:
                loaded = pickle.load(fh)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Expected mapping inside annotation pickle, got {type(loaded).__name__}")
    return loaded


def _normalize_triplet_token(raw: str | None) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned.startswith("(") and cleaned.endswith(")"):
        inner = cleaned[1:-1]
        parts = [p.strip().strip("'\"") for p in inner.split(",")]
        return "(" + ",".join(parts) + ")"
    return cleaned


def _invert_se3(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R_orth = _orthonormalize_rotation(R)
    R_inv = R_orth.T
    t_inv = -(R_inv @ np.asarray(t, dtype=np.float64).reshape(3))
    return R_inv, t_inv


def _orthonormalize_rotation(R: np.ndarray, *, max_ortho_err: float = 1e-2) -> np.ndarray:
    """Project a near-orthonormal 3x3 rotation matrix onto float64 SO(3) via polar SVD."""
    mat = np.asarray(R, dtype=np.float64)
    if mat.shape != (3, 3) or not np.isfinite(mat).all():
        raise ValueError(f"Expected finite (3, 3) rotation matrix, got shape {mat.shape}")
    ortho_err = float(np.max(np.abs(mat.T @ mat - np.eye(3, dtype=np.float64))))
    det_raw = float(np.linalg.det(mat))
    if ortho_err > max_ortho_err or det_raw <= 0.0:
        raise ValueError(
            f"Invalid camera rotation matrix (ortho_err={ortho_err:.3e}, det={det_raw:.6f})"
        )
    u, _, vt = np.linalg.svd(mat)
    r_proj = u @ vt
    if float(np.linalg.det(r_proj)) < 0.0:
        u_fix = u.copy()
        u_fix[:, -1] *= -1.0
        r_proj = u_fix @ vt
    return np.ascontiguousarray(r_proj, dtype=np.float64)


def _cw_to_T_world_camera(R_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
    """Convert world-to-camera (R_cw, t_cw) into rigid float64 camera-to-world SE(3) T_world_camera."""
    R_wc, t_wc = _invert_se3(R_cw, t_cw)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_wc
    T[:3, 3] = t_wc
    return T


def _safe_view_filename(view_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(view_id or "view").strip()).strip("._")
    return cleaned or "view"


def _even_dimensions(w: int, h: int) -> tuple[int, int]:
    ew = max(2, int(w) - (int(w) % 2))
    eh = max(2, int(h) - (int(h) % 2))
    return (ew, eh)


def _compose_cw_with_world_transform(
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    T_world_from_calib: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map world-to-camera (R_cw, t_cw) from calibration world frame to transformed world frame.

    Given ``p_world = T_world_from_calib @ p_calib``, we obtain
    ``p_cam = T_cw_calib @ inv(T_world_from_calib) @ p_world``.
    """
    T_wc_map = np.asarray(T_world_from_calib, dtype=np.float64)
    if T_wc_map.shape != (4, 4) or not np.isfinite(T_wc_map).all():
        raise ValueError(f"T_world_from_calib must be finite (4, 4), got {T_wc_map.shape}")
    if not np.allclose(T_wc_map[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6, rtol=0.0):
        raise ValueError(f"T_world_from_calib bottom row must be [0, 0, 0, 1], got {T_wc_map[3, :]!r}")
    R_inv, t_inv = _invert_se3(T_wc_map[:3, :3], T_wc_map[:3, 3])
    R_cw_orth = _orthonormalize_rotation(R_cw)
    t_cw_vec = np.asarray(t_cw, dtype=np.float64).reshape(3)
    R_new = R_cw_orth @ R_inv
    t_new = R_cw_orth @ t_inv + t_cw_vec
    return np.ascontiguousarray(R_new, dtype=np.float64), np.ascontiguousarray(t_new, dtype=np.float64)


def _parse_extrinsic_matrix(
    raw: Any,
    *,
    translation_unit: str = "auto",
    extrinsic_convention: str = "world_to_camera",
) -> tuple[np.ndarray, np.ndarray, str, float]:
    mat = _to_numpy(raw, dtype=np.float64)
    if mat.ndim == 3 and mat.shape[0] == 1:
        mat = mat[0]
    if mat.shape not in ((4, 4), (3, 4)) or not np.isfinite(mat).all():
        raise ValueError(f"Expected finite (4, 4) or (3, 4) extrinsic matrix, got {mat.shape}")
    R = mat[:3, :3].copy()
    t_raw = mat[:3, 3].reshape(3).copy()
    scale, unit_label = _resolve_translation_scale(t_raw, translation_unit=translation_unit)
    t = t_raw * scale
    if extrinsic_convention == "camera_to_world":
        R, t = _invert_se3(R, t)
    elif extrinsic_convention != "world_to_camera":
        raise ValueError(f"Unsupported extrinsic_convention: {extrinsic_convention!r}")
    return R, t, unit_label, scale


def _resolve_translation_scale(
    t_raw: np.ndarray,
    *,
    translation_unit: str = "auto",
    declared_unit: Any = None,
) -> tuple[float, str]:
    unit_req = str(translation_unit or "auto").strip().lower()
    if unit_req != "auto":
        if unit_req not in _UNIT_SCALES_TO_M:
            raise ValueError(f"Unsupported translation_unit: {translation_unit!r}")
        scale = _UNIT_SCALES_TO_M[unit_req]
        canonical = "mm" if math.isclose(scale, 0.001) else ("cm" if math.isclose(scale, 0.01) else "m")
        return scale, canonical

    if isinstance(declared_unit, str) and declared_unit.strip():
        du = declared_unit.strip().lower()
        if du in _UNIT_SCALES_TO_M:
            scale = _UNIT_SCALES_TO_M[du]
            canonical = "mm" if math.isclose(scale, 0.001) else ("cm" if math.isclose(scale, 0.01) else "m")
            return scale, canonical

    norm_val = float(np.linalg.norm(t_raw))
    if norm_val > _AUTO_MM_TRANSLATION_NORM_THRESHOLD:
        return 0.001, "mm"
    return 1.0, "m"


@dataclass
class CameraCalibration:
    """Verified pinhole camera calibration in world-to-camera metric coordinates."""

    view_id: str
    role: str
    K: np.ndarray
    R_cw: np.ndarray
    t_cw: np.ndarray
    image_size_wh: tuple[int, int]
    calibration_ref: str = "unknown"
    dist_coeffs: np.ndarray | None = None
    translation_unit_resolved: str = "m"
    translation_scale_to_m: float = 1.0
    calibrated_resolution_wh: tuple[int, int] | None = None
    resolution_source: str = "calibration"
    per_frame_extrinsics: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    logical_name: str | None = None
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64)
        self.R_cw = _orthonormalize_rotation(np.asarray(self.R_cw, dtype=np.float64))
        self.t_cw = np.asarray(self.t_cw, dtype=np.float64).reshape(3)
        if self.K.shape != (3, 3) or not np.isfinite(self.K).all():
            raise ValueError(f"{self.view_id}: K must be finite (3, 3), got {self.K.shape}")
        if not np.isfinite(self.t_cw).all():
            raise ValueError(f"{self.view_id}: t_cw must be finite (3,)")
        w, h = int(self.image_size_wh[0]), int(self.image_size_wh[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"{self.view_id}: image_size_wh must be positive, got {self.image_size_wh!r}")
        self.image_size_wh = (w, h)
        if self.calibrated_resolution_wh is None:
            self.calibrated_resolution_wh = (w, h)
        else:
            self.calibrated_resolution_wh = (
                int(self.calibrated_resolution_wh[0]),
                int(self.calibrated_resolution_wh[1]),
            )
        if self.dist_coeffs is not None:
            dc = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1)
            self.dist_coeffs = dc if (dc.size > 0 and np.isfinite(dc).all()) else None
        if self.per_frame_extrinsics is not None:
            cleaned_pf: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for fid, (rf, tf) in self.per_frame_extrinsics.items():
                cleaned_pf[int(fid)] = (
                    _orthonormalize_rotation(np.asarray(rf, dtype=np.float64)),
                    np.asarray(tf, dtype=np.float64).reshape(3).copy(),
                )
            self.per_frame_extrinsics = cleaned_pf
        alias_list: list[str] = []
        for cand in (self.view_id, self.logical_name, *tuple(self.aliases or ())):
            if isinstance(cand, str) and cand.strip() and cand.strip() not in alias_list:
                alias_list.append(cand.strip())
        self.aliases = tuple(alias_list)

    def matches_selector(self, selector: str | None) -> bool:
        if not isinstance(selector, str) or not selector.strip():
            return False
        want = selector.strip().lower()
        return any(tok.lower() == want for tok in self.aliases)

    def has_nonzero_distortion(self) -> bool:
        return bool(self.dist_coeffs is not None and self.dist_coeffs.size > 0 and np.any(np.abs(self.dist_coeffs) > 1e-12))

    def extrinsics_for_frame(self, frame_id: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if frame_id is not None and self.per_frame_extrinsics is not None:
            pair = self.per_frame_extrinsics.get(int(frame_id))
            if pair is not None:
                return pair
        return self.R_cw, self.t_cw

    def T_world_camera(self, frame_id: int | None = None) -> np.ndarray:
        """Return rigid float64 camera-to-world pose T_world_camera (4, 4) for frame_id."""
        R_cw, t_cw = self.extrinsics_for_frame(frame_id)
        return _cw_to_T_world_camera(R_cw, t_cw)

    def T_world_camera_samples(self) -> np.ndarray:
        """Return (N, 4, 4) pose stack across per-frame extrinsics when present, else static (4, 4)."""
        if self.per_frame_extrinsics:
            return np.stack(
                [_cw_to_T_world_camera(*self.per_frame_extrinsics[fid]) for fid in sorted(self.per_frame_extrinsics)],
                axis=0,
            )
        return self.T_world_camera()

    def T_world_camera_sequence(
        self,
        rgb_frame_ids: Sequence[int | None],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Build dense (N, 4, 4) float64 camera-to-world pose track across source timeline."""
        n = len(rgb_frame_ids)
        if n <= 0:
            raise ValueError(f"{self.view_id}: rgb_frame_ids must be non-empty")
        poses = np.empty((n, 4, 4), dtype=np.float64)
        pf = self.per_frame_extrinsics
        sorted_pf_keys = sorted(pf.keys()) if pf else []
        per_frame_hits = 0
        fallback_indices: list[int] = []
        for idx, rfid in enumerate(rgb_frame_ids):
            if pf is not None and rfid is not None and int(rfid) in pf:
                R_cw, t_cw = pf[int(rfid)]
                per_frame_hits += 1
            elif pf is not None and sorted_pf_keys and rfid is not None:
                nearest = min(sorted_pf_keys, key=lambda k: abs(k - int(rfid)))
                R_cw, t_cw = pf[nearest]
                fallback_indices.append(idx)
            else:
                R_cw, t_cw = self.R_cw, self.t_cw
                if pf is not None:
                    fallback_indices.append(idx)
            poses[idx] = _cw_to_T_world_camera(R_cw, t_cw)
        centers = poses[:, :3, 3]
        max_disp = float(np.linalg.norm(centers - centers[0:1], axis=-1).max()) if n > 1 else 0.0
        max_rot = float(np.max(np.abs(poses[:, :3, :3] - poses[0:1, :3, :3]))) if n > 1 else 0.0
        diag = {
            "total_frames": int(n),
            "has_per_frame_extrinsics": bool(pf),
            "per_frame_hit_count": int(per_frame_hits),
            "fallback_frame_count": int(len(fallback_indices)),
            "fallback_frame_indices": fallback_indices[:32],
            "is_static": bool(max_disp < 1e-6 and max_rot < 1e-6),
            "max_translation_disp_m": round(max_disp, 6),
        }
        return poses, diag

    def rescale_for_resolution(
        self,
        target_wh: tuple[int, int],
        *,
        resolution_source: str = "decoded_frame",
    ) -> "CameraCalibration":
        tw, th = int(target_wh[0]), int(target_wh[1])
        if tw <= 0 or th <= 0:
            raise ValueError(f"target_wh must be positive, got {target_wh!r}")
        cur_w, cur_h = self.image_size_wh
        if (tw, th) == (cur_w, cur_h):
            return CameraCalibration(
                view_id=self.view_id,
                role=self.role,
                K=self.K.copy(),
                R_cw=self.R_cw.copy(),
                t_cw=self.t_cw.copy(),
                image_size_wh=(tw, th),
                calibration_ref=self.calibration_ref,
                dist_coeffs=None if self.dist_coeffs is None else self.dist_coeffs.copy(),
                translation_unit_resolved=self.translation_unit_resolved,
                translation_scale_to_m=self.translation_scale_to_m,
                calibrated_resolution_wh=self.calibrated_resolution_wh,
                resolution_source=resolution_source,
                per_frame_extrinsics=self.per_frame_extrinsics,
                logical_name=self.logical_name,
                aliases=self.aliases,
            )
        # If previous image_size_wh was only a principal-point estimate (2*cx, 2*cy) and the
        # decoded resolution already frames the principal point closely, K was calibrated natively
        # at (tw, th) and MUST NOT be erroneously scaled by (tw / (2*cx)).
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        if (
            self.resolution_source == "principal_point_estimate"
            and 0.0 < cx < float(tw)
            and 0.0 < cy < float(th)
            and abs(float(tw) - 2.0 * cx) / float(tw) <= 0.25
            and abs(float(th) - 2.0 * cy) / float(th) <= 0.25
        ):
            return CameraCalibration(
                view_id=self.view_id,
                role=self.role,
                K=self.K.copy(),
                R_cw=self.R_cw.copy(),
                t_cw=self.t_cw.copy(),
                image_size_wh=(tw, th),
                calibration_ref=self.calibration_ref,
                dist_coeffs=None if self.dist_coeffs is None else self.dist_coeffs.copy(),
                translation_unit_resolved=self.translation_unit_resolved,
                translation_scale_to_m=self.translation_scale_to_m,
                calibrated_resolution_wh=(tw, th),
                resolution_source=resolution_source,
                per_frame_extrinsics=self.per_frame_extrinsics,
                logical_name=self.logical_name,
                aliases=self.aliases,
            )
        sx = float(tw) / float(cur_w)
        sy = float(th) / float(cur_h)
        K_new = self.K.copy()
        K_new[0, :] *= sx
        K_new[1, :] *= sy
        return CameraCalibration(
            view_id=self.view_id,
            role=self.role,
            K=K_new,
            R_cw=self.R_cw.copy(),
            t_cw=self.t_cw.copy(),
            image_size_wh=(tw, th),
            calibration_ref=self.calibration_ref,
            dist_coeffs=None if self.dist_coeffs is None else self.dist_coeffs.copy(),
            translation_unit_resolved=self.translation_unit_resolved,
            translation_scale_to_m=self.translation_scale_to_m,
            calibrated_resolution_wh=self.calibrated_resolution_wh,
            resolution_source=resolution_source,
            per_frame_extrinsics=self.per_frame_extrinsics,
            logical_name=self.logical_name,
            aliases=self.aliases,
        )

    def with_world_transform(self, T_world_from_calib: np.ndarray) -> "CameraCalibration":
        R_new, t_new = _compose_cw_with_world_transform(self.R_cw, self.t_cw, T_world_from_calib)
        pf_new: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
        if self.per_frame_extrinsics is not None:
            pf_new = {
                int(fid): _compose_cw_with_world_transform(r, t, T_world_from_calib)
                for fid, (r, t) in self.per_frame_extrinsics.items()
            }
        return CameraCalibration(
            view_id=self.view_id,
            role=self.role,
            K=self.K.copy(),
            R_cw=R_new,
            t_cw=t_new,
            image_size_wh=self.image_size_wh,
            calibration_ref=self.calibration_ref,
            dist_coeffs=None if self.dist_coeffs is None else self.dist_coeffs.copy(),
            translation_unit_resolved=self.translation_unit_resolved,
            translation_scale_to_m=self.translation_scale_to_m,
            calibrated_resolution_wh=self.calibrated_resolution_wh,
            resolution_source=self.resolution_source,
            per_frame_extrinsics=pf_new,
            logical_name=self.logical_name,
            aliases=self.aliases,
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "logical_name": self.logical_name,
            "aliases": list(self.aliases),
            "role": self.role,
            "K": self.K.tolist(),
            "R_cw": self.R_cw.tolist(),
            "t_cw_m": self.t_cw.tolist(),
            "image_size_wh": [int(self.image_size_wh[0]), int(self.image_size_wh[1])],
            "calibrated_resolution_wh": (
                [int(self.calibrated_resolution_wh[0]), int(self.calibrated_resolution_wh[1])]
                if self.calibrated_resolution_wh is not None
                else None
            ),
            "resolution_source": self.resolution_source,
            "dist_coeffs": self.dist_coeffs.tolist() if self.dist_coeffs is not None else [],
            "translation_unit_resolved": self.translation_unit_resolved,
            "translation_scale_to_m": float(self.translation_scale_to_m),
            "calibration_ref": self.calibration_ref,
            "has_per_frame_extrinsics": bool(self.per_frame_extrinsics),
        }


# ---------------------------------------------------------------------------
# 1. TACO & OakInk2 calibration parsers
# ---------------------------------------------------------------------------


def _extract_image_size_wh(
    entry: Mapping[str, Any],
    K: np.ndarray,
) -> tuple[tuple[int, int], str]:
    raw_size = None
    for key in ("imgSize", "img_size", "image_size", "resolution_wh", "size"):
        if key in entry and entry[key] is not None:
            raw_size = entry[key]
            break
    if raw_size is not None:
        arr = _to_numpy(raw_size, dtype=np.float64).reshape(-1)
        if arr.size >= 2 and np.isfinite(arr[:2]).all() and arr[0] > 0 and arr[1] > 0:
            w, h = int(round(float(arr[0]))), int(round(float(arr[1])))
            cx, cy = float(K[0, 2]), float(K[1, 2])
            # Defensive check if calibration stored [H, W] instead of [W, H].
            if cx > w and cx < h and cy < w:
                w, h = h, w
            return (w, h), "calibration"

    if "width" in entry and "height" in entry:
        w, h = int(round(float(entry["width"]))), int(round(float(entry["height"])))
        if w > 0 and h > 0:
            return (w, h), "calibration"

    cx, cy = float(K[0, 2]), float(K[1, 2])
    if math.isfinite(cx) and math.isfinite(cy) and cx > 0.0 and cy > 0.0:
        return (max(2, int(round(2.0 * cx))), max(2, int(round(2.0 * cy)))), "principal_point_estimate"
    raise ValueError("Unable to determine image resolution from calibration entry")


def parse_taco_calibration_entry(
    view_id: str,
    entry: Mapping[str, Any],
    *,
    translation_unit: str = "auto",
    extrinsic_convention: str = "world_to_camera",
    calibration_ref: str = "unknown",
    role: str = "allocentric",
    T_world_from_calib: np.ndarray | None = None,
) -> CameraCalibration:
    """Parse one TACO ``calibration.json`` camera block (``K``, ``R``, ``T``, ``imgSize``)."""
    raw_K = None
    for key in ("K", "intrinsic", "intrinsics", "camera_matrix"):
        if key in entry and entry[key] is not None:
            raw_K = entry[key]
            break
    if raw_K is None:
        raise ValueError(f"{view_id}: calibration entry missing intrinsic matrix 'K'")
    K = _to_numpy(raw_K, dtype=np.float64)
    if K.shape == (9,):
        K = K.reshape(3, 3)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError(f"{view_id}: invalid K shape {K.shape}")

    declared_unit = entry.get("translation_unit") or entry.get("T_unit") or entry.get("units")
    raw_R = None
    for key in ("R", "rotation", "rot"):
        if key in entry and entry[key] is not None:
            raw_R = entry[key]
            break
    raw_T = None
    for key in ("T", "t", "translation", "tvec"):
        if key in entry and entry[key] is not None:
            raw_T = entry[key]
            break

    if raw_R is not None and raw_T is not None:
        R_mat = _to_numpy(raw_R, dtype=np.float64)
        if R_mat.shape == (9,):
            R_mat = R_mat.reshape(3, 3)
        t_raw = _to_numpy(raw_T, dtype=np.float64).reshape(-1)
        if R_mat.shape != (3, 3) or t_raw.shape != (3,):
            raise ValueError(f"{view_id}: invalid R/T shapes {R_mat.shape} / {t_raw.shape}")
        scale, unit_label = _resolve_translation_scale(
            t_raw,
            translation_unit=translation_unit,
            declared_unit=declared_unit,
        )
        t_m = t_raw * scale
        if extrinsic_convention == "camera_to_world":
            R_mat, t_m = _invert_se3(R_mat, t_m)
        elif extrinsic_convention != "world_to_camera":
            raise ValueError(f"Unsupported extrinsic_convention: {extrinsic_convention!r}")
    else:
        raw_ext = None
        for key in ("extrinsic", "T_cw", "M"):
            if key in entry and entry[key] is not None:
                raw_ext = entry[key]
                break
        if raw_ext is None:
            raise ValueError(f"{view_id}: calibration entry missing extrinsics ('R'+'T' or 'extrinsic')")
        eff_unit = str(declared_unit) if (translation_unit == "auto" and isinstance(declared_unit, str)) else translation_unit
        R_mat, t_m, unit_label, scale = _parse_extrinsic_matrix(
            raw_ext,
            translation_unit=eff_unit,
            extrinsic_convention=extrinsic_convention,
        )

    dist = None
    for key in ("distCoeff", "dist_coeffs", "dist", "D"):
        if key in entry and entry[key] is not None:
            dc = _to_numpy(entry[key], dtype=np.float64).reshape(-1)
            if dc.size > 0 and np.isfinite(dc).all():
                dist = dc
            break

    img_wh, res_src = _extract_image_size_wh(entry, K)
    cal = CameraCalibration(
        view_id=str(view_id),
        role=role,
        K=K,
        R_cw=R_mat,
        t_cw=t_m,
        image_size_wh=img_wh,
        calibration_ref=f"{calibration_ref}#{view_id}" if calibration_ref != "unknown" else "unknown",
        dist_coeffs=dist,
        translation_unit_resolved=unit_label,
        translation_scale_to_m=scale,
        calibrated_resolution_wh=img_wh,
        resolution_source=res_src,
    )
    if T_world_from_calib is not None:
        cal = cal.with_world_transform(T_world_from_calib)
    return cal


def parse_taco_calibration_json(
    source: str | Path | bytes | Mapping[str, Any],
    *,
    translation_unit: str = "auto",
    extrinsic_convention: str = "world_to_camera",
    calibration_ref: str | None = None,
    T_world_from_calib: np.ndarray | None = None,
) -> dict[str, CameraCalibration]:
    """Parse a TACO ``calibration.json`` file, bytes payload, or dict into CameraCalibrations."""
    ref_str = calibration_ref or "unknown"
    if isinstance(source, Mapping):
        doc = source
    elif isinstance(source, (bytes, bytearray)):
        doc = json.loads(bytes(source).decode("utf-8"))
    else:
        p = Path(source).resolve()
        ref_str = calibration_ref or str(p)
        doc = json.loads(p.read_text(encoding="utf-8"))

    if not isinstance(doc, Mapping) or not doc:
        raise ValueError("calibration.json must decode to a nonempty mapping")

    # Unwrap optional container key if top-level is not directly camera-keyed.
    if not any(k in doc for k in ("K", "intrinsic", "intrinsics", "camera_matrix")):
        if len(doc) == 1:
            only_key = next(iter(doc.keys()))
            if str(only_key).lower() in ("cameras", "calibration", "views") and isinstance(doc[only_key], Mapping):
                doc = doc[only_key]

    # Single-camera calibration dict.
    if any(k in doc for k in ("K", "intrinsic", "intrinsics", "camera_matrix")):
        vid = str(doc.get("view_id") or doc.get("camera_id") or "camera_0")
        role = "egocentric" if "ego" in vid.lower() else "allocentric"
        return {
            vid: parse_taco_calibration_entry(
                vid,
                doc,
                translation_unit=translation_unit,
                extrinsic_convention=extrinsic_convention,
                calibration_ref=ref_str,
                role=role,
                T_world_from_calib=T_world_from_calib,
            )
        }

    # Multi-camera calibration dict {view_id: {K, R, T, imgSize, ...}}.
    calibrations: dict[str, CameraCalibration] = {}
    for cam_key, entry in doc.items():
        if not isinstance(entry, Mapping):
            continue
        if not any(k in entry for k in ("K", "intrinsic", "intrinsics", "camera_matrix")):
            continue
        vid = str(cam_key)
        role = "egocentric" if "ego" in vid.lower() else "allocentric"
        calibrations[vid] = parse_taco_calibration_entry(
            vid,
            entry,
            translation_unit=translation_unit,
            extrinsic_convention=extrinsic_convention,
            calibration_ref=ref_str,
            role=role,
            T_world_from_calib=T_world_from_calib,
        )
    if not calibrations:
        raise ValueError("No valid camera calibration entries found in calibration.json")
    return calibrations


def _lookup_frame_key(frame_map: Mapping[Any, Any], fid: int) -> Any:
    if fid in frame_map:
        return frame_map[fid]
    s_fid = str(fid)
    if s_fid in frame_map:
        return frame_map[s_fid]
    padded = f"{fid:06d}"
    if padded in frame_map:
        return frame_map[padded]
    return None


def _extract_matrix_or_per_frame(
    raw: Any,
    sliced_rgb_fids: Sequence[int] | None,
) -> tuple[Any, dict[int, Any] | None]:
    """Handle OakInk2 cam_intr/cam_extr being either a static matrix or a {fid: matrix} dict."""
    if isinstance(raw, Mapping):
        if not raw:
            return None, None
        per_frame: dict[int, Any] = {}
        if sliced_rgb_fids:
            for fid in sliced_rgb_fids:
                val = _lookup_frame_key(raw, int(fid))
                if val is not None:
                    per_frame[int(fid)] = val
        if not per_frame:
            for k, v in raw.items():
                try:
                    per_frame[int(str(k).strip())] = v
                except (ValueError, TypeError):
                    continue
        if not per_frame:
            first_val = next(iter(raw.values()))
            return first_val, None
        ordered_fids = sorted(per_frame.keys())
        rep_fid = ordered_fids[len(ordered_fids) // 2]
        return per_frame[rep_fid], per_frame
    return raw, None


def _infer_camera_role(
    cam_name: str,
    cam_token: str | None,
    per_frame_extrinsics: Mapping[int, tuple[np.ndarray, np.ndarray]] | None,
) -> str:
    combined = f"{cam_name} {cam_token or ''}".lower()
    if "ego" in combined or "head" in combined or "wear" in combined:
        return "egocentric"
    if "allo" in combined or "ext" in combined or "static" in combined or "top" in combined:
        return "allocentric"
    if per_frame_extrinsics and len(per_frame_extrinsics) >= 2:
        centers = []
        for R_cw, t_cw in per_frame_extrinsics.values():
            centers.append(-(R_cw.T @ t_cw))
        c_arr = np.asarray(centers, dtype=np.float64)
        disp = float(np.linalg.norm(c_arr - c_arr[0:1], axis=-1).max())
        if disp > 0.02:
            return "egocentric"
    return "allocentric"


def parse_oakink2_camera_calibrations(
    anno: Mapping[str, Any],
    *,
    sliced_rgb_fids: Sequence[int] | None = None,
    image_sizes_by_cam: Mapping[str, tuple[int, int]] | None = None,
    anno_ref: str = "unknown",
    T_world_from_calib: np.ndarray | None = None,
    extrinsic_convention: str = "world_to_camera",
) -> tuple[dict[str, CameraCalibration], dict[str, list[str]]]:
    """Parse ``cam_def``, ``cam_intr``, ``cam_extr``, and optional distortion from OakInk2 ``anno_preview``.

    Returns ``(calibrations_by_view_id, archive_tokens_by_view_id)`` with zero
    hardcoded camera serials. Preserves both logical camera names and device
    tokens in ``CameraCalibration.logical_name`` / ``aliases`` regardless of
    ``cam_def`` orientation (``{logical: token}`` or ``{token: logical}``).
    """
    cam_def_raw = anno.get("cam_def")
    cam_intr_raw = anno.get("cam_intr")
    cam_extr_raw = anno.get("cam_extr")
    cam_dist_raw = anno.get("cam_dist") or anno.get("cam_distortion") or anno.get("dist_coeffs")
    cam_def = cam_def_raw if isinstance(cam_def_raw, Mapping) else {}
    cam_intr = cam_intr_raw if isinstance(cam_intr_raw, Mapping) else {}
    cam_extr = cam_extr_raw if isinstance(cam_extr_raw, Mapping) else {}
    cam_dist = cam_dist_raw if isinstance(cam_dist_raw, Mapping) else {}

    # Collect logical camera names from cam_def, cam_intr, cam_extr without duplicating
    # cam_def target tokens when cam_intr/cam_extr are keyed by raw device tokens.
    cam_names: list[str] = []
    seen_names: set[str] = set()
    mapped_tokens: set[str] = set()
    for k, v in cam_def.items():
        ks = str(k)
        if ks not in seen_names:
            seen_names.add(ks)
            cam_names.append(ks)
        if v is not None:
            vs = str(v).strip()
            if vs:
                mapped_tokens.add(vs)
    for src_map in (cam_intr, cam_extr):
        for k in src_map.keys():
            ks = str(k)
            if ks not in seen_names and ks not in mapped_tokens:
                seen_names.add(ks)
                cam_names.append(ks)

    calibrations: dict[str, CameraCalibration] = {}
    token_candidates: dict[str, list[str]] = {}

    for cname in cam_names:
        tokens: list[str] = []
        mapped_val: str | None = None
        if cname in cam_def and cam_def[cname] is not None:
            val_s = str(cam_def[cname]).strip()
            if val_s:
                mapped_val = val_s
                if val_s not in tokens:
                    tokens.append(val_s)
        if cname not in tokens:
            tokens.append(cname)
        token_candidates[cname] = tokens

        # Identify human-readable logical camera name when cam_def maps {serial: logical_name}
        # or {logical_name: serial}.
        logical_name: str | None = None
        for cand in (mapped_val, cname):
            if isinstance(cand, str) and any(tag in cand.lower() for tag in ("allo", "ego", "top", "left", "right", "front", "side")):
                logical_name = cand
                break
        if logical_name is None:
            logical_name = mapped_val if (mapped_val and mapped_val in cam_intr and cname not in cam_intr) else cname

        # Lookup intrinsics/extrinsics/distortion under either logical cam_name or mapped cam_def token.
        raw_k_entry = None
        raw_e_entry = None
        raw_d_entry = None
        for tok in (cname, *tokens):
            if raw_k_entry is None and tok in cam_intr:
                raw_k_entry = cam_intr[tok]
            if raw_e_entry is None and tok in cam_extr:
                raw_e_entry = cam_extr[tok]
            if raw_d_entry is None and tok in cam_dist:
                raw_d_entry = cam_dist[tok]

        if raw_k_entry is None or raw_e_entry is None:
            continue

        rep_k_raw, _ = _extract_matrix_or_per_frame(raw_k_entry, sliced_rgb_fids)
        rep_e_raw, per_frame_e_raw = _extract_matrix_or_per_frame(raw_e_entry, sliced_rgb_fids)
        if rep_k_raw is None or rep_e_raw is None:
            continue

        K = _to_numpy(rep_k_raw, dtype=np.float64)
        if K.ndim == 3 and K.shape[0] == 1:
            K = K[0]
        if K.shape != (3, 3) or not np.isfinite(K).all():
            continue

        dist_arr: np.ndarray | None = None
        if raw_d_entry is not None:
            rep_d_raw, _ = _extract_matrix_or_per_frame(raw_d_entry, sliced_rgb_fids)
            if rep_d_raw is not None:
                dc = _to_numpy(rep_d_raw, dtype=np.float64).reshape(-1)
                if dc.size > 0 and np.isfinite(dc).all() and np.any(np.abs(dc) > 1e-12):
                    dist_arr = dc

        R_cw, t_cw, unit_label, scale = _parse_extrinsic_matrix(
            rep_e_raw,
            translation_unit="auto",
            extrinsic_convention=extrinsic_convention,
        )
        per_frame_extr: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
        if per_frame_e_raw:
            pf_parsed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for fid, mat_raw in per_frame_e_raw.items():
                try:
                    rf, tf, _, _ = _parse_extrinsic_matrix(
                        mat_raw,
                        translation_unit=unit_label,
                        extrinsic_convention=extrinsic_convention,
                    )
                    pf_parsed[int(fid)] = (rf, tf)
                except ValueError:
                    continue
            if pf_parsed:
                per_frame_extr = pf_parsed

        role = _infer_camera_role(cname, tokens[0] if tokens else None, per_frame_extr)

        img_wh: tuple[int, int] | None = None
        res_src = "decoded_frame"
        if image_sizes_by_cam is not None:
            for tok in (cname, *tokens):
                if tok in image_sizes_by_cam:
                    img_wh = (int(image_sizes_by_cam[tok][0]), int(image_sizes_by_cam[tok][1]))
                    break
        if img_wh is None:
            cx, cy = float(K[0, 2]), float(K[1, 2])
            if math.isfinite(cx) and math.isfinite(cy) and cx > 0.0 and cy > 0.0:
                img_wh = (max(2, int(round(2.0 * cx))), max(2, int(round(2.0 * cy))))
                res_src = "principal_point_estimate"
            else:
                continue

        cal_ref = f"{anno_ref}:cam_intr,cam_extr#{cname}" if anno_ref != "unknown" else f"oakink2_anno#{cname}"
        cal = CameraCalibration(
            view_id=cname,
            role=role,
            K=K,
            R_cw=R_cw,
            t_cw=t_cw,
            image_size_wh=img_wh,
            calibration_ref=cal_ref,
            dist_coeffs=dist_arr,
            translation_unit_resolved=unit_label,
            translation_scale_to_m=scale,
            calibrated_resolution_wh=img_wh,
            resolution_source=res_src,
            per_frame_extrinsics=per_frame_extr,
            logical_name=logical_name,
            aliases=tuple(tokens),
        )
        if T_world_from_calib is not None:
            cal = cal.with_world_transform(T_world_from_calib)
        calibrations[cname] = cal

    return calibrations, token_candidates


# ---------------------------------------------------------------------------
# 2. Pure-geometry 3D projection & allocentric view ranking
# ---------------------------------------------------------------------------


def project_world_to_real_camera(
    points_world: np.ndarray | Sequence[Sequence[float]],
    calibration: CameraCalibration,
    *,
    frame_id: int | None = None,
    apply_distortion: bool = True,
) -> dict[str, np.ndarray]:
    """Project 3D world points ``(..., 3)`` into real camera pixel coordinates."""
    pts_in = np.asarray(points_world, dtype=np.float64)
    if pts_in.ndim == 1:
        if pts_in.shape[0] != 3:
            raise ValueError(f"Expected 3D point(s), got shape {pts_in.shape}")
        pts = pts_in.reshape(1, 3)
    else:
        if pts_in.shape[-1] != 3:
            raise ValueError(f"Expected trailing dimension 3, got shape {pts_in.shape}")
        pts = pts_in.reshape(-1, 3)

    R_cw, t_cw = calibration.extrinsics_for_frame(frame_id)
    p_cam = pts @ R_cw.T + t_cw[None, :]
    z = p_cam[:, 2]
    in_front = np.isfinite(p_cam).all(axis=-1) & (z > 1e-6)
    safe_z = np.where(in_front, z, 1.0)
    x_n = np.where(in_front, p_cam[:, 0] / safe_z, 0.0)
    y_n = np.where(in_front, p_cam[:, 1] / safe_z, 0.0)

    if apply_distortion and calibration.dist_coeffs is not None and calibration.dist_coeffs.size >= 4:
        dc = calibration.dist_coeffs
        k1, k2, p1, p2 = float(dc[0]), float(dc[1]), float(dc[2]), float(dc[3])
        k3 = float(dc[4]) if dc.size >= 5 else 0.0
        if any(abs(c) > 1e-12 for c in (k1, k2, p1, p2, k3)):
            r2 = x_n * x_n + y_n * y_n
            radial = 1.0 + k1 * r2 + k2 * (r2 * r2) + k3 * (r2 * r2 * r2)
            x_d = x_n * radial + 2.0 * p1 * x_n * y_n + p2 * (r2 + 2.0 * x_n * x_n)
            y_d = y_n * radial + p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * p2 * x_n * y_n
            x_n, y_n = x_d, y_d

    K = calibration.K
    u = K[0, 0] * x_n + K[0, 1] * y_n + K[0, 2]
    v = K[1, 1] * y_n + K[1, 2]
    uv = np.column_stack((u, v))
    w, h = calibration.image_size_wh
    in_bounds = in_front & (u >= 0.0) & (u < float(w)) & (v >= 0.0) & (v < float(h))
    return {
        "uv": uv,
        "depth_z": z,
        "in_front": in_front,
        "in_bounds": in_bounds,
        "valid": in_bounds,
        "points_cam": p_cam,
    }


def _extract_workspace_points_3d(workspace_points_m: Any) -> np.ndarray:
    arr = np.asarray(workspace_points_m, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("workspace_points_m must be non-empty")
    # Accept SE(3) pose arrays (..., 4, 4) by taking their translation vectors.
    if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
        pts = arr[..., :3, 3].reshape(-1, 3)
    elif arr.ndim == 1 and arr.shape[0] == 3:
        pts = arr.reshape(1, 3)
    elif arr.shape[-1] == 3:
        pts = arr.reshape(-1, 3)
    else:
        raise ValueError(f"Unsupported workspace_points_m shape: {arr.shape}")
    finite_mask = np.isfinite(pts).all(axis=-1)
    pts = pts[finite_mask]
    if len(pts) == 0:
        raise ValueError("workspace_points_m contains no finite 3D points")
    return pts


def compute_workspace_bounds(
    workspace_points_m: Any,
    *,
    workspace_span_m: float | None = None,
) -> tuple[np.ndarray, float]:
    """Compute workspace 3D center and metric span from object poses or 3D points."""
    pts = _extract_workspace_points_3d(workspace_points_m)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    if workspace_span_m is not None:
        span = float(workspace_span_m)
        if not math.isfinite(span) or span <= 0.0:
            raise ValueError(f"workspace_span_m must be finite and positive, got {workspace_span_m!r}")
        return center, span
    raw_span = float(np.linalg.norm(hi - lo))
    if len(pts) == 1 or raw_span < 1e-6:
        span = _DEFAULT_SINGLE_POINT_SPAN_M
    else:
        span = max(_MIN_WORKSPACE_SPAN_M, raw_span)
    return center, span


def compute_view_workspace_metrics(
    calibration: CameraCalibration,
    workspace_points_m: Any,
    *,
    workspace_span_m: float | None = None,
    frame_id: int | None = None,
) -> dict[str, Any]:
    """Evaluate transparent geometric framing metrics for one camera against 3D workspace poses."""
    pts = _extract_workspace_points_3d(workspace_points_m)
    center, span_m = compute_workspace_bounds(pts, workspace_span_m=workspace_span_m)
    w, h = calibration.image_size_wh
    fx = float(calibration.K[0, 0])

    proj_center = project_world_to_real_camera(center, calibration, frame_id=frame_id, apply_distortion=False)
    depth_z = float(proj_center["depth_z"][0])
    in_front = bool(proj_center["in_front"][0])
    center_in_bounds = bool(proj_center["in_bounds"][0])

    if in_front and depth_z > 1e-4:
        u_c = float(proj_center["uv"][0, 0])
        v_c = float(proj_center["uv"][0, 1])
        fill_ratio = float(fx * span_m / depth_z / float(w))
        norm_off = float(
            math.hypot((u_c - 0.5 * w) / max(1.0, 0.5 * w), (v_c - 0.5 * h) / max(1.0, 0.5 * h))
        )
        proj_all = project_world_to_real_camera(pts, calibration, frame_id=frame_id, apply_distortion=False)
        vis_frac = float(np.mean(proj_all["in_bounds"]))
        proj_uv: list[float] | None = [round(u_c, 2), round(v_c, 2)]
    else:
        fill_ratio = 0.0
        norm_off = None
        vis_frac = 0.0
        proj_uv = None

    return {
        "view_id": calibration.view_id,
        "role": calibration.role,
        "calibration_ref": calibration.calibration_ref,
        "resolution_wh": [int(w), int(h)],
        "fx_px": round(fx, 4),
        "img_width_px": int(w),
        "img_height_px": int(h),
        "workspace_span_m": round(float(span_m), 6),
        "depth_z_m": round(depth_z, 6),
        "in_front": in_front,
        "center_in_bounds": center_in_bounds,
        "projected_center_uv": proj_uv,
        "projected_center_norm_offset": round(norm_off, 6) if norm_off is not None else None,
        "visible_fraction": round(vis_frac, 4),
        "workspace_fill_ratio": round(fill_ratio, 6),
        "unclipped": bool(in_front and 0.0 < fill_ratio <= 1.0),
    }


def rank_allocentric_views(
    calibrations: Mapping[str, CameraCalibration] | Sequence[CameraCalibration],
    workspace_points_m: Any,
    *,
    workspace_span_m: float | None = None,
    available_view_ids: Sequence[str] | set[str] | None = None,
    per_view_coverage: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Rank allocentric cameras purely geometrically + per-view frame coverage.

    Uses ``fx * workspace_span_m / depth_z / img_width`` from actual 3D object
    poses/center with zero hardcoded camera serials. When ``per_view_coverage``
    is supplied, views with usable frame coverage (>=50% valid frames) and
    consistent temporal visibility (>=80% in-bounds across sampled frames) rank
    ahead of severely truncated or occluded views, then ordered by descending
    ``workspace_fill_ratio``.
    """
    if isinstance(calibrations, Mapping):
        cal_list = list(calibrations.values())
    else:
        cal_list = list(calibrations)

    avail_set = {str(v) for v in available_view_ids} if available_view_ids is not None else None
    rows: list[dict[str, Any]] = []
    for cal in cal_list:
        if cal.role != "allocentric":
            continue
        if avail_set is not None and cal.view_id not in avail_set:
            continue
        row = compute_view_workspace_metrics(
            cal,
            workspace_points_m,
            workspace_span_m=workspace_span_m,
        )
        row["logical_name"] = cal.logical_name
        cov = per_view_coverage.get(cal.view_id) if isinstance(per_view_coverage, Mapping) else None
        if isinstance(cov, Mapping):
            for ck in (
                "valid_ratio",
                "valid_frame_count",
                "missing_frame_count",
                "extrinsics_valid_ratio",
                "temporal_visible_fraction",
                "min_frame_visible_fraction",
            ):
                if ck in cov:
                    row[ck] = cov[ck]
        rows.append(row)

    def _sort_key(row: Mapping[str, Any]) -> tuple[int, int, int, int, float, float, float, float, str]:
        vr = row.get("valid_ratio")
        usable_i = 1 if (vr is None or float(vr) >= 0.5) else 0
        tv = row.get("temporal_visible_fraction")
        temp_vis_ok_i = 1 if (tv is None or float(tv) >= 0.8) else 0
        in_bounds_i = 1 if row["center_in_bounds"] else 0
        unclipped_i = 1 if row["unclipped"] else 0
        fill = float(row["workspace_fill_ratio"])
        vis = float(tv) if tv is not None else float(row["visible_fraction"])
        vr_val = float(vr) if vr is not None else 1.0
        neg_off = -(float(row["projected_center_norm_offset"]) if row["projected_center_norm_offset"] is not None else 1e9)
        # Sort descending on numeric quality metrics, ascending on view_id only as deterministic tie-breaker.
        return (-usable_i, -in_bounds_i, -unclipped_i, -temp_vis_ok_i, -fill, -vis, -vr_val, -neg_off, str(row["view_id"]))

    rows.sort(key=_sort_key)
    for rank_idx, row in enumerate(rows, start=1):
        row["geometric_rank"] = rank_idx
    return rows


def _evaluate_temporal_projection_coverage(
    cal: CameraCalibration,
    workspace_points_m: Any,
    source_to_rgb: Sequence[int | None],
    valid_mask: Sequence[bool],
    *,
    max_samples: int = 64,
) -> dict[str, Any]:
    """Evaluate per-frame 3D projection visibility and extrinsics coverage across the clip."""
    arr = np.asarray(workspace_points_m, dtype=np.float64)
    n_frames = len(source_to_rgb)
    if n_frames == 0:
        return {
            "temporal_visible_fraction": 0.0,
            "min_frame_visible_fraction": 0.0,
            "extrinsics_valid_ratio": 0.0,
            "sampled_frame_count": 0,
        }

    # Extrinsics coverage over mapped RGB frame IDs.
    mapped_fids = [int(f) for f in source_to_rgb if f is not None]
    if cal.per_frame_extrinsics is not None and mapped_fids:
        extr_hits = sum(1 for fid in mapped_fids if fid in cal.per_frame_extrinsics)
        extr_ratio = round(float(extr_hits) / float(len(mapped_fids)), 4)
    else:
        extr_ratio = 1.0 if mapped_fids else 0.0

    # Sample evenly including first, middle, and last frame.
    if n_frames <= max_samples:
        sample_indices = list(range(n_frames))
    else:
        idx_set = {0, n_frames // 2, n_frames - 1}
        for i in np.linspace(0, n_frames - 1, max_samples, dtype=int).tolist():
            idx_set.add(int(i))
        sample_indices = sorted(idx_set)

    # Check if workspace_points_m is time-indexed matching n_frames (e.g. (N, M, 4, 4) or (N, M, 3)).
    is_time_indexed = arr.ndim >= 3 and arr.shape[0] == n_frames
    static_pts = None if is_time_indexed else _extract_workspace_points_3d(arr)

    frame_vis: list[float] = []
    for fi in sample_indices:
        rfid = source_to_rgb[fi]
        if is_time_indexed:
            pts_t = _extract_workspace_points_3d(arr[fi])
        else:
            assert static_pts is not None
            pts_t = static_pts
        proj = project_world_to_real_camera(pts_t, cal, frame_id=rfid, apply_distortion=False)
        frame_vis.append(float(np.mean(proj["in_bounds"])))

    return {
        "temporal_visible_fraction": round(float(np.mean(frame_vis)), 4) if frame_vis else 0.0,
        "min_frame_visible_fraction": round(float(np.min(frame_vis)), 4) if frame_vis else 0.0,
        "extrinsics_valid_ratio": extr_ratio,
        "sampled_frame_count": len(sample_indices),
    }


def _select_primary_view_id(
    selected_views: Sequence[Mapping[str, Any]],
    *,
    explicit_primary_view: str | None = None,
) -> str:
    """Resolve the single primary camera view_id (explicit selector or top-ranked allocentric)."""
    if not selected_views:
        raise ValueError("Cannot select primary view from empty selected_views")
    if explicit_primary_view is not None and str(explicit_primary_view).strip():
        want = str(explicit_primary_view).strip()
        for v in selected_views:
            cal = v.get("calibration_obj")
            if isinstance(cal, CameraCalibration) and cal.matches_selector(want):
                return str(v["view_id"])
            for field in ("view_id", "logical_name", "archive_token"):
                val = v.get(field)
                if isinstance(val, str) and val.strip().lower() == want.lower():
                    return str(v["view_id"])
        avail = [
            f"{v.get('view_id')}" + (f" ({v.get('logical_name')})" if v.get("logical_name") and v.get("logical_name") != v.get("view_id") else "")
            for v in selected_views
        ]
        raise ValueError(
            f"Requested primary_view={explicit_primary_view!r} not found among discovered views {avail}"
        )
    # Default: prefer top-ranked allocentric camera (complete workspace coverage, stable pinhole);
    # fall back to first available view (e.g. egocentric-only clips).
    for v in selected_views:
        if v.get("role") == "allocentric":
            return str(v["view_id"])
    return str(selected_views[0]["view_id"])


# ---------------------------------------------------------------------------
# 3. OakInk2 non-uniform frame_id_list slicing & tar discovery
# ---------------------------------------------------------------------------


def slice_oakink2_frame_id_list(
    frame_id_list: Sequence[int],
    *,
    mocap_start: int | None = None,
    mocap_end: int | None = None,
    target_mocap_frame_ids: Sequence[int] | None = None,
    n_frames: int | None = None,
    timestamps: Sequence[float] | np.ndarray | None = None,
    source_fps: float = 120.0,
) -> dict[str, Any]:
    """Slice OakInk2 ``frame_id_list`` over ``[mocap_start, mocap_end]`` preserving 3/4/5 spacing.

    Returns exact ``source_to_rgb_frame_id`` mapping, spacing diagnostics, and
    timestamp alignment verification (``timestamp_max_diff_s`` when ``timestamps``
    is supplied, or ``None`` when unverified).
    """
    if not math.isfinite(float(source_fps)) or float(source_fps) <= 0.0:
        raise ValueError(f"source_fps must be finite and positive, got {source_fps!r}")

    all_fids = sorted({int(x) for x in frame_id_list})
    lo = None if mocap_start is None else int(mocap_start)
    hi = None if mocap_end is None else int(mocap_end)
    if lo is not None and hi is not None and hi < lo:
        raise ValueError(f"Invalid OakInk2 mocap slice [{lo}, {hi}]")

    sliced = [
        fid for fid in all_fids
        if (lo is None or fid >= lo) and (hi is None or fid <= hi)
    ]

    if target_mocap_frame_ids is not None:
        target_ids = [int(x) for x in target_mocap_frame_ids]
        eff_n = len(target_ids)
        sliced_set = set(sliced)
        source_to_rgb: list[int | None] = [fid if fid in sliced_set else None for fid in target_ids]
    else:
        eff_n = len(sliced) if n_frames is None else int(n_frames)
        if eff_n < 0:
            raise ValueError(f"n_frames must be non-negative, got {eff_n!r}")
        source_to_rgb = [sliced[i] if i < len(sliced) else None for i in range(eff_n)]

    mapped_fids = [fid for fid in source_to_rgb if fid is not None]
    steps = [int(b - a) for a, b in zip(sliced[:-1], sliced[1:])] if len(sliced) >= 2 else []
    unique_steps = sorted(set(steps))
    monotonic_strict = all(b > a for a, b in zip(mapped_fids[:-1], mapped_fids[1:])) if len(mapped_fids) >= 2 else True

    first_mapped = mapped_fids[0] if mapped_fids else None
    last_mapped = mapped_fids[-1] if mapped_fids else None
    start_fid_offset = (
        int(source_to_rgb[0] - lo)
        if (lo is not None and eff_n > 0 and source_to_rgb[0] is not None)
        else None
    )
    end_fid_offset = (
        int(source_to_rgb[-1] - hi)
        if (hi is not None and eff_n > 0 and source_to_rgb[-1] is not None)
        else None
    )
    expected_start_abs_s = round(float(first_mapped) / float(source_fps), 6) if first_mapped is not None else None
    expected_end_abs_s = round(float(last_mapped) / float(source_fps), 6) if last_mapped is not None else None

    ts_max_diff: float | None = None
    ts_mean_diff: float | None = None
    pts_origin_s: float | None = None
    timestamp_origin_mode: str = "unverified"
    absolute_start_offset_s: float | None = None
    anchor_checks: list[dict[str, Any]] = []
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if len(ts_arr) != eff_n:
            raise ValueError(f"timestamps length ({len(ts_arr)}) != target frame count ({eff_n})")
        if eff_n > 0:
            pts_origin_s = round(float(ts_arr[0]), 6)
        if eff_n > 0 and mapped_fids:
            first_idx = next(i for i, fid in enumerate(source_to_rgb) if fid is not None)
            first_fid = source_to_rgb[first_idx]
            assert first_fid is not None
            base_ts = float(ts_arr[first_idx])
            if abs(float(ts_arr[0])) <= 1e-6:
                timestamp_origin_mode = "zero_based_relative"
                absolute_start_offset_s = 0.0 if first_idx == 0 else round(base_ts, 6)
            elif expected_start_abs_s is not None and abs(float(ts_arr[0]) - expected_start_abs_s) <= 1e-4:
                timestamp_origin_mode = "absolute_mocap_clock"
                absolute_start_offset_s = round(float(ts_arr[0]) - expected_start_abs_s, 6)
            else:
                timestamp_origin_mode = "offset_shifted"
                absolute_start_offset_s = (
                    round(float(ts_arr[0]) - expected_start_abs_s, 6)
                    if expected_start_abs_s is not None
                    else round(float(ts_arr[0]), 6)
                )
            diffs: list[float] = []
            for i, fid in enumerate(source_to_rgb):
                if fid is None:
                    continue
                rgb_dt = float(fid - first_fid) / float(source_fps)
                clip_dt = float(ts_arr[i]) - base_ts
                diffs.append(abs(rgb_dt - clip_dt))
            if diffs:
                ts_max_diff = round(float(max(diffs)), 6)
                ts_mean_diff = round(float(np.mean(diffs)), 6)
            for label, aidx in (("first", 0), ("middle", eff_n // 2), ("last", eff_n - 1)):
                fid = source_to_rgb[aidx]
                clip_rel = float(ts_arr[aidx]) - base_ts
                rgb_rel = float(fid - first_fid) / float(source_fps) if fid is not None else None
                rgb_abs = float(fid) / float(source_fps) if fid is not None else None
                anchor_checks.append(
                    {
                        "anchor": label,
                        "source_idx": int(aidx),
                        "rgb_frame_id": int(fid) if fid is not None else None,
                        "pts_s": round(float(ts_arr[aidx]), 6),
                        "clip_rel_s": round(clip_rel, 6),
                        "rgb_rel_s": round(rgb_rel, 6) if rgb_rel is not None else None,
                        "rgb_abs_s": round(rgb_abs, 6) if rgb_abs is not None else None,
                        "rel_diff_s": round(abs(rgb_rel - clip_rel), 6) if rgb_rel is not None else None,
                    }
                )

    mapping_mode = "non_uniform_frame_id_map"
    return {
        "n_frames": int(eff_n),
        "mocap_start": lo,
        "mocap_end": hi,
        "source_fps": float(source_fps),
        "sliced_rgb_frame_ids": sliced,
        "source_to_rgb_frame_id": source_to_rgb,
        "frame_id_steps": steps,
        "unique_frame_id_steps": unique_steps,
        "frame_id_steps_summary": {
            "min_step": min(steps) if steps else None,
            "max_step": max(steps) if steps else None,
            "unique_steps": unique_steps,
        },
        "frame_mapping_mode": mapping_mode,
        "monotonic_strict": monotonic_strict,
        "start_fid_offset": start_fid_offset,
        "end_fid_offset": end_fid_offset,
        "pts_origin_s": pts_origin_s,
        "expected_start_abs_s": expected_start_abs_s,
        "expected_end_abs_s": expected_end_abs_s,
        "timestamp_origin_mode": timestamp_origin_mode,
        "absolute_start_offset_s": absolute_start_offset_s,
        "anchor_checks": anchor_checks,
        "timestamp_max_diff_s": ts_max_diff,
        "timestamp_mean_diff_s": ts_mean_diff,
    }


def _extract_frame_id_from_stem(stem: str) -> int | None:
    if stem.isdigit():
        return int(stem)
    m = re.search(r"(\d+)$", stem)
    if m:
        return int(m.group(1))
    return None


def _index_oakink2_image_archive(
    archive_path: Path,
    *,
    sequence_name: str | None = None,
) -> tuple[dict[str, dict[int, str]], str]:
    """Index available PNG/JPG frame paths per camera directory token in tar or directory."""
    by_token: dict[str, dict[int, str]] = {}
    filtered_by_token: dict[str, dict[int, str]] = {}

    if archive_path.is_dir():
        for p in sorted(archive_path.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            rel = p.relative_to(archive_path)
            if _is_ignored_archive_member(rel.as_posix()) or len(rel.parts) < 2:
                continue
            cam_token = rel.parts[-2]
            fid = _extract_frame_id_from_stem(p.stem)
            if fid is None:
                continue
            resolved_str = str(p.resolve())
            by_token.setdefault(cam_token, {})[fid] = resolved_str
            if sequence_name and sequence_name in rel.parts:
                filtered_by_token.setdefault(cam_token, {})[fid] = resolved_str
        return (filtered_by_token if filtered_by_token else by_token), "directory"

    if not archive_path.is_file():
        raise FileNotFoundError(f"OakInk2 RGB archive not found: {archive_path}")

    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or _is_ignored_archive_member(member.name):
                continue
            lower = member.name.lower()
            if not lower.endswith(_IMAGE_SUFFIXES):
                continue
            parts = [p for p in PurePosixPath(member.name).parts if p not in ("", ".")]
            if len(parts) < 2:
                continue
            cam_token = parts[-2]
            fid = _extract_frame_id_from_stem(PurePosixPath(parts[-1]).stem)
            if fid is None:
                continue
            by_token.setdefault(cam_token, {})[fid] = member.name
            if sequence_name and sequence_name in parts:
                filtered_by_token.setdefault(cam_token, {})[fid] = member.name
    return (filtered_by_token if filtered_by_token else by_token), "tar"


def _probe_oakink2_image_sizes(
    archive_path: Path,
    archive_kind: str,
    frames_by_token: Mapping[str, Mapping[int, str]],
) -> dict[str, tuple[int, int]]:
    sizes: dict[str, tuple[int, int]] = {}
    if archive_kind == "directory":
        for token, fmap in frames_by_token.items():
            if not fmap:
                continue
            first_path = fmap[min(fmap.keys())]
            try:
                with Image.open(first_path) as im:
                    sizes[token] = (int(im.width), int(im.height))
            except Exception:
                continue
        return sizes

    with tarfile.open(archive_path, "r:*") as tf:
        for token, fmap in frames_by_token.items():
            if not fmap:
                continue
            member_name = fmap[min(fmap.keys())]
            try:
                extracted = tf.extractfile(member_name)
                if extracted is None:
                    continue
                with Image.open(io.BytesIO(extracted.read())) as im:
                    sizes[token] = (int(im.width), int(im.height))
            except Exception:
                continue
    return sizes


def discover_oakink2_real_rgb(
    oakink2_tar_path: str | Path,
    oakink2_anno_pkl_path: str | Path | Mapping[str, Any],
    *,
    mocap_start: int | None = None,
    mocap_end: int | None = None,
    target_mocap_frame_ids: Sequence[int] | None = None,
    n_frames: int | None = None,
    timestamps: Sequence[float] | np.ndarray | None = None,
    source_fps: float = 120.0,
    workspace_points_m: Any | None = None,
    workspace_span_m: float | None = None,
    n_allocentric_views: int = 1,
    include_egocentric: bool = True,
    primary_view: str | None = None,
    sequence_name: str | None = None,
    T_world_from_calib: np.ndarray | None = None,
    extrinsic_convention: str = "world_to_camera",
    preloaded_oakink2_anno: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Discover, audit per-frame coverage, rank, and align real OakInk2 multi-view RGB frames."""
    tar_path = Path(oakink2_tar_path).resolve()
    if not tar_path.exists():
        raise FileNotFoundError(f"OakInk2 RGB archive not found: {tar_path}")

    anno_ref = str(Path(oakink2_anno_pkl_path).resolve()) if isinstance(oakink2_anno_pkl_path, (str, Path)) else "in_memory_anno"
    anno = preloaded_oakink2_anno if isinstance(preloaded_oakink2_anno, Mapping) else _load_pickle_safely(oakink2_anno_pkl_path)

    raw_fid_list = anno.get("frame_id_list")
    if raw_fid_list is None:
        raise ValueError("OakInk2 annotation missing 'frame_id_list'")
    slice_info = slice_oakink2_frame_id_list(
        [int(x) for x in raw_fid_list],
        mocap_start=mocap_start,
        mocap_end=mocap_end,
        target_mocap_frame_ids=target_mocap_frame_ids,
        n_frames=n_frames,
        timestamps=timestamps,
        source_fps=source_fps,
    )
    eff_n = int(slice_info["n_frames"])
    source_to_rgb: list[int | None] = list(slice_info["source_to_rgb_frame_id"])
    sliced_fids: list[int] = list(slice_info["sliced_rgb_frame_ids"])

    seq_label = sequence_name or (Path(oakink2_anno_pkl_path).stem if isinstance(oakink2_anno_pkl_path, (str, Path)) else None)
    frames_by_token, archive_kind = _index_oakink2_image_archive(tar_path, sequence_name=seq_label)
    sizes_by_token = _probe_oakink2_image_sizes(tar_path, archive_kind, frames_by_token)

    calibrations, token_candidates = parse_oakink2_camera_calibrations(
        anno,
        sliced_rgb_fids=sliced_fids,
        image_sizes_by_cam=sizes_by_token,
        anno_ref=anno_ref,
        T_world_from_calib=T_world_from_calib,
        extrinsic_convention=extrinsic_convention,
    )

    # Match each logical camera to its archive directory token (zero serial hardcoding).
    matched_token_by_view: dict[str, str] = {}
    for view_id, cand_tokens in token_candidates.items():
        for tok in cand_tokens:
            if tok in frames_by_token:
                matched_token_by_view[view_id] = tok
                break
    # Also include any archive camera folder not listed in cam_def/cam_intr if calibrations exist.
    for tok in frames_by_token:
        if tok not in matched_token_by_view.values() and tok in calibrations:
            matched_token_by_view[tok] = tok

    # Derive workspace points from obj_transf in anno if caller did not pass workspace_points_m.
    ws_pts = workspace_points_m
    if ws_pts is None:
        ws_pts = _extract_oakink2_anno_object_centers(anno, sliced_fids, T_world_from_calib=T_world_from_calib)
    if ws_pts is None:
        raise ValueError("workspace_points_m (or obj_transf in OakInk2 anno) is required for geometric view ranking")

    ws_center, ws_span = compute_workspace_bounds(ws_pts, workspace_span_m=workspace_span_m)
    avail_views = sorted(matched_token_by_view.keys())

    # Pre-audit per-frame archive validity, extrinsics coverage, and temporal 3D projection visibility
    # across ALL available cameras BEFORE ranking and selecting the primary camera!
    per_view_precomputed: dict[str, dict[str, Any]] = {}
    per_view_coverage: dict[str, dict[str, Any]] = {}
    all_views_audit: list[dict[str, Any]] = []
    for vid in avail_views:
        tok = matched_token_by_view[vid]
        fmap = frames_by_token[tok]
        cal = calibrations.get(vid)
        if cal is not None and tok in sizes_by_token and tuple(sizes_by_token[tok]) != cal.image_size_wh:
            cal = cal.rescale_for_resolution(sizes_by_token[tok], resolution_source="decoded_frame")
            calibrations[vid] = cal

        valid_mask: list[bool] = []
        missing_indices: list[int] = []
        member_per_frame: list[str | None] = []
        for idx, rfid in enumerate(source_to_rgb):
            if rfid is not None and int(rfid) in fmap:
                valid_mask.append(True)
                member_per_frame.append(fmap[int(rfid)])
            else:
                valid_mask.append(False)
                missing_indices.append(idx)
                member_per_frame.append(None)

        valid_cnt = sum(1 for ok in valid_mask if ok)
        missing_cnt = eff_n - valid_cnt
        valid_ratio = round(float(valid_cnt) / float(eff_n), 4) if eff_n > 0 else 0.0
        temp_cov = (
            _evaluate_temporal_projection_coverage(cal, ws_pts, source_to_rgb, valid_mask)
            if cal is not None
            else {
                "temporal_visible_fraction": 0.0,
                "min_frame_visible_fraction": 0.0,
                "extrinsics_valid_ratio": 0.0,
                "sampled_frame_count": 0,
            }
        )
        cov_row = {
            "valid_frame_count": valid_cnt,
            "missing_frame_count": missing_cnt,
            "valid_ratio": valid_ratio,
            **temp_cov,
        }
        per_view_coverage[vid] = cov_row
        per_view_precomputed[vid] = {
            "tok": tok,
            "fmap": fmap,
            "cal": cal,
            "valid_mask": valid_mask,
            "missing_indices": missing_indices,
            "member_per_frame": member_per_frame,
            "coverage": cov_row,
        }
        all_views_audit.append(
            {
                "view_id": vid,
                "logical_name": cal.logical_name if cal is not None else None,
                "archive_token": tok,
                "role": cal.role if cal is not None else ("egocentric" if "ego" in vid.lower() else "allocentric"),
                "resolution_wh": list(sizes_by_token[tok]) if tok in sizes_by_token else (list(cal.image_size_wh) if cal is not None else [0, 0]),
                **cov_row,
            }
        )

    # Rank allocentric views using both pure geometry AND verified per-frame coverage!
    allo_ranking = rank_allocentric_views(
        calibrations,
        ws_pts,
        workspace_span_m=ws_span,
        available_view_ids=avail_views,
        per_view_coverage=per_view_coverage,
    )
    selected_allo_ids = [row["view_id"] for row in allo_ranking[: max(0, int(n_allocentric_views))]]

    # If caller explicitly requests a primary_view among available views, guarantee it is selected.
    explicit_primary_resolved: str | None = None
    if primary_view is not None and str(primary_view).strip():
        want = str(primary_view).strip()
        for vid in avail_views:
            cal = calibrations.get(vid)
            tok = matched_token_by_view[vid]
            if (
                (cal is not None and cal.matches_selector(want))
                or vid.lower() == want.lower()
                or tok.lower() == want.lower()
            ):
                explicit_primary_resolved = vid
                break
        if explicit_primary_resolved is None:
            avail_desc = [
                f"{a['view_id']}" + (f" ({a['logical_name']})" if a.get("logical_name") and a["logical_name"] != a["view_id"] else "")
                for a in all_views_audit
            ]
            raise ValueError(
                f"Requested primary_view={primary_view!r} not found in OakInk2 archive {tar_path} "
                f"(available views={avail_desc})"
            )
        if explicit_primary_resolved not in selected_allo_ids:
            cal_p = calibrations.get(explicit_primary_resolved)
            if cal_p is None or cal_p.role == "allocentric":
                selected_allo_ids = [explicit_primary_resolved, *[x for x in selected_allo_ids if x != explicit_primary_resolved]]

    selected_allo_set = set(selected_allo_ids)
    for row in allo_ranking:
        row["selected"] = row["view_id"] in selected_allo_set

    ego_view_ids = [
        vid for vid in avail_views
        if (
            (vid in calibrations and calibrations[vid].role == "egocentric")
            or (vid not in calibrations and "ego" in vid.lower())
        )
    ]

    selected_order: list[str] = []
    if include_egocentric and ego_view_ids:
        selected_order.append(ego_view_ids[0])
    elif explicit_primary_resolved is not None and explicit_primary_resolved in ego_view_ids:
        selected_order.append(explicit_primary_resolved)
    for vid in selected_allo_ids:
        if vid not in selected_order:
            selected_order.append(vid)
    if explicit_primary_resolved is not None and explicit_primary_resolved not in selected_order:
        selected_order.append(explicit_primary_resolved)
    if not selected_order:
        raise ValueError(
            f"No matching real RGB views found in OakInk2 archive {tar_path} "
            f"(available tokens={sorted(frames_by_token.keys())}, calibrations={sorted(calibrations.keys())})"
        )

    metrics_by_id = {row["view_id"]: row for row in allo_ranking}
    selected_views: list[dict[str, Any]] = []
    for vid in selected_order:
        pre = per_view_precomputed[vid]
        tok = pre["tok"]
        fmap = pre["fmap"]
        cal = pre["cal"]
        valid_mask = pre["valid_mask"]
        missing_indices = pre["missing_indices"]
        member_per_frame = pre["member_per_frame"]
        cov = pre["coverage"]
        role = cal.role if cal is not None else ("egocentric" if "ego" in vid.lower() else "allocentric")
        res_wh = list(sizes_by_token[tok]) if tok in sizes_by_token else (
            list(cal.image_size_wh) if cal is not None else [0, 0]
        )

        metric = metrics_by_id.get(vid)
        if metric is None and cal is not None:
            metric = compute_view_workspace_metrics(cal, ws_pts, workspace_span_m=ws_span)

        valid_cnt = int(cov["valid_frame_count"])
        missing_cnt = int(cov["missing_frame_count"])
        selected_views.append(
            {
                "view_id": vid,
                "logical_name": cal.logical_name if cal is not None else None,
                "role": role,
                "archive_token": tok,
                "source_kind": "oakink2_dir" if archive_kind == "directory" else "oakink2_tar",
                "source_path": str(tar_path),
                "archive_entry": f"{tok}/<frame_id>.png",
                "resolution_wh": [int(res_wh[0]), int(res_wh[1])],
                "calibrated_resolution_wh": (
                    list(cal.calibrated_resolution_wh) if cal is not None and cal.calibrated_resolution_wh else None
                ),
                "calibration_ref": cal.calibration_ref if cal is not None else "unknown",
                "calibration_obj": cal,
                "calibration": cal.to_json_dict() if cal is not None else "unknown",
                "workspace_fill_ratio": metric["workspace_fill_ratio"] if metric is not None else None,
                "depth_z_m": metric["depth_z_m"] if metric is not None else None,
                "center_in_bounds": metric["center_in_bounds"] if metric is not None else None,
                "visible_fraction": metric["visible_fraction"] if metric is not None else None,
                "temporal_visible_fraction": cov["temporal_visible_fraction"],
                "min_frame_visible_fraction": cov["min_frame_visible_fraction"],
                "extrinsics_valid_ratio": cov["extrinsics_valid_ratio"],
                "frame_count_expected": eff_n,
                "frame_count_actual": len(fmap),
                "frame_mapping_mode": slice_info["frame_mapping_mode"],
                "source_to_rgb_frame_id": list(source_to_rgb),
                "member_per_frame": member_per_frame,
                "valid_mask": valid_mask,
                "valid_frame_count": valid_cnt,
                "missing_frame_count": missing_cnt,
                "missing_frame_indices": missing_indices,
                "missing_frame_status": "unknown" if missing_cnt > 0 else "none",
                "timestamp_max_diff_s": slice_info["timestamp_max_diff_s"],
                "timestamp_mean_diff_s": slice_info["timestamp_mean_diff_s"],
            }
        )

    primary_view_id = _select_primary_view_id(selected_views, explicit_primary_view=explicit_primary_resolved or primary_view)
    all_valid_mask = [all(v["valid_mask"][i] for v in selected_views) for i in range(eff_n)]
    any_valid_mask = [any(v["valid_mask"][i] for v in selected_views) for i in range(eff_n)]
    return {
        "dataset_format": "oakink2",
        "source_refs": {
            "oakink2_tar_path": str(tar_path),
            "oakink2_anno_pkl_path": anno_ref,
            "sequence_name": seq_label,
            "mocap_start": slice_info["mocap_start"],
            "mocap_end": slice_info["mocap_end"],
            "source_fps": float(source_fps),
        },
        "n_frames": eff_n,
        "frame_mapping_mode": slice_info["frame_mapping_mode"],
        "frame_id_steps_summary": slice_info["frame_id_steps_summary"],
        "timestamp_max_diff_s": slice_info["timestamp_max_diff_s"],
        "timeline_alignment": {
            "monotonic_strict": slice_info["monotonic_strict"],
            "start_fid_offset": slice_info["start_fid_offset"],
            "end_fid_offset": slice_info["end_fid_offset"],
            "pts_origin_s": slice_info["pts_origin_s"],
            "expected_start_abs_s": slice_info["expected_start_abs_s"],
            "expected_end_abs_s": slice_info["expected_end_abs_s"],
            "timestamp_origin_mode": slice_info["timestamp_origin_mode"],
            "absolute_start_offset_s": slice_info["absolute_start_offset_s"],
            "anchor_checks": slice_info["anchor_checks"],
        },
        "workspace_center_world_m": [round(float(x), 6) for x in ws_center],
        "workspace_span_m": round(float(ws_span), 6),
        "primary_view_id": primary_view_id,
        "all_views_audit": all_views_audit,
        "allocentric_ranking": allo_ranking,
        "selected_views": selected_views,
        "all_views_valid_mask": all_valid_mask,
        "any_view_valid_mask": any_valid_mask,
    }


def _extract_oakink2_anno_object_centers(
    anno: Mapping[str, Any],
    sliced_fids: Sequence[int],
    *,
    T_world_from_calib: np.ndarray | None = None,
) -> np.ndarray | None:
    obj_transf = anno.get("obj_transf")
    if not isinstance(obj_transf, Mapping) or not obj_transf:
        return None
    pts: list[np.ndarray] = []
    fids = list(sliced_fids) if sliced_fids else []
    for frame_map in obj_transf.values():
        if not isinstance(frame_map, Mapping):
            continue
        keys_to_read = fids if fids else list(frame_map.keys())
        for fk in keys_to_read:
            raw = _lookup_frame_key(frame_map, int(fk)) if isinstance(fk, int) else frame_map.get(fk)
            if raw is None:
                continue
            mat = _to_numpy(raw, dtype=np.float64)
            if mat.ndim == 3 and mat.shape[0] == 1:
                mat = mat[0]
            if mat.shape == (4, 4) and np.isfinite(mat).all():
                pts.append(mat[:3, 3])
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    if T_world_from_calib is not None:
        T = np.asarray(T_world_from_calib, dtype=np.float64)
        arr = arr @ T[:3, :3].T + T[:3, 3][None, :]
    return arr


# ---------------------------------------------------------------------------
# 4. TACO Official archive discovery & alignment
# ---------------------------------------------------------------------------


def _path_matches_taco_sequence(
    rel_path: str,
    *,
    triplet_dir: str | None,
    sequence_id: str | None,
) -> bool:
    if _is_ignored_archive_member(rel_path):
        return False
    parts = [p for p in PurePosixPath(rel_path).parts if p not in ("", ".")]
    if not parts:
        return False
    if sequence_id is not None:
        stem_matches = PurePosixPath(parts[-1]).stem == sequence_id
        if sequence_id not in parts and not stem_matches:
            return False
    if triplet_dir is not None:
        want = _normalize_triplet_token(triplet_dir)
        triplet_parts = [_normalize_triplet_token(p) for p in parts if p.startswith("(") and p.endswith(")")]
        if triplet_parts and want not in triplet_parts:
            return False
    return True


def _derive_taco_allocentric_view_id(rel_path: str, sequence_id: str | None) -> str:
    parts = [p for p in PurePosixPath(rel_path).parts if p not in ("", ".")]
    fname = parts[-1]
    stem = PurePosixPath(fname).stem
    if stem.lower() in ("color", "rgb", "video") and len(parts) >= 2:
        parent = parts[-2]
        if parent != sequence_id and not (parent.startswith("(") and parent.endswith(")")):
            return parent
    return stem


def _scan_taco_zip_or_dir_entries(
    source: Path,
    *,
    suffixes: tuple[str, ...],
    triplet_dir: str | None,
    sequence_id: str | None,
) -> list[tuple[Path, str | None, str]]:
    """Return list of ``(container_path, zip_entry_or_none, logical_rel_path)`` matching sequence."""
    hits: list[tuple[Path, str | None, str]] = []
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            for info in zf.infolist():
                if info.is_dir() or _is_ignored_archive_member(info.filename):
                    continue
                if not info.filename.lower().endswith(suffixes):
                    continue
                if _path_matches_taco_sequence(info.filename, triplet_dir=triplet_dir, sequence_id=sequence_id):
                    hits.append((source, info.filename, info.filename))
        return hits

    if source.is_dir():
        # Support nested .zip files (e.g. Allocentric_RGB_Videos/*.zip) AND extracted files.
        for sub_zip in sorted(source.rglob("*.zip")):
            if not sub_zip.is_file() or _is_ignored_archive_member(sub_zip.name):
                continue
            with zipfile.ZipFile(sub_zip) as zf:
                for info in zf.infolist():
                    if info.is_dir() or _is_ignored_archive_member(info.filename):
                        continue
                    if not info.filename.lower().endswith(suffixes):
                        continue
                    # Include zip stem in virtual path for matching per-triplet or per-sequence zips.
                    virtual_rel = f"{sub_zip.stem}/{info.filename}"
                    if _path_matches_taco_sequence(
                        info.filename, triplet_dir=triplet_dir, sequence_id=sequence_id
                    ) or _path_matches_taco_sequence(
                        virtual_rel, triplet_dir=triplet_dir, sequence_id=sequence_id
                    ):
                        hits.append((sub_zip, info.filename, info.filename))
        for fp in sorted(source.rglob("*")):
            if not fp.is_file() or not fp.name.lower().endswith(suffixes):
                continue
            rel = fp.relative_to(source).as_posix()
            if _path_matches_taco_sequence(rel, triplet_dir=triplet_dir, sequence_id=sequence_id):
                hits.append((fp, None, rel))
    return hits


def _probe_mp4_exact_metadata(mp4_path: Path) -> dict[str, Any]:
    """Probe exact readable frame count, resolution, and FPS of an MP4 via OpenCV or ffprobe fallback."""
    try:
        import cv2
    except ImportError:
        ffprobe_bin = shutil.which("ffprobe")
        if not ffprobe_bin:
            raise RuntimeError(f"Neither cv2 nor ffprobe is available to probe MP4 video: {mp4_path}")
        raw = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_packets",
                "-of",
                "json",
                str(mp4_path),
            ],
            text=True,
        )
        doc = json.loads(raw)
        streams = doc.get("streams") or []
        if not streams:
            raise RuntimeError(f"ffprobe found no video stream in: {mp4_path}")
        st = streams[0]
        width = int(st.get("width") or 0)
        height = int(st.get("height") or 0)
        reported_raw = st.get("nb_frames")
        reported_count = int(reported_raw) if (isinstance(reported_raw, str) and reported_raw.isdigit()) else int(reported_raw or 0)
        pkts_raw = st.get("nb_read_packets")
        exact_count = int(pkts_raw) if (isinstance(pkts_raw, str) and pkts_raw.isdigit()) else int(pkts_raw or reported_count)
        fps_val: float | None = None
        for fk in ("avg_frame_rate", "r_frame_rate"):
            fr = str(st.get(fk) or "").strip()
            if "/" in fr:
                num_s, den_s = fr.split("/", 1)
                try:
                    num, den = float(num_s), float(den_s)
                    if den > 0 and num > 0:
                        fps_val = num / den
                        break
                except ValueError:
                    pass
        return {
            "frame_count": exact_count,
            "reported_frame_count": reported_count or exact_count,
            "resolution_wh": [width, height],
            "fps": fps_val if (fps_val is not None and math.isfinite(fps_val) and fps_val > 0.0) else None,
        }

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open MP4 video: {mp4_path}")
    try:
        reported_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        # Count exact decodable frames via fast grab() so container header mismatches never lie.
        exact_count = 0
        while cap.grab():
            exact_count += 1
        if width <= 0 or height <= 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if ok and frame is not None:
                height, width = int(frame.shape[0]), int(frame.shape[1])
    finally:
        cap.release()
    return {
        "frame_count": exact_count,
        "reported_frame_count": reported_count,
        "resolution_wh": [width, height],
        "fps": fps if (math.isfinite(fps) and fps > 0.0) else None,
    }


def _find_taco_component(root: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        cand = root / name
        if cand.exists():
            return cand
    return None


def _parse_taco_egocentric_calibration(
    ego_cam_source: Path,
    *,
    triplet_dir: str | None,
    sequence_id: str | None,
    translation_unit: str = "auto",
    T_world_from_calib: np.ndarray | None = None,
) -> CameraCalibration | None:
    json_hits = _scan_taco_zip_or_dir_entries(
        ego_cam_source,
        suffixes=(".json",),
        triplet_dir=triplet_dir,
        sequence_id=sequence_id,
    )
    if json_hits:
        container, entry, rel = json_hits[0]
        raw_bytes = (
            _read_zip_member_bytes(container, entry)
            if entry is not None
            else container.read_bytes()
        )
        cal_ref = f"{container.name}:{entry}" if entry is not None else str(container)
        cals = parse_taco_calibration_json(
            raw_bytes,
            translation_unit=translation_unit,
            calibration_ref=cal_ref,
            T_world_from_calib=T_world_from_calib,
        )
        first_cal = next(iter(cals.values()))
        first_cal.view_id = "egocentric"
        first_cal.role = "egocentric"
        return first_cal

    txt_hits = _scan_taco_zip_or_dir_entries(
        ego_cam_source,
        suffixes=(".txt",),
        triplet_dir=triplet_dir,
        sequence_id=sequence_id,
    )
    npy_hits = _scan_taco_zip_or_dir_entries(
        ego_cam_source,
        suffixes=(".npy",),
        triplet_dir=triplet_dir,
        sequence_id=sequence_id,
    )
    if not txt_hits:
        return None

    k_container, k_entry, _ = txt_hits[0]
    k_bytes = (
        _read_zip_member_bytes(k_container, k_entry)
        if k_entry is not None
        else k_container.read_bytes()
    )
    K = np.loadtxt(io.BytesIO(k_bytes), dtype=np.float64).reshape(3, 3)
    cal_ref = f"{k_container.name}:{k_entry}" if k_entry is not None else str(k_container)

    R_cw = np.eye(3, dtype=np.float64)
    t_cw = np.zeros(3, dtype=np.float64)
    per_frame_extr: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    unit_label = "m"
    scale = 1.0
    if npy_hits:
        e_container, e_entry, _ = npy_hits[0]
        e_bytes = (
            _read_zip_member_bytes(e_container, e_entry)
            if e_entry is not None
            else e_container.read_bytes()
        )
        ext_arr = np.asarray(np.load(io.BytesIO(e_bytes), allow_pickle=False), dtype=np.float64)
        if ext_arr.ndim == 3 and ext_arr.shape[1:] == (4, 4):
            R_cw, t_cw, unit_label, scale = _parse_extrinsic_matrix(
                ext_arr[0], translation_unit=translation_unit
            )
            per_frame_extr = {}
            for idx in range(len(ext_arr)):
                rf, tf, _, _ = _parse_extrinsic_matrix(ext_arr[idx], translation_unit=unit_label)
                per_frame_extr[idx] = (rf, tf)
            cal_ref = f"{cal_ref}+{e_entry or e_container.name}"
        elif ext_arr.shape == (4, 4):
            R_cw, t_cw, unit_label, scale = _parse_extrinsic_matrix(
                ext_arr, translation_unit=translation_unit
            )
            cal_ref = f"{cal_ref}+{e_entry or e_container.name}"

    cx, cy = float(K[0, 2]), float(K[1, 2])
    img_wh = (max(2, int(round(2.0 * cx))), max(2, int(round(2.0 * cy))))
    cal = CameraCalibration(
        view_id="egocentric",
        role="egocentric",
        K=K,
        R_cw=R_cw,
        t_cw=t_cw,
        image_size_wh=img_wh,
        calibration_ref=cal_ref,
        translation_unit_resolved=unit_label,
        translation_scale_to_m=scale,
        calibrated_resolution_wh=img_wh,
        resolution_source="principal_point_estimate",
        per_frame_extrinsics=per_frame_extr,
    )
    if T_world_from_calib is not None:
        cal = cal.with_world_transform(T_world_from_calib)
    return cal


def discover_taco_official_real_rgb(
    taco_official_root: str | Path,
    *,
    triplet_dir: str | None = None,
    sequence_id: str | None = None,
    n_frames: int | None = None,
    timestamps: Sequence[float] | np.ndarray | None = None,
    workspace_points_m: Any | None = None,
    workspace_span_m: float | None = None,
    n_allocentric_views: int = 1,
    include_egocentric: bool = True,
    primary_view: str | None = None,
    frame_offset: int = 0,
    translation_unit: str = "auto",
    extrinsic_convention: str = "world_to_camera",
    T_world_from_calib: np.ndarray | None = None,
) -> dict[str, Any]:
    """Discover, geometrically rank, and align TACO official egocentric + allocentric RGB videos."""
    root = Path(taco_official_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"TACO official root not found: {root}")
    if workspace_points_m is None:
        raise ValueError("workspace_points_m is required for pure-geometry TACO allocentric view ranking")

    ws_center, ws_span = compute_workspace_bounds(workspace_points_m, workspace_span_m=workspace_span_m)

    ego_src = _find_taco_component(root, ("Egocentric_RGB_Videos.zip", "Egocentric_RGB_Videos"))
    allo_src = _find_taco_component(root, ("Allocentric_RGB_Videos", "Allocentric_RGB_Videos.zip"))
    allo_cam_src = _find_taco_component(root, ("Allocentric_Camera_Parameters.zip", "Allocentric_Camera_Parameters"))
    ego_cam_src = _find_taco_component(root, ("Egocentric_Camera_Parameters.zip", "Egocentric_Camera_Parameters"))

    # 1. Discover egocentric video (color.mp4).
    ego_hit: tuple[Path, str | None, str] | None = None
    if include_egocentric and ego_src is not None:
        ego_hits = _scan_taco_zip_or_dir_entries(
            ego_src,
            suffixes=(".mp4",),
            triplet_dir=triplet_dir,
            sequence_id=sequence_id,
        )
        color_hits = [h for h in ego_hits if PurePosixPath(h[2]).name.lower() in ("color.mp4", "egocentric_color.mp4")]
        ego_hit = color_hits[0] if color_hits else (ego_hits[0] if ego_hits else None)

    ego_cal: CameraCalibration | None = None
    if ego_cam_src is not None:
        ego_cal = _parse_taco_egocentric_calibration(
            ego_cam_src,
            triplet_dir=triplet_dir,
            sequence_id=sequence_id,
            translation_unit=translation_unit,
            T_world_from_calib=T_world_from_calib,
        )

    # 2. Discover allocentric videos and calibration.json.
    allo_videos: dict[str, tuple[Path, str | None, str]] = {}
    if allo_src is not None:
        for container, entry, rel in _scan_taco_zip_or_dir_entries(
            allo_src,
            suffixes=(".mp4",),
            triplet_dir=triplet_dir,
            sequence_id=sequence_id,
        ):
            vid = _derive_taco_allocentric_view_id(rel, sequence_id)
            allo_videos.setdefault(vid, (container, entry, rel))

    allo_cals: dict[str, CameraCalibration] = {}
    if allo_cam_src is not None:
        cal_hits = _scan_taco_zip_or_dir_entries(
            allo_cam_src,
            suffixes=(".json",),
            triplet_dir=triplet_dir,
            sequence_id=sequence_id,
        )
        # Fallback: session/triplet-level calibration.json if sequence-specific file not found.
        if not cal_hits and sequence_id is not None:
            cal_hits = _scan_taco_zip_or_dir_entries(
                allo_cam_src,
                suffixes=(".json",),
                triplet_dir=triplet_dir,
                sequence_id=None,
            )
        if not cal_hits:
            cal_hits = _scan_taco_zip_or_dir_entries(
                allo_cam_src,
                suffixes=(".json",),
                triplet_dir=None,
                sequence_id=None,
            )
        preferred = [h for h in cal_hits if PurePosixPath(h[2]).name.lower() == "calibration.json"]
        chosen_cal_hits = preferred if preferred else cal_hits
        for container, entry, _ in chosen_cal_hits:
            raw_bytes = (
                _read_zip_member_bytes(container, entry)
                if entry is not None
                else container.read_bytes()
            )
            cal_ref = f"{container.name}:{entry}" if entry is not None else str(container)
            parsed = parse_taco_calibration_json(
                raw_bytes,
                translation_unit=translation_unit,
                extrinsic_convention=extrinsic_convention,
                calibration_ref=cal_ref,
                T_world_from_calib=T_world_from_calib,
            )
            for k, v in parsed.items():
                v.role = "allocentric"
                allo_cals[k] = v
            if preferred:
                break

    # Match allocentric video IDs to calibration keys (also checking stripped 'color_' prefix).
    cal_by_video_id: dict[str, CameraCalibration] = {}
    for vid in allo_videos:
        if vid in allo_cals:
            cal_by_video_id[vid] = allo_cals[vid]
        elif vid.startswith("color_") and vid[len("color_") :] in allo_cals:
            cal_copy = allo_cals[vid[len("color_") :]]
            cal_by_video_id[vid] = CameraCalibration(
                view_id=vid,
                role="allocentric",
                K=cal_copy.K.copy(),
                R_cw=cal_copy.R_cw.copy(),
                t_cw=cal_copy.t_cw.copy(),
                image_size_wh=cal_copy.image_size_wh,
                calibration_ref=cal_copy.calibration_ref,
                dist_coeffs=None if cal_copy.dist_coeffs is None else cal_copy.dist_coeffs.copy(),
                translation_unit_resolved=cal_copy.translation_unit_resolved,
                translation_scale_to_m=cal_copy.translation_scale_to_m,
                calibrated_resolution_wh=cal_copy.calibrated_resolution_wh,
                resolution_source=cal_copy.resolution_source,
            )

    # 3. Rank allocentric views purely geometrically BEFORE extracting/decoding videos!
    allo_ranking = rank_allocentric_views(
        cal_by_video_id,
        workspace_points_m,
        workspace_span_m=ws_span,
        available_view_ids=list(allo_videos.keys()),
    )
    selected_allo_ids = [row["view_id"] for row in allo_ranking[: max(0, int(n_allocentric_views))]]
    if not selected_allo_ids and allo_videos and not allo_cals and n_allocentric_views > 0:
        # Uncalibrated archive fallback: deterministically pick sorted view IDs and mark calibration_ref='unknown'.
        selected_allo_ids = sorted(allo_videos.keys())[: int(n_allocentric_views)]

    explicit_primary_resolved: str | None = None
    if primary_view is not None and str(primary_view).strip():
        want = str(primary_view).strip().lower()
        if want == "egocentric" and ego_hit is not None:
            explicit_primary_resolved = "egocentric"
        else:
            for vid in allo_videos:
                if vid.lower() == want:
                    explicit_primary_resolved = vid
                    break
        if explicit_primary_resolved is None:
            avail = (["egocentric"] if ego_hit is not None else []) + sorted(allo_videos.keys())
            raise ValueError(
                f"Requested primary_view={primary_view!r} not found among TACO views {avail}"
            )
        if explicit_primary_resolved != "egocentric" and explicit_primary_resolved not in selected_allo_ids:
            selected_allo_ids = [explicit_primary_resolved, *[x for x in selected_allo_ids if x != explicit_primary_resolved]]

    selected_allo_set = set(selected_allo_ids)
    for row in allo_ranking:
        row["selected"] = row["view_id"] in selected_allo_set

    selected_specs: list[tuple[str, str, tuple[Path, str | None, str], CameraCalibration | None]] = []
    if (include_egocentric or explicit_primary_resolved == "egocentric") and ego_hit is not None:
        selected_specs.append(("egocentric", "egocentric", ego_hit, ego_cal))
    for vid in selected_allo_ids:
        selected_specs.append((vid, "allocentric", allo_videos[vid], cal_by_video_id.get(vid)))

    if not selected_specs:
        raise ValueError(
            f"No matching TACO real RGB videos found under {root} "
            f"(triplet_dir={triplet_dir!r}, sequence_id={sequence_id!r})"
        )

    # 4. Probe ONLY the selected videos for exact frame counts, FPS, resolution, and alignment!
    probed: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="taco_rgb_probe_") as tmp_dir:
        for vid, role, (container, entry, rel), cal in selected_specs:
            if entry is not None:
                extracted = Path(tmp_dir) / f"{vid}_{PurePosixPath(entry).name}"
                with zipfile.ZipFile(container) as zf:
                    extracted.write_bytes(zf.read(entry))
                meta = _probe_mp4_exact_metadata(extracted)
            else:
                meta = _probe_mp4_exact_metadata(container)
            probed.append(
                {
                    "view_id": vid,
                    "role": role,
                    "container": container,
                    "entry": entry,
                    "rel": rel,
                    "cal": cal,
                    "meta": meta,
                }
            )

    eff_n = int(n_frames) if n_frames is not None else max(int(p["meta"]["frame_count"]) for p in probed)
    ts_arr = None
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if len(ts_arr) != eff_n:
            raise ValueError(f"timestamps length ({len(ts_arr)}) != target frame count ({eff_n})")

    mapping_mode = "exact_zero_offset" if int(frame_offset) == 0 else "fixed_offset"
    metrics_by_id = {row["view_id"]: row for row in allo_ranking}
    selected_views: list[dict[str, Any]] = []
    all_ts_diffs: list[float] = []

    for item in probed:
        vid = item["view_id"]
        role = item["role"]
        container: Path = item["container"]
        entry: str | None = item["entry"]
        cal: CameraCalibration | None = item["cal"]
        meta = item["meta"]
        actual_cnt = int(meta["frame_count"])
        vid_wh = (int(meta["resolution_wh"][0]), int(meta["resolution_wh"][1]))
        vid_fps = meta["fps"]

        if cal is not None and vid_wh[0] > 0 and vid_wh[1] > 0:
            cal = cal.rescale_for_resolution(vid_wh, resolution_source="decoded_frame")

        source_to_rgb: list[int | None] = []
        valid_mask: list[bool] = []
        missing_indices: list[int] = []
        for idx in range(eff_n):
            rfid = idx + int(frame_offset)
            if 0 <= rfid < actual_cnt:
                source_to_rgb.append(rfid)
                valid_mask.append(True)
            else:
                source_to_rgb.append(None)
                valid_mask.append(False)
                missing_indices.append(idx)

        ts_max_diff: float | None = None
        ts_mean_diff: float | None = None
        if ts_arr is not None and vid_fps is not None and vid_fps > 0.0:
            first_valid = next((i for i, ok in enumerate(valid_mask) if ok), None)
            if first_valid is not None:
                first_rfid = source_to_rgb[first_valid]
                assert first_rfid is not None
                base_ts = float(ts_arr[first_valid])
                diffs = [
                    abs(float(source_to_rgb[i] - first_rfid) / float(vid_fps) - (float(ts_arr[i]) - base_ts))  # type: ignore[operator]
                    for i in range(eff_n)
                    if valid_mask[i] and source_to_rgb[i] is not None
                ]
                if diffs:
                    ts_max_diff = round(float(max(diffs)), 6)
                    ts_mean_diff = round(float(np.mean(diffs)), 6)
                    all_ts_diffs.append(ts_max_diff)

        metric = metrics_by_id.get(vid)
        if metric is None and cal is not None:
            metric = compute_view_workspace_metrics(cal, workspace_points_m, workspace_span_m=ws_span)

        valid_cnt = sum(1 for ok in valid_mask if ok)
        missing_cnt = eff_n - valid_cnt
        selected_views.append(
            {
                "view_id": vid,
                "role": role,
                "source_kind": "taco_zip_mp4" if entry is not None else "taco_file_mp4",
                "source_path": str(container),
                "archive_entry": entry,
                "resolution_wh": [vid_wh[0], vid_wh[1]],
                "calibrated_resolution_wh": (
                    list(cal.calibrated_resolution_wh) if cal is not None and cal.calibrated_resolution_wh else None
                ),
                "calibration_ref": cal.calibration_ref if cal is not None else "unknown",
                "calibration_obj": cal,
                "calibration": cal.to_json_dict() if cal is not None else "unknown",
                "workspace_fill_ratio": metric["workspace_fill_ratio"] if metric is not None else None,
                "depth_z_m": metric["depth_z_m"] if metric is not None else None,
                "center_in_bounds": metric["center_in_bounds"] if metric is not None else None,
                "visible_fraction": metric["visible_fraction"] if metric is not None else None,
                "video_fps": vid_fps,
                "frame_count_expected": eff_n,
                "frame_count_actual": actual_cnt,
                "frame_count_diff": actual_cnt - eff_n,
                "frame_count_exact_match": bool(actual_cnt == eff_n and int(frame_offset) == 0 and missing_cnt == 0),
                "frame_mapping_mode": mapping_mode,
                "source_to_rgb_frame_id": source_to_rgb,
                "valid_mask": valid_mask,
                "valid_frame_count": valid_cnt,
                "missing_frame_count": missing_cnt,
                "missing_frame_indices": missing_indices,
                "missing_frame_status": "unknown" if missing_cnt > 0 else "none",
                "timestamp_max_diff_s": ts_max_diff,
                "timestamp_mean_diff_s": ts_mean_diff,
            }
        )

    primary_view_id = _select_primary_view_id(selected_views, explicit_primary_view=explicit_primary_resolved or primary_view)
    all_valid_mask = [all(v["valid_mask"][i] for v in selected_views) for i in range(eff_n)]
    any_valid_mask = [any(v["valid_mask"][i] for v in selected_views) for i in range(eff_n)]
    return {
        "dataset_format": "taco_official",
        "source_refs": {
            "taco_official_root": str(root),
            "triplet_dir": triplet_dir,
            "sequence_id": sequence_id,
            "frame_offset": int(frame_offset),
        },
        "n_frames": eff_n,
        "frame_mapping_mode": mapping_mode,
        "frame_id_steps_summary": {"min_step": 1, "max_step": 1, "unique_steps": [1]} if eff_n >= 2 else None,
        "timestamp_max_diff_s": max(all_ts_diffs) if all_ts_diffs else None,
        "workspace_center_world_m": [round(float(x), 6) for x in ws_center],
        "workspace_span_m": round(float(ws_span), 6),
        "primary_view_id": primary_view_id,
        "allocentric_ranking": allo_ranking,
        "selected_views": selected_views,
        "all_views_valid_mask": all_valid_mask,
        "any_view_valid_mask": any_valid_mask,
    }


# ---------------------------------------------------------------------------
# 5. Side-by-side multi-view real RGB compositing & receipt export
# ---------------------------------------------------------------------------


def _encode_rgb_frames_to_mp4(
    out_mp4: Path,
    frames_iter,
    *,
    width: int,
    height: int,
    fps: float,
    expected_count: int,
) -> str:
    """Encode RGB uint8 frames into a standard MP4 using ffmpeg (preferred) or cv2 fallback."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, "-nostdin", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", f"{fps:.12g}", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        written = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for frame in frames_iter:
                    arr = np.ascontiguousarray(frame, dtype=np.uint8)
                    if arr.shape != (height, width, 3):
                        raise ValueError(f"Expected frame shape {(height, width, 3)}, got {arr.shape}")
                    assert proc.stdin is not None
                    proc.stdin.write(arr.tobytes())
                    written += 1
            finally:
                if proc.stdin is not None:
                    proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed encoding real RGB composite video: {out_mp4}")
        if written != expected_count:
            raise RuntimeError(f"Encoded {written} frames, expected {expected_count}")
        return "ffmpeg_libx264"

    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Neither ffmpeg nor cv2.VideoWriter could open {out_mp4}")
    written = 0
    try:
        for frame in frames_iter:
            arr = np.ascontiguousarray(frame, dtype=np.uint8)
            if arr.shape != (height, width, 3):
                raise ValueError(f"Expected frame shape {(height, width, 3)}, got {arr.shape}")
            writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            written += 1
    finally:
        writer.release()
    if written != expected_count or not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"cv2.VideoWriter produced invalid video at {out_mp4} (written={written})")
    return "cv2_mp4v"


class _MP4SequentialReader:
    """Sequential MP4 reader supporting monotonic rgb_frame_id access (OpenCV or ffmpeg pipe fallback)."""

    def __init__(self, mp4_path: Path) -> None:
        self._mp4_path = Path(mp4_path)
        self._proc: subprocess.Popen[bytes] | None = None
        self._width = 0
        self._height = 0
        self._frame_bytes = 0
        self._cv2: Any = None
        self._cap: Any = None
        self._next_idx = 0
        try:
            import cv2
        except ImportError:
            meta = _probe_mp4_exact_metadata(self._mp4_path)
            wh = meta.get("resolution_wh") or [0, 0]
            self._width, self._height = int(wh[0]), int(wh[1])
            if self._width <= 0 or self._height <= 0:
                raise RuntimeError(f"Unable to determine resolution of MP4 video: {self._mp4_path}")
            self._frame_bytes = self._width * self._height * 3
            self._start_ffmpeg()
            return

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(str(self._mp4_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Unable to open MP4 video for reading: {self._mp4_path}")

    def _start_ffmpeg(self) -> None:
        self._close_ffmpeg()
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(f"Neither cv2 nor ffmpeg is available to read MP4 video: {self._mp4_path}")
        self._proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-i",
                str(self._mp4_path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._next_idx = 0

    def _close_ffmpeg(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def _read_exact(self, nbytes: int) -> bytes | None:
        if self._proc is None or self._proc.stdout is None:
            return None
        chunks: list[bytes] = []
        rem = nbytes
        while rem > 0:
            chunk = self._proc.stdout.read(rem)
            if not chunk:
                return None
            chunks.append(chunk)
            rem -= len(chunk)
        return b"".join(chunks)

    def read_frame(self, rgb_frame_id: int | None) -> Image.Image | None:
        if rgb_frame_id is None or rgb_frame_id < 0:
            return None
        target = int(rgb_frame_id)
        if self._cap is None:
            if target < self._next_idx:
                self._start_ffmpeg()
            while self._next_idx < target:
                skipped = self._read_exact(self._frame_bytes)
                if skipped is None:
                    return None
                self._next_idx += 1
            raw = self._read_exact(self._frame_bytes)
            self._next_idx += 1
            if raw is None or len(raw) != self._frame_bytes:
                return None
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((self._height, self._width, 3)).copy()
            return Image.fromarray(arr)
        if target < self._next_idx:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, target)
            self._next_idx = target
        while self._next_idx < target:
            if not self._cap.grab():
                return None
            self._next_idx += 1
        ok, bgr = self._cap.read()
        self._next_idx += 1
        if not ok or bgr is None:
            return None
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._close_ffmpeg()


class _OakInk2FrameReader:
    """Tar or directory PNG/JPG frame reader for one OakInk2 camera view."""

    def __init__(
        self,
        source_path: Path,
        source_kind: str,
        member_per_frame: Sequence[str | None],
    ) -> None:
        self._source_path = source_path
        self._source_kind = source_kind
        self._member_per_frame = list(member_per_frame)
        self._tar: tarfile.TarFile | None = (
            tarfile.open(source_path, "r:*") if source_kind == "oakink2_tar" else None
        )

    def read_source_index(self, source_idx: int) -> Image.Image | None:
        if source_idx < 0 or source_idx >= len(self._member_per_frame):
            return None
        ref = self._member_per_frame[source_idx]
        if ref is None:
            return None
        try:
            if self._tar is not None:
                fh = self._tar.extractfile(ref)
                if fh is None:
                    return None
                with Image.open(io.BytesIO(fh.read())) as im:
                    return im.convert("RGB")
            with Image.open(ref) as im:
                return im.convert("RGB")
        except Exception:
            return None

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None


def _fit_image_into_panel(
    im: Image.Image,
    panel_w: int,
    panel_h: int,
    *,
    header_h: int,
) -> tuple[Image.Image, dict[str, Any]]:
    avail_h = max(1, panel_h - header_h)
    src_w, src_h = max(1, im.width), max(1, im.height)
    scale = min(float(panel_w) / float(src_w), float(avail_h) / float(src_h))
    dst_w = max(1, min(panel_w, int(round(src_w * scale))))
    dst_h = max(1, min(avail_h, int(round(src_h * scale))))
    pad_x = (panel_w - dst_w) // 2
    pad_y = header_h + (avail_h - dst_h) // 2

    panel = Image.new("RGB", (panel_w, panel_h), (16, 18, 22))
    resized = im.resize((dst_w, dst_h), Image.Resampling.BILINEAR)
    panel.paste(resized, (pad_x, pad_y))
    geom = {
        "content_rect_xywh": [int(pad_x), int(pad_y), int(dst_w), int(dst_h)],
        "scale_x": float(dst_w) / float(src_w),
        "scale_y": float(dst_h) / float(src_h),
        "pad_xy": [int(pad_x), int(pad_y)],
    }
    return panel, geom


def _render_missing_panel(
    panel_w: int,
    panel_h: int,
    *,
    view_id: str,
    role: str,
    frame_idx: int,
    rgb_fid: int | None,
) -> Image.Image:
    panel = Image.new("RGB", (panel_w, panel_h), (28, 22, 24))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((4, 4, panel_w - 5, panel_h - 5), outline=(180, 70, 70), width=2)
    draw.text(
        (16, max(28, panel_h // 2 - 16)),
        f"UNKNOWN / MISSING REAL RGB FRAME\nview={view_id} ({role}) | f={frame_idx:04d} | rgb_fid={rgb_fid}",
        fill=(235, 190, 190),
    )
    return panel


def compose_side_by_side_rgb_video(
    out_mp4: str | Path,
    selected_views: Sequence[Mapping[str, Any]],
    *,
    n_frames: int,
    fps: float,
    timestamps: Sequence[float] | np.ndarray | None = None,
    panel_size_wh: tuple[int, int] = (640, 480),
    overlay_labels: bool = True,
    overlay_world_points_fn: Callable[[int], np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Render synchronized side-by-side multi-view real RGB MP4 with exact missing-frame honesty."""
    if not selected_views:
        raise ValueError("compose_side_by_side_rgb_video requires at least one view")
    pw, ph = int(panel_size_wh[0]), int(panel_size_wh[1])
    if pw <= 0 or ph <= 0 or (pw % 2) != 0 or (ph % 2) != 0:
        raise ValueError(f"panel_size_wh must be positive even integers, got {panel_size_wh!r}")
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames!r}")
    if not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps!r}")

    out_path = Path(out_mp4).resolve()
    n_views = len(selected_views)
    total_w = pw * n_views
    total_h = ph
    header_h = 24 if overlay_labels else 0

    ts_arr = (
        np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if timestamps is not None
        else (np.arange(n_frames, dtype=np.float64) / float(fps))
    )
    if len(ts_arr) != n_frames:
        raise ValueError(f"timestamps length ({len(ts_arr)}) != n_frames ({n_frames})")

    readers: list[Any] = []
    reader_kinds: list[str] = []
    decode_valid_masks: list[list[bool]] = [[] for _ in range(n_views)]
    panel_layouts: list[dict[str, Any]] = [
        {
            "panel_index": idx,
            "view_id": str(v["view_id"]),
            "role": str(v["role"]),
            "panel_rect_xywh": [idx * pw, 0, pw, ph],
            "content_rect_xywh": [idx * pw, header_h, pw, max(1, ph - header_h)],
        }
        for idx, v in enumerate(selected_views)
    ]

    with tempfile.TemporaryDirectory(prefix="real_rgb_compose_") as tmp_dir:
        try:
            for idx, view in enumerate(selected_views):
                skind = str(view.get("source_kind") or "")
                spath = Path(str(view["source_path"]))
                if skind == "taco_zip_mp4":
                    entry = str(view["archive_entry"])
                    extracted = Path(tmp_dir) / f"v{idx}_{PurePosixPath(entry).name}"
                    with zipfile.ZipFile(spath) as zf:
                        extracted.write_bytes(zf.read(entry))
                    readers.append(_MP4SequentialReader(extracted))
                    reader_kinds.append("mp4")
                elif skind == "taco_file_mp4":
                    readers.append(_MP4SequentialReader(spath))
                    reader_kinds.append("mp4")
                elif skind in ("oakink2_tar", "oakink2_dir"):
                    readers.append(
                        _OakInk2FrameReader(spath, skind, view["member_per_frame"])
                    )
                    reader_kinds.append("oakink2")
                elif callable(view.get("frame_loader")):
                    readers.append(view["frame_loader"])
                    reader_kinds.append("callable")
                else:
                    raise ValueError(f"Unsupported view source_kind={skind!r} for {view.get('view_id')!r}")

            def _frame_gen():
                for fi in range(n_frames):
                    canvas = Image.new("RGB", (total_w, total_h), (16, 18, 22))
                    world_pts = overlay_world_points_fn(fi) if overlay_world_points_fn is not None else None
                    for vi, view in enumerate(selected_views):
                        rfid = view["source_to_rgb_frame_id"][fi]
                        rk = reader_kinds[vi]
                        if rk == "mp4":
                            im = readers[vi].read_frame(rfid)
                        elif rk == "oakink2":
                            im = readers[vi].read_source_index(fi)
                        else:
                            im = readers[vi](fi, rfid)
                            if isinstance(im, np.ndarray):
                                im = Image.fromarray(np.asarray(im, dtype=np.uint8))

                        if im is not None:
                            decode_valid_masks[vi].append(True)
                            panel, geom = _fit_image_into_panel(im, pw, ph, header_h=header_h)
                            if fi == 0 or panel_layouts[vi].get("_from_real") is not True:
                                cx, cy, cw, ch = geom["content_rect_xywh"]
                                panel_layouts[vi]["content_rect_xywh"] = [vi * pw + cx, cy, cw, ch]
                                panel_layouts[vi]["scale_xy"] = [round(geom["scale_x"], 6), round(geom["scale_y"], 6)]
                                panel_layouts[vi]["_from_real"] = True

                            cal_obj = view.get("calibration_obj")
                            if world_pts is not None and isinstance(cal_obj, CameraCalibration):
                                proj = project_world_to_real_camera(world_pts, cal_obj, frame_id=rfid)
                                draw_p = ImageDraw.Draw(panel)
                                px0, py0 = geom["pad_xy"]
                                sx, sy = geom["scale_x"], geom["scale_y"]
                                for (u, v), ok in zip(proj["uv"], proj["in_bounds"]):
                                    if ok:
                                        pu = px0 + float(u) * sx
                                        pv = py0 + float(v) * sy
                                        draw_p.ellipse((pu - 3, pv - 3, pu + 3, pv + 3), fill=(60, 235, 130))
                        else:
                            decode_valid_masks[vi].append(False)
                            panel = _render_missing_panel(
                                pw,
                                ph,
                                view_id=str(view["view_id"]),
                                role=str(view["role"]),
                                frame_idx=fi,
                                rgb_fid=rfid,
                            )

                        if overlay_labels:
                            draw_p = ImageDraw.Draw(panel)
                            draw_p.rectangle((0, 0, pw, header_h), fill=(18, 21, 26))
                            rf_txt = str(rfid) if rfid is not None else "unknown"
                            lbl = f"{view['view_id']} ({view['role']}) | f{fi:04d} | rgb={rf_txt} | t={float(ts_arr[fi]):.3f}s"
                            draw_p.text((6, 6), lbl, fill=(235, 240, 245))
                        canvas.paste(panel, (vi * pw, 0))
                    yield np.asarray(canvas, dtype=np.uint8)

            encoder_backend = _encode_rgb_frames_to_mp4(
                out_path,
                _frame_gen(),
                width=total_w,
                height=total_h,
                fps=float(fps),
                expected_count=n_frames,
            )
        finally:
            for r, rk in zip(readers, reader_kinds):
                if rk in ("mp4", "oakink2"):
                    r.close()

    for layout in panel_layouts:
        layout.pop("_from_real", None)

    return {
        "path": str(out_path),
        "sha256": _file_sha256(out_path),
        "frame_count": int(n_frames),
        "image_size_wh": [int(total_w), int(total_h)],
        "panel_size_wh": [int(pw), int(ph)],
        "fps": float(fps),
        "encoder_backend": encoder_backend,
        "panel_layouts": panel_layouts,
        "decoded_valid_masks": decode_valid_masks,
    }


def _resolve_target_pinhole_wh(
    src_wh: tuple[int, int],
    *,
    target_size_wh: tuple[int, int] | None = None,
    max_width: int | None = None,
) -> tuple[int, int]:
    sw, sh = int(src_wh[0]), int(src_wh[1])
    if sw <= 0 or sh <= 0:
        raise ValueError(f"Invalid source resolution: {src_wh!r}")
    if target_size_wh is not None:
        tw, th = int(target_size_wh[0]), int(target_size_wh[1])
        if tw <= 0 or th <= 0 or (tw % 2) != 0 or (th % 2) != 0:
            raise ValueError(f"target_size_wh must be positive even integers, got {target_size_wh!r}")
        return (tw, th)
    if max_width is not None and int(max_width) > 0 and sw > int(max_width):
        scale = float(int(max_width)) / float(sw)
        tw = max(2, int(round(sw * scale)))
        th = max(2, int(round(sh * scale)))
        return _even_dimensions(tw, th)
    return _even_dimensions(sw, sh)


def _build_brown_conrady_undistort_maps_numpy(
    K_in: np.ndarray,
    dist_coeffs: np.ndarray,
    src_wh: tuple[int, int],
    out_wh: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact OpenCV Brown-Conrady (4/5/8-coeff) pinhole undistortion + optional fused scale LUT in pure NumPy."""
    sw, sh = int(src_wh[0]), int(src_wh[1])
    ow, oh = (int(out_wh[0]), int(out_wh[1])) if out_wh is not None else (sw, sh)
    sx, sy = float(ow) / float(sw), float(oh) / float(sh)
    K_out = np.asarray(K_in, dtype=np.float64).copy()
    K_out[0, 0] *= sx
    K_out[0, 2] *= sx
    K_out[1, 1] *= sy
    K_out[1, 2] *= sy
    fx_in, fy_in = float(K_in[0, 0]), float(K_in[1, 1])
    cx_in, cy_in = float(K_in[0, 2]), float(K_in[1, 2])
    fx_o, fy_o = float(K_out[0, 0]), float(K_out[1, 1])
    cx_o, cy_o = float(K_out[0, 2]), float(K_out[1, 2])
    d = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    k1 = float(d[0]) if d.size > 0 else 0.0
    k2 = float(d[1]) if d.size > 1 else 0.0
    p1 = float(d[2]) if d.size > 2 else 0.0
    p2 = float(d[3]) if d.size > 3 else 0.0
    k3 = float(d[4]) if d.size > 4 else 0.0
    k4 = float(d[5]) if d.size > 5 else 0.0
    k5 = float(d[6]) if d.size > 6 else 0.0
    k6 = float(d[7]) if d.size > 7 else 0.0
    uu, vv = np.meshgrid(np.arange(ow, dtype=np.float64), np.arange(oh, dtype=np.float64))
    x = (uu - cx_o) / fx_o
    y = (vv - cy_o) / fy_o
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    denom = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    denom = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    kr = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / denom
    xy2 = 2.0 * x * y
    xd = x * kr + p1 * xy2 + p2 * (r2 + 2.0 * x * x)
    yd = y * kr + p1 * (r2 + 2.0 * y * y) + p2 * xy2
    map_x = (fx_in * xd + cx_in).astype(np.float32)
    map_y = (fy_in * yd + cy_in).astype(np.float32)
    return K_out, map_x, map_y


def _bilinear_remap_rgb_numpy(arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Bilinear RGB image remap with zero constant border, matching cv2.remap(INTER_LINEAR, BORDER_CONSTANT)."""
    h, w = arr.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (map_x - x0)[..., None]
    wy = (map_y - y0)[..., None]

    def _sample(yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        xc = np.clip(xi, 0, w - 1)
        yc = np.clip(yi, 0, h - 1)
        px = arr[yc, xc].astype(np.float32)
        return np.where(valid[..., None], px, 0.0)

    out = (
        _sample(y0, x0) * ((1.0 - wx) * (1.0 - wy))
        + _sample(y0, x1) * (wx * (1.0 - wy))
        + _sample(y1, x0) * ((1.0 - wx) * wy)
        + _sample(y1, x1) * (wx * wy)
    )
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def prepare_pinhole_rectifier(
    calibration: CameraCalibration,
    *,
    source_wh: tuple[int, int] | None = None,
    target_size_wh: tuple[int, int] | None = None,
    max_width: int | None = None,
) -> tuple[CameraCalibration, Callable[[Image.Image], Image.Image], dict[str, Any]]:
    """Build a zero-distortion pinhole calibration + deterministic frame rectifier/resizer.

    Satisfies the strict zero-distortion pinhole contract required by downstream
    same-camera rendering (``distortion_coefficients=[]``, no letterbox padding,
    no text header bar shifting ``cy``):
      - If ``calibration.has_nonzero_distortion()``, precomputes OpenCV
        ``getOptimalNewCameraMatrix`` + ``initUndistortRectifyMap`` LUTs so every
        frame is undistorted to an exact pinhole image with ``dist_coeffs=None``.
      - If ``output_wh != source_wh``, rescales both pixels and ``K`` identically.
    """
    src_wh = (
        (int(source_wh[0]), int(source_wh[1]))
        if source_wh is not None and int(source_wh[0]) > 0 and int(source_wh[1]) > 0
        else calibration.image_size_wh
    )
    cal_src = calibration.rescale_for_resolution(src_wh, resolution_source="decoded_frame")
    out_wh = _resolve_target_pinhole_wh(src_wh, target_size_wh=target_size_wh, max_width=max_width)

    undistorted = False
    map1 = None
    map2 = None
    rectify_backend = None
    cal_rect = cal_src
    source_dist = cal_src.dist_coeffs.tolist() if cal_src.dist_coeffs is not None else []

    if cal_src.has_nonzero_distortion():
        K_in = np.asarray(cal_src.K, dtype=np.float64)
        dist_in = np.asarray(cal_src.dist_coeffs, dtype=np.float64).reshape(-1, 1)
        try:
            import cv2 as _cv2
        except ImportError:
            _cv2 = None
        if _cv2 is not None:
            new_K, _roi = _cv2.getOptimalNewCameraMatrix(K_in, dist_in, src_wh, alpha=0.0, newImgSize=src_wh)
            new_K = np.asarray(new_K, dtype=np.float64)
            if not np.isfinite(new_K).all() or min(float(new_K[0, 0]), float(new_K[1, 1])) <= 0.0:
                new_K = K_in.copy()
            map1, map2 = _cv2.initUndistortRectifyMap(
                K_in,
                dist_in,
                np.eye(3, dtype=np.float64),
                new_K,
                src_wh,
                _cv2.CV_32FC1,
            )
            rectify_backend = "cv2"
        else:
            new_K, map1, map2 = _build_brown_conrady_undistort_maps_numpy(K_in, dist_in, src_wh, out_wh=out_wh)
            rectify_backend = "numpy_brown_conrady_fused"
        undistorted = True
        rect_wh = out_wh if rectify_backend == "numpy_brown_conrady_fused" else src_wh
        cal_rect = CameraCalibration(
            view_id=cal_src.view_id,
            role=cal_src.role,
            K=new_K,
            R_cw=cal_src.R_cw.copy(),
            t_cw=cal_src.t_cw.copy(),
            image_size_wh=rect_wh,
            calibration_ref=f"{cal_src.calibration_ref}:undistorted_pinhole",
            dist_coeffs=None,
            translation_unit_resolved=cal_src.translation_unit_resolved,
            translation_scale_to_m=cal_src.translation_scale_to_m,
            calibrated_resolution_wh=rect_wh,
            resolution_source="undistorted_pinhole",
            per_frame_extrinsics=cal_src.per_frame_extrinsics,
            logical_name=cal_src.logical_name,
            aliases=cal_src.aliases,
        )
    elif cal_src.dist_coeffs is not None:
        cal_rect = CameraCalibration(
            view_id=cal_src.view_id,
            role=cal_src.role,
            K=cal_src.K.copy(),
            R_cw=cal_src.R_cw.copy(),
            t_cw=cal_src.t_cw.copy(),
            image_size_wh=src_wh,
            calibration_ref=cal_src.calibration_ref,
            dist_coeffs=None,
            translation_unit_resolved=cal_src.translation_unit_resolved,
            translation_scale_to_m=cal_src.translation_scale_to_m,
            calibrated_resolution_wh=cal_src.calibrated_resolution_wh,
            resolution_source=cal_src.resolution_source,
            per_frame_extrinsics=cal_src.per_frame_extrinsics,
            logical_name=cal_src.logical_name,
            aliases=cal_src.aliases,
        )

    cal_out = cal_rect.rescale_for_resolution(out_wh, resolution_source="exported_pinhole")
    # Ensure exact pinhole invariants required by final_video.camera_track.
    cal_out.K[1, 0] = 0.0
    cal_out.K[2, :] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _transform_frame(im: Image.Image) -> Image.Image:
        rgb_im = im.convert("RGB")
        if rgb_im.size != src_wh:
            rgb_im = rgb_im.resize(src_wh, Image.Resampling.BILINEAR)
        if undistorted and map1 is not None and map2 is not None:
            arr = np.asarray(rgb_im, dtype=np.uint8)
            if rectify_backend == "cv2":
                import cv2 as _cv2

                rect_arr = _cv2.remap(arr, map1, map2, interpolation=_cv2.INTER_LINEAR, borderMode=_cv2.BORDER_CONSTANT)
            else:
                rect_arr = _bilinear_remap_rgb_numpy(arr, map1, map2)
            rgb_im = Image.fromarray(rect_arr)
        if rgb_im.size != out_wh:
            rgb_im = rgb_im.resize(out_wh, Image.Resampling.BILINEAR)
        return rgb_im

    meta = {
        "source_resolution_wh": [int(src_wh[0]), int(src_wh[1])],
        "exported_resolution_wh": [int(out_wh[0]), int(out_wh[1])],
        "undistorted": bool(undistorted),
        "source_distortion_coefficients": source_dist,
        "exported_distortion_coefficients": [],
        "K_source": cal_src.K.tolist(),
        "K_exported": cal_out.K.tolist(),
    }
    return cal_out, _transform_frame, meta


def _open_single_view_reader(
    view: Mapping[str, Any],
    tmp_dir: Path,
    tag: str,
) -> tuple[Any, str]:
    skind = str(view.get("source_kind") or "")
    spath = Path(str(view["source_path"]))
    if skind == "taco_zip_mp4":
        entry = str(view["archive_entry"])
        extracted = tmp_dir / f"{tag}_{PurePosixPath(entry).name}"
        with zipfile.ZipFile(spath) as zf:
            extracted.write_bytes(zf.read(entry))
        return _MP4SequentialReader(extracted), "mp4"
    if skind == "taco_file_mp4":
        return _MP4SequentialReader(spath), "mp4"
    if skind in ("oakink2_tar", "oakink2_dir"):
        return _OakInk2FrameReader(spath, skind, view["member_per_frame"]), "oakink2"
    if callable(view.get("frame_loader")):
        return view["frame_loader"], "callable"
    raise ValueError(f"Unsupported view source_kind={skind!r} for {view.get('view_id')!r}")


def export_single_camera_rgb_video(
    out_mp4: str | Path,
    view: Mapping[str, Any],
    *,
    n_frames: int,
    fps: float,
    target_size_wh: tuple[int, int] | None = None,
    max_width: int | None = None,
) -> dict[str, Any]:
    """Export one rectified, zero-distortion, single-camera real RGB MP4 without overlays or padding."""
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames!r}")
    if not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    cal_obj = view.get("calibration_obj")
    if not isinstance(cal_obj, CameraCalibration):
        raise ValueError(
            f"Single-camera real RGB export requires a verified CameraCalibration for view {view.get('view_id')!r}"
        )

    out_path = Path(out_mp4).resolve()
    raw_res = view.get("resolution_wh")
    src_wh = (
        (int(raw_res[0]), int(raw_res[1]))
        if isinstance(raw_res, (list, tuple)) and len(raw_res) == 2 and int(raw_res[0]) > 0 and int(raw_res[1]) > 0
        else cal_obj.image_size_wh
    )
    cal_out, transform_frame, rect_meta = prepare_pinhole_rectifier(
        cal_obj,
        source_wh=src_wh,
        target_size_wh=target_size_wh,
        max_width=max_width,
    )
    out_w, out_h = cal_out.image_size_wh
    source_to_rgb = list(view["source_to_rgb_frame_id"])
    T_wc_seq, extr_diag = cal_out.T_world_camera_sequence(source_to_rgb)

    decode_valid_mask: list[bool] = []
    with tempfile.TemporaryDirectory(prefix="real_rgb_single_") as tmp_dir:
        reader, rk = _open_single_view_reader(view, Path(tmp_dir), "primary")
        try:
            def _frame_gen():
                for fi in range(n_frames):
                    rfid = source_to_rgb[fi]
                    if rk == "mp4":
                        im = reader.read_frame(rfid)
                    elif rk == "oakink2":
                        im = reader.read_source_index(fi)
                    else:
                        im = reader(fi, rfid)
                        if isinstance(im, np.ndarray):
                            im = Image.fromarray(np.asarray(im, dtype=np.uint8))
                    if im is not None:
                        decode_valid_mask.append(True)
                        frame_im = transform_frame(im)
                    else:
                        decode_valid_mask.append(False)
                        frame_im = _render_missing_panel(
                            out_w,
                            out_h,
                            view_id=str(view["view_id"]),
                            role=str(view["role"]),
                            frame_idx=fi,
                            rgb_fid=rfid,
                        )
                    yield np.asarray(frame_im, dtype=np.uint8)

            encoder_backend = _encode_rgb_frames_to_mp4(
                out_path,
                _frame_gen(),
                width=out_w,
                height=out_h,
                fps=float(fps),
                expected_count=n_frames,
            )
        finally:
            if rk in ("mp4", "oakink2"):
                reader.close()

    return {
        "path": str(out_path),
        "sha256": _file_sha256(out_path),
        "bytes": int(out_path.stat().st_size),
        "frame_count": int(n_frames),
        "image_size_wh": [int(out_w), int(out_h)],
        "fps": float(fps),
        "encoder_backend": encoder_backend,
        "view_id": str(view["view_id"]),
        "logical_name": cal_out.logical_name,
        "role": cal_out.role,
        "calibration_ref": cal_out.calibration_ref,
        "rectification": rect_meta,
        "extrinsics_diagnostics": extr_diag,
        "decoded_valid_mask": decode_valid_mask,
        "calibrated_camera": cal_out,
        "T_world_camera": T_wc_seq,
    }


def build_real_rgb_alignment_receipt(
    alignment_plan: Mapping[str, Any],
    *,
    fps: float | None = None,
    composite_video: Mapping[str, Any] | None = None,
    out_json: str | Path | None = None,
    composite_mode: str = "grid",
    primary_view_id: str | None = None,
    primary_camera_binding: Mapping[str, Any] | None = None,
    aux_views: Sequence[Mapping[str, Any]] | None = None,
    multiview_preview: Mapping[str, Any] | None = None,
    decoded_masks_by_view_id: Mapping[str, Sequence[bool]] | None = None,
) -> dict[str, Any]:
    """Construct (and optionally write) ``REAL_RGB_ALIGNMENT.json`` (schema ``trajectory.real_rgb_alignment.v1``)."""
    n_frames = int(alignment_plan["n_frames"])
    raw_views = list(alignment_plan["selected_views"])
    decoded_masks = (
        composite_video.get("decoded_valid_masks")
        if isinstance(composite_video, Mapping)
        else None
    )
    panel_layouts = (
        composite_video.get("panel_layouts")
        if isinstance(composite_video, Mapping)
        else None
    )

    views_out: list[dict[str, Any]] = []
    provenance_descriptors: list[dict[str, Any]] = []

    for idx, view in enumerate(raw_views):
        vid = str(view["view_id"])
        dec_mask_vid = decoded_masks_by_view_id.get(vid) if isinstance(decoded_masks_by_view_id, Mapping) else None
        if isinstance(dec_mask_vid, Sequence) and len(dec_mask_vid) == n_frames:
            vmask = [bool(a) and bool(b) for a, b in zip(view["valid_mask"], dec_mask_vid)]
        elif isinstance(decoded_masks, list) and idx < len(decoded_masks) and len(decoded_masks[idx]) == n_frames:
            vmask = [bool(a) and bool(b) for a, b in zip(view["valid_mask"], decoded_masks[idx])]
        else:
            vmask = [bool(a) for a in view["valid_mask"]]
        missing_idx = [i for i, ok in enumerate(vmask) if not ok]
        valid_cnt = n_frames - len(missing_idx)
        missing_cnt = len(missing_idx)

        entry: dict[str, Any] = {
            "view_id": vid,
            "logical_name": view.get("logical_name"),
            "role": str(view["role"]),
            "source_kind": str(view.get("source_kind") or "unknown"),
            "source_path": str(view.get("source_path") or "unknown"),
            "archive_entry": view.get("archive_entry"),
            "resolution_wh": [int(view["resolution_wh"][0]), int(view["resolution_wh"][1])],
            "calibrated_resolution_wh": view.get("calibrated_resolution_wh"),
            "calibration_ref": str(view.get("calibration_ref") or "unknown"),
            "calibration": view.get("calibration") if view.get("calibration") is not None else "unknown",
            "workspace_fill_ratio": view.get("workspace_fill_ratio"),
            "depth_z_m": view.get("depth_z_m"),
            "center_in_bounds": view.get("center_in_bounds"),
            "visible_fraction": view.get("visible_fraction"),
            "temporal_visible_fraction": view.get("temporal_visible_fraction"),
            "min_frame_visible_fraction": view.get("min_frame_visible_fraction"),
            "extrinsics_valid_ratio": view.get("extrinsics_valid_ratio"),
            "frame_count_expected": int(n_frames),
            "frame_count_actual": view.get("frame_count_actual"),
            "frame_mapping_mode": str(view.get("frame_mapping_mode") or alignment_plan["frame_mapping_mode"]),
            "source_to_rgb_frame_id": list(view["source_to_rgb_frame_id"]),
            "valid_mask": vmask,
            "valid_frame_count": int(valid_cnt),
            "missing_frame_count": int(missing_cnt),
            "missing_frame_indices": missing_idx,
            "missing_frame_status": "unknown" if missing_cnt > 0 else "none",
            "timestamp_max_diff_s": view.get("timestamp_max_diff_s"),
        }
        if "frame_count_exact_match" in view:
            entry["frame_count_exact_match"] = bool(view["frame_count_exact_match"])
        if "video_fps" in view:
            entry["video_fps"] = view["video_fps"]
        if isinstance(panel_layouts, list) and idx < len(panel_layouts):
            entry["panel_layout"] = dict(panel_layouts[idx])
        views_out.append(entry)

        provenance_descriptors.append(
            {
                "view_id": entry["view_id"],
                "role": entry["role"],
                "resolution_wh": entry["resolution_wh"],
                "calibration_ref": entry["calibration_ref"],
                "workspace_fill_ratio": entry["workspace_fill_ratio"],
                "valid_frame_count": entry["valid_frame_count"],
                "missing_frame_count": entry["missing_frame_count"],
            }
        )

    all_valid = [all(v["valid_mask"][i] for v in views_out) for i in range(n_frames)]
    any_valid = [any(v["valid_mask"][i] for v in views_out) for i in range(n_frames)]
    missing_all = [i for i, ok in enumerate(all_valid) if not ok]
    valid_cnt_all = n_frames - len(missing_all)
    valid_ratio = round(float(valid_cnt_all) / float(n_frames), 4) if n_frames > 0 else None

    eff_primary_id = primary_view_id or alignment_plan.get("primary_view_id") or (views_out[0]["view_id"] if views_out else None)
    primary_view_row = next((v for v in views_out if v["view_id"] == eff_primary_id), views_out[0] if views_out else None)
    primary_valid_mask = list(primary_view_row["valid_mask"]) if primary_view_row is not None else list(all_valid)
    primary_missing = [i for i, ok in enumerate(primary_valid_mask) if not ok]

    comp_clean: dict[str, Any] | None = None
    if isinstance(composite_video, Mapping):
        comp_clean = {
            k: v
            for k, v in composite_video.items()
            if k not in ("decoded_valid_masks", "decoded_valid_mask", "panel_layouts", "calibrated_camera", "T_world_camera")
        }

    same_cam_valid = bool(composite_mode == "single_camera" and primary_camera_binding is not None)
    receipt: dict[str, Any] = {
        "schema": REAL_RGB_ALIGNMENT_SCHEMA,
        "dataset_format": str(alignment_plan["dataset_format"]),
        "composite_mode": str(composite_mode),
        "same_camera_contract_valid": same_cam_valid,
        "primary_view_id": eff_primary_id,
        "source_refs": dict(alignment_plan.get("source_refs") or {}),
        "n_frames": int(n_frames),
        "fps": float(fps) if fps is not None else (comp_clean.get("fps") if comp_clean else None),
        "frame_mapping_mode": str(alignment_plan["frame_mapping_mode"]),
        "selected_view_ids": [v["view_id"] for v in views_out],
        "primary_view_valid_mask": primary_valid_mask,
        "primary_valid_frame_count": int(n_frames - len(primary_missing)),
        "primary_missing_frame_count": int(len(primary_missing)),
        "primary_missing_frame_indices": primary_missing,
        "all_views_valid_mask": all_valid,
        "any_view_valid_mask": any_valid,
        "valid_frame_count": int(valid_cnt_all),
        "missing_frame_count": int(len(missing_all)),
        "missing_frame_indices": missing_all,
        "missing_frame_status": "unknown" if missing_all else "none",
        "valid_ratio": valid_ratio,
        "alignment_verification": {
            "all_frames_aligned": bool(n_frames > 0 and len(missing_all) == 0),
            "primary_all_frames_aligned": bool(n_frames > 0 and len(primary_missing) == 0),
            "timestamp_max_diff_s": alignment_plan.get("timestamp_max_diff_s"),
            "frame_id_steps_summary": alignment_plan.get("frame_id_steps_summary"),
            "timeline_alignment": alignment_plan.get("timeline_alignment"),
            "workspace_center_world_m": alignment_plan.get("workspace_center_world_m"),
            "workspace_span_m": alignment_plan.get("workspace_span_m"),
            "allocentric_ranking": list(alignment_plan.get("allocentric_ranking") or []),
            "all_views_audit": list(alignment_plan.get("all_views_audit") or []),
        },
        "views": views_out,
        "provenance_view_descriptors": provenance_descriptors,
    }
    if primary_camera_binding is not None:
        receipt["primary_camera_binding"] = dict(primary_camera_binding)
    if aux_views is not None:
        receipt["aux_views"] = [dict(row) for row in aux_views]
    if multiview_preview is not None:
        receipt["multiview_preview"] = {
            k: v
            for k, v in multiview_preview.items()
            if k not in ("decoded_valid_masks", "panel_layouts")
        }
    if comp_clean is not None:
        receipt["composite_video"] = comp_clean

    if out_json is not None:
        p = Path(out_json).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return receipt


def _resolve_real_rgb_dataset_mode(cfg: Mapping[str, Any], clip_source: Mapping[str, Any]) -> str:
    mode = str(cfg.get("dataset") or cfg.get("mode") or "auto").strip().lower()
    if mode != "auto":
        return mode
    if cfg.get("taco_official_root") is not None:
        return "taco_official"
    if cfg.get("oakink2_tar_path") is not None or cfg.get("oakink2_anno_pkl_path") is not None:
        return "oakink2"
    ds = str(clip_source.get("dataset") or "").lower()
    if "taco" in ds:
        return "taco_official"
    if "oakink2" in ds:
        return "oakink2"
    raise ValueError(
        "Unable to determine real_rgb_config dataset mode; provide "
        "'taco_official_root' or ('oakink2_tar_path' + 'oakink2_anno_pkl_path')"
    )


def probe_real_rgb_calibrations(
    real_rgb_config: Mapping[str, Any],
    *,
    clip_meta: Mapping[str, Any] | None = None,
    clip_arrays: Mapping[str, Any] | None = None,
    T_world_from_calib: np.ndarray | None = None,
) -> tuple[dict[str, CameraCalibration], dict[str, Any]]:
    """Lightweight read-only calibration probe for world-up preflight without decoding video frames.

    Returns ``(calibrations_by_view, preloaded_context)`` where ``preloaded_context`` can be
    forwarded to ``export_aligned_real_rgb(..., preloaded_context=...)`` to avoid double-loading
    large annotation pickles.
    """
    cfg = dict(real_rgb_config)
    clip_source = (
        clip_meta.get("source")
        if isinstance(clip_meta, Mapping) and isinstance(clip_meta.get("source"), Mapping)
        else {}
    )
    eff_T = T_world_from_calib
    if cfg.get("T_world_from_calib") is not None:
        cfg_T = np.asarray(cfg["T_world_from_calib"], dtype=np.float64)
        if cfg_T.shape != (4, 4) or not np.isfinite(cfg_T).all():
            raise ValueError(f"real_rgb_config['T_world_from_calib'] must be finite (4, 4), got {cfg_T.shape}")
        if eff_T is not None:
            eff_arr = np.asarray(eff_T, dtype=np.float64)
            if eff_arr.shape != (4, 4) or not np.allclose(eff_arr, cfg_T, atol=1e-9, rtol=0.0):
                raise ValueError(
                    "Conflicting T_world_from_calib passed via both explicit argument and real_rgb_config; "
                    "provide a single authoritative transform."
                )
        eff_T = cfg_T

    mode = _resolve_real_rgb_dataset_mode(cfg, clip_source)
    extr_conv = str(cfg.get("extrinsic_convention", "world_to_camera"))
    preloaded: dict[str, Any] = {"mode": mode}

    if mode == "oakink2":
        tar_p = cfg.get("oakink2_tar_path") or clip_source.get("rgb_archive")
        anno_p = cfg.get("oakink2_anno_pkl_path")
        if anno_p is None and isinstance(clip_source.get("path"), str) and clip_source["path"].endswith(".pkl"):
            anno_p = clip_source["path"]
        if tar_p is None or anno_p is None:
            raise ValueError("real_rgb_config for OakInk2 requires 'oakink2_tar_path' and 'oakink2_anno_pkl_path'")
        tar_resolved = Path(tar_p).resolve()
        if not tar_resolved.exists():
            raise FileNotFoundError(f"OakInk2 RGB archive not found: {tar_resolved}")
        if isinstance(anno_p, (str, Path)):
            anno_resolved = Path(anno_p).resolve()
            if not anno_resolved.exists():
                raise FileNotFoundError(f"OakInk2 annotation pickle not found: {anno_resolved}")
            anno_ref = str(anno_resolved)
            anno = _load_pickle_safely(anno_resolved)
        else:
            anno_ref = "in_memory_anno"
            anno = _load_pickle_safely(anno_p)
        preloaded["oakink2_anno_ref"] = anno_ref
        preloaded["oakink2_anno"] = anno

        target_mfids = cfg.get("target_mocap_frame_ids")
        if target_mfids is None and isinstance(clip_arrays, Mapping) and "source_mocap_frame" in clip_arrays:
            target_mfids = [int(x) for x in np.asarray(clip_arrays["source_mocap_frame"]).tolist()]
        sliced_fids = [int(x) for x in target_mfids] if target_mfids else None
        calibrations, _ = parse_oakink2_camera_calibrations(
            anno,
            sliced_rgb_fids=sliced_fids,
            anno_ref=anno_ref,
            T_world_from_calib=eff_T,
            extrinsic_convention=extr_conv,
        )
        return calibrations, preloaded

    if mode in ("taco", "taco_official"):
        taco_root = cfg.get("taco_official_root")
        if taco_root is None:
            raise ValueError("real_rgb_config for TACO official requires 'taco_official_root'")
        root = Path(taco_root).resolve()
        if not root.exists():
            raise FileNotFoundError(f"TACO official root not found: {root}")
        triplet_dir = cfg.get("triplet_dir") if cfg.get("triplet_dir") is not None else clip_source.get("triplet_dir")
        sequence_id = cfg.get("sequence_id") if cfg.get("sequence_id") is not None else clip_source.get("sequence")
        trans_unit = str(cfg.get("translation_unit", "auto"))

        cals: dict[str, CameraCalibration] = {}
        allo_cam_src = _find_taco_component(root, ("Allocentric_Camera_Parameters.zip", "Allocentric_Camera_Parameters"))
        if allo_cam_src is not None:
            cal_hits = _scan_taco_zip_or_dir_entries(
                allo_cam_src,
                suffixes=(".json",),
                triplet_dir=str(triplet_dir) if triplet_dir is not None else None,
                sequence_id=str(sequence_id) if sequence_id is not None else None,
            )
            if not cal_hits and sequence_id is not None:
                cal_hits = _scan_taco_zip_or_dir_entries(
                    allo_cam_src,
                    suffixes=(".json",),
                    triplet_dir=str(triplet_dir) if triplet_dir is not None else None,
                    sequence_id=None,
                )
            if not cal_hits:
                cal_hits = _scan_taco_zip_or_dir_entries(
                    allo_cam_src, suffixes=(".json",), triplet_dir=None, sequence_id=None
                )
            preferred = [h for h in cal_hits if PurePosixPath(h[2]).name.lower() == "calibration.json"]
            for container, entry, _ in (preferred if preferred else cal_hits):
                raw_bytes = _read_zip_member_bytes(container, entry) if entry is not None else container.read_bytes()
                cal_ref = f"{container.name}:{entry}" if entry is not None else str(container)
                parsed = parse_taco_calibration_json(
                    raw_bytes,
                    translation_unit=trans_unit,
                    extrinsic_convention=extr_conv,
                    calibration_ref=cal_ref,
                    T_world_from_calib=eff_T,
                )
                for k, v in parsed.items():
                    v.role = "allocentric"
                    cals[k] = v
                if preferred:
                    break
        ego_cam_src = _find_taco_component(root, ("Egocentric_Camera_Parameters.zip", "Egocentric_Camera_Parameters"))
        if ego_cam_src is not None:
            ego_cal = _parse_taco_egocentric_calibration(
                ego_cam_src,
                triplet_dir=str(triplet_dir) if triplet_dir is not None else None,
                sequence_id=str(sequence_id) if sequence_id is not None else None,
                translation_unit=trans_unit,
                T_world_from_calib=eff_T,
            )
            if ego_cal is not None:
                cals["egocentric"] = ego_cal
        return cals, preloaded

    raise ValueError(f"Unsupported real_rgb_config dataset mode: {mode!r}")


def export_aligned_real_rgb(
    real_rgb_config: Mapping[str, Any],
    out_video_path: str | Path,
    out_receipt_path: str | Path,
    *,
    n_frames: int,
    fps: float,
    timestamps: Sequence[float] | np.ndarray | None = None,
    workspace_points_m: Any,
    workspace_span_m: float | None = None,
    T_world_from_calib: np.ndarray | None = None,
    clip_meta: Mapping[str, Any] | None = None,
    clip_arrays: Mapping[str, Any] | None = None,
    preloaded_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified high-level bridge invoked by ``mocap_frontend`` when ``real_rgb_config`` is passed.

    Default ``composite_mode="single_camera"`` exports the single rectified primary
    real camera to ``out_video_path`` (``source/video.mp4``) with exact pinhole ``K``
    (zero distortion) and per-frame ``T_world_camera[t]`` bound downstream, while
    exporting secondary views as independent sidecars under ``source/aux_views/``
    and optional multi-view preview to ``source/multiview_preview.mp4``.
    Pass ``composite_mode="grid"`` only for explicit legacy side-by-side preview mode.
    """
    cfg = dict(real_rgb_config)
    clip_source = (clip_meta.get("source") if isinstance(clip_meta, Mapping) and isinstance(clip_meta.get("source"), Mapping) else {})

    composite_mode = str(cfg.get("composite_mode") or "single_camera").strip().lower()
    if composite_mode not in VALID_COMPOSITE_MODES:
        raise ValueError(
            f"Unsupported real_rgb_config composite_mode={composite_mode!r}; expected one of {VALID_COMPOSITE_MODES}"
        )

    eff_T = T_world_from_calib
    if cfg.get("T_world_from_calib") is not None:
        cfg_T = np.asarray(cfg["T_world_from_calib"], dtype=np.float64)
        if cfg_T.shape != (4, 4) or not np.isfinite(cfg_T).all():
            raise ValueError(f"real_rgb_config['T_world_from_calib'] must be finite (4, 4), got {cfg_T.shape}")
        if eff_T is not None:
            eff_arr = np.asarray(eff_T, dtype=np.float64)
            if eff_arr.shape != (4, 4) or not np.allclose(eff_arr, cfg_T, atol=1e-9, rtol=0.0):
                raise ValueError(
                    "Conflicting T_world_from_calib passed via both explicit argument and real_rgb_config; "
                    "provide a single authoritative transform."
                )
        eff_T = cfg_T

    mode = _resolve_real_rgb_dataset_mode(cfg, clip_source)

    n_allo = int(cfg.get("n_allocentric_views", 1))
    include_ego = bool(cfg.get("include_egocentric", True))
    primary_view_req = cfg.get("primary_view")
    primary_view_str = str(primary_view_req).strip() if isinstance(primary_view_req, str) and primary_view_req.strip() else None

    if mode in ("taco", "taco_official"):
        taco_root = cfg.get("taco_official_root")
        if taco_root is None:
            raise ValueError("real_rgb_config for TACO official requires 'taco_official_root'")
        triplet_dir = cfg.get("triplet_dir") if cfg.get("triplet_dir") is not None else clip_source.get("triplet_dir")
        sequence_id = cfg.get("sequence_id") if cfg.get("sequence_id") is not None else clip_source.get("sequence")
        plan = discover_taco_official_real_rgb(
            taco_root,
            triplet_dir=str(triplet_dir) if triplet_dir is not None else None,
            sequence_id=str(sequence_id) if sequence_id is not None else None,
            n_frames=n_frames,
            timestamps=timestamps,
            workspace_points_m=workspace_points_m,
            workspace_span_m=workspace_span_m,
            n_allocentric_views=n_allo,
            include_egocentric=include_ego,
            primary_view=primary_view_str,
            frame_offset=int(cfg.get("frame_offset", 0)),
            translation_unit=str(cfg.get("translation_unit", "auto")),
            extrinsic_convention=str(cfg.get("extrinsic_convention", "world_to_camera")),
            T_world_from_calib=eff_T,
        )
    elif mode == "oakink2":
        tar_p = cfg.get("oakink2_tar_path") or clip_source.get("rgb_archive")
        anno_p = cfg.get("oakink2_anno_pkl_path")
        if anno_p is None and isinstance(clip_source.get("path"), str) and clip_source["path"].endswith(".pkl"):
            anno_p = clip_source["path"]
        if tar_p is None or anno_p is None:
            raise ValueError("real_rgb_config for OakInk2 requires 'oakink2_tar_path' and 'oakink2_anno_pkl_path'")

        target_mfids = cfg.get("target_mocap_frame_ids")
        if target_mfids is None and isinstance(clip_arrays, Mapping) and "source_mocap_frame" in clip_arrays:
            target_mfids = [int(x) for x in np.asarray(clip_arrays["source_mocap_frame"]).tolist()]

        m_start = cfg.get("mocap_start")
        m_end = cfg.get("mocap_end")
        if m_start is None and m_end is None:
            if target_mfids:
                m_start, m_end = int(min(target_mfids)), int(max(target_mfids))
            elif isinstance(clip_source.get("mocap_frame_range"), (list, tuple)) and len(clip_source["mocap_frame_range"]) == 2:
                # oakink2.py records half-open [first_fid, last_fid + 1].
                m_start = int(clip_source["mocap_frame_range"][0])
                m_end = int(clip_source["mocap_frame_range"][1]) - 1

        src_fps = float(cfg.get("source_fps", clip_source.get("source_fps", 120.0)))
        seq_name = cfg.get("sequence_name") or clip_source.get("sequence")
        pre_anno = (
            preloaded_context.get("oakink2_anno")
            if isinstance(preloaded_context, Mapping)
            and preloaded_context.get("mode") == "oakink2"
            and (
                not isinstance(anno_p, (str, Path))
                or preloaded_context.get("oakink2_anno_ref") == str(Path(anno_p).resolve())
            )
            else None
        )
        plan = discover_oakink2_real_rgb(
            tar_p,
            anno_p,
            mocap_start=int(m_start) if m_start is not None else None,
            mocap_end=int(m_end) if m_end is not None else None,
            target_mocap_frame_ids=target_mfids,
            n_frames=n_frames,
            timestamps=timestamps,
            source_fps=src_fps,
            workspace_points_m=workspace_points_m,
            workspace_span_m=workspace_span_m,
            n_allocentric_views=n_allo,
            include_egocentric=include_ego,
            primary_view=primary_view_str,
            sequence_name=str(seq_name) if seq_name is not None else None,
            T_world_from_calib=eff_T,
            extrinsic_convention=str(cfg.get("extrinsic_convention", "world_to_camera")),
            preloaded_oakink2_anno=pre_anno,
        )
    else:
        raise ValueError(f"Unsupported real_rgb_config dataset mode: {mode!r}")

    out_vid = Path(out_video_path).resolve()
    raw_panel_wh = cfg.get("panel_size_wh", (640, 480))
    panel_wh = (int(raw_panel_wh[0]), int(raw_panel_wh[1]))
    overlay_labels = bool(cfg.get("overlay_labels", True))

    if composite_mode == "grid":
        comp = compose_side_by_side_rgb_video(
            out_vid,
            plan["selected_views"],
            n_frames=n_frames,
            fps=fps,
            timestamps=timestamps,
            panel_size_wh=panel_wh,
            overlay_labels=overlay_labels,
        )
        receipt = build_real_rgb_alignment_receipt(
            plan,
            fps=fps,
            composite_video=comp,
            out_json=out_receipt_path,
            composite_mode="grid",
            primary_view_id=plan.get("primary_view_id"),
            primary_camera_binding=None,
        )
        if not bool(cfg.get("allow_empty_frames", False)) and receipt["valid_frame_count"] == 0 and not any(receipt["any_view_valid_mask"]):
            raise ValueError(
                f"Real RGB alignment decoded 0 valid frames across selected views {receipt['selected_view_ids']}"
            )
        if bool(cfg.get("strict_require_all_frames", False)) and receipt["missing_frame_count"] > 0:
            raise ValueError(
                f"Real RGB alignment missing {receipt['missing_frame_count']}/{n_frames} frame(s): "
                f"{receipt['missing_frame_indices'][:10]}"
            )
        return receipt

    # --- Default single_camera mode: exact 1-camera real RGB bound to source/video.mp4 ---
    primary_id = _select_primary_view_id(plan["selected_views"], explicit_primary_view=primary_view_str)
    primary_view = next(v for v in plan["selected_views"] if v["view_id"] == primary_id)
    secondary_views = [v for v in plan["selected_views"] if v["view_id"] != primary_id]

    raw_primary_wh = cfg.get("primary_size_wh")
    primary_target_wh = (int(raw_primary_wh[0]), int(raw_primary_wh[1])) if raw_primary_wh is not None else None
    raw_primary_max_w = cfg.get("primary_max_width", 1280 if primary_target_wh is None else None)
    primary_max_w = int(raw_primary_max_w) if raw_primary_max_w is not None and int(raw_primary_max_w) > 0 else None

    primary_exp = export_single_camera_rgb_video(
        out_vid,
        primary_view,
        n_frames=n_frames,
        fps=fps,
        target_size_wh=primary_target_wh,
        max_width=primary_max_w,
    )
    decoded_masks_by_vid: dict[str, list[bool]] = {primary_id: list(primary_exp["decoded_valid_mask"])}

    # Export secondary views as independent sidecars under source/aux_views/.
    aux_views_records: list[dict[str, Any]] = []
    aux_artifact_files: dict[str, dict[str, Any]] = {}
    export_aux = bool(cfg.get("export_aux_views", True))
    if export_aux and secondary_views:
        aux_dir = out_vid.parent / "aux_views"
        aux_dir.mkdir(parents=True, exist_ok=True)
        raw_aux_wh = cfg.get("aux_size_wh")
        aux_target_wh = (int(raw_aux_wh[0]), int(raw_aux_wh[1])) if raw_aux_wh is not None else None
        raw_aux_max_w = cfg.get("aux_max_width", 1280 if aux_target_wh is None else None)
        aux_max_w = int(raw_aux_max_w) if raw_aux_max_w is not None and int(raw_aux_max_w) > 0 else None
        for sv in secondary_views:
            sv_id = str(sv["view_id"])
            safe_name = _safe_view_filename(sv_id)
            sv_mp4 = aux_dir / f"{safe_name}.mp4"
            sv_cam_json = aux_dir / f"{safe_name}_camera.json"
            sv_cam_npz = aux_dir / f"{safe_name}_camera.npz"
            if isinstance(sv.get("calibration_obj"), CameraCalibration):
                sv_exp = export_single_camera_rgb_video(
                    sv_mp4,
                    sv,
                    n_frames=n_frames,
                    fps=fps,
                    target_size_wh=aux_target_wh,
                    max_width=aux_max_w,
                )
                decoded_masks_by_vid[sv_id] = list(sv_exp["decoded_valid_mask"])
                sv_cal: CameraCalibration = sv_exp["calibrated_camera"]
                np.savez_compressed(
                    sv_cam_npz,
                    T_world_camera=sv_exp["T_world_camera"],
                    K=sv_cal.K,
                    image_size_wh=np.array(sv_cal.image_size_wh, dtype=np.int64),
                    source_to_rgb_frame_id=np.array(
                        [-1 if x is None else int(x) for x in sv["source_to_rgb_frame_id"]],
                        dtype=np.int64,
                    ),
                )
                sv_cam_doc = {
                    "schema": "trajectory.aux_camera_view.v1",
                    "view_id": sv_id,
                    "logical_name": sv_cal.logical_name,
                    "role": sv_cal.role,
                    "model": "PINHOLE",
                    "image_width": int(sv_cal.image_size_wh[0]),
                    "image_height": int(sv_cal.image_size_wh[1]),
                    "camera_matrix": {"matrix_3x3": sv_cal.K.tolist()},
                    "distortion_coefficients": [],
                    "undistorted": bool(sv_exp["rectification"]["undistorted"]),
                    "calibration_ref": sv_cal.calibration_ref,
                    "extrinsics_diagnostics": sv_exp["extrinsics_diagnostics"],
                    "rectification": sv_exp["rectification"],
                    "camera_track_npz": {
                        "path": str(sv_cam_npz.resolve()),
                        "sha256": _file_sha256(sv_cam_npz),
                        "bytes": int(sv_cam_npz.stat().st_size),
                    },
                    "video": {
                        "path": sv_exp["path"],
                        "sha256": sv_exp["sha256"],
                        "bytes": sv_exp["bytes"],
                    },
                }
                sv_cam_json.write_text(
                    json.dumps(sv_cam_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                vid_rec = {"path": sv_exp["path"], "sha256": sv_exp["sha256"], "bytes": sv_exp["bytes"]}
                cam_json_rec = {
                    "path": str(sv_cam_json.resolve()),
                    "sha256": _file_sha256(sv_cam_json),
                    "bytes": int(sv_cam_json.stat().st_size),
                }
                cam_npz_rec = {
                    "path": str(sv_cam_npz.resolve()),
                    "sha256": _file_sha256(sv_cam_npz),
                    "bytes": int(sv_cam_npz.stat().st_size),
                }
                aux_artifact_files[f"aux_view_{safe_name}_video"] = vid_rec
                aux_artifact_files[f"aux_view_{safe_name}_camera_json"] = cam_json_rec
                aux_artifact_files[f"aux_view_{safe_name}_camera_npz"] = cam_npz_rec
                aux_views_records.append(
                    {
                        "view_id": sv_id,
                        "logical_name": sv_cal.logical_name,
                        "role": sv_cal.role,
                        "image_size_wh": list(sv_exp["image_size_wh"]),
                        "undistorted": bool(sv_exp["rectification"]["undistorted"]),
                        "video": vid_rec,
                        "camera_json": cam_json_rec,
                        "camera_npz": cam_npz_rec,
                        "extrinsics_diagnostics": sv_exp["extrinsics_diagnostics"],
                    }
                )

    # Optional multi-view side-by-side preview kept strictly separate from source/video.mp4!
    preview_res: dict[str, Any] | None = None
    preview_record: dict[str, Any] | None = None
    if bool(cfg.get("export_multiview_preview", False)) and len(plan["selected_views"]) >= 2:
        preview_mp4 = out_vid.parent / "multiview_preview.mp4"
        preview_res = compose_side_by_side_rgb_video(
            preview_mp4,
            plan["selected_views"],
            n_frames=n_frames,
            fps=fps,
            timestamps=timestamps,
            panel_size_wh=panel_wh,
            overlay_labels=overlay_labels,
        )
        preview_record = {
            "path": preview_res["path"],
            "sha256": preview_res["sha256"],
            "bytes": int(Path(preview_res["path"]).stat().st_size),
            "image_size_wh": list(preview_res["image_size_wh"]),
            "encoder_backend": preview_res["encoder_backend"],
        }

    primary_cal: CameraCalibration = primary_exp["calibrated_camera"]
    primary_binding_json = {
        "view_id": primary_id,
        "logical_name": primary_cal.logical_name,
        "role": primary_cal.role,
        "model": "PINHOLE",
        "image_size_wh": list(primary_exp["image_size_wh"]),
        "K": primary_cal.K.tolist(),
        "distortion_coefficients": [],
        "undistorted": bool(primary_exp["rectification"]["undistorted"]),
        "calibration_ref": primary_cal.calibration_ref,
        "rectification": primary_exp["rectification"],
        "extrinsics_diagnostics": primary_exp["extrinsics_diagnostics"],
    }

    receipt = build_real_rgb_alignment_receipt(
        plan,
        fps=fps,
        composite_video=primary_exp,
        out_json=out_receipt_path,
        composite_mode="single_camera",
        primary_view_id=primary_id,
        primary_camera_binding=primary_binding_json,
        aux_views=aux_views_records,
        multiview_preview=preview_res,
        decoded_masks_by_view_id=decoded_masks_by_vid,
    )
    if not bool(cfg.get("allow_empty_frames", False)) and receipt["primary_valid_frame_count"] == 0:
        raise ValueError(
            f"Real RGB primary camera {primary_id!r} decoded 0 valid frames"
        )
    if bool(cfg.get("strict_require_all_frames", False)) and receipt["primary_missing_frame_count"] > 0:
        raise ValueError(
            f"Real RGB primary camera {primary_id!r} missing {receipt['primary_missing_frame_count']}/{n_frames} frame(s): "
            f"{receipt['primary_missing_frame_indices'][:10]}"
        )
    # Attach in-memory runtime arrays (not persisted in JSON) for mocap_frontend.py downstream binding.
    receipt["_primary_camera_runtime"] = {
        "view_id": primary_id,
        "logical_name": primary_cal.logical_name,
        "role": primary_cal.role,
        "image_size_wh": (int(primary_cal.image_size_wh[0]), int(primary_cal.image_size_wh[1])),
        "K": primary_cal.K.copy(),
        "distortion_coefficients": [],
        "undistorted": bool(primary_exp["rectification"]["undistorted"]),
        "T_world_camera": primary_exp["T_world_camera"].copy(),
        "primary_valid_mask": list(receipt["primary_view_valid_mask"]),
        "aux_artifact_files": aux_artifact_files,
        "multiview_preview_record": preview_record,
    }
    return receipt
