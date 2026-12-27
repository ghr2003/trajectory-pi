"""First-principles SO(2) unobservable axial-spin gauge canonicalization for Stage D pose tracks.

When a rigid object mesh has continuous rotational symmetry (SO(2), e.g., a cylinder, jar, bottle,
plate, or bowl) AND carries no informative surface texture/vertex colors, any 6-DoF visual pose
tracker (including FoundationPose) has mathematically zero observability of spin angle around the
symmetry axis. Frame-to-frame score noise therefore accumulates as an unobservable Brownian random
walk in axial spin (observed up to 150+ deg on held cylinders), which forces downstream full-SO(3)
Pass-2 physics contracts to spin the object in mid-air while Real RGB hands remain stationary.

This module provides a clean, single-purpose, auditable gauge fix:
  1. ``mesh_has_informative_appearance``: fail-safe check for non-uniform textures (classic and PBR
     ``baseColorTexture``/``emissiveTexture``/``normalTexture``/``metallicRoughnessTexture``),
     non-uniform vertex/face colors (uint8 or [0,1] float), and sidecar OBJ/MTL texture maps so
     genuinely textured objects are NEVER stripped.
  2. ``detect_untextured_so2_symmetry``: deterministic surface-area-sampled geometric SO(2) test
     across {22.5, 45, 90, 135, 180} deg using both exact analytical surface-position covariance and
     exact analytical face-normal covariance axes (eliminating the H/R≈1.6685 isotropic-inertia blind
     spot), rejecting C4 square prisms, handled mugs, and SO(3) spheres via joint mean/p95/orthogonal-
     axis separation.
  3. ``parallel_transport_so2_track``: exact discrete parallel transport on S^2 anchored at t=0,
     preserving world symmetry axis ``R(t) @ a_local`` and world symmetry center
     ``R(t) @ c_local + t(t)`` to machine precision while setting unobservable axial spin velocity
     identically to zero (strictly fail-closed on non-finite inputs and improper reflections det<=0).
"""
from __future__ import annotations

import math
import shlex
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig

# Non-trivial continuous SO(2) test angles (deg): 22.5 & 45 reject C4 prisms; 90 & 180 reject asymmetric handles.
_SO2_TEST_ANGLES_DEG: tuple[float, ...] = (22.5, 45.0, 90.0, 135.0, 180.0)
_ORTH_TEST_ANGLES_DEG: tuple[float, ...] = (45.0, 90.0)
_DEFAULT_SURFACE_SAMPLES: int = 3000
_COLOR_RANGE_INFORMATIVE_THRESHOLD_U8: float = 10.0  # >10/255 channel range distinguishes painted/textured surfaces from uniform shading.
_PBR_TEXTURE_ATTRS: tuple[str, ...] = (
    "image",
    "baseColorTexture",
    "emissiveTexture",
    "normalTexture",
    "metallicRoughnessTexture",
    "occlusionTexture",
)
_MTL_MAP_DIRECTIVES: tuple[str, ...] = (
    "map_kd",
    "map_ka",
    "map_ks",
    "map_ke",
    "map_d",
    "map_bump",
    "bump",
    "disp",
    "decal",
    "norm",
)


def _project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    R_out = U @ Vt
    if float(np.linalg.det(R_out)) < 0.0:
        U[:, -1] *= -1.0
        R_out = U @ Vt
    return R_out


def _rodrigues_matrix(axis_unit: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis_unit, dtype=np.float64).reshape(3)
    K = np.array(
        [
            [0.0, -a[2], a[1]],
            [a[2], 0.0, -a[0]],
            [-a[1], a[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _color_array_has_variation(raw: Any) -> tuple[bool, bool]:
    """Return ``(has_variation, readable)`` handling uint8, uint16, and [0, 1] float arrays cleanly."""
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError):
        return True, False
    if arr.size == 0:
        return False, True
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        chan = arr[..., :3].reshape(-1, 3)
    elif arr.ndim == 2 and arr.shape[1] >= 3:
        chan = arr[:, :3]
    else:
        chan = arr.reshape(-1, 1)

    chan_f = chan.astype(np.float64, copy=False)
    finite_mask = np.all(np.isfinite(chan_f), axis=1)
    if not bool(np.any(finite_mask)):
        return False, True
    vals = chan_f[finite_mask]
    ptp_max = float(np.max(np.ptp(vals, axis=0)))
    # Normalize [0, 1] float channels to [0, 255] u8 scale before comparing against u8 threshold
    if arr.dtype.kind == "f" and float(np.max(vals)) <= 1.0 + 1e-6 and float(np.min(vals)) >= -1e-6:
        ptp_max *= 255.0
    elif arr.dtype == np.uint16:
        ptp_max /= 257.0
    return bool(ptp_max > _COLOR_RANGE_INFORMATIVE_THRESHOLD_U8), True


def _split_obj_tokens(line: str) -> list[str]:
    try:
        return shlex.split(line)
    except ValueError:
        return line.split()


def _extract_mtl_map_path(rest: str, mtl_dir: Path) -> Path | None:
    """Resolve the texture filename from an MTL ``map_*`` directive (handling options like ``-s 1 1 1`` and quoted paths)."""
    toks = _split_obj_tokens(rest)
    if not toks:
        return None
    # Try direct rest first (handles unquoted paths with spaces), then right-to-left non-option tokens
    direct_clean = rest.strip().strip('"').strip("'")
    if direct_clean:
        cand = (mtl_dir / direct_clean).resolve()
        if cand.is_file():
            return cand
    # Skip OBJ/MTL option flags (-s/-o/-t take up to 3 numbers; -bm/-boost take 1; etc.) by checking tail tokens
    for idx in range(len(toks) - 1, -1, -1):
        tok = toks[idx]
        if tok.startswith("-"):
            continue
        cand = (mtl_dir / tok).resolve()
        if cand.is_file():
            return cand
    # Also try joining remaining tokens after the last option flag + numeric args
    last_flag = -1
    for idx, tok in enumerate(toks):
        if tok.startswith("-"):
            last_flag = idx
    if last_flag >= 0:
        tail_idx = last_flag + 1
        while tail_idx < len(toks) - 1:
            try:
                float(toks[tail_idx])
                tail_idx += 1
            except ValueError:
                break
        joined = " ".join(toks[tail_idx:]).strip()
        if joined:
            cand = (mtl_dir / joined).resolve()
            if cand.is_file():
                return cand
    return None


def _obj_has_sidecar_texture_map(obj_path: Path) -> bool:
    """Fail-safe check for an OBJ referencing an existing MTL file that declares a texture map."""
    if obj_path.suffix.lower() != ".obj" or not obj_path.is_file():
        return False
    try:
        mtllibs: list[str] = []
        with obj_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for idx, raw in enumerate(fh):
                if idx > 200:
                    break
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.lower().startswith("mtllib "):
                    rest = line[len("mtllib "):].strip()
                    if not rest:
                        continue
                    # Support single unquoted path with spaces OR shlex-quoted / multi-file mtllib entries
                    direct_p = (obj_path.parent / rest.strip('"').strip("'")).resolve()
                    if direct_p.is_file():
                        mtllibs.append(str(direct_p))
                    else:
                        for tok in _split_obj_tokens(rest):
                            p = (obj_path.parent / tok).resolve()
                            if p.is_file():
                                mtllibs.append(str(p))
        for mtl_str in mtllibs:
            mtl_p = Path(mtl_str)
            if not mtl_p.is_file():
                continue
            txt = mtl_p.read_text(encoding="utf-8", errors="ignore")
            for raw in txt.splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[0].lower() in _MTL_MAP_DIRECTIVES:
                    if _extract_mtl_map_path(parts[1], mtl_p.parent) is not None:
                        return True
    except OSError:
        return False
    return False


def mesh_has_informative_appearance(
    mesh: trimesh.Trimesh,
    *,
    mesh_path: Path | None = None,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` if the mesh carries non-uniform texture or color cues."""
    if mesh_path is not None and _obj_has_sidecar_texture_map(mesh_path):
        return True, "sidecar_mtl_texture_map"

    vis = getattr(mesh, "visual", None)
    if vis is None:
        return False, "no_visual"
    vkind = str(getattr(vis, "kind", "") or "").strip().lower()

    if vkind == "texture":
        mat = getattr(vis, "material", None)
        if mat is not None:
            for attr in _PBR_TEXTURE_ATTRS:
                tex = getattr(mat, attr, None)
                if tex is None:
                    continue
                has_var, readable = _color_array_has_variation(tex)
                if not readable:
                    return True, f"unreadable_texture_{attr}_fail_safe"
                if has_var:
                    return True, f"non_uniform_texture_{attr}"

    if vkind == "vertex":
        vc = getattr(vis, "vertex_colors", None)
        if vc is not None:
            has_var, readable = _color_array_has_variation(vc)
            if not readable or has_var:
                return True, "non_uniform_vertex_colors"

    if vkind == "face":
        fc = getattr(vis, "face_colors", None)
        if fc is not None:
            has_var, readable = _color_array_has_variation(fc)
            if not readable or has_var:
                return True, "non_uniform_face_colors"

    return False, "untextured_or_uniform"


def _load_mesh(mesh_or_path: str | Path | trimesh.Trimesh) -> tuple[trimesh.Trimesh | None, Path | None, str | None]:
    if isinstance(mesh_or_path, trimesh.Trimesh):
        return mesh_or_path, None, None
    p = Path(mesh_or_path)
    if not p.is_file():
        return None, p, "mesh_file_missing"
    try:
        loaded = trimesh.load(str(p), force="mesh", process=False)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return None, p, f"mesh_load_failed:{type(exc).__name__}"
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            return None, p, "empty_scene_mesh"
        loaded = trimesh.util.concatenate(geoms)
    if not isinstance(loaded, trimesh.Trimesh):
        return None, p, "not_trimesh"
    return loaded, p, None


def _sample_surface_deterministic(mesh: trimesh.Trimesh, n_samples: int) -> np.ndarray | None:
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 4 or F.ndim != 2 or F.shape[1] != 3 or len(F) < 1:
        return None
    if not bool(np.all(np.isfinite(V))):
        return None
    if int(np.min(F)) < 0 or int(np.max(F)) >= len(V):
        return None
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(np.sum(areas))
    if not math.isfinite(total_area) or total_area <= 1e-12:
        return None
    cdf = np.cumsum(areas) / total_area
    rng = np.random.default_rng(0)
    k = max(64, int(n_samples))
    fidx = np.clip(np.searchsorted(cdf, rng.random(k)), 0, len(F) - 1)
    r1 = np.sqrt(rng.random(k))
    r2 = rng.random(k)
    pts = (
        (1.0 - r1)[:, None] * v0[fidx]
        + (r1 * (1.0 - r2))[:, None] * v1[fidx]
        + (r1 * r2)[:, None] * v2[fidx]
    )
    return pts


def _exact_surface_principal_axes_and_center(
    mesh: trimesh.Trimesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute exact area-weighted position covariance axes, face-normal covariance axes, and exact centers."""
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 4 or F.ndim != 2 or F.shape[1] != 3 or len(F) < 1:
        return None
    if not bool(np.all(np.isfinite(V))) or int(np.min(F)) < 0 or int(np.max(F)) >= len(V):
        return None
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    cross_nrm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * cross_nrm
    total_area = float(np.sum(areas))
    if not math.isfinite(total_area) or total_area <= 1e-12:
        return None
    m_tri = (v0 + v1 + v2) / 3.0
    c_area = np.sum(areas[:, None] * m_tri, axis=0) / total_area
    c_bbox = 0.5 * (V.min(axis=0) + V.max(axis=0))

    # 1) Exact analytical integral of (x - c_area)(x - c_area)^T dA over triangles
    x0 = v0 - c_area[None, :]
    x1 = v1 - c_area[None, :]
    x2 = v2 - c_area[None, :]
    xm = m_tri - c_area[None, :]
    w = areas / (12.0 * total_area)
    cov_pos = (
        (x0.T * w) @ x0
        + (x1.T * w) @ x1
        + (x2.T * w) @ x2
        + 9.0 * ((xm.T * w) @ xm)
    )
    cov_pos = 0.5 * (cov_pos + cov_pos.T)
    _, pos_eigvecs = np.linalg.eigh(cov_pos)

    # 2) Exact analytical area-weighted face-normal covariance (degenerates at H/R=1.0, disjoint from cov_pos H/R≈1.6685!)
    valid_n = cross_nrm > 1e-12
    normals = np.zeros_like(cross)
    normals[valid_n] = cross[valid_n] / cross_nrm[valid_n, None]
    w_n = areas / total_area
    cov_norm = (normals.T * w_n) @ normals
    cov_norm = 0.5 * (cov_norm + cov_norm.T)
    _, norm_eigvecs = np.linalg.eigh(cov_norm)

    return pos_eigvecs.T, norm_eigvecs.T, c_area, c_bbox


def _detect_untextured_so2_symmetry_internal(
    mesh_or_path: str | Path | trimesh.Trimesh,
    *,
    max_mean_err_ratio: float = DEFAULT_RECON_POLICY.so2_symmetry_max_mean_err_ratio,
    max_p95_err_ratio: float = DEFAULT_RECON_POLICY.so2_symmetry_max_p95_err_ratio,
    min_orth_ratio: float = DEFAULT_RECON_POLICY.so2_symmetry_min_orth_ratio,
    n_samples: int = _DEFAULT_SURFACE_SAMPLES,
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    mesh, mesh_path, load_err = _load_mesh(mesh_or_path)
    if mesh is None:
        return {"detected": False, "reason": load_err or "invalid_mesh"}, None, None

    has_app, app_reason = mesh_has_informative_appearance(mesh, mesh_path=mesh_path)
    if has_app:
        return {"detected": False, "reason": f"informative_appearance:{app_reason}"}, None, None

    exact_geom = _exact_surface_principal_axes_and_center(mesh)
    pts = _sample_surface_deterministic(mesh, n_samples=n_samples)
    if exact_geom is None or pts is None:
        return {"detected": False, "reason": "degenerate_or_nonfinite_mesh"}, None, None

    pos_axes, norm_axes, c_area, c_bbox = exact_geom
    V = np.asarray(mesh.vertices, dtype=np.float64)
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    if not math.isfinite(diag) or diag < 1e-6:
        return {"detected": False, "reason": "zero_extent_mesh"}, None, None

    candidates = [
        pos_axes[0],
        pos_axes[1],
        pos_axes[2],
        norm_axes[0],
        norm_axes[1],
        norm_axes[2],
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]

    best_mean = float("inf")
    best_p95 = float("inf")
    best_axis: np.ndarray | None = None
    best_center: np.ndarray = c_area
    best_pts_c: np.ndarray | None = None
    best_tree: cKDTree | None = None

    for c_cand in (c_area, c_bbox):
        pts_c = pts - c_cand[None, :]
        tree = cKDTree(pts_c)
        for a_raw in candidates:
            nrm = float(np.linalg.norm(a_raw))
            if nrm < 1e-12:
                continue
            a = a_raw / nrm
            e_means: list[float] = []
            e_p95s: list[float] = []
            for deg in _SO2_TEST_ANGLES_DEG:
                R = _rodrigues_matrix(a, math.radians(deg))
                d_nn, _ = tree.query(pts_c @ R.T)
                e_means.append(float(np.mean(d_nn)) / diag)
                e_p95s.append(float(np.percentile(d_nn, 95)) / diag)
            m_err = max(e_means)
            p_err = max(e_p95s)
            if m_err < best_mean - 1e-12 or (abs(m_err - best_mean) <= 1e-12 and p_err < best_p95):
                best_mean = m_err
                best_p95 = p_err
                best_axis = a
                best_center = c_cand
                best_pts_c = pts_c
                best_tree = tree

    if best_axis is None or best_pts_c is None or best_tree is None:
        return {"detected": False, "reason": "no_valid_axis"}, None, None

    c_sym = best_center.copy()
    pts_c = best_pts_c
    tree = best_tree

    # Canonicalize sign of axis_local deterministically (largest-magnitude component positive)
    dom = int(np.argmax(np.abs(best_axis)))
    if best_axis[dom] < 0.0:
        best_axis = -best_axis

    # Orthogonal-axis uniqueness check (cleanly rejects SO(3) spheres where all axes are symmetric)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(best_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    o1 = np.cross(best_axis, ref)
    o1 = o1 / float(np.linalg.norm(o1))
    o2 = np.cross(best_axis, o1)
    orth_means: list[float] = []
    for oa in (o1, o2):
        om: list[float] = []
        for deg in _ORTH_TEST_ANGLES_DEG:
            R = _rodrigues_matrix(oa, math.radians(deg))
            d_nn, _ = tree.query(pts_c @ R.T)
            om.append(float(np.mean(d_nn)) / diag)
        orth_means.append(max(om))
    min_orth_mean = float(min(orth_means))
    orth_ratio = float(min_orth_mean / max(best_mean, 1e-9))

    mean_ok = best_mean <= float(max_mean_err_ratio)
    p95_ok = best_p95 <= float(max_p95_err_ratio)
    orth_ok = orth_ratio >= float(min_orth_ratio)
    detected = bool(mean_ok and p95_ok and orth_ok)

    if detected:
        reason = "so2_untextured_detected"
    elif not mean_ok:
        reason = "mean_err_exceeds_so2_bound"
    elif not p95_ok:
        reason = "p95_err_exceeds_so2_bound"
    else:
        reason = "non_unique_symmetry_axis_or_spherical"

    report = {
        "detected": detected,
        "reason": reason,
        "axis_local": [round(float(x), 6) for x in best_axis],
        "center_local": [round(float(x), 6) for x in c_sym],
        "mesh_diag_m": round(diag, 6),
        "mean_err_ratio": round(best_mean, 6),
        "p95_err_ratio": round(best_p95, 6),
        "orth_mean_err_ratio": round(min_orth_mean, 6),
        "orth_ratio": round(orth_ratio, 4),
    }
    return report, best_axis.copy(), c_sym


def detect_untextured_so2_symmetry(
    mesh_or_path: str | Path | trimesh.Trimesh,
    *,
    max_mean_err_ratio: float = DEFAULT_RECON_POLICY.so2_symmetry_max_mean_err_ratio,
    max_p95_err_ratio: float = DEFAULT_RECON_POLICY.so2_symmetry_max_p95_err_ratio,
    min_orth_ratio: float = DEFAULT_RECON_POLICY.so2_symmetry_min_orth_ratio,
    n_samples: int = _DEFAULT_SURFACE_SAMPLES,
) -> dict[str, Any]:
    """Detect whether an untextured rigid mesh has a unique continuous SO(2) symmetry axis."""
    report, _, _ = _detect_untextured_so2_symmetry_internal(
        mesh_or_path,
        max_mean_err_ratio=max_mean_err_ratio,
        max_p95_err_ratio=max_p95_err_ratio,
        min_orth_ratio=min_orth_ratio,
        n_samples=n_samples,
    )
    return report


def _minimal_swing_rotation(d_prev: np.ndarray, d_curr: np.ndarray) -> np.ndarray:
    """Return exact minimal-angle (zero-twist) rotation matrix mapping unit vector ``d_prev`` to ``d_curr``."""
    u = d_prev / max(float(np.linalg.norm(d_prev)), 1e-12)
    v = d_curr / max(float(np.linalg.norm(d_curr)), 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    cross = np.cross(u, v)
    cn = float(np.linalg.norm(cross))
    if cn > 1e-10:
        angle = math.atan2(cn, dot)
        return _rodrigues_matrix(cross / cn, angle)
    if dot < 0.0:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        ax = np.cross(u, ref)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        return _rodrigues_matrix(ax, math.pi)
    return np.eye(3, dtype=np.float64)


def _all_rotations_proper(T_wo: np.ndarray) -> bool:
    dets = np.linalg.det(T_wo[:, :3, :3])
    return bool(np.all(np.isfinite(dets)) and np.all(dets > 0.0))


def parallel_transport_so2_track(
    T_wo: np.ndarray,
    axis_local: Sequence[float],
    center_local: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Eliminate unobservable axial spin around ``axis_local`` via exact S^2 parallel transport from t=0.

    Preserves at every frame ``t``:
      - World symmetry axis direction: ``R_out[t] @ axis_local == R_raw[t] @ axis_local``
      - World symmetry center position: ``R_out[t] @ center_local + t_out[t] == R_raw[t] @ center_local + t_raw[t]``
      - Initial pose ``T_out[0] == project_se3(T_wo[0])`` identically.
    Strictly fail-closed on non-finite inputs, zero-norm axis, or improper reflections (``det(R) <= 0``).
    """
    arr = np.asarray(T_wo, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] == 0:
        raise ValueError(f"Expected T_wo shape (N, 4, 4) with N >= 1, got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite values in T_wo")
    if not _all_rotations_proper(arr):
        raise ValueError("Improper or singular rotation matrix (det <= 0) in T_wo")

    a_loc = np.asarray(axis_local, dtype=np.float64).reshape(3)
    if not bool(np.all(np.isfinite(a_loc))):
        raise ValueError(f"Non-finite symmetry axis_local: {axis_local!r}")
    a_nrm = float(np.linalg.norm(a_loc))
    if not math.isfinite(a_nrm) or a_nrm < 1e-12:
        raise ValueError(f"Invalid symmetry axis_local: {axis_local!r}")
    a_loc = a_loc / a_nrm

    c_loc = np.asarray(center_local, dtype=np.float64).reshape(3)
    if not bool(np.all(np.isfinite(c_loc))):
        raise ValueError(f"Non-finite symmetry center_local: {center_local!r}")

    n = int(arr.shape[0])
    T_out = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
    R_raw0 = _project_so3(arr[0, :3, :3])
    T_out[0, :3, :3] = R_raw0
    T_out[0, :3, 3] = arr[0, :3, 3]

    max_axis_err = 0.0
    max_center_err = 0.0
    max_removed_spin_deg = 0.0
    cum_step_spin_deg = 0.0
    R_raw_prev = R_raw0

    for t in range(1, n):
        R_raw = _project_so3(arr[t, :3, :3])
        d_prev = T_out[t - 1, :3, :3] @ a_loc
        d_curr = R_raw @ a_loc
        R_sw = _minimal_swing_rotation(d_prev, d_curr)
        R_pt = _project_so3(R_sw @ T_out[t - 1, :3, :3])

        # Preserve world symmetry center exact position: R_pt @ c_loc + t_pt == R_raw @ c_loc + t_raw
        t_raw = arr[t, :3, 3]
        t_pt = t_raw + (R_raw - R_pt) @ c_loc

        T_out[t, :3, :3] = R_pt
        T_out[t, :3, 3] = t_pt

        # Audit invariants against raw projected proper pose & verify finiteness
        axis_err = float(np.linalg.norm((R_pt @ a_loc) - d_curr))
        center_err = float(np.linalg.norm(((R_pt @ c_loc) + t_pt) - ((R_raw @ c_loc) + t_raw)))
        if not (math.isfinite(axis_err) and math.isfinite(center_err)):
            raise ValueError(f"Non-finite preservation error at frame {t}")
        max_axis_err = max(max_axis_err, axis_err)
        max_center_err = max(max_center_err, center_err)

        # Twist angle between R_pt and R_raw around local axis a_loc
        dR_rem = R_pt.T @ R_raw
        rem_rv = Rotation.from_matrix(_project_so3(dR_rem)).as_rotvec()
        rem_deg = abs(math.degrees(float(np.dot(rem_rv, a_loc))))
        max_removed_spin_deg = max(max_removed_spin_deg, rem_deg)

        # Frame-to-frame raw axial spin magnitude
        d_raw_prev = R_raw_prev @ a_loc
        R_step_sw = _minimal_swing_rotation(d_raw_prev, d_curr)
        R_step_no_spin = R_step_sw @ R_raw_prev
        step_rv = Rotation.from_matrix(_project_so3(R_step_no_spin.T @ R_raw)).as_rotvec()
        cum_step_spin_deg += abs(math.degrees(float(np.dot(step_rv, a_loc))))
        R_raw_prev = R_raw

    return T_out, {
        "n_frames": n,
        "max_removed_spin_deg": round(max_removed_spin_deg, 4),
        "cumulative_step_spin_deg": round(cum_step_spin_deg, 4),
        "max_axis_preservation_err": float(f"{max_axis_err:.3e}"),
        "max_center_preservation_err": float(f"{max_center_err:.3e}"),
    }


def canonicalize_so2_unobservable_spin(
    mesh_or_path: str | Path | trimesh.Trimesh,
    T_wo: np.ndarray,
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect untextured rigid SO(2) symmetry and remove unobservable axial spin drift via parallel transport."""
    arr = np.asarray(T_wo, dtype=np.float64)
    if not bool(policy.so2_symmetry_enabled):
        return arr.copy(), {"applied": False, "reason": "disabled_by_policy"}
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] < 2 or not bool(np.all(np.isfinite(arr))):
        return arr.copy(), {"applied": False, "reason": "invalid_or_trivial_track"}
    if not _all_rotations_proper(arr):
        return arr.copy(), {"applied": False, "reason": "improper_reflection_pose"}

    det, axis_f64, center_f64 = _detect_untextured_so2_symmetry_internal(
        mesh_or_path,
        max_mean_err_ratio=float(policy.so2_symmetry_max_mean_err_ratio),
        max_p95_err_ratio=float(policy.so2_symmetry_max_p95_err_ratio),
        min_orth_ratio=float(policy.so2_symmetry_min_orth_ratio),
    )
    if not det.get("detected") or axis_f64 is None or center_f64 is None:
        return arr.copy(), {
            "applied": False,
            **det,
            "calibration_status": str(policy.so2_symmetry_calibration_status),
        }

    # Pass full float64 axis & center precision (avoid 6-decimal JSON truncation drift!)
    T_clean, pt_stats = parallel_transport_so2_track(
        arr,
        axis_local=axis_f64,
        center_local=center_f64,
    )
    return T_clean, {
        "applied": True,
        **det,
        **pt_stats,
        "calibration_status": str(policy.so2_symmetry_calibration_status),
    }
