"""Layer-A deterministic, purely geometric 1-DoF articulated mechanism discovery and post-compile gate.

Design guarantees:
- Zero object-name, category, dataset, or mesh-SHA whitelists.
- Four auditable first-principles geometric gates:
  1. Full-timeline mesh surface proximity ``d_surf(t)`` (rejects detachable caps/lids and
     distant stationary background objects).
  2. Dual residual gating (``rms`` + ``p99`` + ``max`` + dimensionless ``residual / travel``
     noise-to-signal ratio; rejects loose carried lids and partial-segment detachments).
  3. Axis / rail locality to parent & child mesh AABBs (rejects free circular carry around an
     external pivot and decoupled slides).
  4. Watertightness-checked volume x density mass estimation with honest
     ``unmeasured_nominal_prior`` / ``unmeasured_non_watertight_prior`` provenance.
- Emits both:
  * ``AUTO_MECHANISM_REPORT.json`` (``pass1.auto_mechanism_report.v1``): white-box evidence table
    for EVERY evaluated pair with verdict ``HIGH_CONF`` / ``AMBIGUOUS`` / ``REJECT``.
  * ``MECHANISM_SPEC.json`` (``pass1.articulated_mechanisms.v1``): blind-safe unique contract
    consumed identically by Pass-1 frontend, preflight, and future Layer-B adjudicators.
- Post-compile verification gate (``verify_compiled_articulated_mechanisms``): full-frame
  ``mj_kinematics`` sweep against analytic & source SE(3), joint-range containment, unhanded
  mobility audit (``audit_passive_joint_mobility``), and 1-second free-settle diagnostic.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .mechanism_fit import (
    DEFAULT_SE3_POS_SCALE_M,
    DEFAULT_SE3_ROT_SCALE_RAD,
    classify_and_fit_mechanism,
    compute_relative_trajectory,
)
from .mobility_check import audit_passive_joint_mobility
from .track_observability import (
    TrackObservabilityConfig,
    audit_1dof_causal_excitation,
    audit_pair_causal_observability,
    audit_track_observability,
    inclusive_ranges_to_mask,
    mask_to_inclusive_ranges,
    serialize_observability_audit,
)

AUTO_MECHANISM_REPORT_SCHEMA = "pass1.auto_mechanism_report.v1"
ARTICULATED_MECHANISMS_SCHEMA = "pass1.articulated_mechanisms.v1"
VALID_AMBIGUOUS_POLICIES = ("keep_free_with_receipt", "fail_closed")


@dataclass(frozen=True)
class AutoMechanismDiscoveryConfig:
    """Publicly auditable, caller-overridable geometric gate bounds for Layer-A discovery.

    Every bound has an explicit physical / measurement basis:
    - Excitation floors (``min_hinge_rad=0.15`` ~ 8.6 deg, ``min_slide_m=0.025`` = 25 mm)
      sit well above typical markerless multi-view pose-tracking jitter (1-3 deg / 1-5 mm);
      the lower ambiguity band (``0.05 rad`` / ``0.010 m``) matches ``mechanism_fit.py``.
    - Surface proximity bounds (``max_surface_gap_m=0.020``, ``max_surface_gap_hard_m=0.030``)
      accommodate CAD hinge-barrel clearances while rejecting mid-air detached transfers.
    - Dual residual bounds (RMS + P99 + MAX + dimensionless error-to-travel ratio ``<= 0.15``)
      require 1-DoF manifold adherence across the full trajectory (not merely on average).
    - Axis locality bound (``max_axis_aabb_dist_m=0.030``) requires a physical hinge axis to
      pass within 30 mm of both parent and child mesh bounding volumes.
    """

    # Sampling & SE(3) parent/child motion scale (shared SSOT with mechanism_fit.py)
    target_eval_frames: int = 320
    surface_sample_points: int = 512
    surface_sample_seed: int = 0
    pos_scale_m: float = DEFAULT_SE3_POS_SCALE_M
    rot_scale_rad: float = DEFAULT_SE3_ROT_SCALE_RAD
    consensus_angle_rad: float = 0.12

    # Excitation thresholds (HIGH_CONF vs AMBIGUOUS lower bound)
    min_hinge_rad: float = 0.15
    ambiguous_min_hinge_rad: float = 0.05
    min_slide_m: float = 0.025
    ambiguous_min_slide_m: float = 0.010

    # Gate 1: Full-timeline mesh surface proximity
    max_surface_gap_p99_m: float = 0.020
    max_surface_gap_hard_m: float = 0.030
    ambiguous_surface_gap_p99_m: float = 0.035
    require_mesh_for_high_conf: bool = True

    # Gate 2: Dual residual bounds (RMS + P99 + MAX + dimensionless noise-to-signal ratio)
    max_hinge_rms_pos_m: float = 0.008
    max_hinge_p99_pos_m: float = 0.015
    max_hinge_max_pos_m: float = 0.020
    max_hinge_rms_rot_rad: float = 0.040
    max_hinge_p99_rot_rad: float = 0.080
    max_hinge_max_rot_rad: float = 0.100
    max_hinge_rot_err_to_travel: float = 0.15

    max_slide_rms_pos_m: float = 0.006
    max_slide_p99_pos_m: float = 0.012
    max_slide_max_pos_m: float = 0.018
    max_slide_rms_rot_rad: float = 0.035
    max_slide_p99_rot_rad: float = 0.070
    max_slide_max_rot_rad: float = 0.090
    max_slide_pos_err_to_travel: float = 0.15

    min_inlier_fraction: float = 0.85
    ambiguous_residual_multiplier: float = 2.0
    ambiguous_max_err_to_travel: float = 0.30

    # Gate 3: Axis / rail locality to parent and child mesh AABBs
    max_axis_aabb_dist_m: float = 0.030
    ambiguous_axis_aabb_dist_m: float = 0.060
    slide_aabb_overlap_margin_m: float = 0.020
    slide_flush_perp_tol_m: float = 0.002

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_articulated_mechanisms_arg(raw: str | Path | None) -> str | list[dict[str, Any]] | None:
    """SSOT parser for CLI ``--articulated-mechanisms`` ('auto', JSON file path, or inline JSON)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.lower() == "auto":
        return "auto"
    if text.startswith("["):
        data = json.loads(text)
    else:
        resolved = Path(text).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"--articulated-mechanisms file not found: {resolved}")
        data = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("articulated_mechanisms"), list):
        data = data["articulated_mechanisms"]
    if not isinstance(data, list):
        raise ValueError(
            "--articulated-mechanisms must decode to 'auto', a JSON list, or an object with 'articulated_mechanisms'"
        )
    return data


def resolve_deployment_mass_priors(physics_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract authoritative nominal mass priors from deployment ``scene_adapter.physics``."""
    phys = physics_cfg if isinstance(physics_cfg, Mapping) else {}
    density = float(phys["default_density_kg_m3"]) if phys.get("default_density_kg_m3") is not None else None
    clamp = phys.get("default_mass_clamp_kg")
    default_mass = float(phys["default_mass_kg"]) if phys.get("default_mass_kg") is not None else None
    entity_masses = phys.get("entity_mass_kg") if isinstance(phys.get("entity_mass_kg"), Mapping) else {}
    mode = str(phys.get("default_mass_mode") or "")
    return {
        "default_mass_mode": mode,
        "density_kg_m3": density,
        "mass_clamp_kg": clamp,
        "fallback_mass_kg": default_mass,
        "entity_mass_kg": dict(entity_masses),
    }


def seed_missing_parent_masses(
    declarations: Sequence[Mapping[str, Any]],
    object_masses: dict[str, float],
    *,
    object_vertices: Mapping[str, np.ndarray],
    object_faces: Mapping[str, np.ndarray],
    physics_cfg: Mapping[str, Any] | None,
) -> None:
    """Ensure every articulated parent has a base-only mass seeded before folding adds child mass."""
    if not declarations:
        return
    priors = resolve_deployment_mass_priors(physics_cfg)
    for decl in declarations:
        pid = str(decl.get("parent_id") or "").strip()
        if not pid or pid in object_masses:
            continue
        if pid in priors["entity_mass_kg"] and priors["entity_mass_kg"][pid] is not None:
            object_masses[pid] = float(priors["entity_mass_kg"][pid])
            continue
        if pid in object_vertices and pid in object_faces:
            est = estimate_part_mass_kg(
                object_vertices[pid],
                object_faces[pid],
                density_kg_m3=priors["density_kg_m3"] if priors["default_mass_mode"] != "fixed" else None,
                mass_clamp_kg=priors["mass_clamp_kg"],
                fallback_mass_kg=priors["fallback_mass_kg"],
            )
            if est.get("mass_kg") is not None:
                object_masses[pid] = float(est["mass_kg"])
                continue
        if priors["fallback_mass_kg"] is not None:
            object_masses[pid] = float(priors["fallback_mass_kg"])


def _load_obj_vertices_faces(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx: list[int] = []
                for tok in toks:
                    raw = int(tok.split("/")[0])
                    idx.append(raw - 1 if raw > 0 else len(verts) + raw)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    if not verts:
        raise ValueError(f"OBJ mesh has zero vertices: {path}")
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64).reshape(-1, 3) if faces else np.empty((0, 3), dtype=np.int64)
    return v_arr, f_arr


def _normalize_mesh_entry(entry: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(entry, (str, Path)):
        return _load_obj_vertices_faces(entry)
    if isinstance(entry, tuple) and len(entry) == 2:
        verts = np.asarray(entry[0], dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(entry[1], dtype=np.int64).reshape(-1, 3) if len(entry[1]) else np.empty((0, 3), dtype=np.int64)
        return verts, faces
    if isinstance(entry, Mapping):
        if "vertices" in entry:
            verts = np.asarray(entry["vertices"], dtype=np.float64).reshape(-1, 3)
            raw_f = entry.get("faces")
            faces = np.asarray(raw_f, dtype=np.int64).reshape(-1, 3) if raw_f is not None and len(raw_f) else np.empty((0, 3), dtype=np.int64)
            return verts, faces
        if "path" in entry:
            verts, faces = _load_obj_vertices_faces(entry["path"])
            scale = float(entry.get("scale_to_m", 1.0))
            if scale != 1.0:
                verts = verts * scale
            return verts, faces
    raise ValueError(f"Unsupported mesh entry format: {type(entry).__name__}")


def _sample_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    n_points: int = 512,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically sample area-weighted points across mesh triangles (or vertices if faceless)."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(verts) == 0:
        raise ValueError("Cannot sample surface points from empty mesh")
    n_pts = max(16, int(n_points))
    rng = np.random.default_rng(int(seed))
    if faces is None or len(faces) == 0:
        idx = rng.integers(0, len(verts), size=n_pts)
        return np.ascontiguousarray(verts[idx], dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    v0 = verts[f[:, 0]]
    v1 = verts[f[:, 1]]
    v2 = verts[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = float(np.sum(areas))
    if not math.isfinite(total) or total <= 1e-15:
        idx = rng.integers(0, len(verts), size=n_pts)
        return np.ascontiguousarray(verts[idx], dtype=np.float64)
    probs = areas / total
    tri_idx = rng.choice(len(f), size=n_pts, p=probs)
    r1 = np.sqrt(rng.random(n_pts))
    r2 = rng.random(n_pts)
    pts = (1.0 - r1)[:, None] * v0[tri_idx] + (r1 * (1.0 - r2))[:, None] * v1[tri_idx] + (r1 * r2)[:, None] * v2[tri_idx]
    return np.ascontiguousarray(pts, dtype=np.float64)


def inspect_mesh_watertight_volume(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Check closed-manifold watertightness, exact signed volume, convex-hull volume, and AABB."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(verts) == 0 or not bool(np.isfinite(verts).all()):
        raise ValueError("Mesh vertices must be non-empty and finite")
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)

    watertight = False
    signed_volume_m3 = 0.0
    if faces is not None and len(faces) >= 4:
        f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        # Signed volume via divergence theorem: sum det([v0, v1, v2]) / 6
        v0 = verts[f[:, 0]]
        v1 = verts[f[:, 1]]
        v2 = verts[f[:, 2]]
        signed_volume_m3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        # Closed oriented 2-manifold edge check on non-degenerate triangles
        valid_tri = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
        fv = f[valid_tri]
        if len(fv) >= 4:
            # Weld coincident vertex coordinates to millimeter/sub-micrometer tolerance (1e-7 m)
            # so OBJ meshes with duplicated UV seams are not falsely marked non-watertight.
            quant = np.round(verts * 1e7).astype(np.int64)
            _, inv = np.unique(quant, axis=0, return_inverse=True)
            fw = inv[fv]
            fw = fw[(fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 2] != fw[:, 0])]
            if len(fw) >= 4:
                edges = np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]], axis=0)
                undir = np.sort(edges, axis=1)
                uniq_e, e_inv, counts = np.unique(undir, axis=0, return_inverse=True, return_counts=True)
                if len(uniq_e) > 0 and bool(np.all(counts == 2)):
                    forward = edges[:, 0] < edges[:, 1]
                    fwd_sum = np.bincount(e_inv, weights=forward.astype(np.int64), minlength=len(uniq_e))
                    watertight = bool(np.all(fwd_sum == 1)) and abs(signed_volume_m3) > 1e-12

    convex_hull_volume_m3 = 0.0
    if len(verts) >= 4:
        try:
            convex_hull_volume_m3 = float(ConvexHull(verts).volume)
        except QhullError:
            convex_hull_volume_m3 = 0.0

    return {
        "watertight": bool(watertight),
        "signed_volume_m3": float(abs(signed_volume_m3)),
        "convex_hull_volume_m3": float(max(0.0, convex_hull_volume_m3)),
        "bbox_min_m": bbox_min.tolist(),
        "bbox_max_m": bbox_max.tolist(),
    }


def estimate_part_mass_kg(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    explicit_mass_kg: float | None = None,
    density_kg_m3: float | None = None,
    mass_clamp_kg: tuple[float, float] | Sequence[float] | None = None,
    fallback_mass_kg: float | None = None,
) -> dict[str, Any]:
    """Resolve part mass with explicit provenance (never silently fabricating calibrated mass)."""
    geom = inspect_mesh_watertight_volume(vertices, faces)
    if explicit_mass_kg is not None:
        m_val = float(explicit_mass_kg)
        if not (math.isfinite(m_val) and m_val > 0.0):
            raise ValueError(f"explicit_mass_kg must be positive finite, got {explicit_mass_kg!r}")
        return {
            "mass_kg": m_val,
            "mass_source": "explicit_declared",
            "calibration_status": "declared",
            "watertight": geom["watertight"],
            "volume_m3": geom["signed_volume_m3"] if geom["watertight"] else geom["convex_hull_volume_m3"],
        }

    if density_kg_m3 is None:
        if fallback_mass_kg is not None:
            fb = float(fallback_mass_kg)
            if not (math.isfinite(fb) and fb > 0.0):
                raise ValueError(f"fallback_mass_kg must be positive finite, got {fallback_mass_kg!r}")
            return {
                "mass_kg": fb,
                "mass_source": "deployment_default_mass_prior",
                "calibration_status": "unmeasured_nominal_prior",
                "watertight": geom["watertight"],
                "volume_m3": geom["signed_volume_m3"] if geom["watertight"] else geom["convex_hull_volume_m3"],
            }
        return {
            "mass_kg": None,
            "mass_source": "unprovided_no_density_prior",
            "calibration_status": "unmeasured",
            "watertight": geom["watertight"],
            "volume_m3": geom["signed_volume_m3"] if geom["watertight"] else geom["convex_hull_volume_m3"],
        }

    rho = float(density_kg_m3)
    if not (math.isfinite(rho) and rho > 0.0):
        raise ValueError(f"density_kg_m3 must be positive finite, got {density_kg_m3!r}")

    if geom["watertight"] and geom["signed_volume_m3"] > 1e-12:
        vol = geom["signed_volume_m3"]
        source_lbl = "watertight_volume_density_prior"
        cal_lbl = "unmeasured_nominal_prior"
    elif geom["convex_hull_volume_m3"] > 1e-12:
        vol = geom["convex_hull_volume_m3"]
        source_lbl = "convex_hull_volume_density_prior_non_watertight"
        cal_lbl = "unmeasured_non_watertight_prior"
    else:
        return {
            "mass_kg": None,
            "mass_source": "degenerate_zero_volume_mesh",
            "calibration_status": "unmeasured",
            "watertight": False,
            "volume_m3": 0.0,
        }

    raw_mass = float(vol * rho)
    mass_out = raw_mass
    if mass_clamp_kg is not None:
        lo, hi = float(mass_clamp_kg[0]), float(mass_clamp_kg[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
            raise ValueError(f"Invalid mass_clamp_kg={mass_clamp_kg!r}")
        mass_out = float(np.clip(raw_mass, lo, hi))
    return {
        "mass_kg": mass_out,
        "unclipped_mass_kg": raw_mass,
        "density_kg_m3": rho,
        "mass_source": source_lbl,
        "calibration_status": cal_lbl,
        "watertight": geom["watertight"],
        "volume_m3": vol,
    }


def compute_pair_surface_proximity(
    verts_parent: np.ndarray,
    faces_parent: np.ndarray,
    verts_child: np.ndarray,
    faces_child: np.ndarray,
    T_parent_child_seq: np.ndarray,
    *,
    n_samples: int = 512,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute exact minimum mesh surface separation ``d_surf(t)`` across all frames in parent frame."""
    pts_p = _sample_surface_points(verts_parent, faces_parent, n_points=n_samples, seed=seed)
    pts_c = _sample_surface_points(verts_child, faces_child, n_points=n_samples, seed=seed + 1)
    tree_p = cKDTree(pts_p)

    rel = np.asarray(T_parent_child_seq, dtype=np.float64)
    n_t = int(rel.shape[0])
    d_min_t = np.empty(n_t, dtype=np.float64)
    for ti in range(n_t):
        r_pc = rel[ti, :3, :3]
        t_pc = rel[ti, :3, 3]
        pts_c_in_p = pts_c @ r_pc.T + t_pc[None, :]
        dists, _ = tree_p.query(pts_c_in_p, k=1)
        d_min_t[ti] = float(np.min(dists))

    return {
        "d_surf_min_m": float(np.min(d_min_t)),
        "d_surf_median_m": float(np.median(d_min_t)),
        "d_surf_p99_m": float(np.quantile(d_min_t, 0.99)),
        "d_surf_max_m": float(np.max(d_min_t)),
        "n_frames_evaluated": n_t,
        "n_surface_samples": int(len(pts_p)),
    }


def compute_axis_aabb_distance_m(
    axis_point: Sequence[float] | np.ndarray,
    axis_dir: Sequence[float] | np.ndarray,
    bbox_min: Sequence[float] | np.ndarray,
    bbox_max: Sequence[float] | np.ndarray,
) -> float:
    """Exact minimum Euclidean distance from infinite line ``p0 + s * u`` to AABB ``[lo, hi]``."""
    p0 = np.asarray(axis_point, dtype=np.float64).reshape(3)
    u = np.asarray(axis_dir, dtype=np.float64).reshape(3)
    un = float(np.linalg.norm(u))
    if not math.isfinite(un) or un < 1e-12:
        raise ValueError(f"Degenerate axis direction: {axis_dir!r}")
    u = u / un
    lo = np.asarray(bbox_min, dtype=np.float64).reshape(3)
    hi = np.asarray(bbox_max, dtype=np.float64).reshape(3)

    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )
    proj = (corners - p0[None, :]) @ u
    s_lo = float(np.min(proj)) - 0.5
    s_hi = float(np.max(proj)) + 0.5

    def _dist_sq(s: float) -> float:
        pt = p0 + float(s) * u
        clamped = np.clip(pt, lo, hi)
        diff = pt - clamped
        return float(np.dot(diff, diff))

    res = minimize_scalar(_dist_sq, bounds=(s_lo, s_hi), method="bounded")
    best_sq = min(_dist_sq(float(res.x)), *(_dist_sq(float(s)) for s in proj))
    return float(math.sqrt(max(0.0, best_sq)))


def _aabb_overlap_with_margin(
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
    margin_m: float,
) -> bool:
    return bool(np.all(hi_a + margin_m >= lo_b) and np.all(hi_b + margin_m >= lo_a))


def _orthonormal_perp_axes(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(axis, dtype=np.float64).reshape(3)
    u = u / max(float(np.linalg.norm(u)), 1e-15)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, u)) * u
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-15)
    e2 = np.cross(u, e1)
    return e1, e2


def _evaluate_dual_residual_gate(
    kind: str,
    rep: Mapping[str, Any],
    cfg: AutoMechanismDiscoveryConfig,
) -> tuple[bool, bool, bool, bool, dict[str, Any], list[str], list[str]]:
    """SSOT Gate-2 dual residual & excitation evaluation shared by strided and full-res passes."""
    travel = float(rep["travel_span"])
    inlier_frac = float(rep.get("inlier_fraction", 0.0))
    rms_pos = float(rep["rms_pos_err_m"])
    p99_pos = float(rep["p99_pos_err_m"])
    max_pos = float(rep["max_pos_err_m"])
    rms_rot = float(rep["rms_rot_err_rad"])
    p99_rot = float(rep["p99_rot_err_rad"])
    max_rot = float(rep["max_rot_err_rad"])
    mult = float(cfg.ambiguous_residual_multiplier)

    if kind == "hinge":
        err_ratio = max_rot / max(travel, 1e-9)
        exc_high = travel >= cfg.min_hinge_rad
        exc_ambig = (not exc_high) and (travel >= cfg.ambiguous_min_hinge_rad)
        res_high = (
            rms_pos <= cfg.max_hinge_rms_pos_m
            and p99_pos <= cfg.max_hinge_p99_pos_m
            and max_pos <= cfg.max_hinge_max_pos_m
            and rms_rot <= cfg.max_hinge_rms_rot_rad
            and p99_rot <= cfg.max_hinge_p99_rot_rad
            and max_rot <= cfg.max_hinge_max_rot_rad
            and err_ratio <= cfg.max_hinge_rot_err_to_travel
            and inlier_frac >= cfg.min_inlier_fraction
        )
        res_ambig = (not res_high) and (
            rms_pos <= cfg.max_hinge_rms_pos_m * mult
            and p99_pos <= cfg.max_hinge_p99_pos_m * mult
            and max_pos <= cfg.max_hinge_max_pos_m * mult
            and rms_rot <= cfg.max_hinge_rms_rot_rad * mult
            and p99_rot <= cfg.max_hinge_p99_rot_rad * mult
            and max_rot <= cfg.max_hinge_max_rot_rad * mult
            and err_ratio <= cfg.ambiguous_max_err_to_travel
            and inlier_frac >= max(0.65, cfg.min_inlier_fraction - 0.15)
        )
    else:
        # Symmetric with hinge: use max_pos / travel (never letting brief detachment spikes pass).
        err_ratio = max_pos / max(travel, 1e-9)
        exc_high = travel >= cfg.min_slide_m
        exc_ambig = (not exc_high) and (travel >= cfg.ambiguous_min_slide_m)
        res_high = (
            rms_pos <= cfg.max_slide_rms_pos_m
            and p99_pos <= cfg.max_slide_p99_pos_m
            and max_pos <= cfg.max_slide_max_pos_m
            and rms_rot <= cfg.max_slide_rms_rot_rad
            and p99_rot <= cfg.max_slide_p99_rot_rad
            and max_rot <= cfg.max_slide_max_rot_rad
            and err_ratio <= cfg.max_slide_pos_err_to_travel
            and inlier_frac >= cfg.min_inlier_fraction
        )
        res_ambig = (not res_high) and (
            rms_pos <= cfg.max_slide_rms_pos_m * mult
            and p99_pos <= cfg.max_slide_p99_pos_m * mult
            and max_pos <= cfg.max_slide_max_pos_m * mult
            and rms_rot <= cfg.max_slide_rms_rot_rad * mult
            and p99_rot <= cfg.max_slide_p99_rot_rad * mult
            and max_rot <= cfg.max_slide_max_rot_rad * mult
            and err_ratio <= cfg.ambiguous_max_err_to_travel
            and inlier_frac >= max(0.65, cfg.min_inlier_fraction - 0.15)
        )

    gate_doc = {
        "passed_high_conf": bool(res_high and exc_high),
        "in_ambiguous_band": bool((res_high or res_ambig) and (exc_high or exc_ambig) and not (res_high and exc_high)),
        "travel_span": travel,
        "err_to_travel_ratio": float(err_ratio),
        "inlier_fraction": inlier_frac,
        "rms_pos_err_m": rms_pos,
        "p99_pos_err_m": p99_pos,
        "max_pos_err_m": max_pos,
        "rms_rot_err_rad": rms_rot,
        "p99_rot_err_rad": p99_rot,
        "max_rot_err_rad": max_rot,
    }
    rej: list[str] = []
    amb: list[str] = []
    if not (res_high or res_ambig):
        rej.append(
            f"gate2_residual_exceeded(rms_pos={rms_pos:.4f}m,p99_pos={p99_pos:.4f}m,"
            f"max_pos={max_pos:.4f}m,max_rot={max_rot:.4f}rad,err_ratio={err_ratio:.3f})"
        )
    elif not res_high:
        amb.append(
            f"gate2_residual_borderline(rms_pos={rms_pos:.4f}m,max_pos={max_pos:.4f}m,err_ratio={err_ratio:.3f})"
        )
    if not (exc_high or exc_ambig):
        rej.append(f"gate2_travel_below_floor(travel={travel:.4f})")
    elif not exc_high:
        amb.append(f"gate2_small_travel_gray_zone(travel={travel:.4f})")
    return res_high, res_ambig, exc_high, exc_ambig, gate_doc, rej, amb


def _worst_full_res_frame_indices(
    rel_full: np.ndarray,
    fit_full: Mapping[str, Any],
    *,
    top_k: int = 16,
) -> np.ndarray:
    """Identify the highest-residual and extreme-travel frames across the full-resolution timeline."""
    n = len(rel_full)
    q = np.asarray(fit_full["q_ref"], dtype=np.float64)
    t0 = np.asarray(fit_full["T_parent_child_zero"], dtype=np.float64)
    ax = np.asarray(fit_full["axis_parent"], dtype=np.float64)
    if str(fit_full["joint_type"]) == "hinge":
        piv = np.asarray(fit_full["pivot_parent_m"], dtype=np.float64)
        r_del = Rotation.from_rotvec(q[:, None] * ax[None, :]).as_matrix()
        pred_pos = piv[None, :] + np.einsum("tij,j->ti", r_del, t0[:3, 3] - piv)
        pred_rot = np.einsum("tij,jk->tik", r_del, t0[:3, :3])
    else:
        pred_pos = t0[:3, 3][None, :] + q[:, None] * ax[None, :]
        pred_rot = np.broadcast_to(t0[:3, :3], (n, 3, 3))
    pos_err = np.linalg.norm(rel_full[:, :3, 3] - pred_pos, axis=1)
    rot_rel = np.einsum("tji,tjk->tik", pred_rot, rel_full[:, :3, :3])
    rot_err = np.linalg.norm(Rotation.from_matrix(rot_rel).as_rotvec(), axis=1)
    score = pos_err / DEFAULT_SE3_POS_SCALE_M + rot_err / DEFAULT_SE3_ROT_SCALE_RAD
    k = min(n, max(1, int(top_k)))
    top_idx = np.argpartition(score, -k)[-k:]
    idx_set = set(int(x) for x in top_idx.tolist())
    idx_set.update([0, n - 1, int(np.argmin(q)), int(np.argmax(q))])
    return np.asarray(sorted(idx_set), dtype=int)


def _world_motion_amplitude(poses: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(poses, dtype=np.float64)
    if len(arr) < 2:
        return 0.0, 0.0
    fin = np.all(np.isfinite(arr), axis=(1, 2))
    if int(np.sum(fin)) < 2:
        return 0.0, 0.0
    arr = arr[fin]
    dpos = float(np.max(np.linalg.norm(arr[:, :3, 3] - arr[0, :3, 3], axis=1)))
    r_rel = np.einsum("tij,jk->tik", arr[:, :3, :3], arr[0, :3, :3].T)
    drot = float(np.max(np.linalg.norm(Rotation.from_matrix(r_rel).as_rotvec(), axis=1)))
    return dpos, drot


def discover_articulated_mechanisms(
    poses_by_obj: Mapping[str, np.ndarray],
    *,
    meshes_by_obj: Mapping[str, Any] | None = None,
    explicit_masses_kg: Mapping[str, float] | None = None,
    density_kg_m3: float | None = None,
    mass_clamp_kg: tuple[float, float] | Sequence[float] | None = None,
    fallback_mass_kg: float | None = None,
    config: AutoMechanismDiscoveryConfig | None = None,
    sample_stride: int | None = None,
    timestamps: np.ndarray | None = None,
    contact: np.ndarray | None = None,
    hand_keypoints_21: np.ndarray | None = None,
    object_valid: np.ndarray | None = None,
    object_order: Sequence[str] | None = None,
    observability_audit: Mapping[str, Any] | None = None,
    observability_config: TrackObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Deterministically discover 1-DoF articulated parent-child pairs with white-box audit.

    Returns an ``AUTO_MECHANISM_REPORT.json``-compliant dictionary containing:
    - ``evaluated_pairs``: full quantitative evidence & verdict for every pair;
    - ``accepted_high_conf``: winning tree-unique ``HIGH_CONF`` pairs (refitted at full resolution);
    - ``ambiguous_pairs``: pairs passing spatial proximity/locality in the gray zone;
    - ``rejected_pairs``: pairs rejected by one or more explicit first-principles gates;
    - ``mechanism_spec``: blind-safe ``pass1.articulated_mechanisms.v1`` contract ready for Pass-1.
    """
    cfg = config if config is not None else AutoMechanismDiscoveryConfig()
    obs_cfg = observability_config if observability_config is not None else TrackObservabilityConfig()
    oids = sorted(str(k) for k in poses_by_obj.keys())
    if len(oids) < 2:
        col_order_single = [str(x) for x in object_order] if object_order is not None else list(oids)
        n_single = min(int(np.asarray(poses_by_obj[oid]).shape[0]) for oid in oids) if oids else 0
        if observability_audit is None:
            obs_single = audit_track_observability(
                col_order_single,
                {oid: np.asarray(poses_by_obj[oid], dtype=np.float64)[:n_single] for oid in col_order_single if oid in poses_by_obj},
                object_valid=object_valid[:n_single] if object_valid is not None else None,
                timestamps=timestamps[:n_single] if timestamps is not None else None,
                config=obs_cfg,
            )
        else:
            obs_single = observability_audit
        return {
            "schema": AUTO_MECHANISM_REPORT_SCHEMA,
            "config": cfg.to_dict(),
            "object_ids": oids,
            "sample_stride": 1,
            "n_frames_total": int(n_single),
            "n_frames_sampled": int(n_single),
            "track_observability": serialize_observability_audit(obs_single),
            "counts": {
                "evaluated": 0,
                "high_conf": 0,
                "ambiguous": 0,
                "rejected": 0,
            },
            "evaluated_pairs": [],
            "accepted_high_conf": [],
            "ambiguous_pairs": [],
            "rejected_pairs": [],
            "mechanism_spec": {
                "schema": ARTICULATED_MECHANISMS_SCHEMA,
                "articulated_mechanisms": [],
            },
        }

    # Normalize poses & compute evaluation stride
    full_poses: dict[str, np.ndarray] = {
        oid: np.asarray(poses_by_obj[oid], dtype=np.float64) for oid in oids
    }
    n_frames = min(int(arr.shape[0]) for arr in full_poses.values())
    if sample_stride is None:
        stride = max(1, int(math.ceil(n_frames / float(max(16, cfg.target_eval_frames)))))
    else:
        stride = max(1, int(sample_stride))

    # Preserve caller's object column order when mapping explicit contact array columns
    col_order = [str(x) for x in object_order] if object_order is not None else list(oids)
    if observability_audit is None:
        obs_audit = audit_track_observability(
            col_order,
            {oid: full_poses[oid][:n_frames] for oid in col_order if oid in full_poses},
            object_valid=object_valid[:n_frames] if object_valid is not None else None,
            timestamps=timestamps[:n_frames] if timestamps is not None else None,
            config=obs_cfg,
        )
    else:
        obs_audit = observability_audit

    # Build deterministic sample index set that ALWAYS includes first and last frame
    sample_idx = np.arange(0, n_frames, stride, dtype=int)
    if sample_idx[-1] != n_frames - 1:
        sample_idx = np.append(sample_idx, n_frames - 1)

    parsed_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mesh_geom_info: dict[str, dict[str, Any]] = {}
    surface_samples_by_obj: dict[str, np.ndarray] = {}
    if meshes_by_obj is not None:
        for oid in oids:
            if oid in meshes_by_obj and meshes_by_obj[oid] is not None:
                v, f = _normalize_mesh_entry(meshes_by_obj[oid])
                parsed_meshes[oid] = (v, f)
                mesh_geom_info[oid] = inspect_mesh_watertight_volume(v, f)
                surface_samples_by_obj[oid] = _sample_surface_points(
                    v, f, n_points=cfg.surface_sample_points, seed=cfg.surface_sample_seed
                )

    def _obs_sample_indices(obs_mask: np.ndarray) -> np.ndarray:
        obs_all = np.flatnonzero(obs_mask)
        if len(obs_all) == 0:
            return np.zeros(0, dtype=int)
        st = max(1, int(math.ceil(len(obs_all) / float(max(16, cfg.target_eval_frames))))) if sample_stride is None else stride
        picked = obs_all[::st]
        if picked[-1] != obs_all[-1]:
            picked = np.append(picked, obs_all[-1])
        return picked

    masks_map = obs_audit.get("_masks_by_obj") or {}
    motion_mag: dict[str, tuple[float, float]] = {}
    for oid in oids:
        om = masks_map.get(oid, {}).get("base_observable")
        oid_idx = _obs_sample_indices(np.asarray(om[:n_frames], dtype=bool)) if om is not None else sample_idx
        if len(oid_idx) < 2:
            # Never fall back to unfiltered raw poses (which may contain NaN/Inf)
            motion_mag[oid] = (0.0, 0.0)
        else:
            motion_mag[oid] = _world_motion_amplitude(full_poses[oid][oid_idx])

    evaluated_pairs: list[dict[str, Any]] = []
    high_conf_candidates: list[dict[str, Any]] = []
    ambiguous_pairs: list[dict[str, Any]] = []
    rejected_pairs: list[dict[str, Any]] = []

    for i in range(len(oids)):
        for j in range(i + 1, len(oids)):
            a, b = oids[i], oids[j]
            score_a = motion_mag[a][0] / float(cfg.pos_scale_m) + motion_mag[a][1] / float(cfg.rot_scale_rad)
            score_b = motion_mag[b][0] / float(cfg.pos_scale_m) + motion_mag[b][1] / float(cfg.rot_scale_rad)
            parent_id, child_id = (a, b) if score_a <= score_b else (b, a)

            child_com = (
                np.mean(parsed_meshes[child_id][0], axis=0) if child_id in parsed_meshes else None
            )
            pair_obs_info = audit_pair_causal_observability(
                parent_id=parent_id,
                child_id=child_id,
                object_ids=col_order,
                poses_by_obj=full_poses,
                observability_audit=obs_audit,
                child_com_local=child_com,
                surface_pts_by_obj=surface_samples_by_obj or None,
                contact=contact[:n_frames] if contact is not None else None,
                hand_keypoints_21=hand_keypoints_21[:n_frames] if hand_keypoints_21 is not None else None,
                timestamps=timestamps[:n_frames] if timestamps is not None else None,
                config=obs_cfg,
            )
            pair_obs_mask = pair_obs_info["_pair_observable_mask"]
            pair_sample_idx = _obs_sample_indices(pair_obs_mask)

            pair_rec: dict[str, Any] = {
                "parent_id": parent_id,
                "child_id": child_id,
                "parent_world_motion": {
                    "max_pos_m": round(motion_mag[parent_id][0], 6),
                    "max_rot_rad": round(motion_mag[parent_id][1], 6),
                },
                "child_world_motion": {
                    "max_pos_m": round(motion_mag[child_id][0], 6),
                    "max_rot_rad": round(motion_mag[child_id][1], 6),
                },
                "gates": {
                    "observability": {k: v for k, v in pair_obs_info.items() if not str(k).startswith("_")},
                },
                "reject_reasons": [],
                "ambiguous_reasons": [],
            }

            if len(pair_sample_idx) < 3:
                pair_rec["verdict"] = "REJECT"
                pair_rec["reject_reasons"].append(
                    f"insufficient_observable_frames(n={len(pair_sample_idx)})"
                )
                evaluated_pairs.append(pair_rec)
                rejected_pairs.append(pair_rec)
                continue

            if not pair_obs_info["meets_min_observable_fraction"]:
                pair_rec["ambiguous_reasons"].append(
                    f"gate4_insufficient_observable_coverage({pair_obs_info['pair_observable_fraction']:.3f}<{obs_cfg.min_observable_fraction:.2f})"
                )

            p_sub = full_poses[parent_id][pair_sample_idx]
            c_sub = full_poses[child_id][pair_sample_idx]
            rel_sub = compute_relative_trajectory(p_sub, c_sub)

            # Run 1-DoF classifier strictly on observable frames down to ambiguous excitation floor.
            fit_res = classify_and_fit_mechanism(
                p_sub,
                c_sub,
                min_hinge_rad=cfg.ambiguous_min_hinge_rad,
                min_slide_m=cfg.ambiguous_min_slide_m,
                consensus_angle_rad=cfg.consensus_angle_rad,
                pos_scale_m=cfg.pos_scale_m,
                rot_scale_rad=cfg.rot_scale_rad,
            )
            if fit_res.get("status") != "fitted":
                pair_rec["verdict"] = "REJECT"
                pair_rec["reject_reasons"].append("insufficient_relative_1dof_motion")
                pair_rec["fit_errors"] = dict(fit_res.get("errors") or {})
                evaluated_pairs.append(pair_rec)
                rejected_pairs.append(pair_rec)
                continue

            fit = fit_res["fit"]
            rep = fit["fit_report"]
            kind = str(fit["joint_type"])
            travel = float(rep["travel_span"])
            pair_rec["joint_type"] = kind
            pair_rec["fit_report_strided"] = dict(rep)
            pair_rec["_pair_obs_mask"] = pair_obs_mask

            # Gate 1: Full-timeline mesh surface proximity
            has_meshes = (parent_id in parsed_meshes) and (child_id in parsed_meshes)
            if has_meshes:
                vp, fp = parsed_meshes[parent_id]
                vc, fc = parsed_meshes[child_id]
                surf = compute_pair_surface_proximity(
                    vp,
                    fp,
                    vc,
                    fc,
                    rel_sub,
                    n_samples=cfg.surface_sample_points,
                    seed=cfg.surface_sample_seed,
                )
                g1_high = (
                    surf["d_surf_p99_m"] <= cfg.max_surface_gap_p99_m
                    and surf["d_surf_max_m"] <= cfg.max_surface_gap_hard_m
                )
                g1_ambig = (not g1_high) and (surf["d_surf_p99_m"] <= cfg.ambiguous_surface_gap_p99_m)
                pair_rec["gates"]["surface_proximity"] = {
                    "measured": True,
                    "passed_high_conf": bool(g1_high),
                    "in_ambiguous_band": bool(g1_ambig),
                    **surf,
                }
                if not g1_high and not g1_ambig:
                    pair_rec["reject_reasons"].append(
                        f"gate1_surface_detached(d_surf_p99={surf['d_surf_p99_m']:.4f}m,d_surf_max={surf['d_surf_max_m']:.4f}m)"
                    )
                elif g1_ambig:
                    pair_rec["ambiguous_reasons"].append(
                        f"gate1_surface_gap_borderline(d_surf_p99={surf['d_surf_p99_m']:.4f}m)"
                    )
            else:
                g1_high = not cfg.require_mesh_for_high_conf
                g1_ambig = cfg.require_mesh_for_high_conf
                pair_rec["gates"]["surface_proximity"] = {
                    "measured": False,
                    "calibration_status": "unmeasured_no_meshes_provided",
                    "passed_high_conf": bool(g1_high),
                    "in_ambiguous_band": bool(g1_ambig),
                }
                if cfg.require_mesh_for_high_conf:
                    pair_rec["ambiguous_reasons"].append("gate1_surface_proximity_unmeasured_without_meshes")

            # Gate 2: Dual residual (RMS + P99 + MAX + dimensionless error/travel + inlier fraction + excitation)
            res_high, res_ambig, exc_high, exc_ambig, g2_doc, g2_rej, g2_amb = _evaluate_dual_residual_gate(
                kind, rep, cfg
            )
            rms_pos = float(g2_doc["rms_pos_err_m"])
            rms_rot = float(g2_doc["rms_rot_err_rad"])
            pair_rec["gates"]["dual_residual"] = g2_doc
            pair_rec["reject_reasons"].extend(g2_rej)
            pair_rec["ambiguous_reasons"].extend(g2_amb)

            # Gate 3: Axis / rail locality to parent & child mesh AABBs
            if has_meshes:
                p_lo = np.asarray(mesh_geom_info[parent_id]["bbox_min_m"], dtype=np.float64)
                p_hi = np.asarray(mesh_geom_info[parent_id]["bbox_max_m"], dtype=np.float64)
                c_lo = np.asarray(mesh_geom_info[child_id]["bbox_min_m"], dtype=np.float64)
                c_hi = np.asarray(mesh_geom_info[child_id]["bbox_max_m"], dtype=np.float64)
                if kind == "hinge":
                    d_ax_p = compute_axis_aabb_distance_m(fit["pivot_parent_m"], fit["axis_parent"], p_lo, p_hi)
                    d_ax_c = compute_axis_aabb_distance_m(fit["pivot_child_m"], fit["axis_child"], c_lo, c_hi)
                    d_ax_max = max(d_ax_p, d_ax_c)
                    g3_high = d_ax_max <= cfg.max_axis_aabb_dist_m
                    g3_ambig = (not g3_high) and (d_ax_max <= cfg.ambiguous_axis_aabb_dist_m)
                    pair_rec["gates"]["axis_locality"] = {
                        "measured": True,
                        "passed_high_conf": bool(g3_high),
                        "in_ambiguous_band": bool(g3_ambig),
                        "d_axis_parent_aabb_m": float(d_ax_p),
                        "d_axis_child_aabb_m": float(d_ax_c),
                        "d_axis_max_m": float(d_ax_max),
                    }
                    if not g3_high and not g3_ambig:
                        pair_rec["reject_reasons"].append(
                            f"gate3_hinge_axis_outside_aabb(d_parent={d_ax_p:.4f}m,d_child={d_ax_c:.4f}m)"
                        )
                    elif g3_ambig:
                        pair_rec["ambiguous_reasons"].append(
                            f"gate3_hinge_axis_borderline(d_max={d_ax_max:.4f}m)"
                        )
                else:
                    # Slide rail containment: require BOTH expanded 3D AABB coupling AND unexpanded
                    # perpendicular 2D cross-section overlap orthogonal to the slide axis so side-by-side
                    # tabletop objects sliding past each other are rejected rather than welded.
                    p_corners = np.array(
                        [[x, y, z] for x in (p_lo[0], p_hi[0]) for y in (p_lo[1], p_hi[1]) for z in (p_lo[2], p_hi[2])],
                        dtype=np.float64,
                    )
                    c_corners = np.array(
                        [[x, y, z] for x in (c_lo[0], c_hi[0]) for y in (c_lo[1], c_hi[1]) for z in (c_lo[2], c_hi[2])],
                        dtype=np.float64,
                    )
                    e1, e2 = _orthonormal_perp_axes(fit["axis_parent"])
                    p_e1 = p_corners @ e1
                    p_e2 = p_corners @ e2
                    p_e1_lo, p_e1_hi = float(p_e1.min()), float(p_e1.max())
                    p_e2_lo, p_e2_hi = float(p_e2.min()), float(p_e2.max())

                    all_overlap = True
                    min_perp_ov = float("inf")
                    for ti in range(len(rel_sub)):
                        c_in_p = c_corners @ rel_sub[ti, :3, :3].T + rel_sub[ti, None, :3, 3]
                        if not _aabb_overlap_with_margin(
                            p_lo, p_hi, c_in_p.min(axis=0), c_in_p.max(axis=0), cfg.slide_aabb_overlap_margin_m
                        ):
                            all_overlap = False
                        c_e1 = c_in_p @ e1
                        c_e2 = c_in_p @ e2
                        ov1 = min(p_e1_hi, float(c_e1.max())) - max(p_e1_lo, float(c_e1.min()))
                        ov2 = min(p_e2_hi, float(c_e2.max())) - max(p_e2_lo, float(c_e2.min()))
                        min_perp_ov = min(min_perp_ov, ov1, ov2)

                    perp_nested = min_perp_ov > float(cfg.slide_flush_perp_tol_m)
                    perp_flush = (not perp_nested) and (min_perp_ov >= -float(cfg.slide_flush_perp_tol_m))
                    g3_high = bool(all_overlap and perp_nested)
                    g3_ambig = bool(all_overlap and perp_flush)
                    pair_rec["gates"]["axis_locality"] = {
                        "measured": True,
                        "passed_high_conf": g3_high,
                        "in_ambiguous_band": g3_ambig,
                        "slide_all_frames_aabb_coupled": bool(all_overlap),
                        "min_perp_overlap_m": float(min_perp_ov),
                    }
                    if not all_overlap:
                        pair_rec["reject_reasons"].append("gate3_slide_child_escapes_parent_envelope")
                    elif not perp_nested and not perp_flush:
                        pair_rec["reject_reasons"].append(
                            f"gate3_slide_no_perpendicular_containment(min_perp_overlap={min_perp_ov:.4f}m)"
                        )
                    elif perp_flush:
                        pair_rec["ambiguous_reasons"].append(
                            f"gate3_slide_flush_surface_no_nesting(min_perp_overlap={min_perp_ov:.4f}m)"
                        )
            else:
                g3_high = not cfg.require_mesh_for_high_conf
                g3_ambig = cfg.require_mesh_for_high_conf
                pair_rec["gates"]["axis_locality"] = {
                    "measured": False,
                    "calibration_status": "unmeasured_no_meshes_provided",
                    "passed_high_conf": bool(g3_high),
                    "in_ambiguous_band": bool(g3_ambig),
                }

            # Gate 4: Child mass provenance (never rejects purely for missing density, but reports honestly)
            exp_mass = None if explicit_masses_kg is None else explicit_masses_kg.get(child_id)
            if child_id in parsed_meshes:
                vc, fc = parsed_meshes[child_id]
                mass_info = estimate_part_mass_kg(
                    vc,
                    fc,
                    explicit_mass_kg=exp_mass,
                    density_kg_m3=density_kg_m3,
                    mass_clamp_kg=mass_clamp_kg,
                    fallback_mass_kg=fallback_mass_kg,
                )
            elif exp_mass is not None:
                mass_info = {
                    "mass_kg": float(exp_mass),
                    "mass_source": "explicit_declared",
                    "calibration_status": "declared",
                    "watertight": None,
                    "volume_m3": None,
                }
            elif fallback_mass_kg is not None:
                mass_info = {
                    "mass_kg": float(fallback_mass_kg),
                    "mass_source": "deployment_default_mass_prior",
                    "calibration_status": "unmeasured_nominal_prior",
                    "watertight": None,
                    "volume_m3": None,
                }
            else:
                mass_info = {
                    "mass_kg": None,
                    "mass_source": "unprovided",
                    "calibration_status": "unmeasured",
                    "watertight": None,
                    "volume_m3": None,
                }
            pair_rec["gates"]["mass_provenance"] = mass_info

            # Combine gates -> Verdict
            if pair_rec["reject_reasons"]:
                pair_rec["verdict"] = "REJECT"
                evaluated_pairs.append(pair_rec)
                rejected_pairs.append(pair_rec)
            elif not pair_rec["ambiguous_reasons"] and g1_high and res_high and exc_high and g3_high:
                pair_rec["verdict"] = "HIGH_CONF"
                # Compute physical ranking key for tree-uniqueness conflict resolution
                prox_term = (
                    float(pair_rec["gates"]["surface_proximity"].get("d_surf_p99_m", 0.0))
                    + float(pair_rec["gates"]["axis_locality"].get("d_axis_max_m", 0.0))
                )
                t0 = np.asarray(fit["T_parent_child_zero"], dtype=np.float64)
                if kind == "hinge":
                    piv_p = t0[:3, :3] @ np.asarray(fit["pivot_child_m"], dtype=np.float64) + t0[:3, 3]
                    lever_m = float(np.linalg.norm(piv_p))
                else:
                    lever_m = float(np.linalg.norm(t0[:3, 3]))
                err_m = rms_pos + lever_m * rms_rot
                pair_rec["_rank_key"] = (prox_term, err_m, rms_rot, parent_id, child_id)
                pair_rec["_fit_strided"] = fit
                high_conf_candidates.append(pair_rec)
                evaluated_pairs.append(pair_rec)
            else:
                pair_rec["verdict"] = "AMBIGUOUS"
                evaluated_pairs.append(pair_rec)
                ambiguous_pairs.append(pair_rec)

    # Certify candidates strictly in rank order: ONLY a candidate that passes full-resolution refit,
    # full-resolution Gate 1/2, AND Gate-4 causal excitation may claim a child/parent tree slot.
    # Failed candidates demote themselves without ever blocking or superseding a valid lower-ranked pair.
    accepted_by_child: dict[str, dict[str, Any]] = {}
    accepted_high_conf: list[dict[str, Any]] = []
    chosen_parents: set[str] = set()
    chosen_children: set[str] = set()
    mechanism_spec_items: list[dict[str, Any]] = []

    for cand in sorted(high_conf_candidates, key=lambda r: r["_rank_key"]):
        pid, cid = cand["parent_id"], cand["child_id"]
        kind = cand["joint_type"]
        if cid in accepted_by_child:
            cand["verdict"] = "REJECT"
            cand["reject_reasons"].append(
                f"tree_uniqueness_superseded_by_parent({accepted_by_child[cid]['parent_id']})"
            )
            rejected_pairs.append(cand)
            continue
        if pid in chosen_children or cid in chosen_parents:
            cand["verdict"] = "AMBIGUOUS"
            cand["ambiguous_reasons"].append(f"multi_level_chain_conflict({pid}->{cid})")
            ambiguous_pairs.append(cand)
            continue

        cand_obs_mask = np.asarray(cand.get("_pair_obs_mask"), dtype=bool)
        obs_idx = np.flatnonzero(cand_obs_mask)
        need_full_refit = (stride > 1) or (len(obs_idx) < n_frames)
        if need_full_refit:
            full_fit_res = classify_and_fit_mechanism(
                full_poses[pid][obs_idx],
                full_poses[cid][obs_idx],
                min_hinge_rad=cfg.ambiguous_min_hinge_rad,
                min_slide_m=cfg.ambiguous_min_slide_m,
                consensus_angle_rad=cfg.consensus_angle_rad,
                pos_scale_m=cfg.pos_scale_m,
                rot_scale_rad=cfg.rot_scale_rad,
            )
            if full_fit_res.get("status") != "fitted" or full_fit_res["fit"]["joint_type"] != kind:
                cand["verdict"] = "AMBIGUOUS"
                cand["ambiguous_reasons"].append("full_resolution_refit_kind_mismatch")
                ambiguous_pairs.append(cand)
                continue
            fit_full = full_fit_res["fit"]

            # Re-verify Gate 2 on full-resolution residuals AND Gate 1 on worst full-res outlier frames
            # so brief mid-stride detachment spikes can never slip into HIGH_CONF.
            f_res_high, f_res_ambig, f_exc_high, f_exc_ambig, f_g2_doc, f_g2_rej, f_g2_amb = (
                _evaluate_dual_residual_gate(kind, fit_full["fit_report"], cfg)
            )
            cand["gates"]["dual_residual_full"] = f_g2_doc
            full_rej: list[str] = [f"full_res_{r}" for r in f_g2_rej]
            full_amb: list[str] = [f"full_res_{a}" for a in f_g2_amb]

            if (pid in parsed_meshes) and (cid in parsed_meshes):
                rel_full = compute_relative_trajectory(full_poses[pid][obs_idx], full_poses[cid][obs_idx])
                worst_idx = _worst_full_res_frame_indices(rel_full, fit_full, top_k=16)
                vp, fp = parsed_meshes[pid]
                vc, fc = parsed_meshes[cid]
                surf_worst = compute_pair_surface_proximity(
                    vp,
                    fp,
                    vc,
                    fc,
                    rel_full[worst_idx],
                    n_samples=cfg.surface_sample_points,
                    seed=cfg.surface_sample_seed,
                )
                cand["gates"]["surface_proximity_full_outliers"] = surf_worst
                if surf_worst["d_surf_max_m"] > cfg.max_surface_gap_hard_m:
                    full_rej.append(
                        f"full_res_gate1_surface_detached(d_surf_max={surf_worst['d_surf_max_m']:.4f}m)"
                    )
                elif surf_worst["d_surf_p99_m"] > cfg.max_surface_gap_p99_m:
                    if surf_worst["d_surf_p99_m"] <= cfg.ambiguous_surface_gap_p99_m:
                        full_amb.append(
                            f"full_res_gate1_surface_borderline(d_surf_p99={surf_worst['d_surf_p99_m']:.4f}m)"
                        )
                    else:
                        full_rej.append(
                            f"full_res_gate1_surface_detached(d_surf_p99={surf_worst['d_surf_p99_m']:.4f}m)"
                        )

            if full_rej:
                cand["verdict"] = "REJECT"
                cand["fit_report_full"] = dict(fit_full["fit_report"])
                cand["reject_reasons"].extend(full_rej)
                rejected_pairs.append(cand)
                continue
            if full_amb or not (f_res_high and f_exc_high):
                cand["verdict"] = "AMBIGUOUS"
                cand["fit_report_full"] = dict(fit_full["fit_report"])
                cand["ambiguous_reasons"].extend(full_amb or ["full_res_gate2_below_high_conf"])
                ambiguous_pairs.append(cand)
                continue
        else:
            fit_full = cand["_fit_strided"]

        # Gate 4 (Causal Excitation): verify at full frame rate that observable 1-DoF motion
        # reaching min_excitation is backed by an event-level Newtonian forcing witness.
        q_obs_full = np.asarray(fit_full["q_ref"], dtype=np.float64).reshape(-1)
        q_full_aligned = np.full(n_frames, np.nan, dtype=np.float64)
        q_full_aligned[obs_idx] = q_obs_full
        min_exc_val = float(cfg.min_hinge_rad) if kind == "hinge" else float(cfg.min_slide_m)
        causal_audit = audit_1dof_causal_excitation(
            q_all=q_full_aligned,
            joint_type=kind,
            min_excitation=min_exc_val,
            parent_id=pid,
            child_id=cid,
            object_ids=col_order,
            poses_by_obj=full_poses,
            pair_observable_mask=cand_obs_mask,
            surface_pts_by_obj=surface_samples_by_obj or None,
            contact=contact[:n_frames] if contact is not None else None,
            hand_keypoints_21=hand_keypoints_21[:n_frames] if hand_keypoints_21 is not None else None,
            timestamps=timestamps[:n_frames] if timestamps is not None else None,
            config=obs_cfg,
        )
        cand["gates"]["causal_excitation"] = causal_audit
        if not causal_audit.get("passed_high_conf", False):
            cand["verdict"] = "AMBIGUOUS"
            cand["fit_report_full"] = dict(fit_full["fit_report"])
            cand["ambiguous_reasons"].append(
                f"gate4_no_causal_excitation({causal_audit.get('reason') or 'unforced'})"
            )
            ambiguous_pairs.append(cand)
            continue

        # All gates passed! Now claim the tree slot and emit SSOT spec entry.
        accepted_by_child[cid] = cand
        chosen_parents.add(pid)
        chosen_children.add(cid)
        accepted_high_conf.append(cand)

        cand["fit_report_full"] = dict(fit_full["fit_report"])
        cand["observed_range"] = [float(fit_full["observed_range"][0]), float(fit_full["observed_range"][1])]
        cand["axis_child"] = np.asarray(fit_full["axis_child"], dtype=np.float64).tolist()
        cand["pivot_child_m"] = np.asarray(fit_full["pivot_child_m"], dtype=np.float64).tolist()
        cand["T_parent_child_zero"] = np.asarray(fit_full["T_parent_child_zero"], dtype=np.float64).tolist()
        cand["fit"] = fit_full

        mass_info = cand["gates"]["mass_provenance"]
        spec_entry: dict[str, Any] = {
            "parent_id": pid,
            "child_id": cid,
            "part_id": cid,
            "joint_type": kind,
            "stiffness": 0.0,
            "damping": 0.0,
            "exclude_parent_collision": True,
            "passive_dynamics_calibration": "unmeasured",
            "source_basis": f"layer_a_auto_mechanism_discovery({pid}->{cid}, {kind})",
            "mass_provenance": {
                "mass_source": mass_info["mass_source"],
                "calibration_status": mass_info["calibration_status"],
                "watertight": mass_info["watertight"],
            },
        }
        if len(obs_idx) < n_frames:
            spec_entry["fit_observable_frame_ranges"] = mask_to_inclusive_ranges(cand_obs_mask)
        if mass_info.get("mass_kg") is not None:
            spec_entry["mass_kg"] = float(mass_info["mass_kg"])
        mechanism_spec_items.append(spec_entry)

    accepted_final = list(accepted_high_conf)
    for rec in evaluated_pairs:
        rec.pop("_rank_key", None)
        rec.pop("_fit_strided", None)
        rec.pop("_pair_obs_mask", None)

    return {
        "schema": AUTO_MECHANISM_REPORT_SCHEMA,
        "config": cfg.to_dict(),
        "object_ids": oids,
        "sample_stride": int(stride),
        "n_frames_total": int(n_frames),
        "n_frames_sampled": int(len(sample_idx)),
        "track_observability": serialize_observability_audit(obs_audit),
        "counts": {
            "evaluated": int(len(evaluated_pairs)),
            "high_conf": int(len(accepted_final)),
            "ambiguous": int(len(ambiguous_pairs)),
            "rejected": int(len(rejected_pairs)),
        },
        "evaluated_pairs": [{k: v for k, v in r.items() if k != "fit"} for r in evaluated_pairs],
        "accepted_high_conf": accepted_final,
        "ambiguous_pairs": [{k: v for k, v in r.items() if k != "fit"} for r in ambiguous_pairs],
        "rejected_pairs": [{k: v for k, v in r.items() if k != "fit"} for r in rejected_pairs],
        "mechanism_spec": {
            "schema": ARTICULATED_MECHANISMS_SCHEMA,
            "articulated_mechanisms": mechanism_spec_items,
        },
    }


def verify_compiled_articulated_mechanisms(
    model: mujoco.MjModel,
    *,
    mechanism_records: Sequence[Mapping[str, Any]],
    q_ref_by_joint: Mapping[str, np.ndarray],
    T_parent_child_source_by_joint: Mapping[str, np.ndarray] | None = None,
    initial_data: mujoco.MjData | None = None,
    max_compile_pos_mismatch_m: float = 1e-4,
    max_compile_rot_mismatch_rad: float = 1e-4,
    run_mobility_check: bool = True,
    run_settle_check: bool = True,
    settle_duration_s: float = 1.0,
) -> dict[str, Any]:
    """Post-compile MuJoCo verification gate for all articulated mechanisms.

    Checks on private ``MjData`` (zero mutation to caller state):
    1. Compiled joint exists, is passive scalar hinge/slide, has zero actuator, and ``model.jnt_range``
       encloses ``observed_range``.
    2. Full-frame ``mj_kinematics`` sweep matches analytic 1-DoF kinematics to ``< 1e-4 m / rad`` and
       matches source GT ``T_parent_child`` within the recorded fit residuals (proving zero compilation
       angle-unit / frame / pivot error).
    3. Optional unhanded ``audit_passive_joint_mobility`` travel check.
    4. Optional ``settle_duration_s`` zero-force free-settle stability diagnostic.
    """
    if not mechanism_records:
        return {"passed": True, "mechanisms": [], "failures": []}

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    actuated_jids = {
        int(model.actuator_trnid[a, 0])
        for a in range(int(model.nu))
        if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)
    }

    for rec in mechanism_records:
        jname = str(rec["joint_name"])
        parent_id = str(rec["parent_id"])
        parent_body_name = str(rec.get("parent_body_name") or f"rgb_entity_{parent_id}")
        child_body_name = str(rec["body_name"])
        jtype = str(rec["joint_type"])
        obs_lo, obs_hi = float(rec["observed_range"][0]), float(rec["observed_range"][1])

        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname))
        p_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, parent_body_name))
        c_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, child_body_name))
        entry_failures: list[str] = []

        if jid < 0 or p_bid < 0 or c_bid < 0:
            entry_failures.append(
                f"missing_compiled_entities(jid={jid},p_bid={p_bid},c_bid={c_bid})"
            )
            row = {"joint_name": jname, "passed": False, "failures": entry_failures}
            results.append(row)
            failures.append(row)
            continue

        expected_code = int(mujoco.mjtJoint.mjJNT_HINGE if jtype == "hinge" else mujoco.mjtJoint.mjJNT_SLIDE)
        if int(model.jnt_type[jid]) != expected_code:
            entry_failures.append(f"joint_type_mismatch(expected={jtype})")
        if jid in actuated_jids:
            entry_failures.append("passive_joint_must_not_be_actuated")
        if int(model.body_parentid[c_bid]) != p_bid:
            entry_failures.append(f"body_parent_mismatch(expected={p_bid},actual={int(model.body_parentid[c_bid])})")

        if bool(model.jnt_limited[jid]):
            r_lo, r_hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            if obs_lo < r_lo - 1e-7 or obs_hi > r_hi + 1e-7:
                entry_failures.append(
                    f"observed_range_outside_compiled_jnt_range([{obs_lo:.5f},{obs_hi:.5f}] not in [{r_lo:.5f},{r_hi:.5f}])"
                )

        q_ref = np.asarray(q_ref_by_joint[jname], dtype=np.float64).reshape(-1)
        qadr = int(model.jnt_qposadr[jid])
        d_kin = mujoco.MjData(model)
        mujoco.mj_resetData(model, d_kin)
        # Evaluate compiled MuJoCo FK at q=0 to read exact rest relative pose, axis, and pivot.
        d_kin.qpos[qadr] = 0.0
        mujoco.mj_kinematics(model, d_kin)
        rp0 = np.asarray(d_kin.xmat[p_bid], dtype=np.float64).reshape(3, 3)
        pp0 = np.asarray(d_kin.xpos[p_bid], dtype=np.float64).reshape(3)
        rc0 = np.asarray(d_kin.xmat[c_bid], dtype=np.float64).reshape(3, 3)
        pc0 = np.asarray(d_kin.xpos[c_bid], dtype=np.float64).reshape(3)
        t_pc0 = np.eye(4, dtype=np.float64)
        t_pc0[:3, :3] = rp0.T @ rc0
        t_pc0[:3, 3] = rp0.T @ (pc0 - pp0)
        axis_p = rp0.T @ np.asarray(d_kin.xaxis[jid], dtype=np.float64).reshape(3)
        axis_p = axis_p / max(float(np.linalg.norm(axis_p)), 1e-15)
        pivot_p = rp0.T @ (np.asarray(d_kin.xanchor[jid], dtype=np.float64).reshape(3) - pp0)

        # Verify compiled rest frame, child-local axis, and child-local pivot against authored spec when supplied.
        exp_t0_raw = rec.get("expected_T_object_part")
        if exp_t0_raw is not None:
            exp_t0 = np.asarray(exp_t0_raw, dtype=np.float64).reshape(4, 4)
            t0_pos_err = float(np.linalg.norm(t_pc0[:3, 3] - exp_t0[:3, 3]))
            t0_rot_err = float(Rotation.from_matrix(exp_t0[:3, :3].T @ t_pc0[:3, :3]).magnitude())
            if t0_pos_err > float(max_compile_pos_mismatch_m) or t0_rot_err > float(max_compile_rot_mismatch_rad):
                entry_failures.append(
                    f"compiled_rest_frame_mismatch(pos={t0_pos_err:.6f}m,rot={t0_rot_err:.6f}rad)"
                )
        exp_ax_raw = rec.get("expected_axis_child")
        if exp_ax_raw is not None:
            exp_ax = np.asarray(exp_ax_raw, dtype=np.float64).reshape(3)
            exp_ax = exp_ax / max(float(np.linalg.norm(exp_ax)), 1e-15)
            compiled_ax_c = rc0.T @ np.asarray(d_kin.xaxis[jid], dtype=np.float64).reshape(3)
            compiled_ax_c = compiled_ax_c / max(float(np.linalg.norm(compiled_ax_c)), 1e-15)
            ax_err = float(math.acos(float(np.clip(np.dot(exp_ax, compiled_ax_c), -1.0, 1.0))))
            if ax_err > float(max_compile_rot_mismatch_rad):
                entry_failures.append(f"compiled_axis_child_mismatch(angle={ax_err:.6f}rad)")
        exp_piv_raw = rec.get("expected_pivot_child")
        if exp_piv_raw is not None and jtype == "hinge":
            exp_piv = np.asarray(exp_piv_raw, dtype=np.float64).reshape(3)
            compiled_piv_c = rc0.T @ (np.asarray(d_kin.xanchor[jid], dtype=np.float64).reshape(3) - pc0)
            piv_err = float(np.linalg.norm(compiled_piv_c - exp_piv))
            if piv_err > float(max_compile_pos_mismatch_m):
                entry_failures.append(f"compiled_pivot_child_mismatch(pos={piv_err:.6f}m)")

        # Sweep all frames (or dense stride + endpoints/extrema if > 1000 frames)
        n_q = len(q_ref)
        if n_q <= 1000:
            eval_idx = np.arange(n_q, dtype=int)
        else:
            step = max(1, n_q // 500)
            base_idx = list(range(0, n_q, step))
            base_idx.extend([0, n_q - 1, int(np.argmin(q_ref)), int(np.argmax(q_ref))])
            eval_idx = np.asarray(sorted(set(base_idx)), dtype=int)

        max_analytic_pos_err = 0.0
        max_analytic_rot_err = 0.0
        max_source_pos_err: float | None = None
        max_source_rot_err: float | None = None
        n_source_checked = 0
        src_rel = None if T_parent_child_source_by_joint is None else T_parent_child_source_by_joint.get(jname)
        src_obs_mask: np.ndarray | None = None
        if rec.get("fit_observable_frame_ranges") is not None:
            src_obs_mask = inclusive_ranges_to_mask(rec["fit_observable_frame_ranges"], n_q)
        if src_rel is not None:
            max_source_pos_err = 0.0
            max_source_rot_err = 0.0

        for ti in eval_idx:
            qv = float(q_ref[ti])
            d_kin.qpos[qadr] = qv
            mujoco.mj_kinematics(model, d_kin)
            rp = np.asarray(d_kin.xmat[p_bid], dtype=np.float64).reshape(3, 3)
            pp = np.asarray(d_kin.xpos[p_bid], dtype=np.float64).reshape(3)
            rc = np.asarray(d_kin.xmat[c_bid], dtype=np.float64).reshape(3, 3)
            pc = np.asarray(d_kin.xpos[c_bid], dtype=np.float64).reshape(3)
            r_act = rp.T @ rc
            p_act = rp.T @ (pc - pp)

            if jtype == "hinge":
                r_del = Rotation.from_rotvec(qv * axis_p).as_matrix()
                r_exp = r_del @ t_pc0[:3, :3]
                p_exp = pivot_p + r_del @ (t_pc0[:3, 3] - pivot_p)
            else:
                r_exp = t_pc0[:3, :3]
                p_exp = t_pc0[:3, 3] + qv * axis_p

            max_analytic_pos_err = max(max_analytic_pos_err, float(np.linalg.norm(p_act - p_exp)))
            max_analytic_rot_err = max(
                max_analytic_rot_err,
                float(Rotation.from_matrix(r_exp.T @ r_act).magnitude()),
            )

            if src_rel is not None and (src_obs_mask is None or bool(src_obs_mask[ti])):
                tgt = src_rel[ti]
                if bool(np.all(np.isfinite(tgt))):
                    n_source_checked += 1
                    max_source_pos_err = max(
                        float(max_source_pos_err),
                        float(np.linalg.norm(p_act - tgt[:3, 3])),
                    )
                    max_source_rot_err = max(
                        float(max_source_rot_err),
                        float(Rotation.from_matrix(tgt[:3, :3].T @ r_act).magnitude()),
                    )

        if max_analytic_pos_err > float(max_compile_pos_mismatch_m) or max_analytic_rot_err > float(max_compile_rot_mismatch_rad):
            entry_failures.append(
                f"compiled_fk_analytic_mismatch(pos={max_analytic_pos_err:.6f}m,rot={max_analytic_rot_err:.6f}rad)"
            )
        fit_rep = rec.get("fit_report") if isinstance(rec.get("fit_report"), Mapping) else None
        if src_rel is not None:
            if n_source_checked == 0:
                entry_failures.append("compiled_fk_source_zero_observable_frames")
            else:
                base_pos_tol = float(fit_rep.get("max_pos_err_m", 0.0)) if fit_rep is not None else 0.0
                base_rot_tol = float(fit_rep.get("max_rot_err_rad", 0.0)) if fit_rep is not None else 0.0
                exp_src_pos = base_pos_tol + float(max_compile_pos_mismatch_m)
                exp_src_rot = base_rot_tol + float(max_compile_rot_mismatch_rad)
                if float(max_source_pos_err) > exp_src_pos or float(max_source_rot_err) > exp_src_rot:
                    entry_failures.append(
                        f"compiled_fk_source_mismatch(pos={float(max_source_pos_err):.6f}m vs {exp_src_pos:.6f}m,"
                        f"rot={float(max_source_rot_err):.6f}rad vs {exp_src_rot:.6f}rad)"
                    )

        mobility_report: dict[str, Any] | None = None
        if run_mobility_check and not entry_failures:
            mobility_report = audit_passive_joint_mobility(
                model,
                jname,
                qpos_init=None if initial_data is None else initial_data.qpos,
            )
            if not bool(mobility_report.get("ok", False)):
                entry_failures.append(
                    f"unhanded_mobility_blocked(coverage={mobility_report.get('coverage_fraction')})"
                )

        settle_diag: dict[str, Any] | None = None
        if run_settle_check and not entry_failures and float(settle_duration_s) > 0.0:
            d_set = mujoco.MjData(model)
            if initial_data is not None:
                state_buf = np.empty(int(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION)))
                mujoco.mj_getState(model, initial_data, state_buf, int(mujoco.mjtState.mjSTATE_INTEGRATION))
                mujoco.mj_setState(model, d_set, state_buf, int(mujoco.mjtState.mjSTATE_INTEGRATION))
            else:
                mujoco.mj_resetData(model, d_set)
                d_set.qpos[qadr] = float(q_ref[0])
            d_set.qvel[:] = 0.0
            if int(model.nu) > 0:
                d_set.ctrl[:] = 0.0
            mujoco.mj_forward(model, d_set)
            q_start = float(d_set.qpos[qadr])
            p_start = np.asarray(d_set.xpos[p_bid], dtype=np.float64).copy()
            dt = float(model.opt.timestep)
            n_steps = max(1, int(round(float(settle_duration_s) / max(dt, 1e-6))))
            max_qvel = 0.0
            vadr = int(model.jnt_dofadr[jid])
            for _ in range(n_steps):
                mujoco.mj_step(model, d_set)
                max_qvel = max(max_qvel, abs(float(d_set.qvel[vadr])))
            q_end = float(d_set.qpos[qadr])
            base_drift = float(np.linalg.norm(np.asarray(d_set.xpos[p_bid], dtype=np.float64) - p_start))
            settle_diag = {
                "duration_s": float(n_steps * dt),
                "q_start": q_start,
                "q_end": q_end,
                "q_drift": float(q_end - q_start),
                "abs_q_drift": float(abs(q_end - q_start)),
                "max_abs_qvel": float(max_qvel),
                "parent_base_drift_m": base_drift,
                "diagnostic_only": True,
            }

        row = {
            "joint_name": jname,
            "parent_body_name": parent_body_name,
            "child_body_name": child_body_name,
            "joint_type": jtype,
            "passed": len(entry_failures) == 0,
            "frames_swept": int(len(eval_idx)),
            "max_analytic_pos_err_m": float(max_analytic_pos_err),
            "max_analytic_rot_err_rad": float(max_analytic_rot_err),
            "max_source_pos_err_m": max_source_pos_err,
            "max_source_rot_err_rad": max_source_rot_err,
            "mobility_check": mobility_report,
            "free_settle_diagnostic": settle_diag,
            "failures": entry_failures,
        }
        results.append(row)
        if entry_failures:
            failures.append(row)

    return {
        "passed": len(failures) == 0,
        "mechanisms": results,
        "failures": failures,
    }


__all__ = [
    "ARTICULATED_MECHANISMS_SCHEMA",
    "AUTO_MECHANISM_REPORT_SCHEMA",
    "AutoMechanismDiscoveryConfig",
    "VALID_AMBIGUOUS_POLICIES",
    "compute_axis_aabb_distance_m",
    "compute_pair_surface_proximity",
    "discover_articulated_mechanisms",
    "estimate_part_mass_kg",
    "inspect_mesh_watertight_volume",
    "load_articulated_mechanisms_arg",
    "resolve_deployment_mass_priors",
    "seed_missing_parent_masses",
    "verify_compiled_articulated_mechanisms",
]
