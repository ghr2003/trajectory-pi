"""Strictly read-only pure-object MuJoCo scene verifier (Stage F SSOT).

Replaces all brittle heuristic relaxation/push loops with a single white-box auditor that:
  1. Reuses the exact Stage-3 SSOT CoACD cache & hifi escalation engine (``coacd_cache.py``).
  2. Executes single-asset ``cavity_probe`` (``physics_verifier.probe_mesh_cavity``) and
     ``articulation_probe`` (``mobility_check`` full-range self-collision + mobility sweep).
  3. Measures exact ``t=0`` static contacts (with body pairs, depths, world positions, normals).
  4. Runs a 3 s damped MuJoCo pure-object settle aligned with ``DEPLOYMENT.json``
     (freezing ``t=0`` hand-held airborne objects; calibrating passive-joint holding equilibrium
     frictionloss from ``qfrc_bias`` so uncalibrated passive lids stay put while bases settle).
  5. Sweeps the full trajectory at 250 Hz via SO(3) SLERP + passive-joint interpolation (read-only).
  6. Enforces a 2D SAM3 mask reprojection coverage non-collapse guard using post-scale ``T_wc`` & ``K``.

NEVER mutates input poses, meshes, or state.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from pass1.intake.policy import (
    DEFAULT_RECON_POLICY,
    PhysicsGateParams,
    ReconPolicyConfig,
    resolve_physics_gate_params_from_deployment,
)
from pass1.recon.articulated_rgb import compute_part_world_poses_from_spec
from pass1.recon.asset_builder import compute_mass_from_coacd_hulls
from pass1.recon.physics_verifier import AssetProbeConfig, probe_mesh_cavity
from pass1.recon.trajectory_gravity import audit_trajectory_gravity_support
from pass1.scene_adapter.coacd_cache import decompose_mesh_with_ssot_cache
from pass1.scene_adapter.collision_fidelity import load_obj_mesh
from pass1.scene_adapter.mobility_check import audit_body_pair_clearance, audit_passive_joint_mobility


def _safe_mj_name(raw: str, used: set[str] | None = None) -> str:
    """Convert arbitrary entity/part IDs (including hyphenated names) into safe unique MuJoCo identifiers."""
    clean = re.sub(r"[^A-Za-z0-9_]", "_", str(raw or "").strip())
    if not clean or clean[0].isdigit():
        clean = f"e_{clean}"
    if used is None:
        return clean
    cand = clean
    idx = 1
    while cand in used:
        cand = f"{clean}_{idx}"
        idx += 1
    used.add(cand)
    return cand


def _fmt_vec(vals: Sequence[float]) -> str:
    return " ".join(f"{float(v):.9g}" for v in vals)


def _rot_to_wxyz(R: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _is_valid_so3(R: np.ndarray, tol: float = 1e-2) -> bool:
    arr = np.asarray(R, dtype=np.float64)
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return False
    ortho_err = float(np.max(np.abs(arr.T @ arr - np.eye(3, dtype=np.float64))))
    det_err = abs(float(np.linalg.det(arr)) - 1.0)
    return ortho_err <= tol and det_err <= tol


def _rot_geodesic_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    a1 = np.asarray(R1, dtype=np.float64)
    a2 = np.asarray(R2, dtype=np.float64)
    if not (_is_valid_so3(a1) and _is_valid_so3(a2)):
        return float("inf")
    tr = float(np.trace(a1.T @ a2))
    return float(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))


def _convex_hull_2d(pts_xy: np.ndarray) -> np.ndarray:
    """Compute exact 2D CCW convex hull (Andrew's monotone chain) for footprint overlap checks."""
    pts = np.asarray(pts_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        return np.zeros((0, 2), dtype=np.float64)
    # Deduplicate and sort lexicographically by (x, y)
    uniq = np.unique(pts, axis=0)
    if uniq.shape[0] < 3:
        return np.zeros((0, 2), dtype=np.float64)

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in uniq[::-1]:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull if hull.shape[0] >= 3 else np.zeros((0, 2), dtype=np.float64)


def _polygon_area_2d(poly: np.ndarray) -> float:
    if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))))


def _convex_polygon_intersection_area_2d(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Exact area of intersection of two CCW convex 2D polygons via Sutherland-Hodgman clipping."""
    if poly_a.shape[0] < 3 or poly_b.shape[0] < 3:
        return 0.0
    subject = [poly_a[i] for i in range(poly_a.shape[0])]
    nb = int(poly_b.shape[0])
    for i in range(nb):
        cp1 = poly_b[i]
        cp2 = poly_b[(i + 1) % nb]
        edge = cp2 - cp1
        inp = subject
        subject = []
        if not inp:
            return 0.0
        s = inp[-1]
        s_in = float(edge[0] * (s[1] - cp1[1]) - edge[1] * (s[0] - cp1[0])) >= -1e-12
        for e in inp:
            e_in = float(edge[0] * (e[1] - cp1[1]) - edge[1] * (e[0] - cp1[0])) >= -1e-12
            if e_in:
                if not s_in:
                    ds = e - s
                    denom = float(edge[0] * ds[1] - edge[1] * ds[0])
                    if abs(denom) > 1e-15:
                        t = float(((cp1[0] - s[0]) * edge[1] - (cp1[1] - s[1]) * edge[0]) / (-denom))
                        subject.append(s + np.clip(t, 0.0, 1.0) * ds)
                subject.append(e)
            elif s_in:
                ds = e - s
                denom = float(edge[0] * ds[1] - edge[1] * ds[0])
                if abs(denom) > 1e-15:
                    t = float(((cp1[0] - s[0]) * edge[1] - (cp1[1] - s[1]) * edge[0]) / (-denom))
                    subject.append(s + np.clip(t, 0.0, 1.0) * ds)
            s = e
            s_in = e_in
    if len(subject) < 3:
        return 0.0
    return _polygon_area_2d(np.asarray(subject, dtype=np.float64))


def _mesh_hull_masses(hull_paths: Sequence[str | Path], total_mass_kg: float) -> list[float]:
    vols: list[float] = []
    for hp in hull_paths:
        v_h = 0.0
        try:
            hm = trimesh.load(str(hp), force="mesh", process=False)
            if isinstance(hm, trimesh.Trimesh) and len(hm.vertices) >= 4:
                v_h = abs(float(getattr(hm.convex_hull, "volume", 0.0) or 0.0))
        except Exception:
            v_h = 0.0
        vols.append(v_h if (math.isfinite(v_h) and v_h > 1e-12) else 1e-6)
    tot = sum(vols)
    if tot <= 0.0:
        per = float(total_mass_kg) / float(max(1, len(hull_paths)))
        return [per for _ in hull_paths]
    return [max(1e-4, float(total_mass_kg) * (v / tot)) for v in vols]


def detect_t0_hand_held_objects(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    T_world_object: np.ndarray,
    hand_keypoints_21_world: np.ndarray | None = None,
    hands_valid: np.ndarray | None = None,
    initial_support_modes: Mapping[str, str] | None = None,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_positions: np.ndarray | None = None,
    timestamps_s: np.ndarray | None = None,
    support_search_distance_m: float = 0.15,
    stationary_position_tolerance_m: float = 0.012,
    stationary_rotation_tolerance_rad: float = 0.18,
    opening_window_s: float = 0.2,
) -> set[str]:
    """Identify objects that are genuinely airborne & hand-held at t=0 (should stay fixed during pure-object settle).

    Transitive static-grounding rule (aligned with ``support_graph.py::resolve_opening_initial_supports`` and
    ``DEPLOYMENT.json`` ``support_search_distance_m``, ``stationary_position_tolerance_m``,
    ``stationary_rotation_tolerance_rad``, and ``settle_damping_time_s``):
      - Objects explicitly declared ``hand_held`` or ``airborne`` stay held; ``environment`` / ``static`` stay free.
      - Objects resting near the worktop (``z_min <= 0.020 m``) are environment-grounded (Tier 1).
      - Stationary opening objects (within stationary position & rotation tolerances across the opening window)
        stacked vertically over an environment-grounded object's XY footprint (overlap >= 25% of smaller footprint,
        strictly above supporter base, vertical gap <= ``support_search_distance_m``) are transitively
        environment-grounded (e.g., a lid seated on a box or an item inside a container) and MUST be settled under
        gravity rather than welded floating in mid-air.
    """
    held: set[str] = set()
    modes = initial_support_modes or {}
    explicit_env: set[str] = set()
    for oid in object_ids:
        m = str(modes.get(oid) or "").strip().lower()
        if m in ("hand_held", "airborne"):
            held.add(oid)
        elif m in ("environment", "static"):
            explicit_env.add(oid)

    if hand_keypoints_21_world is None or hands_valid is None:
        return held
    kp = np.asarray(hand_keypoints_21_world, dtype=np.float64)
    hv = np.asarray(hands_valid, dtype=bool)
    if kp.ndim != 4 or kp.shape[0] == 0 or hv.ndim != 2 or hv.shape[1] == 0:
        return held

    T_arr = np.asarray(T_world_object, dtype=np.float64)
    if T_arr.ndim != 4 or T_arr.shape[0] < len(object_ids) or T_arr.shape[1] == 0 or T_arr.shape[2:] != (4, 4):
        return held

    # Gather valid hand keypoints at t=0
    h0_pts_list: list[np.ndarray] = []
    for hi in range(min(kp.shape[1], hv.shape[0])):
        if bool(hv[hi, 0]):
            pts_h = kp[0, hi]
            fin = np.all(np.isfinite(pts_h), axis=-1)
            if np.any(fin):
                h0_pts_list.append(pts_h[fin])
    if not h0_pts_list:
        return held
    h0_pts = np.concatenate(h0_pts_list, axis=0)

    pj_names = list(passive_joint_names or ())
    pj_arr = np.asarray(passive_joint_positions, dtype=np.float64) if passive_joint_positions is not None else None
    n_frames = int(T_arr.shape[1])

    # Determine framerate-independent opening frames covering [0, opening_window_s] (at least frame 1 when N>=2).
    # Only trust timestamps_s when strictly increasing and finite; otherwise fall back cleanly to frames 1..3.
    check_indices: list[int] = []
    if n_frames >= 2:
        if timestamps_s is not None:
            ts = np.asarray(timestamps_s, dtype=np.float64)
            if (
                ts.ndim == 1
                and len(ts) == n_frames
                and bool(np.all(np.isfinite(ts)))
                and bool(np.all(np.diff(ts) > 0.0))
                and math.isfinite(float(opening_window_s))
            ):
                clk = ts - float(ts[0])
                win_s = max(float(opening_window_s), 0.0)
                check_indices = [k for k in range(1, n_frames) if float(clk[k]) <= win_s + 1e-9]
                if not check_indices:
                    check_indices = [1]
        if not check_indices:
            check_indices = list(range(1, min(n_frames, 4)))

    stat_pos_tol = max(0.0, float(stationary_position_tolerance_m))
    stat_rot_tol = max(0.0, float(stationary_rotation_tolerance_rad))
    aabb_by_oid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hull_by_oid: dict[str, tuple[np.ndarray, float]] = {}
    opening_stationary: dict[str, bool] = {}

    for oi, oid in enumerate(object_ids):
        mp = Path(str(object_meshes.get(oid) or ""))
        if not mp.is_file():
            continue
        T0 = T_arr[oi, 0]
        if not (bool(np.all(np.isfinite(T0))) and _is_valid_so3(T0[:3, :3])):
            continue
        try:
            v_loc, _ = load_obj_mesh(mp)
        except (OSError, ValueError):
            continue
        if v_loc.size == 0 or not bool(np.all(np.isfinite(v_loc))):
            continue
        v_w = (v_loc @ T0[:3, :3].T) + T0[:3, 3][None, :]
        world_pts_list = [v_w]

        for pspec in (articulated_parts_by_parent or {}).get(oid) or ():
            if not isinstance(pspec, Mapping):
                continue
            mrec = pspec.get("mesh")
            if not (isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file()):
                continue
            try:
                cv_loc, _ = load_obj_mesh(Path(str(mrec["path"])))
            except (OSError, ValueError):
                continue
            if cv_loc.size == 0 or not bool(np.all(np.isfinite(cv_loc))):
                continue
            pid = str(pspec.get("id") or "part")
            jname = f"rgb_part_joint_{oid}_{pid}"
            q0 = 0.0
            if pj_arr is not None and pj_arr.ndim == 2 and pj_arr.shape[0] > 0 and jname in pj_names:
                jidx = pj_names.index(jname)
                if 0 <= jidx < pj_arr.shape[1] and math.isfinite(float(pj_arr[0, jidx])):
                    q0 = float(pj_arr[0, jidx])
            try:
                Tc0 = compute_part_world_poses_from_spec(T0, pspec, np.array([q0], dtype=np.float64))
            except (KeyError, TypeError, ValueError):
                continue
            if bool(np.all(np.isfinite(Tc0))):
                world_pts_list.append((cv_loc @ Tc0[:3, :3].T) + Tc0[:3, 3][None, :])

        all_w = np.concatenate(world_pts_list, axis=0)
        lo = np.min(all_w, axis=0)
        hi = np.max(all_w, axis=0)
        aabb_by_oid[oid] = (lo, hi)
        h2d = _convex_hull_2d(all_w[:, :2])
        hull_by_oid[oid] = (h2d, _polygon_area_2d(h2d))

        # Check opening stationarity across opening frames against DEPLOYMENT stationary tolerances
        is_stat = True
        for k in check_indices:
            Tk = T_arr[oi, k]
            if not (bool(np.all(np.isfinite(Tk))) and _is_valid_so3(Tk[:3, :3])):
                is_stat = False
                break
            if (
                float(np.linalg.norm(Tk[:3, 3] - T0[:3, 3])) > stat_pos_tol
                or _rot_geodesic_rad(Tk[:3, :3], T0[:3, :3]) > stat_rot_tol
            ):
                is_stat = False
                break
        opening_stationary[oid] = is_stat

    # Transitive bottom-up environment grounding (Tier 1: worktop; Tier 2+: stationary objects stacked over grounded support)
    env_grounded: set[str] = set(explicit_env)
    for oid, (lo, _hi) in aabb_by_oid.items():
        if oid not in held and float(lo[2]) <= 0.020:
            env_grounded.add(oid)

    search_gap = max(0.0, float(support_search_distance_m)) if math.isfinite(float(support_search_distance_m)) else 0.15
    changed = True
    while changed:
        changed = False
        for oid, (lo_i, hi_i) in aabb_by_oid.items():
            if oid in env_grounded or oid in held or not opening_stationary.get(oid, False):
                continue
            hull_i, area_i = hull_by_oid.get(oid, (np.zeros((0, 2), dtype=np.float64), 0.0))
            if area_i <= 1e-9:
                continue
            for other in list(env_grounded):
                if other == oid or other not in aabb_by_oid:
                    continue
                lo_j, hi_j = aabb_by_oid[other]
                if float(lo_j[2]) >= float(lo_i[2]) - 1e-4:
                    continue
                if float(lo_i[2]) - float(hi_j[2]) > search_gap:
                    continue
                # Fast AABB XY reject before exact 2D convex-hull footprint intersection
                ox = max(0.0, min(float(hi_i[0]), float(hi_j[0])) - max(float(lo_i[0]), float(lo_j[0])))
                oy = max(0.0, min(float(hi_i[1]), float(hi_j[1])) - max(float(lo_i[1]), float(lo_j[1])))
                if ox * oy <= 1e-9:
                    continue
                hull_j, area_j = hull_by_oid.get(other, (np.zeros((0, 2), dtype=np.float64), 0.0))
                if area_j <= 1e-9:
                    continue
                inter_area = _convex_polygon_intersection_area_2d(hull_i, hull_j)
                if inter_area >= 0.25 * min(area_i, area_j):
                    env_grounded.add(oid)
                    changed = True
                    break

    for oid, (lo, hi) in aabb_by_oid.items():
        if oid in held or oid in env_grounded:
            continue
        # Check minimum distance between t=0 hand keypoints and ungrounded airborne object AABB
        clamped = np.clip(h0_pts, lo[None, :], hi[None, :])
        min_d = float(np.min(np.linalg.norm(h0_pts - clamped, axis=-1)))
        if min_d <= 0.05:
            held.add(oid)
    return held


def _ensure_ssot_coacd_hulls(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    object_coacd_hulls: Mapping[str, Sequence[str]] | None,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    child_coacd_hulls: Mapping[str, Mapping[str, Sequence[str]]] | None,
    deployment: Mapping[str, Any] | None,
    work_dir: Path,
    policy: ReconPolicyConfig,
) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    """Ensure every object and articulated child has up-to-date SSOT CoACD hulls via ``coacd_cache.py``."""
    hulls_out: dict[str, list[str]] = {}
    child_out: dict[str, dict[str, list[str]]] = {}
    coacd_work = work_dir / "coacd_ssot"
    enable_esc = bool(policy.stage_f_coacd_escalation_enabled)

    for oid in object_ids:
        mp = Path(str(object_meshes[oid])).resolve()
        provided = [str(Path(p).resolve()) for p in ((object_coacd_hulls or {}).get(oid) or ()) if Path(p).is_file()]
        if provided:
            hulls_out[oid] = provided
        else:
            paths, _ = decompose_mesh_with_ssot_cache(
                mp,
                coacd_work / _safe_mj_name(oid),
                deployment,
                entity_id=oid,
                enable_fidelity_escalation=enable_esc,
            )
            hulls_out[oid] = [str(p.resolve()) for p in paths]

        parts = (articulated_parts_by_parent or {}).get(oid) or ()
        if parts:
            child_out[oid] = {}
            for pspec in parts:
                pid = str(pspec.get("id") or "part")
                c_prov = [
                    str(Path(p).resolve())
                    for p in (((child_coacd_hulls or {}).get(oid) or {}).get(pid) or ())
                    if Path(p).is_file()
                ]
                if c_prov:
                    child_out[oid][pid] = c_prov
                else:
                    mrec = pspec.get("mesh")
                    if isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file():
                        cp, _ = decompose_mesh_with_ssot_cache(
                            Path(str(mrec["path"])).resolve(),
                            coacd_work / f"{_safe_mj_name(oid)}_{_safe_mj_name(pid)}",
                            deployment,
                            entity_id=f"{oid}_{pid}",
                            enable_fidelity_escalation=enable_esc,
                        )
                        child_out[oid][pid] = [str(p.resolve()) for p in cp]
                    else:
                        child_out[oid][pid] = []
    return hulls_out, child_out


def build_pure_object_scene_xml(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    object_coacd_hulls: Mapping[str, Sequence[str]],
    T_world_object_t0: Mapping[str, np.ndarray],
    deployment: Mapping[str, Any] | None,
    phys: PhysicsGateParams,
    object_masses_kg: Mapping[str, float] | None = None,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    child_coacd_hulls: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    fixed_object_ids: set[str] | None = None,
    include_visual_geoms: bool = False,
    include_worktop: bool = True,
    free_damping: float = 0.0,
    camera_extrinsic_wc: np.ndarray | None = None,
    camera_fovy_deg: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a standalone pure-object MuJoCo XML matching Stage-3 ``parts.py`` & ``DEPLOYMENT.json`` physics."""
    fixed_set = set(fixed_object_ids or ())
    used_names: set[str] = {"worktop"}
    asset_lines: list[str] = []
    body_lines: list[str] = []
    exclude_lines: list[str] = []

    oid_to_body: dict[str, str] = {}
    body_to_owner: dict[str, str] = {"world": "worktop"}
    oid_to_freejoint: dict[str, str] = {}
    joint_name_map: dict[str, str] = {}  # canonical rgb_part_joint_{oid}_{pid} -> safe mj joint name
    joint_to_oid: dict[str, str] = {}  # canonical rgb_part_joint_{oid}_{pid} -> parent oid
    part_body_map: dict[tuple[str, str], str] = {}
    owner_to_parent_oid: dict[str, str] = {}

    fric_str = _fmt_vec(phys.default_friction)
    solref_str = _fmt_vec(phys.rigid_solref)
    solimp_str = _fmt_vec(phys.rigid_solimp)
    condim_val = int(phys.rigid_condim)
    if condim_val not in (1, 3, 4, 6):
        raise ValueError(f"Unsupported MuJoCo rigid_condim: {phys.rigid_condim!r}")
    if str(phys.integrator) not in ("Euler", "RK4", "implicit", "implicitfast"):
        raise ValueError(f"Unsupported MuJoCo integrator: {phys.integrator!r}")
    if str(phys.cone) not in ("pyramidal", "elliptic"):
        raise ValueError(f"Unsupported MuJoCo cone: {phys.cone!r}")
    if phys.multiccd not in (None, "enable", "disable"):
        raise ValueError(f"Unsupported MuJoCo multiccd flag: {phys.multiccd!r}")
    contact_geom_attrs = (
        f'contype="1" conaffinity="1" condim="{condim_val}" '
        f'friction="{fric_str}" solref="{solref_str}" solimp="{solimp_str}"'
    )
    palette = (
        (0.26, 0.56, 0.84, 1.0),
        (0.86, 0.45, 0.24, 1.0),
        (0.32, 0.72, 0.44, 1.0),
        (0.74, 0.36, 0.72, 1.0),
        (0.85, 0.72, 0.25, 1.0),
        (0.28, 0.72, 0.76, 1.0),
    )

    for oi, oid in enumerate(object_ids):
        safe_body = _safe_mj_name(f"obj_{oid}", used_names)
        oid_to_body[oid] = safe_body
        body_to_owner[safe_body] = oid
        owner_to_parent_oid[oid] = oid
        rgba = palette[oi % len(palette)]
        rgba_str = _fmt_vec(rgba)

        hulls = [Path(p).resolve() for p in object_coacd_hulls[oid]]
        mass_kg = (
            float(object_masses_kg[oid])
            if (object_masses_kg and oid in object_masses_kg and float(object_masses_kg[oid]) > 0.0)
            else compute_mass_from_coacd_hulls(hulls, deployment)
        )
        hmasses = _mesh_hull_masses(hulls, mass_kg)

        T0 = np.asarray(T_world_object_t0[oid], dtype=np.float64)
        pos_str = _fmt_vec(T0[:3, 3])
        quat_str = _fmt_vec(_rot_to_wxyz(T0[:3, :3]))
        is_fixed = oid in fixed_set

        if is_fixed:
            body_lines.append(f'    <body name="{safe_body}" pos="{pos_str}" quat="{quat_str}">')
        else:
            fj_name = _safe_mj_name(f"fj_{oid}", used_names)
            oid_to_freejoint[oid] = fj_name
            damp_attr = f' damping="{free_damping:.6g}"' if free_damping > 0.0 else ""
            body_lines.append(f'    <body name="{safe_body}" pos="{pos_str}" quat="{quat_str}">')
            body_lines.append(f'      <freejoint name="{fj_name}"{damp_attr}/>')

        if include_visual_geoms and oid in object_meshes and Path(object_meshes[oid]).is_file():
            vis_mname = _safe_mj_name(f"vis_{oid}", used_names)
            asset_lines.append(f'    <mesh name="{vis_mname}" file="{Path(object_meshes[oid]).resolve()}"/>')
            body_lines.append(
                f'      <geom name="{vis_mname}_g" type="mesh" mesh="{vis_mname}" '
                f'contype="0" conaffinity="0" mass="0" rgba="{rgba_str}"/>'
            )

        for hi, (hp, hm_kg) in enumerate(zip(hulls, hmasses, strict=True)):
            mname = _safe_mj_name(f"col_{oid}_{hi}", used_names)
            asset_lines.append(f'    <mesh name="{mname}" file="{hp}"/>')
            col_rgba = "0.5 0.5 0.5 0.0" if include_visual_geoms else rgba_str
            body_lines.append(
                f'      <geom name="{mname}_g" type="mesh" mesh="{mname}" '
                f'mass="{hm_kg:.9g}" {contact_geom_attrs} rgba="{col_rgba}"/>'
            )

        # Articulated child bodies (exact pass1/scene_adapter/parts.py kinematics!)
        for pspec in (articulated_parts_by_parent or {}).get(oid) or ():
            pid = str(pspec.get("id") or "part")
            mech = pspec.get("mechanism") if isinstance(pspec.get("mechanism"), Mapping) else {}
            mtype = str(mech.get("type") or "rigid")
            if mtype not in ("joint", "rigid_attached"):
                continue
            child_body = _safe_mj_name(f"rgb_part_{oid}_{pid}", used_names)
            child_owner = f"{oid}:{pid}"
            body_to_owner[child_body] = child_owner
            owner_to_parent_oid[child_owner] = oid
            part_body_map[(oid, pid)] = child_body

            T_op = np.asarray(pspec.get("T_object_part", np.eye(4)), dtype=np.float64).reshape(4, 4)
            c_pos = _fmt_vec(T_op[:3, 3])
            c_xy = _fmt_vec(np.r_[T_op[:3, 0], T_op[:3, 1]])
            body_lines.append(f'      <body name="{child_body}" pos="{c_pos}" xyaxes="{c_xy}">')

            if mtype == "joint":
                canonical_jname = f"rgb_part_joint_{oid}_{pid}"
                safe_jname = _safe_mj_name(canonical_jname, used_names)
                joint_name_map[canonical_jname] = safe_jname
                joint_to_oid[canonical_jname] = oid
                jtype = str(mech.get("joint_type") or "hinge")
                if jtype not in ("hinge", "slide"):
                    raise ValueError(f"Unsupported articulated joint_type for {canonical_jname!r}: {jtype!r}")
                jaxis = np.asarray(mech["axis"], dtype=np.float64).reshape(3)
                jaxis = jaxis / max(float(np.linalg.norm(jaxis)), 1e-12)
                jpos = np.asarray(mech.get("pos") if mech.get("pos") is not None else [0.0, 0.0, 0.0], dtype=np.float64)
                lo, hi = float(mech["range"][0]), float(mech["range"][1])
                if hi <= lo + 1e-6:
                    hi = lo + 1e-3
                stiff = max(0.0, float(mech.get("stiffness") or 0.0))
                damp = max(0.0, float(mech.get("damping") or 0.0))
                fricloss = max(0.0, float(mech.get("frictionloss") or 0.0))
                body_lines.append(
                    f'        <joint name="{safe_jname}" type="{jtype}" pos="{_fmt_vec(jpos)}" '
                    f'axis="{_fmt_vec(jaxis)}" range="{lo:.9g} {hi:.9g}" limited="true" '
                    f'stiffness="{stiff:.6g}" damping="{damp:.6g}" frictionloss="{fricloss:.6g}"/>'
                )

            c_rgba = (min(1.0, rgba[0] + 0.14), max(0.0, rgba[1] - 0.10), min(1.0, rgba[2] + 0.14), 1.0)
            c_rgba_str = _fmt_vec(c_rgba)
            mrec = pspec.get("mesh")
            if include_visual_geoms and isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file():
                cvis = _safe_mj_name(f"vis_{oid}_{pid}", used_names)
                asset_lines.append(f'    <mesh name="{cvis}" file="{Path(str(mrec["path"])).resolve()}"/>')
                body_lines.append(
                    f'        <geom name="{cvis}_g" type="mesh" mesh="{cvis}" '
                    f'contype="0" conaffinity="0" mass="0" rgba="{c_rgba_str}"/>'
                )

            chulls = [Path(p).resolve() for p in (((child_coacd_hulls or {}).get(oid) or {}).get(pid) or ())]
            if not chulls and isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file():
                chulls = [Path(str(mrec["path"])).resolve()]
            cmass = max(0.005, float(mech.get("mass_kg") or compute_mass_from_coacd_hulls(chulls, deployment)))
            chmasses = _mesh_hull_masses(chulls, cmass)
            for chi, (chp, chm) in enumerate(zip(chulls, chmasses, strict=True)):
                cmname = _safe_mj_name(f"col_{oid}_{pid}_{chi}", used_names)
                asset_lines.append(f'    <mesh name="{cmname}" file="{chp}"/>')
                ccol_rgba = "0.5 0.5 0.5 0.0" if include_visual_geoms else c_rgba_str
                body_lines.append(
                    f'        <geom name="{cmname}_g" type="mesh" mesh="{cmname}" '
                    f'mass="{chm:.9g}" {contact_geom_attrs} rgba="{ccol_rgba}"/>'
                )
            body_lines.append("      </body>")

            if bool(mech.get("exclude_parent_collision", True)):
                exclude_lines.append(f'    <exclude body1="{safe_body}" body2="{child_body}"/>')

        body_lines.append("    </body>")

    wt_line = (
        f'    <geom name="worktop" type="plane" pos="0 0 0" size="5 5 0.05" '
        f'{contact_geom_attrs} rgba="0.84 0.88 0.79 1"/>\n'
        if include_worktop
        else ""
    )
    contact_block = f"  <contact>\n" + "\n".join(exclude_lines) + "\n  </contact>\n" if exclude_lines else ""

    cam_line = ""
    if camera_extrinsic_wc is not None:
        T_c = np.asarray(camera_extrinsic_wc, dtype=np.float64).reshape(4, 4)
        # OpenCV (+X right, +Y down, +Z forward) -> MuJoCo (+X right, +Y up, -Z forward)
        cam_x = T_c[:3, 0]
        cam_y = -T_c[:3, 1]
        fovy_val = float(np.clip(camera_fovy_deg if camera_fovy_deg is not None else 55.0, 15.0, 120.0))
        cam_line = (
            f'    <camera name="rgb_cam" pos="{_fmt_vec(T_c[:3, 3])}" '
            f'xyaxes="{_fmt_vec(np.r_[cam_x, cam_y])}" fovy="{fovy_val:.4f}"/>\n'
        )

    if phys.multiccd in ("enable", "disable"):
        option_xml = (
            f'  <option timestep="{phys.timestep_s:.6g}" gravity="{_fmt_vec(phys.gravity)}" '
            f'integrator="{phys.integrator}" cone="{phys.cone}" '
            f'impratio="{phys.impratio:.6g}" noslip_iterations="{int(phys.noslip_iterations)}">\n'
            f'    <flag multiccd="{phys.multiccd}"/>\n'
            '  </option>\n'
        )
    else:
        option_xml = (
            f'  <option timestep="{phys.timestep_s:.6g}" gravity="{_fmt_vec(phys.gravity)}" '
            f'integrator="{phys.integrator}" cone="{phys.cone}" '
            f'impratio="{phys.impratio:.6g}" noslip_iterations="{int(phys.noslip_iterations)}"/>\n'
        )

    xml = (
        '<mujoco model="pure_object_scene">\n'
        '  <compiler angle="radian" autolimits="true"/>\n'
        + option_xml
        + '  <visual>\n'
        '    <global offwidth="1280" offheight="960"/>\n'
        '  </visual>\n'
        '  <asset>\n'
        + "\n".join(asset_lines)
        + "\n  </asset>\n"
        '  <worldbody>\n'
        '    <light directional="true" pos="0 0 2.5" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>\n'
        + cam_line
        + wt_line
        + "\n".join(body_lines)
        + "\n  </worldbody>\n"
        + contact_block
        + "</mujoco>\n"
    )
    meta = {
        "oid_to_body": oid_to_body,
        "body_to_owner": body_to_owner,
        "owner_to_parent_oid": owner_to_parent_oid,
        "oid_to_freejoint": oid_to_freejoint,
        "joint_name_map": joint_name_map,
        "joint_to_oid": joint_to_oid,
        "part_body_map": part_body_map,
    }
    return xml, meta


def _set_model_state_at_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    meta: Mapping[str, Any],
    *,
    object_ids: Sequence[str],
    T_poses: Mapping[str, np.ndarray],
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_q: np.ndarray | None = None,
) -> None:
    mujoco.mj_resetData(model, data)
    oid_to_fj = meta["oid_to_freejoint"]
    for oid in object_ids:
        if oid not in oid_to_fj:
            continue
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, oid_to_fj[oid]))
        qadr = int(model.jnt_qposadr[jid])
        T = np.asarray(T_poses[oid], dtype=np.float64)
        data.qpos[qadr : qadr + 3] = T[:3, 3]
        data.qpos[qadr + 3 : qadr + 7] = _rot_to_wxyz(T[:3, :3])

    jmap = meta["joint_name_map"]
    if passive_joint_names and passive_joint_q is not None:
        for idx, jn in enumerate(passive_joint_names):
            safe_jn = jmap.get(str(jn))
            if not safe_jn:
                continue
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, safe_jn))
            if jid >= 0:
                qadr = int(model.jnt_qposadr[jid])
                lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
                qv = float(passive_joint_q[idx])
                if bool(model.jnt_limited[jid]):
                    qv = float(np.clip(qv, lo, hi))
                data.qpos[qadr] = qv
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _extract_contacts(model: mujoco.MjModel, data: mujoco.MjData, meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract all penetrating contacts sorted deepest-first with human/agent-readable owner names."""
    body_to_owner = meta["body_to_owner"]
    contacts: list[dict[str, Any]] = []
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        dist = float(con.dist)
        if dist >= 0.0:
            continue
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        bn1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or "world"
        bn2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or "world"
        o1 = body_to_owner.get(bn1, bn1)
        o2 = body_to_owner.get(bn2, bn2)
        contacts.append(
            {
                "body_a": o1,
                "body_b": o2,
                "depth_m": round(-dist, 6),
                "pos_w": [round(float(x), 5) for x in con.pos[:3]],
                "normal_w": [round(float(x), 5) for x in con.frame[:3]],
            }
        )
    contacts.sort(key=lambda r: -float(r["depth_m"]))
    return contacts


def run_pure_object_settle(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    object_coacd_hulls: Mapping[str, Sequence[str]],
    T_world_object_t0: Mapping[str, np.ndarray],
    deployment: Mapping[str, Any] | None,
    phys: PhysicsGateParams,
    object_masses_kg: Mapping[str, float] | None = None,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    child_coacd_hulls: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_q0: np.ndarray | None = None,
    hand_held_object_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Run read-only 3 s damped MuJoCo settle for environment objects (aligned with DEPLOYMENT.json).

    Passive articulated joints receive exact t=0 gravity-equilibrium frictionloss (matching Stage-3
    ``passive_equilibrium.py``) so uncalibrated passive lids/drawers stay at q_ref[0] while parent bodies settle.
    """
    held_set = set(hand_held_object_ids or ())
    xml, meta = build_pure_object_scene_xml(
        object_ids=object_ids,
        object_meshes=object_meshes,
        object_coacd_hulls=object_coacd_hulls,
        T_world_object_t0=T_world_object_t0,
        deployment=deployment,
        phys=phys,
        object_masses_kg=object_masses_kg,
        articulated_parts_by_parent=articulated_parts_by_parent,
        child_coacd_hulls=child_coacd_hulls,
        fixed_object_ids=held_set,
        include_visual_geoms=False,
        include_worktop=True,
        free_damping=0.0,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    _set_model_state_at_frame(
        model,
        data,
        meta,
        object_ids=object_ids,
        T_poses=T_world_object_t0,
        passive_joint_names=passive_joint_names,
        passive_joint_q=passive_joint_q0,
    )

    # Calibrate passive joint equilibrium holding frictionloss from exact t=0 qfrc_bias
    # and snapshot initial q0 for SSOT passive-joint drift checking against DEPLOYMENT.json limits.
    # Match frozen Stage-3 SSOT (core/frozen/export_original_reset.py:431-442): passive child joints
    # belonging to hand_held/fixed objects stay pinned at q0 with zero velocity throughout settle.
    joint_to_oid_map = meta.get("joint_to_oid") or {}
    active_passive_joints: list[tuple[str, int, int, int, float]] = []
    held_passive_joints: list[tuple[str, int, int, int, float]] = []
    for raw_jn, safe_jn in meta["joint_name_map"].items():
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, safe_jn))
        if jid >= 0:
            qadr = int(model.jnt_qposadr[jid])
            dof = int(model.jnt_dofadr[jid])
            jtype = int(model.jnt_type[jid])
            entry = (str(raw_jn), qadr, dof, jtype, float(data.qpos[qadr]))
            if str(joint_to_oid_map.get(raw_jn) or "") in held_set:
                held_passive_joints.append(entry)
                data.qvel[dof] = 0.0
            else:
                active_passive_joints.append(entry)
                bias_mag = abs(float(data.qfrc_bias[dof]))
                if float(model.dof_frictionloss[dof]) < bias_mag * 1.25 + 0.05:
                    model.dof_frictionloss[dof] = bias_mag * 1.25 + 0.05

    dt = float(model.opt.timestep)
    n_steps = max(1, int(round(float(phys.initial_settle_duration_s) / max(dt, 1e-6))))
    sustain_steps = max(1, int(round(float(phys.initial_settle_sustain_s) / max(dt, 1e-6))))
    damp_tau = max(dt, float(phys.initial_settle_damping_time_s))
    vel_decay = math.exp(-dt * float(phys.initial_settle_damping_ratio) / damp_tau)

    free_dofs: list[int] = []
    for oid in object_ids:
        fj = meta["oid_to_freejoint"].get(oid)
        if fj:
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fj))
            d0 = int(model.jnt_dofadr[jid])
            free_dofs.extend(range(d0, d0 + 6))
    for _raw_jn, _qadr, dof, _jtype, _q0 in active_passive_joints:
        free_dofs.append(dof)

    finite_ok = True
    consec_quiet = 0
    steps_run = 0
    for _ in range(n_steps):
        for _raw_jn, qadr, dof, _jtype, q0 in held_passive_joints:
            data.qpos[qadr] = q0
            data.qvel[dof] = 0.0
        mujoco.mj_step(model, data)
        steps_run += 1
        for _raw_jn, qadr, dof, _jtype, q0 in held_passive_joints:
            data.qpos[qadr] = q0
            data.qvel[dof] = 0.0
        if not (bool(np.all(np.isfinite(data.qpos))) and bool(np.all(np.isfinite(data.qvel)))):
            finite_ok = False
            break
        if free_dofs:
            data.qvel[free_dofs] *= vel_decay

        max_lv = 0.0
        max_av = 0.0
        for oid in object_ids:
            fj = meta["oid_to_freejoint"].get(oid)
            if not fj:
                continue
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fj))
            d0 = int(model.jnt_dofadr[jid])
            max_lv = max(max_lv, float(np.linalg.norm(data.qvel[d0 : d0 + 3])))
            max_av = max(max_av, float(np.linalg.norm(data.qvel[d0 + 3 : d0 + 6])))
        for _raw_jn, _qadr, dof, jtype, _q0 in active_passive_joints:
            qv_abs = abs(float(data.qvel[dof]))
            if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                max_lv = max(max_lv, qv_abs)
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                max_av = max(max_av, qv_abs)
        if (
            max_lv <= float(phys.initial_settle_linear_speed_tol_m_s)
            and max_av <= float(phys.initial_settle_angular_speed_tol_rad_s)
        ):
            consec_quiet += 1
            if consec_quiet >= sustain_steps:
                break
        else:
            consec_quiet = 0

    settled_poses: dict[str, np.ndarray] = {}
    per_obj_trans_drift: dict[str, float] = {}
    per_obj_rot_drift: dict[str, float] = {}
    per_joint_hinge_drift_rad: dict[str, float] = {}
    per_joint_slide_drift_m: dict[str, float] = {}
    max_trans_drift = 0.0
    max_rot_drift = 0.0
    max_joint_hinge_drift_rad = 0.0
    max_joint_slide_drift_m = 0.0
    max_end_lin_vel = 0.0
    max_end_ang_vel = 0.0
    end_contacts: list[dict[str, Any]] = []
    max_settled_pen = 0.0
    per_obj_max_settle_pen: dict[str, float] = {oid: 0.0 for oid in object_ids}

    if finite_ok:
        for _raw_jn, qadr, dof, _jtype, q0 in held_passive_joints:
            data.qpos[qadr] = q0
            data.qvel[dof] = 0.0
        mujoco.mj_forward(model, data)
        end_contacts = _extract_contacts(model, data, meta)
        max_settled_pen = float(end_contacts[0]["depth_m"]) if end_contacts else 0.0
        owner_to_parent = meta.get("owner_to_parent_oid") or {}
        for c in end_contacts:
            d_c = float(c.get("depth_m") or 0.0)
            for bk_k in ("body_a", "body_b"):
                p_oid = owner_to_parent.get(str(c.get(bk_k) or ""))
                if p_oid in per_obj_max_settle_pen and d_c > per_obj_max_settle_pen[p_oid]:
                    per_obj_max_settle_pen[p_oid] = d_c
        for oid in object_ids:
            T0 = np.asarray(T_world_object_t0[oid], dtype=np.float64)
            fj = meta["oid_to_freejoint"].get(oid)
            if not fj:
                settled_poses[oid] = T0.copy()
                per_obj_trans_drift[oid] = 0.0
                per_obj_rot_drift[oid] = 0.0
                continue
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, meta["oid_to_body"][oid]))
            T_end = np.eye(4, dtype=np.float64)
            T_end[:3, :3] = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
            T_end[:3, 3] = np.asarray(data.xpos[bid], dtype=np.float64)
            settled_poses[oid] = T_end

            td = float(np.linalg.norm(T_end[:3, 3] - T0[:3, 3]))
            rd = _rot_geodesic_rad(T_end[:3, :3], T0[:3, :3])
            per_obj_trans_drift[oid] = round(td, 6)
            per_obj_rot_drift[oid] = round(rd, 6)
            max_trans_drift = max(max_trans_drift, td)
            max_rot_drift = max(max_rot_drift, rd)

            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fj))
            d0 = int(model.jnt_dofadr[jid])
            max_end_lin_vel = max(max_end_lin_vel, float(np.linalg.norm(data.qvel[d0 : d0 + 3])))
            max_end_ang_vel = max(max_end_ang_vel, float(np.linalg.norm(data.qvel[d0 + 3 : d0 + 6])))

        for raw_jn, _qadr, _dof, jtype, _q0 in held_passive_joints:
            if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                per_joint_hinge_drift_rad[raw_jn] = 0.0
            elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                per_joint_slide_drift_m[raw_jn] = 0.0

        for raw_jn, qadr, dof, jtype, q0 in active_passive_joints:
            dq = abs(float(data.qpos[qadr]) - q0)
            qv_abs = abs(float(data.qvel[dof]))
            if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                per_joint_hinge_drift_rad[raw_jn] = round(dq, 6)
                max_joint_hinge_drift_rad = max(max_joint_hinge_drift_rad, dq)
                max_end_ang_vel = max(max_end_ang_vel, qv_abs)
            elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                per_joint_slide_drift_m[raw_jn] = round(dq, 6)
                max_joint_slide_drift_m = max(max_joint_slide_drift_m, dq)
                max_end_lin_vel = max(max_end_lin_vel, qv_abs)

    return {
        "finite_ok": finite_ok,
        "steps": steps_run,
        "hand_held_object_ids": sorted(held_set),
        "settled_poses": settled_poses,
        "per_object_trans_drift_m": per_obj_trans_drift,
        "per_object_rot_drift_rad": per_obj_rot_drift,
        "per_joint_hinge_drift_rad": per_joint_hinge_drift_rad,
        "per_joint_slide_drift_m": per_joint_slide_drift_m,
        "max_settle_drift_m": round(float(max_trans_drift), 6),
        "max_settle_rot_rad": round(float(max_rot_drift), 6),
        "max_settle_joint_rad": round(float(max_joint_hinge_drift_rad), 6),
        "max_settle_slide_m": round(float(max_joint_slide_drift_m), 6),
        "max_settle_pen_m": round(float(max_settled_pen), 6),
        "per_object_max_settle_pen_m": {k: round(float(v), 6) for k, v in per_obj_max_settle_pen.items()},
        "end_lin_vel_m_s": round(float(max_end_lin_vel), 6) if finite_ok else None,
        "end_ang_vel_rad_s": round(float(max_end_ang_vel), 6) if finite_ok else None,
        "end_contacts_top5": end_contacts[:5],
    }


def _rasterize_mesh_silhouette(
    verts_w: np.ndarray,
    faces: np.ndarray,
    T_wc_t: np.ndarray,
    K: np.ndarray,
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """Fast pure-CPU pinhole projection rasterizer for exact 2D mask coverage auditing."""
    import cv2

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if len(verts_w) == 0 or len(faces) == 0:
        return mask > 0
    T_cw = np.linalg.inv(np.asarray(T_wc_t, dtype=np.float64))
    pts_c = (verts_w @ T_cw[:3, :3].T) + T_cw[:3, 3][None, :]
    z = pts_c[:, 2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    safe_z = np.where(z > 1e-3, z, 1e-3)
    u = fx * (pts_c[:, 0] / safe_z) + cx
    v = fy * (pts_c[:, 1] / safe_z) + cy
    uv = np.stack([u, v], axis=-1)

    valid_f = (z[faces[:, 0]] > 1e-3) & (z[faces[:, 1]] > 1e-3) & (z[faces[:, 2]] > 1e-3)
    f_vis = faces[valid_f]
    if len(f_vis) == 0:
        return mask > 0
    # Subsample faces only if extremely dense so rasterization stays < 5 ms
    if len(f_vis) > 6000:
        step = max(1, len(f_vis) // 6000)
        f_vis = f_vis[::step]
    tris = np.round(uv[f_vis]).astype(np.int32)
    # Filter triangles completely outside image bounds
    in_x = (tris[:, :, 0].max(axis=1) >= 0) & (tris[:, :, 0].min(axis=1) < img_w)
    in_y = (tris[:, :, 1].max(axis=1) >= 0) & (tris[:, :, 1].min(axis=1) < img_h)
    tris = tris[in_x & in_y]
    # Use per-triangle fillConvexPoly (union) instead of cv2.fillPoly(list(tris)),
    # because fillPoly applies even-odd parity across overlapping front/back triangles and hollows closed meshes!
    for tri in tris:
        cv2.fillConvexPoly(mask, tri, 1)
    return mask > 0


def compute_reprojection_coverage(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    T_world_object: np.ndarray,
    obj_masks_by_id: Mapping[str, np.ndarray],
    T_world_camera: np.ndarray,
    K: np.ndarray,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_positions: np.ndarray | None = None,
    keyframes_by_oid: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-object 2D SAM3 mask coverage & IoU at t=0, peak-motion frame, and final frame."""
    n_frames = int(T_world_object.shape[1])
    if n_frames == 0:
        return {}
    pj_names = list(passive_joint_names or ())
    results: dict[str, dict[str, Any]] = {}

    for oi, oid in enumerate(object_ids):
        masks = obj_masks_by_id.get(oid)
        if masks is None or len(masks) != n_frames:
            continue
        img_h, img_w = int(masks.shape[1]), int(masks.shape[2])
        v_loc, f_loc = load_obj_mesh(Path(object_meshes[oid]))

        areas = masks.reshape(n_frames, -1).sum(axis=1)
        override_kf = (keyframes_by_oid or {}).get(oid)
        if override_kf is not None:
            keyframes = sorted({int(f) for f in override_kf if 0 <= int(f) < n_frames and int(areas[int(f)]) >= 10})
        else:
            # Select keyframes: t=0, peak displacement frame, and last visible frame
            disp = np.linalg.norm(T_world_object[oi, :, :3, 3] - T_world_object[oi, 0:1, :3, 3], axis=-1)
            peak_f = int(np.argmax(disp))
            vis_frames = np.where(areas >= 30)[0]
            last_vis = int(vis_frames[-1]) if len(vis_frames) > 0 else n_frames - 1
            keyframes = sorted({f for f in (0, peak_f, last_vis) if 0 <= f < n_frames and int(areas[f]) >= 30})
        if not keyframes:
            results[oid] = {"mean_coverage": 0.0, "min_coverage": 0.0, "mean_iou": 0.0, "keyframes": {}}
            continue

        child_meshes: list[tuple[Mapping[str, Any], np.ndarray, np.ndarray, str]] = []
        for pspec in (articulated_parts_by_parent or {}).get(oid) or ():
            mrec = pspec.get("mesh")
            if isinstance(mrec, Mapping) and mrec.get("path") and Path(str(mrec["path"])).is_file():
                cv, cf = load_obj_mesh(Path(str(mrec["path"])))
                pid = str(pspec.get("id") or "part")
                child_meshes.append((pspec, cv, cf, f"rgb_part_joint_{oid}_{pid}"))

        kf_metrics: dict[str, dict[str, float]] = {}
        covs: list[float] = []
        ious: list[float] = []
        for t in keyframes:
            T_t = T_world_object[oi, t]
            vw = (v_loc @ T_t[:3, :3].T) + T_t[:3, 3][None, :]
            proj_m = _rasterize_mesh_silhouette(vw, f_loc, T_world_camera[t], K, img_h, img_w)
            for pspec, cv, cf, jname in child_meshes:
                qt = 0.0
                if passive_joint_positions is not None and jname in pj_names:
                    qt = float(passive_joint_positions[t, pj_names.index(jname)])
                Tc = compute_part_world_poses_from_spec(T_t, pspec, np.array([qt], dtype=np.float64))
                cvw = (cv @ Tc[:3, :3].T) + Tc[:3, 3][None, :]
                proj_m |= _rasterize_mesh_silhouette(cvw, cf, T_world_camera[t], K, img_h, img_w)

            gt_m = np.asarray(masks[t], dtype=bool)
            inter = int(np.sum(proj_m & gt_m))
            gt_a = int(np.sum(gt_m))
            union = int(np.sum(proj_m | gt_m))
            cov = float(inter) / float(max(1, gt_a))
            iou = float(inter) / float(max(1, union))
            covs.append(cov)
            ious.append(iou)
            kf_metrics[str(t)] = {"coverage": round(cov, 4), "iou": round(iou, 4)}

        results[oid] = {
            "mean_coverage": round(float(np.mean(covs)), 4),
            "min_coverage": round(float(np.min(covs)), 4),
            "mean_iou": round(float(np.mean(ious)), 4),
            "keyframes": kf_metrics,
        }
    return results


def _mask_bbox_diag(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0.0
    w_b = float(int(xs.max()) - int(xs.min()) + 1)
    h_b = float(int(ys.max()) - int(ys.min()) + 1)
    return float(math.hypot(w_b, h_b))


def _project_hand_occlusion_mask(
    *,
    hand_keypoints_21_world: np.ndarray | None,
    hands_valid: np.ndarray | None,
    frame_idx: int,
    T_wc_t: np.ndarray,
    K: np.ndarray,
    img_h: int,
    img_w: int,
) -> np.ndarray | None:
    """Build a conservative 2D convex-hull mask of valid projected hand keypoints at ``frame_idx``."""
    if hand_keypoints_21_world is None or hands_valid is None:
        return None
    kp = np.asarray(hand_keypoints_21_world, dtype=np.float64)
    hv = np.asarray(hands_valid, dtype=bool)
    if kp.ndim != 4 or frame_idx >= kp.shape[0] or hv.ndim != 2 or frame_idx >= hv.shape[1]:
        return None

    import cv2

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    T_cw = np.linalg.inv(np.asarray(T_wc_t, dtype=np.float64))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    any_drawn = False
    for hi in range(min(int(kp.shape[1]), int(hv.shape[0]))):
        if not bool(hv[hi, frame_idx]):
            continue
        pts_w = kp[frame_idx, hi]
        fin = np.all(np.isfinite(pts_w), axis=-1)
        if not np.any(fin):
            continue
        pts_c = (pts_w[fin] @ T_cw[:3, :3].T) + T_cw[:3, 3][None, :]
        front = pts_c[:, 2] > 1e-3
        if not np.any(front):
            continue
        pc = pts_c[front]
        u = np.round(fx * (pc[:, 0] / pc[:, 2]) + cx).astype(np.int32)
        v = np.round(fy * (pc[:, 1] / pc[:, 2]) + cy).astype(np.int32)
        pts_2d = np.stack([np.clip(u, 0, img_w - 1), np.clip(v, 0, img_h - 1)], axis=-1)
        if len(pts_2d) >= 3:
            hull = cv2.convexHull(pts_2d.reshape(-1, 1, 2))
            cv2.fillConvexPoly(mask, hull, 1)
            any_drawn = True
        else:
            for pu, pv in pts_2d:
                cv2.circle(mask, (int(pu), int(pv)), 8, 1, -1)
            any_drawn = True
    return (mask > 0) if any_drawn else None


def compute_multi_frame_silhouette_divergence(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    T_world_object: np.ndarray,
    obj_masks_by_id: Mapping[str, np.ndarray] | None,
    T_world_camera: np.ndarray | None,
    K: np.ndarray | None,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    hand_keypoints_21_world: np.ndarray | None = None,
    hands_valid: np.ndarray | None = None,
    confirmed_rigid_topology: Mapping[str, str] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Read-only multi-frame rigid-silhouette vs SAM3-mask divergence detector for structural articulation review.

    For each rigid (non-articulated, unconfirmed) object with valid t=0 alignment (``iou_t0 >= 0.35``):
      - Filters out candidate frames heavily occluded by projected valid hands (>= 35% of object mask),
        falling back to peak-displacement / peak-mask-extent frames if all frames have hand proximity.
      - Evaluates rigid-mesh rasterized silhouette ``proj_rigid(t)`` vs ``gt_mask(t)`` to compute:
          * ``iou_drop = max(0, iou_t0 - iou_peak)``
          * ``unexplained_extent_ratio = (diag(gt_t) / diag(proj_t)) / (diag(gt_t0) / diag(proj_t0))``
            (normalized by t=0 so camera-distance scaling and rigid rotations cancel out!).
      - Flags ONLY when ``iou_drop >= policy.scene_verifier_artic_review_iou_drop`` OR
        ``unexplained_extent_ratio >= policy.scene_verifier_artic_review_unexplained_extent_ratio``.
    """
    iou_drop_thresh = float(policy.scene_verifier_artic_review_iou_drop)
    ext_ratio_thresh = float(policy.scene_verifier_artic_review_unexplained_extent_ratio)
    base_out: dict[str, Any] = {
        "needed": False,
        "flagged_oids": [],
        "per_object": {},
        "iou_drop_threshold": iou_drop_thresh,
        "unexplained_extent_ratio_threshold": ext_ratio_thresh,
        "calibration_status": str(policy.traj_feasibility_calibration_status),
    }
    if not obj_masks_by_id or T_world_camera is None or K is None:
        return base_out

    T_arr = np.asarray(T_world_object, dtype=np.float64)
    T_wc = np.asarray(T_world_camera, dtype=np.float64)
    K_mat = np.asarray(K, dtype=np.float64)
    n_frames = int(T_arr.shape[1]) if T_arr.ndim == 4 else 0
    if n_frames < 2:
        return base_out

    confirmed_map = confirmed_rigid_topology or {}
    artic_map = articulated_parts_by_parent or {}
    hand_mask_cache: dict[tuple[int, int, int], np.ndarray | None] = {}

    flagged_oids: list[str] = []
    per_object: dict[str, dict[str, Any]] = {}

    for oi, oid in enumerate(object_ids):
        if artic_map.get(oid):
            per_object[oid] = {"flagged": False, "status": "skipped_articulated"}
            continue
        if oid in confirmed_map:
            per_object[oid] = {
                "flagged": False,
                "status": "skipped_confirmed_rigid",
                "reason": str(confirmed_map[oid]),
            }
            continue
        masks = obj_masks_by_id.get(oid)
        if masks is None or len(masks) != n_frames:
            per_object[oid] = {"flagged": False, "status": "skipped_no_masks"}
            continue
        masks_b = np.asarray(masks, dtype=bool)
        img_h, img_w = int(masks_b.shape[1]), int(masks_b.shape[2])
        areas = masks_b.reshape(n_frames, -1).sum(axis=1)
        if int(areas[0]) < 10:
            per_object[oid] = {"flagged": False, "status": "skipped_empty_t0_mask"}
            continue

        mesh_p = Path(str(object_meshes[oid]))
        if not mesh_p.is_file():
            per_object[oid] = {"flagged": False, "status": "skipped_missing_mesh"}
            continue
        v_loc, f_loc = load_obj_mesh(mesh_p)

        # Evaluate t=0 baseline alignment
        T0 = T_arr[oi, 0]
        vw0 = (v_loc @ T0[:3, :3].T) + T0[:3, 3][None, :]
        proj0 = _rasterize_mesh_silhouette(vw0, f_loc, T_wc[0], K_mat, img_h, img_w)
        gt0 = masks_b[0]
        inter0 = int(np.sum(proj0 & gt0))
        union0 = int(np.sum(proj0 | gt0))
        iou_t0 = float(inter0) / float(max(1, union0))
        diag_gt0 = _mask_bbox_diag(gt0)
        diag_proj0 = _mask_bbox_diag(proj0)
        t0_ext_ratio = diag_gt0 / max(diag_proj0, 1.0)

        min_t0_iou = float(policy.scene_verifier_artic_review_min_t0_iou)
        if iou_t0 < min_t0_iou or diag_proj0 <= 1.0:
            per_object[oid] = {
                "flagged": False,
                "status": "skipped_low_t0_iou",
                "iou_t0": round(iou_t0, 4),
            }
            continue

        cand_frames = [int(t) for t in range(1, n_frames) if int(areas[t]) >= 10]
        if not cand_frames:
            per_object[oid] = {
                "flagged": False,
                "status": "skipped_no_motion_masks",
                "iou_t0": round(iou_t0, 4),
            }
            continue

        # Filter out frames where projected valid hand keypoints cover >= 35% of the object mask
        # OR >= 35% of the projected rigid-mesh 2D bbox (catches hand-cutout SAM3 masks too!).
        v_lo, v_hi = np.min(v_loc, axis=0), np.max(v_loc, axis=0)
        corners_loc = np.array(
            [[x, y, z] for x in (v_lo[0], v_hi[0]) for y in (v_lo[1], v_hi[1]) for z in (v_lo[2], v_hi[2])],
            dtype=np.float64,
        )
        fx_k, fy_k, cx_k, cy_k = float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])
        non_hand_frames: list[int] = []
        for t in cand_frames:
            ckey = (t, img_h, img_w)
            if ckey not in hand_mask_cache:
                hand_mask_cache[ckey] = _project_hand_occlusion_mask(
                    hand_keypoints_21_world=hand_keypoints_21_world,
                    hands_valid=hands_valid,
                    frame_idx=t,
                    T_wc_t=T_wc[t],
                    K=K_mat,
                    img_h=img_h,
                    img_w=img_w,
                )
            hm = hand_mask_cache[ckey]
            if hm is None:
                non_hand_frames.append(t)
            else:
                ov_gt = float(np.sum(masks_b[t] & hm)) / float(max(1, int(areas[t])))
                ov_box = 0.0
                Tt = T_arr[oi, t]
                cw = (corners_loc @ Tt[:3, :3].T) + Tt[:3, 3][None, :]
                T_cw = np.linalg.inv(T_wc[t])
                cc = (cw @ T_cw[:3, :3].T) + T_cw[:3, 3][None, :]
                front_c = cc[:, 2] > 1e-3
                if np.any(front_c):
                    uc = fx_k * (cc[front_c, 0] / cc[front_c, 2]) + cx_k
                    vc = fy_k * (cc[front_c, 1] / cc[front_c, 2]) + cy_k
                    x0 = max(0, int(math.floor(float(np.min(uc)))))
                    x1 = min(img_w, int(math.ceil(float(np.max(uc)))) + 1)
                    y0 = max(0, int(math.floor(float(np.min(vc)))))
                    y1 = min(img_h, int(math.ceil(float(np.max(vc)))) + 1)
                    if x1 > x0 and y1 > y0:
                        box_area = (x1 - x0) * (y1 - y0)
                        ov_box = float(np.sum(hm[y0:y1, x0:x1])) / float(max(1, box_area))
                max_hand_occ = float(policy.scene_verifier_artic_review_max_hand_occlusion)
                if max(ov_gt, ov_box) < max_hand_occ:
                    non_hand_frames.append(t)

        used_fallback = len(non_hand_frames) == 0
        pool = non_hand_frames if non_hand_frames else cand_frames

        # Choose smart representative candidate frames from pool (up to 8 frames for fast exact rasterization)
        diags_pool = {t: _mask_bbox_diag(masks_b[t]) for t in pool}
        disp_all = np.linalg.norm(T_arr[oi, :, :3, 3] - T_arr[oi, 0:1, :3, 3], axis=-1)
        symdiff_pool = {t: int(np.sum(masks_b[t] ^ gt0)) for t in pool}

        eval_set: set[int] = {
            max(pool, key=lambda t: diags_pool[t]),
            max(pool, key=lambda t: int(areas[t])),
            max(pool, key=lambda t: float(disp_all[t])),
            max(pool, key=lambda t: symdiff_pool[t]),
            pool[-1],
        }
        if len(pool) > 3:
            for idx in np.linspace(0, len(pool) - 1, min(4, len(pool))).round().astype(int):
                eval_set.add(pool[int(idx)])
        eval_frames = sorted(eval_set)

        best_t = eval_frames[0]
        best_iou = iou_t0
        best_iou_drop = 0.0
        best_ext_ratio = 1.0
        best_severity = -1.0

        for t in eval_frames:
            Tt = T_arr[oi, t]
            vwt = (v_loc @ Tt[:3, :3].T) + Tt[:3, 3][None, :]
            proj_t = _rasterize_mesh_silhouette(vwt, f_loc, T_wc[t], K_mat, img_h, img_w)
            gt_t = masks_b[t]
            inter_t = int(np.sum(proj_t & gt_t))
            union_t = int(np.sum(proj_t | gt_t))
            iou_t = float(inter_t) / float(max(1, union_t))
            iou_drop_t = max(0.0, iou_t0 - iou_t)
            diag_gt_t = diags_pool[t]
            diag_proj_t = _mask_bbox_diag(proj_t)
            raw_ext_t = diag_gt_t / max(diag_proj_t, 1.0)
            ext_ratio_t = raw_ext_t / max(t0_ext_ratio, 1e-6)

            sev = max(
                iou_drop_t / max(iou_drop_thresh, 1e-6),
                max(0.0, ext_ratio_t - 1.0) / max(ext_ratio_thresh - 1.0, 1e-6),
            )
            if sev > best_severity:
                best_severity = sev
                best_t = int(t)
                best_iou = iou_t
                best_iou_drop = iou_drop_t
                best_ext_ratio = ext_ratio_t

        flagged = bool(best_iou_drop >= iou_drop_thresh or best_ext_ratio >= ext_ratio_thresh)
        if flagged:
            flagged_oids.append(oid)
        per_object[oid] = {
            "flagged": flagged,
            "status": "flagged_for_review" if flagged else "consistent_rigid",
            "iou_t0": round(iou_t0, 4),
            "peak_frame": int(best_t),
            "iou_peak": round(best_iou, 4),
            "iou_drop": round(best_iou_drop, 4),
            "unexplained_extent_ratio": round(best_ext_ratio, 4),
            "used_hand_occlusion_fallback": used_fallback,
            "evaluated_frames": eval_frames,
        }

    return {
        "needed": len(flagged_oids) > 0,
        "flagged_oids": flagged_oids,
        "per_object": per_object,
        "iou_drop_threshold": iou_drop_thresh,
        "unexplained_extent_ratio_threshold": ext_ratio_thresh,
        "calibration_status": str(policy.traj_feasibility_calibration_status),
    }


def _run_250hz_readonly_sweep(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    object_coacd_hulls: Mapping[str, Sequence[str]],
    T_world_object: np.ndarray,
    timestamps_s: np.ndarray | None,
    deployment: Mapping[str, Any] | None,
    phys: PhysicsGateParams,
    object_masses_kg: Mapping[str, float] | None = None,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    child_coacd_hulls: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_positions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Read-only 250 Hz SO(3) SLERP + passive-joint trajectory penetration sweep."""
    n_obj, n_frames = int(T_world_object.shape[0]), int(T_world_object.shape[1])
    T0_map = {oid: T_world_object[oi, 0] for oi, oid in enumerate(object_ids)}
    xml, meta = build_pure_object_scene_xml(
        object_ids=object_ids,
        object_meshes=object_meshes,
        object_coacd_hulls=object_coacd_hulls,
        T_world_object_t0=T0_map,
        deployment=deployment,
        phys=phys,
        object_masses_kg=object_masses_kg,
        articulated_parts_by_parent=articulated_parts_by_parent,
        child_coacd_hulls=child_coacd_hulls,
        fixed_object_ids=set(),
        include_visual_geoms=False,
        include_worktop=True,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    if timestamps_s is not None and len(timestamps_s) == n_frames and n_frames >= 2:
        ts = np.asarray(timestamps_s, dtype=np.float64) - float(timestamps_s[0])
        dur = float(ts[-1])
    else:
        ts = np.arange(n_frames, dtype=np.float64) / 30.0
        dur = float(ts[-1]) if n_frames > 1 else 0.0

    dt_eval = float(phys.timestep_s)
    if n_frames <= 1 or dur <= 1e-6:
        sample_ts = np.array([0.0], dtype=np.float64)
    else:
        n_samp = max(n_frames, int(math.ceil(dur / max(dt_eval, 1e-4))) + 1)
        sample_ts = np.linspace(0.0, dur, n_samp, dtype=np.float64)

    # Precompute SLERP interpolators per object
    slerps: list[Slerp | None] = []
    for oi in range(n_obj):
        if n_frames >= 2 and dur > 1e-6:
            rots = Rotation.from_matrix(T_world_object[oi, :, :3, :3])
            slerps.append(Slerp(ts, rots))
        else:
            slerps.append(None)

    max_pen = 0.0
    worst_t_s: float = 0.0
    worst_pair: list[str] | None = None
    max_static_pen = 0.0
    worst_static_t_s: float = 0.0
    worst_static_pair: list[str] | None = None
    max_obj_pen = 0.0
    worst_obj_t_s: float = 0.0
    worst_obj_pair: list[str] | None = None
    steps_eval = 0

    for t_s in sample_ts:
        T_frame: dict[str, np.ndarray] = {}
        for oi, oid in enumerate(object_ids):
            if slerps[oi] is None:
                T_frame[oid] = T_world_object[oi, 0]
            else:
                T_i = np.eye(4, dtype=np.float64)
                T_i[:3, :3] = slerps[oi]([float(t_s)]).as_matrix()[0]
                for ax in range(3):
                    T_i[ax, 3] = float(np.interp(t_s, ts, T_world_object[oi, :, ax, 3]))
                T_frame[oid] = T_i

        q_frame: np.ndarray | None = None
        if passive_joint_positions is not None and passive_joint_positions.shape[1] > 0:
            if n_frames >= 2 and dur > 1e-6:
                q_frame = np.array(
                    [float(np.interp(t_s, ts, passive_joint_positions[:, col])) for col in range(passive_joint_positions.shape[1])],
                    dtype=np.float64,
                )
            else:
                q_frame = passive_joint_positions[0]

        _set_model_state_at_frame(
            model,
            data,
            meta,
            object_ids=object_ids,
            T_poses=T_frame,
            passive_joint_names=passive_joint_names,
            passive_joint_q=q_frame,
        )
        steps_eval += 1
        contacts = _extract_contacts(model, data, meta)
        for c in contacts:
            d_m = float(c["depth_m"])
            ba, bb = str(c["body_a"]), str(c["body_b"])
            if d_m > max_pen:
                max_pen = d_m
                worst_t_s = float(t_s)
                worst_pair = [ba, bb]
            if ba == "worktop" or bb == "worktop":
                if d_m > max_static_pen:
                    max_static_pen = d_m
                    worst_static_t_s = float(t_s)
                    worst_static_pair = [ba, bb]
            else:
                if d_m > max_obj_pen:
                    max_obj_pen = d_m
                    worst_obj_t_s = float(t_s)
                    worst_obj_pair = [ba, bb]

    return {
        "steps": steps_eval,
        "eval_dt_s": dt_eval,
        "max_traj_pen_m": round(float(max_pen), 6),
        "worst_time_s": round(float(worst_t_s), 4),
        "worst_pair": worst_pair,
        "max_traj_static_pen_m": round(float(max_static_pen), 6),
        "worst_static_time_s": round(float(worst_static_t_s), 4),
        "worst_static_pair": worst_static_pair,
        "max_traj_obj_pen_m": round(float(max_obj_pen), 6),
        "worst_obj_time_s": round(float(worst_obj_t_s), 4),
        "worst_obj_pair": worst_obj_pair,
    }


def _run_articulation_probe_for_object(
    *,
    oid: str,
    object_mesh: str,
    object_coacd_hulls: Sequence[str],
    parts: Sequence[Mapping[str, Any]],
    child_coacd_hulls: Mapping[str, Sequence[str]],
    passive_joint_names: Sequence[str] | None,
    passive_joint_q0: np.ndarray | None,
    deployment: Mapping[str, Any] | None,
    phys: PhysicsGateParams,
    object_mass_kg: float | None = None,
) -> dict[str, Any]:
    """Run fixed-base full-range [q_min, q_max] self-collision & passive-joint mobility probe for one object."""
    probe_cfg = AssetProbeConfig(penetration_bound_m=phys.object_penetration_bound_m)
    xml, meta = build_pure_object_scene_xml(
        object_ids=[oid],
        object_meshes={oid: object_mesh},
        object_coacd_hulls={oid: object_coacd_hulls},
        T_world_object_t0={oid: np.eye(4, dtype=np.float64)},
        deployment=deployment,
        phys=phys,
        object_masses_kg={oid: object_mass_kg} if object_mass_kg else None,
        articulated_parts_by_parent={oid: parts},
        child_coacd_hulls={oid: child_coacd_hulls},
        fixed_object_ids={oid},
        include_visual_geoms=False,
        include_worktop=False,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    q_base = np.asarray(model.qpos0, dtype=np.float64).copy()
    pj_names = list(passive_joint_names or ())
    for pspec in parts:
        pid = str(pspec.get("id") or "part")
        can_jn = f"rgb_part_joint_{oid}_{pid}"
        safe_jn = meta["joint_name_map"].get(can_jn)
        if not safe_jn:
            continue
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, safe_jn))
        if jid >= 0 and passive_joint_q0 is not None and can_jn in pj_names:
            q_base[int(model.jnt_qposadr[jid])] = float(passive_joint_q0[pj_names.index(can_jn)])

    parent_body = meta["oid_to_body"][oid]
    all_part_bodies = [meta["part_body_map"][(oid, str(p.get("id") or "part"))] for p in parts if (oid, str(p.get("id") or "part")) in meta["part_body_map"]]

    joints_report: list[dict[str, Any]] = []
    passed = True
    for pspec in parts:
        mech = pspec.get("mechanism") if isinstance(pspec.get("mechanism"), Mapping) else {}
        if mech.get("type") != "joint":
            continue
        pid = str(pspec.get("id") or "part")
        can_jn = f"rgb_part_joint_{oid}_{pid}"
        safe_jn = meta["joint_name_map"].get(can_jn)
        if not safe_jn:
            continue
        cname = meta["part_body_map"][(oid, pid)]
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, safe_jn))
        qadr = int(model.jnt_qposadr[jid])
        lo, hi = float(mech["range"][0]), float(mech["range"][1])
        qs = np.linspace(lo, hi, max(3, int(probe_cfg.articulation_sweep_samples)), dtype=np.float64)

        partners = [b for b in all_part_bodies if b != cname]
        if not bool(mech.get("exclude_parent_collision", True)):
            partners.append(parent_body)

        max_self_pen = 0.0
        for qv in qs:
            q_vec = q_base.copy()
            q_vec[qadr] = float(qv)
            for pb in partners:
                clr = audit_body_pair_clearance(model, pb, cname, qpos=q_vec)
                max_self_pen = max(max_self_pen, float(clr.get("max_penetration_m") or 0.0))

        q_mid = q_base.copy()
        q_mid[qadr] = 0.5 * (lo + hi)
        mob = audit_passive_joint_mobility(
            model,
            safe_jn,
            qpos_init=q_mid,
            min_coverage_fraction=float(probe_cfg.min_mobility_fraction),
        )
        j_ok = bool(max_self_pen <= float(phys.object_penetration_bound_m) and bool(mob.get("ok", False)))
        if not j_ok:
            passed = False
        joints_report.append(
            {
                "joint_name": can_jn,
                "joint_type": str(mech.get("joint_type") or "hinge"),
                "range": [round(lo, 6), round(hi, 6)],
                "passed": j_ok,
                "max_self_penetration_m": round(float(max_self_pen), 6),
                "mobility_fraction": round(float(mob.get("coverage_fraction", 0.0)), 4),
                "mobility_ok": bool(mob.get("ok", False)),
            }
        )

    return {"passed": passed, "n_joints": len(joints_report), "joints": joints_report}


def verify_pure_object_scene(
    *,
    object_ids: Sequence[str],
    object_meshes: Mapping[str, str],
    T_world_object: np.ndarray,
    deployment: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    object_coacd_hulls: Mapping[str, Sequence[str]] | None = None,
    object_masses_kg: Mapping[str, float] | None = None,
    articulated_parts_by_parent: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    child_coacd_hulls: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    passive_joint_names: Sequence[str] | None = None,
    passive_joint_positions: np.ndarray | None = None,
    timestamps_s: np.ndarray | None = None,
    hand_keypoints_21_world: np.ndarray | None = None,
    hands_valid: np.ndarray | None = None,
    initial_support_modes: Mapping[str, str] | None = None,
    obj_masks_by_id: Mapping[str, np.ndarray] | None = None,
    T_world_camera: np.ndarray | None = None,
    K: np.ndarray | None = None,
    baseline_reproj: Mapping[str, Mapping[str, Any]] | None = None,
    has_contact_span: bool = True,
    ops_log: Sequence[Mapping[str, Any]] | None = None,
    scene_agent_cost: Mapping[str, Any] | None = None,
    scene_agent_unavailable_reason: str | None = None,
    confirmed_rigid_topology: Mapping[str, str] | None = None,
    cavity_cache_dir: str | Path | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Strictly read-only pure-object MuJoCo scene verification (Stage F SSOT)."""
    oids = [str(o) for o in object_ids]
    T_arr = np.asarray(T_world_object, dtype=np.float64)
    if T_arr.ndim != 4 or T_arr.shape[0] != len(oids) or T_arr.shape[2:] != (4, 4):
        raise ValueError(f"Invalid T_world_object shape {T_arr.shape} for {len(oids)} objects")

    phys = resolve_physics_gate_params_from_deployment(deployment)
    hard_failures: list[str] = []
    advisory_warnings: list[str] = []

    if not oids:
        hard_failures.append("empty_object_list")
    if not np.all(np.isfinite(T_arr)):
        hard_failures.append("nonfinite_object_poses")
    if passive_joint_positions is not None and not np.all(np.isfinite(passive_joint_positions)):
        hard_failures.append("nonfinite_passive_joint_positions")

    if hard_failures:
        report = {
            "schema": "pass1.recon.physics_verification.v2",
            "hard_passed": False,
            "hard_failures": hard_failures,
            "advisory_warnings": advisory_warnings,
            "has_contact_span": bool(has_contact_span),
            "physics_steps": 0,
            "physics_gate_params": phys.to_dict(),
            "t0_contacts": {"max_t0_pen_m": None, "contacts": []},
            "t0_settle": {},
            "traj_250hz": {},
            "traj_gravity": {
                "checked": False,
                "reason": "early_hard_failure",
                "violations": [],
                "rest_drift_violations": [],
                "rest_plateaus": [],
                "unsettled_rest_plateaus": [],
                "n_unsettled_rest_plateaus": 0,
            },
            "reproj_2d": {},
            "structural_articulation_review": {
                "needed": False,
                "flagged_oids": [],
                "per_object": {},
                "iou_drop_threshold": float(policy.scene_verifier_artic_review_iou_drop),
                "unexplained_extent_ratio_threshold": float(policy.scene_verifier_artic_review_unexplained_extent_ratio),
                "calibration_status": str(policy.traj_feasibility_calibration_status),
            },
            "per_object_probes": {},
            "ops_log": list(ops_log or ()),
            "scene_agent_cost": dict(scene_agent_cost or {}),
            "scene_agent_unavailable_reason": scene_agent_unavailable_reason,
            "cost_tuple": [len(hard_failures), 999.0, 999.0, 999.0, 999.0, 0.0],
        }
        if output_dir is not None:
            out_p = Path(output_dir).resolve()
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "PHYSICS_VERIFICATION.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return report

    # Structural hand-contact / finiteness checks that do NOT block pure-object diagnostics
    if not bool(has_contact_span):
        hard_failures.append("zero_hand_object_contact_span")
    if hand_keypoints_21_world is not None:
        kp_arr = np.asarray(hand_keypoints_21_world, dtype=np.float64)
        if kp_arr.ndim == 4 and kp_arr.shape[0] > 0:
            hv_arr = (
                np.asarray(hands_valid, dtype=bool)
                if hands_valid is not None
                else np.ones((kp_arr.shape[1], kp_arr.shape[0]), dtype=bool)
            )
            bad_kp = False
            for h_i in range(min(int(kp_arr.shape[1]), int(hv_arr.shape[0]))):
                valid_f = hv_arr[h_i, : int(kp_arr.shape[0])]
                if bool(np.any(valid_f)) and not bool(np.all(np.isfinite(kp_arr[: len(valid_f), h_i][valid_f]))):
                    bad_kp = True
                    break
            if bad_kp:
                hard_failures.append("non_finite_hand_keypoints")

    with tempfile.TemporaryDirectory(prefix="spline_scene_verify_") as tmp_s:
        work_dir = Path(output_dir).resolve() if output_dir is not None else Path(tmp_s)
        work_dir.mkdir(parents=True, exist_ok=True)

        # 1. Ensure SSOT CoACD hulls
        hulls_by_oid, chulls_by_oid = _ensure_ssot_coacd_hulls(
            object_ids=oids,
            object_meshes=object_meshes,
            object_coacd_hulls=object_coacd_hulls,
            articulated_parts_by_parent=articulated_parts_by_parent,
            child_coacd_hulls=child_coacd_hulls,
            deployment=deployment,
            work_dir=work_dir,
            policy=policy,
        )

        # 2. Single-asset cavity & articulation probes (content-addressed cache avoids redundant 3-ray scans)
        probe_cfg = AssetProbeConfig(penetration_bound_m=phys.object_penetration_bound_m)
        eff_cavity_cache: Path | None = (
            Path(cavity_cache_dir).resolve()
            if cavity_cache_dir is not None
            else (work_dir / ".cavity_probe_cache" if output_dir is not None else None)
        )
        per_object_probes: dict[str, Any] = {}
        pj_q0 = (
            np.asarray(passive_joint_positions[0], dtype=np.float64)
            if (passive_joint_positions is not None and len(passive_joint_positions) > 0)
            else None
        )
        for oid in oids:
            vis_v, vis_f = load_obj_mesh(Path(object_meshes[oid]))
            cav = probe_mesh_cavity(
                vis_v,
                vis_f,
                hulls_by_oid[oid],
                config=probe_cfg,
                cache_dir=eff_cavity_cache,
            )
            if not cav["passed"]:
                hard_failures.append(
                    f"cavity_sealed:{oid}:blocked={cav.get('blocked_fraction')}:bloat={cav.get('exterior_bloat_max_m')}m"
                )
            parts = (articulated_parts_by_parent or {}).get(oid) or ()
            artic_probe: dict[str, Any] = {"passed": True, "n_joints": 0, "joints": []}
            if parts:
                artic_probe = _run_articulation_probe_for_object(
                    oid=oid,
                    object_mesh=object_meshes[oid],
                    object_coacd_hulls=hulls_by_oid[oid],
                    parts=parts,
                    child_coacd_hulls=chulls_by_oid.get(oid) or {},
                    passive_joint_names=passive_joint_names,
                    passive_joint_q0=pj_q0,
                    deployment=deployment,
                    phys=phys,
                    object_mass_kg=(object_masses_kg or {}).get(oid),
                )
                if not artic_probe["passed"]:
                    hard_failures.append(f"articulation_probe_failed:{oid}")
            per_object_probes[oid] = {
                "cavity_probe": cav,
                "articulation_probe": artic_probe,
                "coacd_hull_count": len(hulls_by_oid[oid]),
            }

        # 3. t=0 static contact audit (exact initial state)
        T0_map = {oid: T_arr[oi, 0] for oi, oid in enumerate(oids)}
        xml_t0, meta_t0 = build_pure_object_scene_xml(
            object_ids=oids,
            object_meshes=object_meshes,
            object_coacd_hulls=hulls_by_oid,
            T_world_object_t0=T0_map,
            deployment=deployment,
            phys=phys,
            object_masses_kg=object_masses_kg,
            articulated_parts_by_parent=articulated_parts_by_parent,
            child_coacd_hulls=chulls_by_oid,
            fixed_object_ids=set(),
            include_visual_geoms=False,
            include_worktop=True,
        )
        m_t0 = mujoco.MjModel.from_xml_string(xml_t0)
        d_t0 = mujoco.MjData(m_t0)
        _set_model_state_at_frame(
            m_t0,
            d_t0,
            meta_t0,
            object_ids=oids,
            T_poses=T0_map,
            passive_joint_names=passive_joint_names,
            passive_joint_q=pj_q0,
        )
        t0_contacts_list = _extract_contacts(m_t0, d_t0, meta_t0)
        max_t0_pen = float(t0_contacts_list[0]["depth_m"]) if t0_contacts_list else 0.0
        if max_t0_pen > float(phys.static_penetration_limit_m):
            c0 = t0_contacts_list[0]
            hard_failures.append(
                f"t0_penetration:{c0['body_a']}_vs_{c0['body_b']}:"
                f"{max_t0_pen * 1000.0:.2f}mm>{phys.static_penetration_limit_m * 1000.0:.2f}mm"
            )
        elif max_t0_pen > float(phys.initial_penetration_tolerance_m):
            advisory_warnings.append(
                f"t0_penetration_above_init_tol:{max_t0_pen * 1000.0:.2f}mm>"
                f"{phys.initial_penetration_tolerance_m * 1000.0:.2f}mm"
            )

        # 4. 3 s pure-object damped settle (freezing t=0 hand-held airborne objects)
        held_t0 = detect_t0_hand_held_objects(
            object_ids=oids,
            object_meshes=object_meshes,
            T_world_object=T_arr,
            hand_keypoints_21_world=hand_keypoints_21_world,
            hands_valid=hands_valid,
            initial_support_modes=initial_support_modes,
            articulated_parts_by_parent=articulated_parts_by_parent,
            passive_joint_names=passive_joint_names,
            passive_joint_positions=passive_joint_positions,
            timestamps_s=timestamps_s,
            support_search_distance_m=phys.initial_support_search_distance_m,
            stationary_position_tolerance_m=phys.stationary_position_tolerance_m,
            stationary_rotation_tolerance_rad=phys.stationary_rotation_tolerance_rad,
            opening_window_s=phys.initial_settle_damping_time_s,
        )
        settle_res = run_pure_object_settle(
            object_ids=oids,
            object_meshes=object_meshes,
            object_coacd_hulls=hulls_by_oid,
            T_world_object_t0=T0_map,
            deployment=deployment,
            phys=phys,
            object_masses_kg=object_masses_kg,
            articulated_parts_by_parent=articulated_parts_by_parent,
            child_coacd_hulls=chulls_by_oid,
            passive_joint_names=passive_joint_names,
            passive_joint_q0=pj_q0,
            hand_held_object_ids=held_t0,
        )
        if not settle_res["finite_ok"]:
            hard_failures.append("settle_nonfinite")
        else:
            if float(settle_res["max_settle_pen_m"]) > float(phys.initial_settled_penetration_limit_m):
                hard_failures.append(
                    f"settle_penetration:{settle_res['max_settle_pen_m'] * 1000.0:.2f}mm>"
                    f"{phys.initial_settled_penetration_limit_m * 1000.0:.2f}mm"
                )
            if float(settle_res["max_settle_drift_m"]) > float(phys.initial_max_translation_correction_m):
                worst_oid = max(
                    settle_res["per_object_trans_drift_m"],
                    key=lambda k: settle_res["per_object_trans_drift_m"][k],
                )
                hard_failures.append(
                    f"settle_translation_drift:{worst_oid}:{settle_res['max_settle_drift_m'] * 1000.0:.2f}mm>"
                    f"{phys.initial_max_translation_correction_m * 1000.0:.2f}mm"
                )
            if float(settle_res["max_settle_rot_rad"]) > float(phys.initial_max_rotation_correction_rad):
                worst_oid = max(
                    settle_res["per_object_rot_drift_rad"],
                    key=lambda k: settle_res["per_object_rot_drift_rad"][k],
                )
                hard_failures.append(
                    f"settle_rotation_drift:{worst_oid}:{settle_res['max_settle_rot_rad']:.4f}rad>"
                    f"{phys.initial_max_rotation_correction_rad:.4f}rad"
                )
            if float(settle_res.get("max_settle_joint_rad", 0.0)) > float(phys.initial_max_joint_correction_rad):
                worst_jn = max(
                    settle_res["per_joint_hinge_drift_rad"],
                    key=lambda k: settle_res["per_joint_hinge_drift_rad"][k],
                )
                hard_failures.append(
                    f"settle_joint_drift:{worst_jn}:{settle_res['max_settle_joint_rad']:.4f}rad>"
                    f"{phys.initial_max_joint_correction_rad:.4f}rad"
                )
            if float(settle_res.get("max_settle_slide_m", 0.0)) > float(phys.initial_max_slide_correction_m):
                worst_jn = max(
                    settle_res["per_joint_slide_drift_m"],
                    key=lambda k: settle_res["per_joint_slide_drift_m"][k],
                )
                hard_failures.append(
                    f"settle_slide_drift:{worst_jn}:{settle_res['max_settle_slide_m'] * 1000.0:.2f}mm>"
                    f"{phys.initial_max_slide_correction_m * 1000.0:.2f}mm"
                )
            if (
                settle_res["end_lin_vel_m_s"] is not None
                and float(settle_res["end_lin_vel_m_s"]) > float(phys.initial_settle_linear_speed_tol_m_s)
            ):
                hard_failures.append(
                    f"settle_unsettled_lin_vel:{settle_res['end_lin_vel_m_s']:.4f}m/s>"
                    f"{phys.initial_settle_linear_speed_tol_m_s:.4f}m/s"
                )
            if (
                settle_res["end_ang_vel_rad_s"] is not None
                and float(settle_res["end_ang_vel_rad_s"]) > float(phys.initial_settle_angular_speed_tol_rad_s)
            ):
                hard_failures.append(
                    f"settle_unsettled_ang_vel:{settle_res['end_ang_vel_rad_s']:.4f}rad/s>"
                    f"{phys.initial_settle_angular_speed_tol_rad_s:.4f}rad/s"
                )

        # 5. 250 Hz read-only trajectory sweep (SSOT bounds matching pass1/bimanual_reference.py:692-693:
        #    worktop static contacts -> phys.static_penetration_limit_m; object-object -> phys.object_penetration_bound_m)
        traj_res = _run_250hz_readonly_sweep(
            object_ids=oids,
            object_meshes=object_meshes,
            object_coacd_hulls=hulls_by_oid,
            T_world_object=T_arr,
            timestamps_s=timestamps_s,
            deployment=deployment,
            phys=phys,
            object_masses_kg=object_masses_kg,
            articulated_parts_by_parent=articulated_parts_by_parent,
            child_coacd_hulls=chulls_by_oid,
            passive_joint_names=passive_joint_names,
            passive_joint_positions=passive_joint_positions,
        )
        max_traj_pen = float(traj_res["max_traj_pen_m"])
        max_traj_static_pen = float(traj_res.get("max_traj_static_pen_m", 0.0))
        max_traj_obj_pen = float(traj_res.get("max_traj_obj_pen_m", 0.0))
        if max_traj_static_pen > float(phys.static_penetration_limit_m):
            wp = traj_res.get("worst_static_pair") or ["worktop", "?"]
            hard_failures.append(
                f"traj_250hz_static_penetration:{wp[0]}_vs_{wp[1]}@t={traj_res['worst_static_time_s']}s:"
                f"{max_traj_static_pen * 1000.0:.2f}mm>{phys.static_penetration_limit_m * 1000.0:.2f}mm"
            )
        if max_traj_obj_pen > float(phys.object_penetration_bound_m):
            wp = traj_res.get("worst_obj_pair") or ["?", "?"]
            hard_failures.append(
                f"traj_250hz_penetration:{wp[0]}_vs_{wp[1]}@t={traj_res['worst_obj_time_s']}s:"
                f"{max_traj_obj_pen * 1000.0:.2f}mm>{phys.object_penetration_bound_m * 1000.0:.2f}mm"
            )

        # 5b. Read-only Newtonian trajectory gravity / anti-levitation audit (SSOT with Stage-3 support_graph)
        traj_gravity = audit_trajectory_gravity_support(
            object_ids=oids,
            object_meshes=object_meshes,
            T_world_object=T_arr,
            timestamps_s=timestamps_s,
            hand_keypoints_21_world=hand_keypoints_21_world,
            hands_valid=hands_valid,
            phys=phys,
            articulated_parts_by_parent=articulated_parts_by_parent,
            passive_joint_names=passive_joint_names,
            passive_joint_positions=passive_joint_positions,
            T_world_camera=T_world_camera,
            policy=policy,
        )
        for v in traj_gravity.get("violations") or ():
            sup_ent = str((v.get("nearest_support_below") or {}).get("entity") or "worktop")
            gap_mm = float(v.get("vertical_gap_m") or 0.0) * 1000.0
            hd_mm = (
                f"{float(v['min_hand_dist_m']) * 1000.0:.0f}mm"
                if v.get("min_hand_dist_m") is not None
                else "none"
            )
            hard_failures.append(
                f"unexplained_levitation:{v['oid']}@t={float(v['t_start_s']):.2f}..{float(v['t_end_s']):.2f}s:"
                f"gap={gap_mm:.1f}mm_above_{sup_ent},min_hand={hd_mm}"
            )
        for v in traj_gravity.get("rest_drift_violations") or ():
            pos_mm = float(v.get("max_pos_drift_m") or 0.0) * 1000.0
            pos_b_mm = float(v.get("pos_bound_m") or phys.object_translation_bound_m) * 1000.0
            rot_r = float(v.get("max_rot_drift_rad") or 0.0)
            rot_b = float(v.get("rot_bound_rad") or phys.object_rotation_bound_rad)
            hd_mm = (
                f"{float(v['min_hand_dist_m']) * 1000.0:.0f}mm"
                if v.get("min_hand_dist_m") is not None
                else "none"
            )
            hard_failures.append(
                f"unforced_rest_drift:{v['oid']}@t={float(v['t_start_s']):.2f}..{float(v['t_end_s']):.2f}s:"
                f"pos={pos_mm:.1f}mm/{pos_b_mm:.0f}mm,rot={rot_r:.2f}rad/{rot_b:.2f}rad,min_hand={hd_mm}"
            )

        # 5c. Native MuJoCo passive equilibrium audit on every unheld stationary rest plateau not already
        # settled by t0_settle (SSOT parity with t0_settle: catches objects hovering 10-15mm above an edited
        # container floor, unstable tilts, articulated child joint snaps, and held_t0/t=0 blind spots!).
        unsettled_rest_plateaus: list[dict[str, Any]] = []
        pl_settle_steps = 0
        for pl in traj_gravity.get("rest_plateaus") or ():
            pl_oid = str(pl["oid"])
            af = int(pl["anchor_frame"])
            if pl_oid not in oids or af < 0 or af >= T_arr.shape[1]:
                continue
            # Skip t=0-anchored plateaus already actively settled by t0_settle (NOT held_t0!)
            if int(pl["frame_start"]) == 0 and pl_oid not in held_t0:
                continue
            T_af_map = {o: T_arr[idx_o, af] for idx_o, o in enumerate(oids)}
            pj_q_af = (
                passive_joint_positions[af]
                if (passive_joint_positions is not None and af < len(passive_joint_positions))
                else None
            )
            pl_settle = run_pure_object_settle(
                object_ids=oids,
                object_meshes=object_meshes,
                object_coacd_hulls=hulls_by_oid,
                T_world_object_t0=T_af_map,
                deployment=deployment,
                phys=phys,
                object_masses_kg=object_masses_kg,
                articulated_parts_by_parent=articulated_parts_by_parent,
                child_coacd_hulls=chulls_by_oid,
                passive_joint_names=passive_joint_names,
                passive_joint_q0=pj_q_af,
                hand_held_object_ids=set(oids) - {pl_oid},
            )
            pl_settle_steps += int(pl_settle.get("steps") or 0)
            pl_td = float(pl_settle.get("per_object_trans_drift_m", {}).get(pl_oid, 0.0))
            pl_rd = float(pl_settle.get("per_object_rot_drift_rad", {}).get(pl_oid, 0.0))
            pl_jd = float(pl_settle.get("max_settle_joint_rad", 0.0))
            pl_sd = float(pl_settle.get("max_settle_slide_m", 0.0))
            pl_pen = float(pl_settle.get("per_object_max_settle_pen_m", {}).get(pl_oid, 0.0))
            pl_lv = pl_settle.get("end_lin_vel_m_s")
            pl_av = pl_settle.get("end_ang_vel_rad_s")
            pl_reasons: list[str] = []
            if not pl_settle.get("finite_ok"):
                pl_reasons.append("nonfinite")
            else:
                if pl_td > float(phys.initial_max_translation_correction_m) + 1e-9:
                    pl_reasons.append(
                        f"drift={pl_td * 1000.0:.1f}mm>{float(phys.initial_max_translation_correction_m) * 1000.0:.1f}mm"
                    )
                if pl_rd > float(phys.stationary_rotation_tolerance_rad) + 1e-9:
                    pl_reasons.append(
                        f"rot={pl_rd:.3f}rad>{float(phys.stationary_rotation_tolerance_rad):.2f}rad"
                    )
                if pl_jd > float(phys.initial_max_joint_correction_rad) + 1e-9:
                    pl_reasons.append(
                        f"joint={pl_jd:.3f}rad>{float(phys.initial_max_joint_correction_rad):.3f}rad"
                    )
                if pl_sd > float(phys.initial_max_slide_correction_m) + 1e-9:
                    pl_reasons.append(
                        f"slide={pl_sd * 1000.0:.2f}mm>{float(phys.initial_max_slide_correction_m) * 1000.0:.2f}mm"
                    )
                if pl_pen > float(phys.initial_settled_penetration_limit_m) + 1e-9:
                    pl_reasons.append(
                        f"pen={pl_pen * 1000.0:.2f}mm>{float(phys.initial_settled_penetration_limit_m) * 1000.0:.2f}mm"
                    )
                if pl_lv is not None and float(pl_lv) > float(phys.initial_settle_linear_speed_tol_m_s) + 1e-9:
                    pl_reasons.append(
                        f"lin_vel={float(pl_lv):.3f}m/s>{float(phys.initial_settle_linear_speed_tol_m_s):.3f}m/s"
                    )
                if pl_av is not None and float(pl_av) > float(phys.initial_settle_angular_speed_tol_rad_s) + 1e-9:
                    pl_reasons.append(
                        f"ang_vel={float(pl_av):.3f}rad/s>{float(phys.initial_settle_angular_speed_tol_rad_s):.3f}rad/s"
                    )
            if pl_reasons:
                T_s_pl = (pl_settle.get("settled_poses") or {}).get(pl_oid)
                settled_dpos = (
                    [round(float(x), 5) for x in (T_s_pl[:3, 3] - T_af_map[pl_oid][:3, 3]).tolist()]
                    if (T_s_pl is not None and bool(np.all(np.isfinite(T_s_pl))))
                    else None
                )
                unsettled_rest_plateaus.append(
                    {
                        **pl,
                        "trans_drift_m": round(pl_td, 5),
                        "rot_drift_rad": round(pl_rd, 5),
                        "max_settle_joint_rad": round(pl_jd, 5),
                        "max_settle_slide_m": round(pl_sd, 5),
                        "max_settle_pen_m": round(pl_pen, 5),
                        "end_lin_vel_m_s": round(float(pl_lv), 5) if pl_lv is not None else None,
                        "end_ang_vel_rad_s": round(float(pl_av), 5) if pl_av is not None else None,
                        "settled_dpos_m": settled_dpos,
                        "reasons": pl_reasons,
                    }
                )
                hard_failures.append(
                    f"unsettled_rest_plateau:{pl_oid}@t={float(pl['t_start_s']):.2f}..{float(pl['t_end_s']):.2f}s:"
                    + ",".join(pl_reasons)
                )
        traj_gravity["unsettled_rest_plateaus"] = unsettled_rest_plateaus
        traj_gravity["n_unsettled_rest_plateaus"] = len(unsettled_rest_plateaus)

        # 5d. Native MuJoCo passive-joint hand-budget mobility audit (SSOT parity with Stage-3 Finalize
        # pass1/scene_adapter/passive_equilibrium.py::calibrate_passive_joint_equilibrium_xml so blocked /
        # worktop-colliding articulated ranges fail loudly inside Stage F rather than crashing Finalize).
        passive_joint_mobility: dict[str, Any] = {}
        mobility_steps = 0
        if meta_t0.get("joint_name_map"):
            from pass1.scene_adapter.mobility_check import audit_passive_joint_mobility
            from pass1.scene_adapter.passive_equilibrium import (
                compute_passive_joint_explicit_probe_effort,
                resolve_hand_force_budget_n,
            )

            force_budget_n, _fb_basis = resolve_hand_force_budget_n(deployment)
            qpos_t0_snap = np.asarray(d_t0.qpos, dtype=np.float64).copy()
            body_to_owner = meta_t0.get("body_to_owner") or {}

            def _geom_owner_label(gname: str) -> str:
                if not gname:
                    return "unknown"
                gid = int(mujoco.mj_name2id(m_t0, mujoco.mjtObj.mjOBJ_GEOM, gname))
                if gid >= 0:
                    bid = int(m_t0.geom_bodyid[gid])
                    bname = str(mujoco.mj_id2name(m_t0, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}")
                    return str(body_to_owner.get(bname, bname))
                return gname

            for canonical_jn, safe_jn in meta_t0["joint_name_map"].items():
                jid = int(mujoco.mj_name2id(m_t0, mujoco.mjtObj.mjOBJ_JOINT, safe_jn))
                if jid < 0:
                    continue
                child_bid = int(m_t0.jnt_bodyid[jid])
                explicit_effort, lever_m = compute_passive_joint_explicit_probe_effort(
                    m_t0,
                    d_t0,
                    jid,
                    child_bid,
                    force_budget_n=force_budget_n,
                )
                mob = audit_passive_joint_mobility(
                    m_t0,
                    safe_jn,
                    qpos_init=qpos_t0_snap,
                    probe_effort=explicit_effort,
                )
                mob_steps = int(mob.get("steps") or 0)
                mobility_steps += mob_steps
                cov_disp = float(mob.get("coverage_fraction") or 0.0)
                cov_raw = float(mob.get("raw_coverage_fraction", cov_disp))
                min_cov = float(mob.get("min_coverage_fraction", 0.90))
                j_rng = [float(m_t0.jnt_range[jid, 0]), float(m_t0.jnt_range[jid, 1])]
                blocks: list[str] = []
                seen_blocks: set[str] = set()
                for side_tag, side_k in (("low", "low_sweep"), ("high", "high_sweep")):
                    sr = mob.get(side_k)
                    if isinstance(sr, Mapping):
                        for bc in (sr.get("blocking_contacts") or ())[:3]:
                            if isinstance(bc, Mapping):
                                ga = str(bc.get("geom_a") or "")
                                gb = str(bc.get("geom_b") or "")
                                o1 = _geom_owner_label(ga)
                                o2 = _geom_owner_label(gb)
                                pair_lbl = f"{side_tag}:{o1}<->{o2}"
                                if pair_lbl not in seen_blocks:
                                    seen_blocks.add(pair_lbl)
                                    blocks.append(pair_lbl)
                passive_joint_mobility[canonical_jn] = {
                    "ok": bool(mob.get("ok", False)),
                    "coverage_fraction": round(cov_disp, 4),
                    "raw_coverage_fraction": float(cov_raw),
                    "min_coverage_fraction": round(min_cov, 4),
                    "steps": mob_steps,
                    "probe_effort": round(float(explicit_effort), 4),
                    "lever_arm_m": round(float(lever_m), 4),
                    "range": [round(j_rng[0], 5), round(j_rng[1], 5)],
                    "blocking_contacts": blocks[:6],
                }
                if not bool(mob.get("ok", False)):
                    blk_s = f",blocked_by={blocks[0]}" if blocks else ""
                    hard_failures.append(
                        f"passive_joint_mobility_blocked:{canonical_jn}:coverage={cov_raw:.5f}<{min_cov:.4f}"
                        f"(range=[{j_rng[0]:.3f},{j_rng[1]:.3f}]{blk_s})"
                    )

        # 6. 2D SAM3 mask reprojection non-collapse guard (uses post-global_scale T_wc & K)
        reproj_2d: dict[str, Any] = {}
        min_rel_cov = 1.0
        if obj_masks_by_id and T_world_camera is not None and K is not None:
            reproj_2d = compute_reprojection_coverage(
                object_ids=oids,
                object_meshes=object_meshes,
                T_world_object=T_arr,
                obj_masks_by_id=obj_masks_by_id,
                T_world_camera=np.asarray(T_world_camera, dtype=np.float64),
                K=np.asarray(K, dtype=np.float64),
                articulated_parts_by_parent=articulated_parts_by_parent,
                passive_joint_names=passive_joint_names,
                passive_joint_positions=passive_joint_positions,
            )
            min_ratio = float(policy.scene_verifier_min_rel_reproj_coverage_ratio)
            adv_drop = float(policy.scene_verifier_reproj_coverage_drop_advisory)
            for oid, cur_rec in reproj_2d.items():
                cur_cov = float(cur_rec.get("mean_coverage", 0.0))
                base_rec = (baseline_reproj or {}).get(oid)
                if isinstance(base_rec, Mapping):
                    base_cov = float(base_rec.get("mean_coverage", 0.0))
                    if base_cov > 0.01:
                        rel_ratio = cur_cov / base_cov
                        min_rel_cov = min(min_rel_cov, rel_ratio)
                        if cur_cov <= 1e-6 or rel_ratio < min_ratio:
                            hard_failures.append(
                                f"reproj_2d_coverage_collapsed:{oid}:cur={cur_cov:.3f}<"
                                f"{min_ratio:.2f}*base({base_cov:.3f})"
                            )
                        elif (base_cov - cur_cov) > adv_drop:
                            advisory_warnings.append(
                                f"reproj_2d_coverage_drop_advisory:{oid}:base={base_cov:.3f}->cur={cur_cov:.3f}"
                            )
                else:
                    min_rel_cov = min(min_rel_cov, cur_cov if cur_cov > 0.0 else 0.0)

        # 7. Read-only multi-frame rigid-silhouette divergence check (advisory only on offline/hard_passed;
        #    gated by Scene Prelude Agent / host orchestrator when scene_agent_enabled is True)
        structural_artic_review = compute_multi_frame_silhouette_divergence(
            object_ids=oids,
            object_meshes=object_meshes,
            T_world_object=T_arr,
            obj_masks_by_id=obj_masks_by_id,
            T_world_camera=T_world_camera,
            K=K,
            articulated_parts_by_parent=articulated_parts_by_parent,
            hand_keypoints_21_world=hand_keypoints_21_world,
            hands_valid=hands_valid,
            confirmed_rigid_topology=confirmed_rigid_topology,
            policy=policy,
        )
        if structural_artic_review["needed"]:
            advisory_warnings.append(
                f"structural_articulation_review_needed:{','.join(structural_artic_review['flagged_oids'])}"
            )

        # Strip non-JSON ndarray settled_poses for serialized report
        settle_json = {k: v for k, v in settle_res.items() if k != "settled_poses"}
        total_steps = int(settle_res["steps"]) + int(traj_res["steps"]) + int(pl_settle_steps) + int(mobility_steps) + 1
        settle_norm_excess = (
            max(0.0, float(settle_res["max_settle_drift_m"]) - float(phys.initial_max_translation_correction_m))
            / max(float(phys.initial_max_translation_correction_m), 1e-6)
            + max(0.0, float(settle_res["max_settle_rot_rad"]) - float(phys.initial_max_rotation_correction_rad))
            / max(float(phys.initial_max_rotation_correction_rad), 1e-6)
            + max(0.0, float(settle_res.get("max_settle_joint_rad", 0.0)) - float(phys.initial_max_joint_correction_rad))
            / max(float(phys.initial_max_joint_correction_rad), 1e-6)
            + max(0.0, float(settle_res.get("max_settle_slide_m", 0.0)) - float(phys.initial_max_slide_correction_m))
            / max(float(phys.initial_max_slide_correction_m), 1e-6)
        )
        max_lev_gap_m = max(
            (float(v.get("vertical_gap_m") or 0.0) for v in (traj_gravity.get("violations") or ())),
            default=0.0,
        )
        pos_rot_scale_m_per_rad = float(phys.object_translation_bound_m) / max(
            float(phys.object_rotation_bound_rad), 1e-6
        )
        max_rest_drift_excess_m = max(
            (
                max(
                    max(0.0, float(v.get("max_pos_drift_m") or 0.0) - float(phys.object_translation_bound_m)),
                    max(0.0, float(v.get("max_rot_drift_rad") or 0.0) - float(phys.object_rotation_bound_rad))
                    * pos_rot_scale_m_per_rad,
                )
                for v in (traj_gravity.get("rest_drift_violations") or ())
            ),
            default=0.0,
        )
        pl_unit_m = float(phys.initial_max_translation_correction_m)
        pl_rot_scale_m_per_rad = pl_unit_m / max(float(phys.stationary_rotation_tolerance_rad), 1e-6)
        pl_joint_scale_m_per_rad = pl_unit_m / max(float(phys.initial_max_joint_correction_rad), 1e-6)
        pl_slide_scale = pl_unit_m / max(float(phys.initial_max_slide_correction_m), 1e-6)
        pl_lv_scale = pl_unit_m / max(float(phys.initial_settle_linear_speed_tol_m_s), 1e-6)
        pl_av_scale = pl_unit_m / max(float(phys.initial_settle_angular_speed_tol_rad_s), 1e-6)
        max_unsettled_pl_excess_m = max(
            (
                (
                    float(phys.initial_support_search_distance_m)
                    if "nonfinite" in (v.get("reasons") or ())
                    else max(
                        max(0.0, float(v.get("trans_drift_m") or 0.0) - pl_unit_m),
                        max(0.0, float(v.get("rot_drift_rad") or 0.0) - float(phys.stationary_rotation_tolerance_rad))
                        * pl_rot_scale_m_per_rad,
                        max(0.0, float(v.get("max_settle_joint_rad") or 0.0) - float(phys.initial_max_joint_correction_rad))
                        * pl_joint_scale_m_per_rad,
                        max(0.0, float(v.get("max_settle_slide_m") or 0.0) - float(phys.initial_max_slide_correction_m))
                        * pl_slide_scale,
                        max(0.0, float(v.get("max_settle_pen_m") or 0.0) - float(phys.initial_settled_penetration_limit_m)),
                        max(
                            0.0,
                            float(v.get("end_lin_vel_m_s") or 0.0) - float(phys.initial_settle_linear_speed_tol_m_s),
                        )
                        * pl_lv_scale,
                        max(
                            0.0,
                            float(v.get("end_ang_vel_rad_s") or 0.0) - float(phys.initial_settle_angular_speed_tol_rad_s),
                        )
                        * pl_av_scale,
                    )
                )
                for v in unsettled_rest_plateaus
            ),
            default=0.0,
        )
        max_mobility_deficit_m = max(
            (
                max(
                    0.0,
                    float(v.get("min_coverage_fraction", 0.90))
                    - float(v.get("raw_coverage_fraction", v.get("coverage_fraction") or 0.0)),
                )
                * float(phys.initial_support_search_distance_m)
                for v in passive_joint_mobility.values()
                if not bool(v.get("ok", True))
            ),
            default=0.0,
        )
        max_newton_err_m = max(
            max_lev_gap_m,
            max_rest_drift_excess_m,
            max_unsettled_pl_excess_m,
            max_mobility_deficit_m,
        )
        cost_tuple = [
            len(hard_failures),
            round(max(0.0, max_t0_pen - float(phys.initial_penetration_tolerance_m)), 6),
            round(float(settle_norm_excess), 6),
            round(max(0.0, max_traj_pen - float(phys.static_penetration_limit_m)), 6),
            round(float(max_newton_err_m), 6),
            round(-min_rel_cov, 6),
        ]

        report: dict[str, Any] = {
            "schema": "pass1.recon.physics_verification.v2",
            "hard_passed": len(hard_failures) == 0,
            "hard_failures": hard_failures,
            "advisory_warnings": advisory_warnings,
            "has_contact_span": bool(has_contact_span),
            "physics_steps": total_steps,
            "physics_gate_params": phys.to_dict(),
            "t0_contacts": {
                "max_t0_pen_m": round(max_t0_pen, 6),
                "n_penetrating_contacts": len(t0_contacts_list),
                "contacts": t0_contacts_list[:12],
            },
            "t0_settle": settle_json,
            "traj_250hz": traj_res,
            "traj_gravity": traj_gravity,
            "passive_joint_mobility": passive_joint_mobility,
            "reproj_2d": reproj_2d,
            "structural_articulation_review": structural_artic_review,
            "per_object_probes": per_object_probes,
            "ops_log": list(ops_log or ()),
            "scene_agent_cost": dict(scene_agent_cost or {}),
            "scene_agent_unavailable_reason": scene_agent_unavailable_reason,
            "cost_tuple": cost_tuple,
        }
        if output_dir is not None:
            (work_dir / "PHYSICS_VERIFICATION.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return report


__all__ = [
    "build_pure_object_scene_xml",
    "compute_multi_frame_silhouette_divergence",
    "compute_reprojection_coverage",
    "detect_t0_hand_held_objects",
    "run_pure_object_settle",
    "verify_pure_object_scene",
]
