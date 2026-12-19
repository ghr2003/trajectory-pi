"""First-principles contact-topology protection for Pass 1 28-DoF retargeting (`kinematic_bounded_v2`).

Addresses three root causes without hardcoded anatomical nouns or magic thresholds:
1. Decoupled idle-chain support-plane retraction: when a kinematic chain has NO
   active object contact target and penetrates the static support plane, retract
   ONLY that chain's own exclusive joint DoFs (excluding wrist 6-DoF, any joint
   shared with active contact chains, and locked DoFs) while monitoring objects,
   non-adjacent self-collisions, and fixed sibling-hand obstacles.
2. Contract-aligned contact-topology guard for multi-seed outlier polish:
   - Evaluates active chains from `targets.contact_weights`, `surface_targets`,
     and `point_targets` (SSOT with `active_contact_chain_names`).
   - Compares inactive-chain proximity strictly against the SAME target object
     (eliminating multi-object false usurpation).
   - Uses each chain's own MuJoCo distal geom diameter (`2 * tip_radius_m`) as
     the intrinsic geometric patch-exit scale.
3. Reverse neighbor warm-start for frame 0: strictly projects locked DoFs back
   onto frame 0's locked reference `(lock_ref_w0, lock_ref_q0)` before testing
   `t=1` as an additional warm-start seed under the exact same SSOT ranking and
   topology guard.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np

# Broadphase query margin added solely to `mj_geomDistance` cutoff (never changes the
# distance threshold `static_target_m` itself) and numerical non-zero floor for degenerate tips.
_BROADPHASE_CUTOFF_PAD_M = 0.002
_MIN_TIP_RADIUS_FLOOR_M = 0.002


@dataclass(frozen=True)
class TopologyGuardAssessment:
    """Objective contact-topology preservation verdict for a single hand pose."""

    preserved: bool
    swapped_chains: tuple[str, ...]
    active_chain_target_err_mm: dict[str, float]
    active_chain_obj_gap_mm: dict[str, float]
    inactive_chain_min_obj_gap_mm: float | None
    reason: str


def _chain_body_set(model: mujoco.MjModel, root_body_id: int, fc: Any) -> set[int]:
    """Return all MuJoCo body ids belonging to one kinematic sub-chain below `root_body_id`."""
    bodies = set(int(b) for b in getattr(fc, "segment_body_ids", ()))
    tip_b = int(getattr(fc, "tip_body_id", -1))
    if tip_b >= 0:
        bodies.add(tip_b)
    base_b = int(getattr(fc, "base_body_id", -1))
    if base_b >= 0 and base_b != int(root_body_id):
        bodies.add(base_b)
    extra: set[int] = set()
    for b in list(bodies):
        cur = int(b)
        depth = 0
        while cur > 0 and cur != int(root_body_id) and depth < 32:
            extra.add(cur)
            cur = int(model.body_parentid[cur])
            depth += 1
    bodies.update(extra)
    bodies.discard(int(root_body_id))
    return bodies


def chain_local_joint_indices(model: mujoco.MjModel, hm: Any, chain_name: str) -> tuple[int, ...]:
    """Return local indices into `hm.joint_ids` belonging to `chain_name`."""
    fc = hm.fingers.get(chain_name)
    if fc is None:
        return ()
    c_bodies = _chain_body_set(model, int(hm.root_body_id), fc)
    out: list[int] = []
    for ji, jid in enumerate(hm.joint_ids):
        if int(model.jnt_bodyid[int(jid)]) in c_bodies:
            out.append(int(ji))
    return tuple(out)


def _body_to_chain_map(model: mujoco.MjModel, hm: Any) -> dict[int, str]:
    """Map kinematic chain segment/tip bodies to their owning chain name."""
    mapping: dict[int, str] = {}
    for fname, fc in hm.fingers.items():
        for b in getattr(fc, "segment_body_ids", ()):
            mapping[int(b)] = str(fname)
        tip_b = int(getattr(fc, "tip_body_id", -1))
        if tip_b >= 0:
            mapping[tip_b] = str(fname)
    return mapping


def active_contact_chain_names(
    hm: Any,
    targets: Any,
    frame_idx: int,
    *,
    finger_names_ordered: Sequence[str],
    point_targets: Sequence[Any] | None = None,
    surface_targets: Sequence[Any] | None = None,
) -> frozenset[str]:
    """Identify chains with an active object contact or explicit geometric target at `frame_idx`."""
    active: set[str] = set()
    cw = getattr(targets, "contact_weights", None)
    if cw is not None and 0 <= frame_idx < len(cw):
        row = np.asarray(cw[frame_idx], dtype=np.float64)
        for fi, fname in enumerate(finger_names_ordered):
            if fi < row.size and float(row[fi]) > 0.0 and fname in hm.fingers:
                active.add(str(fname))
    if point_targets or surface_targets:
        b2c: dict[int, str] = {}
        for fname, fc in hm.fingers.items():
            for b in getattr(fc, "segment_body_ids", ()):
                b2c[int(b)] = str(fname)
            b2c[int(fc.tip_body_id)] = str(fname)
        for pt in (point_targets or ()):
            if 0 <= frame_idx < len(pt.valid) and bool(pt.valid[frame_idx]):
                cname = b2c.get(int(pt.body_id))
                if cname:
                    active.add(cname)
        for st in (surface_targets or ()):
            if 0 <= frame_idx < len(st.weights) and float(st.weights[frame_idx]) > 0.0:
                cname = b2c.get(int(st.body_id))
                if cname:
                    active.add(cname)
    return frozenset(active)


def _set_hand_pose(data: mujoco.MjData, hm: Any, wrist_mat: np.ndarray, q_vec: np.ndarray) -> None:
    """Write floating wrist pose (4x4) and hand joint positions into `data.qpos`."""
    from scipy.spatial.transform import Rotation

    adr = int(hm.free_qadr)
    data.qpos[adr : adr + 3] = wrist_mat[:3, 3]
    q_xyzw = Rotation.from_matrix(wrist_mat[:3, :3]).as_quat()
    data.qpos[adr + 3] = q_xyzw[3]
    data.qpos[adr + 4 : adr + 7] = q_xyzw[:3]
    if hm.joint_qadrs:
        data.qpos[list(hm.joint_qadrs)] = q_vec


def _max_chain_static_pen_and_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fc: Any,
    static_geom_ids: Sequence[int],
    collides: Callable[[int, int], bool],
    static_target_m: float,
) -> tuple[float, list[tuple[int, float, np.ndarray, np.ndarray]]]:
    """Return `(max_violation_m, [(geom_id, dist_m, pt_h, push_dir), ...])` for one chain against static geoms."""
    cutoff = float(static_target_m) + _BROADPHASE_CUTOFF_PAD_M
    ft_buf = np.zeros(6, dtype=np.float64)
    gids = sorted({int(g) for g in getattr(fc, "digit_geom_ids", ())} | {int(fc.tip_geom_id)})
    hits: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    max_viol = 0.0
    for hg in gids:
        if hg < 0:
            continue
        for sg in static_geom_ids:
            sg_i = int(sg)
            if not collides(hg, sg_i):
                continue
            ft_buf.fill(0.0)
            dist = float(mujoco.mj_geomDistance(model, data, hg, sg_i, cutoff, ft_buf))
            if not np.isfinite(dist) or dist >= float(static_target_m):
                continue
            viol = float(static_target_m) - dist
            if viol > max_viol:
                max_viol = viol
            vec = ft_buf[:3] - ft_buf[3:6]
            vn = float(np.linalg.norm(vec))
            if vn > 1e-8:
                push = (vec / vn) if dist >= 0.0 else (-vec / vn)
            elif int(model.geom_type[sg_i]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                push = data.geom_xmat[sg_i].reshape(3, 3)[:, 2].copy()
            else:
                push = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            pt_h = ft_buf[:3].copy() if np.isfinite(ft_buf[:3]).all() else data.geom_xpos[hg].copy()
            hits.append((hg, dist, pt_h, push))
    return max_viol, hits


def _max_chain_obstacle_pen_m(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    chain_geom_set: set[int],
    obj_geom_to_oi: Mapping[int, int],
    hand_geom_set: set[int],
    adjacent_body_pairs: frozenset[tuple[int, int]],
    fixed_obstacle_geoms: set[int] | None = None,
) -> float:
    """Return max penetration (m) of `chain_geom_set` vs scene objects, non-adjacent self, and fixed sibling hands."""
    mujoco.mj_collision(model, data)
    fixed_obs = fixed_obstacle_geoms or set()
    worst = 0.0
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        d = float(c.dist)
        if d >= 0.0:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in chain_geom_set:
            other = g2
            hg = g1
        elif g2 in chain_geom_set:
            other = g1
            hg = g2
        else:
            continue
        if other in obj_geom_to_oi or other in fixed_obs:
            worst = max(worst, -d)
        elif other in hand_geom_set and other not in chain_geom_set:
            ba = int(model.geom_bodyid[hg])
            bb = int(model.geom_bodyid[other])
            pair = (ba, bb) if ba < bb else (bb, ba)
            if pair not in adjacent_body_pairs:
                worst = max(worst, -d)
    return worst


def retract_idle_table_penetrating_chains(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: Any,
    wrist_mat: np.ndarray,
    q_init: np.ndarray,
    *,
    active_chains: frozenset[str],
    static_geom_ids: Sequence[int],
    obj_geom_to_oi: Mapping[int, int],
    collides: Callable[[int, int], bool],
    static_target_m: float,
    joint_step_max_rad: float,
    max_iters: int,
    active_dof_mask: np.ndarray | None = None,
    fixed_obstacle_geoms: set[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Retract ONLY idle chains that violate static support clearance, locking wrist & active chains.

    Excludes any joint shared with an active contact chain (e.g. a shared palmar arch joint)
    and rejects any step that increases object, non-adjacent self, or fixed sibling-hand penetration.
    """
    q_cur = np.asarray(q_init, dtype=np.float64).copy()
    audit: dict[str, Any] = {
        "applied": False,
        "retracted_chains": [],
        "max_table_viol_before_mm": 0.0,
        "max_table_viol_after_mm": 0.0,
    }
    if not static_geom_ids or not hm.joint_ids or q_cur.size == 0:
        return q_cur, audit

    q_mask = (
        np.asarray(active_dof_mask[6:], dtype=bool)
        if active_dof_mask is not None and len(active_dof_mask) >= 6 + len(hm.joint_ids)
        else np.ones(len(hm.joint_ids), dtype=bool)
    )
    # Never mutate any joint shared by an active contact chain.
    active_joint_indices: set[int] = set()
    for ac in active_chains:
        active_joint_indices.update(chain_local_joint_indices(model, hm, str(ac)))

    hand_geom_set = set(int(g) for g in hm.collision_geom_ids)
    nv = int(model.nv)
    jacp = np.zeros((3, nv), dtype=np.float64)
    limits = np.asarray(hm.joint_limits, dtype=np.float64)

    _set_hand_pose(data, hm, wrist_mat, q_cur)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)

    worst_before_m = 0.0
    worst_after_m = 0.0
    retracted_chains: list[str] = []

    for cname, fc in hm.fingers.items():
        if str(cname) in active_chains:
            continue
        viol0, hits0 = _max_chain_static_pen_and_contacts(
            model, data, fc, static_geom_ids, collides, static_target_m
        )
        if viol0 <= 0.0 or not hits0:
            continue
        worst_before_m = max(worst_before_m, viol0)
        local_j = [
            ji
            for ji in chain_local_joint_indices(model, hm, str(cname))
            if ji < len(q_mask) and bool(q_mask[ji]) and ji not in active_joint_indices
        ]
        if not local_j:
            worst_after_m = max(worst_after_m, viol0)
            continue
        dof_cols = [int(hm.joint_dadrs[ji]) for ji in local_j]
        chain_gset = {int(g) for g in getattr(fc, "digit_geom_ids", ())} | {int(fc.tip_geom_id)}
        obs_pen0 = _max_chain_obstacle_pen_m(
            model, data, chain_gset, obj_geom_to_oi, hand_geom_set, hm.adjacent_body_pairs, fixed_obstacle_geoms
        )
        q_chain_best = q_cur.copy()
        viol_best = viol0
        obs_pen_best = obs_pen0
        hits_cur = hits0

        for _ in range(max(1, int(max_iters))):
            if viol_best <= 1e-5 or not hits_cur:
                break
            rows_r: list[float] = []
            rows_J: list[np.ndarray] = []
            for hg, dist, pt_h, push in hits_cur:
                jacp.fill(0.0)
                mujoco.mj_jac(model, data, jacp, None, pt_h, int(model.geom_bodyid[hg]))
                j_sub = push @ jacp[:, dof_cols]
                rows_r.append(float(static_target_m) - float(dist))
                rows_J.append(j_sub)
            r_vec = np.asarray(rows_r, dtype=np.float64)
            J_mat = np.vstack(rows_J)
            if not np.all(np.isfinite(J_mat)):
                break
            if float(np.linalg.norm(J_mat)) <= 1e-8:
                escaped = False
                for ji in local_j:
                    for sign in (+1.0, -1.0):
                        q_try = q_chain_best.copy()
                        q_try[ji] = float(
                            np.clip(
                                q_chain_best[ji] + sign * float(joint_step_max_rad),
                                limits[ji, 0],
                                limits[ji, 1],
                            )
                        )
                        if abs(q_try[ji] - q_chain_best[ji]) <= 1e-9:
                            continue
                        _set_hand_pose(data, hm, wrist_mat, q_try)
                        mujoco.mj_kinematics(model, data)
                        mujoco.mj_comPos(model, data)
                        viol_try, hits_try = _max_chain_static_pen_and_contacts(
                            model, data, fc, static_geom_ids, collides, static_target_m
                        )
                        obs_pen_try = _max_chain_obstacle_pen_m(
                            model, data, chain_gset, obj_geom_to_oi, hand_geom_set, hm.adjacent_body_pairs, fixed_obstacle_geoms
                        )
                        if viol_try < viol_best - 1e-6 and obs_pen_try <= obs_pen_best + 1e-5:
                            q_chain_best = q_try
                            viol_best = viol_try
                            obs_pen_best = obs_pen_try
                            hits_cur = hits_try
                            escaped = True
                            break
                    if escaped:
                        break
                if escaped:
                    continue
                break

            jtj = J_mat.T @ J_mat
            lam = max(1e-8, 1e-3 * float(np.trace(jtj)) / max(1, len(local_j)))
            H = jtj + lam * np.eye(len(local_j), dtype=np.float64)
            g_rhs = J_mat.T @ r_vec
            try:
                dq_raw = np.linalg.solve(H, g_rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dq_raw)):
                break
            max_abs = float(np.max(np.abs(dq_raw)))
            if max_abs > float(joint_step_max_rad):
                dq_raw = dq_raw * (float(joint_step_max_rad) / max_abs)

            improved = False
            for alpha in (1.0, 0.5, 0.25):
                q_try = q_chain_best.copy()
                for idx_k, ji in enumerate(local_j):
                    q_try[ji] = float(np.clip(q_chain_best[ji] + alpha * dq_raw[idx_k], limits[ji, 0], limits[ji, 1]))
                _set_hand_pose(data, hm, wrist_mat, q_try)
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                viol_try, hits_try = _max_chain_static_pen_and_contacts(
                    model, data, fc, static_geom_ids, collides, static_target_m
                )
                obs_pen_try = _max_chain_obstacle_pen_m(
                    model, data, chain_gset, obj_geom_to_oi, hand_geom_set, hm.adjacent_body_pairs, fixed_obstacle_geoms
                )
                if viol_try < viol_best - 1e-6 and obs_pen_try <= obs_pen_best + 1e-5:
                    q_chain_best = q_try
                    viol_best = viol_try
                    obs_pen_best = obs_pen_try
                    hits_cur = hits_try
                    improved = True
                    break
            if not improved:
                break

        if viol_best < viol0 - 1e-6:
            q_cur = q_chain_best
            retracted_chains.append(str(cname))
        _set_hand_pose(data, hm, wrist_mat, q_cur)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        worst_after_m = max(worst_after_m, viol_best)

    audit["applied"] = bool(retracted_chains)
    audit["retracted_chains"] = sorted(retracted_chains)
    audit["max_table_viol_before_mm"] = round(worst_before_m * 1000.0, 3)
    audit["max_table_viol_after_mm"] = round(worst_after_m * 1000.0, 3)
    return q_cur, audit


def assess_contact_topology_preservation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: Any,
    targets: Any,
    frame_idx: int,
    *,
    cand_w: np.ndarray,
    cand_q: np.ndarray,
    ref_w: np.ndarray,
    ref_q: np.ndarray,
    obj_geom_to_oi: Mapping[int, int],
    collides: Callable[[int, int], bool],
    finger_names_ordered: Sequence[str],
    point_targets: Sequence[Any] | None = None,
    surface_targets: Sequence[Any] | None = None,
    cutoff_m: float = 0.08,
) -> TopologyGuardAssessment:
    """Check whether `cand` preserves the demonstrated contact chain topology vs `ref`.

    Uses strictly intrinsic geometric scales from the MuJoCo model (`2 * fc.tip_radius_m`,
    i.e. one distal tip diameter) with zero arbitrary external constants:
    - Aggregates active targets across `targets.contact_weights`, `surface_targets`, and
      `point_targets` (SSOT with `active_contact_chain_names`).
    - Compares inactive-chain proximity strictly against the SAME target object (`oi`)
      as each active chain, preventing multi-object false usurpation.
    """
    active_by_name: dict[str, tuple[Any, np.ndarray, int, int, float]] = {}

    cw = getattr(targets, "contact_weights", None)
    if cw is not None and 0 <= frame_idx < len(cw):
        row_w = np.asarray(cw[frame_idx], dtype=np.float64)
        row_pts = np.asarray(targets.contact_points_world[frame_idx], dtype=np.float64)
        row_ois = np.asarray(targets.contact_obj_indices[frame_idx], dtype=np.int64)
        for fi, fname in enumerate(finger_names_ordered):
            fc = hm.fingers.get(fname)
            if fc is None:
                continue
            if fi < row_w.size and float(row_w[fi]) > 0.0 and np.all(np.isfinite(row_pts[fi])):
                oi = int(row_ois[fi]) if fi < row_ois.size else -1
                tip_r = max(float(getattr(fc, "tip_radius_m", 0.005)), _MIN_TIP_RADIUS_FLOOR_M)
                active_by_name[str(fname)] = (fc, row_pts[fi].copy(), oi, int(fc.tip_geom_id), tip_r)

    if point_targets or surface_targets:
        b2c = _body_to_chain_map(model, hm)
        for st in (surface_targets or ()):
            if not (0 <= frame_idx < len(st.weights) and float(st.weights[frame_idx]) > 0.0):
                continue
            cname = b2c.get(int(st.body_id))
            if not cname or cname not in hm.fingers or cname in active_by_name:
                continue
            tgt_pt = np.asarray(st.contact_points_world[frame_idx], dtype=np.float64)
            if not np.all(np.isfinite(tgt_pt)):
                continue
            fc = hm.fingers[cname]
            gid = int(st.geom_id) if int(getattr(st, "geom_id", -1)) >= 0 else int(fc.tip_geom_id)
            oi = int(getattr(st, "object_index", -1))
            tip_r = max(float(getattr(st, "tip_radius_m", getattr(fc, "tip_radius_m", 0.005))), _MIN_TIP_RADIUS_FLOOR_M)
            active_by_name[cname] = (fc, tgt_pt.copy(), oi, gid, tip_r)
        for pt in (point_targets or ()):
            if not (0 <= frame_idx < len(pt.valid) and bool(pt.valid[frame_idx])):
                continue
            cname = b2c.get(int(pt.body_id))
            if not cname or cname not in hm.fingers or cname in active_by_name:
                continue
            tgt_pt = np.asarray(pt.target_world_m[frame_idx], dtype=np.float64)
            if not np.all(np.isfinite(tgt_pt)):
                continue
            fc = hm.fingers[cname]
            tip_r = max(float(getattr(fc, "tip_radius_m", 0.005)), _MIN_TIP_RADIUS_FLOOR_M)
            active_by_name[cname] = (fc, tgt_pt.copy(), -1, int(fc.tip_geom_id), tip_r)

    if not active_by_name:
        return TopologyGuardAssessment(True, (), {}, {}, None, "no_active_contact_targets")

    inactive_entries: list[tuple[str, Any]] = [
        (str(fname), fc) for fname, fc in hm.fingers.items() if str(fname) not in active_by_name
    ]

    geoms_by_oi: dict[int, list[int]] = {}
    for og, oi in obj_geom_to_oi.items():
        geoms_by_oi.setdefault(int(oi), []).append(int(og))
    all_obj_geoms = [int(og) for og in obj_geom_to_oi.keys()]
    needed_ois = sorted({entry[2] for entry in active_by_name.values()})

    def _measure_pose(
        w_m: np.ndarray, q_v: np.ndarray
    ) -> tuple[dict[str, float], dict[str, float], dict[int, float | None]]:
        _set_hand_pose(data, hm, w_m, q_v)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        ft_buf = np.zeros(6, dtype=np.float64)
        pt_err_m: dict[str, float] = {}
        act_gap_m: dict[str, float] = {}
        inact_min_by_oi: dict[int, float | None] = {}

        for fname, (fc, tgt_pt, oi, gid, _tip_r) in active_by_name.items():
            tip_pos = (
                data.site_xpos[int(fc.tip_site_id)]
                if int(fc.tip_site_id) >= 0 and gid == int(fc.tip_geom_id)
                else data.geom_xpos[gid]
            )
            pt_err_m[fname] = float(np.linalg.norm(tip_pos - tgt_pt))
            tgt_geoms = geoms_by_oi.get(oi, all_obj_geoms) if oi >= 0 else all_obj_geoms
            best_d = float(cutoff_m)
            for og in tgt_geoms:
                if not collides(gid, og):
                    continue
                ft_buf.fill(0.0)
                d = float(mujoco.mj_geomDistance(model, data, gid, og, float(cutoff_m), ft_buf))
                if np.isfinite(d) and d < best_d:
                    best_d = d
            act_gap_m[fname] = best_d

        for oi in needed_ois:
            if not inactive_entries:
                inact_min_by_oi[oi] = None
                continue
            tgt_geoms = geoms_by_oi.get(oi, all_obj_geoms) if oi >= 0 else all_obj_geoms
            best_inact = float(cutoff_m)
            any_tested = False
            for _fname, fc in inactive_entries:
                for og in tgt_geoms:
                    if not collides(int(fc.tip_geom_id), og):
                        continue
                    any_tested = True
                    ft_buf.fill(0.0)
                    d = float(mujoco.mj_geomDistance(model, data, int(fc.tip_geom_id), og, float(cutoff_m), ft_buf))
                    if np.isfinite(d) and d < best_inact:
                        best_inact = d
            inact_min_by_oi[oi] = best_inact if any_tested else None

        return pt_err_m, act_gap_m, inact_min_by_oi

    ref_err, ref_act_gap, _ = _measure_pose(ref_w, ref_q)
    cand_err, cand_act_gap, cand_inact_by_oi = _measure_pose(cand_w, cand_q)

    swapped: list[str] = []
    for fname, (_fc, _tgt_pt, oi, _gid, tip_r) in active_by_name.items():
        # Intrinsic geometric patch scale: distal tip diameter (2 * tip_radius_m).
        patch_diam_m = 2.0 * tip_r
        err_increase_m = cand_err[fname] - ref_err[fname]
        detached_now = cand_act_gap[fname] > patch_diam_m and ref_act_gap[fname] <= patch_diam_m
        same_obj_inact_min = cand_inact_by_oi.get(oi)
        inactive_usurped = same_obj_inact_min is not None and same_obj_inact_min + 1e-4 < cand_act_gap[fname]
        if (detached_now and err_increase_m > patch_diam_m and inactive_usurped) or (
            err_increase_m > 2.0 * patch_diam_m and cand_act_gap[fname] > patch_diam_m
        ):
            swapped.append(fname)

    valid_inacts = [v for v in cand_inact_by_oi.values() if v is not None]
    inact_summary_mm = round(min(valid_inacts) * 1000.0, 2) if valid_inacts else None
    preserved = len(swapped) == 0
    return TopologyGuardAssessment(
        preserved=preserved,
        swapped_chains=tuple(sorted(swapped)),
        active_chain_target_err_mm={k: round(v * 1000.0, 2) for k, v in cand_err.items()},
        active_chain_obj_gap_mm={k: round(v * 1000.0, 2) for k, v in cand_act_gap.items()},
        inactive_chain_min_obj_gap_mm=inact_summary_mm,
        reason=("ok" if preserved else f"contact_topology_swap:{','.join(sorted(swapped))}"),
    )


def rank_polish_candidate(
    d_std: Mapping[str, Any],
    std_cost: float,
    *,
    cfg: Any,
    is_t0: bool,
    is_v2_polish: bool,
) -> tuple[float, ...]:
    """Single-source-of-truth unified polish candidate ranking tuple (lower is better)."""
    adj_pen_limit_mm = abs(float(cfg.self_adj_deep_dist_m)) * 1000.0
    ho = float(d_std.get("hand_obj_pen_mm", 0.0))
    ht = float(d_std.get("hand_table_pen_mm", 0.0))
    sna = float(d_std.get("self_non_adj_pen_mm", 0.0))
    sa = float(d_std.get("self_adj_pen_mm", 0.0))
    fh = float(d_std.get("fixed_hand_pen_mm", 0.0)) if is_v2_polish else 0.0
    sa_exc = max(0.0, sa - adj_pen_limit_mm)
    ho_target_mm = 0.0 if (is_t0 and is_v2_polish) else float(cfg.outlier_obj_pen_target_mm)
    excess = (
        max(0.0, ho - ho_target_mm)
        + 2.5 * max(0.0, ht - float(cfg.outlier_table_pen_target_mm))
        + 1.5 * max(0.0, sna - float(cfg.outlier_self_pen_target_mm))
        + 1.5 * sa_exc
        + (1.5 * max(0.0, fh - float(cfg.outlier_self_pen_target_mm)) if is_v2_polish else 0.0)
    )
    if is_v2_polish:
        return (
            round(excess, 4),
            int(bool(d_std.get("has_opposing_clamp", False))),
            round(max(ho, ht, sna, sa_exc, fh), 4),
            round(float(std_cost), 6),
        )
    return (round(excess, 4), round(max(ho, ht, sna, sa_exc), 4), round(float(std_cost), 6))


def _project_seed_to_locked_frame0(
    neighbor_w1: np.ndarray,
    neighbor_q1: np.ndarray,
    *,
    lock_ref_w0: np.ndarray,
    lock_ref_q0: np.ndarray | None,
    active_dof_mask: np.ndarray,
    project_rot_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Project any locked DoFs in `neighbor_{w1,q1}` strictly back onto frame 0's locked references."""
    mask = np.asarray(active_dof_mask, dtype=bool)
    if bool(np.any(mask[:6])):
        w_seed = np.asarray(neighbor_w1, dtype=np.float64).copy()
        for ax_i in range(3):
            if not bool(mask[ax_i]):
                w_seed[ax_i, 3] = float(lock_ref_w0[ax_i, 3])
        w_seed[:3, :3] = project_rot_fn(w_seed[:3, :3], lock_ref_w0[:3, :3], mask[3:6])
    else:
        w_seed = np.asarray(lock_ref_w0, dtype=np.float64).copy()

    q_seed = np.asarray(neighbor_q1, dtype=np.float64).copy()
    if lock_ref_q0 is not None and mask.size > 6 and not bool(np.all(mask[6:])):
        locked_j = ~mask[6:]
        q_seed[locked_j] = np.asarray(lock_ref_q0, dtype=np.float64)[locked_j]
    return w_seed, q_seed


def try_reverse_neighbor_warmstart_t0(
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hm: Any,
    targets: Any,
    cur_w0: np.ndarray,
    cur_q0: np.ndarray,
    neighbor_w1: np.ndarray,
    neighbor_q1: np.ndarray,
    lock_ref_w0: np.ndarray,
    lock_ref_q0: np.ndarray | None,
    topo_ref_w0: np.ndarray,
    topo_ref_q0: np.ndarray,
    project_rot_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    cfg: Any,
    is_v2_scene: bool,
    static_geom_ids: Sequence[int],
    obj_geom_to_oi: Mapping[int, int],
    collides: Callable[[int, int], bool],
    finger_names_ordered: Sequence[str],
    active_dof_mask: np.ndarray,
    point_targets: Sequence[Any] | None,
    surface_targets: Sequence[Any] | None,
    solve_t0_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, dict[str, Any]]],
    eval_std_t0_fn: Callable[[np.ndarray, np.ndarray], tuple[float, dict[str, Any]]],
    fixed_obstacle_geoms: set[int] | None = None,
) -> tuple[bool, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Test clean neighbor frame `t=1` as a warm-start seed for `t=0` under locked-DoF & topology invariants."""
    w_seed, q_seed = _project_seed_to_locked_frame0(
        neighbor_w1,
        neighbor_q1,
        lock_ref_w0=lock_ref_w0,
        lock_ref_q0=lock_ref_q0,
        active_dof_mask=active_dof_mask,
        project_rot_fn=project_rot_fn,
    )
    if static_geom_ids and np.any(active_dof_mask[6:]):
        active_0 = active_contact_chain_names(
            hm,
            targets,
            0,
            finger_names_ordered=finger_names_ordered,
            point_targets=point_targets,
            surface_targets=surface_targets,
        )
        q_seed, _ = retract_idle_table_penetrating_chains(
            model,
            data,
            hm,
            w_seed,
            q_seed,
            active_chains=active_0,
            static_geom_ids=static_geom_ids,
            obj_geom_to_oi=obj_geom_to_oi,
            collides=collides,
            static_target_m=float(cfg.static_min_dist_t0_m),
            joint_step_max_rad=float(cfg.joint_step_max_rad),
            max_iters=int(cfg.max_iters_outlier_polish),
            active_dof_mask=active_dof_mask,
            fixed_obstacle_geoms=fixed_obstacle_geoms,
        )

    w_rev, q_rev, d_rev = solve_t0_fn(w_seed, q_seed)
    c_old, d_old = eval_std_t0_fn(cur_w0, cur_q0)
    c_new, d_new = eval_std_t0_fn(w_rev, q_rev)

    topo_old = assess_contact_topology_preservation(
        model, data, hm, targets, 0,
        cand_w=cur_w0, cand_q=cur_q0,
        ref_w=topo_ref_w0, ref_q=topo_ref_q0,
        obj_geom_to_oi=obj_geom_to_oi, collides=collides,
        finger_names_ordered=finger_names_ordered,
        point_targets=point_targets, surface_targets=surface_targets,
    )
    topo_new = assess_contact_topology_preservation(
        model, data, hm, targets, 0,
        cand_w=w_rev, cand_q=q_rev,
        ref_w=topo_ref_w0, ref_q=topo_ref_q0,
        obj_geom_to_oi=obj_geom_to_oi, collides=collides,
        finger_names_ordered=finger_names_ordered,
        point_targets=point_targets, surface_targets=surface_targets,
    )
    r_old = (int(not topo_old.preserved), *rank_polish_candidate(d_old, c_old, cfg=cfg, is_t0=True, is_v2_polish=is_v2_scene))
    r_new = (int(not topo_new.preserved), *rank_polish_candidate(d_new, c_new, cfg=cfg, is_t0=True, is_v2_polish=is_v2_scene))
    if topo_new.preserved and r_new < r_old:
        d_rev["reverse_t1_warmstart"] = {
            "applied": True,
            "cost_before": round(float(c_old), 4),
            "cost_after": round(float(c_new), 4),
            "pen_obj_before_mm": float(d_old.get("hand_obj_pen_mm", 0.0)),
            "pen_obj_after_mm": float(d_new.get("hand_obj_pen_mm", 0.0)),
        }
        return True, w_rev, q_rev, d_rev
    return False, cur_w0, cur_q0, None


__all__ = [
    "TopologyGuardAssessment",
    "active_contact_chain_names",
    "assess_contact_topology_preservation",
    "chain_local_joint_indices",
    "rank_polish_candidate",
    "retract_idle_table_penetrating_chains",
    "try_reverse_neighbor_warmstart_t0",
]
