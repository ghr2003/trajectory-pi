"""Compiled-scene passive-mechanism mobility check and two-body clearance audit.

Two white-box, zero-side-effect MuJoCo diagnostics on private ``MjData``:
1. ``audit_passive_joint_mobility``: unhanded physical travel check inspired by RoDex
   ``installed_mobility.py`` — masks non-mechanism movable bodies (e.g. parked robot hands)
   so only the mechanism assembly and static environment participate, sweeps a compiled
   passive ``hinge``/``slide`` joint toward both physical stops, and reports achieved travel,
   blockage, and exact blocking contact geom pairs.
2. ``audit_body_pair_clearance``: exact ``mj_geomDistance`` penetration / minimum-clearance
   audit between any two bodies (shared by mechanism self-jam checks and multi-body
   initial clearance verification).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import mujoco
import numpy as np


def _collision_geoms_of_body(model: mujoco.MjModel, body_id: int, *, include_descendants: bool = False) -> list[int]:
    bid = int(body_id)
    if not (0 <= bid < int(model.nbody)):
        raise ValueError(f"Invalid body_id {body_id!r}")
    if include_descendants:
        bodies = {bid}
        for b in range(bid + 1, int(model.nbody)):
            if int(model.body_parentid[b]) in bodies:
                bodies.add(b)
    else:
        bodies = {bid}
    geoms: list[int] = []
    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) in bodies and (
            int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0
        ):
            geoms.append(int(gid))
    return geoms


def _resolve_body_id(model: mujoco.MjModel, body_ref: int | str) -> int:
    if isinstance(body_ref, (int, np.integer)) and not isinstance(body_ref, bool):
        bid = int(body_ref)
        if not (0 <= bid < int(model.nbody)):
            raise ValueError(f"body_id {bid} out of bounds [0, {int(model.nbody)})")
        return bid
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(body_ref)))
    if bid < 0:
        raise KeyError(f"Unknown body name: {body_ref!r}")
    return bid


def _resolve_joint_id(model: mujoco.MjModel, joint_ref: int | str) -> int:
    if isinstance(joint_ref, (int, np.integer)) and not isinstance(joint_ref, bool):
        jid = int(joint_ref)
        if not (0 <= jid < int(model.njnt)):
            raise ValueError(f"joint_id {jid} out of bounds [0, {int(model.njnt)})")
        return jid
    jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(joint_ref)))
    if jid < 0:
        raise KeyError(f"Unknown joint name: {joint_ref!r}")
    return jid


def _is_body_pair_excluded(model: mujoco.MjModel, body_a: int, body_b: int) -> bool:
    """Return True if ``(body_a, body_b)`` is explicitly excluded via ``<contact><exclude>``."""
    b1, b2 = (int(body_a), int(body_b)) if int(body_a) <= int(body_b) else (int(body_b), int(body_a))
    if b1 == b2:
        return True
    sig = (b1 << 16) | b2
    n_exc = int(getattr(model, "nexclude", 0))
    if n_exc <= 0:
        return False
    sigs = np.asarray(model.exclude_signature, dtype=np.int64).reshape(-1)
    return bool(np.any(sigs == sig))


def _convex_support_scalar(model: mujoco.MjModel, data: mujoco.MjData, gid: int, u_world: np.ndarray) -> float | None:
    """Exact support function ``max_{x in geom} u_world . x`` for bounded convex MuJoCo geoms."""
    gtype = int(model.geom_type[gid])
    pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    sz = np.asarray(model.geom_size[gid], dtype=np.float64)
    u_loc = rot.T @ u_world
    base = float(np.dot(pos, u_world))

    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return base + float(sz[0])
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        return base + float(np.dot(np.abs(u_loc), sz[:3]))
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return base + float(sz[0]) + float(abs(u_loc[2]) * sz[1])
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        rad_proj = float(math.hypot(u_loc[0], u_loc[1]))
        return base + float(sz[0]) * rad_proj + float(abs(u_loc[2]) * sz[1])
    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return base + float(np.linalg.norm(u_loc * sz[:3]))
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            return None
        vadr = int(model.mesh_vertadr[mid])
        vnum = int(model.mesh_vertnum[mid])
        if vnum <= 0:
            return None
        verts = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
        return base + float(np.max(verts @ u_loc))
    return None


def _nested_convex_penetration_m(model: mujoco.MjModel, data: mujoco.MjData, ga: int, gb: int) -> float | None:
    """Exact SAT/Minkowski penetration depth (>0) when GJK/EPA returns degenerate ``dist == 0.0``."""
    ra = np.asarray(data.geom_xmat[ga], dtype=np.float64).reshape(3, 3)
    rb = np.asarray(data.geom_xmat[gb], dtype=np.float64).reshape(3, 3)
    dirs: list[np.ndarray] = []
    for k in range(3):
        dirs.append(ra[:, k])
        dirs.append(-ra[:, k])
        dirs.append(rb[:, k])
        dirs.append(-rb[:, k])
    for i in range(3):
        for j in range(3):
            cr = np.cross(ra[:, i], rb[:, j])
            cn = float(np.linalg.norm(cr))
            if cn > 1e-8:
                u = cr / cn
                dirs.append(u)
                dirs.append(-u)
    dc = np.asarray(data.geom_xpos[gb], dtype=np.float64) - np.asarray(data.geom_xpos[ga], dtype=np.float64)
    dn = float(np.linalg.norm(dc))
    if dn > 1e-8:
        u = dc / dn
        dirs.append(u)
        dirs.append(-u)
    # 26 cuboctahedral unit directions cover curved primitives/meshes evenly.
    for sx in (-1.0, 0.0, 1.0):
        for sy in (-1.0, 0.0, 1.0):
            for sz in (-1.0, 0.0, 1.0):
                if sx == 0.0 and sy == 0.0 and sz == 0.0:
                    continue
                v = np.array([sx, sy, sz], dtype=np.float64)
                dirs.append(v / float(np.linalg.norm(v)))

    min_overlap = math.inf
    for u in dirs:
        ha = _convex_support_scalar(model, data, ga, u)
        hb = _convex_support_scalar(model, data, gb, -u)
        if ha is None or hb is None:
            return None
        ov = ha + hb
        if ov <= 1e-9:
            return 0.0
        if ov < min_overlap:
            min_overlap = ov
    return float(min_overlap) if math.isfinite(min_overlap) else None


def audit_body_pair_clearance(
    model: mujoco.MjModel,
    body_a: int | str,
    body_b: int | str,
    *,
    qpos: np.ndarray | None = None,
    distmax_m: float = 0.05,
    include_descendants: bool = False,
) -> dict[str, Any]:
    """Audit exact signed clearance and penetrating geom pairs between ``body_a`` and ``body_b``."""
    ba = _resolve_body_id(model, body_a)
    bb = _resolve_body_id(model, body_b)
    dmax = float(distmax_m)
    if not (math.isfinite(dmax) and dmax > 0.0):
        raise ValueError(f"distmax_m must be finite positive, got {distmax_m!r}")

    ga_list = _collision_geoms_of_body(model, ba, include_descendants=include_descendants)
    gb_list = _collision_geoms_of_body(model, bb, include_descendants=include_descendants)
    d = mujoco.MjData(model)
    mujoco.mj_resetData(model, d)
    if qpos is not None:
        q_arr = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if q_arr.shape != (int(model.nq),):
            raise ValueError(f"qpos shape {q_arr.shape} != ({int(model.nq)},)")
        d.qpos[:] = q_arr
    mujoco.mj_forward(model, d)

    # Combine narrowphase d.contact depths (exact for deeply nested/coincident convex shapes
    # where mj_geomDistance GJK/EPA can hit a zero-simplex degeneracy and report 0.0) with
    # mj_geomDistance for separated pairs, plus exact Minkowski/SAT overlap fallback for
    # excluded or static-vs-static deeply nested pairs absent from d.contact.
    contact_min_dist: dict[tuple[int, int], float] = {}
    for ci in range(int(d.ncon)):
        c = d.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        key = (g1, g2) if g1 <= g2 else (g2, g1)
        cd = float(c.dist)
        if math.isfinite(cd) and (key not in contact_min_dist or cd < contact_min_dist[key]):
            contact_min_dist[key] = cd

    seg = np.zeros(6, dtype=np.float64)
    min_dist = math.inf
    closest_pair: dict[str, Any] | None = None
    penetrating_pairs: list[dict[str, Any]] = []
    for ga in ga_list:
        for gb in gb_list:
            if ga == gb:
                continue
            seg.fill(0.0)
            # Canonical geom_type order matches MuJoCo collision dispatch table.
            if int(model.geom_type[ga]) <= int(model.geom_type[gb]):
                dist = float(mujoco.mj_geomDistance(model, d, ga, gb, dmax, seg))
            else:
                dist = float(mujoco.mj_geomDistance(model, d, gb, ga, dmax, seg))
            ckey = (ga, gb) if ga <= gb else (gb, ga)
            if ckey in contact_min_dist:
                dist = min(dist, contact_min_dist[ckey]) if math.isfinite(dist) else contact_min_dist[ckey]
            elif abs(dist) <= 1e-12 and float(np.linalg.norm(seg[:3] - seg[3:6])) <= 1e-12:
                sat_pen = _nested_convex_penetration_m(model, d, ga, gb)
                if sat_pen is not None and sat_pen > 1e-9:
                    dist = -float(sat_pen)
            if not math.isfinite(dist) or dist >= dmax - 1e-12:
                continue
            na = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, ga) or f"geom_{ga}")
            nb = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gb) or f"geom_{gb}")
            rec = {
                "geom_a_id": ga,
                "geom_a_name": na,
                "geom_b_id": gb,
                "geom_b_name": nb,
                "signed_distance_m": dist,
            }
            if dist < min_dist:
                min_dist = dist
                closest_pair = rec
            if dist < -1e-9:
                penetrating_pairs.append(rec)

    penetrating_pairs.sort(key=lambda r: float(r["signed_distance_m"]))
    max_pen = float(-penetrating_pairs[0]["signed_distance_m"]) if penetrating_pairs else 0.0
    return {
        "schema": "mechanism_pair_clearance.v1",
        "body_a": str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ba) or f"body_{ba}"),
        "body_b": str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bb) or f"body_{bb}"),
        "collision_excluded": _is_body_pair_excluded(model, ba, bb),
        "geom_count_a": len(ga_list),
        "geom_count_b": len(gb_list),
        "distmax_m": dmax,
        "min_signed_distance_m": min_dist if math.isfinite(min_dist) else None,
        "max_penetration_m": max_pen,
        "penetrating_pair_count": len(penetrating_pairs),
        "penetrating_pairs": penetrating_pairs[:16],
        "closest_pair": closest_pair,
        "penetration_free": len(penetrating_pairs) == 0,
    }


def _collect_subtree(model: mujoco.MjModel, root_bid: int) -> set[int]:
    sel = {int(root_bid)}
    for b in range(int(root_bid) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in sel:
            sel.add(b)
    return sel


def _is_static_world_body(model: mujoco.MjModel, body_id: int) -> bool:
    """Return True if ``body_id`` is rigidly welded to world with no mocap or movable ancestor."""
    cur = int(body_id)
    if cur == 0:
        return True
    if int(model.body_weldid[cur]) != 0:
        return False
    while cur > 0:
        if int(model.body_mocapid[cur]) >= 0 or int(model.body_jntnum[cur]) > 0:
            return False
        cur = int(model.body_parentid[cur])
    return True


def _assembly_root_body(model: mujoco.MjModel, body_id: int) -> int:
    """Walk upward from ``body_id`` to the highest non-world ancestor body in its assembly."""
    cur = int(body_id)
    while cur > 0 and int(model.body_parentid[cur]) > 0:
        cur = int(model.body_parentid[cur])
    return cur


def _probe_one_direction(
    model: mujoco.MjModel,
    jid: int,
    qpos_init: np.ndarray,
    *,
    direction: float,
    target_q: float,
    drive_effort: float,
    damping_gain: float,
    effort_clip: float,
    stall_speed: float,
    steps: int,
    hold_body_id: int | None,
    child_subtree: set[int],
    limit_margin: float,
    exclude_unrelated_movable: bool = True,
) -> dict[str, Any]:
    d = mujoco.MjData(model)
    mujoco.mj_resetData(model, d)
    q_work = np.asarray(qpos_init, dtype=np.float64).copy()

    qadr = int(model.jnt_qposadr[jid])
    dof = int(model.jnt_dofadr[jid])

    # Identify mechanism assembly bodies (root assembly + child subtree) and static world bodies.
    # For an unhanded physical travel audit, NEVER mutate caller's MjModel (may be read-only and
    # geom_contype masking is bypassed by explicit <contact><pair>!). Instead, park unrelated
    # movable free-joint / mocap bodies far outside scene extent on private MjData.
    child_bid_j = int(model.jnt_bodyid[jid])
    asm_root = _assembly_root_body(model, child_bid_j)
    asm_bodies = _collect_subtree(model, asm_root) if asm_root > 0 else set(child_subtree)
    park_z_base = max(10.0, 20.0 * float(model.stat.extent)) if math.isfinite(float(model.stat.extent)) else 10.0
    parked_mocap_z: dict[int, float] = {}
    if exclude_unrelated_movable:
        free_t = int(mujoco.mjtJoint.mjJNT_FREE)
        park_slot = 0
        for oj in range(int(model.njnt)):
            if int(model.jnt_type[oj]) != free_t:
                continue
            obid = int(model.jnt_bodyid[oj])
            if obid in asm_bodies or _is_static_world_body(model, obid):
                continue
            qa_f = int(model.jnt_qposadr[oj])
            dz = park_z_base + float(park_slot) * 2.0
            q_work[qa_f + 2] += dz
            for eq_i in range(int(model.neq)):
                eq_ot = int(model.eq_objtype[eq_i])
                if eq_ot == int(mujoco.mjtObj.mjOBJ_BODY):
                    b1 = int(model.eq_obj1id[eq_i])
                    b2 = int(model.eq_obj2id[eq_i])
                elif eq_ot == int(mujoco.mjtObj.mjOBJ_SITE):
                    s1 = int(model.eq_obj1id[eq_i])
                    s2 = int(model.eq_obj2id[eq_i])
                    b1 = int(model.site_bodyid[s1]) if 0 <= s1 < int(model.nsite) else -1
                    b2 = int(model.site_bodyid[s2]) if 0 <= s2 < int(model.nsite) else -1
                else:
                    continue
                if b1 == obid and 0 < b2 < int(model.nbody) and int(model.body_mocapid[b2]) >= 0:
                    parked_mocap_z[int(model.body_mocapid[b2])] = dz
                elif b2 == obid and 0 < b1 < int(model.nbody) and int(model.body_mocapid[b1]) >= 0:
                    parked_mocap_z[int(model.body_mocapid[b1])] = dz
            park_slot += 1
        for bid in range(1, int(model.nbody)):
            mid = int(model.body_mocapid[bid])
            if mid >= 0 and bid not in asm_bodies and mid not in parked_mocap_z:
                parked_mocap_z[mid] = park_z_base + float(park_slot) * 2.0
                park_slot += 1

    d.qpos[:] = q_work
    mujoco.mj_forward(model, d)

    # Sync mocap bodies to their forward-kinematics poses (+ parking shift for excluded bodies).
    if int(model.nmocap) > 0:
        for bid in range(1, int(model.nbody)):
            mid = int(model.body_mocapid[bid])
            if mid >= 0:
                mp = d.xpos[bid].copy()
                if mid in parked_mocap_z:
                    mp[2] += parked_mocap_z[mid]
                d.mocap_pos[mid] = mp
                d.mocap_quat[mid] = d.xquat[bid]
        mujoco.mj_forward(model, d)

    # Pin all non-mechanism joints at q_work and hold unrelated position servos at equilibrium.
    active_jids: set[int] = set()
    for b_id in child_subtree:
        jadr_b = int(model.body_jntadr[b_id])
        for k in range(int(model.body_jntnum[b_id])):
            active_jids.add(jadr_b + k)
    if hold_body_id is None:
        anc = int(model.body_parentid[child_bid_j])
        while anc > 0:
            jadr_a = int(model.body_jntadr[anc])
            for k in range(int(model.body_jntnum[anc])):
                active_jids.add(jadr_a + k)
            anc = int(model.body_parentid[anc])

    pinned_q_slices: list[tuple[int, int]] = []
    pinned_v_slices: list[tuple[int, int]] = []
    jnt_qdim_map = {
        int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
        int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
        int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1),
        int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
    }
    for oj in range(int(model.njnt)):
        if oj in active_jids:
            continue
        qd_sz, vd_sz = jnt_qdim_map.get(int(model.jnt_type[oj]), (1, 1))
        qa_o = int(model.jnt_qposadr[oj])
        va_o = int(model.jnt_dofadr[oj])
        pinned_q_slices.append((qa_o, qa_o + qd_sz))
        pinned_v_slices.append((va_o, va_o + vd_sz))

    trn_joint = int(mujoco.mjtTrn.mjTRN_JOINT)
    ctrl_hold = np.zeros(int(model.nu), dtype=np.float64)
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) != trn_joint:
            continue
        ajid = int(model.actuator_trnid[aid, 0])
        if ajid in active_jids or not (0 <= ajid < int(model.njnt)):
            continue
        gear = float(model.actuator_gear[aid, 0])
        g0 = float(model.actuator_gainprm[aid, 0])
        b0 = float(model.actuator_biasprm[aid, 0])
        b1 = float(model.actuator_biasprm[aid, 1])
        if abs(g0) > 1e-12 and abs(gear) > 1e-12:
            q_init_j = float(q_work[int(model.jnt_qposadr[ajid])])
            u_eq = -(b0 + b1 * gear * q_init_j) / g0
            if bool(model.actuator_ctrllimited[aid]):
                u_eq = float(np.clip(u_eq, float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])))
            ctrl_hold[aid] = u_eq

    blocking_pairs: dict[tuple[str, str], float] = {}

    def _record_child_contacts() -> None:
        for ci in range(int(d.ncon)):
            c = d.contact[ci]
            if c.efc_address < 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if (b1 in child_subtree) == (b2 in child_subtree):
                continue
            n1 = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}")
            n2 = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}")
            key = (n1, n2) if n1 <= n2 else (n2, n1)
            pen = max(0.0, -float(c.dist))
            blocking_pairs[key] = max(blocking_pairs.get(key, 0.0), pen)

    q_extreme = float(d.qpos[qadr])
    reached = False
    steps_executed = 0
    for _ in range(int(steps)):
        for qs, qe in pinned_q_slices:
            d.qpos[qs:qe] = q_work[qs:qe]
        for vs, ve in pinned_v_slices:
            d.qvel[vs:ve] = 0.0
        if int(model.nu) > 0:
            d.ctrl[:] = ctrl_hold
        d.qfrc_applied[:] = 0.0
        # Physics-derived bias compensation + drive effort + critically-damped velocity term.
        q_cur = float(d.qpos[qadr])
        qd_cur = float(d.qvel[dof])
        err = float(target_q) - q_cur
        tau_bias = float(d.qfrc_bias[dof])
        tau_pass = float(d.qfrc_passive[dof])
        tau_cmd = tau_bias - tau_pass + float(direction) * float(drive_effort) - float(damping_gain) * qd_cur
        d.qfrc_applied[dof] = float(np.clip(tau_cmd, -float(effort_clip), float(effort_clip)))
        mujoco.mj_step(model, d)
        steps_executed += 1
        for qs, qe in pinned_q_slices:
            d.qpos[qs:qe] = q_work[qs:qe]
        for vs, ve in pinned_v_slices:
            d.qvel[vs:ve] = 0.0
        q_now = float(d.qpos[qadr])
        if direction > 0.0:
            q_extreme = max(q_extreme, q_now)
            if q_now >= float(target_q) - limit_margin:
                reached = True
                break
        else:
            q_extreme = min(q_extreme, q_now)
            if q_now <= float(target_q) + limit_margin:
                reached = True
                break
        if abs(err) > limit_margin and abs(float(d.qvel[dof])) < float(stall_speed):
            _record_child_contacts()

    if not reached:
        _record_child_contacts()

    top_blocks = [
        {"geom_a": k[0], "geom_b": k[1], "max_penetration_m": round(v, 6)}
        for k, v in sorted(blocking_pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]
    return {
        "target_q": float(target_q),
        "achieved_q": float(q_extreme),
        "reached": bool(reached),
        "steps": int(steps_executed),
        "blocking_contacts": top_blocks,
    }


def audit_passive_joint_mobility(
    model: mujoco.MjModel,
    joint: int | str,
    *,
    qpos_init: np.ndarray | None = None,
    hold_root: bool = True,
    exclude_unrelated_movable: bool = True,
    probe_effort: float | None = None,
    effort_factor: float = 2.0,
    probe_duration_s: float = 1.2,
    max_probe_steps: int | None = None,
    limit_reach_fraction: float = 0.02,
    min_coverage_fraction: float = 0.90,
) -> dict[str, Any]:
    """Unhanded compiled-model physical travel test for a passive scalar ``hinge`` or ``slide`` joint.

    Sweeps the joint toward both physical limits from ``qpos_init`` (defaulting to model ``qpos0``),
    masking unrelated movable bodies (such as parked robot hands) when ``exclude_unrelated_movable=True``,
    and verifies that compiled collision hulls do not self-jam the mechanism before entering Pass 2.
    """
    jid = _resolve_joint_id(model, joint)
    jtype = int(model.jnt_type[jid])
    if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
        raise ValueError(f"Joint {joint!r} must be scalar hinge or slide")
    is_hinge = jtype == int(mujoco.mjtJoint.mjJNT_HINGE)
    if not bool(model.jnt_limited[jid]):
        raise ValueError(f"Passive joint {joint!r} must be limited to audit declared travel")
    lo_raw, hi_raw = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
    j_margin = max(0.0, float(model.jnt_margin[jid]))
    if (hi_raw - lo_raw) > 2.0 * j_margin and j_margin > 0.0:
        lo, hi = lo_raw + j_margin, hi_raw - j_margin
    else:
        lo, hi = lo_raw, hi_raw
    span = hi - lo
    if not (math.isfinite(span) and span > 0.0):
        raise ValueError(f"Passive joint {joint!r} has non-positive range [{lo}, {hi}]")

    dt = float(model.opt.timestep)
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"Invalid model timestep: {dt!r}")
    dur_s = float(probe_duration_s)
    if not (math.isfinite(dur_s) and dur_s > 0.0):
        raise ValueError(f"probe_duration_s must be positive finite, got {probe_duration_s!r}")
    min_cov = float(min_coverage_fraction)
    if not (math.isfinite(min_cov) and 0.0 < min_cov <= 1.0):
        raise ValueError(f"min_coverage_fraction must be in (0, 1], got {min_coverage_fraction!r}")
    steps = int(max_probe_steps) if max_probe_steps is not None else max(1, int(round(dur_s / dt)))
    eff_dur_s = steps * dt

    if qpos_init is None:
        q0 = np.asarray(model.qpos0, dtype=np.float64).copy()
    else:
        q0 = np.asarray(qpos_init, dtype=np.float64).reshape(-1).copy()
        if q0.shape != (int(model.nq),):
            raise ValueError(f"qpos_init shape {q0.shape} != ({int(model.nq)},)")

    child_bid = int(model.jnt_bodyid[jid])
    parent_bid = int(model.body_parentid[child_bid])
    child_subtree = _collect_subtree(model, child_bid)
    dof = int(model.jnt_dofadr[jid])

    # Compute exact compiled joint-space inertia M_jj and static breakaway load from MuJoCo dynamics.
    # Uses sparse mj_mulM (O(nv), includes dof_armature, and is invariant across MuJoCo 3.x and 4.x).
    d_dyn = mujoco.MjData(model)
    d_dyn.qpos[:] = q0
    mujoco.mj_fwdPosition(model, d_dyn)
    e_dof = np.zeros(int(model.nv), dtype=np.float64)
    e_dof[dof] = 1.0
    m_col = np.zeros(int(model.nv), dtype=np.float64)
    mujoco.mj_mulM(model, d_dyn, m_col, e_dof)
    i_eff = max(float(m_col[dof]), float(model.dof_armature[dof]), 1e-6)
    f_loss = max(0.0, float(model.dof_frictionloss[dof]))
    d_visc = max(0.0, float(model.dof_damping[dof]))
    k_spring = max(0.0, float(model.jnt_stiffness[jid]))
    g_mag = float(np.linalg.norm(model.opt.gravity))
    m_sub = float(np.sum(model.body_mass[list(child_subtree)]))

    a_req = 2.0 * span / (eff_dur_s * eff_dur_s)
    v_nom = span / eff_dur_s
    if is_hinge:
        anchor = np.asarray(d_dyn.xanchor[jid], dtype=np.float64)
        com = (
            np.average(d_dyn.xipos[list(child_subtree)], weights=model.body_mass[list(child_subtree)], axis=0)
            if m_sub > 0.0
            else np.asarray(d_dyn.xpos[child_bid], dtype=np.float64)
        )
        arm = float(np.linalg.norm(com - anchor))
        grav_load = m_sub * g_mag * arm
    else:
        grav_load = m_sub * g_mag
    base_load = f_loss + k_spring * span + d_visc * v_nom + grav_load + i_eff * a_req

    if probe_effort is None:
        if not (math.isfinite(float(effort_factor)) and float(effort_factor) > 0.0):
            raise ValueError(f"effort_factor must be positive finite, got {effort_factor!r}")
        # First-principles effort: breakaway friction + spring across span + gravity load + inertial acceleration
        # required to traverse `span` within `eff_dur_s` (constant accel a = 2*span / T^2).
        effort = float(effort_factor) * max(base_load, 1e-4)
    else:
        effort = float(probe_effort)
        if not (math.isfinite(effort) and effort > 0.0):
            raise ValueError(f"probe_effort must be positive finite, got {probe_effort!r}")

    # Critically damped probe velocity feedback derived from compiled M_jj and sweep period:
    # kd = 2 * I_eff * (2*pi / eff_dur_s); clip respects effort + compiled dynamic load envelope.
    omega_n = 2.0 * math.pi / max(eff_dur_s, 1e-3)
    damping_gain = 2.0 * i_eff * omega_n
    effort_clip = max(2.0 * effort, effort + base_load)
    stall_speed = 0.01 * v_nom
    margin = float(limit_reach_fraction) * span

    res_hi = _probe_one_direction(
        model,
        jid,
        q0,
        direction=+1.0,
        target_q=hi,
        drive_effort=effort,
        damping_gain=damping_gain,
        effort_clip=effort_clip,
        stall_speed=stall_speed,
        steps=steps,
        hold_body_id=parent_bid if hold_root else None,
        child_subtree=child_subtree,
        limit_margin=margin,
        exclude_unrelated_movable=exclude_unrelated_movable,
    )
    res_lo = _probe_one_direction(
        model,
        jid,
        q0,
        direction=-1.0,
        target_q=lo,
        drive_effort=effort,
        damping_gain=damping_gain,
        effort_clip=effort_clip,
        stall_speed=stall_speed,
        steps=steps,
        hold_body_id=parent_bid if hold_root else None,
        child_subtree=child_subtree,
        limit_margin=margin,
        exclude_unrelated_movable=exclude_unrelated_movable,
    )
    ach_lo = min(res_lo["achieved_q"], float(q0[int(model.jnt_qposadr[jid])]))
    ach_hi = max(res_hi["achieved_q"], float(q0[int(model.jnt_qposadr[jid])]))
    achieved_span = max(0.0, min(hi, ach_hi) - max(lo, ach_lo))
    coverage = float(achieved_span / span)
    jname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}")
    return {
        "schema": "mechanism_mobility_report.v1",
        "joint_name": jname,
        "joint_id": jid,
        "joint_type": "hinge" if is_hinge else "slide",
        "unit": "rad" if is_hinge else "m",
        "body_name": str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, child_bid) or f"body_{child_bid}"),
        "declared_range": [lo, hi],
        "achieved_range": [float(ach_lo), float(ach_hi)],
        "coverage_fraction": round(coverage, 4),
        "raw_coverage_fraction": float(coverage),
        "min_coverage_fraction": float(min_cov),
        "steps": int(res_hi["steps"]) + int(res_lo["steps"]),
        "probe_effort": round(float(effort), 4),
        "low_sweep": res_lo,
        "high_sweep": res_hi,
        "ok": bool(coverage >= min_cov),
    }


__all__ = [
    "audit_body_pair_clearance",
    "audit_passive_joint_mobility",
]
