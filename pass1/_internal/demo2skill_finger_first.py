"""Standalone Demo2Skill-inspired chain-first Pass 1 kinematic retargeting solver.

Starts directly from synced Real-RGB hand root poses (``init_wrists``) and raw joint
tracks (``init_q``), and resolves hand-object, hand-table/static, and non-adjacent
hand self-collisions via hierarchical weighted damped-least-squares (DLS) Jacobians:

  1. Articulated chain joints move first (lowest regularization);
  2. Hand root translation moves only when chains cannot clear or root links penetrate;
  3. Hand root rotation is heavily regularized to preserve Real-RGB wrist orientation;
  4. Deep/thin-wall penetrations that flip MuJoCo local contact normals trigger an
     embodiment-agnostic per-chain neutral-extension escape verified by ``mj_collision``;
  5. Adjacent-frame warm-start selection and non-regressing temporal smoothing keep
     the resulting Pass 2 ``ctx.base()`` smooth without re-introducing penetration.

Zero edits to legacy ``retarget_pass1_min.py``; strictly opt-in via
``retarget_constraints_profile='demo2skill_finger_first_v1'``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

try:
    from pass1._internal.retarget_pass1_min import Retarget28DoFResult
except ImportError:
    from _internal.retarget_pass1_min import Retarget28DoFResult

DEMO2SKILL_SOLVER_VERSION = 'demo2skill_finger_first_v1'


@dataclass(frozen=True)
class Demo2SkillFingerFirstConfig:
    """Public auditable parameters for chain-first kinematic penetration clearing.

    Physical scale basis:
      - ``clearance_margin_m = 0.0005 m`` (0.5 mm): strictly inside ``POS_TOL_M = 0.0008 m``
        (``hardware/arm_hand_kinematics.py``) so ``t=0`` frozen settling starts penetration-free.
      - Hierarchy scales convert angular radians to endpoint displacement (~0.08-0.15 m lever
        arm): chains (``sigma_joint_rad``) yield readily, root translation (``sigma_wrist_pos_m``)
        moves only when needed, and root rotation (``sigma_wrist_rot_rad``) stays tightly anchored
        to Real RGB.
    """

    clearance_margin_m: float = 0.0005
    t0_clearance_margin_m: float = 0.0006
    sigma_pen_m: float = 0.00045
    sigma_joint_rad: float = 0.35
    sigma_wrist_pos_m: float = 0.018
    sigma_wrist_rot_rad: float = 0.015
    damp_joint_rad: float = 0.05
    damp_wrist_pos_m: float = 0.008
    damp_wrist_rot_rad: float = 0.005
    max_joint_step_rad: float = 0.25
    max_wrist_pos_step_m: float = 0.010
    max_wrist_rot_step_rad: float = 0.015
    max_wrist_rot_total_rad: float = math.radians(6.0)
    max_wrist_pos_total_m: float = 0.045
    escape_trigger_m: float = 0.0020
    escape_fractions: tuple[float, ...] = (0.35, 0.70, 1.0)
    fallback_sigma_wrist_pos_m: float = 0.045
    fallback_pos_drift_scale: float = 1.5
    max_iters: int = 16
    t0_max_iters: int = 28
    t0_polish_max_iters: int = 14
    frame_polish_max_iters: int = 8
    frame_polish_ref_pull_scale: float = 0.05
    warmstart_max_wrist_jump_m: float = 0.05
    warmstart_blend_weight: float = 0.5
    converge_pen_m: float = 0.00015
    temporal_smooth_alpha: float = 0.20
    temporal_max_pen_increase_m: float = 0.0002


def _mat3_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _quat_wxyz_to_mat3(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64).reshape(4))
    return m.reshape(3, 3)


def _so3_log_local(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    """Rotation vector in ``R_cur`` body-local frame mapping ``R_cur -> R_tgt``."""
    R_rel = R_cur.T @ R_tgt
    tr = float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))
    theta = math.acos(tr)
    skew = np.array([
        R_rel[2, 1] - R_rel[1, 2],
        R_rel[0, 2] - R_rel[2, 0],
        R_rel[1, 0] - R_rel[0, 1],
    ], dtype=np.float64)
    if theta < 1e-7:
        return 0.5 * skew
    s = math.sin(theta)
    if abs(s) < 1e-7:
        # Near pi: extract unit axis from symmetric part (R_rel + I) / 2
        sym = 0.5 * (R_rel + np.eye(3, dtype=np.float64))
        cols = np.linalg.norm(sym, axis=0)
        axis = sym[:, int(np.argmax(cols))]
        an = float(np.linalg.norm(axis))
        return (axis / an) * theta if an > 1e-12 else np.zeros(3, dtype=np.float64)
    return (0.5 * theta / s) * skew


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, w: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    a = a / na if na > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
    b = b / nb if nb > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.99995:
        out = (1.0 - w) * a + w * b
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta = math.acos(min(1.0, max(-1.0, dot)))
    st = math.sin(theta)
    out = (math.sin((1.0 - w) * theta) / st) * a + (math.sin(w * theta) / st) * b
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _build_hand_kin_meta(
    model: mujoco.MjModel,
    hand_bindings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build hardware-agnostic per-hand kinematic tree, DOF maps, limits, and chain partition."""
    hands_meta: list[dict[str, Any]] = []
    for hi, b in enumerate(hand_bindings):
        root_bid = int(b['body_id'])
        free_jid = int(b['free_jid'])
        jids = [int(j) for j in b['jids']]
        qadrs = [int(model.jnt_qposadr[j]) for j in jids]
        dadrs = [int(model.jnt_dofadr[j]) for j in jids]
        lo = np.array(
            [float(model.jnt_range[j, 0]) if bool(model.jnt_limited[j]) else -math.inf for j in jids],
            dtype=np.float64,
        )
        hi_lim = np.array(
            [float(model.jnt_range[j, 1]) if bool(model.jnt_limited[j]) else math.inf for j in jids],
            dtype=np.float64,
        )
        # Neutral / open target for each joint: 0.0 clipped to physical joint limits.
        q_open = np.clip(np.zeros(len(jids), dtype=np.float64), lo, hi_lim)

        # Collect all bodies belonging to this hand subtree and partition into branch chains.
        hand_bodies: set[int] = {root_bid}
        body_to_branch: dict[int, int] = {}
        for bid in range(1, int(model.nbody)):
            cur = bid
            chain_path = [bid]
            while cur > 0 and cur != root_bid:
                cur = int(model.body_parentid[cur])
                chain_path.append(cur)
            if cur == root_bid:
                hand_bodies.add(bid)
                if len(chain_path) >= 2:
                    # First child directly under root_bid defines the articulated branch.
                    body_to_branch[bid] = int(chain_path[-2])

        # Group hand joint indices by their owning branch root body.
        branch_to_jidx: dict[int, list[int]] = {}
        for j_local, jid in enumerate(jids):
            j_bid = int(model.jnt_bodyid[jid])
            branch_id = body_to_branch.get(j_bid, root_bid)
            branch_to_jidx.setdefault(branch_id, []).append(j_local)

        hand_geoms: set[int] = set()
        for gid in range(int(model.ngeom)):
            if int(model.geom_bodyid[gid]) in hand_bodies:
                hand_geoms.add(gid)

        hands_meta.append({
            'hand_idx': hi,
            'side': str(b['side']),
            'root_bid': root_bid,
            'free_jid': free_jid,
            'free_qadr': int(model.jnt_qposadr[free_jid]),
            'free_dadr': int(model.jnt_dofadr[free_jid]),
            'jids': jids,
            'qadrs': qadrs,
            'dadrs': dadrs,
            'lo': lo,
            'hi': hi_lim,
            'q_open': q_open,
            'hand_bodies': hand_bodies,
            'body_to_branch': body_to_branch,
            'branch_to_jidx': branch_to_jidx,
            'hand_geoms': hand_geoms,
        })
    return hands_meta


def _build_scene_collision_sets(
    model: mujoco.MjModel,
    hands_meta: Sequence[Mapping[str, Any]],
    object_body_ids: Sequence[int],
    static_geom_ids: Sequence[int] | None,
    embodiment: Any | None,
) -> tuple[dict[int, int], set[int], set[int], set[tuple[int, int]]]:
    """Return geom->hand_idx, object_geoms, static_geoms, and excluded adjacent body pairs."""
    geom_to_hand: dict[int, int] = {}
    all_hand_bodies: set[int] = set()
    for hm in hands_meta:
        hi = int(hm['hand_idx'])
        all_hand_bodies.update(hm['hand_bodies'])
        for gid in hm['hand_geoms']:
            geom_to_hand[int(gid)] = hi

    obj_bodies_set: set[int] = set()
    for obid in object_body_ids:
        ob = int(obid)
        if ob <= 0:
            continue
        obj_bodies_set.add(ob)
        for bid in range(1, int(model.nbody)):
            cur = bid
            while cur > 0 and cur != ob:
                cur = int(model.body_parentid[cur])
            if cur == ob:
                obj_bodies_set.add(bid)

    obj_geoms: set[int] = set()
    static_geoms: set[int] = set(int(g) for g in (static_geom_ids or ()) if int(g) >= 0)
    for gid in range(int(model.ngeom)):
        bid = int(model.geom_bodyid[gid])
        if bid in obj_bodies_set:
            obj_geoms.add(gid)
        elif static_geom_ids is None and bid == 0:
            static_geoms.add(gid)

    excluded_pairs: set[tuple[int, int]] = set()
    # Parent-child and same-body exclusions for all hand bodies.
    for bid in all_hand_bodies:
        excluded_pairs.add((bid, bid))
        par = int(model.body_parentid[bid])
        if par in all_hand_bodies:
            excluded_pairs.add((min(bid, par), max(bid, par)))
    if embodiment is not None and callable(getattr(embodiment, 'adjacent_rubbing_pairs', None)):
        try:
            for a, b in embodiment.adjacent_rubbing_pairs(model):
                ia, ib = int(a), int(b)
                excluded_pairs.add((min(ia, ib), max(ia, ib)))
        except Exception:
            pass
    return geom_to_hand, obj_geoms, static_geoms, excluded_pairs


def _set_frame_objects(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_body_ids: Sequence[int],
    obj_poses_f: np.ndarray | None,
    obj_valid_f: np.ndarray | None,
    passive_joint_qadrs: Sequence[int] | None = None,
    passive_joint_pos_f: np.ndarray | None = None,
) -> None:
    if obj_poses_f is not None and obj_body_ids:
        for oi, obid in enumerate(obj_body_ids):
            if obj_valid_f is not None and not bool(obj_valid_f[oi]):
                continue
            ob = int(obid)
            if ob <= 0 or int(model.body_jntnum[ob]) < 1:
                continue
            jid = int(model.body_jntadr[ob])
            if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            qadr = int(model.jnt_qposadr[jid])
            T = obj_poses_f[oi]
            data.qpos[qadr:qadr + 3] = T[:3, 3]
            data.qpos[qadr + 3:qadr + 7] = _mat3_to_quat_wxyz(T[:3, :3])
    if passive_joint_qadrs and passive_joint_pos_f is not None:
        for pi, qadr in enumerate(passive_joint_qadrs):
            val = float(passive_joint_pos_f[pi])
            if math.isfinite(val):
                data.qpos[int(qadr)] = val


def _set_hands_state(
    data: mujoco.MjData,
    hands_meta: Sequence[Mapping[str, Any]],
    wrists_f: np.ndarray,
    q_list: Sequence[np.ndarray],
    hand_valid_f: np.ndarray | None = None,
) -> None:
    for hi, hm in enumerate(hands_meta):
        if hand_valid_f is not None and not bool(hand_valid_f[hi]):
            continue
        fq = int(hm['free_qadr'])
        T = wrists_f[hi]
        data.qpos[fq:fq + 3] = T[:3, 3]
        data.qpos[fq + 3:fq + 7] = _mat3_to_quat_wxyz(T[:3, :3])
        qh = q_list[hi]
        for j_local, qadr in enumerate(hm['qadrs']):
            data.qpos[qadr] = float(qh[j_local])


def _read_hands_state(
    data: mujoco.MjData,
    hands_meta: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, list[np.ndarray]]:
    wrists_out = np.repeat(np.eye(4, dtype=np.float64)[None], len(hands_meta), axis=0)
    qs_out: list[np.ndarray] = []
    for hi, hm in enumerate(hands_meta):
        fq = int(hm['free_qadr'])
        wrists_out[hi, :3, 3] = data.qpos[fq:fq + 3]
        wrists_out[hi, :3, :3] = _quat_wxyz_to_mat3(data.qpos[fq + 3:fq + 7])
        qs_out.append(np.array([float(data.qpos[qadr]) for qadr in hm['qadrs']], dtype=np.float64))
    return wrists_out, qs_out


def _clamp_hands_in_data(
    data: mujoco.MjData,
    hands_meta: Sequence[Mapping[str, Any]],
    ref_wrists_f: np.ndarray,
    cfg: Demo2SkillFingerFirstConfig,
    *,
    hand_valid_f: np.ndarray | None = None,
    max_pos_drift_m: float | None = None,
) -> None:
    """Enforce physical joint limits and soft total wrist drift caps inside ``data.qpos``."""
    pos_cap = cfg.max_wrist_pos_total_m if max_pos_drift_m is None else float(max_pos_drift_m)
    rot_cap = cfg.max_wrist_rot_total_rad
    for hi, hm in enumerate(hands_meta):
        if hand_valid_f is not None and not bool(hand_valid_f[hi]):
            continue
        lo, hi_lim = hm['lo'], hm['hi']
        for j_local, qadr in enumerate(hm['qadrs']):
            v = float(data.qpos[qadr])
            if math.isfinite(lo[j_local]) and v < lo[j_local]:
                v = float(lo[j_local])
            if math.isfinite(hi_lim[j_local]) and v > hi_lim[j_local]:
                v = float(hi_lim[j_local])
            data.qpos[qadr] = v

        fq = int(hm['free_qadr'])
        p_ref = ref_wrists_f[hi, :3, 3]
        R_ref = ref_wrists_f[hi, :3, :3]
        dp = data.qpos[fq:fq + 3] - p_ref
        dp_n = float(np.linalg.norm(dp))
        if pos_cap > 0.0 and dp_n > pos_cap:
            data.qpos[fq:fq + 3] = p_ref + dp * (pos_cap / dp_n)

        q_cur = data.qpos[fq + 3:fq + 7].copy()
        qn = float(np.linalg.norm(q_cur))
        q_cur = q_cur / qn if qn > 1e-12 else _mat3_to_quat_wxyz(R_ref)
        R_cur = _quat_wxyz_to_mat3(q_cur)
        r_err = _so3_log_local(R_ref, R_cur)  # rotation from ref -> cur in ref frame
        r_ang = float(np.linalg.norm(r_err))
        if rot_cap > 0.0 and r_ang > rot_cap:
            axis = r_err / r_ang
            dq_cap = np.zeros(4, dtype=np.float64)
            mujoco.mju_axisAngle2Quat(dq_cap, axis, rot_cap)
            q_ref = _mat3_to_quat_wxyz(R_ref)
            q_clamped = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_clamped, q_ref, dq_cap)
            data.qpos[fq + 3:fq + 7] = q_clamped
        else:
            data.qpos[fq + 3:fq + 7] = q_cur


def _inspect_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_to_hand: Mapping[int, int],
    obj_geoms: set[int],
    static_geoms: set[int],
    excluded_pairs: set[tuple[int, int]],
    margin_m: float,
    hand_valid_f: np.ndarray | None = None,
) -> tuple[list[tuple[int, int, int, int, float, np.ndarray, np.ndarray, str]], dict[str, float]]:
    """Run ``mj_kinematics`` + ``mj_collision`` and return active contacts & penetration stats."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_collision(model, data)

    active: list[tuple[int, int, int, int, float, np.ndarray, np.ndarray, str]] = []
    max_obj = 0.0
    max_static = 0.0
    max_self = 0.0

    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        dist = float(c.dist)
        if dist >= margin_m:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        h1 = geom_to_hand.get(g1, -1)
        h2 = geom_to_hand.get(g2, -1)
        if h1 < 0 and h2 < 0:
            continue
        # Ignore any contact involving an invalid/dropped hand so invalid frames never contaminate stats or escape.
        if hand_valid_f is not None:
            if (h1 >= 0 and not bool(hand_valid_f[h1])) or (h2 >= 0 and not bool(hand_valid_f[h2])):
                continue
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        pen = max(0.0, -dist)

        if h1 >= 0 and h2 >= 0:
            pair = (min(b1, b2), max(b1, b2))
            if pair in excluded_pairs:
                continue
            kind = 'self'
            if pen > max_self:
                max_self = pen
        else:
            other_g = g2 if h1 >= 0 else g1
            if other_g in obj_geoms:
                kind = 'object'
                if pen > max_obj:
                    max_obj = pen
            elif other_g in static_geoms:
                kind = 'static'
                if pen > max_static:
                    max_static = pen
            else:
                continue

        active.append((
            h1, h2, b1, b2, dist,
            np.asarray(c.pos, dtype=np.float64).copy(),
            np.asarray(c.frame[:3], dtype=np.float64).copy(),
            kind,
        ))

    return active, {'obj': max_obj, 'static': max_static, 'self': max_self, 'max': max(max_obj, max_static, max_self)}


def _run_dls_pass(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hands_meta: Sequence[Mapping[str, Any]],
    hand_valid_f: np.ndarray,
    ref_wrists_f: np.ndarray,
    ref_qs_f: Sequence[np.ndarray],
    geom_to_hand: Mapping[int, int],
    obj_geoms: set[int],
    static_geoms: set[int],
    excluded_pairs: set[tuple[int, int]],
    cfg: Demo2SkillFingerFirstConfig,
    *,
    margin_m: float,
    max_iters: int,
    sigma_wrist_pos_m: float | None = None,
    max_pos_drift_m: float | None = None,
    ref_pull_scale: float = 1.0,
) -> dict[str, float]:
    """Run hierarchical weighted DLS iterations in-place on ``data``."""
    nv = int(model.nv)
    jacp1 = np.zeros((3, nv), dtype=np.float64)
    jacp2 = np.zeros((3, nv), dtype=np.float64)
    swp = cfg.sigma_wrist_pos_m if sigma_wrist_pos_m is None else float(sigma_wrist_pos_m)

    # Map active hand tangent DOFs -> compact vector u.
    col_dofs: list[int] = []
    col_hand: list[int] = []
    col_kind: list[str] = []  # 'joint', 'wpos', 'wrot'
    col_jlocal: list[int] = []
    dof_to_col: dict[int, int] = {}

    for hi, hm in enumerate(hands_meta):
        if not bool(hand_valid_f[hi]):
            continue
        for j_local, dadr in enumerate(hm['dadrs']):
            c_idx = len(col_dofs)
            col_dofs.append(int(dadr))
            col_hand.append(hi)
            col_kind.append('joint')
            col_jlocal.append(j_local)
            dof_to_col[int(dadr)] = c_idx
        fd = int(hm['free_dadr'])
        for k in range(3):
            c_idx = len(col_dofs)
            col_dofs.append(fd + k)
            col_hand.append(hi)
            col_kind.append('wpos')
            col_jlocal.append(k)
            dof_to_col[fd + k] = c_idx
        for k in range(3):
            c_idx = len(col_dofs)
            col_dofs.append(fd + 3 + k)
            col_hand.append(hi)
            col_kind.append('wrot')
            col_jlocal.append(k)
            dof_to_col[fd + 3 + k] = c_idx

    m = len(col_dofs)
    if m == 0:
        _, stats = _inspect_contacts(
            model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, margin_m, hand_valid_f
        )
        return stats

    col_dofs_arr = np.array(col_dofs, dtype=np.intp)
    w_ref_diag = np.zeros(m, dtype=np.float64)
    w_damp_diag = np.zeros(m, dtype=np.float64)
    rps = max(0.0, float(ref_pull_scale))
    for c_idx, knd in enumerate(col_kind):
        if knd == 'joint':
            w_ref_diag[c_idx] = rps / (cfg.sigma_joint_rad ** 2)
            w_damp_diag[c_idx] = 1.0 / (cfg.damp_joint_rad ** 2)
        elif knd == 'wpos':
            w_ref_diag[c_idx] = rps / (swp ** 2)
            w_damp_diag[c_idx] = 1.0 / (cfg.damp_wrist_pos_m ** 2)
        else:
            # Always retain wrist rotation anchor so polish never twists Real RGB orientation.
            w_ref_diag[c_idx] = 1.0 / (cfg.sigma_wrist_rot_rad ** 2)
            w_damp_diag[c_idx] = 1.0 / (cfg.damp_wrist_rot_rad ** 2)

    w_pen = 1.0 / (cfg.sigma_pen_m ** 2)
    qvel_step = np.zeros(nv, dtype=np.float64)

    active, stats = _inspect_contacts(
        model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, margin_m, hand_valid_f
    )
    best_qpos = data.qpos.copy()
    best_stats = dict(stats)

    for _ in range(int(max_iters)):
        if not active or stats['max'] <= cfg.converge_pen_m:
            break

        H = np.diag(w_ref_diag + w_damp_diag)
        g = np.zeros(m, dtype=np.float64)

        # Reference tracking gradient: pull toward Real-RGB ref pose & joints.
        for hi, hm in enumerate(hands_meta):
            if not bool(hand_valid_f[hi]):
                continue
            q_ref = ref_qs_f[hi]
            for j_local, (qadr, dadr) in enumerate(zip(hm['qadrs'], hm['dadrs'])):
                c_idx = dof_to_col[int(dadr)]
                g[c_idx] += w_ref_diag[c_idx] * (float(q_ref[j_local]) - float(data.qpos[qadr]))
            fq = int(hm['free_qadr'])
            fd = int(hm['free_dadr'])
            dp_ref = ref_wrists_f[hi, :3, 3] - data.qpos[fq:fq + 3]
            R_cur = _quat_wxyz_to_mat3(data.qpos[fq + 3:fq + 7])
            dr_ref = _so3_log_local(R_cur, ref_wrists_f[hi, :3, :3])
            for k in range(3):
                cp = dof_to_col[fd + k]
                cr = dof_to_col[fd + 3 + k]
                g[cp] += w_ref_diag[cp] * float(dp_ref[k])
                g[cr] += w_ref_diag[cr] * float(dr_ref[k])

        # Contact penetration clearance normal equations.
        for h1, h2, b1, b2, dist, pos, n, _kind in active:
            deficit = margin_m - dist
            if deficit <= 0.0:
                continue
            row = np.zeros(m, dtype=np.float64)
            if h1 >= 0 and bool(hand_valid_f[h1]):
                jacp1.fill(0.0)
                mujoco.mj_jac(model, data, jacp1, None, pos, b1)
                row -= n @ jacp1[:, col_dofs_arr]
            if h2 >= 0 and bool(hand_valid_f[h2]):
                jacp2.fill(0.0)
                mujoco.mj_jac(model, data, jacp2, None, pos, b2)
                row += n @ jacp2[:, col_dofs_arr]
            if float(np.dot(row, row)) < 1e-14:
                continue
            H += w_pen * np.outer(row, row)
            g += (w_pen * deficit) * row

        try:
            u = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            u = np.linalg.lstsq(H, g, rcond=None)[0]

        if not np.isfinite(u).all():
            break

        # Clamp step magnitudes per group (joints, wrist pos, wrist rot).
        qvel_step.fill(0.0)
        for hi, hm in enumerate(hands_meta):
            if not bool(hand_valid_f[hi]):
                continue
            for dadr in hm['dadrs']:
                ci = dof_to_col[int(dadr)]
                qvel_step[int(dadr)] = float(np.clip(u[ci], -cfg.max_joint_step_rad, cfg.max_joint_step_rad))
            fd = int(hm['free_dadr'])
            dp_step = np.array([u[dof_to_col[fd + k]] for k in range(3)], dtype=np.float64)
            dp_n = float(np.linalg.norm(dp_step))
            if dp_n > cfg.max_wrist_pos_step_m:
                dp_step *= cfg.max_wrist_pos_step_m / dp_n
            qvel_step[fd:fd + 3] = dp_step

            dr_step = np.array([u[dof_to_col[fd + 3 + k]] for k in range(3)], dtype=np.float64)
            dr_n = float(np.linalg.norm(dr_step))
            if dr_n > cfg.max_wrist_rot_step_rad:
                dr_step *= cfg.max_wrist_rot_step_rad / dr_n
            qvel_step[fd + 3:fd + 6] = dr_step

        if float(np.max(np.abs(qvel_step))) < 1e-6:
            break

        mujoco.mj_integratePos(model, data.qpos, qvel_step, 1.0)
        _clamp_hands_in_data(
            data, hands_meta, ref_wrists_f, cfg, hand_valid_f=hand_valid_f, max_pos_drift_m=max_pos_drift_m
        )
        active, stats = _inspect_contacts(
            model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, margin_m, hand_valid_f
        )
        if stats['max'] < best_stats['max'] - 1e-7:
            best_qpos = data.qpos.copy()
            best_stats = dict(stats)

    if stats['max'] > best_stats['max'] + 1e-7:
        data.qpos[:] = best_qpos
        _, stats = _inspect_contacts(
            model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, margin_m, hand_valid_f
        )
    return stats


def _try_chain_open_escape(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hands_meta: Sequence[Mapping[str, Any]],
    hand_valid_f: np.ndarray,
    ref_wrists_f: np.ndarray,
    ref_qs_f: Sequence[np.ndarray],
    geom_to_hand: Mapping[int, int],
    obj_geoms: set[int],
    static_geoms: set[int],
    excluded_pairs: set[tuple[int, int]],
    cfg: Demo2SkillFingerFirstConfig,
    *,
    margin_m: float,
    max_iters: int,
) -> dict[str, float]:
    """Escape thin-wall / deep-cavity inverted normals by stepping stuck chains toward open neutral."""
    active, base_stats = _inspect_contacts(
        model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, margin_m, hand_valid_f
    )
    if base_stats['max'] <= cfg.escape_trigger_m:
        return base_stats

    # Identify stuck branches per hand (only branches with pen > escape_trigger_m).
    stuck_by_hand: dict[int, set[int]] = {}
    for h1, h2, b1, b2, dist, _pos, _n, kind in active:
        if -dist <= cfg.escape_trigger_m or kind not in ('object', 'static'):
            continue
        for h_idx, b_id in ((h1, b1), (h2, b2)):
            if h_idx >= 0 and bool(hand_valid_f[h_idx]):
                br = hands_meta[h_idx]['body_to_branch'].get(b_id)
                if br is not None:
                    stuck_by_hand.setdefault(h_idx, set()).add(br)

    best_qpos = data.qpos.copy()
    best_stats = dict(base_stats)

    if stuck_by_hand:
        saved_qpos = data.qpos.copy()
        # Try stepping stuck chains toward (a) zero-neutral q_open, then (b) opposite physical limit away from q_cur.
        for target_mode in ('open', 'far_limit'):
            for frac in cfg.escape_fractions:
                data.qpos[:] = saved_qpos
                for h_idx, branches in stuck_by_hand.items():
                    hm = hands_meta[h_idx]
                    lo_h, hi_h = hm['lo'], hm['hi']
                    for br in branches:
                        for j_local in hm['branch_to_jidx'].get(br, ()):
                            qadr = hm['qadrs'][j_local]
                            q_cur = float(data.qpos[qadr])
                            if target_mode == 'open':
                                q_tgt = float(hm['q_open'][j_local])
                            else:
                                lo_v, hi_v = float(lo_h[j_local]), float(hi_h[j_local])
                                if math.isfinite(lo_v) and math.isfinite(hi_v):
                                    q_tgt = lo_v if (q_cur - lo_v) >= (hi_v - q_cur) else hi_v
                                else:
                                    q_tgt = float(hm['q_open'][j_local])
                            data.qpos[qadr] = (1.0 - frac) * q_cur + frac * q_tgt
                _clamp_hands_in_data(data, hands_meta, ref_wrists_f, cfg, hand_valid_f=hand_valid_f)
                cand_stats = _run_dls_pass(
                    model, data, hands_meta, hand_valid_f, ref_wrists_f, ref_qs_f,
                    geom_to_hand, obj_geoms, static_geoms, excluded_pairs, cfg,
                    margin_m=margin_m, max_iters=max_iters,
                )
                if cand_stats['max'] < best_stats['max'] - 1e-5:
                    best_qpos = data.qpos.copy()
                    best_stats = dict(cand_stats)
                    if best_stats['max'] <= cfg.escape_trigger_m:
                        break
            if best_stats['max'] <= cfg.escape_trigger_m:
                break
        data.qpos[:] = best_qpos

    # If palm/root or deep cavity STILL penetrates > escape_trigger_m, allow relaxed wrist translation
    # (keeping wrist rotation strictly bounded to preserve Real RGB orientation).
    if best_stats['max'] > cfg.escape_trigger_m:
        cand_stats = _run_dls_pass(
            model, data, hands_meta, hand_valid_f, ref_wrists_f, ref_qs_f,
            geom_to_hand, obj_geoms, static_geoms, excluded_pairs, cfg,
            margin_m=margin_m,
            max_iters=max_iters,
            sigma_wrist_pos_m=cfg.fallback_sigma_wrist_pos_m,
            max_pos_drift_m=cfg.max_wrist_pos_total_m * cfg.fallback_pos_drift_scale,
        )
        if cand_stats['max'] < best_stats['max'] - 1e-5:
            best_qpos = data.qpos.copy()
            best_stats = dict(cand_stats)
        else:
            data.qpos[:] = best_qpos

    return best_stats


def retarget_bimanual_demo2skill_finger_first(
    *,
    model: mujoco.MjModel,
    hand_sides: Sequence[str],
    init_wrists: np.ndarray,
    init_q: np.ndarray,
    hand_bindings: Sequence[Mapping[str, Any]],
    object_poses: np.ndarray | None = None,
    object_body_ids: Sequence[int] | None = None,
    object_valid: np.ndarray | None = None,
    hand_valid: np.ndarray | None = None,
    static_geom_ids: Sequence[int] | None = None,
    embodiment: Any | None = None,
    config: Demo2SkillFingerFirstConfig | None = None,
    passive_joint_qadrs: Sequence[int] | None = None,
    passive_joint_positions: np.ndarray | None = None,
) -> Retarget28DoFResult:
    """Solve chain-first penetration-free kinematic retargeting across all frames."""
    t_start = time.monotonic()
    cfg = config if isinstance(config, Demo2SkillFingerFirstConfig) else Demo2SkillFingerFirstConfig()
    sides = tuple(str(s) for s in hand_sides)
    wrists_in = np.asarray(init_wrists, dtype=np.float64)
    q_in = np.asarray(init_q, dtype=np.float64)
    n_frames, n_hands = int(wrists_in.shape[0]), int(wrists_in.shape[1])
    if len(sides) != n_hands or len(hand_bindings) != n_hands:
        raise ValueError(f'hand count mismatch: sides={len(sides)}, wrists={n_hands}, bindings={len(hand_bindings)}')

    hv = (
        np.ones((n_frames, n_hands), dtype=bool)
        if hand_valid is None
        else np.asarray(hand_valid, dtype=bool).reshape(n_frames, n_hands)
    )
    obj_bids = [int(b) for b in (object_body_ids or ())]
    obj_p = None if object_poses is None else np.asarray(object_poses, dtype=np.float64)
    obj_v = None if object_valid is None else np.asarray(object_valid, dtype=bool)
    raw_pj_qadrs = tuple(passive_joint_qadrs or ())
    if any(isinstance(q, (bool, np.bool_)) for q in raw_pj_qadrs):
        raise ValueError('passive_joint_qadrs must contain integer qpos addresses, not bool')
    pj_qadrs = [int(q) for q in raw_pj_qadrs]
    pj_pos: np.ndarray | None = None
    if pj_qadrs or passive_joint_positions is not None:
        if not pj_qadrs or passive_joint_positions is None:
            raise ValueError('passive_joint_qadrs and passive_joint_positions must both be provided together')
        if isinstance(passive_joint_positions, (bool, np.bool_)):
            raise ValueError('passive_joint_positions must contain finite numbers, not bool')
        if isinstance(passive_joint_positions, (list, tuple)):
            _stk = list(passive_joint_positions)
            while _stk:
                _it = _stk.pop()
                if isinstance(_it, (bool, np.bool_)):
                    raise ValueError('passive_joint_positions must contain finite numbers, not bool')
                if isinstance(_it, (list, tuple)):
                    _stk.extend(_it)
        raw_pj_pos = np.asarray(passive_joint_positions)
        if raw_pj_pos.dtype == np.bool_ or (
            raw_pj_pos.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in raw_pj_pos.flat)
        ):
            raise ValueError('passive_joint_positions must contain finite numbers, not bool')
        pj_pos = np.asarray(raw_pj_pos, dtype=np.float64)
        if pj_pos.shape != (n_frames, len(pj_qadrs)) or not bool(np.isfinite(pj_pos).all()):
            raise ValueError(
                f'passive_joint_positions must be finite with shape {(n_frames, len(pj_qadrs))}, got {pj_pos.shape}'
            )
        for qadr in pj_qadrs:
            if not (0 <= qadr < int(model.nq)):
                raise ValueError(f'passive_joint_qadr {qadr} out of bounds for model.nq={int(model.nq)}')

    hands_meta = _build_hand_kin_meta(model, hand_bindings)
    geom_to_hand, obj_geoms, static_geoms, excluded_pairs = _build_scene_collision_sets(
        model, hands_meta, obj_bids, static_geom_ids, embodiment,
    )

    q_slices: list[tuple[int, int]] = []
    cur = 0
    for hm in hands_meta:
        nj = len(hm['jids'])
        q_slices.append((cur, cur + nj))
        cur += nj
    if cur != int(q_in.shape[1]):
        raise ValueError(f'init_q width {q_in.shape[1]} != total bound hand joints {cur}')

    out_wrists = wrists_in.copy()
    out_q = q_in.copy()
    per_frame_diag: list[dict[str, Any]] = []

    data = mujoco.MjData(model)
    base_qpos = model.qpos0.copy()

    obj_pens = np.zeros(n_frames, dtype=np.float64)
    static_pens = np.zeros(n_frames, dtype=np.float64)
    self_pens = np.zeros(n_frames, dtype=np.float64)
    wrist_pos_drifts = np.zeros((n_frames, n_hands), dtype=np.float64)
    wrist_rot_drifts_deg = np.zeros((n_frames, n_hands), dtype=np.float64)

    for fi in range(n_frames):
        ref_wrists_f = wrists_in[fi]
        ref_qs_f = [q_in[fi, a:b].copy() for a, b in q_slices]
        hv_f = hv[fi]
        obj_pf = None if obj_p is None else obj_p[fi]
        obj_vf = None if obj_v is None else obj_v[fi]
        margin_f = cfg.t0_clearance_margin_m if fi == 0 else cfg.clearance_margin_m
        iters_f = cfg.t0_max_iters if fi == 0 else cfg.max_iters

        # Start from raw Real RGB pose; for fi > 0, check if gentle warm-start from fi-1 starts cleaner.
        if not np.any(hv_f):
            continue
        seed_wrists = ref_wrists_f.copy()
        seed_qs = [q.copy() for q in ref_qs_f]

        data.qpos[:] = base_qpos
        _set_frame_objects(
            model, data, obj_bids, obj_pf, obj_vf,
            passive_joint_qadrs=pj_qadrs,
            passive_joint_pos_f=None if pj_pos is None else pj_pos[fi],
        )
        _set_hands_state(data, hands_meta, seed_wrists, seed_qs, hand_valid_f=hv_f)
        _clamp_hands_in_data(data, hands_meta, ref_wrists_f, cfg, hand_valid_f=hv_f)

        if fi > 0:
            _, raw_stats = _inspect_contacts(
                model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, margin_f, hv_f
            )
            if raw_stats['max'] > cfg.converge_pen_m:
                # Test warm-start from previous frame's joint offset delta applied onto current frame.
                qpos_raw_saved = data.qpos.copy()
                ws_wrists = ref_wrists_f.copy()
                ws_qs = [q.copy() for q in ref_qs_f]
                ws_alpha = float(cfg.warmstart_blend_weight)
                for hi in range(n_hands):
                    if not (bool(hv_f[hi]) and bool(hv[fi - 1, hi])):
                        continue
                    jump = float(np.linalg.norm(wrists_in[fi, hi, :3, 3] - wrists_in[fi - 1, hi, :3, 3]))
                    if jump < cfg.warmstart_max_wrist_jump_m:
                        a, b = q_slices[hi]
                        dq_prev = out_q[fi - 1, a:b] - q_in[fi - 1, a:b]
                        ws_qs[hi] = ref_qs_f[hi] + ws_alpha * dq_prev
                        dp_prev = out_wrists[fi - 1, hi, :3, 3] - wrists_in[fi - 1, hi, :3, 3]
                        ws_wrists[hi, :3, 3] = ref_wrists_f[hi, :3, 3] + ws_alpha * dp_prev
                _set_hands_state(data, hands_meta, ws_wrists, ws_qs, hand_valid_f=hv_f)
                _clamp_hands_in_data(data, hands_meta, ref_wrists_f, cfg, hand_valid_f=hv_f)
                _, ws_stats = _inspect_contacts(
                    model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, margin_f, hv_f
                )
                if ws_stats['max'] > raw_stats['max'] + 1e-4:
                    data.qpos[:] = qpos_raw_saved

        stats = _run_dls_pass(
            model, data, hands_meta, hv_f, ref_wrists_f, ref_qs_f,
            geom_to_hand, obj_geoms, static_geoms, excluded_pairs, cfg,
            margin_m=margin_f, max_iters=iters_f,
        )
        if stats['max'] > cfg.escape_trigger_m or (fi == 0 and stats['max'] > cfg.converge_pen_m):
            stats = _try_chain_open_escape(
                model, data, hands_meta, hv_f, ref_wrists_f, ref_qs_f,
                geom_to_hand, obj_geoms, static_geoms, excluded_pairs, cfg,
                margin_m=margin_f, max_iters=iters_f,
            )

        # Eliminate spring-back equilibrium residual with best-seen rollback protection.
        if fi == 0 and stats['max'] > cfg.converge_pen_m:
            saved_q = data.qpos.copy()
            cand_stats = _run_dls_pass(
                model, data, hands_meta, hv_f, ref_wrists_f, ref_qs_f,
                geom_to_hand, obj_geoms, static_geoms, excluded_pairs, cfg,
                margin_m=margin_f,
                max_iters=cfg.t0_polish_max_iters,
                sigma_wrist_pos_m=cfg.fallback_sigma_wrist_pos_m,
                max_pos_drift_m=cfg.max_wrist_pos_total_m * cfg.fallback_pos_drift_scale,
                ref_pull_scale=0.0,
            )
            if cand_stats['max'] < stats['max'] - 1e-7:
                stats = cand_stats
            else:
                data.qpos[:] = saved_q
        elif stats['max'] > cfg.clearance_margin_m:
            saved_q = data.qpos.copy()
            cand_stats = _run_dls_pass(
                model, data, hands_meta, hv_f, ref_wrists_f, ref_qs_f,
                geom_to_hand, obj_geoms, static_geoms, excluded_pairs, cfg,
                margin_m=margin_f,
                max_iters=cfg.frame_polish_max_iters,
                ref_pull_scale=cfg.frame_polish_ref_pull_scale,
            )
            if cand_stats['max'] < stats['max'] - 1e-7:
                stats = cand_stats
            else:
                data.qpos[:] = saved_q

        sol_w, sol_qs = _read_hands_state(data, hands_meta)
        for hi, (a, b) in enumerate(q_slices):
            if bool(hv_f[hi]):
                out_wrists[fi, hi] = sol_w[hi]
                out_q[fi, a:b] = sol_qs[hi]
        obj_pens[fi] = stats['obj']
        static_pens[fi] = stats['static']
        self_pens[fi] = stats['self']

    # Non-regressing 3-point temporal smoothing on interior frames (never touches frame 0).
    alpha = float(cfg.temporal_smooth_alpha)
    if alpha > 0.0 and n_frames >= 3:
        raw_solved_w = out_wrists.copy()
        raw_solved_q = out_q.copy()
        for fi in range(1, n_frames - 1):
            hv_f = hv[fi]
            if not np.any(hv_f):
                continue
            cand_w = raw_solved_w[fi].copy()
            cand_q = raw_solved_q[fi].copy()
            any_smoothed = False
            for hi in range(n_hands):
                if not (bool(hv[fi - 1, hi]) and bool(hv[fi, hi]) and bool(hv[fi + 1, hi])):
                    continue
                any_smoothed = True
                a, b = q_slices[hi]
                cand_q[a:b] = (
                    (1.0 - 2.0 * alpha) * raw_solved_q[fi, a:b]
                    + alpha * raw_solved_q[fi - 1, a:b]
                    + alpha * raw_solved_q[fi + 1, a:b]
                )
                cand_w[hi, :3, 3] = (
                    (1.0 - 2.0 * alpha) * raw_solved_w[fi, hi, :3, 3]
                    + alpha * raw_solved_w[fi - 1, hi, :3, 3]
                    + alpha * raw_solved_w[fi + 1, hi, :3, 3]
                )
                q_mid = _mat3_to_quat_wxyz(raw_solved_w[fi, hi, :3, :3])
                q_prev = _mat3_to_quat_wxyz(raw_solved_w[fi - 1, hi, :3, :3])
                q_next = _mat3_to_quat_wxyz(raw_solved_w[fi + 1, hi, :3, :3])
                q_avg = _quat_slerp(q_prev, q_next, 0.5)
                cand_w[hi, :3, :3] = _quat_wxyz_to_mat3(_quat_slerp(q_mid, q_avg, 2.0 * alpha))
            if not any_smoothed:
                continue

            data.qpos[:] = base_qpos
            _set_frame_objects(
                model, data, obj_bids,
                None if obj_p is None else obj_p[fi],
                None if obj_v is None else obj_v[fi],
                passive_joint_qadrs=pj_qadrs,
                passive_joint_pos_f=None if pj_pos is None else pj_pos[fi],
            )
            _set_hands_state(data, hands_meta, cand_w, [cand_q[a:b] for a, b in q_slices], hand_valid_f=hv_f)
            _clamp_hands_in_data(data, hands_meta, wrists_in[fi], cfg, hand_valid_f=hv_f)
            _, sm_stats = _inspect_contacts(
                model, data, geom_to_hand, obj_geoms, static_geoms, excluded_pairs, cfg.clearance_margin_m, hv_f
            )
            orig_max = max(obj_pens[fi], static_pens[fi], self_pens[fi])
            if sm_stats['max'] <= orig_max + cfg.temporal_max_pen_increase_m:
                sw, sqs = _read_hands_state(data, hands_meta)
                for hi, (a, b) in enumerate(q_slices):
                    if bool(hv_f[hi]):
                        out_wrists[fi, hi] = sw[hi]
                        out_q[fi, a:b] = sqs[hi]
                obj_pens[fi] = sm_stats['obj']
                static_pens[fi] = sm_stats['static']
                self_pens[fi] = sm_stats['self']

    # Compute final wrist drift diagnostics strictly on valid (frame, hand) entries (never poisoned by invalid NaNs).
    valid_pos_drifts: list[float] = []
    valid_rot_drifts_deg: list[float] = []
    for fi in range(n_frames):
        frame_pos_vals: list[float] = []
        frame_rot_vals: list[float] = []
        for hi in range(n_hands):
            if not bool(hv[fi, hi]):
                continue
            dp_v = float(np.linalg.norm(out_wrists[fi, hi, :3, 3] - wrists_in[fi, hi, :3, 3]))
            r_err = _so3_log_local(wrists_in[fi, hi, :3, :3], out_wrists[fi, hi, :3, :3])
            dr_v = math.degrees(float(np.linalg.norm(r_err)))
            wrist_pos_drifts[fi, hi] = dp_v
            wrist_rot_drifts_deg[fi, hi] = dr_v
            if math.isfinite(dp_v):
                frame_pos_vals.append(dp_v)
                valid_pos_drifts.append(dp_v)
            if math.isfinite(dr_v):
                frame_rot_vals.append(dr_v)
                valid_rot_drifts_deg.append(dr_v)
        per_frame_diag.append({
            'frame': fi,
            'max_object_pen_m': round(float(obj_pens[fi]), 6),
            'max_static_pen_m': round(float(static_pens[fi]), 6),
            'max_self_pen_m': round(float(self_pens[fi]), 6),
            'max_wrist_pos_drift_m': round(max(frame_pos_vals), 6) if frame_pos_vals else 0.0,
            'max_wrist_rot_drift_deg': round(max(frame_rot_vals), 4) if frame_rot_vals else 0.0,
        })

    valid_frame_mask = np.any(hv, axis=1) if n_frames and n_hands else np.zeros(n_frames, dtype=bool)
    v_obj = obj_pens[valid_frame_mask]
    v_static = static_pens[valid_frame_mask]
    v_self = self_pens[valid_frame_mask]
    joint_names = tuple(str(jn) for b in hand_bindings for jn in b['joint_names'])
    elapsed_s = time.monotonic() - t_start
    summary: dict[str, Any] = {
        'solver': DEMO2SKILL_SOLVER_VERSION,
        'retarget_constraints_profile': DEMO2SKILL_SOLVER_VERSION,
        'n_frames': n_frames,
        'n_hands': n_hands,
        'elapsed_s': round(float(elapsed_s), 4),
        't0_max_object_pen_m': round(float(obj_pens[0]), 6) if (n_frames and bool(valid_frame_mask[0])) else 0.0,
        't0_max_static_pen_m': round(float(static_pens[0]), 6) if (n_frames and bool(valid_frame_mask[0])) else 0.0,
        't0_max_self_pen_m': round(float(self_pens[0]), 6) if (n_frames and bool(valid_frame_mask[0])) else 0.0,
        'object_pen_med_m': round(float(np.median(v_obj)), 6) if v_obj.size else 0.0,
        'object_pen_p90_m': round(float(np.percentile(v_obj, 90)), 6) if v_obj.size else 0.0,
        'object_pen_max_m': round(float(np.max(v_obj)), 6) if v_obj.size else 0.0,
        'static_pen_max_m': round(float(np.max(v_static)), 6) if v_static.size else 0.0,
        'self_pen_p90_m': round(float(np.percentile(v_self, 90)), 6) if v_self.size else 0.0,
        'self_pen_max_m': round(float(np.max(v_self)), 6) if v_self.size else 0.0,
        'wrist_pos_drift_med_m': round(float(np.median(valid_pos_drifts)), 6) if valid_pos_drifts else 0.0,
        'wrist_pos_drift_p90_m': round(float(np.percentile(valid_pos_drifts, 90)), 6) if valid_pos_drifts else 0.0,
        'wrist_pos_drift_max_m': round(float(np.max(valid_pos_drifts)), 6) if valid_pos_drifts else 0.0,
        'wrist_rot_drift_med_deg': round(float(np.median(valid_rot_drifts_deg)), 4) if valid_rot_drifts_deg else 0.0,
        'wrist_rot_drift_max_deg': round(float(np.max(valid_rot_drifts_deg)), 4) if valid_rot_drifts_deg else 0.0,
    }
    return Retarget28DoFResult(
        wrists=out_wrists,
        q=out_q,
        hand_sides=sides,
        joint_names=joint_names,
        per_frame_diagnostics=per_frame_diag,
        summary=summary,
        timed_out=False,
    )


__all__ = [
    'DEMO2SKILL_SOLVER_VERSION',
    'Demo2SkillFingerFirstConfig',
    'retarget_bimanual_demo2skill_finger_first',
]
