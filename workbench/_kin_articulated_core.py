"""Core white-box 1-DoF articulated mechanism discovery, constraint-free RNE dynamics, planar support, and Coulomb LP.

Design invariants (strictly white-box, embodiment-agnostic, and 5-red-line compliant):
- Zero hardcoded anatomy/part/object/task names or action verbs; zero hidden ``mj_step`` rollouts;
  zero ``ctx.data`` mutation (every MuJoCo query executes on a private ``mujoco.MjData(model)``).
- Exact constraint-free inverse dynamics via ``mj_fwdPosition + mj_fwdVelocity + mj_passive + mj_rne + mj_mulM``,
  completely immune to free-base drop, contact constraints, joint-limit margins, and parked ghost hands.
- Strict SSOT passive-joint state recovery via ``core.sim.passive_joints`` and scene coupling
  ``reference_passive_qpos`` (zero duplicated rest-frame kinematics).
- Exact MuJoCo pair/priority friction (never fabricates nonzero friction when compiled ``mu == 0``).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.optimize import linprog

from core.sim.passive_joints import (
    build_passive_joint_kinematics,
    extract_passive_joint_state,
)

from ._kin_hand_geom import get_static_meta_fast
from .kinematics_math import (
    quat_hemisphere_align,
    quat_normalize_wxyz,
    quat_slerp_wxyz,
    quat_wxyz_to_mat3,
)

# Standard inscribed octagonal Coulomb friction-cone approximation (cos(pi/8) = 0.9239, overridable via cone_sides).
DEFAULT_CONE_SIDES: int = 8


def as_float_array(label: str, val: Any) -> np.ndarray:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f'{label} must be numeric, not bool')
    if isinstance(val, (list, tuple)):
        stack = list(val)
        while stack:
            item = stack.pop()
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(f'{label} must contain numbers, not bool')
            if isinstance(item, (list, tuple)):
                stack.extend(item)
    raw = np.asarray(val)
    if raw.dtype == np.bool_:
        raise ValueError(f'{label} must be numeric, not bool')
    if raw.dtype == object:
        obj_stack = list(raw.flat)
        while obj_stack:
            item = obj_stack.pop()
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(f'{label} must contain numbers, not bool')
            if isinstance(item, (list, tuple)):
                obj_stack.extend(item)
            elif isinstance(item, np.ndarray):
                if item.dtype == np.bool_:
                    raise ValueError(f'{label} must contain numbers, not bool')
                if item.dtype == object:
                    obj_stack.extend(item.flat)
    arr = np.asarray(raw, dtype=np.float64)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f'{label} must contain finite numbers')
    return arr


def require_bool(label: str, val: Any) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f'{label} must be bool, got {type(val).__name__}')
    return bool(val)


def require_finite_float(
    label: str,
    val: Any,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f'{label} must be float, not bool')
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f'{label} must be finite, got {val!r}')
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f'{label} must be > {min_val}, got {fv}')
        if not strict_min and fv < min_val:
            raise ValueError(f'{label} must be >= {min_val}, got {fv}')
    return fv


def require_float_seq(label: str, val: Any) -> np.ndarray:
    if isinstance(val, (bool, np.bool_, str, bytes, Mapping)):
        raise TypeError(f'{label} must be a sequence of finite floats')
    arr = as_float_array(label, val).reshape(-1)
    if arr.size == 0:
        raise ValueError(f'{label} must be a non-empty sequence of finite floats')
    return arr


def unit_vec3(raw: Any, label: str) -> np.ndarray:
    v = as_float_array(label, raw).reshape(-1)
    if v.size != 3:
        raise ValueError(f'{label} must be a 3D vector')
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        raise ValueError(f'{label} must be non-zero')
    return v / n


def interp_pose_track_local(
    times_s: np.ndarray,
    pos_m: np.ndarray,
    quat_wxyz: np.ndarray,
    query_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rt = np.asarray(times_s, dtype=np.float64).reshape(-1)
    p = np.asarray(pos_m, dtype=np.float64).reshape(-1, 3)
    q = quat_hemisphere_align(quat_normalize_wxyz(np.asarray(quat_wxyz, dtype=np.float64).reshape(-1, 4)))
    qt = np.asarray(query_t, dtype=np.float64).reshape(-1)
    if rt.size == 1:
        return np.broadcast_to(p[:1], (qt.size, 3)).copy(), np.broadcast_to(q[:1], (qt.size, 4)).copy()
    clamped = np.clip(qt, rt[0], rt[-1])
    p_out = np.stack([np.interp(clamped, rt, p[:, d]) for d in range(3)], axis=-1)
    right = np.clip(np.searchsorted(rt, clamped, side='right'), 1, len(rt) - 1)
    left = right - 1
    denom = rt[right] - rt[left]
    u = np.where(denom > 1e-12, np.clip((clamped - rt[left]) / np.where(denom > 1e-12, denom, 1.0), 0.0, 1.0), 0.0)
    q_out = quat_hemisphere_align(quat_slerp_wxyz(q[left], q[right], u))
    return p_out, q_out


def unpack_kf(keyframe: Mapping[str, Any], nu: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    if not isinstance(keyframe, Mapping):
        raise TypeError(f'keyframe must be a mapping, got {type(keyframe).__name__}')
    p = as_float_array('keyframe.pos_m', keyframe['pos_m']).reshape(3)
    q = quat_normalize_wxyz(as_float_array('keyframe.quat_wxyz', keyframe['quat_wxyz']).reshape(4))
    u = as_float_array('keyframe.ctrl', keyframe['ctrl']).reshape(-1)
    if u.size != int(nu):
        raise ValueError(f'keyframe.ctrl length {u.size} != model.nu {nu}')
    ts_raw = keyframe.get('t_s')
    ts = None if ts_raw is None else float(ts_raw)
    return p, q, u, ts


def resolve_side_geoms(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    *,
    include_root_geoms: bool = True,
) -> list[int]:
    gids: list[int] = []
    seen: set[int] = set()
    root_bids: list[int] = []
    for ch in chains:
        if str(ch.get('side')) != str(side):
            continue
        rb = ch.get('root_body_id')
        if rb is not None and int(rb) > 0 and int(rb) not in root_bids:
            root_bids.append(int(rb))
        for g in (ch.get('geom_ids') or ()):
            gi = int(g)
            if gi not in seen and 0 <= gi < int(model.ngeom):
                if int(model.geom_contype[gi]) != 0 or int(model.geom_conaffinity[gi]) != 0:
                    seen.add(gi)
                    gids.append(gi)
    if include_root_geoms:
        for rb in root_bids:
            for gi in body_collision_geoms(model, rb):
                if gi not in seen:
                    seen.add(gi)
                    gids.append(gi)
    if not gids:
        raise ValueError(f'No active collision geoms found on side {side!r}')
    return gids


def resolve_contact_geom_token(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    token: int | str,
    valid_gset: set[int],
) -> int:
    if isinstance(token, (int, np.integer)) and not isinstance(token, bool):
        gi = int(token)
        if gi not in valid_gset:
            raise ValueError(f'geom_id {gi} does not belong to active chains on side {side!r}')
        return gi
    tok = str(token).strip()
    for ch in chains:
        if str(ch.get('side')) != str(side):
            continue
        if str(ch.get('chain_id')) == tok or tok in tuple(str(t) for t in (ch.get('region_tags') or ())):
            c_geoms = [int(g) for g in (ch.get('geom_ids') or ()) if int(g) in valid_gset]
            if c_geoms:
                return c_geoms[-1]
    gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tok))
    if gid >= 0 and gid in valid_gset:
        return gid
    raise KeyError(f'Unknown contact geom/chain {token!r} on side {side!r}')


def resolve_body_id(model: mujoco.MjModel, meta: Mapping[str, Any] | None, target: Any) -> int:
    if isinstance(target, (int, np.integer)) and not isinstance(target, bool):
        bid = int(target)
        if 0 < bid < int(model.nbody):
            return bid
        raise ValueError(f'body_id {bid} out of range')
    tok = str(target).strip()
    if isinstance(meta, Mapping):
        for o in (meta.get('objects') or ()):
            if isinstance(o, Mapping) and str(o.get('id') or '') == tok and o.get('body_id') is not None:
                return int(o['body_id'])
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tok))
    if bid > 0:
        return bid
    raise KeyError(f'Unknown body/entity {target!r}')


def collect_subtree_ids(model: mujoco.MjModel, root_bid: int) -> list[int]:
    sel = {int(root_bid)}
    for b in range(int(root_bid) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in sel:
            sel.add(b)
    return sorted(sel)


def body_collision_geoms(model: mujoco.MjModel, bid: int) -> list[int]:
    gadr = int(model.body_geomadr[bid])
    gnum = int(model.body_geomnum[bid])
    return [
        int(gid)
        for gid in range(gadr, gadr + gnum)
        if int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0
    ]


def body_has_free_joint(model: mujoco.MjModel, bid: int) -> int | None:
    jadr = int(model.body_jntadr[bid])
    jnum = int(model.body_jntnum[bid])
    free_t = int(mujoco.mjtJoint.mjJNT_FREE)
    for k in range(jnum):
        jid = jadr + k
        if int(model.jnt_type[jid]) == free_t:
            return int(jid)
    return None


def is_static_world_body(model: mujoco.MjModel, body_id: int) -> bool:
    """Return True iff ``body_id`` is ``worldbody`` (0) or rigidly welded to ``worldbody`` with no joints/mocap."""
    cur = int(body_id)
    if cur == 0:
        return True
    if int(model.body_weldid[cur]) != 0:
        return False
    while cur > 0:
        if int(model.body_jntnum[cur]) > 0 or int(model.body_mocapid[cur]) >= 0:
            return False
        cur = int(model.body_parentid[cur])
    return True


def apply_free_base_pose(model: mujoco.MjModel, data: mujoco.MjData, root_bid: int, base_pose: Any) -> None:
    """Validate and apply a 7D ``(xyz + wxyz)`` base pose to ``root_bid``'s free joint on private ``data``."""
    if base_pose is None:
        return
    bp = as_float_array('base_pose', base_pose).reshape(-1)
    if bp.size != 7:
        raise ValueError(f'base_pose must be 7D [x,y,z,qw,qx,qy,qz], got shape {bp.shape}')
    q_norm = float(np.linalg.norm(bp[3:7]))
    if not math.isfinite(q_norm) or q_norm <= 1e-8:
        raise ValueError(f'base_pose quaternion must have positive norm, got {bp[3:7].tolist()}')
    free_j = body_has_free_joint(model, int(root_bid))
    if free_j is None:
        return
    bp_clean = bp.copy()
    bp_clean[3:7] = bp[3:7] / q_norm
    fadr = int(model.jnt_qposadr[free_j])
    data.qpos[fadr : fadr + 7] = bp_clean


def effective_pair_friction(model: mujoco.MjModel, g1: int, g2: int) -> float:
    """Compute MuJoCo's exact sliding friction ``mu_eff >= 0`` for geom pair ``(g1, g2)`` (never fabricates friction)."""
    i1, i2 = int(g1), int(g2)
    n_pair = int(model.npair)
    for pi in range(n_pair):
        pa = int(model.pair_geom1[pi])
        pb = int(model.pair_geom2[pi])
        if (pa == i1 and pb == i2) or (pa == i2 and pb == i1):
            pmu = float(model.pair_friction[pi, 0])
            if not math.isfinite(pmu) or pmu < 0.0:
                raise ValueError(f'Invalid compiled pair_friction[{pi}, 0]={pmu!r}')
            return pmu
    p1 = int(model.geom_priority[i1])
    p2 = int(model.geom_priority[i2])
    m1 = float(model.geom_friction[i1, 0])
    m2 = float(model.geom_friction[i2, 0])
    mu = m1 if p1 > p2 else (m2 if p2 > p1 else max(m1, m2))
    if not math.isfinite(mu) or mu < 0.0:
        raise ValueError(f'Invalid compiled geom friction {mu!r} for pair ({i1}, {i2})')
    return mu


def _hand_joint_id_set(model: mujoco.MjModel, meta: Mapping[str, Any] | None) -> set[int]:
    out: set[int] = set()
    if isinstance(meta, Mapping):
        for h in (meta.get('hands') or ()):
            if isinstance(h, Mapping):
                for jid in (h.get('joint_ids') or ()):
                    out.add(int(jid))
    trn_j = int(mujoco.mjtTrn.mjTRN_JOINT)
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) == trn_j:
            jid = int(model.actuator_trnid[aid, 0])
            if 0 <= jid < int(model.njnt):
                out.add(jid)
    return out


def _moving_child_bodies(model: mujoco.MjModel, root_bid: int) -> list[int]:
    """Return descendant bodies under ``root_bid`` that introduce an internal joint or mocap boundary."""
    members = {int(root_bid)}
    moving: list[int] = []
    for b in range(int(root_bid) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in members:
            if int(model.body_jntnum[b]) > 0 or int(model.body_mocapid[b]) >= 0:
                moving.append(int(b))
            else:
                members.add(int(b))
    return moving


def inspect_body_load_scope(model: mujoco.MjModel, body_id: int) -> dict[str, Any]:
    """Classify whether ``body_id`` is a whole free rigid body or a constrained/articulated mechanism."""
    bid = int(body_id)
    if not (0 < bid < int(model.nbody)):
        raise ValueError(f'body_id {body_id!r} must be a non-world body')
    free_jid = body_has_free_joint(model, bid)
    moving_children = _moving_child_bodies(model, bid)
    parent_bid = int(model.body_parentid[bid])
    has_scalar_joint = any(
        int(model.jnt_type[int(model.body_jntadr[bid]) + k])
        in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        for k in range(int(model.body_jntnum[bid]))
    )
    is_whole_free_rigid = (free_jid is not None) and (len(moving_children) == 0)
    return {
        'body_id': bid,
        'body_name': str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f'body_{bid}'),
        'parent_body_id': parent_bid,
        'free_joint_id': free_jid,
        'has_scalar_joint': bool(has_scalar_joint),
        'moving_child_body_ids': moving_children,
        'moving_child_names': [
            str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, cb) or f'body_{cb}')
            for cb in moving_children
        ],
        'is_whole_free_rigid': bool(is_whole_free_rigid),
        'kinematic_mode': 'free_rigid' if is_whole_free_rigid else 'constrained_mechanism',
    }


def discover_passive_mechanisms(ctx: Any) -> list[dict[str, Any]]:
    """Dynamically enumerate all non-actuated scalar passive joints in ``ctx.model`` (read-only)."""
    model = ctx.model
    meta = get_static_meta_fast(ctx)
    hand_jids = _hand_joint_id_set(model, meta)
    hinge_t = int(mujoco.mjtJoint.mjJNT_HINGE)
    slide_t = int(mujoco.mjtJoint.mjJNT_SLIDE)

    obj_by_body: dict[int, tuple[str, int]] = {}
    for o in (meta.get('objects') or ()):
        if not isinstance(o, Mapping):
            continue
        oid = str(o.get('id') or '')
        rbid = int(o.get('body_id', -1))
        for bid in (o.get('body_ids') or (rbid,)):
            if int(bid) > 0:
                obj_by_body[int(bid)] = (oid, rbid)

    mechanisms: list[dict[str, Any]] = []
    for jid in range(int(model.njnt)):
        if jid in hand_jids:
            continue
        jt = int(model.jnt_type[jid])
        if jt not in (hinge_t, slide_t):
            continue
        child_bid = int(model.jnt_bodyid[jid])
        parent_bid = int(model.body_parentid[child_bid])
        jname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f'joint_{jid}')
        bname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, child_bid) or f'body_{child_bid}')
        pname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_bid) or f'body_{parent_bid}')
        if child_bid in obj_by_body:
            root_oid, root_bid = obj_by_body[child_bid]
        elif parent_bid > 0:
            root_bid = int(model.body_rootid[parent_bid])
            root_oid = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_bid) or f'body_{root_bid}')
        else:
            root_oid, root_bid = pname, parent_bid
        root_free = body_has_free_joint(model, root_bid) if root_bid > 0 else None
        dof = int(model.jnt_dofadr[jid])
        stiff = float(model.jnt_stiffness[jid])
        damp = float(model.dof_damping[dof])
        fric = float(model.dof_frictionloss[dof])
        arm = float(model.dof_armature[dof])
        limited = bool(model.jnt_limited[jid])
        jmargin = float(model.jnt_margin[jid])
        jrange = [float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])] if limited else None
        if jrange is not None and jmargin > 0.0 and (jrange[1] - jrange[0]) > 2.0 * jmargin:
            phys_range: list[float] | None = [jrange[0] + jmargin, jrange[1] - jmargin]
        else:
            phys_range = list(jrange) if jrange is not None else None
        prov_map = {}
        try:
            scene_cfg = ctx.scene.config
        except AttributeError:
            scene_cfg = None
        if isinstance(scene_cfg, Mapping):
            m_cfg = scene_cfg.get('model')
            if isinstance(m_cfg, Mapping) and isinstance(m_cfg.get('passive_joint_dynamics_provenance'), Mapping):
                prov_map = m_cfg['passive_joint_dynamics_provenance']
        j_prov = prov_map.get(jname) if isinstance(prov_map, Mapping) else None
        if isinstance(j_prov, Mapping) and j_prov.get('calibration_status'):
            cal_label = str(j_prov['calibration_status'])
        else:
            cal_label = 'unmeasured' if (stiff == 0.0 and damp == 0.0 and fric == 0.0) else 'compiled'
        mechanisms.append({
            'joint_id': int(jid),
            'joint_name': jname,
            'joint_type': 'hinge' if jt == hinge_t else 'slide',
            'unit': 'rad' if jt == hinge_t else 'm',
            'body_id': child_bid,
            'body_name': bname,
            'parent_body_id': parent_bid,
            'parent_body_name': pname,
            'root_entity_id': root_oid,
            'root_body_id': int(root_bid),
            'root_is_free': bool(root_free is not None),
            'axis_local': np.asarray(model.jnt_axis[jid], dtype=np.float64).tolist(),
            'pos_local_m': np.asarray(model.jnt_pos[jid], dtype=np.float64).tolist(),
            'limited': limited,
            'range': jrange,
            'limit_margin': jmargin,
            'physical_range': phys_range,
            'qpos0': float(model.qpos0[int(model.jnt_qposadr[jid])]),
            'stiffness': stiff,
            'damping': damp,
            'frictionloss': fric,
            'armature': arm,
            'passive_dynamics_calibration': cal_label,
            'passive_dynamics_basis': str(j_prov['basis']) if isinstance(j_prov, Mapping) and j_prov.get('basis') else None,
            'child_collision_geoms': body_collision_geoms(model, child_bid),
        })
    return mechanisms


def resolve_mechanism_record(ctx: Any, joint_or_part: Any) -> dict[str, Any]:
    """Resolve a passive mechanism by ``joint_id``, ``body_id``, ``joint_name``, ``body_name``, or mechanism card dict."""
    mechs = discover_passive_mechanisms(ctx)
    if not mechs:
        raise ValueError('No passive scalar mechanism joints found in ctx.model')
    if isinstance(joint_or_part, Mapping):
        if joint_or_part.get('joint_id') is not None:
            return resolve_mechanism_record(ctx, int(joint_or_part['joint_id']))
        if joint_or_part.get('joint_name'):
            return resolve_mechanism_record(ctx, str(joint_or_part['joint_name']))
        if joint_or_part.get('body_id') is not None:
            return resolve_mechanism_record(ctx, int(joint_or_part['body_id']))
        raise KeyError(f'Mechanism mapping lacks joint_id/joint_name/body_id: {sorted(joint_or_part.keys())}')
    if isinstance(joint_or_part, (int, np.integer)) and not isinstance(joint_or_part, bool):
        val = int(joint_or_part)
        for rec in mechs:
            if rec['joint_id'] == val:
                return rec
        for rec in mechs:
            if rec['body_id'] == val:
                return rec
        raise KeyError(f'No passive mechanism matches id {val}; available joint_ids: {[r["joint_id"] for r in mechs]}')
    tok = str(joint_or_part).strip()
    for rec in mechs:
        if tok in (rec['joint_name'], rec['body_name'], f"{rec['root_entity_id']}:{rec['body_name']}"):
            return rec
    suffix_hits = [
        rec for rec in mechs
        if rec['joint_name'].endswith(tok) or rec['body_name'].endswith(tok)
    ]
    if len(suffix_hits) == 1:
        return suffix_hits[0]
    raise KeyError(
        f'Unknown passive mechanism {joint_or_part!r}; available joints: '
        f'{[(r["joint_id"], r["joint_name"]) for r in mechs]}'
    )


def recover_passive_joint_q_track(
    ctx: Any,
    kin_api: Any,
    rec: Mapping[str, Any],
    knot_ts: np.ndarray,
    child_poses7: np.ndarray,
    root_poses7: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Recover exact scalar ``q[K]`` preferring coupling ``reference_passive_qpos``, else SSOT ``passive_joints``."""
    if kin_api is not None:
        p_trk = kin_api.passive_joint_reference_track(rec['joint_id'])
        if isinstance(p_trk, Mapping) and 'times_s' in p_trk and 'qpos' in p_trk:
            rt = np.asarray(p_trk['times_s'], dtype=np.float64).reshape(-1)
            rq = np.asarray(p_trk['qpos'], dtype=np.float64).reshape(-1)
            if rt.size >= 1 and rq.size == rt.size:
                qt = np.clip(np.asarray(knot_ts, dtype=np.float64).reshape(-1), rt[0], rt[-1])
                return np.interp(qt, rt, rq).astype(np.float64), 'coupling_contract.reference_passive_qpos'

    # SSOT kinematic fallback via core.sim.passive_joints (zero duplicated rest-frame equations).
    model = ctx.model
    jid = int(rec['joint_id'])
    child_bid = int(rec['body_id'])
    parent_bid = int(model.body_parentid[child_bid])
    cap_entities: dict[str, dict[str, Any]] = {'__child__': {'body_id': child_bid}}
    if parent_bid > 0:
        cap_entities['__parent__'] = {'body_id': parent_bid}
    kin = build_passive_joint_kinematics(model, jid, cap_entities)

    d0 = mujoco.MjData(model)
    mujoco.mj_resetData(model, d0)
    mujoco.mj_kinematics(model, d0)
    t_p0 = np.eye(4, dtype=np.float64)
    t_p0[:3, :3] = np.asarray(d0.xmat[parent_bid], dtype=np.float64).reshape(3, 3)
    t_p0[:3, 3] = np.asarray(d0.xpos[parent_bid], dtype=np.float64).reshape(3)
    root_bid = int(rec['root_body_id'])
    parent_welded_to_root = (
        parent_bid > 0
        and root_bid > 0
        and parent_bid != root_bid
        and int(model.body_weldid[parent_bid]) == int(model.body_weldid[root_bid])
    )
    t_root_to_parent = np.eye(4, dtype=np.float64)
    if parent_welded_to_root:
        r_r0 = np.asarray(d0.xmat[root_bid], dtype=np.float64).reshape(3, 3)
        p_r0 = np.asarray(d0.xpos[root_bid], dtype=np.float64).reshape(3)
        t_root_to_parent[:3, :3] = r_r0.T @ t_p0[:3, :3]
        t_root_to_parent[:3, 3] = r_r0.T @ (t_p0[:3, 3] - p_r0)

    k_cnt = int(child_poses7.shape[0])
    out = np.zeros(k_cnt, dtype=np.float64)
    prev_q: float | None = None
    for idx in range(k_cnt):
        tc = np.eye(4, dtype=np.float64)
        tc[:3, :3] = quat_wxyz_to_mat3(child_poses7[idx, 3:7])
        tc[:3, 3] = np.asarray(child_poses7[idx, :3], dtype=np.float64)
        cstates: dict[str, dict[str, Any]] = {'__child__': {'root_pose': tc}}
        if parent_bid > 0:
            if root_poses7 is not None and parent_bid == root_bid:
                tp = np.eye(4, dtype=np.float64)
                tp[:3, :3] = quat_wxyz_to_mat3(root_poses7[idx, 3:7])
                tp[:3, 3] = np.asarray(root_poses7[idx, :3], dtype=np.float64)
            elif root_poses7 is not None and parent_welded_to_root:
                tr_k = np.eye(4, dtype=np.float64)
                tr_k[:3, :3] = quat_wxyz_to_mat3(root_poses7[idx, 3:7])
                tr_k[:3, 3] = np.asarray(root_poses7[idx, :3], dtype=np.float64)
                tp = tr_k @ t_root_to_parent
            else:
                tp = t_p0
            cstates['__parent__'] = {'root_pose': tp}
        qk, _ = extract_passive_joint_state({'coupling_states': cstates}, kin, prev_q=prev_q)
        if not math.isfinite(qk):
            raise ValueError(f'Failed to recover finite scalar state for passive joint {rec["joint_name"]!r} at knot {idx}')
        out[idx] = qk
        prev_q = qk
    return out, 'passive_joints.se3_recovery'


def mechanism_generalized_demand(
    ctx: Any,
    joint_or_part: Any,
    *,
    q_target: float | None = None,
    qdot: float = 0.0,
    qddot: float = 0.0,
    motion_dir: float | None = None,
    base_pose: Any = None,
) -> dict[str, Any]:
    """Compute exact constraint-free 1-DoF generalized demand from MuJoCo RNE + mass matrix + passive forces.

    Uses ``mj_fwdPosition + mj_fwdVelocity + mj_passive + mj_rne(m, d, 0) + mj_mulM(m, d, qacc)``
    with ``qacc[:] = 0; qacc[dof] = qddot`` on a private ``MjData``, completely isolating the joint
    from free-base gravity drop, contact constraints, joint-limit margins, and parked ghost hands.
    """
    rec = resolve_mechanism_record(ctx, joint_or_part)
    m = ctx.model
    jid = int(rec['joint_id'])
    qadr = int(m.jnt_qposadr[jid])
    dof = int(m.jnt_dofadr[jid])
    qd = require_finite_float('qdot', qdot)
    qdd = require_finite_float('qddot', qddot)
    md = None if motion_dir is None else require_finite_float('motion_dir', motion_dir)

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    apply_free_base_pose(m, d, int(rec['root_body_id']), base_pose)
    if q_target is not None:
        qt = require_finite_float('q_target', q_target)
        d.qpos[qadr] = qt
    else:
        qt = float(d.qpos[qadr])

    d.qvel[:] = 0.0
    d.qvel[dof] = qd
    d.qacc[:] = 0.0
    d.qacc[dof] = qdd

    mujoco.mj_fwdPosition(m, d)
    mujoco.mj_fwdVelocity(m, d)
    mujoco.mj_passive(m, d)

    rne_bias = np.zeros(int(m.nv), dtype=np.float64)
    mujoco.mj_rne(m, d, 0, rne_bias)
    m_qacc = np.zeros(int(m.nv), dtype=np.float64)
    mujoco.mj_mulM(m, d, m_qacc, d.qacc)

    tau_bias = float(rne_bias[dof])
    tau_inertial = float(m_qacc[dof])
    tau_passive = float(d.qfrc_passive[dof])
    tau_inv = tau_inertial + tau_bias - tau_passive
    fric_loss = float(m.dof_frictionloss[dof])

    if md is not None:
        motion_sign = 1.0 if md > 0.0 else (-1.0 if md < 0.0 else 0.0)
    elif abs(qd) > 1e-9:
        motion_sign = 1.0 if qd > 0.0 else -1.0
    elif abs(qdd) > 1e-9:
        motion_sign = 1.0 if qdd > 0.0 else -1.0
    else:
        motion_sign = 0.0

    tau_fric = float(motion_sign * fric_loss)
    tau_total = float(tau_inv + tau_fric)
    return {
        'joint_id': int(jid),
        'joint_name': rec['joint_name'],
        'joint_type': rec['joint_type'],
        'body_id': int(rec['body_id']),
        'q_target': float(qt),
        'qdot': float(qd),
        'qddot': float(qdd),
        'motion_sign': float(motion_sign),
        'tau_bias': tau_bias,
        'tau_inertial': tau_inertial,
        'tau_passive': tau_passive,
        'tau_inverse': float(tau_inv),
        'dof_frictionloss': fric_loss,
        'tau_friction_margin': tau_fric,
        'tau_required': tau_total,
        'unit': 'N*m' if rec['joint_type'] == 'hinge' else 'N',
    }


def diagnose_wrench_counterexample(
    points_world_m: Any,
    inward_normals_world: Any,
    friction_mu: Any,
    com_world_m: Any,
    required_wrench_world: Any,
    *,
    normal_caps_n: Any = None,
    cone_sides: int = DEFAULT_CONE_SIDES,
) -> dict[str, Any]:
    """Polygonal Coulomb friction-cone LP feasibility & residual-wrench counterexample diagnosis."""
    pts = np.asarray(points_world_m, dtype=np.float64).reshape(-1, 3)
    nrms = np.asarray(inward_normals_world, dtype=np.float64).reshape(-1, 3)
    mus = np.asarray(friction_mu, dtype=np.float64).reshape(-1)
    center = as_float_array('com_world_m', com_world_m).reshape(3)
    req = as_float_array('required_wrench_world', required_wrench_world).reshape(6)
    sides = max(4, int(cone_sides))

    n_pts = int(pts.shape[0])
    if n_pts == 0 or nrms.shape != (n_pts, 3) or mus.shape != (n_pts,):
        raise ValueError('points_world_m, inward_normals_world, and friction_mu must match in count')
    if not (bool(np.isfinite(pts).all()) and bool(np.isfinite(nrms).all()) and bool(np.isfinite(mus).all())):
        raise ValueError('Non-finite geometry or friction in wrench diagnosis')
    if bool(np.any(mus < 0.0)):
        raise ValueError('friction_mu must be nonnegative')

    n_norms = np.linalg.norm(nrms, axis=1, keepdims=True)
    if bool(np.any(n_norms <= 1e-12)):
        raise ValueError('Zero-norm inward contact normal in wrench diagnosis')
    n_unit = nrms / n_norms

    if normal_caps_n is None:
        caps = np.full((n_pts,), np.inf, dtype=np.float64)
    else:
        caps = np.asarray(normal_caps_n, dtype=np.float64).reshape(-1)
        if caps.shape != (n_pts,) or bool(np.any(caps < 0.0)):
            raise ValueError('normal_caps_n must be nonnegative with length matching points')

    cols: list[np.ndarray] = []
    for p_i, n_i, mu_i in zip(pts, n_unit, mus):
        ref_ax = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(n_i)))]
        t1 = np.cross(n_i, ref_ax)
        t1 = t1 / max(float(np.linalg.norm(t1)), 1e-15)
        t2 = np.cross(n_i, t1)
        arm = p_i - center
        for k in range(sides):
            th = (2.0 * math.pi * k) / float(sides)
            ray_f = n_i + float(mu_i) * (math.cos(th) * t1 + math.sin(th) * t2)
            cols.append(np.concatenate([ray_f, np.cross(arm, ray_f)]))

    w_mat = np.asarray(cols, dtype=np.float64).T
    k_rays = int(w_mat.shape[1])
    sum_mat = np.zeros((n_pts, k_rays), dtype=np.float64)
    for i in range(n_pts):
        sum_mat[i, i * sides : (i + 1) * sides] = 1.0
    fin_caps = np.isfinite(caps)
    u_mat = sum_mat[fin_caps] if bool(np.any(fin_caps)) else None
    u_lim = caps[fin_caps] if bool(np.any(fin_caps)) else None

    exact_res = linprog(
        np.ones(k_rays, dtype=np.float64),
        A_ub=u_mat,
        b_ub=u_lim,
        A_eq=w_mat,
        b_eq=req,
        bounds=(0.0, None),
        method='highs',
    )
    max_arm = float(np.max(np.linalg.norm(pts - center[None, :], axis=1)))
    l_scale = max_arm if max_arm > 1e-9 else 1.0
    if exact_res.success and exact_res.x is not None:
        x_sol = np.asarray(exact_res.x, dtype=np.float64)
        w_ach = w_mat @ x_sol
        res_w = w_ach - req
        patch_f = np.stack(
            [w_mat[:3, i * sides : (i + 1) * sides] @ x_sol[i * sides : (i + 1) * sides] for i in range(n_pts)],
            axis=0,
        )
        return {
            'status': 'feasible',
            'cone_feasible': True,
            'force_only_feasible': True,
            'requested_wrench_world': req.tolist(),
            'closest_wrench_world': w_ach.tolist(),
            'residual_wrench_world': res_w.tolist(),
            'force_residual_norm_n': float(np.linalg.norm(res_w[:3])),
            'torque_residual_norm_nm': float(np.linalg.norm(res_w[3:])),
            'patch_forces_world_n': patch_f.tolist(),
            'normal_forces_n': (sum_mat @ x_sol).tolist(),
            'characteristic_length_m': l_scale,
        }

    f_res = linprog(
        np.ones(k_rays, dtype=np.float64),
        A_ub=u_mat,
        b_ub=u_lim,
        A_eq=w_mat[:3],
        b_eq=req[:3],
        bounds=(0.0, None),
        method='highs',
    )
    f_ok = bool(f_res.success)
    f_req_norm = float(np.linalg.norm(req[:3]))
    t_req_norm = float(np.linalg.norm(req[3:])) / l_scale
    f_scale = f_req_norm if f_req_norm > 1e-12 else (t_req_norm if t_req_norm > 1e-12 else 1.0)
    if f_ok:
        b_mat = np.block([
            [w_mat[:3], np.zeros((3, 6), dtype=np.float64)],
            [w_mat[3:], np.eye(3, dtype=np.float64), -np.eye(3, dtype=np.float64)],
        ])
        weights = np.concatenate([
            np.full(k_rays, 1e-8 / f_scale, dtype=np.float64),
            np.full(6, 1.0 / (f_scale * l_scale), dtype=np.float64),
        ])
    else:
        b_mat = np.concatenate([w_mat, np.eye(6, dtype=np.float64), -np.eye(6, dtype=np.float64)], axis=1)
        scale_v = np.concatenate([np.full(3, f_scale), np.full(3, f_scale * l_scale)])
        weights = np.concatenate([
            np.full(k_rays, 1e-8 / f_scale, dtype=np.float64),
            1.0 / scale_v,
            1.0 / scale_v,
        ])
    pad_cols = int(b_mat.shape[1]) - k_rays
    u_pad = np.concatenate([u_mat, np.zeros((u_mat.shape[0], pad_cols), dtype=np.float64)], axis=1) if u_mat is not None else None
    diag_res = linprog(weights, A_ub=u_pad, b_ub=u_lim, A_eq=b_mat, b_eq=req, bounds=(0.0, None), method='highs')
    if not diag_res.success or diag_res.x is None:
        return {
            'status': 'diagnostic_unavailable',
            'cone_feasible': False,
            'force_only_feasible': f_ok,
            'requested_wrench_world': req.tolist(),
            'characteristic_length_m': l_scale,
        }
    x_d = np.asarray(diag_res.x[:k_rays], dtype=np.float64)
    w_d = w_mat @ x_d
    res_w = w_d - req
    patch_f = np.stack(
        [w_mat[:3, i * sides : (i + 1) * sides] @ x_d[i * sides : (i + 1) * sides] for i in range(n_pts)],
        axis=0,
    )
    return {
        'status': 'force_balanced_torque_unmet' if f_ok else 'force_balance_unmet',
        'cone_feasible': False,
        'force_only_feasible': f_ok,
        'requested_wrench_world': req.tolist(),
        'closest_wrench_world': w_d.tolist(),
        'residual_wrench_world': res_w.tolist(),
        'force_residual_norm_n': float(np.linalg.norm(res_w[:3])),
        'torque_residual_norm_nm': float(np.linalg.norm(res_w[3:])),
        'patch_forces_world_n': patch_f.tolist(),
        'normal_forces_n': (sum_mat @ x_d).tolist(),
        'characteristic_length_m': l_scale,
    }


def evaluate_planar_support(
    mass_kg: float,
    com_world_m: Any,
    gravity_world_m_s2: Any,
    *,
    support_normal_world: Any,
    support_point_world_m: Any,
    support_friction_mu: float,
    applied_force_world_n: Any = (0.0, 0.0, 0.0),
    applied_point_world_m: Any = None,
    pivot_axis_world: Any = None,
    contact_friction_mu: float | None = None,
) -> dict[str, Any]:
    """Quasistatic planar support normal load, sliding margin, and overturning moment audit."""
    mass = require_finite_float('mass_kg', mass_kg, min_val=0.0, strict_min=True)
    mu = require_finite_float('support_friction_mu', support_friction_mu, min_val=0.0)
    com = as_float_array('com_world_m', com_world_m).reshape(3)
    grav = as_float_array('gravity_world_m_s2', gravity_world_m_s2).reshape(3)
    normal = unit_vec3(support_normal_world, 'support_normal_world')
    origin = as_float_array('support_point_world_m', support_point_world_m).reshape(3)
    applied = as_float_array('applied_force_world_n', applied_force_world_n).reshape(3)
    app_pt = com if applied_point_world_m is None else as_float_array('applied_point_world_m', applied_point_world_m).reshape(3)

    weight = mass * grav
    total_f = weight + applied
    normal_load_n = float(-np.dot(total_f, normal))
    tangent_vec = total_f + normal_load_n * normal
    tangential_load_n = float(np.linalg.norm(tangent_vec))
    fric_cap = (mu * normal_load_n) if normal_load_n >= 0.0 else None
    slip_margin = (fric_cap - tangential_load_n) if fric_cap is not None else None

    out: dict[str, Any] = {
        'mass_kg': mass,
        'support_friction_mu': mu,
        'normal_load_n': normal_load_n,
        'tangential_load_n': tangential_load_n,
        'friction_capacity_n': fric_cap,
        'sliding_margin_n': slip_margin,
        'supported': bool(normal_load_n > 0.0),
        'no_slip': bool(slip_margin is not None and slip_margin >= 0.0),
    }
    if pivot_axis_world is not None:
        axis = unit_vec3(pivot_axis_world, 'pivot_axis_world')
        out['gravity_moment_about_axis_nm'] = float(np.dot(np.cross(com - origin, weight), axis))
        out['applied_moment_about_axis_nm'] = float(np.dot(np.cross(app_pt - origin, applied), axis))
        out['net_moment_about_axis_nm'] = out['gravity_moment_about_axis_nm'] + out['applied_moment_about_axis_nm']
    if contact_friction_mu is not None:
        c_mu = require_finite_float('contact_friction_mu', contact_friction_mu, min_val=0.0)
        wn = float(np.dot(weight, normal))
        horizontal = abs(wn) > 0.0 and float(np.linalg.norm(weight - wn * normal)) < 1e-8
        out['pressure_slide_breakaway_n'] = (
            float(mu * (-wn) / (c_mu - mu)) if (horizontal and wn < 0.0 and c_mu > mu) else None
        )
    return out


def resolve_entity_support_params(
    ctx: Any,
    obj_id: Any,
    *,
    base_pose: Any = None,
    passive_qpos: Mapping[int | str, float] | None = None,
    support_normal_world: Any = None,
    support_point_world_m: Any = None,
    support_friction_mu: float | None = None,
) -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Resolve compiled subtree mass, COM (posed at ``passive_qpos``), gravity, support normal/point, and exact ``mu``."""
    m = ctx.model
    root_bid = resolve_body_id(m, get_static_meta_fast(ctx), obj_id)
    subtree = collect_subtree_ids(m, root_bid)
    total_mass = float(np.sum(m.body_mass[subtree]))
    if total_mass <= 0.0:
        raise ValueError(f'Assembly {obj_id!r} has non-positive mass')

    g_vec = np.asarray(m.opt.gravity, dtype=np.float64).reshape(3)
    g_mag = float(np.linalg.norm(g_vec))
    sup_n = unit_vec3(support_normal_world, 'support_normal_world') if support_normal_world is not None else (
        (-g_vec / g_mag) if g_mag > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    apply_free_base_pose(m, d, root_bid, base_pose)
    if passive_qpos is not None:
        if not isinstance(passive_qpos, Mapping):
            raise TypeError(f'passive_qpos must be a mapping {{joint_id_or_name: q}}, got {type(passive_qpos).__name__}')
        for jk, qv in passive_qpos.items():
            rec_j = resolve_mechanism_record(ctx, jk)
            qadr_j = int(m.jnt_qposadr[int(rec_j['joint_id'])])
            d.qpos[qadr_j] = require_finite_float(f'passive_qpos[{jk!r}]', qv)

    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_collision(m, d)
    com_w = np.average(d.xipos[subtree], weights=m.body_mass[subtree], axis=0)

    # Probe active contacts between this subtree and static environment bodies (body 0 or welded static tables)
    # for exact compiled support mu/point via SSOT effective_pair_friction.
    subtree_set = set(subtree)
    contact_mus: list[float] = []
    contact_pts: list[np.ndarray] = []
    for ci in range(int(d.ncon)):
        c = d.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if (b1 in subtree_set and is_static_world_body(m, b2)) or (b2 in subtree_set and is_static_world_body(m, b1)):
            c_mu = effective_pair_friction(m, g1, g2)
            contact_mus.append(c_mu)
            contact_pts.append(np.asarray(c.pos, dtype=np.float64).copy())

    if support_friction_mu is not None:
        mu_sup = require_finite_float('support_friction_mu', support_friction_mu, min_val=0.0)
    elif contact_mus:
        mu_sup = min(contact_mus)
    else:
        base_geoms = body_collision_geoms(m, root_bid)
        mus = [float(m.geom_friction[g, 0]) for g in base_geoms if math.isfinite(float(m.geom_friction[g, 0])) and float(m.geom_friction[g, 0]) >= 0.0]
        mu_sup = min(mus) if mus else 0.0

    if support_point_world_m is not None:
        sup_pt = as_float_array('support_point_world_m', support_point_world_m).reshape(3)
    elif contact_pts:
        sup_pt = np.mean(np.stack(contact_pts, axis=0), axis=0)
    else:
        sup_pt = com_w.copy()

    root_pose7 = np.concatenate([
        np.asarray(d.xpos[root_bid], dtype=np.float64),
        quat_normalize_wxyz(np.asarray(d.xquat[root_bid], dtype=np.float64)),
    ])
    return root_bid, total_mass, com_w, g_vec, sup_n, sup_pt, mu_sup, root_pose7


def support_balance_for_entity(
    ctx: Any,
    obj_id: Any,
    *,
    applied_wrench_world: Any = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    applied_point_world_m: Any = None,
    base_pose: Any = None,
    passive_qpos: Mapping[int | str, float] | None = None,
    support_normal_world: Any = None,
    support_point_world_m: Any = None,
    support_friction_mu: float | None = None,
    pivot_axis_world: Any = None,
    contact_friction_mu: float | None = None,
) -> dict[str, Any]:
    """Audit quasistatic planar support balance of compiled entity ``obj_id`` under ``applied_wrench_world``."""
    w_app = as_float_array('applied_wrench_world', applied_wrench_world).reshape(-1)
    if w_app.size not in (3, 6):
        raise ValueError('applied_wrench_world must be a 3D force or 6D wrench')
    f_app = w_app[:3]
    root_bid, total_mass, com_w, g_vec, sup_n, sup_pt, mu_sup, _ = resolve_entity_support_params(
        ctx,
        obj_id,
        base_pose=base_pose,
        passive_qpos=passive_qpos,
        support_normal_world=support_normal_world,
        support_point_world_m=support_point_world_m,
        support_friction_mu=support_friction_mu,
    )
    res = evaluate_planar_support(
        total_mass,
        com_w,
        g_vec,
        support_normal_world=sup_n,
        support_point_world_m=sup_pt,
        support_friction_mu=mu_sup,
        applied_force_world_n=f_app,
        applied_point_world_m=applied_point_world_m,
        pivot_axis_world=pivot_axis_world,
        contact_friction_mu=contact_friction_mu,
    )
    if w_app.size == 6 and pivot_axis_world is not None:
        tau_ext = w_app[3:6]
        ax = unit_vec3(pivot_axis_world, 'pivot_axis_world')
        tau_ax = float(np.dot(tau_ext, ax))
        res['applied_moment_about_axis_nm'] = float(res['applied_moment_about_axis_nm']) + tau_ax
        res['net_moment_about_axis_nm'] = float(res['net_moment_about_axis_nm']) + tau_ax
    res['body_id'] = int(root_bid)
    res['body_name'] = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, root_bid) or f'body_{root_bid}')
    res['subtree_mass_kg'] = float(total_mass)
    return res


__all__ = [
    'DEFAULT_CONE_SIDES',
    'apply_free_base_pose',
    'as_float_array',
    'body_collision_geoms',
    'body_has_free_joint',
    'collect_subtree_ids',
    'diagnose_wrench_counterexample',
    'discover_passive_mechanisms',
    'effective_pair_friction',
    'evaluate_planar_support',
    'inspect_body_load_scope',
    'interp_pose_track_local',
    'is_static_world_body',
    'mechanism_generalized_demand',
    'recover_passive_joint_q_track',
    'require_bool',
    'require_finite_float',
    'require_float_seq',
    'resolve_body_id',
    'resolve_contact_geom_token',
    'resolve_entity_support_params',
    'resolve_mechanism_record',
    'resolve_side_geoms',
    'support_balance_for_entity',
    'unit_vec3',
    'unpack_kf',
]
