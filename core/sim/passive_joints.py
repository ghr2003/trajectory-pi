"""Single Source of Truth (SSOT) for passive scalar joint (hinge/slide) state extraction.

Works identically with:
1. Live MuJoCo scenes (``snapshot_passive_joints`` / ``enrich_observation_passive_joints``),
   reading exact compiled ``d.qpos`` / ``d.qvel`` for ``scene.b.monitored`` without modifying
   SHA-256-locked ``core/sim/bimanual.py``.
2. Raw traces emitted by locked ``core/sim/bimanual.py`` / ``core/sim/bimanual_replay.py``
   (``extract_passive_joint_state``), seamlessly recovering exact scalar ``(qpos, qvel)`` from
   ``obs['coupling_states']`` parent/child ``root_pose`` and world velocities via compiled
   MuJoCo rest-frame kinematics when ``obs['passive_joints']`` is absent.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

# SSOT physical resting-jitter floor (m): MuJoCo constraint resting jitter is ~1-2 mm;
# 10 mm cleanly separates genuine object/mechanism manipulation from resting settle.
DEFAULT_MIN_OBJECT_MOTION_M: float = 0.01


def snapshot_passive_joints(scene: Any) -> dict[str, dict[str, Any]]:
    """Read live scalar ``(qpos, qvel, joint_type)`` for every monitored passive joint on ``scene``."""
    b = getattr(scene, 'b', None)
    monitored = getattr(b, 'monitored', None)
    if not monitored:
        return {}
    m = scene.m
    d = scene.d
    hinge_t = int(mujoco.mjtJoint.mjJNT_HINGE)
    out: dict[str, dict[str, Any]] = {}
    for jname, jid in monitored.items():
        j = int(jid)
        qpos_v = float(d.qpos[int(m.jnt_qposadr[j])])
        qvel_v = float(d.qvel[int(m.jnt_dofadr[j])])
        out[str(jname)] = {
            'qpos': qpos_v,
            'qvel': qvel_v,
            'joint_type': 'hinge' if int(m.jnt_type[j]) == hinge_t else 'slide',
        }
    return out


def enrich_observation_passive_joints(obs: Mapping[str, Any] | None, scene: Any) -> None:
    """Attach ``obs['passive_joints']`` in-place when ``scene.b.monitored`` is non-empty."""
    if not isinstance(obs, dict):
        return
    snap = snapshot_passive_joints(scene)
    if snap:
        obs['passive_joints'] = snap


def _orthonormal_basis_from_axis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError(f'Degenerate passive joint axis: {axis!r}')
    a = a / n
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ref - float(np.dot(ref, a)) * a
    u = u / float(np.linalg.norm(u))
    v = np.cross(a, u)
    return u, v


def build_passive_joint_kinematics(
    model: mujoco.MjModel,
    joint_id: int,
    capture_entities: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Precompute exact rest-frame kinematics at ``q=0`` for passive scalar joint ``joint_id``."""
    jid = int(joint_id)
    jtype_code = int(model.jnt_type[jid])
    if jtype_code == int(mujoco.mjtJoint.mjJNT_HINGE):
        jtype = 'hinge'
    elif jtype_code == int(mujoco.mjtJoint.mjJNT_SLIDE):
        jtype = 'slide'
    else:
        raise ValueError(f'Joint {jid} is not scalar hinge/slide')

    jname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f'joint_{jid}')
    child_bid = int(model.jnt_bodyid[jid])
    parent_bid = int(model.body_parentid[child_bid])
    qadr = int(model.jnt_qposadr[jid])
    vadr = int(model.jnt_dofadr[jid])

    # Evaluate exact MuJoCo FK at q=0.0 on a private MjData (zero mutation to live scene.d).
    d0 = mujoco.MjData(model)
    mujoco.mj_resetData(model, d0)
    d0.qpos[qadr] = 0.0
    mujoco.mj_kinematics(model, d0)

    r_p0 = np.asarray(d0.xmat[parent_bid], dtype=np.float64).reshape(3, 3)
    p_p0 = np.asarray(d0.xpos[parent_bid], dtype=np.float64).reshape(3)
    r_c0 = np.asarray(d0.xmat[child_bid], dtype=np.float64).reshape(3, 3)
    p_c0 = np.asarray(d0.xpos[child_bid], dtype=np.float64).reshape(3)
    r_rest = r_p0.T @ r_c0
    p_rest = r_p0.T @ (p_c0 - p_p0)
    axis_world0 = np.asarray(d0.xaxis[jid], dtype=np.float64).reshape(3)
    axis_child = r_c0.T @ axis_world0
    axis_norm = float(np.linalg.norm(axis_child))
    if axis_norm < 1e-12:
        axis_child = np.asarray(model.jnt_axis[jid], dtype=np.float64).reshape(3)
        axis_norm = float(np.linalg.norm(axis_child))
    axis_child = axis_child / max(axis_norm, 1e-15)
    u_child, v_child = _orthonormal_basis_from_axis(axis_child)

    body_to_entity: dict[int, str] = {}
    for ename, row in (capture_entities or {}).items():
        if isinstance(row, Mapping) and row.get('body_id') is not None:
            bid_val = int(row['body_id'])
            if bid_val not in body_to_entity:
                body_to_entity[bid_val] = str(ename)

    j_range: list[float] | None = None
    if bool(model.jnt_limited[jid]):
        j_range = [float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])]

    return {
        'joint_id': jid,
        'joint_name': jname,
        'joint_type': jtype,
        'unit': 'rad' if jtype == 'hinge' else 'm',
        'qposadr': qadr,
        'dofadr': vadr,
        'child_body_id': child_bid,
        'parent_body_id': parent_bid,
        'child_entity': body_to_entity.get(child_bid),
        'parent_entity': None if parent_bid == 0 else body_to_entity.get(parent_bid),
        'r_rest_p_c': r_rest.tolist(),
        'p_rest_p_c': p_rest.tolist(),
        'axis_child': axis_child.tolist(),
        'u_child': u_child.tolist(),
        'v_child': v_child.tolist(),
        'range': j_range,
    }


def _unwrap_angle(angle_rad: float, *, prev_q: float | None, j_range: Any) -> float:
    q = float(angle_rad)
    if prev_q is not None and math.isfinite(float(prev_q)):
        return q + 2.0 * math.pi * round((float(prev_q) - q) / (2.0 * math.pi))
    if isinstance(j_range, (list, tuple)) and len(j_range) == 2:
        lo, hi = float(j_range[0]), float(j_range[1])
        if hi - lo <= 2.0 * math.pi + 1e-6:
            for k in (-2, -1, 0, 1, 2):
                cand = q + 2.0 * math.pi * k
                if lo - 1e-4 <= cand <= hi + 1e-4:
                    return cand
    return q


def extract_passive_joint_state(
    obs: Mapping[str, Any] | None,
    kin: Mapping[str, Any],
    *,
    prev_q: float | None = None,
) -> tuple[float, float]:
    """Return exact ``(qpos, qvel)`` for passive joint ``kin`` from ``obs`` (or ``(nan, nan)``).

    Reads ``obs['passive_joints'][name]`` directly when present; otherwise reconstructs exact
    scalar ``(qpos, qvel)`` from locked ``Scene.observe()``'s ``obs['coupling_states']``.
    """
    if not isinstance(obs, Mapping):
        return float('nan'), float('nan')

    jname = str(kin.get('joint_name') or kin.get('name') or '')
    pj_map = obs.get('passive_joints')
    if isinstance(pj_map, Mapping) and jname in pj_map:
        rec = pj_map[jname]
        if not isinstance(rec, Mapping):
            return float('nan'), float('nan')
        qv = rec.get('qpos')
        vv = rec.get('qvel')
        q_out = float(qv) if (qv is not None and math.isfinite(float(qv))) else float('nan')
        v_out = float(vv) if (vv is not None and math.isfinite(float(vv))) else float('nan')
        return q_out, v_out

    # Fallback: exact SE(3) kinematic recovery from locked Scene.observe()['coupling_states'].
    cstates = obs.get('coupling_states')
    if not isinstance(cstates, Mapping):
        return float('nan'), float('nan')
    child_ent = kin.get('child_entity')
    if not child_ent or child_ent not in cstates:
        return float('nan'), float('nan')
    c_rec = cstates.get(child_ent)
    if not isinstance(c_rec, Mapping) or c_rec.get('root_pose') is None:
        return float('nan'), float('nan')
    tc = np.asarray(c_rec['root_pose'], dtype=np.float64)
    if tc.shape != (4, 4) or not bool(np.isfinite(tc).all()):
        return float('nan'), float('nan')
    r_c = tc[:3, :3]
    p_c = tc[:3, 3]
    w_c = np.asarray(c_rec.get('angular_velocity_world_rad_s', (float('nan'),) * 3), dtype=np.float64).reshape(-1)
    v_c = np.asarray(c_rec.get('linear_velocity_world_m_s', (float('nan'),) * 3), dtype=np.float64).reshape(-1)

    parent_bid = int(kin.get('parent_body_id', 0))
    if parent_bid == 0:
        r_p = np.eye(3, dtype=np.float64)
        p_p = np.zeros(3, dtype=np.float64)
        w_p = np.zeros(3, dtype=np.float64)
        v_p = np.zeros(3, dtype=np.float64)
    else:
        parent_ent = kin.get('parent_entity')
        if not parent_ent or parent_ent not in cstates:
            return float('nan'), float('nan')
        p_rec = cstates.get(parent_ent)
        if not isinstance(p_rec, Mapping) or p_rec.get('root_pose') is None:
            return float('nan'), float('nan')
        tp = np.asarray(p_rec['root_pose'], dtype=np.float64)
        if tp.shape != (4, 4) or not bool(np.isfinite(tp).all()):
            return float('nan'), float('nan')
        r_p = tp[:3, :3]
        p_p = tp[:3, 3]
        w_p = np.asarray(p_rec.get('angular_velocity_world_rad_s', (float('nan'),) * 3), dtype=np.float64).reshape(-1)
        v_p = np.asarray(p_rec.get('linear_velocity_world_m_s', (float('nan'),) * 3), dtype=np.float64).reshape(-1)

    r_rest = np.asarray(kin['r_rest_p_c'], dtype=np.float64).reshape(3, 3)
    p_rest = np.asarray(kin['p_rest_p_c'], dtype=np.float64).reshape(3)
    axis_c = np.asarray(kin['axis_child'], dtype=np.float64).reshape(3)
    jtype = str(kin.get('joint_type', 'hinge'))

    if jtype == 'hinge':
        u_c = np.asarray(kin['u_child'], dtype=np.float64).reshape(3)
        v_c_ax = np.asarray(kin['v_child'], dtype=np.float64).reshape(3)
        dr = r_rest.T @ (r_p.T @ r_c)
        dr_u = dr @ u_c
        raw_q = math.atan2(float(np.dot(v_c_ax, dr_u)), float(np.dot(u_c, dr_u)))
        q_out = _unwrap_angle(raw_q, prev_q=prev_q, j_range=kin.get('range'))
        if w_c.size == 3 and w_p.size == 3 and bool(np.isfinite(w_c).all()) and bool(np.isfinite(w_p).all()):
            v_out = float(np.dot(r_c.T @ (w_c - w_p), axis_c))
        else:
            v_out = float('nan')
        return q_out, v_out

    # Slide joint
    dp_parent = r_p.T @ (p_c - p_p) - p_rest
    q_out = float(np.dot(r_rest.T @ dp_parent, axis_c))
    if (
        v_c.size == 3
        and v_p.size == 3
        and w_p.size == 3
        and bool(np.isfinite(v_c).all())
        and bool(np.isfinite(v_p).all())
        and bool(np.isfinite(w_p).all())
    ):
        v_rel_world = v_c - v_p - np.cross(w_p, p_c - p_p)
        v_out = float(np.dot(r_c.T @ v_rel_world, axis_c))
    else:
        v_out = float('nan')
    return q_out, v_out


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _reject_nested_bools(value: Any, label: str) -> None:
    """Reject Python/NumPy bool values anywhere inside scalars, nested sequences, or object arrays."""
    if _is_bool_scalar(value):
        raise ValueError(f'{label} must be numeric, not bool')
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            raise ValueError(f'{label} must be numeric, not bool')
        if value.dtype == object:
            stack = list(value.flat)
            while stack:
                item = stack.pop()
                if _is_bool_scalar(item):
                    raise ValueError(f'{label} must be numeric, not bool')
                if isinstance(item, (list, tuple)):
                    stack.extend(item)
                elif isinstance(item, np.ndarray):
                    if item.dtype == np.bool_:
                        raise ValueError(f'{label} must be numeric, not bool')
                    if item.dtype == object:
                        stack.extend(item.flat)
        return
    if isinstance(value, (list, tuple)):
        stack = list(value)
        while stack:
            item = stack.pop()
            if _is_bool_scalar(item):
                raise ValueError(f'{label} must be numeric, not bool')
            if isinstance(item, (list, tuple)):
                stack.extend(item)
            elif isinstance(item, np.ndarray):
                _reject_nested_bools(item, label)


def _actuated_joint_ids(model: mujoco.MjModel) -> set[int]:
    joint_trn = int(mujoco.mjtTrn.mjTRN_JOINT)
    return {
        int(model.actuator_trnid[a, 0])
        for a in range(int(model.nu))
        if int(model.actuator_trntype[a]) == joint_trn
    }


def _normalize_expected_joint_names(
    expected_names: Sequence[str] | Mapping[str, Any] | None,
) -> list[str]:
    if not expected_names:
        return []
    if isinstance(expected_names, Mapping):
        return [str(k) for k in expected_names.keys()]
    return [str(k) for k in expected_names]


def discover_model_passive_scalar_joints(
    model: mujoco.MjModel,
    *,
    controlled_joint_ids: Sequence[int] | set[int] | None = None,
) -> list[str]:
    """List all non-controlled, non-actuated scalar hinge/slide joint names compiled into ``model``."""
    controlled = _actuated_joint_ids(model) | {int(j) for j in (controlled_joint_ids or ())}
    scalar_types = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    out: list[str] = []
    for jid in range(int(model.njnt)):
        if jid in controlled:
            continue
        if int(model.jnt_type[jid]) not in scalar_types:
            continue
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not jname:
            raise ValueError(f'Unnamed passive scalar joint at id={jid} cannot be referenced safely')
        out.append(str(jname))
    return out


def _validate_passive_joint_matrix(
    model: mujoco.MjModel,
    raw_names: Sequence[Any],
    raw_positions: Any,
    *,
    expected_names: Sequence[str] | Mapping[str, Any] | None = None,
    controlled_joint_ids: Sequence[int] | set[int] | None = None,
    expected_frames: int | None = None,
    strict: bool = True,
    source_label: str = 'source',
) -> tuple[list[str], np.ndarray, list[int]]:
    names = [str(x).strip() for x in raw_names]
    if any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError(f'{source_label}: passive_joint_names must be unique non-empty strings')

    _reject_nested_bools(raw_positions, f'{source_label}: passive_joint_positions')
    pos_raw_arr = np.asarray(raw_positions)
    if pos_raw_arr.dtype == np.bool_ or pos_raw_arr.dtype.kind not in 'fiu':
        raise ValueError(
            f'{source_label}: passive_joint_positions must have finite numeric dtype, got {pos_raw_arr.dtype}'
        )
    positions = np.asarray(pos_raw_arr, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != len(names):
        raise ValueError(
            f'{source_label}: passive_joint_positions shape {positions.shape} does not match '
            f'{len(names)} passive_joint_names'
        )
    if expected_frames is not None and positions.shape[0] != int(expected_frames):
        raise ValueError(
            f'{source_label}: passive_joint_positions has {positions.shape[0]} frames, '
            f'expected {int(expected_frames)}'
        )
    if not bool(np.isfinite(positions).all()):
        raise ValueError(f'{source_label}: passive_joint_positions contains non-finite values')

    controlled = {int(j) for j in (controlled_joint_ids or ())}
    scalar_types = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    qposadrs: list[int] = []
    for name in names:
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if jid < 0:
            raise ValueError(f'{source_label}: passive joint {name!r} not found in compiled MuJoCo model')
        if jid in controlled or int(model.jnt_type[jid]) not in scalar_types:
            raise ValueError(f'{source_label}: passive joint {name!r} must name a non-controlled scalar hinge/slide joint')
        qposadrs.append(int(model.jnt_qposadr[jid]))

    exp = _normalize_expected_joint_names(expected_names)
    if strict and exp:
        missing = [n for n in exp if n not in names]
        if missing:
            raise ValueError(
                f'{source_label}: missing reference track for passive joints {missing} '
                f'(present={names}); refusing silent fallback to qpos0'
            )
    return names, np.ascontiguousarray(positions, dtype=np.float64), qposadrs


def resolve_reference_passive_joints(
    model: mujoco.MjModel,
    source: Mapping[str, Any] | None,
    *,
    expected_names: Sequence[str] | Mapping[str, Any] | None = None,
    controlled_joint_ids: Sequence[int] | set[int] | None = None,
    expected_frames: int | None = None,
    strict: bool = True,
) -> tuple[list[str], np.ndarray, list[int]]:
    """Validate and resolve per-frame passive scalar joint references from ``source``.

    Returns ``(joint_names, positions_float64_2d, qposadrs)``. Fails closed when ``strict=True``
    and compiled passive joints in ``expected_names`` lack a reference track.
    """
    src = source if isinstance(source, Mapping) else {}
    has_names = 'passive_joint_names' in src and src['passive_joint_names'] is not None
    has_pos = 'passive_joint_positions' in src and src['passive_joint_positions'] is not None
    raw_names = [str(x) for x in np.asarray(src['passive_joint_names']).reshape(-1).tolist()] if has_names else []
    if bool(raw_names) != bool(has_pos):
        # Allow explicit empty arrays when both are provided and zero-column.
        if has_names and has_pos and len(raw_names) == 0:
            arr = np.asarray(src['passive_joint_positions'])
            if arr.ndim == 2 and arr.shape[1] == 0:
                exp = _normalize_expected_joint_names(expected_names)
                if strict and exp:
                    raise ValueError(
                        f'source: missing reference track for passive joints {exp}; '
                        'refusing silent fallback to qpos0'
                    )
                return [], np.empty((arr.shape[0], 0), dtype=np.float64), []
        raise ValueError('Passive articulation reference requires passive_joint_names and passive_joint_positions together')
    if not raw_names:
        exp = _normalize_expected_joint_names(expected_names)
        if strict and exp:
            raise ValueError(
                f'source: missing reference track for passive joints {exp}; '
                'refusing silent fallback to qpos0'
            )
        n_rows = int(expected_frames) if expected_frames is not None else 0
        return [], np.empty((n_rows, 0), dtype=np.float64), []
    return _validate_passive_joint_matrix(
        model,
        raw_names,
        src['passive_joint_positions'],
        expected_names=expected_names,
        controlled_joint_ids=controlled_joint_ids,
        expected_frames=expected_frames,
        strict=strict,
        source_label='source',
    )


def resolve_staged_passive_joint_tracks(
    model: mujoco.MjModel,
    source: Mapping[str, Any] | None,
    *,
    expected_names: Sequence[str] | Mapping[str, Any] | None = None,
    controlled_joint_ids: Sequence[int] | set[int] | None = None,
    scene_t: np.ndarray | Sequence[float] | None = None,
    coupling_contract: Mapping[str, Any] | None = None,
    coupling_arrays: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> tuple[list[str], np.ndarray, list[int]]:
    """Resolve staged passive joint coordinates aligned to the source/reference clock ``scene_t``.

    Prefers exact source-clock ``source['passive_joint_positions']``. When absent on an articulated
    bundle that carries a native-clock coupling contract, linearly interpolates
    ``coupling_arrays['reference_passive_qpos']`` onto ``scene_t``. Fails closed if ``strict=True``
    and any passive joint in ``expected_names`` remains unresolved.
    """
    t_arr = None if scene_t is None else np.asarray(scene_t, dtype=np.float64).reshape(-1)
    expected_frames = None if t_arr is None else int(t_arr.shape[0])
    src = source if isinstance(source, Mapping) else {}
    has_source_names = 'passive_joint_names' in src and src['passive_joint_names'] is not None
    has_source_pos = 'passive_joint_positions' in src and src['passive_joint_positions'] is not None
    if has_source_names or has_source_pos:
        return resolve_reference_passive_joints(
            model,
            src,
            expected_names=expected_names,
            controlled_joint_ids=controlled_joint_ids,
            expected_frames=expected_frames,
            strict=strict,
        )

    exp = _normalize_expected_joint_names(expected_names)
    if not exp:
        n_rows = expected_frames if expected_frames is not None else 0
        return [], np.empty((n_rows, 0), dtype=np.float64), []

    if (
        isinstance(coupling_contract, Mapping)
        and isinstance(coupling_arrays, Mapping)
        and coupling_contract.get('passive_joint_names')
        and 'reference_passive_qpos' in coupling_arrays
        and 'reference_time_s' in coupling_arrays
        and t_arr is not None
        and t_arr.size > 0
    ):
        c_names = [str(x) for x in coupling_contract['passive_joint_names']]
        c_times = np.asarray(coupling_arrays['reference_time_s'], dtype=np.float64).reshape(-1)
        c_pos = np.asarray(coupling_arrays['reference_passive_qpos'], dtype=np.float64)
        if c_times.size < 2 or not bool(np.isfinite(c_times).all()) or not bool(np.all(np.diff(c_times) > 0.0)):
            raise ValueError('coupling_arrays.reference_time_s must be finite and strictly increasing')
        if c_pos.ndim != 2 or c_pos.shape != (c_times.size, len(c_names)) or not bool(np.isfinite(c_pos).all()):
            raise ValueError('coupling_arrays.reference_passive_qpos shape or finiteness invalid')
        c_rel_t = c_times - float(c_times[0])
        s_rel_t = t_arr - float(t_arr[0])
        interp_cols = [np.interp(s_rel_t, c_rel_t, c_pos[:, col]) for col in range(len(c_names))]
        interp_mat = np.column_stack(interp_cols).astype(np.float64)
        return _validate_passive_joint_matrix(
            model,
            c_names,
            interp_mat,
            expected_names=exp,
            controlled_joint_ids=controlled_joint_ids,
            expected_frames=expected_frames,
            strict=strict,
            source_label='coupling_arrays',
        )

    if strict:
        raise ValueError(
            f'Staged passive joint posing missing reference tracks for {exp} '
            '(neither source.passive_joint_positions nor coupling reference_passive_qpos available); '
            'refusing silent fallback to qpos0'
        )
    n_rows = expected_frames if expected_frames is not None else 0
    return [], np.empty((n_rows, 0), dtype=np.float64), []


def apply_reference_passive_joints(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qposadrs: Sequence[int],
    positions_row: np.ndarray | Sequence[float] | None,
) -> None:
    """Write validated finite scalar passive joint reference positions into ``data.qpos``."""
    if not qposadrs:
        return
    validated_qadrs: list[int] = []
    nq = int(model.nq)
    for qadr in qposadrs:
        if _is_bool_scalar(qadr) or not isinstance(qadr, (int, np.integer)):
            raise TypeError(f'Passive joint qposadr must be int, got {type(qadr).__name__}')
        idx = int(qadr)
        if not (0 <= idx < nq):
            raise ValueError(f'Passive joint qposadr {idx} out of bounds for model.nq={nq}')
        validated_qadrs.append(idx)
    if positions_row is None:
        raise ValueError('positions_row is required when passive joint qposadrs are non-empty')
    _reject_nested_bools(positions_row, 'Passive joint positions_row')
    arr = np.asarray(positions_row)
    if arr.dtype == np.bool_ or arr.dtype.kind not in 'fiu':
        raise ValueError(f'Passive joint positions_row must be numeric, got dtype={arr.dtype}')
    vec = np.asarray(arr, dtype=np.float64).reshape(-1)
    if vec.shape[0] != len(validated_qadrs) or not bool(np.isfinite(vec).all()):
        raise ValueError(
            f'Passive joint positions_row must be finite with length {len(validated_qadrs)}, got shape {vec.shape}'
        )
    for idx, qval in zip(validated_qadrs, vec):
        data.qpos[idx] = float(qval)


def _resolve_capture_body_id(model: mujoco.MjModel, cname: str, meta_row: Any = None) -> int:
    if isinstance(meta_row, Mapping):
        raw_bid = meta_row.get('body_id')
        if raw_bid is not None and not _is_bool_scalar(raw_bid) and isinstance(raw_bid, (int, np.integer)):
            bid = int(raw_bid)
            if 0 <= bid < int(model.nbody):
                return bid
        raw_bname = meta_row.get('body_name')
        if isinstance(raw_bname, str) and raw_bname.strip():
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, raw_bname.strip()))
            if bid >= 0:
                return bid
    base = str(cname).strip()
    stripped = base[len('part:'):] if base.startswith('part:') else base
    for cand in (base, stripped, f'rgb_entity_{stripped}', f'rgb_part_{stripped}'):
        if not cand:
            continue
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cand))
        if bid >= 0:
            return bid
    return -1


def resolve_rehearsal_passive_joints(
    model: mujoco.MjModel,
    monitored: Mapping[str, int] | None,
    coupling: Mapping[str, Any],
    samples: Mapping[str, Any],
    native_frames: np.ndarray,
) -> tuple[list[int], np.ndarray] | None:
    """Resolve actual passive scalar joint coordinates for saved privileged rehearsal frames.

    Strictly uses actual executed rehearsal states (never fabricating actual rehearsal from
    ``reference_passive_qpos``):
    1. Saved full simulated ``samples['qpos']`` (primary SSOT emitted by ``coupling_triage_min.py``).
    2. Explicit ``samples['actual_passive_qpos']``.
    3. Exact SE(3) recovery from ``samples['actual_body_pose']`` using ``coupling['capture_entities']``
       (supporting both dict metadata with ``body_id``/``body_name`` and ``part:``-prefixed names).
    Fails closed with ``ValueError`` if no actual passive joint state is available.
    """
    if not monitored:
        return None
    nf = np.asarray(native_frames, dtype=int).reshape(-1)
    jnames = list(monitored.keys())
    qposadrs = [int(model.jnt_qposadr[int(monitored[jn])]) for jn in jnames]

    # 1. Primary SSOT: full simulated qpos saved in COUPLING.npz by coupling_triage_min.py.
    if 'qpos' in samples and samples['qpos'] is not None:
        qpos_arr = np.asarray(samples['qpos'], dtype=np.float64)
        if qpos_arr.ndim == 2 and qpos_arr.shape[1] == int(model.nq):
            out = np.ascontiguousarray(qpos_arr[nf][:, qposadrs], dtype=np.float64)
            if bool(np.isfinite(out).all()):
                return qposadrs, out

    # 2. Explicit actual_passive_qpos array when provided.
    if 'actual_passive_qpos' in samples and samples['actual_passive_qpos'] is not None and coupling.get('passive_joint_names'):
        c_names = [str(x) for x in coupling['passive_joint_names']]
        apq = np.asarray(samples['actual_passive_qpos'], dtype=np.float64)
        if apq.ndim == 2 and apq.shape[1] == len(c_names) and all(jn in c_names for jn in jnames):
            cols = [c_names.index(jn) for jn in jnames]
            out = np.ascontiguousarray(apq[nf][:, cols], dtype=np.float64)
            if bool(np.isfinite(out).all()):
                return qposadrs, out

    # 3. Exact SE(3) kinematic recovery from saved actual_body_pose (handles dict or sequence capture_entities).
    cap_raw = coupling.get('capture_entities')
    if cap_raw and 'actual_body_pose' in samples and samples['actual_body_pose'] is not None:
        if isinstance(cap_raw, Mapping):
            cap_items = [(str(k), v) for k, v in cap_raw.items()]
        else:
            cap_items = [(str(k), None) for k in cap_raw]
        capture_map: dict[str, dict[str, int]] = {}
        for cname, meta_row in cap_items:
            bid = _resolve_capture_body_id(model, cname, meta_row)
            if bid >= 0:
                capture_map[cname] = {'body_id': bid}
        kins = [build_passive_joint_kinematics(model, int(monitored[jn]), capture_map) for jn in jnames]
        if all(k.get('child_entity') and (k['parent_body_id'] == 0 or k.get('parent_entity')) for k in kins):
            abp = np.asarray(samples['actual_body_pose'], dtype=np.float64)[nf]
            out = np.zeros((len(nf), len(jnames)), dtype=np.float64)
            ok = True
            prev_qs: list[float | None] = [None] * len(jnames)
            for ti in range(len(nf)):
                cstates: dict[str, dict[str, Any]] = {}
                for ci, (cname, _) in enumerate(cap_items):
                    row = abp[ti, ci]
                    rot = np.empty(9, dtype=np.float64)
                    mujoco.mju_quat2Mat(rot, np.ascontiguousarray(row[3:7], dtype=np.float64))
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = rot.reshape(3, 3)
                    T[:3, 3] = row[:3]
                    cstates[cname] = {'root_pose': T}
                obs = {'coupling_states': cstates}
                for ji, kin in enumerate(kins):
                    qv, _ = extract_passive_joint_state(obs, kin, prev_q=prev_qs[ji])
                    if not math.isfinite(qv):
                        ok = False
                        break
                    out[ti, ji] = qv
                    prev_qs[ji] = qv
                if not ok:
                    break
            if ok:
                return qposadrs, out

    raise ValueError(
        f'Privileged rehearsal missing actual passive joint tracks for {jnames} '
        '(refusing to fabricate actual rehearsal state from reference_passive_qpos or qpos0)'
    )


__all__ = [
    'DEFAULT_MIN_OBJECT_MOTION_M',
    'apply_reference_passive_joints',
    'build_passive_joint_kinematics',
    'discover_model_passive_scalar_joints',
    'enrich_observation_passive_joints',
    'extract_passive_joint_state',
    'resolve_reference_passive_joints',
    'resolve_rehearsal_passive_joints',
    'resolve_staged_passive_joint_tracks',
    'snapshot_passive_joints',
]
