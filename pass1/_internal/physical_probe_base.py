"""Unified white-box physical probe kernel shared across Pass 1 rehearsal & agent probes.

Provides exact MuJoCo state restoration & clock synchronization, surgical object-only
external force stripping, native-clock stepping with warning/finiteness/clock-drift
guards, per-source contact wrench & torque decomposition, explicit measured-vs-missing
channel separation, and standardized evidence binding.

Compatible with both MuJoCo 3.3.x and MuJoCo 4.0.x.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Iterable

import mujoco
import numpy as np

EVIDENCE_BINDING_SCHEMA = 'physical_probe.evidence_binding.v1'


def warning_name_map() -> dict[int, str]:
    """Map integer MuJoCo mjtWarning indices to canonical enum names (3.3.x & 4.0.x safe)."""
    out: dict[int, str] = {}
    enum_cls = getattr(mujoco, 'mjtWarning', None)
    if enum_cls is None:
        return out
    for attr in dir(enum_cls):
        if not attr.startswith('mjWARN_'):
            continue
        try:
            idx = int(getattr(enum_cls, attr))
        except Exception:
            continue
        if idx >= 0:
            out[idx] = attr
    return out


_WARNING_NAMES_CACHE: dict[int, str] | None = None


def _get_warning_names() -> dict[int, str]:
    global _WARNING_NAMES_CACHE
    if _WARNING_NAMES_CACHE is None:
        _WARNING_NAMES_CACHE = warning_name_map()
    return _WARNING_NAMES_CACHE


def snapshot_warnings(data: mujoco.MjData) -> np.ndarray:
    """Return a copy of MuJoCo warning counters as a 1D int64 array."""
    warn = getattr(data, 'warning', None)
    if warn is None:
        return np.zeros(0, dtype=np.int64)
    num = getattr(warn, 'number', None)
    if num is not None:
        return np.asarray(num, dtype=np.int64).reshape(-1).copy()
    try:
        return np.asarray([int(w.number) for w in warn], dtype=np.int64)
    except Exception:
        return np.zeros(0, dtype=np.int64)


def reset_warnings(data: mujoco.MjData) -> None:
    """Clear MuJoCo warning counters on an MjData instance when writable."""
    warn = getattr(data, 'warning', None)
    if warn is None:
        return
    num = getattr(warn, 'number', None)
    if num is not None:
        try:
            num[:] = 0
        except Exception:
            pass


def compute_state_sha256(model: mujoco.MjModel, data: mujoco.MjData) -> str:
    """Compute a 16-hex-char SHA256 fingerprint of integration & control state."""
    hasher = hashlib.sha256()
    arrays: list[Any] = [data.qpos, data.qvel]
    if int(model.na) > 0:
        arrays.append(data.act)
    if int(model.nu) > 0:
        arrays.append(data.ctrl)
    if int(model.nmocap) > 0:
        arrays.append(data.mocap_pos)
        arrays.append(data.mocap_quat)
    arrays.append(np.array([float(data.time)], dtype=np.float64))
    for arr in arrays:
        # Adding +0.0 canonicalizes -0.0 IEEE-754 floats to +0.0 for deterministic hashing.
        canonical = np.ascontiguousarray(np.asarray(arr, dtype=np.float64) + 0.0)
        hasher.update(canonical.tobytes())
    return hasher.hexdigest()[:16]


def restore_probe_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    snapshot: np.ndarray | None = None,
    state_spec: int | None = None,
    qpos: np.ndarray | None = None,
    qvel: np.ndarray | None = None,
    act: np.ndarray | None = None,
    qacc_warmstart: np.ndarray | None = None,
    time_s: float | None = None,
    mocap_pos: np.ndarray | None = None,
    mocap_quat: np.ndarray | None = None,
    ctrl: np.ndarray | None = None,
    clear_warnings: bool = True,
) -> str:
    """Restore MuJoCo probe state, always synchronize data.time when provided, and run mj_forward.

    Returns the 16-hex-char `init_state_sha256` fingerprint of the restored state.
    """
    if clear_warnings:
        reset_warnings(data)

    if snapshot is not None:
        spec = int(mujoco.mjtState.mjSTATE_INTEGRATION) if state_spec is None else int(state_spec)
        snap_arr = np.asarray(snapshot, dtype=np.float64).reshape(-1)
        mujoco.mj_setState(model, data, snap_arr, spec)

    if qpos is not None:
        data.qpos[:] = np.asarray(qpos, dtype=np.float64)
    if qvel is not None:
        data.qvel[:] = np.asarray(qvel, dtype=np.float64)
    if act is not None and int(model.na) > 0:
        data.act[:] = np.asarray(act, dtype=np.float64)
    if qacc_warmstart is not None:
        data.qacc_warmstart[:] = np.asarray(qacc_warmstart, dtype=np.float64)
    if mocap_pos is not None and int(model.nmocap) > 0:
        data.mocap_pos[:] = np.asarray(mocap_pos, dtype=np.float64)
    if mocap_quat is not None and int(model.nmocap) > 0:
        data.mocap_quat[:] = np.asarray(mocap_quat, dtype=np.float64)
    if ctrl is not None and int(model.nu) > 0:
        data.ctrl[:] = np.asarray(ctrl, dtype=np.float64)

    if time_s is not None:
        data.time = float(time_s)

    mujoco.mj_forward(model, data)
    return compute_state_sha256(model, data)


def collect_object_body_ids(
    model: mujoco.MjModel,
    object_root_body_ids: Iterable[int] | int,
) -> list[int]:
    """Return sorted unique body IDs for each dynamic object root body and all its descendants."""
    nbody = int(model.nbody)
    if isinstance(object_root_body_ids, (int, np.integer)) and not isinstance(object_root_body_ids, bool):
        roots = [int(object_root_body_ids)]
    else:
        roots = [int(b) for b in (object_root_body_ids or ())]

    selected: set[int] = {b for b in roots if 0 < b < nbody}
    if not selected:
        return []

    parents = model.body_parentid
    changed = True
    while changed:
        changed = False
        for b in range(1, nbody):
            if b not in selected and int(parents[b]) in selected:
                selected.add(b)
                changed = True
    return sorted(selected)


def strip_object_external_forces(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_body_ids: Iterable[int],
) -> dict[str, Any]:
    """Surgically zero ONLY `data.xfrc_applied[bid, :]` for dynamic object body IDs.

    Never mutates `data.qfrc_applied` or `data.xfrc_applied` on non-object bodies
    (hands, world, fixtures). Records pre-zeroing peak force/torque norms for auditability.
    """
    nbody = int(model.nbody)
    valid_bids = sorted({int(b) for b in (object_body_ids or ()) if 0 < int(b) < nbody})
    max_force_n = 0.0
    max_torque_nm = 0.0
    nonzero_count = 0

    for bid in valid_bids:
        row = np.asarray(data.xfrc_applied[bid], dtype=np.float64)
        fn = float(np.linalg.norm(row[:3]))
        tn = float(np.linalg.norm(row[3:6]))
        if not math.isfinite(fn) or not math.isfinite(tn) or fn > 0.0 or tn > 0.0:
            nonzero_count += 1
        if math.isfinite(fn):
            max_force_n = max(max_force_n, fn)
        else:
            max_force_n = float('inf')
        if math.isfinite(tn):
            max_torque_nm = max(max_torque_nm, tn)
        else:
            max_torque_nm = float('inf')
        data.xfrc_applied[bid, :] = 0.0

    return {
        'stripped_body_count': len(valid_bids),
        'nonzero_body_count': int(nonzero_count),
        'max_stripped_force_n': max_force_n,
        'max_stripped_torque_nm': max_torque_nm,
    }


def check_step_health(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    warnings_before: np.ndarray | Iterable[int],
    expected_time_s: float,
    time_tol_s: float = 1e-5,
) -> dict[str, Any]:
    """Audit post-step numerical finiteness, MuJoCo warning deltas, and clock consistency.

    Returns a dict with:
      - ok: bool
      - status: 'ok' | 'warning_halted' | 'diverged'
      - finite_ok: bool
      - nonfinite_fields: list[str]
      - clock_ok: bool
      - actual_time_s: float
      - expected_time_s: float
      - clock_drift_s: float
      - warnings_triggered: dict[str, int]
      - warnings_count: int
    """
    nonfinite_fields: list[str] = []
    if not bool(np.isfinite(data.qpos).all()):
        nonfinite_fields.append('qpos')
    if not bool(np.isfinite(data.qvel).all()):
        nonfinite_fields.append('qvel')
    if not bool(np.isfinite(data.qacc).all()):
        nonfinite_fields.append('qacc')
    if int(model.na) > 0 and not bool(np.isfinite(data.act).all()):
        nonfinite_fields.append('act')
    finite_ok = len(nonfinite_fields) == 0

    w_after = snapshot_warnings(data)
    w_before = np.asarray(list(warnings_before) if not isinstance(warnings_before, np.ndarray) else warnings_before, dtype=np.int64).reshape(-1)
    n_warn = max(len(w_after), len(w_before))
    if len(w_after) < n_warn:
        w_after = np.pad(w_after, (0, n_warn - len(w_after)))
    if len(w_before) < n_warn:
        w_before = np.pad(w_before, (0, n_warn - len(w_before)))

    name_map = _get_warning_names()
    warnings_triggered: dict[str, int] = {}
    for idx in range(n_warn):
        delta = int(w_after[idx] - w_before[idx])
        if delta > 0:
            wname = name_map.get(idx, f'mjWARN_{idx}')
            warnings_triggered[wname] = delta
    warnings_count = int(sum(warnings_triggered.values()))

    actual_time_s = float(data.time)
    exp_t = float(expected_time_s)
    if math.isfinite(actual_time_s) and math.isfinite(exp_t):
        clock_drift_s = abs(actual_time_s - exp_t)
        clock_ok = clock_drift_s <= float(time_tol_s)
    else:
        clock_drift_s = float('inf')
        clock_ok = False

    if not finite_ok or not clock_ok:
        status = 'diverged'
    elif warnings_count > 0:
        status = 'warning_halted'
    else:
        status = 'ok'

    return {
        'ok': status == 'ok',
        'status': status,
        'finite_ok': finite_ok,
        'nonfinite_fields': nonfinite_fields,
        'clock_ok': clock_ok,
        'actual_time_s': actual_time_s,
        'expected_time_s': exp_t,
        'clock_drift_s': clock_drift_s,
        'warnings_triggered': warnings_triggered,
        'warnings_count': warnings_count,
    }


def _merge_warnings(dst: dict[str, int], src: dict[str, int]) -> None:
    for name, count in src.items():
        dst[name] = dst.get(name, 0) + int(count)


def run_unaided_probe_steps(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    object_body_ids: Iterable[int],
    expected_times_s: Iterable[float],
    step_control_fn: Callable[[int, float, mujoco.MjData], None] | None,
    sample_fn: Callable[[int, float, mujoco.MjData], None] | None = None,
    time_tol_s: float = 1e-5,
) -> dict[str, Any]:
    """Execute unaided native-clock MuJoCo probe steps with surgical stripping & health guards.

    Per sample k in range(len(expected_times_s)):
      1. strip_object_external_forces(model, data, obj_bids)
      2. step_control_fn(k, t_k, data) (if provided) + surgical re-strip guarantee
      3. snapshot_warnings -> mj_forward -> check_step_health(..., t_k)
      4. sample_fn(k, t_k, data) (if provided)
      5. If k < N - 1: snapshot_warnings -> mj_step -> check_step_health(..., t_{k+1})

    Halts immediately on divergence, non-finite state, MuJoCo warning, or clock rollback.
    """
    times_arr = np.asarray(list(expected_times_s), dtype=np.float64).reshape(-1)
    n_eval = int(len(times_arr))
    obj_bids = collect_object_body_ids(model, object_body_ids)

    warnings_triggered: dict[str, int] = {}
    status = 'ok'
    valid_prefix_steps = 0
    attempted_steps = 0
    valid_samples = 0
    failed_step: int | None = None
    max_clock_drift_s = 0.0
    stripped_force_peak_n = 0.0
    stripped_torque_peak_nm = 0.0
    last_health: dict[str, Any] | None = None

    for k in range(n_eval):
        t_k = float(times_arr[k])
        w_fwd = snapshot_warnings(data)
        strip_pre = strip_object_external_forces(model, data, obj_bids)
        stripped_force_peak_n = max(stripped_force_peak_n, strip_pre['max_stripped_force_n'])
        stripped_torque_peak_nm = max(stripped_torque_peak_nm, strip_pre['max_stripped_torque_nm'])

        if step_control_fn is not None:
            step_control_fn(k, t_k, data)
            # Re-strip object external forces so control callbacks can never leak object xfrc_applied.
            strip_post = strip_object_external_forces(model, data, obj_bids)
            stripped_force_peak_n = max(stripped_force_peak_n, strip_post['max_stripped_force_n'])
            stripped_torque_peak_nm = max(stripped_torque_peak_nm, strip_post['max_stripped_torque_nm'])

        mujoco.mj_forward(model, data)
        fwd_health = check_step_health(model, data, w_fwd, t_k, time_tol_s=time_tol_s)
        last_health = fwd_health
        if math.isfinite(fwd_health['clock_drift_s']):
            max_clock_drift_s = max(max_clock_drift_s, fwd_health['clock_drift_s'])
        else:
            max_clock_drift_s = float('inf')

        if not fwd_health['ok']:
            _merge_warnings(warnings_triggered, fwd_health['warnings_triggered'])
            status = fwd_health['status']
            failed_step = int(k)
            break

        if sample_fn is not None:
            sample_fn(k, t_k, data)
        valid_samples += 1

        if k < n_eval - 1:
            w_before = snapshot_warnings(data)
            mujoco.mj_step(model, data)
            attempted_steps += 1
            step_health = check_step_health(model, data, w_before, float(times_arr[k + 1]), time_tol_s=time_tol_s)
            last_health = step_health
            if math.isfinite(step_health['clock_drift_s']):
                max_clock_drift_s = max(max_clock_drift_s, step_health['clock_drift_s'])
            else:
                max_clock_drift_s = float('inf')

            if not step_health['ok']:
                _merge_warnings(warnings_triggered, step_health['warnings_triggered'])
                status = step_health['status']
                failed_step = int(k)
                break
            valid_prefix_steps += 1

    return {
        'status': status,
        'valid_prefix_steps': int(valid_prefix_steps),
        'attempted_steps': int(attempted_steps),
        'valid_samples': int(valid_samples),
        'failed_step': failed_step,
        'warnings_triggered': warnings_triggered,
        'clock_drift_s': max_clock_drift_s,
        'stripped_force_peak_n': stripped_force_peak_n,
        'stripped_torque_peak_nm': stripped_torque_peak_nm,
        'stripped_body_count': len(obj_bids),
        'last_health': last_health,
    }


def _is_support_source(source: str) -> bool:
    return (
        source == 'support'
        or source.startswith('support:')
        or source.startswith('env:')
        or source.startswith('static:')
    )


def _resolve_contact_source(
    model: mujoco.MjModel,
    other_geom_id: int,
    geom_to_source: dict[Any, str] | Callable[[int], str] | None,
) -> str:
    gid = int(other_geom_id)
    if callable(geom_to_source):
        label = geom_to_source(gid)
        if label:
            return str(label)
    elif isinstance(geom_to_source, dict):
        if gid in geom_to_source and geom_to_source[gid]:
            return str(geom_to_source[gid])
        gname = model.geom(gid).name or ''
        if gname and gname in geom_to_source and geom_to_source[gname]:
            return str(geom_to_source[gname])

    obid = int(model.geom_bodyid[gid])
    if obid == 0:
        return 'support'
    bname = model.body(obid).name or f'body_{obid}'
    if int(model.body_weldid[obid]) == 0 and int(model.body_mocapid[obid]) < 0:
        return f'support:{bname}'
    return f'body:{bname}'


def measure_entity_contact_wrenches(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    entity_body_ids: Iterable[int] | int,
    geom_to_source: dict[Any, str] | Callable[[int], str] | None = None,
    torque_origin: str | Iterable[float] = 'com',
    entity_root_body_id: int | None = None,
) -> dict[str, Any]:
    """Decompose real MuJoCo mj_contactForce world wrenches on an entity by contact source.

    Includes both lever-arm torque (r x F) and contact friction couple (cf[3:6] when condim>=4)
    in the world frame about entity CoM (`xipos`), root (`xpos`), or a custom 3D point.
    """
    entity_bids = collect_object_body_ids(model, entity_body_ids)
    if not entity_bids:
        raise ValueError('measure_entity_contact_wrenches requires at least one valid non-world entity body ID')
    entity_bid_set = set(entity_bids)
    root_bid = int(entity_root_body_id) if entity_root_body_id is not None else int(min(entity_bids))
    if not (0 < root_bid < int(model.nbody)):
        raise ValueError(f'Invalid entity_root_body_id: {root_bid}')

    total_mass = float(sum(float(model.body_mass[b]) for b in entity_bids))
    if total_mass > 1e-12:
        com_world = (
            sum(float(model.body_mass[b]) * np.asarray(data.xipos[b], dtype=np.float64) for b in entity_bids)
            / total_mass
        )
    else:
        com_world = np.asarray(data.xpos[root_bid], dtype=np.float64).copy()

    if isinstance(torque_origin, str):
        if torque_origin == 'com':
            origin_world = com_world.copy()
            origin_kind = 'com'
        elif torque_origin == 'root':
            origin_world = np.asarray(data.xpos[root_bid], dtype=np.float64).copy()
            origin_kind = 'root'
        else:
            raise ValueError(f"Unsupported torque_origin {torque_origin!r}; expected 'com', 'root', or 3D vector")
    else:
        origin_world = np.asarray(list(torque_origin), dtype=np.float64).reshape(3)
        if not bool(np.isfinite(origin_world).all()):
            raise ValueError('Custom torque_origin must be a finite 3D vector')
        origin_kind = 'custom'

    entity_geoms = {
        g for g in range(int(model.ngeom))
        if int(model.geom_bodyid[g]) in entity_bid_set
    }

    grav = np.asarray(model.opt.gravity, dtype=np.float64)
    grav_norm = float(np.linalg.norm(grav))
    entity_weight_n = float(total_mass * grav_norm)

    acc: dict[str, dict[str, Any]] = {}
    net_force = np.zeros(3, dtype=np.float64)
    net_lever_torque = np.zeros(3, dtype=np.float64)
    net_couple_torque = np.zeros(3, dtype=np.float64)
    total_normal_n = 0.0
    support_normal_n = 0.0
    hand_normal_n = 0.0
    total_contacts = 0

    cf = np.zeros(6, dtype=np.float64)
    ncon = int(data.ncon)
    for ci in range(ncon):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        in1 = g1 in entity_geoms
        in2 = g2 in entity_geoms
        if in1 == in2:
            continue

        other_g = g1 if in2 else g2
        source = _resolve_contact_source(model, other_g, geom_to_source)
        cf[:] = 0.0
        if int(con.efc_address) >= 0:
            mujoco.mj_contactForce(model, data, ci, cf)

        # In MuJoCo, contact.frame rows are [n, t1, t2] in world frame with n pointing geom1 -> geom2,
        # and mj_contactForce returns the 6D contact wrench acting ON geom2 FROM geom1.
        r_mat = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        sign = 1.0 if in2 else -1.0
        f_world = sign * (r_mat.T @ cf[:3])
        if int(con.dim) >= 4:
            tau_couple = sign * (r_mat.T @ cf[3:6])
        else:
            tau_couple = np.zeros(3, dtype=np.float64)

        pos_world = np.asarray(con.pos, dtype=np.float64)
        r_lever = pos_world - origin_world
        tau_lever = np.cross(r_lever, f_world)
        fn = max(0.0, float(cf[0]))
        ft = float(np.linalg.norm(cf[1:3]))
        dist_m = float(con.dist)

        total_contacts += 1
        total_normal_n += fn
        net_force += f_world
        net_lever_torque += tau_lever
        net_couple_torque += tau_couple
        if _is_support_source(source):
            support_normal_n += fn
        elif source.startswith('hand:'):
            hand_normal_n += fn

        row = acc.get(source)
        if row is None:
            row = {
                'contact_count': 0,
                'normal_force_n': 0.0,
                'tangential_force_n': 0.0,
                'force_world': np.zeros(3, dtype=np.float64),
                'lever_torque': np.zeros(3, dtype=np.float64),
                'couple_torque': np.zeros(3, dtype=np.float64),
                'lever_arm_sum': 0.0,
                'lever_arm_weight': 0.0,
                'lever_arm_unweighted_sum': 0.0,
                'min_dist_m': math.inf,
            }
            acc[source] = row

        row['contact_count'] += 1
        row['normal_force_n'] += fn
        row['tangential_force_n'] += ft
        row['force_world'] += f_world
        row['lever_torque'] += tau_lever
        row['couple_torque'] += tau_couple
        lever_len = float(np.linalg.norm(r_lever))
        row['lever_arm_unweighted_sum'] += lever_len
        if fn > 0.0:
            row['lever_arm_sum'] += lever_len * fn
            row['lever_arm_weight'] += fn
        row['min_dist_m'] = min(row['min_dist_m'], dist_m)

    by_source: dict[str, dict[str, Any]] = {}
    dominant_source: str | None = None
    dominant_torque_norm = -1.0

    for source, row in sorted(acc.items()):
        total_tau = row['lever_torque'] + row['couple_torque']
        force_norm = float(np.linalg.norm(row['force_world']))
        torque_norm = float(np.linalg.norm(total_tau))
        mean_lever = (
            row['lever_arm_sum'] / row['lever_arm_weight']
            if row['lever_arm_weight'] > 1e-12
            else row['lever_arm_unweighted_sum'] / max(1, row['contact_count'])
        )
        min_d = float(row['min_dist_m']) if math.isfinite(row['min_dist_m']) else 0.0
        by_source[source] = {
            'contact_count': int(row['contact_count']),
            'normal_force_n': float(row['normal_force_n']),
            'tangential_force_n': float(row['tangential_force_n']),
            'force_world_n': [float(v) for v in row['force_world']],
            'force_norm_n': force_norm,
            'torque_world_nm': [float(v) for v in total_tau],
            'torque_norm_nm': torque_norm,
            'lever_torque_world_nm': [float(v) for v in row['lever_torque']],
            'couple_torque_world_nm': [float(v) for v in row['couple_torque']],
            'mean_lever_arm_m': float(mean_lever),
            'min_dist_m': min_d,
            'max_penetration_m': float(max(0.0, -min_d)),
        }
        if torque_norm > dominant_torque_norm:
            dominant_torque_norm = torque_norm
            dominant_source = source

    net_torque = net_lever_torque + net_couple_torque
    support_weight_ratio = (
        float(support_normal_n / entity_weight_n) if entity_weight_n > 1e-9 else None
    )

    return {
        'torque_origin': origin_kind,
        'torque_origin_world_m': [float(v) for v in origin_world],
        'com_world_m': [float(v) for v in com_world],
        'entity_mass_kg': float(total_mass),
        'entity_weight_n': float(entity_weight_n),
        'contact_count': int(total_contacts),
        'total_normal_force_n': float(total_normal_n),
        'support_normal_force_n': float(support_normal_n),
        'hand_normal_force_n': float(hand_normal_n),
        'support_weight_ratio': support_weight_ratio,
        'net_force_world_n': [float(v) for v in net_force],
        'net_force_norm_n': float(np.linalg.norm(net_force)),
        'net_torque_world_nm': [float(v) for v in net_torque],
        'net_torque_norm_nm': float(np.linalg.norm(net_torque)),
        'net_lever_torque_world_nm': [float(v) for v in net_lever_torque],
        'net_couple_torque_world_nm': [float(v) for v in net_couple_torque],
        'dominant_torque_source': dominant_source if total_contacts > 0 else None,
        'by_source': by_source,
    }


def make_evidence_binding(
    *,
    state_ref: str | None = None,
    candidate_ref: str | None = None,
    model_sha256: str | None = None,
    init_state_sha256: str | None = None,
    init_source: str | None = None,
    native_dt: float | None = None,
    native_step_range: Iterable[int] | None = None,
    warnings_count: int = 0,
    object_forces_stripped: bool = True,
) -> dict[str, Any]:
    """Build a standardized auditable evidence-binding record attached to every probe report."""
    step_range_out: list[int] | None = None
    if native_step_range is not None:
        sr = [int(v) for v in native_step_range]
        if len(sr) == 2:
            step_range_out = sr
    return {
        'schema': EVIDENCE_BINDING_SCHEMA,
        'state_ref': str(state_ref) if state_ref is not None else None,
        'candidate_ref': str(candidate_ref) if candidate_ref is not None else None,
        'model_sha256': str(model_sha256) if model_sha256 is not None else None,
        'init_state_sha256': str(init_state_sha256) if init_state_sha256 is not None else None,
        'init_source': str(init_source) if init_source is not None else None,
        'native_dt': float(native_dt) if native_dt is not None else None,
        'native_step_range': step_range_out,
        'warnings_count': int(warnings_count),
        'object_forces_stripped': bool(object_forces_stripped),
    }


def separate_measured_missing(
    channel_map: dict[str, tuple[Any, str | None]],
) -> dict[str, dict[str, Any]]:
    """Split `{channel: (value_or_None, missing_reason_or_None)}` into `{'measured': {}, 'missing': {}}`.

    Never silently converts missing or non-finite channels into 0.0 or passed=True.
    """
    measured: dict[str, Any] = {}
    missing: dict[str, str] = {}
    for channel, pair in channel_map.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f'Channel {channel!r} must map to a 2-tuple (value_or_None, missing_reason_or_None)'
            )
        value, reason = pair
        has_reason = reason is not None and str(reason).strip() != ''
        if has_reason:
            missing[str(channel)] = str(reason)
            continue
        if value is None:
            missing[str(channel)] = 'missing_value'
            continue
        if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                missing[str(channel)] = 'nonfinite_value'
                continue
        measured[str(channel)] = value
    return {'measured': measured, 'missing': missing}
