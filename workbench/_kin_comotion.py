"""White-box object-frame contact co-motion, normal preload, and joint-lag diagnostics.

Embodiment- and object-agnostic kinematics helpers inspired by PyRUA's touch/lag
measurement and surface-normal preload mechanics (`pyrua/codebox/touch.py`,
`pyrua/codebox/box.py:_press`): zero hardware-bound action verbs, zero hardcoded
digit/object names, zero hidden search loops, and zero idle-chain disturbance.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .candidate import (
    UNMEASURED,
    Candidate,
    RolloutResult,
    _copy_mutable_dense,
    _window_ramp_weights,
)
from .kinematics_math import (
    mat3_to_quat_wxyz,
    quat_hemisphere_align,
    quat_normalize_wxyz,
    quat_slerp_wxyz,
    quat_wxyz_to_mat3,
)

# Solver parameters from hardware/arm_hand_kinematics.py & pyrua/codebox/box.py:_press.
_DLS_DEFAULT_DAMPING = 1e-2
_DLS_DEFAULT_MAX_JOINT_STEP_RAD = 0.25
_PRESS_IK_MAX_ITERS = 30          # pyrua/codebox/box.py:_press line 678
_PRESS_IK_CONVERGE_TOL_M = 2e-4   # pyrua/codebox/box.py:_press line 682


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def _clip_f4_safe_1d(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip 1D array to scalar hardware bounds while staying inside [lo, hi] after float32 quantization."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if math.isfinite(lo):
        lo32 = np.float32(lo)
        if float(lo32) < lo:
            lo32 = np.nextafter(lo32, np.float32(np.inf))
        out = np.maximum(out, float(lo32))
    if math.isfinite(hi):
        hi32 = np.float32(hi)
        if float(hi32) > hi:
            hi32 = np.nextafter(hi32, np.float32(-np.inf))
        out = np.minimum(out, float(hi32))
    return out


def _interp_pose_track(
    times_s: np.ndarray,
    pos_m: np.ndarray,
    quat_wxyz: np.ndarray,
    query_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized linear/SLERP pose interpolation with hemisphere alignment."""
    rt = np.asarray(times_s, dtype=np.float64).reshape(-1)
    p = np.asarray(pos_m, dtype=np.float64).reshape(-1, 3)
    q = quat_hemisphere_align(quat_normalize_wxyz(np.asarray(quat_wxyz, dtype=np.float64).reshape(-1, 4)))
    qt = np.asarray(query_t, dtype=np.float64).reshape(-1)
    if rt.size == 0 or qt.size == 0:
        return np.zeros((qt.size, 3), dtype=np.float64), np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (qt.size, 1))
    if rt.size == 1:
        return (
            np.broadcast_to(p[:1], (qt.size, 3)).copy(),
            np.broadcast_to(q[:1], (qt.size, 4)).copy(),
        )
    clamped = np.clip(qt, rt[0], rt[-1])
    p_out = np.stack([np.interp(clamped, rt, p[:, d]) for d in range(3)], axis=-1)
    right = np.clip(np.searchsorted(rt, clamped, side='right'), 1, len(rt) - 1)
    left = right - 1
    denom = rt[right] - rt[left]
    u = np.where(denom > 1e-12, np.clip((clamped - rt[left]) / np.where(denom > 1e-12, denom, 1.0), 0.0, 1.0), 0.0)
    q_out = quat_hemisphere_align(quat_slerp_wxyz(q[left], q[right], u))
    return p_out, q_out


def resolve_object_reference_track(
    ctx: Any,
    obj_id: Any,
    *,
    t0: float | None = None,
    t1: float | None = None,
) -> dict[str, Any]:
    """Return authoritative reference 6-DoF pose trajectory for ``obj_id`` from scene coupling data."""
    from .kin_api import _resolve_body_or_geom

    scene = getattr(ctx, '_scene', None)
    if scene is None:
        raise ValueError('Object reference trajectories require a bound Scene')
    contract = getattr(scene, 'coupling_contract', None)
    arrays = getattr(scene, 'coupling', None)
    if not isinstance(contract, Mapping) or not isinstance(arrays, Mapping):
        raise ValueError('Bound Scene has no coupling reference_body_pose track')
    cap_entities = contract.get('capture_entities')
    if not isinstance(cap_entities, Mapping) or 'reference_time_s' not in arrays or 'reference_body_pose' not in arrays:
        raise ValueError('Scene coupling contract missing capture_entities or reference_body_pose')

    obj_bid, _ = _resolve_body_or_geom(ctx.model, obj_id, model_meta=ctx._static_meta)
    cap_keys = list(cap_entities.keys())
    raw_key = str(obj_id).strip().removeprefix('object:') if isinstance(obj_id, str) else ''

    matched_key: str | None = None
    if raw_key and raw_key in cap_entities:
        matched_key = raw_key
    else:
        for k in cap_keys:
            entry = cap_entities.get(k)
            if isinstance(entry, Mapping) and entry.get('body_id') is not None and int(entry['body_id']) == int(obj_bid):
                matched_key = str(k)
                break
    if matched_key is None:
        raise KeyError(
            f'Object {obj_id!r} (body_id={obj_bid}) has no reference_body_pose in capture_entities={cap_keys}'
        )

    idx = cap_keys.index(matched_key)
    rt = np.asarray(arrays['reference_time_s'], dtype=np.float64).reshape(-1)
    poses = np.asarray(arrays['reference_body_pose'][:, idx], dtype=np.float64).reshape(-1, 7)
    pos = poses[:, :3].copy()
    quat = quat_hemisphere_align(quat_normalize_wxyz(poses[:, 3:7]))

    if t0 is not None or t1 is not None:
        lo = float(rt[0] if t0 is None else t0)
        hi = float(rt[-1] if t1 is None else t1)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
            raise ValueError(f'Invalid time range ({t0}, {t1})')
        inner = rt[(rt > lo) & (rt < hi)]
        q_t = np.unique(np.concatenate([[lo], inner, [hi]])) if hi > lo else np.array([lo], dtype=np.float64)
        pos, quat = _interp_pose_track(rt, pos, quat, q_t)
        rt = q_t

    for arr in (rt, pos, quat):
        arr.flags.writeable = False
    body_name = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, obj_bid) or f'body_{obj_bid}')
    return {
        'entity_id': matched_key,
        'body_id': int(obj_bid),
        'body_name': body_name,
        'times_s': rt,
        'pos_world_m': pos,
        'quat_wxyz': quat,
    }


def _resolve_requested_chains(
    model: mujoco.MjModel,
    all_chains: Sequence[Mapping[str, Any]],
    chain_ids: Any,
    model_meta: Mapping[str, Any] | None = None,
) -> list[Mapping[str, Any]]:
    """Resolve chain descriptors, chain_ids, or endpoint link names/ids against discovered chains."""
    from .kin_api import _resolve_body_or_geom

    items = [chain_ids] if isinstance(chain_ids, (str, int, np.integer, Mapping)) else list(chain_ids or ())
    if not items:
        raise ValueError('chain_ids must be a non-empty sequence of chain descriptors, chain_ids, or link identifiers')

    by_id = {str(c['chain_id']): c for c in all_chains}
    by_end_bid = {int(c['endpoint_body_id']): c for c in all_chains}
    by_body_bid: dict[int, Mapping[str, Any]] = {}
    for c in all_chains:
        for b in (c.get('body_ids') or ()):
            by_body_bid[int(b)] = c

    resolved: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        matched: Mapping[str, Any] | None = None
        if isinstance(item, Mapping) and item.get('chain_id') is not None:
            matched = by_id.get(str(item['chain_id']))
        elif isinstance(item, str) and item in by_id:
            matched = by_id[item]
        if matched is None:
            bid, _ = _resolve_body_or_geom(model, item, model_meta=model_meta)
            matched = by_end_bid.get(bid) or by_body_bid.get(bid)
        if matched is None:
            raise KeyError(f'Unable to resolve chain {item!r}; available chain_ids={sorted(by_id)}')
        cid = str(matched['chain_id'])
        if cid not in seen:
            seen.add(cid)
            resolved.append(matched)
    return resolved


def _resolve_preload_by_chain(
    chains: Sequence[Mapping[str, Any]],
    normal_preload_m: float | Mapping[str, float] | Sequence[float],
) -> dict[str, float]:
    """Normalize scalar, sequence, or mapping normal_preload_m into {chain_id: finite_float}."""
    if isinstance(normal_preload_m, (int, float, np.number)) and not isinstance(normal_preload_m, bool):
        val = float(normal_preload_m)
        if not math.isfinite(val):
            raise ValueError(f'normal_preload_m must be finite, got {normal_preload_m!r}')
        return {str(c['chain_id']): val for c in chains}
    if isinstance(normal_preload_m, Mapping):
        valid_keys = {str(c['chain_id']) for c in chains} | {str(c['endpoint_body_name']) for c in chains}
        unknown_keys = [k for k in normal_preload_m.keys() if str(k) not in valid_keys]
        if unknown_keys:
            raise KeyError(
                f'Unknown normal_preload_m keys {unknown_keys!r}; expected subset of {sorted(valid_keys)}'
            )
        out: dict[str, float] = {}
        for c in chains:
            cid = str(c['chain_id'])
            ename = str(c['endpoint_body_name'])
            if cid in normal_preload_m:
                raw = normal_preload_m[cid]
            elif ename in normal_preload_m:
                raw = normal_preload_m[ename]
            else:
                raw = 0.0
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f'Non-finite normal_preload_m for {cid!r}: {raw!r}')
            out[cid] = val
        return out
    seq = list(normal_preload_m)
    if len(seq) != len(chains):
        raise ValueError(
            f'normal_preload_m sequence length ({len(seq)}) must match resolved chains ({len(chains)})'
        )
    out = {}
    for c, raw in zip(chains, seq):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f'Non-finite normal_preload_m: {raw!r}')
        out[str(c['chain_id'])] = val
    return out


def _set_body_free_pose(model: mujoco.MjModel, data: mujoco.MjData, body_id: int, pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
    """If ``body_id`` owns a freejoint, write ``(pos, quat_wxyz)`` directly into ``data.qpos``."""
    if int(model.body_jntnum[body_id]) >= 1:
        jadr = int(model.body_jntadr[body_id])
        if int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qadr = int(model.jnt_qposadr[jadr])
            data.qpos[qadr:qadr + 3] = pos
            data.qpos[qadr + 3:qadr + 7] = quat_normalize_wxyz(quat_wxyz)


def _apply_kinematic_state(
    ctx: Any,
    d_tmp: mujoco.MjData,
    *,
    hand_order: Sequence[str],
    hand_mocap_ids: Sequence[int],
    hand_root_bids: Mapping[str, int],
    wrist_pos: np.ndarray,
    wrist_quat: np.ndarray,
    ctrl_vec: np.ndarray,
    act_to_qadr: Mapping[int, int],
    obj_bid: int | None = None,
    obj_pos: np.ndarray | None = None,
    obj_quat: np.ndarray | None = None,
) -> None:
    """Populate isolated MjData for deterministic FK + Jacobian evaluation."""
    for hi, side in enumerate(hand_order):
        p_w = np.asarray(wrist_pos[hi], dtype=np.float64)
        q_w = quat_normalize_wxyz(np.asarray(wrist_quat[hi], dtype=np.float64))
        if hi < len(hand_mocap_ids):
            mid = int(hand_mocap_ids[hi])
            if 0 <= mid < int(ctx.model.nmocap):
                d_tmp.mocap_pos[mid] = p_w
                d_tmp.mocap_quat[mid] = q_w
        rbid = hand_root_bids.get(str(side))
        if rbid is not None and rbid > 0:
            _set_body_free_pose(ctx.model, d_tmp, rbid, p_w, q_w)

    if int(ctx.model.nu) > 0 and ctrl_vec.size == int(ctx.model.nu):
        d_tmp.ctrl[:] = ctrl_vec
        for aid, qadr in act_to_qadr.items():
            d_tmp.qpos[qadr] = float(ctrl_vec[aid])

    if obj_bid is not None and obj_pos is not None and obj_quat is not None:
        _set_body_free_pose(ctx.model, d_tmp, int(obj_bid), obj_pos, obj_quat)

    mujoco.mj_kinematics(ctx.model, d_tmp)
    mujoco.mj_comPos(ctx.model, d_tmp)


def _build_actuator_qpos_map(model: mujoco.MjModel) -> dict[int, int]:
    """Map single-DOF joint-transmitted actuator_id -> qpos address."""
    trn_joint = int(mujoco.mjtTrn.mjTRN_JOINT)
    free_type = int(mujoco.mjtJoint.mjJNT_FREE)
    ball_type = int(mujoco.mjtJoint.mjJNT_BALL)
    out: dict[int, int] = {}
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) != trn_joint:
            continue
        jid = int(model.actuator_trnid[aid, 0])
        if jid < 0 or int(model.jnt_type[jid]) in (free_type, ball_type):
            continue
        out[aid] = int(model.jnt_qposadr[jid])
    return out


def compute_contact_lag(
    ctx: Any,
    kin: Any,
    row: Any = 'actual',
    t: float | None = None,
    *,
    t_range: Sequence[float] | None = None,
    times_s: Sequence[float] | None = None,
    side: str | None = None,
) -> dict[str, Any]:
    """Measure per-chain commanded-vs-actual joint lag (q_cmd - q_actual) and contact normal forces.

    Inspired by ``pyrua/codebox/touch.py:Lag``: a position-controlled chain pressing against
    a surface lags behind its commanded target, producing elastic restoring load. Reports raw
    measured lag and MuJoCo contact forces without arbitrary thresholds.
    """
    model = ctx.model
    if isinstance(row, str) and row.strip().lower() == 'ref':
        raise ValueError("contact_lag requires a simulated RolloutResult, Candidate, or live 'actual' state, not kinematic 'ref'")

    use_live_data = (row in (None, 'actual') and t is None and t_range is None and times_s is None)
    if use_live_data:
        q_times: list[float | None] = [None]
    elif times_s is not None:
        q_times = [float(x) for x in times_s]
    elif t_range is not None:
        if len(t_range) != 2:
            raise ValueError(f't_range must have length 2, got {t_range!r}')
        lo, hi = float(t_range[0]), float(t_range[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
            raise ValueError(f'Invalid t_range={t_range!r}')
        q_times = [lo, 0.5 * (lo + hi), hi] if hi > lo + 1e-9 else [lo]
    elif t is not None:
        q_times = [float(t)]
    elif isinstance(row, RolloutResult) and row.max_valid_time_s is not None:
        q_times = [float(row.max_valid_time_s)]
    else:
        q_times = [float(ctx.data.time)]

    if not q_times or any(x is not None and not math.isfinite(x) for x in q_times):
        raise ValueError(f'Non-finite query times: {q_times!r}')

    chains = [c for c in kin.chains if side is None or str(c['side']) == str(side)]
    if not chains:
        out_times = [round(float(ctx.data.time), 6)] if use_live_data else [round(float(x), 6) for x in q_times if x is not None]
        return {'schema': 'trajectory.contact_lag.v1', 'times_s': out_times, 'by_chain': {}, 'by_object': {}}

    from .candidate import _STATIC_ENV_OWNERS

    all_hand_bodies: set[int] = set()
    hand_sides: set[str] = set()
    for c in kin.chains:
        hand_sides.add(str(c['side']))
        for b in (c.get('body_ids') or ()):
            all_hand_bodies.add(int(b))
        rb = c.get('root_body_id')
        if rb is not None:
            all_hand_bodies.add(int(rb))
    static_owners = set(str(x) for x in ((getattr(ctx, '_static_meta', None) or {}).get('static_entities') or ())) | _STATIC_ENV_OWNERS

    def _is_dynamic_object_owner(body_id: int, owner_raw: str) -> str | None:
        if body_id in all_hand_bodies:
            return None
        o_clean = str(owner_raw or '').strip()
        if not o_clean or o_clean.startswith('hand:') or o_clean in hand_sides:
            return None
        ent = o_clean.removeprefix('object:')
        if not ent or ent in hand_sides or ent in static_owners or o_clean in static_owners:
            return None
        return ent

    chain_body_sets = {str(c['chain_id']): set(int(b) for b in (c.get('body_ids') or ())) for c in chains}
    per_chain_samples: dict[str, list[dict[str, Any]]] = {str(c['chain_id']): [] for c in chains}
    obj_force_samples: dict[str, list[float]] = {}
    obj_geom_ids_seen: dict[str, set[int]] = {}

    # Resolve fallback dense actuator targets ONLY for legacy RolloutResults missing both state_integration and state_ctrl.
    # Candidate rollouts and modern RolloutResults store synchronized ctrl inside mjSTATE_INTEGRATION / state_ctrl.
    fallback_dense_t: np.ndarray | None = None
    fallback_dense_ctrl: np.ndarray | None = None
    has_saved_ctrl = True
    if isinstance(row, RolloutResult):
        from ._state_query import _load_states_npz_cached, _load_step_series_cached, load_dense_for_ref
        ss = _load_step_series_cached(ctx, row.batch_ref, row.cid)
        has_int_or_ctrl = bool(
            isinstance(ss, Mapping)
            and (
                (isinstance(ss.get('state_ctrl'), np.ndarray) and ss['state_ctrl'].ndim == 2)
                or (isinstance(ss.get('state_integration'), np.ndarray) and ss['state_integration'].ndim == 2)
            )
        )
        if not has_int_or_ctrl:
            st = _load_states_npz_cached(ctx, row.batch_ref, row.cid)
            has_int_or_ctrl = bool(
                isinstance(st, Mapping)
                and (
                    (isinstance(st.get('state_ctrl'), np.ndarray) and st['state_ctrl'].ndim == 2)
                    or (isinstance(st.get('state_integration'), np.ndarray) and st['state_integration'].ndim == 2)
                )
            )
        has_saved_ctrl = has_int_or_ctrl
        if not has_saved_ctrl:
            dense_fb = load_dense_for_ref(ctx, row)
            if isinstance(dense_fb, Mapping) and isinstance(dense_fb.get('actuator_target'), np.ndarray):
                arr_c = np.asarray(dense_fb['actuator_target'], dtype=np.float64)
                arr_t = np.asarray(dense_fb.get('reference_time_s', ()), dtype=np.float64).reshape(-1)[:len(arr_c)]
                if len(arr_t) == len(arr_c) and len(arr_c) > 0:
                    fallback_dense_t, fallback_dense_ctrl = arr_t, arr_c

    recorded_times: list[float] = []
    for ts in q_times:
        d_tmp = ctx._resolve_data_for_ref(row, ts)
        cf = ctx.contact_frame(ref=row, t=ts)
        eff_t = float(d_tmp.time) if ts is None else float(ts)
        recorded_times.append(eff_t)
        contacts = cf.get('contacts') or ()
        if not has_saved_ctrl and fallback_dense_t is not None and fallback_dense_ctrl is not None:
            idx_fb = int(np.argmin(np.abs(fallback_dense_t - eff_t)))
            ctrl_vec = fallback_dense_ctrl[idx_fb]
        else:
            ctrl_vec = d_tmp.ctrl

        for c in chains:
            cid = str(c['chain_id'])
            jids = c.get('joint_ids') or ()
            jnames = c.get('joint_names') or ()
            aids = c.get('actuator_ids') or ()
            lag_by_joint: dict[str, float] = {}
            abs_lags: list[float] = []
            signed_lags: list[float] = []
            for jid, jname, aid in zip(jids, jnames, aids):
                aid_i = int(aid)
                if aid_i < 0 or aid_i >= int(model.nu) or aid_i >= len(ctrl_vec):
                    continue
                qadr = int(model.jnt_qposadr[int(jid)])
                lag_rad = float(ctrl_vec[aid_i] - d_tmp.qpos[qadr])
                lag_by_joint[str(jname)] = round(lag_rad, 6)
                abs_lags.append(abs(lag_rad))
                signed_lags.append(lag_rad)

            c_bodies = chain_body_sets[cid]
            fn_sum = 0.0
            ent_set: set[str] = set()
            for ct in contacts:
                ga = ct.get('geom_id_a')
                gb = ct.get('geom_id_b')
                if ga is None or gb is None:
                    continue
                b0 = int(model.geom_bodyid[int(ga)])
                b1 = int(model.geom_bodyid[int(gb)])
                o0 = str(ct.get('owner_a') or ct.get('body_a') or '')
                o1 = str(ct.get('owner_b') or ct.get('body_b') or '')
                if b0 in c_bodies and b1 not in c_bodies:
                    fn_sum += float(ct.get('normal_force_n') or 0.0)
                    if o1:
                        ent_set.add(o1.removeprefix('object:'))
                elif b1 in c_bodies and b0 not in c_bodies:
                    fn_sum += float(ct.get('normal_force_n') or 0.0)
                    if o0:
                        ent_set.add(o0.removeprefix('object:'))

            peak_signed = max(signed_lags, key=abs) if signed_lags else 0.0
            per_chain_samples[cid].append({
                'time_s': round(eff_t, 6),
                'max_abs_lag_rad': round(max(abs_lags), 6) if abs_lags else 0.0,
                'peak_signed_lag_rad': round(float(peak_signed), 6),
                'signed_lag_by_joint': lag_by_joint,
                'contact_normal_force_n': round(float(fn_sum), 4),
                'contact_entities': sorted(ent_set),
                'status': 'measured' if lag_by_joint else UNMEASURED,
            })

        # Accumulate total hand-object normal force per contacted dynamic object (excluding hand self-contact & static env).
        all_chain_bodies = set().union(*chain_body_sets.values()) if chain_body_sets else set()
        step_obj_fn: dict[str, float] = {}
        for ct in contacts:
            ga = ct.get('geom_id_a')
            gb = ct.get('geom_id_b')
            if ga is None or gb is None:
                continue
            b0 = int(model.geom_bodyid[int(ga)])
            b1 = int(model.geom_bodyid[int(gb)])
            o0 = str(ct.get('owner_a') or ct.get('body_a') or '')
            o1 = str(ct.get('owner_b') or ct.get('body_b') or '')
            fn_c = float(ct.get('normal_force_n') or 0.0)
            if fn_c <= 0.0:
                continue
            if b0 in all_chain_bodies:
                ent_k = _is_dynamic_object_owner(b1, o1)
                if ent_k is not None:
                    step_obj_fn[ent_k] = step_obj_fn.get(ent_k, 0.0) + fn_c
                    obj_geom_ids_seen.setdefault(ent_k, set()).add(int(gb))
            elif b1 in all_chain_bodies:
                ent_k = _is_dynamic_object_owner(b0, o0)
                if ent_k is not None:
                    step_obj_fn[ent_k] = step_obj_fn.get(ent_k, 0.0) + fn_c
                    obj_geom_ids_seen.setdefault(ent_k, set()).add(int(ga))
        for ent_k, fn_tot in step_obj_fn.items():
            obj_force_samples.setdefault(ent_k, []).append(fn_tot)

    from ._stability_diag import resolve_object_weight_n

    by_chain: dict[str, dict[str, Any]] = {}
    for c in chains:
        cid = str(c['chain_id'])
        samps = per_chain_samples[cid]
        measured_samps = [s for s in samps if s['status'] == 'measured']
        all_ents = sorted({e for s in samps for e in s['contact_entities']})
        forces = [float(s['contact_normal_force_n']) for s in samps]
        if measured_samps:
            max_abs = max(float(s['max_abs_lag_rad']) for s in measured_samps)
            peak_signed = max((float(s['peak_signed_lag_rad']) for s in measured_samps), key=abs)
            joint_names_all = sorted({jn for s in measured_samps for jn in s['signed_lag_by_joint'].keys()})
            osc_pp = 0.0
            if len(measured_samps) >= 2 and joint_names_all:
                for jn in joint_names_all:
                    vals = [float(s['signed_lag_by_joint'][jn]) for s in measured_samps if jn in s['signed_lag_by_joint']]
                    if len(vals) >= 2:
                        osc_pp = max(osc_pp, max(vals) - min(vals))
            status = 'measured'
        else:
            max_abs = 0.0
            peak_signed = 0.0
            osc_pp = 0.0
            status = UNMEASURED
        by_chain[cid] = {
            'chain_id': cid,
            'side': str(c['side']),
            'endpoint_body_name': str(c['endpoint_body_name']),
            'status': status,
            'max_abs_lag_rad': round(max_abs, 6),
            'peak_signed_lag_rad': round(peak_signed, 6),
            'lag_osc_pp_rad': round(osc_pp, 6),
            'peak_contact_normal_force_n': round(max(forces) if forces else 0.0, 4),
            'min_contact_normal_force_n': round(min(forces) if forces else 0.0, 4),
            'contact_entities': all_ents,
            'samples': samps,
        }

    by_object: dict[str, dict[str, Any]] = {}
    for ent_k in sorted(obj_force_samples.keys()):
        fvals = obj_force_samples[ent_k]
        pk_fn = max(fvals)
        mass_kg, weight_n = resolve_object_weight_n(
            model, ent_k, obj_geom_ids=obj_geom_ids_seen.get(ent_k), model_meta=getattr(ctx, '_static_meta', None)
        )
        by_object[ent_k] = {
            'body_mass_kg': round(mass_kg, 6) if mass_kg is not None else UNMEASURED,
            'peak_contact_normal_force_n': round(pk_fn, 4),
            'peak_force_to_weight_ratio': round(pk_fn / weight_n, 4) if (weight_n is not None and weight_n > 0.0) else UNMEASURED,
        }

    return {
        'schema': 'trajectory.contact_lag.v1',
        'times_s': [round(float(x), 6) for x in recorded_times],
        'by_chain': by_chain,
        'by_object': by_object,
    }


def solve_object_contact_comotion(
    ctx: Any,
    kin: Any,
    cand: Candidate | RolloutResult,
    obj_id: Any,
    chain_ids: Any,
    *,
    t_range: Sequence[float],
    anchor_t: float | None = None,
    normal_preload_m: float | Mapping[str, float] | Sequence[float] = 0.0,
    ramp_s: float = 0.05,
    move_wrist: bool = True,
    move_joints: bool = True,
    damping: float = _DLS_DEFAULT_DAMPING,
    max_joint_step_rad: float = _DLS_DEFAULT_MAX_JOINT_STEP_RAD,
    sample_dt_s: float | None = None,
    return_info: bool = False,
) -> Candidate | tuple[Candidate, dict[str, Any]]:
    """Co-move active hand chains (and optionally wrists) with ``obj_id``'s reference 6-DoF pose.

    At ``anchor_t``, computes each active chain's closest surface contact point and outward
    normal on ``obj_id`` in object-local coordinates, then transports those contact targets
    rigidly along ``obj_id``'s reference trajectory over ``t_range`` with explicit inward
    ``normal_preload_m`` along ``-obj_outward_normal``. Only the requested chains' actuators
    are updated; all non-requested (idle) chains remain bit-for-bit untouched.
    """
    if isinstance(cand, RolloutResult):
        cand = cand.as_candidate()
    if not isinstance(cand, Candidate):
        raise TypeError(f'cand must be Candidate or RolloutResult, got {type(cand).__name__}')
    if len(t_range) != 2:
        raise ValueError(f't_range must be a 2-element (t0, t1) sequence, got {t_range!r}')
    t0, t1 = float(t_range[0]), float(t_range[1])
    if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
        raise ValueError(f'Invalid t_range=({t0}, {t1}); require finite t1 > t0')
    r_s = float(ramp_s)
    if not math.isfinite(r_s) or r_s < 0.0:
        raise ValueError(f'ramp_s must be finite and >= 0, got {ramp_s!r}')
    lam = float(damping)
    max_step = float(max_joint_step_rad)
    if not (math.isfinite(lam) and lam > 0.0):
        raise ValueError(f'damping must be finite and > 0, got {damping!r}')
    if not (math.isfinite(max_step) and max_step > 0.0):
        raise ValueError(f'max_joint_step_rad must be finite and > 0, got {max_joint_step_rad!r}')
    if sample_dt_s is not None and (not math.isfinite(float(sample_dt_s)) or float(sample_dt_s) <= 0.0):
        raise ValueError(f'sample_dt_s must be finite and > 0, got {sample_dt_s!r}')

    dense = _copy_mutable_dense(cand.dense_commands)
    step_t = cand._command_times(dense)
    if step_t.size == 0:
        raise ValueError('Candidate has empty dense command trajectory')
    t_anc = float(t0 if anchor_t is None else anchor_t)
    if not math.isfinite(t_anc):
        raise ValueError(f'anchor_t must be finite, got {anchor_t!r}')
    if t_anc < float(step_t[0]) - 1e-6 or t_anc > float(step_t[-1]) + 1e-6:
        raise ValueError(
            f'anchor_t={t_anc:.4f}s outside candidate time range [{float(step_t[0]):.4f}, {float(step_t[-1]):.4f}]s'
        )

    chains = _resolve_requested_chains(ctx.model, kin.chains, chain_ids, model_meta=ctx._static_meta)
    preload_map = _resolve_preload_by_chain(chains, normal_preload_m)
    obj_track = resolve_object_reference_track(ctx, obj_id)
    obj_bid = int(obj_track['body_id'])

    pos_base = np.asarray(dense['wrist_position_world_m'], dtype=np.float64)
    quat_base = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64)
    ctrl_base = np.asarray(dense['actuator_target'], dtype=np.float64)
    n_steps, n_hands, _ = pos_base.shape
    nu = ctrl_base.shape[1]
    hand_order = list(dense.get('hand_order') or ctx._default_hand_names())
    if len(hand_order) != n_hands:
        raise ValueError(f'hand_order length ({len(hand_order)}) != wrist array hands ({n_hands})')
    hand_mocap_ids = ctx._hand_mocap_ids(hand_order)

    hand_root_bids: dict[str, int] = {}
    for h_meta in (ctx._static_meta.get('hands') or ()):
        if isinstance(h_meta, Mapping) and h_meta.get('side') is not None and h_meta.get('body_id') is not None:
            hand_root_bids[str(h_meta['side'])] = int(h_meta['body_id'])
    for c in chains:
        hand_root_bids.setdefault(str(c['side']), int(c['root_body_id']))

    active_sides = sorted({str(c['side']) for c in chains if str(c['side']) in hand_order})
    side_to_slot = {s: hand_order.index(s) for s in active_sides}
    act_to_qadr = _build_actuator_qpos_map(ctx.model)

    # Knot grid: native reference video knots inside (t0, t1) + exact {t0, t1, anchor_t} (or explicit sample_dt_s).
    if sample_dt_s is not None:
        n_samp = max(2, int(math.ceil((t1 - t0) / float(sample_dt_s))) + 1)
        knot_t = np.unique(np.concatenate([np.linspace(t0, t1, n_samp, dtype=np.float64), [t_anc]]))
    else:
        obj_rt = obj_track['times_s']
        inner = obj_rt[(obj_rt > t0 + 1e-9) & (obj_rt < t1 - 1e-9)]
        knot_t = np.unique(np.concatenate([[t0, t1, t_anc], inner]))
        if knot_t.size < 2:
            knot_t = np.array([t0, t1], dtype=np.float64)
    anchor_k = int(np.argmin(np.abs(knot_t - t_anc)))

    # Interpolate base candidate commands and reference object poses onto knot_t.
    n_knots = int(knot_t.size)
    pos_knot_base = np.zeros((n_knots, n_hands, 3), dtype=np.float64)
    quat_knot_base = np.zeros((n_knots, n_hands, 4), dtype=np.float64)
    for hi in range(n_hands):
        pos_knot_base[:, hi, :], quat_knot_base[:, hi, :] = _interp_pose_track(
            step_t, pos_base[:, hi, :], quat_base[:, hi, :], knot_t
        )
    ctrl_knot_base = np.zeros((n_knots, nu), dtype=np.float64)
    clamped_kt = np.clip(knot_t, step_t[0], step_t[-1])
    for ai in range(nu):
        ctrl_knot_base[:, ai] = np.interp(clamped_kt, step_t, ctrl_base[:, ai])

    obj_pos_knot, obj_quat_knot = _interp_pose_track(
        obj_track['times_s'], obj_track['pos_world_m'], obj_track['quat_wxyz'], knot_t
    )

    # Set isolated MjData at anchor_t to capture exact object-local contact anchors & wrist offset.
    d_tmp = mujoco.MjData(ctx.model)
    ctx._apply_flat_state(d_tmp, ctx._initial_state)
    _apply_kinematic_state(
        ctx,
        d_tmp,
        hand_order=hand_order,
        hand_mocap_ids=hand_mocap_ids,
        hand_root_bids=hand_root_bids,
        wrist_pos=pos_knot_base[anchor_k],
        wrist_quat=quat_knot_base[anchor_k],
        ctrl_vec=ctrl_knot_base[anchor_k],
        act_to_qadr=act_to_qadr,
        obj_bid=obj_bid,
        obj_pos=obj_pos_knot[anchor_k],
        obj_quat=obj_quat_knot[anchor_k],
    )

    R_obj0 = quat_wxyz_to_mat3(obj_quat_knot[anchor_k])
    p_obj0 = obj_pos_knot[anchor_k]
    # Guard against non-freejoint articulated bodies that cannot be rigidly positioned via _set_body_free_pose
    # (tolerance matches core/sim/model.py:395 scene_object_initial_pose_mismatch atol=1e-4).
    actual_obj_pos = np.asarray(d_tmp.xpos[obj_bid], dtype=np.float64)
    actual_obj_mat = np.asarray(d_tmp.xmat[obj_bid], dtype=np.float64).reshape(3, 3)
    if (
        float(np.linalg.norm(actual_obj_pos - p_obj0)) > 1e-4
        or float(np.max(np.abs(actual_obj_mat - R_obj0))) > 1e-4
    ):
        raise ValueError(
            f'Object {obj_id!r} (body_id={obj_bid}) could not be rigidly placed at anchor_t={t_anc:.4f}s '
            '(follow_object_contacts requires a freejoint rigid body or stationary body matching its reference pose)'
        )
    al_list = kin.surface_alignment(
        ctx.model, d_tmp, [int(c['endpoint_body_id']) for c in chains], obj_bid
    )

    chain_specs: list[dict[str, Any]] = []
    active_aids_set: set[int] = set()
    for c, al in zip(chains, al_list):
        if al.get('status') != 'measured':
            raise ValueError(f"surface_alignment unmeasured for chain {c['chain_id']!r} against {obj_id!r}")
        l_bid = int(c['endpoint_body_id'])
        p_obj_w = np.asarray(al['point_obj_world_m'], dtype=np.float64)
        n_obj_w = _unit_vec(np.asarray(al['obj_outward_normal_world'], dtype=np.float64))
        p_link_w = np.asarray(al['point_link_world_m'], dtype=np.float64)
        p_link0 = np.asarray(d_tmp.xpos[l_bid], dtype=np.float64).copy()
        R_link0 = np.asarray(d_tmp.xmat[l_bid], dtype=np.float64).reshape(3, 3).copy()

        act_pairs: list[tuple[int, int, int, float, float]] = []
        for jid, aid, lo, hi in zip(c['joint_ids'], c['actuator_ids'], c['lower'], c['upper']):
            aid_i = int(aid)
            if 0 <= aid_i < nu:
                jid_i = int(jid)
                dof_i = int(ctx.model.jnt_dofadr[jid_i])
                qadr_i = int(ctx.model.jnt_qposadr[jid_i])
                act_pairs.append((aid_i, qadr_i, dof_i, float(lo), float(hi)))
                active_aids_set.add(aid_i)
        if not act_pairs and move_joints:
            raise ValueError(f"Chain {c['chain_id']!r} has no actuated joints")

        chain_specs.append({
            'chain_id': str(c['chain_id']),
            'side': str(c['side']),
            'endpoint_body_id': l_bid,
            'p_obj_loc': R_obj0.T @ (p_obj_w - p_obj0),
            'n_obj_loc': R_obj0.T @ n_obj_w,
            'p_link_loc': R_link0.T @ (p_link_w - p_link0),
            'preload_m': float(preload_map[str(c['chain_id'])]),
            'act_pairs': act_pairs,
        })

    wrist_rel_by_slot: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for side, slot in side_to_slot.items():
        R_w0 = quat_wxyz_to_mat3(quat_knot_base[anchor_k, slot])
        p_w0 = pos_knot_base[anchor_k, slot]
        wrist_rel_by_slot[slot] = (R_obj0.T @ (p_w0 - p_obj0), R_obj0.T @ R_w0)

    # Solve along knot_t outward from anchor_k (anchor -> forward, anchor -> backward) for smooth warm-start.
    pos_knot_sol = pos_knot_base.copy()
    quat_knot_sol = quat_knot_base.copy()
    ctrl_knot_sol = ctrl_knot_base.copy()
    jacp = np.zeros((3, int(ctx.model.nv)), dtype=np.float64)
    residuals_m: list[float] = []

    forward_order = list(range(anchor_k, n_knots))
    backward_order = list(range(anchor_k - 1, -1, -1))
    solve_sequences = [forward_order, backward_order]

    for seq in solve_sequences:
        prev_ctrl: np.ndarray | None = ctrl_knot_sol[anchor_k].copy() if seq is backward_order else None
        for k in seq:
            p_obj_k = obj_pos_knot[k]
            q_obj_k = obj_quat_knot[k]
            R_obj_k = quat_wxyz_to_mat3(q_obj_k)

            if move_wrist:
                for slot, (p_rel, R_rel) in wrist_rel_by_slot.items():
                    pos_knot_sol[k, slot] = p_obj_k + R_obj_k @ p_rel
                    q_co = mat3_to_quat_wxyz(R_obj_k @ R_rel)
                    if float(np.dot(q_co, quat_knot_base[k, slot])) < 0.0:
                        q_co = -q_co
                    quat_knot_sol[k, slot] = q_co

            ctrl_k = ctrl_knot_base[k].copy()
            if move_joints and prev_ctrl is not None:
                for aid in active_aids_set:
                    ctrl_k[aid] = prev_ctrl[aid]

            _apply_kinematic_state(
                ctx,
                d_tmp,
                hand_order=hand_order,
                hand_mocap_ids=hand_mocap_ids,
                hand_root_bids=hand_root_bids,
                wrist_pos=pos_knot_sol[k],
                wrist_quat=quat_knot_sol[k],
                ctrl_vec=ctrl_k,
                act_to_qadr=act_to_qadr,
                obj_bid=obj_bid,
                obj_pos=p_obj_k,
                obj_quat=q_obj_k,
            )

            if move_joints:
                for spec in chain_specs:
                    pairs = spec['act_pairs']
                    aids_c = [p[0] for p in pairs]
                    qadrs_c = [p[1] for p in pairs]
                    dofs_c = [p[2] for p in pairs]
                    lo_c = np.array([p[3] for p in pairs], dtype=np.float64)
                    hi_c = np.array([p[4] for p in pairs], dtype=np.float64)
                    q_c = np.clip(np.array([ctrl_k[a] for a in aids_c], dtype=np.float64), lo_c, hi_c)
                    for qi, qadr in enumerate(qadrs_c):
                        d_tmp.qpos[qadr] = float(q_c[qi])

                    p_tgt_w = p_obj_k + R_obj_k @ (spec['p_obj_loc'] - spec['preload_m'] * spec['n_obj_loc'])
                    l_bid = spec['endpoint_body_id']
                    p_link_loc = spec['p_link_loc']
                    eye_m = (lam * lam) * np.eye(len(aids_c), dtype=np.float64)

                    res_norm = 0.0
                    for _ in range(_PRESS_IK_MAX_ITERS):
                        mujoco.mj_kinematics(ctx.model, d_tmp)
                        mujoco.mj_comPos(ctx.model, d_tmp)
                        p_cur_w = np.asarray(d_tmp.xpos[l_bid], dtype=np.float64) + (
                            np.asarray(d_tmp.xmat[l_bid], dtype=np.float64).reshape(3, 3) @ p_link_loc
                        )
                        err = p_tgt_w - p_cur_w
                        res_norm = float(np.linalg.norm(err))
                        if res_norm <= _PRESS_IK_CONVERGE_TOL_M:
                            break
                        jacp.fill(0.0)
                        mujoco.mj_jac(ctx.model, d_tmp, jacp, None, p_cur_w, l_bid)
                        J_sub = jacp[:, dofs_c]
                        dq = np.linalg.solve(J_sub.T @ J_sub + eye_m, J_sub.T @ err)
                        dq = np.clip(dq, -max_step, max_step)
                        q_next = np.clip(q_c + dq, lo_c, hi_c)
                        if float(np.max(np.abs(q_next - q_c))) < 1e-7:
                            q_c = q_next
                            break
                        q_c = q_next
                        for qi, qadr in enumerate(qadrs_c):
                            d_tmp.qpos[qadr] = float(q_c[qi])

                    mujoco.mj_kinematics(ctx.model, d_tmp)
                    mujoco.mj_comPos(ctx.model, d_tmp)
                    p_fin_w = np.asarray(d_tmp.xpos[l_bid], dtype=np.float64) + (
                        np.asarray(d_tmp.xmat[l_bid], dtype=np.float64).reshape(3, 3) @ p_link_loc
                    )
                    residuals_m.append(float(np.linalg.norm(p_tgt_w - p_fin_w)))
                    for qi, aid in enumerate(aids_c):
                        ctrl_k[aid] = float(q_c[qi])

            ctrl_knot_sol[k] = ctrl_k
            prev_ctrl = ctrl_k.copy()

    # Interpolate knot solution onto candidate's dense step grid and blend smoothly over t_range.
    w = _window_ramp_weights(step_t, (t0, t1), r_s)
    pos_out = pos_base.copy()
    quat_out = quat_base.copy()
    ctrl_out = ctrl_base.copy()

    if move_wrist:
        for slot in side_to_slot.values():
            p_interp, q_interp = _interp_pose_track(knot_t, pos_knot_sol[:, slot, :], quat_knot_sol[:, slot, :], step_t)
            pos_out[:, slot, :] = (1.0 - w[:, None]) * pos_base[:, slot, :] + w[:, None] * p_interp
            q_base_n = quat_normalize_wxyz(quat_base[:, slot, :])
            dots = np.sum(q_base_n * q_interp, axis=-1)
            q_aligned = np.where(dots[:, None] < 0.0, -q_interp, q_interp)
            quat_out[:, slot, :] = quat_hemisphere_align(quat_slerp_wxyz(q_base_n, q_aligned, w))

    active_aids_sorted = sorted(active_aids_set)
    if move_joints and active_aids_sorted:
        lo_all = np.full((nu,), -math.inf, dtype=np.float64)
        hi_all = np.full((nu,), math.inf, dtype=np.float64)
        for spec in chain_specs:
            for aid, _, _, lo_v, hi_v in spec['act_pairs']:
                lo_all[aid] = max(lo_all[aid], lo_v)
                hi_all[aid] = min(hi_all[aid], hi_v)
        step_t_clamped = np.clip(step_t, knot_t[0], knot_t[-1])
        for aid in active_aids_sorted:
            c_interp = np.interp(step_t_clamped, knot_t, ctrl_knot_sol[:, aid])
            blended = (1.0 - w) * ctrl_base[:, aid] + w * c_interp
            ctrl_out[:, aid] = _clip_f4_safe_1d(blended, float(lo_all[aid]), float(hi_all[aid]))

    dense['wrist_position_world_m'] = pos_out.astype('<f4')
    dense['wrist_quaternion_wxyz'] = quat_out.astype('<f4')
    dense['actuator_target'] = ctrl_out.astype('<f4')
    rec = dict(
        op='follow_object_contacts',
        obj_id=str(obj_track['entity_id']),
        chain_ids=[spec['chain_id'] for spec in chain_specs],
        t_range=[round(t0, 6), round(t1, 6)],
        anchor_t=round(t_anc, 6),
        normal_preload_m={k: round(float(v), 6) for k, v in preload_map.items()},
        ramp_s=round(r_s, 6),
        move_wrist=bool(move_wrist),
        move_joints=bool(move_joints),
    )
    cand_out = cand.with_dense(dense, edit_record=rec)
    if not return_info:
        return cand_out
    info = {
        'obj_entity_id': obj_track['entity_id'],
        'obj_body_id': obj_bid,
        'anchor_t': round(t_anc, 6),
        't_range': [round(t0, 6), round(t1, 6)],
        'n_knots': n_knots,
        'active_chain_ids': [spec['chain_id'] for spec in chain_specs],
        'active_actuator_ids': active_aids_sorted,
        'wrist_moved_sides': active_sides if move_wrist else [],
        'idle_chains_untouched': True,
        'max_residual_m': round(max(residuals_m), 6) if residuals_m else 0.0,
        'mean_residual_m': round(float(np.mean(residuals_m)), 6) if residuals_m else 0.0,
    }
    return cand_out, info


__all__ = [
    'compute_contact_lag',
    'resolve_object_reference_track',
    'solve_object_contact_comotion',
]
