"""Internal state simulation/replay, body-local contact queries, and history interpolation."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .candidate import Candidate, RolloutResult
from .kinematics_math import quat_angle_diff_rad, quat_hemisphere_align, quat_slerp_wxyz
from .native_eval import load_candidate_controls, resolve_candidate_dir_strict
from .telemetry import HandReferenceTrack, load_step_series, sample_hand_reference_track

_MAX_SIM_CACHE = 16
_MAX_REF_IO_CACHE = 16


def load_dense_for_ref(ctx: Any, ref: Candidate | RolloutResult) -> Mapping[str, Any] | None:
    if ref.dense_commands is not None:
        return ref.dense_commands
    if isinstance(ref, RolloutResult) and ref.batch_ref:
        cdir = resolve_candidate_dir_strict(ctx._batch_root, ref.batch_ref, ref.cid, require_registered=True)
        for leaf_name in ('CONTROLS.npz', 'OBSERVATION.json'):
            lp = cdir / leaf_name
            if lp.is_symlink():
                raise PermissionError(f'Symlink forbidden for {leaf_name}: {lp}')
        cache_key = (str(ref.batch_ref), str(ref.cid))
        dense_cache = getattr(ctx, '_dense_cache', None)
        if dense_cache is not None and cache_key in dense_cache:
            dense_cache.move_to_end(cache_key)
            return dense_cache[cache_key]
        try:
            loaded = load_candidate_controls(ref.batch_ref, ref.cid, batch_root=ctx._batch_root)
            dense_cmds = loaded.get('dense_commands')
        except PermissionError:
            raise
        except Exception:
            return None
        if dense_cache is not None and isinstance(dense_cmds, Mapping):
            dense_cache[cache_key] = dense_cmds
            while len(dense_cache) > _MAX_REF_IO_CACHE:
                dense_cache.popitem(last=False)
        return dense_cmds
    return None


def _load_step_series_cached(ctx: Any, batch_ref: str | None, cid: str | None) -> Mapping[str, Any] | None:
    bref = str(batch_ref or '')
    cid_s = str(cid or '')
    if not bref or not cid_s:
        return None
    cdir = resolve_candidate_dir_strict(ctx._batch_root, bref, cid_s, require_registered=True)
    meta_p = cdir / 'STEP_SERIES_META.json'
    npz_p = cdir / 'STEP_SERIES.npz'
    if meta_p.is_symlink():
        raise PermissionError(f'Symlink forbidden for STEP_SERIES_META.json: {meta_p}')
    if npz_p.is_symlink():
        raise PermissionError(f'Symlink forbidden for STEP_SERIES.npz: {npz_p}')
    cache_key = (bref, cid_s)
    ss_cache = getattr(ctx, '_step_series_cache', None)
    if ss_cache is not None and cache_key in ss_cache:
        ss_cache.move_to_end(cache_key)
        return ss_cache[cache_key]
    if not meta_p.is_file() or not npz_p.is_file():
        return None
    ss = load_step_series(cdir)
    if ss_cache is not None and isinstance(ss, Mapping):
        ss_cache[cache_key] = ss
        while len(ss_cache) > _MAX_REF_IO_CACHE:
            ss_cache.popitem(last=False)
    return ss


def simulate_dense_states_cached(ctx: Any, cache_key: str, dense: Mapping[str, Any]) -> dict[str, Any]:
    if cache_key in ctx._sim_cache:
        ctx._sim_cache.move_to_end(cache_key)
        return ctx._sim_cache[cache_key]

    pos = np.asarray(dense.get('wrist_position_world_m'), dtype=np.float64)
    quat = np.asarray(dense.get('wrist_quaternion_wxyz'), dtype=np.float64)
    ctrl = np.asarray(dense.get('actuator_target'), dtype=np.float64)
    T_ctrl = len(ctrl) if ctrl.ndim == 2 else (len(pos) if pos.ndim == 3 else 0)
    ref_t = np.asarray(dense.get('reference_time_s', ()), dtype=np.float64).reshape(-1)
    act_t = np.asarray(dense.get('actual_time_s', ref_t), dtype=np.float64).reshape(-1)
    hand_order = list(dense.get('hand_order') or ctx._default_hand_names())
    mocap_ids = ctx._hand_mocap_ids(hand_order)

    int_sz = int(mujoco.mj_stateSize(ctx.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    d_sim = mujoco.MjData(ctx.model)
    ctx._apply_flat_state(d_sim, ctx._initial_state)
    mujoco.mj_forward(ctx.model, d_sim)

    n_states = T_ctrl + 1
    states = np.empty((n_states, int_sz), dtype=np.float64)
    mujoco.mj_getState(ctx.model, d_sim, states[0], mujoco.mjtState.mjSTATE_INTEGRATION)
    times_out = np.empty((n_states,), dtype=np.float64)
    times_out[0] = float(ref_t[0]) if len(ref_t) > 0 else float(d_sim.time)

    nu = int(ctx.model.nu)
    aids_b = getattr(getattr(ctx._scene, 'b', None), 'aids', None)
    for k in range(T_ctrl):
        if pos.ndim == 3 and k < len(pos):
            for mi, mid in enumerate(mocap_ids):
                if mi < pos.shape[1] and 0 <= mid < int(ctx.model.nmocap):
                    d_sim.mocap_pos[mid] = pos[k, mi]
        if quat.ndim == 3 and k < len(quat):
            for mi, mid in enumerate(mocap_ids):
                if mi < quat.shape[1] and 0 <= mid < int(ctx.model.nmocap):
                    d_sim.mocap_quat[mid] = quat[k, mi]
        if ctrl.ndim == 2 and k < len(ctrl) and nu > 0:
            if ctrl.shape[1] == nu:
                d_sim.ctrl[:] = ctrl[k]
            elif aids_b is not None and ctrl.shape[1] == len(aids_b):
                d_sim.ctrl[np.asarray(aids_b, dtype=int)] = ctrl[k]
        mujoco.mj_step(ctx.model, d_sim)
        mujoco.mj_getState(ctx.model, d_sim, states[k + 1], mujoco.mjtState.mjSTATE_INTEGRATION)
        times_out[k + 1] = float(ref_t[k + 1]) if (k + 1) < len(ref_t) else (
            float(act_t[k + 1]) if (k + 1) < len(act_t) else float(d_sim.time)
        )

    entry = dict(states=states, reference_times_s=times_out)
    ctx._sim_cache[cache_key] = entry
    while len(ctx._sim_cache) > _MAX_SIM_CACHE:
        ctx._sim_cache.popitem(last=False)
    return entry


def apply_step_series_at(ctx: Any, d_tmp: mujoco.MjData, ref: RolloutResult, idx: int) -> None:
    ss = _load_step_series_cached(ctx, ref.batch_ref, ref.cid)
    if ss is None:
        return
    objs = ss.get('objects_poses') or {}
    for eid, od in objs.items():
        bid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, str(eid))
        if bid < 0:
            continue
        jadr = int(ctx.model.body_jntadr[bid])
        if int(ctx.model.body_jntnum[bid]) == 1 and int(ctx.model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qadr = int(ctx.model.jnt_qposadr[jadr])
            p_arr = od.get('actual_pos_m')
            q_arr = od.get('actual_quat_wxyz')
            if isinstance(p_arr, np.ndarray) and idx < len(p_arr) and np.all(np.isfinite(p_arr[idx])):
                d_tmp.qpos[qadr:qadr + 3] = p_arr[idx]
            if isinstance(q_arr, np.ndarray) and idx < len(q_arr) and np.all(np.isfinite(q_arr[idx])):
                d_tmp.qpos[qadr + 3:qadr + 7] = q_arr[idx]
    wk = ss.get('wrist_kinematics_steps') or {}
    b_hands = getattr(getattr(ctx._scene, 'b', None), 'hands', None)
    if isinstance(b_hands, (list, tuple)):
        for bh in b_hands:
            if not isinstance(bh, Mapping):
                continue
            hkin = wk.get(str(bh.get('side')))
            if not isinstance(hkin, Mapping):
                continue
            jq = hkin.get('joint_qpos')
            qadr = bh.get('qadr')
            if isinstance(jq, np.ndarray) and idx < len(jq) and qadr is not None and len(qadr) == jq.shape[1]:
                d_tmp.qpos[np.asarray(qadr, dtype=int)] = jq[idx]


def _load_states_npz_cached(ctx: Any, batch_ref: str | None, cid: str | None) -> Mapping[str, Any] | None:
    bref = str(batch_ref or '')
    cid_s = str(cid or '')
    if not bref or not cid_s:
        return None
    cdir = resolve_candidate_dir_strict(ctx._batch_root, bref, cid_s, require_registered=True)
    states_path = cdir / 'STATES.npz'
    if states_path.is_symlink():
        raise PermissionError(f'Symlink forbidden for STATES.npz: {states_path}')
    if not states_path.is_file():
        return None
    with np.load(states_path, allow_pickle=False) as z:
        return {k: np.array(z[k], copy=True) for k in z.files}


def _resolve_idx_for_rollout(rt: np.ndarray, n_states: int, t: float | None, native_step: int | None, start_step: int) -> int:
    if native_step is not None:
        raw_ns = int(native_step)
        idx = (raw_ns - int(start_step)) if (int(start_step) > 0 and raw_ns >= int(start_step)) else raw_ns
    elif t is not None and len(rt) > 0:
        idx = int(np.argmin(np.abs(rt - float(t))))
    else:
        idx = 0
    return max(0, min(max(0, int(n_states) - 1), idx))


def resolve_data_for_ref(ctx: Any, ref: Any, t: float | None, *, native_step: int | None = None) -> mujoco.MjData:
    from ._primitives import unwrap_candidate
    ref = unwrap_candidate(ref)
    if isinstance(ref, Mapping):
        d_tmp = mujoco.MjData(ctx.model)
        if ref.get('integration_state') is not None:
            ctx._apply_flat_state(d_tmp, ref['integration_state'])
        else:
            if ref.get('qpos') is not None:
                d_tmp.qpos[:] = np.asarray(ref['qpos'], dtype=np.float64)
            if ref.get('qvel') is not None:
                d_tmp.qvel[:] = np.asarray(ref['qvel'], dtype=np.float64)
            if ref.get('ctrl') is not None and int(ctx.model.nu) > 0:
                d_tmp.ctrl[:] = np.asarray(ref['ctrl'], dtype=np.float64)
            if t is not None:
                d_tmp.time = float(t)
        mujoco.mj_forward(ctx.model, d_tmp)
        return d_tmp

    if ref in (None, 'actual') and t is None and native_step is None:
        return getattr(ctx, '_data', ctx.data)

    d_tmp = mujoco.MjData(ctx.model)
    ctx._apply_flat_state(d_tmp, ctx._initial_state)

    if isinstance(ref, RolloutResult):
        ss = _load_step_series_cached(ctx, ref.batch_ref, ref.cid)
        si = ss.get('state_integration') if isinstance(ss, Mapping) else None
        sc = ss.get('state_ctrl') if isinstance(ss, Mapping) else None
        rt = np.asarray(ss.get('reference_times_s', ()), dtype=np.float64).reshape(-1) if isinstance(ss, Mapping) else np.zeros((0,), dtype=np.float64)
        start_step = int(ss.get('start_step', 0)) if isinstance(ss, Mapping) else 0

        if not (isinstance(si, np.ndarray) and si.ndim == 2 and len(si) > 0):
            st_doc = _load_states_npz_cached(ctx, ref.batch_ref, ref.cid)
            if isinstance(st_doc, Mapping) and isinstance(st_doc.get('state_integration'), np.ndarray):
                si = st_doc['state_integration']
                sc = st_doc.get('state_ctrl')
                if rt.size == 0 and st_doc.get('reference_times_s') is not None:
                    rt = np.asarray(st_doc['reference_times_s'], dtype=np.float64).reshape(-1)

        if isinstance(si, np.ndarray) and si.ndim == 2 and len(si) > 0:
            int_sz = int(mujoco.mj_stateSize(ctx.model, mujoco.mjtState.mjSTATE_INTEGRATION))
            if si.shape[1] == int_sz:
                idx = _resolve_idx_for_rollout(rt, len(si), t, native_step, start_step)
                mujoco.mj_resetData(ctx.model, d_tmp)
                ctx._apply_flat_state(d_tmp, si[idx])
                if isinstance(sc, np.ndarray) and sc.ndim == 2 and idx < len(sc) and int(ctx.model.nu) > 0:
                    if sc.shape[1] == int(ctx.model.nu):
                        d_tmp.ctrl[:] = sc[idx]
                mujoco.mj_forward(ctx.model, d_tmp)
                return d_tmp

        dense = load_dense_for_ref(ctx, ref)
        if isinstance(dense, Mapping) and (dense.get('actuator_target') is not None or dense.get('wrist_position_world_m') is not None):
            h = hashlib.sha256(ctx._start_state_digest.encode('utf-8'))
            for k in ('reference_time_s', 'wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target'):
                arr = dense.get(k)
                if isinstance(arr, np.ndarray):
                    h.update(np.ascontiguousarray(arr).tobytes())
            cache_key = h.hexdigest()
            sim_rec = simulate_dense_states_cached(ctx, cache_key, dense)
            rt_sim = sim_rec['reference_times_s']
            states = sim_rec['states']
            idx = int(native_step) if native_step is not None else (int(np.argmin(np.abs(rt_sim - float(t)))) if t is not None else 0)
            idx = max(0, min(len(states) - 1, idx))
            ctx._apply_flat_state(d_tmp, states[idx])
        elif ss is not None:
            idx = _resolve_idx_for_rollout(rt, len(rt), t, native_step, start_step)
            apply_step_series_at(ctx, d_tmp, ref, idx)
            if idx < len(rt):
                d_tmp.time = float(rt[idx])
    elif isinstance(ref, Candidate):
        dense = load_dense_for_ref(ctx, ref)
        if isinstance(dense, Mapping) and (dense.get('actuator_target') is not None or dense.get('wrist_position_world_m') is not None):
            h = hashlib.sha256(ctx._start_state_digest.encode('utf-8'))
            for k in ('reference_time_s', 'wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target'):
                arr = dense.get(k)
                if isinstance(arr, np.ndarray):
                    h.update(np.ascontiguousarray(arr).tobytes())
            cache_key = h.hexdigest()
            sim_rec = simulate_dense_states_cached(ctx, cache_key, dense)
            rt_sim = sim_rec['reference_times_s']
            states = sim_rec['states']
            idx = int(native_step) if native_step is not None else (int(np.argmin(np.abs(rt_sim - float(t)))) if t is not None else 0)
            idx = max(0, min(len(states) - 1, idx))
            ctx._apply_flat_state(d_tmp, states[idx])
    elif str(ref) == 'ref' and t is not None:
        q_t = float(t)
        hand_names = ctx._default_hand_names()
        mocap_ids = ctx._hand_mocap_ids(hand_names)
        b_hands = getattr(getattr(ctx._scene, 'b', None), 'hands', None)
        for mi, hname in enumerate(hand_names):
            raw_trk = ctx._ref_tracks.get(hname)
            trk = sample_hand_reference_track(raw_trk, hname, [q_t]) if raw_trk is not None else (
                sample_hand_reference_track(ctx._scene, hname, [q_t]) if ctx._scene is not None else None
            )
            if trk is not None:
                mid = mocap_ids[mi] if mi < len(mocap_ids) else mi
                if 0 <= mid < int(ctx.model.nmocap):
                    d_tmp.mocap_pos[mid] = trk.pos_world_m[0]
                    d_tmp.mocap_quat[mid] = trk.quat_wxyz[0]
                if trk.joints_rad is not None and isinstance(b_hands, (list, tuple)):
                    for bh in b_hands:
                        if isinstance(bh, Mapping) and str(bh.get('side')) == hname and bh.get('qadr') is not None:
                            qadr = np.asarray(bh['qadr'], dtype=int)
                            if len(qadr) == trk.joints_rad.shape[1]:
                                d_tmp.qpos[qadr] = trk.joints_rad[0]
        d_tmp.time = q_t
    elif str(ref) == 'start':
        pass
    elif t is not None:
        cand_base = ctx.base()
        return resolve_data_for_ref(ctx, cand_base, t, native_step=native_step)
    mujoco.mj_forward(ctx.model, d_tmp)
    return d_tmp


def resolve_contact_frame_transform(ctx: Any, d_work: mujoco.MjData, frame: str) -> tuple[np.ndarray, np.ndarray]:
    f_str = str(frame or 'world').strip()
    if f_str.lower() == 'world':
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    bid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, f_str)
    if bid < 0 and f_str.startswith('hand:'):
        side = f_str.removeprefix('hand:')
        b_hands = getattr(getattr(ctx._scene, 'b', None), 'hands', None)
        if isinstance(b_hands, (list, tuple)):
            for bh in b_hands:
                if isinstance(bh, Mapping) and str(bh.get('side')) == side and 'body_id' in bh:
                    bid = int(bh['body_id'])
                    break
    if bid < 0:
        raise ValueError(f'Unknown contact_frame frame {frame!r}')
    return (
        np.asarray(d_work.xpos[bid], dtype=np.float64).reshape(3),
        np.asarray(d_work.xmat[bid], dtype=np.float64).reshape(3, 3),
    )


def _resolve_reference_time_for_ref(
    ctx: Any,
    ref: Any,
    t: float | None,
    *,
    native_step: int | None,
    actual_time_s: float,
) -> float:
    """Resolve the authoritative reference_time_s corresponding to ``resolve_data_for_ref``."""
    from ._primitives import unwrap_candidate
    ref = unwrap_candidate(ref)
    if isinstance(ref, Mapping):
        for k in ('reference_time_s', 'ref_time_s'):
            raw = ref.get(k)
            if raw is not None and not isinstance(raw, bool):
                try:
                    fv = float(raw)
                    if math.isfinite(fv):
                        return fv
                except (TypeError, ValueError):
                    pass
        if t is not None and math.isfinite(float(t)):
            return float(t)
        return float(actual_time_s)

    if isinstance(ref, RolloutResult):
        ss = _load_step_series_cached(ctx, ref.batch_ref, ref.cid)
        rt = np.asarray(ss.get('reference_times_s', ()), dtype=np.float64).reshape(-1) if isinstance(ss, Mapping) else np.zeros((0,), dtype=np.float64)
        start_step = int(ss.get('start_step', 0)) if isinstance(ss, Mapping) else 0
        if rt.size == 0:
            st_doc = _load_states_npz_cached(ctx, ref.batch_ref, ref.cid)
            if isinstance(st_doc, Mapping) and st_doc.get('reference_times_s') is not None:
                rt = np.asarray(st_doc['reference_times_s'], dtype=np.float64).reshape(-1)
        if rt.size > 0:
            idx = _resolve_idx_for_rollout(rt, len(rt), t, native_step, start_step)
            if 0 <= idx < len(rt) and math.isfinite(float(rt[idx])):
                return float(rt[idx])
        dense = load_dense_for_ref(ctx, ref)
        if isinstance(dense, Mapping) and dense.get('reference_time_s') is not None:
            rt_d = np.asarray(dense['reference_time_s'], dtype=np.float64).reshape(-1)
            if rt_d.size > 0:
                idx = _resolve_idx_for_rollout(rt_d, len(rt_d), t, native_step, start_step)
                if 0 <= idx < len(rt_d) and math.isfinite(float(rt_d[idx])):
                    return float(rt_d[idx])
        return float(t) if (t is not None and math.isfinite(float(t))) else float(actual_time_s)

    if isinstance(ref, Candidate):
        dense = load_dense_for_ref(ctx, ref)
        if isinstance(dense, Mapping) and dense.get('reference_time_s') is not None:
            rt_d = np.asarray(dense['reference_time_s'], dtype=np.float64).reshape(-1)
            if rt_d.size > 0:
                idx = int(native_step) if native_step is not None else (int(np.argmin(np.abs(rt_d - float(t)))) if t is not None else 0)
                idx = max(0, min(len(rt_d) - 1, idx))
                if math.isfinite(float(rt_d[idx])):
                    return float(rt_d[idx])
        return float(t) if (t is not None and math.isfinite(float(t))) else float(actual_time_s)

    if str(ref) == 'ref' and t is not None and math.isfinite(float(t)):
        return float(t)
    if str(ref) == 'start':
        return float(ctx._window_s[0])
    if ref in (None, 'actual') and t is None and native_step is None:
        head_prev = getattr(ctx, '_head_preview', None)
        if isinstance(head_prev, Mapping):
            sref = head_prev.get('start_ref')
            if isinstance(sref, Mapping) and sref.get('reference_time_s') is not None:
                try:
                    s_ref = float(sref['reference_time_s'])
                    s_act = float(sref.get('actual_time_s', actual_time_s))
                    if math.isfinite(s_ref) and math.isfinite(s_act) and abs(actual_time_s - s_act) <= 1e-6:
                        return s_ref
                except (TypeError, ValueError):
                    pass
        return float(actual_time_s)
    if t is not None and math.isfinite(float(t)):
        return float(t)
    return float(actual_time_s)


def query_contact_frame(
    ctx: Any,
    entity_a: str | None = None,
    entity_b: str | None = None,
    *,
    ref: Any = None,
    t: float | None = None,
    frame: str = 'world',
    include_near: bool = False,
    dist_cutoff_m: float = 0.05,
    step_idx: int | None = None,
    native_step: int | None = None,
) -> dict[str, Any]:
    """Extract active MuJoCo contacts with body-local ``mj_contactForce`` wrenches & frame transforms."""
    from ._primitives import unwrap_candidate
    ref = unwrap_candidate(ref)
    eff_step = native_step if native_step is not None else step_idx
    d_work = resolve_data_for_ref(ctx, ref, t, native_step=eff_step)
    f_origin, f_rot = resolve_contact_frame_transform(ctx, d_work, frame)
    ncon = int(d_work.ncon)
    c_buf = np.zeros(6, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    grm = ctx._lookup.get('geom_region_map') or {}
    owners_map = getattr(ctx._scene, 'owners', {}) or {} if ctx._scene is not None else {}

    for ci in range(ncon):
        con = d_work.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        n1 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f'g{g1}')
        n2 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f'g{g2}')
        b1 = int(ctx.model.geom_bodyid[g1])
        b2 = int(ctx.model.geom_bodyid[g2])
        bn1 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, b1) or f'b{b1}')
        bn2 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, b2) or f'b{b2}')
        o1 = str(owners_map.get(b1) or bn1)
        o2 = str(owners_map.get(b2) or bn2)
        if entity_a and entity_a not in n1 and entity_a not in n2 and entity_a not in o1 and entity_a not in o2 and entity_a not in bn1 and entity_a not in bn2:
            continue
        if entity_b and entity_b not in n1 and entity_b not in n2 and entity_b not in o1 and entity_b not in o2 and entity_b not in bn1 and entity_b not in bn2:
            continue

        c_buf.fill(0.0)
        mujoco.mj_contactForce(ctx.model, d_work, ci, c_buf)
        c_frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        f_contact = c_buf[:3].copy()
        tau_contact = c_buf[3:6].copy()
        f_world = c_frame.T @ f_contact
        tau_world = c_frame.T @ tau_contact

        R_a = np.asarray(d_work.xmat[b1], dtype=np.float64).reshape(3, 3)
        R_b = np.asarray(d_work.xmat[b2], dtype=np.float64).reshape(3, 3)
        f_local_a = R_a.T @ (-f_world)
        tau_local_a = R_a.T @ (-tau_world)
        f_local_b = R_b.T @ f_world
        tau_local_b = R_b.T @ tau_world

        reg_a = grm.get(g1)[1] if g1 in grm else None
        reg_b = grm.get(g2)[1] if g2 in grm else None
        pos_w = np.asarray(con.pos, dtype=np.float64)
        pos_f = f_rot.T @ (pos_w - f_origin)
        norm_f = f_rot.T @ c_frame[0]
        f_in_frame = f_rot.T @ f_world
        tau_in_frame = f_rot.T @ tau_world

        rows.append(dict(
            contact_index=ci,
            geom_id_a=g1,
            geom_id_b=g2,
            geom_a=n1,
            geom_b=n2,
            body_a=bn1,
            body_b=bn2,
            owner_a=o1,
            owner_b=o2,
            hand_region_a=reg_a,
            hand_region_b=reg_b,
            frame=str(frame),
            position_world_m=pos_w.tolist(),
            position_frame_m=pos_f.tolist(),
            normal_world=c_frame[0].tolist(),
            normal_frame=norm_f.tolist(),
            signed_distance_m=float(con.dist),
            normal_force_n=float(f_contact[0]),
            force_contact_n=f_contact.tolist(),
            torque_contact_nm=tau_contact.tolist(),
            force_torque_contact=c_buf.tolist(),
            force_world_n=f_world.tolist(),
            torque_world_nm=tau_world.tolist(),
            force_frame_n=f_in_frame.tolist(),
            torque_frame_nm=tau_in_frame.tolist(),
            body_local_force_a_n=f_local_a.tolist(),
            body_local_torque_a_nm=tau_local_a.tolist(),
            body_local_force_b_n=f_local_b.tolist(),
            body_local_torque_b_nm=tau_local_b.tolist(),
            in_contact=True,
        ))

    near_pairs: list[dict[str, Any]] = []
    if include_near:
        from ._kin_hand_geom import orient_geom_pair_distance

        hull_cache = getattr(getattr(ctx, '_kin', None), '_hull_cache', None)
        ngeom = int(ctx.model.ngeom)
        for g1 in range(ngeom):
            if int(ctx.model.geom_contype[g1]) == 0 and int(ctx.model.geom_conaffinity[g1]) == 0:
                continue
            b1 = int(ctx.model.geom_bodyid[g1])
            for g2 in range(g1 + 1, ngeom):
                if int(ctx.model.geom_contype[g2]) == 0 and int(ctx.model.geom_conaffinity[g2]) == 0:
                    continue
                b2 = int(ctx.model.geom_bodyid[g2])
                if b1 == b2 or int(ctx.model.body_parentid[b1]) == b2 or int(ctx.model.body_parentid[b2]) == b1:
                    continue
                res_pair = orient_geom_pair_distance(
                    ctx.model, d_work, g1, g2, float(dist_cutoff_m), hull_cache=hull_cache
                )
                if res_pair is None:
                    continue
                dist, pt_a, pt_b, _nrm = res_pair
                if math.isfinite(dist) and 0.0 < dist < float(dist_cutoff_m):
                    n1 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f'g{g1}')
                    n2 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f'g{g2}')
                    bn1 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, b1) or f'b{b1}')
                    bn2 = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, b2) or f'b{b2}')
                    if entity_a and entity_a not in n1 and entity_a not in n2 and entity_a not in bn1 and entity_a not in bn2:
                        continue
                    if entity_b and entity_b not in n1 and entity_b not in n2 and entity_b not in bn1 and entity_b not in bn2:
                        continue
                    pm_w = 0.5 * (pt_a + pt_b)
                    near_pairs.append(dict(
                        geom_id_a=g1,
                        geom_id_b=g2,
                        geom_a=n1,
                        geom_b=n2,
                        body_a=bn1,
                        body_b=bn2,
                        owner_a=str(owners_map.get(b1) or bn1),
                        owner_b=str(owners_map.get(b2) or bn2),
                        hand_region_a=grm.get(g1)[1] if g1 in grm else None,
                        hand_region_b=grm.get(g2)[1] if g2 in grm else None,
                        frame=str(frame),
                        signed_distance_m=round(dist, 6),
                        point_a_world_m=pt_a.tolist(),
                        point_b_world_m=pt_b.tolist(),
                        position_world_m=pm_w.tolist(),
                        position_frame_m=(f_rot.T @ (pm_w - f_origin)).tolist(),
                        in_contact=False,
                        normal_force_n=0.0,
                    ))

    batch_ref = None
    cand_id = None
    comp_dig = None
    src_trust = 'kinematic_forecast'
    if isinstance(ref, RolloutResult):
        batch_ref = ref.batch_ref
        cand_id = ref.cid
        comp_dig = ref.compiled_digest
        src_trust = 'native_sim'
    elif isinstance(ref, Candidate):
        cand_id = ref.base_cid
        if isinstance(ref.provenance, Mapping):
            batch_ref = ref.provenance.get('batch_ref')
            comp_dig = ref.provenance.get('compiled_digest')
        src_trust = 'kinematic_forecast'
    elif str(ref) in ('staged', 'ref'):
        src_trust = 'unmeasured_geometric_only'

    actual_t = float(d_work.time)
    ref_t = _resolve_reference_time_for_ref(ctx, ref, t, native_step=eff_step, actual_time_s=actual_t)
    return dict(
        time_s=actual_t,
        actual_time_s=round(actual_t, 6),
        reference_time_s=round(ref_t, 6),
        frame=str(frame),
        n_contacts=len(rows),
        contacts=rows,
        near_pairs=near_pairs,
        batch_ref=batch_ref,
        candidate_id=cand_id,
        compiled_digest=comp_dig,
        source_trust=src_trust,
        contact_force_trust='authoritative_mujoco',
    )


def interp_pose_series(
    times_arr: np.ndarray,
    pos_arr: np.ndarray,
    quat_arr: np.ndarray,
    query_t: float,
) -> tuple[list[float], list[float]]:
    if len(times_arr) == 1 or query_t <= float(times_arr[0]):
        return [round(float(x), 6) for x in pos_arr[0]], [round(float(x), 6) for x in quat_arr[0]]
    if query_t >= float(times_arr[-1]):
        return [round(float(x), 6) for x in pos_arr[-1]], [round(float(x), 6) for x in quat_arr[-1]]
    r_idx = int(np.searchsorted(times_arr, query_t, side='right'))
    r_idx = max(1, min(len(times_arr) - 1, r_idx))
    l_idx = r_idx - 1
    dt = float(times_arr[r_idx] - times_arr[l_idx])
    u = float(np.clip((query_t - float(times_arr[l_idx])) / dt, 0.0, 1.0)) if dt > 1e-12 else 0.0
    pos_i = (1.0 - u) * pos_arr[l_idx] + u * pos_arr[r_idx]
    q_aligned = quat_hemisphere_align(np.stack([quat_arr[l_idx], quat_arr[r_idx]], axis=0))
    quat_i = quat_slerp_wxyz(q_aligned[0], q_aligned[1], np.array([u]))[0]
    return [round(float(x), 6) for x in pos_i], [round(float(x), 6) for x in quat_i]


def query_history(
    ctx: Any,
    times_s: Sequence[float] | None = None,
    *,
    branch: str = 'committed',
    clock: str = 'reference',
    include_contacts: bool = False,
    entities: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Query committed segment history or batch traces with timestamp interpolation & contact filter."""
    entries: list[dict[str, Any]] = []
    if branch in ('committed', 'all'):
        entries.extend(ctx._committed_history)
    if branch in ('batch', 'all') or not entries:
        for item in ctx._batch_history:
            for crow in (item.get('candidates') or ()):
                entries.append(dict(crow, window_s=item.get('window_s')))
    if times_s is None:
        return entries

    want_entities = {str(e) for e in entities} if entities is not None else None
    q_times = [float(x) for x in times_s]

    loaded_series: list[dict[str, Any]] = []
    for ent in entries:
        bref = ent.get('batch_ref')
        cid = ent.get('cid')
        if bref and cid:
            try:
                cdir = resolve_candidate_dir_strict(ctx._batch_root, str(bref), str(cid), require_registered=True)
                meta_p = cdir / 'STEP_SERIES_META.json'
                npz_p = cdir / 'STEP_SERIES.npz'
                if meta_p.is_symlink() or npz_p.is_symlink():
                    raise PermissionError(f'Symlink forbidden for STEP_SERIES in {cdir}')
                if meta_p.is_file() and npz_p.is_file():
                    loaded_series.append(load_step_series(cdir))
            except PermissionError:
                raise
            except Exception:
                pass

    results: list[dict[str, Any]] = []
    for qt in q_times:
        matched_ent: dict[str, Any] | None = None
        for ent in entries:
            w = ent.get('window_s') or ent.get('committed_window_s')
            if isinstance(w, (list, tuple)) and len(w) == 2:
                if float(w[0]) - 1e-6 <= qt <= float(w[1]) + 1e-6:
                    matched_ent = ent
                    break
        row_out: dict[str, Any] = dict(time_s=round(qt, 6), branch=str(branch), clock=str(clock))
        if matched_ent is not None:
            row_out['segment'] = {k: v for k, v in matched_ent.items() if k != 'candidates'}

        poses_out: dict[str, Any] = {}
        contacts_out: list[dict[str, Any]] = []
        for ss in loaded_series:
            ts_arr = np.asarray(ss.get('times_s' if clock == 'actual' else 'reference_times_s', ()), dtype=np.float64)
            if ts_arr.size == 0 or not (float(ts_arr[0]) - 1e-6 <= qt <= float(ts_arr[-1]) + 1e-6):
                continue
            for h_side, hkin in (ss.get('wrist_kinematics_steps') or {}).items():
                if want_entities is not None and h_side not in want_entities and f'hand:{h_side}' not in want_entities:
                    continue
                wp = hkin.get('wrist_qpos_pos')
                wq = hkin.get('wrist_qpos_quat')
                if isinstance(wp, np.ndarray) and isinstance(wq, np.ndarray) and len(wp) == len(ts_arr):
                    p_i, q_i = interp_pose_series(ts_arr, wp, wq, qt)
                    poses_out[f'hand:{h_side}'] = dict(pos_world_m=p_i, quat_wxyz=q_i)
            for eid, od in (ss.get('objects_poses') or {}).items():
                if want_entities is not None and eid not in want_entities:
                    continue
                op = od.get('actual_pos_m')
                oq = od.get('actual_quat_wxyz')
                if isinstance(op, np.ndarray) and isinstance(oq, np.ndarray) and len(op) == len(ts_arr):
                    p_i, q_i = interp_pose_series(ts_arr, op, oq, qt)
                    poses_out[str(eid)] = dict(pos_world_m=p_i, quat_wxyz=q_i)
            if include_contacts:
                step_i = int(np.argmin(np.abs(ts_arr - qt)))
                ct = ss.get('contact_table') or {}
                offs = np.asarray(ct.get('step_offsets', ()), dtype=np.int64)
                if offs.size > step_i + 1:
                    hs = ct.get('hand_side') or ()
                    hr = ct.get('hand_region') or ()
                    oe = ct.get('obj_entity') or ()
                    fns = np.asarray(ct.get('normal_force_n', ()), dtype=np.float64)
                    for ci in range(int(offs[step_i]), int(offs[step_i + 1])):
                        h_lbl = str(hs[ci])
                        o_lbl = str(oe[ci])
                        if want_entities is not None and h_lbl not in want_entities and f'hand:{h_lbl}' not in want_entities and o_lbl not in want_entities:
                            continue
                        contacts_out.append(dict(
                            hand_side=h_lbl,
                            hand_region=str(hr[ci]),
                            entity=o_lbl,
                            normal_force_n=round(float(fns[ci]), 4) if ci < len(fns) else 0.0,
                        ))
            break

        if poses_out:
            row_out['entities'] = poses_out
        if include_contacts:
            row_out['contacts'] = contacts_out
        if matched_ent is not None or poses_out or (include_contacts and contacts_out):
            results.append(row_out)
    return results


def build_default_dense(ctx: Any, *, end_s: float) -> dict[str, Any]:
    dt_s = float(getattr(ctx._scene, 'dt', 0.0) or ctx._static_meta.get('dt_s') or ctx.model.opt.timestep or 0.002)
    ref_t0 = float(ctx._window_s[0])
    actual_t0 = ref_t0
    head_prev = getattr(ctx, '_head_preview', None)
    if isinstance(head_prev, Mapping):
        sref = head_prev.get('start_ref')
        if isinstance(sref, Mapping) and sref.get('actual_time_s') is not None:
            try:
                s_ref_t = float(sref.get('reference_time_s', ref_t0))
                s_act_t = float(sref['actual_time_s'])
                if math.isfinite(s_act_t) and math.isfinite(s_ref_t) and abs(s_ref_t - ref_t0) <= 1e-6:
                    actual_t0 = s_act_t
            except (TypeError, ValueError):
                pass

    frozen_task_end_s: float | None = None
    scene_t = getattr(ctx._scene, 't', None) if ctx._scene is not None else None
    if scene_t is not None:
        arr_st = np.asarray(scene_t, dtype=np.float64).reshape(-1)
        if arr_st.size > 0 and np.all(np.isfinite(arr_st)) and float(arr_st[-1]) > 0.0:
            frozen_task_end_s = float(arr_st[-1])
    if frozen_task_end_s is None:
        raw_sm_end = ctx._static_meta.get('task_end_reference_s') if isinstance(ctx._static_meta, Mapping) else None
        if raw_sm_end is not None:
            try:
                fv = float(raw_sm_end)
                if math.isfinite(fv) and fv > 0.0:
                    frozen_task_end_s = fv
            except (TypeError, ValueError):
                pass

    target_end = float(end_s)
    hits_frozen_end = (
        frozen_task_end_s is not None
        and target_end >= frozen_task_end_s - 1e-6
    )
    if hits_frozen_end and frozen_task_end_s is not None:
        # Snap cleanly to exact frozen task_end_s (handles 6-decimal rounded callers like finish_preflight).
        target_end = frozen_task_end_s
    span = max(0.0, target_end - ref_t0)
    raw_steps = span / dt_s
    nearest_int = int(round(raw_steps))
    if frozen_task_end_s is not None and ref_t0 >= frozen_task_end_s - 1e-9:
        # Already at frozen task end: never step reference_time_s past frozen_task_end_s.
        n_ctrl = 1
        actual_clocks = actual_t0 + np.arange(n_ctrl + 1, dtype='<f8') * dt_s
        ref_clocks = np.full(n_ctrl + 1, frozen_task_end_s, dtype='<f8')
    elif hits_frozen_end and target_end > ref_t0 + 1e-12:
        # 2e-6 s matches 6-decimal head_preview rounding jitter (prevents bogus micro-steps)
        # while NEVER dropping any real fractional terminal step (e.g., 1.667 ms).
        if nearest_int >= 1 and abs(span - nearest_int * dt_s) <= 2e-6:
            n_ctrl = nearest_int
        else:
            # Final step crosses fractional task_end: step actual clock by integer dt_s
            # and land reference_time_s[-1] exactly on frozen task_end_s (preserving T+1).
            n_ctrl = max(1, int(math.ceil(raw_steps - 1e-9)))
        actual_clocks = actual_t0 + np.arange(n_ctrl + 1, dtype='<f8') * dt_s
        ref_clocks = ref_t0 + np.arange(n_ctrl + 1, dtype='<f8') * dt_s
        ref_clocks[-1] = target_end
    else:
        n_ctrl = max(1, nearest_int)
        actual_clocks = actual_t0 + np.arange(n_ctrl + 1, dtype='<f8') * dt_s
        ref_clocks = ref_t0 + np.arange(n_ctrl + 1, dtype='<f8') * dt_s
        if frozen_task_end_s is not None and ref_clocks[-1] > frozen_task_end_s:
            ref_clocks = np.minimum(ref_clocks, frozen_task_end_s)
    step_times = ref_clocks[:n_ctrl]

    hand_names = ctx._default_hand_names()
    n_hands = max(1, len(hand_names))
    pos = np.zeros((n_ctrl, n_hands, 3), dtype='<f4')
    quat = np.zeros((n_ctrl, n_hands, 4), dtype='<f4')
    quat[:, :, 0] = 1.0

    d_auth = getattr(ctx, '_data', ctx.data)
    nu = int(ctx.model.nu)
    ctrl = np.broadcast_to(np.asarray(d_auth.ctrl, dtype='<f4')[None, :], (n_ctrl, nu)).copy() if nu > 0 else np.zeros((n_ctrl, 0), dtype='<f4')

    mocap_ids = ctx._hand_mocap_ids(hand_names)
    b_obj = getattr(ctx._scene, 'b', None) if ctx._scene is not None else None
    b_hands = getattr(b_obj, 'hands', None) if b_obj is not None else None

    for hi, hname in enumerate(hand_names):
        raw_trk = ctx._ref_tracks.get(hname)
        sampled = sample_hand_reference_track(raw_trk, hname, step_times) if raw_trk is not None else None
        if sampled is None and ctx._scene is not None:
            sampled = sample_hand_reference_track(ctx._scene, hname, step_times)
        if sampled is not None:
            pos[:, hi, :] = sampled.pos_world_m.astype('<f4')
            quat[:, hi, :] = sampled.quat_wxyz.astype('<f4')
            if sampled.joints_rad is not None and nu > 0:
                aids_h = sampled.actuator_ids
                if aids_h is None and isinstance(b_hands, (list, tuple)):
                    for bh in b_hands:
                        if isinstance(bh, Mapping) and str(bh.get('side')) == hname and bh.get('aids') is not None:
                            aids_h = np.asarray(bh['aids'], dtype=np.int32)
                            break
                if aids_h is not None and len(aids_h) == sampled.joints_rad.shape[1]:
                    ctrl[:, aids_h] = sampled.joints_rad.astype('<f4')
            continue
        mid = mocap_ids[hi] if hi < len(mocap_ids) else hi
        if 0 <= mid < int(ctx.model.nmocap):
            pos[:, hi, :] = np.asarray(d_auth.mocap_pos[mid], dtype='<f4')[None, :]
            quat[:, hi, :] = np.asarray(d_auth.mocap_quat[mid], dtype='<f4')[None, :]

    if b_obj is not None and hasattr(b_obj, 'aids') and hasattr(ctx._scene, 'lower') and hasattr(ctx._scene, 'upper') and nu > 0:
        lo64 = np.asarray(ctx._scene.lower, dtype=np.float64)
        hi64 = np.asarray(ctx._scene.upper, dtype=np.float64)
        lo32 = lo64.astype('<f4')
        hi32 = hi64.astype('<f4')
        lo_safe = np.where(lo32.astype(np.float64) < lo64, np.nextafter(lo32, np.float32(np.inf)), lo32)
        hi_safe = np.where(hi32.astype(np.float64) > hi64, np.nextafter(hi32, np.float32(-np.inf)), hi32)
        aids_arr = np.asarray(b_obj.aids, dtype=int)
        ctrl[:, aids_arr] = np.clip(ctrl[:, aids_arr], lo_safe[None, :], hi_safe[None, :])

    act_names = [str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f'act_{i}') for i in range(nu)]
    if b_obj is not None and hasattr(b_obj, 'jids'):
        joint_names = [str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or f'j_{j}') for j in b_obj.jids]
    else:
        joint_names = list(act_names)

    return dict(
        wrist_position_world_m=pos,
        wrist_quaternion_wxyz=quat,
        actuator_target=ctrl,
        actual_time_s=actual_clocks.copy(),
        reference_time_s=ref_clocks.copy(),
        hand_order=list(hand_names),
        actuator_names=act_names,
        joint_names=joint_names,
    )


def query_intent(
    ctx: Any,
    t0: float | None = None,
    t1: float | None = None,
    *,
    entities: Sequence[str] | None = None,
    num_samples: int | None = None,
    dt_s: float | None = None,
    include_staged_reference: bool = False,
) -> dict[str, Any]:
    w0, w1 = ctx._window_s
    q0 = float(w0 if t0 is None else t0)
    q1 = float(q0 if t1 is None else t1)
    if q1 < q0:
        raise ValueError(f'intent t1 ({q1}) < t0 ({q0})')

    eff_dt = float(dt_s) if dt_s is not None else float(ctx._static_meta.get('dt_s') or 0.02)
    if t1 is None and num_samples is None:
        times = np.array([q0], dtype=np.float64)
    elif num_samples is not None:
        times = np.linspace(q0, q1, max(1, int(num_samples)), dtype=np.float64)
    else:
        n = max(2, int(round((q1 - q0) / eff_dt)) + 1)
        times = np.linspace(q0, q1, n, dtype=np.float64)

    all_hand_names = list(ctx._default_hand_names())
    if entities is not None:
        wanted = {str(e) for e in entities}
        hand_names = [h for h in all_hand_names if (h in wanted or f'hand:{h}' in wanted)]
    else:
        hand_names = all_hand_names

    mocap_ids = ctx._hand_mocap_ids(all_hand_names)
    video_ref_map = getattr(ctx, '_video_ref_tracks', None)
    if not isinstance(video_ref_map, Mapping):
        video_ref_map = {}

    hand_tracks: dict[str, HandReferenceTrack] = {}
    ref_track: dict[str, dict[str, Any]] = {}
    staged_tracks_sampled: dict[str, HandReferenceTrack] = {}
    anchor_sources: dict[str, str] = {}
    upstream_drift: dict[str, dict[str, float]] = {}
    raw_video_found = False

    from harness.pass1_loader import resolve_hand_reference_provenance

    hand_prov = resolve_hand_reference_provenance(scene=getattr(ctx, '_scene', None))
    hand_3d_gt_available = bool(hand_prov['hand_3d_gt_available'])
    video_source_label = (
        'raw_video_reference'
        if hand_3d_gt_available
        else f"{hand_prov['provenance']}_hand"
    )

    for hname in hand_names:
        # Prefer explicit raw video hand tracks (aligned with verifier/native_eval roots_video anchor),
        # while labeling monocular/RGB-D estimated hand tracks honestly rather than as optical mocap GT.
        v_raw = video_ref_map.get(hname)
        v_trk = (
            sample_hand_reference_track(v_raw, hname, times, source_priority=video_source_label)
            if v_raw is not None
            else (
                sample_hand_reference_track(
                    ctx._scene, hname, times, source_priority=video_source_label, prefer_video=True
                )
                if ctx._scene is not None
                else None
            )
        )

        # Stage-3 retarget reference (distinct from raw video when both are present).
        s_raw = ctx._staged_ref_tracks.get(hname)
        if s_raw is None:
            s_raw = ctx._ref_tracks.get(hname)
        s_trk = (
            sample_hand_reference_track(s_raw, hname, times, source_priority='staged_reference')
            if s_raw is not None
            else (
                sample_hand_reference_track(ctx._scene, hname, times, source_priority='staged_reference')
                if ctx._scene is not None
                else None
            )
        )
        if s_trk is not None:
            staged_tracks_sampled[hname] = s_trk

        if v_trk is not None:
            raw_video_found = True
            trk = v_trk
            if s_trk is not None and len(times) > 0:
                pos_mm = np.linalg.norm(s_trk.pos_world_m - v_trk.pos_world_m, axis=-1) * 1000.0
                rot_deg = np.degrees(quat_angle_diff_rad(s_trk.quat_wxyz, v_trk.quat_wxyz))
                fin_p = np.isfinite(pos_mm) & np.isfinite(times)
                fin_r = np.isfinite(rot_deg) & np.isfinite(times)
                entry_drift: dict[str, float] = {}
                if bool(np.any(fin_p)):
                    vp = pos_mm[fin_p]
                    tp = times[fin_p]
                    i_p = int(np.argmax(vp))
                    entry_drift['max_pos_drift_mm'] = round(float(vp[i_p]), 3)
                    entry_drift['mean_pos_drift_mm'] = round(float(np.mean(vp)), 3)
                    entry_drift['peak_pos_time_s'] = round(float(tp[i_p]), 4)
                if bool(np.any(fin_r)):
                    vr = rot_deg[fin_r]
                    tr = times[fin_r]
                    i_r = int(np.argmax(vr))
                    entry_drift['max_rot_drift_deg'] = round(float(vr[i_r]), 3)
                    entry_drift['mean_rot_drift_deg'] = round(float(np.mean(vr)), 3)
                    entry_drift['peak_rot_time_s'] = round(float(tr[i_r]), 4)
                if entry_drift:
                    upstream_drift[hname] = entry_drift
        elif s_trk is not None:
            trk = s_trk
        else:
            hi = all_hand_names.index(hname) if hname in all_hand_names else 0
            mi = mocap_ids[hi] if hi < len(mocap_ids) else hi
            d_auth_i = getattr(ctx, '_data', ctx.data)
            p0 = np.asarray(d_auth_i.mocap_pos[mi], dtype=np.float64) if 0 <= mi < int(ctx.model.nmocap) else np.zeros(3)
            q0_w = np.asarray(d_auth_i.mocap_quat[mi], dtype=np.float64) if 0 <= mi < int(ctx.model.nmocap) else np.array([1.0, 0.0, 0.0, 0.0])
            trk = HandReferenceTrack(
                hand_name=hname,
                times_s=times,
                pos_world_m=np.broadcast_to(p0[None, :], (len(times), 3)).copy(),
                quat_wxyz=np.broadcast_to(q0_w[None, :], (len(times), 4)).copy(),
                source_priority='initial_state',
            )

        hand_tracks[hname] = trk
        anchor_sources[hname] = str(trk.source_priority)
        ref_track[hname] = dict(
            times_s=trk.times_s,
            pos_m=trk.pos_world_m,
            quat_wxyz=trk.quat_wxyz,
            pose7_wxyz=trk.pose7_wxyz,
            joints_rad=trk.joints_rad,
            source_priority=str(trk.source_priority),
        )

    uniq_sources = sorted(set(anchor_sources.values()))
    if not uniq_sources:
        top_anchor_source = 'none'
    elif len(uniq_sources) == 1:
        top_anchor_source = uniq_sources[0]
    else:
        top_anchor_source = 'mixed'

    out: dict[str, Any] = dict(
        times_s=times,
        window_s=[q0, q1],
        include_staged_reference=bool(include_staged_reference),
        anchor_source=top_anchor_source,
        anchor_sources=anchor_sources,
        hand_reference_provenance=str(hand_prov['provenance']),
        hand_3d_gt_available=hand_3d_gt_available,
        has_raw_video_track=bool(raw_video_found and hand_3d_gt_available),
        upstream_stage3_vs_raw_video=(upstream_drift if (upstream_drift and hand_3d_gt_available) else {'status': 'unmeasured'}),
        hand_tracks=hand_tracks,
        ref_track=ref_track,
    )
    if include_staged_reference:
        out['staged_reference'] = staged_tracks_sampled
    else:
        out['staged_reference'] = None
    return out


__all__ = [
    'apply_step_series_at',
    'build_default_dense',
    'interp_pose_series',
    'load_dense_for_ref',
    'query_contact_frame',
    'query_history',
    'query_intent',
    'resolve_contact_frame_transform',
    'resolve_data_for_ref',
    'simulate_dense_states_cached',
]
