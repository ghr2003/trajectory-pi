"""Internal compact column-major STEP_SERIES persistence & prefix slicing."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from ._contact_telemetry import (
    _extract_contact_local_point_obj,
    _finite_float,
    _normalize_contact_owner,
    _parse_tangential_velocity_speed,
    _resolve_contact_geom_name,
    _resolve_contact_region,
)
from .candidate import _STATIC_ENV_OWNERS, unfreeze_for_json
from .kinematics_math import mat3_to_quat_wxyz


def _mat4_to_pos_quat_local(m4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(m4, dtype=np.float64).reshape(4, 4)
    return m[:3, 3].copy(), mat3_to_quat_wxyz(m[:3, :3])


def _extract_object_poses_from_rows(
    rows: Sequence[Mapping[str, Any]],
    tracked_list: list[str],
) -> dict[str, dict[str, np.ndarray]]:
    T = len(rows)
    objects_poses: dict[str, dict[str, np.ndarray]] = {}
    for eid in tracked_list:
        pos_arr = np.full((T, 3), np.nan, dtype=np.float64)
        quat_arr = np.full((T, 4), np.nan, dtype=np.float64)
        for ti, r in enumerate(rows):
            obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
            ost = (obs.get('object_states') or {}).get(eid)
            if not isinstance(ost, Mapping):
                ost = (obs.get('coupling_states') or {}).get(eid)
            if not isinstance(ost, Mapping):
                raw_o = (obs.get('objects') or {}).get(eid)
                ost = raw_o if isinstance(raw_o, Mapping) else ({'root_pose': raw_o} if raw_o is not None else None)
            if isinstance(ost, Mapping):
                rp = ost.get('root_pose')
                if rp is None:
                    rp = ost.get('pose_mat4')
                if rp is not None:
                    try:
                        m4 = np.asarray(rp, dtype=np.float64)
                        if m4.shape == (4, 4) and np.all(np.isfinite(m4)):
                            pos_arr[ti], quat_arr[ti] = _mat4_to_pos_quat_local(m4)
                    except (TypeError, ValueError):
                        pass
                else:
                    op = ost.get('pos_m') if ost.get('pos_m') is not None else ost.get('pos')
                    oq = ost.get('quat_wxyz')
                    if op is not None and len(op) >= 3:
                        pos_arr[ti] = np.asarray(op[:3], dtype=np.float64)
                    if oq is not None and len(oq) == 4:
                        quat_arr[ti] = np.asarray(oq, dtype=np.float64)
        if np.any(np.isfinite(pos_arr)):
            objects_poses[eid] = dict(actual_pos_m=pos_arr, actual_quat_wxyz=quat_arr)
    return objects_poses


def build_candidate_step_series(
    trace_rows: Sequence[Mapping[str, Any]],
    ref_tracks: Mapping[str, Any] | None = None,
    phase_contract: Mapping[str, Any] | None = None,
    *,
    lookup: Mapping[str, Any] | None = None,
    tracked_entities: Sequence[str] | None = None,
    static_entities: Sequence[str] | None = None,
    start_step: int = 0,
    state_integration: np.ndarray | None = None,
    state_ctrl: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build compact column-major NumPy + light metadata step_series for sub-second commit slicing."""
    from .telemetry import HandReferenceTrack, _extract_contract_phase_entries, _extract_hand_kinematic_arrays_from_trace

    rows = list(trace_rows or ())
    T = len(rows)
    times_s = np.empty((T,), dtype=np.float64)
    reference_times_s = np.empty((T,), dtype=np.float64)
    for ti, r in enumerate(rows):
        obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
        t_act = obs.get('time_s', r.get('actual_time_s', r.get('time_s', 0.0)))
        t_ref = r.get('reference_time_s', t_act)
        times_s[ti] = float(t_act) if t_act is not None else math.nan
        reference_times_s[ti] = float(t_ref) if t_ref is not None else math.nan

    eff_lookup = dict(
        hands=list((lookup or {}).get('hands') or ()),
        geom_region_map=dict((lookup or {}).get('geom_region_map') or {}),
        body_region_map=dict((lookup or {}).get('body_region_map') or {}),
        geom_names=dict((lookup or {}).get('geom_names') or {}),
    )
    hands_set = set(str(h) for h in eff_lookup['hands'])
    if isinstance(ref_tracks, Mapping):
        hands_set.update(str(h) for h in ref_tracks.keys())
    for r in rows:
        obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
        if isinstance(obs.get('hands'), Mapping):
            hands_set.update(str(k) for k in obs['hands'].keys())
    hands_list = sorted(hands_set)

    wrist_kinematics_steps = {h: _extract_hand_kinematic_arrays_from_trace(h, T, rows) for h in hands_list}

    p1_compact: dict[str, Any] = {}
    if isinstance(ref_tracks, Mapping):
        for h_side in hands_list:
            trk = ref_tracks.get(h_side)
            if isinstance(trk, HandReferenceTrack):
                p1_compact[h_side] = trk.to_dict()
            elif isinstance(trk, Mapping):
                p1_compact[h_side] = {k: np.asarray(v) if isinstance(v, np.ndarray) else v for k, v in trk.items()}

    phase_entries = _extract_contract_phase_entries(phase_contract)
    phase_compact = dict(phases=phase_entries) if phase_entries else None

    static_set = set(str(e) for e in (static_entities or ())) | _STATIC_ENV_OWNERS
    if tracked_entities is not None:
        tracked_list = [str(e) for e in tracked_entities]
    else:
        dyn_found: set[str] = set()
        for r in rows:
            obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
            for src_k in ('object_states', 'objects', 'coupling_states'):
                tbl = obs.get(src_k)
                if isinstance(tbl, Mapping):
                    for ek in tbl.keys():
                        ek_n = _normalize_contact_owner(str(ek), hands_set)
                        if not ek_n.startswith('hand:') and ek_n not in static_set:
                            dyn_found.add(ek_n)
            for c in (obs.get('contacts') or ()):
                if isinstance(c, Mapping):
                    for raw_o in (c.get('owners') or ()):
                        ek_n = _normalize_contact_owner(str(raw_o), hands_set)
                        if not ek_n.startswith('hand:') and ek_n not in static_set:
                            dyn_found.add(ek_n)
        tracked_list = sorted(dyn_found)
    tracked_set = set(tracked_list)

    objects_poses = _extract_object_poses_from_rows(rows, tracked_list)

    passive_names_set: set[str] = set()
    passive_types: dict[str, str] = {}
    for r in rows:
        obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
        pj = obs.get('passive_joints')
        if isinstance(pj, Mapping):
            for jn, jrec in pj.items():
                jns = str(jn)
                passive_names_set.add(jns)
                if isinstance(jrec, Mapping) and jrec.get('joint_type'):
                    passive_types[jns] = str(jrec['joint_type'])
    passive_joints_out: dict[str, dict[str, Any]] = {}
    for jn in sorted(passive_names_set):
        qp = np.full((T,), np.nan, dtype=np.float64)
        qv = np.full((T,), np.nan, dtype=np.float64)
        for ti, r in enumerate(rows):
            obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
            jrec = (obs.get('passive_joints') or {}).get(jn)
            if isinstance(jrec, Mapping):
                p_v = _finite_float(jrec.get('qpos'))
                v_v = _finite_float(jrec.get('qvel'))
                if p_v is not None:
                    qp[ti] = p_v
                if v_v is not None:
                    qv[ti] = v_v
        passive_joints_out[jn] = {
            'qpos': qp,
            'qvel': qv,
            'joint_type': passive_types.get(jn, 'unknown'),
        }

    step_offsets = np.zeros((T + 1,), dtype=np.int32)
    step_self_pen_mm = np.full((T,), np.nan, dtype=np.float64)
    step_obj_table_pen_mm = np.full((T,), np.nan, dtype=np.float64)
    c_hand_side: list[str] = []
    c_hand_region: list[str] = []
    c_hand_geom: list[str] = []
    c_obj_entity: list[str] = []
    c_obj_subgeom: list[str] = []
    c_hand_gid: list[int] = []
    c_obj_gid: list[int] = []
    c_fn: list[float] = []
    c_sd: list[float] = []
    c_pw: list[list[float]] = []
    c_blp: list[list[float]] = []
    c_tv: list[list[float]] = []
    c_tv_known: list[bool] = []

    for ti, r in enumerate(rows):
        obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
        clist = obs.get('contacts') or ()
        max_sp = 0.0
        max_op = 0.0
        saw_sd = False
        for c in clist:
            if not isinstance(c, Mapping):
                continue
            owners = c.get('owners') or ()
            if len(owners) != 2:
                continue
            o0 = _normalize_contact_owner(str(owners[0]), hands_set)
            o1 = _normalize_contact_owner(str(owners[1]), hands_set)
            sdist = _finite_float(c.get('signed_distance_m'))
            if sdist is not None:
                saw_sd = True
                if sdist < 0.0:
                    pen_mm = -sdist * 1000.0
                    if o0.startswith('hand:') and o1.startswith('hand:'):
                        max_sp = max(max_sp, pen_mm)
                    if (o0 in tracked_set and o1 in static_set) or (o1 in tracked_set and o0 in static_set):
                        max_op = max(max_op, pen_mm)

            if not c.get('active_constraint', True):
                continue
            fn_val = _finite_float(c.get('normal_force_n'))
            if fn_val is None or fn_val <= 0.0:
                continue
            gids = c.get('geom_ids') or ()
            pw = (
                c.get('position_world_m')
                if c.get('position_world_m') is not None
                else (c.get('position_world') if c.get('position_world') is not None else (c.get('pos_world') if c.get('pos_world') is not None else c.get('pos')))
            )
            pw_vec = [math.nan, math.nan, math.nan]
            if pw is not None and len(pw) == 3:
                try:
                    cand = [float(pw[0]), float(pw[1]), float(pw[2])]
                    if all(math.isfinite(x) for x in cand):
                        pw_vec = cand
                except (TypeError, ValueError):
                    pass
            tv_v, _, tv_k = _parse_tangential_velocity_speed(c)
            tv_list = [float(tv_v[0]), float(tv_v[1]), float(tv_v[2])] if (tv_k and tv_v is not None) else [math.nan, math.nan, math.nan]
            for s_idx, other_idx, this_o, other_o in ((0, 1, o0, o1), (1, 0, o1, o0)):
                if not (this_o.startswith('hand:') and other_o != this_o):
                    continue
                hside = this_o.removeprefix('hand:')
                reg = _resolve_contact_region(c, s_idx, hside, eff_lookup)
                hgeom = _resolve_contact_geom_name(c, s_idx, eff_lookup)
                ogeom = _resolve_contact_geom_name(c, other_idx, eff_lookup)
                hgid = int(gids[s_idx]) if s_idx < len(gids) and gids[s_idx] is not None else -1
                ogid = int(gids[other_idx]) if other_idx < len(gids) and gids[other_idx] is not None else -1
                blp = _extract_contact_local_point_obj(c, other_idx)
                blp_list = [float(blp[0]), float(blp[1]), float(blp[2])] if blp is not None else [math.nan, math.nan, math.nan]
                c_hand_side.append(hside)
                c_hand_region.append(reg)
                c_hand_geom.append(hgeom)
                c_obj_entity.append(other_o)
                c_obj_subgeom.append(ogeom)
                c_hand_gid.append(hgid)
                c_obj_gid.append(ogid)
                c_fn.append(float(fn_val))
                c_sd.append(float(sdist) if sdist is not None else math.nan)
                c_pw.append(pw_vec)
                c_blp.append(blp_list)
                c_tv.append(tv_list)
                c_tv_known.append(bool(tv_k))
        if saw_sd:
            step_self_pen_mm[ti] = max_sp
            step_obj_table_pen_mm[ti] = max_op
        step_offsets[ti + 1] = len(c_fn)

    out_doc = dict(
        schema='trajectory.candidate_step_series.v2',
        n_steps=int(T),
        start_step=int(start_step),
        window_s=[float(reference_times_s[0]), float(reference_times_s[-1])] if T > 0 else [0.0, 0.0],
        times_s=times_s,
        reference_times_s=reference_times_s,
        hands=hands_list,
        tracked_entities=tracked_list,
        static_entities=sorted(static_set),
        lookup=eff_lookup,
        wrist_kinematics_steps=wrist_kinematics_steps,
        pass1_hand_tracks=p1_compact,
        phase_contract=phase_compact,
        objects_poses=objects_poses,
        step_max_self_pen_mm=step_self_pen_mm,
        step_max_obj_table_pen_mm=step_obj_table_pen_mm,
        contact_table=dict(
            step_offsets=step_offsets,
            hand_side=c_hand_side,
            hand_region=c_hand_region,
            hand_geom=c_hand_geom,
            obj_entity=c_obj_entity,
            obj_subgeom=c_obj_subgeom,
            hand_geom_id=np.asarray(c_hand_gid, dtype=np.int32),
            obj_geom_id=np.asarray(c_obj_gid, dtype=np.int32),
            normal_force_n=np.asarray(c_fn, dtype=np.float64),
            signed_distance_m=np.asarray(c_sd, dtype=np.float64),
            pos_world=np.asarray(c_pw, dtype=np.float64).reshape(-1, 3),
            body_local_pos_m=np.asarray(c_blp, dtype=np.float64).reshape(-1, 3),
            tangential_relative_velocity_world_m_s=np.asarray(c_tv, dtype=np.float64).reshape(-1, 3),
            tangential_velocity_known=np.asarray(c_tv_known, dtype=bool),
        ),
    )
    if state_integration is not None:
        out_doc['state_integration'] = np.asarray(state_integration, dtype=np.float64)
    if state_ctrl is not None:
        out_doc['state_ctrl'] = np.asarray(state_ctrl, dtype=np.float64)
    if passive_joints_out:
        out_doc['passive_joints'] = passive_joints_out
    return out_doc


def save_step_series_npz(step_series: Mapping[str, Any], directory: str | Path) -> dict[str, Any]:
    """Persist ``step_series`` cleanly as compact ``STEP_SERIES.npz`` + ``STEP_SERIES_META.json``."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        'times_s': np.asarray(step_series.get('times_s', ()), dtype=np.float64),
        'reference_times_s': np.asarray(step_series.get('reference_times_s', ()), dtype=np.float64),
    }
    if step_series.get('step_max_self_pen_mm') is not None:
        arrays['step_max_self_pen_mm'] = np.asarray(step_series['step_max_self_pen_mm'], dtype=np.float64)
    if step_series.get('step_max_obj_table_pen_mm') is not None:
        arrays['step_max_obj_table_pen_mm'] = np.asarray(step_series['step_max_obj_table_pen_mm'], dtype=np.float64)
    if step_series.get('state_integration') is not None:
        arrays['state_integration'] = np.asarray(step_series['state_integration'], dtype=np.float64)
    if step_series.get('state_ctrl') is not None:
        arrays['state_ctrl'] = np.asarray(step_series['state_ctrl'], dtype=np.float64)

    array_index: dict[str, list[str]] = {}

    for idx_h, (h_side, kmap) in enumerate((step_series.get('wrist_kinematics_steps') or {}).items()):
        for k, v in (kmap or {}).items():
            if isinstance(v, np.ndarray):
                ak = f'wk_{idx_h}_{k}'
                arrays[ak] = v
                array_index[ak] = ['wk', str(h_side), str(k)]
    for idx_h, (h_side, trk) in enumerate((step_series.get('pass1_hand_tracks') or {}).items()):
        if isinstance(trk, Mapping):
            for k, v in trk.items():
                if isinstance(v, np.ndarray):
                    ak = f'p1_{idx_h}_{k}'
                    arrays[ak] = v
                    array_index[ak] = ['p1', str(h_side), str(k)]
    for idx_e, (eid, od) in enumerate((step_series.get('objects_poses') or {}).items()):
        for k, v in (od or {}).items():
            if isinstance(v, np.ndarray):
                ak = f'obj_{idx_e}_{k}'
                arrays[ak] = v
                array_index[ak] = ['obj', str(eid), str(k)]
    passive_meta: dict[str, str] = {}
    for idx_p, (jn, pd) in enumerate((step_series.get('passive_joints') or {}).items()):
        if isinstance(pd, Mapping):
            passive_meta[str(jn)] = str(pd.get('joint_type') or 'unknown')
            for k, v in pd.items():
                if isinstance(v, np.ndarray):
                    ak = f'pj_{idx_p}_{k}'
                    arrays[ak] = v
                    array_index[ak] = ['pj', str(jn), str(k)]

    ct = step_series.get('contact_table') or {}
    for k in (
        'step_offsets',
        'hand_geom_id',
        'obj_geom_id',
        'normal_force_n',
        'signed_distance_m',
        'pos_world',
        'body_local_pos_m',
        'tangential_relative_velocity_world_m_s',
        'tangential_velocity_known',
    ):
        if k in ct and ct[k] is not None:
            ak = f'ct__{k}'
            arrays[ak] = np.asarray(ct[k])
            array_index[ak] = ['ct', '', str(k)]

    npz_path = out_dir / 'STEP_SERIES.npz'
    meta_path = out_dir / 'STEP_SERIES_META.json'
    if out_dir.is_symlink() or npz_path.is_symlink() or meta_path.is_symlink():
        raise PermissionError(f'Symlink forbidden for step_series write target under: {out_dir}')
    tmp_npz = out_dir / f'.STEP_SERIES.{os.getpid()}.{threading.get_ident()}.npz.tmp'
    with open(tmp_npz, 'wb') as fh:
        np.savez(fh, **arrays)
    os.replace(tmp_npz, npz_path)

    lkp = step_series.get('lookup') or {}
    json_lookup = dict(
        hands=list(lkp.get('hands') or ()),
        geom_region_map={str(k): list(v) for k, v in (lkp.get('geom_region_map') or {}).items()},
        body_region_map=dict(lkp.get('body_region_map') or {}),
        geom_names={str(k): str(v) for k, v in (lkp.get('geom_names') or {}).items()},
        joint_names_by_hand={
            str(k): [str(n) for n in v]
            for k, v in (lkp.get('joint_names_by_hand') or {}).items()
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes))
        },
    )
    meta_doc = dict(
        schema=step_series.get('schema', 'trajectory.candidate_step_series.v2'),
        n_steps=int(step_series.get('n_steps', 0)),
        start_step=int(step_series.get('start_step', 0)),
        window_s=list(step_series.get('window_s') or [0.0, 0.0]),
        hands=list(step_series.get('hands') or ()),
        tracked_entities=list(step_series.get('tracked_entities') or ()),
        static_entities=list(step_series.get('static_entities') or ()),
        lookup=json_lookup,
        phase_contract=unfreeze_for_json(step_series.get('phase_contract')),
        pass1_meta={
            h: {k: unfreeze_for_json(v) for k, v in trk.items() if not isinstance(v, np.ndarray)}
            for h, trk in (step_series.get('pass1_hand_tracks') or {}).items()
            if isinstance(trk, Mapping)
        },
        contact_strings=dict(
            hand_side=list(ct.get('hand_side') or ()),
            hand_region=list(ct.get('hand_region') or ()),
            hand_geom=list(ct.get('hand_geom') or ()),
            obj_entity=list(ct.get('obj_entity') or ()),
            obj_subgeom=list(ct.get('obj_subgeom') or ()),
        ),
        passive_joint_types=passive_meta,
        array_index=array_index,
    )
    tmp_meta = out_dir / f'.STEP_SERIES_META.{os.getpid()}.{threading.get_ident()}.json.tmp'
    tmp_meta.write_text(json.dumps(meta_doc, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp_meta, meta_path)
    return dict(step_series_npz=str(npz_path), step_series_meta=str(meta_path))


def load_step_series(directory: str | Path) -> dict[str, Any]:
    """Load persisted compact ``STEP_SERIES.npz`` + ``STEP_SERIES_META.json`` (rejecting any symlinks)."""
    in_dir = Path(directory)
    if in_dir.is_symlink():
        raise PermissionError(f'Symlink forbidden for step_series directory: {in_dir}')
    npz_path = in_dir / 'STEP_SERIES.npz'
    meta_path = in_dir / 'STEP_SERIES_META.json'
    if npz_path.is_symlink():
        raise PermissionError(f'Symlink forbidden for STEP_SERIES.npz: {npz_path}')
    if meta_path.is_symlink():
        raise PermissionError(f'Symlink forbidden for STEP_SERIES_META.json: {meta_path}')
    meta_doc = json.loads(meta_path.read_text(encoding='utf-8'))
    with np.load(npz_path, allow_pickle=False) as z:
        arrs = {k: np.array(z[k], copy=True) for k in z.files}

    wk: dict[str, dict[str, Any]] = {}
    p1: dict[str, dict[str, Any]] = {h: dict(m) for h, m in (meta_doc.get('pass1_meta') or {}).items()}
    objs: dict[str, dict[str, Any]] = {}
    pjs: dict[str, dict[str, Any]] = {
        str(jn): {'joint_type': str(jt)}
        for jn, jt in (meta_doc.get('passive_joint_types') or {}).items()
    }
    ct: dict[str, Any] = dict(meta_doc.get('contact_strings') or {})
    arr_index = meta_doc.get('array_index') or {}

    for key, val in arrs.items():
        spec = arr_index.get(key)
        if isinstance(spec, (list, tuple)) and len(spec) == 3:
            grp, owner, sub = str(spec[0]), str(spec[1]), str(spec[2])
            if grp == 'wk':
                wk.setdefault(owner, {})[sub] = val
            elif grp == 'p1':
                p1.setdefault(owner, {})[sub] = val
            elif grp == 'obj':
                objs.setdefault(owner, {})[sub] = val
            elif grp == 'pj':
                pjs.setdefault(owner, {})[sub] = val
            elif grp == 'ct':
                ct[sub] = val
        elif key.startswith('wk__'):
            _, h, sub = key.split('__', 2)
            wk.setdefault(h, {})[sub] = val
        elif key.startswith('p1__'):
            _, h, sub = key.split('__', 2)
            p1.setdefault(h, {})[sub] = val
        elif key.startswith('obj__'):
            _, eid, sub = key.split('__', 2)
            objs.setdefault(eid, {})[sub] = val
        elif key.startswith('ct__'):
            ct[key[4:]] = val

    lkp_raw = meta_doc.get('lookup') or {}
    lookup = dict(
        hands=list(lkp_raw.get('hands') or ()),
        geom_region_map={int(k): tuple(v) for k, v in (lkp_raw.get('geom_region_map') or {}).items()},
        body_region_map=dict(lkp_raw.get('body_region_map') or {}),
        geom_names={int(k): str(v) for k, v in (lkp_raw.get('geom_names') or {}).items()},
        joint_names_by_hand={
            str(k): [str(n) for n in v]
            for k, v in (lkp_raw.get('joint_names_by_hand') or {}).items()
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes))
        },
    )
    out = dict(
        schema=meta_doc.get('schema', 'trajectory.candidate_step_series.v2'),
        n_steps=int(meta_doc.get('n_steps', 0)),
        start_step=int(meta_doc.get('start_step', 0)),
        window_s=list(meta_doc.get('window_s') or [0.0, 0.0]),
        times_s=arrs.get('times_s', np.zeros((0,), dtype=np.float64)),
        reference_times_s=arrs.get('reference_times_s', np.zeros((0,), dtype=np.float64)),
        hands=list(meta_doc.get('hands') or ()),
        tracked_entities=list(meta_doc.get('tracked_entities') or ()),
        static_entities=list(meta_doc.get('static_entities') or ()),
        lookup=lookup,
        wrist_kinematics_steps=wk,
        pass1_hand_tracks=p1,
        phase_contract=meta_doc.get('phase_contract'),
        objects_poses=objs,
        contact_table=ct,
    )
    if 'step_max_self_pen_mm' in arrs:
        out['step_max_self_pen_mm'] = arrs['step_max_self_pen_mm']
    if 'step_max_obj_table_pen_mm' in arrs:
        out['step_max_obj_table_pen_mm'] = arrs['step_max_obj_table_pen_mm']
    if 'state_integration' in arrs:
        out['state_integration'] = arrs['state_integration']
    if 'state_ctrl' in arrs:
        out['state_ctrl'] = arrs['state_ctrl']
    if pjs:
        out['passive_joints'] = pjs
    return out


_CONTACT_ROW_KEYS: tuple[str, ...] = (
    'hand_side',
    'hand_region',
    'hand_geom',
    'obj_entity',
    'obj_subgeom',
    'hand_geom_id',
    'obj_geom_id',
    'normal_force_n',
    'signed_distance_m',
    'pos_world',
    'body_local_pos_m',
    'tangential_relative_velocity_world_m_s',
    'tangential_velocity_known',
)


_CONTACT_REQUIRED_ROW_KEYS: tuple[str, ...] = (
    'hand_side',
    'hand_region',
    'hand_geom',
    'obj_entity',
    'obj_subgeom',
    'normal_force_n',
)


def _has_valid_contact_offsets(ct_in: Mapping[str, Any] | None, n_steps: int) -> bool:
    """Strictly verify sparse ``contact_table.step_offsets`` is integer, non-negative, monotone, and in-bounds."""
    if not isinstance(ct_in, Mapping) or isinstance(n_steps, bool) or n_steps < 0:
        return False
    raw_val = ct_in.get('step_offsets')
    if raw_val is None:
        return False
    try:
        arr_raw = np.asarray(raw_val)
    except (TypeError, ValueError):
        return False
    if arr_raw.dtype == np.bool_ or not np.issubdtype(arr_raw.dtype, np.integer):
        return False
    raw_offs = arr_raw.astype(np.int64, copy=False).reshape(-1)
    if raw_offs.size < n_steps + 1:
        return False
    offs = raw_offs[: n_steps + 1]
    if int(offs[0]) < 0:
        return False
    if n_steps > 0 and bool(np.any(np.diff(offs) < 0)):
        return False
    total_rows = int(offs[-1])
    if total_rows < 0:
        return False
    if total_rows > 0:
        for req_k in _CONTACT_REQUIRED_ROW_KEYS:
            v = ct_in.get(req_k)
            if isinstance(v, np.ndarray):
                if v.ndim < 1 or int(len(v)) < total_rows:
                    return False
            elif isinstance(v, (list, tuple)):
                if int(len(v)) < total_rows:
                    return False
            else:
                return False
        for k in _CONTACT_ROW_KEYS:
            if k in ct_in and ct_in[k] is not None:
                v = ct_in[k]
                if isinstance(v, np.ndarray):
                    if v.ndim < 1 or int(len(v)) < total_rows:
                        return False
                elif isinstance(v, (list, tuple)):
                    if int(len(v)) < total_rows:
                        return False
                else:
                    return False
    return True


def _slice_contact_table_by_indices(ct_in: Mapping[str, Any], indices: np.ndarray, n_avail: int) -> dict[str, Any]:
    """Slice sparse ``contact_table`` strictly to ``indices`` and rebase ``step_offsets`` from 0.

    Fail-closed: missing, non-monotone, negative, or out-of-bounds ``step_offsets`` returns ``{}``
    (never leaks un-sliced full-rollout rows or produces negative/out-of-bounds offsets).
    """
    n = int(indices.size)
    if n == 0:
        ct_out: dict[str, Any] = {'step_offsets': np.zeros((1,), dtype=np.int64)}
        for k, v in ct_in.items():
            if k == 'step_offsets':
                continue
            if isinstance(v, np.ndarray):
                ct_out[k] = v[:0]
            elif isinstance(v, (list, tuple)):
                ct_out[k] = []
            else:
                ct_out[k] = v
        return ct_out
    if not _has_valid_contact_offsets(ct_in, n_avail):
        return {}
    raw_offs = np.asarray(ct_in['step_offsets'], dtype=np.int64).reshape(-1)
    is_contiguous = bool(n > 0 and int(indices[-1] - indices[0] + 1) == n and (n == 1 or bool(np.all(np.diff(indices) == 1))))
    if is_contiguous:
        lo = int(indices[0])
        hi = int(indices[-1]) + 1
        c_start = int(raw_offs[lo])
        c_end = int(raw_offs[hi])
        ct_out = {'step_offsets': raw_offs[lo : hi + 1] - c_start}
        row_keys_set = set(_CONTACT_ROW_KEYS)
        for k, v in ct_in.items():
            if k == 'step_offsets':
                continue
            if k in row_keys_set and isinstance(v, np.ndarray):
                ct_out[k] = v[c_start:c_end]
            elif k in row_keys_set and isinstance(v, (list, tuple)):
                ct_out[k] = list(v[c_start:c_end])
            else:
                ct_out[k] = v
        return ct_out
    # Non-contiguous index subset (e.g. non-monotonic timestamps): gather exact rows per step.
    new_offs = np.empty(n + 1, dtype=np.int64)
    new_offs[0] = 0
    row_spans: list[int] = []
    for pos, ti in enumerate(indices):
        s0 = int(raw_offs[int(ti)])
        s1 = int(raw_offs[int(ti) + 1])
        row_spans.extend(range(s0, s1))
        new_offs[pos + 1] = len(row_spans)
    ct_out = {'step_offsets': new_offs}
    row_idx = np.asarray(row_spans, dtype=np.int64)
    row_keys_set = set(_CONTACT_ROW_KEYS)
    for k, v in ct_in.items():
        if k == 'step_offsets':
            continue
        if k in row_keys_set and isinstance(v, np.ndarray):
            ct_out[k] = v[row_idx] if row_idx.size > 0 else v[:0]
        elif k in row_keys_set and isinstance(v, (list, tuple)):
            ct_out[k] = [v[i] for i in row_spans]
        else:
            ct_out[k] = v
    return ct_out


def _slice_array_or_seq_by_indices(v: Any, indices: np.ndarray, n_avail: int) -> Any:
    n = int(indices.size)
    if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_avail:
        if n == 0:
            return v[:0]
        if int(indices[-1] - indices[0] + 1) == n and (n == 1 or bool(np.all(np.diff(indices) == 1))):
            return v[int(indices[0]) : int(indices[-1]) + 1]
        return v[indices]
    if isinstance(v, (list, tuple)) and len(v) == n_avail:
        return [v[int(i)] for i in indices]
    return v


def _slice_step_series_by_indices(step_series: Mapping[str, Any], indices: np.ndarray) -> dict[str, Any]:
    ref_ts = np.asarray(step_series.get('reference_times_s', ()), dtype=np.float64).reshape(-1)
    times_s = np.asarray(step_series.get('times_s', ()), dtype=np.float64).reshape(-1)
    n_avail = int(ref_ts.size) if ref_ts.size > 0 else int(times_s.size)
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size > 0:
        idx = idx[(idx >= 0) & (idx < n_avail)]
    n = int(idx.size)

    wk_in = step_series.get('wrist_kinematics_steps') or {}
    wk_out: dict[str, dict[str, Any]] = {}
    for h_side, hkin in wk_in.items():
        if not isinstance(hkin, Mapping):
            continue
        wk_out[str(h_side)] = {
            k: _slice_array_or_seq_by_indices(v, idx, n_avail)
            for k, v in hkin.items()
        }

    objs_in = step_series.get('objects_poses') or {}
    objs_out: dict[str, dict[str, Any]] = {}
    for eid, odict in objs_in.items():
        if not isinstance(odict, Mapping):
            continue
        objs_out[str(eid)] = {
            k: _slice_array_or_seq_by_indices(v, idx, n_avail)
            for k, v in odict.items()
        }

    ct_in = step_series.get('contact_table') or {}
    ct_out = _slice_contact_table_by_indices(ct_in, idx, n_avail) if isinstance(ct_in, Mapping) else {}

    out = dict(step_series)
    out['n_steps'] = int(n)
    out['start_step'] = int(step_series.get('start_step', 0)) + (int(idx[0]) if n > 0 else 0)
    out['times_s'] = _slice_array_or_seq_by_indices(times_s, idx, int(times_s.size)) if times_s.size == n_avail else (times_s[:0] if n == 0 else times_s)
    out['reference_times_s'] = _slice_array_or_seq_by_indices(ref_ts, idx, int(ref_ts.size)) if ref_ts.size == n_avail else (ref_ts[:0] if n == 0 else ref_ts)
    if n > 0:
        ts_eff = out['reference_times_s'] if out['reference_times_s'].size == n else out['times_s']
        if ts_eff.size == n:
            out['window_s'] = [float(np.min(ts_eff)), float(np.max(ts_eff))]
        else:
            out['window_s'] = []
    else:
        out['window_s'] = []
    out['wrist_kinematics_steps'] = wk_out
    out['objects_poses'] = objs_out
    pj_in = step_series.get('passive_joints')
    if isinstance(pj_in, Mapping) and pj_in:
        pj_out: dict[str, dict[str, Any]] = {}
        for jn, pdict in pj_in.items():
            if not isinstance(pdict, Mapping):
                continue
            pj_out[str(jn)] = {
                k: _slice_array_or_seq_by_indices(v, idx, n_avail)
                for k, v in pdict.items()
            }
        out['passive_joints'] = pj_out
    out['contact_table'] = ct_out
    for opt_k in ('step_max_self_pen_mm', 'step_max_obj_table_pen_mm', 'state_integration', 'state_ctrl'):
        v = step_series.get(opt_k)
        if v is not None:
            out[opt_k] = _slice_array_or_seq_by_indices(v, idx, n_avail)
    out.pop('diagnostics', None)
    return out


def slice_step_series_range(step_series: Mapping[str, Any], start_idx: int, end_idx: int) -> dict[str, Any]:
    """Return a strict view of ``step_series`` restricted to steps ``[start_idx:end_idx]``."""
    ref_ts = np.asarray(step_series.get('reference_times_s', ()), dtype=np.float64).reshape(-1)
    times_s = np.asarray(step_series.get('times_s', ()), dtype=np.float64).reshape(-1)
    n_avail = int(ref_ts.size) if ref_ts.size > 0 else int(times_s.size)
    lo = max(0, min(n_avail, int(start_idx)))
    hi = max(lo, min(n_avail, int(end_idx)))
    return _slice_step_series_by_indices(step_series, np.arange(lo, hi, dtype=np.int64))


def slice_step_series_window(
    step_series: Mapping[str, Any],
    w0: float,
    w1: float,
    *,
    eps_s: float = 1e-9,
) -> dict[str, Any]:
    """Return a strict view of ``step_series`` containing ONLY steps within closed interval ``[w0, w1]``."""
    if isinstance(w0, (bool, np.bool_)) or isinstance(w1, (bool, np.bool_)):
        raise ValueError(f"Invalid diagnostic time window ({w0!r}, {w1!r}): booleans are not valid timestamps")
    t0, t1 = float(w0), float(w1)
    if not (math.isfinite(t0) and math.isfinite(t1)) or t0 > t1:
        raise ValueError(f"Invalid diagnostic time window ({w0!r}, {w1!r}): expected finite w0 <= w1")
    ref_ts = np.asarray(step_series.get('reference_times_s', ()), dtype=np.float64).reshape(-1)
    if ref_ts.size == 0:
        ref_ts = np.asarray(step_series.get('times_s', ()), dtype=np.float64).reshape(-1)
    if ref_ts.size == 0:
        return _slice_step_series_by_indices(step_series, np.zeros((0,), dtype=np.int64))
    in_w = np.flatnonzero((ref_ts >= t0 - eps_s) & (ref_ts <= t1 + eps_s))
    return _slice_step_series_by_indices(step_series, in_w)


def slice_step_series_prefix(step_series: Mapping[str, Any], end_idx: int) -> dict[str, Any]:
    """Return a strict prefix view of ``step_series`` restricted to steps ``[:n]``."""
    return slice_step_series_range(step_series, 0, int(end_idx))


def _step_series_to_trace_rows(step_series: Mapping[str, Any], end_idx: int) -> list[dict[str, Any]]:
    times_s = np.asarray(step_series.get('times_s', ()), dtype=np.float64)
    ref_times = np.asarray(step_series.get('reference_times_s', times_s), dtype=np.float64)
    wk = step_series.get('wrist_kinematics_steps') or {}
    objs = step_series.get('objects_poses') or {}
    ct = step_series.get('contact_table') or {}
    offsets_valid = _has_valid_contact_offsets(ct, end_idx)
    offsets = np.asarray(ct.get('step_offsets', ()), dtype=np.int64).reshape(-1) if offsets_valid else np.zeros((0,), dtype=np.int64)
    hsides = ct.get('hand_side') or ()
    hregs = ct.get('hand_region') or ()
    hgeoms = ct.get('hand_geom') or ()
    oents = ct.get('obj_entity') or ()
    ogeoms = ct.get('obj_subgeom') or ()
    hgids = np.asarray(ct.get('hand_geom_id', ()), dtype=np.int32)
    ogids = np.asarray(ct.get('obj_geom_id', ()), dtype=np.int32)
    fns = np.asarray(ct.get('normal_force_n', ()), dtype=np.float64)
    sds = np.asarray(ct.get('signed_distance_m', ()), dtype=np.float64)
    pws = np.asarray(ct.get('pos_world', ()), dtype=np.float64)
    blps = np.asarray(ct.get('body_local_pos_m', ()), dtype=np.float64)
    tvs = np.asarray(ct.get('tangential_relative_velocity_world_m_s', ()), dtype=np.float64)
    tvks = np.asarray(ct.get('tangential_velocity_known', ()), dtype=bool)
    step_sp = np.asarray(step_series.get('step_max_self_pen_mm', ()), dtype=np.float64)
    step_op = np.asarray(step_series.get('step_max_obj_table_pen_mm', ()), dtype=np.float64)

    start_step = int(step_series.get('start_step', 0) or 0)
    rows: list[dict[str, Any]] = []
    for ti in range(end_idx):
        hands_obs: dict[str, Any] = {}
        for h_side, hkin in wk.items():
            he: dict[str, Any] = {}
            if isinstance(hkin.get('wrist_qpos_pos'), np.ndarray) and ti < len(hkin['wrist_qpos_pos']):
                he['wrist_position_world_m'] = hkin['wrist_qpos_pos'][ti]
            if isinstance(hkin.get('wrist_qpos_quat'), np.ndarray) and ti < len(hkin['wrist_qpos_quat']):
                he['wrist_quaternion_wxyz'] = hkin['wrist_qpos_quat'][ti]
            if isinstance(hkin.get('joint_qpos'), np.ndarray) and ti < len(hkin['joint_qpos']):
                he['q_actual'] = hkin['joint_qpos'][ti]
            if isinstance(hkin.get('joint_cmd'), np.ndarray) and ti < len(hkin['joint_cmd']):
                jc_row = hkin['joint_cmd'][ti]
                if jc_row.size > 0 and bool(np.any(np.isfinite(jc_row))):
                    he['q_command'] = jc_row
            wfn = hkin.get('wrist_force_norm_n')
            wtn = hkin.get('wrist_torque_norm_nm')
            has_wf = isinstance(wfn, np.ndarray) and ti < len(wfn) and math.isfinite(float(wfn[ti]))
            has_wt = isinstance(wtn, np.ndarray) and ti < len(wtn) and math.isfinite(float(wtn[ti]))
            if has_wf or has_wt:
                ww_rec: dict[str, Any] = dict(status='known')
                if has_wf:
                    ww_rec['force_norm_n'] = float(wfn[ti])
                if has_wt:
                    ww_rec['torque_norm_nm'] = float(wtn[ti])
                he['weld_wrench'] = ww_rec
            hands_obs[h_side] = he

        cmd_hands: dict[str, Any] = {}
        for h_side, hkin in wk.items():
            ce: dict[str, Any] = {}
            if isinstance(hkin.get('wrist_cmd_pos'), np.ndarray) and ti < len(hkin['wrist_cmd_pos']):
                wcp_row = hkin['wrist_cmd_pos'][ti]
                if wcp_row.size > 0 and bool(np.all(np.isfinite(wcp_row))):
                    ce['wrist_position_world_m'] = wcp_row
            if isinstance(hkin.get('wrist_cmd_quat'), np.ndarray) and ti < len(hkin['wrist_cmd_quat']):
                wcq_row = hkin['wrist_cmd_quat'][ti]
                if wcq_row.size > 0 and bool(np.all(np.isfinite(wcq_row))):
                    ce['wrist_quaternion_wxyz'] = wcq_row
            if isinstance(hkin.get('joint_cmd'), np.ndarray) and ti < len(hkin['joint_cmd']):
                jc_row = hkin['joint_cmd'][ti]
                if jc_row.size > 0 and bool(np.any(np.isfinite(jc_row))):
                    ce['q_command'] = jc_row
            if ce:
                cmd_hands[h_side] = ce

        objs_obs: dict[str, Any] = {}
        for eid, od in objs.items():
            oe: dict[str, Any] = {}
            if isinstance(od.get('actual_pos_m'), np.ndarray) and ti < len(od['actual_pos_m']):
                oe['pos_m'] = od['actual_pos_m'][ti]
            if isinstance(od.get('actual_quat_wxyz'), np.ndarray) and ti < len(od['actual_quat_wxyz']):
                oe['quat_wxyz'] = od['actual_quat_wxyz'][ti]
            objs_obs[eid] = oe

        obs_cs: list[dict[str, Any]] | None = [] if offsets_valid else None
        if offsets_valid and obs_cs is not None and offsets.size > ti + 1:
            for ci in range(int(offsets[ti]), int(offsets[ti + 1])):
                cd: dict[str, Any] = dict(
                    owners=[f'hand:{hsides[ci]}', str(oents[ci])],
                    geoms=[str(hgeoms[ci]), str(ogeoms[ci])],
                    geom_ids=[int(hgids[ci]) if ci < hgids.size else -1, int(ogids[ci]) if ci < ogids.size else -1],
                    hand_region=str(hregs[ci]),
                    normal_force_n=float(fns[ci]),
                    active_constraint=True,
                    _directed_from_step_series=True,
                )
                if sds.size > ci and math.isfinite(float(sds[ci])):
                    cd['signed_distance_m'] = float(sds[ci])
                if pws.ndim == 2 and ci < len(pws) and np.all(np.isfinite(pws[ci])):
                    cd['position_world_m'] = pws[ci]
                if blps.ndim == 2 and ci < len(blps) and np.all(np.isfinite(blps[ci])):
                    cd['body_local_pos_m'] = blps[ci]
                if tvks.size > ci and bool(tvks[ci]) and tvs.ndim == 2 and ci < len(tvs) and np.all(np.isfinite(tvs[ci])):
                    cd['tangential_relative_velocity_world_m_s'] = tvs[ci]
                obs_cs.append(cd)

        obs_dict: dict[str, Any] = dict(
            time_s=float(times_s[ti]) if ti < len(times_s) else 0.0,
            hands=hands_obs,
            object_states=objs_obs,
            contacts=obs_cs,
        )
        if step_sp.size > ti and math.isfinite(float(step_sp[ti])):
            obs_dict['max_self_pen_mm'] = float(step_sp[ti])
        if step_op.size > ti and math.isfinite(float(step_op[ti])):
            obs_dict['max_obj_table_pen_mm'] = float(step_op[ti])

        rows.append(dict(
            native_step=start_step + ti,
            local_step=ti,
            reference_time_s=float(ref_times[ti]) if ti < len(ref_times) else 0.0,
            observation=obs_dict,
            command=dict(hands=cmd_hands),
        ))
    return rows


def slice_step_series_and_compute_telemetry(
    step_series: Mapping[str, Any],
    commit_steps: int | None,
    *,
    include_lookahead_tail: bool = False,
    prev_boundary_rows: Sequence[Mapping[str, Any]] | None = None,
    ref_tracks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sub-second recomputation of segment telemetry strictly over ``[:commit_steps]``."""
    from .telemetry import compute_segment_telemetry

    if 'n_steps' in step_series and step_series['n_steps'] is not None:
        n_total = int(step_series['n_steps'])
    else:
        ref_ts = step_series.get('reference_times_s')
        n_total = 0 if ref_ts is None else len(ref_ts)
    if n_total <= 0:
        return compute_segment_telemetry([], include_lookahead_tail=False)
    eff_end = n_total if commit_steps is None else max(0, min(n_total, int(commit_steps)))
    all_rows = _step_series_to_trace_rows(step_series, n_total if include_lookahead_tail else eff_end)
    eff_ref_tracks = ref_tracks if ref_tracks is not None else step_series.get('pass1_hand_tracks')
    return compute_segment_telemetry(
        all_rows,
        ref_tracks=eff_ref_tracks,
        phase_contract=step_series.get('phase_contract'),
        commit_steps=eff_end,
        lookup=step_series.get('lookup'),
        tracked_entities=step_series.get('tracked_entities'),
        static_entities=step_series.get('static_entities'),
        include_lookahead_tail=include_lookahead_tail,
        prev_boundary_rows=prev_boundary_rows,
    )


def slice_step_series_window_and_compute_telemetry(
    step_series: Mapping[str, Any],
    w0: float,
    w1: float,
    *,
    eps_s: float = 1e-9,
    ref_tracks: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Slice ``step_series`` strictly to closed interval ``[w0, w1]`` and compute its telemetry.

    Returns ``(window_ss, window_telemetry)``. When no recorded steps fall inside ``[w0, w1]``,
    ``window_telemetry`` is ``None`` (never falls back to full-rollout telemetry).
    """
    window_ss = slice_step_series_window(step_series, w0, w1, eps_s=eps_s)
    n_win = int(window_ss.get('n_steps', 0) or 0)
    if n_win <= 0:
        return window_ss, None
    window_tel = slice_step_series_and_compute_telemetry(
        window_ss,
        n_win,
        include_lookahead_tail=False,
        ref_tracks=ref_tracks,
    )
    return window_ss, window_tel


__all__ = [
    '_extract_object_poses_from_rows',
    '_has_valid_contact_offsets',
    '_step_series_to_trace_rows',
    'build_candidate_step_series',
    'load_step_series',
    'save_step_series_npz',
    'slice_step_series_and_compute_telemetry',
    'slice_step_series_prefix',
    'slice_step_series_range',
    'slice_step_series_window',
    'slice_step_series_window_and_compute_telemetry',
]
