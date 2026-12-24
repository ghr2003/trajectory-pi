"""Raw zero-threshold in-hand stability and dimensionless contact-load observability.

Computes purely physical observables directly from MuJoCo step_series and MjModel:
- Per contacted dynamic object: body mass, total hand-object contact normal force,
  dimensionless force-to-weight ratio ``F_n / (m_obj * ||g||)``, and relative in-hand
  angular speed ``||omega_obj - omega_hand||`` (deg/s) during sustained contact.
- Per hand: raw commanded-vs-actual joint tracking error and peak-to-peak oscillation
  amplitude ``max(q_err) - min(q_err)``.

Zero arbitrary pass/fail thresholds, zero hardware-bound verbs, zero object hardcoding.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import mujoco
import numpy as np

from .candidate import UNMEASURED, _STATIC_ENV_OWNERS
from .kinematics_math import quat_rotvec_diff_wxyz


def resolve_object_weight_n(
    model: mujoco.MjModel | None,
    obj_entity: str,
    *,
    obj_geom_ids: set[int] | None = None,
    model_meta: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None]:
    """Resolve ``(body_mass_kg, weight_n)`` directly from ``model.body_mass`` and ``model.opt.gravity``."""
    if model is None:
        return None, None
    g_mag = float(np.linalg.norm(np.asarray(model.opt.gravity, dtype=np.float64)))
    if not (math.isfinite(g_mag) and g_mag > 0.0):
        return None, None

    bid: int | None = None
    if obj_geom_ids:
        for gid in sorted(obj_geom_ids):
            if 0 <= int(gid) < int(model.ngeom):
                cand_bid = int(model.geom_bodyid[int(gid)])
                if 0 < cand_bid < int(model.nbody):
                    bid = cand_bid
                    break

    if bid is None:
        clean = str(obj_entity).strip().removeprefix('object:')
        if clean:
            for cand_name in (clean, f'rgb_entity_{clean}'):
                found = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cand_name))
                if found > 0:
                    bid = found
                    break
            if bid is None and isinstance(model_meta, Mapping):
                objs = model_meta.get('objects')
                if isinstance(objs, (list, tuple)):
                    for ent in objs:
                        if isinstance(ent, Mapping) and str(ent.get('id') or '') == clean and ent.get('body_id') is not None:
                            cand_bid = int(ent['body_id'])
                            if 0 < cand_bid < int(model.nbody):
                                bid = cand_bid
                                break
            if bid is None:
                try:
                    from .kin_api import _resolve_body_or_geom

                    cand_bid, _ = _resolve_body_or_geom(model, clean, model_meta=model_meta)
                    if 0 < cand_bid < int(model.nbody):
                        bid = cand_bid
                except (KeyError, ValueError, TypeError):
                    pass

    if bid is None or not (0 < bid < int(model.nbody)):
        return None, None
    mass_kg = float(model.body_mass[bid])
    if not (math.isfinite(mass_kg) and mass_kg > 0.0):
        return None, None
    return mass_kg, mass_kg * g_mag


def compute_in_hand_stability(
    step_series: Mapping[str, Any] | None,
    *,
    model: mujoco.MjModel | None = None,
    model_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute raw in-hand stability and force-to-weight metrics over a rollout ``step_series``."""
    if not isinstance(step_series, Mapping):
        return {'by_object': {}, 'by_hand': {}, 'status': UNMEASURED}

    times_raw = step_series.get('times_s')
    if not isinstance(times_raw, np.ndarray) or times_raw.size == 0:
        return {'by_object': {}, 'by_hand': {}, 'status': UNMEASURED}
    times_s = np.asarray(times_raw, dtype=np.float64).reshape(-1)
    T = int(times_s.size)

    static_set = set(str(e) for e in (step_series.get('static_entities') or ())) | _STATIC_ENV_OWNERS
    ct = step_series.get('contact_table') if isinstance(step_series.get('contact_table'), Mapping) else {}
    offsets = ct.get('step_offsets')
    c_hand = ct.get('hand_side') or ()
    c_obj = ct.get('obj_entity') or ()
    c_ogid = ct.get('obj_geom_id')
    c_fn = ct.get('normal_force_n')

    wk = step_series.get('wrist_kinematics_steps') if isinstance(step_series.get('wrist_kinematics_steps'), Mapping) else {}
    obj_poses = step_series.get('objects_poses') if isinstance(step_series.get('objects_poses'), Mapping) else {}

    # Aggregate per-step total normal force per (object, hand) and track object geom IDs.
    step_obj_hand_fn: dict[str, dict[int, dict[str, float]]] = {}
    obj_gids: dict[str, set[int]] = {}
    if isinstance(offsets, np.ndarray) and offsets.size >= T + 1 and c_fn is not None:
        fn_arr = np.asarray(c_fn, dtype=np.float64).reshape(-1)
        ogid_arr = np.asarray(c_ogid, dtype=np.int64).reshape(-1) if c_ogid is not None else None
        n_rows = min(len(c_hand), len(c_obj), fn_arr.size)
        for ti in range(T):
            s0 = int(offsets[ti])
            s1 = min(int(offsets[ti + 1]), n_rows)
            for idx in range(s0, s1):
                fn_val = float(fn_arr[idx])
                if not (math.isfinite(fn_val) and fn_val > 0.0):
                    continue
                oid = str(c_obj[idx])
                if not oid or oid.startswith('hand:') or oid in static_set:
                    continue
                hside = str(c_hand[idx])
                if not hside:
                    continue
                per_step = step_obj_hand_fn.setdefault(oid, {})
                per_h = per_step.setdefault(ti, {})
                per_h[hside] = per_h.get(hside, 0.0) + fn_val
                if ogid_arr is not None and idx < ogid_arr.size and int(ogid_arr[idx]) >= 0:
                    obj_gids.setdefault(oid, set()).add(int(ogid_arr[idx]))

    by_object: dict[str, dict[str, Any]] = {}
    for oid in sorted(step_obj_hand_fn.keys()):
        per_step = step_obj_hand_fn[oid]
        step_forces = [sum(hmap.values()) for hmap in per_step.values()]
        if not step_forces:
            continue
        f_arr = np.asarray(step_forces, dtype=np.float64)
        peak_fn = float(np.max(f_arr))
        p95_fn = float(np.percentile(f_arr, 95.0))

        mass_kg, weight_n = resolve_object_weight_n(
            model, oid, obj_geom_ids=obj_gids.get(oid), model_meta=model_meta
        )
        if weight_n is not None and weight_n > 0.0:
            peak_ftw: Any = round(peak_fn / weight_n, 4)
            p95_ftw: Any = round(p95_fn / weight_n, 4)
            mass_out: Any = round(mass_kg, 6) if mass_kg is not None else UNMEASURED
        else:
            peak_ftw = UNMEASURED
            p95_ftw = UNMEASURED
            mass_out = UNMEASURED

        # Relative angular velocity ||omega_obj - omega_hand|| across consecutive contact steps with dominant hand.
        rel_ang_deg_s: list[float] = []
        op_doc = obj_poses.get(oid) if isinstance(obj_poses.get(oid), Mapping) else None
        q_obj_all = op_doc.get('actual_quat_wxyz') if isinstance(op_doc, Mapping) else None
        if isinstance(q_obj_all, np.ndarray) and q_obj_all.ndim == 2 and q_obj_all.shape[0] >= T and q_obj_all.shape[1] == 4:
            dom_hand_by_step = {
                ti: max(hmap.items(), key=lambda kv: kv[1])[0]
                for ti, hmap in per_step.items()
            }
            for ti in sorted(dom_hand_by_step.keys()):
                if (ti + 1) not in dom_hand_by_step:
                    continue
                h_cur = dom_hand_by_step[ti]
                if dom_hand_by_step[ti + 1] != h_cur:
                    continue
                dt = float(times_s[ti + 1] - times_s[ti])
                if not (math.isfinite(dt) and dt > 1e-12):
                    continue
                hkin = wk.get(h_cur) if isinstance(wk.get(h_cur), Mapping) else None
                q_hand_all = hkin.get('wrist_qpos_quat') if isinstance(hkin, Mapping) else None
                if not (isinstance(q_hand_all, np.ndarray) and q_hand_all.ndim == 2 and q_hand_all.shape[0] > ti + 1 and q_hand_all.shape[1] == 4):
                    continue
                qo0, qo1 = q_obj_all[ti], q_obj_all[ti + 1]
                qh0, qh1 = q_hand_all[ti], q_hand_all[ti + 1]
                if not (
                    np.all(np.isfinite(qo0)) and np.all(np.isfinite(qo1))
                    and np.all(np.isfinite(qh0)) and np.all(np.isfinite(qh1))
                ):
                    continue
                if (
                    float(np.linalg.norm(qo0)) <= 1e-12 or float(np.linalg.norm(qo1)) <= 1e-12
                    or float(np.linalg.norm(qh0)) <= 1e-12 or float(np.linalg.norm(qh1)) <= 1e-12
                ):
                    continue
                w_obj = quat_rotvec_diff_wxyz(qo1, qo0) / dt
                w_hand = quat_rotvec_diff_wxyz(qh1, qh0) / dt
                rel_rad_s = float(np.linalg.norm(w_obj - w_hand))
                if math.isfinite(rel_rad_s):
                    rel_ang_deg_s.append(math.degrees(rel_rad_s))

        if rel_ang_deg_s:
            ang_arr = np.asarray(rel_ang_deg_s, dtype=np.float64)
            ang_p95: Any = round(float(np.percentile(ang_arr, 95.0)), 4)
            ang_max: Any = round(float(np.max(ang_arr)), 4)
        else:
            ang_p95 = UNMEASURED
            ang_max = UNMEASURED

        by_object[oid] = {
            'body_mass_kg': mass_out,
            'contact_steps': int(len(step_forces)),
            'contact_step_pairs': int(len(rel_ang_deg_s)),
            'peak_force_n': round(peak_fn, 4),
            'p95_force_n': round(p95_fn, 4),
            'peak_force_to_weight_ratio': peak_ftw,
            'p95_force_to_weight_ratio': p95_ftw,
            'in_hand_ang_vel_deg_s_p95': ang_p95,
            'in_hand_ang_vel_deg_s_max': ang_max,
        }

    # Per-hand raw joint tracking error & peak-to-peak oscillation (q_actual - q_cmd).
    by_hand: dict[str, dict[str, Any]] = {}
    for side in sorted(wk.keys()):
        hkin = wk.get(side)
        if not isinstance(hkin, Mapping):
            continue
        jq = hkin.get('joint_qpos')
        jc = hkin.get('joint_cmd')
        if not (isinstance(jq, np.ndarray) and isinstance(jc, np.ndarray) and jq.ndim == 2 and jc.ndim == 2):
            continue
        n_t = min(jq.shape[0], jc.shape[0])
        n_j = min(jq.shape[1], jc.shape[1])
        if n_t == 0 or n_j == 0:
            continue
        err = jq[:n_t, :n_j] - jc[:n_t, :n_j]
        fin = np.isfinite(err)
        if not np.any(fin):
            continue
        abs_fin = np.abs(err[fin])
        osc_pp_per_j = []
        for ji in range(n_j):
            col = err[:, ji]
            col_fin = col[np.isfinite(col)]
            osc_pp_per_j.append(float(np.max(col_fin) - np.min(col_fin)) if col_fin.size >= 2 else 0.0)
        worst_ji = int(np.argmax(osc_pp_per_j)) if osc_pp_per_j else 0
        by_hand[str(side)] = {
            'max_abs_q_err_rad': round(float(np.max(abs_fin)), 6),
            'p95_abs_q_err_rad': round(float(np.percentile(abs_fin, 95.0)), 6),
            'max_q_err_osc_pp_rad': round(float(max(osc_pp_per_j)) if osc_pp_per_j else 0.0, 6),
            'worst_osc_joint_index': worst_ji,
        }

    # Per-passive-joint raw excursion and speed observations (zero pass/fail thresholds).
    by_passive_joint: dict[str, dict[str, Any]] = {}
    pj_map = step_series.get('passive_joints') if isinstance(step_series.get('passive_joints'), Mapping) else {}
    for jname in sorted(pj_map.keys()):
        entry = pj_map.get(jname)
        if not isinstance(entry, Mapping):
            continue
        qp = entry.get('qpos')
        if not isinstance(qp, np.ndarray) or qp.size == 0:
            continue
        fin_q = qp[np.isfinite(qp)]
        if fin_q.size == 0:
            continue
        qv = entry.get('qvel')
        fin_v = qv[np.isfinite(qv)] if (isinstance(qv, np.ndarray) and qv.size > 0) else np.zeros((0,), dtype=np.float64)
        by_passive_joint[str(jname)] = {
            'joint_type': str(entry.get('joint_type') or 'unknown'),
            'qpos_start': round(float(fin_q[0]), 6),
            'qpos_end': round(float(fin_q[-1]), 6),
            'qpos_min': round(float(np.min(fin_q)), 6),
            'qpos_max': round(float(np.max(fin_q)), 6),
            'qpos_delta': round(float(fin_q[-1] - fin_q[0]), 6),
            'peak_abs_qvel': round(float(np.max(np.abs(fin_v))), 6) if fin_v.size > 0 else UNMEASURED,
        }

    status = 'measured' if (by_object or by_hand or by_passive_joint) else UNMEASURED
    out: dict[str, Any] = {'by_object': by_object, 'by_hand': by_hand, 'status': status}
    if by_passive_joint:
        out['by_passive_joint'] = by_passive_joint
    return out


__all__ = ['compute_in_hand_stability', 'resolve_object_weight_n']
