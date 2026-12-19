"""Pure MjModel embodiment card and objective phase-contract breakpoint extractors.

All values come directly from compiled ``mujoco.MjModel`` arrays and the scene's
``phase_contract`` timestamps: zero arbitrary constants, zero hardcoded names.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np


def build_embodiment_card(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a compact read-only physical summary directly from ``MjModel``."""
    grav = np.asarray(model.opt.gravity, dtype=np.float64)
    g_mag = float(np.linalg.norm(grav))

    chain_cards: list[dict[str, Any]] = []
    for c in chains:
        j_list: list[dict[str, Any]] = []
        jids = c.get('joint_ids') or ()
        jnames = c.get('joint_names') or ()
        aids = c.get('actuator_ids') or ()
        for jid, jname, aid in zip(jids, jnames, aids):
            jid_i = int(jid)
            aid_i = int(aid)
            j_entry: dict[str, Any] = {
                'name': str(jname),
                'range_rad': [
                    round(float(model.jnt_range[jid_i, 0]), 6),
                    round(float(model.jnt_range[jid_i, 1]), 6),
                ] if bool(model.jnt_limited[jid_i]) else None,
            }
            if 0 <= aid_i < int(model.nu):
                j_entry['kp'] = round(float(model.actuator_gainprm[aid_i, 0]), 6)
                j_entry['kv'] = round(float(-model.actuator_biasprm[aid_i, 2]), 6)
                j_entry['forcerange_nm'] = [
                    round(float(model.actuator_forcerange[aid_i, 0]), 6),
                    round(float(model.actuator_forcerange[aid_i, 1]), 6),
                ] if bool(model.actuator_forcelimited[aid_i]) else None
            j_list.append(j_entry)

        ebid = int(c.get('endpoint_body_id', -1))
        end_geoms: list[dict[str, Any]] = []
        if 0 <= ebid < int(model.nbody):
            gadr = int(model.body_geomadr[ebid])
            gnum = int(model.body_geomnum[ebid])
            for gid in range(gadr, gadr + gnum):
                if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
                    continue
                gname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f'geom_{gid}')
                end_geoms.append({
                    'name': gname,
                    'condim': int(model.geom_condim[gid]),
                    'friction': [round(float(x), 6) for x in model.geom_friction[gid, :3]],
                    'solref': [round(float(x), 6) for x in model.geom_solref[gid, :2]],
                    'solimp': [round(float(x), 6) for x in model.geom_solimp[gid, :5]],
                })

        chain_cards.append({
            'chain_id': str(c.get('chain_id') or ''),
            'side': str(c.get('side') or ''),
            'endpoint_body_name': str(c.get('endpoint_body_name') or ''),
            'joints': j_list,
            'endpoint_geoms': end_geoms,
        })

    free_type = int(mujoco.mjtJoint.mjJNT_FREE)
    dyn_bodies: list[dict[str, Any]] = []
    for bid in range(1, int(model.nbody)):
        if int(model.body_jntnum[bid]) < 1:
            continue
        jadr = int(model.body_jntadr[bid])
        if int(model.jnt_type[jadr]) != free_type:
            continue
        mass_kg = float(model.body_mass[bid])
        bname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f'body_{bid}')
        dyn_bodies.append({
            'name': bname,
            'body_id': bid,
            'mass_kg': round(mass_kg, 6),
            'weight_n': round(mass_kg * g_mag, 6),
        })

    return {
        'dt_s': round(float(model.opt.timestep), 6),
        'gravity_m_s2': [round(float(x), 6) for x in grav[:3]],
        'impratio': round(float(model.opt.impratio), 6),
        'chains': chain_cards,
        'dynamic_bodies': dyn_bodies,
    }


def _principal_axis_label(vec: np.ndarray) -> str | None:
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    idx = int(np.argmax(np.abs(vec)))
    sign = '+' if float(vec[idx]) >= 0.0 else '-'
    return f"{sign}{('x', 'y', 'z')[idx]}"


def _extract_joint_couplings(model: mujoco.MjModel) -> list[tuple[int, int, tuple[float, ...], float | None, float | None]]:
    """Collect active 1-DoF ``mjEQ_JOINT`` polynomial couplings ``q_dep - q_dep0 = sum(c_k * (q_src - q_src0)^k)``."""
    couplings: list[tuple[int, int, tuple[float, ...], float | None, float | None]] = []
    eq_joint = int(mujoco.mjtEq.mjEQ_JOINT)
    scalar_types = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    for e in range(int(model.neq)):
        if not bool(model.eq_active0[e]) or int(model.eq_type[e]) != eq_joint:
            continue
        j1 = int(model.eq_obj1id[e])
        j2 = int(model.eq_obj2id[e])
        if not (0 <= j1 < int(model.njnt) and 0 <= j2 < int(model.njnt)):
            continue
        if int(model.jnt_type[j1]) not in scalar_types or int(model.jnt_type[j2]) not in scalar_types:
            continue
        poly = tuple(float(model.eq_data[e, k]) for k in range(5))
        lo = float(model.jnt_range[j1, 0]) if bool(model.jnt_limited[j1]) else None
        hi = float(model.jnt_range[j1, 1]) if bool(model.jnt_limited[j1]) else None
        couplings.append((j1, j2, poly, lo, hi))
    return couplings


def build_chain_kinematics_summary(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Pure ``mj_kinematics`` per-chain actuator & positive-stroke endpoint summary in hand-root local frame.

    Strictly embodiment-agnostic: uses only anonymous ``chain_id`` and actuator IDs (zero body/joint names,
    zero anatomical or hardware-bound vocabulary, zero arbitrary thresholds).
    """
    if model is None or not chains:
        return {}
    data = mujoco.MjData(model)
    scalar_types = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    couplings = _extract_joint_couplings(model)
    qpos0 = np.asarray(model.qpos0, dtype=np.float64)

    def _endpoint_in_root_local(
        q_overrides: Mapping[int, float],
        root_bid: int,
        end_bid: int,
        *,
        active_jids: set[int],
    ) -> np.ndarray:
        data.qpos[:] = qpos0
        for jid_i, val in q_overrides.items():
            qadr = int(model.jnt_qposadr[jid_i])
            if 0 <= qadr < int(model.nq):
                data.qpos[qadr] = float(val)
        # Propagate MuJoCo mjEQ_JOINT relative couplings q1 - qpos0[j1] = poly(q2 - qpos0[j2])
        # iteratively so multi-hop couplings resolve in any XML declaration order.
        for _ in range(len(couplings)):
            changed = False
            for j1, j2, poly, j1_lo, j1_hi in couplings:
                if j1 in active_jids:
                    continue
                qadr1 = int(model.jnt_qposadr[j1])
                qadr2 = int(model.jnt_qposadr[j2])
                dif = float(data.qpos[qadr2]) - float(qpos0[qadr2])
                q1 = float(qpos0[qadr1]) + poly[0] + dif * (poly[1] + dif * (poly[2] + dif * (poly[3] + dif * poly[4])))
                if j1_lo is not None and j1_hi is not None and j1_hi >= j1_lo:
                    q1 = float(np.clip(q1, j1_lo, j1_hi))
                if abs(float(data.qpos[qadr1]) - q1) > 1e-12:
                    data.qpos[qadr1] = float(q1)
                    changed = True
            if not changed:
                break
        mujoco.mj_kinematics(model, data)
        p_end = np.asarray(data.xpos[end_bid], dtype=np.float64)
        p_root = np.asarray(data.xpos[root_bid], dtype=np.float64)
        r_root = np.asarray(data.xmat[root_bid], dtype=np.float64).reshape(3, 3)
        return r_root.T @ (p_end - p_root)

    out: dict[str, dict[str, Any]] = {}
    for ch in chains:
        cid = str(ch.get('chain_id') or '').strip()
        if not cid:
            continue
        root_bid = int(ch.get('root_body_id', 0))
        end_bid = int(ch.get('endpoint_body_id', -1))
        valid_bodies = (0 <= root_bid < int(model.nbody)) and (0 <= end_bid < int(model.nbody))
        jids = [int(j) for j in (ch.get('joint_ids') or ())]
        aids = [int(a) for a in (ch.get('actuator_ids') or ())]
        lows = list(ch.get('lower') or ())
        highs = list(ch.get('upper') or ())

        def _gear0(aid_val: int) -> float:
            if not (0 <= aid_val < int(model.nu)):
                return 1.0
            return float(model.actuator_gear[aid_val, 0]) if int(model.actuator_gear.shape[1]) > 0 else 1.0

        # Resolve per-joint finite sweep bounds (intersecting jnt_range with ctrlrange / gear when actuated).
        joint_bounds: dict[int, tuple[float, float]] = {}
        q_ref: dict[int, float] = {}
        q_mid: dict[int, float] = {}
        has_any_actuator = False
        live_actuated_jids: set[int] = set()
        for idx, jid_i in enumerate(jids):
            if not (0 <= jid_i < int(model.njnt)) or int(model.jnt_type[jid_i]) not in scalar_types:
                continue
            aid_i = aids[idx] if idx < len(aids) else -1
            is_act = 0 <= aid_i < int(model.nu)
            gear0 = _gear0(aid_i) if is_act else 1.0
            live_gear = is_act and math.isfinite(gear0) and abs(gear0) > 0.0
            if is_act:
                has_any_actuator = True
            if live_gear:
                live_actuated_jids.add(jid_i)
            lo, hi = -math.inf, math.inf
            if bool(model.jnt_limited[jid_i]):
                lo = max(lo, float(model.jnt_range[jid_i, 0]))
                hi = min(hi, float(model.jnt_range[jid_i, 1]))
            if live_gear and bool(model.actuator_ctrllimited[aid_i]):
                c0 = float(model.actuator_ctrlrange[aid_i, 0]) / gear0
                c1 = float(model.actuator_ctrlrange[aid_i, 1]) / gear0
                lo = max(lo, min(c0, c1))
                hi = min(hi, max(c0, c1))
            elif (not is_act) and idx < len(lows) and idx < len(highs):
                l_ch, h_ch = float(lows[idx]), float(highs[idx])
                if math.isfinite(l_ch):
                    lo = max(lo, l_ch)
                if math.isfinite(h_ch):
                    hi = min(hi, h_ch)
            q0 = float(qpos0[int(model.jnt_qposadr[jid_i])])
            if (not is_act or live_gear) and math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                joint_bounds[jid_i] = (lo, hi)
                q_ref[jid_i] = float(np.clip(q0, lo, hi))
                q_mid[jid_i] = 0.5 * (lo + hi)
            else:
                q_ref[jid_i] = q0
                q_mid[jid_i] = q0

        act_entries: list[dict[str, Any]] = []
        for idx, jid_i in enumerate(jids):
            aid_i = aids[idx] if idx < len(aids) else -1
            if not (0 <= aid_i < int(model.nu)):
                continue
            gear0 = _gear0(aid_i)
            live_gear = math.isfinite(gear0) and abs(gear0) > 0.0
            neg_gear = live_gear and gear0 < 0.0
            entry: dict[str, Any] = {
                'aid': aid_i,
                'kp': round(float(model.actuator_gainprm[aid_i, 0]), 4),
                'forcerange': [
                    round(float(model.actuator_forcerange[aid_i, 0]), 4),
                    round(float(model.actuator_forcerange[aid_i, 1]), 4),
                ] if bool(model.actuator_forcelimited[aid_i]) else None,
                'ctrlrange': [
                    round(float(model.actuator_ctrlrange[aid_i, 0]), 4),
                    round(float(model.actuator_ctrlrange[aid_i, 1]), 4),
                ] if bool(model.actuator_ctrllimited[aid_i]) else None,
            }
            if valid_bodies and live_gear and jid_i in joint_bounds:
                lo, hi = joint_bounds[jid_i]
                q_start, q_end = (hi, lo) if neg_gear else (lo, hi)
                best_dx: np.ndarray | None = None
                best_travel = -1.0
                best_pose = 'neutral'
                for pose_name, base_q in (('neutral', q_ref), ('mid', q_mid)):
                    qa = dict(base_q)
                    qb = dict(base_q)
                    qa[jid_i] = q_start
                    qb[jid_i] = q_end
                    pa = _endpoint_in_root_local(qa, root_bid, end_bid, active_jids={jid_i})
                    pb = _endpoint_in_root_local(qb, root_bid, end_bid, active_jids={jid_i})
                    dx = pb - pa
                    travel = float(np.linalg.norm(dx))
                    if travel > best_travel:
                        best_travel = travel
                        best_dx = dx
                        best_pose = pose_name
                if best_dx is not None and best_travel > 0.0:
                    u = best_dx / best_travel
                    entry['dir_local'] = [round(float(u[0]), 3), round(float(u[1]), 3), round(float(u[2]), 3)]
                    entry['axis'] = _principal_axis_label(u)
                    entry['travel_mm'] = round(best_travel * 1000.0, 1)
                    if best_pose == 'mid':
                        entry['probe_pose'] = 'mid'
                else:
                    entry['dir_local'] = [0.0, 0.0, 0.0]
                    entry['axis'] = None
                    entry['travel_mm'] = 0.0
            elif valid_bodies and not live_gear:
                entry['dir_local'] = [0.0, 0.0, 0.0]
                entry['axis'] = None
                entry['travel_mm'] = 0.0
            act_entries.append(entry)

        # Full-chain positive stroke (all bounded live-actuated joints simultaneously from ctrl_lo -> ctrl_hi;
        # coupled passive joints follow their active mjEQ_JOINT polynomial automatically).
        stroke_dir_local: list[float] | None = None
        stroke_axis: str | None = None
        stroke_travel_mm: float | None = None
        sweep_jids = (
            [j for j in joint_bounds if j in live_actuated_jids]
            if has_any_actuator
            else list(joint_bounds)
        )
        if valid_bodies and sweep_jids:
            q_lo = dict(q_ref)
            q_hi = dict(q_ref)
            jid_to_aid = {
                jids[i]: aids[i]
                for i in range(len(jids))
                if i < len(aids) and 0 <= aids[i] < int(model.nu)
            }
            for jid_i in sweep_jids:
                lo, hi = joint_bounds[jid_i]
                aid_i = jid_to_aid.get(jid_i, -1)
                gear0 = _gear0(aid_i) if 0 <= aid_i < int(model.nu) else 1.0
                if math.isfinite(gear0) and gear0 < 0.0:
                    q_lo[jid_i], q_hi[jid_i] = hi, lo
                else:
                    q_lo[jid_i], q_hi[jid_i] = lo, hi
            active_set = set(sweep_jids)
            p_lo = _endpoint_in_root_local(q_lo, root_bid, end_bid, active_jids=active_set)
            p_hi = _endpoint_in_root_local(q_hi, root_bid, end_bid, active_jids=active_set)
            dx_chain = p_hi - p_lo
            norm_chain = float(np.linalg.norm(dx_chain))
            stroke_travel_mm = round(norm_chain * 1000.0, 1)
            if norm_chain > 0.0:
                u_chain = dx_chain / norm_chain
                stroke_dir_local = [round(float(u_chain[0]), 3), round(float(u_chain[1]), 3), round(float(u_chain[2]), 3)]
                stroke_axis = _principal_axis_label(u_chain)
            else:
                stroke_dir_local = [0.0, 0.0, 0.0]
        elif valid_bodies and has_any_actuator and not live_actuated_jids:
            stroke_dir_local = [0.0, 0.0, 0.0]
            stroke_axis = None
            stroke_travel_mm = 0.0

        out[cid] = {
            'frame': 'root_local',
            'stroke_dir_local': stroke_dir_local,
            'stroke_axis': stroke_axis,
            'stroke_travel_mm': stroke_travel_mm,
            'actuators': act_entries,
        }
    return out


def extract_phase_breakpoints_s(phase_contract: Mapping[str, Any] | None) -> list[float]:
    """Extract sorted unique finite timestamp boundaries from a ``phase_contract``."""
    if not isinstance(phase_contract, Mapping):
        return []
    pts: set[float] = set()

    def _collect(item: Any) -> None:
        if isinstance(item, Mapping):
            for key in ('reference_times_s', 'time_range_s', 'window_s'):
                rng = item.get(key)
                if isinstance(rng, (list, tuple)) and len(rng) == 2:
                    for raw in rng:
                        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                            pts.add(round(float(raw), 6))
            for key in ('phases', 'interactions', 'entities'):
                sub = item.get(key)
                if isinstance(sub, Mapping):
                    for v in sub.values():
                        _collect(v)
                elif isinstance(sub, (list, tuple)):
                    for v in sub:
                        _collect(v)
        elif isinstance(item, (list, tuple)):
            for v in item:
                _collect(v)

    _collect(phase_contract)
    return sorted(pts)


__all__ = ['build_chain_kinematics_summary', 'build_embodiment_card', 'extract_phase_breakpoints_s']
