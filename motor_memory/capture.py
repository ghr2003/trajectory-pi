"""M11.0 zero-extra-simulation side-channel capture and unified MicroBundle packaging."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from workbench.kinematics_math import quat_wxyz_to_mat3

UNKNOWN = 'unknown'


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or val == UNKNOWN or val == 'unmeasured':
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _finite_vec3(val: Any) -> np.ndarray | None:
    if val is None or val == UNKNOWN or val == 'unmeasured':
        return None
    try:
        arr = np.asarray(val, dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return None
    return arr if np.all(np.isfinite(arr)) else None


def _pose_from_obs_entry(entry: Mapping[str, Any] | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not isinstance(entry, Mapping):
        return None, None
    rm4 = entry.get('root_pose') if entry.get('root_pose') is not None else entry.get('root_mat4')
    if rm4 is not None:
        try:
            m4 = np.asarray(rm4, dtype=np.float64)
            if m4.shape == (4, 4) and np.all(np.isfinite(m4)):
                return m4[:3, 3].copy(), m4[:3, :3].copy()
        except (TypeError, ValueError):
            pass
    pos = None
    for pk in ('wrist_position_world_m', 'pos_m', 'wrist_pos', 'pos'):
        if entry.get(pk) is not None:
            pos = _finite_vec3(entry.get(pk))
            if pos is not None:
                break
    rot = None
    for qk in ('wrist_quaternion_wxyz', 'quat_wxyz', 'wrist_quat_wxyz', 'quat'):
        if entry.get(qk) is not None:
            try:
                q = np.asarray(entry.get(qk), dtype=np.float64).reshape(4)
                if np.all(np.isfinite(q)) and np.linalg.norm(q) > 1e-12:
                    rot = quat_wxyz_to_mat3(q)
                    break
            except (TypeError, ValueError):
                pass
    return pos, rot


def _pose_from_cmd(cmd: Mapping[str, Any] | None, hand_side: str, hand_idx: int) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if not isinstance(cmd, Mapping):
        return None, None, None
    pos = None
    rot = None
    q_cmd = None
    hands_m = cmd.get('hands')
    if isinstance(hands_m, Mapping) and isinstance(hands_m.get(hand_side), Mapping):
        ch = hands_m[hand_side]
        pos, rot = _pose_from_obs_entry(ch)
        for uk in ('q_command', 'actuator_target', 'ctrl'):
            if ch.get(uk) is not None:
                try:
                    q_cmd = np.asarray(ch[uk], dtype=np.float64).reshape(-1)
                    break
                except (TypeError, ValueError):
                    pass
    if pos is None and isinstance(cmd.get('wrist_position_world_m'), (list, tuple, np.ndarray)):
        wp = cmd['wrist_position_world_m']
        if hand_idx < len(wp):
            pos = _finite_vec3(wp[hand_idx])
    if rot is None and isinstance(cmd.get('wrist_quaternion_wxyz'), (list, tuple, np.ndarray)):
        wq = cmd['wrist_quaternion_wxyz']
        if hand_idx < len(wq):
            try:
                q = np.asarray(wq[hand_idx], dtype=np.float64).reshape(4)
                if np.all(np.isfinite(q)) and np.linalg.norm(q) > 1e-12:
                    rot = quat_wxyz_to_mat3(q)
            except (TypeError, ValueError):
                pass
    if q_cmd is None:
        raw_u = cmd.get('actuator_target') if cmd.get('actuator_target') is not None else cmd.get('q_command')
        if raw_u is not None:
            try:
                q_cmd = np.asarray(raw_u, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                pass
    return pos, rot, q_cmd


@dataclass(frozen=True)
class CausalTransition:
    """Single aligned step ``s[k] -> u[k] -> s[k+1]``."""

    step_k: int
    reference_time_k: float
    actual_time_k: float
    reference_time_next: float
    actual_time_next: float
    state_k: Mapping[str, Any]
    control_k: Mapping[str, Any] | str
    state_next: Mapping[str, Any]


def align_causal_transitions(trace_rows: Sequence[Mapping[str, Any]]) -> list[CausalTransition]:
    """Align ``Scene.run`` rows strictly into ``s[k] -> u[k] -> s[k+1]`` transitions.

    ``bimanual.Scene.run`` yields ``N+1`` rows for ``N`` controls:
    - ``row[0]`` holds initial observation ``s[0]`` with ``applied_command=None``
    - ``row[k+1]`` holds ``applied_command=u[k]`` and post-step observation ``s[k+1]``
    """
    rows = [r for r in trace_rows if isinstance(r, Mapping)]
    if len(rows) < 2:
        return []

    first_cmd = rows[0].get('applied_command')
    if first_cmd is None and rows[0].get('command') is not None:
        # Fallback synthetic format where command[k] is attached on row[k]
        first_cmd = rows[0].get('command')
        cmd_on_next = False
    else:
        cmd_on_next = first_cmd is None

    transitions: list[CausalTransition] = []
    for k in range(len(rows) - 1):
        r_cur = rows[k]
        r_nxt = rows[k + 1]
        s_k = r_cur.get('observation') if isinstance(r_cur.get('observation'), Mapping) else {}
        s_nxt = r_nxt.get('observation') if isinstance(r_nxt.get('observation'), Mapping) else {}
        if cmd_on_next:
            u_raw = r_nxt.get('applied_command')
            if u_raw is None:
                u_raw = r_nxt.get('command')
        else:
            u_raw = r_cur.get('applied_command')
            if u_raw is None:
                u_raw = r_cur.get('command')
        u_k: Mapping[str, Any] | str = u_raw if isinstance(u_raw, Mapping) else UNKNOWN

        t_ref_k = _finite_float(r_cur.get('reference_time_s'))
        t_act_k = _finite_float(s_k.get('time_s'))
        if t_act_k is None:
            t_act_k = _finite_float(r_cur.get('actual_time_s'))
        t_ref_nxt = _finite_float(r_nxt.get('reference_time_s'))
        t_act_nxt = _finite_float(s_nxt.get('time_s'))
        if t_act_nxt is None:
            t_act_nxt = _finite_float(r_nxt.get('actual_time_s'))

        transitions.append(
            CausalTransition(
                step_k=k,
                reference_time_k=t_ref_k if t_ref_k is not None else float(k),
                actual_time_k=t_act_k if t_act_k is not None else (t_ref_k if t_ref_k is not None else float(k)),
                reference_time_next=t_ref_nxt if t_ref_nxt is not None else float(k + 1),
                actual_time_next=t_act_nxt if t_act_nxt is not None else (t_ref_nxt if t_ref_nxt is not None else float(k + 1)),
                state_k=s_k,
                control_k=u_k,
                state_next=s_nxt,
            )
        )
    return transitions


def _contact_belongs_to_hand(contact: Mapping[str, Any], hand_side: str) -> tuple[bool, int, int]:
    owners = contact.get('owners') or ()
    if len(owners) != 2:
        return False, -1, -1
    for idx, other in ((0, 1), (1, 0)):
        o_str = str(owners[idx] or '')
        if o_str == hand_side or o_str == f'hand:{hand_side}':
            other_str = str(owners[other] or '')
            if other_str != hand_side and other_str != f'hand:{hand_side}':
                return True, idx, other
    return False, -1, -1


def _detect_event_cut_step(
    transitions: Sequence[CausalTransition],
    *,
    first_failure: Mapping[str, Any] | None = None,
    max_window_steps: int = 128,
) -> int:
    """Locate primary physics-event boundary (first failure, unload drop, or first contact)."""
    n = len(transitions)
    if n == 0:
        return 0
    if isinstance(first_failure, Mapping) and str(first_failure.get('status') or 'none') not in ('none', ''):
        fail_t = _finite_float(first_failure.get('time_s'))
        if fail_t is not None:
            best_k = min(range(n), key=lambda i: abs(transitions[i].reference_time_k - fail_t))
            return max(0, min(n - 1, best_k))

    # Look for first contact onset or major load drop
    prev_fn = 0.0
    first_contact_k: int | None = None
    for k, tr in enumerate(transitions):
        clist = tr.state_next.get('contacts') or ()
        fn_tot = sum(max(0.0, _finite_float(c.get('normal_force_n')) or 0.0) for c in clist if isinstance(c, Mapping))
        if first_contact_k is None and fn_tot > 0.05:
            first_contact_k = k
        if prev_fn > 1.0 and fn_tot < 0.25 * prev_fn:
            return k
        prev_fn = max(prev_fn, fn_tot)

    if first_contact_k is not None:
        return first_contact_k
    return min(n - 1, max(0, min(n // 2, max_window_steps // 2)))


def _compute_hand_M_dyn(
    transitions: Sequence[CausalTransition],
    hand_side: str,
    hand_idx: int,
    *,
    cut_k: int,
    comparison_id: str | None = None,
) -> dict[str, Any]:
    """Compute signed contact-local dynamics ``M_dyn`` using true ``bimanual.py`` slip velocity."""
    if not transitions:
        return {
            'status': UNKNOWN,
            'total_normal_force_n': UNKNOWN,
            'weakest_opposing_load_share': UNKNOWN,
            'weakest_load_share_rate_hz': UNKNOWN,
            'wrist_cmd_linear_world': UNKNOWN,
            'wrist_cmd_angular_world': UNKNOWN,
            'wrist_cmd_contact_signed': UNKNOWN,
            'tangential_rel_velocity_world_m_s': UNKNOWN,
            'tangential_slip_speed_m_s': UNKNOWN,
            'rel_angular_velocity_world_rad_s': UNKNOWN,
            'rel_angular_velocity_contact_rad_s': UNKNOWN,
            'force_torque_contact': UNKNOWN,
            'friction_cone_state': UNKNOWN,
            'wrist_torque_world_nm': UNKNOWN,
            'comparison_id': comparison_id or UNKNOWN,
        }

    fn_series: list[float] = []
    min_share_series: list[float] = []
    dt_series: list[float] = []
    slip_vecs: list[list[float] | str] = []
    slip_speeds: list[float | str] = []
    rel_omega_world: list[list[float] | str] = []
    rel_omega_contact: list[list[float] | str] = []
    cmd_lin_world: list[list[float] | str] = []
    cmd_ang_world: list[list[float] | str] = []
    cmd_contact_signed: list[list[float] | str] = []
    ft_contact_list: list[list[float] | str] = []
    wrist_torque_list: list[list[float] | str] = []
    friction_states: list[dict[str, Any] | str] = []
    any_missing_slip = False
    any_contact = False

    prev_cmd_pos: np.ndarray | None = None
    prev_cmd_rot: np.ndarray | None = None

    for tr in transitions[: max(1, cut_k + 1)]:
        dt = max(1e-6, tr.actual_time_next - tr.actual_time_k)
        dt_series.append(dt)
        s_nxt = tr.state_next
        hands_nxt = s_nxt.get('hands') if isinstance(s_nxt.get('hands'), Mapping) else {}
        h_obs = hands_nxt.get(hand_side) if isinstance(hands_nxt.get(hand_side), Mapping) else {}

        # Hand command velocities (finite-diff over u[k])
        if isinstance(tr.control_k, Mapping):
            c_pos, c_rot, _ = _pose_from_cmd(tr.control_k, hand_side, hand_idx)
        else:
            c_pos, c_rot = None, None
        if c_pos is not None and prev_cmd_pos is not None:
            v_cmd = (c_pos - prev_cmd_pos) / dt
            cmd_lin_world.append(v_cmd.tolist())
        else:
            v_cmd = None
            cmd_lin_world.append(UNKNOWN)
        if c_rot is not None and prev_cmd_rot is not None:
            dR = c_rot @ prev_cmd_rot.T
            # Small-angle / exact logSO3 axial vector
            tr_val = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
            ang = math.acos(tr_val)
            if ang < 1e-9:
                w_cmd = np.zeros(3, dtype=np.float64)
            else:
                skew = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
                w_cmd = (ang / (2.0 * math.sin(ang))) * skew / dt
            cmd_ang_world.append(w_cmd.tolist())
        else:
            w_cmd = None
            cmd_ang_world.append(UNKNOWN)
        prev_cmd_pos = c_pos if c_pos is not None else prev_cmd_pos
        prev_cmd_rot = c_rot if c_rot is not None else prev_cmd_rot

        # Weld wrench / wrist torque (core/sim/wrist_wrench.py emits dict with 'torque_world_nm')
        ww = h_obs.get('weld_wrench') if isinstance(h_obs, Mapping) else None
        if isinstance(ww, Mapping):
            if str(ww.get('status') or 'known').lower() == 'unknown':
                wrist_torque_list.append(UNKNOWN)
            else:
                t_raw = ww.get('torque_world_nm') if ww.get('torque_world_nm') is not None else ww.get('torque_nm')
                tv = _finite_vec3(t_raw)
                wrist_torque_list.append(tv.tolist() if tv is not None else UNKNOWN)
        elif isinstance(ww, (list, tuple, np.ndarray)) and len(ww) >= 6:
            ww_arr = np.asarray(ww[:6], dtype=np.float64)
            wrist_torque_list.append(ww_arr[3:6].tolist() if np.all(np.isfinite(ww_arr)) else UNKNOWN)
        else:
            wrist_torque_list.append(UNKNOWN)

        # Contact aggregation for this hand
        clist = s_nxt.get('contacts') or ()
        step_fn = 0.0
        group_loads: dict[str, float] = {}
        best_c: Mapping[str, Any] | None = None
        best_fn = -1.0
        best_other_owner = ''

        for c in clist:
            if not isinstance(c, Mapping) or not c.get('active_constraint', True):
                continue
            ok, h_pos_idx, o_pos_idx = _contact_belongs_to_hand(c, hand_side)
            if not ok:
                continue
            fn = _finite_float(c.get('normal_force_n'))
            if fn is None or fn <= 0.0:
                continue
            any_contact = True
            step_fn += fn
            # Group by contact body/geom token (zero hardcoded anatomical names)
            bodies = c.get('bodies') or ()
            geoms = c.get('geoms') or ()
            grp = str(
                c.get('hand_region')
                or (bodies[h_pos_idx] if h_pos_idx < len(bodies) else None)
                or (geoms[h_pos_idx] if h_pos_idx < len(geoms) else None)
                or f'g_{h_pos_idx}'
            )
            group_loads[grp] = group_loads.get(grp, 0.0) + fn
            if fn > best_fn:
                best_fn = fn
                best_c = c
                owners = c.get('owners') or ()
                best_other_owner = str(owners[o_pos_idx] or '').removeprefix('object:')

        fn_series.append(step_fn)
        if step_fn > 0.0 and len(group_loads) >= 2:
            min_share_series.append(min(group_loads.values()) / step_fn)
        elif step_fn > 0.0 and len(group_loads) == 1:
            min_share_series.append(1.0)
        else:
            min_share_series.append(0.0)

        if best_c is None:
            slip_vecs.append(UNKNOWN)
            slip_speeds.append(UNKNOWN)
            rel_omega_world.append(UNKNOWN)
            rel_omega_contact.append(UNKNOWN)
            cmd_contact_signed.append(UNKNOWN)
            ft_contact_list.append(UNKNOWN)
            friction_states.append(UNKNOWN)
            continue

        # True tangential relative velocity from bimanual.py (NEVER fall back to 0 when missing!)
        tv = _finite_vec3(best_c.get('tangential_relative_velocity_world_m_s'))
        if tv is not None:
            slip_vecs.append(tv.tolist())
            slip_speeds.append(float(np.linalg.norm(tv)))
        else:
            any_missing_slip = True
            slip_vecs.append(UNKNOWN)
            slip_speeds.append(UNKNOWN)

        # Contact frame (3x3 rows: [normal, t1, t2])
        c_frame_raw = best_c.get('frame')
        c_mat: np.ndarray | None = None
        if isinstance(c_frame_raw, (list, tuple, np.ndarray)) and len(c_frame_raw) == 9:
            try:
                cm = np.asarray(c_frame_raw, dtype=np.float64).reshape(3, 3)
                if np.all(np.isfinite(cm)):
                    c_mat = cm
            except (TypeError, ValueError):
                pass

        # Object vs hand angular velocity difference
        w_hand = _finite_vec3(h_obs.get('angular_velocity_world_rad_s')) if isinstance(h_obs, Mapping) else None
        obj_states = s_nxt.get('object_states') if isinstance(s_nxt.get('object_states'), Mapping) else {}
        o_entry = obj_states.get(best_other_owner) if isinstance(obj_states.get(best_other_owner), Mapping) else None
        w_obj = _finite_vec3(o_entry.get('angular_velocity_world_rad_s')) if isinstance(o_entry, Mapping) else None
        if w_hand is not None and w_obj is not None:
            dw = w_obj - w_hand
            rel_omega_world.append(dw.tolist())
            rel_omega_contact.append((c_mat @ dw).tolist() if c_mat is not None else UNKNOWN)
        else:
            rel_omega_world.append(UNKNOWN)
            rel_omega_contact.append(UNKNOWN)

        if c_mat is not None and v_cmd is not None:
            v_loc = c_mat @ v_cmd
            w_n: float | str = float(np.dot(c_mat[0], w_cmd)) if w_cmd is not None else UNKNOWN
            cmd_contact_signed.append([float(v_loc[0]), float(v_loc[1]), float(v_loc[2]), w_n])
        else:
            cmd_contact_signed.append(UNKNOWN)

        ft_raw = best_c.get('force_torque_contact')
        if isinstance(ft_raw, (list, tuple, np.ndarray)) and len(ft_raw) == 6:
            try:
                ft_arr = np.asarray(ft_raw, dtype=np.float64)
                if np.all(np.isfinite(ft_arr)):
                    ft_contact_list.append(ft_arr.tolist())
                    mu_s = _finite_float(best_c.get('mu_slide'))
                    condim = best_c.get('condim')
                    if mu_s is not None and mu_s > 0.0 and ft_arr[0] > 1e-6:
                        ft_tang = float(math.hypot(ft_arr[1], ft_arr[2]))
                        friction_states.append({
                            'condim': condim if condim is not None else UNKNOWN,
                            'utilization': ft_tang / (mu_s * float(ft_arr[0])),
                            'normal_force_n': float(ft_arr[0]),
                            'tangential_force_n': ft_tang,
                        })
                    else:
                        friction_states.append({
                            'condim': condim if condim is not None else UNKNOWN,
                            'utilization': UNKNOWN,
                            'normal_force_n': float(ft_arr[0]),
                            'tangential_force_n': float(math.hypot(ft_arr[1], ft_arr[2])),
                        })
                else:
                    ft_contact_list.append(UNKNOWN)
                    friction_states.append(UNKNOWN)
            except (TypeError, ValueError):
                ft_contact_list.append(UNKNOWN)
                friction_states.append(UNKNOWN)
        else:
            ft_contact_list.append(UNKNOWN)
            friction_states.append(UNKNOWN)

    # Weakest group share rate
    share_rate: list[float] | str = UNKNOWN
    if len(min_share_series) >= 2:
        rates = [(min_share_series[i] - min_share_series[i - 1]) / dt_series[i] for i in range(1, len(min_share_series))]
        share_rate = rates

    # Latest valid contact snapshot vectors for transform compatibility
    last_slip_vec = next((v for v in reversed(slip_vecs) if v != UNKNOWN), UNKNOWN)
    last_rel_w = next((v for v in reversed(rel_omega_world) if v != UNKNOWN), UNKNOWN)
    last_cmd_lin = next((v for v in reversed(cmd_lin_world) if v != UNKNOWN), UNKNOWN)
    last_cmd_ang = next((v for v in reversed(cmd_ang_world) if v != UNKNOWN), UNKNOWN)
    last_ft = next((v for v in reversed(ft_contact_list) if v != UNKNOWN), UNKNOWN)
    last_wt = next((v for v in reversed(wrist_torque_list) if v != UNKNOWN), UNKNOWN)

    return {
        'status': 'measured' if (any_contact and not any_missing_slip) else ('partial_unknown' if any_contact else UNKNOWN),
        'total_normal_force_n': fn_series,
        'weakest_opposing_load_share': min_share_series if any_contact else UNKNOWN,
        'weakest_load_share_rate_hz': share_rate if any_contact else UNKNOWN,
        'wrist_cmd_linear_world': last_cmd_lin,
        'wrist_cmd_angular_world': last_cmd_ang,
        'wrist_cmd_contact_signed': cmd_contact_signed,
        'tangential_rel_velocity_world_m_s': last_slip_vec,
        'tangential_slip_speed_series_m_s': slip_speeds if any_contact else UNKNOWN,
        'rel_angular_velocity_world_rad_s': last_rel_w,
        'rel_angular_velocity_contact_rad_s': rel_omega_contact,
        'force_torque_contact': last_ft,
        'friction_cone_state': friction_states,
        'wrist_torque_world_nm': last_wt,
        'comparison_id': comparison_id or UNKNOWN,
    }


def _compute_hand_M_geo(
    transitions: Sequence[CausalTransition],
    hand_side: str,
    *,
    cut_k: int,
    local_points_m: np.ndarray | None = None,
    object_mass_kg: float | str = UNKNOWN,
) -> dict[str, Any]:
    """SE(3)-invariant local 3D geometry descriptor around contact/pre-aim patch."""
    pts: np.ndarray | None = None
    if local_points_m is not None:
        arr = np.asarray(local_points_m, dtype=np.float64).reshape(-1, 3)
        if arr.shape[0] >= 3 and np.all(np.isfinite(arr)):
            pts = arr

    normals: list[np.ndarray] = []
    if pts is None and transitions:
        # Derive local contact cloud from body_local_points_m & body_local_normals on object side
        cloud: list[np.ndarray] = []
        for tr in transitions[: max(1, cut_k + 1)]:
            for c in (tr.state_next.get('contacts') or ()):
                if not isinstance(c, Mapping):
                    continue
                ok, _, o_idx = _contact_belongs_to_hand(c, hand_side)
                if not ok:
                    continue
                blp = c.get('body_local_points_m')
                if isinstance(blp, (list, tuple, np.ndarray)) and o_idx < len(blp):
                    v = _finite_vec3(blp[o_idx])
                    if v is not None:
                        cloud.append(v)
                bln = c.get('body_local_normals')
                if isinstance(bln, (list, tuple, np.ndarray)) and o_idx < len(bln):
                    n = _finite_vec3(bln[o_idx])
                    if n is not None and np.linalg.norm(n) > 1e-12:
                        normals.append(n / np.linalg.norm(n))
        if len(cloud) >= 3:
            pts = np.stack(cloud, axis=0)

    if pts is None:
        return {
            'status': UNKNOWN,
            'eigenvalues_m2': UNKNOWN,
            'shape_ratios': UNKNOWN,
            'opposing_thickness_m': UNKNOWN,
            'normal_angle_hist': UNKNOWN,
            'ray_clearance_hist': UNKNOWN,
            'object_mass_kg': object_mass_kg,
        }

    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(pts) - 1)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    l1, l2, l3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
    denom = max(l1, 1e-12)
    ratios = [round(l2 / denom, 6), round(l3 / denom, 6)]

    # Opposing surface thickness estimate along smallest principal axis
    _, eigvecs = np.linalg.eigh(cov)
    minor_axis = eigvecs[:, 0]
    proj = centered @ minor_axis
    thickness_m = float(np.max(proj) - np.min(proj))

    # Outward normal angle histogram (8 bins over [-1, 1] pairwise cosines)
    if len(normals) >= 2:
        n_arr = np.stack(normals, axis=0)
        dots = (n_arr @ n_arr.T)[np.triu_indices(len(normals), k=1)]
        hist, _ = np.histogram(np.clip(dots, -1.0, 1.0), bins=8, range=(-1.0, 1.0))
        norm_hist = (hist / max(1, int(np.sum(hist)))).tolist()
    else:
        norm_hist = UNKNOWN

    return {
        'status': 'measured',
        'eigenvalues_m2': [l1, l2, l3],
        'shape_ratios': ratios,
        'opposing_thickness_m': thickness_m,
        'normal_angle_hist': norm_hist,
        'ray_clearance_hist': UNKNOWN,
        'object_mass_kg': object_mass_kg,
    }


def _compute_hand_M_body(
    transitions: Sequence[CausalTransition],
    hand_side: str,
    *,
    cut_k: int,
    model_digest: str = UNKNOWN,
    joint_limits: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute cross-morphology + model-digest-gated isomorphic body configuration."""
    if not transitions:
        return {'status': UNKNOWN, 'cross_morphology': {}, 'isomorphic': {'model_digest': model_digest, 'joints_locked': True}}

    tr = transitions[min(cut_k, len(transitions) - 1)]
    s_cur = tr.state_next
    hands_m = s_cur.get('hands') if isinstance(s_cur.get('hands'), Mapping) else {}
    h_obs = hands_m.get(hand_side) if isinstance(hands_m.get(hand_side), Mapping) else {}
    w_pos, w_rot = _pose_from_obs_entry(h_obs)

    # Estimate eccentricity relative to contacted object center
    ecc_vec: list[float] | str = UNKNOWN
    approach_dir: list[float] | str = UNKNOWN
    obj_states = s_cur.get('object_states') if isinstance(s_cur.get('object_states'), Mapping) else {}
    if w_pos is not None and obj_states:
        best_d = float('inf')
        best_op: np.ndarray | None = None
        for od in obj_states.values():
            op, _ = _pose_from_obs_entry(od if isinstance(od, Mapping) else None)
            if op is not None:
                d = float(np.linalg.norm(op - w_pos))
                if d < best_d:
                    best_d = d
                    best_op = op
        if best_op is not None:
            diff = best_op - w_pos
            ecc_vec = diff.tolist()
            nrm = float(np.linalg.norm(diff))
            if nrm > 1e-9:
                approach_dir = (diff / nrm).tolist()

    # Isomorphic normalized joint & actuator force margins
    q_act = h_obs.get('q_actual') if isinstance(h_obs, Mapping) else None
    act_f = h_obs.get('actuator_force_nm') if isinstance(h_obs, Mapping) else None
    norm_joint_margin: list[float] | str = UNKNOWN
    if q_act is not None and joint_limits is not None:
        qa = np.asarray(q_act, dtype=np.float64).reshape(-1)
        lo, hi = joint_limits
        if qa.shape == lo.shape and qa.shape == hi.shape:
            span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
            norm_joint_margin = np.minimum(qa - lo, hi - qa) / (0.5 * span)
            norm_joint_margin = norm_joint_margin.tolist()

    norm_act_margin: list[float] | str = UNKNOWN
    if act_f is not None:
        af = np.asarray(act_f, dtype=np.float64).reshape(-1)
        if np.all(np.isfinite(af)) and af.size > 0:
            norm_act_margin = af.tolist()

    cross: dict[str, Any] = {
        'wrist_eccentricity_m': ecc_vec,
        'approach_dir_world': approach_dir,
        'ee_normal_world': (w_rot[:, 2].tolist() if w_rot is not None else UNKNOWN),
        'wrist_rot_mat3': (w_rot.tolist() if w_rot is not None else UNKNOWN),
    }
    iso: dict[str, Any] = {
        'model_digest': model_digest,
        'normalized_joint_margin': norm_joint_margin,
        'normalized_actuator_margin': norm_act_margin,
        'joints_locked': False,
    }
    return {
        'status': 'measured' if w_pos is not None else UNKNOWN,
        'cross_morphology': cross,
        'isomorphic': iso,
    }


def _compute_hand_M_future(
    transitions: Sequence[CausalTransition],
    hand_side: str,
    *,
    cut_k: int,
    demo_intent_future: Mapping[str, Any] | None = None,
    include_staged_reference: bool = False,
    zero_future_control: bool = True,
) -> dict[str, Any]:
    """Build ``M_future`` strictly obeying ``zero_future_control=True`` & ``include_staged_reference=False``."""
    if not zero_future_control:
        raise ValueError('M_future query key strictly requires zero_future_control=True')
    if include_staged_reference:
        raise ValueError('M_future query key strictly forbids include_staged_reference=True')

    if isinstance(demo_intent_future, Mapping):
        return {
            'zero_future_control': True,
            'include_staged_reference': False,
            'demo_linear_trend_world': copy.deepcopy(demo_intent_future.get('demo_linear_trend_world', UNKNOWN)),
            'demo_angular_trend_world': copy.deepcopy(demo_intent_future.get('demo_angular_trend_world', UNKNOWN)),
            'object_displacement_world_m': copy.deepcopy(demo_intent_future.get('object_displacement_world_m', UNKNOWN)),
            'object_principal_rot_axis_world': copy.deepcopy(demo_intent_future.get('object_principal_rot_axis_world', UNKNOWN)),
            'object_rotation_angle_rad': copy.deepcopy(demo_intent_future.get('object_rotation_angle_rad', UNKNOWN)),
            'phase_sequence': copy.deepcopy(demo_intent_future.get('phase_sequence', UNKNOWN)),
        }

    # Derive passive object-only kinematics after cut_k (zero future control arrays!)
    if cut_k + 1 >= len(transitions):
        return {
            'zero_future_control': True,
            'include_staged_reference': False,
            'demo_linear_trend_world': UNKNOWN,
            'demo_angular_trend_world': UNKNOWN,
            'object_displacement_world_m': UNKNOWN,
            'object_principal_rot_axis_world': UNKNOWN,
            'object_rotation_angle_rad': UNKNOWN,
            'phase_sequence': UNKNOWN,
        }

    s_a = transitions[cut_k].state_next
    s_b = transitions[-1].state_next
    objs_a = s_a.get('object_states') if isinstance(s_a.get('object_states'), Mapping) else {}
    objs_b = s_b.get('object_states') if isinstance(s_b.get('object_states'), Mapping) else {}
    obj_disp: list[float] | str = UNKNOWN
    rot_axis: list[float] | str = UNKNOWN
    rot_ang: float | str = UNKNOWN

    for oid, oa in objs_a.items():
        if oid not in objs_b:
            continue
        pa, ra = _pose_from_obs_entry(oa if isinstance(oa, Mapping) else None)
        pb, rb = _pose_from_obs_entry(objs_b[oid] if isinstance(objs_b[oid], Mapping) else None)
        if pa is not None and pb is not None:
            obj_disp = (pb - pa).tolist()
        if ra is not None and rb is not None:
            dR = rb @ ra.T
            tr_val = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
            ang = math.acos(tr_val)
            rot_ang = ang
            if ang > 1e-6:
                skew = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
                nrm = float(np.linalg.norm(skew))
                rot_axis = (skew / nrm).tolist() if nrm > 1e-9 else [0.0, 0.0, 1.0]
            else:
                rot_axis = [0.0, 0.0, 1.0]
        break

    return {
        'zero_future_control': True,
        'include_staged_reference': False,
        'demo_linear_trend_world': UNKNOWN,
        'demo_angular_trend_world': UNKNOWN,
        'object_displacement_world_m': obj_disp,
        'object_principal_rot_axis_world': rot_axis,
        'object_rotation_angle_rad': rot_ang,
        'phase_sequence': UNKNOWN,
    }


def _compute_M_edge(
    transitions: Sequence[CausalTransition],
    hands_list: Sequence[str],
    *,
    cut_k: int,
) -> dict[str, Any]:
    """Compute bimanual coordination edge ``M_edge(H1, H2)`` with all 4 coupling families."""
    if len(hands_list) < 2 or not transitions:
        return {'status': 'single_hand_only', 'hand_pair': list(hands_list)}

    h1, h2 = str(hands_list[0]), str(hands_list[1])
    alphas: list[float] = []
    f_ints: list[float] = []
    pose_drifts: list[float] = []
    wrist_dist_series: list[float] = []
    hand_geom_dist_series: list[float] = []
    onset_t1: float | None = None
    onset_t2: float | None = None
    ke1_sum = 0.0
    ke2_sum = 0.0
    dt_list: list[float] = []

    rel_p0: np.ndarray | None = None
    for tr in transitions[: max(1, cut_k + 1)]:
        dt = max(1e-6, tr.actual_time_next - tr.actual_time_k)
        dt_list.append(dt)
        s = tr.state_next
        t_cur = tr.reference_time_next
        hands_m = s.get('hands') if isinstance(s.get('hands'), Mapping) else {}
        ho1 = hands_m.get(h1) if isinstance(hands_m.get(h1), Mapping) else {}
        ho2 = hands_m.get(h2) if isinstance(hands_m.get(h2), Mapping) else {}
        p1, _ = _pose_from_obs_entry(ho1)
        p2, _ = _pose_from_obs_entry(ho2)

        if p1 is not None and p2 is not None:
            d12 = p2 - p1
            wrist_dist_series.append(float(np.linalg.norm(d12)))
            if rel_p0 is None:
                rel_p0 = d12.copy()
            pose_drifts.append(float(np.linalg.norm(d12 - rel_p0)))
            u12 = d12 / max(float(np.linalg.norm(d12)), 1e-9)
        else:
            u12 = None

        v1 = _finite_vec3(ho1.get('linear_velocity_world_m_s')) if isinstance(ho1, Mapping) else None
        v2 = _finite_vec3(ho2.get('linear_velocity_world_m_s')) if isinstance(ho2, Mapping) else None
        if v1 is not None:
            ke1_sum += float(np.dot(v1, v1))
        if v2 is not None:
            ke2_sum += float(np.dot(v2, v2))

        fn1 = 0.0
        fn2 = 0.0
        f1_w = np.zeros(3, dtype=np.float64)
        f2_w = np.zeros(3, dtype=np.float64)
        min_hh_dist: float | None = None
        for c in (s.get('contacts') or ()):
            if not isinstance(c, Mapping):
                continue
            owners = c.get('owners') or ()
            if len(owners) == 2:
                o0 = str(owners[0] or '').removeprefix('hand:')
                o1 = str(owners[1] or '').removeprefix('hand:')
                if {o0, o1} == {h1, h2}:
                    sd = _finite_float(c.get('signed_distance_m'))
                    if sd is not None:
                        min_hh_dist = sd if min_hh_dist is None else min(min_hh_dist, sd)
            if not c.get('active_constraint', True):
                continue
            fn = _finite_float(c.get('normal_force_n'))
            if fn is None or fn <= 0.0:
                continue
            ok1, idx1, _ = _contact_belongs_to_hand(c, h1)
            ok2, idx2, _ = _contact_belongs_to_hand(c, h2)
            c_frame_raw = c.get('frame')
            ft_raw = c.get('force_torque_contact')
            f_vec = None
            if isinstance(c_frame_raw, (list, tuple, np.ndarray)) and len(c_frame_raw) == 9 and isinstance(ft_raw, (list, tuple, np.ndarray)) and len(ft_raw) >= 3:
                try:
                    cm = np.asarray(c_frame_raw, dtype=np.float64).reshape(3, 3)
                    fc = np.asarray(ft_raw[:3], dtype=np.float64)
                    if np.all(np.isfinite(cm)) and np.all(np.isfinite(fc)):
                        # bimanual.py / mj_contactForce: f_world on body[0] is -(c_frame.T @ f), on body[1] is +(c_frame.T @ f)
                        h_idx = idx1 if ok1 else (idx2 if ok2 else 1)
                        sign = -1.0 if h_idx == 0 else 1.0
                        f_vec = sign * (cm.T @ fc)
                except (TypeError, ValueError):
                    pass
            if ok1:
                fn1 += fn
                if onset_t1 is None:
                    onset_t1 = t_cur
                if f_vec is not None:
                    f1_w += f_vec
            elif ok2:
                fn2 += fn
                if onset_t2 is None:
                    onset_t2 = t_cur
                if f_vec is not None:
                    f2_w += f_vec

        if min_hh_dist is not None:
            hand_geom_dist_series.append(min_hh_dist)
        tot = fn1 + fn2
        if tot > 1e-9:
            alphas.append(fn1 / tot)
        if u12 is not None and (fn1 > 0.0 or fn2 > 0.0):
            f_ints.append(0.5 * float(np.dot(f1_w - f2_w, u12)))

    alpha_rate: list[float] | str = UNKNOWN
    if len(alphas) >= 2:
        alpha_rate = [(alphas[i] - alphas[i - 1]) / dt_list[min(i, len(dt_list) - 1)] for i in range(1, len(alphas))]

    approach_rate: list[float] | str = UNKNOWN
    if len(wrist_dist_series) >= 2:
        approach_rate = [-(wrist_dist_series[i] - wrist_dist_series[i - 1]) / dt_list[min(i, len(dt_list) - 1)] for i in range(1, len(wrist_dist_series))]

    phase_lag: float | str = (onset_t1 - onset_t2) if (onset_t1 is not None and onset_t2 is not None) else UNKNOWN

    return {
        'status': 'measured',
        'hand_pair': [h1, h2],
        'same_object_cooperative': {
            'closed_chain_pose_drift_m': pose_drifts if pose_drifts else UNKNOWN,
            'virtual_link_internal_force_n': f_ints if f_ints else UNKNOWN,
            'load_share_alpha': alphas if alphas else UNKNOWN,
            'load_share_alpha_rate': alpha_rate,
        },
        'cross_object_tool_target': {
            'tool_target_rel_pose': UNKNOWN,
            'object_object_contact_force_n': UNKNOWN,
            'cross_hand_disturbance_corr': UNKNOWN,
        },
        'spatial_corridor': {
            'min_signed_distance_m': hand_geom_dist_series if hand_geom_dist_series else UNKNOWN,
            'wrist_origin_distance_m': wrist_dist_series if wrist_dist_series else UNKNOWN,
            'wrist_approach_rate_m_s': approach_rate,
            'corridor_overlap': UNKNOWN,
        },
        'temporal_sync': {
            'kinetic_energy_ratio': (ke1_sum / max(ke2_sum, 1e-12)) if (ke1_sum > 0.0 or ke2_sum > 0.0) else UNKNOWN,
            'event_phase_lag_s': phase_lag,
        },
    }


def _build_M_video_metadata(video_spec: Mapping[str, Any] | None, window_s: tuple[float, float]) -> dict[str, Any]:
    if not isinstance(video_spec, Mapping):
        return {
            'status': UNKNOWN,
            'channel': 'rgb_raw',
            'video_ref': UNKNOWN,
            'time_range_s': [float(window_s[0]), float(window_s[1])],
            'roi_bbox_seq': UNKNOWN,
            'midground_bbox_seq': UNKNOWN,
            'camera_params': UNKNOWN,
            'occlusion_mask': UNKNOWN,
            'embedding': UNKNOWN,
        }
    channel = str(video_spec.get('channel') or 'rgb_raw').strip()
    if channel == 'rgb_and_staged' or 'staged' in channel:
        raise ValueError(f'M_video strictly forbids staged video channels ({channel!r}); only raw RGB is permitted')
    return {
        'status': 'available' if video_spec.get('video_ref') else UNKNOWN,
        'channel': channel,
        'video_ref': video_spec.get('video_ref', UNKNOWN),
        'time_range_s': list(video_spec.get('time_range_s') or [float(window_s[0]), float(window_s[1])]),
        'roi_bbox_seq': copy.deepcopy(video_spec.get('roi_bbox_seq', UNKNOWN)),
        'midground_bbox_seq': copy.deepcopy(video_spec.get('midground_bbox_seq', UNKNOWN)),
        'camera_params': copy.deepcopy(video_spec.get('camera_params', UNKNOWN)),
        'occlusion_mask': copy.deepcopy(video_spec.get('occlusion_mask', UNKNOWN)),
        'embedding': copy.deepcopy(video_spec.get('embedding', UNKNOWN)),
    }


def build_micro_bundle(
    trace_rows: Sequence[Mapping[str, Any]],
    *,
    meta: Mapping[str, Any] | None = None,
    source_video_family_id: str | None = None,
    video_spec: Mapping[str, Any] | None = None,
    demo_intent_future: Mapping[str, Any] | None = None,
    local_points_by_hand: Mapping[str, np.ndarray] | None = None,
    max_window_steps: int = 128,
    zero_future_control: bool = True,
    include_staged_reference: bool = False,
) -> dict[str, Any]:
    """Package aligned ``s[k] -> u[k] -> s[k+1]`` transitions into a unified ``MicroBundle``."""
    if not zero_future_control:
        raise ValueError('MicroBundle query key strictly requires zero_future_control=True')
    if include_staged_reference:
        raise ValueError('MicroBundle strictly forbids include_staged_reference=True')

    m_info = dict(meta or {})
    transitions = align_causal_transitions(trace_rows)
    n_controls = len(transitions)
    n_states = len(trace_rows)

    first_failure = dict(m_info.get('first_failure') or {'status': 'none'})
    qualified = m_info.get('qualified', UNKNOWN)
    horizon_complete = m_info.get('horizon_complete', UNKNOWN)
    if qualified is True:
        physics_status = 'passed'
    elif qualified is False:
        physics_status = 'failed'
    else:
        physics_status = UNKNOWN

    cut_k = _detect_event_cut_step(transitions, first_failure=first_failure, max_window_steps=max_window_steps)
    cut_time_s = transitions[cut_k].reference_time_k if transitions else 0.0

    # Discover hands from trace observations without hardcoding
    hands_found: list[str] = []
    for tr in transitions:
        hm = tr.state_k.get('hands') if isinstance(tr.state_k.get('hands'), Mapping) else {}
        for h in sorted(hm.keys()):
            if str(h) not in hands_found:
                hands_found.append(str(h))
        if hands_found:
            break
    if not hands_found and trace_rows:
        hm0 = (trace_rows[0].get('observation') or {}).get('hands') or {}
        if isinstance(hm0, Mapping):
            hands_found = sorted(str(h) for h in hm0.keys())

    win_raw = m_info.get('window_s')
    if isinstance(win_raw, (list, tuple)) and len(win_raw) == 2:
        win_s = (float(win_raw[0]), float(win_raw[1]))
    elif transitions:
        win_s = (transitions[0].reference_time_k, transitions[-1].reference_time_next)
    else:
        win_s = (0.0, 0.0)

    fam_id = str(source_video_family_id or m_info.get('source_video_family_id') or UNKNOWN).strip() or UNKNOWN
    model_digest = str(m_info.get('model_digest') or UNKNOWN)
    comparison_id = m_info.get('comparison_id')

    hands_modalities: dict[str, dict[str, Any]] = {}
    m_video_shared = _build_M_video_metadata(video_spec, win_s)
    for h_idx, h_side in enumerate(hands_found):
        pts_h = local_points_by_hand.get(h_side) if isinstance(local_points_by_hand, Mapping) else None
        hands_modalities[h_side] = {
            'hand_id': h_side,
            'M_video': copy.deepcopy(m_video_shared),
            'M_geo': _compute_hand_M_geo(transitions, h_side, cut_k=cut_k, local_points_m=pts_h),
            'M_body': _compute_hand_M_body(transitions, h_side, cut_k=cut_k, model_digest=model_digest),
            'M_dyn': _compute_hand_M_dyn(transitions, h_side, h_idx, cut_k=cut_k, comparison_id=comparison_id),
            'M_future': _compute_hand_M_future(
                transitions,
                h_side,
                cut_k=cut_k,
                demo_intent_future=demo_intent_future,
                include_staged_reference=False,
                zero_future_control=True,
            ),
        }

    m_edge = _compute_M_edge(transitions, hands_found, cut_k=cut_k)

    # Post-cut value payload (strictly isolated from query key; delta_u[k] only for post-cut recovery)
    post_controls: list[list[float]] = []
    for tr in transitions[cut_k : min(len(transitions), cut_k + max_window_steps)]:
        if isinstance(tr.control_k, Mapping) and tr.control_k.get('actuator_target') is not None:
            try:
                post_controls.append(np.asarray(tr.control_k['actuator_target'], dtype=np.float64).reshape(-1).tolist())
            except (TypeError, ValueError):
                pass

    cid = str(m_info.get('cid') or m_info.get('candidate_id') or 'cand')
    bref = str(m_info.get('batch_ref') or 'batch')
    cdig = str(m_info.get('compiled_digest') or '')
    episode_id = str(m_info.get('episode_id') or f'{bref}:{cid}')

    bundle_core = {
        'schema': 'motor_memory.micro_bundle.v1',
        'episode_id': episode_id,
        'candidate_id': cid,
        'batch_ref': bref,
        'compiled_digest': cdig,
        'source_video_family_id': fam_id,
        'window_s': [round(win_s[0], 6), round(win_s[1], 6)],
        'causal_alignment': {
            'convention': 's[k]->u[k]->s[k+1]',
            'n_states': n_states,
            'n_controls': n_controls,
            'dt_s': (transitions[0].actual_time_next - transitions[0].actual_time_k) if transitions else UNKNOWN,
        },
        'causal_cut': {
            'step_k': int(cut_k),
            'time_s': round(float(cut_time_s), 6),
            'zero_future_control': True,
            'include_staged_reference': False,
        },
        'outcome': {
            'qualified': qualified,
            'horizon_complete': horizon_complete,
            'physics_status': physics_status,
            'first_failure': first_failure,
        },
        'hands': hands_modalities,
        'M_edge': m_edge,
        'value_payload': {
            'comparison_id': comparison_id or UNKNOWN,
            'controls_locked': physics_status != 'passed',
            'control_responses': {
                'delta_actuator_target': post_controls,
                'model_digest': model_digest,
                'dt_s': (transitions[0].actual_time_next - transitions[0].actual_time_k) if transitions else UNKNOWN,
            } if post_controls else None,
        },
    }
    digest_bytes = json.dumps(bundle_core, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')
    bundle_core['bundle_id'] = 'mb_' + hashlib.sha256(digest_bytes).hexdigest()[:24]
    return bundle_core


def extract_micro_bundle_worker_entry(
    trace_rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    config_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Top-level picklable worker entry for ``ProcessPoolExecutor(spawn)`` side-channel capture.

    Extracts a compact ``MicroBundle`` right inside the Native worker before raw trace release
    (zero extra MuJoCo simulations, zero full-trace cross-process serialization) and atomically
    persists it into ``episodic_dir`` when configured.
    """
    cfg = dict(config_dict or {})
    merged_meta = dict(meta or {})
    if cfg.get('model_digest') and not merged_meta.get('model_digest'):
        merged_meta['model_digest'] = cfg['model_digest']
    fam_id = str(merged_meta.get('source_video_family_id') or cfg.get('source_video_family_id') or UNKNOWN)
    max_win = max(2, int(cfg.get('max_window_steps', 128)))

    bundle = build_micro_bundle(
        trace_rows,
        meta=merged_meta,
        source_video_family_id=fam_id,
        max_window_steps=max_win,
        zero_future_control=True,
        include_staged_reference=False,
    )

    episodic_path: str | None = None
    ep_dir_raw = cfg.get('episodic_dir')
    if not ep_dir_raw and cfg.get('run_root'):
        ep_dir_raw = str(Path(str(cfg['run_root'])) / 'repair' / 'episodic_memory')
    elif not ep_dir_raw and cfg.get('storage_root'):
        run_id = str(cfg.get('run_id') or 'default_run')
        ep_dir_raw = str(Path(str(cfg['storage_root'])) / 'runs' / run_id / 'repair' / 'episodic_memory')

    if ep_dir_raw:
        ep_dir = Path(str(ep_dir_raw)).resolve()
        ep_dir.mkdir(parents=True, exist_ok=True)
        run_id = str(cfg.get('run_id') or 'default_run')
        bundle_out = copy.deepcopy(bundle)
        bundle_out['zone'] = 'episodic_memory'
        bundle_out['run_id'] = run_id
        out_p = ep_dir / f"{bundle_out['bundle_id']}.json"
        tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp_p.write_text(
            json.dumps(bundle_out, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n',
            encoding='utf-8',
        )
        os.replace(tmp_p, out_p)
        episodic_path = str(out_p)

    res: dict[str, Any] = {
        'bundle_id': bundle['bundle_id'],
        'n_controls': bundle['causal_alignment']['n_controls'],
        'physics_status': bundle['outcome']['physics_status'],
        'episodic_path': episodic_path,
    }
    if bool(cfg.get('return_bundle', False)) or not episodic_path:
        res['micro_bundle'] = bundle
    return res


class PicklableWorkerCompressor:
    """Stateless, 100%-picklable worker trace compressor for ``ProcessPoolExecutor(spawn)``."""

    def __init__(self, config_dict: Mapping[str, Any] | None = None) -> None:
        self.config_dict = {
            str(k): v
            for k, v in dict(config_dict or {}).items()
            if isinstance(v, (str, int, float, bool, type(None)))
        }

    def __call__(self, trace_rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> dict[str, Any]:
        return extract_micro_bundle_worker_entry(trace_rows, meta, self.config_dict)


class WorkerTraceCaptureBuffer:
    """Bounded side-channel buffer collecting passing & non-Top-K failed MicroBundles."""

    def __init__(
        self,
        *,
        max_entries: int = 256,
        max_window_steps: int = 128,
        source_video_family_id: str = UNKNOWN,
        episodic_dir: str | Path | None = None,
        run_id: str = 'default_run',
        on_bundle: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(1, int(max_entries))
        self._max_window_steps = max(2, int(max_window_steps))
        self._source_video_family_id = str(source_video_family_id or UNKNOWN)
        self._episodic_dir = Path(episodic_dir).resolve() if episodic_dir is not None else None
        self._run_id = str(run_id)
        self._on_bundle = on_bundle
        self._bundles: list[dict[str, Any]] = []
        self._seen_ids: set[str] = set()

    def capture_from_trace(
        self,
        trace_rows: Sequence[Mapping[str, Any]],
        meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Extract MicroBundle from worker trace rows without running any extra simulation."""
        bundle = build_micro_bundle(
            trace_rows,
            meta=meta,
            source_video_family_id=str(meta.get('source_video_family_id') or self._source_video_family_id),
            max_window_steps=self._max_window_steps,
            zero_future_control=True,
            include_staged_reference=False,
        )
        bid = str(bundle['bundle_id'])
        with self._lock:
            if bid not in self._seen_ids:
                self._seen_ids.add(bid)
                self._bundles.append(bundle)
                if len(self._bundles) > self._max_entries:
                    evicted = self._bundles.pop(0)
                    self._seen_ids.discard(str(evicted.get('bundle_id') or ''))
        if callable(self._on_bundle):
            self._on_bundle(bundle)
        return {'bundle_id': bid, 'n_controls': bundle['causal_alignment']['n_controls']}

    def ingest_worker_result(self, res: Mapping[str, Any]) -> None:
        """Merge compact worker result (either in-memory bundle or episodic file) into parent buffer."""
        b = res.get('micro_bundle')
        if not isinstance(b, Mapping) and res.get('episodic_path'):
            ep_p = Path(str(res['episodic_path']))
            if ep_p.is_file():
                b = json.loads(ep_p.read_text(encoding='utf-8'))
        if isinstance(b, Mapping) and b.get('bundle_id'):
            bid = str(b['bundle_id'])
            with self._lock:
                if bid not in self._seen_ids:
                    self._seen_ids.add(bid)
                    self._bundles.append(copy.deepcopy(dict(b)))
                    if len(self._bundles) > self._max_entries:
                        evicted = self._bundles.pop(0)
                        self._seen_ids.discard(str(evicted.get('bundle_id') or ''))

    def list_bundles(self) -> list[dict[str, Any]]:
        with self._lock:
            out = [copy.deepcopy(b) for b in self._bundles]
            seen = set(self._seen_ids)
        if self._episodic_dir is not None and self._episodic_dir.is_dir():
            for fp in sorted(self._episodic_dir.glob('*.json')):
                try:
                    doc = json.loads(fp.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                if self._run_id and str(doc.get('run_id') or self._run_id) != self._run_id:
                    continue
                bid = str(doc.get('bundle_id') or fp.stem)
                if bid not in seen:
                    seen.add(bid)
                    out.append(doc)
        return out[-self._max_entries:]

    def clear(self) -> None:
        with self._lock:
            self._bundles.clear()
            self._seen_ids.clear()


def make_worker_trace_compressor(buffer: WorkerTraceCaptureBuffer) -> Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], dict[str, Any]]:
    """Build callback compatible with ``workbench.native_eval.register_worker_trace_compressor``."""
    return buffer.capture_from_trace


__all__ = [
    'CausalTransition',
    'PicklableWorkerCompressor',
    'UNKNOWN',
    'WorkerTraceCaptureBuffer',
    'align_causal_transitions',
    'build_micro_bundle',
    'extract_micro_bundle_worker_entry',
    'make_worker_trace_compressor',
]
