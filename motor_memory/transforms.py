"""Rigid graph reindexing and exact polar/axial reflection laws for motor memory."""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np

from workbench.kinematics_math import mat3_to_quat_wxyz, quat_hemisphere_align, quat_wxyz_to_mat3


def validate_mirror_matrix(mirror_matrix: Any, *, atol: float = 1e-6) -> np.ndarray:
    """Validate that ``mirror_matrix`` is an orthogonal reflection (``M^T M = I``, ``det(M) = -1``)."""
    M = np.asarray(mirror_matrix, dtype=np.float64)
    if M.shape != (3, 3) or not np.all(np.isfinite(M)):
        raise ValueError(f'mirror_matrix must be finite (3, 3), got shape {M.shape}')
    ortho_err = float(np.max(np.abs(M.T @ M - np.eye(3, dtype=np.float64))))
    if ortho_err > atol:
        raise ValueError(f'mirror_matrix must be orthogonal (max |M^T M - I| = {ortho_err:.3e})')
    det_m = float(np.linalg.det(M))
    if abs(det_m + 1.0) > atol:
        raise ValueError(f'mirror_matrix must satisfy det(M) == -1 (got {det_m:.6f})')
    return M


def transform_polar_vector(vec: Any, mirror_matrix: Any) -> np.ndarray:
    """Transform polar vectors (position, linear velocity, force): ``v' = M v``."""
    M = validate_mirror_matrix(mirror_matrix)
    v = np.asarray(vec, dtype=np.float64)
    if v.shape[-1] != 3:
        raise ValueError(f'Expected (..., 3) polar vector, got {v.shape}')
    return v @ M.T


def transform_axial_vector(vec: Any, mirror_matrix: Any) -> np.ndarray:
    """Transform axial/pseudovectors (angular velocity, torque): ``w' = (det M) M w = -M w``."""
    M = validate_mirror_matrix(mirror_matrix)
    w = np.asarray(vec, dtype=np.float64)
    if w.shape[-1] != 3:
        raise ValueError(f'Expected (..., 3) axial vector, got {w.shape}')
    det_m = -1.0  # guaranteed by validate_mirror_matrix
    return det_m * (w @ M.T)


def transform_rotation_matrix(rot: Any, mirror_matrix: Any) -> np.ndarray:
    """Transform proper rotation matrices under reflection: ``R' = M R M^T`` (``det(R') = +1``)."""
    M = validate_mirror_matrix(mirror_matrix)
    R = np.asarray(rot, dtype=np.float64)
    if R.ndim < 2 or R.shape[-2:] != (3, 3):
        raise ValueError(f'Expected (..., 3, 3) rotation matrix, got {R.shape}')
    return M @ R @ M.T


def transform_quaternion_wxyz(quat: Any, mirror_matrix: Any) -> np.ndarray:
    """Transform `[w, x, y, z]` unit quaternions consistently with ``R' = M R M^T``."""
    R = quat_wxyz_to_mat3(quat)
    R_m = transform_rotation_matrix(R, mirror_matrix)
    q_m = mat3_to_quat_wxyz(R_m)
    if q_m.ndim >= 2:
        q_m = quat_hemisphere_align(q_m)
    return q_m


def transform_wrench6(wrench: Any, mirror_matrix: Any) -> np.ndarray:
    """Transform 6D wrench ``[fx, fy, fz, tx, ty, tz]`` (polar force + axial torque)."""
    w = np.asarray(wrench, dtype=np.float64)
    if w.shape[-1] != 6:
        raise ValueError(f'Expected (..., 6) wrench, got {w.shape}')
    out = np.empty_like(w, dtype=np.float64)
    out[..., :3] = transform_polar_vector(w[..., :3], mirror_matrix)
    out[..., 3:6] = transform_axial_vector(w[..., 3:6], mirror_matrix)
    return out


def _is_unknown(val: Any) -> bool:
    return val is None or val == 'unknown' or val == 'unmeasured'


def _mirror_vec_field(val: Any, mirror_matrix: np.ndarray, *, axial: bool) -> Any:
    if _is_unknown(val):
        return val
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape[-1] != 3:
        return copy.deepcopy(val)
    fn = transform_axial_vector if axial else transform_polar_vector
    return fn(arr, mirror_matrix).tolist()


def _mirror_quat_field(val: Any, mirror_matrix: np.ndarray) -> Any:
    if _is_unknown(val):
        return val
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape[-1] != 4:
        return copy.deepcopy(val)
    return transform_quaternion_wxyz(arr, mirror_matrix).tolist()


def _mirror_rot_field(val: Any, mirror_matrix: np.ndarray) -> Any:
    if _is_unknown(val):
        return val
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape[-2:] != (3, 3):
        return copy.deepcopy(val)
    return transform_rotation_matrix(arr, mirror_matrix).tolist()


def _validate_kinematic_mirror_map(
    kinematic_mirror_map: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(kinematic_mirror_map, Mapping):
        return None
    if not bool(kinematic_mirror_map.get('validated', False)):
        return None
    perm = kinematic_mirror_map.get('joint_permutation')
    signs = kinematic_mirror_map.get('joint_signs')
    if not isinstance(perm, Sequence) or not isinstance(signs, Sequence) or len(perm) != len(signs):
        return None
    return {
        'validated': True,
        'joint_permutation': [int(i) for i in perm],
        'joint_signs': [float(s) for s in signs],
        'symmetry_id': str(kinematic_mirror_map.get('symmetry_id') or 'validated_mirror'),
    }


def _apply_kinematic_mirror_array(arr_raw: Any, kmap: Mapping[str, Any]) -> Any:
    if _is_unknown(arr_raw):
        return arr_raw
    arr = np.asarray(arr_raw, dtype=np.float64)
    perm = kmap['joint_permutation']
    signs = np.asarray(kmap['joint_signs'], dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == len(perm):
        return (arr[perm] * signs).tolist()
    if arr.ndim == 2 and arr.shape[1] == len(perm):
        return (arr[:, perm] * signs[None, :]).tolist()
    return 'unknown'


def _mirror_contact_local_axial_seq(val: Any) -> Any:
    """Transform contact-frame axial vector ``[w_n, w_t1, w_t2]`` under chirality reversal ``(n', t1', t2') = (Mn, Mt1, -Mt2)``."""
    if _is_unknown(val):
        return val
    if isinstance(val, (list, tuple)) and val and any(isinstance(x, (list, tuple, np.ndarray)) or _is_unknown(x) for x in val):
        out = []
        for item in val:
            if _is_unknown(item):
                out.append(item)
            else:
                arr = np.asarray(item, dtype=np.float64)
                if arr.shape == (3,):
                    out.append([-float(arr[0]), -float(arr[1]), float(arr[2])])
                else:
                    out.append(copy.deepcopy(item))
        return out
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape[-1] == 3:
        out_arr = arr.copy()
        out_arr[..., 0] = -out_arr[..., 0]
        out_arr[..., 1] = -out_arr[..., 1]
        return out_arr.tolist()
    return copy.deepcopy(val)


def _mirror_wrist_cmd_contact_signed(val: Any) -> Any:
    """Transform mixed polar+axial ``[v_n, v_t1, v_t2, w_n]`` under reflected contact frame: ``[v_n, v_t1, -v_t2, -w_n]``."""
    if _is_unknown(val):
        return val
    if isinstance(val, (list, tuple)) and val and any(isinstance(x, (list, tuple, np.ndarray)) or _is_unknown(x) for x in val):
        out = []
        for item in val:
            if _is_unknown(item):
                out.append(item)
            elif isinstance(item, (list, tuple, np.ndarray)) and len(item) == 4:
                vn = float(item[0]) if not _is_unknown(item[0]) else item[0]
                vt1 = float(item[1]) if not _is_unknown(item[1]) else item[1]
                vt2 = -float(item[2]) if not _is_unknown(item[2]) else item[2]
                wn = -float(item[3]) if not _is_unknown(item[3]) else item[3]
                out.append([vn, vt1, vt2, wn])
            else:
                out.append(copy.deepcopy(item))
        return out
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape[-1] == 4:
        out_arr = arr.copy()
        out_arr[..., 2] = -out_arr[..., 2]
        out_arr[..., 3] = -out_arr[..., 3]
        return out_arr.tolist()
    return copy.deepcopy(val)


def reindex_hands(
    bundle: Mapping[str, Any],
    hand_mapping: Mapping[str, str] | None = None,
    *,
    hand_symmetry_actuator_map: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure graph-node permutation swapping hands without modifying 3D handedness.

    Flat ``delta_actuator_target`` control arrays are locked by default when hands are
    reindexed unless a validated ``hand_symmetry_actuator_map`` is supplied.
    """
    out = copy.deepcopy(dict(bundle))
    hands = dict(out.get('hands') or {})
    hand_keys = sorted(hands.keys())

    if hand_mapping:
        mapping = {str(k): str(v) for k, v in hand_mapping.items()}
    elif len(hand_keys) == 2:
        h0, h1 = hand_keys[0], hand_keys[1]
        mapping = {h0: h1, h1: h0}
    else:
        mapping = {h: h for h in hand_keys}

    any_swapped = any(mapping.get(h, h) != h for h in hand_keys)
    new_hands: dict[str, Any] = {}
    for src_h, h_val in hands.items():
        dst_h = mapping.get(src_h, src_h)
        h_copy = copy.deepcopy(h_val)
        if isinstance(h_copy, dict):
            h_copy['reindexed_from_hand'] = src_h
            h_copy['hand_id'] = dst_h
        new_hands[dst_h] = h_copy
    out['hands'] = new_hands

    edge = out.get('M_edge')
    if isinstance(edge, dict) and edge.get('status') != 'single_hand_only':
        pair = edge.get('hand_pair')
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            p0, p1 = mapping.get(str(pair[0]), str(pair[0])), mapping.get(str(pair[1]), str(pair[1]))
            swapped = (p0 != str(pair[0]) or p1 != str(pair[1])) and (p0 == str(pair[1]) and p1 == str(pair[0]))
            edge['hand_pair'] = [p0, p1]
            if swapped:
                coop = edge.get('same_object_cooperative')
                if isinstance(coop, dict):
                    if not _is_unknown(coop.get('load_share_alpha')):
                        alpha = np.asarray(coop['load_share_alpha'], dtype=np.float64)
                        coop['load_share_alpha'] = (1.0 - alpha).tolist()
                    if not _is_unknown(coop.get('load_share_alpha_rate')):
                        dalpha = np.asarray(coop['load_share_alpha_rate'], dtype=np.float64)
                        coop['load_share_alpha_rate'] = (-dalpha).tolist()
                    if not _is_unknown(coop.get('virtual_link_internal_force_n')):
                        fint = np.asarray(coop['virtual_link_internal_force_n'], dtype=np.float64)
                        coop['virtual_link_internal_force_n'] = (-fint).tolist()
                ts = edge.get('temporal_sync')
                if isinstance(ts, dict):
                    if not _is_unknown(ts.get('event_phase_lag_s')):
                        ts['event_phase_lag_s'] = -float(ts['event_phase_lag_s'])
                    if not _is_unknown(ts.get('kinetic_energy_ratio')) and float(ts['kinetic_energy_ratio']) > 1e-12:
                        ts['kinetic_energy_ratio'] = 1.0 / float(ts['kinetic_energy_ratio'])

    valid_kmap = _validate_kinematic_mirror_map(hand_symmetry_actuator_map)
    reindexed_controls_locked = False
    if any_swapped:
        val_pay = out.get('value_payload')
        if isinstance(val_pay, dict):
            if valid_kmap is not None and isinstance(val_pay.get('control_responses'), Mapping):
                cr = dict(val_pay['control_responses'])
                if 'delta_actuator_target' in cr:
                    cr['delta_actuator_target'] = _apply_kinematic_mirror_array(cr['delta_actuator_target'], valid_kmap)
                val_pay['control_responses'] = cr
            else:
                val_pay['controls_locked'] = True
                val_pay['controls_lock_reason'] = 'reindexed_hands_without_validated_actuator_permutation'
                val_pay['control_responses'] = None
                reindexed_controls_locked = True

    prov = dict(out.get('transform_provenance') or {})
    ops = list(prov.get('applied_transforms') or ())
    ops.append({
        'op': 'reindex_hands',
        'hand_mapping': dict(mapping),
        'controls_locked': reindexed_controls_locked,
    })
    prov['applied_transforms'] = ops
    if any_swapped:
        prov['is_reindexed'] = True
    if reindexed_controls_locked:
        prov['controls_locked'] = True
    out['transform_provenance'] = prov
    return out


def mirror_geometry(
    bundle: Mapping[str, Any],
    mirror_matrix: Any,
    *,
    kinematic_mirror_map: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply spatial reflection (``det(M) = -1``) respecting polar vs axial transformation laws.

    Joint angles and control arrays remain locked by default unless a validated
    ``kinematic_mirror_map`` is explicitly supplied.
    """
    M = validate_mirror_matrix(mirror_matrix)
    valid_kmap = _validate_kinematic_mirror_map(kinematic_mirror_map)
    out = copy.deepcopy(dict(bundle))

    hands = out.get('hands')
    if isinstance(hands, dict):
        for h_side, h_mod in hands.items():
            if not isinstance(h_mod, dict):
                continue
            # M_body: polar offsets/vectors vs orientation
            m_body = h_mod.get('M_body')
            if isinstance(m_body, dict):
                cross = m_body.get('cross_morphology')
                if isinstance(cross, dict):
                    for pk in ('wrist_eccentricity_m', 'approach_dir_world', 'ee_normal_world'):
                        if pk in cross:
                            cross[pk] = _mirror_vec_field(cross[pk], M, axial=False)
                    if 'wrist_quat_wxyz' in cross:
                        cross['wrist_quat_wxyz'] = _mirror_quat_field(cross['wrist_quat_wxyz'], M)
                    if 'wrist_rot_mat3' in cross:
                        cross['wrist_rot_mat3'] = _mirror_rot_field(cross['wrist_rot_mat3'], M)
                iso = m_body.get('isomorphic')
                if isinstance(iso, dict):
                    if valid_kmap is not None:
                        if 'normalized_joint_margin' in iso:
                            iso['normalized_joint_margin'] = _apply_kinematic_mirror_array(iso['normalized_joint_margin'], valid_kmap)
                        if 'normalized_actuator_margin' in iso:
                            iso['normalized_actuator_margin'] = _apply_kinematic_mirror_array(iso['normalized_actuator_margin'], valid_kmap)
                        iso['joints_locked'] = False
                        iso['kinematic_mirror_symmetry_id'] = valid_kmap['symmetry_id']
                    else:
                        iso['normalized_joint_margin'] = 'unknown'
                        iso['normalized_actuator_margin'] = 'unknown'
                        iso['joints_locked'] = True

            # M_dyn: polar linear commands/forces vs axial angular velocities & torques!
            m_dyn = h_mod.get('M_dyn')
            if isinstance(m_dyn, dict):
                for pk in (
                    'wrist_cmd_linear_world',
                    'tangential_rel_velocity_world_m_s',
                    'contact_force_world_n',
                ):
                    if pk in m_dyn:
                        m_dyn[pk] = _mirror_vec_field(m_dyn[pk], M, axial=False)
                for ak in (
                    'wrist_cmd_angular_world',
                    'rel_angular_velocity_world_rad_s',
                    'obj_angular_velocity_world_rad_s',
                    'hand_angular_velocity_world_rad_s',
                    'wrist_torque_world_nm',
                    'contact_torque_world_nm',
                ):
                    if ak in m_dyn:
                        m_dyn[ak] = _mirror_vec_field(m_dyn[ak], M, axial=True)
                for wk in ('contact_wrench_world', 'wrist_wrench_world', 'force_torque_world'):
                    if wk in m_dyn and not _is_unknown(m_dyn[wk]):
                        fw = np.asarray(m_dyn[wk], dtype=np.float64)
                        if fw.shape[-1] == 6:
                            m_dyn[wk] = transform_wrench6(fw, M).tolist()
                if 'force_torque_contact' in m_dyn and not _is_unknown(m_dyn['force_torque_contact']):
                    ft = np.asarray(m_dyn['force_torque_contact'], dtype=np.float64).copy()
                    if ft.shape[-1] == 6:
                        # Contact frame [fn, ft1, ft2, tau_n, tau_t1, tau_t2]:
                        # normal force fn is O(3)-invariant; chirality reversal flips tangent-2 & axial normal/t1 torque.
                        ft[..., 2] = -ft[..., 2]
                        ft[..., 3] = -ft[..., 3]
                        ft[..., 4] = -ft[..., 4]
                        m_dyn['force_torque_contact'] = ft.tolist()
                if 'rel_angular_velocity_contact_rad_s' in m_dyn:
                    m_dyn['rel_angular_velocity_contact_rad_s'] = _mirror_contact_local_axial_seq(
                        m_dyn['rel_angular_velocity_contact_rad_s']
                    )
                if 'wrist_cmd_contact_signed' in m_dyn:
                    m_dyn['wrist_cmd_contact_signed'] = _mirror_wrist_cmd_contact_signed(
                        m_dyn['wrist_cmd_contact_signed']
                    )

            # M_future: polar displacement & axial principal rotation axis
            m_fut = h_mod.get('M_future')
            if isinstance(m_fut, dict):
                for pk in ('object_displacement_world_m', 'demo_linear_trend_world'):
                    if pk in m_fut:
                        m_fut[pk] = _mirror_vec_field(m_fut[pk], M, axial=False)
                for ak in ('object_principal_rot_axis_world', 'demo_angular_trend_world'):
                    if ak in m_fut:
                        m_fut[ak] = _mirror_vec_field(m_fut[ak], M, axial=True)

            # M_geo: spatial reflection flips surface chirality; eigenvalues & scalar ratios are O(3)-invariant!
            m_geo = h_mod.get('M_geo')
            if isinstance(m_geo, dict):
                m_geo['mirrored_chirality'] = True

    # Value payload: lock control_responses by default unless validated kinematic mirror exists
    val_pay = out.get('value_payload')
    if isinstance(val_pay, dict):
        if valid_kmap is None:
            val_pay['controls_locked'] = True
            val_pay['controls_lock_reason'] = 'mirrored_geometry_without_validated_kinematic_symmetry'
            val_pay['control_responses'] = None
        else:
            val_pay['controls_locked'] = False
            val_pay['kinematic_mirror_symmetry_id'] = valid_kmap['symmetry_id']
            if isinstance(val_pay.get('control_responses'), Mapping):
                cr = dict(val_pay['control_responses'])
                if 'delta_actuator_target' in cr:
                    cr['delta_actuator_target'] = _apply_kinematic_mirror_array(cr['delta_actuator_target'], valid_kmap)
                if 'delta_wrist_pos_world_m' in cr:
                    cr['delta_wrist_pos_world_m'] = _mirror_vec_field(cr['delta_wrist_pos_world_m'], M, axial=False)
                if 'delta_wrist_rotvec_world_rad' in cr:
                    cr['delta_wrist_rotvec_world_rad'] = _mirror_vec_field(cr['delta_wrist_rotvec_world_rad'], M, axial=True)
                val_pay['control_responses'] = cr

    prov = dict(out.get('transform_provenance') or {})
    ops = list(prov.get('applied_transforms') or ())
    ops.append({
        'op': 'mirror_geometry',
        'det': -1.0,
        'mirror_matrix': M.tolist(),
        'controls_locked': valid_kmap is None,
    })
    prov['applied_transforms'] = ops
    prov['is_mirrored'] = True
    prov['controls_locked'] = valid_kmap is None
    out['transform_provenance'] = prov
    return out


__all__ = [
    'mirror_geometry',
    'reindex_hands',
    'transform_axial_vector',
    'transform_polar_vector',
    'transform_quaternion_wxyz',
    'transform_rotation_matrix',
    'transform_wrench6',
    'validate_mirror_matrix',
]
