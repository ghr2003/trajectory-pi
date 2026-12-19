"""Bounded authoring-time T=0 calibration and the sole unassisted formal reset.

Calibration receives the already compiled complete scene. It never recompiles,
changes collision assets, or persists its temporary damping/pose locks. Export
freezes the full native integration state, rather than rebuilding it downstream.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


class InitialCalibrationError(ValueError):
    """The proposed geometry could not establish the required native reset."""

    def __init__(self, message, **witness):
        super().__init__(message)
        self.witness = witness

    def report(self):
        return dict(passed=False, reason=str(self), **self.witness)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _body_tree(model, root):
    result = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in result:
            result.add(body)
    return result


def _state(model, data):
    import mujoco
    specification = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(model, specification), dtype=np.float64)
    mujoco.mj_getState(model, data, values, specification)
    return values


def _joint_indices(model, joints):
    """Qpos and tangent coordinates for the named set of compiled joints."""
    import mujoco
    widths = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
              int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
              int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
              int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1)}
    qpos, dofs = [], []
    for joint in joints:
        nq, nv = widths[int(model.jnt_type[joint])]
        q = int(model.jnt_qposadr[joint]); v = int(model.jnt_dofadr[joint])
        qpos.extend(range(q, q+nq)); dofs.extend(range(v, v+nv))
    return np.asarray(qpos, dtype=int), np.asarray(dofs, dtype=int)


def _validate_config(model, config):
    import mujoco
    fields = {'hand_body_names', 'entities', 'max_projection_iterations',
              'penetration_tolerance_m', 'support_gap_tolerance_m',
              'max_translation_correction_m', 'max_rotation_correction_rad',
              'max_joint_correction_rad', 'max_slide_correction_m',
              'settle_duration_s', 'settle_damping_ratio',
              'settle_linear_speed_tolerance_m_s', 'settle_angular_speed_tolerance_rad_s'}
    scalar_options = {'settled_penetration_limit_m', 'settle_sustain_s', 'settle_damping_time_s',
                      'support_search_distance_m', 'adjacent_hand_penetration_limit_m',
                      'support_base_margin_m'}
    structured_options = {'allow_environment_pose_correction', 'adjacent_hand_body_pairs'}
    if not fields <= set(config) <= fields | scalar_options | structured_options:
        raise ValueError('T=0 calibration requires every explicit geometry, drift and settling setting')
    if type(config.get('allow_environment_pose_correction', False)) is not bool:
        raise ValueError('Environment pose correction must be explicitly boolean')
    for key in set(config) - {'hand_body_names', 'entities', 'max_projection_iterations'} - structured_options:
        value = config[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError('Calibration quantity must be positive and finite: '+key)
    if config.get('settle_sustain_s', 0.) > config['settle_duration_s']:
        raise ValueError('The settling budget must cover the convergence interval')
    if type(config['max_projection_iterations']) is not int or config['max_projection_iterations'] < 1:
        raise ValueError('Calibration needs a positive bounded projection iteration count')
    hand_names = config['hand_body_names']
    if not isinstance(hand_names, list) or not 1 <= len(hand_names) <= 2 or len(set(hand_names)) != len(hand_names):
        raise ValueError('Calibration requires the one or two participating hand roots')
    hand_bodies = set()
    hand_groups = []
    for name in hand_names:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body <= 0:
            raise ValueError('Unknown calibration hand root: '+name)
        descendants = _body_tree(model, body)
        if hand_bodies & descendants:
            raise ValueError('Overlapping hand roots in calibration')
        hand_bodies |= descendants
        hand_groups.append(descendants)
    rubbing_pairs = set()
    for pair in config.get('adjacent_hand_body_pairs', ()):
        if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(name, str) for name in pair):
            raise ValueError('Adjacent hand contacts must name two explicit native bodies')
        ids = frozenset(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in pair)
        if len(ids) != 2 or not any(ids <= group for group in hand_groups):
            raise ValueError('Adjacent hand contacts must belong to one participating hand')
        rubbing_pairs.add(ids)
    if not isinstance(config['entities'], dict) or not config['entities']:
        raise ValueError('Calibration needs explicit physical entity/support evidence')
    owned_bodies = set(hand_bodies)
    entities = {}
    for name, spec in config['entities'].items():
        if set(spec) != {'body_name', 'initial_support'}:
            raise ValueError('Every calibration entity requires a root and explicit initial support')
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec['body_name'])
        if body <= 0:
            raise ValueError('Unknown calibration entity root: '+spec['body_name'])
        bodies = _body_tree(model, body)
        if bodies & owned_bodies:
            raise ValueError('Overlapping entity/hand trees in calibration')
        owned_bodies |= bodies
        support = spec['initial_support']
        if set(support) != {'mode', 'support_body_names'} or support['mode'] not in ('environment', 'hand_held', 'airborne', 'static'):
            raise ValueError('Explicit initial support mode is required')
        support_names = support['support_body_names']
        if not isinstance(support_names, list) or len(set(support_names)) != len(support_names):
            raise ValueError('Support body names must be a distinct list')
        if (support['mode'] == 'environment') != bool(support_names):
            raise ValueError('Only environment-supported entities declare support bodies')
        support_bodies = set()
        for support_name in support_names:
            target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, support_name)
            if target < 0:
                raise ValueError('Unknown static support body: '+support_name)
            declared_roots = {row['body_name'] for row in config['entities'].values()}
            if target and support_name not in declared_roots:
                raise ValueError('Environment support must bind a declared rigid entity root')
            support_bodies |= _body_tree(model, target) if target else {
                b for b in _body_tree(model, target) if model.body_weldid[b] == 0}
        if support_bodies & (bodies | hand_bodies):
            raise ValueError('Environment support overlaps the supported entity or a hand')
        joints = [j for j in range(model.njnt) if int(model.jnt_bodyid[j]) in bodies]
        qpos, dofs = _joint_indices(model, joints)
        if support['mode'] == 'static' and len(dofs):
            raise ValueError('Static entity declaration has dynamic joints')
        if support['mode'] != 'static' and not len(dofs):
            raise ValueError('Movable entity declaration has no dynamic coordinates')
        entities[name] = dict(body=body, bodies=bodies, joints=joints, qpos=qpos, dofs=dofs,
                              support_bodies=support_bodies, mode=support['mode'])
    all_joints = [j for j in range(model.njnt) if int(model.jnt_bodyid[j]) not in hand_bodies]
    declared_joints = {j for entity in entities.values() for j in entity['joints']}
    if set(all_joints) != declared_joints:
        raise ValueError('Every non-hand dynamic coordinate must belong to a calibrated entity')
    for joint in all_joints:
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            first = int(model.jnt_dofadr[joint])
            if np.any(model.dof_armature[first:first+6] != 0):
                raise ValueError('Free object armature must be exactly zero')
    owners = {body:name for name,entity in entities.items() for body in entity['bodies']}
    for equality in range(model.neq):
        if not model.eq_active0[equality] or model.eq_type[equality] not in (mujoco.mjtEq.mjEQ_WELD,mujoco.mjtEq.mjEQ_CONNECT):
            continue
        first, second = int(model.eq_obj1id[equality]), int(model.eq_obj2id[equality])
        first_owner = owners[first] if first in owners else None
        second_owner = owners[second] if second in owners else None
        dynamic_first = first_owner is not None and len(entities[first_owner]['dofs']) > 0
        dynamic_second = second_owner is not None and len(entities[second_owner]['dofs']) > 0
        if first_owner != second_owner and (dynamic_first or dynamic_second):
            raise ValueError('Formal scene must not pin a passive object to a hand, environment or external body')
    return entities, hand_bodies, rubbing_pairs


def _check_drift(model, data, initial, entities, config):
    import mujoco
    tangent = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, tangent, 1., initial, data.qpos)
    rows = {}
    for name, entity in entities.items():
        translations, rotations, joint_angles, slides = [], [], [], []
        for joint in entity['joints']:
            first = int(model.jnt_dofadr[joint]); kind = model.jnt_type[joint]
            if kind == mujoco.mjtJoint.mjJNT_FREE:
                translations.append(float(np.linalg.norm(tangent[first:first+3])))
                rotations.append(float(np.linalg.norm(tangent[first+3:first+6])))
            elif kind == mujoco.mjtJoint.mjJNT_BALL:
                rotations.append(float(np.linalg.norm(tangent[first:first+3])))
            elif kind == mujoco.mjtJoint.mjJNT_HINGE:
                joint_angles.append(abs(float(tangent[first])))
            elif kind == mujoco.mjtJoint.mjJNT_SLIDE:
                slides.append(abs(float(tangent[first])))
            if model.jnt_limited[joint] and kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                value = data.qpos[model.jnt_qposadr[joint]]
                if not model.jnt_range[joint, 0] <= value <= model.jnt_range[joint, 1]:
                    raise InitialCalibrationError('T=0 correction exceeded physical joint limits: '+str(model.joint(joint).name))
        row = dict(translation_m=max(translations, default=0.), rotation_rad=max(rotations, default=0.),
                   joint_correction_rad=max(joint_angles, default=0.), slide_correction_m=max(slides, default=0.))
        for key, limit in [('translation_m','max_translation_correction_m'), ('rotation_rad','max_rotation_correction_rad'),
                           ('joint_correction_rad','max_joint_correction_rad'), ('slide_correction_m','max_slide_correction_m')]:
            free_environment_pose = (config.get('allow_environment_pose_correction', False)
                                     and entity['mode'] == 'environment'
                                     and key in ('translation_m', 'rotation_rad'))
            if not math.isfinite(row[key]) or (not free_environment_pose and row[key] > config[limit]):
                raise InitialCalibrationError(f'T=0 asset/pose mismatch: {name} {key}={row[key]} exceeds {config[limit]}')
        rows[name] = row
    return rows


def _gap_row(model, data, first_body, second_body, first_point, second_point, normal):
    import mujoco
    first = np.zeros((3, model.nv)); second = np.zeros_like(first)
    rotation = np.zeros_like(first)
    mujoco.mj_jac(model, data, first, rotation, first_point, first_body)
    mujoco.mj_jac(model, data, second, rotation, second_point, second_body)
    return normal @ (second-first)


def _apply_normal_correction(model, data, row, change_m, movable):
    import mujoco
    row[~movable] = 0.
    norm2 = float(row @ row)
    if not math.isfinite(norm2) or norm2 <= np.finfo(float).tiny:
        raise InitialCalibrationError('Initial penetration/support gap cannot be corrected by movable object coordinates')
    tangent = row*(change_m/norm2)
    mujoco.mj_integratePos(model, data.qpos, tangent, 1.)
    mujoco.mj_forward(model, data)


def _support_witness(model, data, entity, limit_m):
    from library.coupling_modes import ordered_geom_distance
    object_geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in entity['bodies']]
    support_geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in entity['support_bodies']]
    witnesses = []
    explicit = {frozenset((int(a),int(b))) for a,b in zip(model.pair_geom1,model.pair_geom2)}
    for first in object_geoms:
        for second in support_geoms:
            if not (model.geom_contype[first] & model.geom_conaffinity[second]
                    or model.geom_contype[second] & model.geom_conaffinity[first]
                    or frozenset((first,second)) in explicit):
                continue
            segment = np.empty(6)
            gap = ordered_geom_distance(model, data, first, second, limit_m, segment)
            if math.isfinite(gap) and gap < limit_m:
                witnesses.append((gap, first, second, segment.copy()))
    if not witnesses:
        raise InitialCalibrationError('Declared static support lies beyond the bounded initial calibration distance')
    return min(witnesses, key=lambda value:value[0])



def _support_speeds(model, data, entities):
    import mujoco
    output = {}
    for name, entity in entities.items():
        velocity = np.empty(6)
        linear = angular = 0.
        for body in entity['bodies']:
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            if not np.isfinite(velocity).all():
                raise ValueError('Non-finite native settling velocity: '+name)
            linear = max(linear, float(np.linalg.norm(velocity[3:])))
            angular = max(angular, float(np.linalg.norm(velocity[:3])))
        output[name] = dict(linear_m_s=linear, angular_rad_s=angular)
    return output


def _support_load(model, data, entity):
    import mujoco
    support_force = np.zeros(3)
    normal_load = 0.
    force = np.empty(6)
    for index, contact in enumerate(data.contact):
        if contact.efc_address < 0:
            continue
        first, second = (int(model.geom_bodyid[g]) for g in contact.geom)
        if first in entity['support_bodies'] and second in entity['bodies']:
            sign = 1.
        elif first in entity['bodies'] and second in entity['support_bodies']:
            sign = -1.
        else:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        support_force += sign * (contact.frame.reshape(3, 3).T @ force[:3])
        normal_load += max(0., float(force[0]))
    return normal_load, support_force


def calibrate_initial_state(model, data, config, *, frozen_entities=()):
    """Apply one bounded authoring calibration to this already compiled complete scene.

    Returns measured corrections and native step count. No hand coordinate is
    optimized. Supported objects alone receive settling dynamics; airborne and
    hand-held objects receive only the preceding geometry projection. Any entity
    named in `frozen_entities` is excluded from both geometry projection and
    settling dynamics so its pose remains strictly unchanged.
    """
    import mujoco
    entities, hand_bodies, rubbing_pairs = _validate_config(model, config)
    frozen = set(frozen_entities or ())
    if not frozen <= set(entities):
        raise ValueError('Unknown frozen calibration entities: ' + ', '.join(sorted(frozen - set(entities))))
    if any(entities[name]['mode'] == 'environment' for name in frozen):
        raise ValueError('Environment-supported settling entity cannot be frozen')
    if data.time != 0 or not np.isfinite(data.qpos).all():
        raise ValueError('Initial calibration requires a finite T=0 scene')
    if not np.array_equal(data.eq_active,model.eq_active0):
        raise ValueError('Initial calibration must use the final scene equality activation state')
    if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
        raise ValueError('Initial calibration must not inherit external assistance forces')
    initial_state_sha256 = hashlib.sha256(_state(model,data).astype('<f8',copy=False).tobytes()).hexdigest()
    initial = data.qpos.copy()
    hand_joints = [j for j in range(model.njnt) if int(model.jnt_bodyid[j]) in hand_bodies]
    hand_qpos, hand_dofs = _joint_indices(model, hand_joints)
    movable = np.zeros(model.nv, dtype=bool)
    settle_dofs = np.zeros(model.nv, dtype=bool)
    settle_qpos = np.zeros(model.nq, dtype=bool)
    for name, entity in entities.items():
        if name not in frozen:
            movable[entity['dofs']] = True
        if entity['mode'] == 'environment':
            settle_dofs[entity['dofs']] = True
            settle_qpos[entity['qpos']] = True
    data.qvel[:] = 0.
    data.qacc_warmstart[:] = 0.
    mujoco.mj_forward(model, data)
    rubbing_limit = config.get('adjacent_hand_penetration_limit_m', 0.)
    depth_limit = config['penetration_tolerance_m']
    settled_limit = config.get('settled_penetration_limit_m', depth_limit)
    support_search = config.get('support_search_distance_m', config['max_translation_correction_m'])
    support_search += config['support_gap_tolerance_m']
    supported = {name: entity for name, entity in entities.items() if entity['mode'] == 'environment'}
    gravity = np.asarray(model.opt.gravity)

    def shallow_adjacent_rub(contact):
        if not -rubbing_limit <= contact.dist < 0 or not rubbing_pairs:
            return False
        return frozenset(int(model.geom_bodyid[g]) for g in contact.geom) in rubbing_pairs

    def resident_depth():
        return max((max(0., -float(c.dist)) for c in data.contact if not shallow_adjacent_rub(c)), default=0.)

    initial_depth = resident_depth()
    movable_bodies = {b for name, entity in entities.items() if name not in frozen and len(entity['dofs']) for b in entity['bodies']}
    iterations = 0
    for iterations in range(1, config['max_projection_iterations']+1):
        corrected = False
        # Re-evaluate after each correction; never use stale contact transforms.
        nonmovable_pen = next((c for c in data.contact
            if c.dist < -depth_limit and not shallow_adjacent_rub(c)
            and int(model.geom_bodyid[int(c.geom[0])]) not in movable_bodies
            and int(model.geom_bodyid[int(c.geom[1])]) not in movable_bodies), None)
        if nonmovable_pen is not None:
            g1, g2 = map(int, nonmovable_pen.geom)
            first, second = model.geom(g1).name, model.geom(g2).name
            distance = float(nonmovable_pen.dist)
            bodies = frozenset(int(model.geom_bodyid[g]) for g in (g1, g2))
            limit = max(depth_limit, rubbing_limit) if bodies in rubbing_pairs else depth_limit
            raise InitialCalibrationError(
                f'T=0 non-movable bodies penetrate ({first} vs {second}: {distance:.6f} m); revise hand or static scene placement',
                reference_time_s=0., geoms=[first, second], signed_gap_m=distance, limit_m=limit)
        penetrating = next((c for c in data.contact if c.dist < -depth_limit and not shallow_adjacent_rub(c)), None)
        if penetrating is not None:
            first, second = map(int, penetrating.geom)
            normal = penetrating.frame[:3].copy()
            point = penetrating.pos.copy()
            row = _gap_row(model,data,int(model.geom_bodyid[first]),int(model.geom_bodyid[second]),point,point,normal)
            _apply_normal_correction(model,data,row,-float(penetrating.dist),movable)
            corrected = True
        else:
            for entity in entities.values():
                if entity['mode'] != 'environment':
                    continue
                gap,first,second,segment = _support_witness(model,data,entity,
                    support_search)
                if gap > config['support_gap_tolerance_m']:
                    direction = segment[3:]-segment[:3]
                    norm = np.linalg.norm(direction)
                    if norm == 0 or not np.isfinite(direction).all():
                        raise InitialCalibrationError('Static support witness has no finite surface normal')
                    normal = direction/norm
                    row = _gap_row(model,data,int(model.geom_bodyid[first]),int(model.geom_bodyid[second]),
                                   segment[:3],segment[3:],normal)
                    selected = np.zeros(model.nv,dtype=bool); selected[entity['dofs']] = True
                    _apply_normal_correction(model,data,row,-gap,selected)
                    corrected = True
                    break
        _check_drift(model,data,initial,entities,config)
        if not corrected:
            break
    if resident_depth() > depth_limit:
        raise InitialCalibrationError('Bounded initial normal projection did not converge')
    for entity in entities.values():
        if entity['mode'] == 'environment':
            gap, _, _, _ = _support_witness(model,data,entity,
                support_search)
            if gap > config['support_gap_tolerance_m']:
                raise InitialCalibrationError('Bounded initial support projection did not converge')
    geometry_state = data.qpos.copy()
    saved_damping = model.dof_damping.copy()
    saved_body_mass = model.body_mass.copy() if frozen else None
    saved_body_inertia = model.body_inertia.copy() if frozen else None
    physics_steps = stable_steps = 0
    dt = float(model.opt.timestep)
    required_stable_steps = math.ceil(config['settle_sustain_s']/dt) if 'settle_sustain_s' in config else 0

    def within_speed(speeds):
        return (speeds['linear_m_s'] <= config['settle_linear_speed_tolerance_m_s']
                and speeds['angular_rad_s'] <= config['settle_angular_speed_tolerance_rad_s'])

    try:
        if settle_dofs.any():
            max_steps = int(math.floor(config['settle_duration_s']/dt + 1e-9))
            if max_steps < max(required_stable_steps, 1):
                raise ValueError('Configured settling duration is shorter than its required native interval')
            frozen_bodies = set()
            if frozen:
                for name in frozen:
                    frozen_bodies |= entities[name]['bodies']
                for body_id in frozen_bodies:
                    model.body_mass[body_id] = 1e6
                    model.body_inertia[body_id] = 1e6
                mujoco.mj_setConst(model, mujoco.MjData(model))
                mujoco.mj_forward(model, data)
            mass = np.empty((model.nv,model.nv))
            mujoco.mj_fullM(model,mass,data.qM)
            damping_time = config.get('settle_damping_time_s', config['settle_duration_s'])
            damping = 2*config['settle_damping_ratio']*np.diag(mass)/damping_time
            model.dof_damping[settle_dofs] = np.maximum(saved_damping[settle_dofs],damping[settle_dofs])
            for physics_steps in range(1, max_steps+1):
                data.qpos[~settle_qpos] = geometry_state[~settle_qpos]
                data.qvel[~settle_dofs] = 0.
                data.qacc_warmstart[~settle_dofs] = 0.
                if frozen_bodies:
                    for body_id in frozen_bodies:
                        data.xfrc_applied[body_id, :3] = -model.body_mass[body_id] * gravity
                mujoco.mj_forward(model,data)
                mujoco.mj_step(model,data)
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise InitialCalibrationError('Non-finite native initial settling state')
                data.qpos[~settle_qpos] = geometry_state[~settle_qpos]
                data.qvel[~settle_dofs] = 0.
                if required_stable_steps:
                    mujoco.mj_forward(model, data)
                    still = all(map(within_speed, _support_speeds(model, data, supported).values()))
                    if still and resident_depth() <= settled_limit:
                        still = all(load > 0 and force @ -gravity > 0
                                    for load, force in (_support_load(model, data, entry)
                                                       for entry in supported.values()))
                    else:
                        still = False
                    stable_steps = stable_steps+1 if still else 0
                    if stable_steps >= required_stable_steps:
                        break
    finally:
        model.dof_damping[:] = saved_damping
        if frozen:
            model.body_mass[:] = saved_body_mass
            model.body_inertia[:] = saved_body_inertia
            data.xfrc_applied[:] = 0.
            mujoco.mj_setConst(model, mujoco.MjData(model))
    mujoco.mj_forward(model,data)
    residual_speed = _support_speeds(model, data, supported)
    for name, speeds in residual_speed.items():
        if not within_speed(speeds):
            raise InitialCalibrationError(f'Bounded static settling left non-negligible object motion: {name} '
                                          f'linear_m_s={speeds["linear_m_s"]} angular_rad_s={speeds["angular_rad_s"]}')
    if supported and stable_steps < required_stable_steps:
        raise InitialCalibrationError('Supported objects failed to sustain stable native rest within the settling budget')
    if not np.array_equal(data.qpos[hand_qpos],initial[hand_qpos]):
        raise ValueError('Initial calibration changed the locked hand configuration')
    if frozen:
        frozen_qpos_parts = [entities[name]['qpos'] for name in sorted(frozen) if len(entities[name]['qpos'])]
        if frozen_qpos_parts:
            frozen_qpos = np.concatenate(frozen_qpos_parts)
            if not np.array_equal(data.qpos[frozen_qpos], initial[frozen_qpos]):
                raise ValueError('Initial calibration changed a frozen entity configuration')
    data.time = 0.
    data.qvel[:] = 0.
    data.qfrc_applied[:] = 0.
    data.xfrc_applied[:] = 0.
    data.qacc_warmstart[:] = 0.
    mujoco.mj_forward(model,data)
    data.qacc_warmstart[:] = 0.
    depth = resident_depth()
    ignored_rub = max((-float(c.dist) for c in data.contact if shallow_adjacent_rub(c)), default=0.)
    if depth > settled_limit:
        raise InitialCalibrationError('Settled initial state retains excessive penetration',
                                      signed_gap_m=-depth, limit_m=settled_limit)
    support_report = {}
    for name,entity in entities.items():
        if entity['mode'] == 'environment':
            gap,first,second,_ = _support_witness(model,data,entity,
                support_search)
            if abs(gap) > max(config['support_gap_tolerance_m'],settled_limit):
                raise InitialCalibrationError('Settled object has not established its declared support',
                                              entity=name, signed_gap_m=gap)
            normal_load, support_force = _support_load(model, data, entity)
            if not normal_load > 0 or not float(support_force @ -gravity) > 0:
                raise InitialCalibrationError('Declared initial support carries no gravity-opposing load: '+name)
            support_report[name] = dict(signed_gap_m=gap,object_geom_id=first,support_geom_id=second,
                normal_force_n=normal_load,force_world_n=support_force.tolist(),
                residual_speed=residual_speed[name])
    return dict(schema='reference_bundle.initial_calibration.v1',
        native_physics_steps=physics_steps,settle_duration_s=physics_steps*dt,
        sustained_rest_duration_s=stable_steps*dt,
        ignored_adjacent_hand_penetration_m=ignored_rub,
        initial_state_sha256=initial_state_sha256,
        temporary_assistance='authoring_configuration_locks_and_damping',
        projection_iterations=iterations,initial_max_penetration_m=initial_depth,final_max_penetration_m=depth,
        settled_penetration_limit_m=settled_limit,
        entity_corrections=_check_drift(model,data,initial,entities,config),support=support_report,
        hand_configuration_unchanged=True,temporary_model_parameters_restored=bool(
            np.array_equal(model.dof_damping,saved_damping)
            and (not frozen or (np.array_equal(model.body_mass,saved_body_mass)
                                and np.array_equal(model.body_inertia,saved_body_inertia)))),
        config=config)


def export_formal_reset(model, data, compiled_model_sha256, output, calibration_report):
    """Atomically freeze the calibrated integration state; existing output is an error."""
    import mujoco
    if (data.time != 0 or np.any(data.qvel) or np.any(data.qacc_warmstart)
            or np.any(data.qfrc_applied) or np.any(data.xfrc_applied)):
        raise ValueError('formal_reset requires time zero, zero velocity/warmstart and zero assistance')
    if (not isinstance(compiled_model_sha256,str) or len(compiled_model_sha256)!=64
            or any(c not in '0123456789abcdef' for c in compiled_model_sha256)):
        raise ValueError('formal_reset requires the exact compiled model SHA-256')
    values = _state(model,data)
    if not np.isfinite(values).all():
        raise ValueError('formal_reset integration state must be finite')
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    arrays = output/'FORMAL_RESET.npz'
    temporary = arrays.with_suffix('.npz.tmp')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream,integration_state=values)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary,arrays)
    state_digest = hashlib.sha256(values.astype('<f8',copy=False).tobytes()).hexdigest()
    record = dict(schema='reference_bundle.formal_reset.v1',mujoco_version=mujoco.__version__,
        compiled_model_sha256=compiled_model_sha256,state_spec='mjSTATE_INTEGRATION',
        native_step=0,assistance='none',arrays=dict(path=arrays.name,sha256=sha(arrays)),
        state_sha256=state_digest,calibration=calibration_report)
    path=output/'FORMAL_RESET.json';temporary=path.with_suffix('.json.tmp')
    with temporary.open('x') as stream:
        stream.write(json.dumps(record,indent=2,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    return dict(path=str(path),sha256=sha(path))
