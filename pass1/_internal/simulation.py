from __future__ import annotations

import math
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .common import GateError
from .model import PoseSampler, body_pose


TASK_PURPOSES = {
    'grasp': {'lift', 'hold'}, 'place': {'target', 'release', 'support'},
    'pick_place': {'lift', 'target', 'release', 'support'},
    'tool_use': {'tool_control', 'effect'}, 'articulated': {'articulation'},
    'handover': {'receiver_hold', 'giver_release'}, 'bimanual': {'coordination', 'effect'},
    'push': {'displacement', 'contact'}, 'slide': {'displacement', 'contact'},
    'press': {'actuation'}, 'in_hand': {'relative_motion', 'hold'},
}


def contact_frame_at(timestamps, time):
    """Hold the current contact label until the next sample's timestamp.

    Selecting the next frame anticipates contact changes by up to one source
    interval and can report missing contact before the labelled event occurs.
    """
    return int(np.clip(np.searchsorted(timestamps, time, side='right')-1,
                       0, len(timestamps)-1))


class ObjectReferenceSampler:
    """Sample only observed knots or an interval bounded by adjacent observed knots."""
    def __init__(self, t, poses, valid):
        self.t = t
        self.poses = poses
        self.valid = valid
        self.snap = min(1e-9, float(np.min(np.diff(t))) / 4)
        # Invalid rotations, including NaN placeholders, must never enter Slerp.
        values = poses if valid is None else np.where(valid[:, None, None], poses, np.eye(4))
        self.sampler = PoseSampler(t, values)

    def at(self, time):
        if self.valid is None:
            return self.sampler.at(time)
        right = int(np.searchsorted(self.t, time))
        for i in (right, right - 1):
            if 0 <= i < len(self.t) and abs(time - self.t[i]) <= self.snap:
                return self.poses[i] if self.valid[i] else None
        if right == 0 or right == len(self.t) or not (self.valid[right-1] and self.valid[right]):
            return None
        return self.sampler.at(time)


def evaluate_task(channels, task, op_type):
    predicates = task.get('predicates', [])
    required = TASK_PURPOSES.get(op_type)
    if task.get('scope') == 'rigid_motion_replay':
        required={'reference_position','reference_rotation','expected_contact'}
    if not required or not required.issubset({p.get('purpose') for p in predicates}):
        raise GateError('task_success_predicates_incomplete:' + op_type, pending=True)
    rows = []
    t = channels['time_s']
    for p in predicates:
        if p['channel'] not in channels:
            raise GateError('unknown_task_channel:' + p['channel'])
        start, end = p['window_s']
        if not np.isfinite([start,end]).all() or start < 0 or end <= start or end > t[-1] + 1e-8:
            raise GateError('task_window_outside_actual_rollout')
        mask = (t >= start-1e-9) & (t <= end+1e-9)
        channel = p['channel']
        kind, _, name = channel.partition(':')
        if kind in ('reference_position_error', 'reference_rotation_error') and 'object_reference_valid:'+name in channels:
            if not np.asarray(channels['object_reference_valid:'+name])[mask].all():
                raise GateError('missing_object_reference_in_task_window:' + name, pending=True)
        values = np.asarray(channels[channel])[mask]
        if 'component' in p:
            values = values[:, int(p['component'])]
        if not len(values) or values.ndim != 1 or not np.isfinite(values).all():
            raise GateError('task_requires_finite_scalar_measurement')
        if 'min' not in p and 'max' not in p:
            raise GateError('task_threshold_missing')
        if not np.isfinite([p.get('min', 0), p.get('max', 0)]).all():
            raise GateError('task_threshold_nonfinite')
        ok = (values >= p.get('min', -np.inf)) & (values <= p.get('max', np.inf))
        reducer = p.get('reducer', 'all')
        if reducer == 'all':
            passed = bool(ok.all())
        elif reducer == 'any':
            passed = bool(ok.any())
        else:
            raise GateError('unsupported_task_reducer')
        rows.append(dict(purpose=p['purpose'], channel=p['channel'], passed=passed,
                         minimum=float(values.min()), maximum=float(values.max()),
                         fraction=float(ok.mean()), samples=len(values), definition=p))
    return all(row['passed'] for row in rows), rows


def replay(binding, a, reference, settings, task, op_type, out):
    m, d = binding.model, binding.data
    if str(reference['binding_identity']) != binding.identity:
        raise GateError('retarget_model_identity_mismatch')
    if not binding.objects:
        raise GateError('no_objects_for_dynamic_validation', pending=True)
    if not np.allclose(m.opt.gravity, [0, 0, -9.81], atol=.02):
        raise GateError('requires_declared_earth_gravity')
    if m.opt.disableflags != 0:
        raise GateError('disabled_physics_features')
    dt = float(m.opt.timestep)
    t = reference['timestamps']-reference['timestamps'][0]
    roots, q = reference['root_pose'], reference['q_command']
    duration = float(t[-1]+settings['settle_s'])
    if not 0 < dt <= settings['max_timestep_s'] or duration <= 0:
        raise GateError('invalid_simulation_timing')
    steps = math.ceil(duration/dt)
    if steps > settings['max_steps']:
        raise GateError('simulation_budget_exceeded', pending=True)
    samplers = [PoseSampler(t, roots[:, i]) for i in range(len(binding.hands))]
    validity = a.get('object_valid')
    object_samplers = [ObjectReferenceSampler(t, a['object_pose'][:, i], None if validity is None else validity[:, i])
                       for i in (o['source_index'] for o in binding.objects)]
    binding.initialize(a, roots, q[0])
    binding.snapshot(out)
    channels = {'time_s': [], 'q_actual': [], 'q_command': [], 'actuator_position_command': [], 'q_velocity': [],
                'q_acceleration': [], 'actuator_force': [], 'joint_actuation_torque': [],
                'hand_pose': [], 'object_pose': [],
                'penetration_m': [], 'self_penetration_m': []}
    for o in binding.objects:
        for prefix in ('position', 'displacement', 'reference_position_error', 'reference_rotation_error', 'support_contact'):
            channels[prefix+':'+o['id']] = []
        for h in binding.hands:
            for prefix in ('contact', 'normal_force', 'relative_position', 'relative_rotation_change', 'expected_contact_missing'):
                channels[f"{prefix}:{h['side']}:{o['id']}"] = []
            channels[f"finger_normal_force:{h['side']}:{o['id']}"] = []
    for name in binding.monitored:
        channels['joint:'+name] = []
    object_initial = [body_pose(d, o['body_id']) for o in binding.objects]
    relative_initial = {(h['side'],o['id']): np.linalg.inv(body_pose(d,h['body_id'])) @ body_pose(d,o['body_id'])
                        for h in binding.hands for o in binding.objects}
    all_hand_bodies = set().union(*(h['body_ids'] for h in binding.hands))
    peak_acceleration_event = {'absolute_rad_s2': -1.}
    for o in binding.objects:
        channels['object_reference_valid:'+o['id']] = []

    def record():
        # Recompute all pose/contact/force channels at the same post-step state.
        mujoco.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(w.number for w in d.warning):
            raise GateError('simulation_instability_or_warning')
        now = float(d.time)
        desired = np.array([np.interp(now,t,q[:,i]) for i in range(q.shape[1])])
        peak_index=int(np.argmax(np.abs(d.qacc[binding.vadr])))
        peak=float(abs(d.qacc[binding.vadr[peak_index]]))
        capture_peak=peak>peak_acceleration_event['absolute_rad_s2']
        peak_contacts=[]
        if capture_peak:
            peak_acceleration_event.update(absolute_rad_s2=peak,time_s=now,
                joint=m.joint(int(binding.jids[peak_index])).name,
                q_actual_rad=float(d.qpos[binding.qadr[peak_index]]),
                q_reference_rad=float(desired[peak_index]),
                q_velocity_rad_s=float(d.qvel[binding.vadr[peak_index]]),
                actuator_command_rad=float(d.ctrl[binding.aids[peak_index]]),
                active_joint_limits=[dict(joint=m.joint(int(d.efc_id[e])).name,force=float(d.efc_force[e]))
                    for e in range(d.nefc) if d.efc_type[e]==int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)])
        channels['time_s'].append(now)
        for key, value in [('q_actual', d.qpos[binding.qadr]), ('q_command', desired),
                           ('actuator_position_command',d.ctrl[binding.aids]),
                           ('q_velocity',d.qvel[binding.vadr]),('q_acceleration',d.qacc[binding.vadr]),
                           ('actuator_force',d.actuator_force[binding.aids]),
                           ('joint_actuation_torque',d.qfrc_actuator[binding.vadr])]:
            channels[key].append(value.copy())
        hand_poses = [body_pose(d, h['body_id']) for h in binding.hands]
        object_poses = [body_pose(d, o['body_id']) for o in binding.objects]
        channels['hand_pose'].append(hand_poses); channels['object_pose'].append(object_poses)
        penetration, self_penetration = 0., 0.
        contacts = {}
        finger_forces = {(h['side'],o['id']):np.zeros(5) for h in binding.hands for o in binding.objects}
        support = {o['id']: 0 for o in binding.objects}
        for i, c in enumerate(d.contact[:d.ncon]):
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            depth = max(0., -float(c.dist))
            penetration = max(penetration, depth)
            if b1 in all_hand_bodies and b2 in all_hand_bodies:
                self_penetration = max(self_penetration, depth)
            force = np.zeros(6)
            mujoco.mj_contactForce(m,d,i,force)
            if capture_peak and force[0]>.01:
                peak_contacts.append(dict(geom1=m.geom(int(c.geom1)).name,geom2=m.geom(int(c.geom2)).name,
                    normal_force_n=float(force[0]),penetration_m=depth))
            # Near-contact margins without positive normal force are not support.
            if force[0] <= settings['contact_force_threshold_n']:
                continue
            for o in binding.objects:
                if ((b1 in o['body_ids'] and c.geom2 in binding.support_geoms)
                    or (b2 in o['body_ids'] and c.geom1 in binding.support_geoms)):
                    support[o['id']] += 1
                for h in binding.hands:
                    if ((b1 in o['body_ids'] and b2 in h['body_ids']) or (b2 in o['body_ids'] and b1 in h['body_ids'])):
                        key = (h['side'], o['id'])
                        count, total = contacts.get(key, (0, 0.))
                        contacts[key] = count+1, total+float(force[0])
                        hand_body=b1 if b1 in h['body_ids'] else b2
                        body_name=m.body(hand_body).name
                        for finger_index,finger in enumerate(('thumb','index','middle','ring','pinky')):
                            if body_name.startswith(h['side']+'_'+finger+'_'):
                                finger_forces[key][finger_index]+=float(force[0])
                                break
        channels['penetration_m'].append(penetration)
        if capture_peak:
            peak_acceleration_event['contacts']=sorted(peak_contacts,key=lambda c:-c['normal_force_n'])[:12]
        channels['self_penetration_m'].append(self_penetration)
        for i, o in enumerate(binding.objects):
            pose = object_poses[i]
            ref = object_samplers[i].at(now)
            channels['position:'+o['id']].append(pose[:3,3].copy())
            channels['displacement:'+o['id']].append(pose[:3,3]-object_initial[i][:3,3])
            channels['object_reference_valid:'+o['id']].append(ref is not None)
            position_error = rotation_error = np.nan
            if ref is not None:
                position_error = float(np.linalg.norm(pose[:3,3] - ref[:3,3]))
                rotation_error = float(Rotation.from_matrix(ref[:3,:3].T @ pose[:3,:3]).magnitude())
            channels['reference_position_error:'+o['id']].append(position_error)
            channels['reference_rotation_error:'+o['id']].append(rotation_error)
            channels['support_contact:'+o['id']].append(support[o['id']])
            for j, h in enumerate(binding.hands):
                rel = np.linalg.inv(hand_poses[j])@pose
                count, force = contacts.get((h['side'],o['id']), (0,0.))
                suffix = f":{h['side']}:{o['id']}"
                channels['contact'+suffix].append(count)
                source_frame=contact_frame_at(t,now)
                expected=a.get('contact')
                wanted=expected is not None and expected[source_frame,h['source_index'],o['source_index']]==1
                channels['expected_contact_missing'+suffix].append(int(wanted and count==0))
                channels['normal_force'+suffix].append(force)
                channels['finger_normal_force'+suffix].append(finger_forces[(h['side'],o['id'])].copy())
                channels['relative_position'+suffix].append(rel[:3,3])
                channels['relative_rotation_change'+suffix].append(float(Rotation.from_matrix(
                    relative_initial[h['side'],o['id']][:3,:3].T@rel[:3,:3]).magnitude()))
        for name, j in binding.monitored.items():
            channels['joint:'+name].append(float(d.qpos[m.jnt_qposadr[j]]))
    record()
    for step in range(steps):
        now = float(d.time)
        desired = np.array([np.interp(now,t,q[:,i]) for i in range(q.shape[1])])
        binding.command([s.at(now) for s in samplers], desired)
        # The only integration call; object qpos is NEVER written after initialization.
        mujoco.mj_step(m,d)
        record()
    log = {k: np.asarray(v) for k,v in channels.items()}
    np.savez_compressed(out/'rollout.npz', **log)
    task_passed, predicate_results = evaluate_task(log, task, op_type)
    metrics = dict(task_success=task_passed, predicates=predicate_results, steps=steps,
                   task_scope=task.get('scope','operation_semantics'),
                   timestep_s=dt, recorded_frames=len(log['time_s']),
                   q_tracking_max_rad=float(np.max(np.abs(log['q_actual']-log['q_command']))),
                   penetration_max_m=float(log['penetration_m'].max()),
                   self_penetration_max_m=float(log['self_penetration_m'].max()),
                   velocity_limit_ratio=float(np.max(np.abs(log['q_velocity'])/binding.limits('velocity'))),
                   acceleration_limit_ratio=float(np.max(np.abs(log['q_acceleration'])/binding.limits('acceleration'))),
                   torque_limit_ratio=float(np.max(np.abs(log['joint_actuation_torque'])/binding.limits('torque'))),
                   torque_measurement='qfrc_actuator_after_joint_clamping',
                   actual_joint_limit_violation_rad=float(max(0., np.max(binding.limits('lower')-log['q_actual']),
                                                              np.max(log['q_actual']-binding.limits('upper')))),
                   object_state_writes_after_initialization=0,
                   wrist_mode='mocap_weld_conditional_no_arm_validation',
                   mujoco_version=mujoco.__version__)
    metrics['peak_acceleration_event']=peak_acceleration_event
    reasons = []
    if not task_passed:
        reasons.append('task_predicate_failed')
    for metric, limit in [('q_tracking_max_rad','max_tracking_error_rad'),('penetration_max_m','max_penetration_m'),
                          ('self_penetration_max_m','max_self_penetration_m'),
                          ('actual_joint_limit_violation_rad','max_joint_limit_violation_rad')]:
        if metrics[metric] > settings[limit]:
            reasons.append('simulation_'+metric)
    for metric in ('velocity_limit_ratio','acceleration_limit_ratio','torque_limit_ratio'):
        if metrics[metric] > 1+1e-6:
            reasons.append('simulation_'+metric)
    return metrics, reasons
