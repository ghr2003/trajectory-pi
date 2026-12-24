from __future__ import annotations

import numpy as np
import mujoco
from scipy.optimize import least_squares
from .common import GateError
from .model import set_free
from .reused.scaling import make_scale_factors, apply_scales
from core.sim.passive_joints import (
    apply_reference_passive_joints,
    resolve_reference_passive_joints,
)


def retarget(binding, a, settings, out):
    """Model-name-driven bounded IK, optionally reusing calibrated anatomical scaling.

    This baseline has no learned policy and does not rescale the robot or objects.
    Every final frame is collision checked, and replay is an independent gate.
    """
    m, d = binding.model, binding.data
    roots = binding.root_poses(a)
    binding.initialize(a, roots)
    lower, upper = binding.limits('lower'), binding.limits('upper')
    previous = np.clip(d.qpos[binding.qadr], lower+1e-8, upper-1e-8)
    if settings.get('initialization') == 'published_first_frame':
        previous=np.clip(a['reference_robot_q'][0],lower+1e-8,upper-1e-8)
    targets, scale_reports = [], {}
    mode=settings.get('method','position_ik')
    if mode not in ('position_ik','project_vector'):
        raise GateError('unknown_retarget_method',pending=True)
    vector_q=None
    if mode=='project_vector':
        from .project_backend import vector_reference
        vector_q,scale_reports=vector_reference(binding,a,settings)
        if np.any(vector_q<lower-1e-7) or np.any(vector_q>upper+1e-7):
            raise GateError('project_backend_exceeds_bound_model_limits',pending=True)
    for h in binding.hands:
        points = a['keypoints'][:, h['source_index']].copy()
        if h.get('scaling'):
            c = h['scaling']
            factors = make_scale_factors(points, a['valid'][:, h['source_index']],
                                        c['palm_span_m'], c['finger_lengths_m'], tuple(c['ratio_bounds']))
            points = apply_scales(points, factors)
            scale_reports[h['side']] = dict(palm=factors.palm, fingers=factors.fingers)
        targets.append(points[:, h['indices']])
    q, errors, self_penetration, object_penetration, solver_ok = [], [], [], [], []
    hand_bodies = set().union(*(h['body_ids'] for h in binding.hands))
    validity = a.get('object_valid')
    _, pj_pos, pj_qadrs = resolve_reference_passive_joints(
        m,
        a,
        expected_names=getattr(binding, 'monitored', None),
        controlled_joint_ids={int(j) for j in binding.jids},
        expected_frames=len(a['timestamps']),
        strict=True,
    )
    for frame in range(len(a['timestamps'])):
        for i, h in enumerate(binding.hands):
            set_free(m, d, h['free_id'], roots[frame, i])
        # Source object motion is used ONLY for geometry diagnostics here.
        observed_bodies = set()
        for o in binding.objects:
            if validity is not None and not validity[frame, o['source_index']]:
                continue
            observed_bodies.update(o['body_ids'])
            if o['free_id'] is not None:
                set_free(m, d, o['free_id'], a['object_pose'][frame, o['source_index']])
        if pj_qadrs:
            apply_reference_passive_joints(m, d, pj_qadrs, pj_pos[frame])
        def residual(value):
            d.qpos[binding.qadr] = value
            mujoco.mj_forward(m, d)
            vectors = [(d.site_xpos[h['sites']] - targets[i][frame]).ravel() for i, h in enumerate(binding.hands)]
            vectors.append(settings['temporal_weight_m_per_rad'] * (value-previous))
            return np.concatenate(vectors)
        def jacobian(value):
            d.qpos[binding.qadr]=value
            mujoco.mj_forward(m,d)
            rows=[]
            for h in binding.hands:
                for site in h['sites']:
                    jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv))
                    mujoco.mj_jacSite(m,d,jp,jr,int(site))
                    rows.append(jp[:,binding.vadr])
            rows.append(settings['temporal_weight_m_per_rad']*np.eye(len(value)))
            return np.concatenate(rows,axis=0)
        if vector_q is None:
            result = least_squares(residual, previous, jac=jacobian, bounds=(lower, upper), max_nfev=settings['max_nfev'],
                                   ftol=1e-7, xtol=1e-7, gtol=1e-7)
            value,ok=result.x,bool(result.success)
        else:
            value,ok=vector_q[frame],True
        residual(value)
        q.append(value.copy())
        errors.append(np.concatenate([np.linalg.norm(d.site_xpos[h['sites']]-targets[i][frame], axis=1)
                                     for i, h in enumerate(binding.hands)]))
        sp, op = 0., 0.
        for contact in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[contact.geom1]), int(m.geom_bodyid[contact.geom2])
            depth = max(0., -float(contact.dist))
            if b1 in hand_bodies and b2 in hand_bodies:
                sp = max(sp, depth)
            if (b1 in hand_bodies and b2 in observed_bodies) or (b2 in hand_bodies and b1 in observed_bodies):
                op = max(op, depth)
        self_penetration.append(sp); object_penetration.append(op); solver_ok.append(ok)
        previous = value.copy()
    q, errors = np.asarray(q), np.asarray(errors)
    t = a['timestamps']
    velocity = np.gradient(q, t, axis=0)
    acceleration = np.gradient(velocity, t, axis=0)
    saturation = (q-lower < settings['limit_margin_rad']) | (upper-q < settings['limit_margin_rad'])
    metrics = dict(site_error_max_m=float(errors.max()), site_error_p95_m=float(np.quantile(errors, .95)),
                   limit_saturation_fraction=float(np.mean(saturation)),
                   self_penetration_max_m=max(self_penetration), object_penetration_max_m=max(object_penetration),
                   velocity_limit_ratio=float(np.max(np.abs(velocity)/binding.limits('velocity'))),
                   acceleration_limit_ratio=float(np.max(np.abs(acceleration)/binding.limits('acceleration'))),
                   solver_failed_frames=int(np.sum(~np.array(solver_ok))), scales=scale_reports,
                   solver='project_dex_retargeting_vector' if mode=='project_vector' else 'scipy_bounded_position_IK', collision_check='all_reference_frames',
                   articulated_geometry='per_frame_passive_joint_reference' if pj_qadrs else 'rigid')
    if validity is not None:
        metrics['object_observed_frames'] = {o['id']: int(validity[:, o['source_index']].sum()) for o in binding.objects}
        if not validity.all():
            metrics['collision_check'] = 'all_hand_frames_and_observed_object_frames'
            if not validity.any():
                metrics['object_penetration_max_m'] = None
    metrics['wrist_source']=binding.config.get('wrist_source','human_wrist_calibration')
    metrics['initialization']=('project_backend_midpoint_and_temporal_filter' if mode=='project_vector'
                               else settings.get('initialization','model_zero'))
    reasons = []
    for metric, limit in [('site_error_max_m','max_site_error_m'),
                          ('limit_saturation_fraction','max_limit_saturation_fraction'),
                          ('self_penetration_max_m','max_self_penetration_m'),
                          ('object_penetration_max_m','max_object_penetration_m')]:
        if metrics[metric] is not None and metrics[metric] > settings[limit]:
            reasons.append('retarget_' + metric)
    if metrics['solver_failed_frames']:
        reasons.append('retarget_solver_not_converged')
    for field in ('velocity_limit_ratio', 'acceleration_limit_ratio'):
        if metrics[field] > 1 + 1e-6:
            reasons.append('reference_' + field)
    payload = dict(timestamps=t, q_command=q, root_pose=roots, site_error_m=errors,
                   joint_names=np.array([mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for j in binding.jids]),
                   binding_identity=np.array(binding.identity))
    np.savez_compressed(out/'retarget.npz', **payload)
    return payload, metrics, reasons
