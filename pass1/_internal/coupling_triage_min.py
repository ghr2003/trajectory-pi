"""Bounded privileged native rehearsal and automatic five-mode coupling evidence.

Assistance exists only in a fresh rehearsal MjData. Formal execution restores the
same unaided reset and consumes frozen observations, never these external forces.
"""
import copy
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .common import arrays,digest,load_clip,read_json,resolve,sha256,write_json
from .model import PoseSampler,body_pose,pose_quaternion
from .physical_probe_base import (
    check_step_health,
    collect_object_body_ids,
    make_evidence_binding,
    measure_entity_contact_wrenches,
    restore_probe_state,
    snapshot_warnings,
    strip_object_external_forces,
)

MODE_NAMES=('ENV_REST','RIGID_CO_MOVING','IN_HAND_MANIPULATION','BALLISTIC_FLIGHT','SURFACE_INTERACTION')
REGIONS=('thumb','index','middle','ring','pinky','palm')
SCHEMA='reference_bundle.coupling.v1'
NEAR_INTERACTION_DISTANCE_M = .006
REHEARSAL_MODE_PRIVILEGED = 'privileged_rehearsal'
REHEARSAL_MODE_GEOMETRIC_INIT = 'geometric_init_v1'
REHEARSAL_MODES = (REHEARSAL_MODE_PRIVILEGED, REHEARSAL_MODE_GEOMETRIC_INIT)
GEOMETRIC_INIT_ASSISTANCE = 'none_geometric_init_v1'
GEOMETRIC_INIT_PROVENANCE = 'declared_geometric_init_not_measured'
PRIVILEGED_REHEARSAL_PROVENANCE = 'privileged_rehearsal_measured'
GEOMETRIC_INIT_UNMEASURED_CHANNELS = (
    'contact_forces',
    'dynamic_tracking',
    'liftoff_feasibility',
    'release_stability',
    'unaided_rollout',
)
GEOMETRIC_INIT_CHANNEL_MEASUREMENT_STATUS = {
    'contact_forces': 'unknown',
    'dynamic_tracking': 'unknown',
    'liftoff_feasibility': 'unknown',
    'release_stability': 'unknown',
    'unaided_rollout': 'unknown',
    'kinematic_geometry': 'measured_fk',
}
_GEOMETRIC_INIT_FORBIDDEN_ARRAYS = (
    'actual_wrist_root_pose',
    'actual_body_pose',
    'q_actual',
    'assistance_force',
    'assistance_torque',
    'actuated',
)


def require(ok,message):
    if not ok:raise ValueError(message)


def artifact(path):
    return dict(path=str(Path(path).resolve()),sha256=sha256(path))


def checked(record,base=Path('.')):
    path=resolve(base,record['path']);require(sha256(path)==record['sha256'],'Coupling artifact changed')
    return path


def validate_policy(policy):
    fields={
        'preview':{'position_kp_n_m','position_kd_n_s_m','rotation_kp_nm_rad','rotation_kd_nm_s_rad',
                   'max_force_n','max_torque_nm','position_error_limit_m','rotation_error_limit_rad',
                   'hand_joint_error_limit_rad','hand_root_error_limit_m','max_native_steps','gravity_compensation'},
        'classification':{'contact_force_n','rest_linear_speed_m_s','rest_angular_speed_rad_s',
                          'relative_linear_speed_m_s','relative_angular_speed_rad_s','contact_switch_window_s'},
        'evaluation':{'contact_force_n','release_linear_velocity_tolerance_m_s','release_angular_velocity_tolerance_rad_s',
                      'capture_normal_speed_tolerance_m_s','contact_transition_grace_s','surface_normal_gap_tolerance_m'},
        'preload':{'distance_m','max_joint_delta_rad','jacobian_damping'}}
    require(isinstance(policy,dict) and set(fields)<=set(policy)<=set(fields)|{'overrides'},'Complete explicit coupling policy required')
    bool_preview_keys={'gravity_compensation','enforce_unaided_liftoff_gate',
                       'enforce_unaided_supported_contact_gate','enforce_unaided_release_stability_gate',
                       'enable_unaided_rollout_diagnostic'}
    for section,keys in fields.items():
        optional=({'near_interaction_distance_m','stationary_position_tolerance_m','stationary_rotation_tolerance_rad',
                   'transient_review_margin_ratio','transient_review_max_contiguous_s','transient_review_max_fraction',
                   'enforce_unaided_liftoff_gate','enforce_unaided_supported_contact_gate',
                   'enforce_unaided_release_stability_gate','enable_unaided_rollout_diagnostic'}
                  if section=='preview' else set())
        row=policy[section];require(keys<=set(row)<=keys|optional,'Incomplete coupling '+section+' policy')
        for key,value in row.items():
            if section=='preview' and key in bool_preview_keys:
                require(type(value) is bool,'Explicit boolean coupling flag required: '+key)
            else:require(type(value) in (int,float) and np.isfinite(value) and value>0,'Positive explicit coupling setting: '+key)
    require(type(policy['preview']['max_native_steps']) is int,'Integer preview step budget required')
    require(policy['preview'].get('near_interaction_distance_m',NEAR_INTERACTION_DISTANCE_M)
            <= NEAR_INTERACTION_DISTANCE_M,'Preview hand coupling must use the native contact band (at most 6 mm)')
    for row in policy.get('overrides',[]):
        require(set(row)=={'entity','start_s','end_s','mode','frame_owner','reason'} and row['mode'] in MODE_NAMES
                and row['start_s']<=row['end_s'] and bool(row['reason']),'Invalid sparse coupling override')
    return policy


def pose7(matrices):
    a=np.asarray(matrices);flat=a.reshape(-1,4,4)
    q=Rotation.from_matrix(flat[:,:3,:3]).as_quat()[:,[3,0,1,2]]
    return np.concatenate((flat[:,:3,3],q),-1).reshape(*a.shape[:-2],7)


def matrices(poses):
    a=np.asarray(poses);result=np.repeat(np.eye(4)[None],a.reshape(-1,7).shape[0],axis=0)
    flat=a.reshape(-1,7);result[:,:3,3]=flat[:,:3];result[:,:3,:3]=Rotation.from_quat(flat[:,[4,5,6,3]]).as_matrix()
    return result.reshape(*a.shape[:-1],4,4)


def velocity(poses,times):
    p=matrices(poses);dt=np.diff(times)
    linear=np.diff(p[...,:3,3],axis=0)/dt[:,None,None]
    rotation=p[1:,...,:3,:3]@p[:-1,...,:3,:3].swapaxes(-1,-2)
    angular=Rotation.from_matrix(rotation.reshape(-1,3,3)).as_rotvec().reshape(*rotation.shape[:-2],3)/dt[:,None,None]
    return np.concatenate((linear[:1],linear),axis=0),np.concatenate((angular[:1],angular),axis=0)


def load_contract(record,*,model_hash=None):
    path=checked(record);receipt=read_json(path)
    require(receipt['schema']==SCHEMA and receipt['status']=='complete','Complete coupling rehearsal required')
    rehearsal_mode=receipt.get('rehearsal_mode',REHEARSAL_MODE_PRIVILEGED)
    require(rehearsal_mode in REHEARSAL_MODES,f'Invalid coupling rehearsal_mode: {rehearsal_mode!r}')
    if rehearsal_mode==REHEARSAL_MODE_GEOMETRIC_INIT:
        require(receipt.get('reference_fidelity_verified') is not True,
                'geometric_init_v1 coupling contract cannot claim reference_fidelity_verified=True')
        require(receipt.get('unaided_execution_verified') is False,
                'geometric_init_v1 coupling contract cannot claim unaided_execution_verified=True')
        require(receipt.get('coupling_arrays_provenance')==GEOMETRIC_INIT_PROVENANCE,
                'geometric_init_v1 coupling contract must declare unmeasured provenance')
        status_map=receipt.get('channel_measurement_status')
        unmeasured=receipt.get('unmeasured_channels')
        require(isinstance(status_map,dict) and isinstance(unmeasured,list),
                'geometric_init_v1 coupling contract must declare channel_measurement_status and unmeasured_channels')
        for channel in GEOMETRIC_INIT_UNMEASURED_CHANNELS:
            require(status_map.get(channel)=='unknown' and channel in unmeasured,
                    f'geometric_init_v1 coupling contract must mark unmeasured channel {channel!r} as unknown')
    if model_hash is not None:require(receipt['compiled_model_sha256']==model_hash,'Coupling model identity differs')
    values=arrays(checked(receipt['arrays'],path.parent));times=values['reference_time_s']
    require(times.ndim==1 and len(times)>=2 and np.all(np.diff(times)>0),'Coupling reference clock invalid')
    n=len(receipt['entities']);h=len(receipt['hands']);c=len(receipt['capture_entities'])
    require(values['mode'].shape==(len(times),n) and np.isin(values['mode'],np.arange(5)).all(),'Coupling mode shape invalid')
    require(values['frame_owner'].shape==(len(times),n) and np.all((values['frame_owner']>=-1)&(values['frame_owner']<c)),
            'Coupling frame owner invalid')
    require(values['working_contact'].shape==(len(times),h,n,len(REGIONS)),'Coupling contact set invalid')
    if 'near_region_weight' in values:
        near=values['near_region_weight']
        require(near.shape==values['working_contact'].shape and np.isfinite(near).all()
                and np.all((near>=0)&(near<=1)), 'Invalid rehearsal geometry weights')
    require(values['reference_body_pose'].shape==(len(times),c,7) and np.isfinite(values['reference_body_pose']).all(),
            'Coupling target poses invalid')
    require(receipt['mode_names']==list(MODE_NAMES) and receipt['region_names']==list(REGIONS),'Coupling semantic order changed')
    if rehearsal_mode==REHEARSAL_MODE_GEOMETRIC_INIT:
        present_fake=[key for key in _GEOMETRIC_INIT_FORBIDDEN_ARRAYS if key in values]
        require(not present_fake,
                f'geometric_init_v1 coupling archive must not contain assisted arrays: {present_fake}')
    return receipt,values


def fill_recovered_flight(mode,owner,times,still,window):
    """Ignore a brief load dropout bracketed by the same measured interaction."""
    airborne=np.flatnonzero(mode==3)
    for gap in np.split(airborne,np.flatnonzero(np.diff(airborne)!=1)+1):
        if not len(gap):continue
        first,last=int(gap[0]),int(gap[-1])
        if first==0 or last+1==len(mode) or times[last+1]-times[first]>=window:continue
        previous,next_=first-1,last+1
        if mode[previous]!=mode[next_] or owner[previous]!=owner[next_]:continue
        if mode[previous]==0 and not still[gap].all():continue
        mode[gap]=mode[previous];owner[gap]=owner[previous]


class PreviewActuation:
    """Measure direct native hand load before writing the preview wrench."""
    def __init__(self, model, geom_entity, geom_hand, free_objects, threshold, contact_band=NEAR_INTERACTION_DISTANCE_M):
        self.model = model
        self.geom_entity = geom_entity
        self.geom_hand = geom_hand
        self.free_objects = free_objects
        self.hand_count = int(geom_hand.max(initial=-1)) + 1
        self.threshold = threshold
        self.contact_band = contact_band

    def update(self, data, actuated):
        loads = np.zeros((self.hand_count,len(actuated)))
        contact_loads = np.zeros_like(loads)
        ncon = int(data.ncon)
        if ncon:
            efc = data.contact.efc_address[:ncon]
            g1s = data.contact.geom1[:ncon]
            g2s = data.contact.geom2[:ncon]
            dists = data.contact.dist[:ncon]
            force = np.empty(6)
            gh = self.geom_hand
            ge = self.geom_entity
            fo = self.free_objects
            for i in range(ncon):
                if efc[i] < 0:
                    continue
                a, b = int(g1s[i]), int(g2s[i])
                if gh[a] < 0:
                    a, b = b, a
                hand = int(gh[a])
                if hand >= 0:
                    obj = fo.get(int(ge[b]))
                    if obj is not None:
                        mujoco.mj_contactForce(self.model,data,i,force)
                        load = float(force[0])
                        if load > 0.:
                            loads[hand,obj] += load
                            if dists[i] <= self.contact_band:
                                contact_loads[hand,obj] += load
        actuated[:] = (contact_loads > self.threshold).any(axis=0)
        return loads


def interaction_masks(contract, clock, hands, entities):
    from .phase_interactions import interaction_spans

    declared = np.zeros((len(clock), len(hands), len(entities)), dtype=bool)
    digits = np.zeros((*declared.shape, len(REGIONS)), dtype=bool)
    for entity, phases in contract['entities'].items():
        oi = entities.index(entity)
        for span in interaction_spans(phases):
            lo, hi = span['reference_times_s']
            active = (clock >= lo) & ((clock <= hi) if span['phase_indices'][-1] == len(phases) - 1 else (clock < hi))
            interaction = span['interaction']
            hi = hands.index(interaction['hand'])
            declared[active, hi, oi] = True
            for group in interaction['load_groups']:
                for region in group:
                    digits[active, hi, oi, REGIONS.index(region)] = True
    return declared, digits


_GJK_DEGENERACY_OFFSETS = (
    np.array([1.1e-7, 1.3e-7, 1.7e-7], dtype=np.float64),
    np.array([-1.9e-7, 1.3e-7, -1.1e-7], dtype=np.float64),
)


def ordered_geom_distance(model, data, ga, gb, distmax, fromto=None):
    """Order-preserving mj_geomDistance wrapper for MuJoCo 3.3.7.

    Ensures fromto[:3] always lies on ga and fromto[3:] always lies on gb even when
    model.geom_type[ga] > model.geom_type[gb] (e.g., MESH(7) vs BOX(6)), and recovers
    from MuJoCo 3.3.7 GJK simplex degeneracy where dist contradicts ||fromto[3:]-fromto[:3]||.
    """
    ga, gb = int(ga), int(gb)
    swap = int(model.geom_type[ga]) > int(model.geom_type[gb])
    g0, g1 = (gb, ga) if swap else (ga, gb)

    def _call(buf):
        d = float(mujoco.mj_geomDistance(model, data, g0, g1, distmax, buf))
        if swap and buf is not None:
            p0 = buf[:3].copy()
            buf[:3] = buf[3:]
            buf[3:] = p0
        return d

    dist = _call(fromto)
    check_buf = fromto
    if check_buf is None and dist == 0.0:
        check_buf = np.empty(6, dtype=np.float64)
        dist = _call(check_buf)
    if check_buf is not None and math.isfinite(dist) and dist < distmax - 1e-9:
        wlen = float(np.linalg.norm(check_buf[3:] - check_buf[:3]))
        tol = max(1e-4, 1e-2 * abs(dist))
        if abs(wlen - abs(dist)) > tol:
            saved_pos = data.geom_xpos[gb].copy()
            probe_buf = np.empty(6, dtype=np.float64)
            try:
                for offset in _GJK_DEGENERACY_OFFSETS:
                    data.geom_xpos[gb] = saved_pos + offset
                    probe_buf.fill(np.nan)
                    d_try = _call(probe_buf)
                    if not math.isfinite(d_try):
                        continue
                    if d_try >= distmax - 1e-9:
                        if fromto is not None:
                            fromto[:] = probe_buf
                        return d_try
                    w_try = float(np.linalg.norm(probe_buf[3:] - probe_buf[:3]))
                    if abs(w_try - abs(d_try)) <= max(1e-4, 1e-2 * abs(d_try)):
                        probe_buf[3:] -= offset
                        if fromto is not None:
                            fromto[:] = probe_buf
                        return d_try
            finally:
                data.geom_xpos[gb] = saved_pos
    return dist


def surface_normal_from_fd(model, data, ga, gb, *, eps=5e-4):
    """Finite-difference distance gradient w.r.t. ga position: unit normal pointing from gb toward ga."""
    ga, gb = int(ga), int(gb)
    saved = data.geom_xpos[ga].copy()
    grad = np.zeros(3, dtype=float)
    try:
        cutoff = max(0.02, 10.0 * eps)
        for axis in range(3):
            data.geom_xpos[ga] = saved
            data.geom_xpos[ga, axis] = saved[axis] + eps
            dp = ordered_geom_distance(model, data, ga, gb, cutoff, None)
            data.geom_xpos[ga] = saved
            data.geom_xpos[ga, axis] = saved[axis] - eps
            dm = ordered_geom_distance(model, data, ga, gb, cutoff, None)
            if not (np.isfinite(dp) and np.isfinite(dm)):
                return np.zeros(3, dtype=float)
            grad[axis] = (dp - dm) / (2.0 * eps)
    finally:
        data.geom_xpos[ga] = saved
    mag = float(np.linalg.norm(grad))
    return grad / mag if mag > 1e-6 else np.zeros(3, dtype=float)


class PrecomputedPoseSampler:
    """Vectorized PoseSampler precomputed on a fixed evaluation grid.

    Matches PoseSampler.at(time) (SciPy Slerp + np.interp) with precomputed
    native MuJoCo quaternions and transparent fallback for off-grid queries.
    """
    def __init__(self, t_src, poses_src, t_grid):
        from scipy.spatial.transform import Slerp

        t_src = np.asarray(t_src, dtype=float)
        poses_src = np.asarray(poses_src, dtype=float)
        t_grid = np.asarray(t_grid, dtype=float)
        self.t = t_src
        self.p = poses_src
        self._t = t_grid
        mats = np.empty((len(t_grid), 4, 4), dtype=float)
        quats = np.empty((len(t_grid), 4), dtype=float)
        if len(t_grid):
            t_clipped = np.clip(t_grid, t_src[0], t_src[-1])
            slerp = Slerp(t_src, Rotation.from_matrix(poses_src[:, :3, :3]))
            mats[:, :, :] = np.eye(4)
            mats[:, :3, :3] = slerp(t_clipped).as_matrix()
            for ax in range(3):
                mats[:, ax, 3] = np.interp(t_clipped, t_src, poses_src[:, ax, 3])
            for idx in range(len(t_grid)):
                mujoco.mju_mat2Quat(quats[idx], np.ascontiguousarray(mats[idx, :3, :3], dtype=float).reshape(9))
        self._mats = mats
        self._quats = quats
        self._fallback = None
        self._idx_by_time = {float(v): i for i, v in enumerate(t_grid)}

    def at(self, time):
        idx = self._idx_by_time.get(float(time))
        if idx is not None:
            return self._mats[idx].copy()
        if self._fallback is None:
            self._fallback = PoseSampler(self.t, self.p)
        return self._fallback.at(time)

    def at_index(self, ti):
        return self._mats[ti]

    def quat_at_index(self, ti):
        return self._quats[ti]


def build_interaction_surfaces(model, names, environment, object_index, static_entities):
    """Build (capture_slot, collision_geom_ids) pairs for object/static interaction surfaces.

    Uses only collision-enabled geoms declared in `environment` (never unowned
    non-colliding visual meshes with contype==0 and conaffinity==0).
    """
    surfaces = []
    for slot, name in enumerate(names):
        if not (slot in object_index or static_entities[slot]):
            continue
        if name not in environment:
            continue
        geoms = np.asarray(environment[name], dtype=int)
        if not len(geoms):
            continue
        enabled = (model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)
        geoms = geoms[enabled]
        if len(geoms):
            surfaces.append((slot, geoms))
    return surfaces


class NearGeometry:
    """Find native geom witnesses with a conservative sphere broad phase."""
    def __init__(self,model,geom_entity,geom_hand,geom_region,object_slots):
        self.model=model
        self.hands=np.flatnonzero((geom_hand>=0)&(geom_region>=0))
        self.objects=[np.flatnonzero(geom_entity==slot) for slot in object_slots]
        self.geom_hand=geom_hand
        self.geom_region=geom_region
        self.radius=model.geom_rbound
        self.geom_type=model.geom_type
        hand_count = int(geom_hand.max(initial=-1)) + 1
        self.hand_by_hi=[np.flatnonzero((geom_hand==hi)&(geom_region>=0)) for hi in range(hand_count)]
        self.hand_by_hi_ri=[
            [np.flatnonzero((geom_hand==hi)&(geom_region==ri)) for ri in range(len(REGIONS))]
            for hi in range(hand_count)
        ]

    def _fallback_normal_a_to_b(self, data, a, b):
        ncon = int(data.ncon)
        if ncon:
            g1s = data.contact.geom1[:ncon]
            g2s = data.contact.geom2[:ncon]
            frames = data.contact.frame[:ncon]
            for i in range(ncon):
                g1, g2 = int(g1s[i]), int(g2s[i])
                if g1 == a and g2 == b:
                    n = np.asarray(frames[i, :3], dtype=float)
                    mag = float(np.linalg.norm(n))
                    if mag > 1e-12:
                        return n / mag
                elif g1 == b and g2 == a:
                    n = -np.asarray(frames[i, :3], dtype=float)
                    mag = float(np.linalg.norm(n))
                    if mag > 1e-12:
                        return n / mag
        # Never use geom center-to-center vectors as surface normals at d == 0 (breaks planar/same-side checks).
        # Instead compute the exact local distance-field gradient via +/-0.5 mm finite difference.
        b_to_a = surface_normal_from_fd(self.model, data, a, b, eps=5e-4)
        return -b_to_a if float(np.linalg.norm(b_to_a)) > 1e-6 else np.zeros(3)

    def pairs(self,data,first,second,band):
        if not len(first) or not len(second):
            return
        if len(second) == 1 and int(self.geom_type[second[0]]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            b = int(second[0])
            p0 = data.geom_xpos[b]
            n = data.geom_xmat[b].reshape(3, 3)[:, 2]
            r1 = self.radius[first]
            low_1d = (data.geom_xpos[first] - p0) @ n - r1
            nz_i = np.flatnonzero((r1 <= 0.) | (low_1d <= band + 1e-12))
            if not len(nz_i):
                return
            nz_j = np.zeros(len(nz_i), dtype=np.intp)
        else:
            r1 = self.radius[first]
            r2 = self.radius[second]
            p1 = data.geom_xpos[first]
            p2 = data.geom_xpos[second]
            r = r1[:, None] + r2[None, :] + band
            dx = p1[:, None, 0] - p2[None, :, 0]
            dy = p1[:, None, 1] - p2[None, :, 1]
            dz = p1[:, None, 2] - p2[None, :, 2]
            d2 = dx * dx + dy * dy + dz * dz
            # Planes and other unbounded shapes have no finite bounding sphere.
            unbounded = (r1[:, None] <= 0.) | (r2[None, :] <= 0.)
            r_tol = r + 1e-12
            possible = unbounded | ((r_tol >= 0.) & (d2 <= r_tol * r_tol))
            nz_i, nz_j = np.nonzero(possible)
            if not len(nz_i):
                return
        witness = np.empty(6)
        for i, j in zip(nz_i, nz_j):
            a, b = int(first[i]), int(second[j])
            distance = ordered_geom_distance(self.model, data, a, b, band, witness)
            if not np.isfinite(distance) or distance >= band:
                continue
            direction = witness[3:] - witness[:3]
            if distance < 0.:
                direction = -direction
            magnitude = float(np.linalg.norm(direction))
            if np.isfinite(witness).all():
                weight = (1. - max(0., distance) / band) ** 2
                normal = direction / magnitude if (abs(distance) > 1e-9 and magnitude > 1e-12) else self._fallback_normal_a_to_b(data, a, b)
                yield (weight, distance, a, b, witness[:3].copy(), witness[3:].copy(), normal)

    def closest_with_normal(self, data, first, second, ceiling):
        """Find exact signed minimum below ceiling with unit normal pointing from second (object) to first (hand)."""
        if not len(first) or not len(second):
            return None
        best = None
        best_witness = None
        witness = np.empty(6)
        if len(second) == 1 and int(self.geom_type[second[0]]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            b = int(second[0])
            p0 = data.geom_xpos[b]
            n = data.geom_xmat[b].reshape(3, 3)[:, 2]
            r1 = self.radius[first]
            low_1d = (data.geom_xpos[first] - p0) @ n - r1
            low_1d[r1 <= 0.] = -np.inf
            cand = np.flatnonzero(low_1d <= ceiling + 1e-12)
            if not len(cand):
                return None
            order = cand[np.argsort(low_1d[cand], kind='stable')]
            for i in order:
                if low_1d[i] > (ceiling if ceiling > 0. else 0.) + 1e-12:
                    break
                a = int(first[i])
                distmax = np.nextafter(ceiling if ceiling > .001 else .001, np.inf)
                distance = ordered_geom_distance(self.model, data, a, b, distmax, witness)
                if np.isfinite(distance) and distance <= ceiling:
                    ceiling = distance
                    best = (distance, a, b)
                    best_witness = witness.copy()
        else:
            r1 = self.radius[first]
            r2 = self.radius[second]
            p1 = data.geom_xpos[first]
            p2 = data.geom_xpos[second]
            rsum = r1[:, None] + r2[None, :]
            thresh = rsum + ceiling
            dx = p1[:, None, 0] - p2[None, :, 0]
            dy = p1[:, None, 1] - p2[None, :, 1]
            dz = p1[:, None, 2] - p2[None, :, 2]
            d2 = dx * dx + dy * dy + dz * dz
            unbounded = (r1[:, None] <= 0.) | (r2[None, :] <= 0.)
            thresh_tol = thresh + 1e-12
            mask = unbounded | ((thresh_tol >= 0.) & (d2 <= thresh_tol * thresh_tol))
            ii, jj = np.nonzero(mask)
            if not len(ii):
                return None
            low_vals = np.sqrt(d2[ii, jj]) - rsum[ii, jj]
            if unbounded.any():
                low_vals[unbounded[ii, jj]] = -np.inf
            keep = low_vals <= ceiling
            if not keep.all():
                ii, jj, low_vals = ii[keep], jj[keep], low_vals[keep]
                if not len(ii):
                    return None
            order = np.argsort(low_vals, kind='stable')
            for k_idx in order:
                if low_vals[k_idx] > (ceiling if ceiling > 0. else 0.):
                    break
                a = int(first[ii[k_idx]])
                b = int(second[jj[k_idx]])
                distmax = np.nextafter(ceiling if ceiling > .001 else .001, np.inf)
                distance = ordered_geom_distance(self.model, data, a, b, distmax, witness)
                if np.isfinite(distance) and distance <= ceiling:
                    ceiling = distance
                    best = (distance, a, b)
                    best_witness = witness.copy()
        if best is None:
            return None
        distance, a, b = best
        direction = best_witness[3:] - best_witness[:3]
        if distance < 0.:
            direction = -direction
        mag = float(np.linalg.norm(direction))
        if np.isfinite(best_witness).all() and abs(distance) > 1e-9 and mag > 1e-12:
            normal_a_to_b = direction / mag
        else:
            normal_a_to_b = self._fallback_normal_a_to_b(data, a, b)
        return (distance, a, b, -normal_a_to_b)

    def closest(self, data, first, second, ceiling):
        """Find exact signed minimum below a known positive ceiling."""
        if not len(first) or not len(second):
            return None
        # Exact conservative half-space lower bound when second is a single plane geom.
        if len(second) == 1 and int(self.geom_type[second[0]]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            b = int(second[0])
            p0 = data.geom_xpos[b]
            n = data.geom_xmat[b].reshape(3, 3)[:, 2]
            r1 = self.radius[first]
            low_1d = (data.geom_xpos[first] - p0) @ n - r1
            low_1d[r1 <= 0.] = -np.inf
            cand = np.flatnonzero(low_1d <= ceiling + 1e-12)
            if not len(cand):
                return None
            order = cand[np.argsort(low_1d[cand], kind='stable')]
            best = None
            mj_gd = mujoco.mj_geomDistance
            m = self.model
            for i in order:
                if low_1d[i] > (ceiling if ceiling > 0. else 0.) + 1e-12:
                    break
                a = int(first[i])
                # Use positive distmax, even after a penetrating pair is found.
                distmax = np.nextafter(ceiling if ceiling > .001 else .001, np.inf)
                distance = mj_gd(m, data, a, b, distmax, None)
                if np.isfinite(distance) and distance <= ceiling:
                    ceiling = distance
                    best = (float(distance), a, b)
            return best
        r1 = self.radius[first]
        r2 = self.radius[second]
        p1 = data.geom_xpos[first]
        p2 = data.geom_xpos[second]
        # Squared-distance broadphase avoids sqrt on rejected pairs.
        rsum = r1[:, None] + r2[None, :]
        thresh = rsum + ceiling
        dx = p1[:, None, 0] - p2[None, :, 0]
        dy = p1[:, None, 1] - p2[None, :, 1]
        dz = p1[:, None, 2] - p2[None, :, 2]
        d2 = dx * dx + dy * dy + dz * dz
        unbounded = (r1[:, None] <= 0.) | (r2[None, :] <= 0.)
        thresh_tol = thresh + 1e-12
        mask = unbounded | ((thresh_tol >= 0.) & (d2 <= thresh_tol * thresh_tol))
        ii, jj = np.nonzero(mask)
        if not len(ii):
            return None
        low_vals = np.sqrt(d2[ii, jj]) - rsum[ii, jj]
        if unbounded.any():
            low_vals[unbounded[ii, jj]] = -np.inf
        keep = low_vals <= ceiling
        if not keep.all():
            ii, jj, low_vals = ii[keep], jj[keep], low_vals[keep]
            if not len(ii):
                return None
        order = np.argsort(low_vals, kind='stable')
        best = None
        mj_gd = mujoco.mj_geomDistance
        m = self.model
        for k_idx in order:
            if low_vals[k_idx] > (ceiling if ceiling > 0. else 0.):
                break
            a = int(first[ii[k_idx]])
            b = int(second[jj[k_idx]])
            # Use positive distmax, even after a penetrating pair is found.
            distmax = np.nextafter(ceiling if ceiling > .001 else .001, np.inf)
            distance = mj_gd(m, data, a, b, distmax, None)
            if np.isfinite(distance) and distance <= ceiling:
                ceiling = distance
                best = (float(distance), a, b)
        return best

    def hand_witnesses(self,data,band,digits,*,associated=None,contact_pairs=None,active_pairs=None):
        nearest={}
        if active_pairs is not None:
            pair_iter = sorted(active_pairs)
        else:
            pair_iter = [(hi, oi) for oi in range(len(self.objects)) for hi in range(len(self.hand_by_hi))]
        for hi, oi in pair_iter:
            if associated is not None and not associated[hi, oi]:
                continue
            geoms = self.objects[oi]
            if not len(geoms):
                continue
            has_digits = bool(digits[hi, oi].any())
            if has_digits:
                r_geoms_list = [
                    self.hand_by_hi_ri[hi][ri]
                    for ri in range(len(REGIONS))
                    if digits[hi, oi, ri] and len(self.hand_by_hi_ri[hi][ri])
                ]
                if not r_geoms_list:
                    continue
                h_geoms = np.concatenate(r_geoms_list) if len(r_geoms_list) > 1 else r_geoms_list[0]
            else:
                h_geoms = self.hand_by_hi[hi]
            if not len(h_geoms):
                continue
            for row in self.pairs(data, h_geoms, geoms, band):
                _, distance, a, *_ = row
                ri = int(self.geom_region[a])
                if contact_pairs is not None:
                    contact_pairs.add((hi, oi))
                if not np.any(row[-1]):
                    continue
                # Use one inferred operating region per hand/entity. Multiple
                # regions require explicit digit evidence or measured loads.
                key = (hi, oi, ri if has_digits else -1)
                if key not in nearest or distance < nearest[key][1]:
                    nearest[key] = row
        return {(hi, oi, int(self.geom_region[row[2]])): row for (hi, oi, _), row in nearest.items()}


def static_support_contacts(model,data,geom_entity,static_entities,object_index,threshold,force):
    loads=np.zeros(len(object_index))
    ncon=int(data.ncon)
    if ncon:
        efc=data.contact.efc_address[:ncon]
        g1s=data.contact.geom1[:ncon]
        g2s=data.contact.geom2[:ncon]
        for i in range(ncon):
            if efc[i]<0:continue
            a,b=int(geom_entity[g1s[i]]),int(geom_entity[g2s[i]])
            if static_entities[a]:a,b=b,a
            if a in object_index and static_entities[b]:
                mujoco.mj_contactForce(model,data,i,force)
                if force[0]>0.:loads[object_index[a]]+=force[0]
    return loads>threshold


def classify(values,entities,hands,capture,policy):
    times=values['reference_time_s'];count=len(times);n=len(entities);names=list(capture)
    indices=np.array([names.index(name) for name in entities]);palms=np.array([names.index('hand:'+s) for s in hands])
    cfg=policy['classification'];threshold=cfg['contact_force_n']
    pose=matrices(values['reference_body_pose']);linear=values['linear_velocity_world'];angular=values['angular_velocity_world']
    mode=np.full((count,n),3,np.int8);owner=np.full((count,n),-1,np.int32)
    near=values.get('near_region_weight')
    hand_force=values.get('contact_band_hand_force',values['hand_force'])
    region_force=values.get('contact_band_region_force',values['region_force'])
    measured=hand_force>threshold
    hand_guidance=hand_force.copy()
    contacts=region_force>threshold
    hand_load=measured
    if near is not None:
        contacts=contacts | (near>0)
        hand_load=measured | (near>0).any(-1)
        hand_guidance=np.where(measured,1.+hand_guidance,near.max(-1))
    if 'geometry_contact_band' in values:
        hand_load=hand_load | values['geometry_contact_band']
    external=values['pair_force'].copy()
    external[:,:,palms]=0;external[:,palms,:]=0
    static=np.array([spec['kind']=='static' for spec in capture.values()])
    surface_roles={'receptacle','work_surface','initial_receptacle','landmark','context'}
    support_targets=static|np.array([spec.get('role') in surface_roles for spec in capture.values()])
    for j,body in enumerate(indices):
        relative=np.linalg.inv(pose[:,palms])@pose[:,body,None]
        lv,av=velocity(pose7(relative),times)
        speed=np.linalg.norm(lv,axis=-1);spin=np.linalg.norm(av,axis=-1)
        chosen=np.argmax(np.where(hand_load[:,:,j],1.+hand_guidance[:,:,j],0.),axis=1)
        has_hand=hand_load[:,:,j].any(1);rows=np.arange(count)
        changed_by_hand=np.zeros((count,len(hands)),bool)
        for hi in range(len(hands)):
            sw=np.any(contacts[1:,hi,j]!=contacts[:-1,hi,j],axis=-1)
            for k in np.flatnonzero(sw)+1:
                changed_by_hand[:,hi]|=np.abs(times-times[k])<=cfg['contact_switch_window_s']
        changed=changed_by_hand.any(1)
        relative_motion=(speed[rows,chosen]>cfg['relative_linear_speed_m_s'])|(spin[rows,chosen]>cfg['relative_angular_speed_rad_s'])|changed
        rigid=has_hand&~relative_motion;inside=has_hand&relative_motion
        mode[rigid,j]=1;mode[inside,j]=2;owner[inside,j]=palms[chosen[inside]]
        is_surface_holder=capture[entities[j]].get('role') in surface_roles
        eligible=support_targets.copy() if is_surface_holder else np.ones(len(capture),bool)
        eligible[body]=False
        loads=np.where(eligible[None],external[:,body,:],0.)
        has_external=(loads>threshold).any(1);target=np.argmax(loads,axis=1)
        still=(np.linalg.norm(linear[:,body],axis=1)<=cfg['rest_linear_speed_m_s'])&(np.linalg.norm(angular[:,body],axis=1)<=cfg['rest_angular_speed_rad_s'])
        if 'reference_still' in values:
            still &= values['reference_still'][:,j]
        static_support=((loads>threshold)&static[None]).any(1)
        rest=static_support&still
        surface=has_external&~rest
        if 'near_surface_weight' in values:
            actual_external=loads>threshold
            nearby=np.where(eligible[None],values['near_surface_weight'][:,j],0.)
            guides=nearby>0
            target=np.argmax(np.where(actual_external,1.+loads,np.where(guides,nearby,0.)),axis=1)
            surface |= guides.any(1) & ~rest
        mode[rest,j]=0;owner[rest,j]=-1;mode[surface,j]=4;owner[surface,j]=target[surface]
        fill_recovered_flight(mode[:,j],owner[:,j],times,still,cfg['contact_switch_window_s'])
    for row in policy.get('overrides',[]):
        require(row['entity'] in entities,'Override entity absent');j=entities.index(row['entity'])
        selected=(times>=row['start_s'])&(times<=row['end_s']);code=MODE_NAMES.index(row['mode'])
        frame=row['frame_owner'];require(frame is None or frame in capture,'Override frame absent')
        require((code in (2,4))==(frame is not None),'Relative modes require a frame owner; other modes use world')
        mode[selected,j]=code;owner[selected,j]=-1 if frame is None else names.index(frame)
    flight=mode==3;release=np.zeros_like(flight);catch=np.zeros_like(flight)
    release[1:]=flight[1:]&~flight[:-1]&(mode[:-1]!=0)&values['actuated'][:-1]
    catch[1:]=~flight[1:]&flight[:-1]
    values.update(mode=mode,frame_owner=owner,working_contact=contacts,release_boundary=release,capture_boundary=catch)


def unaided_flight_conflict(values, ballistic):
    """Check prescribed ballistic samples for any privileged wrench."""
    wrench=np.concatenate((values['assistance_force'],values['assistance_torque']),axis=-1)
    invalid = np.argwhere(ballistic & (wrench!=0.).any(-1))
    return tuple(map(int,invalid[0])) if len(invalid) else None


def contact_geometry(candidates, surfaces, working_contact, clock, hands, entities):
    """Localize native loads or geometry witnesses to a compiled visual mesh."""
    from triangle_distance import closest

    selected = {}
    for (time, hi, oi, ri, sid), item in candidates.items():
        if not working_contact[time, hi, oi, ri]:
            continue
        key = (hi, oi, ri, sid)
        if key not in selected or item[0] > selected[key][1][0]:
            selected[key] = time, item
    result = []
    for (hi, oi, ri, pad_id), (time, item) in sorted(selected.items()):
        rank, region_id, hand_point, hand_normal, object_point, outward, basis, distance = item
        measured, strength = rank
        pad, target = surfaces[pad_id], surfaces[region_id]
        witness = int(np.argmin(np.sum((pad['_points']-hand_point)**2, axis=1)))
        point, indices, _ = closest(object_point[None], target['_triangles'])
        a, b, c = target['_triangles'][indices[0]]
        normal = np.cross(b-a,c-a)
        length = np.linalg.norm(normal)
        if not np.isfinite(length) or length == 0:
            continue
        normal /= length
        if normal @ outward < 0:
            normal = -normal
        surface_basis = {'palm_collision':'compiled palm collision surface',
                         'finger_collision':'compiled finger link collision surface',
                         'exposed_silicone':'compiled exposed pad'}[pad['kind']]
        description = ('Loaded native hand proxy' if measured else
                       'Native near-field hand proxy' if basis=='native_near_field' else 'Reference FK near-field hand proxy')
        result.append(dict(hand=hands[hi], digit=REGIONS[ri], entity=entities[oi],
            hand_surface_id=pad_id, hand_witness=witness, object_region_id=region_id,
            hand_body_id=pad['body_id'],hand_point_local_m=hand_point.tolist(),hand_normal_local=hand_normal.tolist(),
            target_point_local_m=point[0].tolist(), target_normal_local=normal.tolist(),
            reference_time_s=float(clock[time]),native_proxy_load_n=float(strength) if measured else 0.,
            witness_basis=basis,preview_geometry_weight=0. if measured else float(strength),
            signed_geom_gap_m=distance,
            source_basis=f'{description} in the bounded reference rehearsal, localized to the {surface_basis} and closest visual object triangle.'))
    return result


def hand_contact_witness(data, geom_body, candidates, point, normal, tolerance):
    """Express a contact in the body of its actual collision geom."""
    rotation = data.xmat[geom_body].reshape(3,3)
    local_point = (point-data.xpos[geom_body])@rotation
    local_normal = normal@rotation
    for surface in candidates:
        require(surface['body_id']==geom_body,'Hand witness crosses native collision body')
    pad = next((surface for surface in candidates if surface['kind']=='exposed_silicone' and
                np.min(np.linalg.norm(surface['_points']-local_point,axis=1)) <= tolerance),None)
    broad = next((surface for surface in candidates if surface['kind']!='exposed_silicone'),None)
    return pad or broad, local_point, local_normal


def actuation_summary(values,entities,protected):
    """Record preview observations without claiming execution qualification."""
    times=values['reference_time_s'];summary={}
    for index,entity in enumerate(entities):
        driven=np.flatnonzero(values['actuated'][:,index]);releases=np.flatnonzero(values['release_boundary'][:,index])
        samples=min(len(times),2)
        summary[entity]=dict(initial_environment_protected=bool(protected[index]),
            first_actuation_reference_s=float(times[driven[0]]) if len(driven) else None,
            initial_modes=[MODE_NAMES[number] for number in values['mode'][:samples,index]],
            release_reference_times_s=times[releases].tolist(),
            max_unactuated_assistance_force_n=float(np.max(np.linalg.norm(values['assistance_force'][~values['actuated'][:,index],index],axis=1),initial=0.)),
            max_unactuated_assistance_torque_nm=float(np.max(np.linalg.norm(values['assistance_torque'][~values['actuated'][:,index],index],axis=1),initial=0.)))
    return summary


def critical_implicit_pd(mobility, kp, kd, dt, error, rate_error):
    """Limit the preview's physical damping in each principal mobility direction."""
    values, axes = np.linalg.eigh((mobility+mobility.T)*.5)
    values = np.maximum(values,1e-12)
    damping = np.minimum(kd,2*np.sqrt(kp/values))+kp*dt
    force = (kp*(axes.T@error)+damping*(axes.T@rate_error))/(1+dt*damping*values)
    return axes@force


class PreviewGateError(ValueError):
    """A rehearsal rejected by a physical acceptance condition."""


def scripted_assistance(free, declared_hands, nearby, direct_load, *, stationary, ballistic, supported=None):
    controlled = (declared_hands & (nearby | (direct_load > 0.))).any(0)
    stationary_rest = stationary if supported is None else (stationary & supported)
    return free & ~stationary_rest & ~ballistic & controlled


def build_native_clock(source_timestamps, dt):
    """Build the canonical native simulation clock shared by formal rehearsal and local rollout."""
    src_t = np.asarray(source_timestamps, dtype=np.float64).reshape(-1)
    source_t = src_t - src_t[0]
    dt_f = float(dt)
    steps = max(1, int(np.ceil(float(source_t[-1]) / dt_f - 1e-10)))
    actual_t = np.arange(steps + 1, dtype=np.float64) * dt_f
    times = np.minimum(actual_t, source_t[-1])
    # Clock-quantization roundoff may leave the last native time just short of
    # the source endpoint. Preserve that exact endpoint in published evidence.
    times[-1] = source_t[-1]
    return source_t, actual_t, times, steps


def resolve_preview_tracking_bounds(cfg, total_samples):
    """Resolve canonical stationary/non-stationary tracking limits and transient excursion budget."""
    stat_pos_limit = float(cfg.get('stationary_position_tolerance_m', min(cfg['position_error_limit_m'], 0.012)))
    stat_rot_limit = float(cfg.get('stationary_rotation_tolerance_rad', min(cfg['rotation_error_limit_rad'], 0.18)))
    transient_margin_ratio = float(cfg.get('transient_review_margin_ratio', 1.12))
    transient_max_contiguous_s = float(cfg.get('transient_review_max_contiguous_s', 0.04))
    transient_max_fraction = float(cfg.get('transient_review_max_fraction', 0.03))
    require(math.isfinite(transient_margin_ratio) and transient_margin_ratio >= 1.0,
            'transient_review_margin_ratio must be finite and >= 1.0')
    require(math.isfinite(transient_max_contiguous_s) and transient_max_contiguous_s >= 0.0,
            'transient_review_max_contiguous_s must be finite and >= 0.0')
    require(math.isfinite(transient_max_fraction) and 0.0 <= transient_max_fraction <= 1.0,
            'transient_review_max_fraction must be in [0.0, 1.0]')
    transient_max_steps_allowed = (
        max(1, int(math.floor(int(total_samples) * transient_max_fraction)))
        if transient_max_fraction > 0.0 else 0
    )
    return dict(
        pos_limit=float(cfg['position_error_limit_m']),
        rot_limit=float(cfg['rotation_error_limit_rad']),
        stat_pos_limit=stat_pos_limit,
        stat_rot_limit=stat_rot_limit,
        transient_margin_ratio=transient_margin_ratio,
        transient_max_contiguous_s=transient_max_contiguous_s,
        transient_max_fraction=transient_max_fraction,
        transient_max_steps_allowed=transient_max_steps_allowed,
    )


def evaluate_object_tracking_step(
    position_error,
    rotation_error,
    *,
    is_stationary,
    bounds,
    dt,
    excursion_streak,
    excursion_steps,
    oi,
    excursion_max_streak=None,
    excursion_peak_ratio=None,
):
    """Evaluate exact formal rehearsal tracking/excursion gate for one object at one native step."""
    pos_limit = bounds['stat_pos_limit'] if is_stationary else bounds['pos_limit']
    rot_limit = bounds['stat_rot_limit'] if is_stationary else bounds['rot_limit']
    strict_ok = (position_error <= pos_limit and rotation_error <= rot_limit)
    transient_exceeded_reason = None
    transient_margin_ratio = bounds['transient_margin_ratio']
    transient_max_contiguous_s = bounds['transient_max_contiguous_s']
    transient_max_steps_allowed = bounds['transient_max_steps_allowed']
    if strict_ok:
        excursion_streak[oi] = 0
    elif (
        is_stationary
        or transient_margin_ratio <= 1.0
        or transient_max_contiguous_s <= 0.0
        or transient_max_steps_allowed <= 0
    ):
        transient_exceeded_reason = 'strict_limit_exceeded'
    else:
        pos_ratio = float(position_error / pos_limit) if pos_limit > 0.0 else float('inf')
        rot_ratio = float(rotation_error / rot_limit) if rot_limit > 0.0 else float('inf')
        ratio = max(pos_ratio, rot_ratio)
        if ratio > transient_margin_ratio:
            transient_exceeded_reason = 'transient_ceiling_exceeded'
        else:
            excursion_streak[oi] += 1
            excursion_steps[oi] += 1
            if excursion_max_streak is not None and excursion_streak[oi] > excursion_max_streak[oi]:
                excursion_max_streak[oi] = excursion_streak[oi]
            if excursion_peak_ratio is not None and ratio > excursion_peak_ratio[oi]:
                excursion_peak_ratio[oi] = ratio
            if excursion_streak[oi] * dt > transient_max_contiguous_s + 1e-9:
                transient_exceeded_reason = 'transient_duration_exceeded'
            elif excursion_steps[oi] > transient_max_steps_allowed:
                transient_exceeded_reason = 'transient_fraction_exceeded'
    return pos_limit, rot_limit, transient_exceeded_reason


def compute_privileged_object_wrench(
    model,
    data,
    body_id,
    body_ids,
    error,
    angle,
    target_linvel,
    target_angvel,
    *,
    cfg,
    dt,
    scalar=None,
    jacp=None,
    jacr=None,
    inverse_mass=None,
):
    """Single-source-of-truth bounded critical-implicit PD + gravity-compensation wrench."""
    if scalar is None:
        scalar = np.zeros(6, dtype=np.float64)
    if jacp is None:
        jacp = np.zeros((3, model.nv), dtype=np.float64)
    if jacr is None:
        jacr = np.zeros((3, model.nv), dtype=np.float64)
    if inverse_mass is None:
        inverse_mass = np.empty_like(jacr)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, scalar, 0)
    # Evaluate each PD channel at the predicted next step using native
    # mobility. Explicit damping can overshoot for light rigid bodies.
    mujoco.mj_jacBodyCom(model, data, jacp, jacr, body_id)
    mujoco.mj_solveM(model, data, inverse_mass, jacp)
    linear_mobility = jacp @ inverse_mass.T
    force = critical_implicit_pd(
        linear_mobility,
        cfg['position_kp_n_m'],
        cfg['position_kd_n_s_m'],
        dt,
        error,
        target_linvel - scalar[3:],
    )
    mujoco.mj_solveM(model, data, inverse_mass, jacr)
    angular_mobility = jacr @ inverse_mass.T
    torque = critical_implicit_pd(
        angular_mobility,
        cfg['rotation_kp_nm_rad'],
        cfg['rotation_kd_nm_s_rad'],
        dt,
        angle,
        target_angvel - scalar[:3],
    )
    if cfg['gravity_compensation']:
        force -= sum(float(model.body_mass[b]) for b in body_ids) * model.opt.gravity
    force_norm, torque_norm = np.linalg.norm(force), np.linalg.norm(torque)
    if not (np.isfinite(force_norm) and np.isfinite(torque_norm)):
        return force, torque, False
    # Project onto each wrench ball continuously while preserving direction
    # and the original controller below its configured cap.
    force *= cfg['max_force_n'] / max(cfg['max_force_n'], force_norm)
    torque *= cfg['max_torque_nm'] / max(cfg['max_torque_nm'], torque_norm)
    return force, torque, True


def decompose_rotation_error_tilt_yaw(r_ref, r_act, up_vec=(0.0, 0.0, 1.0)):
    """Decompose SO(3) rotation error between r_ref and r_act into geodesic, gravity-tilt, and yaw (rad).

    Uses exact quaternion swing-twist decomposition around unit `up_vec`:
        R_err = R_act @ R_ref.T = R_swing(axis perp up_vec, tilt) @ R_twist(up_vec, yaw).
    Both left-twist and right-twist factorizations yield identical unsigned `(tilt_err_rad, yaw_err_rad)`.
    Returns `(rot_err_rad, tilt_err_rad, yaw_err_rad)`, each in `[0.0, pi]`.
    """
    u = np.asarray(up_vec, dtype=np.float64).reshape(3)
    u_norm = float(np.linalg.norm(u))
    if u_norm > 1e-12:
        u = u / u_norm
    else:
        u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    r_err = np.asarray(r_act, dtype=np.float64) @ np.asarray(r_ref, dtype=np.float64).T
    q_xyzw = Rotation.from_matrix(r_err).as_quat()
    v = np.asarray(q_xyzw[:3], dtype=np.float64)
    w = float(q_xyzw[3])
    v_norm = float(np.linalg.norm(v))
    rot_err = float(2.0 * math.atan2(v_norm, abs(w)))
    v_par = float(np.dot(v, u))
    v_perp = v - v_par * u
    v_perp_norm = float(np.linalg.norm(v_perp))
    twist_norm = math.hypot(w, v_par)
    tilt_err = float(2.0 * math.atan2(v_perp_norm, twist_norm))
    yaw_err = float(2.0 * math.atan2(abs(v_par), abs(w))) if twist_norm > 1e-12 else 0.0
    return rot_err, tilt_err, yaw_err


def _build_probe_geom_to_source(
    model,
    *,
    hands,
    geom_hand,
    geom_region,
    environment,
    static_names=(),
    support_names=(),
    target_entity=None,
):
    """Build a geom_id -> canonical source label map for measure_entity_contact_wrenches."""
    mapping = {}
    support_set = set(static_names or ()) | set(support_names or ())
    for ent_name, gids in (environment or {}).items():
        if ent_name == target_entity:
            continue
        prefix = 'support' if ent_name in support_set else 'object'
        label = f'{prefix}:{ent_name}'
        for g in gids:
            mapping[int(g)] = label
    ngeom = int(model.ngeom)
    for g in range(ngeom):
        h_idx = int(geom_hand[g])
        if 0 <= h_idx < len(hands):
            r_idx = int(geom_region[g])
            rname = REGIONS[r_idx] if 0 <= r_idx < len(REGIONS) else 'other'
            mapping[int(g)] = f'hand:{hands[h_idx]}:{rname}'
    return mapping


def _summarize_contact_wrench(
    model,
    data,
    *,
    entity_body_ids,
    entity_root_body_id,
    geom_to_source,
    up_vec,
    ent_weight,
    extra=None,
):
    """Call measure_entity_contact_wrenches and emit a compact white-box 6D wrench summary."""
    w = measure_entity_contact_wrenches(
        model,
        data,
        entity_body_ids=entity_body_ids,
        entity_root_body_id=entity_root_body_id,
        geom_to_source=geom_to_source,
        torque_origin='com',
    )
    u = np.asarray(up_vec, dtype=np.float64).reshape(3)
    hand_force = np.zeros(3, dtype=np.float64)
    hand_torque = np.zeros(3, dtype=np.float64)
    support_force = np.zeros(3, dtype=np.float64)
    active_sources = {}
    by_source = w.get('by_source') or {}
    for src, srow in sorted(by_source.items(), key=lambda kv: (-float(kv[1]['force_norm_n']), kv[0])):
        f_vec = np.asarray(srow['force_world_n'], dtype=np.float64)
        t_vec = np.asarray(srow['torque_world_nm'], dtype=np.float64)
        if src.startswith('hand:'):
            hand_force += f_vec
            hand_torque += t_vec
        elif src == 'support' or src.startswith(('support:', 'env:', 'static:')):
            support_force += f_vec
        active_sources[src] = dict(
            contact_count=int(srow['contact_count']),
            normal_force_n=round(float(srow['normal_force_n']), 4),
            tangential_force_n=round(float(srow['tangential_force_n']), 4),
            force_norm_n=round(float(srow['force_norm_n']), 4),
            torque_norm_nm=round(float(srow['torque_norm_nm']), 5),
            force_world_n=[round(float(v), 4) for v in f_vec],
            torque_world_nm=[round(float(v), 5) for v in t_vec],
        )
    hand_upward_n = float(np.dot(hand_force, u))
    support_upward_n = float(np.dot(support_force, u))
    out = dict(
        hand_force_world_n=[round(float(v), 4) for v in hand_force],
        hand_force_norm_n=round(float(np.linalg.norm(hand_force)), 4),
        hand_upward_force_n=round(hand_upward_n, 4),
        hand_torque_world_nm=[round(float(v), 5) for v in hand_torque],
        hand_torque_norm_nm=round(float(np.linalg.norm(hand_torque)), 5),
        support_force_world_n=[round(float(v), 4) for v in support_force],
        support_force_norm_n=round(float(np.linalg.norm(support_force)), 4),
        support_upward_force_n=round(support_upward_n, 4),
        net_force_world_n=[round(float(v), 4) for v in w['net_force_world_n']],
        net_torque_world_nm=[round(float(v), 5) for v in w['net_torque_world_nm']],
        net_vertical_vs_weight_n=round(hand_upward_n - float(ent_weight), 4),
        entity_weight_n=round(float(ent_weight), 4),
        dominant_torque_source=w['dominant_torque_source'],
        contact_count=int(w['contact_count']),
        active_contact_sources=active_sources,
    )
    if extra:
        out.update(extra)
    return out


def _compute_post_release_recontact_summary(
    p_indices,
    *,
    times,
    dt,
    hands,
    hand_forces_ent,
    lin_speeds_ent,
    rot_errs_ent,
    grace_steps,
):
    """Compute source-attributed post-release recontact impulse & velocity-jump diagnostics over a stationary phase."""
    p_idx = np.asarray(p_indices, dtype=np.int64)
    if len(p_idx) == 0:
        return None
    i_phase_start = int(p_idx[0])
    pg_idx = p_idx[p_idx >= i_phase_start + int(grace_steps)]
    eval_idx = pg_idx if len(pg_idx) > 0 else p_idx
    post_settle_max_lin_speed = float(np.max(lin_speeds_ent[eval_idx]))
    post_settle_max_rot_err = float(np.max(rot_errs_ent[eval_idx]))
    if len(pg_idx) == 0:
        return dict(
            recontact_steps=0,
            recontact_impulse_n_s=0.0,
            recontact_peak_force_n=0.0,
            recontact_first_time_s=None,
            recontact_peak_time_s=None,
            recontact_by_hand={},
            post_settle_max_lin_speed_m_s=round(post_settle_max_lin_speed, 4),
            post_settle_vel_delta_m_s=0.0,
            post_settle_max_rot_err_rad=round(post_settle_max_rot_err, 4),
        )
    hf = hand_forces_ent[pg_idx]
    total_hf = hf.sum(axis=1) if hf.shape[1] > 0 else np.zeros(len(pg_idx), dtype=np.float64)
    active_pos = np.flatnonzero(total_hf > 1e-6)
    recontact_steps = int(len(active_pos))
    recontact_impulse = float(np.sum(total_hf) * dt)
    recontact_peak = float(np.max(total_hf)) if len(total_hf) else 0.0
    first_time_s = round(float(times[int(pg_idx[int(active_pos[0])])]), 4) if recontact_steps > 0 else None
    peak_time_s = round(float(times[int(pg_idx[int(np.argmax(total_hf))])]), 4) if recontact_steps > 0 else None

    recontact_by_hand = {}
    for hi, hname in enumerate(hands):
        h_col = hf[:, hi]
        h_steps = int(np.sum(h_col > 1e-6))
        if h_steps > 0:
            recontact_by_hand[hname] = dict(
                impulse_n_s=round(float(np.sum(h_col) * dt), 5),
                peak_force_n=round(float(np.max(h_col)), 4),
                steps=h_steps,
            )

    vel_delta = 0.0
    if recontact_steps > 0:
        ls_pg = lin_speeds_ent[pg_idx]
        post_win = max(1, int(round(0.06 / dt))) if dt > 0 else 1
        splits = np.flatnonzero(np.diff(active_pos) > 2) + 1
        for burst in np.split(active_pos, splits):
            if len(burst) == 0:
                continue
            b_start = int(burst[0])
            b_end = int(burst[-1])
            if b_start > 0:
                v_pre = float(ls_pg[b_start - 1])
            else:
                pre_global = max(0, int(pg_idx[0]) - 1)
                v_pre = float(lin_speeds_ent[pre_global])
            post_hi = min(len(ls_pg), b_end + post_win + 1)
            v_post_peak = float(np.max(ls_pg[b_start:post_hi]))
            vel_delta = max(vel_delta, max(0.0, v_post_peak - v_pre))

    return dict(
        recontact_steps=recontact_steps,
        recontact_impulse_n_s=round(recontact_impulse, 5),
        recontact_peak_force_n=round(recontact_peak, 4),
        recontact_first_time_s=first_time_s,
        recontact_peak_time_s=peak_time_s,
        recontact_by_hand=recontact_by_hand,
        post_settle_max_lin_speed_m_s=round(post_settle_max_lin_speed, 4),
        post_settle_vel_delta_m_s=round(vel_delta, 4),
        post_settle_max_rot_err_rad=round(post_settle_max_rot_err, 4),
    )


def _summarize_skipped_transitions(skipped_transitions):
    """Aggregate skipped-transition records by reason and transition kind."""
    counts = {}
    by_kind = {'liftoff': 0, 'supported_contact': 0, 'release_stability': 0}
    for sk in (skipped_transitions or ()):
        reason = str(sk['reason'])
        counts[reason] = counts.get(reason, 0) + 1
        tk = str(sk.get('transition_kind') or '')
        if tk in by_kind:
            by_kind[tk] += 1
    return counts, by_kind


def _build_unaided_probe_specs(entities, free, hands, phase_interaction_contract, environment, times, dt):
    """Discover all unaided liftoff, supported-contact, and release-stability transition windows and explicit skips."""
    liftoff_specs = []
    supported_contact_specs = []
    release_stability_specs = []
    skipped_transitions = []
    max_probe_lookback_steps = max(1, int(round(1.2 / dt))) if dt > 0 else 1
    probe_post_steps = max(1, int(round(0.16 / dt))) if dt > 0 else 1
    sup_pre_lead_steps = max(1, int(round(0.04 / dt))) if dt > 0 else 1
    sup_lookback_steps = max(1, int(round(0.20 / dt))) if dt > 0 else 1
    sup_post_steps = max(1, int(round(0.50 / dt))) if dt > 0 else 1
    rel_pre_lead_steps = max(1, int(round(0.02 / dt))) if dt > 0 else 1
    rel_post_steps = max(1, int(round(0.30 / dt))) if dt > 0 else 1
    contract_entities = (phase_interaction_contract or {}).get('entities') or {}
    for oi, ent in enumerate(entities):
        if not free[oi] or ent not in contract_entities:
            continue
        ent_phases = contract_entities[ent]
        if ent_phases:
            p0 = ent_phases[0]
            p0_hands = sorted({row.get('hand') for row in (p0.get('hand_interactions') or ()) if row.get('hand')})
            p0_sup = sorted(set(p0.get('support_entities') or ()))
            if p0_hands and p0_sup and not p0.get('ballistic'):
                skipped_transitions.append(dict(
                    entity=ent,
                    transition_kind='supported_contact',
                    reason='starts_in_contact_at_t0',
                    reference_time_s=round(float(p0['reference_times_s'][0]), 4),
                    detail=dict(
                        hands=p0_hands,
                        support_entities=p0_sup,
                        phase_index=0,
                    ),
                ))
        from .phase_interactions import AIRBORNE_ROLES
        for phase_idx, (prev_p, next_p) in enumerate(zip(ent_phases[:-1], ent_phases[1:])):
            prev_sup_set = set(prev_p.get('support_entities') or ())
            next_sup = sorted(set(next_p.get('support_entities') or ()))
            rem = sorted(prev_sup_set - set(next_sup))
            has_grasp = any(row.get('role') in AIRBORNE_ROLES for row in (next_p.get('hand_interactions') or ()))
            if rem and not next_p.get('ballistic') and has_grasp:
                t_rel = float(next_p['reference_times_s'][0])
                if next_sup:
                    skipped_transitions.append(dict(
                        entity=ent,
                        transition_kind='liftoff',
                        reason='partial_support_removal',
                        reference_time_s=round(t_rel, 4),
                        detail=dict(
                            removed_supports=rem,
                            remaining_supports=next_sup,
                            phase_index=int(phase_idx + 1),
                        ),
                    ))
                else:
                    rem_geoms = [int(g) for r in rem if r in environment for g in environment[r]]
                    if not rem_geoms:
                        skipped_transitions.append(dict(
                            entity=ent,
                            transition_kind='liftoff',
                            reason='missing_support_geoms',
                            reference_time_s=round(t_rel, 4),
                            detail=dict(removed_supports=rem, phase_index=int(phase_idx + 1)),
                        ))
                    else:
                        t_p0 = float(prev_p['reference_times_s'][0])
                        t_next_end = float(next_p['reference_times_s'][1])
                        i_p0 = int(np.argmin(np.abs(times - t_p0)))
                        i_rel = int(np.argmin(np.abs(times - t_rel)))
                        i_next_end = int(np.argmin(np.abs(times - t_next_end)))
                        i1 = min(i_next_end, i_rel + probe_post_steps)
                        if i1 > i_rel:
                            i_min_start = max(0, i_rel - max_probe_lookback_steps)
                            grasp_load_groups = []
                            for hi_row in (next_p.get('hand_interactions') or ()):
                                hi_role = hi_row.get('role')
                                if hi_role in AIRBORNE_ROLES and hi_row.get('hand') in hands:
                                    lgs = [list(g) for g in (hi_row.get('load_groups') or ()) if g]
                                    if hi_role == 'grasp':
                                        if len(lgs) >= 2:
                                            grasp_load_groups.append(dict(
                                                hand=hi_row['hand'],
                                                hand_idx=hands.index(hi_row['hand']),
                                                load_groups=lgs,
                                            ))
                                    elif hi_role == 'regrasp':
                                        if lgs:
                                            grasp_load_groups.append(dict(
                                                hand=hi_row['hand'],
                                                hand_idx=hands.index(hi_row['hand']),
                                                load_groups=[[r for g in lgs for r in g]],
                                            ))
                                    elif lgs:
                                        grasp_load_groups.append(dict(
                                            hand=hi_row['hand'],
                                            hand_idx=hands.index(hi_row['hand']),
                                            load_groups=lgs,
                                        ))
                            liftoff_specs.append(dict(
                                oi=oi,
                                entity=ent,
                                removed_supports=rem,
                                support_removal_kind='full_liftoff',
                                rem_geoms=set(rem_geoms),
                                grasp_load_groups=grasp_load_groups,
                                i_min_start=i_min_start,
                                i_p0=max(i_p0, i_min_start),
                                i_rel=i_rel,
                                i1=i1,
                                snap=None,
                                snap_ti=None,
                            ))
                        else:
                            skipped_transitions.append(dict(
                                entity=ent,
                                transition_kind='liftoff',
                                reason='window_too_short',
                                reference_time_s=round(t_rel, 4),
                                detail=dict(
                                    removed_supports=rem,
                                    duration_s=round(t_next_end - t_rel, 4),
                                    phase_index=int(phase_idx + 1),
                                ),
                            ))
            prev_hands = sorted({row.get('hand') for row in (prev_p.get('hand_interactions') or ()) if row.get('hand')})
            next_hands = sorted({row.get('hand') for row in (next_p.get('hand_interactions') or ()) if row.get('hand')})
            added_hands = sorted(set(next_hands) - set(prev_hands))
            removed_hands = sorted(set(prev_hands) - set(next_hands))
            following_p = ent_phases[phase_idx + 2] if (phase_idx + 2) < len(ent_phases) else None
            following_sup = sorted(set(following_p.get('support_entities') or ())) if following_p is not None else []
            followed_by_liftoff = bool(
                following_p is not None
                and not following_p.get('ballistic')
                and not following_sup
                and bool(set(next_sup) - set(following_sup))
                and any(row.get('role') in AIRBORNE_ROLES for row in (following_p.get('hand_interactions') or ()))
            )
            if added_hands and next_sup and not next_p.get('ballistic'):
                t_onset = float(next_p['reference_times_s'][0])
                t_next_end = float(next_p['reference_times_s'][1])
                dur_s = t_next_end - t_onset
                if followed_by_liftoff:
                    skipped_transitions.append(dict(
                        entity=ent,
                        transition_kind='supported_contact',
                        reason='followed_by_liftoff',
                        reference_time_s=round(t_onset, 4),
                        detail=dict(
                            hands=added_hands,
                            support_entities=next_sup,
                            liftoff_time_s=round(float(following_p['reference_times_s'][0]), 4),
                            phase_index=int(phase_idx + 1),
                        ),
                    ))
                elif dur_s < 0.12 - 1e-6:
                    skipped_transitions.append(dict(
                        entity=ent,
                        transition_kind='supported_contact',
                        reason='window_too_short',
                        reference_time_s=round(t_onset, 4),
                        detail=dict(
                            hands=added_hands,
                            support_entities=next_sup,
                            duration_s=round(dur_s, 4),
                            min_duration_s=0.12,
                            phase_index=int(phase_idx + 1),
                        ),
                    ))
                else:
                    i_onset = int(np.argmin(np.abs(times - t_onset)))
                    i_next_end = int(np.argmin(np.abs(times - t_next_end)))
                    i_start_target = max(0, i_onset - sup_pre_lead_steps)
                    i_min_start = max(0, i_onset - sup_lookback_steps)
                    i_end = min(i_next_end, i_onset + sup_post_steps)
                    if i_end > i_onset:
                        supported_contact_specs.append(dict(
                            oi=oi,
                            entity=ent,
                            hands=added_hands,
                            hand_indices=[hands.index(hname) for hname in added_hands if hname in hands],
                            support_entities=next_sup,
                            i_min_start=i_min_start,
                            i_start_target=i_start_target,
                            i_onset=i_onset,
                            i_end=i_end,
                            snap=None,
                            snap_ti=None,
                        ))
                    else:
                        skipped_transitions.append(dict(
                            entity=ent,
                            transition_kind='supported_contact',
                            reason='window_too_short',
                            reference_time_s=round(t_onset, 4),
                            detail=dict(
                                hands=added_hands,
                                support_entities=next_sup,
                                duration_s=round(dur_s, 4),
                                min_duration_s=0.12,
                                phase_index=int(phase_idx + 1),
                            ),
                        ))
            if prev_hands and not next_hands and next_sup and bool(next_p.get('stationary')) and not next_p.get('ballistic'):
                t_rel = float(next_p['reference_times_s'][0])
                t_next_end = float(next_p['reference_times_s'][1])
                i_rel = int(np.argmin(np.abs(times - t_rel)))
                i_next_end = int(np.argmin(np.abs(times - t_next_end)))
                i_pre = max(0, i_rel - rel_pre_lead_steps)
                i_end = min(i_next_end, i_rel + rel_post_steps)
                if i_end > i_rel:
                    release_stability_specs.append(dict(
                        oi=oi,
                        entity=ent,
                        prev_hands=prev_hands,
                        prev_hand_indices=[hands.index(hname) for hname in prev_hands if hname in hands],
                        support_entities=next_sup,
                        i_pre=i_pre,
                        i_rel=i_rel,
                        i_end=i_end,
                        snap=None,
                        snap_ti=None,
                    ))
                else:
                    skipped_transitions.append(dict(
                        entity=ent,
                        transition_kind='release_stability',
                        reason='window_too_short',
                        reference_time_s=round(t_rel, 4),
                        detail=dict(
                            prev_hands=prev_hands,
                            support_entities=next_sup,
                            duration_s=round(t_next_end - t_rel, 4),
                            phase_index=int(phase_idx + 1),
                        ),
                    ))
            elif removed_hands and next_hands and not next_p.get('ballistic'):
                skipped_transitions.append(dict(
                    entity=ent,
                    transition_kind='release_stability',
                    reason='partial_bimanual_release',
                    reference_time_s=round(float(next_p['reference_times_s'][0]), 4),
                    detail=dict(
                        removed_hands=removed_hands,
                        remaining_hands=next_hands,
                        support_entities=next_sup,
                        stationary=bool(next_p.get('stationary')),
                        phase_index=int(phase_idx + 1),
                    ),
                ))
    return liftoff_specs, supported_contact_specs, release_stability_specs, skipped_transitions


def _set_reference_kinematic_state(
    m,
    dp,
    *,
    base_state,
    state_spec,
    binding_hands,
    binding_objects,
    hand_tracks,
    object_tracks,
    qref,
    qadr,
    qvel_adr,
    aids,
    target_v,
    target_w,
    names,
    times,
    ti,
    object_body_ids=None,
    actual_times=None,
):
    """Initialize MuJoCo MjData at native step ti from kinematic reference poses + finite-difference velocities."""
    if base_state is not None:
        mujoco.mj_setState(m, dp, base_state, state_spec)
    dp.qvel[:] = 0.0
    if object_body_ids is not None:
        strip_object_external_forces(m, dp, object_body_ids)
    else:
        dp.xfrc_applied[:] = 0.0
        dp.qfrc_applied[:] = 0.0
    k = len(times)
    ti = max(0, min(int(ti), k - 1))
    i_lo = max(0, ti - 1)
    i_hi = min(k - 1, ti + 1)
    dt_span = float(times[i_hi] - times[i_lo]) if i_hi > i_lo else 0.0

    for hi, hand in enumerate(binding_hands):
        hpose = hand_tracks[hi].at_index(ti)
        hquat = hand_tracks[hi].quat_at_index(ti)
        dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
        dp.mocap_quat[hand['mocap_id']] = hquat
        f_id = hand['free_id']
        qa = int(m.jnt_qposadr[f_id])
        da = int(m.jnt_dofadr[f_id])
        dp.qpos[qa:qa + 3] = hpose[:3, 3]
        dp.qpos[qa + 3:qa + 7] = hquat
        if dt_span > 1e-9:
            p_lo = hand_tracks[hi].at_index(i_lo)
            p_hi = hand_tracks[hi].at_index(i_hi)
            dp.qvel[da:da + 3] = (p_hi[:3, 3] - p_lo[:3, 3]) / dt_span
            w_world = Rotation.from_matrix(p_hi[:3, :3] @ p_lo[:3, :3].T).as_rotvec() / dt_span
            dp.qvel[da + 3:da + 6] = hpose[:3, :3].T @ w_world

    if len(qadr):
        dp.qpos[qadr] = qref[ti]
        if len(aids):
            dp.ctrl[aids] = qref[ti]
        if dt_span > 1e-9 and len(qvel_adr) == len(qadr):
            dp.qvel[qvel_adr] = (qref[i_hi] - qref[i_lo]) / dt_span

    for obj in binding_objects:
        if obj['free_id'] is None:
            continue
        ent_name = obj['id']
        if ent_name not in object_tracks:
            continue
        opose = object_tracks[ent_name].at_index(ti)
        oquat = object_tracks[ent_name].quat_at_index(ti)
        qa = int(m.jnt_qposadr[obj['free_id']])
        da = int(m.jnt_dofadr[obj['free_id']])
        dp.qpos[qa:qa + 3] = opose[:3, 3]
        dp.qpos[qa + 3:qa + 7] = oquat
        if target_v is not None and target_w is not None and ent_name in names:
            ci = names.index(ent_name)
            dp.qvel[da:da + 3] = target_v[ti, ci]
            dp.qvel[da + 3:da + 6] = opose[:3, :3].T @ target_w[ti, ci]
        elif dt_span > 1e-9:
            p_lo = object_tracks[ent_name].at_index(i_lo)
            p_hi = object_tracks[ent_name].at_index(i_hi)
            dp.qvel[da:da + 3] = (p_hi[:3, 3] - p_lo[:3, 3]) / dt_span
            w_world = Rotation.from_matrix(p_hi[:3, :3] @ p_lo[:3, :3].T).as_rotvec() / dt_span
            dp.qvel[da + 3:da + 6] = opose[:3, :3].T @ w_world

    t_sync = float(actual_times[ti]) if actual_times is not None else float(times[ti])
    return restore_probe_state(m, dp, time_s=t_sync)


def _prepare_kinematic_reference(
    *,
    binding,
    formal_reset,
    clip_path,
    reference_path,
    geometry_contract,
    policy,
    output,
    phase_interaction_contract,
    penetration_limits,
    warmup_penetration_limits=None,
    collect_reference_witnesses=False,
    measure_fk_region_gaps=False,
    enforce_step_budget=True,
):
    """Run pure-FK reference placement and authored-reference penetration/clearance sweep (zero physics steps)."""
    from .bimanual import load_formal_reset
    from .phase_interactions import PHASE_SCHEMA, active_phases

    require(isinstance(phase_interaction_contract, dict) and phase_interaction_contract['schema'] == PHASE_SCHEMA,
            'Canonical phase interaction contract is required')
    policy = validate_policy(copy.deepcopy(policy))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    meta, source = load_clip(clip_path)
    ref = arrays(reference_path)
    m = binding.model
    preview = copy.copy(binding)
    preview.data = mujoco.MjData(m)
    reset = load_formal_reset(preview, formal_reset, Path(reference_path).parent)
    d = preview.data
    contract = read_json(checked(geometry_contract)) if 'path' in geometry_contract else geometry_contract
    require(contract['model_sha256'] == binding.model_hash, 'Privileged preview geometry model differs')
    hands = list(meta['hands'])
    entities = list(meta['objects'])
    capture = {
        name: dict(body_id=m.body(row['body_name']).id, body_name=row['body_name'], kind=row['kind'], role=row['role'])
        for name, row in contract['entities'].items()
        if row['kind'] != 'robot'
    }
    raw_pnames = list(map(str, source.get('passive_joint_names', ())))
    has_ppos = 'passive_joint_positions' in source
    require(bool(raw_pnames) == has_ppos, 'Clip passive_joint_names and passive_joint_positions must be provided together')
    passive_joint_names = []
    passive_joint_qadr = []
    if raw_pnames:
        ppos_src = np.asarray(source['passive_joint_positions'], dtype=np.float64)
        require(
            len(raw_pnames) == len(set(raw_pnames))
            and ppos_src.shape == (len(source['timestamps']), len(raw_pnames))
            and np.isfinite(ppos_src).all(),
            'Clip passive_joint_positions shape or finiteness invalid',
        )
        existing_body_ids = {int(row['body_id']) for row in capture.values()}
        for jname in raw_pnames:
            jid = int(m.joint(jname).id)
            require(
                jid not in set(int(x) for x in binding.jids)
                and int(m.jnt_type[jid]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)),
                f'Passive joint {jname!r} must be a non-controlled scalar hinge/slide joint',
            )
            passive_joint_names.append(jname)
            passive_joint_qadr.append(int(m.jnt_qposadr[jid]))
            child_bid = int(m.jnt_bodyid[jid])
            if child_bid not in existing_body_ids:
                child_bname = str(m.body(child_bid).name)
                cap_key = f'part:{child_bname}'
                capture[cap_key] = dict(body_id=child_bid, body_name=child_bname, kind='articulated_part', role='part')
                existing_body_ids.add(child_bid)
    # Also register any rigidly attached (jointless) rgb_part_* child bodies under non-robot entities
    # so locked Scene.observe()['coupling_states'] records their world pose tracks cleanly.
    existing_body_ids = {int(row['body_id']) for row in capture.values()}
    non_robot_root_bids = {
        int(row['body_id'])
        for row in capture.values()
        if row.get('role') != 'part' and row.get('kind') != 'robot'
    }
    for bid in range(1, int(m.nbody)):
        if bid in existing_body_ids or int(m.body_jntnum[bid]) != 0:
            continue
        bname = str(m.body(bid).name or '')
        if not bname.startswith('rgb_part_'):
            continue
        if int(m.body_parentid[bid]) in non_robot_root_bids:
            cap_key = f'part:{bname}'
            capture[cap_key] = dict(body_id=bid, body_name=bname, kind='rigid_attached_part', role='part')
            existing_body_ids.add(bid)
    for side in hands:
        name = contract['robot_embodiment']['hands'][side]['contact_surfaces']['palm']['body']
        capture['hand:' + side] = dict(body_id=m.body(name).id, body_name=name, kind='robot', role='actor')
    capture['environment:world'] = dict(body_id=0, body_name='world', kind='static', role='context')
    names = list(capture)
    bodies = [row['body_id'] for row in capture.values()]
    c, h, n, j = len(names), len(hands), len(entities), len(binding.jids)
    require([row['id'] for row in binding.objects] == entities,
            'Privileged preview object order differs from the published clip')
    geom_entity = np.full(m.ngeom, names.index('environment:world'), np.int32)
    geom_hand = np.full(m.ngeom, -1, np.int32)
    geom_region = np.full(m.ngeom, -1, np.int32)
    for name, row in contract['entities'].items():
        if row['kind'] == 'robot':
            side = next(s for s, entity in contract['hand_entities'].items() if entity == name)
            geom_entity[row['geom_ids']] = names.index('hand:' + side)
            geom_hand[row['geom_ids']] = hands.index(side)
        else:
            geom_entity[row['geom_ids']] = names.index(name)
    for hi, side in enumerate(hands):
        for ri, region in enumerate(REGIONS):
            geom_region[contract['contact_role_policy']['regions'][side + '_' + region]['geom_ids']] = ri
    reset_entities = reset['calibration']['config']['entities']
    protected = np.array(
        [obj['free_id'] is not None and reset_entities[obj['id']]['initial_support']['mode'] == 'environment'
         for obj in binding.objects],
        dtype=bool,
    )
    free = np.array([obj['free_id'] is not None for obj in binding.objects], dtype=bool)
    free_objects = {names.index(obj['id']): oi for oi, obj in enumerate(binding.objects) if obj['free_id'] is not None}
    cfg = policy['preview']
    near_band = cfg['near_interaction_distance_m']
    surface_band = policy['evaluation']['surface_normal_gap_tolerance_m']
    contact_gap = max(surface_band, near_band)
    dt = float(m.opt.timestep)
    source_t, actual_t, times, steps = build_native_clock(source['timestamps'], dt)
    if enforce_step_budget:
        require(0 < steps <= cfg['max_native_steps'], 'Privileged preview exceeds explicit native step budget')
    else:
        require(steps > 0 and len(times) >= 2 and np.all(np.diff(times) > 0),
                'Reference clock requires at least two increasing samples')
    k = len(times)
    declared, digits = interaction_masks(phase_interaction_contract, times, hands, entities)
    ballistic = np.zeros((k, n), bool)
    stationary = np.zeros((k, n), dtype=bool)
    phase_supported = np.zeros((k, n), dtype=bool)
    for oi, entity in enumerate(entities):
        if entity not in phase_interaction_contract['entities']:
            continue
        for phase, active in active_phases(phase_interaction_contract, entity, times):
            ballistic[active, oi] = phase['ballistic']
            stationary[active, oi] = phase['stationary']
            phase_supported[active, oi] = bool(phase.get('support_entities'))
    object_index = {names.index(name): i for i, name in enumerate(entities)}
    object_slots = list(object_index)
    static_entities = np.array([row['kind'] == 'static' for row in capture.values()])
    near = NearGeometry(m, geom_entity, geom_hand, geom_region, object_slots)
    hand_geoms = [np.flatnonzero(geom_hand == hi) for hi in range(h)]
    hand_region_geoms = [
        [np.flatnonzero((geom_hand == hi) & (geom_region == ri)) for ri in range(len(REGIONS))]
        for hi in range(h)
    ]
    environment = {
        name: np.asarray(row['geom_ids'], dtype=int)
        for name, row in contract['entities'].items()
        if row['kind'] != 'robot'
    }
    unowned = contract['contact_role_policy']['unowned_static_geom_ids']
    if unowned:
        environment['environment:world'] = np.asarray(unowned, dtype=int)
    static_geoms = {name: ids for name, ids in environment.items() if name not in entities}
    hand_tracks = [PrecomputedPoseSampler(source_t, ref['root_pose'][:, hi], times) for hi in range(h)]
    object_tracks = {
        o['id']: PrecomputedPoseSampler(source_t, source['object_pose'][:, o['source_index']], times)
        for o in binding.objects
    }
    target = np.empty((k, c, 4, 4))
    target[:] = np.eye(4)
    fk = mujoco.MjData(m)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(m, state_spec))
    mujoco.mj_getState(m, d, state, state_spec)
    mujoco.mj_setState(m, fk, state, state_spec)
    qref = np.stack([np.interp(times, source_t, ref['q_command'][:, column]) for column in range(j)], axis=-1)
    if passive_joint_names:
        ppos_src = np.asarray(source['passive_joint_positions'], dtype=np.float64)
        reference_passive_qpos = np.stack(
            [np.interp(times, source_t, ppos_src[:, col]) for col in range(len(passive_joint_names))],
            axis=-1,
        )
    else:
        reference_passive_qpos = None
    reference_witnesses = []
    reference_contact_pairs = []
    reference_gap = np.full((k, h, n), np.inf)
    region_signed_gap = np.full((k, h, n, len(REGIONS)), np.inf)
    region_object_normal = np.zeros((k, h, n, len(REGIONS), 3))
    region_normal_valid = np.zeros((k, h, n, len(REGIONS)), dtype=bool)
    extreme_by_pair = {}
    penetration_peak = {'authored_reference': 0., 'warmup': 0.}
    static_limits = dict(penetration_limits)
    warmup_limits = (
        dict(static_limits)
        if warmup_penetration_limits is None
        else {**static_limits, **warmup_penetration_limits}
    )
    rubbing = {
        tuple(sorted(m.body(name).id for name in pair))
        for pair in reset['calibration']['config'].get('adjacent_hand_body_pairs', ())
    }

    def record_penetration(stage, ti, gap, a, b):
        ai, bi = int(geom_entity[a]), int(geom_entity[b])
        first, second = capture[names[ai]], capture[names[bi]]
        kinds = first['kind'], second['kind']
        if kinds == ('static', 'static') or ai == bi and kinds[0] != 'robot':
            return
        active_limits = warmup_limits if stage == 'warmup' else static_limits
        if 'static' in kinds:
            limit = active_limits['static_m']
        elif kinds == ('robot', 'robot'):
            body_pair = tuple(sorted(int(m.geom_bodyid[g]) for g in (a, b)))
            limit = active_limits['adjacent_hand_m' if body_pair in rubbing else 'hand_self_m']
        elif 'robot' in kinds:
            limit = active_limits['rigid_m']
        else:
            limit = active_limits.get('object_rigid_m', min(active_limits['rigid_m'], 0.005))
        penetration_peak[stage] = max(penetration_peak[stage], -gap)
        if gap >= -limit:
            return
        key = (stage, *sorted((a, b)))
        if key not in extreme_by_pair or gap < extreme_by_pair[key]['signed_gap_m']:
            frame = int(source['source_frame'][np.abs(source_t - times[ti]).argmin()])
            extreme_by_pair[key] = dict(
                reason='extreme_penetration', stage=stage,
                entities=[names[ai], names[bi]], source_frame=frame, reference_time_s=float(times[ti]),
                signed_gap_m=gap, limit_m=limit, geoms=[m.geom(a).name, m.geom(b).name],
            )

    def place_reference(ti, *, known_targets):
        fk.qpos[binding.qadr] = qref[ti]
        for hi, hand in enumerate(binding.hands):
            root = hand_tracks[hi].at_index(ti)
            address = m.jnt_qposadr[hand['free_id']]
            fk.qpos[address:address + 3] = root[:3, 3]
            fk.qpos[address + 3:address + 7] = hand_tracks[hi].quat_at_index(ti)
        for obj in binding.objects:
            if obj['free_id'] is None:
                continue
            name = obj['id']
            address = m.jnt_qposadr[obj['free_id']]
            if known_targets:
                pose = target[ti, names.index(name)]
                fk.qpos[address:address + 7] = np.r_[pose[:3, 3], pose_quaternion(pose, native=True)]
            else:
                pose = object_tracks[name].at_index(ti)
                fk.qpos[address:address + 3] = pose[:3, 3]
                fk.qpos[address + 3:address + 7] = object_tracks[name].quat_at_index(ti)
        if reference_passive_qpos is not None:
            for col_p, qadr_p in enumerate(passive_joint_qadr):
                fk.qpos[qadr_p] = float(reference_passive_qpos[ti, col_p])
        mujoco.mj_fwdPosition(m, fk)

    for ti, _ in enumerate(times):
        place_reference(ti, known_targets=False)
        for ci, (name, row) in enumerate(capture.items()):
            if name in object_tracks:
                target[ti, ci] = object_tracks[name].at_index(ti)
            elif name.startswith('hand:') or row.get('kind') == 'articulated_part':
                target[ti, ci] = body_pose(fk, row['body_id'])
            else:
                target[ti, ci] = body_pose(d, row['body_id'])
        close_pairs = set()
        for hi, hand in enumerate(hand_geoms):
            for oi, name in enumerate(entities):
                witness = near.closest(fk, hand, environment[name], contact_gap)
                if witness is None:
                    continue
                reference_gap[ti, hi, oi] = witness[0]
                if witness[0] <= near_band:
                    close_pairs.add((hi, oi))
                record_penetration('authored_reference', ti, *witness)
            for name, geoms in static_geoms.items():
                witness = near.closest(fk, hand, geoms, 0.)
                if witness is not None:
                    record_penetration('authored_reference', ti, *witness)
        fncon = int(fk.ncon)
        if fncon:
            fdists = fk.contact.dist[:fncon]
            fg1 = fk.contact.geom1[:fncon]
            fg2 = fk.contact.geom2[:fncon]
            for fci in range(fncon):
                record_penetration('authored_reference', ti, float(fdists[fci]), int(fg1[fci]), int(fg2[fci]))
        if measure_fk_region_gaps:
            for hi in range(h):
                for oi, name in enumerate(entities):
                    if not declared[ti, hi, oi]:
                        continue
                    ogeoms = environment[name]
                    if not len(ogeoms):
                        continue
                    active_regions = np.flatnonzero(digits[ti, hi, oi]) if digits[ti, hi, oi].any() else range(len(REGIONS))
                    for ri in active_regions:
                        rgeoms = hand_region_geoms[hi][int(ri)]
                        if not len(rgeoms):
                            continue
                        sample = near.closest_with_normal(fk, rgeoms, ogeoms, .03)
                        if sample is None:
                            sample = near.closest_with_normal(fk, rgeoms, ogeoms, .25)
                        if sample is None:
                            continue
                        dist, _, _, obj_to_hand = sample
                        region_signed_gap[ti, hi, oi, int(ri)] = dist
                        if np.linalg.norm(obj_to_hand) > 1e-6:
                            region_object_normal[ti, hi, oi, int(ri)] = obj_to_hand
                            region_normal_valid[ti, hi, oi, int(ri)] = True
        if collect_reference_witnesses:
            reference_witnesses.append(
                near.hand_witnesses(fk, near_band, digits[ti], active_pairs=close_pairs) if close_pairs else {}
            )
            reference_contact_pairs.append(close_pairs)

    target7 = pose7(target)
    return dict(
        policy=policy, output=output, meta=meta, source=source, ref=ref, m=m, d=d, fk=fk,
        reset=reset, contract=contract, hands=hands, entities=entities, capture=capture,
        names=names, bodies=bodies, c=c, h=h, n=n, j=j,
        geom_entity=geom_entity, geom_hand=geom_hand, geom_region=geom_region,
        protected=protected, free=free, free_objects=free_objects, cfg=cfg,
        near_band=near_band, surface_band=surface_band, contact_gap=contact_gap,
        dt=dt, source_t=source_t, actual_t=actual_t, times=times, steps=steps, k=k,
        declared=declared, digits=digits, ballistic=ballistic, stationary=stationary,
        phase_supported=phase_supported, object_index=object_index, object_slots=object_slots,
        static_entities=static_entities, near=near, hand_geoms=hand_geoms,
        hand_region_geoms=hand_region_geoms, environment=environment, static_geoms=static_geoms,
        hand_tracks=hand_tracks, object_tracks=object_tracks, target=target, target7=target7,
        state_spec=state_spec, state=state, qref=qref,
        passive_joint_names=passive_joint_names, reference_passive_qpos=reference_passive_qpos,
        reference_witnesses=reference_witnesses, reference_contact_pairs=reference_contact_pairs,
        reference_gap=reference_gap, region_signed_gap=region_signed_gap,
        region_object_normal=region_object_normal, region_normal_valid=region_normal_valid,
        extreme_by_pair=extreme_by_pair, penetration_peak=penetration_peak,
        static_limits=static_limits, warmup_limits=warmup_limits,
        record_penetration=record_penetration, place_reference=place_reference,
    )


def _derive_declared_modes(phase_interaction_contract, times, entities, free, capture, names, digits, policy):
    """Derive declared (unmeasured) mode, frame_owner, and working_contact arrays from phase_interaction_contract."""
    from .phase_interactions import active_phases

    k = len(times)
    n = len(entities)
    mode = np.full((k, n), 3, dtype=np.int8)
    frame_owner = np.full((k, n), -1, dtype=np.int32)
    working_contact = np.asarray(digits, dtype=bool).copy()
    contract_entities = phase_interaction_contract.get('entities', {})
    for oi, entity in enumerate(entities):
        if entity not in contract_entities:
            mode[:, oi] = 0 if not free[oi] else 3
            frame_owner[:, oi] = -1
            continue
        for phase, active in active_phases(phase_interaction_contract, entity, times):
            supports = [s for s in (phase.get('support_entities') or ()) if s in capture]
            interactions = phase.get('hand_interactions') or ()
            if phase.get('ballistic'):
                mode[active, oi] = 3
                frame_owner[active, oi] = -1
            elif supports and phase.get('stationary') and not interactions:
                mode[active, oi] = 0
                frame_owner[active, oi] = -1
            elif supports and not phase.get('stationary'):
                mode[active, oi] = 4
                frame_owner[active, oi] = names.index(supports[0])
            elif interactions:
                mode[active, oi] = 1
                frame_owner[active, oi] = -1
            elif supports:
                mode[active, oi] = 0
                frame_owner[active, oi] = -1
            else:
                mode[active, oi] = 3
                frame_owner[active, oi] = -1
    for row in policy.get('overrides', []):
        require(row['entity'] in entities, 'Override entity absent')
        j_idx = entities.index(row['entity'])
        selected = (times >= row['start_s']) & (times <= row['end_s'])
        code = MODE_NAMES.index(row['mode'])
        frame = row['frame_owner']
        require(frame is None or frame in capture, 'Override frame absent')
        require((code in (2, 4)) == (frame is not None),
                'Relative modes require a frame owner; other modes use world')
        mode[selected, j_idx] = code
        frame_owner[selected, j_idx] = -1 if frame is None else names.index(frame)
    return mode, frame_owner, working_contact


def _summarize_fk_region_clearance(phase_interaction_contract, times, hands, entities, region_signed_gap):
    """Summarize FK-measured region-to-entity signed clearances for declared interactions."""
    from .phase_interactions import interaction_spans

    summary = []
    for entity, phases in (phase_interaction_contract.get('entities') or {}).items():
        if entity not in entities:
            continue
        oi = entities.index(entity)
        for span in interaction_spans(phases):
            lo, hi_t = float(span['reference_times_s'][0]), float(span['reference_times_s'][1])
            active = (times >= lo) & ((times <= hi_t) if span['phase_indices'][-1] == len(phases) - 1 else (times < hi_t))
            interaction = span['interaction']
            side = interaction['hand']
            if side not in hands:
                continue
            hi_idx = hands.index(side)
            declared_regs = [r for grp in interaction['load_groups'] for r in grp]
            per_region = {}
            for rname in declared_regs:
                ri = REGIONS.index(rname)
                vals = region_signed_gap[active, hi_idx, oi, ri]
                finite = vals[np.isfinite(vals)]
                per_region[rname] = dict(
                    min_signed_gap_m=round(float(finite.min()), 5) if len(finite) else None,
                    median_signed_gap_m=round(float(np.median(finite)), 5) if len(finite) else None,
                    sample_count=int(np.sum(active)),
                )
            summary.append(dict(
                entity=entity,
                hand=side,
                role=interaction.get('role'),
                reference_times_s=[round(lo, 4), round(hi_t, 4)],
                measurement_basis='kinematic_fk_only',
                region_clearances=per_region,
            ))
    return summary


def export_geometric_init(*, binding, formal_reset, clip_path, reference_path, geometry_contract, policy, output,
                          phase_interaction_contract, semantic_vertices=None, penetration_limits,
                          warmup_penetration_limits=None, allow_hand_draft_diagnostics: bool = False):
    """Pure-kinematic FK geometric initialization with zero assisted forces and zero physics stepping."""
    _ = semantic_vertices  # Accepted for signature parity with export_preview; pure FK needs no auxiliary vertices.
    ctx = _prepare_kinematic_reference(
        binding=binding,
        formal_reset=formal_reset,
        clip_path=clip_path,
        reference_path=reference_path,
        geometry_contract=geometry_contract,
        policy=policy,
        output=output,
        phase_interaction_contract=phase_interaction_contract,
        penetration_limits=penetration_limits,
        warmup_penetration_limits=warmup_penetration_limits,
        collect_reference_witnesses=False,
        measure_fk_region_gaps=True,
        enforce_step_budget=False,
    )
    out_dir = ctx['output']
    times = ctx['times']
    k = ctx['k']
    hands = ctx['hands']
    entities = ctx['entities']
    capture = ctx['capture']
    names = ctx['names']
    extreme_by_pair = ctx['extreme_by_pair']
    penetration_peak = ctx['penetration_peak']
    static_limits = ctx['static_limits']
    channel_status = dict(GEOMETRIC_INIT_CHANNEL_MEASUREMENT_STATUS)
    unmeasured_channels = list(GEOMETRIC_INIT_UNMEASURED_CHANNELS)
    fk_clearance_summary = _summarize_fk_region_clearance(
        phase_interaction_contract, times, hands, entities, ctx['region_signed_gap'],
    )
    hand_owner_names = {'hand:' + side for side in hands}
    hand_extremes = {
        key: row for key, row in extreme_by_pair.items()
        if any(ent in hand_owner_names for ent in (row.get('entities') or ()))
    }
    non_hand_extremes = {
        key: row for key, row in extreme_by_pair.items()
        if not any(ent in hand_owner_names for ent in (row.get('entities') or ()))
    }

    try:
        if non_hand_extremes:
            raise PreviewGateError('Authored reference has excessive non-hand environment penetration')
        if not allow_hand_draft_diagnostics and extreme_by_pair:
            raise PreviewGateError('Authored reference has excessive hand/environment penetration')
        require(np.isfinite(ctx['target7']).all(), 'Authored reference poses must be finite')

        mode, frame_owner, working_contact = _derive_declared_modes(
            phase_interaction_contract, times, entities, ctx['free'],
            capture, names, ctx['digits'], ctx['policy'],
        )
        # Persist strictly pure-FK geometry and phase-contract declarations; never write fake-force/assisted arrays.
        archive_payload = dict(
            reference_time_s=times,
            native_time_s=ctx['actual_t'],
            reference_body_pose=ctx['target7'],
            mode=mode,
            frame_owner=frame_owner,
            working_contact=working_contact,
            declared_interaction=ctx['declared'],
            region_signed_gap=ctx['region_signed_gap'],
            region_object_normal=ctx['region_object_normal'],
            region_normal_valid=ctx['region_normal_valid'],
            reference_hand_gap=ctx['reference_gap'],
            capture_entities=np.asarray(names, dtype=str),
            entities=np.asarray(entities, dtype=str),
            hands=np.asarray(hands, dtype=str),
        )
        if ctx.get('passive_joint_names'):
            archive_payload['reference_passive_qpos'] = np.ascontiguousarray(ctx['reference_passive_qpos'], dtype=np.float64)
        np.savez_compressed(out_dir / 'COUPLING.npz', **archive_payload)

        hand_failures = list(hand_extremes.values()) if allow_hand_draft_diagnostics else []
        global_hand_geometry_verified = len(hand_extremes) == 0
        geometric_init_review = dict(
            mode=REHEARSAL_MODE_GEOMETRIC_INIT,
            passed=True,
            fk_samples=int(k),
            max_penetration_m=float(penetration_peak['authored_reference']),
            penetration_by_stage_m=dict(authored_reference=float(penetration_peak['authored_reference'])),
            penetration_limits_m=static_limits,
            failures=hand_failures,
            fk_region_clearance_summary=fk_clearance_summary,
        )
        reference_contact_review = dict(
            mode=REHEARSAL_MODE_GEOMETRIC_INIT,
            passed='unknown',
            privileged_rehearsal_ran=False,
            geometric_init_verified=True,
            measured_native_samples=0,
            fk_samples=int(k),
            max_penetration_m=float(penetration_peak['authored_reference']),
            penetration_by_stage_m=dict(authored_reference=float(penetration_peak['authored_reference'])),
            penetration_limits_m=static_limits,
            failures=hand_failures,
            channel_measurement_status=channel_status,
            unmeasured_channels=unmeasured_channels,
            contact_forces='unknown',
            dynamic_tracking='unknown',
            liftoff_feasibility='unknown',
            release_stability='unknown',
            unaided_rollout='unknown',
            fk_region_clearance_summary=fk_clearance_summary,
        )
        if allow_hand_draft_diagnostics:
            hand_diag = dict(
                allow_hand_draft_diagnostics=True,
                scene_and_reset_hard_verified=True,
                global_hand_geometry_verified=global_hand_geometry_verified,
                hand_penetration_failure_count=len(hand_failures),
                hand_penetration_failures=hand_failures[:32],
            )
            geometric_init_review['scene_and_reset_hard_verified'] = True
            geometric_init_review['global_hand_geometry_verified'] = global_hand_geometry_verified
            geometric_init_review['hand_draft_diagnostics'] = hand_diag
            reference_contact_review['scene_and_reset_hard_verified'] = True
            reference_contact_review['global_hand_geometry_verified'] = global_hand_geometry_verified
            reference_contact_review['hand_draft_diagnostics'] = hand_diag
        receipt = dict(
            schema=SCHEMA,
            status='complete',
            rehearsal_mode=REHEARSAL_MODE_GEOMETRIC_INIT,
            compiled_model_sha256=binding.model_hash,
            formal_reset=formal_reset,
            clip=artifact(Path(clip_path) / 'clip.json'),
            reference=artifact(reference_path),
            geometry_contract=geometry_contract,
            arrays=artifact(out_dir / 'COUPLING.npz'),
            policy=ctx['policy'],
            entities=entities,
            hands=hands,
            capture_entities=capture,
            geom_entity=ctx['geom_entity'].tolist(),
            geom_hand=ctx['geom_hand'].tolist(),
            geom_region=ctx['geom_region'].tolist(),
            mode_names=list(MODE_NAMES),
            region_names=list(REGIONS),
            contact_geometry=[],
            geometric_init_review=geometric_init_review,
            reference_contact_review=reference_contact_review,
            phase_interaction_contract=phase_interaction_contract,
            contact_evidence='declared_phase_contract_fk_geometry_only',
            coupling_arrays_provenance=GEOMETRIC_INIT_PROVENANCE,
            near_interaction_distance_m=ctx['near_band'],
            assistance=GEOMETRIC_INIT_ASSISTANCE,
            native_steps=0,
            initial_environment_protection=[name for name, locked in zip(entities, ctx['protected']) if locked],
            channel_measurement_status=channel_status,
            unmeasured_channels=unmeasured_channels,
            geometric_init_verified=True,
            unaided_execution_verified=False,
            reference_fidelity_verified='unknown',
            formal_reset_modified=False,
        )
        if ctx.get('passive_joint_names'):
            receipt['passive_joint_names'] = list(ctx['passive_joint_names'])
        if allow_hand_draft_diagnostics:
            receipt['scene_and_reset_hard_verified'] = True
            receipt['global_hand_geometry_verified'] = global_hand_geometry_verified
            receipt['hand_draft_diagnostics'] = geometric_init_review['hand_draft_diagnostics']
        contract_path = out_dir / 'COUPLING_CONTRACT.json'
        write_json(contract_path, receipt)
        return artifact(contract_path)
    except PreviewGateError as exc:
        failures = list(extreme_by_pair.values())
        failure_review = dict(
            mode=REHEARSAL_MODE_GEOMETRIC_INIT,
            passed=False,
            privileged_rehearsal_ran=False,
            geometric_init_verified=False,
            measured_native_samples=0,
            fk_samples=int(k),
            max_penetration_m=float(penetration_peak['authored_reference']),
            penetration_by_stage_m=dict(authored_reference=float(penetration_peak['authored_reference'])),
            penetration_limits_m=static_limits,
            failures=failures,
            channel_measurement_status=channel_status,
            unmeasured_channels=unmeasured_channels,
            fk_region_clearance_summary=fk_clearance_summary,
        )
        failure = dict(
            status='failed',
            rehearsal_mode=REHEARSAL_MODE_GEOMETRIC_INIT,
            assistance=GEOMETRIC_INIT_ASSISTANCE,
            reason=str(exc),
            geometric_init_verified=False,
            unaided_execution_verified=False,
            reference_fidelity_verified='unknown',
            channel_measurement_status=channel_status,
            unmeasured_channels=unmeasured_channels,
            reference_contact_review=failure_review,
            capture_entities=list(names),
            entities=list(entities),
            hands=list(hands),
            native_dt=float(ctx['dt']),
            native_steps=0,
            measured_native_samples=0,
            policy=ctx['policy'],
        )
        write_json(out_dir / 'FAILURE.json', failure)
        raise


def export_preview(*,binding,formal_reset,clip_path,reference_path,geometry_contract,policy,output,
                   phase_interaction_contract,semantic_vertices,penetration_limits,
                   warmup_penetration_limits=None):
    """Run bounded native assistance from formal_reset once, without mutating it."""
    from .phase_interactions import interaction_spans, rehearsal_report, span_core

    ctx = _prepare_kinematic_reference(
        binding=binding,
        formal_reset=formal_reset,
        clip_path=clip_path,
        reference_path=reference_path,
        geometry_contract=geometry_contract,
        policy=policy,
        output=output,
        phase_interaction_contract=phase_interaction_contract,
        penetration_limits=penetration_limits,
        warmup_penetration_limits=warmup_penetration_limits,
        collect_reference_witnesses=True,
        measure_fk_region_gaps=False,
        enforce_step_budget=True,
    )
    policy = ctx['policy']; output = ctx['output']; meta = ctx['meta']; source = ctx['source']
    ref = ctx['ref']; m = ctx['m']; d = ctx['d']; fk = ctx['fk']; reset = ctx['reset']
    contract = ctx['contract']; hands = ctx['hands']; entities = ctx['entities']
    capture = ctx['capture']; names = ctx['names']; bodies = ctx['bodies']
    c, h, n, j = ctx['c'], ctx['h'], ctx['n'], ctx['j']
    geom_entity = ctx['geom_entity']; geom_hand = ctx['geom_hand']; geom_region = ctx['geom_region']
    protected = ctx['protected']; free = ctx['free']; free_objects = ctx['free_objects']
    cfg = ctx['cfg']; near_band = ctx['near_band']; surface_band = ctx['surface_band']
    contact_gap = ctx['contact_gap']; dt = ctx['dt']; source_t = ctx['source_t']
    actual_t = ctx['actual_t']; times = ctx['times']; steps = ctx['steps']; k = ctx['k']
    declared = ctx['declared']; digits = ctx['digits']; ballistic = ctx['ballistic']
    stationary = ctx['stationary']; phase_supported = ctx['phase_supported']
    object_index = ctx['object_index']; object_slots = ctx['object_slots']
    static_entities = ctx['static_entities']; near = ctx['near']
    hand_geoms = ctx['hand_geoms']; hand_region_geoms = ctx['hand_region_geoms']
    environment = ctx['environment']; static_geoms = ctx['static_geoms']
    hand_tracks = ctx['hand_tracks']; object_tracks = ctx['object_tracks']
    target = ctx['target']; target7 = ctx['target7']; state_spec = ctx['state_spec']
    state = ctx['state']; qref = ctx['qref']
    reference_witnesses = ctx['reference_witnesses']; reference_contact_pairs = ctx['reference_contact_pairs']
    reference_gap = ctx['reference_gap']; extreme_by_pair = ctx['extreme_by_pair']
    penetration_peak = ctx['penetration_peak']; static_limits = ctx['static_limits']
    warmup_limits = ctx['warmup_limits']; record_penetration = ctx['record_penetration']

    # Contact geometry publication is disabled (contact_geometry=[]), so skip
    # building the CUDA surface registry and accumulating unused witness maps.
    axial_bounds = {}
    axial_samples = {}
    for name in entities:
        if name not in phase_interaction_contract['entities']:
            continue
        vertices = semantic_vertices[name]
        _, _, axes = np.linalg.svd(vertices - vertices.mean(0), full_matrices=False)
        axis = axes[0]
        if axis[np.abs(axis).argmax()] < 0:
            axis = -axis
        along = vertices @ axis
        axial_bounds[name] = axis, along.min(), along.max()
    classification = policy['classification']
    evidence = PreviewActuation(m, geom_entity, geom_hand, free_objects, classification['contact_force_n'], near_band)
    actuated = np.zeros(n, dtype=bool)
    actual_gap = np.full_like(reference_gap, np.inf)
    measured_samples = 0
    hand_tracking = {'joint_error_peak_rad': 0., 'wrist_error_peak_m': 0.,
                     'joint_error_limit_rad': cfg['hand_joint_error_limit_rad'],
                     'wrist_error_limit_m': cfg['hand_root_error_limit_m'],
                     'dynamic_env_contacts': []}
    # Map each hand & region to its joint column indices in binding.qadr for coincident lag attribution.
    qadr_to_jname = {}
    for jid in range(int(m.njnt)):
        qadr_to_jname[int(m.jnt_qposadr[jid])] = (m.joint(jid).name or '').lower()
    hand_region_qcols = {}
    for hi, h_name in enumerate(hands):
        h_pref = f'{h_name.lower()}_'
        for ri, r_name in enumerate(REGIONS):
            cols = [
                col for col, q_a in enumerate(binding.qadr)
                if qadr_to_jname.get(int(q_a), '').startswith(h_pref)
                and (f'_{r_name}_' in qadr_to_jname.get(int(q_a), '') or qadr_to_jname.get(int(q_a), '').endswith(f'_{r_name}') or r_name in qadr_to_jname.get(int(q_a), ''))
            ]
            hand_region_qcols[(hi, r_name)] = cols
    dynamic_env_acc = {}
    tracking_bounds = resolve_preview_tracking_bounds(cfg, k)
    stat_pos_limit = tracking_bounds['stat_pos_limit']
    stat_rot_limit = tracking_bounds['stat_rot_limit']
    transient_margin_ratio = tracking_bounds['transient_margin_ratio']
    transient_max_contiguous_s = tracking_bounds['transient_max_contiguous_s']
    transient_max_fraction = tracking_bounds['transient_max_fraction']
    transient_max_steps_allowed = tracking_bounds['transient_max_steps_allowed']
    excursion_streak = np.zeros(n, dtype=np.int64)
    excursion_max_streak = np.zeros(n, dtype=np.int64)
    excursion_steps = np.zeros(n, dtype=np.int64)
    excursion_peak_ratio = np.zeros(n, dtype=np.float64)
    recorded_qpos = np.zeros((k, m.nq), dtype=np.float64)
    recorded_qvel = np.zeros((k, m.nv), dtype=np.float64)
    recorded_qacc_warmstart = np.zeros((k, m.nv), dtype=np.float64)
    recorded_act = np.zeros((k, m.na), dtype=np.float64) if m.na > 0 else None
    recorded_excursion_streak = np.zeros((k, n), dtype=np.int64)
    recorded_excursion_steps = np.zeros((k, n), dtype=np.int64)
    recorded_states = 0
    object_tracking = {name: dict(position_error_peak_m=0., rotation_error_peak_rad=0.,
                        position_error_limit_m=cfg['position_error_limit_m'],
                        rotation_error_limit_rad=cfg['rotation_error_limit_rad'],
                        stationary_position_error_limit_m=stat_pos_limit,
                        stationary_rotation_error_limit_rad=stat_rot_limit) for name in entities}

    def review():
        phase_indices = [entities.index(name) for name in phase_interaction_contract['entities']]
        grace_s = float(policy['evaluation']['contact_transition_grace_s'])
        force_thr = float(policy['evaluation']['contact_force_n'])
        phase = rehearsal_report(phase_interaction_contract, hands, list(phase_interaction_contract['entities']),
                                 capture, {**values,
                                     'region_force': values['region_force'][:, :, phase_indices],
                                     'region_signed_gap': values['region_signed_gap'][:, :, phase_indices],
                                     'region_object_normal': values['region_object_normal'][:, :, phase_indices],
                                     'region_normal_valid': values['region_normal_valid'][:, :, phase_indices]},
                                 grace=grace_s,
                                 threshold=force_thr, observed_samples=measured_samples)

        def _max_false_run_s(active_bool):
            if len(active_bool) == 0:
                return None
            best = cur = 0
            for flag in active_bool:
                if flag:
                    cur = 0
                else:
                    cur += 1
                    if cur > best:
                        best = cur
            return round(float(best * dt), 4)

        measured_mask = np.arange(len(times)) < measured_samples
        load_vs_touch_summary = []
        for name, rows in phase['entities'].items():
            oi = entities.index(name)
            span_cursors = {}
            for sp in interaction_spans(phase_interaction_contract['entities'][name]):
                span_cursors.setdefault(sp['phase_indices'][0], []).append(sp)
            for phase_idx, phase_row in enumerate(rows):
                sp_list = span_cursors.get(phase_idx, ())
                for h_ord, hand_row in enumerate(phase_row['hands']):
                    lo, hi_t = hand_row['reference_times_s']
                    for region, force_report in hand_row['region_force'].items():
                        samples = axial_samples.get((name, hand_row['hand'], region), [])
                        interval = [(u, v) for time, u, v in samples if lo <= time <= hi_t]
                        if interval:
                            ends = np.asarray(interval)
                            force_report['axis_end_clearances_m'] = dict(
                                minimum=ends.min(axis=0).tolist(), median=np.median(ends, axis=0).tolist())
                    # Separate geometric touch proximity from true positive normal load (without altering phase_interactions.py).
                    side = hand_row['hand']
                    hi_idx = hands.index(side)
                    matched_span = sp_list[h_ord] if h_ord < len(sp_list) else None
                    if matched_span is not None:
                        core = span_core(matched_span, times, grace_s)
                    else:
                        core = (times >= float(lo) + grace_s - 1e-6) & (times <= float(hi_t) - grace_s + 1e-6)
                        if not np.any(core):
                            core = (times >= float(lo) - 1e-6) & (times <= float(hi_t) + 1e-6)
                    total_core_count = int(np.sum(core))
                    obs_core = measured_mask[core]
                    obs_core_count = int(np.sum(obs_core))
                    obs_core_s = round(float(obs_core_count * dt), 4)
                    total_core_s = round(float(total_core_count * dt), 4)
                    obs_reg_vals = values['region_force'][core, hi_idx, oi][obs_core]
                    for ri, rname in enumerate(REGIONS):
                        fr_rep = hand_row['region_force'].get(rname)
                        if not isinstance(fr_rep, dict):
                            continue
                        if obs_core_count == 0:
                            fr_rep['max_continuous_unloaded_s'] = None
                            fr_rep['median_positive_force_n'] = None
                            fr_rep['touched_but_unloaded'] = False
                            fr_rep['unobserved_core'] = True
                            continue
                        loaded_mask = obs_reg_vals[:, ri] >= force_thr
                        pos_vals = obs_reg_vals[loaded_mask, ri]
                        fr_rep['max_continuous_unloaded_s'] = _max_false_run_s(loaded_mask)
                        fr_rep['median_positive_force_n'] = round(float(np.median(pos_vals)), 3) if len(pos_vals) else 0.0
                        t_cov = float(fr_rep.get('touch_coverage') or 0.0)
                        pf_cov = float(fr_rep.get('positive_force_coverage') or 0.0)
                        fr_rep['touched_but_unloaded'] = bool(t_cov >= 0.25 and pf_cov < 0.25)
                    lgs = hand_row.get('load_groups') or ()
                    for lg in lgs:
                        if obs_core_count == 0:
                            lg['max_continuous_unloaded_s'] = None
                            lg['peak_n'] = None
                            lg['median_positive_force_n'] = None
                            continue
                        g_cols = [REGIONS.index(r) for r in (lg.get('regions') or ()) if r in REGIONS]
                        g_sum = obs_reg_vals[:, g_cols].sum(axis=1) if g_cols else np.zeros(len(obs_reg_vals), dtype=float)
                        g_loaded = g_sum >= force_thr
                        g_pos = g_sum[g_loaded]
                        lg['max_continuous_unloaded_s'] = _max_false_run_s(g_loaded)
                        lg['peak_n'] = round(float(g_sum.max()), 3) if len(g_sum) else 0.0
                        lg['median_positive_force_n'] = round(float(np.median(g_pos)), 3) if len(g_pos) else 0.0
                    declared_regs = [r for lg in lgs for r in (lg.get('regions') or ())]
                    touched_unloaded = [
                        r for r in declared_regs
                        if isinstance(hand_row['region_force'].get(r), dict)
                        and hand_row['region_force'][r].get('touched_but_unloaded')
                    ]
                    pos_unloaded = [
                        r for r in declared_regs
                        if obs_core_count > 0
                        and isinstance(hand_row['region_force'].get(r), dict)
                        and float(hand_row['region_force'][r].get('positive_force_coverage') or 0.0) < 0.25
                    ]
                    group_pf_cov = [lg.get('positive_force_coverage') for lg in lgs]
                    group_max_unload = [lg.get('max_continuous_unloaded_s') for lg in lgs]
                    discrepancy = bool(
                        obs_core_count > 0
                        and (
                            touched_unloaded
                            or any(
                                float(lg.get('touch_coverage') or 0.0) >= 0.5
                                and float(lg.get('positive_force_coverage') or 0.0) < 0.5
                                for lg in lgs
                            )
                        )
                    )
                    hand_row['measurement_scope'] = 'privileged_rehearsal'
                    hand_row['observed_core_s'] = obs_core_s
                    hand_row['total_core_s'] = total_core_s
                    hand_row['touched_but_unloaded_regions'] = touched_unloaded
                    hand_row['positive_force_unloaded_regions'] = pos_unloaded
                    hand_row['group_positive_force_coverage'] = group_pf_cov
                    hand_row['group_max_continuous_unloaded_s'] = group_max_unload
                    hand_row['force_vs_touch_discrepancy'] = discrepancy
                    load_vs_touch_summary.append(dict(
                        entity=name,
                        hand=side,
                        role=hand_row.get('role'),
                        measurement_scope='privileged_rehearsal',
                        observed_core_s=obs_core_s,
                        total_core_s=total_core_s,
                        reference_times_s=[round(float(lo), 4), round(float(hi_t), 4)],
                        group_touch_coverage=[round(float(lg.get('touch_coverage') or 0.0), 3) for lg in lgs],
                        group_positive_force_coverage=[round(float(lg.get('positive_force_coverage') or 0.0), 3) for lg in lgs],
                        group_max_continuous_unloaded_s=group_max_unload,
                        declared_region_touch_vs_force={
                            r: dict(
                                touch=round(float(hand_row['region_force'][r].get('touch_coverage') or 0.0), 3),
                                force=round(float(hand_row['region_force'][r].get('positive_force_coverage') or 0.0), 3),
                                max_unload_s=hand_row['region_force'][r].get('max_continuous_unloaded_s'),
                            )
                            for r in declared_regs
                            if isinstance(hand_row['region_force'].get(r), dict)
                        },
                        touched_but_unloaded_regions=touched_unloaded,
                        force_vs_touch_discrepancy=discrepancy,
                    ))
        priv_assist_summary = {}
        if measured_samples > 0:
            grav_v = np.asarray(m.opt.gravity, dtype=float)
            grav_mag = float(np.linalg.norm(grav_v))
            g_acc = grav_mag if grav_mag > 1e-6 else 9.81
            for oi, ent_name in enumerate(entities):
                if not free[oi]:
                    continue
                obj_info = binding.objects[oi]
                ent_w = max(1e-3, sum(float(m.body_mass[b]) for b in obj_info['body_ids']) * g_acc)
                af_mag = np.linalg.norm(values['assistance_force'][:measured_samples, oi], axis=-1)
                at_mag = np.linalg.norm(values['assistance_torque'][:measured_samples, oi], axis=-1)
                pf_idx = int(np.argmax(af_mag))
                pt_idx = int(np.argmax(at_mag))
                peak_f = float(af_mag[pf_idx])
                peak_t = float(at_mag[pt_idx])
                phase_rows = []
                for ph in phase_interaction_contract['entities'].get(ent_name, ()):
                    t_lo, t_hi = float(ph['reference_times_s'][0]), float(ph['reference_times_s'][1])
                    pmask = (times[:measured_samples] >= t_lo - 1e-6) & (times[:measured_samples] <= t_hi + 1e-6)
                    if not np.any(pmask):
                        continue
                    p_af = af_mag[pmask]
                    p_at = at_mag[pmask]
                    p_peak_f = float(np.max(p_af))
                    phase_rows.append(dict(
                        reference_times_s=[round(t_lo, 4), round(t_hi, 4)],
                        hands=sorted({row.get('hand') for row in (ph.get('hand_interactions') or ()) if row.get('hand')}),
                        support_entities=list(ph.get('support_entities') or ()),
                        stationary=bool(ph.get('stationary')),
                        peak_force_n=round(p_peak_f, 3),
                        p90_force_n=round(float(np.percentile(p_af, 90)), 3),
                        peak_force_weight_ratio=round(p_peak_f / ent_w, 2),
                        peak_torque_nm=round(float(np.max(p_at)), 4),
                    ))
                priv_assist_summary[ent_name] = dict(
                    entity_weight_n=round(ent_w, 3),
                    peak_force_n=round(peak_f, 3),
                    peak_force_time_s=round(float(times[pf_idx]), 4),
                    p90_force_n=round(float(np.percentile(af_mag, 90)), 3),
                    peak_force_weight_ratio=round(peak_f / ent_w, 2),
                    peak_torque_nm=round(peak_t, 4),
                    peak_torque_time_s=round(float(times[pt_idx]), 4),
                    p90_torque_nm=round(float(np.percentile(at_mag, 90)), 4),
                    active_samples=int(np.sum(values['actuated'][:measured_samples, oi])),
                    phases=phase_rows,
                )
        env_rows = []
        for (hi, r_name, g_name, e_name), acc in dynamic_env_acc.items():
            f_arr = np.asarray(acc['forces'], dtype=float)
            pos = f_arr[f_arr > 0.05]
            peak_f = float(f_arr.max(initial=0.0))
            if peak_f < 1.0:
                continue
            env_rows.append(dict(
                hand=hands[hi],
                region=r_name,
                geom=g_name,
                env_entity=e_name,
                peak_force_n=round(peak_f, 3),
                median_force_n=round(float(np.median(pos)), 3) if len(pos) else 0.0,
                active_duration_s=round(float(len(pos) * dt), 4),
                time_range_s=[round(float(min(acc['times'])), 4), round(float(max(acc['times'])), 4)],
                min_signed_gap_mm=round(float(acc['min_dist']) * 1000.0, 2),
                coincident_wrist_err_mm=round(float(max(acc['wrist_errs'])) * 1000.0, 2),
                coincident_region_joint_err_deg=round(math.degrees(float(max(acc['reg_q_errs']))), 2),
            ))
        env_rows.sort(key=lambda r: -r['peak_force_n'])
        hand_tracking['dynamic_env_contacts'] = env_rows[:8]
        failures = [*extreme_by_pair.values(), *phase['failures'], *liftoff_failures, *supported_contact_failures, *release_stability_failures]
        if tracking_failure is not None:
            failures.append(tracking_failure)
        passed = phase['passed'] and not failures

        skipped_transition_counts, skipped_by_kind = _summarize_skipped_transitions(skipped_transitions)

        def _summarize_probe_cov(specs, reports, kind):
            expected = len(specs)
            measured_reh = sum(1 for r in reports if r.get('coverage_status') == 'measured_rehearsal')
            measured_early = sum(1 for r in reports if r.get('coverage_status') == 'measured_rehearsal_after_early_stop')
            fallback = sum(1 for r in reports if r.get('coverage_status') == 'diagnostic_fallback')
            untested = max(0, expected - len(reports))
            return dict(
                expected=expected,
                measured_rehearsal=measured_reh,
                measured_rehearsal_after_early_stop=measured_early,
                diagnostic_fallback=fallback,
                untested=untested,
                skipped=int(skipped_by_kind.get(kind, 0)),
                failed_or_flagged=sum(1 for r in reports if not bool(r.get('passed', True))),
            )

        probe_coverage = dict(
            stopped_early=bool(measured_samples < k),
            measured_native_samples=int(measured_samples),
            total_native_samples=int(k),
            measured_until_reference_s=round(float(times[measured_samples - 1]), 4) if measured_samples > 0 else 0.0,
            full_episode_reference_s=round(float(times[-1]), 4) if k > 0 else 0.0,
            liftoff=_summarize_probe_cov(liftoff_specs, liftoff_reports, 'liftoff'),
            supported_contact=_summarize_probe_cov(supported_contact_specs, supported_contact_reports, 'supported_contact'),
            release_stability=_summarize_probe_cov(release_stability_specs, release_stability_reports, 'release_stability'),
            skipped_transitions=skipped_transitions,
            skipped_transition_counts=skipped_transition_counts,
            total_skipped_transitions=int(len(skipped_transitions)),
            unaided_rollout_evaluated=bool(unaided_rollout_diag),
        )
        if probe_diag_error is not None:
            probe_coverage['diagnostic_fallback_error'] = probe_diag_error

        result = dict(passed=passed, phase_interactions=phase, failures=failures,
                      load_vs_touch_summary=load_vs_touch_summary,
                      probe_coverage=probe_coverage,
                      liftoff_feasibility=liftoff_reports,
                      supported_contact_feasibility=supported_contact_reports,
                      release_stability_feasibility=release_stability_reports,
                      privileged_assistance_summary=priv_assist_summary,
                      unaided_rollout_diagnostic=unaided_rollout_diag,
                      hand_tracking=hand_tracking, object_tracking=object_tracking, measured_native_samples=measured_samples,
                      max_penetration_m=max(penetration_peak.values()), penetration_by_stage_m=penetration_peak,
                      penetration_limits_m=static_limits, warmup_penetration_limits_m=warmup_limits)
        warmup_extremes = [row for row in extreme_by_pair.values() if row.get('stage') == 'warmup']
        if not passed and measured_samples > 0 and (tracking_failure is not None or warmup_extremes):
            free_entities = [name for name, is_free in zip(entities, free) if is_free]
            free_set = set(free_entities)
            if tracking_failure is not None:
                raw_fail_ti = int(tracking_failure['native_step'])
                tf_entity = tracking_failure.get('entity')
                focus_entities = [tf_entity] if tf_entity in entities else []
            else:
                worst_warmup = min(warmup_extremes, key=lambda r: (r['reference_time_s'], r['signed_gap_m']))
                raw_fail_ti = int(np.argmin(np.abs(times[:measured_samples] - worst_warmup['reference_time_s'])))
                focus_entities = [e for e in worst_warmup.get('entities', ()) if e in free_set]
                if not focus_entities:
                    focus_entities = [e for e in worst_warmup.get('entities', ()) if e in entities]
            if not focus_entities:
                focus_entities = free_entities[:2] if free_entities else entities[:2]
            focus_entities = list(dict.fromkeys(focus_entities))[:2]
            fail_ti = max(0, min(raw_fail_ti, measured_samples - 1))
            lookback_steps = int(round(0.25 / dt)) if dt > 0 else 0
            start_ti = max(0, fail_ti - lookback_steps)
            if fail_ti - start_ti + 1 <= 9:
                sample_indices = list(range(start_ti, fail_ti + 1))
            else:
                sample_indices = [int(round(x)) for x in np.linspace(start_ti, fail_ti, 9)]
                sample_indices[0] = start_ti
                sample_indices[-1] = fail_ti
                sample_indices = list(dict.fromkeys(sample_indices))
            timeline = []
            for sample_ti in sample_indices:
                frame = int(source['source_frame'][int(np.abs(source_t - times[sample_ti]).argmin())])
                for ent_name in focus_entities:
                    oi = entities.index(ent_name)
                    ci = names.index(ent_name)
                    min_gap = float(static_min_gap_m[sample_ti, oi])
                    timeline.append(dict(
                        native_step=int(sample_ti),
                        reference_time_s=round(float(times[sample_ti]), 5),
                        source_frame=frame,
                        entity=ent_name,
                        pos_err_mm=round(float(values['object_tracking_error'][sample_ti, oi, 0]) * 1000.0, 3),
                        rot_err_rad=round(float(values['object_tracking_error'][sample_ti, oi, 1]), 4),
                        actuated=bool(values['actuated'][sample_ti, oi]),
                        stationary=bool(stationary[sample_ti, oi]),
                        hand_load_n={hands[hi]: round(float(values['hand_force'][sample_ti, hi, oi]), 3) for hi in range(h)},
                        static_support_n=round(float(static_support_load_n[sample_ti, oi]), 3),
                        static_min_gap_mm=round(min_gap * 1000.0, 3) if np.isfinite(min_gap) else None,
                        static_worst_geom=static_worst_geom[sample_ti][oi],
                        assist_force_n=round(float(np.linalg.norm(values['assistance_force'][sample_ti, oi])), 3),
                        assist_torque_nm=round(float(np.linalg.norm(values['assistance_torque'][sample_ti, oi])), 4),
                        lin_speed_m_s=round(float(np.linalg.norm(values['linear_velocity_world'][sample_ti, ci])), 4),
                        ang_speed_rad_s=round(float(np.linalg.norm(values['angular_velocity_world'][sample_ti, ci])), 4),
                    ))
            if timeline:
                result['failure_causal_timeline'] = timeline
        return result

    target_v, target_w = velocity(target7, times)
    values=dict(reference_time_s=times,native_time_s=actual_t,reference_body_pose=target7,
        actual_body_pose=np.zeros((k,c,7)),linear_velocity_world=np.zeros((k,c,3)),angular_velocity_world=np.zeros((k,c,3)),
        actual_wrist_root_pose=np.zeros((k,h,7)),
        pair_force=np.zeros((k,c,c)),hand_force=np.zeros((k,h,n)),region_force=np.zeros((k,h,n,6)),
        region_signed_gap=np.full((k,h,n,len(REGIONS)),np.inf),
        region_object_normal=np.zeros((k,h,n,len(REGIONS),3)),
        region_normal_valid=np.zeros((k,h,n,len(REGIONS)),dtype=bool),
        actuation_hand_force=np.zeros((k,h,n)),
        geometry_contact_band=np.zeros((k,h,n),bool),
        contact_band_hand_force=np.zeros((k,h,n)),contact_band_region_force=np.zeros((k,h,n,len(REGIONS))),
        declared_interaction=declared,near_region_weight=np.zeros((k,h,n,len(REGIONS))),
        near_surface_weight=np.zeros((k,n,c)),
        target_normal_local=np.zeros((k,n,c,3)),target_normal_weight=np.zeros((k,n,c)),
        assistance_force=np.zeros((k,n,3)),assistance_torque=np.zeros((k,n,3)),
        object_tracking_error=np.zeros((k,n,2)),q_actual=np.zeros((k,j)),actuated=np.zeros((k,n),dtype=bool))
    static_support_load_n = np.zeros((k, n), dtype=np.float64)
    static_min_gap_m = np.full((k, n), np.inf, dtype=np.float64)
    static_worst_geom = [[None] * n for _ in range(k)]
    scalar=np.zeros(6);jacp=np.zeros((3,m.nv));jacr=np.zeros((3,m.nv))
    reference_still=(np.linalg.norm(target_v[:,object_slots],axis=-1)<=classification['rest_linear_speed_m_s']) & (
        np.linalg.norm(target_w[:,object_slots],axis=-1)<=classification['rest_angular_speed_rad_s'])
    values['reference_still']=reference_still
    free=np.array([obj['free_id'] is not None for obj in binding.objects],dtype=bool)
    measured_direct=np.zeros(n,dtype=bool)
    interaction_surfaces=build_interaction_surfaces(m,names,environment,object_index,static_entities)
    inverse_mass = np.empty_like(jacr)
    position_kp = cfg['position_kp_n_m']
    rotation_kp = cfg['rotation_kp_nm_rad']
    tracking_failure = None
    probe_diag_error = None
    liftoff_reports = []
    liftoff_failures = []
    supported_contact_reports = []
    supported_contact_failures = []
    release_stability_reports = []
    release_stability_failures = []
    unaided_rollout_diag = {}
    sup_ramp_steps = max(1, int(round(0.08 / dt))) if dt > 0 else 1
    rel_snag_grace_steps = max(1, int(round(0.04 / dt))) if dt > 0 else 1
    qadr_to_dadr = {int(m.jnt_qposadr[jid]): int(m.jnt_dofadr[jid]) for jid in range(int(m.njnt))}
    binding_qvel_adr = np.asarray([qadr_to_dadr[int(qa)] for qa in binding.qadr], dtype=int) if len(binding.qadr) else np.zeros(0, dtype=int)
    liftoff_specs, supported_contact_specs, release_stability_specs, skipped_transitions = _build_unaided_probe_specs(
        entities, free, hands, phase_interaction_contract, environment, times, dt,
    )
    probe_static_names = set(static_geoms.keys()) | {entities[oi] for oi in range(n) if not free[oi]}
    unaided_obj_body_ids = collect_object_body_ids(
        m, [obj['body_id'] for oi, obj in enumerate(binding.objects) if free[oi] and obj['body_id'] > 0]
    )

    def _run_unaided_liftoff_probes(*, diagnostic_only=False):
        if not liftoff_specs:
            return
        grav = np.asarray(m.opt.gravity, dtype=float)
        grav_norm = float(np.linalg.norm(grav))
        up_vec = (-grav / grav_norm) if grav_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)
        enforce_gate = bool(cfg.get('enforce_unaided_liftoff_gate', True))
        err_limit_m = float(cfg.get('unaided_liftoff_position_error_limit_m', 0.060))
        dp = mujoco.MjData(m)
        probe_scalar = np.zeros(6)
        probe_ft = np.zeros(6)
        worst_post_snap = np.empty_like(state)
        for spec in liftoff_specs:
            if spec.get('_reported'):
                continue
            if not diagnostic_only:
                if spec['snap'] is None or measured_samples <= spec['i1']:
                    continue
                i0 = int(spec['snap_ti'])
                init_source = 'rehearsal_state'
                coverage_status = 'measured_rehearsal'
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                init_state_sha256 = restore_probe_state(
                    m, dp, snapshot=spec['snap'], state_spec=state_spec, time_s=float(actual_t[i0]),
                )
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                mujoco.mj_forward(m, dp)
            elif spec['snap'] is not None:
                i0 = int(spec['snap_ti'])
                init_source = 'rehearsal_state'
                coverage_status = 'measured_rehearsal_after_early_stop'
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                init_state_sha256 = restore_probe_state(
                    m, dp, snapshot=spec['snap'], state_spec=state_spec, time_s=float(actual_t[i0]),
                )
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                mujoco.mj_forward(m, dp)
            else:
                i0 = int(spec['i_p0'])
                init_source = 'reference_pose_fallback'
                coverage_status = 'diagnostic_fallback'
                init_state_sha256 = _set_reference_kinematic_state(
                    m, dp, base_state=state, state_spec=state_spec,
                    binding_hands=binding.hands, binding_objects=binding.objects,
                    hand_tracks=hand_tracks, object_tracks=object_tracks,
                    qref=qref, qadr=binding.qadr, qvel_adr=binding_qvel_adr, aids=binding.aids,
                    target_v=target_v, target_w=target_w, names=names, times=times, ti=i0,
                    object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
                )
            oi = spec['oi']
            ent = spec['entity']
            i_rel = int(spec['i_rel'])
            i1 = int(spec['i1'])
            obj_info = binding.objects[oi]
            ent_bid = obj_info['body_id']
            ent_mass = sum(float(m.body_mass[b]) for b in obj_info['body_ids'])
            ent_weight = max(1e-3, ent_mass * (grav_norm if grav_norm > 1e-6 else 9.81))
            ent_geoms = set(int(g) for g in environment[ent])
            rem_geoms = spec['rem_geoms']
            ent_track = object_tracks[ent]
            geom_to_source = _build_probe_geom_to_source(
                m, hands=hands, geom_hand=geom_hand, geom_region=geom_region,
                environment=environment, static_names=probe_static_names,
                support_names=spec['removed_supports'], target_entity=ent,
            )

            p0_ref = ent_track.at_index(i0)[:3, 3]
            p0_act = body_pose(dp, ent_bid)[:3, 3].copy()
            pre_sf_max = 0.0
            post_sf_max = 0.0
            err_at_rel = 0.0
            end_err = 0.0
            actual_lift_m = 0.0
            ref_lift_m = 0.0
            end_gap_m = None
            pre_lift_max_rot = 0.0
            post_lift_max_rot = 0.0
            max_rot_err = 0.0
            end_rot_err = 0.0
            max_tilt_err = 0.0
            pre_lift_max_tilt = 0.0
            post_lift_max_tilt = 0.0
            max_yaw_err = 0.0
            has_pre_lift_rot = False
            has_post_lift_rot = False
            grasp_groups = spec.get('grasp_load_groups') or ()
            group_peak_force = {}
            simultaneous_load_steps = 0
            post_release_eval_steps = 0
            contact_wrench_at_liftoff = None
            worst_post_pti = None
            worst_post_score = -1.0
            worst_post_meta = None
            worst_post_qacc = None
            last_valid_pti = None
            dp_at_last_valid = False
            probe_health_status = 'ok'
            probe_warnings = {}
            probe_failed_step = None
            probe_valid_prefix = 0
            stripped_peak_n = 0.0

            for pti in range(i0, i1 + 1):
                for hi, hand in enumerate(binding.hands):
                    hpose = hand_tracks[hi].at_index(pti)
                    dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                    dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
                dp.ctrl[binding.aids] = qref[pti]
                st_info = strip_object_external_forces(m, dp, unaided_obj_body_ids)
                stripped_peak_n = max(stripped_peak_n, st_info['max_stripped_force_n'])
                w_fwd = snapshot_warnings(dp)
                mujoco.mj_forward(m, dp)
                fwd_health = check_step_health(m, dp, w_fwd, float(actual_t[pti]))
                if not fwd_health['ok']:
                    for wk, wv in fwd_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    probe_health_status = fwd_health['status']
                    probe_failed_step = int(pti)
                    break
                last_valid_pti = pti
                dp_at_last_valid = True
                sf = 0.0
                step_reg_force = {}
                p_ncon = int(dp.ncon)
                if p_ncon:
                    p_efc = dp.contact.efc_address[:p_ncon]
                    p_g1 = dp.contact.geom1[:p_ncon]
                    p_g2 = dp.contact.geom2[:p_ncon]
                    for c_idx in range(p_ncon):
                        if p_efc[c_idx] < 0:
                            continue
                        g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                        if (g1 in ent_geoms and g2 in rem_geoms) or (g2 in ent_geoms and g1 in rem_geoms):
                            mujoco.mj_contactForce(m, dp, c_idx, probe_scalar)
                            sf += max(0.0, float(probe_scalar[0]))
                        elif grasp_groups and pti >= i_rel:
                            other = g2 if g1 in ent_geoms else (g1 if g2 in ent_geoms else -1)
                            if other >= 0:
                                h_idx = int(geom_hand[other])
                                r_idx = int(geom_region[other])
                                if h_idx >= 0 and 0 <= r_idx < len(REGIONS):
                                    mujoco.mj_contactForce(m, dp, c_idx, probe_scalar)
                                    fn = max(0.0, float(probe_scalar[0]))
                                    if fn > 0.0:
                                        rk = (h_idx, REGIONS[r_idx])
                                        step_reg_force[rk] = step_reg_force.get(rk, 0.0) + fn
                if pti >= i_rel:
                    post_release_eval_steps += 1
                    if grasp_groups:
                        all_groups_loaded = True
                        for gg in grasp_groups:
                            h_idx = gg['hand_idx']
                            for g_idx, regs in enumerate(gg['load_groups']):
                                g_fn = sum(step_reg_force.get((h_idx, rname), 0.0) for rname in regs)
                                gk = (h_idx, g_idx)
                                if g_fn > group_peak_force.get(gk, 0.0):
                                    group_peak_force[gk] = g_fn
                                if g_fn < 0.05:
                                    all_groups_loaded = False
                        if all_groups_loaded:
                            simultaneous_load_steps += 1
                if pti < i_rel:
                    pre_sf_max = max(pre_sf_max, sf)
                else:
                    post_sf_max = max(post_sf_max, sf)
                ref_pose = ent_track.at_index(pti)
                act_pose = body_pose(dp, ent_bid)
                p_ref = ref_pose[:3, 3]
                p_act = act_pose[:3, 3]
                perr = float(np.linalg.norm(p_act - p_ref))
                rerr, terr, yerr = decompose_rotation_error_tilt_yaw(ref_pose[:3, :3], act_pose[:3, :3], up_vec)
                max_rot_err = max(max_rot_err, rerr)
                end_rot_err = rerr
                max_tilt_err = max(max_tilt_err, terr)
                max_yaw_err = max(max_yaw_err, yerr)
                if pti <= i_rel:
                    has_pre_lift_rot = True
                    pre_lift_max_rot = max(pre_lift_max_rot, rerr)
                    pre_lift_max_tilt = max(pre_lift_max_tilt, terr)
                else:
                    has_post_lift_rot = True
                    post_lift_max_rot = max(post_lift_max_rot, rerr)
                    post_lift_max_tilt = max(post_lift_max_tilt, terr)
                    post_score = max(perr / max(err_limit_m, 1e-6), rerr / 0.35)
                    if post_score > worst_post_score:
                        worst_post_score = post_score
                        worst_post_pti = pti
                        worst_post_meta = dict(
                            native_step=int(pti),
                            reference_time_s=round(float(times[pti]), 4),
                            pos_error_m=round(perr, 4),
                            rot_error_rad=round(rerr, 4),
                            tilt_error_rad=round(terr, 4),
                            yaw_error_rad=round(yerr, 4),
                        )
                        mujoco.mj_getState(m, dp, worst_post_snap, state_spec)
                        worst_post_qacc = dp.qacc_warmstart.copy()
                end_err = perr
                actual_lift_m = float(np.dot(p_act - p0_act, up_vec))
                ref_lift_m = float(np.dot(p_ref - p0_ref, up_vec))
                if pti == i_rel:
                    err_at_rel = perr
                    contact_wrench_at_liftoff = _summarize_contact_wrench(
                        m, dp,
                        entity_body_ids=obj_info['body_ids'],
                        entity_root_body_id=ent_bid,
                        geom_to_source=geom_to_source,
                        up_vec=up_vec,
                        ent_weight=ent_weight,
                        extra=dict(
                            native_step=int(i_rel),
                            reference_time_s=round(float(times[i_rel]), 4),
                        ),
                    )
                if pti == i1:
                    best_gap = np.inf
                    for ga in ent_geoms:
                        for gb in rem_geoms:
                            dist = float(mujoco.mj_geomDistance(m, dp, ga, gb, 0.2, probe_ft))
                            if dist < best_gap:
                                best_gap = dist
                    end_gap_m = float(best_gap) if np.isfinite(best_gap) else None
                if pti < i1:
                    dp_at_last_valid = False
                    w_step = snapshot_warnings(dp)
                    mujoco.mj_step(m, dp)
                    step_health = check_step_health(m, dp, w_step, float(actual_t[pti + 1]))
                    if not step_health['ok']:
                        for wk, wv in step_health['warnings_triggered'].items():
                            probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                        probe_health_status = step_health['status']
                        probe_failed_step = int(pti + 1)
                        break
                    probe_valid_prefix += 1

            contact_wrench_at_post_lift_worst = None
            if worst_post_pti is not None:
                if not (worst_post_pti == last_valid_pti and dp_at_last_valid):
                    restore_probe_state(
                        m, dp,
                        snapshot=worst_post_snap,
                        state_spec=state_spec,
                        qacc_warmstart=worst_post_qacc,
                        time_s=float(actual_t[worst_post_pti]),
                    )
                    for hi, hand in enumerate(binding.hands):
                        hpose = hand_tracks[hi].at_index(worst_post_pti)
                        dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                        dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(worst_post_pti)
                    dp.ctrl[binding.aids] = qref[worst_post_pti]
                    strip_object_external_forces(m, dp, unaided_obj_body_ids)
                    mujoco.mj_forward(m, dp)
                contact_wrench_at_post_lift_worst = _summarize_contact_wrench(
                    m, dp,
                    entity_body_ids=obj_info['body_ids'],
                    entity_root_body_id=ent_bid,
                    geom_to_source=geom_to_source,
                    up_vec=up_vec,
                    ent_weight=ent_weight,
                    extra=worst_post_meta,
                )

            missing_load_groups = []
            for gg in grasp_groups:
                h_idx = gg['hand_idx']
                for g_idx, regs in enumerate(gg['load_groups']):
                    peak_n = float(group_peak_force.get((h_idx, g_idx), 0.0))
                    if peak_n < 0.05:
                        missing_load_groups.append(dict(
                            hand=gg['hand'],
                            group_index=g_idx,
                            regions=list(regs),
                            peak_force_n=round(peak_n, 4),
                        ))
            total_declared_groups = sum(len(gg['load_groups']) for gg in grasp_groups)
            simultaneous_load_frac = (
                round(float(simultaneous_load_steps / post_release_eval_steps), 4)
                if (total_declared_groups > 0 and post_release_eval_steps > 0)
                else None
            )
            all_declared_load_groups_zero = bool(
                total_declared_groups > 0 and len(missing_load_groups) == total_declared_groups
            )
            no_support_separation = bool(
                actual_lift_m <= 0.002 and (end_gap_m is None or end_gap_m <= 0.002)
            )
            zero_load_no_separation = bool(
                all_declared_load_groups_zero and no_support_separation and ref_lift_m > 0.002
            )
            priv_end = min(i1 + 1, measured_samples)
            if priv_end > i_rel:
                priv_af = values['assistance_force'][i_rel:priv_end, oi]
                priv_up_excess_n = round(float(np.max(priv_af @ up_vec - ent_weight)), 3) if len(priv_af) else 0.0
            else:
                priv_up_excess_n = None
            no_lift_err_thr = min(0.75 * err_limit_m, max(0.020, 0.75 * ref_lift_m))
            no_lift_unseparated = bool(
                ref_lift_m >= 0.012
                and no_support_separation
                and (
                    end_err > no_lift_err_thr
                    or (simultaneous_load_frac is not None and simultaneous_load_frac < 0.25)
                )
            )
            missed_lift = bool(
                end_err > err_limit_m
                or no_lift_unseparated
                or zero_load_no_separation
                or probe_health_status != 'ok'
            )
            passed_probe = (not enforce_gate) or (not missed_lift)
            blocks_publish = (not diagnostic_only) and enforce_gate
            rel_frame = int(source['source_frame'][int(np.argmin(np.abs(source_t - times[i_rel])))])
            row = dict(
                entity=ent,
                removed_supports=spec['removed_supports'],
                source_frame=rel_frame,
                probe_start_s=round(float(times[i0]), 4),
                release_time_s=round(float(times[i_rel]), 4),
                probe_end_s=round(float(times[i1]), 4),
                init_source=init_source,
                coverage_status=coverage_status,
                report_only=bool(diagnostic_only),
                blocks_publish=bool(blocks_publish),
                unaided_release_pos_error_m=round(err_at_rel, 4),
                unaided_end_pos_error_m=round(end_err, 4),
                unaided_pos_error_limit_m=round(err_limit_m, 4),
                unaided_pre_lift_max_rot_error_rad=round(pre_lift_max_rot, 4) if has_pre_lift_rot else None,
                unaided_post_lift_max_rot_error_rad=round(post_lift_max_rot, 4) if has_post_lift_rot else None,
                unaided_max_rot_error_rad=round(max_rot_err, 4),
                unaided_end_rot_error_rad=round(end_rot_err, 4),
                unaided_max_tilt_error_rad=round(max_tilt_err, 4),
                unaided_pre_lift_max_tilt_error_rad=round(pre_lift_max_tilt, 4) if has_pre_lift_rot else None,
                unaided_post_lift_max_tilt_error_rad=round(post_lift_max_tilt, 4) if has_post_lift_rot else None,
                unaided_max_yaw_error_rad=round(max_yaw_err, 4),
                ref_lift_m=round(ref_lift_m, 4),
                unaided_actual_lift_m=round(actual_lift_m, 4),
                unaided_end_support_gap_m=round(end_gap_m, 4) if end_gap_m is not None else None,
                unaided_pre_support_load_n=round(pre_sf_max, 3),
                unaided_post_support_load_n=round(post_sf_max, 3),
                unaided_missing_load_groups=missing_load_groups,
                unaided_simultaneous_load_fraction=simultaneous_load_frac,
                unaided_simultaneous_load_steps=int(simultaneous_load_steps),
                unaided_post_release_eval_steps=int(post_release_eval_steps),
                all_declared_load_groups_zero=all_declared_load_groups_zero,
                zero_load_no_separation=zero_load_no_separation,
                contact_wrench_at_liftoff=contact_wrench_at_liftoff,
                contact_wrench_at_post_lift_worst=contact_wrench_at_post_lift_worst,
                entity_weight_n=round(ent_weight, 3),
                privileged_upward_assist_excess_n=priv_up_excess_n,
                probe_health_status=probe_health_status,
                warnings_triggered=probe_warnings,
                probe_failed_step=probe_failed_step,
                probe_valid_prefix_steps=int(probe_valid_prefix),
                stripped_force_peak_n=round(stripped_peak_n, 4) if math.isfinite(stripped_peak_n) else None,
                evidence_binding=make_evidence_binding(
                    model_sha256=binding.model_hash,
                    init_state_sha256=init_state_sha256,
                    init_source=init_source,
                    native_dt=dt,
                    native_step_range=[int(i0), int(i1)],
                    warnings_count=sum(probe_warnings.values()),
                    object_forces_stripped=True,
                ),
                passed=passed_probe,
            )
            spec['_reported'] = True
            liftoff_reports.append(row)
            if (not diagnostic_only) and (not passed_probe):
                liftoff_failures.append(dict(
                    reason='unaided_liftoff_infeasible',
                    stage='unaided_liftoff_probe',
                    entity=ent,
                    removed_supports=spec['removed_supports'],
                    source_frame=rel_frame,
                    reference_time_s=float(times[i_rel]),
                    unaided_end_pos_error_m=round(end_err, 4),
                    unaided_pos_error_limit_m=round(err_limit_m, 4),
                    unaided_release_pos_error_m=round(err_at_rel, 4),
                    ref_lift_m=round(ref_lift_m, 4),
                    unaided_actual_lift_m=round(actual_lift_m, 4),
                    unaided_pre_support_load_n=round(pre_sf_max, 3),
                    unaided_post_support_load_n=round(post_sf_max, 3),
                    unaided_missing_load_groups=missing_load_groups,
                    unaided_simultaneous_load_fraction=simultaneous_load_frac,
                    no_support_separation=no_support_separation,
                    zero_load_no_separation=zero_load_no_separation,
                    privileged_upward_assist_excess_n=priv_up_excess_n,
                    diagnosis=(
                        f'Without privileged assistance, authored hand command fails to lift {ent} off '
                        f'{spec["removed_supports"]} at t={float(times[i_rel]):.3f}s (frame {rel_frame}): '
                        f'unaided error={end_err*1000:.1f} mm (limit {err_limit_m*1000:.0f} mm), '
                        f'lift={actual_lift_m*1000:+.1f} mm vs ref {ref_lift_m*1000:+.1f} mm, '
                        f'simultaneous_load_fraction={simultaneous_load_frac}, '
                        f'no_support_separation={no_support_separation}, '
                        f'zero_load_no_separation={zero_load_no_separation}, '
                        f'post-release support load={post_sf_max:.2f} N ({post_sf_max/ent_weight:.1f}x weight). '
                        f'Inspect hand_tracking.dynamic_env_contacts for table/obstacle deflection, adjust opposing contact '
                        f'preload (target_gap_m ~ -0.0008..-0.0012 m), or return_to_stage("object_semantic") if the frozen '
                        f'lift-off trajectory pins {ent} to its support.'
                    ),
                ))

    def _run_unaided_supported_contact_probes(*, diagnostic_only=False):
        if not supported_contact_specs:
            return
        grav = np.asarray(m.opt.gravity, dtype=float)
        grav_norm = float(np.linalg.norm(grav))
        g_acc = grav_norm if grav_norm > 1e-6 else 9.81
        up_vec = (-grav / grav_norm) if grav_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)
        enforce_gate = bool(cfg.get('enforce_unaided_supported_contact_gate', False))
        min_contact_frac = float(cfg.get('unaided_supported_contact_min_fraction', 0.25))
        dp = mujoco.MjData(m)
        worst_rot_snap = np.empty_like(state)
        for spec in supported_contact_specs:
            if spec.get('_reported'):
                continue
            target_hidx = set(spec['hand_indices'])
            if not target_hidx:
                continue
            if not diagnostic_only:
                if spec['snap'] is None or measured_samples <= spec['i_end']:
                    continue
                i0 = int(spec['snap_ti'])
                init_source = 'rehearsal_state'
                coverage_status = 'measured_rehearsal'
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                init_state_sha256 = restore_probe_state(
                    m, dp, snapshot=spec['snap'], state_spec=state_spec, time_s=float(actual_t[i0]),
                )
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                mujoco.mj_forward(m, dp)
            elif spec['snap'] is not None:
                i0 = int(spec['snap_ti'])
                init_source = 'rehearsal_state'
                coverage_status = 'measured_rehearsal_after_early_stop'
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                init_state_sha256 = restore_probe_state(
                    m, dp, snapshot=spec['snap'], state_spec=state_spec, time_s=float(actual_t[i0]),
                )
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                mujoco.mj_forward(m, dp)
            else:
                i0 = int(spec['i_start_target'])
                init_source = 'reference_pose_fallback'
                coverage_status = 'diagnostic_fallback'
                init_state_sha256 = _set_reference_kinematic_state(
                    m, dp, base_state=state, state_spec=state_spec,
                    binding_hands=binding.hands, binding_objects=binding.objects,
                    hand_tracks=hand_tracks, object_tracks=object_tracks,
                    qref=qref, qadr=binding.qadr, qvel_adr=binding_qvel_adr, aids=binding.aids,
                    target_v=target_v, target_w=target_w, names=names, times=times, ti=i0,
                    object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
                )
            oi = spec['oi']
            ent = spec['entity']
            i_onset = int(spec['i_onset'])
            i1 = int(spec['i_end'])
            obj_info = binding.objects[oi]
            ent_bid = obj_info['body_id']
            ent_mass = sum(float(m.body_mass[b]) for b in obj_info['body_ids'])
            ent_weight = max(1e-3, ent_mass * g_acc)
            ent_geoms = set(int(g) for g in environment[ent])
            ent_track = object_tracks[ent]
            geom_to_source = _build_probe_geom_to_source(
                m, hands=hands, geom_hand=geom_hand, geom_region=geom_region,
                environment=environment, static_names=probe_static_names,
                support_names=spec['support_entities'], target_entity=ent,
            )

            # Start contact-retention check only after the hand has actually arrived in privileged rehearsal
            # (or after an 80 ms settle ramp), avoiding false rejects during slow empty-air approaches.
            first_priv_touch = None
            priv_scan_end = min(i1, measured_samples - 1)
            if priv_scan_end >= i_onset:
                for pti in range(i_onset, priv_scan_end + 1):
                    if any(
                        float(values['hand_force'][pti, hi, oi]) > 0.05
                        or bool(values['geometry_contact_band'][pti, hi, oi])
                        for hi in target_hidx
                    ):
                        first_priv_touch = pti
                        break
            i_eval_start = min(
                i1,
                max(i_onset + sup_ramp_steps, first_priv_touch if first_priv_touch is not None else i_onset + sup_ramp_steps),
            )

            t0_ref_pose = ent_track.at_index(i0)
            p0_ref = t0_ref_pose[:3, 3]
            r0_ref = t0_ref_pose[:3, :3]
            max_pos_err = 0.0
            end_pos_err = 0.0
            max_rot_err = 0.0
            max_tilt_err = 0.0
            max_yaw_err = 0.0
            ref_max_disp = 0.0
            ref_max_rot = 0.0
            eval_steps = 0
            touch_steps = 0
            digit_counts = {}
            worst_rot_pti = None
            worst_rot_rerr = -1.0
            worst_rot_meta = None
            worst_rot_qacc = None
            last_valid_pti = None
            dp_at_last_valid = False
            probe_health_status = 'ok'
            probe_warnings = {}
            probe_failed_step = None
            probe_valid_prefix = 0
            stripped_peak_n = 0.0

            for pti in range(i0, i1 + 1):
                for hi, hand in enumerate(binding.hands):
                    hpose = hand_tracks[hi].at_index(pti)
                    dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                    dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
                dp.ctrl[binding.aids] = qref[pti]
                st_info = strip_object_external_forces(m, dp, unaided_obj_body_ids)
                stripped_peak_n = max(stripped_peak_n, st_info['max_stripped_force_n'])
                w_fwd = snapshot_warnings(dp)
                mujoco.mj_forward(m, dp)
                fwd_health = check_step_health(m, dp, w_fwd, float(actual_t[pti]))
                if not fwd_health['ok']:
                    for wk, wv in fwd_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    probe_health_status = fwd_health['status']
                    probe_failed_step = int(pti)
                    break
                last_valid_pti = pti
                dp_at_last_valid = True

                ref_pose = ent_track.at_index(pti)
                act_pose = body_pose(dp, ent_bid)
                perr = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
                rerr, terr, yerr = decompose_rotation_error_tilt_yaw(ref_pose[:3, :3], act_pose[:3, :3], up_vec)
                rdisp = float(np.linalg.norm(ref_pose[:3, 3] - p0_ref))
                rrot = float(np.linalg.norm(Rotation.from_matrix(ref_pose[:3, :3] @ r0_ref.T).as_rotvec()))
                max_pos_err = max(max_pos_err, perr)
                max_rot_err = max(max_rot_err, rerr)
                max_tilt_err = max(max_tilt_err, terr)
                max_yaw_err = max(max_yaw_err, yerr)
                ref_max_disp = max(ref_max_disp, rdisp)
                ref_max_rot = max(ref_max_rot, rrot)
                end_pos_err = perr
                if rerr > worst_rot_rerr:
                    worst_rot_rerr = rerr
                    worst_rot_pti = pti
                    worst_rot_meta = dict(
                        native_step=int(pti),
                        reference_time_s=round(float(times[pti]), 4),
                        pos_error_m=round(perr, 4),
                        rot_error_rad=round(rerr, 4),
                        tilt_error_rad=round(terr, 4),
                        yaw_error_rad=round(yerr, 4),
                    )
                    mujoco.mj_getState(m, dp, worst_rot_snap, state_spec)
                    worst_rot_qacc = dp.qacc_warmstart.copy()

                if pti >= i_eval_start:
                    eval_steps += 1
                    saw_hand = False
                    seen_regions = set()
                    p_ncon = int(dp.ncon)
                    if p_ncon:
                        p_g1 = dp.contact.geom1[:p_ncon]
                        p_g2 = dp.contact.geom2[:p_ncon]
                        for c_idx in range(p_ncon):
                            g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                            other = g2 if g1 in ent_geoms else (g1 if g2 in ent_geoms else -1)
                            if other < 0:
                                continue
                            h_idx = int(geom_hand[other])
                            if h_idx in target_hidx:
                                saw_hand = True
                                r_idx = int(geom_region[other])
                                if 0 <= r_idx < len(REGIONS):
                                    seen_regions.add(REGIONS[r_idx])
                    if saw_hand:
                        touch_steps += 1
                    for rname in seen_regions:
                        digit_counts[rname] = digit_counts.get(rname, 0) + 1

                if pti < i1:
                    dp_at_last_valid = False
                    w_step = snapshot_warnings(dp)
                    mujoco.mj_step(m, dp)
                    step_health = check_step_health(m, dp, w_step, float(actual_t[pti + 1]))
                    if not step_health['ok']:
                        for wk, wv in step_health['warnings_triggered'].items():
                            probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                        probe_health_status = step_health['status']
                        probe_failed_step = int(pti + 1)
                        break
                    probe_valid_prefix += 1

            contact_wrench_at_worst_rot = None
            if worst_rot_pti is not None:
                if not (worst_rot_pti == last_valid_pti and dp_at_last_valid):
                    restore_probe_state(
                        m, dp,
                        snapshot=worst_rot_snap,
                        state_spec=state_spec,
                        qacc_warmstart=worst_rot_qacc,
                        time_s=float(actual_t[worst_rot_pti]),
                    )
                    for hi, hand in enumerate(binding.hands):
                        hpose = hand_tracks[hi].at_index(worst_rot_pti)
                        dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                        dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(worst_rot_pti)
                    dp.ctrl[binding.aids] = qref[worst_rot_pti]
                    strip_object_external_forces(m, dp, unaided_obj_body_ids)
                    mujoco.mj_forward(m, dp)
                contact_wrench_at_worst_rot = _summarize_contact_wrench(
                    m, dp,
                    entity_body_ids=obj_info['body_ids'],
                    entity_root_body_id=ent_bid,
                    geom_to_source=geom_to_source,
                    up_vec=up_vec,
                    ent_weight=ent_weight,
                    extra=worst_rot_meta,
                )

            contact_frac = float(touch_steps / max(1, eval_steps)) if eval_steps > 0 else 1.0
            priv_end = min(i1 + 1, measured_samples)
            if priv_end > i0:
                priv_af_win = np.linalg.norm(values['assistance_force'][i0:priv_end, oi], axis=-1)
                priv_peak_f = round(float(np.max(priv_af_win)), 3) if len(priv_af_win) else 0.0
            else:
                priv_peak_f = None
            pos_limit_m = (
                max(stat_pos_limit, 0.014)
                if ref_max_disp <= 0.015
                else min(0.035, 0.75 * cfg['position_error_limit_m'])
            )
            rot_limit_rad = (
                max(stat_rot_limit, 0.19)
                if ref_max_rot <= 0.10
                else 0.75 * cfg['rotation_error_limit_rad']
            )
            failed_pos = max_pos_err > pos_limit_m
            failed_rot_standalone = max_rot_err > rot_limit_rad
            failed_rot_contact = (failed_rot_standalone and contact_frac < 0.30)
            failed_contact = (eval_steps >= 10 and contact_frac < min_contact_frac)
            unhealthy = probe_health_status != 'ok'
            infeasible = bool(failed_pos or failed_rot_contact or failed_contact or unhealthy)
            meets_threshold = not infeasible
            shadow_decoupled_passed = not bool(failed_pos or failed_rot_standalone or failed_contact or unhealthy)
            blocks_publish = (not diagnostic_only) and bool(enforce_gate)
            onset_frame = int(source['source_frame'][int(np.argmin(np.abs(source_t - times[i_onset])))])
            row = dict(
                entity=ent,
                hands=spec['hands'],
                support_entities=spec['support_entities'],
                source_frame=onset_frame,
                probe_start_s=round(float(times[i0]), 4),
                onset_time_s=round(float(times[i_onset]), 4),
                probe_end_s=round(float(times[i1]), 4),
                init_source=init_source,
                coverage_status=coverage_status,
                report_only=bool(diagnostic_only),
                unaided_max_pos_error_m=round(max_pos_err, 4),
                unaided_end_pos_error_m=round(end_pos_err, 4),
                unaided_pos_error_limit_m=round(pos_limit_m, 4),
                unaided_max_rot_error_rad=round(max_rot_err, 4),
                unaided_max_tilt_error_rad=round(max_tilt_err, 4),
                unaided_max_yaw_error_rad=round(max_yaw_err, 4),
                unaided_rot_error_limit_rad=round(rot_limit_rad, 4),
                ref_max_disp_m=round(ref_max_disp, 4),
                unaided_hand_contact_fraction=round(contact_frac, 3),
                unaided_min_contact_fraction=round(min_contact_frac, 3),
                unaided_active_digits=digit_counts,
                contact_wrench_at_worst_rot=contact_wrench_at_worst_rot,
                privileged_peak_assist_force_n=priv_peak_f,
                entity_weight_n=round(ent_weight, 3),
                failed_translation=bool(failed_pos),
                failed_rotation_standalone=bool(failed_rot_standalone),
                failed_contact=bool(failed_contact),
                shadow_decoupled_passed=bool(shadow_decoupled_passed),
                meets_threshold=meets_threshold,
                blocks_publish=blocks_publish,
                probe_health_status=probe_health_status,
                warnings_triggered=probe_warnings,
                probe_failed_step=probe_failed_step,
                probe_valid_prefix_steps=int(probe_valid_prefix),
                stripped_force_peak_n=round(stripped_peak_n, 4) if math.isfinite(stripped_peak_n) else None,
                evidence_binding=make_evidence_binding(
                    model_sha256=binding.model_hash,
                    init_state_sha256=init_state_sha256,
                    init_source=init_source,
                    native_dt=dt,
                    native_step_range=[int(i0), int(i1)],
                    warnings_count=sum(probe_warnings.values()),
                    object_forces_stripped=True,
                ),
                passed=meets_threshold,
            )
            spec['_reported'] = True
            supported_contact_reports.append(row)
            if blocks_publish and infeasible:
                priv_peak_num = float(priv_peak_f or 0.0)
                supported_contact_failures.append(dict(
                    reason='unaided_supported_contact_infeasible',
                    stage='unaided_supported_contact_probe',
                    entity=ent,
                    hands=spec['hands'],
                    support_entities=spec['support_entities'],
                    source_frame=onset_frame,
                    reference_time_s=float(times[i_onset]),
                    unaided_max_pos_error_m=round(max_pos_err, 4),
                    unaided_end_pos_error_m=round(end_pos_err, 4),
                    unaided_pos_error_limit_m=round(pos_limit_m, 4),
                    unaided_max_rot_error_rad=round(max_rot_err, 4),
                    unaided_rot_error_limit_rad=round(rot_limit_rad, 4),
                    unaided_hand_contact_fraction=round(contact_frac, 3),
                    unaided_min_contact_fraction=round(min_contact_frac, 3),
                    unaided_active_digits=digit_counts,
                    privileged_peak_assist_force_n=priv_peak_f,
                    entity_weight_n=round(ent_weight, 3),
                    diagnosis=(
                        f'Without privileged assistance, authored {spec["hands"]} approach on supported {ent} '
                        f'at t={float(times[i_onset]):.3f}s (frame {onset_frame}) disturbs or loses the object: '
                        f'unaided max_pos_err={max_pos_err*1000:.1f} mm (limit {pos_limit_m*1000:.1f} mm), '
                        f'max_rot_err={max_rot_err:.3f} rad (limit {rot_limit_rad:.2f} rad), '
                        f'unaided hand contact={contact_frac:.0%} (min {min_contact_frac:.0%}, active={digit_counts}), '
                        f'while privileged assistance spiked to {priv_peak_num:.2f} N ({priv_peak_num/ent_weight:.1f}x weight). '
                        f'Soften the initial contact approach (avoid side-impact collisions during approach blend, '
                        f'seat opposing/steadying contacts cleanly with gentle balanced preload so the hand braces {ent} '
                        f'rather than knocking it across {spec["support_entities"]}).'
                    ),
                ))

    def _run_unaided_release_stability_probes(*, diagnostic_only=False):
        if not release_stability_specs:
            return
        enforce_gate = bool(cfg.get('enforce_unaided_release_stability_gate', True))
        pos_limit_m = float(cfg.get('unaided_release_position_error_limit_m', max(stat_pos_limit, 0.015)))
        rot_limit_rad = float(cfg.get('unaided_release_rotation_error_limit_rad', max(stat_rot_limit, 0.20)))
        dp = mujoco.MjData(m)
        vel6 = np.zeros(6)
        probe_scalar = np.zeros(6)
        for spec in release_stability_specs:
            if spec.get('_reported'):
                continue
            if not diagnostic_only:
                if spec['snap'] is None or measured_samples <= spec['i_end']:
                    continue
                i0 = int(spec['snap_ti'])
                init_source = 'rehearsal_state'
                coverage_status = 'measured_rehearsal'
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                init_state_sha256 = restore_probe_state(
                    m, dp, snapshot=spec['snap'], state_spec=state_spec, time_s=float(actual_t[i0]),
                )
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                mujoco.mj_forward(m, dp)
            elif spec['snap'] is not None:
                i0 = int(spec['snap_ti'])
                init_source = 'rehearsal_state'
                coverage_status = 'measured_rehearsal_after_early_stop'
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                init_state_sha256 = restore_probe_state(
                    m, dp, snapshot=spec['snap'], state_spec=state_spec, time_s=float(actual_t[i0]),
                )
                strip_object_external_forces(m, dp, unaided_obj_body_ids)
                mujoco.mj_forward(m, dp)
            else:
                i0 = int(spec['i_pre'])
                init_source = 'reference_pose_fallback'
                coverage_status = 'diagnostic_fallback'
                init_state_sha256 = _set_reference_kinematic_state(
                    m, dp, base_state=state, state_spec=state_spec,
                    binding_hands=binding.hands, binding_objects=binding.objects,
                    hand_tracks=hand_tracks, object_tracks=object_tracks,
                    qref=qref, qadr=binding.qadr, qvel_adr=binding_qvel_adr, aids=binding.aids,
                    target_v=target_v, target_w=target_w, names=names, times=times, ti=i0,
                    object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
                )
            oi = spec['oi']
            ent = spec['entity']
            i_rel = int(spec['i_rel'])
            i1 = int(spec['i_end'])
            prev_hidx = set(spec['prev_hand_indices'])
            obj_info = binding.objects[oi]
            ent_bid = obj_info['body_id']
            ent_geoms = set(int(g) for g in environment[ent])
            ent_track = object_tracks[ent]

            max_pos_err = 0.0
            end_pos_err = 0.0
            max_rot_err = 0.0
            end_rot_err = 0.0
            end_lin_speed = 0.0
            end_ang_speed = 0.0
            snag_steps = 0
            recontact_impulse_n_s = 0.0
            recontact_peak_force_n = 0.0
            recontact_peak_time_s = None
            recontact_by_hand = {}
            post_release_max_lin_speed = 0.0
            post_release_max_ang_speed = 0.0
            probe_health_status = 'ok'
            probe_warnings = {}
            probe_failed_step = None
            probe_valid_prefix = 0
            stripped_peak_n = 0.0
            for pti in range(i0, i1 + 1):
                for hi, hand in enumerate(binding.hands):
                    hpose = hand_tracks[hi].at_index(pti)
                    dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                    dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
                dp.ctrl[binding.aids] = qref[pti]
                st_info = strip_object_external_forces(m, dp, unaided_obj_body_ids)
                stripped_peak_n = max(stripped_peak_n, st_info['max_stripped_force_n'])
                w_fwd = snapshot_warnings(dp)
                mujoco.mj_forward(m, dp)
                fwd_health = check_step_health(m, dp, w_fwd, float(actual_t[pti]))
                if not fwd_health['ok']:
                    for wk, wv in fwd_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    probe_health_status = fwd_health['status']
                    probe_failed_step = int(pti)
                    break

                ref_pose = ent_track.at_index(pti)
                act_pose = body_pose(dp, ent_bid)
                perr = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
                rerr = float(np.linalg.norm(Rotation.from_matrix(ref_pose[:3, :3] @ act_pose[:3, :3].T).as_rotvec()))
                max_pos_err = max(max_pos_err, perr)
                max_rot_err = max(max_rot_err, rerr)
                end_pos_err = perr
                end_rot_err = rerr
                mujoco.mj_objectVelocity(m, dp, mujoco.mjtObj.mjOBJ_XBODY, ent_bid, vel6, 0)
                end_ang_speed = float(np.linalg.norm(vel6[:3]))
                end_lin_speed = float(np.linalg.norm(vel6[3:]))
                if pti >= i_rel + rel_snag_grace_steps:
                    post_release_max_lin_speed = max(post_release_max_lin_speed, end_lin_speed)
                    post_release_max_ang_speed = max(post_release_max_ang_speed, end_ang_speed)
                    if prev_hidx:
                        saw_snag = False
                        step_hand_fn = {}
                        p_ncon = int(dp.ncon)
                        if p_ncon:
                            p_efc = dp.contact.efc_address[:p_ncon]
                            p_g1 = dp.contact.geom1[:p_ncon]
                            p_g2 = dp.contact.geom2[:p_ncon]
                            for c_idx in range(p_ncon):
                                g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                                other = g2 if g1 in ent_geoms else (g1 if g2 in ent_geoms else -1)
                                if other < 0:
                                    continue
                                h_idx = int(geom_hand[other])
                                if h_idx in prev_hidx:
                                    saw_snag = True
                                    if p_efc[c_idx] >= 0:
                                        mujoco.mj_contactForce(m, dp, c_idx, probe_scalar)
                                        fn = max(0.0, float(probe_scalar[0]))
                                        if fn > 0.0:
                                            step_hand_fn[h_idx] = step_hand_fn.get(h_idx, 0.0) + fn
                        if saw_snag:
                            snag_steps += 1
                        if step_hand_fn:
                            step_total_fn = 0.0
                            for h_idx, h_fn in step_hand_fn.items():
                                step_total_fn += h_fn
                                hname = hands[h_idx]
                                rec_h = recontact_by_hand.setdefault(hname, dict(impulse_n_s=0.0, peak_force_n=0.0, steps=0))
                                rec_h['impulse_n_s'] += h_fn * dt
                                if h_fn > rec_h['peak_force_n']:
                                    rec_h['peak_force_n'] = h_fn
                                if h_fn > 1e-6:
                                    rec_h['steps'] += 1
                            recontact_impulse_n_s += step_total_fn * dt
                            if step_total_fn > recontact_peak_force_n:
                                recontact_peak_force_n = step_total_fn
                                recontact_peak_time_s = float(times[pti])
                if pti < i1:
                    w_step = snapshot_warnings(dp)
                    mujoco.mj_step(m, dp)
                    step_health = check_step_health(m, dp, w_step, float(actual_t[pti + 1]))
                    if not step_health['ok']:
                        for wk, wv in step_health['warnings_triggered'].items():
                            probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                        probe_health_status = step_health['status']
                        probe_failed_step = int(pti + 1)
                        break
                    probe_valid_prefix += 1

            recontact_by_hand_out = {
                hname: dict(
                    impulse_n_s=round(float(v['impulse_n_s']), 5),
                    peak_force_n=round(float(v['peak_force_n']), 4),
                    steps=int(v['steps']),
                )
                for hname, v in sorted(recontact_by_hand.items())
            }
            unstable = bool(end_pos_err > pos_limit_m or end_rot_err > rot_limit_rad or probe_health_status != 'ok')
            passed_probe = (not enforce_gate) or (not unstable)
            blocks_publish = (not diagnostic_only) and enforce_gate
            rel_frame = int(source['source_frame'][int(np.argmin(np.abs(source_t - times[i_rel])))])
            row = dict(
                entity=ent,
                prev_hands=spec['prev_hands'],
                support_entities=spec['support_entities'],
                source_frame=rel_frame,
                probe_start_s=round(float(times[i0]), 4),
                release_time_s=round(float(times[i_rel]), 4),
                probe_end_s=round(float(times[i1]), 4),
                init_source=init_source,
                coverage_status=coverage_status,
                report_only=bool(diagnostic_only),
                blocks_publish=bool(blocks_publish),
                unaided_end_pos_error_m=round(end_pos_err, 4),
                unaided_max_pos_error_m=round(max_pos_err, 4),
                unaided_pos_error_limit_m=round(pos_limit_m, 4),
                unaided_end_rot_error_rad=round(end_rot_err, 4),
                unaided_max_rot_error_rad=round(max_rot_err, 4),
                unaided_rot_error_limit_rad=round(rot_limit_rad, 4),
                unaided_end_lin_speed_m_s=round(end_lin_speed, 4),
                unaided_end_ang_speed_rad_s=round(end_ang_speed, 4),
                unaided_post_release_hand_contact_steps=int(snag_steps),
                post_release_recontact_impulse_n_s=round(recontact_impulse_n_s, 5),
                post_release_recontact_peak_force_n=round(recontact_peak_force_n, 4),
                post_release_recontact_time_s=round(recontact_peak_time_s, 4) if recontact_peak_time_s is not None else None,
                post_release_recontact_by_hand=recontact_by_hand_out,
                post_release_max_lin_speed_m_s=round(post_release_max_lin_speed, 4),
                post_release_max_ang_speed_rad_s=round(post_release_max_ang_speed, 4),
                probe_health_status=probe_health_status,
                warnings_triggered=probe_warnings,
                probe_failed_step=probe_failed_step,
                probe_valid_prefix_steps=int(probe_valid_prefix),
                stripped_force_peak_n=round(stripped_peak_n, 4) if math.isfinite(stripped_peak_n) else None,
                evidence_binding=make_evidence_binding(
                    model_sha256=binding.model_hash,
                    init_state_sha256=init_state_sha256,
                    init_source=init_source,
                    native_dt=dt,
                    native_step_range=[int(i0), int(i1)],
                    warnings_count=sum(probe_warnings.values()),
                    object_forces_stripped=True,
                ),
                passed=passed_probe,
            )
            spec['_reported'] = True
            release_stability_reports.append(row)
            if (not diagnostic_only) and (not passed_probe):
                release_stability_failures.append(dict(
                    reason='unaided_release_unstable',
                    stage='unaided_release_stability_probe',
                    entity=ent,
                    prev_hands=spec['prev_hands'],
                    support_entities=spec['support_entities'],
                    source_frame=rel_frame,
                    reference_time_s=float(times[i_rel]),
                    unaided_end_pos_error_m=round(end_pos_err, 4),
                    unaided_pos_error_limit_m=round(pos_limit_m, 4),
                    unaided_end_rot_error_rad=round(end_rot_err, 4),
                    unaided_rot_error_limit_rad=round(rot_limit_rad, 4),
                    unaided_post_release_hand_contact_steps=int(snag_steps),
                    diagnosis=(
                        f'Without privileged assistance, {ent} fails to settle stably on {spec["support_entities"]} '
                        f'after {spec["prev_hands"]} release at t={float(times[i_rel]):.3f}s (frame {rel_frame}): '
                        f'end_pos_err={end_pos_err*1000:.1f} mm (limit {pos_limit_m*1000:.1f} mm), '
                        f'end_rot_err={end_rot_err:.3f} rad (limit {rot_limit_rad:.2f} rad), '
                        f'post-release hand snag steps={snag_steps}. '
                        f'Open and withdraw fingers cleanly without snagging {ent}, or return_to_stage("object_semantic") '
                        f'if {ent} is released suspended/tilted above {spec["support_entities"]}.'
                    ),
                ))

    def _run_unaided_rollout_diagnostic(*, full_horizon=False):
        """Report-only full-episode open-loop unaided (object xfrc_applied=0) diagnostic across all phases."""
        if unaided_rollout_diag or not bool(cfg.get('enable_unaided_rollout_diagnostic', True)):
            return
        n_eval = k if full_horizon else min(measured_samples, k)
        if n_eval <= 1:
            return
        grav = np.asarray(m.opt.gravity, dtype=float)
        grav_norm = float(np.linalg.norm(grav))
        up_vec = (-grav / grav_norm) if grav_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)
        dp = mujoco.MjData(m)
        init_state_sha256 = restore_probe_state(
            m, dp, snapshot=state, state_spec=state_spec, time_s=float(actual_t[0]),
        )
        strip_object_external_forces(m, dp, unaided_obj_body_ids)
        mujoco.mj_forward(m, dp)

        free_ois = [oi for oi in range(n) if free[oi]]
        if not free_ois:
            return
        ent_bids = {oi: binding.objects[oi]['body_id'] for oi in free_ois}
        geom_to_slot = {}
        for slot_i, oi in enumerate(free_ois):
            for g in environment[entities[oi]]:
                geom_to_slot[int(g)] = (slot_i, oi)
        pos_errs = np.zeros((n_eval, len(free_ois)), dtype=np.float64)
        rot_errs = np.zeros((n_eval, len(free_ois)), dtype=np.float64)
        tilt_errs = np.zeros((n_eval, len(free_ois)), dtype=np.float64)
        yaw_errs = np.zeros((n_eval, len(free_ois)), dtype=np.float64)
        lin_speeds = np.zeros((n_eval, len(free_ois)), dtype=np.float64)
        hand_touched = np.zeros((n_eval, len(free_ois), h), dtype=bool)
        hand_forces = np.zeros((n_eval, len(free_ois), h), dtype=np.float64)
        phase_digits = {oi: {} for oi in free_ois}
        vel6 = np.zeros(6)
        probe_scalar = np.zeros(6)
        probe_health_status = 'ok'
        probe_warnings = {}
        probe_failed_step = None
        probe_valid_prefix = 0
        stripped_peak_n = 0.0
        eval_valid_n = 0

        for pti in range(n_eval):
            for hi, hand in enumerate(binding.hands):
                hpose = hand_tracks[hi].at_index(pti)
                dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
            dp.ctrl[binding.aids] = qref[pti]
            st_info = strip_object_external_forces(m, dp, unaided_obj_body_ids)
            stripped_peak_n = max(stripped_peak_n, st_info['max_stripped_force_n'])
            w_fwd = snapshot_warnings(dp)
            mujoco.mj_forward(m, dp)
            fwd_health = check_step_health(m, dp, w_fwd, float(actual_t[pti]))
            if not fwd_health['ok']:
                for wk, wv in fwd_health['warnings_triggered'].items():
                    probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                probe_health_status = fwd_health['status']
                probe_failed_step = int(pti)
                break
            eval_valid_n = pti + 1

            for slot_i, oi in enumerate(free_ois):
                ref_pose = object_tracks[entities[oi]].at_index(pti)
                act_pose = body_pose(dp, ent_bids[oi])
                pos_errs[pti, slot_i] = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
                rerr, terr, yerr = decompose_rotation_error_tilt_yaw(ref_pose[:3, :3], act_pose[:3, :3], up_vec)
                rot_errs[pti, slot_i] = rerr
                tilt_errs[pti, slot_i] = terr
                yaw_errs[pti, slot_i] = yerr
                mujoco.mj_objectVelocity(m, dp, mujoco.mjtObj.mjOBJ_XBODY, ent_bids[oi], vel6, 0)
                lin_speeds[pti, slot_i] = float(np.linalg.norm(vel6[3:]))
            p_ncon = int(dp.ncon)
            if p_ncon:
                p_efc = dp.contact.efc_address[:p_ncon]
                p_g1 = dp.contact.geom1[:p_ncon]
                p_g2 = dp.contact.geom2[:p_ncon]
                for c_idx in range(p_ncon):
                    g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                    hit = geom_to_slot.get(g1)
                    if hit is not None:
                        slot_i, oi = hit
                        other = g2
                    else:
                        hit = geom_to_slot.get(g2)
                        if hit is None:
                            continue
                        slot_i, oi = hit
                        other = g1
                    h_idx = int(geom_hand[other])
                    if 0 <= h_idx < h:
                        hand_touched[pti, slot_i, h_idx] = True
                        if p_efc[c_idx] >= 0:
                            mujoco.mj_contactForce(m, dp, c_idx, probe_scalar)
                            fn = max(0.0, float(probe_scalar[0]))
                            if fn > 0.0:
                                hand_forces[pti, slot_i, h_idx] += fn
                        r_idx = int(geom_region[other])
                        if 0 <= r_idx < len(REGIONS):
                            key = (hands[h_idx], REGIONS[r_idx])
                            phase_digits[oi].setdefault(key, []).append(pti)
            if pti < n_eval - 1:
                w_step = snapshot_warnings(dp)
                mujoco.mj_step(m, dp)
                step_health = check_step_health(m, dp, w_step, float(actual_t[pti + 1]))
                if not step_health['ok']:
                    for wk, wv in step_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    probe_health_status = step_health['status']
                    probe_failed_step = int(pti + 1)
                    break
                probe_valid_prefix += 1

        pos_lim = float(cfg['position_error_limit_m'])
        rot_lim = float(cfg['rotation_error_limit_rad'])
        eval_end_idx = max(0, eval_valid_n - 1)
        rollout_binding = make_evidence_binding(
            model_sha256=binding.model_hash,
            init_state_sha256=init_state_sha256,
            init_source='formal_reset',
            native_dt=dt,
            native_step_range=[0, int(eval_end_idx)],
            warnings_count=sum(probe_warnings.values()),
            object_forces_stripped=True,
        )
        for slot_i, oi in enumerate(free_ois):
            ent_name = entities[oi]
            pe = pos_errs[:eval_valid_n, slot_i]
            re = rot_errs[:eval_valid_n, slot_i]
            te = tilt_errs[:eval_valid_n, slot_i]
            ye = yaw_errs[:eval_valid_n, slot_i]
            ls = lin_speeds[:eval_valid_n, slot_i]
            hf = hand_forces[:eval_valid_n, slot_i, :]
            st_mask = stationary[:eval_valid_n, oi]
            pos_ex = np.flatnonzero(pe > pos_lim)
            rot_ex = np.flatnonzero(re > rot_lim)
            stat_ex = np.flatnonzero(st_mask & ((pe > stat_pos_limit) | (re > stat_rot_limit)))
            ph_summaries = []
            post_release_recontacts = []
            ent_phases = phase_interaction_contract['entities'].get(ent_name, ())
            for ph_idx, ph in enumerate(ent_phases):
                t_lo, t_hi = float(ph['reference_times_s'][0]), float(ph['reference_times_s'][1])
                pmask = (times[:eval_valid_n] >= t_lo - 1e-6) & (times[:eval_valid_n] <= t_hi + 1e-6)
                p_indices = np.flatnonzero(pmask)
                if not len(p_indices):
                    continue
                p_hands = sorted({row.get('hand') for row in (ph.get('hand_interactions') or ()) if row.get('hand')})
                prev_ph = ent_phases[ph_idx - 1] if ph_idx > 0 else None
                prev_ph_hands = (
                    sorted({row.get('hand') for row in (prev_ph.get('hand_interactions') or ()) if row.get('hand')})
                    if prev_ph is not None else []
                )
                h_cov = {}
                active_dig = {}
                for hname in p_hands:
                    if hname not in hands:
                        continue
                    hi = hands.index(hname)
                    h_cov[hname] = round(float(hand_touched[p_indices, slot_i, hi].mean()), 3)
                    dcounts = {}
                    lo_i, hi_i = int(p_indices[0]), int(p_indices[-1])
                    for (kh, kr), step_list in phase_digits[oi].items():
                        if kh == hname:
                            cnt = sum(1 for s in step_list if lo_i <= s <= hi_i)
                            if cnt > 0:
                                dcounts[kr] = cnt
                    if dcounts:
                        active_dig[hname] = dcounts
                ph_row = dict(
                    reference_times_s=[round(t_lo, 4), round(t_hi, 4)],
                    hands=p_hands,
                    stationary=bool(ph.get('stationary')),
                    max_pos_err_mm=round(float(np.max(pe[p_indices])) * 1000.0, 1),
                    max_rot_err_rad=round(float(np.max(re[p_indices])), 3),
                    max_tilt_err_rad=round(float(np.max(te[p_indices])), 3),
                    max_yaw_err_rad=round(float(np.max(ye[p_indices])), 3),
                    hand_contact_fraction=h_cov,
                    active_digits=active_dig,
                )
                if bool(ph.get('stationary')) and (not p_hands) and prev_ph_hands:
                    post_rel_rec = _compute_post_release_recontact_summary(
                        p_indices,
                        times=times,
                        dt=dt,
                        hands=hands,
                        hand_forces_ent=hf,
                        lin_speeds_ent=ls,
                        rot_errs_ent=re,
                        grace_steps=rel_snag_grace_steps,
                    )
                    if post_rel_rec is not None:
                        ph_row['post_release_recontact'] = post_rel_rec
                        post_release_recontacts.append(dict(
                            reference_times_s=[round(t_lo, 4), round(t_hi, 4)],
                            prev_hands=prev_ph_hands,
                            **post_rel_rec,
                        ))
                ph_summaries.append(ph_row)
            unaided_rollout_diag[ent_name] = dict(
                first_pos_exceed_s=round(float(times[int(pos_ex[0])]), 4) if len(pos_ex) else None,
                first_rot_exceed_s=round(float(times[int(rot_ex[0])]), 4) if len(rot_ex) else None,
                first_stationary_exceed_s=round(float(times[int(stat_ex[0])]), 4) if len(stat_ex) else None,
                evaluated_end_reference_s=round(float(times[eval_end_idx]), 4) if eval_valid_n > 0 else 0.0,
                full_horizon_diagnostic=bool(full_horizon),
                probe_health_status=probe_health_status,
                warnings_triggered=dict(probe_warnings),
                probe_failed_step=probe_failed_step,
                probe_valid_prefix_steps=int(probe_valid_prefix),
                stripped_force_peak_n=round(stripped_peak_n, 4) if math.isfinite(stripped_peak_n) else None,
                evidence_binding=dict(rollout_binding),
                post_release_recontacts=post_release_recontacts,
                phases=ph_summaries,
            )
    try:
        if extreme_by_pair:
            raise PreviewGateError('Authored reference has excessive hand/environment penetration')
        for ti,time in enumerate(times):
            # Capture exact pre-step MuJoCo state & excursion counters entering step ti
            # so any failure or local rollout fork can resume bit-for-bit at native step ti.
            recorded_qpos[ti] = d.qpos
            recorded_qvel[ti] = d.qvel
            recorded_qacc_warmstart[ti] = d.qacc_warmstart
            if recorded_act is not None:
                recorded_act[ti] = d.act
            recorded_excursion_streak[ti] = excursion_streak
            recorded_excursion_steps[ti] = excursion_steps
            recorded_states = ti + 1
            d.xfrc_applied[:]=0;d.qfrc_applied[:]=0
            for hi,hand in enumerate(binding.hands):
                pose=hand_tracks[hi].at_index(ti);d.mocap_pos[hand['mocap_id']]=pose[:3,3];d.mocap_quat[hand['mocap_id']]=hand_tracks[hi].quat_at_index(ti)
            d.ctrl[binding.aids]=qref[ti]
            mujoco.mj_forward(m,d)
            supported=static_support_contacts(m,d,geom_entity,static_entities,object_index,
                                              classification['contact_force_n'],scalar)
            if ti==0:supported |= protected
            values['actuation_hand_force'][ti]=evidence.update(d,measured_direct)
            native_contact_pairs=set()
            for hi, hand in enumerate(hand_geoms):
                for oi, name in enumerate(entities):
                    witness=near.closest(d,hand,environment[name],contact_gap)
                    if witness is None:
                        continue
                    actual_gap[ti,hi,oi]=witness[0]
                    if witness[0] <= near_band:
                        native_contact_pairs.add((hi,oi))
                    record_penetration('warmup', ti, *witness)
            native_witnesses=(
                near.hand_witnesses(d,near_band,digits[ti],active_pairs=native_contact_pairs)
                if native_contact_pairs else {}
            )
            for hi,oi in native_contact_pairs | reference_contact_pairs[ti]:
                values['geometry_contact_band'][ti,hi,oi]=True
            associated=values['geometry_contact_band'][ti].any(0)|measured_direct
            actuated[:]=scripted_assistance(free, declared[ti], actual_gap[ti] <= near_band,
                                            values['actuation_hand_force'][ti],
                                            stationary=stationary[ti], ballistic=ballistic[ti],
                                            supported=phase_supported[ti])
            values['actuated'][ti]=actuated
            if liftoff_specs:
                for spec in liftoff_specs:
                    if spec['i_min_start'] <= ti <= spec['i_p0']:
                        if (not actuated[spec['oi']]) or (ti == spec['i_p0'] and spec['snap'] is None):
                            snap_buf = np.empty_like(state)
                            mujoco.mj_getState(m, d, snap_buf, state_spec)
                            spec['snap'] = snap_buf
                            spec['snap_ti'] = ti
            if supported_contact_specs:
                for spec in supported_contact_specs:
                    if spec['i_min_start'] <= ti <= spec['i_start_target']:
                        if (not actuated[spec['oi']]) or (ti == spec['i_start_target'] and spec['snap'] is None):
                            snap_buf = np.empty_like(state)
                            mujoco.mj_getState(m, d, snap_buf, state_spec)
                            spec['snap'] = snap_buf
                            spec['snap_ti'] = ti
            if release_stability_specs:
                for spec in release_stability_specs:
                    if ti == spec['i_pre'] or (ti == spec['i_rel'] and spec['snap'] is None):
                        snap_buf = np.empty_like(state)
                        mujoco.mj_getState(m, d, snap_buf, state_spec)
                        spec['snap'] = snap_buf
                        spec['snap_ti'] = ti
            for oi,obj in enumerate(binding.objects):
                bid=obj['body_id'];ci=names.index(obj['id']);current=body_pose(d,bid)
                error=target[ti,ci,:3,3]-current[:3,3];angle=Rotation.from_matrix(target[ti,ci,:3,:3]@current[:3,:3].T).as_rotvec()
                position_error, rotation_error = np.linalg.norm(error), np.linalg.norm(angle)
                values['object_tracking_error'][ti,oi] = [position_error, rotation_error]
                peak = object_tracking[obj['id']]
                peak['position_error_peak_m'] = max(peak['position_error_peak_m'], float(position_error))
                peak['rotation_error_peak_rad'] = max(peak['rotation_error_peak_rad'], float(rotation_error))
                pos_limit, rot_limit, transient_exceeded_reason = evaluate_object_tracking_step(
                    position_error,
                    rotation_error,
                    is_stationary=bool(stationary[ti, oi]),
                    bounds=tracking_bounds,
                    dt=dt,
                    excursion_streak=excursion_streak,
                    excursion_steps=excursion_steps,
                    oi=oi,
                    excursion_max_streak=excursion_max_streak,
                    excursion_peak_ratio=excursion_peak_ratio,
                )
                if transient_exceeded_reason is not None:
                    contacts = []
                    for contact_index, contact in enumerate(d.contact[:d.ncon]):
                        geom_ids = [int(contact.geom1), int(contact.geom2)]
                        if ci not in geom_entity[geom_ids] or contact.efc_address < 0:
                            continue
                        mujoco.mj_contactForce(m, d, contact_index, scalar)
                        contacts.append(dict(geoms=[m.geom(g).name for g in geom_ids],
                                             signed_distance_m=float(contact.dist), normal_load_n=float(scalar[0])))
                    contacts.sort(key=lambda contact: -contact['normal_load_n'])
                    nearest = int(np.argmin(np.abs(source_t-time)))
                    tracking_failure = dict(entity=obj['id'], native_step=ti, reference_time_s=float(time),
                        source_frame=int(source['source_frame'][nearest]),
                        position_error_m=float(position_error), rotation_error_rad=float(rotation_error),
                        position_error_limit_m=pos_limit,
                        rotation_error_limit_rad=rot_limit, stationary=bool(stationary[ti, oi]), contacts=contacts[:8],
                        actuated=bool(actuated[oi]),initial_environment_protection=bool(protected[oi]),
                        reference_contact_hands=[hands[hi] for hi in range(h) if (hi,oi) in reference_contact_pairs[ti]],
                        native_contact_hands=[hands[hi] for hi in range(h) if (hi,oi) in native_contact_pairs],
                        native_direct_hand_load_n=values['actuation_hand_force'][ti,:,oi].tolist(),contact_band_m=near_band,
                        excursion_failure=transient_exceeded_reason,
                        excursion_contiguous_s=float(excursion_streak[oi] * dt),
                        excursion_steps=int(excursion_steps[oi]))
                    tracking_failure['reason'] = 'privileged_object_tracking'
                    raise PreviewGateError('Privileged reference tracking failed: '+obj['id'])
                if not actuated[oi]:
                    continue
                force, torque, finite_ok = compute_privileged_object_wrench(
                    m, d, bid, obj['body_ids'], error, angle, target_v[ti, ci], target_w[ti, ci],
                    cfg=cfg, dt=dt, scalar=scalar, jacp=jacp, jacr=jacr, inverse_mass=inverse_mass,
                )
                if not finite_ok:
                    tracking_failure = dict(entity=obj['id'], native_step=ti, reference_time_s=float(time),
                        source_frame=int(source['source_frame'][np.argmin(np.abs(source_t-time))]),
                        position_error_m=float(position_error), rotation_error_rad=float(rotation_error),
                        reason='nonfinite_privileged_assistance')
                    raise PreviewGateError('Nonfinite privileged assistance: '+obj['id'])
                d.xfrc_applied[bid,:3]=force;d.xfrc_applied[bid,3:]=torque
                values['assistance_force'][ti,oi]=force;values['assistance_torque'][ti,oi]=torque
            if actuated.any():
                mujoco.mj_forwardSkip(m,d,mujoco.mjtStage.mjSTAGE_VEL,0)
            require(not bool(np.any(d.warning.number)),'Privileged native warning')
            dq_step_abs = np.abs(d.qpos[binding.qadr] - qref[ti])
            joint_error = float(dq_step_abs.max()) if len(dq_step_abs) else 0.0
            per_hand_wrist_err = [
                float(np.linalg.norm(d.xpos[hand['body_id']] - hand_tracks[hi].at_index(ti)[:3,3]))
                for hi, hand in enumerate(binding.hands)
            ]
            wrist_error = max(per_hand_wrist_err) if per_hand_wrist_err else 0.0
            hand_tracking['joint_error_peak_rad'] = max(hand_tracking['joint_error_peak_rad'], joint_error)
            hand_tracking['wrist_error_peak_m'] = max(hand_tracking['wrist_error_peak_m'], wrist_error)
            if joint_error > cfg['hand_joint_error_limit_rad'] or wrist_error > cfg['hand_root_error_limit_m']:
                tracking_failure = dict(reason='privileged_hand_tracking', native_step=ti,
                    reference_time_s=float(time), joint_error_rad=joint_error, wrist_error_m=wrist_error)
                raise PreviewGateError('Privileged hand joint or wrist tracking exceeded its bound')
            values['q_actual'][ti]=d.qpos[binding.qadr]
            for hi,hand in enumerate(binding.hands):
                body=hand['body_id']
                values['actual_wrist_root_pose'][ti,hi]=np.r_[d.xpos[body],d.xquat[body]]
            for ci,bid in enumerate(bodies):
                values['actual_body_pose'][ti,ci]=np.r_[d.xpos[bid],d.xquat[bid]]
                mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_XBODY,bid,scalar,0)
                values['angular_velocity_world'][ti,ci]=scalar[:3];values['linear_velocity_world'][ti,ci]=scalar[3:]
            step_env_forces = {}
            step_env_dists = {}
            ncon = int(d.ncon)
            if ncon:
                c_g1 = d.contact.geom1[:ncon]
                c_g2 = d.contact.geom2[:ncon]
                c_dists = d.contact.dist[:ncon]
                c_efc = d.contact.efc_address[:ncon]
                c_pos = d.contact.pos[:ncon]
                c_frame = d.contact.frame[:ncon]
                for contact_index in range(ncon):
                    g = (int(c_g1[contact_index]), int(c_g2[contact_index]))
                    c_dist = float(c_dists[contact_index])
                    record_penetration('warmup', ti, c_dist, g[0], g[1])
                    a, b = int(geom_entity[g[0]]), int(geom_entity[g[1]])
                    stat_oi = None
                    if a in object_index and static_entities[b]:
                        stat_oi, stat_gid, stat_ci = object_index[a], g[1], b
                    elif b in object_index and static_entities[a]:
                        stat_oi, stat_gid, stat_ci = object_index[b], g[0], a
                    if stat_oi is not None and c_dist < static_min_gap_m[ti, stat_oi]:
                        static_min_gap_m[ti, stat_oi] = c_dist
                        static_worst_geom[ti][stat_oi] = m.geom(stat_gid).name or names[stat_ci]
                    if c_efc[contact_index] < 0:
                        continue
                    mujoco.mj_contactForce(m, d, contact_index, scalar)
                    force = max(0., float(scalar[0]))
                    if stat_oi is not None:
                        static_support_load_n[ti, stat_oi] += force
                    if a == b:
                        continue
                    values['pair_force'][ti,a,b]+=force;values['pair_force'][ti,b,a]+=force
                    for side in (0,1):
                        hand=geom_hand[g[side]];object_capture=int(geom_entity[g[1-side]])
                        if hand >= 0 and static_entities[object_capture]:
                            ri_e = int(geom_region[g[side]])
                            r_name = REGIONS[ri_e] if 0 <= ri_e < len(REGIONS) else 'other'
                            ekey = (int(hand), r_name, m.geom(g[side]).name or f'geom_{g[side]}', names[object_capture])
                            step_env_forces[ekey] = step_env_forces.get(ekey, 0.0) + force
                            step_env_dists[ekey] = min(step_env_dists.get(ekey, np.inf), c_dist)
                        oi=object_index.get(object_capture)
                        if hand>=0 and oi is not None:
                            values['hand_force'][ti,hand,oi]+=force;region=geom_region[g[side]]
                            if c_dist<=near_band:
                                values['contact_band_hand_force'][ti,hand,oi]+=force
                            if region>=0:
                                values['region_force'][ti,hand,oi,region]+=force
                                if entities[oi] in axial_bounds and force > 0.:
                                    name = entities[oi]
                                    axis, lower, upper = axial_bounds[name]
                                    body = bodies[object_capture]
                                    point = (c_pos[contact_index] - d.xpos[body]) @ d.xmat[body].reshape(3,3)
                                    along = point @ axis
                                    axial_samples.setdefault((name, hands[hand], REGIONS[region]), []).append(
                                        (float(time), float(along - lower), float(upper - along)))
                            if region>=0 and c_dist<=near_band:
                                values['contact_band_region_force'][ti,hand,oi,region]+=force
                        source_object = object_index.get(int(geom_entity[g[side]]))
                        if source_object is not None:
                            target_ci=int(geom_entity[g[1-side]]);target_body=bodies[target_ci]
                            outward=np.asarray(c_frame[contact_index, :3])*(-1 if side==0 else 1)
                            local=d.xmat[target_body].reshape(3,3).T@outward
                            values['target_normal_local'][ti,source_object,target_ci]+=force*local
                            values['target_normal_weight'][ti,source_object,target_ci]+=force
            for ekey, eforce in step_env_forces.items():
                hi_e, r_name_e, _, _ = ekey
                qcols_e = hand_region_qcols.get((hi_e, r_name_e)) or ()
                rq_err = float(dq_step_abs[qcols_e].max()) if qcols_e else 0.0
                acc = dynamic_env_acc.setdefault(
                    ekey, dict(forces=[], times=[], min_dist=np.inf, wrist_errs=[], reg_q_errs=[]))
                acc['forces'].append(eforce)
                acc['times'].append(float(time))
                acc['min_dist'] = min(acc['min_dist'], step_env_dists[ekey])
                acc['wrist_errs'].append(per_hand_wrist_err[hi_e] if hi_e < len(per_hand_wrist_err) else 0.0)
                acc['reg_q_errs'].append(rq_err)
            for hi in range(h):
                for oi, name in enumerate(entities):
                    if not declared[ti, hi, oi]:
                        continue
                    ogeoms = environment[name]
                    if not len(ogeoms):
                        continue
                    active_regions = np.flatnonzero(digits[ti, hi, oi]) if digits[ti, hi, oi].any() else range(len(REGIONS))
                    for ri in active_regions:
                        rgeoms = hand_region_geoms[hi][int(ri)]
                        if not len(rgeoms):
                            continue
                        sample = near.closest_with_normal(d, rgeoms, ogeoms, .03)
                        if sample is None:
                            sample = near.closest_with_normal(d, rgeoms, ogeoms, .25)
                        if sample is None:
                            continue
                        dist, _, _, obj_to_hand = sample
                        values['region_signed_gap'][ti, hi, oi, int(ri)] = dist
                        if np.linalg.norm(obj_to_hand) > 1e-6:
                            values['region_object_normal'][ti, hi, oi, int(ri)] = obj_to_hand
                            values['region_normal_valid'][ti, hi, oi, int(ri)] = True
            geometry={}
            reference_ik=reference_witnesses[ti]
            native_pairs={(hi,oi) for hi,oi,_ in native_witnesses}
            for key,witness in reference_ik.items():
                if key[:2] not in native_pairs or digits[ti,key[0],key[1],key[2]]:
                    geometry[key]=witness
            for key,witness in native_witnesses.items():
                geometry[key]=witness
            for (hi,oi,ri),row in geometry.items():
                if (ballistic[ti,oi] or (supported[oi] and reference_still[ti,oi])
                        or values['contact_band_region_force'][ti,hi,oi,ri]>classification['contact_force_n']):
                    continue
                values['near_region_weight'][ti,hi,oi,ri]=row[0]
            for oi,geoms in enumerate(near.objects):
                if not actuated[oi]:
                    continue
                for target_slot,target_geoms in interaction_surfaces:
                    if (target_slot==object_slots[oi] or
                            (static_entities[target_slot] and not supported[oi]) or
                            (not static_entities[target_slot] and not associated[oi]) or
                            values['pair_force'][ti,object_slots[oi],target_slot]>classification['contact_force_n']):
                        continue
                    witness=max((row for row in near.pairs(d,geoms,target_geoms,min(surface_band,near_band))
                                 if np.any(row[-1])),default=None,
                                key=lambda row:row[0])
                    if witness is None:
                        continue
                    weight,*_,normal=witness
                    target_body=bodies[target_slot]
                    values['near_surface_weight'][ti,oi,target_slot]=weight
                    values['target_normal_local'][ti,oi,target_slot]=d.xmat[target_body].reshape(3,3).T@-normal
                    values['target_normal_weight'][ti,oi,target_slot]=weight
            measured_samples = ti + 1
            if extreme_by_pair:
                raise PreviewGateError('Privileged rehearsal has excessive native penetration')
            if ti<steps:mujoco.mj_step(m,d)
        classify(values,entities,hands,capture,policy)
        invalid=unaided_flight_conflict(values, ballistic)
        if invalid is not None:
            frame,entity_index=invalid
            tracking_failure=dict(entity=entities[entity_index],native_step=frame,
                reference_time_s=float(times[frame]),reason='wrench_applied_to_ballistic_mode',
                hand_force_n=values['hand_force'][frame,:,entity_index].tolist(),
                actuation_hand_force_n=values['actuation_hand_force'][frame,:,entity_index].tolist(),
                near_region_weight=values['near_region_weight'][frame,:,entity_index].tolist())
            raise PreviewGateError('Assisted motion cannot be published as BALLISTIC_FLIGHT: '+entities[entity_index])
        _run_unaided_liftoff_probes()
        _run_unaided_supported_contact_probes()
        _run_unaided_release_stability_probes()
        _run_unaided_rollout_diagnostic()
        contact_review=review()
        if not contact_review['passed']:
            if liftoff_failures and not extreme_by_pair and contact_review['phase_interactions']['passed']:
                raise PreviewGateError('Privileged rehearsal failed unaided lift-off feasibility')
            if supported_contact_failures and not extreme_by_pair and contact_review['phase_interactions']['passed']:
                raise PreviewGateError('Privileged rehearsal failed unaided supported-contact feasibility')
            if release_stability_failures and not extreme_by_pair and contact_review['phase_interactions']['passed']:
                raise PreviewGateError('Privileged rehearsal failed unaided release stability')
            raise PreviewGateError('Privileged rehearsal failed phase contact coverage')
        values['preload_joint_offset'] = np.zeros_like(qref)
        values['state_time_s'] = values['reference_time_s'][:recorded_states]
        values['qpos'] = recorded_qpos[:recorded_states]
        values['qvel'] = recorded_qvel[:recorded_states]
        values['qacc_warmstart'] = recorded_qacc_warmstart[:recorded_states]
        if recorded_act is not None:
            values['act'] = recorded_act[:recorded_states]
        values['excursion_streak'] = recorded_excursion_streak[:recorded_states]
        values['excursion_steps'] = recorded_excursion_steps[:recorded_states]
        values['capture_entities'] = np.asarray(names, dtype=str)
        values['entities'] = np.asarray(entities, dtype=str)
        values['hands'] = np.asarray(hands, dtype=str)
        if ctx.get('passive_joint_names'):
            values['reference_passive_qpos'] = np.ascontiguousarray(ctx['reference_passive_qpos'], dtype=np.float64)
        weight=values.pop('target_normal_weight');normal=values['target_normal_local'];norm=np.linalg.norm(normal,axis=-1)
        values['target_normal_local']=normal/np.where(norm>0,norm,1)[...,None]
        values['target_normal_known']=(weight>0) & (norm>1e-9)
        np.savez_compressed(output/'COUPLING.npz',**values)
        transient_excursions = {}
        for oi, name in enumerate(entities):
            if int(excursion_steps[oi]) > 0:
                info = dict(
                    strict_limit_exceeded_steps=int(excursion_steps[oi]),
                    max_contiguous_s=round(float(excursion_max_streak[oi] * dt), 4),
                    fraction=round(float(excursion_steps[oi] / max(1, steps)), 5),
                    peak_ratio=round(float(excursion_peak_ratio[oi]), 4),
                    review_margin_ratio=transient_margin_ratio,
                    max_contiguous_limit_s=transient_max_contiguous_s,
                    max_fraction_limit=transient_max_fraction,
                )
                transient_excursions[name] = info
                object_tracking[name]['transient_excursion'] = info
        nonstat_pos_ceil = cfg['position_error_limit_m'] * transient_margin_ratio
        nonstat_rot_ceil = cfg['rotation_error_limit_rad'] * transient_margin_ratio
        transient_budget_ok = bool(
            all(
                excursion_max_streak[oi] * dt <= transient_max_contiguous_s + 1e-9
                and excursion_steps[oi] <= transient_max_steps_allowed
                for oi in range(n)
            )
        )
        receipt=dict(schema=SCHEMA,status='complete',rehearsal_mode=REHEARSAL_MODE_PRIVILEGED,
            compiled_model_sha256=binding.model_hash,
            formal_reset=formal_reset,clip=artifact(Path(clip_path)/'clip.json'),reference=artifact(reference_path),
            geometry_contract=geometry_contract,arrays=artifact(output/'COUPLING.npz'),policy=policy,
            entities=entities,hands=hands,capture_entities=capture,geom_entity=geom_entity.tolist(),
            geom_hand=geom_hand.tolist(),geom_region=geom_region.tolist(),mode_names=list(MODE_NAMES),region_names=list(REGIONS),
            contact_geometry=[],reference_contact_review=contact_review,
            phase_interaction_contract=phase_interaction_contract,
            contact_evidence='native_measured_load_or_rehearsal_geometric_witness',
            coupling_arrays_provenance=PRIVILEGED_REHEARSAL_PROVENANCE,
            near_interaction_distance_m=near_band,
            assistance='bounded_native_object_PD_force_and_torque',native_steps=steps,
            assistance_contact_basis='native_signed_geometry_contact_or_close_native_load',
            assistance_contact_band_m=near_band,
            initial_environment_protection=[name for name,locked in zip(entities,protected) if locked],
            actuation_summary=actuation_summary(values,entities,protected),
            transient_tracking_excursions=transient_excursions,
            reference_fidelity_verified=bool(
                np.all(values['object_tracking_error'][..., 0] <= np.where(stationary, stat_pos_limit, nonstat_pos_ceil))
                and np.all(values['object_tracking_error'][..., 1] <= np.where(stationary, stat_rot_limit, nonstat_rot_ceil))
                and transient_budget_ok
                and hand_tracking['joint_error_peak_rad'] <= cfg['hand_joint_error_limit_rad']
                and hand_tracking['wrist_error_peak_m'] <= cfg['hand_root_error_limit_m']),
            unaided_execution_verified=False,formal_reset_modified=False)
        if ctx.get('passive_joint_names'):
            receipt['passive_joint_names'] = list(ctx['passive_joint_names'])
        contract=output/'COUPLING_CONTRACT.json'
        write_json(contract,receipt)
        return artifact(contract)
    except PreviewGateError as exc:
        failure_arrays_path = output / 'failure_arrays.npz'
        failed_step = int(tracking_failure['native_step']) if (isinstance(tracking_failure, dict) and 'native_step' in tracking_failure) else -1
        n_saved = min(recorded_states, max(measured_samples, failed_step + 1)) if recorded_states > 0 else 0
        failure_npz_payload = dict(
            reference_time_s=values['reference_time_s'][:measured_samples],
            object_tracking_error=values['object_tracking_error'][:measured_samples],
            pair_force=values['pair_force'][:measured_samples],
            hand_force=values['hand_force'][:measured_samples],
            assistance_force=values['assistance_force'][:measured_samples],
            assistance_torque=values['assistance_torque'][:measured_samples],
            actual_body_pose=values['actual_body_pose'][:measured_samples],
            reference_body_pose=values['reference_body_pose'][:measured_samples],
            linear_velocity_world=values['linear_velocity_world'][:measured_samples],
            angular_velocity_world=values['angular_velocity_world'][:measured_samples],
            actuated=values['actuated'][:measured_samples],
            stationary=stationary[:measured_samples],
            static_support_load_n=static_support_load_n[:measured_samples],
            static_min_gap_m=static_min_gap_m[:measured_samples],
            actual_wrist_root_pose=values['actual_wrist_root_pose'][:measured_samples],
            q_actual=values['q_actual'][:measured_samples],
            state_time_s=values['reference_time_s'][:n_saved],
            native_time_s=values['native_time_s'][:n_saved],
            qpos=recorded_qpos[:n_saved],
            qvel=recorded_qvel[:n_saved],
            qacc_warmstart=recorded_qacc_warmstart[:n_saved],
            excursion_streak=recorded_excursion_streak[:n_saved],
            excursion_steps=recorded_excursion_steps[:n_saved],
            capture_entities=np.asarray(names, dtype=str),
            entities=np.asarray(entities, dtype=str),
            hands=np.asarray(hands, dtype=str),
        )
        if recorded_act is not None:
            failure_npz_payload['act'] = recorded_act[:n_saved]
        np.savez_compressed(failure_arrays_path, **failure_npz_payload)
        # Run report-only fallback probes for any transition windows missed due to early stop,
        # without mutating formal gate verdicts or masking the original PreviewGateError.
        try:
            _run_unaided_liftoff_probes(diagnostic_only=True)
            _run_unaided_supported_contact_probes(diagnostic_only=True)
            _run_unaided_release_stability_probes(diagnostic_only=True)
            _run_unaided_rollout_diagnostic(full_horizon=True)
        except Exception as diag_exc:
            probe_diag_error = f'{type(diag_exc).__name__}: {diag_exc}'
        failure = dict(status='failed', reason=str(exc), unaided_execution_verified=False,
                       reference_contact_review=review(),
                       failure_arrays_path=str(failure_arrays_path),
                       capture_entities=list(names),
                       entities=list(entities),
                       hands=list(hands),
                       native_dt=float(dt),
                       native_steps=int(steps),
                       measured_native_samples=int(measured_samples),
                       saved_state_samples=int(n_saved),
                       policy=policy,
                       privileged_cfg=cfg)
        if tracking_failure is not None:
            failure['tracking_failure'] = tracking_failure
            observed=tracking_failure['native_step']
            if observed>1:
                keys=('reference_time_s','reference_body_pose','linear_velocity_world','angular_velocity_world',
                      'pair_force','hand_force','region_force','actuated','assistance_force','assistance_torque',
                      'near_region_weight','near_surface_weight','declared_interaction','reference_still')
                prefix={key:values[key][:observed] for key in keys}
                classify(prefix,entities,hands,capture,policy)
                failure['observed_preview_prefix']=dict(end_reference_s=float(times[observed-1]),
                    actuation_summary=actuation_summary(prefix,entities,protected))
        write_json(output/'FAILURE.json', failure)
        raise


def run_stage3_baseline_triage(
    model,
    init_data,
    *,
    entities,
    entity_bodies,
    hand_meta,
    hand_regions,
    source_frames,
    source_times_s,
    authored_poses,
    hand_wrists,
    hand_q,
    semantic_spec,
    coupling_policy,
    model_sha256=None,
    state_ref=None,
):
    """Lightweight report-only full-episode Stage 3 baseline triage (pure CPU MuJoCo, no rendering, no formal gates).

    Runs directly on the frozen Stage 2 model/tracks (even when unedited raw video hands still have static
    penetrations that would block convert() before export_preview) so Stage 3 sees every transition and tracking
    hotspot on Turn 1.
    """
    import time as _time
    from .phase_interactions import active_phases, compile_phases

    t0_wall = _time.monotonic()
    dt = float(model.opt.timestep)
    if not (math.isfinite(dt) and dt > 0.0):
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='invalid_timestep')
    if not isinstance(semantic_spec, dict) or not isinstance(semantic_spec.get('entities'), dict):
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='missing_semantic_spec')
    if not isinstance(coupling_policy, dict) or not coupling_policy:
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='missing_coupling_policy')
    times_all = np.asarray(source_times_s, dtype=np.float64).reshape(-1)
    if len(times_all) < 2 or not source_frames or len(source_frames) != len(times_all):
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='invalid_source_clock')

    policy = validate_policy(copy.deepcopy(coupling_policy))
    cfg = policy['preview']
    classification = policy['classification']
    source_t, actual_t, times, steps = build_native_clock(times_all, dt)
    k = len(times)
    if k < 2:
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='episode_too_short')

    def _descendants(root_bid):
        out = {int(root_bid)}
        changed = True
        while changed:
            changed = False
            for b in range(int(model.nbody)):
                if b not in out and int(model.body_parentid[b]) in out:
                    out.add(b)
                    changed = True
        return sorted(out)

    def _body_geoms(root_bid):
        bids = set(_descendants(root_bid))
        return [
            g for g in range(int(model.ngeom))
            if int(model.geom_bodyid[g]) in bids and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
        ]

    entities_list = list(entities)
    hands_list = [side for side in (hand_meta or {}) if side in (hand_wrists or {}) and side in (hand_q or {})]
    if not hands_list:
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='missing_hands')

    binding_objects = []
    environment = {}
    free_flags = []
    static_geom_to_ent = {}
    for ent in entities_list:
        bname = (entity_bodies or {}).get(ent)
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)) if bname else -1
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ent))
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{ent}'))
        if bid < 0:
            binding_objects.append(dict(id=ent, body_id=-1, body_ids=[], free_id=None))
            environment[ent] = np.zeros(0, dtype=int)
            free_flags.append(False)
            continue
        is_free = (
            int(model.body_jntnum[bid]) > 0
            and int(model.jnt_type[int(model.body_jntadr[bid])]) == int(mujoco.mjtJoint.mjJNT_FREE)
        )
        fid = int(model.body_jntadr[bid]) if is_free else None
        egeoms = _body_geoms(bid)
        binding_objects.append(dict(id=ent, body_id=bid, body_ids=_descendants(bid), free_id=fid))
        environment[ent] = np.asarray(egeoms, dtype=int)
        free_flags.append(bool(is_free))
        if not is_free:
            for g in egeoms:
                static_geom_to_ent[int(g)] = ent

    free = np.asarray(free_flags, dtype=bool)
    if not bool(free.any()):
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='no_free_entities')

    binding_hands = []
    qadr_list = []
    qvel_adr_list = []
    aids_list = []
    hand_q_cols = []
    geom_hand = np.full(int(model.ngeom), -1, dtype=np.int32)
    geom_region = np.full(int(model.ngeom), -1, dtype=np.int32)
    geom_entity = np.full(int(model.ngeom), -1, dtype=np.int32)
    hand_geoms_list = []
    bound_region_hands: set[int] = set()

    for oi, ent in enumerate(entities_list):
        for g in environment[ent]:
            geom_entity[int(g)] = oi

    for hi, side in enumerate(hands_list):
        rec = hand_meta[side]
        fj_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, rec['free_joint']))
        mb_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rec['mocap_body']))
        rb_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rec['root_body']))
        mocap_id = int(model.body_mocapid[mb_id]) if mb_id >= 0 else -1
        if fj_id < 0 or mocap_id < 0 or rb_id < 0:
            return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason=f'invalid_hand_binding:{side}')
        h_qadr = []
        h_dadr = []
        for jname in rec.get('joint_names', ()):
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname))
            if jid >= 0:
                h_qadr.append(int(model.jnt_qposadr[jid]))
                h_dadr.append(int(model.jnt_dofadr[jid]))
        h_aids = []
        for aname in rec.get('actuator_names', ()):
            aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname))
            if aid >= 0:
                h_aids.append(aid)
        if len(h_qadr) != len(h_aids):
            return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason=f'hand_dof_actuator_mismatch:{side}')
        qadr_list.extend(h_qadr)
        qvel_adr_list.extend(h_dadr)
        aids_list.extend(h_aids)
        hand_q_cols.append((side, np.asarray(hand_q[side], dtype=np.float64)))
        binding_hands.append(dict(side=side, free_id=fj_id, mocap_id=mocap_id, body_id=rb_id))
        hgeoms = _body_geoms(rb_id)
        hand_geoms_list.append(np.asarray(hgeoms, dtype=int))
        for g in hgeoms:
            geom_hand[int(g)] = hi
        if isinstance(hand_regions, dict) and isinstance(hand_regions.get(side), dict):
            bound_any_reg = False
            for ri, rname in enumerate(REGIONS):
                rinfo = hand_regions[side].get(rname) or {}
                for g in rinfo.get('geom_ids', ()):
                    if 0 <= int(g) < int(model.ngeom):
                        geom_region[int(g)] = ri
                        bound_any_reg = True
            if bound_any_reg:
                bound_region_hands.add(hi)

    qadr = np.asarray(qadr_list, dtype=int)
    qvel_adr = np.asarray(qvel_adr_list, dtype=int)
    aids = np.asarray(aids_list, dtype=int)
    q_concat = (
        np.concatenate([arr for _, arr in hand_q_cols], axis=-1)
        if hand_q_cols and all(arr.ndim == 2 for _, arr in hand_q_cols)
        else np.zeros((len(source_t), 0), dtype=np.float64)
    )
    if q_concat.shape[1] != len(qadr):
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='q_command_shape_mismatch')
    qref = (
        np.stack([np.interp(times, source_t, q_concat[:, col]) for col in range(len(qadr))], axis=-1)
        if len(qadr) else np.zeros((k, 0), dtype=np.float64)
    )

    sem_ents = semantic_spec['entities']
    usable_ents = {
        ent: sem_ents[ent]
        for oi, ent in enumerate(entities_list)
        if free[oi] and ent in sem_ents and isinstance(sem_ents[ent], dict) and sem_ents[ent].get('phases')
    }
    if not usable_ents:
        return dict(schema='stage3_baseline_triage.v1', status='unavailable', reason='no_declared_free_phases')
    phase_interaction_contract = compile_phases({'entities': usable_ents}, source_frames, source_t)

    hand_tracks = [PrecomputedPoseSampler(source_t, np.asarray(hand_wrists[side], dtype=np.float64), times) for side in hands_list]
    object_tracks = {
        ent: PrecomputedPoseSampler(source_t, np.asarray(authored_poses[ent], dtype=np.float64), times)
        for oi, ent in enumerate(entities_list)
        if free[oi] and ent in (authored_poses or {})
    }
    names = list(entities_list)
    n = len(entities_list)
    h = len(hands_list)
    target = np.broadcast_to(np.eye(4, dtype=np.float64), (k, n, 4, 4)).copy()
    for oi, ent in enumerate(entities_list):
        if ent in object_tracks:
            for ti_i in range(k):
                target[ti_i, oi] = object_tracks[ent].at_index(ti_i)
    target7 = pose7(target)
    target_v, target_w = velocity(target7, times)

    declared, _ = interaction_masks(phase_interaction_contract, times, hands_list, entities_list)
    stationary = np.zeros((k, n), dtype=bool)
    phase_supported = np.zeros((k, n), dtype=bool)
    ballistic = np.zeros((k, n), dtype=bool)
    for oi, ent in enumerate(entities_list):
        if ent in phase_interaction_contract['entities']:
            for ph, active in active_phases(phase_interaction_contract, ent, times):
                ballistic[active, oi] = bool(ph['ballistic'])
                stationary[active, oi] = bool(ph['stationary'])
                phase_supported[active, oi] = bool(ph.get('support_entities'))

    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    base_state = np.empty(mujoco.mj_stateSize(model, state_spec), dtype=np.float64)
    mujoco.mj_getState(model, init_data, base_state, state_spec)

    tracking_bounds = resolve_preview_tracking_bounds(cfg, k)
    stat_pos_limit = tracking_bounds['stat_pos_limit']
    stat_rot_limit = tracking_bounds['stat_rot_limit']
    pos_lim = float(cfg['position_error_limit_m'])
    rot_lim = float(cfg['rotation_error_limit_rad'])
    near_band = float(cfg['near_interaction_distance_m'])
    grav = np.asarray(model.opt.gravity, dtype=float)
    grav_norm = float(np.linalg.norm(grav))
    g_acc = grav_norm if grav_norm > 1e-6 else 9.81
    up_vec = (-grav / grav_norm) if grav_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)

    liftoff_specs, supported_contact_specs, release_stability_specs, skipped_transitions = _build_unaided_probe_specs(
        entities_list, free, hands_list, phase_interaction_contract, environment, times, dt,
    )
    triage_static_names = {entities_list[oi] for oi in range(n) if not free[oi]}
    unaided_obj_body_ids = collect_object_body_ids(
        model, [binding_objects[oi]['body_id'] for oi in range(n) if free[oi] and binding_objects[oi]['body_id'] > 0]
    )

    def _src_frame(t_val):
        return int(source_frames[int(np.argmin(np.abs(source_t - float(t_val))))])

    dp = mujoco.MjData(model)
    probe_scalar = np.zeros(6)
    probe_ft = np.zeros(6)
    vel6 = np.zeros(6)
    worst_snap_buf = np.empty_like(base_state)
    sup_ramp_steps = max(1, int(round(0.08 / dt))) if dt > 0 else 1
    rel_snag_grace_steps = max(1, int(round(0.04 / dt))) if dt > 0 else 1

    # 1. Isolated unaided transition probes (report-only, reference_pose_fallback).
    liftoff_rows = []
    err_limit_lift = float(cfg.get('unaided_liftoff_position_error_limit_m', 0.060))
    for spec in liftoff_specs:
        oi = spec['oi']
        ent = spec['entity']
        if ent not in object_tracks:
            continue
        i0, i_rel, i1 = int(spec['i_p0']), int(spec['i_rel']), int(spec['i1'])
        init_state_sha256 = _set_reference_kinematic_state(
            model, dp, base_state=base_state, state_spec=state_spec,
            binding_hands=binding_hands, binding_objects=binding_objects,
            hand_tracks=hand_tracks, object_tracks=object_tracks,
            qref=qref, qadr=qadr, qvel_adr=qvel_adr, aids=aids,
            target_v=target_v, target_w=target_w, names=names, times=times, ti=i0,
            object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
        )
        obj_info = binding_objects[oi]
        ent_bid = obj_info['body_id']
        ent_weight = max(1e-3, sum(float(model.body_mass[b]) for b in obj_info['body_ids']) * g_acc)
        ent_geoms = set(int(g) for g in environment[ent])
        rem_geoms = spec['rem_geoms']
        ent_track = object_tracks[ent]
        geom_to_source = _build_probe_geom_to_source(
            model, hands=hands_list, geom_hand=geom_hand, geom_region=geom_region,
            environment=environment, static_names=triage_static_names,
            support_names=spec['removed_supports'], target_entity=ent,
        )
        p0_ref = ent_track.at_index(i0)[:3, 3]
        p0_act = body_pose(dp, ent_bid)[:3, 3].copy()
        post_sf_max = 0.0
        end_err = 0.0
        actual_lift_m = 0.0
        ref_lift_m = 0.0
        end_gap_m = None
        pre_lift_max_rot = 0.0
        post_lift_max_rot = 0.0
        max_rot_err = 0.0
        end_rot_err = 0.0
        max_tilt_err = 0.0
        pre_lift_max_tilt = 0.0
        post_lift_max_tilt = 0.0
        max_yaw_err = 0.0
        has_pre_lift_rot = False
        has_post_lift_rot = False
        grasp_groups = spec.get('grasp_load_groups') or ()
        group_peak_force = {}
        simultaneous_load_steps = 0
        post_release_eval_steps = 0
        contact_wrench_at_liftoff = None
        worst_post_pti = None
        worst_post_score = -1.0
        worst_post_meta = None
        worst_post_qacc = None
        last_valid_pti = None
        dp_at_last_valid = False
        probe_health_status = 'ok'
        probe_warnings = {}
        probe_failed_step = None
        probe_valid_prefix = 0
        stripped_peak_n = 0.0
        for pti in range(i0, i1 + 1):
            for hi, hand in enumerate(binding_hands):
                hpose = hand_tracks[hi].at_index(pti)
                dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
            if len(aids):
                dp.ctrl[aids] = qref[pti]
            st_info = strip_object_external_forces(model, dp, unaided_obj_body_ids)
            stripped_peak_n = max(stripped_peak_n, st_info['max_stripped_force_n'])
            w_fwd = snapshot_warnings(dp)
            mujoco.mj_forward(model, dp)
            fwd_health = check_step_health(model, dp, w_fwd, float(actual_t[pti]))
            if not fwd_health['ok']:
                for wk, wv in fwd_health['warnings_triggered'].items():
                    probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                probe_health_status = fwd_health['status']
                probe_failed_step = int(pti)
                break
            last_valid_pti = pti
            dp_at_last_valid = True
            sf = 0.0
            step_reg_force = {}
            p_ncon = int(dp.ncon)
            if p_ncon:
                p_efc = dp.contact.efc_address[:p_ncon]
                p_g1 = dp.contact.geom1[:p_ncon]
                p_g2 = dp.contact.geom2[:p_ncon]
                for c_idx in range(p_ncon):
                    if p_efc[c_idx] < 0:
                        continue
                    g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                    if (g1 in ent_geoms and g2 in rem_geoms) or (g2 in ent_geoms and g1 in rem_geoms):
                        mujoco.mj_contactForce(model, dp, c_idx, probe_scalar)
                        sf += max(0.0, float(probe_scalar[0]))
                    elif grasp_groups and pti >= i_rel:
                        other = g2 if g1 in ent_geoms else (g1 if g2 in ent_geoms else -1)
                        if other >= 0:
                            h_idx = int(geom_hand[other])
                            r_idx = int(geom_region[other])
                            if h_idx >= 0 and 0 <= r_idx < len(REGIONS):
                                mujoco.mj_contactForce(model, dp, c_idx, probe_scalar)
                                fn = max(0.0, float(probe_scalar[0]))
                                if fn > 0.0:
                                    rk = (h_idx, REGIONS[r_idx])
                                    step_reg_force[rk] = step_reg_force.get(rk, 0.0) + fn
            if pti >= i_rel:
                post_release_eval_steps += 1
                if grasp_groups:
                    all_groups_loaded = True
                    saw_measurable_group = False
                    for gg in grasp_groups:
                        h_idx = gg['hand_idx']
                        if h_idx not in bound_region_hands:
                            all_groups_loaded = False
                            continue
                        for g_idx, regs in enumerate(gg['load_groups']):
                            saw_measurable_group = True
                            g_fn = sum(step_reg_force.get((h_idx, rname), 0.0) for rname in regs)
                            gk = (h_idx, g_idx)
                            if g_fn > group_peak_force.get(gk, 0.0):
                                group_peak_force[gk] = g_fn
                            if g_fn < 0.05:
                                all_groups_loaded = False
                    if saw_measurable_group and all_groups_loaded:
                        simultaneous_load_steps += 1
            if pti >= i_rel:
                post_sf_max = max(post_sf_max, sf)
            ref_pose = ent_track.at_index(pti)
            act_pose = body_pose(dp, ent_bid)
            p_ref = ref_pose[:3, 3]
            p_act = act_pose[:3, 3]
            perr = float(np.linalg.norm(p_act - p_ref))
            rerr, terr, yerr = decompose_rotation_error_tilt_yaw(ref_pose[:3, :3], act_pose[:3, :3], up_vec)
            end_err = perr
            max_rot_err = max(max_rot_err, rerr)
            end_rot_err = rerr
            max_tilt_err = max(max_tilt_err, terr)
            max_yaw_err = max(max_yaw_err, yerr)
            if pti <= i_rel:
                has_pre_lift_rot = True
                pre_lift_max_rot = max(pre_lift_max_rot, rerr)
                pre_lift_max_tilt = max(pre_lift_max_tilt, terr)
            else:
                has_post_lift_rot = True
                post_lift_max_rot = max(post_lift_max_rot, rerr)
                post_lift_max_tilt = max(post_lift_max_tilt, terr)
                post_score = max(perr / max(err_limit_lift, 1e-6), rerr / 0.35)
                if post_score > worst_post_score:
                    worst_post_score = post_score
                    worst_post_pti = pti
                    worst_post_meta = dict(
                        native_step=int(pti),
                        reference_time_s=round(float(times[pti]), 4),
                        pos_error_m=round(perr, 4),
                        rot_error_rad=round(rerr, 4),
                        tilt_error_rad=round(terr, 4),
                        yaw_error_rad=round(yerr, 4),
                    )
                    mujoco.mj_getState(model, dp, worst_snap_buf, state_spec)
                    worst_post_qacc = dp.qacc_warmstart.copy()
            actual_lift_m = float(np.dot(p_act - p0_act, up_vec))
            ref_lift_m = float(np.dot(p_ref - p0_ref, up_vec))
            if pti == i_rel:
                contact_wrench_at_liftoff = _summarize_contact_wrench(
                    model, dp,
                    entity_body_ids=obj_info['body_ids'],
                    entity_root_body_id=ent_bid,
                    geom_to_source=geom_to_source,
                    up_vec=up_vec,
                    ent_weight=ent_weight,
                    extra=dict(
                        native_step=int(i_rel),
                        reference_time_s=round(float(times[i_rel]), 4),
                    ),
                )
            if pti == i1:
                best_gap = np.inf
                for ga in ent_geoms:
                    for gb in rem_geoms:
                        dist = float(mujoco.mj_geomDistance(model, dp, ga, gb, 0.2, probe_ft))
                        if dist < best_gap:
                            best_gap = dist
                end_gap_m = float(best_gap) if np.isfinite(best_gap) else None
            if pti < i1:
                dp_at_last_valid = False
                w_step = snapshot_warnings(dp)
                mujoco.mj_step(model, dp)
                step_health = check_step_health(model, dp, w_step, float(actual_t[pti + 1]))
                if not step_health['ok']:
                    for wk, wv in step_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    probe_health_status = step_health['status']
                    probe_failed_step = int(pti + 1)
                    break
                probe_valid_prefix += 1
        contact_wrench_at_post_lift_worst = None
        if worst_post_pti is not None:
            if not (worst_post_pti == last_valid_pti and dp_at_last_valid):
                restore_probe_state(
                    model, dp,
                    snapshot=worst_snap_buf,
                    state_spec=state_spec,
                    qacc_warmstart=worst_post_qacc,
                    time_s=float(actual_t[worst_post_pti]),
                )
                for hi, hand in enumerate(binding_hands):
                    hpose = hand_tracks[hi].at_index(worst_post_pti)
                    dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                    dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(worst_post_pti)
                if len(aids):
                    dp.ctrl[aids] = qref[worst_post_pti]
                strip_object_external_forces(model, dp, unaided_obj_body_ids)
                mujoco.mj_forward(model, dp)
            contact_wrench_at_post_lift_worst = _summarize_contact_wrench(
                model, dp,
                entity_body_ids=obj_info['body_ids'],
                entity_root_body_id=ent_bid,
                geom_to_source=geom_to_source,
                up_vec=up_vec,
                ent_weight=ent_weight,
                extra=worst_post_meta,
            )
        missing_groups = []
        unmeasured_groups = []
        measured_decl_g = 0
        for gg in grasp_groups:
            h_idx = gg['hand_idx']
            if h_idx not in bound_region_hands:
                for g_idx, regs in enumerate(gg['load_groups']):
                    unmeasured_groups.append(dict(hand=gg['hand'], group_index=g_idx, regions=list(regs), status='unmeasured'))
                continue
            for g_idx, regs in enumerate(gg['load_groups']):
                measured_decl_g += 1
                peak_n = float(group_peak_force.get((h_idx, g_idx), 0.0))
                if peak_n < 0.05:
                    missing_groups.append(dict(hand=gg['hand'], group_index=g_idx, regions=list(regs), peak_force_n=round(peak_n, 4)))
        if unmeasured_groups and measured_decl_g == 0:
            region_load_status = 'unmeasured'
        elif unmeasured_groups:
            region_load_status = 'partial'
        else:
            region_load_status = 'measured'
        simultaneous_load_frac = (
            round(float(simultaneous_load_steps / post_release_eval_steps), 4)
            if (measured_decl_g > 0 and not unmeasured_groups and post_release_eval_steps > 0)
            else None
        )
        no_support_sep = bool(
            actual_lift_m <= 0.002 and (end_gap_m is None or end_gap_m <= 0.002)
        )
        zero_load_no_sep = bool(
            measured_decl_g > 0 and not unmeasured_groups and len(missing_groups) == measured_decl_g
            and no_support_sep and ref_lift_m > 0.002
        )
        no_lift_err_thr = min(0.75 * err_limit_lift, max(0.020, 0.75 * ref_lift_m))
        missed_lift = bool(
            end_err > err_limit_lift
            or (
                ref_lift_m >= 0.012
                and no_support_sep
                and (
                    end_err > no_lift_err_thr
                    or (simultaneous_load_frac is not None and simultaneous_load_frac < 0.25)
                )
            )
            or zero_load_no_sep
            or probe_health_status != 'ok'
        )
        liftoff_row = dict(
            entity=ent,
            removed_supports=spec['removed_supports'],
            source_frame=_src_frame(times[i_rel]),
            release_time_s=round(float(times[i_rel]), 4),
            probe_window_s=[round(float(times[i0]), 4), round(float(times[i1]), 4)],
            init_source='reference_pose_fallback',
            coverage_status='diagnostic_fallback',
            report_only=True,
            blocks_publish=False,
            ref_lift_mm=round(ref_lift_m * 1000.0, 2),
            unaided_actual_lift_mm=round(actual_lift_m * 1000.0, 2),
            unaided_end_pos_err_mm=round(end_err * 1000.0, 2),
            unaided_pos_err_limit_mm=round(err_limit_lift * 1000.0, 1),
            unaided_pre_lift_max_rot_error_rad=round(pre_lift_max_rot, 4) if has_pre_lift_rot else None,
            unaided_post_lift_max_rot_error_rad=round(post_lift_max_rot, 4) if has_post_lift_rot else None,
            unaided_max_rot_error_rad=round(max_rot_err, 4),
            unaided_end_rot_error_rad=round(end_rot_err, 4),
            unaided_max_tilt_error_rad=round(max_tilt_err, 4),
            unaided_pre_lift_max_tilt_error_rad=round(pre_lift_max_tilt, 4) if has_pre_lift_rot else None,
            unaided_post_lift_max_tilt_error_rad=round(post_lift_max_tilt, 4) if has_post_lift_rot else None,
            unaided_max_yaw_error_rad=round(max_yaw_err, 4),
            unaided_post_support_load_n=round(post_sf_max, 3),
            entity_weight_n=round(ent_weight, 3),
            region_load_status=region_load_status,
            unaided_missing_load_groups=missing_groups,
            unaided_simultaneous_load_fraction=simultaneous_load_frac,
            unaided_simultaneous_load_steps=int(simultaneous_load_steps),
            unaided_post_release_eval_steps=int(post_release_eval_steps),
            zero_load_no_separation=zero_load_no_sep,
            contact_wrench_at_liftoff=contact_wrench_at_liftoff,
            contact_wrench_at_post_lift_worst=contact_wrench_at_post_lift_worst,
            probe_health_status=probe_health_status,
            warnings_triggered=probe_warnings,
            probe_failed_step=probe_failed_step,
            probe_valid_prefix_steps=int(probe_valid_prefix),
            stripped_force_peak_n=round(stripped_peak_n, 4),
            evidence_binding=make_evidence_binding(
                state_ref=state_ref,
                model_sha256=model_sha256,
                init_state_sha256=init_state_sha256,
                init_source='reference_pose_fallback',
                native_dt=dt,
                native_step_range=[int(i0), int(i1)],
                warnings_count=sum(probe_warnings.values()),
                object_forces_stripped=True,
            ),
            passed=not missed_lift,
        )
        if unmeasured_groups:
            liftoff_row['unaided_unmeasured_load_groups'] = unmeasured_groups
        liftoff_rows.append(liftoff_row)

    sup_rows = []
    min_contact_frac = float(cfg.get('unaided_supported_contact_min_fraction', 0.25))
    for spec in supported_contact_specs:
        oi = spec['oi']
        ent = spec['entity']
        target_hidx = set(spec['hand_indices'])
        if ent not in object_tracks or not target_hidx:
            continue
        i0, i_onset, i1 = int(spec['i_start_target']), int(spec['i_onset']), int(spec['i_end'])
        init_state_sha256 = _set_reference_kinematic_state(
            model, dp, base_state=base_state, state_spec=state_spec,
            binding_hands=binding_hands, binding_objects=binding_objects,
            hand_tracks=hand_tracks, object_tracks=object_tracks,
            qref=qref, qadr=qadr, qvel_adr=qvel_adr, aids=aids,
            target_v=target_v, target_w=target_w, names=names, times=times, ti=i0,
            object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
        )
        obj_info = binding_objects[oi]
        ent_bid = obj_info['body_id']
        ent_weight = max(1e-3, sum(float(model.body_mass[b]) for b in obj_info['body_ids']) * g_acc)
        ent_geoms = set(int(g) for g in environment[ent])
        ent_track = object_tracks[ent]
        geom_to_source = _build_probe_geom_to_source(
            model, hands=hands_list, geom_hand=geom_hand, geom_region=geom_region,
            environment=environment, static_names=triage_static_names,
            support_names=spec['support_entities'], target_entity=ent,
        )
        t0_ref = ent_track.at_index(i0)
        p0_ref, r0_ref = t0_ref[:3, 3], t0_ref[:3, :3]
        i_eval_start = min(i1, i_onset + sup_ramp_steps)
        max_pe = max_re = max_te = max_ye = ref_disp = ref_rot = 0.0
        eval_steps = touch_steps = 0
        worst_rot_pti = None
        worst_rot_rerr = -1.0
        worst_rot_meta = None
        worst_rot_qacc = None
        last_valid_pti = None
        dp_at_last_valid = False
        probe_health_status = 'ok'
        probe_warnings = {}
        probe_failed_step = None
        probe_valid_prefix = 0
        stripped_peak_n = 0.0
        for pti in range(i0, i1 + 1):
            for hi, hand in enumerate(binding_hands):
                hpose = hand_tracks[hi].at_index(pti)
                dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
            if len(aids):
                dp.ctrl[aids] = qref[pti]
            st_info = strip_object_external_forces(model, dp, unaided_obj_body_ids)
            stripped_peak_n = max(stripped_peak_n, st_info['max_stripped_force_n'])
            w_fwd = snapshot_warnings(dp)
            mujoco.mj_forward(model, dp)
            fwd_health = check_step_health(model, dp, w_fwd, float(actual_t[pti]))
            if not fwd_health['ok']:
                for wk, wv in fwd_health['warnings_triggered'].items():
                    probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                probe_health_status = fwd_health['status']
                probe_failed_step = int(pti)
                break
            last_valid_pti = pti
            dp_at_last_valid = True
            ref_pose = ent_track.at_index(pti)
            act_pose = body_pose(dp, ent_bid)
            perr = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
            rerr, terr, yerr = decompose_rotation_error_tilt_yaw(ref_pose[:3, :3], act_pose[:3, :3], up_vec)
            max_pe = max(max_pe, perr)
            max_re = max(max_re, rerr)
            max_te = max(max_te, terr)
            max_ye = max(max_ye, yerr)
            ref_disp = max(ref_disp, float(np.linalg.norm(ref_pose[:3, 3] - p0_ref)))
            ref_rot = max(ref_rot, float(np.linalg.norm(Rotation.from_matrix(ref_pose[:3, :3] @ r0_ref.T).as_rotvec())))
            if rerr > worst_rot_rerr:
                worst_rot_rerr = rerr
                worst_rot_pti = pti
                worst_rot_meta = dict(
                    native_step=int(pti),
                    reference_time_s=round(float(times[pti]), 4),
                    pos_error_m=round(perr, 4),
                    rot_error_rad=round(rerr, 4),
                    tilt_error_rad=round(terr, 4),
                    yaw_error_rad=round(yerr, 4),
                )
                mujoco.mj_getState(model, dp, worst_snap_buf, state_spec)
                worst_rot_qacc = dp.qacc_warmstart.copy()
            if pti >= i_eval_start:
                eval_steps += 1
                p_ncon = int(dp.ncon)
                if p_ncon:
                    p_g1, p_g2 = dp.contact.geom1[:p_ncon], dp.contact.geom2[:p_ncon]
                    for c_idx in range(p_ncon):
                        g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                        other = g2 if g1 in ent_geoms else (g1 if g2 in ent_geoms else -1)
                        if other >= 0 and int(geom_hand[other]) in target_hidx:
                            touch_steps += 1
                            break
            if pti < i1:
                dp_at_last_valid = False
                w_step = snapshot_warnings(dp)
                mujoco.mj_step(model, dp)
                step_health = check_step_health(model, dp, w_step, float(actual_t[pti + 1]))
                if not step_health['ok']:
                    for wk, wv in step_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    probe_health_status = step_health['status']
                    probe_failed_step = int(pti + 1)
                    break
                probe_valid_prefix += 1
        contact_wrench_at_worst_rot = None
        if worst_rot_pti is not None:
            if not (worst_rot_pti == last_valid_pti and dp_at_last_valid):
                restore_probe_state(
                    model, dp,
                    snapshot=worst_snap_buf,
                    state_spec=state_spec,
                    qacc_warmstart=worst_rot_qacc,
                    time_s=float(actual_t[worst_rot_pti]),
                )
                for hi, hand in enumerate(binding_hands):
                    hpose = hand_tracks[hi].at_index(worst_rot_pti)
                    dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                    dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(worst_rot_pti)
                if len(aids):
                    dp.ctrl[aids] = qref[worst_rot_pti]
                strip_object_external_forces(model, dp, unaided_obj_body_ids)
                mujoco.mj_forward(model, dp)
            contact_wrench_at_worst_rot = _summarize_contact_wrench(
                model, dp,
                entity_body_ids=obj_info['body_ids'],
                entity_root_body_id=ent_bid,
                geom_to_source=geom_to_source,
                up_vec=up_vec,
                ent_weight=ent_weight,
                extra=worst_rot_meta,
            )
        c_frac = float(touch_steps / max(1, eval_steps)) if eval_steps > 0 else 1.0
        pos_lim_s = max(stat_pos_limit, 0.014) if ref_disp <= 0.015 else min(0.035, 0.75 * pos_lim)
        rot_lim_s = max(stat_rot_limit, 0.19) if ref_rot <= 0.10 else 0.75 * rot_lim
        failed_pos = bool(max_pe > pos_lim_s)
        failed_rot_standalone = bool(max_re > rot_lim_s)
        failed_rot_contact = bool(failed_rot_standalone and c_frac < 0.30)
        failed_contact = bool(eval_steps >= 10 and c_frac < min_contact_frac)
        unhealthy = probe_health_status != 'ok'
        infeasible = bool(failed_pos or failed_rot_contact or failed_contact or unhealthy)
        shadow_decoupled_passed = not bool(failed_pos or failed_rot_standalone or failed_contact or unhealthy)
        sup_rows.append(dict(
            entity=ent,
            hands=spec['hands'],
            source_frame=_src_frame(times[i_onset]),
            probe_start_s=round(float(times[i0]), 4),
            onset_time_s=round(float(times[i_onset]), 4),
            probe_end_s=round(float(times[i1]), 4),
            init_source='reference_pose_fallback',
            coverage_status='diagnostic_fallback',
            report_only=True,
            blocks_publish=False,
            unaided_max_pos_err_mm=round(max_pe * 1000.0, 2),
            unaided_max_pos_error_m=round(max_pe, 4),
            unaided_pos_error_limit_m=round(pos_lim_s, 4),
            unaided_max_rot_err_rad=round(max_re, 4),
            unaided_max_rot_error_rad=round(max_re, 4),
            unaided_max_tilt_error_rad=round(max_te, 4),
            unaided_max_yaw_error_rad=round(max_ye, 4),
            unaided_rot_error_limit_rad=round(rot_lim_s, 4),
            unaided_hand_contact_fraction=round(c_frac, 3),
            contact_wrench_at_worst_rot=contact_wrench_at_worst_rot,
            failed_translation=failed_pos,
            failed_rotation_standalone=failed_rot_standalone,
            failed_contact=failed_contact,
            shadow_decoupled_passed=shadow_decoupled_passed,
            probe_health_status=probe_health_status,
            warnings_triggered=probe_warnings,
            probe_failed_step=probe_failed_step,
            probe_valid_prefix_steps=int(probe_valid_prefix),
            stripped_force_peak_n=round(stripped_peak_n, 4),
            evidence_binding=make_evidence_binding(
                state_ref=state_ref,
                model_sha256=model_sha256,
                init_state_sha256=init_state_sha256,
                init_source='reference_pose_fallback',
                native_dt=dt,
                native_step_range=[int(i0), int(i1)],
                warnings_count=sum(probe_warnings.values()),
                object_forces_stripped=True,
            ),
            passed=not infeasible,
        ))

    rel_rows = []
    pos_lim_rel = float(cfg.get('unaided_release_position_error_limit_m', max(stat_pos_limit, 0.015)))
    rot_lim_rel = float(cfg.get('unaided_release_rotation_error_limit_rad', max(stat_rot_limit, 0.20)))
    for spec in release_stability_specs:
        oi = spec['oi']
        ent = spec['entity']
        if ent not in object_tracks:
            continue
        i0, i_rel, i1 = int(spec['i_pre']), int(spec['i_rel']), int(spec['i_end'])
        init_state_sha256 = _set_reference_kinematic_state(
            model, dp, base_state=base_state, state_spec=state_spec,
            binding_hands=binding_hands, binding_objects=binding_objects,
            hand_tracks=hand_tracks, object_tracks=object_tracks,
            qref=qref, qadr=qadr, qvel_adr=qvel_adr, aids=aids,
            target_v=target_v, target_w=target_w, names=names, times=times, ti=i0,
            object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
        )
        ent_bid = binding_objects[oi]['body_id']
        ent_geoms = set(int(g) for g in environment[ent])
        prev_hidx = set(spec['prev_hand_indices'])
        ent_track = object_tracks[ent]
        end_pe = end_re = 0.0
        end_lin_speed = end_ang_speed = 0.0
        snag_steps = 0
        recontact_impulse_n_s = 0.0
        recontact_peak_force_n = 0.0
        recontact_peak_time_s = None
        recontact_by_hand = {}
        post_release_max_lin_speed = 0.0
        post_release_max_ang_speed = 0.0
        probe_health_status = 'ok'
        probe_warnings = {}
        probe_failed_step = None
        probe_valid_prefix = 0
        stripped_peak_n = 0.0
        for pti in range(i0, i1 + 1):
            for hi, hand in enumerate(binding_hands):
                hpose = hand_tracks[hi].at_index(pti)
                dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
                dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
            if len(aids):
                dp.ctrl[aids] = qref[pti]
            st_info = strip_object_external_forces(model, dp, unaided_obj_body_ids)
            stripped_peak_n = max(stripped_peak_n, st_info['max_stripped_force_n'])
            w_fwd = snapshot_warnings(dp)
            mujoco.mj_forward(model, dp)
            fwd_health = check_step_health(model, dp, w_fwd, float(actual_t[pti]))
            if not fwd_health['ok']:
                for wk, wv in fwd_health['warnings_triggered'].items():
                    probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                probe_health_status = fwd_health['status']
                probe_failed_step = int(pti)
                break
            ref_pose = ent_track.at_index(pti)
            act_pose = body_pose(dp, ent_bid)
            end_pe = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
            end_re = float(np.linalg.norm(Rotation.from_matrix(ref_pose[:3, :3] @ act_pose[:3, :3].T).as_rotvec()))
            mujoco.mj_objectVelocity(model, dp, mujoco.mjtObj.mjOBJ_XBODY, ent_bid, vel6, 0)
            end_ang_speed = float(np.linalg.norm(vel6[:3]))
            end_lin_speed = float(np.linalg.norm(vel6[3:]))
            if pti >= i_rel + rel_snag_grace_steps:
                post_release_max_lin_speed = max(post_release_max_lin_speed, end_lin_speed)
                post_release_max_ang_speed = max(post_release_max_ang_speed, end_ang_speed)
                if prev_hidx:
                    saw_snag = False
                    step_hand_fn = {}
                    p_ncon = int(dp.ncon)
                    if p_ncon:
                        p_efc = dp.contact.efc_address[:p_ncon]
                        p_g1, p_g2 = dp.contact.geom1[:p_ncon], dp.contact.geom2[:p_ncon]
                        for c_idx in range(p_ncon):
                            g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                            other = g2 if g1 in ent_geoms else (g1 if g2 in ent_geoms else -1)
                            if other < 0:
                                continue
                            h_idx = int(geom_hand[other])
                            if h_idx in prev_hidx:
                                saw_snag = True
                                if p_efc[c_idx] >= 0:
                                    mujoco.mj_contactForce(model, dp, c_idx, probe_scalar)
                                    fn = max(0.0, float(probe_scalar[0]))
                                    if fn > 0.0:
                                        step_hand_fn[h_idx] = step_hand_fn.get(h_idx, 0.0) + fn
                    if saw_snag:
                        snag_steps += 1
                    if step_hand_fn:
                        step_total_fn = 0.0
                        for h_idx, h_fn in step_hand_fn.items():
                            step_total_fn += h_fn
                            hname = hands_list[h_idx]
                            rec_h = recontact_by_hand.setdefault(hname, dict(impulse_n_s=0.0, peak_force_n=0.0, steps=0))
                            rec_h['impulse_n_s'] += h_fn * dt
                            if h_fn > rec_h['peak_force_n']:
                                rec_h['peak_force_n'] = h_fn
                            if h_fn > 1e-6:
                                rec_h['steps'] += 1
                        recontact_impulse_n_s += step_total_fn * dt
                        if step_total_fn > recontact_peak_force_n:
                            recontact_peak_force_n = step_total_fn
                            recontact_peak_time_s = float(times[pti])
            if pti < i1:
                w_step = snapshot_warnings(dp)
                mujoco.mj_step(model, dp)
                step_health = check_step_health(model, dp, w_step, float(actual_t[pti + 1]))
                if not step_health['ok']:
                    for wk, wv in step_health['warnings_triggered'].items():
                        probe_warnings[wk] = probe_warnings.get(wk, 0) + int(wv)
                    probe_health_status = step_health['status']
                    probe_failed_step = int(pti + 1)
                    break
                probe_valid_prefix += 1
        recontact_by_hand_out = {
            hname: dict(
                impulse_n_s=round(float(v['impulse_n_s']), 5),
                peak_force_n=round(float(v['peak_force_n']), 4),
                steps=int(v['steps']),
            )
            for hname, v in sorted(recontact_by_hand.items())
        }
        unstable = bool(end_pe > pos_lim_rel or end_re > rot_lim_rel or probe_health_status != 'ok')
        rel_rows.append(dict(
            entity=ent,
            prev_hands=spec['prev_hands'],
            source_frame=_src_frame(times[i_rel]),
            release_time_s=round(float(times[i_rel]), 4),
            init_source='reference_pose_fallback',
            coverage_status='diagnostic_fallback',
            report_only=True,
            blocks_publish=False,
            unaided_end_pos_err_mm=round(end_pe * 1000.0, 2),
            unaided_end_rot_err_rad=round(end_re, 4),
            unaided_end_lin_speed_m_s=round(end_lin_speed, 4),
            unaided_end_ang_speed_rad_s=round(end_ang_speed, 4),
            unaided_post_release_hand_contact_steps=int(snag_steps),
            post_release_recontact_impulse_n_s=round(recontact_impulse_n_s, 5),
            post_release_recontact_peak_force_n=round(recontact_peak_force_n, 4),
            post_release_recontact_time_s=round(recontact_peak_time_s, 4) if recontact_peak_time_s is not None else None,
            post_release_recontact_by_hand=recontact_by_hand_out,
            post_release_max_lin_speed_m_s=round(post_release_max_lin_speed, 4),
            post_release_max_ang_speed_rad_s=round(post_release_max_ang_speed, 4),
            probe_health_status=probe_health_status,
            warnings_triggered=probe_warnings,
            probe_failed_step=probe_failed_step,
            probe_valid_prefix_steps=int(probe_valid_prefix),
            stripped_force_peak_n=round(stripped_peak_n, 4),
            evidence_binding=make_evidence_binding(
                state_ref=state_ref,
                model_sha256=model_sha256,
                init_state_sha256=init_state_sha256,
                init_source='reference_pose_fallback',
                native_dt=dt,
                native_step_range=[int(i0), int(i1)],
                warnings_count=sum(probe_warnings.values()),
                object_forces_stripped=True,
            ),
            passed=not unstable,
        ))

    # 2. Full-episode open-loop unaided rollout diagnostic.
    free_ois = [oi for oi in range(n) if free[oi] and entities_list[oi] in object_tracks]
    unaided_init_sha256 = _set_reference_kinematic_state(
        model, dp, base_state=base_state, state_spec=state_spec,
        binding_hands=binding_hands, binding_objects=binding_objects,
        hand_tracks=hand_tracks, object_tracks=object_tracks,
        qref=qref, qadr=qadr, qvel_adr=qvel_adr, aids=aids,
        target_v=target_v, target_w=target_w, names=names, times=times, ti=0,
        object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
    )
    triage_geom_to_slot = {}
    for slot_i, oi in enumerate(free_ois):
        for g in environment[entities_list[oi]]:
            triage_geom_to_slot[int(g)] = (slot_i, oi)
    unaided_pos = np.zeros((k, len(free_ois)), dtype=np.float64)
    unaided_rot = np.zeros((k, len(free_ois)), dtype=np.float64)
    unaided_tilt = np.zeros((k, len(free_ois)), dtype=np.float64)
    unaided_yaw = np.zeros((k, len(free_ois)), dtype=np.float64)
    unaided_lin_speeds = np.zeros((k, len(free_ois)), dtype=np.float64)
    unaided_hand_forces = np.zeros((k, len(free_ois), h), dtype=np.float64)
    unaided_eval_n = 0
    unaided_health_status = 'ok'
    unaided_warnings = {}
    unaided_failed_step = None
    unaided_valid_prefix = 0
    unaided_stripped_peak_n = 0.0
    for pti in range(k):
        for hi, hand in enumerate(binding_hands):
            hpose = hand_tracks[hi].at_index(pti)
            dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
            dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(pti)
        if len(aids):
            dp.ctrl[aids] = qref[pti]
        st_info = strip_object_external_forces(model, dp, unaided_obj_body_ids)
        unaided_stripped_peak_n = max(unaided_stripped_peak_n, st_info['max_stripped_force_n'])
        w_fwd = snapshot_warnings(dp)
        mujoco.mj_forward(model, dp)
        fwd_health = check_step_health(model, dp, w_fwd, float(actual_t[pti]))
        if not fwd_health['ok']:
            for wk, wv in fwd_health['warnings_triggered'].items():
                unaided_warnings[wk] = unaided_warnings.get(wk, 0) + int(wv)
            unaided_health_status = fwd_health['status']
            unaided_failed_step = int(pti)
            break
        unaided_eval_n = pti + 1
        for slot_i, oi in enumerate(free_ois):
            ref_pose = object_tracks[entities_list[oi]].at_index(pti)
            act_pose = body_pose(dp, binding_objects[oi]['body_id'])
            unaided_pos[pti, slot_i] = float(np.linalg.norm(act_pose[:3, 3] - ref_pose[:3, 3]))
            rerr, terr, yerr = decompose_rotation_error_tilt_yaw(ref_pose[:3, :3], act_pose[:3, :3], up_vec)
            unaided_rot[pti, slot_i] = rerr
            unaided_tilt[pti, slot_i] = terr
            unaided_yaw[pti, slot_i] = yerr
            mujoco.mj_objectVelocity(model, dp, mujoco.mjtObj.mjOBJ_XBODY, binding_objects[oi]['body_id'], vel6, 0)
            unaided_lin_speeds[pti, slot_i] = float(np.linalg.norm(vel6[3:]))
        p_ncon = int(dp.ncon)
        if p_ncon:
            p_efc = dp.contact.efc_address[:p_ncon]
            p_g1 = dp.contact.geom1[:p_ncon]
            p_g2 = dp.contact.geom2[:p_ncon]
            for c_idx in range(p_ncon):
                if p_efc[c_idx] < 0:
                    continue
                g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                hit = triage_geom_to_slot.get(g1)
                if hit is not None:
                    slot_i, _ = hit
                    other = g2
                else:
                    hit = triage_geom_to_slot.get(g2)
                    if hit is None:
                        continue
                    slot_i, _ = hit
                    other = g1
                h_idx = int(geom_hand[other])
                if 0 <= h_idx < h:
                    mujoco.mj_contactForce(model, dp, c_idx, probe_scalar)
                    fn = max(0.0, float(probe_scalar[0]))
                    if fn > 0.0:
                        unaided_hand_forces[pti, slot_i, h_idx] += fn
        if pti < k - 1:
            w_step = snapshot_warnings(dp)
            mujoco.mj_step(model, dp)
            step_health = check_step_health(model, dp, w_step, float(actual_t[pti + 1]))
            if not step_health['ok']:
                for wk, wv in step_health['warnings_triggered'].items():
                    unaided_warnings[wk] = unaided_warnings.get(wk, 0) + int(wv)
                unaided_health_status = step_health['status']
                unaided_failed_step = int(pti + 1)
                break
            unaided_valid_prefix += 1

    unaided_rollout_binding = make_evidence_binding(
        state_ref=state_ref,
        model_sha256=model_sha256,
        init_state_sha256=unaided_init_sha256,
        init_source='reference_pose_fallback',
        native_dt=dt,
        native_step_range=[0, max(0, unaided_eval_n - 1)],
        warnings_count=sum(unaided_warnings.values()),
        object_forces_stripped=True,
    )
    unaided_summary = {}
    for slot_i, oi in enumerate(free_ois):
        ent_name = entities_list[oi]
        pe = unaided_pos[:unaided_eval_n, slot_i]
        re = unaided_rot[:unaided_eval_n, slot_i]
        te = unaided_tilt[:unaided_eval_n, slot_i]
        ye = unaided_yaw[:unaided_eval_n, slot_i]
        ls = unaided_lin_speeds[:unaided_eval_n, slot_i]
        hf = unaided_hand_forces[:unaided_eval_n, slot_i, :]
        st_m = stationary[:unaided_eval_n, oi]
        pos_ex = np.flatnonzero(pe > pos_lim)
        rot_ex = np.flatnonzero(re > rot_lim)
        stat_ex = np.flatnonzero(st_m & ((pe > stat_pos_limit) | (re > stat_rot_limit)))
        ph_rows = []
        post_release_recontacts = []
        ent_phases = phase_interaction_contract['entities'].get(ent_name, ())
        for ph_idx, ph in enumerate(ent_phases):
            t_lo, t_hi = float(ph['reference_times_s'][0]), float(ph['reference_times_s'][1])
            pmask = (times[:unaided_eval_n] >= t_lo - 1e-6) & (times[:unaided_eval_n] <= t_hi + 1e-6)
            pidx = np.flatnonzero(pmask)
            if not len(pidx):
                continue
            p_hands = sorted({row.get('hand') for row in (ph.get('hand_interactions') or ()) if row.get('hand')})
            prev_ph = ent_phases[ph_idx - 1] if ph_idx > 0 else None
            prev_ph_hands = (
                sorted({row.get('hand') for row in (prev_ph.get('hand_interactions') or ()) if row.get('hand')})
                if prev_ph is not None else []
            )
            mpe = float(np.max(pe[pidx])) * 1000.0
            mre = float(np.max(re[pidx]))
            mte = float(np.max(te[pidx]))
            mye = float(np.max(ye[pidx]))
            post_rel_rec = None
            if bool(ph.get('stationary')) and (not p_hands) and prev_ph_hands:
                post_rel_rec = _compute_post_release_recontact_summary(
                    pidx,
                    times=times,
                    dt=dt,
                    hands=hands_list,
                    hand_forces_ent=hf,
                    lin_speeds_ent=ls,
                    rot_errs_ent=re,
                    grace_steps=rel_snag_grace_steps,
                )
                if post_rel_rec is not None:
                    post_release_recontacts.append(dict(
                        reference_times_s=[round(t_lo, 4), round(t_hi, 4)],
                        prev_hands=prev_ph_hands,
                        **post_rel_rec,
                    ))
            if p_hands or mpe >= 12.0 or mre >= 0.18 or (post_rel_rec is not None and post_rel_rec['recontact_steps'] > 0):
                ph_entry = dict(
                    reference_times_s=[round(t_lo, 4), round(t_hi, 4)],
                    hands=p_hands,
                    stationary=bool(ph.get('stationary')),
                    max_pos_err_mm=round(mpe, 1),
                    max_rot_err_rad=round(mre, 3),
                    max_tilt_err_rad=round(mte, 3),
                    max_yaw_err_rad=round(mye, 3),
                )
                if post_rel_rec is not None:
                    ph_entry['post_release_recontact'] = post_rel_rec
                ph_rows.append(ph_entry)
        unaided_summary[ent_name] = dict(
            first_pos_exceed_s=round(float(times[int(pos_ex[0])]), 4) if len(pos_ex) else None,
            first_rot_exceed_s=round(float(times[int(rot_ex[0])]), 4) if len(rot_ex) else None,
            first_stationary_exceed_s=round(float(times[int(stat_ex[0])]), 4) if len(stat_ex) else None,
            max_pos_err_mm=round(float(np.max(pe)) * 1000.0, 1) if len(pe) else None,
            max_rot_err_rad=round(float(np.max(re)), 3) if len(re) else None,
            probe_health_status=unaided_health_status,
            warnings_triggered=dict(unaided_warnings),
            probe_failed_step=unaided_failed_step,
            probe_valid_prefix_steps=int(unaided_valid_prefix),
            stripped_force_peak_n=round(unaided_stripped_peak_n, 4) if math.isfinite(unaided_stripped_peak_n) else None,
            evidence_binding=dict(unaided_rollout_binding),
            post_release_recontacts=post_release_recontacts,
            phases=ph_rows[:6],
        )

    # 3. Full-episode non-halting privileged PD tracking scan + hand-to-static env contact scan.
    _set_reference_kinematic_state(
        model, dp, base_state=base_state, state_spec=state_spec,
        binding_hands=binding_hands, binding_objects=binding_objects,
        hand_tracks=hand_tracks, object_tracks=object_tracks,
        qref=qref, qadr=qadr, qvel_adr=qvel_adr, aids=aids,
        target_v=target_v, target_w=target_w, names=names, times=times, ti=0,
        object_body_ids=unaided_obj_body_ids, actual_times=actual_t,
    )
    free_objects_slot = {oi: oi for oi in range(n) if free[oi]}
    evidence = PreviewActuation(model, geom_entity, geom_hand, free_objects_slot, float(classification['contact_force_n']), near_band)
    near = NearGeometry(model, geom_entity, geom_hand, geom_region, list(range(n)))
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    inv_mass = np.empty_like(jacr)
    measured_direct = np.zeros(n, dtype=bool)
    actuated = np.zeros(n, dtype=bool)
    ex_streak = np.zeros(n, dtype=np.int64)
    ex_max_streak = np.zeros(n, dtype=np.int64)
    ex_steps = np.zeros(n, dtype=np.int64)
    ex_peak_ratio = np.zeros(n, dtype=np.float64)
    priv_scan = {
        entities_list[oi]: dict(
            first_exceed=None,
            exceed_steps=0,
            peak_pos_err_mm=0.0,
            peak_rot_err_rad=0.0,
            peak_assist_force_n=0.0,
        )
        for oi in free_ois
    }
    env_acc = {}
    priv_eval_n = 0
    for ti_i in range(k):
        strip_object_external_forces(model, dp, unaided_obj_body_ids)
        for hi, hand in enumerate(binding_hands):
            hpose = hand_tracks[hi].at_index(ti_i)
            dp.mocap_pos[hand['mocap_id']] = hpose[:3, 3]
            dp.mocap_quat[hand['mocap_id']] = hand_tracks[hi].quat_at_index(ti_i)
        if len(aids):
            dp.ctrl[aids] = qref[ti_i]
        mujoco.mj_forward(model, dp)
        if bool(np.any(dp.warning.number)):
            break
        priv_eval_n = ti_i + 1
        act_hand_f = evidence.update(dp, measured_direct)
        if act_hand_f.shape[0] < h:
            act_hand_f = np.pad(act_hand_f, ((0, h - act_hand_f.shape[0]), (0, 0)))
        near_mask = np.zeros((h, n), dtype=bool)
        for hi, hgeoms in enumerate(hand_geoms_list):
            for oi in free_ois:
                witness = near.closest(dp, hgeoms, environment[entities_list[oi]], near_band)
                if witness is not None and witness[0] <= near_band:
                    near_mask[hi, oi] = True
        actuated[:] = scripted_assistance(
            free, declared[ti_i], near_mask, act_hand_f,
            stationary=stationary[ti_i], ballistic=ballistic[ti_i],
            supported=phase_supported[ti_i],
        )
        for oi in free_ois:
            ent = entities_list[oi]
            obj_info = binding_objects[oi]
            bid = obj_info['body_id']
            cur = body_pose(dp, bid)
            err_p = target[ti_i, oi, :3, 3] - cur[:3, 3]
            err_r = Rotation.from_matrix(target[ti_i, oi, :3, :3] @ cur[:3, :3].T).as_rotvec()
            pe = float(np.linalg.norm(err_p))
            re = float(np.linalg.norm(err_r))
            rec = priv_scan[ent]
            rec['peak_pos_err_mm'] = max(rec['peak_pos_err_mm'], round(pe * 1000.0, 2))
            rec['peak_rot_err_rad'] = max(rec['peak_rot_err_rad'], round(re, 4))
            p_lim_s, r_lim_s, ex_reason = evaluate_object_tracking_step(
                pe, re, is_stationary=bool(stationary[ti_i, oi]), bounds=tracking_bounds, dt=dt,
                excursion_streak=ex_streak, excursion_steps=ex_steps, oi=oi,
                excursion_max_streak=ex_max_streak, excursion_peak_ratio=ex_peak_ratio,
            )
            if ex_reason is not None:
                rec['exceed_steps'] += 1
                if rec['first_exceed'] is None:
                    rec['first_exceed'] = dict(
                        native_step=int(ti_i),
                        time_s=round(float(times[ti_i]), 4),
                        source_frame=_src_frame(times[ti_i]),
                        reason=ex_reason,
                        stationary=bool(stationary[ti_i, oi]),
                        actuated=bool(actuated[oi]),
                        pos_err_mm=round(pe * 1000.0, 2),
                        rot_err_rad=round(re, 4),
                        pos_limit_mm=round(float(p_lim_s) * 1000.0, 1),
                        rot_limit_rad=round(float(r_lim_s), 3),
                    )
            if actuated[oi]:
                f_vec, t_vec, finite_ok = compute_privileged_object_wrench(
                    model, dp, bid, obj_info['body_ids'], err_p, err_r, target_v[ti_i, oi], target_w[ti_i, oi],
                    cfg=cfg, dt=dt, scalar=probe_scalar, jacp=jacp, jacr=jacr, inverse_mass=inv_mass,
                )
                if finite_ok:
                    dp.xfrc_applied[bid, :3] = f_vec
                    dp.xfrc_applied[bid, 3:] = t_vec
                    rec['peak_assist_force_n'] = max(rec['peak_assist_force_n'], round(float(np.linalg.norm(f_vec)), 3))
        if actuated.any():
            mujoco.mj_forwardSkip(model, dp, mujoco.mjtStage.mjSTAGE_VEL, 0)
        p_ncon = int(dp.ncon)
        if p_ncon and static_geom_to_ent:
            p_efc = dp.contact.efc_address[:p_ncon]
            p_g1 = dp.contact.geom1[:p_ncon]
            p_g2 = dp.contact.geom2[:p_ncon]
            step_env = {}
            for c_idx in range(p_ncon):
                if p_efc[c_idx] < 0:
                    continue
                g1, g2 = int(p_g1[c_idx]), int(p_g2[c_idx])
                h1, h2 = int(geom_hand[g1]), int(geom_hand[g2])
                if h1 >= 0 and g2 in static_geom_to_ent:
                    hg, env_ent = g1, static_geom_to_ent[g2]
                    h_idx = h1
                elif h2 >= 0 and g1 in static_geom_to_ent:
                    hg, env_ent = g2, static_geom_to_ent[g1]
                    h_idx = h2
                else:
                    continue
                mujoco.mj_contactForce(model, dp, c_idx, probe_scalar)
                fn = max(0.0, float(probe_scalar[0]))
                if fn <= 0.05:
                    continue
                r_idx = int(geom_region[hg])
                rname = REGIONS[r_idx] if 0 <= r_idx < len(REGIONS) else 'other'
                ekey = (hands_list[h_idx], rname, model.geom(hg).name or str(hg), env_ent)
                step_env[ekey] = step_env.get(ekey, 0.0) + fn
            for ekey, fn in step_env.items():
                acc = env_acc.setdefault(ekey, dict(peak_n=0.0, peak_t=float(times[ti_i]), steps=0))
                acc['steps'] += 1
                if fn > acc['peak_n']:
                    acc['peak_n'] = fn
                    acc['peak_t'] = float(times[ti_i])
        if ti_i < k - 1:
            mujoco.mj_step(model, dp)

    env_contacts = [
        dict(
            hand=ek[0],
            region=ek[1],
            geom=ek[2],
            env_entity=ek[3],
            peak_force_n=round(acc['peak_n'], 3),
            peak_time_s=round(acc['peak_t'], 4),
            active_duration_s=round(acc['steps'] * dt, 4),
        )
        for ek, acc in env_acc.items()
    ]
    env_contacts.sort(key=lambda r: -r['peak_force_n'])
    env_contacts = env_contacts[:6]

    flagged_issues = []
    for ent, rec in priv_scan.items():
        if rec['first_exceed'] is not None:
            flagged_issues.append(dict(kind='privileged_tracking_exceed', entity=ent, **rec['first_exceed']))
    for row in liftoff_rows:
        if not row['passed']:
            flagged_issues.append(dict(
                kind='unaided_liftoff_infeasible',
                entity=row['entity'],
                source_frame=row['source_frame'],
                time_s=row['release_time_s'],
                actual_lift_mm=row['unaided_actual_lift_mm'],
                ref_lift_mm=row['ref_lift_mm'],
                end_pos_err_mm=row['unaided_end_pos_err_mm'],
                post_support_load_n=row['unaided_post_support_load_n'],
            ))
    for row in sup_rows:
        if not row['passed']:
            flagged_issues.append(dict(
                kind='unaided_supported_contact_infeasible',
                entity=row['entity'],
                hands=row['hands'],
                source_frame=row['source_frame'],
                time_s=row['onset_time_s'],
                max_pos_err_mm=row['unaided_max_pos_err_mm'],
                hand_contact_fraction=row['unaided_hand_contact_fraction'],
            ))
    for row in rel_rows:
        if not row['passed']:
            flagged_issues.append(dict(
                kind='unaided_release_unstable',
                entity=row['entity'],
                source_frame=row['source_frame'],
                time_s=row['release_time_s'],
                end_pos_err_mm=row['unaided_end_pos_err_mm'],
                end_rot_err_rad=row['unaided_end_rot_err_rad'],
            ))

    skipped_transition_counts, skipped_by_kind = _summarize_skipped_transitions(skipped_transitions)
    probe_coverage = dict(
        stopped_early=bool(priv_eval_n < k),
        measured_native_samples=int(priv_eval_n),
        total_native_samples=int(k),
        full_episode_reference_s=round(float(times[-1]), 4),
        liftoff=dict(
            expected=len(liftoff_specs),
            diagnostic_fallback=len(liftoff_rows),
            skipped=int(skipped_by_kind['liftoff']),
            failed_or_flagged=sum(1 for r in liftoff_rows if not r['passed']),
        ),
        supported_contact=dict(
            expected=len(supported_contact_specs),
            diagnostic_fallback=len(sup_rows),
            skipped=int(skipped_by_kind['supported_contact']),
            failed_or_flagged=sum(1 for r in sup_rows if not r['passed']),
        ),
        release_stability=dict(
            expected=len(release_stability_specs),
            diagnostic_fallback=len(rel_rows),
            skipped=int(skipped_by_kind['release_stability']),
            failed_or_flagged=sum(1 for r in rel_rows if not r['passed']),
        ),
        skipped_transitions=skipped_transitions,
        skipped_transition_counts=skipped_transition_counts,
        total_skipped_transitions=int(len(skipped_transitions)),
        unaided_rollout_evaluated=bool(unaided_summary),
    )
    unmeasured_region_hands = [hands_list[hi] for hi in range(len(hands_list)) if hi not in bound_region_hands]
    if not unmeasured_region_hands:
        region_binding_status = 'measured'
    elif bound_region_hands:
        region_binding_status = 'partial'
    else:
        region_binding_status = 'unmeasured'
    return dict(
        schema='stage3_baseline_triage.v1',
        status='ok',
        diagnostic_only=True,
        init_source='reference_pose_fallback',
        region_binding_status=region_binding_status,
        unmeasured_region_hands=unmeasured_region_hands,
        note='Report-only full-episode baseline triage on frozen Stage 2 state; formal rehearse_and_verify remains authoritative.',
        wall_time_s=round(_time.monotonic() - t0_wall, 3),
        probe_coverage=probe_coverage,
        flagged_issues=flagged_issues[:10],
        privileged_tracking_scan=priv_scan,
        dynamic_env_contacts=env_contacts,
        liftoff_feasibility=liftoff_rows,
        supported_contact_feasibility=sup_rows,
        release_stability_feasibility=rel_rows,
        unaided_rollout_summary=unaided_summary,
    )
