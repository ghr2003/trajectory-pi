"""Forecast participating hands in one physical scene and replay a selected prefix."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .common import GateError, arrays, digest, finite_array, identifier, load_clip, read_json, resolve, se3, sha256, write_json
from .model import Binding, PoseSampler, body_pose, descendants
from .observations import relations
from .bimanual_clock import ReferenceClock, ClockPlan
from .command_plan import CompiledPlan, load_plan, save_plan, slice_plan


_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def require(condition, reason):
    if not condition:
        raise GateError(reason)


def state_hash(state):
    return hashlib.sha256(state.astype('<f8', copy=False).tobytes()).hexdigest()


def load_formal_reset(binding, reference, base):
    """Validate and restore the one calibrated integration state for any native consumer."""
    model, data = binding.model, binding.data
    path = resolve(base, reference['path'])
    require(sha256(path) == reference['sha256'], 'formal_reset_receipt_hash_mismatch')
    receipt = read_json(path)
    require(receipt['schema'] == 'reference_bundle.formal_reset.v1'
            and receipt['mujoco_version'] == mujoco.__version__
            and receipt['compiled_model_sha256'] == binding.model_hash
            and receipt['state_spec'] == 'mjSTATE_INTEGRATION'
            and type(receipt['native_step']) is int and receipt['native_step'] == 0
            and receipt['assistance'] == 'none', 'formal_reset_model_or_contract_mismatch')
    archive = resolve(path.parent, receipt['arrays']['path'])
    require(sha256(archive) == receipt['arrays']['sha256'], 'formal_reset_arrays_hash_mismatch')
    saved = arrays(archive)
    require(set(saved) == {'integration_state'}, 'formal_reset_array_fields')
    state = saved['integration_state']
    require(state.dtype.str == '<f8' and state.shape == (mujoco.mj_stateSize(model, _STATE),)
            and np.isfinite(state).all(), 'formal_reset_state_layout')
    require(state_hash(state) == receipt['state_sha256'], 'formal_reset_state_hash_mismatch')
    mujoco.mj_resetData(model, data)
    mujoco.mj_setState(model, data, state, _STATE)
    mujoco.mj_forward(model, data)
    mujoco.mj_setState(model, data, state, _STATE)
    require(data.time == 0. and not np.any(data.qvel) and not np.any(data.qacc_warmstart)
            and not np.any(data.xfrc_applied) and not np.any(data.qfrc_applied),
            'formal_reset_has_time_velocity_or_external_force')
    restored = np.empty_like(state)
    mujoco.mj_getState(model, data, restored, _STATE)
    require(np.array_equal(restored, state), 'formal_reset_restore_changed_state')
    return receipt


class Scene:
    def __init__(self, clip, config, reference):
        meta, source = load_clip(clip)
        require(1 <= len(meta['hands']) <= 2 and len(set(meta['hands'])) == len(meta['hands'])
                and set(meta['hands']) <= {'left', 'right'}, 'one_or_two_participating_hands_required')
        cfg = read_json(config)
        self.config = cfg
        self.b = b = Binding(cfg['model'], Path(config).parent, meta)
        self.m, self.d = b.model, b.data
        self.dt = float(self.m.opt.timestep)
        sim = cfg['simulation']
        require(self.m.opt.disableflags == 0 and
                np.allclose(self.m.opt.gravity, [0, 0, -9.81], atol=.02) and
                0 < self.dt <= sim['max_timestep_s'], 'unsupported_simulation_settings')
        ref = arrays(reference)
        joint_order = [self.m.joint(int(j)).name for j in b.jids]
        require(str(ref['binding_identity']) == b.identity and ref['joint_names'].tolist() == joint_order,
                'retarget_model_or_joint_order_mismatch')
        require(np.array_equal(ref['timestamps'], source['timestamps']), 'reference_clock_mismatch')
        self.t = ref['timestamps'] - ref['timestamps'][0]
        roots = se3(ref['root_pose'])
        require(roots.shape == (len(self.t), len(b.hands), 4, 4), 'participating_reference_roots_missing')
        self.q = finite_array(ref['q_command'], (len(self.t), len(joint_order)), 'q_command')
        self.q_nominal = self.q.copy()
        self.q_video = finite_array(ref['q_video'], self.q.shape, 'q_video')
        self.roots_video = se3(ref['root_pose_video'])
        require(self.roots_video.shape == roots.shape, 'video_root_shape')
        self.hand_confidence = finite_array(source['hand_confidence'], (len(self.t), len(b.hands)), 'hand_confidence')
        self.confidence_object_ids = tuple(meta['objects'])
        self.object_confidence = finite_array(source['object_confidence'], (len(self.t), len(self.confidence_object_ids)), 'object_confidence')
        require(np.all((self.hand_confidence >= 0) & (self.hand_confidence <= 1)) and
                np.all((self.object_confidence >= 0) & (self.object_confidence <= 1)), 'confidence_range')
        self.contact_joint_gate = ref['contact_joint_gate']
        require(self.contact_joint_gate.dtype == bool and self.contact_joint_gate.shape == self.q.shape, 'contact_joint_gate_shape')
        from .coupling_modes import load_contract
        self.coupling_contract, self.coupling_arrays = load_contract(cfg['coupling_contract'], model_hash=b.model_hash)
        require(self.coupling_contract['formal_reset'] == cfg['formal_reset'], 'coupling_reset_identity')
        require(self.coupling_contract['hands'] == meta['hands'] and self.coupling_contract['entities'] == meta['objects'], 'coupling_entity_order')
        self.coupling = self.coupling_arrays
        self.capture_entities = self.coupling_contract['capture_entities']
        from .phase_interactions import PHASE_SCHEMA, bind_surface_lanes, surface_bodies
        phase = self.coupling_contract.get('phase_interaction_contract')
        require(isinstance(phase, dict) and phase.get('schema') == PHASE_SCHEMA, 'canonical_phase_contract_required')
        self.phase_gap_bindings = bind_surface_lanes(self.m, self.coupling_contract, phase)
        self.phase_surface_body_ids = surface_bodies(self.phase_gap_bindings)
        self.lower, self.upper = b.limits('lower'), b.limits('upper')
        self.q = np.clip(self.q, self.lower, self.upper)
        self.roots = [PoseSampler(self.t, roots[:, i]) for i in range(len(b.hands))]
        self.hands = {h['side']: i for i, h in enumerate(b.hands)}
        self.step_budget = sim['max_steps']
        self.settle_s = sim['settle_s']
        self.start_clock = ReferenceClock(self.t[-1])
        self.max_step = self.clock_limit(self.start_clock)
        self.inputs = dict(clip=sha256(Path(clip)/'clip.json'), trajectory=meta['trajectory_sha256'],
                           config=sha256(config), reference=sha256(reference), model=b.identity,
                           runner=sha256(__file__), binding_code=sha256(Path(__file__).with_name('model.py')))
        self.inputs['coupling_contract'] = cfg['coupling_contract']['sha256']
        self.inputs['observation_code'] = sha256(Path(__file__).with_name('observations.py'))
        self.inputs['clock_code'] = sha256(Path(__file__).with_name('bimanual_clock.py'))
        self.inputs['command_code'] = sha256(Path(__file__).with_name('command_plan.py'))
        report_path = Path(reference).with_name('report.json')
        if report_path.is_file():
            report = read_json(report_path)
            for key, actual in [('source_clip_sha256', self.inputs['clip']),
                                ('input_trajectory_sha256', self.inputs['trajectory']),
                                ('config_sha256', self.inputs['config'])]:
                if key in report:
                    require(report[key] == actual, 'reference_report_mismatch:' + key)
            expected = report.get('artifacts', {}).get(Path(reference).name)
            if expected:
                require(expected == self.inputs['reference'], 'reference_report_hash_mismatch')
        self.load_formal_reset(cfg['formal_reset'], Path(config).parent)
        self.identity = digest(self.inputs)
        self.reset = self.snapshot()
        self.owners = {i: h['side'] for h in b.hands for i in h['body_ids']}
        self.owners.update({i: 'object:' + o['id'] for o in b.objects for i in o['body_ids']})
        self.observed_entities = list(b.objects)
        for entry in b.config.get('observed_static_entities',[]):
            require(entry['id'] not in {o['id'] for o in self.observed_entities},'duplicate_observed_entity')
            body = self.m.body(entry['body']).id
            bodies = descendants(self.m,body)
            require(body>0 and not set(bodies).intersection(self.owners)
                    and not any(self.m.jnt_bodyid[j] in bodies for j in range(self.m.njnt))
                    and not any(self.m.body_mocapid[i]>=0 for i in bodies),'observed_static_entity_not_static')
            self.observed_entities.append(dict(entry,body_id=body,body_ids=bodies,free_id=None))
            self.owners.update({i:'object:'+entry['id'] for i in bodies})
        self._body_names = tuple(self.m.body(i).name for i in range(self.m.nbody))
        self._geom_names = tuple(self.m.geom(i).name for i in range(self.m.ngeom))
        self._jacp_buf = np.zeros((3, self.m.nv), dtype=np.float64)
        self._contact_force_buf = np.zeros(6, dtype=np.float64)
        self._obj_vel_buf = np.zeros(6, dtype=np.float64)

    def load_formal_reset(self, reference, base):
        receipt = load_formal_reset(self.b, reference, base)
        self.inputs['formal_reset'] = reference['sha256']
        self.inputs['formal_reset_state'] = receipt['state_sha256']

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.m, _STATE))
        mujoco.mj_getState(self.m, self.d, state, _STATE)
        require(np.isfinite(state).all(), 'nonfinite_integration_state')
        return state

    def restore(self, state):
        # Rebuild geometry/contacts while retaining the exact stored solver warm start.
        mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_setState(self.m, self.d, state, _STATE)
        mujoco.mj_forward(self.m, self.d)
        mujoco.mj_setState(self.m, self.d, state, _STATE)

    def clock_limit(self, clock):
        return min(self.step_budget, math.ceil(min(clock.end_s+self.settle_s, self.step_budget*self.dt) / self.dt))

    def checkpoint_clock(self, end, state):
        clock = (ClockPlan.from_dict(end['clock_plan']) if end.get('schema')=='bimanual.executed_checkpoint.v2'
                 else ReferenceClock(self.t[-1], end['slowdowns']))
        step = end['native_step']
        require(type(step) is int and 0 <= step <= self.clock_limit(clock), 'invalid_checkpoint_step')
        require(end['clock_sha256'] == digest([self.identity, step, state_hash(state), clock.segments])
                and abs(end['reference_time_s']-clock.at(step*self.dt)) < 1e-7, 'changed_checkpoint_clock')
        return clock

    def start(self, request, query_dir):
        self.query_dir=Path(query_dir)
        if 'start' not in request:
            self.start_clock = ReferenceClock(self.t[-1])
            return 0, self.reset
        start = request['start']
        require(isinstance(start, dict) and set(start) == {'checkpoint'}, 'expected_executed_checkpoint')
        end = read_json(query_dir / start['checkpoint'])
        require(end.get('schema') in ('bimanual.executed_checkpoint.v1','bimanual.executed_checkpoint.v2') and
                end.get('identity') == self.identity, 'different_execution_or_checkpoint_type')
        step = end['native_step']
        state = finite_array(end['integration_state'], self.reset.shape, 'integration_state')
        require(state_hash(state) == end['state_sha256'], 'changed_checkpoint_state')
        self.start_clock = self.checkpoint_clock(end, state)
        self.restore(state)
        require(abs(self.d.time - step*self.dt) < 1e-7, 'checkpoint_clock_mismatch')
        return step, state

    def branch_plan(self, branch, start, count):
        if isinstance(branch,dict) and 'command_plan' in branch:
            require(set(branch)<={'command_plan','steps','verified_prefix_steps'},'unknown_v2_branch_fields')
            plan=load_plan(branch['command_plan'],self.query_dir,scene=self,expected_start=start,count=count)
            require(abs(plan.arrays['reference_time_s'][0]-self.start_clock.at(start*self.dt))<1e-8,'command_start_reference_mismatch')
            expected=plan.manifest['binding'].get('start_state_digest')
            require(expected is not None and expected==self.execution_start_digest,'command_start_state_mismatch')
            return plan,plan.clock
        require(isinstance(branch, dict) and set(branch) <= {'offsets', 'slowdowns'}, 'invalid_branch_fields')
        if 'slowdowns' in branch:
            require(isinstance(branch['slowdowns'], list), 'slowdowns_must_be_a_list')
        clock = self.start_clock.branch(branch.get('slowdowns'), start*self.dt)
        require(start+count <= self.clock_limit(clock), 'forecast_outside_branch_duration')
        return self.offsets({'offsets': branch.get('offsets', [])}, count), clock

    def offsets(self, branch, count):
        require(isinstance(branch, dict) and not set(branch) - {'offsets'}, 'invalid_branch_fields')
        edits = []
        for e in branch.get('offsets', []):
            channel = e['channel']
            require(channel in ('joint', 'wrist_translation_world_m', 'wrist_rotation_world_rad'),
                    'unknown_control_channel')
            keys = {'channel', 'side', 'knots'}
            if channel == 'joint':
                keys.add('joint')
            require(keys <= set(e) <= keys | {'clock'}, 'invalid_offset_fields')
            clock = e.get('clock', 'native_step')
            require(clock in ('native_step', 'reference_s'), 'unknown_offset_clock')
            side = self.hands[e['side']]
            h = self.b.hands[side]
            j = (h['slice'].start + h['joint_names'].index(e['joint'])) if channel == 'joint' else None
            knots = e['knots']
            times = [k[0] for k in knots]
            if clock == 'reference_s':
                require(len(times) >= 2 and all(type(t) in (int, float) and math.isfinite(t) for t in times)
                        and 0 <= times[0] < times[-1] <= self.t[-1] and np.all(np.diff(times) > 0),
                        'reference_offset_knots_must_increase_within_reference')
            else:
                require(len(times) >= 2 and times[0] == 0 and times[-1] == count and
                        all(type(t) is int for t in times) and np.all(np.diff(times) > 0),
                        'knots_must_span_forecast')
            shape = (len(times),) if channel == 'joint' else (len(times), 3)
            vals = finite_array([k[1] for k in knots], shape, 'offset_knots')
            edits.append((channel, side, j, clock, times, vals.reshape(len(times), -1)))
        return edits

    def apply_offsets(self, roots, q, edits, local, reference_time=None):
        for channel, side, joint, clock, times, values in edits:
            sample = local if clock == 'native_step' else reference_time
            require(sample is not None, 'reference_time_required_for_offset')
            offset = np.array([np.interp(sample, times, col) for col in values.T])
            if channel == 'joint':
                q[joint] += offset[0]
            elif channel == 'wrist_translation_world_m':
                roots[side, :3, 3] += offset
            else:
                roots[side, :3, :3] = Rotation.from_rotvec(offset).as_matrix() @ roots[side, :3, :3]
        require(np.all(q >= self.lower) and np.all(q <= self.upper), 'joint_command_outside_bound_model')

    def command(self, edits, local, reference_time=None):
        if isinstance(edits,CompiledPlan):
            return self.apply_compiled(edits,local-1)
        now = float(self.d.time) if reference_time is None else reference_time
        q = np.array([np.interp(now, self.t, col) for col in self.q.T])
        roots = np.array([s.at(now) for s in self.roots])
        self.apply_offsets(roots, q, edits, local, now)
        self.b.command(roots, q)
        return dict(root_pose=roots.tolist(), q_command=q.tolist())

    def apply_compiled(self, plan, index):
        value=plan.command(index);p=value['wrist_position_world_m'];q=value['wrist_quaternion_wxyz'];u=value['actuator_target']
        require(bool(plan.arrays['control_valid'][index]),'invalid_compiled_control')
        for i,h in enumerate(self.b.hands):
            self.d.mocap_pos[h['mocap_id']]=p[i].astype('float64')
            self.d.mocap_quat[h['mocap_id']]=q[i].astype('float64')
        self.d.ctrl[:]=u.astype('float64')
        roots=np.tile(np.eye(4),(len(p),1,1));roots[:,:3,3]=p
        roots[:,:3,:3]=Rotation.from_quat(q[:,[1,2,3,0]].astype('float64')).as_matrix()
        return dict(root_pose=roots.tolist(),q_command=u[self.b.aids].astype('float64').tolist(),
                    actuator_target=u.astype('float64').tolist(),wrist_position_world_m=p.astype('float64').tolist(),
                    wrist_quaternion_wxyz=q.astype('float64').tolist(),compiled_digest=plan.digest,command_index=index)

    def observe(self):
        d, m = self.d, self.m
        require(not any(w.number for w in d.warning), 'simulation_warning')
        body_names = getattr(self, '_body_names', None)
        if body_names is None:
            body_names = tuple(m.body(i).name for i in range(m.nbody))
            self._body_names = body_names
        geom_names = getattr(self, '_geom_names', None)
        if geom_names is None:
            geom_names = tuple(m.geom(i).name for i in range(m.ngeom))
            self._geom_names = geom_names
        jacp = getattr(self, '_jacp_buf', None)
        if jacp is None or jacp.shape != (3, m.nv):
            jacp = np.zeros((3, m.nv), dtype=np.float64)
            self._jacp_buf = jacp
        force = getattr(self, '_contact_force_buf', None)
        if force is None or force.shape != (6,):
            force = np.zeros(6, dtype=np.float64)
            self._contact_force_buf = force
        vel_buf = getattr(self, '_obj_vel_buf', None)
        if vel_buf is None or vel_buf.shape != (6,):
            vel_buf = np.zeros(6, dtype=np.float64)
            self._obj_vel_buf = vel_buf
        contacts = []
        for i, c in enumerate(d.contact[:d.ncon]):
            force.fill(0.0)
            mujoco.mj_contactForce(m, d, i, force)
            g1, g2 = int(c.geom1), int(c.geom2)
            bodies = [int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])]
            point_velocities = []
            for body in bodies:
                mujoco.mj_jac(m, d, jacp, None, c.pos, body)
                point_velocities.append(jacp @ d.qvel)
            relative_velocity = point_velocities[1] - point_velocities[0]
            tangential_velocity = relative_velocity - c.frame[:3] * np.dot(c.frame[:3], relative_velocity)
            contacts.append(dict(owners=[self.owners.get(b, 'environment') for b in bodies],
                                 bodies=[body_names[b] for b in bodies],
                                 geoms=[geom_names[g1], geom_names[g2]],
                                 geom_ids=[g1, g2],
                                 position_world_m=c.pos.tolist(),
                                 tangential_relative_velocity_world_m_s=tangential_velocity.tolist(),
                                 body_local_points_m=[(d.xmat[b].reshape(3,3).T@(c.pos-d.xpos[b])).tolist() for b in bodies],
                                 body_local_normals=[(d.xmat[b].reshape(3,3).T@(c.frame[:3]*(1 if j==0 else -1))).tolist() for j,b in enumerate(bodies)],
                                 frame=c.frame.tolist(), force_torque_contact=force.tolist(),
                                 active_constraint=bool(c.efc_address >= 0),
                                 normal_force_n=float(force[0]), signed_distance_m=float(c.dist)))
        def velocities(body):
            vel_buf.fill(0.0)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, vel_buf, 0)
            return dict(angular_velocity_world_rad_s=vel_buf[:3].tolist(),
                        linear_velocity_world_m_s=vel_buf[3:].tolist())
        hands = {h['side']: dict(root_pose=body_pose(d, h['body_id']).tolist(),
                                 **velocities(h['body_id']),
                                 joint_names=h['joint_names'],
                                 q_actual=d.qpos[h['qadr']].tolist(),
                                 joint_velocity_rad_s=d.qvel[h['vadr']].tolist(),
                                 actuator_force_nm=d.actuator_force[h['aids']].tolist(),
                                 q_command=d.ctrl[h['aids']].tolist()) for h in self.b.hands}
        from .wrist_wrench import observe as wrist_wrench
        for hand in self.b.hands:hands[hand['side']]['weld_wrench']=wrist_wrench(self.m,self.d,hand)
        objects = {o['id']: body_pose(d, o['body_id']).tolist() for o in self.b.objects}
        object_states = {o['id']:dict(root_pose=body_pose(d,o['body_id']).tolist(),
                                    **velocities(o['body_id'])) for o in self.observed_entities}
        pair_distances={}
        if getattr(self,'measurement_pairs',None):
            from .geometry_oracle import GeometryOracle
            if not hasattr(self,'_geometry_oracle'):self._geometry_oracle=GeometryOracle(self)
            oracle=self._geometry_oracle
            pair_distances={p['pair_id']:oracle.native_pair(p['geom_a'],p['geom_b']) for p in self.measurement_pairs}
        coupling_states={name:dict(root_pose=body_pose(d,row['body_id']).tolist(), **velocities(row['body_id'])) for name,row in self.capture_entities.items()}
        phase_surface = {}
        if self.phase_gap_bindings:
            phase_surface['phase_surface_body_poses'] = np.stack(
                [body_pose(d, body) for body in self.phase_surface_body_ids]).tolist()
        return dict(**phase_surface,coupling_states=coupling_states,time_s=float(d.time), hands=hands, objects=objects, object_states=object_states,
                    geometry_pair_distances=pair_distances,
                    contacts=contacts, hand_object_relations=relations(hands,object_states,contacts),
                    observation_phase='post_forward_view')

    def run(self, state, start, count, edits, clock=None):
        self.restore(state)
        self.measurement_pairs=edits.manifest['provenance'].get('measurement_pairs',[]) if isinstance(edits,CompiledPlan) else []
        clock = self.start_clock if clock is None else clock
        start_time = float(self.d.time)
        for local in range(count + 1):
            command = None
            if local:
                target_time = clock.at(self.d.time)
                command = self.command(edits, local, target_time)
                command['reference_time_s'] = target_time
                require(not np.any(self.d.xfrc_applied) and not np.any(self.d.qfrc_applied),'pass2_external_assistance_forbidden')
                mujoco.mj_step(self.m, self.d)
                mujoco.mj_forward(self.m, self.d)
                require(not any(w.number for w in self.d.warning), 'simulation_warning')
                expected_time = start_time + local * self.dt
                require(math.isfinite(float(self.d.time)) and abs(float(self.d.time) - expected_time) <= 1e-6, 'simulation_warning')
            yield dict(native_step=start+local, reference_time_s=clock.at(self.d.time), state_sha256=state_hash(self.snapshot()),
                       observation=self.observe(), applied_command=command)


def describe(clip, config, reference):
    s = Scene(clip, config, reference)
    return dict(schema='bimanual.describe.v1', identity=s.identity, inputs=s.inputs,
                step_dt_s=s.dt, max_native_step=s.max_step,
                max_retimed_native_step=s.step_budget, reference_duration_s=s.t[-1],
                local_timing=dict(branch_field='slowdowns', optimizer_field='timings',
                    segment_fields=['start_s', 'end_s', 'duration_scale'], units='reference seconds, whole segment duration multiplier',
                    continuation='Omit to inherit. An explicit list sets future segments and preserves a segment already underway.'),
                offset_clocks=dict(default='native_step', native_step='Local window steps from 0 through steps',
                    reference_s='Seconds from the reference start, sampled with the wrist and joint targets. '
                                'Values outside the knots hold their nearest endpoint.'),
                hands={h['side']: h['joint_names'] for h in s.b.hands},
                root_pose_order=[h['side'] for h in s.b.hands],
                objects=[o['id'] for o in s.b.objects],
                channels=['joint', 'wrist_translation_world_m', 'wrist_rotation_world_rad'],
                observations=['hands', 'objects', 'contacts'])


def inputs(clip, config, reference, query, *, request=None, scene_override=None):
    if scene_override is not None:
        require(
            (isinstance(Scene, type) and isinstance(scene_override, Scene))
            or (
                hasattr(scene_override, 'identity')
                and hasattr(scene_override, 'inputs')
                and hasattr(scene_override, 'start')
                and hasattr(scene_override, 'step_budget')
            ),
            'invalid_scene_override',
        )
        override_inputs = getattr(scene_override, 'inputs', None)
        require(
            isinstance(override_inputs, dict) and bool(getattr(scene_override, 'identity', None)),
            'invalid_scene_override_identity',
        )
        if clip is not None and config is not None and reference is not None:
            clip_p = Path(clip) / 'clip.json'
            cfg_p = Path(config)
            ref_p = Path(reference)
            if clip_p.is_file() and cfg_p.is_file() and ref_p.is_file():
                require(override_inputs.get('clip') == sha256(clip_p), 'scene_override_clip_mismatch')
                require(override_inputs.get('config') == sha256(cfg_p), 'scene_override_config_mismatch')
                require(override_inputs.get('reference') == sha256(ref_p), 'scene_override_reference_mismatch')
        scene = scene_override
    else:
        scene = Scene(clip, config, reference)
    request = read_json(query) if request is None else request
    require(set(request) <= {'schema','steps','start','branches','verified_prefix_steps'}, 'unknown_bimanual_request_field')
    require(request['schema']=='bimanual.query.v2','canonical_command_query_required')
    steps = request['steps']
    start, state = scene.start(request, Path(query).resolve().parent)
    scene.execution_start_digest=state_hash(state)
    require(type(steps) is int and 0 < steps <= scene.step_budget-start, 'forecast_outside_episode')
    require(all(type(v) is int and 0<v<=steps for v in request.get('verified_prefix_steps',[])),'invalid_verified_prefix_boundaries')
    require(not request.get('verified_prefix_steps') or request.get('schema')=='bimanual.query.v2','verified_states_require_canonical_commands')
    require(isinstance(request['branches'], dict) and request['branches'], 'named_branches_required')
    for name,branch in request['branches'].items():
        identifier(name)
        require(isinstance(branch,dict) and 'command_plan' in branch
                and set(branch)<={'command_plan','steps','verified_prefix_steps'},'canonical_command_required')
        branch_steps=branch.get('steps',steps)
        require(type(branch_steps) is int and 0<branch_steps<=steps,'invalid_branch_steps')
        require(all(type(v) is int and 0<v<=branch_steps for v in branch.get('verified_prefix_steps',
                    request.get('verified_prefix_steps',[]))),'invalid_verified_prefix_boundaries')
    return scene, request, start, state


def stage(output):
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out, tempfile.TemporaryDirectory(dir=out.parent, prefix='.bimanual-')


def complete_checkpoint(scene,native_step,clock,plan,reference_time_s):
    """One full-state serializer for execution and native verification boundaries."""
    state=scene.snapshot()
    end=dict(schema='bimanual.executed_checkpoint.v1',identity=scene.identity,slowdowns=clock.segments,reference_time_s=reference_time_s,
        state_specification=dict(api='mjSTATE_INTEGRATION',bitmask=int(_STATE),size=len(state),mujoco_version=mujoco.__version__,model_sha256=scene.b.model_hash),
        clock_sha256=digest([scene.identity,native_step,state_hash(state),clock.segments]),native_step=native_step,
        actual_time_s=float(scene.d.time),time_s=float(scene.d.time),state_sha256=state_hash(state),integration_state=state.tolist())
    if isinstance(plan,CompiledPlan):
        end.update(schema='bimanual.executed_checkpoint.v2',clock_plan=clock.to_dict(),command_compiled_digest=plan.digest,
            control_boundary=dict(ctrl=scene.d.ctrl.tolist(),mocap_pos=scene.d.mocap_pos.tolist(),mocap_quat=scene.d.mocap_quat.tolist()))
    return end


def boundary_anchored_tail(scene, reference_scene, plan, steps, end, binding, timing):
    """Extend the committed control boundary using only frozen nominal motion."""
    from .command_plan import compile_arrays

    t_actual=float(end['actual_time_s'])
    t_ref=float(end['reference_time_s'])
    ref_end=float(reference_scene.t[-1])
    remaining=ref_end-t_ref
    count=0
    if remaining>1e-9:
        lower=max(scene.dt,timing['duration_min_s']-t_actual,remaining/timing['max_rate'])
        upper=timing['duration_max_s']-t_actual
        if timing['min_rate']>0:upper=min(upper,remaining/timing['min_rate'])
        require(lower<=upper+1e-9,'continuation_timing_interval_empty')
        duration=min(max(remaining,lower),upper)
        count=max(1,math.ceil(duration/scene.dt-1e-10))
        require(lower-1e-9<=count*scene.dt<=upper+1e-9,'continuation_timing_off_native_grid')
    actual=t_actual+np.arange(count+1)*scene.dt
    reference=np.linspace(t_ref,ref_end,count+1) if count else np.array([t_ref])
    clock=ClockPlan([dict(actual_start_s=t_actual,actual_end_s=float(actual[-1]),
                         reference_start_s=t_ref,reference_end_s=float(reference[-1]))],
                    parent_clock_ref={'sha256':plan.clock.digest()})
    mocaps=[h['mocap_id'] for h in scene.b.hands]
    aids=scene.b.aids
    positions=np.empty((count,len(mocaps),3))
    quaternions=np.empty((count,len(mocaps),4))
    controls=np.empty((count,scene.m.nu))
    boundary=end['control_boundary']
    previous_p=np.asarray(boundary['mocap_pos'])[mocaps]
    previous_q=np.asarray(boundary['mocap_quat'])[mocaps]
    previous_u=np.asarray(boundary['ctrl'])
    if count:
        def rotation(q):
            return Rotation.from_quat(q[:,[1,2,3,0]])

        def quintic_remain(t_val, start_s, end_s):
            if t_val <= start_s:
                return 1.0
            if t_val >= end_s or end_s <= start_s:
                return 0.0
            u = (t_val - start_s) / (end_s - start_s)
            return 1.0 - (u * u * u * (10.0 + u * (-15.0 + 6.0 * u)))

        schedules = dict(plan.manifest.get('provenance', {}).get('rejoin_reference_schedules') or {})
        t_prev_ref = float(plan.arrays['reference_time_s'][steps-1])
        hand_schedules = []
        for hi, hand in enumerate(scene.b.hands):
            sch = schedules.get(hand['side'])
            if sch is not None:
                a_s, b_s = float(sch['start_s']), float(sch['end_s'])
                alpha_prev = quintic_remain(t_prev_ref, a_s, b_s)
                hand_schedules.append((a_s, b_s, alpha_prev))
            else:
                hand_schedules.append(None)

        saved=reference_scene.snapshot()
        try:
            reference_scene.command({},1,t_prev_ref)
            dp=previous_p-reference_scene.d.mocap_pos[mocaps]
            dq=previous_u[aids]-reference_scene.d.ctrl[aids]
            dR=rotation(reference_scene.d.mocap_quat[mocaps]).inv()*rotation(previous_q)
            dR_rotvecs=dR.as_rotvec()
            limit=scene.m.actuator_ctrllimited[aids]
            ranges=scene.m.actuator_ctrlrange[aids]
            lo=np.maximum(scene.lower,np.where(limit,ranges[:,0],-np.inf))
            hi=np.minimum(scene.upper,np.where(limit,ranges[:,1],np.inf))
            lo32=lo.astype(np.float32);hi32=hi.astype(np.float32)
            lo=np.where(lo32<lo,np.nextafter(lo32,np.float32(np.inf)),lo32)
            hi=np.where(hi32>hi,np.nextafter(hi32,np.float32(-np.inf)),hi32)
            require(np.all(lo<=hi),'continuation_no_canonical_actuator_range')
            has_any_schedule = any(item is not None for item in hand_schedules)
            for i,r in enumerate(reference[:-1]):
                reference_scene.command({},1,float(r))
                if not has_any_schedule:
                    positions[i]=reference_scene.d.mocap_pos[mocaps]+dp
                    q=(rotation(reference_scene.d.mocap_quat[mocaps])*dR).as_quat()
                    quaternions[i]=q[:,[3,0,1,2]]
                    controls[i]=scene.d.ctrl
                    controls[i,aids]=np.clip(reference_scene.d.ctrl[aids]+dq,lo,hi)
                else:
                    ref_p = reference_scene.d.mocap_pos[mocaps]
                    ref_R = rotation(reference_scene.d.mocap_quat[mocaps])
                    ref_u = reference_scene.d.ctrl[aids]
                    controls[i] = scene.d.ctrl
                    for h_idx, hand in enumerate(scene.b.hands):
                        sch = hand_schedules[h_idx]
                        if sch is None:
                            scale = 1.0
                        else:
                            a_s, b_s, alpha_prev = sch
                            scale = (quintic_remain(float(r), a_s, b_s) / alpha_prev) if alpha_prev > 1e-9 else 0.0
                        positions[i, h_idx] = ref_p[h_idx] + scale * dp[h_idx]
                        q_h = (ref_R[h_idx] * Rotation.from_rotvec(scale * dR_rotvecs[h_idx])).as_quat()
                        quaternions[i, h_idx] = q_h[[3, 0, 1, 2]]
                        sl = hand['slice']
                        controls[i, aids[sl]] = np.clip(ref_u[sl] + scale * dq[sl], lo[sl], hi[sl])
        finally:
            reference_scene.restore(saved)
    retained_schedules = {
        side: dict(start_s=float(sch['start_s']), end_s=float(sch['end_s']))
        for side, sch in (plan.manifest.get('provenance', {}).get('rejoin_reference_schedules') or {}).items()
        if float(sch['end_s']) > t_ref + 1e-9
    }
    provenance=dict(generator_id='spline_mpc',parent_compiled_digest=plan.digest,committed_prefix_steps=steps,
                    continuation='boundary_anchored_reference',
                    measurement_pairs=plan.manifest['provenance'].get('measurement_pairs',[]))
    if retained_schedules:
        provenance['rejoin_reference_schedules'] = retained_schedules
    limits={key:value for key,value in plan.manifest['boundary_conditions'].items() if key.startswith('max_')}
    limits.update(previous_actuator_target=previous_u.tolist(),previous_wrist_position_world_m=previous_p.tolist(),
                  previous_wrist_quaternion_wxyz=previous_q.tolist())
    return compile_arrays(scene,dict(wrist_position_world_m=positions,wrist_quaternion_wxyz=quaternions,
                                    actuator_target=controls,actual_time_s=actual,reference_time_s=reference),
                          binding=binding,clock=clock,provenance=provenance,boundary_conditions=limits)


def _quintic_remain(t_val, start_s, end_s):
    if t_val <= start_s:
        return 1.0
    if t_val >= end_s or end_s <= start_s:
        return 0.0
    u = (t_val - start_s) / (end_s - start_s)
    return 1.0 - (u * u * u * (10.0 + u * (-15.0 + 6.0 * u)))


def extract_exact_qualified_suffix(plan, k, h, *, end, binding, scene=None):
    """Extract raw byte-identical qualified controls [k:h) and dual clocks [k:h+1].

    Never routes the retained segment through compile_dense/compile_arrays so
    quaternion sign continuity, float32 quantization, control_valid flags, and
    non-uniform dual clocks remain bit-for-bit unchanged. Restores the real
    previous-command boundary and applicable max_* limits from the parent plan.
    """
    from .command_plan import ARRAYS, check_boundary, payload_digest, validate_arrays

    require(isinstance(plan, CompiledPlan), 'invalid_command:expected_compiled_plan')
    require(type(k) is int and type(h) is int and 0 <= k <= h <= len(plan), 'invalid_command:invalid_qualified_suffix_range')
    require(isinstance(end, dict) and end.get('schema') == 'bimanual.executed_checkpoint.v2',
            'invalid_command:expected_v2_executed_checkpoint')
    require(isinstance(binding, dict), 'invalid_command:binding_required')

    dt = float(plan.manifest['dt_s'])
    require(math.isfinite(dt) and dt > 0.0, 'invalid_command:invalid_dt')
    expected_native_step = int(plan.manifest['actual_start_step']) + k
    require(type(end.get('native_step')) is int and end['native_step'] == expected_native_step,
            'invalid_command:suffix_end_step_mismatch')
    require(end.get('command_compiled_digest') == plan.digest,
            'invalid_command:suffix_parent_digest_mismatch')
    require(binding.get('start_state_digest') == end.get('state_sha256'),
            'invalid_command:suffix_start_state_mismatch')
    parent_scene_id = (plan.manifest.get('binding') or {}).get('scene_identity')
    require(parent_scene_id is not None and binding.get('scene_identity') == parent_scene_id == end.get('identity'),
            'invalid_command:suffix_scene_identity_mismatch')

    T = len(plan)
    H = len(plan.manifest['hand_order'])
    A = len(plan.manifest['actuator_names'])
    expected_shapes = ((T, H, 3), (T, H, 4), (T, A), (T + 1,), (T + 1,), (T,))
    expected_dtypes = ('<f4', '<f4', '<f4', '<f8', '<f8', '|b1')
    require(set(plan.arrays) == set(ARRAYS), 'invalid_command:unknown_array')
    for name, shape, dtype_str in zip(ARRAYS, expected_shapes, expected_dtypes):
        arr = plan.arrays[name]
        require(arr.shape == shape and arr.dtype.str == dtype_str, 'invalid_command:layout:' + name)
        require(np.isfinite(arr).all(), 'invalid_command:nonfinite:' + name)

    actual_k = float(plan.arrays['actual_time_s'][k])
    ref_k = float(plan.arrays['reference_time_s'][k])
    end_actual = float(end.get('actual_time_s', end.get('time_s')))
    end_ref = float(end['reference_time_s'])
    require(abs(actual_k - end_actual) < 1e-7 and abs(actual_k - expected_native_step * dt) < 1e-7,
            'invalid_command:suffix_actual_clock_mismatch')
    require(abs(ref_k - end_ref) < 1e-8, 'invalid_command:suffix_reference_clock_mismatch')
    require(bool(plan.arrays['control_valid'][k:h].all()), 'invalid_command:invalid_control')

    sliced = {}
    for name in ARRAYS:
        src_slice = plan.arrays[name][k:h + 1] if name in ('actual_time_s', 'reference_time_s') else plan.arrays[name][k:h]
        copied = np.ascontiguousarray(src_slice).copy()
        require(
            copied.dtype == src_slice.dtype
            and copied.shape == src_slice.shape
            and copied.tobytes() == np.ascontiguousarray(src_slice).tobytes(),
            'invalid_command:suffix_byte_mismatch:' + name,
        )
        sliced[name] = copied

    clock = plan.clock.slice(float(sliced['actual_time_s'][0]), float(sliced['actual_time_s'][-1]))

    cb = end.get('control_boundary')
    require(isinstance(cb, dict) and {'ctrl', 'mocap_pos', 'mocap_quat'} <= set(cb),
            'invalid_command:missing_control_boundary')
    cb_u = np.asarray(cb['ctrl'], dtype=np.float64)
    cb_p_all = np.asarray(cb['mocap_pos'], dtype=np.float64)
    cb_q_all = np.asarray(cb['mocap_quat'], dtype=np.float64)
    require(cb_u.shape == (A,) and np.isfinite(cb_u).all(), 'invalid_command:control_boundary_ctrl_shape')
    require(cb_p_all.ndim == 2 and cb_p_all.shape[1] == 3 and np.isfinite(cb_p_all).all(),
            'invalid_command:control_boundary_pos_shape')
    require(cb_q_all.ndim == 2 and cb_q_all.shape[1] == 4 and np.isfinite(cb_q_all).all(),
            'invalid_command:control_boundary_quat_shape')

    if scene is not None:
        mocaps = [h_info['mocap_id'] for h_info in scene.b.hands]
        cb_p = cb_p_all[mocaps]
        cb_q = cb_q_all[mocaps]
    elif cb_p_all.shape == (H, 3) and cb_q_all.shape == (H, 4):
        cb_p = cb_p_all
        cb_q = cb_q_all
    else:
        cb_p = None
        cb_q = None

    parent_bc = dict(plan.manifest.get('boundary_conditions') or {})
    limits = {key: value for key, value in parent_bc.items() if key.startswith('max_')}
    if k > 0:
        plan_prev_p = plan.arrays['wrist_position_world_m'][k - 1].astype(np.float64)
        plan_prev_q = plan.arrays['wrist_quaternion_wxyz'][k - 1].astype(np.float64)
        plan_prev_u = plan.arrays['actuator_target'][k - 1].astype(np.float64)
        require(np.allclose(cb_u, plan_prev_u, rtol=0.0, atol=1e-6),
                'invalid_command:suffix_boundary_ctrl_mismatch')
        if cb_p is not None and cb_q is not None:
            require(np.allclose(cb_p, plan_prev_p, rtol=0.0, atol=1e-6),
                    'invalid_command:suffix_boundary_pos_mismatch')
            require(np.allclose(cb_q, plan_prev_q, rtol=0.0, atol=1e-6),
                    'invalid_command:suffix_boundary_quat_mismatch')
            prev_p, prev_q = cb_p, cb_q
        else:
            prev_p, prev_q = plan_prev_p, plan_prev_q
        prev_u = cb_u
    else:
        prev_u = cb_u
        if cb_p is not None and cb_q is not None:
            prev_p, prev_q = cb_p, cb_q
        else:
            prev_p = (np.asarray(parent_bc['previous_wrist_position_world_m'], dtype=np.float64)
                      if 'previous_wrist_position_world_m' in parent_bc else None)
            prev_q = (np.asarray(parent_bc['previous_wrist_quaternion_wxyz'], dtype=np.float64)
                      if 'previous_wrist_quaternion_wxyz' in parent_bc else None)

    limits['previous_actuator_target'] = prev_u.tolist()
    if prev_p is not None:
        limits['previous_wrist_position_world_m'] = prev_p.tolist()
    if prev_q is not None:
        limits['previous_wrist_quaternion_wxyz'] = prev_q.tolist()
    limits['source'] = 'exact_qualified_suffix_boundary'

    parent_prov = dict(plan.manifest.get('provenance') or {})
    retained_schedules = {
        side: dict(start_s=float(sch['start_s']), end_s=float(sch['end_s']))
        for side, sch in (parent_prov.get('rejoin_reference_schedules') or {}).items()
        if float(sch['end_s']) > ref_k + 1e-9
    }
    provenance = dict(
        parent_compiled_digest=plan.digest,
        parent_range=[int(k), int(h)],
        committed_prefix_steps=int(k),
        source='qualified_suffix_exact',
        measurement_pairs=list(parent_prov.get('measurement_pairs') or ()),
    )
    for carry_key in ('generator_id', 'family_id', 'native_geometry_requirements'):
        if carry_key in parent_prov and parent_prov[carry_key] is not None:
            provenance[carry_key] = parent_prov[carry_key]
    if retained_schedules:
        provenance['rejoin_reference_schedules'] = retained_schedules

    manifest = dict(
        plan.manifest,
        binding=dict(binding),
        actual_start_step=expected_native_step,
        command_steps=int(h - k),
        compiled_payload_ref=None,
        representation_ref=None,
        boundary_conditions=limits,
        clock_plan=clock.to_dict(),
        clock_plan_ref={'sha256': clock.digest()},
        provenance=provenance,
    )
    manifest['compiled_digest'] = payload_digest(sliced, manifest)
    manifest['plan_id'] = 'command_' + manifest['compiled_digest'][:24]

    lower = None
    upper = None
    if scene is not None:
        require(manifest['hand_order'] == [h_info['side'] for h_info in scene.b.hands], 'invalid_command:hand_order_mismatch')
        require(manifest['joint_names'] == [scene.m.joint(int(j)).name for j in scene.b.jids], 'invalid_command:joint_names_mismatch')
        require(manifest['actuator_names'] == [scene.m.actuator(i).name for i in range(scene.m.nu)], 'invalid_command:actuator_order_mismatch')
        require(abs(manifest['dt_s'] - scene.dt) < 1e-15, 'invalid_command:timestep_mismatch')
        lower = np.where(scene.m.actuator_ctrllimited, scene.m.actuator_ctrlrange[:, 0], -np.inf)
        upper = np.where(scene.m.actuator_ctrllimited, scene.m.actuator_ctrlrange[:, 1], np.inf)
        if h > k:
            require(
                np.all(sliced['actuator_target'][:, scene.b.aids] >= scene.lower)
                and np.all(sliced['actuator_target'][:, scene.b.aids] <= scene.upper),
                'invalid_command:joint_limits',
            )
            nonhand = np.asarray([i for i in range(scene.m.nu) if i not in set(scene.b.aids)], dtype=int)
            if len(nonhand):
                expected_nonhand = np.broadcast_to(
                    np.asarray(cb_u[nonhand], dtype='<f4'),
                    (len(sliced['actuator_target']), len(nonhand)),
                )
                require(
                    np.array_equal(sliced['actuator_target'][:, nonhand], expected_nonhand),
                    'invalid_command:nonhand_actuation_forbidden',
                )

    validate_arrays(manifest, sliced, lower=lower, upper=upper)
    check_boundary(sliced, limits, dt)
    return CompiledPlan(manifest, sliced, clock)


def extend_qualified_suffix_with_anchored_tail(scene, reference_scene, plan, k, h, end, binding, timing):
    """Optionally extend an exact qualified suffix [k:h) beyond h with a newly anchored tail.

    Preserves the retained [k:h) control arrays byte-for-byte without ever rewriting
    or re-normalizing them. Quaternion sign alignment is applied strictly inside the
    new extension segment [h:end). Checks jump, velocity, acceleration, actuator/joint
    limits, clock bounds, and task endpoint across both boundaries k and h. On any
    stitch failure, returns the untouched exact short segment and failure reason.
    Everything strictly after h is marked unverified.
    """
    from .command_plan import ARRAYS, check_boundary, payload_digest, validate_arrays

    short_plan = extract_exact_qualified_suffix(plan, k, h, end=end, binding=binding, scene=scene)
    retained_steps = len(short_plan)
    t_actual_k = float(short_plan.arrays['actual_time_s'][0])
    t_ref_k = float(short_plan.arrays['reference_time_s'][0])
    t_actual_h = float(short_plan.arrays['actual_time_s'][-1])
    t_ref_h = float(short_plan.arrays['reference_time_s'][-1])
    verified_native_h = int(plan.manifest['actual_start_step']) + int(h)
    short_range = dict(
        steps=int(retained_steps),
        parent_range=[int(k), int(h)],
        actual_start_s=t_actual_k,
        actual_end_s=t_actual_h,
        reference_start_s=t_ref_k,
        reference_end_s=t_ref_h,
    )

    def _result(status, *, extended, reason, out_plan, extension_steps=0):
        return dict(
            status=status,
            extended=bool(extended),
            reason=reason,
            plan=out_plan,
            short_plan=short_plan,
            retained_steps=int(retained_steps),
            extension_steps=int(extension_steps),
            verified_end_step=int(retained_steps),
            unverified_after_step=int(retained_steps),
            verified_range_parent=[int(k), int(h)],
            verified_end_native_step=verified_native_h,
            verified_end_actual_time_s=t_actual_h,
            verified_end_reference_time_s=t_ref_h,
            available_short_range=short_range,
        )

    if retained_steps == 0:
        return _result('empty_qualified_suffix', extended=False, reason='empty_qualified_suffix', out_plan=short_plan)

    ref_end = float(reference_scene.t[-1])
    remaining = ref_end - t_ref_h
    if remaining <= 1e-9:
        if isinstance(timing, dict):
            if t_actual_h < float(timing['duration_min_s']) - 1e-9:
                return _result('stitch_failed', extended=False, reason='terminal_before_duration_min', out_plan=short_plan)
            if t_actual_h > float(timing['duration_max_s']) + 1e-9:
                return _result('stitch_failed', extended=False, reason='terminal_exceeds_duration_max', out_plan=short_plan)
        return _result('terminal_exact_only', extended=False, reason=None, out_plan=short_plan)

    try:
        require(isinstance(timing, dict), 'missing_timing_policy')
        lower_dur = max(scene.dt, float(timing['duration_min_s']) - t_actual_h, remaining / float(timing['max_rate']))
        upper_dur = float(timing['duration_max_s']) - t_actual_h
        if float(timing['min_rate']) > 0.0:
            upper_dur = min(upper_dur, remaining / float(timing['min_rate']))
        require(lower_dur <= upper_dur + 1e-9, 'continuation_timing_interval_empty')
        duration = min(max(remaining, lower_dur), upper_dur)
        ext_count = max(1, math.ceil(duration / scene.dt - 1e-10))
        require(lower_dur - 1e-9 <= ext_count * scene.dt <= upper_dur + 1e-9, 'continuation_timing_off_native_grid')
        require(verified_native_h + ext_count <= scene.step_budget, 'continuation_exceeds_step_budget')

        ext_actual = t_actual_h + np.arange(ext_count + 1, dtype=np.float64) * scene.dt
        ext_reference = np.linspace(t_ref_h, ref_end, ext_count + 1, dtype=np.float64)
        ext_seg = dict(
            actual_start_s=t_actual_h,
            actual_end_s=float(ext_actual[-1]),
            reference_start_s=t_ref_h,
            reference_end_s=float(ext_reference[-1]),
        )
        total_dur = float(ext_actual[-1]) - t_actual_k
        combined_clock = short_plan.clock.extend(
            [ext_seg],
            duration_bounds=dict(min_s=total_dur, max_s=total_dur),
        )

        mocaps = [h_info['mocap_id'] for h_info in scene.b.hands]
        aids = scene.b.aids
        prev_p_h = short_plan.arrays['wrist_position_world_m'][-1].astype(np.float64)
        prev_q_h = short_plan.arrays['wrist_quaternion_wxyz'][-1].astype(np.float64)
        prev_u_h = short_plan.arrays['actuator_target'][-1].astype(np.float64)
        t_prev_ref_h = float(short_plan.arrays['reference_time_s'][-2])

        def rotation(q):
            return Rotation.from_quat(q[:, [1, 2, 3, 0]])

        schedules = dict(plan.manifest.get('provenance', {}).get('rejoin_reference_schedules') or {})
        hand_schedules = []
        for hand in scene.b.hands:
            sch = schedules.get(hand['side'])
            if sch is not None:
                a_s, b_s = float(sch['start_s']), float(sch['end_s'])
                alpha_prev = _quintic_remain(t_prev_ref_h, a_s, b_s)
                hand_schedules.append((a_s, b_s, alpha_prev))
            else:
                hand_schedules.append(None)

        ext_pos = np.empty((ext_count, len(mocaps), 3), dtype=np.float64)
        ext_quat = np.empty((ext_count, len(mocaps), 4), dtype=np.float64)
        ext_ctrl = np.empty((ext_count, scene.m.nu), dtype=np.float64)

        saved = reference_scene.snapshot()
        try:
            reference_scene.command({}, 1, t_prev_ref_h)
            dp = prev_p_h - reference_scene.d.mocap_pos[mocaps]
            dq = prev_u_h[aids] - reference_scene.d.ctrl[aids]
            dR = rotation(reference_scene.d.mocap_quat[mocaps]).inv() * rotation(prev_q_h)
            dR_rotvecs = dR.as_rotvec()

            limit = scene.m.actuator_ctrllimited[aids]
            ranges = scene.m.actuator_ctrlrange[aids]
            lo = np.maximum(scene.lower, np.where(limit, ranges[:, 0], -np.inf))
            hi = np.minimum(scene.upper, np.where(limit, ranges[:, 1], np.inf))
            lo32, hi32 = lo.astype(np.float32), hi.astype(np.float32)
            lo = np.where(lo32 < lo, np.nextafter(lo32, np.float32(np.inf)), lo32)
            hi = np.where(hi32 > hi, np.nextafter(hi32, np.float32(-np.inf)), hi32)
            require(np.all(lo <= hi), 'continuation_no_canonical_actuator_range')

            has_any_schedule = any(item is not None for item in hand_schedules)
            for i, r in enumerate(ext_reference[:-1]):
                reference_scene.command({}, 1, float(r))
                ext_ctrl[i] = prev_u_h
                if not has_any_schedule:
                    ext_pos[i] = reference_scene.d.mocap_pos[mocaps] + dp
                    q_xyzw = (rotation(reference_scene.d.mocap_quat[mocaps]) * dR).as_quat()
                    ext_quat[i] = q_xyzw[:, [3, 0, 1, 2]]
                    ext_ctrl[i, aids] = np.clip(reference_scene.d.ctrl[aids] + dq, lo, hi)
                else:
                    ref_p = reference_scene.d.mocap_pos[mocaps]
                    ref_R = rotation(reference_scene.d.mocap_quat[mocaps])
                    ref_u = reference_scene.d.ctrl[aids]
                    for h_idx, hand in enumerate(scene.b.hands):
                        sch = hand_schedules[h_idx]
                        if sch is None:
                            scale = 1.0
                        else:
                            a_s, b_s, alpha_prev = sch
                            scale = (_quintic_remain(float(r), a_s, b_s) / alpha_prev) if alpha_prev > 1e-9 else 0.0
                        ext_pos[i, h_idx] = ref_p[h_idx] + scale * dp[h_idx]
                        q_h = (ref_R[h_idx] * Rotation.from_rotvec(scale * dR_rotvecs[h_idx])).as_quat()
                        ext_quat[i, h_idx] = q_h[[3, 0, 1, 2]]
                        sl = hand['slice']
                        ext_ctrl[i, aids[sl]] = np.clip(ref_u[sl] + scale * dq[sl], lo[sl], hi[sl])
        finally:
            reference_scene.restore(saved)

        # Normalize and align quaternion sign strictly within the new tail (never touch [k:h)!).
        q_norm = np.linalg.norm(ext_quat, axis=-1, keepdims=True)
        require(np.all(q_norm > 1e-12), 'zero_quaternion_in_extension')
        ext_quat /= q_norm
        ext_quat[0] = np.where(np.sum(prev_q_h * ext_quat[0], axis=-1, keepdims=True) < 0.0, -ext_quat[0], ext_quat[0])
        for i in range(1, ext_count):
            ext_quat[i] = np.where(
                np.sum(ext_quat[i - 1] * ext_quat[i], axis=-1, keepdims=True) < 0.0,
                -ext_quat[i],
                ext_quat[i],
            )

        ext_pos_f32 = np.ascontiguousarray(ext_pos, dtype='<f4')
        ext_quat_f32 = np.ascontiguousarray(ext_quat, dtype='<f4')
        ext_ctrl_f32 = np.ascontiguousarray(ext_ctrl, dtype='<f4')
        ext_valid = np.ones(ext_count, dtype='|b1')

        combined_arrays = dict(
            wrist_position_world_m=np.ascontiguousarray(np.concatenate([short_plan.arrays['wrist_position_world_m'], ext_pos_f32], axis=0)),
            wrist_quaternion_wxyz=np.ascontiguousarray(np.concatenate([short_plan.arrays['wrist_quaternion_wxyz'], ext_quat_f32], axis=0)),
            actuator_target=np.ascontiguousarray(np.concatenate([short_plan.arrays['actuator_target'], ext_ctrl_f32], axis=0)),
            actual_time_s=np.ascontiguousarray(np.concatenate([short_plan.arrays['actual_time_s'], ext_actual[1:]], axis=0)),
            reference_time_s=np.ascontiguousarray(np.concatenate([short_plan.arrays['reference_time_s'], ext_reference[1:]], axis=0)),
            control_valid=np.ascontiguousarray(np.concatenate([short_plan.arrays['control_valid'], ext_valid], axis=0)),
        )

        # Verify retained [0:h-k) bytes remain strictly identical to the exact short slice.
        for name in ARRAYS:
            prefix_view = (combined_arrays[name][:retained_steps + 1]
                           if name in ('actual_time_s', 'reference_time_s')
                           else combined_arrays[name][:retained_steps])
            require(
                np.ascontiguousarray(prefix_view).tobytes() == short_plan.arrays[name].tobytes(),
                'retained_prefix_mutated:' + name,
            )

        short_bc = dict(short_plan.manifest['boundary_conditions'])
        # Check jump, velocity, and acceleration at boundary h explicitly.
        seam_h_bc = {key: value for key, value in short_bc.items() if key.startswith('max_')}
        seam_h_bc.update(
            previous_actuator_target=prev_u_h.tolist(),
            previous_wrist_position_world_m=prev_p_h.tolist(),
            previous_wrist_quaternion_wxyz=prev_q_h.tolist(),
            source='qualified_suffix_extension_seam_h',
        )
        ext_only_arrays = dict(
            wrist_position_world_m=ext_pos_f32,
            wrist_quaternion_wxyz=ext_quat_f32,
            actuator_target=ext_ctrl_f32,
            actual_time_s=ext_actual,
            reference_time_s=ext_reference,
            control_valid=ext_valid,
        )
        check_boundary(ext_only_arrays, seam_h_bc, float(scene.dt))
        # Check combined plan across k, h (including cross-seam velocity & acceleration), and all steps.
        check_boundary(combined_arrays, short_bc, float(scene.dt))

        # Check joint, actuator, non-hand, and task endpoint constraints.
        require(
            np.all(combined_arrays['actuator_target'][:, aids] >= scene.lower)
            and np.all(combined_arrays['actuator_target'][:, aids] <= scene.upper),
            'extension_joint_limits',
        )
        act_lower = np.where(scene.m.actuator_ctrllimited, scene.m.actuator_ctrlrange[:, 0], -np.inf)
        act_upper = np.where(scene.m.actuator_ctrllimited, scene.m.actuator_ctrlrange[:, 1], np.inf)
        nonhand = np.asarray([i for i in range(scene.m.nu) if i not in set(aids)], dtype=int)
        if len(nonhand):
            expected_nonhand = np.broadcast_to(
                short_plan.arrays['actuator_target'][-1, nonhand],
                (len(combined_arrays['actuator_target']), len(nonhand)),
            )
            require(
                np.array_equal(combined_arrays['actuator_target'][:, nonhand], expected_nonhand),
                'extension_nonhand_actuation_forbidden',
            )
        require(float(combined_arrays['reference_time_s'][-1]) >= ref_end - 1e-9, 'extension_misses_task_end')
        require(
            float(timing['duration_min_s']) - 1e-9 <= float(combined_arrays['actual_time_s'][-1]) <= float(timing['duration_max_s']) + 1e-9,
            'extension_duration_outside_bounds',
        )

        retained_schedules = {
            side: dict(start_s=float(sch['start_s']), end_s=float(sch['end_s']))
            for side, sch in schedules.items()
            if float(sch['end_s']) > t_ref_k + 1e-9
        }
        parent_prov = dict(plan.manifest.get('provenance') or {})
        combined_prov = dict(
            generator_id=parent_prov.get('generator_id', 'spline_mpc'),
            parent_compiled_digest=plan.digest,
            parent_range=[int(k), int(h)],
            retained_tail_digest=short_plan.digest,
            join_index=int(retained_steps),
            committed_prefix_steps=int(k),
            continuation='boundary_anchored_reference',
            source='qualified_suffix_extended_anchored',
            measurement_pairs=list(parent_prov.get('measurement_pairs') or ()),
        )
        for carry_key in ('family_id', 'native_geometry_requirements'):
            if carry_key in parent_prov and parent_prov[carry_key] is not None:
                combined_prov[carry_key] = parent_prov[carry_key]
        if retained_schedules:
            combined_prov['rejoin_reference_schedules'] = retained_schedules

        combined_manifest = dict(
            short_plan.manifest,
            command_steps=int(retained_steps + ext_count),
            compiled_payload_ref=None,
            representation_ref=None,
            boundary_conditions=short_bc,
            clock_plan=combined_clock.to_dict(),
            clock_plan_ref={'sha256': combined_clock.digest()},
            provenance=combined_prov,
        )
        combined_manifest['compiled_digest'] = payload_digest(combined_arrays, combined_manifest)
        combined_manifest['plan_id'] = 'command_' + combined_manifest['compiled_digest'][:24]
        validate_arrays(combined_manifest, combined_arrays, lower=act_lower, upper=act_upper)
        combined_plan = CompiledPlan(combined_manifest, combined_arrays, combined_clock)
    except GateError as exc:
        return _result('stitch_failed', extended=False, reason=str(exc), out_plan=short_plan)

    return _result('extended', extended=True, reason=None, out_plan=combined_plan, extension_steps=ext_count)


def continuation_binding(scene_identity,plan,end,dst):
    actual_start=dict(kind='executed_checkpoint',state_sha256=end['state_sha256'],clock_sha256=end['clock_sha256'],scene_identity=scene_identity,
        native_step=end['native_step'],actual_time_s=end['actual_time_s'],reference_time_s=end['reference_time_s'],checkpoint_file_ref={'path':'../END.json','sha256':sha256(dst/'END.json')})
    return dict(plan.manifest['binding'],start_state_digest=end['state_sha256'],start_ref=actual_start)


def write_command_continuation(scene,plan,steps,end,dst,*,reference_scene=None,timing_policy=None):
    executed=save_plan(plan,dst/'COMMAND')
    binding=continuation_binding(scene.identity,plan,end,dst)
    tail=(boundary_anchored_tail(scene,reference_scene,plan,steps,end,binding,timing_policy)
          if reference_scene is not None else slice_plan(plan,steps,binding=binding))
    tail_ref=save_plan(tail,dst/'TAIL');remaining=len(tail)
    write_json(dst/'CONTINUATION.json',dict(schema='bimanual.query.v2',steps=remaining,start={'checkpoint':'END.json'},branches={'retained_plan':{'command_plan':dict(path='TAIL/COMMAND.json',sha256=tail_ref['sha256'])}}))
    write_json(dst/'CONTINUATION_STATUS.json',dict(status='available' if remaining else 'terminal_empty_tail',command_steps=remaining))
    return executed


_BRANCH_DIVERGENCE_REASONS = frozenset({'simulation_warning', 'nonfinite_integration_state'})


def evaluate_native_scene(s,name,branch,*,state,start,req,root,control=None):
    import shutil
    s.restore(state)
    dst = root/'branches'/name
    dst.mkdir(parents=True)
    steps=branch.get('steps',req['steps'])
    boundaries=set(branch.get('verified_prefix_steps',req.get('verified_prefix_steps',[])))
    edits, clock = s.branch_plan(branch, start, steps)
    trace = dst/'trace.jsonl.gz';checkpoints={};states=[];ctrls=[];mocap_pos=[];mocap_quat=[]
    try:
        with gzip.open(trace, 'wt', compresslevel=1) as stream:
            for row in s.run(state, start, steps, edits, clock):
                states.append(s.snapshot())
                ctrls.append(s.d.ctrl.copy())
                mocap_pos.append(s.d.mocap_pos.copy())
                mocap_quat.append(s.d.mocap_quat.copy())
                if control:control(dict(phase='native_verification',local_step=row['native_step']-start,total_steps=steps))
                stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
                local=row['native_step']-start
                if local in boundaries:
                    checkpoints[local]=dict(schema='trajectory.verified_sim_checkpoint.v1',prediction_only=True,auxiliary_forces=False,
                        binding=edits.manifest['binding'],compiled_digest=edits.digest,native_start_step=start,prefix_steps=local,
                        start_state_sha256=state_hash(state),forecast_request_sha256=digest(req),
                        state=complete_checkpoint(s,row['native_step'],clock,edits,row['reference_time_s']))
    except GateError as exc:
        if str(exc) in _BRANCH_DIVERGENCE_REASONS and req.get('isolate_branch_divergence', True):
            s.restore(state)
            shutil.rmtree(dst, ignore_errors=True)
            return dict(
                verified_checkpoint_refs={},
                status='failed',
                reason=str(exc),
                steps=0,
                slowdowns=clock.segments,
                **({'command_compiled_digest': edits.digest, 'clock_plan': clock.to_dict()} if isinstance(edits, CompiledPlan) else {}),
            )
        raise
    np.savez_compressed(dst/'states.npz',integration_state=np.stack(states),ctrl=np.stack(ctrls),mocap_pos=np.stack(mocap_pos),mocap_quat=np.stack(mocap_quat),native_step=np.arange(start,start+len(states)))
    trace_sha=sha256(trace)
    checkpoint_refs={}
    for boundary,checkpoint in checkpoints.items():
        checkpoint['trace_sha256']=trace_sha
        from trajectory_protocol.validation import validate
        validate(checkpoint,'trajectory.verified_sim_checkpoint.v1')
        path=dst/('CHECKPOINT_'+str(boundary)+'.json');write_json(path,checkpoint)
        checkpoint_refs[str(boundary)]=dict(path=str(path.relative_to(root)),sha256=sha256(path))
    branch_result = dict(verified_checkpoint_refs=checkpoint_refs,status='predicted', trace_sha256=trace_sha,steps=steps,
                                     slowdowns=clock.segments, reference_end_s=row['reference_time_s'],
                                     max_native_step=s.clock_limit(clock),
                                     end_state_sha256=row['state_sha256'],
                                     **({'command_compiled_digest':edits.digest,'clock_plan':clock.to_dict()} if isinstance(edits,CompiledPlan) else {}))
    return branch_result

_NATIVE_SCENE=None
_NATIVE_KEY=None


def native_pool_branch(clip,config,reference,query,req,name,branch,root):
    """Process-pool slot contains one model; branch states are overwritten."""
    global _NATIVE_SCENE,_NATIVE_KEY
    key=(str(clip),str(config),str(reference))
    if key!=_NATIVE_KEY:
        _NATIVE_SCENE=Scene(clip,config,reference);_NATIVE_KEY=key
    scene=_NATIVE_SCENE
    start,state=scene.start(req,Path(query).resolve().parent)
    scene.execution_start_digest=state_hash(state)
    return evaluate_native_scene(scene,name,branch,state=state,start=start,req=req,root=Path(root))


def forecast(clip, config, reference, query, out, *, control=None, workers=1, executor=None):
    from concurrent.futures import ThreadPoolExecutor,as_completed,wait
    from threading import Lock
    s, req, start, state = inputs(clip, config, reference, query)
    require(type(workers) is int and workers>0,'native_parallel_workers')
    result = dict(schema='bimanual.forecast.v1', prediction_only=True, identity=s.identity,
                  inputs=s.inputs, request_sha256=digest(req), start_sha256=state_hash(state),
                  start_clock_sha256=digest(s.start_clock.segments),
                  native_start_step=start, native_end_step=start+req['steps'], branches={})
    out, temp = stage(out)
    lock=Lock();stopped=[]
    def checked_control(progress):
        # Only the serialized callback mutates scheduler/ledger state. Each
        # branch owns its MuJoCo model/data; native kernels release the GIL.
        with lock:
            if stopped:raise stopped[0]
            try:control(progress)
            except BaseException as error:stopped.append(error);raise
    tmp = temp.name
    primary_exc = None
    try:
        root = Path(tmp)/'forecast'
        def evaluate(name,branch):
            local,_,local_start,local_state=inputs(clip,config,reference,query,request=req)
            require(local_start==start and state_hash(local_state)==state_hash(state),'parallel_native_start_mismatch')
            return evaluate_native_scene(local,name,branch,state=state,start=start,req=req,root=root,control=checked_control if control else None)
        if executor is not None:
            pending={}
            try:
                for name,branch in req['branches'].items():
                    pending[executor.submit(native_pool_branch,clip,config,reference,query,req,name,branch,str(root))]=name
                for future in as_completed(pending):
                    result['branches'][pending[future]]=future.result()
                    if control:checked_control(dict(phase='native_verification',completed_branches=len(result['branches']),total_branches=len(pending)))
            finally:
                for future in pending:
                    future.cancel()
                if pending:
                    wait(pending)
        elif workers==1 or len(req['branches'])<=1:
            for name,branch in req['branches'].items():result['branches'][name]=evaluate_native_scene(s,name,branch,state=state,start=start,req=req,root=root,control=checked_control if control else None)
        else:
            with ThreadPoolExecutor(max_workers=min(workers,len(req['branches']))) as pool:
                pending={}
                try:
                    for name,branch in req['branches'].items():
                        pending[pool.submit(evaluate,name,branch)]=name
                    for future in as_completed(pending):result['branches'][pending[future]]=future.result()
                finally:
                    for future in pending:
                        future.cancel()
                    if pending:
                        wait(pending)
        result['branches']={name:result['branches'][name] for name in req['branches']}
        write_json(root/'RESULT.json', result)
        root.rename(out)
    except BaseException as exc:
        primary_exc = exc
        raise
    finally:
        try:
            temp.cleanup()
        except OSError:
            if primary_exc is None:
                raise
    return result





def observations_equal(actual, expected):
    """Keep older immutable traces replayable; compare every original field."""
    if actual == expected:
        return True
    added_contact = {'body_local_points_m', 'body_local_normals', 'tangential_relative_velocity_world_m_s'}
    added_top = {'coupling_states'}
    compat_actual = {k: v for k, v in actual.items() if k not in added_top or k in expected}
    contacts = expected.get('contacts', [])
    if contacts:
        present_added = {k for k in added_contact if any(k in c for c in contacts)}
        strip_contact = added_contact - present_added
        if strip_contact:
            compat_actual['contacts'] = [{k: v for k, v in c.items() if k not in strip_contact} for c in actual.get('contacts', [])]
    return compat_actual == expected


def execute_prefix(clip, config, reference, query, forecast_dir, branch, steps, out, *, decision_receipt=None):
    s, req, start, state = inputs(clip, config, reference, query)
    pred = Path(forecast_dir)
    supplied_forecast_sha256=sha256(pred/'RESULT.json')
    receipt = read_json(pred/'RESULT.json')
    if (pred/'forecast'/'RESULT.json').is_file() and not (pred/'branches').is_dir():
        inner=read_json(pred/'forecast'/'RESULT.json')
        require(all(receipt.get(k)==inner.get(k) for k in ('identity','request_sha256','start_sha256','start_clock_sha256')),
                'native_wrapper_binding_mismatch')
        pred=pred/'forecast';receipt=inner
    require(receipt['schema'] == 'bimanual.forecast.v1' and receipt['identity'] == s.identity and
            receipt['request_sha256'] == digest(req) and receipt['start_sha256'] == state_hash(state)
            and receipt['start_clock_sha256'] == digest(s.start_clock.segments),
            'forecast_query_or_start_changed')
    require(type(steps) is int and 0 < steps <= req['steps'], 'invalid_prefix_length')
    require(branch in req['branches'] and receipt['branches'][branch]['status'] == 'predicted',
            'selected_branch_unavailable')
    path = pred/'branches'/branch/'trace.jsonl.gz'
    require(sha256(path) == receipt['branches'][branch]['trace_sha256'], 'changed_prediction_trace')
    from .reference_tracking import execution_contract,annotate_execution
    tracking_spec=execution_contract(pred,branch,steps)
    edits, clock = s.branch_plan(req['branches'][branch], start, req['steps'])
    if isinstance(edits,CompiledPlan):
        require(isinstance(decision_receipt,dict),'v2_requires_decision_receipt')
        require(decision_receipt.get('command_compiled_digest')==edits.digest and
                decision_receipt.get('start_state_digest')==state_hash(state) and
                decision_receipt.get('requested_prefix_steps')==steps and
                decision_receipt.get('adoption_policy') in ('qualified_prefix','bounded_recovery'),
                'decision_command_start_or_scope_mismatch')
    out, temp = stage(out)
    with temp as tmp:
        dst = Path(tmp)/'prefix'
        dst.mkdir()
        with gzip.open(path, 'rt') as expected, gzip.open(dst/'trace.jsonl.gz', 'wt', compresslevel=1) as actual:
            for row in s.run(state, start, steps, edits, clock):
                predicted=json.loads(next(expected))
                require({k:v for k,v in row.items() if k!='observation'}=={k:v for k,v in predicted.items() if k!='observation'} and
                    observations_equal(row['observation'],predicted['observation']), 'prediction_execution_mismatch:' + str(row['native_step']))
                actual.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        end=complete_checkpoint(s,start+steps,clock,edits,row['reference_time_s'])
        if tracking_spec:
            end['reference_tracking']=annotate_execution(dst,tracking_spec)
            end['time_s']=float(s.d.time)
        write_json(dst/'END.json', end)
        remaining=(len(edits) if isinstance(edits,CompiledPlan) else req['steps'])-steps
        if isinstance(edits,CompiledPlan):
            executed=write_command_continuation(s,edits,steps,end,dst)
        elif remaining:
            tail=[]
            for edit in req['branches'][branch].get('offsets',[]):
                edit=dict(edit)
                if edit.get('clock','native_step')=='native_step':
                    knots=edit['knots'];times=[r[0] for r in knots];values=np.asarray([r[1] for r in knots])
                    at=([float(np.interp(steps,times,col)) for col in values.T] if values.ndim==2 else float(np.interp(steps,times,values)))
                    edit['knots']=[[0,at]]+[[t-steps,v] for t,v in knots if t>steps]
                tail.append(edit)
            write_json(dst/'CONTINUATION.json',dict(steps=remaining,start={'checkpoint':str(out/'END.json')},
                branches={'retained_plan':dict(offsets=tail)}))

        result = dict(schema='bimanual.prefix.v1', status='executed', identity=s.identity,
                      native_start_step=start, native_end_step=start+steps, matched_rows=steps+1,
                      start_sha256=state_hash(state), end_state_sha256=end['state_sha256'],
                      start_clock_sha256=digest(s.start_clock.segments), reference_end_s=end['reference_time_s'],
                      branch=branch, forecast_sha256=sha256(pred/'RESULT.json'),forecast_receipt_sha256=supplied_forecast_sha256,
                      trace_sha256=sha256(dst/'trace.jsonl.gz'), training_accepted=False)
        if isinstance(edits,CompiledPlan):
            result.update(schema='bimanual.prefix.v2',command_plan=dict(path='COMMAND/COMMAND.json',sha256=executed['sha256']),
                command_compiled_digest=edits.digest,decision_receipt=decision_receipt,clock_plan=clock.to_dict())
        if tracking_spec:result['reference_tracking']=end['reference_tracking']
        write_json(dst/'RECEIPT.json', result)
        dst.rename(out)
    return result
