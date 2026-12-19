"""Canonical immutable controls shared by native, CUDA, execution and replay.

This module imports NumPy only. Loading never imports a simulator or regenerates
controls. Array bytes, layout and numeric policy together define authority.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import tempfile
import time
import numpy as np
from .common import GateError, digest, sha256, read_json, write_json
from .bimanual_clock import ClockPlan
from trajectory_protocol.commands import COMMAND_SCHEMA,NUMERIC_POLICY
from trajectory_protocol.validation import validate

VERSION = 'canonical-controls-v2.1'
ARRAYS = ('wrist_position_world_m','wrist_quaternion_wxyz','actuator_target','actual_time_s','reference_time_s','control_valid')

def require(ok, why):
    if not ok: raise GateError('invalid_command:' + why)

def canonical_json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def payload_digest(arrays, manifest):
    sha=hashlib.sha256()
    sha.update(canonical_json({k:manifest[k] for k in ('hand_order','joint_names','actuator_names','numeric_policy','compiler_version','actual_start_step','dt_s')}))
    for name in ARRAYS:
        value=np.ascontiguousarray(arrays[name]);sha.update(name.encode()+b'\0')
        sha.update(canonical_json(dict(shape=list(value.shape),dtype=value.dtype.str)));sha.update(value.tobytes())
    return sha.hexdigest()

@dataclass
class CompiledPlan:
    manifest: dict
    arrays: dict
    clock: ClockPlan
    def __len__(self):return self.manifest['command_steps']
    @property
    def digest(self):return self.manifest['compiled_digest']
    def command(self,index):
        require(type(index) is int and 0<=index<len(self),'step_outside_payload')
        return {k:self.arrays[k][index] for k in ARRAYS[:3]}

def validate_arrays(manifest, arrays, *, lower=None, upper=None):
    validate(manifest,COMMAND_SCHEMA)
    fields={'schema','plan_id','revision','binding','encoding','base_plan_ref','reference_prior_ref','hand_order','joint_names','actuator_names',
        'coordinate_convention','actual_start_step','dt_s','command_steps','boundary_conditions','representation_ref',
        'compiled_payload_ref','clock_plan','clock_plan_ref','numeric_policy','compiler_version','provenance','compiled_digest'}
    require(set(manifest)==fields,'manifest_fields')
    require(manifest.get('schema')=='trajectory.command_plan.v2','schema_mismatch')
    require(type(manifest['revision']) is int and manifest['revision']>0,'manifest_revision')
    require(manifest['encoding'] in ('dense','local_absolute','reference_residual'),'encoding')
    require(isinstance(manifest['binding'],dict) and isinstance(manifest['provenance'],dict),'binding_and_provenance')
    canonical_json(manifest)
    require(manifest['coordinate_convention']==dict(position='world_m',quaternion='world_wxyz',rotation_residual='world_left'),'coordinate_convention')
    require(manifest.get('numeric_policy')==NUMERIC_POLICY,'numeric_policy_mismatch')
    require(manifest.get('compiler_version')==VERSION and manifest['binding'].get('command_compiler_version')==VERSION,'compiler_version_mismatch')
    start_digest=manifest['binding'].get('start_state_digest')
    require(isinstance(start_digest,str) and len(start_digest)==64 and all(c in '0123456789abcdef' for c in start_digest),'missing_start_state_digest')
    T,H,A=manifest['command_steps'],len(manifest['hand_order']),len(manifest['actuator_names'])
    require(type(T) is int and T>=0 and H>0 and A>0,'invalid_dimensions')
    require(len(set(manifest['hand_order']))==H and len(set(manifest['actuator_names']))==A,'duplicate_names')
    require(type(manifest['actual_start_step']) is int and manifest['actual_start_step']>=0,'invalid_start_step')
    require(np.isfinite(manifest['dt_s']) and manifest['dt_s']>0,'invalid_dt')
    shapes=((T,H,3),(T,H,4),(T,A),(T+1,),(T+1,),(T,))
    dtypes=('<f4','<f4','<f4','<f8','<f8','|b1')
    require(set(arrays)==set(ARRAYS),'unknown_array')
    for name,shape,dtype in zip(ARRAYS,shapes,dtypes):
        value=arrays[name];require(value.shape==shape and value.dtype.str==dtype,'layout:'+name)
        require(np.isfinite(value).all(),'nonfinite:'+name)
    require(arrays['control_valid'].all(),'invalid_control')
    actual,ref=arrays['actual_time_s'],arrays['reference_time_s']
    require(np.allclose(np.diff(actual),manifest['dt_s'],rtol=0,atol=1e-10),'actual_clock')
    require(abs(actual[0]-manifest['actual_start_step']*manifest['dt_s'])<1e-7,'start_clock')
    require(np.all(np.diff(ref)>=-1e-12),'nonmonotone_reference_clock')
    require(np.allclose(np.linalg.norm(arrays['wrist_quaternion_wxyz'].astype('float64'),axis=-1),1,atol=2e-7,rtol=0),'quaternion_norm')
    if lower is not None:require(np.all(arrays['actuator_target']>=np.asarray(lower)),'lower_limit')
    if upper is not None:require(np.all(arrays['actuator_target']<=np.asarray(upper)),'upper_limit')
    require(manifest['compiled_digest']==payload_digest(arrays,manifest),'compiled_digest_mismatch')
    clock=ClockPlan.from_dict(manifest['clock_plan'])
    require(manifest['clock_plan_ref']=={'sha256':clock.digest()},'clock_reference_mismatch')
    require(all(abs(clock.at(float(a))-float(r))<1e-9 for a,r in zip(actual,ref)),'clock_payload_mismatch')
    return clock

def inward_float32_bounds(lower=None, upper=None):
    """Return float32-safe inward bounds via nextafter so float32 values stay inside float64 [lower, upper]."""
    lo_out = None
    hi_out = None
    if lower is not None:
        lo64 = np.asarray(lower, dtype=np.float64)
        lo32 = lo64.astype(np.float32)
        lo_safe = np.where(np.isfinite(lo64) & (lo32.astype(np.float64) < lo64), np.nextafter(lo32, np.float32(np.inf)), lo32)
        lo_out = np.where(np.isfinite(lo64), lo_safe, np.float32(-np.inf)).astype('<f4')
    if upper is not None:
        hi64 = np.asarray(upper, dtype=np.float64)
        hi32 = hi64.astype(np.float32)
        hi_safe = np.where(np.isfinite(hi64) & (hi32.astype(np.float64) > hi64), np.nextafter(hi32, np.float32(-np.inf)), hi32)
        hi_out = np.where(np.isfinite(hi64), hi_safe, np.float32(np.inf)).astype('<f4')
    return lo_out, hi_out


def clip_dense_controls(
    actuator_target,
    *,
    lower=None,
    upper=None,
    hand_aids=None,
    hand_lower=None,
    hand_upper=None,
    nonhand_aids=None,
    nonhand_expected=None,
):
    """Explicit opt-in control clipping to inward float32-safe physical bounds with a full diff report."""
    raw = np.asarray(actuator_target, dtype=np.float64)
    require(raw.ndim in (1, 2) and np.isfinite(raw).all(), 'nonfinite:actuator_target')
    was_1d = raw.ndim == 1
    u64 = raw[None, :].copy() if was_1d else raw.copy()
    A = u64.shape[1]
    eff_lo = np.full(A, -np.inf, dtype=np.float64)
    eff_hi = np.full(A, np.inf, dtype=np.float64)
    if lower is not None:
        eff_lo = np.maximum(eff_lo, np.asarray(lower, dtype=np.float64))
    if upper is not None:
        eff_hi = np.minimum(eff_hi, np.asarray(upper, dtype=np.float64))
    if hand_aids is not None:
        aids = np.asarray(hand_aids, dtype=int)
        if hand_lower is not None:
            eff_lo[aids] = np.maximum(eff_lo[aids], np.asarray(hand_lower, dtype=np.float64))
        if hand_upper is not None:
            eff_hi[aids] = np.minimum(eff_hi[aids], np.asarray(hand_upper, dtype=np.float64))
    lo32, hi32 = inward_float32_bounds(eff_lo, eff_hi)
    u32_before = u64.astype('<f4')
    u32_after = np.clip(u32_before, lo32, hi32).astype('<f4')
    if nonhand_aids is not None and len(nonhand_aids) > 0 and nonhand_expected is not None:
        nh = np.asarray(nonhand_aids, dtype=int)
        exp = np.asarray(nonhand_expected, dtype='<f4')
        u32_after[:, nh] = np.broadcast_to(exp, (u32_after.shape[0], len(nh)))
    diff = np.abs(u32_after.astype(np.float64) - u64)
    changed_mask = (u32_after != u32_before) | (u64 < eff_lo[None, :]) | (u64 > eff_hi[None, :])
    clipped_channels = sorted(int(c) for c in np.flatnonzero(changed_mask.any(axis=0)).tolist())
    report = dict(
        explicit_clip=True,
        clipped_elements=int(np.count_nonzero(changed_mask)),
        clipped_channels=clipped_channels,
        max_abs_delta=float(np.max(diff)) if diff.size else 0.0,
    )
    return (u32_after[0] if was_1d else u32_after), report


def canonicalize_dense_step(
    wrist_position_world_m,
    wrist_quaternion_wxyz,
    actuator_target,
    *,
    prev_quat_wxyz=None,
    is_first_step: bool = False,
    lower=None,
    upper=None,
    hand_aids=None,
    hand_lower=None,
    hand_upper=None,
    nonhand_aids=None,
    nonhand_expected=None,
):
    """Single source-of-truth per-step canonicalization (float64 normalize/align -> float32 quantize -> strict reject)."""
    p = np.asarray(wrist_position_world_m, dtype=np.float64)
    q = np.asarray(wrist_quaternion_wxyz, dtype=np.float64).copy()
    u = np.asarray(actuator_target, dtype=np.float64)
    require(p.ndim == 2 and p.shape[-1] == 3 and np.isfinite(p).all(), 'position_shape')
    require(q.ndim == 2 and q.shape[-1] == 4 and q.shape[0] == p.shape[0] and np.isfinite(q).all(), 'quaternion_shape')
    require(u.ndim == 1 and np.isfinite(u).all(), 'actuator_shape')
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    require(np.all(n > 1e-12), 'zero_quaternion')
    q = q / n
    if is_first_step:
        q = np.where(q[:, :1] < 0.0, -q, q)
    elif prev_quat_wxyz is not None:
        pq = np.asarray(prev_quat_wxyz, dtype=np.float64)
        require(pq.shape == q.shape and np.isfinite(pq).all(), 'prev_quaternion_shape')
        q = np.where(np.sum(pq * q, axis=-1, keepdims=True) < 0.0, -q, q)
    p32 = np.ascontiguousarray(p, dtype='<f4')
    q32 = np.ascontiguousarray(q, dtype='<f4')
    u32 = np.ascontiguousarray(u, dtype='<f4')
    require(np.allclose(np.linalg.norm(q32.astype('float64'), axis=-1), 1.0, atol=2e-7, rtol=0.0), 'quaternion_norm')
    if lower is not None:
        require(np.all(u32.astype(np.float64) >= np.asarray(lower, dtype=np.float64)), 'lower_limit')
    if upper is not None:
        require(np.all(u32.astype(np.float64) <= np.asarray(upper, dtype=np.float64)), 'upper_limit')
    if hand_aids is not None:
        aids = np.asarray(hand_aids, dtype=int)
        if hand_lower is not None:
            require(np.all(u32[aids].astype(np.float64) >= np.asarray(hand_lower, dtype=np.float64)), 'joint_limits')
        if hand_upper is not None:
            require(np.all(u32[aids].astype(np.float64) <= np.asarray(hand_upper, dtype=np.float64)), 'joint_limits')
    if nonhand_aids is not None and len(nonhand_aids) > 0 and nonhand_expected is not None:
        nh = np.asarray(nonhand_aids, dtype=int)
        exp = np.asarray(nonhand_expected, dtype='<f4')
        require(np.array_equal(u32[nh], exp), 'nonhand_actuation_forbidden')
    return p32, q32, u32


def canonicalize_dense_arrays(
    wrist_position_world_m,
    wrist_quaternion_wxyz,
    actuator_target,
    actual_time_s,
    reference_time_s,
    *,
    lower=None,
    upper=None,
    hand_aids=None,
    hand_lower=None,
    hand_upper=None,
    nonhand_aids=None,
    nonhand_expected=None,
):
    """Canonicalize full dense trajectory arrays once via canonicalize_dense_step (strict T+1 dual clocks)."""
    p_in = np.asarray(wrist_position_world_m, dtype=np.float64)
    q_in = np.asarray(wrist_quaternion_wxyz, dtype=np.float64)
    u_in = np.asarray(actuator_target, dtype=np.float64)
    act = np.ascontiguousarray(np.asarray(actual_time_s, dtype='<f8'))
    ref = np.ascontiguousarray(np.asarray(reference_time_s, dtype='<f8'))
    require(p_in.ndim == 3 and p_in.shape[-1] == 3 and np.isfinite(p_in).all(), 'position_shape')
    require(q_in.ndim == 3 and q_in.shape[-1] == 4 and q_in.shape[:2] == p_in.shape[:2] and np.isfinite(q_in).all(), 'quaternion_shape')
    require(u_in.ndim == 2 and u_in.shape[0] == p_in.shape[0] and np.isfinite(u_in).all(), 'actuator_shape')
    T, H = int(p_in.shape[0]), int(p_in.shape[1])
    A = int(u_in.shape[1])
    require(act.shape == (T + 1,) and np.isfinite(act).all(), 'layout:actual_time_s')
    require(ref.shape == (T + 1,) and np.isfinite(ref).all(), 'layout:reference_time_s')
    p32 = np.empty((T, H, 3), dtype='<f4')
    q32 = np.empty((T, H, 4), dtype='<f4')
    u32 = np.empty((T, A), dtype='<f4')
    prev_q64 = None
    for i in range(T):
        pi, qi, ui = canonicalize_dense_step(
            p_in[i],
            q_in[i],
            u_in[i],
            prev_quat_wxyz=prev_q64,
            is_first_step=(i == 0),
            lower=lower,
            upper=upper,
            hand_aids=hand_aids,
            hand_lower=hand_lower,
            hand_upper=hand_upper,
            nonhand_aids=nonhand_aids,
            nonhand_expected=nonhand_expected,
        )
        p32[i] = pi
        q32[i] = qi
        u32[i] = ui
        prev_q64 = qi.astype(np.float64)
    return dict(
        wrist_position_world_m=p32,
        wrist_quaternion_wxyz=q32,
        actuator_target=u32,
        actual_time_s=act,
        reference_time_s=ref,
        control_valid=np.ones(T, dtype='|b1'),
    )


def compile_dense(wrist_position_world_m, wrist_quaternion_wxyz, actuator_target,
                  actual_time_s, reference_time_s, *, hand_order, joint_names, actuator_names,
                  binding, actual_start_step, dt_s, boundary_conditions=None, provenance=None,
                  lower=None, upper=None, encoding='dense', representation_ref=None, clock_plan=None,
                  already_canonical=False):
    """Normalize once in float64, quantize once, then reject illegal controls.

    No clipping, resampling, kinematic inference or object driving takes place.
    When already_canonical=True, pre-canonicalized <f4 control arrays are preserved
    bit-for-bit without re-normalizing or flipping quaternion signs.
    """
    require(encoding in ('dense','local_absolute','reference_residual'),'encoding')
    if already_canonical:
        p32 = np.ascontiguousarray(wrist_position_world_m)
        q32 = np.ascontiguousarray(wrist_quaternion_wxyz)
        u32 = np.ascontiguousarray(actuator_target)
        act64 = np.ascontiguousarray(actual_time_s)
        ref64 = np.ascontiguousarray(reference_time_s)
        require(p32.dtype.str == '<f4', 'already_canonical:wrist_position_world_m_dtype')
        require(q32.dtype.str == '<f4', 'already_canonical:wrist_quaternion_wxyz_dtype')
        require(u32.dtype.str == '<f4', 'already_canonical:actuator_target_dtype')
        require(act64.dtype.str == '<f8', 'already_canonical:actual_time_s_dtype')
        require(ref64.dtype.str == '<f8', 'already_canonical:reference_time_s_dtype')
        arrays = dict(
            wrist_position_world_m=p32.copy(),
            wrist_quaternion_wxyz=q32.copy(),
            actuator_target=u32.copy(),
            actual_time_s=act64.copy(),
            reference_time_s=ref64.copy(),
            control_valid=np.ones(len(u32), dtype='bool'),
        )
    else:
        p=np.asarray(wrist_position_world_m,dtype=np.float64)
        q=np.asarray(wrist_quaternion_wxyz,dtype=np.float64).copy()
        u=np.asarray(actuator_target,dtype=np.float64)
        require(q.ndim==3 and q.shape[-1]==4 and np.isfinite(q).all(),'quaternion_shape')
        n=np.linalg.norm(q,axis=-1,keepdims=True);require(np.all(n>1e-12),'zero_quaternion');q/=n
        if len(q):q[0]=np.where(q[0,:,:1]<0,-q[0],q[0])
        for i in range(1,len(q)):q[i]=np.where(np.sum(q[i-1]*q[i],axis=-1,keepdims=True)<0,-q[i],q[i])
        arrays=dict(wrist_position_world_m=p.astype('<f4'),wrist_quaternion_wxyz=q.astype('<f4'),
                    actuator_target=u.astype('<f4'),actual_time_s=np.asarray(actual_time_s,dtype='<f8'),
                    reference_time_s=np.asarray(reference_time_s,dtype='<f8'),control_valid=np.ones(len(u),dtype='bool'))
    clock=clock_plan or ClockPlan.from_samples(arrays['actual_time_s'],arrays['reference_time_s'])
    boundary=boundary_conditions or {}
    manifest=dict(schema='trajectory.command_plan.v2',plan_id='pending',revision=1,binding=binding,encoding=encoding,
        base_plan_ref=binding.get('base_command_ref'),reference_prior_ref=binding.get('reference_intent_ref'),hand_order=list(hand_order),joint_names=list(joint_names),
        actuator_names=list(actuator_names),coordinate_convention=dict(position='world_m',quaternion='world_wxyz',rotation_residual='world_left'),
        actual_start_step=int(actual_start_step),dt_s=float(dt_s),command_steps=len(arrays['actuator_target']),boundary_conditions=boundary,
        representation_ref=representation_ref,compiled_payload_ref=None,clock_plan=clock.to_dict(),clock_plan_ref={'sha256':clock.digest()},
        numeric_policy=NUMERIC_POLICY,compiler_version=VERSION,provenance=provenance or {})
    manifest['compiled_digest']=payload_digest(arrays,manifest);manifest['plan_id']='command_'+manifest['compiled_digest'][:24]
    validate_arrays(manifest,arrays,lower=lower,upper=upper)
    check_boundary(arrays,boundary,float(dt_s))
    return CompiledPlan(manifest,arrays,clock)

def check_boundary(a,b,dt):
    allowed={'previous_actuator_target','previous_wrist_position_world_m','previous_wrist_quaternion_wxyz',
             'max_joint_velocity','max_joint_acceleration','max_wrist_speed_m_s','max_wrist_angular_speed_rad_s',
             'exit_actuator_target','exit_wrist_position_world_m','exit_tolerance','source',
             'max_position_jump_m','max_rotation_jump_rad','max_joint_jump_rad'}
    require(not set(b)-allowed,'unknown_boundary_fields')
    if not len(a['actuator_target']):return
    for field,target in [('previous_actuator_target','actuator_target'),('previous_wrist_position_world_m','wrist_position_world_m'),('previous_wrist_quaternion_wxyz','wrist_quaternion_wxyz'),('exit_actuator_target','actuator_target'),('exit_wrist_position_world_m','wrist_position_world_m')]:
        if field in b:require(np.asarray(b[field]).shape==a[target].shape[1:] and np.isfinite(b[field]).all(),'boundary_shape:'+field)
    for field in ('max_joint_velocity','max_joint_acceleration'):
        if field in b:require(np.asarray(b[field]).shape in ((),a['actuator_target'].shape[1:]),'boundary_shape:'+field)
    def normalized_quat(value):
        norm=np.linalg.norm(value,axis=-1,keepdims=True);require(np.all(norm>1e-12),'boundary_zero_quaternion');return value/norm
    for key,prev,limit in [('actuator_target','previous_actuator_target','max_joint_velocity'),
                           ('wrist_position_world_m','previous_wrist_position_world_m','max_wrist_speed_m_s')]:
        x=a[key].astype('float64')
        if prev in b:x=np.concatenate([np.asarray(b[prev],dtype='float64')[None],x],axis=0)
        if limit in b:
            d=np.diff(x,axis=0)/dt
            magnitude=np.linalg.norm(d,axis=-1) if key.startswith('wrist') else np.abs(d)
            require(np.all(magnitude<=np.asarray(b[limit])+1e-8),'boundary_velocity:'+key)
        if key=='actuator_target' and 'max_joint_acceleration' in b:
            require(np.all(np.abs(np.diff(x,n=2,axis=0)/dt**2)<=np.asarray(b['max_joint_acceleration'])+1e-8),'boundary_acceleration')
    if 'max_wrist_angular_speed_rad_s' in b:
        q=a['wrist_quaternion_wxyz'].astype('float64')
        if 'previous_wrist_quaternion_wxyz' in b:q=np.concatenate([np.asarray(b['previous_wrist_quaternion_wxyz'])[None],q])
        q=normalized_quat(q)
        angle=2*np.arccos(np.clip(np.abs(np.sum(q[1:]*q[:-1],axis=-1)),0,1))/dt
        require(np.all(angle<=b['max_wrist_angular_speed_rad_s']+1e-6),'boundary_angular_velocity')
    for field,previous,limit in [('actuator_target','previous_actuator_target','max_joint_jump_rad'),
                                 ('wrist_position_world_m','previous_wrist_position_world_m','max_position_jump_m')]:
        if limit in b:
            require(previous in b,'missing_previous_control:'+previous)
            delta=a[field][0].astype('float64')-np.asarray(b[previous])
            magnitude=np.linalg.norm(delta,axis=-1) if field.startswith('wrist') else np.abs(delta)
            require(np.all(magnitude<=np.asarray(b[limit])+1e-8),'control_jump:'+field)
    if 'max_rotation_jump_rad' in b:
        require('previous_wrist_quaternion_wxyz' in b,'missing_previous_quaternion')
        previous=np.asarray(b['previous_wrist_quaternion_wxyz']);current=a['wrist_quaternion_wxyz'][0].astype('float64')
        angle=2*np.arccos(np.clip(np.abs(np.sum(normalized_quat(previous)*normalized_quat(current),axis=-1)),0,1))
        require(np.all(angle<=b['max_rotation_jump_rad']+1e-6),'rotation_jump')
    tolerance=float(b.get('exit_tolerance',0))
    for key,dest in [('actuator_target','exit_actuator_target'),('wrist_position_world_m','exit_wrist_position_world_m')]:
        if dest in b:require(np.all(np.abs(a[key][-1]-b[dest])<=tolerance),'exit_boundary:'+key)

def _record_file_sync(kind, duration_s):
    try:
        from repair.timing import record_file_sync
    except ImportError:
        return
    record_file_sync(kind, duration_s)


def save_plan(plan, directory):
    root=Path(directory).resolve();root.parent.mkdir(parents=True,exist_ok=True)
    if root.exists():
        reference={'path':str(root/'COMMAND.json'),'sha256':sha256(root/'COMMAND.json')}
        existing=load_plan(reference)
        require({k:v for k,v in existing.manifest.items() if k!='compiled_payload_ref'}=={k:v for k,v in plan.manifest.items() if k!='compiled_payload_ref'},'immutable_plan_collision')
        return reference
    with tempfile.TemporaryDirectory(dir=root.parent,prefix='.command-') as temporary:
        staged=Path(temporary)/'payload';staged.mkdir();payload=staged/'CONTROLS.npz'
        with payload.open('wb') as f:
            np.savez(f,**plan.arrays);f.flush()
            t0=time.perf_counter();os.fsync(f.fileno());_record_file_sync('fsync',time.perf_counter()-t0)
        manifest=dict(plan.manifest,compiled_payload_ref={'path':'CONTROLS.npz','sha256':sha256(payload)})
        with (staged/'COMMAND.json').open('w') as f:
            json.dump(manifest,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.write('\n');f.flush()
            t1=time.perf_counter();os.fsync(f.fileno());_record_file_sync('fsync',time.perf_counter()-t1)
        descriptor=os.open(staged,os.O_RDONLY)
        try:
            t2=time.perf_counter();os.fsync(descriptor);_record_file_sync('fsync',time.perf_counter()-t2)
        finally:os.close(descriptor)
        staged.rename(root)
        descriptor=os.open(root.parent,os.O_RDONLY)
        try:
            t3=time.perf_counter();os.fsync(descriptor);_record_file_sync('fsync',time.perf_counter()-t3)
        finally:os.close(descriptor)
    return {'path':str(root/'COMMAND.json'),'sha256':sha256(root/'COMMAND.json')}


def load_plan(reference, base=None, *, scene=None, expected_start=None, count=None):
    require(isinstance(reference,dict) and set(reference)=={'path','sha256'},'expected_path_hash_reference')
    path=Path(reference['path']);path=(Path(base)/path if base and not path.is_absolute() else path).resolve()
    require(path.is_file() and sha256(path)==reference['sha256'],'manifest_hash_mismatch')
    m=read_json(path);validate(m,COMMAND_SCHEMA)
    r=m['compiled_payload_ref'];require(isinstance(r,dict),'saved_payload_reference_required');rel=Path(r['path'])
    require(not rel.is_absolute() and '..' not in rel.parts and rel.name!='','unsafe_payload_reference')
    payload=path.parent/rel;require(payload.is_file() and sha256(payload)==r.get('sha256'),'payload_hash_mismatch')
    with np.load(payload,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    clock=validate_arrays(m,arrays);check_boundary(arrays,m['boundary_conditions'],m['dt_s'])
    if scene is not None:
        require(m['binding'].get('scene_identity')==scene.identity,'scene_identity_mismatch')
        require(m['hand_order']==[h['side'] for h in scene.b.hands],'hand_order_mismatch')
        require(m['joint_names']==[scene.m.joint(int(j)).name for j in scene.b.jids],'joint_names_mismatch')
        require(m['actuator_names']==[scene.m.actuator(i).name for i in range(scene.m.nu)],'actuator_order_mismatch')
        require(abs(m['dt_s']-scene.dt)<1e-15,'timestep_mismatch')
        require(np.all(arrays['actuator_target'][:,scene.b.aids]>=scene.lower) and np.all(arrays['actuator_target'][:,scene.b.aids]<=scene.upper),'joint_limits')
        nonhand=np.asarray([i for i in range(scene.m.nu) if i not in set(scene.b.aids)],dtype=int)
        if len(nonhand):require(np.array_equal(arrays['actuator_target'][:,nonhand],np.broadcast_to(np.asarray(scene.d.ctrl[nonhand],dtype='<f4'),(len(arrays['actuator_target']),len(nonhand)))),'nonhand_actuation_forbidden')
        limited=scene.m.actuator_ctrllimited.astype(bool)
        require(np.all(arrays['actuator_target'][:,limited]>=scene.m.actuator_ctrlrange[limited,0]) and np.all(arrays['actuator_target'][:,limited]<=scene.m.actuator_ctrlrange[limited,1]),'actuator_limits')
    if expected_start is not None:require(m['actual_start_step']==expected_start,'start_step_mismatch')
    if count is not None:require(0<=count<=len(arrays['actuator_target']),'insufficient_payload')
    return CompiledPlan(m,arrays,clock)

def slice_plan(plan, begin, end=None, *, binding=None):
    end=len(plan) if end is None else end
    require(type(begin) is int and type(end) is int and 0<=begin<=end<=len(plan),'invalid_slice')
    a={k:v[begin:end+1].copy() if k in ('actual_time_s','reference_time_s') else v[begin:end].copy() for k,v in plan.arrays.items()}
    m=dict(plan.manifest,binding=binding or plan.manifest['binding'],actual_start_step=plan.manifest['actual_start_step']+begin,
           command_steps=end-begin,compiled_payload_ref=None,boundary_conditions={},
           provenance=dict(plan.manifest['provenance'],parent_compiled_digest=plan.digest,parent_range=[begin,end]))
    clock=ClockPlan.from_samples(a['actual_time_s'],a['reference_time_s'],parent_clock_ref={'sha256':plan.clock.digest()})
    m.update(clock_plan=clock.to_dict(),clock_plan_ref={'sha256':clock.digest()})
    m['compiled_digest']=payload_digest(a,m);m['plan_id']='command_'+m['compiled_digest'][:24]
    validate_arrays(m,a);return CompiledPlan(m,a,clock)

def from_legacy(scene,branch,start,count,*,binding=None,provenance=None,clock_plan=None):
    """Compile legacy local+1 edit convention exactly once without physics."""
    from scipy.spatial.transform import Rotation
    saved=scene.snapshot()
    if clock_plan is None:edits,clock=scene.branch_plan(branch,start,count)
    else:
        require(isinstance(clock_plan,ClockPlan) and set(branch)<= {'offsets'},'legacy_clock_override_requires_offsets_only')
        edits=scene.offsets(branch,count);clock=clock_plan
        require(abs(clock.at(float(scene.d.time))-scene.start_clock.at(float(scene.d.time)))<1e-8,'legacy_clock_override_start')
        require(float(scene.d.time)+count*scene.dt<=clock.end_s+1e-7,'legacy_clock_override_horizon')
    position=[];quaternion=[];controls=[];actual=[float(scene.d.time)];reference=[clock.at(actual[0])]
    try:
        for i in range(count):
            scene.command(edits,i+1,reference[-1])
            position.append(scene.d.mocap_pos[[h['mocap_id'] for h in scene.b.hands]].copy())
            quaternion.append(scene.d.mocap_quat[[h['mocap_id'] for h in scene.b.hands]].copy())
            controls.append(scene.d.ctrl.copy());actual.append(actual[-1]+scene.dt);reference.append(clock.at(actual[-1]))
    finally:scene.restore(saved)
    from .bimanual import state_hash
    bind=dict(binding or {},scene_identity=scene.identity,start_state_digest=state_hash(saved))
    return compile_dense(position,quaternion,controls,actual,reference,hand_order=[h['side'] for h in scene.b.hands],
        joint_names=[scene.m.joint(int(j)).name for j in scene.b.jids],actuator_names=[scene.m.actuator(i).name for i in range(scene.m.nu)],
        binding=bind,actual_start_step=start,dt_s=scene.dt,encoding='reference_residual',clock_plan=clock_plan,
        provenance=dict(provenance or {},old_schema='bimanual.query.v1',composition_order='world_left',original_branch=branch))


def compile_arrays(scene, arrays, *, binding, clock=None, provenance=None,
                   boundary_conditions=None, representation=None, encoding='dense',
                   already_canonical=False):
    """Scene-bound convenience adapter used by family compilers and dense_direct."""
    require(binding.get('scene_identity')==scene.identity,'scene_identity_mismatch')
    bind=dict(binding)
    u32=np.asarray(arrays['actuator_target'],dtype='<f4')
    nonhand=np.asarray([i for i in range(scene.m.nu) if i not in set(scene.b.aids)],dtype=int)
    if len(nonhand):require(np.array_equal(u32[:,nonhand],np.broadcast_to(np.asarray(scene.d.ctrl[nonhand],dtype='<f4'),(len(u32),len(nonhand)))),'nonhand_actuation_forbidden')
    lower=np.where(scene.m.actuator_ctrllimited,scene.m.actuator_ctrlrange[:,0],-np.inf).astype(np.float64)
    upper=np.where(scene.m.actuator_ctrllimited,scene.m.actuator_ctrlrange[:,1],np.inf).astype(np.float64)
    if len(scene.b.aids):
        aids=np.asarray(scene.b.aids,dtype=int)
        lower[aids]=np.maximum(lower[aids],np.asarray(scene.lower,dtype=np.float64))
        upper[aids]=np.minimum(upper[aids],np.asarray(scene.upper,dtype=np.float64))
    return compile_dense(*(arrays[k] for k in ARRAYS[:5]),
        hand_order=[h['side'] for h in scene.b.hands],
        joint_names=[scene.m.joint(int(j)).name for j in scene.b.jids],
        actuator_names=[scene.m.actuator(i).name for i in range(scene.m.nu)],binding=bind,
        actual_start_step=round(float(arrays['actual_time_s'][0])/scene.dt),dt_s=scene.dt,
        clock_plan=clock,boundary_conditions=boundary_conditions,provenance=provenance,
        representation_ref=representation,encoding=encoding,already_canonical=already_canonical,
        lower=lower,upper=upper)
