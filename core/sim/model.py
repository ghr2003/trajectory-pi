from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from xml.etree import ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation, Slerp
from .common import GateError, digest, finite_array, resolve, se3, sha256


def hash_compiled_model(model: mujoco.MjModel) -> str:
    """Compute the exact SHA-256 digest of a compiled MjModel entirely in memory."""
    nbytes = int(mujoco.mj_sizeModel(model))
    if nbytes <= 0:
        raise ValueError(f'compiled_scene_invalid_size: mj_sizeModel returned {nbytes}')
    buf = np.empty((nbytes, 1), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    return hashlib.sha256(buf.tobytes()).hexdigest()


def save_compiled_model_checked(
    model: mujoco.MjModel,
    path: Path | str,
    *,
    min_free_margin_bytes: int = 16 * 1024 * 1024,
) -> int:
    """Atomically write a compiled MjModel with disk-space and truncation verification.

    Serializes in memory via mj_saveModel(..., None, buf) and writes through Python
    file I/O + fsync + size check + os.replace so ENOSPC / partial writes always raise
    explicit OSError(errno.ENOSPC, ...) instead of leaving a truncated .mjb file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = int(mujoco.mj_sizeModel(model))
    if expected <= 0:
        raise ValueError(f'compiled_scene_invalid_size: mj_sizeModel returned {expected}')
    margin = max(0, int(min_free_margin_bytes))
    free = int(shutil.disk_usage(target.parent).free)
    required = expected + margin
    if free < required:
        raise OSError(
            errno.ENOSPC,
            f'Insufficient disk space to write compiled scene ({target}): '
            f'need {required} bytes, free {free} bytes',
        )
    buf = np.empty((expected, 1), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    payload = buf.tobytes()
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            written = stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        actual = tmp_path.stat().st_size
        if (written is not None and int(written) != expected) or actual != expected:
            raise OSError(
                errno.ENOSPC,
                f'compiled_scene_disk_write_truncated: expected {expected} bytes, '
                f'wrote {actual} bytes at {target}',
            )
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return expected


def named(model, kind, name):
    i = mujoco.mj_name2id(model, kind, name)
    if i < 0:
        raise GateError('model_name_missing:' + name, pending=True)
    return i


def descendants(model, root):
    selected = {root}
    for b in range(root+1, model.nbody):
        if int(model.body_parentid[b]) in selected:
            selected.add(b)
    return selected


def body_pose(data, body):
    p = np.eye(4)
    p[:3, :3] = data.xmat[body].reshape(3, 3)
    p[:3, 3] = data.xpos[body]
    return p


def pose_quaternion(pose, *, native=False):
    rotation = pose[:3, :3]
    if native:
        # Match the native reset writer's SO(3) conversion for rounded RGB rotations.
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=float).reshape(9))
        return quat
    return Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]


def set_free(model, data, jid, pose, *, native=False):
    address = model.jnt_qposadr[jid]
    data.qpos[address:address+7] = np.r_[pose[:3, 3], pose_quaternion(pose, native=native)]


def effective_force_range(model, joint, actuator):
    """Bounds for one direct, unit-gear servo; joint clamping is post transmission."""
    bounds = []
    for enabled, value in ((model.actuator_forcelimited[actuator], model.actuator_forcerange[actuator]),
                           (model.jnt_actfrclimited[joint], model.jnt_actfrcrange[joint])):
        if enabled:
            if not np.isfinite(value).all() or not value[0] < 0 < value[1]:
                raise GateError('invalid_actuation_force_range', pending=True)
            bounds.append(value)
    if not bounds:
        raise GateError('unbounded_actuator_force', pending=True)
    return np.array([max(b[0] for b in bounds), min(b[1] for b in bounds)])


class PoseSampler:
    def __init__(self, t, poses):
        self.t = t
        self.p = poses
        # GPU command construction consumes the stored matrices directly.
        # Build the native interpolator only when the native path uses it.
        self.slerp = None

    def at(self, time):
        if self.slerp is None:
            self.slerp = Slerp(self.t, Rotation.from_matrix(self.p[:, :3, :3]))
        time = np.clip(time, self.t[0], self.t[-1])
        out = np.eye(4)
        out[:3, :3] = self.slerp(time).as_matrix()
        out[:3, 3] = [np.interp(time, self.t, self.p[:, i, 3]) for i in range(3)]
        return out


class Binding:
    """One scene binding; currently supports floating hands with explicit mocap wrists.

    Finger actuators must be native position servos with finite output force bounds.
    Objects can be free rigid bodies or passive articulated trees in the full MJCF.
    """
    def __init__(self, config, base, meta, *, compiled_model=None):
        self.config = config
        conversion = config.get('reset_rotation_conversion', 'scipy')
        if conversion not in ('scipy', 'mujoco'):
            raise GateError('unknown_reset_rotation_conversion')
        self.native_reset_rotation = conversion == 'mujoco'
        self.path = resolve(base, config['scene'])
        hands = meta['hands']
        if (not isinstance(hands, list) or not 1 <= len(hands) <= 2 or len(set(hands)) != len(hands)
                or not set(hands) <= {'left', 'right'}):
            raise GateError('one_or_two_ordered_participating_hands_required')
        if [h['side'] for h in config['hands']] != hands:
            raise GateError('model_hand_order_differs_from_clip')
        if compiled_model is None:
            self.model = m = mujoco.MjModel.from_xml_path(str(self.path))
        else:
            if not isinstance(compiled_model, mujoco.MjModel):
                raise TypeError('compiled_model must be a native MjModel')
            if sha256(self.path) != config['source_scene_sha256']:
                raise GateError('compiled_model_source_xml_changed')
            tree = ET.parse(self.path).getroot()
            if tree.findall('.//include'):
                raise GateError('precompiled_binding_requires_self_contained_scene')
            compiler = tree.find('compiler')
            dependencies = set()
            for node in tree.findall('./asset/*'):
                if 'file' not in node.attrib:
                    continue
                kind = 'texturedir' if node.tag == 'texture' else 'meshdir'
                prefix = compiler.get(kind, compiler.get('assetdir', '')) if compiler is not None else ''
                dependencies.add(resolve(self.path.parent / prefix, node.attrib['file']))
            declared = {resolve(self.path.parent, name): value for name, value in config['source_asset_sha256'].items()}
            if set(declared) != dependencies:
                raise GateError('compiled_model_asset_manifest_incomplete')
            for path, expected in declared.items():
                if sha256(path) != expected:
                    raise GateError('compiled_model_source_asset_changed:' + str(path))
            self.model = m = compiled_model
        for joint in range(m.njnt):
            if m.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                first = int(m.jnt_dofadr[joint])
                if np.any(m.dof_armature[first:first+6] != 0):
                    raise GateError('free_body_has_nonzero_armature')
        self.data = mujoco.MjData(m)
        self.model_hash = hash_compiled_model(m)
        expected_hash = (config['expected_compiled_scene_sha256'] if compiled_model is not None
                         else config.get('expected_compiled_scene_sha256'))
        if compiled_model is not None and not expected_hash:
            raise GateError('precompiled_model_hash_required')
        if expected_hash and expected_hash != self.model_hash:
            raise GateError('compiled_scene_version_mismatch', pending=True)
        self.identity = digest(dict(config=config, compiled_model=self.model_hash, mujoco=mujoco.__version__))
        self.hands, self.objects = [], []
        all_joints, all_actuators, all_wrist_actuators, all_bodies = [], [], [], set()
        from .wrist_wrench import resolve_wrist_site_actuators
        for h in config['hands']:
            if h['side'] not in meta['hands']:
                raise GateError('model_hand_missing_from_clip')
            x = dict(h)
            x['source_index'] = meta['hands'].index(h['side'])
            x['body_id'] = named(m, mujoco.mjtObj.mjOBJ_BODY, h['root_body'])
            x['body_ids'] = descendants(m, x['body_id'])
            if all_bodies & x['body_ids']:
                raise GateError('overlapping_hand_body_trees')
            all_bodies |= x['body_ids']
            x['free_id'] = named(m, mujoco.mjtObj.mjOBJ_JOINT, h['free_joint'])
            if m.jnt_type[x['free_id']] != mujoco.mjtJoint.mjJNT_FREE or m.jnt_bodyid[x['free_id']] != x['body_id']:
                raise GateError('hand_root_requires_matching_free_joint')
            driver = named(m, mujoco.mjtObj.mjOBJ_BODY, h['mocap_body'])
            x['mocap_id'] = int(m.body_mocapid[driver])
            if x['mocap_id'] < 0:
                raise GateError('wrist_driver_is_not_mocap')
            weld_found = any(m.eq_type[e] == mujoco.mjtEq.mjEQ_WELD and m.eq_active0[e]
                and {int(m.eq_obj1id[e]), int(m.eq_obj2id[e])} == {driver, x['body_id']} for e in range(m.neq))
            if h.get('wrist_actuator_names'):
                wrist_aids = [named(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in h['wrist_actuator_names']]
            else:
                wrist_aids = resolve_wrist_site_actuators(m, x['body_id'], driver)
            if wrist_aids:
                if weld_found:
                    raise GateError('duplicate_wrist_drive_weld_and_site_actuators')
                if len(wrist_aids) != 6 or len(set(wrist_aids)) != 6:
                    raise GateError('invalid_wrist_site_actuator_count')
                for wact in wrist_aids:
                    sid = int(m.actuator_trnid[wact, 0])
                    rid = int(m.actuator_trnid[wact, 1]) if m.actuator_trnid.shape[1] > 1 else -1
                    fr = m.actuator_forcerange[wact]
                    if (int(m.actuator_trntype[wact]) != int(mujoco.mjtTrn.mjTRN_SITE)
                        or sid < 0 or rid < 0
                        or int(m.site_bodyid[sid]) != x['body_id']
                        or int(m.site_bodyid[rid]) != driver
                        or not bool(m.actuator_forcelimited[wact])
                        or not np.isfinite(fr).all() or not (fr[0] < 0 < fr[1])
                        or m.actuator_gaintype[wact] != mujoco.mjtGain.mjGAIN_FIXED
                        or m.actuator_biastype[wact] != mujoco.mjtBias.mjBIAS_AFFINE
                        or m.actuator_dyntype[wact] != mujoco.mjtDyn.mjDYN_NONE
                        or m.actuator_gainprm[wact, 0] <= 0
                        or not np.isclose(m.actuator_biasprm[wact, 1], -m.actuator_gainprm[wact, 0])
                        or m.actuator_biasprm[wact, 0] != 0):
                        raise GateError('invalid_wrist_site_actuator:' + str(m.actuator(wact).name))
                gear_mat = np.asarray(m.actuator_gear[wrist_aids], dtype=np.float64)
                if int(np.linalg.matrix_rank(gear_mat)) != 6:
                    raise GateError('wrist_site_actuators_rank_deficient')
                x['wrist_aids'] = np.asarray(wrist_aids, dtype=int)
                x['wrist_drive_mode'] = 'site_position_6dof'
            elif weld_found:
                x['wrist_aids'] = np.zeros(0, dtype=int)
                x['wrist_drive_mode'] = 'weld'
            else:
                raise GateError('wrist_driver_weld_missing')
            x['calibration'] = se3(h['T_wrist_root'])
            if x['calibration'].shape != (4, 4):
                raise GateError('invalid_wrist_calibration')
            x['jids'] = np.array([named(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in h['joint_names']])
            x['aids'] = np.array([named(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in h['actuator_names']])
            size = len(x['jids'])
            if not size or len(x['aids']) != size:
                raise GateError('joint_actuator_count_mismatch')
            if any(m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or m.jnt_bodyid[j] not in x['body_ids'] for j in x['jids']):
                raise GateError('only_named_hand_hinge_joints_supported')
            force_ranges = []
            for j, act in zip(x['jids'], x['aids']):
                if (m.actuator_trntype[act] != mujoco.mjtTrn.mjTRN_JOINT or m.actuator_trnid[act, 0] != j
                    or not np.allclose(m.actuator_gear[act], [1, 0, 0, 0, 0, 0])
                    or m.actuator_gaintype[act] != mujoco.mjtGain.mjGAIN_FIXED
                    or m.actuator_biastype[act] != mujoco.mjtBias.mjBIAS_AFFINE
                    or m.actuator_dyntype[act] != mujoco.mjtDyn.mjDYN_NONE
                    or m.actuator_gainprm[act, 0] <= 0
                    or not np.isclose(m.actuator_biasprm[act, 1], -m.actuator_gainprm[act, 0])
                    or m.actuator_biasprm[act, 0] != 0):
                    raise GateError('requires_direct_position_servo:' + h['joint_names'][list(x['jids']).index(j)])
                force_ranges.append(effective_force_range(m, j, act))
            x['effective_force_range'] = np.asarray(force_ranges)
            limits = h['limits']
            for field in ('lower', 'upper', 'velocity', 'acceleration', 'torque'):
                x[field] = finite_array(limits[field], (size,), field)
            if np.any(x['lower'] >= x['upper']) or any(np.any(x[f] <= 0) for f in ('velocity', 'acceleration', 'torque')):
                raise GateError('invalid_hardware_limits')
            if (not m.jnt_limited[x['jids']].all() or np.any(x['lower'] < m.jnt_range[x['jids'], 0])
                    or np.any(x['upper'] > m.jnt_range[x['jids'], 1])):
                raise GateError('hardware_limits_exceed_model_limits')
            if (not m.actuator_ctrllimited[x['aids']].all()
                or np.any(x['lower'] < m.actuator_ctrlrange[x['aids'], 0])
                or np.any(x['upper'] > m.actuator_ctrlrange[x['aids'], 1])):
                raise GateError('position_control_range_does_not_cover_limits')
            if np.any(np.abs(x['effective_force_range']) > x['torque'][:, None] + 1e-9):
                raise GateError('actuator_force_exceeds_declared_hardware_torque')
            x['qadr'] = m.jnt_qposadr[x['jids']]
            x['vadr'] = m.jnt_dofadr[x['jids']]
            mapping = h['sites']
            x['indices'] = np.array([int(k) for k in mapping])
            if np.any(x['indices'] < 0) or np.any(x['indices'] > 20) or len(mapping) < 1:
                raise GateError('invalid_keypoint_site_mapping')
            x['sites'] = np.array([named(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in mapping.values()])
            if any(m.site_bodyid[s] not in x['body_ids'] for s in x['sites']):
                raise GateError('site_outside_hand')
            x['slice'] = slice(len(all_joints), len(all_joints)+size)
            all_joints.extend(x['jids']); all_actuators.extend(x['aids']); all_wrist_actuators.extend(x['wrist_aids'])
            self.hands.append(x)
        if [h['side'] for h in self.hands] != meta['hands']:
            raise GateError('all_source_hands_must_be_bound_once')
        if (len(set(all_joints)) != len(all_joints)
                or len(set(all_actuators)) != len(all_actuators)
                or len(set(all_wrist_actuators)) != len(all_wrist_actuators)
                or (set(all_actuators) & set(all_wrist_actuators))):
            raise GateError('duplicate_controlled_joint')
        if (set(all_actuators) | set(all_wrist_actuators)) != set(range(m.nu)):
            raise GateError('unbound_or_object_actuators_not_allowed')
        self.jids, self.aids = np.asarray(all_joints), np.asarray(all_actuators)
        self.wrist_aids = np.asarray(all_wrist_actuators, dtype=int)
        self.qadr, self.vadr = m.jnt_qposadr[self.jids], m.jnt_dofadr[self.jids]
        for o in config.get('objects', []):
            x = dict(o)
            if o['id'] not in meta.get('objects', []):
                raise GateError('object_missing_source_pose')
            x['source_index'] = meta['objects'].index(o['id'])
            x['body_id'] = named(m, mujoco.mjtObj.mjOBJ_BODY, o['body'])
            x['body_ids'] = descendants(m, x['body_id'])
            if all_bodies & x['body_ids']:
                raise GateError('overlapping_hand_object_or_object_trees')
            all_bodies |= x['body_ids']
            if any(m.body_mocapid[b] >= 0 for b in x['body_ids']):
                raise GateError('kinematic_object_forbidden')
            if o.get('free_joint'):
                x['free_id'] = named(m, mujoco.mjtObj.mjOBJ_JOINT, o['free_joint'])
                if m.jnt_type[x['free_id']] != mujoco.mjtJoint.mjJNT_FREE or m.jnt_bodyid[x['free_id']] != x['body_id']:
                    raise GateError('invalid_object_free_joint')
            else:
                x['free_id'] = None
                if not any(m.jnt_bodyid[j] in x['body_ids'] for j in range(m.njnt)):
                    raise GateError('object_has_no_dynamic_dof')
            self.objects.append(x)
        if sorted(o['id'] for o in self.objects) != sorted(meta.get('objects', [])):
            raise GateError('all_objects_must_be_bound_once')
        object_bodies = set().union(*(o['body_ids'] for o in self.objects))
        for e in range(m.neq):
            if int(m.eq_type[e]) in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
                if int(m.eq_obj1id[e]) in object_bodies or int(m.eq_obj2id[e]) in object_bodies:
                    raise GateError('object_equality_assistance_forbidden')
            else:
                # Tendon/joint equality coupling needs an explicit audited backend.
                raise GateError('unsupported_equality_type', pending=True)
        self.monitored = {name: named(m, mujoco.mjtObj.mjOBJ_JOINT, name) for name in config.get('passive_joint_names', [])}
        if any(int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) for j in self.monitored.values()):
            raise GateError('monitored_joint_must_be_scalar')
        self.support_geoms = {named(m, mujoco.mjtObj.mjOBJ_GEOM, s) for s in config.get('support_geoms', [])}

    def limits(self, field):
        return np.concatenate([h[field] for h in self.hands])

    def root_poses(self, a):
        if self.config.get('wrist_source') == 'published_robot_reference':
            poses = se3(a['reference_robot_root'])
            if poses.shape != (len(a['timestamps']),len(self.hands),4,4):
                raise GateError('published_robot_root_shape_mismatch')
            return poses[:, [h['source_index'] for h in self.hands]].copy()
        return np.stack([a['wrist_pose'][:, h['source_index']] @ h['calibration'] for h in self.hands], axis=1)

    def initialize(self, a, roots, q=None):
        initial_objects = a.get('object_initial_pose')
        if self.objects and initial_objects is None:
            if 'object_valid' in a and not np.all(a['object_valid'][0]):
                raise GateError('missing_object_initial_state', pending=True)
            initial_objects = a['object_pose'][0]
        mujoco.mj_resetData(self.model, self.data)
        for i, h in enumerate(self.hands):
            set_free(self.model, self.data, h['free_id'], roots[0, i], native=self.native_reset_rotation)
        if q is not None:
            self.data.qpos[self.qadr] = q
        for o in self.objects:
            if o['free_id'] is not None:
                set_free(self.model, self.data, o['free_id'], initial_objects[o['source_index']], native=self.native_reset_rotation)
        initial = self.config.get('initial_joint_positions', {})
        for name, value in initial.items():
            j = named(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j not in self.monitored.values() or j in self.jids or not np.isfinite(value):
                raise GateError('invalid_initial_passive_joint')
            self.data.qpos[self.model.jnt_qposadr[j]] = value
        self.command(roots[0], self.data.qpos[self.qadr], native=self.native_reset_rotation)
        mujoco.mj_forward(self.model, self.data)
        for o in self.objects:
            if not np.allclose(body_pose(self.data, o['body_id']), initial_objects[o['source_index']], atol=1e-4):
                raise GateError('scene_object_initial_pose_mismatch')

    def command(self, roots, q, *, native=False):
        for pose, h in zip(roots, self.hands):
            self.data.mocap_pos[h['mocap_id']] = pose[:3, 3]
            self.data.mocap_quat[h['mocap_id']] = pose_quaternion(pose, native=native)
        self.data.ctrl[self.aids] = q
        if len(self.wrist_aids):
            self.data.ctrl[self.wrist_aids] = 0.0

    def snapshot(self, out):
        save_compiled_model_checked(self.model, Path(out) / 'scene.mjb')
