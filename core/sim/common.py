from __future__ import annotations

import hashlib
import os
import json
import re
import zipfile
from pathlib import Path
import numpy as np


class GateError(ValueError):
    def __init__(self, reason, *, pending=False):
        super().__init__(reason)
        self.pending = pending


def read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write_json(path, value):
    path=Path(path);temporary=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', value):
        raise GateError('invalid_identifier')
    return value


def new_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def resolve(base, value):
    p = Path(value)
    return (p if p.is_absolute() else Path(base) / p).resolve(strict=True)


def arrays(path):
    path = Path(path)
    if path.stat().st_size > 512 * 1024**2:
        raise GateError('npz_compressed_budget_exceeded')
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
        if len(entries) > 128 or sum(i.file_size for i in entries) > 1024 * 1024**2:
            raise GateError('npz_expanded_budget_exceeded')
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def se3(value):
    x = np.asarray(value, dtype=float)
    if x.shape[-2:] != (4, 4) or not np.isfinite(x).all():
        raise GateError('nonfinite_or_invalid_pose_shape')
    r = x[..., :3, :3]
    if (not np.allclose(x[..., 3, :], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-4)):
        raise GateError('invalid_rotation_or_reflected_frame')
    return x


def finite_array(x, shape, name):
    x = np.asarray(x, dtype=float)
    if x.shape != tuple(shape) or not np.isfinite(x).all():
        raise GateError('invalid_' + name)
    return x


def load_clip(folder):
    folder = Path(folder)
    meta = read_json(folder / 'clip.json')
    if meta['trajectory_sha256'] != sha256(folder / 'trajectory.npz'):
        raise GateError('trajectory_hash_mismatch')
    a = arrays(folder / 'trajectory.npz')
    t = np.asarray(a['timestamps'], float)
    n, hands, objects = len(t), meta['hands'], meta.get('objects', [])
    if n < 2 or t.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise GateError('invalid_timestamps')
    if not hands or len(set(hands)) != len(hands) or set(hands) - {'left', 'right'}:
        raise GateError('invalid_hand_sides')
    for name in objects:
        identifier(name)
    if len(set(objects)) != len(objects):
        raise GateError('duplicate_object_id')
    finite_array(a['keypoints'], (n, len(hands), 21, 3), 'keypoints')
    finite_array(a['wrist_pose'], (n, len(hands), 4, 4), 'wrist_pose')
    se3(a['wrist_pose'])
    if a['valid'].shape != (n, len(hands), 21) or a['valid'].dtype != np.bool_:
        raise GateError('invalid_valid_mask')
    mask = a.get('object_valid')
    if mask is not None and (mask.shape != (n, len(objects)) or mask.dtype != np.bool_):
        raise GateError('invalid_object_valid_mask')
    initial_only = meta.get('initial_only_objects', [])
    if (not isinstance(initial_only,list) or any(name not in objects for name in initial_only)
            or len(initial_only) != len(set(initial_only))):
        raise GateError('invalid_initial_only_objects')
    if initial_only and (mask is None or 'object_initial_pose' not in a or
                         any(mask[:,objects.index(name)].any() for name in initial_only)):
        raise GateError('initial_only_object_must_have_reset_and_no_pose_targets')
    if objects:
        poses = a['object_pose']
        shape = (n, len(objects), 4, 4)
        if mask is None:
            finite_array(poses, shape, 'object_pose')
        elif poses.shape != shape:
            raise GateError('invalid_object_pose')
        se3(poses if mask is None else poses[mask])
    if 'object_initial_pose' in a:
        initial = finite_array(a['object_initial_pose'], (len(objects), 4, 4), 'object_initial_pose')
        se3(initial)
    if 'contact' in a:
        contact = a['contact']
        if contact.shape != (n, len(hands), len(objects)) or not np.isin(contact, [-1, 0, 1]).all():
            raise GateError('invalid_contact_labels')
    if meta.get('units') != 'm' or meta.get('coordinate_frame') != 'world_right_handed_z_up':
        raise GateError('noncanonical_units_or_frame')
    return meta, a


def save_clip(out, meta, a):
    out = new_dir(out)
    np.savez_compressed(out / 'trajectory.npz', **a)
    meta = dict(meta, schema_version=1, trajectory_sha256=sha256(out / 'trajectory.npz'))
    write_json(out / 'clip.json', meta)
    load_clip(out)
    return out
