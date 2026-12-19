from __future__ import annotations

from pathlib import Path
import numpy as np
from .common import GateError, arrays, load_clip, read_json, resolve, save_clip, se3, sha256, identifier
from .reused.egodex import read_hand_track
from .reused.mapping import CANONICAL_NAMES

OPERATIONS = {'pick_place', 'grasp', 'place', 'tool_use', 'articulated', 'handover',
              'bimanual', 'push', 'press', 'slide', 'in_hand', 'unknown'}


def ingest(config_path, out):
    """Normalize explicit array maps or native EgoDex; never guess units/order."""
    config_path = Path(config_path).resolve()
    c = read_json(config_path)
    path = resolve(config_path.parent, c['input'])
    side = c['hands']
    objects = c.get('objects', [])
    transform = se3(c['T_world_source'])
    if transform.shape != (4, 4):
        raise GateError('one_coordinate_transform_required')
    scale = float(c['length_scale_to_m'])
    if not np.isfinite(scale) or scale <= 0:
        raise GateError('invalid_length_scale')
    if c['format'] == 'egodex_hdf5':
        tracks = [read_hand_track(path, s) for s in side]
        k = np.stack([x.transforms[..., :3, 3] for x in tracks], axis=1)
        w = np.stack([x.transforms[:, 0] for x in tracks], axis=1)
        valid = np.stack([x.confidence >= c.get('min_confidence', .5) for x in tracks], axis=1)
        # The reused reader does not inspect timestamps; FPS is explicit here.
        fps = float(c['fps'])
        if not np.isfinite(fps) or fps <= 0:
            raise GateError('invalid_fps')
        a = {'timestamps': np.arange(len(k)) / fps, 'keypoints': k, 'wrist_pose': w,
             'valid': valid, 'source_frame': np.arange(len(k), dtype=np.int64)}
        if objects:
            raise GateError('egodex_has_no_native_object_pose_use_explicit_mapped_export')
    elif c['format'] == 'mapped_npz':
        raw = arrays(path)
        a = {target: raw[key].copy() for target, key in c['keys'].items()}
        if 'timestamps' not in a:
            fps = float(c['fps'])
            if not np.isfinite(fps) or fps <= 0:
                raise GateError('invalid_fps')
            a['timestamps'] = np.arange(len(a['keypoints'])) / fps
        order = c['keypoint_order']
        if len(order) != 21 or set(order) != set(CANONICAL_NAMES):
            raise GateError('explicit_21_keypoint_order_required')
        idx = [order.index(name) for name in CANONICAL_NAMES]
        a['keypoints'] = a['keypoints'][:, :, idx]
        if 'valid' not in a:
            raise GateError('validity_mask_required_do_not_silently_fill')
        a['valid'] = a['valid'][:, :, idx]
        a.setdefault('source_frame', np.arange(len(a['timestamps']), dtype=np.int64))
    else:
        raise GateError('unsupported_input_format')
    a['keypoints'] = (np.asarray(a['keypoints'], float) * scale) @ transform[:3, :3].T + transform[:3, 3]
    for field in ('wrist_pose', 'object_pose', 'object_initial_pose'):
        if field in a:
            pose = np.asarray(a[field], dtype=float).copy()
            observed = a.get('object_valid') if field == 'object_pose' else None
            if observed is not None and (observed.dtype != np.bool_ or observed.shape != pose.shape[:-2]):
                raise GateError('invalid_object_valid_mask')
            se3(pose if observed is None else pose[observed])
            pose[..., :3, 3] *= scale
            a[field] = transform @ pose
    n = len(a['timestamps'])
    if a['source_frame'].shape != (n,) or not np.issubdtype(a['source_frame'].dtype, np.integer):
        raise GateError('invalid_source_frame')
    op = c.get('op_type', 'unknown')
    if op not in OPERATIONS:
        raise GateError('unknown_operation_vocabulary')
    if not isinstance(c['license'], dict) or not c['license'].get('id') or not c['license'].get('url'):
        raise GateError('license_id_and_url_required')
    meta = dict(clip_id=identifier(c['clip_id']), source={'dataset': c['dataset'],
        'sequence': c['sequence'], 'path': str(path), 'sha256': sha256(path),
        'frame_range': [int(a['source_frame'][0]), int(a['source_frame'][-1])+1],
        'version': c['source_version']}, license=c['license'], hands=side, objects=objects,
        op_type=op, units='m', coordinate_frame='world_right_handed_z_up',
        keypoint_names=list(CANONICAL_NAMES), source_checks=c.get('source_checks', {}),
        contact_provenance=c.get('contact_provenance', 'not_available'),
        source_geometry_metrics=c.get('source_geometry_metrics', {}),
        import_config=c, import_config_sha256=sha256(config_path))
    return save_clip(out, meta, a)


def slice_clip(folder, segments_path, out):
    meta, a = load_clip(folder)
    segments = read_json(segments_path)
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    results = []
    for s in segments:
        start, end = s['start'], s['end']
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(a['timestamps']) or end-start < 3:
            raise GateError('slice_requires_three_frames_and_half_open_bounds')
        if s['op_type'] not in OPERATIONS:
            raise GateError('unknown_operation_vocabulary')
        cid = identifier(s['clip_id'])
        child = dict(meta, clip_id=cid, op_type=s['op_type'],
                     parent_clip_id=meta['clip_id'], parent_sha256=sha256(Path(folder)/'clip.json'),
                     slice_frames=[start, end], phase_annotations=s.get('phases', []),
                     initial_state_scope=s.get('initial_state_scope', 'unspecified'),
                     annotation_provenance=s.get('annotation_provenance', 'manual_unreviewed'))
        child['source'] = dict(meta['source'], frame_range=[int(a['source_frame'][start]), int(a['source_frame'][end-1])+1])
        sub = {k: v[start:end].copy() for k, v in a.items() if k != 'object_initial_pose'}
        if start == 0 and 'object_initial_pose' in a:
            sub['object_initial_pose'] = a['object_initial_pose'].copy()
        save_clip(root/cid, child, sub)
        results.append(str(root/cid))
    return results


def suggest_segments(folder, padding_s=.5):
    meta, a = load_clip(folder)
    if 'contact' not in a or not meta.get('objects'):
        raise GateError('contact_or_objects_missing_use_dataset_annotations', pending=True)
    if not np.isfinite(padding_s) or padding_s < 0:
        raise GateError('invalid_padding')
    known = np.all(a['contact'] >= 0, axis=(1, 2))
    active = np.any(a['contact'] == 1, axis=(1, 2)) & known
    cuts = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    t = a['timestamps']
    return [dict(clip_id=f"{meta['clip_id']}-{i:03d}",
                 start=int(np.searchsorted(t, t[start]-padding_s)),
                 end=int(np.searchsorted(t, t[end-1]+padding_s, side='right')),
                 contact_range=[int(start), int(end)], op_type='unknown',
                 initial_state_scope='unspecified', annotation_provenance='contact_proposal_needs_review')
            for i, (start, end) in enumerate(cuts) if end-start >= 3]


def source_quality(meta, a, thresholds):
    t, k = a['timestamps'], a['keypoints']
    dt = np.diff(t)
    velocity = np.gradient(k, t, axis=0)
    acceleration = np.gradient(velocity, t, axis=0)
    acc = np.linalg.norm(acceleration, axis=-1)
    bones = k[:, :, [4, 8, 12, 16, 20]] - k[:, :, 0, None]
    metrics = dict(frames=len(t), duration_s=float(t[-1]-t[0]),
                   fps_median=float(1/np.median(dt)), max_gap_ratio=float(dt.max()/np.median(dt)),
                   invalid_fraction=float(np.mean(~a['valid'])),
                   acceleration_p99_m_s2=float(np.quantile(acc, .99)),
                   acceleration_max_m_s2=float(acc.max()),
                   wrist_tip_span_median_m=float(np.median(np.linalg.norm(bones, axis=-1))),
                   source_geometry=meta.get('source_geometry_metrics', {}))
    reasons = []
    for key, threshold in [('max_gap_ratio', 'max_gap_ratio'), ('invalid_fraction', 'max_invalid_fraction'),
                           ('acceleration_p99_m_s2', 'max_acceleration_p99_m_s2')]:
        if metrics[key] > thresholds[threshold]:
            reasons.append('source_' + key)
    if np.any(np.diff(a['source_frame']) != 1):
        reasons.append('source_missing_or_reordered_frames')
    return metrics, reasons
