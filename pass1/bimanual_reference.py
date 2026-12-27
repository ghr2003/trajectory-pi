"""Export one compiled H=1/H=2 scene and its calibrated state as ReferenceBundle."""
import copy
import hashlib
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import numpy as np

from frontend.components import artifact, checked, read, sha

RETARGET_ARCHIVE_VERSION_V2 = 'reference_retarget.v2'
SYNCED_HUMAN_INPUTS_BUNDLE_SCHEMA = 'reference_bundle.synced_human_inputs.v1'
VALID_SYNC_STATUSES = ('synced', 'verified_identity', 'missing_semantic_evidence')


def _canonical_array_sha256(arr):
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.shape).encode('utf-8'))
    h.update(c.dtype.str.encode('utf-8'))
    h.update(c.tobytes())
    return h.hexdigest()


def _validate_rigid_se3_4d(arr, label):
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 4 or a.shape[2:] != (4, 4):
        return False, f'{label}: invalid shape {tuple(a.shape)}'
    if not np.isfinite(a).all():
        return False, f'{label}: nonfinite values'
    bottom_err = float(np.max(np.abs(a[..., 3, :] - np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))))
    if bottom_err > 1e-4:
        return False, f'{label}: invalid homogeneous bottom row ({bottom_err:.3e})'
    rot = a[..., :3, :3]
    rtr = np.einsum('...ji,...jk->...ik', rot, rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3, dtype=np.float64))))
    if ortho_err > 1e-3:
        return False, f'{label}: non-orthonormal rotation ({ortho_err:.3e})'
    dets = np.linalg.det(rot)
    if float(np.min(dets)) <= 0.0 or float(np.max(np.abs(dets - 1.0))) > 1e-3:
        return False, f'{label}: invalid rotation determinant (min={float(np.min(dets)):.4f}, max={float(np.max(dets)):.4f})'
    return True, None


def _is_valid_semantic_phases_doc(doc):
    return isinstance(doc, dict) and isinstance(doc.get('entities'), dict)


def _read_optional_bound_json(record, *, bundle_dir=None):
    if not isinstance(record, dict) or not isinstance(record.get('path'), str) or not record['path'].strip():
        return None
    raw_p = Path(record['path'])
    resolved_p = raw_p if raw_p.is_absolute() else ((bundle_dir / raw_p) if bundle_dir is not None else raw_p)
    if not resolved_p.is_file():
        return None
    if isinstance(record.get('sha256'), str) and record['sha256'].strip():
        verified_p = checked(dict(record, path=str(resolved_p.resolve())))
        return read(verified_p)
    return read(resolved_p.resolve())


def _extract_semantic_phases_from_bundle(bundle, *, meta=None, bundle_dir=None):
    """Safely extract semantic_phases / phase_interaction_contract from bundle, config, or coupling."""
    if not isinstance(bundle, dict):
        return None
    for cand in (
        bundle.get('semantic_phases'),
        meta.get('semantic_phases') if isinstance(meta, dict) else None,
        bundle.get('phase_interaction_contract'),
    ):
        if _is_valid_semantic_phases_doc(cand):
            return copy.deepcopy(cand)

    arts = bundle.get('artifacts') if isinstance(bundle.get('artifacts'), dict) else {}
    cfg_doc = _read_optional_bound_json(arts.get('config'), bundle_dir=bundle_dir)
    if isinstance(cfg_doc, dict):
        for key in ('semantic_phases', 'phase_interaction_contract'):
            if _is_valid_semantic_phases_doc(cfg_doc.get(key)):
                return copy.deepcopy(cfg_doc[key])

    coup_doc = _read_optional_bound_json(arts.get('coupling_contract'), bundle_dir=bundle_dir)
    if isinstance(coup_doc, dict):
        for key in ('phase_interaction_contract', 'semantic_phases'):
            if _is_valid_semantic_phases_doc(coup_doc.get(key)):
                return copy.deepcopy(coup_doc[key])

    sources = bundle.get('sources') if isinstance(bundle.get('sources'), dict) else {}
    vss_doc = _read_optional_bound_json(sources.get('video_semantic_spec'), bundle_dir=bundle_dir)
    if _is_valid_semantic_phases_doc(vss_doc):
        return copy.deepcopy(vss_doc)
    return None


def load_and_verify_synced_human_inputs(
    bundle_or_result,
    *,
    reference_npz_path=None,
    expected_hands=None,
    expected_source_frames=None,
    expected_timestamps=None,
):
    """Load and cryptographically verify optional Stage-2 synced human inputs from a ReferenceBundle.

    - Legacy bundles (such as 211d) without ``synced_human_inputs`` metadata return cleanly with
      ``status='unavailable'``, ``reason='synced_human_keypoints_unavailable'``,
      ``keypoints_synced_verified=False``, ``legacy_bundle=True`` (never raises).
    - New bundles with ``sync_status='missing_semantic_evidence'`` (or ``keypoints_synced_verified=False``)
      return ``status='unavailable'`` and NEVER enable synced mode even if extra arrays exist in NPZ.
    - Bundles declaring ``keypoints_synced_verified=True`` fail closed (raising ``ValueError``) on any
      missing array, SHA-256 mismatch, non-finite/non-SE(3) corruption, hand-order swap, missing/out-of-order
      source frame, or retimed timestamp mismatch.
    """
    bundle_dir = None
    if isinstance(bundle_or_result, (str, Path)):
        bpath = Path(bundle_or_result).resolve(strict=True)
        bundle = read(bpath)
        bundle_dir = bpath.parent
    elif isinstance(bundle_or_result, dict):
        bundle = bundle_or_result
    else:
        raise ValueError('bundle_or_result must be a Path or ReferenceBundle dict')

    meta = bundle.get('synced_human_inputs')
    if meta is None:
        return dict(
            status='unavailable',
            reason='synced_human_keypoints_unavailable',
            sync_status='unavailable_legacy_bundle',
            keypoints_synced_verified=False,
            legacy_bundle=True,
            arrays=None,
            metadata=None,
            semantic_phases=_extract_semantic_phases_from_bundle(bundle, bundle_dir=bundle_dir),
        )
    if not isinstance(meta, dict):
        raise ValueError('Corrupted synced_human_inputs metadata: expected JSON object')
    sync_status = meta.get('sync_status')
    if sync_status not in VALID_SYNC_STATUSES:
        raise ValueError(f'Corrupted synced_human_inputs: invalid sync_status {sync_status!r}')
    verified_flag = meta.get('keypoints_synced_verified')
    if not isinstance(verified_flag, bool):
        raise ValueError('Corrupted synced_human_inputs: keypoints_synced_verified must be boolean')
    if verified_flag and sync_status not in ('synced', 'verified_identity'):
        raise ValueError(
            f'Corrupted synced_human_inputs: sync_status={sync_status!r} cannot claim keypoints_synced_verified=True'
        )
    if not verified_flag:
        return dict(
            status='unavailable',
            reason=str(meta.get('reason') or sync_status or 'missing_semantic_evidence'),
            sync_status=sync_status,
            keypoints_synced_verified=False,
            legacy_bundle=False,
            arrays=None,
            metadata=copy.deepcopy(meta),
            semantic_phases=_extract_semantic_phases_from_bundle(bundle, meta=meta, bundle_dir=bundle_dir),
        )

    if reference_npz_path is not None:
        ref_path = Path(reference_npz_path).resolve(strict=True)
    else:
        ref_rec = (bundle.get('artifacts') or {}).get('reference')
        if isinstance(ref_rec, dict) and bundle_dir is not None:
            ref_path = checked(dict(ref_rec, path=str((bundle_dir / ref_rec['path']).resolve())))
        elif isinstance(bundle.get('reference'), str):
            ref_path = Path(bundle['reference']).resolve(strict=True)
        else:
            raise ValueError('Cannot resolve retarget.npz path for synced_human_inputs verification')

    declared_hashes = meta.get('array_sha256')
    required_keys = ('keypoints_synced', 'wrist_synced', 'hand_valid', 'source_frames', 'timestamps')
    if not isinstance(declared_hashes, dict) or not all(isinstance(declared_hashes.get(k), str) and len(declared_hashes[k]) == 64 for k in required_keys):
        raise ValueError('Corrupted synced_human_inputs: missing declared array_sha256 entries')

    with np.load(ref_path, allow_pickle=False) as z:
        missing_keys = [k for k in (*required_keys, 'synced_hand_sides') if k not in z.files]
        if missing_keys:
            raise ValueError(f'Corrupted synced_human_inputs: missing required arrays in retarget.npz: {missing_keys}')
        kp = np.asarray(z['keypoints_synced'])
        wr = np.asarray(z['wrist_synced'])
        hv = np.asarray(z['hand_valid'])
        sf = np.asarray(z['source_frames'])
        ts = np.asarray(z['timestamps'])
        npz_hands = [str(x) for x in z['synced_hand_sides'].tolist()]
        npz_entities = [str(x) for x in z['synced_entity_ids'].tolist()] if 'synced_entity_ids' in z.files else None

    loaded_map = dict(
        keypoints_synced=kp,
        wrist_synced=wr,
        hand_valid=hv,
        source_frames=sf,
        timestamps=ts,
    )
    for k in required_keys:
        actual_sha = _canonical_array_sha256(loaded_map[k])
        if actual_sha != declared_hashes[k]:
            raise ValueError(
                f'Corrupted synced_human_inputs: {k} sha256 mismatch '
                f'(expected {declared_hashes[k]}, got {actual_sha})'
            )

    if sf.ndim != 1 or len(sf) < 2 or sf.dtype.kind not in 'iu' or not np.all(np.diff(sf.astype(np.int64)) > 0):
        raise ValueError('Corrupted synced_human_inputs: source_frames must be 1D strictly increasing integers')
    n_f = int(len(sf))
    if ts.ndim != 1 or ts.shape != (n_f,) or not np.isfinite(ts).all() or not np.all(np.diff(ts) > 0):
        raise ValueError('Corrupted synced_human_inputs: timestamps must be 1D strictly increasing finite floats')

    meta_hands = list(meta.get('hand_sides') or ())
    bundle_hands = list(bundle.get('hands') or ())
    if not npz_hands or npz_hands != meta_hands:
        raise ValueError(f'Corrupted synced_human_inputs: synced_hand_sides {npz_hands!r} != metadata hand_sides {meta_hands!r}')
    if bundle_hands and npz_hands != bundle_hands:
        raise ValueError(f'Corrupted synced_human_inputs: synced hand order {npz_hands!r} != bundle hands {bundle_hands!r}')
    if expected_hands is not None and npz_hands != list(expected_hands):
        raise ValueError(f'Corrupted synced_human_inputs: synced hand order {npz_hands!r} != expected hands {list(expected_hands)!r}')
    n_h = len(npz_hands)

    if kp.shape != (n_f, n_h, 21, 3) or not np.isfinite(kp).all():
        raise ValueError(f'Corrupted synced_human_inputs: invalid keypoints_synced shape/values {tuple(kp.shape)}')
    se3_ok, se3_err = _validate_rigid_se3_4d(wr, 'wrist_synced')
    if not se3_ok or wr.shape != (n_f, n_h, 4, 4):
        raise ValueError(f'Corrupted synced_human_inputs: {se3_err or f"invalid wrist_synced shape {tuple(wr.shape)}"}')
    if hv.shape != (n_f, n_h) or hv.dtype != np.bool_:
        raise ValueError(f'Corrupted synced_human_inputs: invalid hand_valid shape/dtype {tuple(hv.shape)}, {hv.dtype}')

    if expected_source_frames is not None:
        exp_sf = np.asarray(expected_source_frames, dtype=np.int64)
        if exp_sf.shape != sf.shape or not np.array_equal(sf.astype(np.int64), exp_sf):
            raise ValueError('Corrupted synced_human_inputs: source_frames mismatch against clip/expected source frames')
    if expected_timestamps is not None:
        exp_ts = np.asarray(expected_timestamps, dtype=np.float64)
        if exp_ts.shape != ts.shape or not np.allclose(ts.astype(np.float64), exp_ts, rtol=0.0, atol=1e-9):
            raise ValueError('Corrupted synced_human_inputs: timestamps mismatch (retimed or misaligned clock)')

    semantic_phases = _extract_semantic_phases_from_bundle(bundle, meta=meta, bundle_dir=bundle_dir)

    return dict(
        status='available',
        reason='verified',
        sync_status=sync_status,
        keypoints_synced_verified=True,
        legacy_bundle=False,
        hand_sides=npz_hands,
        entity_ids=npz_entities if npz_entities is not None else list(meta.get('entity_ids') or ()),
        arrays=dict(
            keypoints_synced=kp.astype(np.float64, copy=True),
            wrist_synced=wr.astype(np.float64, copy=True),
            hand_valid=hv.astype(np.bool_, copy=True),
            source_frames=sf.astype(np.int64, copy=True),
            timestamps=ts.astype(np.float64, copy=True),
        ),
        semantic_phases=semantic_phases,
        metadata=copy.deepcopy(meta),
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def clip_working_parts(origins, hints):
    """Bind source-described working parts to the canonical dynamic entities."""
    from frontend.working_parts import source_expectations

    source = hints.get('expected_working_parts', {})
    declared = {}
    for entity, origin in origins.items():
        parts = {part['part']: part for name in dict.fromkeys((origin['asset'], entity))
                 for part in source.get(name, [])}
        if parts:
            declared[entity] = list(parts.values())
    return source_expectations(declared, origins)


def hand_config(model, side, robot, record, names, embodiment):
    """Bind configured hardware limits and sites to the once-compiled scene."""
    from library.model import effective_force_range
    mapping = embodiment.hands[side]['joint_actuator_map']
    require(set(names) == set(mapping), 'Retarget joint set differs from robot embodiment')
    actuators = [mapping[name] for name in names]
    jids = [model.joint(name).id for name in names]
    aids = [model.actuator(name).id for name in actuators]
    limits = robot['limits']
    speed = [limits['velocity_rad_s'][name] for name in names]
    acceleration = [limits['acceleration_rad_s2'][name] for name in names]
    require(limits['torque_source'] == 'compiled_force_clamps', 'Specify the native physical torque source')
    torque = [float(np.max(np.abs(effective_force_range(model, joint, actuator))))
              for joint, actuator in zip(jids, aids)]
    hand_cfg = dict(side=side, root_body=record['root_body'], free_joint=record['free_joint'],
        mocap_body=record['wrist_driver'], joint_names=list(names), actuator_names=actuators,
        T_wrist_root=np.eye(4).tolist(), sites=copy.deepcopy(robot['keypoint_sites']),
        limits=dict(lower=np.maximum(model.jnt_range[jids, 0], model.actuator_ctrlrange[aids, 0]).tolist(),
                    upper=np.minimum(model.jnt_range[jids, 1], model.actuator_ctrlrange[aids, 1]).tolist(),
                    velocity=speed, acceleration=acceleration, torque=torque,
                    measured=limits['measured'], provenance=copy.deepcopy(limits['provenance'])))
    if record.get('wrist_actuator_names'):
        hand_cfg['wrist_actuator_names'] = list(record['wrist_actuator_names'])
    return hand_cfg


def contact_prior_masks(model, embodiment, frames, hands, names, intervals):
    """Describe observed contact associations for the Pass 2 video prior."""
    surfaces = embodiment.resolve_surfaces(model)
    gates = {side: np.zeros((len(frames), len(names[side])), dtype=bool) for side in hands}
    for row in intervals:
        side, digit = row['hand'], row['digit']
        if digit is None:
            continue
        surface = surfaces[(side, digit)]
        root = model.body(embodiment.hands[side]['root_body']).id
        allowed_bodies = set()
        body = surface['body_id']
        while body != root and body:
            allowed_bodies.add(body)
            body = int(model.body_parentid[body])
        columns = [int(model.jnt_bodyid[model.joint(name).id]) in allowed_bodies for name in names[side]]
        start, stop = row['source_frames']
        gated = (frames >= start) & (frames <= stop)
        gates[side] |= gated[:, None] & np.asarray(columns, dtype=bool)
    return np.concatenate([gates[side] for side in hands], axis=1)


def resolve_warmup_penetration_limits(document, penetration_limits):
    """Derive dynamic-rehearsal penetration limits from deployment simulation bounds."""
    sim_cfg = (document.get('reference_config') or {}).get('simulation')
    if not isinstance(sim_cfg, dict) or (
        'max_penetration_m' not in sim_cfg and 'max_self_penetration_m' not in sim_cfg
    ):
        dep_ref = document.get('deployment')
        if isinstance(dep_ref, dict) and 'path' in dep_ref and 'sha256' in dep_ref:
            dep = read(checked(dep_ref))
            dep_sim = (
                dep.get('backend', {})
                   .get('scene_adapter', {})
                   .get('reference_config', {})
                   .get('simulation')
            )
            if not isinstance(dep_sim, dict):
                dep_sim = dep.get('simulation')
            if isinstance(dep_sim, dict):
                sim_cfg = {**dep_sim, **(sim_cfg if isinstance(sim_cfg, dict) else {})}
    if not isinstance(sim_cfg, dict):
        sim_cfg = {}
    warmup_limits = dict(penetration_limits)
    sim_max_pen = sim_cfg.get('max_penetration_m')
    if isinstance(sim_max_pen, (int, float)) and not isinstance(sim_max_pen, bool) and np.isfinite(sim_max_pen) and sim_max_pen > 0:
        warmup_limits['static_m'] = max(float(penetration_limits['static_m']), float(sim_max_pen))
    sim_max_self_pen = sim_cfg.get('max_self_penetration_m')
    if isinstance(sim_max_self_pen, (int, float)) and not isinstance(sim_max_self_pen, bool) and np.isfinite(sim_max_self_pen) and sim_max_self_pen > 0:
        warmup_limits['hand_self_m'] = max(float(penetration_limits['hand_self_m']), float(sim_max_self_pen))
    return warmup_limits


VALID_STAGE3_MODES = ('privileged_rehearsal', 'geometric_init_v1')


def export_reference(*, model, data, document, products, model_path, mapping, robot_records,
                     formal_reset, whole_hand_contract, input_manifest, reference_report, reference_report_path,
                     output, stage3_mode: str = 'privileged_rehearsal',
                     allow_hand_draft_diagnostics: bool = False):
    """Serialize existing native state; never compile, retarget, append a hand or step."""
    import mujoco
    from library.common import save_clip, se3, write_json
    from library.model import Binding, body_pose, hash_compiled_model
    from library.reused.mapping import CANONICAL_NAMES
    from scene_adapter.embodiment import RobotEmbodimentSpec
    from reference_motion import summarize
    from library.phase_interactions import PHASE_SCHEMA

    require(stage3_mode in VALID_STAGE3_MODES,
            f'Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_path = Path(model_path).resolve(strict=True)
    sides = document['hands']
    require(1 <= len(sides) <= 2 and len(set(sides)) == len(sides) and set(sides) <= {'left', 'right'},
            'One or two distinct participating hands required')
    require(set(products['hands']) == set(robot_records) == set(sides), 'Participating hand products differ')
    embodiment = RobotEmbodimentSpec.from_dict(document['robot_embodiment'])
    frames = np.asarray(products['frames'])
    times = np.asarray(products['time_s'], dtype=float)
    pts = np.asarray(products['source_time_s'], dtype=float) + products['source_pts_origin']
    require(frames.ndim == 1 and len(frames) >= 2 and frames.dtype.kind in 'iu'
            and np.all(np.diff(frames) > 0) and times.shape == pts.shape == frames.shape
            and times[0] == 0 and np.isfinite(times).all() and np.isfinite(pts).all()
            and np.all(np.diff(times) > 0) and np.all(np.diff(pts) > 0), 'Invalid shared reference clock')
    count = len(frames)
    roots = se3(np.stack([products['hands'][side]['wrist'] for side in sides], axis=1))
    anatomical = se3(np.stack([products['hands'][side]['anatomical_wrist_world'] for side in sides], axis=1))
    keypoints = np.stack([products['hands'][side]['keypoints_world'] for side in sides], axis=1)
    valid = np.stack([products['hands'][side]['valid'] for side in sides], axis=1)
    require(roots.shape == anatomical.shape == (count, len(sides), 4, 4)
            and keypoints.shape == (count, len(sides), 21, 3) and np.isfinite(keypoints).all()
            and valid.shape == (count, len(sides)) and valid.dtype == np.bool_, 'Invalid hand reference arrays')
    names = {side: list(map(str, products['hands'][side]['joint_names'])) for side in sides}
    joints = np.concatenate([products['hands'][side]['q'] for side in sides], axis=1)
    q_video = np.concatenate([products['hands'][side]['q_video'] for side in sides], axis=1)
    root_pose_video = np.stack([products['hands'][side]['wrist_video'] for side in sides], axis=1)
    hand_confidence = np.column_stack([products['hands'][side]['confidence'] for side in sides])
    phase_contract = products.get('phase_interaction_contract')
    require(isinstance(phase_contract, dict) and phase_contract['schema'] == PHASE_SCHEMA,
            'Canonical phase_interaction_contract is required')
    semantic = read(checked(document['video_semantic_spec']))
    declared_interactions = [dict(hand=interaction['hand'], entity=entity, digit=region,
                                  source_frames=phase['source_frames'])
                             for entity, row in semantic['entities'].items() for phase in row['phases']
                             for interaction in phase['hand_interactions']
                             for group in interaction['load_groups'] for region in group]
    joint_gate = contact_prior_masks(model, embodiment, frames, sides, names, declared_interactions)
    require(joints.shape == q_video.shape == (count, sum(map(len, names.values())))
            and np.isfinite(joints).all() and np.isfinite(q_video).all(), 'Invalid joint tracks')
    fit = products['fit']
    fit_ids = list(map(str, fit['object_ids']))
    object_names, object_specs, tracks, masks, initial, origins = [], [], [], [], [], {}
    static = []
    static_poses = []
    object_confidence = []
    for entity, spec in mapping.items():
        if spec['kind'] == 'robot':
            continue
        body = model.body(spec['body_name']).id
        subtree = {body}
        for child in range(body + 1, model.nbody):
            if int(model.body_parentid[child]) in subtree:
                subtree.add(child)
        dynamic = [joint for joint in range(model.njnt) if int(model.jnt_bodyid[joint]) in subtree]
        if not dynamic:
            static.append(dict(id=entity, body=spec['body_name']))
            static_poses.append(body_pose(data, body))
            continue
        free = [joint for joint in dynamic if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
                and int(model.jnt_bodyid[joint]) == body]
        require(len(free) <= 1, 'Object has ambiguous root free joint')
        fitted = spec.get('asset_id') in fit_ids
        if fitted:
            index = fit_ids.index(spec['asset_id'])
            track = se3(fit['T_world_object'][index])
            mask = np.asarray(fit['object_observed_mask'][index])
            object_confidence.append(fit['object_confidence'][index])
        else:
            # An explicitly authored dynamic entity can have only an initial state.
            track = np.repeat(body_pose(data, body)[None], count, axis=0)
            mask = np.zeros(count, dtype=bool)
            object_confidence.append(np.zeros(count))
        require(track.shape == (count, 4, 4) and mask.shape == (count,) and mask.dtype == np.bool_,
                'Object reference differs from shared frame clock')
        object_names.append(entity)
        object_specs.append(dict(id=entity, body=spec['body_name'],
                                 free_joint=model.joint(free[0]).name if free else None))
        tracks.append(track)
        masks.append(mask)
        initial.append(body_pose(data, body))
        origins[entity] = dict(asset=spec.get('asset_id', entity), original_rgb_fit=fitted)
    poses = np.stack(tracks, axis=1) if tracks else np.empty((count, 0, 4, 4))
    observed = np.column_stack(masks) if masks else np.empty((count, 0), dtype=bool)
    resets = np.stack(initial) if initial else np.empty((0, 4, 4))
    source_video = artifact(products['video'])
    require(source_video == document['source']['video'], 'Reference source video changed')
    source = dict(video=source_video['path'], video_sha256=source_video['sha256'],
                  fps=document['source']['fps'], image_size_wh=document['source']['image_size_wh'])
    sources = {key: copy.deepcopy(document[key]) for key in
               ('frontend_manifest', 'deployment', 'hints', 'prepared', 'joint_result', 'assets')}
    sources['video'] = source_video
    sources['input_manifest'] = copy.deepcopy(input_manifest)
    sources['video_semantic_spec'] = copy.deepcopy(document['video_semantic_spec'])
    for reference in sources.values():
        checked(reference)
    meta = dict(clip_id=document['run_id'], hands=list(sides), objects=object_names,
                static_entities=[entry['id'] for entry in static],
                initial_only_objects=[name for name, origin in origins.items() if not origin['original_rgb_fit']], source=source,
                license={}, source_checks={}, op_type='video_reference', keypoint_names=list(CANONICAL_NAMES),
                units='m', coordinate_frame='world_right_handed_z_up', initial_state_scope='formal_reset',
                contact_provenance='unmeasured_source_rgb', object_track_provenance=dict(
                    joint_result=document['joint_result'], objects=origins))
    hints = read(checked(document['hints']))
    working = clip_working_parts(origins, hints)
    if working:
        meta['expected_working_parts'] = working
    clip_arrays = dict(keypoints=keypoints, wrist_pose=anatomical, valid=np.repeat(valid[:, :, None], 21, axis=2),
        source_frame=frames, timestamps=times, source_pts_s=pts, object_pose=poses, object_valid=observed,
        hand_confidence=hand_confidence, object_confidence=np.column_stack(object_confidence) if object_confidence else np.empty((count,0)),
        object_initial_pose=resets, static_pose=np.stack(static_poses) if static_poses else np.empty((0, 4, 4)))
    raw = products['raw_fit']
    raw_ids = list(map(str, raw['object_ids']))
    raw_poses, raw_masks = [], []
    for index, name in enumerate(object_names):
        if origins[name]['original_rgb_fit']:
            raw_index = raw_ids.index(origins[name]['asset'])
            raw_poses.append(se3(raw['T_world_object'][raw_index]))
            raw_masks.append(raw['object_observed_mask'][raw_index])
        else:
            raw_poses.append(np.repeat(resets[index][None], count, axis=0))
            raw_masks.append(np.zeros(count, dtype=bool))
    clip_arrays['rgb_object_pose'] = np.stack(raw_poses, axis=1) if raw_poses else np.empty((count, 0, 4, 4))
    clip_arrays['rgb_object_valid'] = np.column_stack(raw_masks) if raw_masks else np.empty((count, 0), dtype=bool)
    # Joint subparts retain their authored trajectory independently from root SE(3).
    passive_names = [model.joint(joint).name for joint in range(model.njnt)
                     if int(model.jnt_type[joint]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                     and model.joint(joint).name not in {name for group in names.values() for name in group}]
    prod_pnames = list(products.get('passive_joint_names') or ())
    prod_ppos = products.get('passive_joint_positions')
    if prod_pnames or prod_ppos is not None:
        require(
            prod_ppos is not None
            and len(prod_pnames) > 0
            and set(prod_pnames) <= set(passive_names),
            'Authored passive joint references must name compiled non-controlled scalar joints',
        )
        ppos_arr = np.asarray(prod_ppos, dtype=np.float64)
        require(
            ppos_arr.shape == (count, len(prod_pnames)) and np.isfinite(ppos_arr).all(),
            'Passive joint reference track differs from shared frame clock',
        )
        ordered_pnames = [jn for jn in passive_names if jn in prod_pnames]
        col_order = [prod_pnames.index(jn) for jn in ordered_pnames]
        clip_arrays['passive_joint_names'] = np.asarray(ordered_pnames, dtype=str)
        clip_arrays['passive_joint_positions'] = np.ascontiguousarray(ppos_arr[:, col_order], dtype=np.float64)
    clip = save_clip(output/'clip', meta, clip_arrays)
    config = copy.deepcopy(document['reference_config'])
    hand_records = [hand_config(model, side, document['robots_by_hand'][side], robot_records[side], names[side], embodiment)
                    for side in sides]
    model_hash = hash_compiled_model(model)
    tree = ET.parse(model_path).getroot()
    compiler = tree.find('compiler')
    asset_hashes = {}
    for node in tree.findall('./asset/*'):
        if 'file' not in node.attrib:
            continue
        key = 'texturedir' if node.tag == 'texture' else 'meshdir'
        prefix = compiler.get(key, compiler.get('assetdir', '')) if compiler is not None else ''
        path = (model_path.parent/prefix/node.attrib['file']).resolve(strict=True)
        asset_hashes[str(path)] = sha(path)
    support_geoms = [geom for entry in mapping.values() if entry['kind'] == 'static'
                     for geom in entry['collision_geoms']]
    eq_audit_path = Path(model_path).parent / 'PASSIVE_EQUILIBRIUM_AUDIT.json'
    pj_prov = None
    if eq_audit_path.is_file():
        eq_doc = read(eq_audit_path)
        if isinstance(eq_doc, dict) and isinstance(eq_doc.get('provenance'), dict) and eq_doc['provenance']:
            pj_prov = copy.deepcopy(eq_doc['provenance'])
    config['model'].update(scene=str(model_path), version='reference_bundle.v1', reset_rotation_conversion='mujoco',
        hands=hand_records, objects=object_specs, observed_static_entities=static,
        passive_joint_names=passive_names,
        initial_joint_positions={name: float(data.qpos[model.jnt_qposadr[model.joint(name).id]]) for name in passive_names},
        support_geoms=support_geoms, expected_compiled_scene_sha256=model_hash,
        source_scene_sha256=sha(model_path), source_asset_sha256=asset_hashes)
    if pj_prov is not None:
        config['model']['passive_joint_dynamics_provenance'] = pj_prov
    config['formal_reset'] = copy.deepcopy(formal_reset)
    reset = read(checked(formal_reset))
    require(reset['compiled_model_sha256'] == model_hash, 'Calibrated state belongs to a different compiled scene')
    binding = Binding(config['model'], output, meta, compiled_model=model)
    require(np.all(joints >= binding.limits('lower')) and np.all(joints <= binding.limits('upper')),
            'Reference commands exceed declared physical joint limits')
    from harness.pass1_loader import resolve_hand_reference_provenance

    hand_ref_prov = resolve_hand_reference_provenance(manifest=document)
    config['hand_reference_provenance'] = hand_ref_prov['provenance']
    retarget_arrays = dict(
        timestamps=times,
        root_pose=roots,
        q_command=joints,
        q_video=q_video,
        root_pose_video=root_pose_video,
        hand_confidence=hand_confidence,
        contact_joint_gate=joint_gate,
        joint_names=np.array([name for side in sides for name in names[side]]),
        binding_identity=binding.identity,
        hand_reference_provenance=np.array(hand_ref_prov['provenance']),
    )
    synced_export_meta = None
    raw_synced = products.get('synced_human_inputs')
    if isinstance(raw_synced, dict):
        s_meta = copy.deepcopy(raw_synced.get('metadata') or {})
        s_status = raw_synced.get('sync_status', s_meta.get('sync_status', 'missing_semantic_evidence'))
        s_verif = s_meta.get('verification') if isinstance(s_meta.get('verification'), dict) else {}
        s_kp = raw_synced.get('keypoints_synced')
        s_wr = raw_synced.get('wrist_synced')
        s_hv = raw_synced.get('hand_valid')
        s_sf = raw_synced.get('source_frames')
        s_ts = raw_synced.get('timestamps')
        can_verify = (
            s_status in ('synced', 'verified_identity')
            and raw_synced.get('keypoints_synced_verified') is True
            and s_verif.get('verified') is True
            and s_verif.get('direction_ok') is True
            and s_verif.get('scale_ok') is True
            and s_kp is not None and s_wr is not None and s_hv is not None
            and s_sf is not None and s_ts is not None
        )
        export_ok = False
        export_fail_reason = None
        if can_verify:
            kp_a = np.asarray(s_kp, dtype=np.float64)
            wr_a = np.asarray(s_wr, dtype=np.float64)
            hv_a = np.asarray(s_hv, dtype=np.bool_)
            sf_a = np.asarray(s_sf, dtype=np.int64)
            ts_a = np.asarray(s_ts, dtype=np.float64)
            wr_ok, wr_err = _validate_rigid_se3_4d(wr_a, 'wrist_synced')
            if (
                kp_a.shape == (count, len(sides), 21, 3)
                and np.isfinite(kp_a).all()
                and wr_ok and wr_a.shape == (count, len(sides), 4, 4)
                and hv_a.shape == (count, len(sides))
                and np.array_equal(hv_a, valid)
                and sf_a.shape == (count,) and np.array_equal(sf_a, frames.astype(np.int64))
                and ts_a.shape == (count,) and np.allclose(ts_a, times, rtol=0.0, atol=1e-9)
                and list(s_meta.get('hand_sides') or ()) == list(sides)
            ):
                export_ok = True
                retarget_arrays['keypoints_synced'] = kp_a
                retarget_arrays['wrist_synced'] = wr_a
                retarget_arrays['hand_valid'] = hv_a
                retarget_arrays['source_frames'] = sf_a
                retarget_arrays['synced_hand_sides'] = np.array(list(sides))
                retarget_arrays['synced_entity_ids'] = np.array(list(object_names))
                retarget_arrays['retarget_archive_version'] = np.array(RETARGET_ARCHIVE_VERSION_V2)
                arr_hashes = dict(
                    keypoints_synced=_canonical_array_sha256(kp_a),
                    wrist_synced=_canonical_array_sha256(wr_a),
                    hand_valid=_canonical_array_sha256(hv_a),
                    source_frames=_canonical_array_sha256(sf_a),
                    timestamps=_canonical_array_sha256(times),
                )
                rt28 = products.get('contact_retarget_28dof') if isinstance(products.get('contact_retarget_28dof'), dict) else {}
                synced_export_meta = dict(
                    schema=SYNCED_HUMAN_INPUTS_BUNDLE_SCHEMA,
                    retarget_archive_version=RETARGET_ARCHIVE_VERSION_V2,
                    sync_status=s_status,
                    keypoints_synced_verified=True,
                    reason=str(s_meta.get('reason') or s_status),
                    available_arrays=['keypoints_synced', 'wrist_synced', 'hand_valid', 'source_frames', 'timestamps'],
                    array_sha256=arr_hashes,
                    hand_sides=list(sides),
                    entity_ids=list(object_names),
                    frame_count=count,
                    coordinate_frame='world_right_handed_z_up',
                    units='m',
                    transform_rule=s_meta.get('transform_rule'),
                    transform_application_count=s_meta.get('transform_application_count'),
                    calibration_changed_object_tracks=bool(s_meta.get('calibration_changed_object_tracks', False)),
                    calibration_changed_source_frames=list(s_meta.get('calibration_changed_source_frames') or ()),
                    recomputed_from_raw_once_after_calibration=bool(
                        s_meta.get('recomputed_from_raw_once_after_calibration', False)
                    ),
                    solver_version=rt28.get('solver_version'),
                    solver_sha256=rt28.get('solver_sha256'),
                    raw_object_tracks_sha256=s_meta.get('raw_object_tracks_sha256'),
                    target_object_tracks_sha256=s_meta.get('target_object_tracks_sha256'),
                    sources=dict(
                        source_video_sha256=source_video['sha256'],
                        joint_result_sha256=sources['joint_result']['sha256'],
                        compiled_model_sha256=model_hash,
                        formal_reset_sha256=formal_reset['sha256'],
                        formal_reset_state_sha256=reset['state_sha256'],
                    ),
                    verification=copy.deepcopy(s_verif),
                )
            else:
                export_fail_reason = wr_err or 'synced_array_export_validation_failed'
        if not export_ok:
            synced_export_meta = dict(
                schema=SYNCED_HUMAN_INPUTS_BUNDLE_SCHEMA,
                retarget_archive_version=None,
                sync_status=s_status if s_status in VALID_SYNC_STATUSES else 'missing_semantic_evidence',
                keypoints_synced_verified=False,
                reason=str(export_fail_reason or s_meta.get('reason') or s_status),
                available_arrays=[],
                array_sha256={},
                hand_sides=list(sides),
                entity_ids=list(object_names),
                frame_count=count,
                coordinate_frame='world_right_handed_z_up',
                units='m',
                transform_rule=s_meta.get('transform_rule'),
                transform_application_count=0,
                verification=copy.deepcopy(s_verif),
            )
    np.savez_compressed(output/'retarget.npz', **retarget_arrays)
    from library.coupling_modes import export_geometric_init, export_preview
    refinement = document['reference_refinement']
    calibration = document['initial_calibration']
    penetration_limits = dict(
        rigid_m=refinement['contact_penetration_tolerance_m'],
        object_rigid_m=refinement.get('object_penetration_tolerance_m', min(refinement['contact_penetration_tolerance_m'], 0.005)),
        static_m=refinement['static_penetration_limit_m'],
        hand_self_m=calibration['penetration_tolerance_m'],
        adjacent_hand_m=calibration.get('adjacent_hand_penetration_limit_m', calibration['penetration_tolerance_m']),
    )
    warmup_penetration_limits = resolve_warmup_penetration_limits(document, penetration_limits)
    if stage3_mode == 'geometric_init_v1':
        geo_kwargs = dict(
            binding=binding, formal_reset=formal_reset, clip_path=output / 'clip',
            reference_path=output / 'retarget.npz', geometry_contract=whole_hand_contract,
            policy=document['reference_config']['coupling_policy'], output=output / 'geometric_init',
            phase_interaction_contract=phase_contract, semantic_vertices=products['semantic_vertices'],
            penetration_limits=penetration_limits, warmup_penetration_limits=warmup_penetration_limits,
        )
        if allow_hand_draft_diagnostics:
            geo_kwargs['allow_hand_draft_diagnostics'] = True
        coupling_ref = export_geometric_init(**geo_kwargs)
        warmup = read(checked(coupling_ref))
        require(
            warmup.get('rehearsal_mode') == 'geometric_init_v1'
            and warmup.get('geometric_init_verified') is True
            and warmup.get('reference_fidelity_verified') == 'unknown'
            and warmup.get('unaided_execution_verified') is False,
            'Failed geometric initialization cannot be exported',
        )
        reference_report.update(
            authored_reference=artifact(output / 'retarget.npz'),
            stage3_mode=stage3_mode,
            warmup_contact_contract=coupling_ref,
            native_contact_review=warmup['reference_contact_review'],
            geometric_init_verified=True,
            hard_gate_passed=True,
        )
        if allow_hand_draft_diagnostics:
            hand_kin_ok = bool(reference_report.get('global_hand_kinematics_verified', True))
            hand_geo_ok = bool(
                reference_report.get('global_hand_geometry_verified', True)
                and warmup.get('global_hand_geometry_verified', True)
            )
            reference_report['scene_and_reset_hard_verified'] = True
            reference_report['global_hand_kinematics_verified'] = hand_kin_ok
            reference_report['global_hand_geometry_verified'] = hand_geo_ok
            if isinstance(warmup.get('hand_draft_diagnostics'), dict):
                diag = copy.deepcopy(reference_report.get('hand_draft_diagnostics') or {})
                diag['coupling_hand_penetration_failure_count'] = int(
                    warmup['hand_draft_diagnostics'].get('hand_penetration_failure_count', 0)
                )
                diag['global_hand_geometry_verified'] = hand_geo_ok
                reference_report['hand_draft_diagnostics'] = diag
    else:
        coupling_ref = export_preview(
            binding=binding, formal_reset=formal_reset, clip_path=output / 'clip',
            reference_path=output / 'retarget.npz', geometry_contract=whole_hand_contract,
            policy=document['reference_config']['coupling_policy'], output=output / 'privileged_preview',
            phase_interaction_contract=phase_contract, semantic_vertices=products['semantic_vertices'],
            penetration_limits=penetration_limits, warmup_penetration_limits=warmup_penetration_limits,
        )
        warmup = read(checked(coupling_ref))
        require(warmup['reference_contact_review']['passed'] is True, 'Failed rehearsal cannot be exported')
        reference_report.update(
            authored_reference=artifact(output / 'retarget.npz'),
            stage3_mode=stage3_mode,
            warmup_contact_contract=coupling_ref,
            native_contact_review=warmup['reference_contact_review'],
            hard_gate_passed=warmup['reference_contact_review']['passed'],
        )
    write_json(reference_report_path, reference_report)
    reference_refinement = artifact(reference_report_path)
    front = read(checked(sources['frontend_manifest']))
    clip_traj_ref = artifact(output / 'clip/trajectory.npz')
    retarget_ref = artifact(output / 'retarget.npz')
    joint_result_path = checked(sources['joint_result'])
    joint_scene_ref = (
        copy.deepcopy(front['artifacts']['joint_scene'])
        if isinstance(front.get('artifacts'), dict) and isinstance(front['artifacts'].get('joint_scene'), dict)
        else (artifact(joint_result_path.parent / 'JOINT_SCENE.npz')
              if (joint_result_path.parent / 'JOINT_SCENE.npz').is_file()
              else copy.deepcopy(sources['joint_result']))
    )
    rehearsal_evidence_status = (
        'geometric_init_unmeasured_forces'
        if stage3_mode == 'geometric_init_v1'
        else 'privileged_assisted_rehearsal'
    )
    reference_layers = dict(
        schema='reference_bundle.reference_layers.v1',
        immutable_original_demo_reference=dict(
            immutable=True,
            source_video=copy.deepcopy(source_video),
            frontend_manifest=copy.deepcopy(sources['frontend_manifest']),
            joint_result=copy.deepcopy(sources['joint_result']),
            joint_scene=joint_scene_ref,
            raw_fit=dict(
                source=joint_scene_ref,
                clip_trajectory=clip_traj_ref,
                rgb_object_pose_key='rgb_object_pose',
                rgb_object_valid_key='rgb_object_valid',
            ),
            clip_trajectory=dict(
                artifact=clip_traj_ref,
                rgb_object_pose_key='rgb_object_pose',
                rgb_object_valid_key='rgb_object_valid',
            ),
            retarget=dict(
                artifact=retarget_ref,
                q_video_key='q_video',
                root_pose_video_key='root_pose_video',
            ),
            contact_provenance=meta['contact_provenance'],
        ),
        pass1_robot_execution_reference=dict(
            retarget=dict(
                artifact=retarget_ref,
                q_command_key='q_command',
                root_pose_key='root_pose',
            ),
            clip_trajectory=dict(
                artifact=clip_traj_ref,
                object_pose_key='object_pose',
                object_valid_key='object_valid',
            ),
            formal_reset=copy.deepcopy(formal_reset),
            coupling_contract=copy.deepcopy(coupling_ref),
            stage3_mode=stage3_mode,
            rehearsal_evidence_status=rehearsal_evidence_status,
            unmeasured_channels=list(warmup.get('unmeasured_channels') or ()),
            channel_measurement_status=copy.deepcopy(warmup.get('channel_measurement_status')),
        ),
    )
    if synced_export_meta is not None:
        reference_layers['pass1_robot_execution_reference']['synced_human_inputs'] = copy.deepcopy(synced_export_meta)
    if allow_hand_draft_diagnostics:
        reference_layers['pass1_robot_execution_reference']['scene_and_reset_hard_verified'] = True
        reference_layers['pass1_robot_execution_reference']['global_hand_kinematics_verified'] = bool(
            reference_report.get('global_hand_kinematics_verified', True)
        )
        reference_layers['pass1_robot_execution_reference']['global_hand_geometry_verified'] = bool(
            reference_report.get('global_hand_geometry_verified', True)
        )
    config['coupling_contract'] = coupling_ref
    config['stage3_mode'] = stage3_mode
    config['reference_layers'] = copy.deepcopy(reference_layers)
    config['semantic_phases'] = copy.deepcopy(phase_contract)
    if synced_export_meta is not None:
        config['synced_human_inputs'] = copy.deepcopy(synced_export_meta)
    write_json(output / 'config.json', config)
    intrinsics_record = front['artifacts']['intrinsics']
    intrinsics = read(checked(intrinsics_record))
    author = products.get('authoring', {})
    camera_matrix = np.asarray(author['camera_intrinsics'] if author.get('camera_intrinsics') is not None else intrinsics['camera_matrix']['matrix_3x3'])
    camera_poses = se3(fit['T_world_camera'])
    require(camera_poses.shape == (count, 4, 4), 'Camera track differs from shared reference clock')
    np.savez_compressed(output/'camera.npz', source_frame=frames, source_pts_s=pts, timestamps=times,
                        T_world_camera=camera_poses, K=camera_matrix,
                        image_size_wh=np.asarray(document['source']['image_size_wh']))
    sources['intrinsics'] = intrinsics_record
    motion = summarize(times, frames,
        {side:dict(poses=roots[:, i], q=products['hands'][side]['q']) for i, side in enumerate(sides)},
        {name:np.where(observed[:, i, None, None], poses[:, i], np.nan) for i, name in enumerate(object_names)})
    write_json(output/'REFERENCE_MOTION.json', motion)
    artifacts = {key:artifact(output/name) for key, name in
                 dict(clip='clip/clip.json', config='config.json', reference='retarget.npz',
                      reference_motion='REFERENCE_MOTION.json', camera='camera.npz').items()}
    artifacts.update(
        formal_reset=copy.deepcopy(formal_reset),
        whole_hand_contract=copy.deepcopy(whole_hand_contract),
        reference_refinement=copy.deepcopy(reference_refinement),
        coupling_contract=coupling_ref,
        privileged_preview=None if stage3_mode == 'geometric_init_v1' else coupling_ref,
    )
    checked(whole_hand_contract)
    result = dict(schema='reference_bundle.v1', status='prepared', stage3_mode=stage3_mode,
        reference_layers=reference_layers, artifacts=artifacts, sources=sources,
        frames=count, clip=str(clip), config=str(output/'config.json'), reference=str(output/'retarget.npz'),
        hands=list(sides), objects=object_names, entities=copy.deepcopy(mapping),
        static_entities=[entry['id'] for entry in static], source_video_sha256=source_video['sha256'],
        model_identity=binding.identity, compiled_model_sha256=model_hash,
        reference_sha256=artifacts['reference']['sha256'], physics_steps=0, training_accepted=False,
        coordinate_frame='world_right_handed_z_up', geometry_units='m',
        known_limits=['Monocular reconstruction and unobserved surfaces remain estimates.',
                      'Pass-2 unaided reproduction is not certified by this export.'])
    result['contact_evidence_by_hand'] = dict(source_hints=sources['hints'], hands={
        side: dict(phase_interactions=[dict(entity=entity, source_frames=phase['source_frames'], **interaction)
                   for entity, entry in semantic['entities'].items() for phase in entry['phases']
                   for interaction in phase['hand_interactions'] if interaction['hand'] == side])
        for side in sides})
    result['semantic_phases'] = copy.deepcopy(phase_contract)
    if synced_export_meta is not None:
        result['synced_human_inputs'] = copy.deepcopy(synced_export_meta)
    if isinstance(products.get('object_interaction_evidence'), dict):
        result['object_interaction_evidence'] = copy.deepcopy(products['object_interaction_evidence'])
    if allow_hand_draft_diagnostics:
        result['scene_and_reset_hard_verified'] = True
        result['global_hand_kinematics_verified'] = bool(reference_report.get('global_hand_kinematics_verified', True))
        result['global_hand_geometry_verified'] = bool(reference_report.get('global_hand_geometry_verified', True))
        if isinstance(reference_report.get('hand_draft_diagnostics'), dict):
            result['hand_draft_diagnostics'] = copy.deepcopy(reference_report['hand_draft_diagnostics'])
    write_json(output/'RESULT.json', result)
    return result
