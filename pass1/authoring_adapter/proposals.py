"""Shape-agnostic geometry queries and constrained kinematic proposals. Never publishes edits."""
from copy import deepcopy
from itertools import combinations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from frontend.components import checked, from_frontend, read
from pass1.geometry.appearance import load_obj
from semantic_grounding import camera_points, owned_pixels, project
from scene_adapter.adapter import npz, require
from .mesh_edits import axis_index
from .native_scene import NativeScene
from .trajectory_edits import frame_index

SPARSE_TRANSLATION_TOL_M = 0.0015
SPARSE_ROTATION_TOL_RAD = 0.02
SPARSE_JOINT_TOL_RAD = 0.02


def _interval(scene, request):
    bounds = request['frames']
    require(isinstance(bounds, list) and len(bounds) == 2, 'A proposal requires a pair of source-frame bounds')
    first, last = (frame_index(scene.products['frames'], value) for value in bounds)
    require(first <= last, 'Proposal frame bounds must be nondecreasing')
    return np.arange(first, last + 1)


def _blend_frames(scene):
    ratio = np.diff(scene.products['frames']) / np.diff(scene.clock)
    return max(1, int(np.ceil(np.median(ratio) * scene.document['reference_refinement']['temporal_grad_sigma_s'])))


def _sparse_indices(clock, values, tolerance):
    if len(values) <= 2:
        return np.arange(len(values))
    tol = np.asarray(tolerance, dtype=float)
    keys = [0, len(values) - 1]
    while len(keys) < len(values):
        fitted = PchipInterpolator(clock[keys], values[keys])(clock)
        diff = np.abs(fitted - values)
        if tol.ndim == 0:
            ratio = np.max(diff, axis=1) / float(tol)
        else:
            ratio = np.max(diff / tol[None, :], axis=1)
        furthest = int(np.argmax(ratio))
        if ratio[furthest] <= 1.0:
            break
        keys = sorted([*keys, furthest])
    return np.asarray(keys)


def _pose_edit(scene, indices, translation, rotation, *, keys=None, blend_frames=None,
               frame='world', relative_to_entity=None, round_digits=None,
               trans_tol=SPARSE_TRANSLATION_TOL_M, rot_tol=SPARSE_ROTATION_TOL_RAD):
    values = np.hstack((translation, rotation))
    if keys is None:
        pose_tol = np.array([float(trans_tol)] * 3 + [float(rot_tol)] * 3, dtype=float)
        keys = _sparse_indices(scene.clock[indices], values, pose_tol)
    ids = scene.products['frames'][indices]
    width = _blend_frames(scene) if blend_frames is None else int(blend_frames)
    def _fmt(arr):
        return [round(float(v), round_digits) for v in arr] if round_digits is not None else arr.tolist()
    out = dict(start_frame=int(ids[0]), end_frame=int(ids[-1]), frame=frame,
               blend_frames=width, edge='zero',
               knots=[dict(frame=int(ids[i]),
                           translation_m=_fmt(translation[i]),
                           rotvec_rad=_fmt(rotation[i])) for i in keys])
    if relative_to_entity is not None:
        out['relative_to_entity'] = relative_to_entity
    return out


def _vertex_normals(vertices, faces):
    corners = vertices[faces]
    face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    accum = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(accum, faces[:, corner], face_normals)
    norms = np.linalg.norm(accum, axis=1, keepdims=True)
    fallback = np.zeros_like(accum)
    fallback[:, 2] = 1.
    return np.where(norms > 1e-12, accum / np.maximum(norms, 1e-12), fallback)


def _directional_extremum(points, normals, direction, *, band_m=0.001):
    proj = points @ direction
    peak = float(proj.max())
    near = points[proj >= peak - band_m]
    near_n = normals[proj >= peak - band_m]
    mean_n = near_n.mean(axis=0)
    norm = float(np.linalg.norm(mean_n))
    unit_n = (mean_n / norm) if norm > 1e-12 else direction
    return dict(coordinate_m=peak, point_local_m=near.mean(axis=0).tolist(),
                normal_local=unit_n.tolist(), sample_count=int(len(near)))


def _mask_pixels_for_frame(inputs, products, asset, frame_idx, source_frame):
    """Find foreground mask pixels for any source frame (prepared sparse cache or full frontend masks)."""
    prepared = products['prepared']
    record = inputs.artifact(inputs.document['prepared'])
    arrays = npz(inputs.child(record, 'INPUT.npz', prepared['arrays_sha256']),
                 ('photo_owned', 'image_size_wh', 'K'))
    models = [row['id'] for row in prepared['objects']]
    rows = [i for i, row in enumerate(prepared['observations'])
            if row['time'] == frame_idx and models[row['object']] == asset]
    if rows:
        pixels = np.concatenate([owned_pixels(arrays['photo_owned'][i], arrays['image_size_wh']) for i in rows])
        return pixels, arrays['K'], 'prepared_observation'

    frontend_ref = inputs.document.get('frontend_manifest')
    if frontend_ref is not None:
        from PIL import Image
        front_path = inputs.artifact(frontend_ref, generated=False)
        front = read(front_path)
        video_sha = inputs.document['source']['video']['sha256']
        components = from_frontend(front_path, video_sha)
        obj_map = components.get('objects', {})
        mask_entry = None
        for key, row in obj_map.items():
            if key == asset or row.get('mesh', {}).get('id') == asset:
                mask_entry = row.get('mask')
                break
        if mask_entry is None:
            for name, spec in inputs.document['entities'].items():
                if spec['asset_id'] == asset and name in obj_map:
                    mask_entry = obj_map[name].get('mask')
                    break
        if mask_entry:
            available = {int(entry['frame']): entry for entry in mask_entry.get('frames', ())}
            if source_frame in available:
                mask_path = checked(available[source_frame])
                with Image.open(mask_path) as image:
                    mask = np.asarray(image.convert('L')) > 0
                ys, xs = np.nonzero(mask)
                if len(xs):
                    pixels = np.column_stack((xs.astype(float), ys.astype(float)))
                    return pixels, arrays['K'], 'frontend_mask'
            avail_list = sorted(available)
            raise ValueError(f'Source frame {source_frame} has no bound mask for {asset}; available mask frames include {avail_list[:16]}')

    available_prepared = sorted({int(products['frames'][row['time']])
                                 for row in prepared['observations'] if models[row['object']] == asset})
    raise ValueError(f'Source frame {source_frame} has no bound mask for {asset}; available frames: {available_prepared}')


def query_or_scale_mesh(assembly, request):
    """Query local surface extrema/normals inside any box, or compute a mask-backed scale edit."""
    inputs, products, *_ = assembly
    entity = request['entity']
    require(entity in inputs.document['entities'], 'Select a known entity')
    asset = inputs.document['entities'][entity]['asset_id']
    assets = {entry['id']: entry for entry in products['assets']['objects']}
    mesh = load_obj(inputs.artifact({'path': assets[asset]['path'], 'sha256': assets[asset]['sha256']}))
    all_vertices = np.asarray(mesh['vertices'], dtype=float)
    faces = np.asarray([[corner[0] for corner in row['corners']] for row in mesh['faces']], dtype=int)
    all_normals = _vertex_normals(all_vertices, faces)

    box = request.get('local_box_m', request.get('slice_bounds_m'))
    if box is not None:
        box = np.asarray(box, dtype=float)
        require(box.shape == (3, 2) and np.isfinite(box).all() and (box[:, 1] > box[:, 0]).all(),
                'Provide a finite nonempty object-local box')
        mask = ((all_vertices >= box[:, 0]) & (all_vertices <= box[:, 1])).all(axis=1)
        vertices = all_vertices[mask]
        normals = all_normals[mask]
    else:
        vertices = all_vertices
        normals = all_normals

    if 'reference_frame' not in request:
        require(len(vertices) >= 1, 'No mesh vertices fall inside the requested local_box_m')
        extrema = {}
        for idx, name in enumerate('xyz'):
            axis_vec = np.zeros(3)
            axis_vec[idx] = 1.
            extrema[name] = dict(
                min=_directional_extremum(vertices, normals, -axis_vec),
                max=_directional_extremum(vertices, normals, axis_vec),
            )
            extrema[name]['min']['coordinate_m'] = -extrema[name]['min']['coordinate_m']
        evidence = dict(
            entity=entity,
            vertex_count=int(len(vertices)),
            bounds_m=[vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
            extents_m=np.ptp(vertices, axis=0).tolist(),
            centroid_m=vertices.mean(axis=0).tolist(),
            extrema_by_axis=extrema,
        )
        direction = request.get('direction_local')
        if direction is not None:
            vec = np.asarray(direction, dtype=float).reshape(3)
            norm = float(np.linalg.norm(vec))
            require(np.isfinite(norm) and norm > 0., 'direction_local must be finite and nonzero')
            unit = vec / norm
            pos_ext = _directional_extremum(vertices, normals, unit)
            neg_ext = _directional_extremum(vertices, normals, -unit)
            neg_ext['coordinate_m'] = -neg_ext['coordinate_m']
            evidence['directional_extrema'] = dict(direction_local=unit.tolist(), positive=pos_ext, negative=neg_ext)
        return [], evidence

    axis = axis_index(request['axis'])
    frame = frame_index(products['frames'], request['reference_frame'])
    pixels, K, mask_source = _mask_pixels_for_frame(inputs, products, asset, frame, request['reference_frame'])
    require(len(pixels) > 1, 'The selected mask is blank')
    require(len(vertices) >= 3, 'Slice does not identify enough mesh vertices')
    fit = products['fit']
    oi = list(map(str, fit['object_ids'])).index(asset)
    pose, camera = fit['T_world_object'][oi, frame], fit['T_world_camera'][frame]
    midpoint = vertices.mean(axis=0)
    world = vertices @ pose[:3, :3].T + pose[:3, 3]
    view = camera_points(world, camera)
    require((view[:, 2] > 0.).all(), 'Selected surface crosses the camera')
    center = camera_points((pose[:3, :3] @ midpoint + pose[:3, 3])[None], camera)[0]
    direction = camera[:3, :3].T @ pose[:3, axis]
    h, g = K @ center, K @ direction
    jacobian = (g[:2] * h[2] - h[:2] * g[2]) / h[2] ** 2
    pixels_per_m = np.linalg.norm(jacobian)
    require(pixels_per_m > np.sqrt(np.finfo(float).eps), 'The selected axis is unobservable from this camera')
    tangent = jacobian / pixels_per_m
    projection = project(view, K)
    if box is not None:
        across = np.array([-tangent[1], tangent[0]])
        low, high = projection @ across, pixels @ across
        pixels = pixels[(high >= low.min()) & (high <= low.max())]
    require(len(pixels) > 1, 'No mask portion intersects the requested projected slice')
    axis_span = np.ptp(vertices[:, axis])
    visible_span = np.ptp(pixels @ tangent)
    projected_span = np.ptp(projection @ tangent)
    span_m = axis_span + (visible_span - projected_span) / pixels_per_m
    require(axis_span > 0. and span_m > 0., 'Mask and mesh give no positive scale on the selected axis')
    scale, anchor = float(span_m / axis_span), request['anchor']
    low, high = vertices[:, axis].min(), vertices[:, axis].max()
    if isinstance(anchor, str):
        require(anchor in ('min', 'max', 'center'), 'Invalid stationary scaling anchor')
    if box is None:
        operation = dict(op='anchored_scale', axis=axis, scale=scale, anchor=anchor)
    else:
        point = box.mean(axis=1)
        point[axis] = dict(min=low, max=high, center=(low + high) / 2.)[anchor] if isinstance(anchor, str) else float(anchor)
        scales = np.ones(3)
        scales[axis] = scale
        operation = dict(op='scoped_box_scale', bounds_m=box.tolist(), scale_xyz=scales.tolist(),
                         anchor_m=point.tolist(), blend_m=inputs.document['reference_refinement']['contact_gap_tolerance_m'])
    evidence = dict(reference_frame=request['reference_frame'], mask_source=mask_source,
                    mask_span_px=float(visible_span), projected_span_px=float(projected_span),
                    axis_pixels_per_m=float(pixels_per_m), original_axis_span_m=float(axis_span),
                    proposed_axis_span_m=float(span_m))
    return [('mesh_edits', entity, [operation])], evidence


def minimum_clearance_translation(normals, deficits, epsilon):
    normals, deficits = np.asarray(normals, float), np.asarray(deficits, float)
    if (deficits <= 0.).all():
        return np.zeros(3)
    candidate = None
    for count in range(1, min(3, len(deficits)) + 1):
        for active in combinations(range(len(deficits)), count):
            ids = list(active)
            planes = normals[ids]
            gram = planes @ planes.T
            if np.linalg.matrix_rank(gram) < count:
                continue
            multipliers = np.linalg.solve(gram, deficits[ids])
            delta = planes.T @ multipliers
            if (multipliers >= -epsilon).all() and (normals @ delta >= deficits - epsilon).all():
                if candidate is None or np.dot(delta, delta) < np.dot(candidate, candidate):
                    candidate = delta
    require(candidate is not None, 'One translation cannot satisfy the selected simultaneous contact normals')
    return candidate


def _minimum_clearance_twist(normals, arms, deficits, epsilon, *, rot_scale=0.05):
    """Solve minimum-norm 6D rigid increment [dt, dr] satisfying n_i.(dt + dr x arm_i) >= deficit_i."""
    normals = np.asarray(normals, float)
    arms = np.asarray(arms, float)
    deficits = np.asarray(deficits, float)
    if (deficits <= 0.).all():
        return np.zeros(3), np.zeros(3)
    # Linearized gap gain: n . (dt + dr x arm) = n . dt + (arm x n) . dr
    matrix = np.hstack((normals, np.cross(arms, normals)))
    weights = np.array([1., 1., 1., rot_scale ** 2, rot_scale ** 2, rot_scale ** 2])
    res = minimize(
        lambda x: 0.5 * float(np.dot(weights * x, x)),
        np.zeros(6),
        jac=lambda x: weights * x,
        constraints=[dict(type='ineq', fun=lambda x: matrix @ x - deficits, jac=lambda _x: matrix)],
        method='SLSQP',
        options=dict(ftol=1e-12, maxiter=100),
    )
    require(res.success and bool(np.all(matrix @ res.x >= deficits - max(epsilon, 1e-6))),
            'No small rigid motion satisfies the selected simultaneous contact normals')
    return res.x[:3].copy(), res.x[3:].copy()


def propose_clearance(scene, request):
    """Resolve rigid penetrations by small translation/rotation for a free object or a participating hand."""
    entity, opponents = request['entity'], request['against_entities']
    hand_side = None
    if entity in scene.hands:
        hand_side = entity
        entity_key = 'hand_' + hand_side
    elif isinstance(entity, str) and entity.startswith('hand_') and entity[5:] in scene.hands:
        hand_side = entity[5:]
        entity_key = entity
    else:
        entity_key = entity
    require((hand_side is not None or entity in scene.object_joints) and isinstance(opponents, list) and opponents
            and entity_key not in opponents and len(opponents) == len(set(opponents))
            and set(opponents) <= set(scene.by_entity), 'Select a free entity or participating hand and distinct other collision entities')
    clearance = float(request['target_clearance_m'])
    require(np.isfinite(clearance) and clearance >= 0., 'Clearance must be finite and nonnegative')
    allow_rotation = bool(request.get('allow_rotation', False))
    carry_hands = list(request.get('carry_hands', ()))
    if hand_side is not None:
        require(not carry_hands, 'Hand clearance proposals do not accept carry_hands')
    require(len(carry_hands) == len(set(carry_hands)) and all(side in scene.hands for side in carry_hands),
            'carry_hands must name distinct participating hands')

    indices = _interval(scene, request)
    sequence = scene.sample(scene.clock[indices])
    poses = sequence[0][hand_side][0] if hand_side is not None else sequence[1][entity]
    offsets, rotations, frames = [], [], []
    epsilon = scene.document['reference_refinement']['geometry_tolerance_m']
    for local, index in enumerate(indices):
        scene.pose(local, sequence)
        contacts, queries = scene.collision_witnesses(), {}
        witnesses = [scene.pair_gap(scene.by_entity[entity_key], scene.by_entity[target], contacts, queries)
                     for target in opponents]
        require(all(row is not None for row in witnesses), 'No reliable native gap for a selected pair')
        normals = [-np.asarray(row['normal_a_to_b_world']) for row in witnesses]
        deficits = [clearance - row['min_signed_distance_m'] for row in witnesses]
        origin = poses[local, :3, 3]
        arms = [np.asarray(row['points_world_m'][0]) - origin for row in witnesses]
        if allow_rotation:
            dt, dr = _minimum_clearance_twist(normals, arms, deficits, epsilon)
        else:
            dt = minimum_clearance_translation(normals, deficits, epsilon)
            dr = np.zeros(3)
        offsets.append(dt)
        rotations.append(dr)
        frames.append(dict(source_frame=int(scene.products['frames'][index]),
                           min_signed_distance_m=min(row['min_signed_distance_m'] for row in witnesses)))
    offsets = np.asarray(offsets)
    rotations = np.asarray(rotations)

    hand_translations = {}
    for side in carry_hands:
        wrists = sequence[0][side][0]
        hand_t = np.empty_like(offsets)
        for k in range(len(indices)):
            rot = Rotation.from_rotvec(rotations[k]).as_matrix()
            lever = wrists[k, :3, 3] - poses[k, :3, 3]
            hand_t[k] = offsets[k] + (rot - np.eye(3)) @ lever
        hand_translations[side] = hand_t

    # Share one unified sparse knot set across the moving body and carried hands using explicit pose tolerances.
    pose_tol = np.array([SPARSE_TRANSLATION_TOL_M] * 3 + [SPARSE_ROTATION_TOL_RAD] * 3, dtype=float)
    shared_keys = set(_sparse_indices(scene.clock[indices], np.hstack((offsets, rotations)), pose_tol).tolist())
    for hand_t in hand_translations.values():
        shared_keys.update(_sparse_indices(scene.clock[indices], np.hstack((hand_t, rotations)), pose_tol).tolist())
    keys = np.asarray(sorted(shared_keys), dtype=int)

    if hand_side is not None:
        hand_op = dict(op='wrist_offsets', **_pose_edit(scene, indices, offsets, rotations, keys=keys))
        edits = [('hand_edits', hand_side, [hand_op])]
    else:
        obj_op = dict(op='pose_offsets', **_pose_edit(scene, indices, offsets, rotations, keys=keys))
        edits = [('object_edits', entity, [obj_op])]
        for side in carry_hands:
            hand_op = dict(op='wrist_offsets', **_pose_edit(scene, indices, hand_translations[side], rotations, keys=keys))
            edits.append(('hand_edits', side, [hand_op]))

    evidence = dict(
        source_rows=frames,
        carry_hands=carry_hands,
        median_translation_m=float(np.median(np.linalg.norm(offsets, axis=-1))) if len(offsets) else 0.0,
        peak_translation_m=float(np.linalg.norm(offsets, axis=-1).max()),
        peak_rotation_rad=float(np.linalg.norm(rotations, axis=-1).max()),
    )
    if hand_side is not None:
        hand_geoms = scene.by_entity.get('hand_' + hand_side, ())
        static_geoms = [g for name in scene.static for g in scene.by_entity.get(name, ())]
        blend_w = int(edits[0][2][0].get('blend_frames', _blend_frames(scene)))
        replay = _verify_sparse_hand_operations(
            scene, hand_side, indices, edits[0][2], hand_geoms, static_geoms,
            blend_width=blend_w, worktop_clearance_m=clearance if any(o in scene.static for o in opponents) else 0.0,
            compute_base_core=True,
        )
        min_st = replay['min_static_clearance_m']
        req_static = clearance if any(o in scene.static for o in opponents) else 0.0
        zero_wt = bool(not static_geoms or (min_st is not None and min_st >= -1e-5))
        wt_margin = bool(not static_geoms or (min_st is not None and min_st >= req_static - 1e-5))
        evidence.update(
            hand=hand_side,
            frames=[int(scene.products['frames'][indices[0]]), int(scene.products['frames'][indices[-1]])],
            blend_frames=blend_w,
            min_static_clearance_m=min_st,
            zero_worktop_penetration=zero_wt,
            worktop_margin_met=wt_margin,
            worktop_cleared=zero_wt,
            repaired_max_penetration_m=replay['repaired_max_penetration_m'],
            max_self_penetration_m=replay['max_self_penetration_m'],
            max_object_penetration_m=replay['max_object_penetration_m'],
            top3_object_penetrations=replay['top3_object_penetrations'],
            joint_position_failures=replay['joint_position_failures'],
            clamped_joint_count=replay['clamped_joint_count'],
            window_eval=replay['window_eval'],
            base_core_penetrations=replay.get('base_core_penetrations', []),
            core_penetrations=replay.get('core_penetrations', []),
            base_core_kinematics_failures=replay.get('base_core_kinematics_failures', []),
            base_core_joint_position_failures=replay.get('base_core_joint_position_failures', []),
        )
        if replay['win_kin'] is not None:
            hkin = replay['win_kin']['hands'][hand_side]
            evidence.update(
                kinematics_passed=bool(replay['window_kinematics_passed']),
                window_kinematics_passed=bool(replay['window_kinematics_passed']),
                full_track_kinematics_passed=bool(replay['full_kin']['passed']) if replay['full_kin'] is not None else None,
                max_joint_velocity_ratio=float(hkin['max_joint_velocity_ratio']),
                max_joint_acceleration_ratio=float(hkin['max_joint_acceleration_ratio']),
                max_wrist_speed_m_s=float(hkin['max_wrist_speed_m_s']),
                max_wrist_acceleration_m_s2=float(hkin['max_wrist_acceleration_m_s2']),
            )
    return edits, evidence


def _entity_pose_at(scene, entity, tracks, local_idx):
    if entity in tracks[1]:
        return tracks[1][entity][local_idx]
    body = scene.bodies[entity]
    pose = np.eye(4)
    pose[:3, 3] = scene.data.xpos[body]
    pose[:3, :3] = scene.data.xmat[body].reshape(3, 3)
    return pose


def _smooth_series(values, *, passes=1):
    """Lightweight endpoint-preserving Gaussian smoother to remove 1-3 frame monocular jitter."""
    arr = np.asarray(values, dtype=float).copy()
    n = len(arr)
    if n < 5:
        return arr
    for _ in range(passes):
        nxt = arr.copy()
        nxt[1] = 0.25 * arr[0] + 0.50 * arr[1] + 0.25 * arr[2]
        nxt[-2] = 0.25 * arr[-3] + 0.50 * arr[-2] + 0.25 * arr[-1]
        if n > 4:
            nxt[2:-2] = (
                0.15 * arr[:-4] + 0.20 * arr[1:-3] + 0.30 * arr[2:-2]
                + 0.20 * arr[3:-1] + 0.15 * arr[4:]
            )
        arr = nxt
    return arr


def _geom_static_witness(model, data, hand_geom, static_geoms, *, cutoff_m=0.05):
    """Exact minimum signed distance from one hand geom to static support geoms (single source: library.hand_ik_solver)."""
    from library.hand_ik_solver import geom_static_witness

    return geom_static_witness(model, data, hand_geom, static_geoms, cutoff_m=cutoff_m)


def _pad_entity_witness(model, data, pad_geoms, entity_geoms, *, cutoff_m=0.025):
    """Return closest (signed_dist, normal_obj_to_pad, pt_pad, pad_geom_id) within cutoff_m (single source: library.hand_ik_solver)."""
    from library.hand_ik_solver import pad_entity_witness

    return pad_entity_witness(model, data, pad_geoms, entity_geoms, cutoff_m=cutoff_m)


def _local_introduced_kinematic_excess(scene, side, base_w, base_q, sim_w, sim_q, indices, blend_width):
    """Measure max newly introduced/worsened kinematic limit excess in [start-blend-2, end+blend+2] relative to pre-edit."""
    if 'robots_by_hand' not in scene.document or side not in scene.document['robots_by_hand']:
        return 0.0
    total_n = len(scene.clock)
    win_lo = max(0, int(indices[0]) - int(blend_width) - 2)
    win_hi = min(total_n - 1, int(indices[-1]) + int(blend_width) + 2)
    while win_hi - win_lo < 2 and (win_lo > 0 or win_hi < total_n - 1):
        if win_lo > 0:
            win_lo -= 1
        if win_hi - win_lo < 2 and win_hi < total_n - 1:
            win_hi += 1
    sl = slice(win_lo, win_hi + 1)
    times = np.asarray(scene.clock[sl], dtype=float)
    dt = np.diff(times)
    if len(dt) < 1 or not np.all(dt > 0.0):
        return 0.0

    hand_names = scene.products['hands'][side]['joint_names']
    lim_doc = scene.document['robots_by_hand'][side].get('limits', {})
    vel_lim = np.array([float(lim_doc.get('velocity_rad_s', {}).get(n, np.inf)) for n in hand_names], dtype=float)
    acc_lim = np.array([float(lim_doc.get('acceleration_rad_s2', {}).get(n, np.inf)) for n in hand_names], dtype=float)
    policy = scene.document.get('reference_refinement', {})
    w_vel_lim = max(float(policy.get('max_wrist_speed_m_s', 1.5)), 1e-6)
    w_acc_lim = max(float(policy.get('max_wrist_acceleration_m_s2', 35.0)), 1e-6)
    w_ang_vel_lim = max(float(policy.get('max_wrist_angular_speed_rad_s', 4.0)), 1e-6)
    w_ang_acc_lim = max(float(policy.get('max_wrist_angular_acceleration_rad_s2', 100.0)), 1e-6)

    def _ratio_arrays(w_arr, q_arr):
        jv = np.diff(q_arr, axis=0) / dt[:, None]
        wv_vec = np.diff(w_arr[:, :3, 3], axis=0) / dt[:, None]
        wv = np.linalg.norm(wv_vec, axis=1)
        ori = Rotation.from_matrix(w_arr[:, :3, :3])
        ang_v_vec = (ori[1:] * ori[:-1].inv()).as_rotvec() / dt[:, None]
        ang_v = np.linalg.norm(ang_v_vec, axis=1)
        ratios = [
            np.abs(jv) / vel_lim[None, :],
            wv / w_vel_lim,
            ang_v / w_ang_vel_lim,
        ]
        if len(dt) >= 2:
            dt_mid = (0.5 * (dt[1:] + dt[:-1]))[:, None]
            ja = np.diff(jv, axis=0) / dt_mid
            wa = np.linalg.norm(np.diff(wv_vec, axis=0) / dt_mid, axis=1)
            ang_a = np.linalg.norm(np.diff(ang_v_vec, axis=0) / dt_mid, axis=1)
            ratios.extend([
                np.abs(ja) / acc_lim[None, :],
                wa / w_acc_lim,
                ang_a / w_ang_acc_lim,
            ])
        return ratios

    before_ratios = _ratio_arrays(base_w[sl], base_q[sl])
    after_ratios = _ratio_arrays(sim_w[sl], sim_q[sl])
    excess = 0.0
    for b_arr, a_arr in zip(before_ratios, after_ratios, strict=True):
        diff = a_arr - np.maximum(1.0, b_arr)
        peak = float(np.max(diff, initial=0.0))
        if peak > excess:
            excess = peak
    return float(excess)


def _idle_boundary_blend_cap(scene, side, start_frame, end_frame):
    """Cap idle-hand blend_frames near adjacent active interactions for `side` so idle lifts do not drag grasp starts."""
    semantic_entities = (
        scene.document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
    )
    if not isinstance(semantic_entities, dict) or not semantic_entities:
        return None
    s_idle, e_idle = int(start_frame), int(end_frame)
    cap = None
    for body in semantic_entities.values():
        if not isinstance(body, dict):
            continue
        for phase in body.get('phases', ()):
            if not isinstance(phase, dict):
                continue
            interactions = phase.get('hand_interactions') or ()
            if not any(isinstance(row, dict) and row.get('hand') == side for row in interactions):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            p_start, p_end = int(bounds[0]), int(bounds[1])
            active_len = max(1, p_end - p_start)
            spill = min(3, max(2, active_len // 10))
            if p_start >= e_idle:
                gap = p_start - e_idle
                if gap <= 16:
                    bound = max(2, gap + spill)
                    cap = bound if cap is None else min(cap, bound)
            if p_end <= s_idle:
                gap = s_idle - p_end
                if gap <= 16:
                    bound = max(2, gap + spill)
                    cap = bound if cap is None else min(cap, bound)
    return cap


def _resolve_hand_limits(scene, side):
    """Resolve native position_control_limits for `side` when available."""
    hand = scene.products['hands'][side]
    names = hand.get('joint_names') or ()
    if not names:
        return None
    if hasattr(scene, 'records') and isinstance(scene.records, dict) and side in scene.records:
        import scene_adapter.adapter as _adapter
        rec = scene.records[side]
        try:
            act_names = [rec['actuator_names'][rec['joint_names'].index(n)] for n in names]
            return _adapter.position_control_limits(scene.model, list(names), act_names)
        except Exception:
            pass
    bound = hand.get('retarget_joint_limits')
    return np.asarray(bound, dtype=float) if bound is not None else None


def _partition_kinematic_violations(scene, side, base_w, base_q, sim_w, sim_q,
                                    core_start_i, core_end_i, blend_lo, blend_hi):
    """Strictly partition kinematic violations into core_window, newly introduced blend_window, and outside_existing."""
    total_n = len(scene.clock)
    times = np.asarray(scene.clock, dtype=float)
    frames = np.asarray(scene.products['frames'], dtype=int)
    dt = np.diff(times)
    if len(dt) < 1 or not np.all(dt > 0.0):
        return [], [], [], 0, 0.0, {}

    hand_names = list(scene.products['hands'][side]['joint_names'])
    lim_doc = scene.document['robots_by_hand'][side].get('limits', {})
    vel_lim = np.array([float(lim_doc.get('velocity_rad_s', {}).get(n, np.inf)) for n in hand_names], dtype=float)
    acc_lim = np.array([float(lim_doc.get('acceleration_rad_s2', {}).get(n, np.inf)) for n in hand_names], dtype=float)
    policy = scene.document.get('reference_refinement', {})
    w_vel_lim = max(float(policy.get('max_wrist_speed_m_s', 1.5)), 1e-6)
    w_acc_lim = max(float(policy.get('max_wrist_acceleration_m_s2', 35.0)), 1e-6)
    w_ang_vel_lim = max(float(policy.get('max_wrist_angular_speed_rad_s', 4.0)), 1e-6)
    w_ang_acc_lim = max(float(policy.get('max_wrist_angular_acceleration_rad_s2', 100.0)), 1e-6)

    def _compute_series(w_arr, q_arr):
        jv = np.diff(q_arr, axis=0) / dt[:, None] if q_arr.shape[1] else np.zeros((len(dt), 0), dtype=float)
        wv_vec = np.diff(w_arr[:, :3, 3], axis=0) / dt[:, None]
        wv = np.linalg.norm(wv_vec, axis=1)
        ori = Rotation.from_matrix(w_arr[:, :3, :3])
        ang_v_vec = (ori[1:] * ori[:-1].inv()).as_rotvec() / dt[:, None]
        ang_v = np.linalg.norm(ang_v_vec, axis=1)
        out = dict(
            max_wrist_speed_m_s=(wv, w_vel_lim, 2, False),
            max_wrist_angular_speed_rad_s=(ang_v, w_ang_vel_lim, 2, False),
            max_joint_velocity_ratio=(np.abs(jv) / vel_lim[None, :] if q_arr.shape[1] else np.zeros((len(dt), 0)), 1.0, 2, True),
        )
        if len(dt) >= 2:
            dt_mid = (0.5 * (dt[1:] + dt[:-1]))[:, None]
            ja = np.diff(jv, axis=0) / dt_mid if q_arr.shape[1] else np.zeros((len(dt) - 1, 0), dtype=float)
            wa = np.linalg.norm(np.diff(wv_vec, axis=0) / dt_mid, axis=1)
            ang_a = np.linalg.norm(np.diff(ang_v_vec, axis=0) / dt_mid, axis=1)
            out.update(
                max_wrist_acceleration_m_s2=(wa, w_acc_lim, 3, False),
                max_wrist_angular_acceleration_rad_s2=(ang_a, w_ang_acc_lim, 3, False),
                max_joint_acceleration_ratio=(np.abs(ja) / acc_lim[None, :] if q_arr.shape[1] else np.zeros((len(dt) - 1, 0)), 1.0, 3, True),
            )
        return out

    base_series = _compute_series(base_w, base_q)
    sim_series = _compute_series(sim_w, sim_q)

    core_failures = []
    base_core_failures = []
    blend_new_failures = []
    outside_existing_metrics = set()
    introduced_excess = 0.0
    scoped_peaks = {}

    for metric, (sim_arr, lim, span_len, is_joint) in sim_series.items():
        base_arr = base_series[metric][0]
        n_samp = len(sim_arr)
        if n_samp == 0 or (is_joint and sim_arr.shape[1] == 0):
            scoped_peaks[metric] = 0.0
            continue

        s_starts = np.arange(n_samp, dtype=int)
        s_ends = s_starts + (span_len - 1)
        in_core = (s_starts >= core_start_i) & (s_ends <= core_end_i)
        touches_edit = (s_ends >= blend_lo) & (s_starts <= blend_hi)
        in_blend = touches_edit & (~in_core)
        strictly_outside = ~touches_edit

        sim_row_max = sim_arr.max(axis=1) if is_joint else sim_arr
        base_row_max = base_arr.max(axis=1) if is_joint else base_arr

        # 1. Core window peak & failures (both candidate and baseline)
        core_peak = float(sim_row_max[in_core].max()) if np.any(in_core) else 0.0
        scoped_peaks[metric] = core_peak
        if np.any(in_core):
            core_slots = np.flatnonzero(in_core)
            if core_peak > lim:
                if is_joint:
                    sub = sim_arr[core_slots]
                    loc_r, loc_j = np.unravel_index(int(np.argmax(sub)), sub.shape)
                    s_idx = int(core_slots[loc_r])
                    val = float(sub[loc_r, loc_j])
                    f_row = dict(
                        metric=metric, hand=side, worst_joint=hand_names[int(loc_j)],
                        measured=val, limit=float(lim),
                        worst_source_frames=frames[s_idx:s_idx + span_len].tolist(),
                    )
                else:
                    loc_r = int(np.argmax(sim_row_max[core_slots]))
                    s_idx = int(core_slots[loc_r])
                    val = float(sim_row_max[s_idx])
                    f_row = dict(
                        metric=metric, hand=side, measured=val, limit=float(lim),
                        worst_source_frames=frames[s_idx:s_idx + span_len].tolist(),
                    )
                core_failures.append(f_row)
            base_core_peak = float(base_row_max[in_core].max())
            if base_core_peak > lim:
                if is_joint:
                    sub_b = base_arr[core_slots]
                    loc_r, loc_j = np.unravel_index(int(np.argmax(sub_b)), sub_b.shape)
                    s_idx = int(core_slots[loc_r])
                    bf_row = dict(
                        metric=metric, hand=side, worst_joint=hand_names[int(loc_j)],
                        measured=float(sub_b[loc_r, loc_j]), limit=float(lim),
                        worst_source_frames=frames[s_idx:s_idx + span_len].tolist(),
                    )
                else:
                    loc_r = int(np.argmax(base_row_max[core_slots]))
                    s_idx = int(core_slots[loc_r])
                    bf_row = dict(
                        metric=metric, hand=side, measured=float(base_row_max[s_idx]), limit=float(lim),
                        worst_source_frames=frames[s_idx:s_idx + span_len].tolist(),
                    )
                base_core_failures.append(bf_row)

        # 2. Blend window newly introduced/worsened violations + local introduced excess
        if np.any(touches_edit):
            sim_ratio = sim_arr[touches_edit] / lim
            base_ratio = base_arr[touches_edit] / lim
            local_ex = float(np.max(sim_ratio - np.maximum(1.0, base_ratio), initial=0.0))
            if local_ex > introduced_excess:
                introduced_excess = local_ex

        if np.any(in_blend):
            blend_slots = np.flatnonzero(in_blend)
            if is_joint:
                sub_sim = sim_arr[blend_slots]
                sub_base = base_arr[blend_slots]
                worsened = (sub_sim > lim) & (sub_sim > np.maximum(lim, sub_base + 1e-6 * lim))
                if np.any(worsened):
                    diff_w = np.where(worsened, sub_sim - np.maximum(lim, sub_base), -np.inf)
                    loc_r, loc_j = np.unravel_index(int(np.argmax(diff_w)), diff_w.shape)
                    s_idx = int(blend_slots[loc_r])
                    blend_new_failures.append(dict(
                        metric=metric, hand=side, worst_joint=hand_names[int(loc_j)],
                        before=float(sub_base[loc_r, loc_j]), measured=float(sub_sim[loc_r, loc_j]),
                        limit=float(lim), worst_source_frames=frames[s_idx:s_idx + span_len].tolist(),
                    ))
                    scoped_peaks[metric] = max(scoped_peaks[metric], float(sub_sim[loc_r, loc_j]))
                pre_existing_in_blend = (sub_sim > lim) & (~worsened)
                if np.any(pre_existing_in_blend):
                    outside_existing_metrics.add(metric)
            else:
                sub_sim = sim_row_max[blend_slots]
                sub_base = base_row_max[blend_slots]
                worsened = (sub_sim > lim) & (sub_sim > np.maximum(lim, sub_base + 1e-6 * lim))
                if np.any(worsened):
                    diff_w = np.where(worsened, sub_sim - np.maximum(lim, sub_base), -np.inf)
                    loc_r = int(np.argmax(diff_w))
                    s_idx = int(blend_slots[loc_r])
                    blend_new_failures.append(dict(
                        metric=metric, hand=side,
                        before=float(sub_base[loc_r]), measured=float(sub_sim[loc_r]),
                        limit=float(lim), worst_source_frames=frames[s_idx:s_idx + span_len].tolist(),
                    ))
                    scoped_peaks[metric] = max(scoped_peaks[metric], float(sub_sim[loc_r]))
                pre_existing_in_blend = (sub_sim > lim) & (~worsened)
                if np.any(pre_existing_in_blend):
                    outside_existing_metrics.add(metric)

        # 3. Strictly outside pre-existing violations
        if np.any(strictly_outside) and np.any(sim_row_max[strictly_outside] > lim):
            outside_existing_metrics.add(metric)

    return core_failures, base_core_failures, blend_new_failures, len(outside_existing_metrics), float(introduced_excess), scoped_peaks


def _blend_candidate_score(check, width):
    """Lexicographic zero-regression ruler for selecting the tightest safe blend_frames."""
    we = check.get('window_eval') or {}
    core = we.get('core_window') or {}
    blend = we.get('blend_window') or {}
    n_pos_fail = len(core.get('joint_position_failures') or ()) + len(blend.get('joint_position_failures') or ())
    n_sem_reg = len(blend.get('semantic_regressions') or ())
    blend_pen_excess = max(
        (float(r.get('excess_m', 0.0)) for r in (blend.get('new_penetrations') or ())),
        default=0.0,
    )
    blend_pen_fail = 1 if blend_pen_excess > 1e-4 else 0
    kin_excess = float(check.get('introduced_kinematic_excess', 0.0))
    kin_fail = 1 if (kin_excess > 0.02 or bool(blend.get('new_kinematics_failures'))) else 0
    return (
        int(n_pos_fail),
        int(n_sem_reg),
        int(blend_pen_fail),
        int(kin_fail),
        round(blend_pen_excess, 4),
        round(kin_excess, 3),
        int(width),
    )


def _select_best_hand_blend(scene, side, indices, build_ops, candidate_blends, hand_geoms, static_geoms, *,
                            target_entity=None, used_regions=(), worktop_clearance_m=0.0):
    """Select the tightest blend_frames using the full ruler: limits, semantics, blend penetrations, kinematics."""
    best = None
    for width in candidate_blends:
        ops = build_ops(width)
        check = _verify_sparse_hand_operations(
            scene, side, indices, ops, hand_geoms, static_geoms,
            target_entity=target_entity, used_regions=used_regions,
            blend_width=width, worktop_clearance_m=worktop_clearance_m,
            compute_base_core=False,
        )
        score = _blend_candidate_score(check, width)
        cand = (width, ops, check, score)
        if best is None or score < best[3]:
            best = cand
        if score[:4] == (0, 0, 0, 0) and score[5] <= 0.02:
            best = cand
            break
    # Recompute with base_core comparison once for the winning blend so delta_vs_base is exact.
    win_w, win_ops, _, _ = best
    final_check = _verify_sparse_hand_operations(
        scene, side, indices, win_ops, hand_geoms, static_geoms,
        target_entity=target_entity, used_regions=used_regions,
        blend_width=win_w, worktop_clearance_m=worktop_clearance_m,
        compute_base_core=True,
    )
    return win_w, win_ops, final_check


def _verify_sparse_hand_operations(scene, side, indices, operations, hand_geoms, static_geoms, *,
                                   target_entity=None, used_regions=(), blend_width=8,
                                   worktop_clearance_m=0.0, compute_base_core=True,
                                   base_hand_edits=None, replace_window=None,
                                   return_replayed_tracks=False):
    """Replay sparse operations via apply_hand_edits + MuJoCo with 3-bucket (core / blend / outside) isolation."""
    from .native_scene import authored_kinematics, kinematics as measure_kinematics
    from .trajectory_edits import (
        apply_hand_edits,
        apply_hand_window_replacement,
        get_pre_edit_hand_baseline,
        resolve_hand_edit_list,
    )

    hand = scene.products['hands'][side]
    names = list(hand['joint_names'])
    total_n = len(scene.clock)
    frames = np.asarray(scene.products['frames'], dtype=int)
    ids = frames[indices]
    fit_obj = scene.products.get('fit') or {}
    if 'wrist' in hand and 'q' in hand:
        work_w, work_q = hand['wrist'], hand['q']
    else:
        sampled_full = scene.sample(scene.clock)
        work_w, work_q = sampled_full[0][side]

    # Resolve canonical pre-proposal hand edits & replacement window (if provided explicitly or attached by propose()).
    if base_hand_edits is None:
        attached_base = getattr(scene, 'base_hand_edits', None)
        if isinstance(attached_base, dict):
            base_hand_edits = attached_base.get(side)
        elif isinstance(attached_base, (list, tuple)):
            base_hand_edits = attached_base
    resolved_base_ops = resolve_hand_edit_list(base_hand_edits) if base_hand_edits is not None else None

    if replace_window is None:
        attached_win = getattr(scene, 'proposal_replace_window', None)
        if isinstance(attached_win, (list, tuple)) and len(attached_win) == 2 and attached_win[0] == side:
            replace_window = attached_win[1]

    has_retarget_base = ('wrist_base_retarget' in hand and 'q_base_retarget' in hand)
    has_raw_tracks = has_retarget_base or ('wrist_raw_video' in hand and ('q_raw_retarget' in hand or 'q_video' in hand))
    use_canonical_replay = bool(
        has_raw_tracks
        and resolved_base_ops is not None
        and (bool(resolved_base_ops) or has_retarget_base or 'q_raw_retarget' in hand)
    )

    def _make_side_products(w_arr, q_arr):
        hand_entry = dict(
            wrist=w_arr.copy(),
            wrist_raw_video=hand.get('wrist_raw_video', work_w).copy(),
            q=q_arr.copy(),
            q_video=hand.get('q_video', work_q).copy(),
            joint_names=list(names),
        )
        if 'q_raw_retarget' in hand:
            hand_entry['q_raw_retarget'] = hand['q_raw_retarget'].copy()
        if 'wrist_video' in hand:
            hand_entry['wrist_video'] = hand['wrist_video'].copy()
        if 'wrist_base_retarget' in hand:
            hand_entry['wrist_base_retarget'] = hand['wrist_base_retarget'].copy()
        if 'q_base_retarget' in hand:
            hand_entry['q_base_retarget'] = hand['q_base_retarget'].copy()
        if hand.get('retarget_joint_limits') is not None:
            hand_entry['retarget_joint_limits'] = np.asarray(hand['retarget_joint_limits'], dtype=float).copy()
        fit_copy = dict(
            T_world_camera=fit_obj.get('T_world_camera', np.repeat(np.eye(4)[None], total_n, axis=0)),
            object_ids=fit_obj.get('object_ids', []),
            T_world_object=fit_obj.get('T_world_object', np.empty((0, total_n, 4, 4))).copy(),
        )
        if fit_obj.get('T_world_object_raw') is not None:
            fit_copy['T_world_object_raw'] = fit_obj['T_world_object_raw'].copy()
        out_prods = dict(
            frames=scene.products['frames'],
            time_s=scene.products.get('time_s', scene.clock),
            fit=fit_copy,
            hands={side: hand_entry},
        )
        if scene.products.get('hands_retargeted_to_settled_objects'):
            out_prods['hands_retargeted_to_settled_objects'] = True
        return out_prods

    hand_limits = _resolve_hand_limits(scene, side)
    fit_oids = set(map(str, fit_obj.get('object_ids', [])))
    sim_entities = {
        k: v for k, v in scene.document.get('entities', {}).items()
        if isinstance(v, dict) and str(v.get('asset_id')) in fit_oids
    }
    sim_doc = dict(scene.document, entities=sim_entities)

    if use_canonical_replay:
        # Single source of truth: replay canonical merged ops once from the unified pre-edit hand base
        # (28-DoF E*(t) base retarget when present, else raw video tracks + co-transport) + single final clamp.
        raw_w, raw_q = get_pre_edit_hand_baseline(hand)
        sem_spec = getattr(scene, 'base_semantic_spec', None)
        if sem_spec is None:
            sem_spec = (scene.document.get('authoring_state', {})
                        .get('spec', {})
                        .get('semantic_spec', {}))
        sem_spec = sem_spec if isinstance(sem_spec, dict) else {}

        if replace_window is not None:
            merged_ops, _, _ = apply_hand_window_replacement(
                resolved_base_ops, int(replace_window[0]), int(replace_window[1]), operations or ())
        else:
            merged_ops = resolve_hand_edit_list([*resolved_base_ops, *(operations or ())])

        sim_products = _make_side_products(raw_w, raw_q)
        sim_spec = dict(mesh_edits={}, object_edits={}, hand_edits={side: merged_ops}, semantic_spec=sem_spec)
        apply_hand_edits(
            sim_spec, sim_doc, sim_products,
            joint_limits={side: hand_limits} if hand_limits is not None else None,
        )

        committed = getattr(scene, 'committed_products', None)
        if isinstance(committed, dict) and side in (committed.get('hands') or {}):
            base_w = committed['hands'][side]['wrist']
            base_q = committed['hands'][side]['q']
        else:
            base_products = _make_side_products(raw_w, raw_q)
            base_spec = dict(mesh_edits={}, object_edits={}, hand_edits={side: resolved_base_ops}, semantic_spec=sem_spec)
            apply_hand_edits(
                base_spec, sim_doc, base_products,
                joint_limits={side: hand_limits} if hand_limits is not None else None,
            )
            base_w = base_products['hands'][side]['wrist']
            base_q = base_products['hands'][side]['q']
    else:
        base_w, base_q = work_w, work_q
        sim_products = _make_side_products(base_w, base_q)
        if operations:
            sim_spec = dict(mesh_edits={}, object_edits={}, hand_edits={side: operations}, semantic_spec={})
            apply_hand_edits(
                sim_spec, sim_doc, sim_products,
                joint_limits={side: hand_limits} if hand_limits is not None else None,
            )

    clamped_joint_count = int(sim_products.get('clamped_joint_count', 0))
    sim_w = sim_products['hands'][side]['wrist']
    sim_q = sim_products['hands'][side]['q']

    core_start_i, core_end_i = int(indices[0]), int(indices[-1])
    blend_lo = max(0, core_start_i - int(blend_width))
    blend_hi = min(total_n - 1, core_end_i + int(blend_width))
    blend_only_idxs = [i for i in range(blend_lo, blend_hi + 1) if i < core_start_i or i > core_end_i]
    blend_intervals = []
    if blend_lo < core_start_i:
        blend_intervals.append([int(frames[blend_lo]), int(frames[core_start_i - 1])])
    if blend_hi > core_end_i:
        blend_intervals.append([int(frames[core_end_i + 1]), int(frames[blend_hi])])

    def _joint_pos_failures_on(q_arr, idx_list):
        if hand_limits is None or not idx_list or q_arr.shape[1] == 0:
            return []
        sub_q = q_arr[idx_list]
        sub_f = frames[idx_list]
        fails = []
        for col, jname in enumerate(names):
            lo, hi = float(hand_limits[col, 0]), float(hand_limits[col, 1])
            exc = np.maximum(lo - sub_q[:, col], sub_q[:, col] - hi)
            worst = int(np.argmax(exc))
            if exc[worst] > 0.0:
                fails.append(dict(
                    hand=side, joint=jname, source_frame=int(sub_f[worst]),
                    measured_rad=float(sub_q[worst, col]), allowed_rad=[lo, hi],
                ))
        return fails

    core_joint_pos_failures = _joint_pos_failures_on(sim_q, list(indices))
    base_core_joint_pos_failures = _joint_pos_failures_on(base_q, list(indices))
    blend_joint_pos_failures = _joint_pos_failures_on(sim_q, blend_only_idxs)

    has_kin_config = (
        'robots_by_hand' in scene.document and side in scene.document['robots_by_hand']
        and 'T_world_camera' in scene.products.get('fit', {})
    )
    has_records = hasattr(scene, 'records') and isinstance(scene.records, dict) and side in scene.records
    win_kin = None
    full_kin = None
    core_kin_failures = []
    base_core_kin_failures = []
    blend_new_kin_failures = []
    outside_existing_kin_count = 0
    introduced_excess = 0.0
    if has_kin_config:
        (core_kin_failures, base_core_kin_failures, blend_new_kin_failures,
         outside_existing_kin_count, introduced_excess, scoped_peaks) = (
            _partition_kinematic_violations(
                scene, side, base_w, base_q, sim_w, sim_q,
                core_start_i, core_end_i, blend_lo, blend_hi,
            )
        )
        if has_records and hand_limits is not None:
            full_kin = authored_kinematics(scene.model, scene.document, sim_products, {side: scene.records[side]})
        else:
            full_kin = measure_kinematics(scene.document, sim_products)
            full_kin['joint_position_failures'] = _joint_pos_failures_on(sim_q, list(range(total_n)))
            full_kin['passed'] = bool(full_kin['passed'] and not full_kin['joint_position_failures'])
        win_failures = [*core_kin_failures, *blend_new_kin_failures]
        win_pos_failures = [*core_joint_pos_failures, *blend_joint_pos_failures]
        win_passed = bool(not win_failures and not win_pos_failures)
        win_kin = dict(
            passed=win_passed,
            joint_position_failures=win_pos_failures,
            hands={side: dict(
                max_wrist_speed_m_s=float(scoped_peaks.get('max_wrist_speed_m_s', 0.0)),
                max_wrist_acceleration_m_s2=float(scoped_peaks.get('max_wrist_acceleration_m_s2', 0.0)),
                max_wrist_angular_speed_rad_s=float(scoped_peaks.get('max_wrist_angular_speed_rad_s', 0.0)),
                max_wrist_angular_acceleration_rad_s2=float(scoped_peaks.get('max_wrist_angular_acceleration_rad_s2', 0.0)),
                max_joint_velocity_ratio=float(scoped_peaks.get('max_joint_velocity_ratio', 0.0)),
                max_joint_acceleration_ratio=float(scoped_peaks.get('max_joint_acceleration_ratio', 0.0)),
                failures=win_failures,
            )},
        )

    hand_geom_set = set(int(g) for g in hand_geoms)
    entity_geom_set = set(int(g) for g in scene.by_entity.get(target_entity, ())) if target_entity else set()
    static_geom_set = set(int(g) for g in static_geoms)
    free_obj_geom_owner = {}
    for ent_name in getattr(scene, 'object_joints', {}):
        for g in scene.by_entity.get(ent_name, ()):
            free_obj_geom_owner[int(g)] = ent_name
    if target_entity:
        for g in entity_geom_set:
            free_obj_geom_owner[int(g)] = target_entity

    def _actor_of(g):
        if hasattr(scene, 'actor_label') and hasattr(scene, 'owners') and g in scene.owners:
            return scene.actor_label(g)
        if g in hand_geom_set:
            gname = scene.model.geom(g).name or f'geom_{g}'
            return f'{side}.{gname}'
        if g in static_geom_set:
            return 'worktop'
        if g in free_obj_geom_owner:
            return free_obj_geom_owner[g]
        return scene.model.geom(g).name or f'geom_{g}'

    def _pen_limit_of(g1, g2):
        if hasattr(scene, 'penetration_limit') and hasattr(scene, 'owners') and g1 in scene.owners and g2 in scene.owners:
            return scene.penetration_limit(g1, g2)
        policy = scene.document.get('reference_refinement', {})
        cal = scene.document.get('initial_calibration', {})
        in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
        if in1 and in2:
            bpair = tuple(sorted((int(scene.model.geom_bodyid[g1]), int(scene.model.geom_bodyid[g2]))))
            strict = float(cal.get('penetration_tolerance_m', 0.0015))
            return float(cal.get('adjacent_hand_penetration_limit_m', 0.0035)) if bpair in scene.rubbing else strict
        if g1 in static_geom_set or g2 in static_geom_set:
            return float(policy.get('static_penetration_limit_m', 0.003))
        return float(policy.get('contact_penetration_tolerance_m', 0.008))

    adj_limit = float((getattr(scene, 'document', None) or {}).get('initial_calibration', {}).get('adjacent_hand_penetration_limit_m', 0.0035))

    def _scan_indices(w_arr, q_arr, idx_list, *, collect_target_gaps=False, collect_obj_top=False):
        if not len(idx_list):
            return dict(
                pen_by_pair={}, obj_by_geom={}, source_rows=[],
                min_static=np.inf, max_self_pen=0.0, max_static_pen=0.0, max_obj_pen=0.0,
            )
        tr = scene.sample(scene.clock[idx_list])
        tr[0][side][0][:] = w_arr[idx_list]
        tr[0][side][1][:] = q_arr[idx_list]
        pen_by_pair = {}
        obj_by_geom = {}
        s_rows = []
        min_st = np.inf
        max_self = 0.0
        max_st_pen = 0.0
        max_obj = 0.0
        for loc, abs_i in enumerate(idx_list):
            scene.pose(loc, tr)
            src_f = int(frames[abs_i])
            frame_st = np.inf
            if static_geoms:
                for g in hand_geoms:
                    dist, _, _ = _geom_static_witness(scene.model, scene.data, g, static_geoms, cutoff_m=0.1)
                    frame_st = min(frame_st, dist)
            min_st = min(min_st, frame_st)
            if frame_st < 0.0:
                max_st_pen = max(max_st_pen, -frame_st)
            for contact in scene.data.contact[:scene.data.ncon]:
                g1, g2 = int(contact.geom1), int(contact.geom2)
                dist = float(contact.dist)
                if dist >= 0.0:
                    continue
                in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
                if not (in1 or in2):
                    continue
                if in1 and in2:
                    bpair = tuple(sorted((int(scene.model.geom_bodyid[g1]), int(scene.model.geom_bodyid[g2]))))
                    if bpair not in scene.rubbing or (-dist) > adj_limit:
                        max_self = max(max_self, -dist)
                elif (in1 and g2 in static_geom_set) or (in2 and g1 in static_geom_set):
                    max_st_pen = max(max_st_pen, -dist)
                else:
                    og = g2 if in1 else g1
                    hg = g1 if in1 else g2
                    if (entity_geom_set and og in entity_geom_set) or og in free_obj_geom_owner:
                        if not entity_geom_set or og in entity_geom_set:
                            max_obj = max(max_obj, -dist)
                        if collect_obj_top:
                            ent_label = free_obj_geom_owner.get(og, target_entity or 'object')
                            h_actor = _actor_of(hg)
                            h_geom = scene.model.geom(hg).name or f'geom_{hg}'
                            okey = (h_actor, h_geom, ent_label)
                            pen_mm = float(-dist * 1000.0)
                            prev_o = obj_by_geom.get(okey)
                            if prev_o is None or pen_mm > prev_o['penetration_mm']:
                                obj_by_geom[okey] = dict(
                                    actor=h_actor, geom=h_geom, entity=ent_label,
                                    worst_frame=src_f, penetration_mm=round(pen_mm, 2),
                                )
                lim = _pen_limit_of(g1, g2)
                if lim is not None:
                    excess = -dist - float(lim)
                    if excess > 0.0:
                        a1, a2 = _actor_of(g1), _actor_of(g2)
                        if a1 <= a2:
                            pkey, gpair = (a1, a2), [scene.model.geom(g1).name, scene.model.geom(g2).name]
                        else:
                            pkey, gpair = (a2, a1), [scene.model.geom(g2).name, scene.model.geom(g1).name]
                        prev = pen_by_pair.get(pkey)
                        if prev is None or excess > prev['excess_m']:
                            pen_by_pair[pkey] = dict(
                                actors=[pkey[0], pkey[1]], geoms=gpair,
                                worst_frame=src_f, signed_gap_m=dist,
                                limit_m=float(lim), excess_m=float(excess),
                            )
            if collect_target_gaps and target_entity and used_regions and hasattr(scene, 'collision_witnesses') and hasattr(scene, 'pair_gap'):
                contacts, queries = scene.collision_witnesses(), {}
                region_gaps = {}
                for region in sorted(used_regions):
                    pads = scene.regions[side, region]['primary_geom_ids' if region == 'palm' else 'pad_geom_ids']
                    witness = scene.pair_gap(pads, scene.by_entity[target_entity], contacts, queries)
                    region_gaps[region] = float(witness['min_signed_distance_m']) if witness else None
                s_rows.append(dict(
                    source_frame=src_f,
                    surface_gaps_m=region_gaps,
                    min_static_clearance_m=float(frame_st) if np.isfinite(frame_st) else None,
                ))
        return dict(
            pen_by_pair=pen_by_pair, obj_by_geom=obj_by_geom, source_rows=s_rows,
            min_static=min_st, max_self_pen=max_self, max_static_pen=max_st_pen, max_obj_pen=max_obj,
        )

    # 1. Core window replay (exact candidate state)
    core_scan = _scan_indices(sim_w, sim_q, indices, collect_target_gaps=True, collect_obj_top=True)
    core_worst_pen_top3 = sorted(core_scan['pen_by_pair'].values(), key=lambda r: -r['excess_m'])[:3]
    top3_obj_pens = sorted(core_scan['obj_by_geom'].values(), key=lambda r: -r['penetration_mm'])[:3]
    base_core_pens = []
    if compute_base_core:
        base_core_scan = _scan_indices(base_w, base_q, indices, collect_target_gaps=False, collect_obj_top=False)
        base_core_pens = list(base_core_scan['pen_by_pair'].values())

    # 2. Blend window replay (strictly spillover frames, compared against baseline!)
    blend_new_pens = []
    blend_semantic_regressions = []
    if blend_only_idxs:
        base_blend_scan = _scan_indices(base_w, base_q, blend_only_idxs)
        sim_blend_scan = _scan_indices(sim_w, sim_q, blend_only_idxs)
        for pkey, row in sim_blend_scan['pen_by_pair'].items():
            b_ex = float((base_blend_scan['pen_by_pair'].get(pkey) or {}).get('excess_m', 0.0))
            if row['excess_m'] > b_ex + 1e-4:
                blend_new_pens.append(dict(
                    **row,
                    base_excess_m=b_ex,
                ))
        blend_new_pens.sort(key=lambda r: -r['excess_m'])

        # Check whether the blend tail broke an adjacent semantic phase's contact or triggered stationary early contact.
        if hasattr(scene, 'collision_witnesses') and hasattr(scene, 'pair_gap'):
            from .inspection import collect_hand_contact_phase_tasks
            active_tasks, stationary_tasks = collect_hand_contact_phase_tasks(scene, sample_count=None)
            blend_set = set(blend_only_idxs)
            adj_active = [
                t for t in active_tasks
                if t['hand'] == side and t['frames'] != [int(ids[0]), int(ids[-1])]
                and blend_set.intersection(t['all_indices'])
            ]
            adj_stat = [t for t in stationary_tasks if blend_set.intersection(t['all_indices'])]
            check_idxs = sorted(
                {i for t in adj_active for i in blend_set.intersection(t['all_indices'])}
                | {i for t in adj_stat for i in blend_set.intersection(t['all_indices'])}
            )
            if check_idxs:
                def _measure_adj(w_arr, q_arr):
                    tr = scene.sample(scene.clock[check_idxs])
                    tr[0][side][0][:] = w_arr[check_idxs]
                    tr[0][side][1][:] = q_arr[check_idxs]
                    act_gaps, st_gaps = {}, {}
                    for loc, abs_i in enumerate(check_idxs):
                        scene.pose(loc, tr)
                        contacts, queries = scene.collision_witnesses(), {}
                        for ti, t in enumerate(adj_active):
                            if abs_i in t['all_indices']:
                                w = scene.pair_gap(t['geoms'], scene.by_entity[t['entity']], contacts, queries)
                                if w is not None:
                                    act_gaps.setdefault(ti, {})[abs_i] = float(w['min_signed_distance_m'])
                        for ti, t in enumerate(adj_stat):
                            if abs_i in t['all_indices']:
                                w = scene.pair_gap(hand_geoms, scene.by_entity[t['entity']], contacts, queries)
                                if w is not None:
                                    st_gaps.setdefault(ti, {})[abs_i] = float(w['min_signed_distance_m'])
                    return act_gaps, st_gaps

                b_act, b_st = _measure_adj(base_w, base_q)
                s_act, s_st = _measure_adj(sim_w, sim_q)
                for ti, t in enumerate(adj_active):
                    worst_reg = None
                    for abs_i, s_g in (s_act.get(ti) or {}).items():
                        b_g = (b_act.get(ti) or {}).get(abs_i)
                        if b_g is None:
                            continue
                        broke_touch = (b_g <= 0.002 and s_g > 0.002) or (s_g > max(0.002, b_g + 0.0005))
                        if broke_touch and (worst_reg is None or (s_g - b_g) > worst_reg[0]):
                            worst_reg = (s_g - b_g, abs_i, b_g, s_g)
                    if worst_reg is not None:
                        _, abs_i, b_g, s_g = worst_reg
                        blend_semantic_regressions.append(dict(
                            kind='adjacent_active_contact',
                            entity=t['entity'], hand=side, load_group=t['load_group'],
                            worst_frame=int(frames[abs_i]),
                            base_mm=round(b_g * 1000.0, 2), new_mm=round(s_g * 1000.0, 2),
                        ))
                for ti, t in enumerate(adj_stat):
                    worst_reg = None
                    for abs_i, s_g in (s_st.get(ti) or {}).items():
                        b_g = (b_st.get(ti) or {}).get(abs_i)
                        if b_g is None:
                            continue
                        if s_g < 0.002 and s_g < b_g - 0.0005:
                            if worst_reg is None or s_g < worst_reg[0]:
                                worst_reg = (s_g, abs_i, b_g, s_g)
                    if worst_reg is not None:
                        _, abs_i, b_g, s_g = worst_reg
                        blend_semantic_regressions.append(dict(
                            kind='adjacent_stationary_early_contact',
                            entity=t['entity'], hand=side, frames=t['frames'],
                            worst_frame=int(frames[abs_i]),
                            base_mm=round(b_g * 1000.0, 2), new_mm=round(s_g * 1000.0, 2),
                        ))

    min_st_val = float(core_scan['min_static']) if np.isfinite(core_scan['min_static']) else None
    zero_wt = bool(not static_geoms or (min_st_val is not None and min_st_val >= -1e-5))
    wt_margin = bool(not static_geoms or (min_st_val is not None and min_st_val >= float(worktop_clearance_m) - 1e-5))

    target_gaps_summary = {}
    if core_scan['source_rows']:
        for region in sorted(used_regions):
            vals = [r['surface_gaps_m'].get(region) for r in core_scan['source_rows']
                    if r['surface_gaps_m'].get(region) is not None]
            if vals:
                target_gaps_summary[region] = dict(
                    median_mm=round(float(np.median(vals)) * 1000.0, 2),
                    max_mm=round(float(np.max(vals)) * 1000.0, 2),
                )

    window_kin_passed = bool(
        not core_kin_failures and not core_joint_pos_failures
        and not blend_new_kin_failures and not blend_joint_pos_failures
    )
    window_eval = dict(
        core_window=dict(
            frames=[int(ids[0]), int(ids[-1])],
            zero_worktop_penetration=zero_wt,
            worktop_margin_met=wt_margin,
            min_static_clearance_m=min_st_val,
            max_object_penetration_m=float(core_scan['max_obj_pen']),
            max_self_penetration_m=float(core_scan['max_self_pen']),
            worst_penetrations_top3=core_worst_pen_top3,
            top3_object_penetrations=top3_obj_pens,
            target_surface_gaps_mm=target_gaps_summary,
            kinematics_passed=bool(not core_kin_failures and not core_joint_pos_failures),
            kinematics_failures=core_kin_failures,
            joint_position_failures=core_joint_pos_failures,
        ),
        blend_window=dict(
            frames=blend_intervals,
            blend_frames=int(blend_width),
            passed=bool(
                not blend_new_pens
                and not blend_new_kin_failures
                and not blend_joint_pos_failures
                and not blend_semantic_regressions
            ),
            new_penetrations=blend_new_pens[:3],
            new_kinematics_failures=blend_new_kin_failures,
            joint_position_failures=blend_joint_pos_failures,
            semantic_regressions=blend_semantic_regressions[:3],
        ),
        outside_existing=dict(
            existing_penetration_pairs_outside=0,
            existing_kinematics_outside=int(outside_existing_kin_count),
        ),
    )

    out = dict(
        win_kin=win_kin,
        full_kin=full_kin,
        window_kinematics_passed=window_kin_passed,
        joint_position_failures=[*core_joint_pos_failures, *blend_joint_pos_failures],
        clamped_joint_count=clamped_joint_count,
        introduced_kinematic_excess=float(introduced_excess),
        source_rows=core_scan['source_rows'],
        min_static_clearance_m=min_st_val,
        max_self_penetration_m=float(core_scan['max_self_pen']),
        max_static_penetration_m=float(core_scan['max_static_pen']),
        max_object_penetration_m=float(core_scan['max_obj_pen']),
        repaired_max_penetration_m=float(max(core_scan['max_self_pen'], core_scan['max_static_pen'], core_scan['max_obj_pen'])),
        top3_object_penetrations=top3_obj_pens,
        window_eval=window_eval,
        base_core_penetrations=base_core_pens,
        core_penetrations=list(core_scan['pen_by_pair'].values()),
        base_core_kinematics_failures=base_core_kin_failures,
        base_core_joint_position_failures=base_core_joint_pos_failures,
    )
    if return_replayed_tracks:
        out['replayed_w'] = sim_w[indices].copy()
        out['replayed_q'] = sim_q[indices].copy()
    return out


def _integrate_hand_dof_step(model, data, root_body, dof_indices, q_adrs, limits, dx_step):
    """Integrate a hand DOF velocity-space increment strictly via MuJoCo mj_integratePos (single source: library.hand_ik_solver)."""
    from library.hand_ik_solver import integrate_hand_dof_step

    return integrate_hand_dof_step(model, data, root_body, dof_indices, q_adrs, limits, dx_step)


def _solve_hand_frame(scene, tracks, local_idx, side, entity, target_specs, limits,
                      hand_geoms, static_geoms, dof_indices, *, worktop_clearance_m,
                      target_gap_m=-0.0008, max_iters=35, ref_wrist=None, ref_q=None,
                      prev_wrist=None, prev_q=None):
    """Levenberg-Marquardt single-frame IK delegating directly to library.hand_ik_solver.solve_hand_frame_lm."""
    from library.hand_ik_solver import solve_hand_frame_lm

    wrists, q = tracks[0][side]
    free_joint, q_adrs = scene.hands[side]
    entity_geoms_list = [int(g) for g in scene.by_entity[entity]]
    other_free_geoms = {
        int(g)
        for name in getattr(scene, 'object_joints', {})
        if name != entity
        for g in scene.by_entity.get(name, ())
    }
    region_geom_info = {
        region: scene.regions[side, region]
        for (h_side, region) in scene.regions
        if h_side == side
    }
    adj_limit = float(
        (getattr(scene, 'document', None) or {}).get('initial_calibration', {}).get('adjacent_hand_penetration_limit_m', 0.0035)
    )
    scene.pose(local_idx, tracks)
    obj_pose = _entity_pose_at(scene, entity, tracks, local_idx)

    def _pose_cb(w_mat, q_vec):
        wrists[local_idx] = w_mat
        q[local_idx] = q_vec
        scene.pose(local_idx, tracks)

    res = solve_hand_frame_lm(
        scene.model,
        scene.data,
        free_joint_id=free_joint,
        q_adrs=q_adrs,
        dof_indices=dof_indices,
        limits=limits,
        init_wrist=wrists[local_idx],
        init_q=q[local_idx],
        entity_pose=obj_pose,
        entity_geoms=entity_geoms_list,
        other_free_geoms=other_free_geoms,
        static_geoms=static_geoms,
        hand_geoms=hand_geoms,
        region_geom_info=region_geom_info,
        rubbing_body_pairs=scene.rubbing,
        target_specs=target_specs,
        entity_vertices=scene.products['semantic_vertices'].get(entity),
        worktop_clearance_m=worktop_clearance_m,
        target_gap_m=target_gap_m,
        max_iters=max_iters,
        lock_wrist=False,
        ref_wrist=ref_wrist,
        ref_q=ref_q,
        prev_wrist=prev_wrist,
        prev_q=prev_q,
        adj_limit=adj_limit,
        pose_callback=_pose_cb,
        entity_name=entity,
    )
    wrists[local_idx] = res['wrist_pose']
    q[local_idx] = res['q_command']
    return res


def propose_hand_pose(scene, request):
    """Video-faithful multi-target hand IK emitting compact hand_smooth + object_local wrist_offsets + sparse finger_offsets."""
    from scene_adapter.adapter import position_control_limits
    from .trajectory_edits import pose_smooth as apply_pose_smooth, smooth_joint_track

    side, entity, targets = request['hand'], request['entity'], request['targets']
    require(side in scene.hands and entity in scene.by_entity,
            'Select a participating hand and a known entity (free or static)')
    require(isinstance(targets, list) and len(targets) >= 1,
            'Specify at least one hand target specification')
    worktop_clearance_m = float(request.get('worktop_clearance_m', 0.004))
    require(np.isfinite(worktop_clearance_m) and worktop_clearance_m >= 0.,
            'worktop_clearance_m must be finite and nonnegative')
    target_gap_m = float(request.get('target_gap_m', -0.0008))
    require(np.isfinite(target_gap_m) and -0.004 <= target_gap_m <= 0.005,
            'target_gap_m must lie in [-0.004, 0.005]')

    used_regions = set()
    for spec in targets:
        regions = spec.get('regions')
        require(isinstance(regions, list) and len(regions) >= 1, 'Each target must list at least one finger region')
        for region in regions:
            require(region not in used_regions and (side, region) in scene.regions,
                    f'Regions must be distinct configured hand regions: {region!r}')
            pads = scene.regions[side, region]['primary_geom_ids' if region == 'palm' else 'pad_geom_ids']
            require(bool(pads), f'Region {region!r} has no native pad collision surface')
            used_regions.add(region)
        has_pt = spec.get('target_point_local_m') is not None
        has_box = spec.get('local_box_m') is not None
        require(has_pt or has_box, 'Each target must provide target_point_local_m or local_box_m')
        if has_pt:
            pt = np.asarray(spec['target_point_local_m'], dtype=float)
            require(pt.shape == (3,) and np.isfinite(pt).all(), 'target_point_local_m must be a finite 3-vector')
        if has_box:
            box = np.asarray(spec['local_box_m'], dtype=float)
            require(box.shape == (3, 2) and np.isfinite(box).all() and (box[:, 1] > box[:, 0]).all(),
                    'local_box_m must be a finite nonempty 3x2 box')
        if spec.get('target_normal_local') is not None:
            vec = np.asarray(spec['target_normal_local'], dtype=float)
            require(vec.shape == (3,) and np.isfinite(vec).all() and np.linalg.norm(vec) > 0.,
                    'target_normal_local must be a finite nonzero 3-vector')

    indices = _interval(scene, request)
    ids = scene.products['frames'][indices]
    hand = scene.products['hands'][side]
    record = scene.records[side]
    names = hand['joint_names']
    limits = position_control_limits(scene.model, names,
                                     [record['actuator_names'][record['joint_names'].index(name)] for name in names])
    free_joint, _ = scene.hands[side]
    root_vadr = int(scene.model.jnt_dofadr[free_joint])
    joint_vadrs = np.array([int(scene.model.jnt_dofadr[scene.model.joint(n).id]) for n in names], dtype=int)
    dof_indices = np.concatenate((np.arange(root_vadr, root_vadr + 6), joint_vadrs))
    hand_geoms = scene.by_entity['hand_' + side]
    static_geoms = [g for name in scene.static if name != entity for g in scene.by_entity.get(name, ())]

    # 1. Build a clean video-faithful smoothed baseline via the exact same hand_smooth operator we emit.
    use_smooth = len(indices) >= 3
    smooth_sigma = 2.0
    smooth_blend = max(6, min(10, _blend_frames(scene)))
    all_frames = scene.products['frames']
    orig_w = hand['wrist'].copy() if 'wrist' in hand else scene.sample(scene.clock)[0][side][0].copy()
    orig_q = hand['q'].copy() if 'q' in hand else scene.sample(scene.clock)[0][side][1].copy()
    full_w_base, full_q_base = orig_w.copy(), orig_q.copy()
    if use_smooth:
        lim_doc = scene.document.get('robots_by_hand', {}).get(side, {}).get('limits', {})
        vel_lim = np.array([float(lim_doc.get('velocity_rad_s', {}).get(n, np.inf)) for n in names], dtype=float)
        acc_lim = np.array([float(lim_doc.get('acceleration_rad_s2', {}).get(n, np.inf)) for n in names], dtype=float)
        policy = scene.document.get('reference_refinement', {})
        w_vel_lim = float(policy.get('max_wrist_speed_m_s', 1.5))
        w_acc_lim = float(policy.get('max_wrist_acceleration_m_s2', 35.0))
        w_ang_vel_lim = float(policy.get('max_wrist_angular_speed_rad_s', 4.0))
        w_ang_acc_lim = float(policy.get('max_wrist_angular_acceleration_rad_s2', 100.0))
        dt_win = np.diff(scene.clock[indices])
        for cand_sigma in (2.0, 2.5, 3.0, 4.0):
            tw, tq = orig_w.copy(), orig_q.copy()
            s_edit = dict(start_frame=int(ids[0]), end_frame=int(ids[-1]),
                          sigma_frames=cand_sigma, blend_frames=smooth_blend)
            apply_pose_smooth(tw, all_frames, s_edit)
            smooth_joint_track(tq, all_frames, s_edit)
            smooth_sigma = cand_sigma
            full_w_base, full_q_base = tw, tq
            if len(dt_win) >= 2 and np.all(dt_win > 0.):
                jv = np.diff(tq[indices], axis=0) / dt_win[:, None]
                dt_mid = (0.5 * (dt_win[1:] + dt_win[:-1]))[:, None]
                ja = np.diff(jv, axis=0) / dt_mid
                wv_vec = np.diff(tw[indices, :3, 3], axis=0) / dt_win[:, None]
                wv = np.linalg.norm(wv_vec, axis=1)
                wa = np.linalg.norm(np.diff(wv_vec, axis=0) / dt_mid, axis=1)
                ori = Rotation.from_matrix(tw[indices, :3, :3])
                ang_v_vec = (ori[1:] * ori[:-1].inv()).as_rotvec() / dt_win[:, None]
                ang_v = np.linalg.norm(ang_v_vec, axis=1)
                ang_a = np.linalg.norm(np.diff(ang_v_vec, axis=0) / dt_mid, axis=1)
                if (not np.any(np.abs(jv) > 0.85 * vel_lim[None, :])
                        and not np.any(np.abs(ja) > 0.85 * acc_lim[None, :])
                        and float(wv.max(initial=0.)) <= 0.85 * w_vel_lim
                        and float(wa.max(initial=0.)) <= 0.85 * w_acc_lim
                        and float(ang_v.max(initial=0.)) <= 0.85 * w_ang_vel_lim
                        and float(ang_a.max(initial=0.)) <= 0.85 * w_ang_acc_lim):
                    break

    tracks = scene.sample(scene.clock[indices])
    wrists, q = tracks[0][side]
    wrist_base = full_w_base[indices].copy()
    q_base = np.clip(full_q_base[indices].copy(), limits[:, 0], limits[:, 1])
    wrists[:] = wrist_base
    q[:] = q_base

    obj_poses = np.empty((len(indices), 4, 4), dtype=float)
    for local in range(len(indices)):
        scene.pose(local, tracks)
        obj_poses[local] = _entity_pose_at(scene, entity, tracks, local)

    # 2. Solve every 2 frames with object-local warm start and temporal-continuity anchor (prevents frame-to-frame branch jumps).
    solved_nodes = sorted(set([*range(0, len(indices), 2), len(indices) - 1]))
    prev_node = None
    for node in solved_nodes:
        carried_w = None
        carried_q = None
        if prev_node is not None:
            T_rel_prev = np.linalg.solve(obj_poses[prev_node], wrists[prev_node])
            carried_w = obj_poses[node] @ T_rel_prev
            carried_q = np.clip(q[prev_node] + (q_base[node] - q_base[prev_node]), limits[:, 0], limits[:, 1])
            wrists[node] = carried_w.copy()
            q[node] = carried_q.copy()
            iters = 35
        else:
            iters = 55
        _solve_hand_frame(scene, tracks, node, side, entity, targets, limits,
                          hand_geoms, static_geoms, dof_indices,
                          worktop_clearance_m=worktop_clearance_m, target_gap_m=target_gap_m,
                          max_iters=iters, ref_wrist=wrist_base[node], ref_q=q_base[node],
                          prev_wrist=carried_w, prev_q=carried_q)
        prev_node = node

    def _interpolate_from_nodes(nodes):
        if len(nodes) == len(indices):
            return
        t_all = scene.clock[indices]
        t_nodes = t_all[nodes]
        rel_nodes = np.array([np.linalg.solve(obj_poses[k], wrists[k]) for k in nodes])
        p_rel_nodes = rel_nodes[:, :3, 3]
        R_rel_0 = rel_nodes[0, :3, :3]
        r_rel_nodes = np.empty((len(nodes), 3), dtype=float)
        r_rel_nodes[0] = 0.0
        for idx_n in range(1, len(nodes)):
            rv = Rotation.from_matrix(rel_nodes[idx_n, :3, :3] @ R_rel_0.T).as_rotvec()
            prev_rv = r_rel_nodes[idx_n - 1]
            ang = float(np.linalg.norm(rv))
            if ang > 1e-9:
                alt = rv * ((ang - 2.0 * np.pi) / ang)
                if np.linalg.norm(alt - prev_rv) < np.linalg.norm(rv - prev_rv):
                    rv = alt
            r_rel_nodes[idx_n] = rv
        p_rel_all = PchipInterpolator(t_nodes, p_rel_nodes)(t_all)
        r_rel_all = PchipInterpolator(t_nodes, r_rel_nodes)(t_all)
        q_all = PchipInterpolator(t_nodes, q[nodes])(t_all)
        R_rel_all = Rotation.from_rotvec(r_rel_all).as_matrix() @ R_rel_0
        for local_i in range(len(indices)):
            T_rel = np.eye(4, dtype=float)
            T_rel[:3, :3] = R_rel_all[local_i]
            T_rel[:3, 3] = p_rel_all[local_i]
            wrists[local_i] = obj_poses[local_i] @ T_rel
        q[:] = np.clip(q_all, limits[:, 0], limits[:, 1])

    _interpolate_from_nodes(solved_nodes)

    hand_geom_set_local = set(int(g) for g in hand_geoms)
    obj_geom_set_local = set(int(g) for g in scene.by_entity[entity]) | {
        int(g)
        for name in getattr(scene, 'object_joints', {})
        if name != entity
        for g in scene.by_entity.get(name, ())
    }

    cal_local = (getattr(scene, 'document', None) or {}).get('initial_calibration', {})
    strict_self_limit = float(cal_local.get('penetration_tolerance_m', 0.0015))
    adj_self_limit = float(cal_local.get('adjacent_hand_penetration_limit_m', 0.0035))

    def _measure_frame_defects(local_i):
        scene.pose(local_i, tracks)
        min_st = np.inf
        if static_geoms:
            for g in hand_geoms:
                dist, _, _ = _geom_static_witness(
                    scene.model, scene.data, g, static_geoms, cutoff_m=max(worktop_clearance_m + 0.01, 0.02))
                min_st = min(min_st, dist)
        max_obj_p = 0.0
        max_self_excess = 0.0
        for contact in scene.data.contact[:scene.data.ncon]:
            dist = float(contact.dist)
            if dist >= 0.0:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            in1, in2 = g1 in hand_geom_set_local, g2 in hand_geom_set_local
            if in1 and in2:
                bpair = tuple(sorted((int(scene.model.geom_bodyid[g1]), int(scene.model.geom_bodyid[g2]))))
                self_lim = adj_self_limit if bpair in scene.rubbing else strict_self_limit
                max_self_excess = max(max_self_excess, max(0.0, -dist - self_lim))
            elif (in1 and g2 in obj_geom_set_local) or (in2 and g1 in obj_geom_set_local):
                max_obj_p = max(max_obj_p, -dist)
        return min_st, max_obj_p, max_self_excess

    # Refill interpolated intermediate frames whenever static clearance, object penetration (>5 mm), or self-collision excess (>0) exceeds bounds.
    refill_clear = (worktop_clearance_m + 0.0015) if worktop_clearance_m > 0. else 0.0
    solved_set = set(solved_nodes)
    for _ in range(6):
        worst_idx, worst_excess = None, 0.0
        for local in range(len(indices)):
            if local in solved_set:
                continue
            min_st, max_obj_p, max_self_excess = _measure_frame_defects(local)
            st_def = max(0.0, refill_clear - min_st) if (static_geoms and np.isfinite(min_st)) else 0.0
            obj_def = max(0.0, max_obj_p - 0.005)
            self_def = max_self_excess
            excess = max(st_def, obj_def, self_def)
            if excess > worst_excess:
                worst_excess, worst_idx = excess, local
        if worst_idx is None or worst_excess <= 1e-4:
            break
        solved_set.add(worst_idx)
        solved_nodes = sorted(solved_set)
        _solve_hand_frame(scene, tracks, worst_idx, side, entity, targets, limits,
                          hand_geoms, static_geoms, dof_indices,
                          worktop_clearance_m=worktop_clearance_m, target_gap_m=target_gap_m,
                          max_iters=30, ref_wrist=wrist_base[worst_idx], ref_q=q_base[worst_idx])
        _interpolate_from_nodes(solved_nodes)

    # 3. Express compact offsets relative to the smoothed baseline (in object_local frame ONLY for tracked free entities).
    fit_oids = set(map(str, scene.products.get('fit', {}).get('object_ids', [])))
    ent_meta = scene.document.get('entities', {}).get(entity)
    use_obj_local = bool(
        isinstance(ent_meta, dict)
        and ent_meta.get('kind') == 'free'
        and str(ent_meta.get('asset_id')) in fit_oids
    )

    d_world = wrists[:, :3, 3] - wrist_base[:, :3, 3]
    r_world = Rotation.from_matrix(
        wrists[:, :3, :3] @ wrist_base[:, :3, :3].transpose(0, 2, 1)
    ).as_rotvec()
    if use_obj_local:
        obj_R = obj_poses[:, :3, :3]
        translations = np.einsum('nji,nj->ni', obj_R, d_world)
        rotations = np.einsum('nji,nj->ni', obj_R, r_world)
    else:
        translations = d_world
        rotations = r_world
    dq = q - q_base
    if len(indices) >= 3:
        cand_t = _smooth_series(translations, passes=1)
        cand_r = _smooth_series(rotations, passes=1)
        cand_dq = _smooth_series(dq, passes=1)
        keep_smooth = True
        saved_w, saved_q = wrists.copy(), q.copy()
        pre_min_st, pre_max_obj, pre_max_self_excess = np.inf, 0.0, 0.0
        for local in range(len(indices)):
            mst, mobj, mself_ex = _measure_frame_defects(local)
            pre_min_st = min(pre_min_st, mst)
            pre_max_obj = max(pre_max_obj, mobj)
            pre_max_self_excess = max(pre_max_self_excess, mself_ex)
        if use_obj_local:
            cand_dw = np.einsum('nij,nj->ni', obj_poses[:, :3, :3], cand_t)
            cand_rw = np.einsum('nij,nj->ni', obj_poses[:, :3, :3], cand_r)
        else:
            cand_dw, cand_rw = cand_t, cand_r
        wrists[:, :3, 3] = wrist_base[:, :3, 3] + cand_dw
        wrists[:, :3, :3] = Rotation.from_rotvec(cand_rw).as_matrix() @ wrist_base[:, :3, :3]
        q[:] = np.clip(q_base + cand_dq, limits[:, 0], limits[:, 1])
        static_floor = (min(pre_min_st, worktop_clearance_m) - 5e-4) if np.isfinite(pre_min_st) else (worktop_clearance_m - 5e-4)
        obj_ceil = max(0.005, pre_max_obj + 5e-4)
        self_excess_ceil = pre_max_self_excess + 2e-4
        for local in range(len(indices)):
            mst, mobj, mself_ex = _measure_frame_defects(local)
            if static_geoms and np.isfinite(mst):
                if (worktop_clearance_m > 0.0 and mst < static_floor) or (pre_min_st >= 0.0 and mst < -1e-5):
                    keep_smooth = False
                    break
            if mobj > obj_ceil or mself_ex > self_excess_ceil:
                keep_smooth = False
                break
        wrists[:], q[:] = saved_w, saved_q
        if keep_smooth:
            translations, rotations, dq = cand_t, cand_r, cand_dq

    edited = np.flatnonzero(np.any(np.abs(dq) > 1e-2, axis=0))

    # Fixed fine white-box PCHIP tolerances (no 4.8 KB degradation ladder; full ops persist server-side by candidate_ref).
    def build_ops(width):
        ops = []
        if use_smooth:
            ops.append(dict(
                op='hand_smooth',
                replace_overlapping=True,
                start_frame=int(ids[0]),
                end_frame=int(ids[-1]),
                sigma_frames=round(float(smooth_sigma), 2),
                blend_frames=int(smooth_blend),
            ))
        if np.any(np.abs(translations) > 1e-4) or np.any(np.abs(rotations) > 1e-3):
            ops.append(dict(
                op='wrist_offsets', replace_overlapping=True,
                **_pose_edit(
                    scene, indices, translations, rotations, blend_frames=int(width),
                    frame='object_local' if use_obj_local else 'world',
                    relative_to_entity=entity if use_obj_local else None,
                    round_digits=4,
                    trans_tol=SPARSE_TRANSLATION_TOL_M,
                    rot_tol=SPARSE_ROTATION_TOL_RAD,
                ),
            ))
        if len(edited):
            keys = _sparse_indices(scene.clock[indices], dq[:, edited], SPARSE_JOINT_TOL_RAD)
            ops.append(dict(
                op='finger_offsets',
                replace_overlapping=True,
                joints=[names[i] for i in edited],
                start_frame=int(ids[0]),
                end_frame=int(ids[-1]),
                edge='zero',
                blend_frames=int(width),
                knots=[dict(frame=int(ids[i]), delta_rad=[round(float(v), 4) for v in dq[i, edited]]) for i in keys],
            ))
        return ops

    base_blend = max(8, _blend_frames(scene))
    candidate_blends = sorted(set([base_blend, 8, 12, 16]))
    chosen_blend, operations, replay = _select_best_hand_blend(
        scene, side, indices, build_ops, candidate_blends, hand_geoms, static_geoms,
        target_entity=entity, used_regions=used_regions, worktop_clearance_m=worktop_clearance_m,
    )

    min_static_overall = replay['min_static_clearance_m']
    zero_wt = bool(not static_geoms or (min_static_overall is not None and min_static_overall >= -1e-5))
    wt_margin = bool(not static_geoms or (min_static_overall is not None and min_static_overall >= worktop_clearance_m - 1e-5))
    evidence = dict(
        hand=side,
        frames=[int(ids[0]), int(ids[-1])],
        source_rows=replay['source_rows'],
        blend_frames=int(chosen_blend),
        smooth_sigma_frames=round(float(smooth_sigma), 2) if use_smooth else 0.0,
        wrist_offset_frame='object_local' if use_obj_local else 'world',
        target_gap_m=float(target_gap_m),
        worktop_clearance_m=float(worktop_clearance_m),
        peak_wrist_translation_m=float(np.linalg.norm(d_world, axis=-1).max()),
        peak_wrist_rotation_rad=float(np.linalg.norm(r_world, axis=-1).max()),
        min_static_clearance_m=min_static_overall,
        zero_worktop_penetration=zero_wt,
        worktop_margin_met=wt_margin,
        worktop_cleared=zero_wt,
        repaired_max_penetration_m=replay['repaired_max_penetration_m'],
        max_self_penetration_m=replay['max_self_penetration_m'],
        max_object_penetration_m=replay['max_object_penetration_m'],
        top3_object_penetrations=replay['top3_object_penetrations'],
        joint_position_failures=replay['joint_position_failures'],
        clamped_joint_count=replay['clamped_joint_count'],
        window_eval=replay['window_eval'],
        base_core_penetrations=replay.get('base_core_penetrations', []),
        core_penetrations=replay.get('core_penetrations', []),
        base_core_kinematics_failures=replay.get('base_core_kinematics_failures', []),
        base_core_joint_position_failures=replay.get('base_core_joint_position_failures', []),
        edited_joint_count=int(len(edited)),
    )
    if replay['win_kin'] is not None:
        hkin = replay['win_kin']['hands'][side]
        evidence.update(
            kinematics_passed=bool(replay['window_kinematics_passed']),
            window_kinematics_passed=bool(replay['window_kinematics_passed']),
            full_track_kinematics_passed=bool(replay['full_kin']['passed']) if replay['full_kin'] is not None else None,
            max_joint_velocity_ratio=float(hkin['max_joint_velocity_ratio']),
            max_joint_acceleration_ratio=float(hkin['max_joint_acceleration_ratio']),
            max_wrist_speed_m_s=float(hkin['max_wrist_speed_m_s']),
            max_wrist_acceleration_m_s2=float(hkin['max_wrist_acceleration_m_s2']),
        )
    return [('hand_edits', side, operations)], evidence


def _separate_frame_self_collision(scene, tracks, local_idx, side, q_anchor, limits, hand_geoms, joint_vadrs,
                                   *, min_clearance_m=0.002):
    """Minimally nudge fingers from q_anchor when non-adjacent fingers are <2 mm or adjacent rubbing exceeds its limit."""
    import mujoco
    from library.coupling_modes import ordered_geom_distance

    model, data = scene.model, scene.data
    _, q = tracks[0][side]
    hand_geom_set = set(hand_geoms)
    n_j = len(joint_vadrs)
    if n_j == 0:
        return
    adj_limit = float((getattr(scene, 'document', None) or {}).get('initial_calibration', {}).get('adjacent_hand_penetration_limit_m', 0.0035))
    adj_trigger = -(adj_limit - 0.0005)
    adj_target = -(adj_limit - 0.0010)
    # Precompute non-adjacent geom pairs on this hand (keep rubbing pairs out of far-field scans so legal contact is untouched).
    candidate_pairs = []
    for i_a in range(len(hand_geoms)):
        ga = int(hand_geoms[i_a])
        ba = int(model.geom_bodyid[ga])
        for i_b in range(i_a + 1, len(hand_geoms)):
            gb = int(hand_geoms[i_b])
            bb = int(model.geom_bodyid[gb])
            if (ba == bb
                    or int(model.body_parentid[ba]) == bb
                    or int(model.body_parentid[bb]) == ba
                    or tuple(sorted((ba, bb))) in scene.rubbing):
                continue
            candidate_pairs.append((ga, gb))

    witness = np.empty(6)
    for _ in range(25):
        scene.pose(local_idx, tracks)
        rows_J, rows_r = [], []
        seen_pairs = set()
        # 1. Check active penetrating contacts first (including adjacent rubbing pairs that violate adj_trigger).
        for contact in data.contact[:data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 not in hand_geom_set or g2 not in hand_geom_set:
                continue
            ba, bb = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if (ba == bb
                    or int(model.body_parentid[ba]) == bb
                    or int(model.body_parentid[bb]) == ba):
                continue
            bpair = tuple(sorted((ba, bb)))
            dist = float(contact.dist)
            if bpair in scene.rubbing:
                if dist >= adj_trigger:
                    continue
                target_dist = adj_target
            else:
                if dist >= min_clearance_m:
                    continue
                target_dist = min_clearance_m
            seen_pairs.add(tuple(sorted((g1, g2))))
            normal = np.asarray(contact.frame[:3], dtype=float)
            jac1, jac2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jac1, None, contact.pos, ba)
            mujoco.mj_jac(model, data, jac2, None, contact.pos, bb)
            rows_J.append((3.0 * (normal @ (jac2[:, joint_vadrs] - jac1[:, joint_vadrs])))[None, :])
            rows_r.append(np.array([3.0 * (target_dist - dist)]))
        # 2. Check close non-adjacent pairs (< 2 mm) via ordered_geom_distance.
        for ga, gb in candidate_pairs:
            key = (ga, gb) if ga < gb else (gb, ga)
            if key in seen_pairs:
                continue
            r_sum = float(model.geom_rbound[ga] + model.geom_rbound[gb] + min_clearance_m)
            if float(np.linalg.norm(data.geom_xpos[gb] - data.geom_xpos[ga])) > r_sum:
                continue
            dist = ordered_geom_distance(model, data, ga, gb, min_clearance_m, witness)
            if not np.isfinite(dist) or dist >= min_clearance_m:
                continue
            diff = (witness[3:] - witness[:3]) if dist >= 0. else (witness[:3] - witness[3:])
            ln = float(np.linalg.norm(diff))
            if ln <= 1e-9:
                cvec = data.geom_xpos[gb] - data.geom_xpos[ga]
                ln = float(np.linalg.norm(cvec))
                if ln <= 1e-9:
                    continue
                normal = cvec / ln
                mid = 0.5 * (data.geom_xpos[ga] + data.geom_xpos[gb])
            else:
                normal = diff / ln
                mid = 0.5 * (witness[:3] + witness[3:])
            jac1, jac2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jac1, None, mid, int(model.geom_bodyid[ga]))
            mujoco.mj_jac(model, data, jac2, None, mid, int(model.geom_bodyid[gb]))
            rows_J.append((3.0 * (normal @ (jac2[:, joint_vadrs] - jac1[:, joint_vadrs])))[None, :])
            rows_r.append(np.array([3.0 * (min_clearance_m - dist)]))

        if not rows_J:
            break
        J_pen = np.vstack(rows_J)
        if float(np.linalg.norm(J_pen)) < 1e-6:
            # Break exact kinematic symmetry deadlocks (e.g. parallel hinges colliding along their axis).
            nudge = np.array([0.15 if i % 2 == 0 else -0.15 for i in range(n_j)])
            q[local_idx] = np.clip(q[local_idx] + nudge, limits[:, 0], limits[:, 1])
            continue
        # Light anchor regularization toward the video posture q_anchor keeps non-colliding DOFs untouched
        # while allowing colliding fingers to cleanly reach min_clearance_m.
        rows_J.append(0.02 * np.eye(n_j))
        rows_r.append(-0.02 * (q[local_idx] - q_anchor))
        J = np.vstack(rows_J)
        r = np.concatenate(rows_r)
        dq = np.linalg.solve(J.T @ J + 1e-4 * np.eye(n_j), J.T @ r)
        dq = np.clip(dq, -0.22, 0.22)
        q[local_idx] = np.clip(q[local_idx] + dq, limits[:, 0], limits[:, 1])
        if float(np.linalg.norm(dq)) < 1e-5:
            break


def propose_idle_hand(scene, request):
    """Preserve natural video hand posture & above-table glide; fix ONLY real self-collisions (<2 mm) and low-worktop/object scrapes."""
    from scene_adapter.adapter import position_control_limits
    from .trajectory_edits import pose_smooth as apply_pose_smooth, smooth_joint_track

    side = request['hand']
    require(side in scene.hands, 'Select a participating hand')
    worktop_clearance_m = float(request.get('worktop_clearance_m', 0.005))
    object_clearance_m = float(request.get('object_clearance_m', 0.005))
    require(np.isfinite(worktop_clearance_m) and worktop_clearance_m >= 0.
            and np.isfinite(object_clearance_m) and object_clearance_m >= 0.,
            'Clearance values must be finite and nonnegative')
    explicit_blend = request.get('blend_frames')
    if explicit_blend is not None:
        require(type(explicit_blend) is int and explicit_blend >= 0, 'blend_frames must be a nonnegative integer')

    indices = _interval(scene, request)
    ids = scene.products['frames'][indices]
    all_frames = scene.products['frames']
    hand = scene.products['hands'][side]
    record = scene.records[side]
    names = hand['joint_names']
    limits = position_control_limits(scene.model, names,
                                     [record['actuator_names'][record['joint_names'].index(name)] for name in names])
    joint_vadrs = np.array([int(scene.model.jnt_dofadr[scene.model.joint(n).id]) for n in names], dtype=int)
    hand_geoms = scene.by_entity['hand_' + side]
    static_geoms = [g for name in scene.static for g in scene.by_entity.get(name, ())]
    object_geoms = [g for name in scene.object_joints for g in scene.by_entity.get(name, ())]

    boundary_cap = _idle_boundary_blend_cap(scene, side, int(ids[0]), int(ids[-1])) if explicit_blend is None else None
    if explicit_blend is not None:
        candidate_blends = [explicit_blend]
    elif boundary_cap is not None:
        candidate_blends = sorted({w for w in (1, 2, 3, 4, 6, 8, 12, 16, boundary_cap) if 1 <= w <= boundary_cap})
        if not candidate_blends:
            candidate_blends = [max(1, int(boundary_cap))]
    else:
        base_blend = max(8, _blend_frames(scene))
        candidate_blends = sorted(set([base_blend, 8, 12, 16]))

    # 1. Preserve original video posture; emit a compact hand_smooth op ONLY when raw monocular jitter exceeds limits.
    lim_doc = scene.document.get('robots_by_hand', {}).get(side, {}).get('limits', {})
    vel_lim = np.array([float(lim_doc.get('velocity_rad_s', {}).get(n, np.inf)) for n in names], dtype=float)
    acc_lim = np.array([float(lim_doc.get('acceleration_rad_s2', {}).get(n, np.inf)) for n in names], dtype=float)
    policy = scene.document.get('reference_refinement', {})
    w_vel_lim = float(policy.get('max_wrist_speed_m_s', 1.5))
    w_acc_lim = float(policy.get('max_wrist_acceleration_m_s2', 35.0))
    w_ang_vel_lim = float(policy.get('max_wrist_angular_speed_rad_s', 4.0))
    w_ang_acc_lim = float(policy.get('max_wrist_angular_acceleration_rad_s2', 100.0))
    dt_win = np.diff(scene.clock[indices]) if len(indices) >= 2 else np.zeros(0, dtype=float)

    def _exceeds_kinematics(w_arr, q_arr, factor):
        if len(dt_win) < 1 or not np.all(dt_win > 0.):
            return False
        vel = np.diff(q_arr, axis=0) / dt_win[:, None]
        if np.any(np.abs(vel) > factor * vel_lim[None, :]):
            return True
        wv_vec = np.diff(w_arr[:, :3, 3], axis=0) / dt_win[:, None]
        if float(np.linalg.norm(wv_vec, axis=1).max(initial=0.)) > factor * w_vel_lim:
            return True
        ori = Rotation.from_matrix(w_arr[:, :3, :3])
        ang_v_vec = (ori[1:] * ori[:-1].inv()).as_rotvec() / dt_win[:, None]
        if float(np.linalg.norm(ang_v_vec, axis=1).max(initial=0.)) > factor * w_ang_vel_lim:
            return True
        if len(dt_win) >= 2:
            dt_mid = (0.5 * (dt_win[1:] + dt_win[:-1]))[:, None]
            acc = np.diff(vel, axis=0) / dt_mid
            if np.any(np.abs(acc) > factor * acc_lim[None, :]):
                return True
            wa = np.linalg.norm(np.diff(wv_vec, axis=0) / dt_mid, axis=1)
            if float(wa.max(initial=0.)) > factor * w_acc_lim:
                return True
            ang_a = np.linalg.norm(np.diff(ang_v_vec, axis=0) / dt_mid, axis=1)
            if float(ang_a.max(initial=0.)) > factor * w_ang_acc_lim:
                return True
        return False

    orig_full_w = hand['wrist'].copy() if 'wrist' in hand else scene.sample(scene.clock)[0][side][0].copy()
    orig_full_q = hand['q'].copy() if 'q' in hand else scene.sample(scene.clock)[0][side][1].copy()
    full_w_base, full_q_base = orig_full_w.copy(), orig_full_q.copy()
    use_smooth = False
    smooth_sigma = 0.0
    smooth_blend = min(candidate_blends[-1], 6)
    if len(indices) >= 3 and _exceeds_kinematics(orig_full_w[indices], orig_full_q[indices], 0.90):
        use_smooth = True
        for cand_sigma in (2.0, 2.5, 3.0, 4.0):
            tw, tq = orig_full_w.copy(), orig_full_q.copy()
            s_edit = dict(start_frame=int(ids[0]), end_frame=int(ids[-1]),
                          sigma_frames=cand_sigma, blend_frames=int(smooth_blend))
            apply_pose_smooth(tw, all_frames, s_edit)
            smooth_joint_track(tq, all_frames, s_edit)
            smooth_sigma = cand_sigma
            full_w_base, full_q_base = tw, tq
            if not _exceeds_kinematics(tw[indices], tq[indices], 0.85):
                break

    tracks = scene.sample(scene.clock[indices])
    wrists, q = tracks[0][side]
    wrist_base = full_w_base[indices].copy()
    q_base = np.clip(full_q_base[indices].copy(), limits[:, 0], limits[:, 1])
    wrists[:] = wrist_base
    q[:] = q_base

    # 2. Minimally separate ONLY frames where non-adjacent fingers are closer than 2.0 mm.
    for local in range(len(indices)):
        _separate_frame_self_collision(
            scene, tracks, local, side, q_base[local], limits, hand_geoms, joint_vadrs, min_clearance_m=0.002)
    # Smooth separated joint deltas gently if multi-frame self-collision resolution left a sharp kink.
    if len(indices) >= 3 and np.any(np.abs(q - q_base) > 5e-3) and _exceeds_kinematics(wrists, q, 0.85):
        for _ in range(4):
            if not _exceeds_kinematics(wrists, q, 0.85):
                break
            q[:] = np.clip(_smooth_series(q, passes=2), limits[:, 0], limits[:, 1])
            for local in range(len(indices)):
                _separate_frame_self_collision(
                    scene, tracks, local, side, q[local], limits, hand_geoms, joint_vadrs, min_clearance_m=0.002)

    # 3. Lift ONLY frames that dip below worktop_clearance_m or scrape free objects; leave safe gliding frames untouched.
    #    Include SPARSE_TRANSLATION_TOL_M headroom so sparse knot thinning never dips back under the requested clearance.
    internal_static = worktop_clearance_m + SPARSE_TRANSLATION_TOL_M + 0.0005
    internal_object = object_clearance_m + SPARSE_TRANSLATION_TOL_M + 0.0005
    for local in range(len(indices)):
        for _ in range(8):
            scene.pose(local, tracks)
            shift = np.zeros(3)
            if static_geoms:
                worst_d, worst_n = np.inf, None
                for g in hand_geoms:
                    dist, normal, _ = _geom_static_witness(scene.model, scene.data, g, static_geoms,
                                                           cutoff_m=max(internal_static + 0.03, 0.05))
                    if normal is not None and dist < worst_d:
                        worst_d, worst_n = dist, normal
                if worst_n is not None and worst_d < internal_static:
                    shift += (internal_static - worst_d) * worst_n
            if object_geoms and object_clearance_m > 0.:
                contacts, queries = scene.collision_witnesses(), {}
                witness = scene.pair_gap(hand_geoms, object_geoms, contacts, queries)
                if witness is not None and witness['min_signed_distance_m'] < internal_object:
                    push = -np.asarray(witness['normal_a_to_b_world'], dtype=float)
                    if np.linalg.norm(shift) > 0. and np.dot(push, shift) < 0.:
                        u = shift / np.linalg.norm(shift)
                        push = push - np.dot(push, u) * u
                    pnorm = float(np.linalg.norm(push))
                    if pnorm > 1e-6:
                        shift += (internal_object - witness['min_signed_distance_m']) * (push / pnorm)
            if float(np.linalg.norm(shift)) < 1e-5:
                break
            wrists[local, :3, 3] += shift

    # Smooth non-zero lift deltas gently so transitions stay well inside acceleration limits without dipping below clearance.
    translations = wrists[:, :3, 3] - wrist_base[:, :3, 3]
    if len(indices) >= 3 and np.any(np.abs(translations) > 1e-7):
        smoothed = translations.copy()
        for _ in range(2):
            interior = 0.25 * smoothed[:-2] + 0.5 * smoothed[1:-1] + 0.25 * smoothed[2:]
            smoothed[1:-1] = np.maximum(smoothed[1:-1], interior) if np.all(translations[:, 2] >= 0.) else interior
        translations = smoothed
        wrists[:, :3, 3] = wrist_base[:, :3, 3] + translations

    rotations = np.zeros((len(indices), 3), dtype=float)
    dq = q - q_base
    edited = np.flatnonzero(np.any(np.abs(dq) > 5e-3, axis=0))

    def build_ops(width):
        ops = []
        if use_smooth:
            ops.append(dict(
                op='hand_smooth',
                replace_overlapping=True,
                start_frame=int(ids[0]),
                end_frame=int(ids[-1]),
                sigma_frames=round(float(smooth_sigma), 2),
                blend_frames=int(min(width, smooth_blend)),
            ))
        if np.any(np.abs(translations) > 1e-5):
            ops.append(dict(
                op='wrist_offsets', replace_overlapping=True,
                **_pose_edit(scene, indices, translations, rotations, blend_frames=int(width), round_digits=4),
            ))
        if len(edited):
            keys = _sparse_indices(scene.clock[indices], dq[:, edited], SPARSE_JOINT_TOL_RAD)
            ops.append(dict(
                op='finger_offsets',
                replace_overlapping=True,
                joints=[names[i] for i in edited],
                start_frame=int(ids[0]),
                end_frame=int(ids[-1]),
                edge='zero',
                blend_frames=int(width),
                knots=[dict(frame=int(ids[i]), delta_rad=[round(float(v), 3) for v in dq[i, edited]]) for i in keys],
            ))
        return ops

    if len(candidate_blends) == 1 or not build_ops(candidate_blends[0]):
        chosen_blend = candidate_blends[0]
        operations = build_ops(chosen_blend)
        replay = _verify_sparse_hand_operations(
            scene, side, indices, operations, hand_geoms, static_geoms,
            blend_width=chosen_blend, worktop_clearance_m=worktop_clearance_m, compute_base_core=True)
    else:
        chosen_blend, operations, replay = _select_best_hand_blend(
            scene, side, indices, build_ops, candidate_blends, hand_geoms, static_geoms,
            worktop_clearance_m=worktop_clearance_m)

    min_static = replay['min_static_clearance_m']
    max_self_pen = replay['max_self_penetration_m']
    zero_wt = bool(not static_geoms or (min_static is not None and min_static >= -1e-5))
    wt_margin = bool(not static_geoms or (min_static is not None and min_static >= worktop_clearance_m - 1e-5))
    evidence = dict(
        hand=side,
        frames=[int(ids[0]), int(ids[-1])],
        blend_frames=int(chosen_blend),
        worktop_clearance_m=float(worktop_clearance_m),
        peak_wrist_translation_m=float(np.linalg.norm(translations, axis=-1).max()),
        peak_wrist_rotation_rad=0.0,
        min_static_clearance_m=min_static,
        zero_worktop_penetration=zero_wt,
        worktop_margin_met=wt_margin,
        worktop_cleared=zero_wt,
        max_self_penetration_m=float(max_self_pen),
        max_object_penetration_m=replay['max_object_penetration_m'],
        repaired_max_penetration_m=replay['repaired_max_penetration_m'],
        top3_object_penetrations=replay['top3_object_penetrations'],
        joint_position_failures=replay['joint_position_failures'],
        clamped_joint_count=replay['clamped_joint_count'],
        window_eval=replay['window_eval'],
        base_core_penetrations=replay.get('base_core_penetrations', []),
        core_penetrations=replay.get('core_penetrations', []),
        base_core_kinematics_failures=replay.get('base_core_kinematics_failures', []),
        base_core_joint_position_failures=replay.get('base_core_joint_position_failures', []),
        self_collision_free=bool(max_self_pen <= 5e-4),
        edited_joint_count=int(len(edited)),
        video_posture_preserved=True,
    )
    if replay['win_kin'] is not None:
        hkin = replay['win_kin']['hands'][side]
        evidence.update(
            kinematics_passed=bool(replay['window_kinematics_passed']),
            window_kinematics_passed=bool(replay['window_kinematics_passed']),
            full_track_kinematics_passed=bool(replay['full_kin']['passed']) if replay['full_kin'] is not None else None,
            max_joint_velocity_ratio=float(hkin['max_joint_velocity_ratio']),
            max_joint_acceleration_ratio=float(hkin['max_joint_acceleration_ratio']),
            max_wrist_speed_m_s=float(hkin['max_wrist_speed_m_s']),
            max_wrist_acceleration_m_s2=float(hkin['max_wrist_acceleration_m_s2']),
        )
    return [('hand_edits', side, operations)], evidence


def _clean_hand_proposal_products(document, products, state, side, start_frame, end_frame, *, joint_limits=None):
    """Rebuild products on E*(t) with contained/major overlapping ops for `side` stripped, preserving larger windows."""
    from .trajectory_edits import (
        apply_hand_edits,
        clone_pre_edit_hand_row,
        resolve_hand_edit_list,
        strip_overlapping_hand_ops,
    )

    existing_ops = resolve_hand_edit_list(state['spec'].get('hand_edits', {}).get(side, []))
    stripped_ops, removed_count = strip_overlapping_hand_ops(
        existing_ops, start_frame, end_frame, mode='contained_or_major')
    if removed_count == 0:
        return products, 0

    clean_products = dict(
        products,
        hands={
            h: clone_pre_edit_hand_row(row)
            for h, row in products['hands'].items()
        },
    )
    clean_spec = deepcopy(state['spec'])
    clean_spec['hand_edits'][side] = stripped_ops
    apply_hand_edits(clean_spec, document, clean_products, joint_limits=joint_limits)
    return clean_products, removed_count


def propose_support_settle(assembly, request):
    """White-box static support-settling solver for mid-clip / post-release stationary windows."""
    from .inspection import _resolve_phase_support_entities, settle_free_entity_at_frame

    inputs, products, model, _, records, mapping, *_ = assembly
    entity = request.get('entity')
    require(isinstance(entity, str) and entity in mapping and mapping[entity].get('kind') == 'free',
            'propose_support_settle requires a free object entity (not a hand or static body)')
    bounds = request.get('frames')
    require(isinstance(bounds, list) and len(bounds) == 2,
            'propose_support_settle requires frames=[start_frame, end_frame]')
    src_frames = products['frames']
    first_idx = frame_index(src_frames, int(bounds[0]))
    last_idx = frame_index(src_frames, int(bounds[1]))
    require(first_idx <= last_idx, 'propose_support_settle frames must satisfy start_frame <= end_frame')
    start_frame, end_frame = int(src_frames[first_idx]), int(src_frames[last_idx])

    anchor_frame = int(request.get('anchor_frame', start_frame))
    anchor_idx = frame_index(src_frames, anchor_frame)
    blend = int(request.get('blend_frames', 8))
    require(blend >= 0, 'blend_frames must be a nonnegative integer')

    sem_phases = (
        inputs.document.get('authoring_state', {})
        .get('spec', {})
        .get('semantic_spec', {})
        .get('entities', {})
        .get(entity, {})
        .get('phases', ())
    )
    phase_supports = _resolve_phase_support_entities(
        sem_phases, anchor_frame, window_frames=(start_frame, end_frame))

    settled = settle_free_entity_at_frame(
        model, inputs.document, products, mapping, records, entity, anchor_idx,
        support_entities=phase_supports or None,
        max_translation_correction_m=0.08,
        max_rotation_correction_rad=0.35,
    )
    ordering_guidance = (
        f'Edit-ordering rule for object_edits[{entity!r}]: place these stationary pose_holds + pose_offsets '
        f'for [{start_frame}, {end_frame}] FIRST, then place any connecting motion pose_interpolations '
        f'(ending at {start_frame} or starting at {end_frame}) AFTER them so cubic Hermite interpolation '
        'lands smoothly with zero velocity onto the settled support pose.'
    )
    if not settled.get('converged'):
        return [], dict(
            entity=entity,
            frames=[start_frame, end_frame],
            anchor_frame=anchor_frame,
            blend_frames=blend,
            converged=False,
            support_body_names=settled.get('support_body_names', []),
            error=settled.get('error'),
            ordering_guidance=ordering_guidance,
        )

    dt = [round(float(v), 6) for v in settled['translation_m']]
    dr = [round(float(v), 6) for v in settled['rotvec_rad']]
    knots = (
        [dict(frame=start_frame, translation_m=dt, rotvec_rad=dr)]
        if start_frame == end_frame
        else [
            dict(frame=start_frame, translation_m=dt, rotvec_rad=dr),
            dict(frame=end_frame, translation_m=dt, rotvec_rad=dr),
        ]
    )
    operations = [
        dict(
            op='pose_holds',
            start_frame=start_frame,
            end_frame=end_frame,
            anchor_frame=anchor_frame,
            frame='world',
        ),
        dict(
            op='pose_offsets',
            start_frame=start_frame,
            end_frame=end_frame,
            frame='world',
            edge='zero',
            blend_frames=blend,
            knots=knots,
        ),
    ]
    evidence = dict(
        entity=entity,
        frames=[start_frame, end_frame],
        anchor_frame=anchor_frame,
        blend_frames=blend,
        converged=True,
        support_body_names=settled.get('support_body_names', []),
        drop_translation_m=float(settled['drop_translation_m']),
        tilt_rotation_rad=float(settled['tilt_rotation_rad']),
        translation_m=dt,
        rotvec_rad=dr,
        support=settled.get('support'),
        ordering_guidance=ordering_guidance,
    )
    return [('object_edits', entity, operations)], evidence


def propose_kinematic_projection(scene, request):
    """Propose a minimum-deviation pose_kinematic_project op satisfying grasped-object speed/acceleration bounds."""
    from .trajectory_edits import DEFAULT_OBJECT_KINEMATICS_LIMITS, frame_index, pose_kinematic_project

    entity = request['entity']
    require(entity in scene.object_joints, 'propose_kinematic_projection requires a free scene entity')
    frames = np.asarray(scene.products['frames'], dtype=int)
    clock = np.asarray(scene.clock, dtype=float)
    dt = np.diff(clock)
    dt_mid = 0.5 * (dt[1:] + dt[:-1]) if len(dt) >= 2 else np.zeros(0, dtype=float)

    if 'frames' in request and request['frames'] is not None:
        fr = request['frames']
        require(isinstance(fr, (list, tuple)) and len(fr) == 2, 'frames must be [start_frame, end_frame]')
        start_frame, end_frame = int(fr[0]), int(fr[1])
    else:
        sem = (getattr(scene, 'base_semantic_spec', None) or {}).get('entities', {}).get(entity, {})
        grasp_ranges = []
        for phase in (sem.get('phases') or () if isinstance(sem, dict) else ()):
            if not isinstance(phase, dict):
                continue
            if any(isinstance(r, dict) and r.get('role') in ('grasp', 'support', 'bimanual_grasp', 'regrasp') for r in (phase.get('hand_interactions') or ())):
                b = phase.get('source_frames')
                if isinstance(b, (list, tuple)) and len(b) == 2:
                    grasp_ranges.append((int(b[0]), int(b[1])))
        require(grasp_ranges, 'Provide frames:[start_frame, end_frame] or declare a grasp phase in semantic_spec')
        start_frame = min(r[0] for r in grasp_ranges)
        end_frame = max(r[1] for r in grasp_ranges)

    s_i = frame_index(frames, start_frame)
    e_i = frame_index(frames, end_frame)
    require(e_i > s_i, 'propose_kinematic_projection requires start_frame < end_frame')

    channels = request.get('channels', 'both')
    require(channels in ('both', 'translation', 'rotation'),
            'channels must be "both", "translation", or "rotation"')
    safety_margin = float(request.get('safety_margin', 0.95))
    require(np.isfinite(safety_margin) and 0.5 <= safety_margin <= 1.0,
            'safety_margin must lie in [0.5, 1.0]')
    fix_endpoints = bool(request.get('fix_endpoints', True))

    if request.get('characteristic_radius_m') is not None:
        r_char = float(request['characteristic_radius_m'])
    else:
        verts = (scene.products.get('semantic_vertices') or {}).get(entity)
        if verts is not None and len(verts):
            v_arr = np.asarray(verts, dtype=float)
            half_ext = 0.5 * float(np.max(v_arr.max(axis=0) - v_arr.min(axis=0)))
            r_char = float(np.clip(half_ext, 0.02, 0.50))
        else:
            r_char = 0.08
    r_char = round(r_char, 4)

    op = dict(
        op='pose_kinematic_project',
        start_frame=start_frame,
        end_frame=end_frame,
        channels=channels,
        safety_margin=round(safety_margin, 4),
        fix_endpoints=fix_endpoints,
        characteristic_radius_m=r_char,
    )

    base_track = np.asarray(scene.object_tracks[entity], dtype=float).copy()
    sim_track = base_track.copy()
    pose_kinematic_project(sim_track, frames, clock, op)

    s_vel, e_vel = max(0, s_i - 1), min(len(dt), e_i + 1)
    s_acc, e_acc = max(0, s_i - 1), min(len(dt_mid), e_i)
    lim = DEFAULT_OBJECT_KINEMATICS_LIMITS

    def _kine_stats(track):
        p = track[:, :3, 3]
        R = Rotation.from_matrix(track[:, :3, :3])
        lv = np.diff(p, axis=0) / dt[:, None]
        ls = np.linalg.norm(lv, axis=1)
        la = np.linalg.norm(np.diff(lv, axis=0) / dt_mid[:, None], axis=1) if len(dt_mid) else np.zeros(0, dtype=float)
        av = (R[1:] * R[:-1].inv()).as_rotvec() / dt[:, None]
        as_ = np.linalg.norm(av, axis=1)
        aa = np.linalg.norm(np.diff(av, axis=0) / dt_mid[:, None], axis=1) if len(dt_mid) else np.zeros(0, dtype=float)
        v_pk = float(ls[s_vel:e_vel].max(initial=0.0)) if e_vel > s_vel else 0.0
        a_pk = float(la[s_acc:e_acc].max(initial=0.0)) if e_acc > s_acc else 0.0
        w_pk = float(as_[s_vel:e_vel].max(initial=0.0)) if e_vel > s_vel else 0.0
        al_pk = float(aa[s_acc:e_acc].max(initial=0.0)) if e_acc > s_acc else 0.0
        return dict(
            max_linear_speed_m_s=v_pk,
            max_linear_acceleration_m_s2=a_pk,
            max_angular_speed_rad_s=w_pk,
            max_angular_acceleration_rad_s2=al_pk,
            passed=bool(
                v_pk <= lim['max_linear_speed_m_s']
                and a_pk <= lim['max_linear_acceleration_m_s2']
                and w_pk <= lim['max_angular_speed_rad_s']
                and al_pk <= lim['max_angular_acceleration_rad_s2']
            ),
        )

    k_before = _kine_stats(base_track)
    k_after = _kine_stats(sim_track)
    sl = slice(s_i, e_i + 1)
    dp_mm = np.linalg.norm(sim_track[sl, :3, 3] - base_track[sl, :3, 3], axis=1) * 1000.0
    dr_deg = np.degrees(
        Rotation.from_matrix(sim_track[sl, :3, :3] @ base_track[sl, :3, :3].transpose(0, 2, 1)).magnitude()
    )

    # Check object-only minimum clearance delta inside [s_i..e_i].
    import mujoco
    from library.model import set_free

    other_rigid = sorted(
        name for name in scene.by_entity
        if name != entity and not name.startswith('hand_') and name != 'environment' and scene.by_entity[name]
    )
    saved_qpos = scene.data.qpos.copy()
    pen_before_mm, pen_after_mm = 0.0, 0.0
    try:
        for mode_label, track_use in (('before', base_track), ('after', sim_track)):
            worst_gap = np.inf
            for k in range(s_i, e_i + 1):
                for e_free, jid in scene.object_joints.items():
                    pose_k = track_use[k] if e_free == entity else scene.object_tracks[e_free][k]
                    set_free(scene.model, scene.data, jid, pose_k)
                mujoco.mj_kinematics(scene.model, scene.data)
                contacts, queries = scene.collision_witnesses(), {}
                for target in other_rigid:
                    w = scene.pair_gap(scene.by_entity[entity], scene.by_entity[target], contacts, queries)
                    if w is not None and w['min_signed_distance_m'] < worst_gap:
                        worst_gap = float(w['min_signed_distance_m'])
            gap_mm = 0.0 if not np.isfinite(worst_gap) else worst_gap * 1000.0
            if mode_label == 'before':
                pen_before_mm = gap_mm
            else:
                pen_after_mm = gap_mm
    finally:
        scene.data.qpos[:] = saved_qpos
        mujoco.mj_kinematics(scene.model, scene.data)

    evidence = dict(
        entity=entity,
        frames=[start_frame, end_frame],
        channels=channels,
        characteristic_radius_m=r_char,
        kinematics_before=k_before,
        kinematics_after=k_after,
        perturbation=dict(
            median_translation_mm=float(np.median(dp_mm)),
            p90_translation_mm=float(np.percentile(dp_mm, 90)),
            max_translation_mm=float(np.max(dp_mm)),
            median_rotation_deg=float(np.median(dr_deg)),
            p90_rotation_deg=float(np.percentile(dr_deg, 90)),
            max_rotation_deg=float(np.max(dr_deg)),
        ),
        min_object_gap_before_mm=pen_before_mm,
        min_object_gap_after_mm=pen_after_mm,
        recommended_op=op,
    )
    return [('object_edits', entity, [op])], evidence


def _compute_encoding_deviation(target_w, target_q, replayed_w, replayed_q):
    """Measure exact worst-case deviation between solved/emitted dense track and replayed sparse hand_edits."""
    dw_mm = np.linalg.norm(replayed_w[:, :3, 3] - target_w[:, :3, 3], axis=-1) * 1000.0
    rel_R = replayed_w[:, :3, :3] @ target_w[:, :3, :3].transpose(0, 2, 1)
    dr_deg = np.degrees(np.linalg.norm(Rotation.from_matrix(rel_R).as_rotvec(), axis=-1))
    dq_deg = np.degrees(np.max(np.abs(replayed_q - target_q), axis=-1)) if target_q.shape[1] else np.zeros(len(target_q))
    max_t = float(np.max(dw_mm)) if len(dw_mm) else 0.0
    max_r = float(np.max(dr_deg)) if len(dr_deg) else 0.0
    max_q = float(np.max(dq_deg)) if len(dq_deg) else 0.0
    out = dict(
        max_wrist_trans_mm=round(max_t, 3),
        max_wrist_rot_deg=round(max_r, 3),
        max_joint_deg=round(max_q, 3),
    )
    if max_t > 2.0 or max_r > 2.0 or max_q > 2.0:
        out['warning'] = (
            f'Sparse/blend/clamp encoding deviated from dense proposal '
            f'(wrist {max_t:.2f} mm / {max_r:.2f} deg, joint {max_q:.2f} deg); inspect core_window carefully.'
        )
    return out


def _region_joint_indices(joint_names, region):
    tok = f'_{region}_'
    low_pref = f'{region}_'
    out = []
    for i, jn in enumerate(joint_names):
        low = jn.lower()
        if tok in low or low.startswith(low_pref) or low.endswith(f'_{region}') or region in low:
            out.append(i)
    return out


def propose_local_clearance(scene, request):
    """Minimum-deviation local clearance projection: zero edit if healthy; locks wrist & preserved contacts first."""
    import mujoco
    from scene_adapter.adapter import position_control_limits
    from library.coupling_modes import ordered_geom_distance

    side = request.get('hand')
    require(side in scene.hands, 'Select a participating hand for propose_local_clearance')
    opponents = request.get('against_entities')
    hand_key = 'hand_' + side
    require(
        isinstance(opponents, list) and len(opponents) >= 1
        and hand_key not in opponents and side not in opponents
        and len(opponents) == len(set(opponents))
        and set(opponents) <= set(scene.by_entity),
        'against_entities must list distinct known non-self collision entities',
    )
    target_clearance_m = float(request.get('target_clearance_m', 0.004))
    require(np.isfinite(target_clearance_m) and 0.0 <= target_clearance_m <= 0.05,
            'target_clearance_m must lie in [0.0, 0.05]')
    preserve_regions = list(request.get('preserve_regions') or ())
    for reg in preserve_regions:
        require((side, reg) in scene.regions, f'Unknown preserve_region {reg!r} for hand {side!r}')
    preserve_set = set(preserve_regions)
    preserve_entity = request.get('preserve_entity')
    if preserve_entity is not None:
        require(preserve_entity in scene.by_entity, f'Unknown preserve_entity {preserve_entity!r}')
    allow_wrist_fallback = bool(request.get('allow_wrist_fallback', False))
    requested_blend = request.get('blend_frames')
    if requested_blend is not None:
        require(isinstance(requested_blend, int) and 0 <= requested_blend <= 60,
                'blend_frames must be an integer in [0, 60]')

    indices = _interval(scene, request)
    ids = scene.products['frames'][indices]
    hand = scene.products['hands'][side]
    record = scene.records[side]
    names = list(hand['joint_names'])
    limits = position_control_limits(
        scene.model, names,
        [record['actuator_names'][record['joint_names'].index(name)] for name in names],
    )
    span_lim = np.maximum(limits[:, 1] - limits[:, 0], 0.0)
    safe_margin = np.minimum(1e-6, 0.25 * span_lim)
    safe_limits = np.column_stack((limits[:, 0] + safe_margin, limits[:, 1] - safe_margin))

    model, data = scene.model, scene.data
    free_joint, q_adrs = scene.hands[side]
    root_body = int(model.jnt_bodyid[free_joint])
    root_vadr = int(model.jnt_dofadr[free_joint])
    joint_vadrs = np.array([int(model.jnt_dofadr[model.joint(n).id]) for n in names], dtype=int)
    hand_geoms = [int(g) for g in scene.by_entity[hand_key]]
    opp_geoms = [int(g) for ent in opponents for g in scene.by_entity.get(ent, ())]
    static_geoms = [int(g) for ent in scene.static for g in scene.by_entity.get(ent, ())]

    # Map each hand geom to its region name, and each region to its joint indices.
    geom_to_region = {}
    region_joints = {}
    for (s_key, r_name), r_info in scene.regions.items():
        if s_key != side:
            continue
        for g in r_info.get('geom_ids', ()):
            geom_to_region[int(g)] = r_name
        region_joints[r_name] = _region_joint_indices(names, r_name)

    # Precompute non-adjacent self-collision pairs on this hand.
    non_adj_pairs = []
    for i in range(len(hand_geoms)):
        ga = hand_geoms[i]
        ba = int(model.geom_bodyid[ga])
        ra = float(model.geom_rbound[ga])
        for j in range(i + 1, len(hand_geoms)):
            gb = hand_geoms[j]
            bb = int(model.geom_bodyid[gb])
            if ba == bb or int(model.body_parentid[ba]) == bb or int(model.body_parentid[bb]) == ba:
                continue
            if tuple(sorted((ba, bb))) in scene.rubbing:
                continue
            non_adj_pairs.append((ga, gb, ba, bb, ra + float(model.geom_rbound[gb])))

    tracks = scene.sample(scene.clock[indices])
    wrists, q = tracks[0][side]
    wrist_base = wrists.copy()
    q_base = q.copy()

    def _scan_frame_violations(local_i):
        scene.pose(local_i, tracks)
        min_d = np.inf
        viol = []
        for g in hand_geoms:
            dist, normal, pt_h = _geom_static_witness(
                model, data, g, opp_geoms, cutoff_m=max(target_clearance_m + 0.04, 0.06))
            if dist < min_d:
                min_d = dist
            if normal is not None and dist < target_clearance_m - 1e-5:
                viol.append((g, geom_to_region.get(g, 'other'), dist, normal, pt_h))
        return float(min_d), viol

    # 1. Hard Invariant #1: check if all frames are already clear -> zero edits!
    pre_min_clearance = np.inf
    violated_locals = []
    for local in range(len(indices)):
        md, viol = _scan_frame_violations(local)
        pre_min_clearance = min(pre_min_clearance, md)
        if viol:
            violated_locals.append((local, viol))

    if not violated_locals:
        evidence = dict(
            hand=side,
            frames=[int(ids[0]), int(ids[-1])],
            against_entities=list(opponents),
            target_clearance_m=float(target_clearance_m),
            preserve_regions=list(preserve_regions),
            allow_wrist_fallback=bool(allow_wrist_fallback),
            already_clear=True,
            pre_min_clearance_m=float(pre_min_clearance) if np.isfinite(pre_min_clearance) else None,
            min_static_clearance_m=float(pre_min_clearance) if np.isfinite(pre_min_clearance) else None,
            violated_frames=[],
            locally_infeasible_frames=[],
            edited_joint_count=0,
            wrist_moved=False,
        )
        return [], evidence

    # 2. Project ONLY violated frames: lock wrist + preserve_regions first, move only violating non-preserved fingers!
    jacp = np.zeros((3, model.nv), dtype=float)
    ft = np.empty(6, dtype=float)
    other_free_geoms = [
        int(g)
        for ent_name in getattr(scene, 'object_joints', {})
        if ent_name not in opponents
        for g in scene.by_entity.get(ent_name, ())
    ]
    preserve_pad_anchors = {}
    if allow_wrist_fallback and preserve_regions:
        for local, _ in violated_locals:
            scene.pose(local, tracks)
            anchors = []
            for reg in preserve_regions:
                pads = scene.regions[side, reg]['primary_geom_ids' if reg == 'palm' else 'pad_geom_ids']
                if pads:
                    anchors.append((reg, pads, data.geom_xpos[pads].mean(axis=0).copy()))
            preserve_pad_anchors[local] = anchors

    def _project_frame_dofs(local_i, unlocked_jidx, *, unlock_wrist=False, max_iters=35):
        dof_list = []
        if unlock_wrist:
            dof_list.extend(range(root_vadr, root_vadr + 6))
        dof_list.extend(int(joint_vadrs[ji]) for ji in unlocked_jidx)
        if not dof_list:
            return
        dof_arr = np.asarray(dof_list, dtype=int)
        n_dof = len(dof_arr)
        w_off = 6 if unlock_wrist else 0
        # Regularize toward base: keep deviations minimal; when wrist unlocked, make wrist pricier than finger retreat.
        reg_w = np.concatenate(([2.5, 2.5, 2.5, 0.8, 0.8, 0.8], np.full(len(unlocked_jidx), 0.15))) if unlock_wrist else np.full(n_dof, 0.12)
        lm_diag = np.concatenate(([1.0, 1.0, 1.0, 0.2, 0.2, 0.2], np.full(len(unlocked_jidx), 0.05))) ** 2 if unlock_wrist else np.full(n_dof, 0.05 ** 2)
        internal_target = target_clearance_m + 0.0005

        def _eval(need_jac):
            scene.pose(local_i, tracks)
            rows_J, rows_r = [], []
            for g in hand_geoms:
                dist, normal, pt_h = _geom_static_witness(
                    model, data, g, opp_geoms, cutoff_m=max(internal_target + 0.04, 0.06))
                if normal is not None and dist < internal_target:
                    w_c = 25.0 if dist >= 0.0 else 55.0
                    rows_r.append(np.array([w_c * (internal_target - dist)]))
                    if need_jac:
                        jacp.fill(0.0)
                        mujoco.mj_jac(model, data, jacp, None, pt_h, int(model.geom_bodyid[g]))
                        j_n = normal @ jacp[:, dof_arr]
                        rows_J.append((w_c * j_n)[None, :])
            # Avoid introducing new self-collision among hand geoms.
            for ga, gb, ba, bb, r_sum in non_adj_pairs:
                diff_c = data.geom_xpos[gb] - data.geom_xpos[ga]
                if float(np.dot(diff_c, diff_c)) > (r_sum + 0.004) ** 2:
                    continue
                d_pair = ordered_geom_distance(model, data, ga, gb, 0.004, ft)
                if d_pair >= 0.0018:
                    continue
                rows_r.append(np.array([14.0 * (0.0018 - d_pair)]))
                if need_jac:
                    vec = ft[3:6] - ft[:3]
                    vn = float(np.linalg.norm(vec))
                    n_ab = ((vec / vn) if d_pair >= 0.0 else (-vec / vn)) if vn > 1e-8 else np.array([1.0, 0.0, 0.0])
                    j1, j2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                    mujoco.mj_jac(model, data, j1, None, ft[:3], ba)
                    mujoco.mj_jac(model, data, j2, None, ft[3:6], bb)
                    rows_J.append((14.0 * (n_ab @ (j2[:, dof_arr] - j1[:, dof_arr])))[None, :])
            # Avoid pushing unlocked fingers into free objects.
            if other_free_geoms:
                unlocked_reg_set = {r for r in region_joints if any(ji in unlocked_jidx for ji in region_joints[r])}
                for g in hand_geoms:
                    if geom_to_region.get(g) not in unlocked_reg_set:
                        continue
                    d_o, n_o, pt_o = _geom_static_witness(model, data, g, other_free_geoms, cutoff_m=0.01)
                    if n_o is not None and d_o < 0.0005:
                        rows_r.append(np.array([18.0 * (0.0005 - d_o)]))
                        if need_jac:
                            jacp.fill(0.0)
                            mujoco.mj_jac(model, data, jacp, None, pt_o, int(model.geom_bodyid[g]))
                            rows_J.append((18.0 * (n_o @ jacp[:, dof_arr]))[None, :])
            # When wrist is unlocked, strongly anchor preserved contact pads so main grasp does not detach.
            if unlock_wrist and local_i in preserve_pad_anchors:
                for _, pads, target_pos in preserve_pad_anchors[local_i]:
                    pad_c = data.geom_xpos[pads].mean(axis=0)
                    rows_r.append(18.0 * (target_pos - pad_c))
                    if need_jac:
                        J_p = np.zeros((3, n_dof))
                        for pg in pads:
                            jacp.fill(0.0)
                            mujoco.mj_jacGeom(model, data, jacp, None, int(pg))
                            J_p += jacp[:, dof_arr]
                        rows_J.append(18.0 * (J_p / len(pads)))
            # Minimum deviation regularization toward current base pose.
            delta_parts = []
            if unlock_wrist:
                dt_c = wrists[local_i, :3, 3] - wrist_base[local_i, :3, 3]
                dr_c = Rotation.from_matrix(wrist_base[local_i, :3, :3].T @ wrists[local_i, :3, :3]).as_rotvec()
                delta_parts.extend([dt_c, dr_c])
            delta_parts.append(q[local_i, unlocked_jidx] - q_base[local_i, unlocked_jidx])
            delta_vec = np.concatenate(delta_parts)
            rows_r.append(-reg_w * delta_vec)
            if need_jac:
                rows_J.append(np.diag(reg_w))
            if need_jac:
                return np.vstack(rows_J), np.concatenate(rows_r)
            return None, np.concatenate(rows_r)

        lam = 1e-2
        for _ in range(max_iters):
            J, r = _eval(need_jac=True)
            cost = 0.5 * float(np.dot(r, r))
            base_qpos = data.qpos.copy()
            bw, bq = wrists[local_i].copy(), q[local_i].copy()
            jtj = J.T @ J
            jtr = J.T @ r
            if not unlock_wrist and float(np.linalg.norm(jtr)) < 1e-5 and cost > 1e-4:
                # Escape exact dead-center kinematic singularity (e.g. vertical hinge with dz/dq == 0).
                best_c, best_q = cost, None
                for ji in unlocked_jidx:
                    for sign in (-0.08, 0.08):
                        cand = bq.copy()
                        cand[ji] = float(np.clip(bq[ji] + sign, safe_limits[ji, 0], safe_limits[ji, 1]))
                        if abs(cand[ji] - bq[ji]) < 1e-5:
                            continue
                        q[local_i] = cand
                        _, rc = _eval(need_jac=False)
                        cc = 0.5 * float(np.dot(rc, rc))
                        if cc < best_c - 1e-6:
                            best_c, best_q = cc, cand
                q[local_i] = bq.copy()
                if best_q is not None:
                    q[local_i] = best_q
                    continue
            accepted = False
            dx_step = np.zeros(n_dof, dtype=float)
            for _ in range(6):
                H = jtj + lam * np.diag(lm_diag) + 1e-6 * np.eye(n_dof)
                dx = np.linalg.solve(H, jtr)
                scale = 1.0
                if unlock_wrist:
                    tn = float(np.linalg.norm(dx[:3]))
                    rn = float(np.linalg.norm(dx[3:6]))
                    if tn > 0.015:
                        scale = min(scale, 0.015 / tn)
                    if rn > 0.10:
                        scale = min(scale, 0.10 / rn)
                if len(unlocked_jidx):
                    qm = float(np.max(np.abs(dx[w_off:])))
                    if qm > 0.20:
                        scale = min(scale, 0.20 / qm)
                dx_step = scale * dx
                data.qpos[:] = base_qpos
                if unlock_wrist:
                    full_dofs = np.concatenate((np.arange(root_vadr, root_vadr + 6), joint_vadrs))
                    full_dx = np.zeros(len(full_dofs), dtype=float)
                    full_dx[:6] = dx_step[:6]
                    for k_i, ji in enumerate(unlocked_jidx):
                        full_dx[6 + ji] = dx_step[6 + k_i]
                    wrists[local_i], q[local_i] = _integrate_hand_dof_step(
                        model, data, root_body, full_dofs, q_adrs, safe_limits, full_dx)
                else:
                    q_new = bq.copy()
                    for k_i, ji in enumerate(unlocked_jidx):
                        q_new[ji] = float(np.clip(bq[ji] + dx_step[k_i], safe_limits[ji, 0], safe_limits[ji, 1]))
                    q[local_i] = q_new
                _, r_new = _eval(need_jac=False)
                if 0.5 * float(np.dot(r_new, r_new)) < cost:
                    accepted = True
                    lam = max(1e-4, lam * 0.5)
                    break
                wrists[local_i] = bw.copy()
                q[local_i] = bq.copy()
                lam = min(1e3, lam * 4.0)
            if not accepted or float(np.linalg.norm(dx_step)) < 1e-5:
                break

    locally_infeasible = []
    violated_frame_ids = []
    wrist_fallback_used = False
    for local, viol in violated_locals:
        violated_frame_ids.append(int(ids[local]))
        viol_regions = sorted({r for _, r, _, _, _ in viol})
        unlocked = sorted({
            ji
            for reg in viol_regions
            if reg not in preserve_set and reg in region_joints
            for ji in region_joints[reg]
        })
        pre_md = min(d for _, _, d, _, _ in viol)
        if unlocked:
            _project_frame_dofs(local, unlocked, unlock_wrist=False, max_iters=35)
        post_md, post_viol = _scan_frame_violations(local)
        if post_md < pre_md + 1e-5:
            q[local] = q_base[local].copy()
            post_md, post_viol = pre_md, viol
        if post_md < target_clearance_m - 2e-4:
            if allow_wrist_fallback:
                all_non_preserved = sorted({
                    ji
                    for reg, jlist in region_joints.items()
                    if reg not in preserve_set
                    for ji in jlist
                })
                _project_frame_dofs(local, all_non_preserved, unlock_wrist=True, max_iters=40)
                wrist_fallback_used = True
                post_md, post_viol = _scan_frame_violations(local)
            if post_md < target_clearance_m - 2e-4:
                locally_infeasible.append(dict(
                    frame=int(ids[local]),
                    blocking_regions=sorted({r for _, r, _, _, _ in post_viol}),
                    residual_min_clearance_mm=round(post_md * 1000.0, 2),
                ))

    d_world = wrists[:, :3, 3] - wrist_base[:, :3, 3]
    r_world = Rotation.from_matrix(
        wrists[:, :3, :3] @ wrist_base[:, :3, :3].transpose(0, 2, 1)
    ).as_rotvec()
    dq = q - q_base
    wrist_moved = bool(np.any(np.abs(d_world) > 1e-4) or np.any(np.abs(r_world) > 1e-3))
    edited = np.flatnonzero(np.any(np.abs(dq) > 1e-4, axis=0))

    if not wrist_moved and len(edited) == 0:
        evidence = dict(
            hand=side,
            frames=[int(ids[0]), int(ids[-1])],
            against_entities=list(opponents),
            target_clearance_m=float(target_clearance_m),
            preserve_regions=list(preserve_regions),
            allow_wrist_fallback=bool(allow_wrist_fallback),
            already_clear=False,
            locally_infeasible=bool(locally_infeasible),
            locally_infeasible_frames=locally_infeasible[:10],
            violated_frames=violated_frame_ids,
            pre_min_clearance_m=float(pre_min_clearance),
            min_static_clearance_m=float(pre_min_clearance),
            edited_joint_count=0,
            wrist_moved=False,
            suggestion='Locked-wrist finger projection could not resolve collision (e.g. palm or preserved region hits obstacle); retry with allow_wrist_fallback=true or synthesize_hand_candidate_python.',
        )
        return [], evidence

    def build_ops(width):
        ops = []
        eff_w = int(width)
        if wrist_moved:
            ops.append(dict(
                op='wrist_offsets',
                **_pose_edit(
                    scene, indices, d_world, r_world, blend_frames=eff_w,
                    frame='world', round_digits=4,
                    trans_tol=0.0008, rot_tol=0.01,
                ),
            ))
        if len(edited):
            keys = _sparse_indices(scene.clock[indices], dq[:, edited], 0.01)
            ops.append(dict(
                op='finger_offsets',
                joints=[names[i] for i in edited],
                start_frame=int(ids[0]),
                end_frame=int(ids[-1]),
                edge='zero',
                blend_frames=eff_w,
                knots=[dict(frame=int(ids[i]), delta_rad=[round(float(v), 4) for v in dq[i, edited]]) for i in keys],
            ))
        return ops

    if requested_blend is not None:
        # Ensure interior nonzero endpoints still satisfy blend_frames > 0 requirement.
        need_blend = (
            (int(indices[0]) > 0 and (
                (len(edited) > 0 and bool(np.any(np.abs(dq[0, edited]) > 1e-4)))
                or bool(np.any(np.abs(d_world[0]) > 1e-4))
                or bool(np.any(np.abs(r_world[0]) > 1e-3))
            ))
            or (int(indices[-1]) < len(scene.clock) - 1 and (
                (len(edited) > 0 and bool(np.any(np.abs(dq[-1, edited]) > 1e-4)))
                or bool(np.any(np.abs(d_world[-1]) > 1e-4))
                or bool(np.any(np.abs(r_world[-1]) > 1e-3))
            ))
        )
        chosen_blend = max(1, int(requested_blend)) if need_blend else int(requested_blend)
        operations = build_ops(chosen_blend)
        replay = _verify_sparse_hand_operations(
            scene, side, indices, operations, hand_geoms, static_geoms,
            target_entity=preserve_entity, used_regions=preserve_set,
            blend_width=chosen_blend, worktop_clearance_m=target_clearance_m if set(opponents) & set(scene.static) else 0.0,
            compute_base_core=True, return_replayed_tracks=True,
        )
    else:
        base_blend = max(4, min(8, _blend_frames(scene)))
        candidate_blends = sorted(set([base_blend, 4, 6, 8]))
        chosen_blend, operations, _ = _select_best_hand_blend(
            scene, side, indices, build_ops, candidate_blends, hand_geoms, static_geoms,
            target_entity=preserve_entity, used_regions=preserve_set,
            worktop_clearance_m=target_clearance_m if set(opponents) & set(scene.static) else 0.0,
        )
        replay = _verify_sparse_hand_operations(
            scene, side, indices, operations, hand_geoms, static_geoms,
            target_entity=preserve_entity, used_regions=preserve_set,
            blend_width=chosen_blend, worktop_clearance_m=target_clearance_m if set(opponents) & set(scene.static) else 0.0,
            compute_base_core=True, return_replayed_tracks=True,
        )

    enc_dev = _compute_encoding_deviation(wrists, q, replay['replayed_w'], replay['replayed_q'])
    min_st_overall = replay['min_static_clearance_m']
    zero_wt = bool(not static_geoms or (min_st_overall is not None and min_st_overall >= -1e-5))
    wt_margin = bool(not static_geoms or (min_st_overall is not None and min_st_overall >= target_clearance_m - 1e-5))
    evidence = dict(
        hand=side,
        frames=[int(ids[0]), int(ids[-1])],
        against_entities=list(opponents),
        target_clearance_m=float(target_clearance_m),
        preserve_regions=list(preserve_regions),
        allow_wrist_fallback=bool(allow_wrist_fallback),
        wrist_fallback_used=bool(wrist_fallback_used),
        already_clear=False,
        violated_frames=violated_frame_ids,
        locally_infeasible=bool(locally_infeasible),
        locally_infeasible_frames=locally_infeasible[:10],
        blend_frames=int(chosen_blend),
        pre_min_clearance_m=float(pre_min_clearance),
        min_static_clearance_m=min_st_overall,
        zero_worktop_penetration=zero_wt,
        worktop_margin_met=wt_margin,
        worktop_cleared=zero_wt,
        repaired_max_penetration_m=replay['repaired_max_penetration_m'],
        max_self_penetration_m=replay['max_self_penetration_m'],
        max_object_penetration_m=replay['max_object_penetration_m'],
        top3_object_penetrations=replay['top3_object_penetrations'],
        joint_position_failures=replay['joint_position_failures'],
        clamped_joint_count=replay['clamped_joint_count'],
        encoding_deviation=enc_dev,
        window_eval=replay['window_eval'],
        base_core_penetrations=replay.get('base_core_penetrations', []),
        core_penetrations=replay.get('core_penetrations', []),
        base_core_kinematics_failures=replay.get('base_core_kinematics_failures', []),
        base_core_joint_position_failures=replay.get('base_core_joint_position_failures', []),
        edited_joint_count=int(len(edited)),
        wrist_moved=bool(wrist_moved),
        source_rows=replay['source_rows'],
    )
    if locally_infeasible and not allow_wrist_fallback:
        evidence['suggestion'] = (
            'Partial finger-only clearance achieved; remaining locally_infeasible_frames require unlocking wrist '
            '(allow_wrist_fallback=true) or adjusting grasp via synthesize_hand_candidate_python.'
        )
    if replay['win_kin'] is not None:
        hkin = replay['win_kin']['hands'][side]
        evidence.update(
            kinematics_passed=bool(replay['window_kinematics_passed']),
            window_kinematics_passed=bool(replay['window_kinematics_passed']),
            full_track_kinematics_passed=bool(replay['full_kin']['passed']) if replay['full_kin'] is not None else None,
            max_joint_velocity_ratio=float(hkin['max_joint_velocity_ratio']),
            max_joint_acceleration_ratio=float(hkin['max_joint_acceleration_ratio']),
            max_wrist_speed_m_s=float(hkin['max_wrist_speed_m_s']),
            max_wrist_acceleration_m_s2=float(hkin['max_wrist_acceleration_m_s2']),
        )
    return [('hand_edits', side, operations)], evidence


def encode_synthesized_hand_candidate(assembly, state, candidate_doc):
    """Encode dense hand arrays from synthesize_hand_candidate_python into canonical hand_edits and verify exact replay."""
    from scene_adapter.adapter import position_control_limits
    from .trajectory_edits import apply_hand_window_replacement, resolve_hand_edit_list

    inputs, products, model, _, records, mapping, *_ = assembly
    side = candidate_doc['hand']
    frames_range = candidate_doc['frames']
    arrays = candidate_doc.get('arrays') or {}
    ref_entity = candidate_doc.get('reference_entity')
    requested_blend = candidate_doc.get('blend_frames')
    replace_overlapping = bool(candidate_doc.get('replace_overlapping', False))

    require(side in products.get('hands', {}), f'Unknown hand {side!r} in synthesized candidate')
    require(isinstance(frames_range, (list, tuple)) and len(frames_range) == 2, 'Candidate frames must be [start, end]')

    work_products = products
    replaced_count = 0
    replaced_window = None
    if replace_overlapping:
        clean_limits = {}
        if model is not None and isinstance(records, dict):
            for h_side, rec in records.items():
                if h_side not in products.get('hands', {}):
                    continue
                h_names = products['hands'][h_side]['joint_names']
                act_names = [rec['actuator_names'][rec['joint_names'].index(n)] for n in h_names]
                clean_limits[h_side] = position_control_limits(model, list(h_names), act_names)
        work_products, replaced_count = _clean_hand_proposal_products(
            inputs.document, products, state, side, int(frames_range[0]), int(frames_range[1]),
            joint_limits=clean_limits or None,
        )
        replaced_window = (int(frames_range[0]), int(frames_range[1]))

    scene = NativeScene(model, inputs.document, work_products, mapping, records)
    scene.base_hand_edits = {
        h: resolve_hand_edit_list(state['spec'].get('hand_edits', {}).get(h, ()))
        for h in products.get('hands', {})
    }
    scene.base_semantic_spec = deepcopy(state['spec'].get('semantic_spec', {}))
    scene.committed_products = products
    scene.proposal_replace_window = (side, replaced_window) if (replaced_window is not None and replaced_count > 0) else None

    indices = _interval(scene, {'frames': list(frames_range)})
    ids = scene.products['frames'][indices]
    hand = scene.products['hands'][side]
    record = scene.records[side]
    names = list(hand['joint_names'])
    limits = position_control_limits(
        scene.model, names,
        [record['actuator_names'][record['joint_names'].index(name)] for name in names],
    )
    hand_geoms = scene.by_entity['hand_' + side]
    static_geoms = [g for name in scene.static for g in scene.by_entity.get(name, ())]

    tracks = scene.sample(scene.clock[indices])
    wrist_base, q_base = tracks[0][side][0].copy(), tracks[0][side][1].copy()

    target_w = np.asarray(arrays['wrist_poses'], dtype=np.float64).copy() if 'wrist_poses' in arrays else wrist_base.copy()
    raw_target_q = np.asarray(arrays['q_commands'], dtype=np.float64).copy() if 'q_commands' in arrays else q_base.copy()
    target_q = np.clip(raw_target_q, limits[:, 0], limits[:, 1])
    pre_clamp_count = int(np.sum(np.abs(target_q - raw_target_q) > 1e-9))

    fit_oids = set(map(str, scene.products.get('fit', {}).get('object_ids', [])))
    ent_meta = scene.document.get('entities', {}).get(ref_entity) if ref_entity else None
    use_obj_local = bool(
        ref_entity and isinstance(ent_meta, dict)
        and ent_meta.get('kind') == 'free'
        and str(ent_meta.get('asset_id')) in fit_oids
    )
    d_world = target_w[:, :3, 3] - wrist_base[:, :3, 3]
    r_world = Rotation.from_matrix(
        target_w[:, :3, :3] @ wrist_base[:, :3, :3].transpose(0, 2, 1)
    ).as_rotvec()
    if use_obj_local:
        obj_poses = np.empty((len(indices), 4, 4), dtype=float)
        for local in range(len(indices)):
            scene.pose(local, tracks)
            obj_poses[local] = _entity_pose_at(scene, ref_entity, tracks, local)
        obj_R = obj_poses[:, :3, :3]
        translations = np.einsum('nji,nj->ni', obj_R, d_world)
        rotations = np.einsum('nji,nj->ni', obj_R, r_world)
    else:
        translations = d_world
        rotations = r_world
    dq = target_q - q_base

    wrist_changed = bool(np.any(np.abs(translations) > 1e-4) or np.any(np.abs(rotations) > 1e-3))
    edited = np.flatnonzero(np.any(np.abs(dq) > 1e-4, axis=0))

    if not wrist_changed and len(edited) == 0 and replaced_count == 0:
        spec = deepcopy(state['spec'])
        evidence = dict(
            hand=side,
            frames=[int(ids[0]), int(ids[-1])],
            already_matches_base=True,
            edited_joint_count=0,
            wrist_moved=False,
            encoding_deviation=dict(max_wrist_trans_mm=0.0, max_wrist_rot_deg=0.0, max_joint_deg=0.0),
        )
        return spec, dict(edits=[], measurements=evidence, channel=None, target=None, operations=[])

    def build_ops(width):
        ops = []
        eff_w = int(width)
        if wrist_changed:
            op = dict(
                op='wrist_offsets',
                **_pose_edit(
                    scene, indices, translations, rotations, blend_frames=eff_w,
                    frame='object_local' if use_obj_local else 'world',
                    relative_to_entity=ref_entity if use_obj_local else None,
                    round_digits=4, trans_tol=0.0008, rot_tol=0.01,
                ),
            )
            if replace_overlapping:
                op['replace_overlapping'] = True
            ops.append(op)
        if len(edited):
            keys = _sparse_indices(scene.clock[indices], dq[:, edited], 0.01)
            op = dict(
                op='finger_offsets',
                joints=[names[i] for i in edited],
                start_frame=int(ids[0]),
                end_frame=int(ids[-1]),
                edge='zero',
                blend_frames=eff_w,
                knots=[dict(frame=int(ids[i]), delta_rad=[round(float(v), 4) for v in dq[i, edited]]) for i in keys],
            )
            if replace_overlapping:
                op['replace_overlapping'] = True
            ops.append(op)
        return ops

    if requested_blend is not None:
        need_blend = (
            (int(indices[0]) > 0 and ((len(edited) > 0 and bool(np.any(np.abs(dq[0, edited]) > 1e-4))) or bool(np.any(np.abs(translations[0]) > 1e-4)) or bool(np.any(np.abs(rotations[0]) > 1e-3))))
            or (int(indices[-1]) < len(scene.clock) - 1 and ((len(edited) > 0 and bool(np.any(np.abs(dq[-1, edited]) > 1e-4))) or bool(np.any(np.abs(translations[-1]) > 1e-4)) or bool(np.any(np.abs(rotations[-1]) > 1e-3))))
        )
        chosen_blend = max(1, int(requested_blend)) if need_blend else int(requested_blend)
        operations = build_ops(chosen_blend)
    else:
        base_blend = max(6, _blend_frames(scene))
        candidate_blends = sorted(set([base_blend, 6, 8, 12]))
        chosen_blend, operations, _ = _select_best_hand_blend(
            scene, side, indices, build_ops, candidate_blends, hand_geoms, static_geoms,
            target_entity=ref_entity if use_obj_local else None,
            worktop_clearance_m=0.0,
        )

    # Canonical replay on the EXACT serialized hand_edits -> guaranteed validated == adopted!
    replay = _verify_sparse_hand_operations(
        scene, side, indices, operations, hand_geoms, static_geoms,
        target_entity=ref_entity if use_obj_local else None,
        blend_width=chosen_blend, worktop_clearance_m=0.0,
        compute_base_core=True, return_replayed_tracks=True,
    )
    enc_dev = _compute_encoding_deviation(target_w, raw_target_q, replay['replayed_w'], replay['replayed_q'])
    enc_dev['pre_clamp_count'] = pre_clamp_count

    spec = deepcopy(state['spec'])
    for hand_name in list(spec.get('hand_edits', {})):
        spec['hand_edits'][hand_name] = resolve_hand_edit_list(spec['hand_edits'].get(hand_name, ()))
    if replace_overlapping and replaced_window is not None:
        merged_ops, prepared_ops, _ = apply_hand_window_replacement(
            spec['hand_edits'].get(side, ()), replaced_window[0], replaced_window[1], operations)
        spec['hand_edits'][side] = merged_ops
    else:
        prepared_ops = list(operations)
        if prepared_ops:
            spec['hand_edits'][side] = resolve_hand_edit_list([*spec['hand_edits'].get(side, ()), *prepared_ops])

    min_st_overall = replay['min_static_clearance_m']
    zero_wt = bool(not static_geoms or (min_st_overall is not None and min_st_overall >= -1e-5))
    evidence = dict(
        hand=side,
        frames=[int(ids[0]), int(ids[-1])],
        blend_frames=int(chosen_blend),
        wrist_offset_frame='object_local' if use_obj_local else 'world',
        min_static_clearance_m=min_st_overall,
        zero_worktop_penetration=zero_wt,
        worktop_margin_met=zero_wt,
        worktop_cleared=zero_wt,
        repaired_max_penetration_m=replay['repaired_max_penetration_m'],
        max_self_penetration_m=replay['max_self_penetration_m'],
        max_object_penetration_m=replay['max_object_penetration_m'],
        top3_object_penetrations=replay['top3_object_penetrations'],
        joint_position_failures=replay['joint_position_failures'],
        clamped_joint_count=replay['clamped_joint_count'],
        encoding_deviation=enc_dev,
        window_eval=replay['window_eval'],
        base_core_penetrations=replay.get('base_core_penetrations', []),
        core_penetrations=replay.get('core_penetrations', []),
        base_core_kinematics_failures=replay.get('base_core_kinematics_failures', []),
        base_core_joint_position_failures=replay.get('base_core_joint_position_failures', []),
        edited_joint_count=int(len(edited)),
        wrist_moved=bool(wrist_changed),
        replaced_overlapping_count=int(replaced_count),
        source_rows=replay['source_rows'],
    )
    if replay['win_kin'] is not None:
        hkin = replay['win_kin']['hands'][side]
        evidence.update(
            kinematics_passed=bool(replay['window_kinematics_passed']),
            window_kinematics_passed=bool(replay['window_kinematics_passed']),
            full_track_kinematics_passed=bool(replay['full_kin']['passed']) if replay['full_kin'] is not None else None,
            max_joint_velocity_ratio=float(hkin['max_joint_velocity_ratio']),
            max_joint_acceleration_ratio=float(hkin['max_joint_acceleration_ratio']),
            max_wrist_speed_m_s=float(hkin['max_wrist_speed_m_s']),
            max_wrist_acceleration_m_s2=float(hkin['max_wrist_acceleration_m_s2']),
        )
    summary = dict(
        edits=[dict(channel='hand_edits', target=side, operations=prepared_ops)],
        measurements=evidence,
        channel='hand_edits',
        target=side,
        operations=prepared_ops,
    )
    return spec, summary


def propose(assembly, state, request):
    from .trajectory_edits import apply_hand_window_replacement, resolve_hand_edit_list

    inputs, products, model, _, records, mapping, *_ = assembly
    kind = request['kind']
    replaced_count = 0
    replaced_window = None
    replaced_side = None

    if kind in ('query_mesh_surface', 'scale_mesh_to_mask', 'query_or_scale_mesh', 'snap_mesh_to_mask'):
        edits, evidence = query_or_scale_mesh(assembly, request)
    elif kind == 'propose_support_settle':
        edits, evidence = propose_support_settle(assembly, request)
    else:
        work_products = products
        if kind in ('propose_hand_pose', 'propose_idle_hand') and 'frames' in request:
            side = request.get('hand')
            fr = request.get('frames')
            if isinstance(side, str) and side in products.get('hands', {}) and isinstance(fr, (list, tuple)) and len(fr) == 2:
                clean_limits = {}
                if model is not None and isinstance(records, dict):
                    import scene_adapter.adapter as _adapter
                    for h_side, rec in records.items():
                        if h_side not in products.get('hands', {}):
                            continue
                        try:
                            h_names = products['hands'][h_side]['joint_names']
                            act_names = [rec['actuator_names'][rec['joint_names'].index(n)] for n in h_names]
                            clean_limits[h_side] = _adapter.position_control_limits(model, list(h_names), act_names)
                        except Exception:
                            pass
                work_products, replaced_count = _clean_hand_proposal_products(
                    inputs.document, products, state, side, int(fr[0]), int(fr[1]),
                    joint_limits=clean_limits or None)
                replaced_side = side
                replaced_window = (int(fr[0]), int(fr[1]))
        scene = NativeScene(model, inputs.document, work_products, mapping, records)
        scene.base_hand_edits = {
            h: resolve_hand_edit_list(state['spec'].get('hand_edits', {}).get(h, ()))
            for h in products.get('hands', {})
        }
        scene.base_semantic_spec = deepcopy(state['spec'].get('semantic_spec', {}))
        scene.committed_products = products
        if replaced_side is not None and replaced_window is not None and replaced_count > 0:
            scene.proposal_replace_window = (replaced_side, replaced_window)
        else:
            scene.proposal_replace_window = None
        handlers = {
            'propose_clearance': propose_clearance,
            'snap_object_clearance': propose_clearance,
            'propose_kinematic_projection': propose_kinematic_projection,
            'propose_hand_pose': propose_hand_pose,
            'propose_idle_hand': propose_idle_hand,
            'propose_local_clearance': propose_local_clearance,
        }
        if kind not in handlers:
            raise ValueError(f'Unknown proposal kind: {kind!r}')
        edits, evidence = handlers[kind](scene, request)

    spec = deepcopy(state['spec'])
    for hand_name in list(spec.get('hand_edits', {})):
        spec['hand_edits'][hand_name] = resolve_hand_edit_list(spec['hand_edits'].get(hand_name, ()))
    resolved_edits = []
    for channel, target, operations in edits:
        if channel == 'hand_edits' and replaced_side == target and replaced_window is not None:
            merged_ops, prepared_ops, _ = apply_hand_window_replacement(
                spec['hand_edits'].get(target, ()), replaced_window[0], replaced_window[1], operations)
            spec['hand_edits'][target] = merged_ops
            resolved_edits.append((channel, target, prepared_ops))
            evidence['replaced_overlapping_count'] = int(replaced_count)
            if replaced_count > 0:
                evidence['apply_note'] = (
                    'Apply via apply_hand_edits(mode="merge", hand_edits={target: operations}); '
                    'first op replaces or clears stale overlapping ops.'
                )
            else:
                evidence['apply_note'] = (
                    'Apply via apply_hand_edits(mode="merge", hand_edits={target: operations}); '
                    'incremental refinement preserves existing larger-window edits.'
                )
        else:
            if operations:
                spec[channel][target] = [*spec[channel].get(target, ()), *operations]
                if channel == 'hand_edits':
                    spec['hand_edits'][target] = resolve_hand_edit_list(spec['hand_edits'][target])
            resolved_edits.append((channel, target, operations))
    summary = dict(
        edits=[dict(channel=c, target=t, operations=ops) for c, t, ops in resolved_edits],
        measurements=evidence,
    )
    if len(resolved_edits) == 1:
        summary.update(channel=resolved_edits[0][0], target=resolved_edits[0][1], operations=resolved_edits[0][2])
    else:
        summary.update(channel=None, target=None, operations=[op for _, _, ops in resolved_edits for op in ops])
    return spec, summary
