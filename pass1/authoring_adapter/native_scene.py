"""Native posed reference access and independent acceptance measurements."""
from itertools import combinations, product
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from library.model import set_free
from scene_adapter.adapter import check_video_wrist_bounds, position_control_limits, require
from scene_adapter.embodiment import RobotEmbodimentSpec

FINGER_PARTS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def native_clock(times, dt):
    steps = int(np.ceil(times[-1] / dt - 1e-10))
    clock = np.minimum(np.arange(steps + 1) * dt, times[-1])
    clock[-1] = times[-1]
    return clock


def interpolate(times, frames, value):
    return np.column_stack([np.interp(frames, times, column) for column in np.asarray(value).T])


def interpolate_pose(times, frames, matrices):
    result = np.zeros((len(frames), 4, 4))
    result[:, 3, 3] = 1.
    result[:, :3, 3] = interpolate(times, frames, matrices[:, :3, 3])
    result[:, :3, :3] = Slerp(times, Rotation.from_matrix(matrices[:, :3, :3]))(frames).as_matrix()
    return result


def resolve_non_hand_penetration_limit(owner_a, owner_b, static_entities, policy):
    """SSOT penetration tolerance for non-robot pairs (object-static and object-object)."""
    if owner_a == owner_b:
        return None
    if owner_a in static_entities and owner_b in static_entities:
        return None
    if owner_a in static_entities or owner_b in static_entities:
        return float(policy['static_penetration_limit_m'])
    return float(policy.get('object_penetration_tolerance_m', min(policy['contact_penetration_tolerance_m'], 0.005)))


class NativeScene:
    def __init__(self, model, document, products, mapping, records):
        import mujoco

        self.model, self.data = model, mujoco.MjData(model)
        self.document, self.products, self.mapping, self.records = document, products, mapping, records
        self.clock = np.asarray(products['time_s'])
        self.bodies = {name: model.body(row['body_name']).id for name, row in mapping.items()}
        ids = list(map(str, products['fit']['object_ids']))
        self.object_tracks = {name: products['fit']['T_world_object'][ids.index(spec['asset_id'])]
                              for name, spec in document['entities'].items()}
        self.hands = {side: (model.joint(row['free_joint']).id,
                            np.array([model.joint(name).qposadr[0] for name in row['joint_names']]))
                      for side, row in records.items()}
        p_names = list(products.get('passive_joint_names') or ())
        p_pos = products.get('passive_joint_positions')
        if p_names and p_pos is not None:
            self.passive_joint_qadr = np.array([int(model.jnt_qposadr[model.joint(n).id]) for n in p_names], dtype=int)
            self.passive_joint_tracks = np.asarray(p_pos, dtype=float)
        else:
            self.passive_joint_qadr = np.zeros(0, dtype=int)
            self.passive_joint_tracks = None
        self.object_joints = {}
        self.owners, self.by_entity = {}, {}
        for name, body in self.bodies.items():
            row = mapping[name]
            if row['kind'] == 'free':
                self.object_joints[name] = int(model.body_jntadr[body])
            ids = []
            for geom in range(model.ngeom):
                if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    continue
                ancestor = int(model.geom_bodyid[geom])
                while ancestor and ancestor != body:
                    ancestor = int(model.body_parentid[ancestor])
                if ancestor == body:
                    ids.append(geom)
                    self.owners[geom] = name
            self.by_entity[name] = ids
        self.static = {name for name, row in mapping.items() if row['kind'] == 'static'}
        self.static.add('environment')
        unassigned = [geom for geom in range(model.ngeom) if geom not in self.owners
                      and (model.geom_contype[geom] or model.geom_conaffinity[geom])]
        if unassigned:
            self.by_entity['environment'] = unassigned
            self.owners.update((geom, 'environment') for geom in unassigned)
        embodiment = RobotEmbodimentSpec.from_dict(document['robot_embodiment'])
        self.embodiment = embodiment
        self.regions = embodiment.resolve_surfaces(model)
        self.rubbing = {tuple(sorted(model.body(name).id for name in pair))
                        for pair in embodiment.adjacent_rubbing_pairs(model)}
        self.hand_roots = {side: self.bodies['hand_' + side] for side in self.hands}
        finger_geoms = {}
        finger_bodies = {}
        for (side, part), region in self.regions.items():
            if part not in FINGER_PARTS:
                continue
            for geom_id in region['geom_ids']:
                finger_geoms[int(geom_id)] = (side, part)
            finger_bodies[int(region['body_id'])] = (side, part)
            for link in region['links'].values():
                finger_bodies[int(link['body_id'])] = (side, part)
        self.geom_part = {}
        for side, root in self.hand_roots.items():
            for geom_id in self.by_entity.get('hand_' + side, ()):
                if geom_id in finger_geoms:
                    self.geom_part[geom_id] = finger_geoms[geom_id]
                    continue
                body = int(model.geom_bodyid[geom_id])
                assigned = None
                while body and body != root:
                    if body in finger_bodies and finger_bodies[body][0] == side:
                        assigned = finger_bodies[body]
                        break
                    body = int(model.body_parentid[body])
                self.geom_part[geom_id] = assigned if assigned is not None else (side, 'palm')
        self.hand_joint_meta = {}
        for side, record in records.items():
            limits = position_control_limits(model, record['joint_names'], record['actuator_names'])
            by_body = {}
            for col, joint_name in enumerate(record['joint_names']):
                joint_id = int(model.joint(joint_name).id)
                body_id = int(model.jnt_bodyid[joint_id])
                by_body.setdefault(body_id, []).append(dict(
                    side=side,
                    joint=joint_name,
                    joint_id=joint_id,
                    dof=int(model.jnt_dofadr[joint_id]),
                    qpos=int(model.jnt_qposadr[joint_id]),
                    limits=[float(limits[col, 0]), float(limits[col, 1])],
                ))
            self.hand_joint_meta[side] = by_body

    def actor_label(self, geom_id):
        part = self.geom_part.get(int(geom_id))
        if part is not None:
            return f'{part[0]}.{part[1]}'
        return self.owners[int(geom_id)]

    def _actor_sort_key(self, geom_id):
        part = self.geom_part.get(int(geom_id))
        if part is None:
            return (2, self.owners[int(geom_id)])
        return (0 if part[1] in FINGER_PARTS else 1, f'{part[0]}.{part[1]}')

    def _chain_finger_joints(self, geom_id):
        part = self.geom_part.get(int(geom_id))
        if part is None:
            return []
        side = part[0]
        root = self.hand_roots[side]
        by_body = self.hand_joint_meta.get(side, {})
        joints = []
        body = int(self.model.geom_bodyid[int(geom_id)])
        while body and body != root:
            joints.extend(by_body.get(body, ()))
            body = int(self.model.body_parentid[body])
        return joints

    def _whitebox_hint(self, first_g, second_g, contact_pos, escape_dir, excess_m):
        import mujoco

        part_a = self.geom_part.get(first_g)
        part_b = self.geom_part.get(second_g)
        involves_finger = (
            (part_a is not None and part_a[1] in FINGER_PARTS)
            or (part_b is not None and part_b[1] in FINGER_PARTS)
        )
        if involves_finger:
            jacp_a = np.zeros((3, self.model.nv), dtype=float)
            jacp_b = np.zeros((3, self.model.nv), dtype=float)
            body_a = int(self.model.geom_bodyid[first_g])
            body_b = int(self.model.geom_bodyid[second_g])
            mujoco.mj_jac(self.model, self.data, jacp_a, None, contact_pos, body_a)
            mujoco.mj_jac(self.model, self.data, jacp_b, None, contact_pos, body_b)
            candidates = []
            seen = set()
            for geom_id, part_info in ((first_g, part_a), (second_g, part_b)):
                if part_info is None or part_info[1] not in FINGER_PARTS:
                    continue
                for meta in self._chain_finger_joints(geom_id):
                    key = (meta['side'], meta['joint'])
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates.append(meta)
            ranked = []
            target_m = float(excess_m) + 0.001
            for meta in candidates:
                sens_m_per_rad = float(escape_dir @ (jacp_a[:, meta['dof']] - jacp_b[:, meta['dof']]))
                escape_mm_per_rad = sens_m_per_rad * 1000.0
                if abs(escape_mm_per_rad) < 0.5:
                    continue
                current_rad = float(self.data.qpos[meta['qpos']])
                lo, hi = meta['limits']
                raw_delta = target_m / sens_m_per_rad
                suggested_delta = float(np.clip(current_rad + raw_delta, lo, hi) - current_rad)
                ranked.append(dict(
                    hand=meta['side'],
                    joint=meta['joint'],
                    current_rad=current_rad,
                    limits_rad=[lo, hi],
                    escape_mm_per_rad=escape_mm_per_rad,
                    suggested_delta_rad=suggested_delta,
                ))
            ranked.sort(key=lambda row: -abs(row['escape_mm_per_rad']))
            return dict(
                part_kind='finger_self_collision' if (part_a is not None and part_b is not None) else 'finger',
                joints=ranked[:3],
            )
        if part_a is not None and part_a[1] == 'palm':
            side = part_a[0]
            shift_m = float(excess_m) + 0.002
            policy = self.document['reference_refinement']
            dt = float(np.median(np.diff(self.clock))) if len(self.clock) > 1 else (1. / 30.)
            max_v = max(float(policy.get('max_wrist_speed_m_s', 2.0)), 1e-3)
            max_a = max(float(policy.get('max_wrist_acceleration_m_s2', 20.0)), 1e-3)
            w_v = math.ceil(shift_m * math.pi / (2. * 0.4 * max_v * dt))
            w_a = math.ceil(math.sqrt(shift_m * (math.pi ** 2) / (2. * 0.4 * max_a)) / dt)
            return dict(
                part_kind='palm_requires_wrist_edit',
                hand=side,
                suggested_wrist_world_delta_m=(escape_dir * shift_m).tolist(),
                recommended_blend_frames=max(8, int(w_v), int(w_a)),
            )
        shift_m = float(excess_m) + 0.002
        return dict(
            part_kind='rigid_body',
            suggested_world_delta_m=(escape_dir * shift_m).tolist(),
        )

    def sample(self, clock):
        hands = {side: (interpolate_pose(self.clock, clock, hand['wrist']),
                        interpolate(self.clock, clock, hand['q']))
                 for side, hand in self.products['hands'].items()}
        objects = {name: interpolate_pose(self.clock, clock, self.object_tracks[name])
                   for name in self.object_joints}
        if self.passive_joint_tracks is not None and len(self.passive_joint_qadr):
            passive = interpolate(self.clock, clock, self.passive_joint_tracks)
        else:
            passive = None
        return hands, objects, passive

    def pose(self, index, tracks):
        import mujoco

        if len(tracks) == 3:
            hands, objects, passive = tracks
        else:
            hands, objects = tracks
            passive = None
        for side, (joint, addresses) in self.hands.items():
            pose, q = hands[side]
            set_free(self.model, self.data, joint, pose[index], native=True)
            self.data.qpos[addresses] = q[index]
        for name, joint in self.object_joints.items():
            set_free(self.model, self.data, joint, objects[name][index], native=True)
        if passive is not None and len(self.passive_joint_qadr):
            self.data.qpos[self.passive_joint_qadr] = passive[index]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

    def penetration_limit(self, first, second):
        a, b = self.owners[first], self.owners[second]
        policy = self.document['reference_refinement']
        calibration = self.document['initial_calibration']
        if a == b and self.mapping.get(a, {}).get('kind') != 'robot':
            return None
        if a in self.static and b in self.static:
            return None
        if a in self.static or b in self.static:
            return resolve_non_hand_penetration_limit(a, b, self.static, policy)
        if self.mapping[a]['kind'] == self.mapping[b]['kind'] == 'robot':
            body = tuple(sorted(int(self.model.geom_bodyid[g]) for g in (first, second)))
            strict = calibration['penetration_tolerance_m']
            return calibration.get('adjacent_hand_penetration_limit_m', strict) if body in self.rubbing else strict
        if 'robot' in (self.mapping[a]['kind'], self.mapping[b]['kind']):
            return policy['contact_penetration_tolerance_m']
        return resolve_non_hand_penetration_limit(a, b, self.static, policy)

    def penetration_sweep(self):
        clock = native_clock(self.clock, float(self.model.opt.timestep))
        tracks = self.sample(clock)
        source_frames = np.asarray(self.products['frames'], dtype=int)
        closest = {}
        part_agg = {}
        for i, time in enumerate(clock):
            self.pose(i, tracks)
            src_frame = int(source_frames[int(np.argmin(np.abs(self.clock - float(time))))])
            for contact in self.data.contact[:self.data.ncon]:
                g1, g2 = map(int, contact.geom)
                a, b = (g1, g2) if g1 <= g2 else (g2, g1)
                if contact.dist >= 0. or a not in self.owners or b not in self.owners:
                    continue
                limit = self.penetration_limit(a, b)
                if limit is None:
                    continue
                if (a, b) not in closest or contact.dist < closest[a, b]['signed_gap_m']:
                    closest[a, b] = dict(reference_time_s=float(time), signed_gap_m=float(contact.dist),
                                         limit_m=float(limit), geoms=[self.model.geom(g).name for g in (a, b)],
                                         entities=[self.owners[a], self.owners[b]])
                excess = -float(contact.dist) - float(limit)
                if excess <= 0.:
                    continue
                if self._actor_sort_key(g1) <= self._actor_sort_key(g2):
                    first_g, second_g = g1, g2
                    escape = -np.asarray(contact.frame[:3], dtype=float)
                else:
                    first_g, second_g = g2, g1
                    escape = np.asarray(contact.frame[:3], dtype=float)
                norm = float(np.linalg.norm(escape))
                if norm > 1e-12:
                    escape = escape / norm
                part_key = (self.actor_label(first_g), self.actor_label(second_g))
                entry = part_agg.get(part_key)
                if entry is None:
                    part_agg[part_key] = dict(
                        actors=[part_key[0], part_key[1]],
                        first_frame=src_frame,
                        last_frame=src_frame,
                        worst_step_index=i,
                        worst_frame=src_frame,
                        reference_time_s=float(time),
                        signed_gap_m=float(contact.dist),
                        limit_m=float(limit),
                        excess_m=float(excess),
                        escape_world_dir=escape,
                        contact_pos=np.asarray(contact.pos, dtype=float).copy(),
                        geom_pair=(first_g, second_g),
                        geoms=[self.model.geom(first_g).name, self.model.geom(second_g).name],
                    )
                else:
                    if src_frame < entry['first_frame']:
                        entry['first_frame'] = src_frame
                    if src_frame > entry['last_frame']:
                        entry['last_frame'] = src_frame
                    if excess > entry['excess_m']:
                        entry.update(
                            worst_step_index=i,
                            worst_frame=src_frame,
                            reference_time_s=float(time),
                            signed_gap_m=float(contact.dist),
                            limit_m=float(limit),
                            excess_m=float(excess),
                            escape_world_dir=escape,
                            contact_pos=np.asarray(contact.pos, dtype=float).copy(),
                            geom_pair=(first_g, second_g),
                            geoms=[self.model.geom(first_g).name, self.model.geom(second_g).name],
                        )
        rows = list(closest.values())
        for row in rows:
            row['excess_m'] = max(0., -row['signed_gap_m'] - row['limit_m'])
        excess = max((row['excess_m'] for row in rows), default=0.)
        part_failures = []
        ranked_parts = sorted(part_agg.values(), key=lambda row: (-row['excess_m'], tuple(row['actors'])))
        for entry in ranked_parts:
            self.pose(entry['worst_step_index'], tracks)
            first_g, second_g = entry['geom_pair']
            hint = self._whitebox_hint(first_g, second_g, entry['contact_pos'], entry['escape_world_dir'], entry['excess_m'])
            part_failures.append(dict(
                actors=entry['actors'],
                affected_frames=[int(entry['first_frame']), int(entry['last_frame'])],
                worst_frame=int(entry['worst_frame']),
                reference_time_s=entry['reference_time_s'],
                signed_gap_m=entry['signed_gap_m'],
                limit_m=entry['limit_m'],
                excess_m=entry['excess_m'],
                escape_world_dir=entry['escape_world_dir'].tolist(),
                geoms=entry['geoms'],
                whitebox_hint=hint,
            ))
        return dict(passed=excess <= 0., native_samples=len(clock),
                    max_penetration_m=max((-row['signed_gap_m'] for row in rows), default=0.),
                    max_excess_m=excess, pairs=rows,
                    failures=[row for row in rows if row['excess_m'] > 0.],
                    part_failures=part_failures)

    def collision_witnesses(self):
        nearest = {}
        for contact in self.data.contact[:self.data.ncon]:
            a, b = map(int, contact.geom)
            key = tuple(sorted((a, b)))
            if key not in nearest or contact.dist < nearest[key][0]:
                direction = np.asarray(contact.frame[:3]).copy()
                delta = contact.dist * direction / 2.
                points = (contact.pos - delta, contact.pos + delta)
                if (a, b) != key:
                    points, direction = points[::-1], -direction
                nearest[key] = float(contact.dist), points, direction
        return nearest

    def pair_gap(self, geoms_a, geoms_b, contacts=None, queried=None):
        """Use certified pruning only; each reported value uses the native shapes."""
        import mujoco

        m, d = self.model, self.data
        contacts = {} if contacts is None else contacts
        queried = {} if queried is None else queried
        pairs = np.array(list(product(geoms_a, geoms_b)), dtype=int)
        if not len(pairs):
            return None
        a, b = pairs.T
        centers = np.linalg.norm(d.geom_xpos[b] - d.geom_xpos[a], axis=1)
        radii = m.geom_rbound[a] + m.geom_rbound[b]
        lower = centers - radii
        lower[(m.geom_rbound[a] <= 0.) | (m.geom_rbound[b] <= 0.)] = -np.inf
        best = None
        segment = np.zeros((2, 3))
        for index in np.argsort(lower, kind='stable'):
            if best is not None and lower[index] > best['min_signed_distance_m']:
                break
            first, second = pairs[index]
            key = tuple(sorted((int(first), int(second))))
            if key not in queried:
                from library.coupling_modes import ordered_geom_distance

                bound = float(centers[index] + radii[index] + 1.)
                segment.fill(np.nan)
                gap = ordered_geom_distance(m, d, key[0], key[1], bound, segment.ravel())
                points = segment.copy()
                direction = points[1] - points[0]
                length = np.linalg.norm(direction)
                if np.isfinite(gap) and gap < bound and length > 0.:
                    direction *= np.copysign(1. / length, gap)
                    row = (gap, points, direction, 'mujoco_native_geomDistance')
                else:
                    row = None
                contact = contacts.get(key)
                if contact is not None and (row is None or contact[0] < row[0]):
                    row = (*contact, 'mujoco_native_contact')
                queried[key] = row
            row = queried[key]
            if row is None:
                continue
            gap, points, direction, method = row
            if (int(first), int(second)) != key:
                points, direction = points[::-1], -direction
            if best is None or gap < best['min_signed_distance_m']:
                best = dict(min_signed_distance_m=gap, geom_ids=[int(first), int(second)],
                            geoms=[m.geom(g).name for g in (first, second)],
                            points_world_m=[point.tolist() for point in points],
                            normal_a_to_b_world=direction.tolist(), method=method)
        return best

    def local_witness(self, row, names, axes):
        row = dict(row)
        object_local, limits = {}, {}
        for index, name in enumerate(names):
            if name not in axes:
                continue
            body = self.bodies[name]
            local = ((np.asarray(row['points_world_m'][index]) - self.data.xpos[body])
                     @ self.data.xmat[body].reshape(3, 3))
            axis, lo, hi = axes[name]
            axial = local @ axis
            object_local[name] = local.tolist()
            limits[name] = [float(axial - lo), float(hi - axial)]
        row['object_local_m'], row['end_clearance_m'] = object_local, limits
        return row

    def probe_pairs(self, *, include_hand_pairs=True):
        rigid = [name for name, row in self.mapping.items() if row['kind'] != 'robot']
        if 'environment' in self.by_entity:
            rigid.append('environment')
        pairs = [(dict(a=a, b=b), self.by_entity[a], self.by_entity[b], (a, b))
                 for a, b in combinations(rigid, 2)]
        if not include_hand_pairs:
            return pairs
        pairs.extend((dict(hand=side, region=digit, entity=name), region['geom_ids'],
                      self.by_entity[name], (None, name))
                     for (side, digit), region in self.regions.items() for name in rigid)
        for side in self.hands:
            for name in rigid:
                if name in self.static:
                    pairs.append((dict(hand=side, entity=name), self.by_entity['hand_' + side],
                                  self.by_entity[name], (None, name)))
        return pairs

    def probe(self, frames, *, include_hand_pairs=True):
        """All-source-frame native extrema with views selected independently."""
        from semantic_grounding import axes_of

        vertices = self.products['semantic_vertices']
        axes = {}
        for name, points in vertices.items():
            axis = axes_of(points)[:, 0]
            coordinates = points @ axis
            axes[name] = axis, coordinates.min(), coordinates.max()
        requested = set(map(int, frames))
        tracks = self.sample(self.clock)
        pairs = self.probe_pairs(include_hand_pairs=include_hand_pairs)
        extrema, measured, rows = {}, set(), []
        for i, time in enumerate(self.clock):
            self.pose(i, tracks)
            contacts, queries, sample = self.collision_witnesses(), {}, []
            frame = int(self.products['frames'][i])
            for index, (identity, first, second, labels) in enumerate(pairs):
                witness = self.pair_gap(first, second, contacts, queries)
                if witness is not None:
                    measured.add(index)
                    best = extrema.get(index)
                    if best is None or witness['min_signed_distance_m'] < best['min_signed_distance_m']:
                        extrema[index] = dict(identity, source_frame=frame, reference_time_s=float(time),
                                               **self.local_witness(witness, labels, axes))
                if i in requested:
                    sample.append(dict(identity, **(self.local_witness(witness, labels, axes)
                                       if witness is not None else dict(status='unmeasured'))))
            if i in requested:
                rows.append(dict(source_frame=frame, reference_time_s=float(time), pairs=sample))
        return dict(source_samples=len(self.clock), pair_extrema=[extrema.get(i, dict(row[0], status='unmeasured'))
                    for i, row in enumerate(pairs)], rows=rows,
                    unmeasured_pairs=[row[0] for i, row in enumerate(pairs) if i not in measured])


def kinematics(document, products):
    policy = document['reference_refinement']
    hands, times = products['hands'], products['time_s']
    frames = np.asarray(products['frames'])
    reports = check_video_wrist_bounds(hands, products['fit']['T_world_camera'])
    dt = np.diff(times)
    for side, hand in hands.items():
        spec = document['robots_by_hand'][side]['limits']
        wrist, raw = hand['wrist'], hand['wrist_raw_video']
        delta = wrist[:, :3, 3] - raw[:, :3, 3]
        correction = Rotation.from_matrix(wrist[:, :3, :3] @ raw[:, :3, :3].transpose(0, 2, 1))
        rates = np.diff(hand['q'], axis=0) / dt[:, None]
        accelerations = np.diff(rates, axis=0) / ((dt[1:] + dt[:-1]) / 2.)[:, None]
        limits = np.array([spec['velocity_rad_s'][name] for name in hand['joint_names']])
        accel_limits = np.array([spec['acceleration_rad_s2'][name] for name in hand['joint_names']])
        row = reports[side]
        wrist_speed = np.diff(wrist[:, :3, 3], axis=0) / dt[:, None]
        midpoint = ((dt[1:] + dt[:-1]) / 2.)[:, None]
        wrist_acceleration = np.diff(wrist_speed, axis=0) / midpoint
        orientations = Rotation.from_matrix(wrist[:, :3, :3])
        angular_speed = (orientations[1:] * orientations[:-1].inv()).as_rotvec() / dt[:, None]
        angular_acceleration = np.diff(angular_speed, axis=0) / midpoint
        measures = dict(max_wrist_speed_m_s=np.linalg.norm(wrist_speed, axis=1),
                        max_wrist_acceleration_m_s2=np.linalg.norm(wrist_acceleration, axis=1),
                        max_wrist_angular_speed_rad_s=np.linalg.norm(angular_speed, axis=1),
                        max_wrist_angular_acceleration_rad_s2=np.linalg.norm(angular_acceleration, axis=1),
                        max_joint_velocity_ratio=np.abs(rates) / limits,
                        max_joint_acceleration_ratio=np.abs(accelerations) / accel_limits)
        row.update(max_wrist_delta_speed_m_s=float(np.linalg.norm(np.diff(delta, axis=0) / dt[:, None], axis=1).max()),
                   max_wrist_delta_angular_speed_rad_s=float(((correction[1:] * correction[:-1].inv()).magnitude() / dt).max()))
        row.update({key: float(value.max(initial=0.)) for key, value in measures.items()})
        checks = {key: policy[key] for key in ('max_wrist_speed_m_s', 'max_wrist_acceleration_m_s2',
                                               'max_wrist_angular_speed_rad_s', 'max_wrist_angular_acceleration_rad_s2')}
        checks.update(max_joint_velocity_ratio=1., max_joint_acceleration_ratio=1.)
        failures = []
        for key, limit in checks.items():
            if row[key] <= limit:
                continue
            values = measures[key]
            samples = len(frames) - len(values) + 1
            worst = np.unravel_index(np.argmax(values), values.shape)
            begin = int(worst[0])
            affected = values.reshape(len(values), -1).max(axis=1) > limit
            edges = np.flatnonzero(np.diff(np.r_[False, affected, False]))
            failure = dict(metric=key, measured=row[key], limit=limit,
                           worst_source_frames=frames[begin:begin + samples].tolist(),
                           affected_source_intervals=[[int(frames[start]), int(frames[end + samples - 2])]
                                                      for start, end in zip(edges[::2], edges[1::2], strict=True)])
            if values.ndim == 2:
                failure['worst_joint'] = hand['joint_names'][worst[1]]
            failures.append(failure)
        row['failures'] = failures
    return dict(passed=all(not value['failures'] for value in reports.values()), hands=reports)


def authored_kinematics(model, document, products, records):
    """Check the same native motor limits in previews and verification."""
    import scene_adapter.adapter as _adapter

    authored = kinematics(document, products)
    phys_doc = document.get('physics') or {}
    emb_doc = document.get('robot_embodiment') or {}
    contact_profile = (
        (phys_doc.get('physics_contact_profile') if isinstance(phys_doc, dict) else None)
        or (emb_doc.get('physics_contact_profile') if isinstance(emb_doc, dict) else None)
    )
    is_r49_profile = str(contact_profile or '').strip() in (
        'sharpa_se_pyrua_r49.v1',
        'sharpa_se_pyrua_r49_v1',
    )
    override_recorded = False
    position_failures = []
    for side, record in records.items():
        limits = _adapter.position_control_limits(model, record['joint_names'], record['actuator_names'])
        bound = products['hands'][side].get('retarget_joint_limits')
        if is_r49_profile:
            if bound is not None:
                bound_arr = np.asarray(bound, dtype=np.float64)
                require(
                    bound_arr.shape == limits.shape and np.isfinite(bound_arr).all(),
                    'RGB IK joint limits must be finite and match assembled joint count',
                )
                if not np.array_equal(bound_arr, limits):
                    override_recorded = True
        else:
            require(bound is None or np.array_equal(bound, limits), 'RGB IK and assembled MuJoCo use different joint limits')
        q = products['hands'][side]['q']
        for column, joint in enumerate(record['joint_names']):
            lower, upper = limits[column]
            excess = np.maximum(lower - q[:, column], q[:, column] - upper)
            index = int(np.argmax(excess))
            if excess[index] > 0.:
                position_failures.append(dict(hand=side, joint=joint, source_frame=int(products['frames'][index]),
                                              measured_rad=float(q[index, column]),
                                              allowed_rad=[float(lower), float(upper)]))
    if is_r49_profile and override_recorded:
        authored['hardware_profile_joint_limits_override'] = True
    authored['joint_position_failures'] = position_failures
    authored['passed'] = authored['passed'] and not position_failures
    return authored
