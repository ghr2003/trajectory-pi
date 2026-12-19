"""Configured robot control identity, wrist impedance and anatomical surfaces."""
from dataclasses import dataclass
import copy
import json
from pathlib import Path
import numpy as np


def collision_geom_ids(model, body, names, side):
    """Select a body's native collision proxies, accepting its assembly namespace."""
    explicit = set(map(int,model.pair_geom1)) | set(map(int,model.pair_geom2))
    ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body
           and (model.geom_contype[g] or model.geom_conaffinity[g] or g in explicit)]
    if not names:
        return ids
    by_name = {model.geom(g).name:g for g in ids}
    if any(name not in by_name and f'{side}__{name}' not in by_name for name in names):
        raise ValueError('Missing configured collision geometry on ' + model.body(body).name)
    return [by_name[name] if name in by_name else by_name[f'{side}__{name}'] for name in names]


def validate_names(names):
    if (not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names)
            or len(names) != len(set(names))):
        raise ValueError('Surface selectors must be distinct nonempty names')


def validate_wrist_drive(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError('wrist_drive must be a mapping when provided')
    mode = value.get('mode')
    if mode == 'weld':
        if set(value) != {'mode'}:
            raise ValueError('weld wrist_drive accepts only mode')
        return {'mode': 'weld'}
    if mode != 'site_position_6dof':
        raise ValueError(f'Unsupported wrist_drive mode: {mode!r}')
    required = {
        'mode',
        'position_kp_n_m',
        'position_kv_n_s_m',
        'rotation_kp_nm_rad',
        'rotation_kv_nm_s_rad',
        'max_force_n',
        'max_torque_nm',
        'gravity_compensation',
    }
    if set(value) != required:
        raise ValueError('site_position_6dof wrist_drive has missing or unknown fields')
    out = {'mode': 'site_position_6dof'}
    for key in (
        'position_kp_n_m',
        'position_kv_n_s_m',
        'rotation_kp_nm_rad',
        'rotation_kv_nm_s_rad',
        'max_force_n',
        'max_torque_nm',
    ):
        raw = value[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not np.isfinite(raw) or float(raw) <= 0:
            raise ValueError(f'wrist_drive.{key} must be a positive finite number')
        out[key] = float(raw)
    if not isinstance(value['gravity_compensation'], bool):
        raise ValueError('wrist_drive.gravity_compensation must be a boolean')
    out['gravity_compensation'] = value['gravity_compensation']
    return out


@dataclass(frozen=True)
class RobotEmbodimentSpec:
    hands: dict
    wrist_time_constant_s: float
    wrist_damping_ratio: float
    wrist_solimp: tuple
    wrist_drive: dict | None = None
    physics_contact_profile: str | None = None

    @classmethod
    def from_dict(cls, value):
        required = {'hands', 'wrist_time_constant_s', 'wrist_damping_ratio', 'wrist_solimp'}
        optional = {'wrist_drive', 'physics_contact_profile'}
        keys = set(value)
        if not (required <= keys <= (required | optional)):
            raise ValueError('RobotEmbodimentSpec has missing or unknown fields')
        profile = value.get('physics_contact_profile')
        if profile is not None:
            from .area_contact_profile import normalize_physics_contact_profile
            profile = normalize_physics_contact_profile(profile)
        hands = copy.deepcopy(value['hands'])
        if not hands or not set(hands) <= {'left', 'right'}:
            raise ValueError('Configure one or two named robot hands')
        for side, hand in hands.items():
            if set(hand) != {'root_body', 'joint_actuator_map', 'contact_surfaces'}:
                raise ValueError(f'{side}: root, joint/actuator map and surfaces required')
            if not isinstance(hand['root_body'], str) or not hand['root_body']:
                raise ValueError('Robot root body must be named')
            mapping = hand['joint_actuator_map']
            if (not mapping or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                                   for k, v in mapping.items()) or len(set(mapping.values())) != len(mapping)):
                raise ValueError('Joint/actuator map must be nonempty and one-to-one')
            surfaces = hand['contact_surfaces']
            if set(surfaces) != {'thumb', 'index', 'middle', 'ring', 'pinky', 'palm'}:
                raise ValueError('Configure all five fingertips and the palm')
            for region, surface in surfaces.items():
                if set(surface) - {'collision_links', 'pad_collision_geom_names'} != {'body', 'collision_geom_names', 'pad_mesh_names', 'shell_mesh_names'}:
                    raise ValueError(f'{side}/{region}: explicit surface selectors required')
                if not isinstance(surface['body'], str) or not surface['body']:
                    raise ValueError('Contact surface body must be named')
                for key in ('collision_geom_names', 'pad_mesh_names', 'shell_mesh_names'):
                    validate_names(surface[key])
                if 'pad_collision_geom_names' in surface:
                    validate_names(surface['pad_collision_geom_names'])
                if bool(surface['pad_mesh_names']) != bool(surface['shell_mesh_names']):
                    raise ValueError('Exposed skin needs skin and occluding-shell selectors')
                links = surface.get('collision_links', {})
                if not isinstance(links,dict):
                    raise ValueError('Additional collision links must be named')
                bodies = {surface['body']}
                for segment, link in links.items():
                    if (not isinstance(segment,str) or not segment or ':' in segment or
                            not isinstance(link,dict) or set(link) != {'body','collision_geom_names'} or
                            not isinstance(link['body'],str) or not link['body'] or link['body'] in bodies):
                        raise ValueError(f'{side}/{region}: invalid or duplicate collision link')
                    validate_names(link['collision_geom_names'])
                    bodies.add(link['body'])
        time, damping = value['wrist_time_constant_s'], value['wrist_damping_ratio']
        imp = np.asarray(value['wrist_solimp'], dtype=float)
        if not np.isfinite([time, damping]).all() or time <= 0 or damping <= 0:
            raise ValueError('Wrist time constant and damping ratio must be positive')
        if (imp.shape != (5,) or not np.isfinite(imp).all() or not 0 <= imp[0] <= imp[1] <= 1
                or imp[2] <= 0 or not 0 < imp[3] < 1 or imp[4] < 1):
            raise ValueError('Invalid wrist impedance parameters')
        wrist_drive = validate_wrist_drive(value.get('wrist_drive'))
        return cls(hands, float(time), float(damping), tuple(imp), wrist_drive, profile)

    @classmethod
    def sharpa_wave(cls, *, physics_contact_profile: str = 'baseline_v1'):
        from .area_contact_profile import build_area_contact_embodiment, normalize_physics_contact_profile
        profile = normalize_physics_contact_profile(physics_contact_profile)
        raw = json.loads(Path(__file__).with_name('sharpa_embodiment.json').read_text())
        if profile in ('sharpa_area_contact_v1', 'sharpa_se_pyrua_r49.v1'):
            raw = build_area_contact_embodiment(raw, profile=profile)
        return cls.from_dict(raw)

    def to_dict(self):
        out = dict(hands=copy.deepcopy(self.hands), wrist_time_constant_s=self.wrist_time_constant_s,
                   wrist_damping_ratio=self.wrist_damping_ratio, wrist_solimp=list(self.wrist_solimp))
        if self.wrist_drive is not None:
            out['wrist_drive'] = copy.deepcopy(self.wrist_drive)
        if self.physics_contact_profile is not None:
            out['physics_contact_profile'] = self.physics_contact_profile
        return out

    def wrist_drive_mode(self):
        if self.wrist_drive is None:
            return 'weld'
        return self.wrist_drive['mode']

    def weld_attributes(self):
        fmt = lambda x: ' '.join(format(float(v), '.17g') for v in x)
        return dict(solref=fmt([self.wrist_time_constant_s, self.wrist_damping_ratio]), solimp=fmt(self.wrist_solimp))

    def wrist_drive_actuator_specs(self, side, site_name, refsite_name):
        if self.wrist_drive_mode() != 'site_position_6dof':
            raise ValueError('wrist_drive_actuator_specs requires site_position_6dof wrist_drive')
        cfg = self.wrist_drive
        fmt = lambda x: ' '.join(format(float(v), '.17g') for v in x)
        pos_kp, pos_kv = fmt([cfg['position_kp_n_m']]), fmt([cfg['position_kv_n_s_m']])
        rot_kp, rot_kv = fmt([cfg['rotation_kp_nm_rad']]), fmt([cfg['rotation_kv_nm_s_rad']])
        pos_rng = fmt([-cfg['max_force_n'], cfg['max_force_n']])
        rot_rng = fmt([-cfg['max_torque_nm'], cfg['max_torque_nm']])
        axes = (
            ('tx', '1 0 0 0 0 0', pos_kp, pos_kv, pos_rng),
            ('ty', '0 1 0 0 0 0', pos_kp, pos_kv, pos_rng),
            ('tz', '0 0 1 0 0 0', pos_kp, pos_kv, pos_rng),
            ('rx', '0 0 0 1 0 0', rot_kp, rot_kv, rot_rng),
            ('ry', '0 0 0 0 1 0', rot_kp, rot_kv, rot_rng),
            ('rz', '0 0 0 0 0 1', rot_kp, rot_kv, rot_rng),
        )
        return [
            dict(
                name=f'{side}_wrist_{suffix}',
                site=site_name,
                refsite=refsite_name,
                gear=gear,
                kp=kp,
                kv=kv,
                ctrllimited='false',
                forcelimited='true',
                forcerange=frange,
            )
            for suffix, gear, kp, kv, frange in axes
        ]

    def pad_geom_names_for_hand(self, side):
        """Return configured elastomer fingertip pad collision geom names for one hand."""
        hand = self.hands[side]
        names = []
        for region, surface in hand['contact_surfaces'].items():
            if region != 'palm' and surface.get('pad_mesh_names'):
                names.extend(surface['collision_geom_names'])
                names.extend(surface.get('pad_collision_geom_names') or ())
        return list(dict.fromkeys(names))

    def hand_for_root(self, root_body):
        selected = [(side, hand) for side, hand in self.hands.items() if hand['root_body'] == root_body]
        if len(selected) != 1:
            raise ValueError('Robot root must identify exactly one configured hand')
        return selected[0]

    def resolve_surfaces(self, model):
        """Resolve every configured surface of each participating compiled hand."""
        import mujoco
        result = {}
        for side, hand in self.hands.items():
            root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand['root_body'])
            if root < 0:
                continue  # The embodiment describes available hands; the scene selects participants.

            def resolve(link):
                body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link['body'])
                if body < 0:
                    raise ValueError(f"Missing configured contact body {side}/{link['body']}")
                ancestor = body
                while ancestor > 0 and ancestor != root:
                    ancestor = int(model.body_parentid[ancestor])
                if ancestor != root:
                    raise ValueError('Contact surface is outside its configured hand')
                try:
                    ids = collision_geom_ids(model,body,link['collision_geom_names'],side)
                except ValueError as exc:
                    raise ValueError(f"Missing configured collision surface {side}/{link['body']}") from exc
                if not ids:
                    raise ValueError(f"Missing configured collision surface {side}/{link['body']}")
                return dict(body_id=body,geom_ids=ids)

            for region, surface in hand['contact_surfaces'].items():
                backing = resolve(surface)
                pad_names = surface.get('pad_collision_geom_names')
                if pad_names:
                    pads = resolve(dict(body=surface['body'], collision_geom_names=pad_names))['geom_ids']
                    primary_ids = list(dict.fromkeys([*backing['geom_ids'], *pads]))
                else:
                    pads = backing['geom_ids'] if surface['pad_mesh_names'] and region != 'palm' else []
                    primary_ids = backing['geom_ids']
                links = {segment:resolve(link) for segment,link in surface.get('collision_links', {}).items()}
                ids = sorted({*primary_ids, *(g for link in links.values() for g in link['geom_ids'])})
                result[(side, region)] = dict(body_id=backing['body_id'],geom_ids=ids,
                    primary_geom_ids=primary_ids,backing_geom_ids=backing['geom_ids'],
                    pad_geom_ids=pads,links=links,spec=copy.deepcopy(surface))
        if not result:
            raise ValueError('No configured robot hand exists in the compiled scene')
        return result

    def adjacent_rubbing_pairs(self, model):
        """Name proximal neighbours from each participating native hand's surface bindings."""
        surfaces = self.resolve_surfaces(model)
        pairs = set()
        digits = ('thumb', 'index', 'middle', 'ring', 'pinky')
        for side in {side for side, _ in surfaces}:
            root = model.body(self.hands[side]['root_body']).id
            descendants = {root}
            for body in range(root+1, model.nbody):
                parent = int(model.body_parentid[body])
                if parent in descendants:
                    descendants.add(body)
                    pairs.add(tuple(sorted((body, parent))))
            for first, second in zip(digits[:-1], digits[1:]):
                a, b = surfaces[(side, first)], surfaces[(side, second)]
                segments = ('pp', 'mp', 'distal')
                a_bodies = {key: link['body_id'] for key, link in a['links'].items()}
                b_bodies = {key: link['body_id'] for key, link in b['links'].items()}
                a_bodies['distal'], b_bodies['distal'] = a['body_id'], b['body_id']
                for i, segment in enumerate(segments):
                    for neighbor in segments[max(0, i - 1):i + 2]:
                        if segment in a_bodies and neighbor in b_bodies:
                            pairs.add(tuple(sorted((a_bodies[segment], b_bodies[neighbor]))))
        return [[model.body(a).name, model.body(b).name] for a,b in sorted(pairs)]
