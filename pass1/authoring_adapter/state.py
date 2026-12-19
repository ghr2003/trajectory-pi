"""Immutable declarations replayed directly from one bound RGB frontend."""
from copy import deepcopy
from hashlib import sha256
import fcntl
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


DIGEST = re.compile(r'[a-f0-9]{64}')
SPEC_SCHEMA = 'scene_authoring_spec.v1'
CHANNELS = ('mesh_edits', 'object_edits', 'hand_edits')
OPERATIONS = (
    ('prune_disconnected', 'anchored_scale', 'scoped_box_scale', 'hinge_bend', 'set_carrier_material'),
    ('pose_holds', 'pose_interpolations', 'pose_offsets', 'pose_smooth', 'pose_kinematic_project'),
    ('wrist_offsets', 'finger_offsets', 'hand_holds', 'hand_interpolations', 'hand_smooth', 'clear_window'),
)
CARRIER_MASS_MIN_KG = 0.02
CARRIER_MASS_MAX_KG = 5.0
CARRIER_DENSITY_WEIGHT_MIN = 0.01
CARRIER_DENSITY_WEIGHT_MAX = 100.0
CARRIER_FRICTION_SCALE_MIN = 0.1
CARRIER_FRICTION_SCALE_MAX = 1.0
_CARRIER_MATERIAL_ALLOWED_KEYS = frozenset((
    'op',
    'mass_kg',
    'default_density_weight',
    'default_surface_friction_scale',
    'default_compliant_contact',
    'part_weights',
    'zones',
    'source_basis',
))
_CARRIER_PART_ALLOWED_KEYS = frozenset(('part', 'density_weight', 'surface_friction_scale', 'compliant_contact'))
_CARRIER_ZONE_ALLOWED_KEYS = frozenset(('bounds_m', 'density_weight', 'surface_friction_scale', 'compliant_contact'))


def _is_finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _normalize_optional_compliant_contact(value, *, context):
    if value is None:
        return None
    from scene_adapter.surface_solver import validate_compliant_contact

    return validate_compliant_contact(value, context=context)


def validate_carrier_material_op(row, *, context='set_carrier_material'):
    """Validate and normalize one set_carrier_material operation."""
    if not isinstance(row, dict) or row.get('op') != 'set_carrier_material':
        raise ValueError(f'{context}: expected a set_carrier_material dict')
    extras = sorted(set(row) - _CARRIER_MATERIAL_ALLOWED_KEYS)
    if extras:
        raise ValueError(
            f'{context}: unexpected field(s) {", ".join(extras)}; '
            f'allowed fields are {sorted(_CARRIER_MATERIAL_ALLOWED_KEYS)}'
        )
    has_mass = 'mass_kg' in row
    has_parts = 'part_weights' in row
    has_zones = 'zones' in row
    has_default_friction = 'default_surface_friction_scale' in row
    has_default_compliant = 'default_compliant_contact' in row
    if not (has_mass or has_parts or has_zones or has_default_friction or has_default_compliant):
        raise ValueError(
            f'{context}: requires at least one of mass_kg, part_weights, zones, '
            'default_surface_friction_scale, or default_compliant_contact'
        )

    normalized = {'op': 'set_carrier_material'}
    any_reduced_friction = False
    any_compliant_contact = False
    if has_mass:
        mass = row['mass_kg']
        if not _is_finite_number(mass) or not (CARRIER_MASS_MIN_KG <= float(mass) <= CARRIER_MASS_MAX_KG):
            raise ValueError(
                f'{context}: mass_kg must be a finite number in [{CARRIER_MASS_MIN_KG}, {CARRIER_MASS_MAX_KG}]'
            )
        normalized['mass_kg'] = float(mass)

    if 'default_density_weight' in row:
        default_w = row['default_density_weight']
        if not _is_finite_number(default_w) or not (
            CARRIER_DENSITY_WEIGHT_MIN <= float(default_w) <= CARRIER_DENSITY_WEIGHT_MAX
        ):
            raise ValueError(
                f'{context}: default_density_weight must be a finite number in '
                f'[{CARRIER_DENSITY_WEIGHT_MIN}, {CARRIER_DENSITY_WEIGHT_MAX}]'
            )
        normalized['default_density_weight'] = float(default_w)

    if has_default_friction:
        default_f = row['default_surface_friction_scale']
        if not _is_finite_number(default_f) or not (
            CARRIER_FRICTION_SCALE_MIN <= float(default_f) <= CARRIER_FRICTION_SCALE_MAX
        ):
            raise ValueError(
                f'{context}: default_surface_friction_scale must be a finite number in '
                f'[{CARRIER_FRICTION_SCALE_MIN}, {CARRIER_FRICTION_SCALE_MAX}]'
            )
        default_f = float(default_f)
        normalized['default_surface_friction_scale'] = default_f
        if default_f < 1.0:
            any_reduced_friction = True

    if has_default_compliant:
        default_cc = _normalize_optional_compliant_contact(
            row['default_compliant_contact'],
            context=f'{context}.default_compliant_contact',
        )
        normalized['default_compliant_contact'] = default_cc
        if default_cc is not None:
            any_compliant_contact = True

    if has_parts:
        raw_parts = row['part_weights']
        if not isinstance(raw_parts, list) or not raw_parts:
            raise ValueError(f'{context}: part_weights must be a non-empty list')
        seen_parts = set()
        clean_parts = []
        for idx, item in enumerate(raw_parts):
            if not isinstance(item, dict):
                raise ValueError(
                    f'{context}.part_weights[{idx}]: must be a dict with part and '
                    'at least one of density_weight, surface_friction_scale, or compliant_contact'
                )
            item_extras = sorted(set(item) - _CARRIER_PART_ALLOWED_KEYS)
            if item_extras:
                raise ValueError(
                    f'{context}.part_weights[{idx}]: unexpected field(s) {", ".join(item_extras)}; '
                    f'allowed fields are {sorted(_CARRIER_PART_ALLOWED_KEYS)}'
                )
            if 'part' not in item:
                raise ValueError(f'{context}.part_weights[{idx}]: requires part')
            if (
                'density_weight' not in item
                and 'surface_friction_scale' not in item
                and 'compliant_contact' not in item
            ):
                raise ValueError(
                    f'{context}.part_weights[{idx}]: requires at least one of '
                    'density_weight, surface_friction_scale, or compliant_contact'
                )
            part = item['part']
            if not isinstance(part, str) or not part.strip():
                raise ValueError(f'{context}.part_weights[{idx}]: part must be a non-empty string')
            if part in seen_parts:
                raise ValueError(f'{context}.part_weights[{idx}]: duplicate part {part!r}')
            clean_item = {'part': part}
            if 'density_weight' in item:
                weight = item['density_weight']
                if not _is_finite_number(weight) or not (
                    CARRIER_DENSITY_WEIGHT_MIN <= float(weight) <= CARRIER_DENSITY_WEIGHT_MAX
                ):
                    raise ValueError(
                        f'{context}.part_weights[{idx}]: density_weight must be a finite number in '
                        f'[{CARRIER_DENSITY_WEIGHT_MIN}, {CARRIER_DENSITY_WEIGHT_MAX}]'
                    )
                clean_item['density_weight'] = float(weight)
            if 'surface_friction_scale' in item:
                fscale = item['surface_friction_scale']
                if not _is_finite_number(fscale) or not (
                    CARRIER_FRICTION_SCALE_MIN <= float(fscale) <= CARRIER_FRICTION_SCALE_MAX
                ):
                    raise ValueError(
                        f'{context}.part_weights[{idx}]: surface_friction_scale must be a finite number in '
                        f'[{CARRIER_FRICTION_SCALE_MIN}, {CARRIER_FRICTION_SCALE_MAX}]'
                    )
                fscale = float(fscale)
                clean_item['surface_friction_scale'] = fscale
                if fscale < 1.0:
                    any_reduced_friction = True
            if 'compliant_contact' in item:
                cc = _normalize_optional_compliant_contact(
                    item['compliant_contact'],
                    context=f'{context}.part_weights[{idx}].compliant_contact',
                )
                clean_item['compliant_contact'] = cc
                if cc is not None:
                    any_compliant_contact = True
            seen_parts.add(part)
            clean_parts.append(clean_item)
        normalized['part_weights'] = clean_parts

    if has_zones:
        raw_zones = row['zones']
        if not isinstance(raw_zones, list) or not raw_zones:
            raise ValueError(f'{context}: zones must be a non-empty list')
        clean_zones = []
        for idx, item in enumerate(raw_zones):
            if not isinstance(item, dict):
                raise ValueError(
                    f'{context}.zones[{idx}]: must be a dict with bounds_m and '
                    'at least one of density_weight, surface_friction_scale, or compliant_contact'
                )
            item_extras = sorted(set(item) - _CARRIER_ZONE_ALLOWED_KEYS)
            if item_extras:
                raise ValueError(
                    f'{context}.zones[{idx}]: unexpected field(s) {", ".join(item_extras)}; '
                    f'allowed fields are {sorted(_CARRIER_ZONE_ALLOWED_KEYS)}'
                )
            if 'bounds_m' not in item:
                raise ValueError(f'{context}.zones[{idx}]: requires bounds_m')
            if (
                'density_weight' not in item
                and 'surface_friction_scale' not in item
                and 'compliant_contact' not in item
            ):
                raise ValueError(
                    f'{context}.zones[{idx}]: requires at least one of '
                    'density_weight, surface_friction_scale, or compliant_contact'
                )
            bounds = item['bounds_m']
            if (not isinstance(bounds, (list, tuple)) or len(bounds) != 3
                    or any(not isinstance(axis, (list, tuple)) or len(axis) != 2
                           or not _is_finite_number(axis[0]) or not _is_finite_number(axis[1])
                           or float(axis[0]) >= float(axis[1]) for axis in bounds)):
                raise ValueError(
                    f'{context}.zones[{idx}]: bounds_m must be 3 ordered finite [lo, hi] intervals with lo < hi'
                )
            clean_item = {'bounds_m': [[float(axis[0]), float(axis[1])] for axis in bounds]}
            if 'density_weight' in item:
                weight = item['density_weight']
                if not _is_finite_number(weight) or not (
                    CARRIER_DENSITY_WEIGHT_MIN <= float(weight) <= CARRIER_DENSITY_WEIGHT_MAX
                ):
                    raise ValueError(
                        f'{context}.zones[{idx}]: density_weight must be a finite number in '
                        f'[{CARRIER_DENSITY_WEIGHT_MIN}, {CARRIER_DENSITY_WEIGHT_MAX}]'
                    )
                clean_item['density_weight'] = float(weight)
            if 'surface_friction_scale' in item:
                fscale = item['surface_friction_scale']
                if not _is_finite_number(fscale) or not (
                    CARRIER_FRICTION_SCALE_MIN <= float(fscale) <= CARRIER_FRICTION_SCALE_MAX
                ):
                    raise ValueError(
                        f'{context}.zones[{idx}]: surface_friction_scale must be a finite number in '
                        f'[{CARRIER_FRICTION_SCALE_MIN}, {CARRIER_FRICTION_SCALE_MAX}]'
                    )
                fscale = float(fscale)
                clean_item['surface_friction_scale'] = fscale
                if fscale < 1.0:
                    any_reduced_friction = True
            if 'compliant_contact' in item:
                cc = _normalize_optional_compliant_contact(
                    item['compliant_contact'],
                    context=f'{context}.zones[{idx}].compliant_contact',
                )
                clean_item['compliant_contact'] = cc
                if cc is not None:
                    any_compliant_contact = True
            clean_zones.append(clean_item)
        normalized['zones'] = clean_zones

    if 'source_basis' in row:
        basis = row['source_basis']
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError(f'{context}: source_basis must be a non-empty string')
        normalized['source_basis'] = basis.strip()
    elif any_reduced_friction or any_compliant_contact:
        raise ValueError(
            f'{context}: source_basis must be a non-empty string describing visual/physical material '
            'evidence whenever any surface_friction_scale < 1.0 or compliant_contact is configured'
        )

    return normalized


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def digest(value):
    return sha256(canonical(value)).hexdigest()


def atomic_bytes(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    temporary.replace(path)


def empty_spec():
    return dict(schema=SPEC_SCHEMA, mesh_edits={}, object_edits={}, hand_edits={},
                semantic_spec={'entities': {}})


def initial_state(scope):
    return {'scope': deepcopy(scope), 'spec': empty_spec()}


def validate_spec(spec, entities=None, hands=None):
    if not isinstance(spec, dict) or set(spec) != {'schema', 'semantic_spec', *CHANNELS} or spec['schema'] != SPEC_SCHEMA:
        raise ValueError(f'Expected a complete {SPEC_SCHEMA} with all edit channels and semantic_spec')
    semantic = spec['semantic_spec']
    if not isinstance(semantic, dict) or set(semantic) != {'entities'} or not isinstance(semantic['entities'], dict):
        raise ValueError('Declare semantics as free entities keyed to phase lists')
    for channel, allowed, targets in zip(CHANNELS, OPERATIONS, (entities, entities, hands), strict=True):
        table = spec[channel]
        if (not isinstance(table, dict) or any(not isinstance(name, str) or not name for name in table)
                or targets is not None and not set(table) <= set(targets)):
            raise ValueError(f'{channel} must be keyed by known entities or hands')
        for name, operations in table.items():
            if not isinstance(operations, list) or any(not isinstance(row, dict) or row.get('op') not in allowed
                                                       for row in operations):
                raise ValueError(f'{channel} requires a list of explicit operations')
            if channel == 'mesh_edits':
                seen_material = False
                for idx, row in enumerate(operations):
                    if row['op'] == 'set_carrier_material':
                        if seen_material:
                            raise ValueError(
                                f'mesh_edits.{name}: at most one set_carrier_material operation is permitted per entity'
                            )
                        validate_carrier_material_op(row, context=f'mesh_edits.{name}[{idx}]')
                        seen_material = True
                    elif seen_material:
                        raise ValueError(
                            f'mesh_edits.{name}[{idx}]: set_carrier_material must be ordered after geometric mesh operations'
                        )
    canonical(spec)
    return spec


def trajectory_order(spec):
    """Resolve named object dependencies before applying relative edits."""
    objects = spec['object_edits']
    completed, visiting = set(), set()

    def resolve(entity):
        if entity in completed:
            return
        if entity in visiting:
            raise ValueError('Relative object edits form a dependency cycle')
        visiting.add(entity)
        for row in objects[entity]:
            target = row.get('relative_to_entity')
            if target in objects and target != entity:
                yield from resolve(target)
        for row in objects[entity]:
            yield 'object_edits', entity, row
        visiting.remove(entity)
        completed.add(entity)

    for entity in sorted(objects):
        yield from resolve(entity)
    for hand, rows in sorted(spec['hand_edits'].items()):
        for row in rows:
            yield 'hand_edits', hand, row


class AuthoringStates:
    def __init__(self, folder, scope):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.scope = deepcopy(scope)
        self.source = self.commit(empty_spec(), select=False)

    def path(self, state_ref):
        if not isinstance(state_ref, str) or not DIGEST.fullmatch(state_ref):
            raise ValueError('state_ref must be a SHA-256 authoring state identifier')
        return self.folder / f'{state_ref}.json'

    def read(self, state_ref=None):
        active = self.folder / 'CURRENT'
        ref = state_ref if state_ref is not None else active.read_text().strip() if active.exists() else self.source
        path = self.path(ref)
        if not path.is_file():
            raise ValueError('Unknown authoring state for this session')
        raw = path.read_bytes()
        state = json.loads(raw)
        if sha256(raw).hexdigest() != ref or state['scope'] != self.scope:
            raise ValueError('Authoring state identity no longer matches this session')
        return ref, state

    def commit(self, spec, *, select=True):
        content = canonical({'scope': self.scope, 'spec': validate_spec(spec)})
        ref = sha256(content).hexdigest()
        path = self.path(ref)
        with (self.folder / 'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                atomic_bytes(path, content)
            if path.read_bytes() != content:
                raise ValueError('Immutable authoring state has changed')
            if select:
                atomic_bytes(self.folder / 'CURRENT', ref.encode())
        return ref
