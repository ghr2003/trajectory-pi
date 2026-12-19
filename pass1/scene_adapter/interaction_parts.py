"""Resolve authored part references to the current compiled model, without stepping."""
import hashlib
import copy
import json

import numpy as np


def _names(values, label):
    if (not isinstance(values, list) or not values
            or not all(isinstance(x, str) and x.strip() for x in values)
            or len(set(values)) != len(values)):
        raise ValueError(f'{label} needs distinct nonempty names')


def _numbers(values, shape, label):
    data = np.asarray(values)
    if data.shape != shape or data.dtype.kind not in 'fiu' or not np.isfinite(data).all():
        raise ValueError(f'{label} needs finite numeric values of shape {shape}')
    return data.astype(float)


def validate_parts(parts):
    if not isinstance(parts, dict) or not parts:
        raise ValueError('Declare a nonempty dictionary of parts')
    for alias, part in parts.items():
        if not isinstance(alias, str) or not alias.strip() or not isinstance(part, dict):
            raise ValueError('Each part needs a name and an object')
        kind = part.get('kind')
        allowed = {'kind', 'entity'}
        if kind == 'hand':
            allowed.add('contact_regions')
            _names(part.get('contact_regions'), 'contact_regions')
        elif kind in ('rigid_region', 'surface'):
            allowed.update(('bounds_local_m', 'geom_names'))
            if 'geom_names' in part:
                _names(part['geom_names'], 'geom_names')
            if 'bounds_local_m' in part:
                lo, hi = _numbers(part['bounds_local_m'], (2, 3), 'bounds_local_m')
                if np.any(lo >= hi):
                    raise ValueError('Part bounds must enclose a positive local volume')
            if kind == 'surface':
                allowed.add('normal_local')
                normal = _numbers(part.get('normal_local'), (3,), 'normal_local')
                if not np.isclose(np.linalg.norm(normal), 1., rtol=0, atol=1e-6):
                    raise ValueError('Surface normal must be a unit vector')
        else:
            raise ValueError(f'Unknown part kind {kind!r}')
        if not isinstance(part.get('entity'), str) or not part['entity'].strip():
            raise ValueError('Part must reference a named scene entity')
        if set(part) - allowed:
            raise ValueError(f'Unsupported fields on {alias}: {sorted(set(part) - allowed)}')
    return parts


def _rotation(quat):
    import mujoco
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, quat)
    return result.reshape(3, 3)


def _under(model, child, parent):
    while child > 0 and child != parent:
        child = int(model.body_parentid[child])
    return child == parent


def geometry_contract(bundle, model=None):
    """Load the immutable native geometry contract directly from ReferenceBundle."""
    from frontend.components import checked, read
    if bundle['schema'] != 'reference_bundle.v1' or bundle['status'] != 'prepared':
        raise ValueError('Contact geometry requires a prepared ReferenceBundle')
    contract = read(checked(bundle['artifacts']['whole_hand_contract']))
    if contract['schema'] != 'reference_bundle.evaluation_geometry.v1':
        raise ValueError('Contact regions require the unified native geometry contract')
    encoded=json.dumps({key:value for key,value in contract.items() if key!='contract_id'},
                       sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest()!=contract['contract_id']:
        raise ValueError('Contact geometry contract content identity changed')
    if contract['model_sha256'] != bundle['compiled_model_sha256']:
        raise ValueError('Contact geometry contract belongs to another model')
    if model is not None:
        try:
            from library.model import hash_compiled_model
        except ModuleNotFoundError:
            import pass1  # noqa: F401
            from library.model import hash_compiled_model
        actual = hash_compiled_model(model)
        if actual != contract['model_sha256']:
            raise ValueError('Contact native compiled model identity differs')
    return contract


def contact_region_inventory(bundle, model=None):
    """Read all participating canonical side_region names from the native contract."""
    from .embodiment import RobotEmbodimentSpec
    contract = geometry_contract(bundle, model)
    policy=contract['contact_role_policy'];inventory=policy['geom_bindings'];regions=policy['regions']
    embodiment=RobotEmbodimentSpec.from_dict(contract['robot_embodiment'])
    expected={side+'_'+region for side in contract['hands']
              for region in ('thumb','index','middle','ring','pinky','palm')}
    robot_regions={key for key,value in regions.items()
                   if contract['entities'][value['entity_id']]['kind']=='robot'}
    if robot_regions!=expected:
        raise ValueError('Canonical contact regions must include all participating fingers and palms')
    for key,region in regions.items():
        ids=region['geom_ids']
        if not ids or len(set(ids))!=len(ids) or any(type(i) is not int or not 0<=i<len(inventory) for i in ids):
            raise ValueError('Contact region has invalid native geometry IDs: '+key)
        if region['geom_names']!=[inventory[i]['name'] for i in ids if inventory[i]['name']]:
            raise ValueError('Contact region names differ from native inventory: '+key)
        primary=region.get('primary_geom_ids',ids)
        pads=region.get('pad_geom_ids',[])
        links=region.get('link_geom_ids',{})
        if (not set(pads) <= set(primary) or
                set(primary) | {g for link in links.values() for g in link} != set(ids)):
            raise ValueError('Contact region subsets differ from its collision domain: '+key)
    if model is not None:
        surfaces=embodiment.resolve_surfaces(model)
        if {side for side,_ in surfaces}!=set(contract['hands']):
            raise ValueError('Native participating hands differ from the contact contract')
        for side in contract['hands']:
            for region in ('thumb','index','middle','ring','pinky','palm'):
                frozen=regions[side+'_'+region]; resolved=surfaces[(side,region)]
                if (set(frozen['geom_ids']) != set(resolved['geom_ids']) or
                        ('pad_geom_ids' in frozen and frozen['pad_geom_ids'] != resolved['pad_geom_ids']) or
                        ('primary_geom_ids' in frozen and frozen['primary_geom_ids'] != resolved['primary_geom_ids']) or
                        ('link_geom_ids' in frozen and frozen['link_geom_ids'] !=
                         {segment:link['geom_ids'] for segment,link in resolved['links'].items()})):
                    raise ValueError('Native surface differs from the frozen contact region')
    return copy.deepcopy(regions)


def _clipped_hull(vertices, selection):
    """Extrema of the actual convex solid intersected with an entity-frame box."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    if selection is None:
        return low, high
    lower, upper = np.maximum(low, selection[0]), np.minimum(high, selection[1])
    if np.any(lower >= upper):
        return None
    if np.array_equal(lower, low) and np.array_equal(upper, high):
        return low, high
    # Solve in unit asset coordinates so conversion of the scene's length unit
    # does not change the linear program's conditioning.
    span = high - low
    hull = ConvexHull((vertices - low) / span)
    box = np.column_stack(((lower - low) / span, (upper - low) / span))
    extrema = []
    for direction in np.vstack((np.eye(3), -np.eye(3))):
        solution = linprog(direction, A_ub=hull.equations[:, :3],
                           b_ub=-hull.equations[:, 3], bounds=box, method='highs')
        if solution.status == 2:
            return None
        if not solution.success:
            raise ValueError('Could not resolve the intersection with physical geometry')
        extrema.append(solution.fun)
    lower, upper = np.asarray(extrema[:3]), -np.asarray(extrema[3:])
    return (low + span * lower, low + span * upper) if np.all(lower < upper) else None


def _geom_bounds(model, geom, root, selection, data):
    """Bounds of selected collision material, including MuJoCo's mesh frame."""
    import mujoco
    root_rotation = data.xmat[root].reshape(3, 3)
    pos = (data.geom_xpos[geom] - data.xpos[root]) @ root_rotation
    rot = root_rotation.T @ data.geom_xmat[geom].reshape(3, 3)
    kind = model.geom_type[geom]
    types = mujoco.mjtGeom
    size = model.geom_size[geom]
    if kind == types.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start+count] @ rot.T + pos
        return _clipped_hull(vertices, selection)
    if kind == types.mjGEOM_BOX:
        from itertools import product
        vertices = (np.array(list(product((-1, 1), repeat=3))) * size) @ rot.T + pos
        return _clipped_hull(vertices, selection)
    elif kind == types.mjGEOM_SPHERE:
        extent = np.repeat(size[0], 3)
    elif kind == types.mjGEOM_CAPSULE:
        extent = size[0] + np.abs(rot[:, 2]) * size[1]
    elif kind == types.mjGEOM_CYLINDER:
        extent = np.linalg.norm(rot[:, :2], axis=1) * size[0] + np.abs(rot[:, 2]) * size[1]
    elif kind == types.mjGEOM_ELLIPSOID:
        extent = np.linalg.norm(rot * size, axis=1)
    else:
        raise ValueError('Part needs bounded mesh or primitive collision geometry')
    low, high = pos - extent, pos + extent
    if selection is None or (np.all(selection[0] <= low) and np.all(selection[1] >= high)):
        return low, high
    if np.any(np.maximum(low, selection[0]) >= np.minimum(high, selection[1])):
        return None
    raise ValueError('Partial body-local crop of a curved primitive needs an explicit collision mesh')


def resolve_parts(parts, bundle, model, data):
    """Bind regions in the current native state of the same ReferenceBundle model."""
    validate_parts(parts)
    contract = geometry_contract(bundle, model)
    policy = contract['contact_role_policy']
    regions = contact_region_inventory(bundle)
    from .embodiment import RobotEmbodimentSpec
    embodiment = RobotEmbodimentSpec.from_dict(contract['robot_embodiment'])
    surfaces = embodiment.resolve_surfaces(model)
    inventory = policy['geom_bindings']
    if len(inventory) != model.ngeom:
        raise ValueError('Native geometry inventory differs from the compiled whole-hand contract')
    for i, item in enumerate(inventory):
        if (item['id'] != i or (item.get('name') or '') != (model.geom(i).name or '')
                or item['body'] != model.body(int(model.geom_bodyid[i])).name):
            raise ValueError(f'Native geometry order or body differs at geom {i}')
    entities = contract['entities']
    result = {}
    for alias, part in parts.items():
        kind, entity = part['kind'], part['entity']
        expected = {'hand': {'robot'}, 'rigid_region': {'free', 'static'}, 'surface': {'free', 'static'}}[kind]
        if entities[entity]['kind'] not in expected:
            raise ValueError(f'{alias} has an incompatible entity kind')
        body_name = entities[entity]['body_name']
        body = model.body(body_name).id
        eligible = {i for i in range(model.ngeom) if _under(model, int(model.geom_bodyid[i]), body)
                    and (model.geom_contype[i] or model.geom_conaffinity[i])}
        record = dict(kind=kind, entity=entity, body_name=body_name, body_id=body)
        if kind == 'hand':
            groups = {}
            for name in part['contact_regions']:
                region = regions.get(name)
                if region is None or region['entity_id'] != entity:
                    raise ValueError(f'{alias}: hand region {name!r} is not bound to {entity}')
                groups[name] = sorted(eligible.intersection(region['geom_ids']))
                if not groups[name]:
                    raise ValueError(f'{alias}: hand region {name!r} has no collision geometry')
            ids = sorted(set().union(*groups.values()))
            surface_specs = {}
            primary_regions = {}
            pad_regions = {}
            backing_regions = {}
            for name, selected in groups.items():
                matches = [surface for surface in surfaces.values() if set(selected) == set(surface['geom_ids'])]
                if len(matches) == 1:
                    surface_specs[name] = matches[0]['spec']
                    primary_regions[name] = matches[0]['primary_geom_ids']
                    pad_regions[name] = matches[0]['pad_geom_ids']
                    backing_regions[name] = matches[0].get('backing_geom_ids', matches[0]['primary_geom_ids'])
            record.update(contact_regions=groups,surface_specs=surface_specs,primary_regions=primary_regions,
                          pad_regions=pad_regions,backing_regions=backing_regions,point_local_m=[0., 0., 0.])
        else:
            if 'geom_names' in part:
                by_name = {model.geom(i).name: i for i in eligible}
                if not set(part['geom_names']) <= by_name.keys():
                    raise ValueError(f'{alias}: selected geom missing from entity collision geometry')
                eligible = {by_name[name] for name in part['geom_names']}
            clipped = {}
            selection = part.get('bounds_local_m')
            for i in sorted(eligible):
                intersection = _geom_bounds(model, i, body, selection, data)
                if intersection is not None:
                    clipped[i] = intersection
            if not clipped:
                raise ValueError(f'{alias}: region does not overlap bounded collision geometry')
            bounds = np.array(list(clipped.values()))
            lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
            record.update(bounds_local_m=[lo.tolist(), hi.tolist()],
                          selection_bounds_local_m=selection,
                          point_local_m=((hi + lo) / 2).tolist(), scale_m=float(np.linalg.norm(hi - lo)))
            ids = sorted(clipped)
            if kind == 'surface':
                record['normal_local'] = list(part['normal_local'])
        record.update(geom_ids=ids, geom_names=[model.geom(i).name for i in ids],
                      articulated=any(model.body_weldid[model.geom_bodyid[i]] != model.body_weldid[body] for i in ids))
        result[alias] = record
    return result
