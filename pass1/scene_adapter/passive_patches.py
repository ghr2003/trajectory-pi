"""Zero-DOF compliant contact skins, with explicit native anisotropic pairs."""
from xml.etree import ElementTree as ET
import math
import numpy as np
from .authored_geometry import check_name
from .surface_solver import validate_solver, contact_attributes


def validate_passive_patches(spec):
    """Validate installed SI geometry and declared contact material parameters."""
    required = {'bases_m', 'direction', 'length_m', 'radius_m', 'mass_per_element_kg',
                'contact_margin_m', 'surface_solver', 'surface_friction', 'rgba', 'source_basis'}
    if not isinstance(spec, dict) or set(spec) != required:
        raise ValueError('Specify the zero-DOF passive patch geometry, contact material and source basis')
    if not isinstance(spec['source_basis'], str) or not spec['source_basis'].strip():
        raise ValueError('Passive patch source basis must be nonempty')
    validate_solver(spec['surface_solver'])
    friction = np.asarray(spec['surface_friction'])
    if friction.shape != (5,) or friction.dtype.kind not in 'fiu' or not np.isfinite(friction).all() or np.any(friction < 0):
        raise ValueError('Surface friction needs [tangent1, tangent2, torsional_m, rolling1_m, rolling2_m]')
    vectors = []
    for field in ('bases_m', 'direction', 'rgba'):
        vector = np.asarray(spec[field])
        if vector.dtype.kind not in 'iuf' or not np.isfinite(vector).all():
            raise ValueError('Expected finite numeric passive patch coordinates: ' + field)
        vectors.append(vector.astype(float))
    bases, axis, rgba = vectors
    if (bases.ndim != 2 or bases.shape[1] != 3 or len(bases) < 1
            or len(np.unique(bases, axis=0)) != len(bases)
            or axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1.0, rtol=0, atol=1e-8)
            or rgba.shape != (4,) or ((rgba < 0) | (rgba > 1)).any()):
        raise ValueError('Invalid passive patch local placement, direction or color')
    for key in ('length_m', 'radius_m', 'mass_per_element_kg'):
        if type(spec[key]) not in (float, int) or not math.isfinite(spec[key]) or spec[key] <= 0:
            raise ValueError('Expected a positive finite passive patch quantity: ' + key)
    margin = spec['contact_margin_m']
    if type(margin) not in (float, int) or not math.isfinite(margin) or margin < 0:
        raise ValueError('Contact margin must be finite nonnegative metres')
    diameter = 2 * spec['radius_m']
    for index, base in enumerate(bases):
        delta = bases[index+1:] - base
        axial = delta @ axis
        transverse = np.linalg.norm(delta - axial[:, None] * axis, axis=1)
        axial_gap = np.maximum(np.abs(axial) - spec['length_m'], 0.)
        if np.any(np.hypot(transverse, axial_gap) < diameter * (1. - 1e-12)):
            raise ValueError('Passive capsule surfaces overlap at the undeformed initial state')
    return bases, axis, rgba


def add_passive_patches(tree, body, entity, spec, fmt):
    """Attach capsule mass to fixed children; compliance belongs to contact constraints.

    Call finalize_passive_contacts after assembling every scene geometry. The
    five friction coefficients refer to MuJoCo's generated contact tangents,
    not an assumed world or brush-fiber direction.
    """
    check_name(entity)
    bases, axis, rgba = validate_passive_patches(spec)
    contact = contact_attributes(tree, spec['surface_solver'], fmt)
    coefficients = np.asarray(spec['surface_friction'])
    # Dynamic contacts must use the same material even before explicit pairs
    # are assembled. Their isotropic projection is replaced by the pair table.
    isotropic = [max(coefficients[:2]), coefficients[2], max(coefficients[3:])]
    names = []
    for index, base in enumerate(bases):
        name = f'rgb_patch_{entity}_{index:03d}'
        child = ET.SubElement(body, 'body', name=name, pos=fmt(base))
        geom_name = name + '_surface'
        ET.SubElement(child, 'geom', name=geom_name, type='capsule',
                      fromto=fmt(np.r_[np.zeros(3), axis * spec['length_m']]), size=str(spec['radius_m']),
                      mass=str(spec['mass_per_element_kg']), friction=fmt(isotropic), condim='6',
                      margin=str(spec['contact_margin_m']), rgba=fmt(rgba),
                      contype='1', conaffinity='1', **contact)
        names.append(geom_name)
    return names


def finalize_passive_contacts(tree, patch_records, fmt):
    """Add native pairs for all eligible external contacts once XML is complete.

    patch_records contains (geom_names, material_spec) for each installed skin.
    Native geom classes, collision masks, welded bodies, parent filtering and
    explicit body exclusions are respected; existing pair overrides fail.
    """
    if not patch_records:
        return []
    materials = {}
    for names, spec in patch_records:
        validate_passive_patches(spec)
        for name in names:
            if name in materials:
                raise ValueError('Duplicate compliant geometry: ' + name)
            materials[name] = spec
    defaults = {'main': {'contype': '1', 'conaffinity': '1'}}

    def collect_defaults(node, inherited):
        name = node.get('class', 'main')
        attributes = dict(inherited)
        geom = node.find('geom')
        if geom is not None:
            attributes.update(geom.attrib)
        defaults[name] = attributes
        for child in node.findall('default'):
            collect_defaults(child, attributes)

    for default in tree.findall('default'):
        collect_defaults(default, defaults['main'])
    world = tree.find('worldbody')
    if world is None:
        raise ValueError('Compliant contacts require a worldbody')
    geometry = {}
    welded_parents = {'world': None}

    def walk(body, welded, inherited_class, owning_body):
        body_name = body.get('name', owning_body) if body.tag != 'frame' else owning_body
        if body.find('joint') is not None or body.find('freejoint') is not None or body.get('mocap') == 'true':
            welded_parents[body_name] = welded
            welded = body_name
        child_class = body.get('childclass', inherited_class)
        for geom in body.findall('geom'):
            attributes = dict(defaults[geom.get('class', child_class)], **geom.attrib)
            name = geom.get('name')
            if name is None:
                if int(attributes['contype']) or int(attributes['conaffinity']):
                    raise ValueError('Every collidable geometry needs a name for compliant material pairs')
                continue
            if name in geometry:
                raise ValueError('Duplicate geometry name: ' + name)
            geometry[name] = (attributes, welded, body_name)
        for child in body:
            if child.tag in ('body', 'frame'):
                walk(child, welded, child_class, body_name)

    walk(world, 'world', 'main', 'world')
    if not set(materials) <= set(geometry):
        raise ValueError('Compliant material references absent geometry')
    contact = tree.find('contact')
    if contact is None:
        contact = ET.SubElement(tree, 'contact')
    excluded = {frozenset((x.attrib['body1'], x.attrib['body2'])) for x in contact.findall('exclude')}
    existing = {frozenset((x.attrib['geom1'], x.attrib['geom2'])) for x in contact.findall('pair')}
    option = tree.find('option')
    flags = None if option is None else option.find('flag')
    filter_parent = flags is None or flags.get('filterparent', 'enable') != 'disable'
    added = []
    seen = set()
    for first, spec in materials.items():
        a, wa, ba = geometry[first]
        for second, (b, wb, bb) in geometry.items():
            key = frozenset((first, second))
            if wa == wb or key in seen or frozenset((ba, bb)) in excluded:
                continue
            if filter_parent and wa != 'world' and wb != 'world' and (welded_parents[wa] == wb or welded_parents[wb] == wa):
                continue
            if not (int(a['contype']) & int(b['conaffinity']) or int(b['contype']) & int(a['conaffinity'])):
                continue
            seen.add(key)
            if key in existing:
                raise ValueError('Compliant material conflicts with an existing explicit contact pair')
            selected = spec
            if second in materials:
                other = materials[second]
                priority, other_priority = spec['surface_solver']['priority'], other['surface_solver']['priority']
                if other_priority > priority:
                    selected = other
                elif other_priority == priority and any(spec[k] != other[k] for k in ('surface_solver', 'surface_friction', 'contact_margin_m')):
                    raise ValueError('Equal-priority contacting compliant materials must agree on pair parameters')
            attributes = contact_attributes(tree, selected['surface_solver'], fmt)
            attributes.pop('priority')  # Priority is a geom property, not a pair property.
            name = f'rgb_compliant_pair_{len(added):06d}'
            ET.SubElement(contact, 'pair', name=name, geom1=first, geom2=second, condim='6',
                          friction=fmt(selected['surface_friction']), margin=str(selected['contact_margin_m']),
                          gap='0', **attributes)
            added.append(name)
    return added
