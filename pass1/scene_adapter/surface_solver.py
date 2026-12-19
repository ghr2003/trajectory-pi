"""Native solver parameters for explicitly configured rigid and 0-DOF compliant contacts."""
import math
import numpy as np


COMPLIANT_TIME_CONSTANT_MIN_S = 0.004
COMPLIANT_TIME_CONSTANT_MAX_S = 0.25
COMPLIANT_DAMPING_RATIO_MIN = 0.5
COMPLIANT_DAMPING_RATIO_MAX = 4.0
COMPLIANT_IMPEDANCE_MIN = 0.05
COMPLIANT_IMPEDANCE_MAX = 0.9999
COMPLIANT_WIDTH_MIN_M = 0.0002
COMPLIANT_WIDTH_MAX_M = 0.05
COMPLIANT_POWER_MIN = 1.0
COMPLIANT_POWER_MAX = 10.0
COMPLIANT_MARGIN_MAX_M = 0.005
SOFT_LAYER_THICKNESS_MIN_M = 0.0005
SOFT_LAYER_THICKNESS_MAX_M = 0.005

_COMPLIANT_ALLOWED_KEYS = frozenset((
    'soft_layer_thickness_m',
    'time_constant_s',
    'damping_ratio',
    'impedance',
    'margin_m',
    'gap_m',
))


def _is_finite_real(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def validate_solver(solver):
    if not isinstance(solver, dict) or set(solver) != {'time_constant_s','damping_ratio','impedance','priority'}:
        raise ValueError('Specify contact/limit time constant, damping ratio, impedance and contact priority')
    impedance = np.asarray(solver['impedance'])
    if (any(type(solver[key]) not in (int,float) or not math.isfinite(solver[key]) or solver[key] <= 0
            for key in ('time_constant_s','damping_ratio')) or
            type(solver['priority']) is not int or solver['priority'] < 0 or
            impedance.shape != (5,) or impedance.dtype.kind not in 'fiu' or not np.isfinite(impedance).all() or
            not 0 < impedance[0] <= impedance[1] < 1 or impedance[2] <= 0 or
            not 0 < impedance[3] < 1 or impedance[4] < 1):
        raise ValueError('Invalid surface solver settings')


def compliant_contact_preset(
    soft_layer_thickness_m,
    *,
    time_constant_s=None,
    damping_ratio=None,
    impedance=None,
    margin_m=None,
    gap_m=None,
):
    """Build a physically parameterized 0-DOF Kelvin-Voigt compliant surface contact spec.

    Derived purely from deformable surface layer thickness `soft_layer_thickness_m`
    (metres) without task-specific labels:
    - Zero artificial geometry inflation by default (`margin_m=0.0`, `gap_m=0.0`) so
      existing object/hand contact clearances are never inflated; explicit `margin_m` /
      `gap_m` may still be passed when physically warranted.
    - Smoothly ramped impedance `[dmin, dmax, width, midpoint, power]` cushions
      initial facet engagement (`dmin=0.25`) while preserving firm substrate backing
      (`dmax=0.95`) over transition width `max(2 mm, 1.5 * thickness)`.
    - Mildly overdamped `damping_ratio=1.2` suppresses high-frequency bounce/chatter.
    """
    if not _is_finite_real(soft_layer_thickness_m) or not (
        SOFT_LAYER_THICKNESS_MIN_M <= float(soft_layer_thickness_m) <= SOFT_LAYER_THICKNESS_MAX_M
    ):
        raise ValueError(
            f'soft_layer_thickness_m must be a finite number in '
            f'[{SOFT_LAYER_THICKNESS_MIN_M}, {SOFT_LAYER_THICKNESS_MAX_M}]'
        )
    delta = float(soft_layer_thickness_m)
    spec = {
        'time_constant_s': (
            round(min(0.03, max(0.02, 0.02 + 2.0 * delta)), 6)
            if time_constant_s is None
            else time_constant_s
        ),
        'damping_ratio': 1.2 if damping_ratio is None else damping_ratio,
        'impedance': (
            [0.25, 0.95, round(max(0.002, 1.5 * delta), 6), 0.5, 2.0]
            if impedance is None
            else impedance
        ),
        'margin_m': 0.0 if margin_m is None else margin_m,
        'gap_m': 0.0 if gap_m is None else gap_m,
    }
    return validate_compliant_contact(spec, context='compliant_contact_preset')


def validate_compliant_contact(spec, *, context='compliant_contact'):
    """Validate and canonicalize a 0-DOF compliant surface contact specification.

    Accepts either:
    1. Explicit solver parameters: `time_constant_s`, `damping_ratio`, `impedance`
       (plus optional `margin_m`, `gap_m`), or
    2. Thickness preset: `soft_layer_thickness_m` with optional overrides for any of
       `time_constant_s`, `damping_ratio`, `impedance`, `margin_m`, `gap_m`.

    Returns a canonical dict with exact keys:
    `{'time_constant_s', 'damping_ratio', 'impedance', 'margin_m', 'gap_m'}`.
    """
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f'{context}: expected a non-empty compliant contact dict')
    extras = sorted(set(spec) - _COMPLIANT_ALLOWED_KEYS)
    if extras:
        raise ValueError(
            f'{context}: unexpected field(s) {", ".join(extras)}; '
            f'allowed fields are {sorted(_COMPLIANT_ALLOWED_KEYS)}'
        )

    if 'soft_layer_thickness_m' in spec:
        base = compliant_contact_preset(
            spec['soft_layer_thickness_m'],
            time_constant_s=spec.get('time_constant_s'),
            damping_ratio=spec.get('damping_ratio'),
            impedance=spec.get('impedance'),
            margin_m=spec.get('margin_m'),
            gap_m=spec.get('gap_m'),
        )
        return base

    missing = [k for k in ('time_constant_s', 'damping_ratio', 'impedance') if k not in spec]
    if missing:
        raise ValueError(
            f'{context}: specify soft_layer_thickness_m or all of '
            f'time_constant_s, damping_ratio, impedance (missing: {", ".join(missing)})'
        )

    tc = spec['time_constant_s']
    zeta = spec['damping_ratio']
    if not _is_finite_real(tc) or not (COMPLIANT_TIME_CONSTANT_MIN_S <= float(tc) <= COMPLIANT_TIME_CONSTANT_MAX_S):
        raise ValueError(
            f'{context}: time_constant_s must be a finite number in '
            f'[{COMPLIANT_TIME_CONSTANT_MIN_S}, {COMPLIANT_TIME_CONSTANT_MAX_S}]'
        )
    if not _is_finite_real(zeta) or not (COMPLIANT_DAMPING_RATIO_MIN <= float(zeta) <= COMPLIANT_DAMPING_RATIO_MAX):
        raise ValueError(
            f'{context}: damping_ratio must be a finite number in '
            f'[{COMPLIANT_DAMPING_RATIO_MIN}, {COMPLIANT_DAMPING_RATIO_MAX}]'
        )

    raw_imp = spec['impedance']
    if not isinstance(raw_imp, (list, tuple, np.ndarray)) or len(raw_imp) != 5:
        raise ValueError(f'{context}: impedance must be a 5-element sequence [dmin, dmax, width, midpoint, power]')
    if any(not _is_finite_real(v) for v in raw_imp):
        raise ValueError(f'{context}: impedance elements must be finite real numbers')
    imp = [float(v) for v in raw_imp]
    dmin, dmax, width, midpoint, power = imp
    if not (COMPLIANT_IMPEDANCE_MIN <= dmin <= dmax <= COMPLIANT_IMPEDANCE_MAX):
        raise ValueError(
            f'{context}: impedance[0:2] must satisfy '
            f'{COMPLIANT_IMPEDANCE_MIN} <= dmin <= dmax <= {COMPLIANT_IMPEDANCE_MAX}'
        )
    if not (COMPLIANT_WIDTH_MIN_M <= width <= COMPLIANT_WIDTH_MAX_M):
        raise ValueError(
            f'{context}: impedance[2] (width) must lie in [{COMPLIANT_WIDTH_MIN_M}, {COMPLIANT_WIDTH_MAX_M}]'
        )
    if not (0.0 < midpoint < 1.0):
        raise ValueError(f'{context}: impedance[3] (midpoint) must lie strictly in (0, 1)')
    if not (COMPLIANT_POWER_MIN <= power <= COMPLIANT_POWER_MAX):
        raise ValueError(
            f'{context}: impedance[4] (power) must lie in [{COMPLIANT_POWER_MIN}, {COMPLIANT_POWER_MAX}]'
        )

    margin = spec.get('margin_m', 0.0)
    gap = spec.get('gap_m', 0.0)
    if not _is_finite_real(margin) or not (0.0 <= float(margin) <= COMPLIANT_MARGIN_MAX_M):
        raise ValueError(
            f'{context}: margin_m must be a finite number in [0.0, {COMPLIANT_MARGIN_MAX_M}]'
        )
    margin = float(margin)
    if not _is_finite_real(gap) or not (0.0 <= float(gap) <= margin):
        raise ValueError(
            f'{context}: gap_m must be a finite number in [0.0, margin_m={margin}]'
        )
    gap = float(gap)

    return {
        'time_constant_s': float(tc),
        'damping_ratio': float(zeta),
        'impedance': imp,
        'margin_m': margin,
        'gap_m': gap,
    }


def check_compliant_timestep(tree, compliant_spec):
    """Verify a validated compliant contact spec satisfies MuJoCo's `timeconst >= 2*timestep` rule."""
    normalized = validate_compliant_contact(compliant_spec)
    option = tree.find('option')
    timestep = float(option.get('timestep', 0.002)) if option is not None else 0.002
    if normalized['time_constant_s'] < 2.0 * timestep - 1e-12:
        raise ValueError(
            f'Compliant contact time_constant_s={normalized["time_constant_s"]} '
            f'requires physics timestep <= {normalized["time_constant_s"] / 2.0} (got {timestep})'
        )
    return normalized


def combine_compliant_contact_params(base_solref, base_solimp, base_margin, base_gap, spec1, spec2):
    """Symmetrically combine base MuJoCo contact parameters with 0-DOF compliant layers.

    - Neither side compliant: returns base parameters verbatim.
    - Compliant-on-rigid: compliant layer governs contact stiffness/impedance/activation
      while preserving any larger existing rigid collision margin.
    - Compliant-on-compliant (strictly commutative, series viscoelastic layers):
      * time constant adds in quadrature (`sqrt(tau1^2 + tau2^2)`, series compliance `1/k = 1/k1 + 1/k2`)
      * damping ratio averages symmetrically (`0.5 * (zeta1 + zeta2)`)
      * impedance takes softer bounds `(min(dmin), min(dmax))`, series transition width
        `min(COMPLIANT_WIDTH_MAX_M, w1 + w2)`, and mean `(midpoint, power)`
      * activation layer thicknesses sum in series, capped at `COMPLIANT_MARGIN_MAX_M`.
    """
    if spec1 is None and spec2 is None:
        return tuple(base_solref), tuple(base_solimp), float(base_margin), float(base_gap)

    base_margin = float(base_margin)
    base_gap = float(base_gap)
    base_incl = base_margin - base_gap

    if spec1 is not None and spec2 is None:
        active = spec1
        solref = (float(active['time_constant_s']), float(active['damping_ratio']))
        solimp = tuple(float(v) for v in active['impedance'])
        eff_margin = float(active['margin_m'])
        eff_incl = float(active['margin_m']) - float(active['gap_m'])
    elif spec2 is not None and spec1 is None:
        active = spec2
        solref = (float(active['time_constant_s']), float(active['damping_ratio']))
        solimp = tuple(float(v) for v in active['impedance'])
        eff_margin = float(active['margin_m'])
        eff_incl = float(active['margin_m']) - float(active['gap_m'])
    else:
        tc1, z1 = float(spec1['time_constant_s']), float(spec1['damping_ratio'])
        tc2, z2 = float(spec2['time_constant_s']), float(spec2['damping_ratio'])
        solref = (
            min(COMPLIANT_TIME_CONSTANT_MAX_S, math.hypot(tc1, tc2)),
            0.5 * (z1 + z2),
        )
        imp1 = [float(v) for v in spec1['impedance']]
        imp2 = [float(v) for v in spec2['impedance']]
        solimp = (
            min(imp1[0], imp2[0]),
            min(imp1[1], imp2[1]),
            min(COMPLIANT_WIDTH_MAX_M, imp1[2] + imp2[2]),
            0.5 * (imp1[3] + imp2[3]),
            0.5 * (imp1[4] + imp2[4]),
        )
        eff_margin = min(COMPLIANT_MARGIN_MAX_M, float(spec1['margin_m']) + float(spec2['margin_m']))
        eff_incl = min(
            eff_margin,
            (float(spec1['margin_m']) - float(spec1['gap_m']))
            + (float(spec2['margin_m']) - float(spec2['gap_m'])),
        )

    margin = max(base_margin, eff_margin)
    includemargin = min(margin, max(base_incl, eff_incl))
    gap = max(0.0, margin - includemargin)
    return solref, solimp, margin, gap


_SURFACE_MATERIAL_REQUIRED_KEYS = frozenset((
    'time_constant_s',
    'damping_ratio',
    'impedance',
    'priority',
    'condim',
    'friction',
))
_SURFACE_MATERIAL_OPTIONAL_KEYS = frozenset(('solmix',))
_INHERITED_CONTACT_ATTRS = ('solref', 'solimp', 'friction', 'condim', 'priority', 'solmix')


def validate_native_options(native_options):
    """Guard MuJoCo solver options against CPU/GPU-Warp incompatibilities."""
    if not isinstance(native_options, dict):
        return
    if 'noslip_iterations' in native_options:
        try:
            ns = int(float(native_options['noslip_iterations']))
        except (TypeError, ValueError) as exc:
            raise ValueError('native_options.noslip_iterations must be a non-negative integer') from exc
        if ns != 0:
            raise ValueError(
                'native_options.noslip_iterations must be 0: mujoco_warp 0.0.2 raises '
                'NotImplementedError when noslip_iterations > 0; use impratio instead'
            )


def validate_surface_material(spec, *, context='surface_material'):
    if not isinstance(spec, dict):
        raise ValueError(f'{context}: expected a material dict')
    keys = set(spec)
    if not (_SURFACE_MATERIAL_REQUIRED_KEYS <= keys <= (_SURFACE_MATERIAL_REQUIRED_KEYS | _SURFACE_MATERIAL_OPTIONAL_KEYS)):
        raise ValueError(f'{context}: missing or unknown surface material fields')
    validate_solver({k: spec[k] for k in ('time_constant_s', 'damping_ratio', 'impedance', 'priority')})
    condim = spec['condim']
    if type(condim) is not int or condim not in (1, 3, 4, 6):
        raise ValueError(f'{context}: condim must be one of 1, 3, 4, 6')
    friction = spec['friction']
    if not isinstance(friction, (list, tuple, np.ndarray)) or len(friction) != 3:
        raise ValueError(f'{context}: friction must be a 3-element sequence [sliding, torsional, rolling]')
    if any(not _is_finite_real(v) or float(v) < 0.0 for v in friction) or float(friction[0]) <= 0.0:
        raise ValueError(f'{context}: friction requires positive sliding friction and non-negative torsional/rolling terms')
    solmix = spec.get('solmix', 1.0)
    if not _is_finite_real(solmix) or float(solmix) < 0.0:
        raise ValueError(f'{context}: solmix must be a non-negative finite number')


def surface_material_attributes(tree, spec, fmt, *, context='surface_material'):
    validate_surface_material(spec, context=context)
    attrs = contact_attributes(
        tree,
        {k: spec[k] for k in ('time_constant_s', 'damping_ratio', 'impedance', 'priority')},
        fmt,
    )
    attrs['solmix'] = fmt([spec.get('solmix', 1.0)])
    attrs['condim'] = str(spec['condim'])
    attrs['friction'] = fmt(spec['friction'])
    return attrs


def _build_default_geom_inheritance(tree):
    """Map default class name ('' for anonymous root default) -> resolved <geom> attributes."""
    resolved = {}

    def walk(node, inherited):
        current = dict(inherited)
        geom_node = node.find('geom')
        if geom_node is not None:
            current.update(geom_node.attrib)
        cls_name = node.get('class') or ''
        resolved[cls_name] = current
        for child in node.findall('default'):
            walk(child, current)

    for top in tree.findall('default'):
        walk(top, {})
    return resolved


def _iter_body_geoms_with_collision_flag(tree, root_body):
    """Yield (geom_element, is_colliding) resolving inherited <default> contype/conaffinity."""
    defaults = _build_default_geom_inheritance(tree)
    base_default = defaults.get('', {})

    def walk_body(body, inherited_class):
        active_class = body.get('childclass') or inherited_class
        for child in body:
            if child.tag == 'geom':
                gclass = child.get('class') or active_class
                eff = dict(base_default)
                if gclass and gclass in defaults:
                    eff.update(defaults[gclass])
                eff.update(child.attrib)
                contype = eff.get('contype', '1')
                conaffinity = eff.get('conaffinity', '1')
                colliding = (contype != '0') or (conaffinity != '0')
                yield child, colliding
            elif child.tag == 'body':
                yield from walk_body(child, active_class)

    yield from walk_body(root_body, '')


def contact_attributes(tree, solver, fmt):
    validate_solver(solver)
    option = tree.find('option')
    timestep = float(option.get('timestep', .002)) if option is not None else .002
    if solver['time_constant_s'] < 2*timestep-1e-12:
        raise ValueError('Contact time constant requires a physics timestep of at most half its value')
    ref = fmt([solver['time_constant_s'], solver['damping_ratio']])
    imp = fmt(solver['impedance'])
    return dict(solref=ref, solimp=imp, priority=str(solver['priority']))


def apply_to_robot(tree, body, settings, fmt):
    if settings is not None:
        attributes = contact_attributes(tree,settings,fmt)
        for geom in body.iter('geom'):
            if geom.get('contype') != '0' or geom.get('conaffinity') != '0':
                geom.attrib.update(attributes)


def apply_robot_surface_materials(tree, body, physics, pad_geom_names, fmt):
    """Assign distinct contact materials to elastomer fingertip pads vs hard robot shells.

    Strips legacy factory <default><geom> contact overrides (e.g. Menagerie solref="0.06 0.9")
    while preserving visual contype/conaffinity, then writes explicit per-geom contact parameters
    under uniform priority=0, solmix=1 (CPU & mujoco_warp 0.0.2 identical).
    Falls back cleanly to legacy `apply_to_robot` when `surface_materials` is absent.
    """
    if isinstance(physics, dict):
        validate_native_options(physics.get('native_options'))
        materials = physics.get('surface_materials')
    else:
        materials = None
    if not materials:
        rigid = physics.get('rigid_contact_solver') if isinstance(physics, dict) else physics
        apply_to_robot(tree, body, rigid, fmt)
        return dict(mode='legacy_uniform', pad_geoms=[], hard_shell_geoms=[])
    if not isinstance(materials, dict) or 'robot_hard_shell' not in materials or 'robot_elastomer_pad' not in materials:
        raise ValueError('physics.surface_materials requires both robot_hard_shell and robot_elastomer_pad')
    hard_attrs = surface_material_attributes(tree, materials['robot_hard_shell'], fmt, context='surface_materials.robot_hard_shell')
    pad_attrs = surface_material_attributes(tree, materials['robot_elastomer_pad'], fmt, context='surface_materials.robot_elastomer_pad')

    # Resolve collision flags BEFORE stripping inherited contact attrs from <default><geom>.
    classified = list(_iter_body_geoms_with_collision_flag(tree, body))

    # Strip inherited factory contact attributes from robot <default><geom> while keeping contype/conaffinity/group/material.
    for default_node in tree.iter('default'):
        geom_node = default_node.find('geom')
        if geom_node is not None:
            for attr in _INHERITED_CONTACT_ATTRS:
                geom_node.attrib.pop(attr, None)

    pad_set = set(pad_geom_names or ())
    pad_applied, hard_applied = [], []
    for geom, is_colliding in classified:
        if not is_colliding:
            continue
        gname = geom.get('name') or ''
        if gname in pad_set:
            geom.attrib.update(pad_attrs)
            pad_applied.append(gname)
        else:
            geom.attrib.update(hard_attrs)
            hard_applied.append(gname)
    return dict(mode='surface_materials', pad_geoms=pad_applied, hard_shell_geoms=hard_applied)
