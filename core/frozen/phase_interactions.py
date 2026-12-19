"""Compile RGB semantics and evaluate independent support and hand-load facts."""
import re

import numpy as np


SEMANTIC_SCHEMA = 'video_semantic_spec.v1'
PHASE_SCHEMA = 'bimanual.phase_interactions.v1'
VALID_ROLES = ('grasp', 'contact', 'support', 'bimanual_grasp', 'regrasp')
AIRBORNE_ROLES = ('grasp', 'support', 'bimanual_grasp', 'regrasp')
REHEARSAL_GRASP_GROUP_COVERAGE = .50
REHEARSAL_GRASP_OPPOSITION_COVERAGE = .40
REHEARSAL_CONTACT_COVERAGE = .35
REHEARSAL_REGION_COVERAGE = .15
REHEARSAL_GEOM_GRASP_GROUP_COVERAGE = .65
REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE = .55
REHEARSAL_GEOM_CONTACT_COVERAGE = .50
REHEARSAL_TOUCH_GAP_M = .002
REHEARSAL_GRASP_MEDIAN_GAP_MAX_M = .0015
REHEARSAL_CONTACT_MEDIAN_GAP_MAX_M = .001
REHEARSAL_GEOM_REGION_COVERAGE = .25
REHEARSAL_OPPOSITION_COS_MAX = .35
REHEARSAL_GEOM_SUPPORT_COVERAGE = .60
REHEARSAL_SUPPORT_COVERAGE = .45
REHEARSAL_SUPPORT_UPWARD_Z_MIN = .25
REHEARSAL_GEOM_REGRASP_UNION_COVERAGE = .75
REHEARSAL_REGRASP_UNION_COVERAGE = .60
REPLAY_GRASP_GROUP_COVERAGE = .85
REPLAY_GRASP_OPPOSITION_COVERAGE = .80
REPLAY_CONTACT_COVERAGE = .50
REPLAY_SUPPORT_COVERAGE = .80
REPLAY_REGRASP_UNION_COVERAGE = .80
REGIONS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm')
DIGEST = re.compile(r'[a-f0-9]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(row, expected):
    return isinstance(row, dict) and set(row) == set(expected.split())


def named_list(values, allowed):
    return (isinstance(values, list) and all(isinstance(v, str) and v in allowed for v in values)
            and len(values) == len(set(values)))


def validate(document, *, frontend_sha256, video_sha256, frames, entities, hands, observed_frames):
    require(fields(document, 'schema frontend_manifest_sha256 source_video_sha256 reviewed_frames entities')
            and document['schema'] == SEMANTIC_SCHEMA, f'Expected {SEMANTIC_SCHEMA}')
    for key, expected in [('frontend_manifest_sha256', frontend_sha256), ('source_video_sha256', video_sha256)]:
        value = document[key]
        require(isinstance(value, str) and DIGEST.fullmatch(value) and value == expected, f'Mismatched {key}')
    frames = set(map(int, frames))
    first, last = min(frames), max(frames)
    reviewed = document['reviewed_frames']
    require(isinstance(reviewed, list) and bool(reviewed)
            and all(type(f) is int and f in frames and f in observed_frames for f in reviewed)
            and reviewed == sorted(set(reviewed)), 'reviewed_frames must be ordered, unique, and actually viewed')
    dynamic = {name for name, row in entities.items() if row['kind'] == 'free'}
    require(isinstance(document['entities'], dict) and set(document['entities']) == dynamic,
            'Declare phases for every free rigid body')
    for entity, row in document['entities'].items():
        require(fields(row, 'phases'), f'{entity}: invalid semantic fields')
        start = first
        require(isinstance(row['phases'], list) and bool(row['phases']), f'{entity}: missing phases')
        for phase in row['phases']:
            required = 'source_frames support_entities stationary ballistic hand_interactions'
            require(isinstance(phase, dict) and type(phase.get('stationary')) is bool and type(phase.get('ballistic')) is bool
                    and fields(phase, required), f'{entity}: invalid phase fields')
            bounds = phase['source_frames']
            require(isinstance(bounds, list) and len(bounds) == 2
                    and all(type(f) is int and f in frames for f in bounds)
                    and bounds[0] == start and start < bounds[1], f'{entity}: phase coverage is discontinuous')
            start = bounds[1]
            require(named_list(phase['support_entities'], set(entities) - {entity}),
                    f'{entity}: invalid supporting entities')
            interactions = phase['hand_interactions']
            require(isinstance(interactions, list), f'{entity}: invalid hand interactions')
            used = set()
            for interaction in interactions:
                require(fields(interaction, 'hand role load_groups')
                        and interaction['hand'] in hands and interaction['hand'] not in used
                        and interaction['role'] in VALID_ROLES, f'{entity}: invalid hand interaction')
                used.add(interaction['hand'])
                groups = interaction['load_groups']
                require(isinstance(groups, list) and bool(groups)
                        and all(group and named_list(group, REGIONS) for group in groups),
                        f'{entity}: load groups must contain permitted hand regions')
                regions = [region for group in groups for region in group]
                require(len(regions) == len(set(regions)), f'{entity}: a region cannot sustain multiple groups')
                if interaction['role'] in AIRBORNE_ROLES:
                    require(not (phase['stationary'] and phase['support_entities']),
                            f'{entity}: a stationary supported phase requires role "contact"')
                if interaction['role'] == 'grasp':
                    require(len(groups) >= 2, f'{entity}: grasp requires at least two opposing load groups')
            bimanual_hands = [interaction['hand'] for interaction in interactions
                              if interaction['role'] == 'bimanual_grasp']
            if bimanual_hands:
                require(len(bimanual_hands) >= 2,
                        f'{entity}: bimanual_grasp requires at least two distinct hands')
            has_airborne_hold = (
                any(interaction['role'] in ('grasp', 'support', 'regrasp') for interaction in interactions)
                or len(bimanual_hands) >= 2
            )
            if phase['ballistic']:
                require(not (phase['stationary'] or phase['support_entities'] or interactions),
                        f'{entity}: ballistic motion cannot declare support, rest, or hand interaction')
            elif not phase['support_entities']:
                require(has_airborne_hold,
                        f'{entity}: an airborne non-ballistic phase requires a grasp with opposing load groups, '
                        f'support, bimanual_grasp (>=2 hands), or regrasp')
        require(start == last, f'{entity}: phases must cover the last source frame')
    return document


def compile_phases(document, frames, times):
    clock = dict(zip(map(int, frames), map(float, times), strict=True))
    return dict(schema=PHASE_SCHEMA, entities={
        entity: [dict(reference_times_s=[clock[f] for f in phase['source_frames']],
                      support_entities=phase['support_entities'], stationary=phase['stationary'], ballistic=phase['ballistic'],
                      hand_interactions=phase['hand_interactions'])
                 for phase in row['phases']]
        for entity, row in document['entities'].items()
    })


def active_phases(contract, entity, clock):
    phases = contract['entities'][entity]
    for index, phase in enumerate(phases):
        lo, hi = phase['reference_times_s']
        yield phase, (clock >= lo) & ((clock <= hi) if index == len(phases) - 1 else (clock < hi))


def interaction_spans(phases):
    """Retain a continuous hand interaction across changes of external support."""
    spans, previous = [], {}
    for index, phase in enumerate(phases):
        lo, hi = phase['reference_times_s']
        current = {}
        for row in phase['hand_interactions']:
            key = row['hand'], row['role'], tuple(tuple(sorted(group)) for group in row['load_groups'])
            span = previous.get(key)
            if span is None or span['reference_times_s'][1] != lo:
                span = dict(interaction=row, phase_indices=[], reference_times_s=[lo, hi])
                spans.append(span)
            span['phase_indices'].append(index)
            span['reference_times_s'][1] = hi
            current[key] = span
        previous = current
    return spans


def hand_load_conditions(entity, span):
    """Use one stable ID per continuous load group (or one union predicate for regrasp)."""
    interaction = span['interaction']
    role, hand = interaction['role'], interaction['hand']
    prefix = f"phase:{entity}:{span['phase_indices'][0]}:{role}:{hand}"
    groups = interaction['load_groups']
    if role == 'regrasp':
        return [(f'{prefix}:union', [region for group in groups for region in group])]
    return [(f'{prefix}:{index}', group) for index, group in enumerate(groups)]


def span_core(span, clock, grace):
    lo, hi = core_bounds(span, grace)
    return (clock >= lo) & (clock <= hi)


def lanes(contract):
    return sorted({(span['interaction']['hand'], region, entity)
                   for entity, phases in contract['entities'].items()
                   for span in interaction_spans(phases)
                   for group in span['interaction']['load_groups'] for region in group})


def region_loads(observation, hands, entities):
    regions = observation['regions']
    return regions.reshape(*regions.shape[:2], len(hands), len(entities), len(REGIONS))


def core_bounds(phase, grace):
    lo, hi = phase['reference_times_s']
    trim = (hi - lo) / 4 if hi - lo <= 2 * grace else grace
    return lo + trim, hi - trim


def core_mask(phase, active, clock, grace):
    lo, hi = core_bounds(phase, grace)
    return active & (clock >= lo) & (clock <= hi)


def group_loads(region_force, groups):
    return [region_force[..., [REGIONS.index(region) for region in group]].sum(-1) for group in groups]


def qualify(contract, hands, entities, capture, clock, actual_clock, observation, *,
            threshold, grace, sustain, within):
    """Qualify each independent force predicate over the observed native prefix."""
    import torch
    from .reference_tracking import recovered_speed_excursions

    known = within & (observation['unknown'] == 0)
    pair = observation['pair']
    slots = {name: i for i, name in enumerate(capture)}
    forces = region_loads(observation, hands, entities)
    valid = torch.ones_like(within)
    facts = []

    def record(name, force, comparison, core, *, enforced=True):
        nonlocal valid
        observed = known & torch.isfinite(force) & (force >= 0)
        meets = (force <= 0.) if comparison == 'le' else (force >= threshold)
        ok = ~core | (observed & meets)
        if enforced and comparison == 'ge':
            bad, recovered = core & observed & ~meets, core & observed & meets
            tolerated = recovered_speed_excursions(bad, recovered, actual_clock, sustain)
            ok |= core & observed & tolerated
        if enforced:
            valid &= ok
        facts.append((name, force, comparison, ok, ~core | observed, core))

    for ei, entity in enumerate(entities):
        for ordinal, (phase, active) in enumerate(active_phases(contract, entity, clock)):
            core = within & core_mask(phase, active, clock, grace)
            prefix = f'phase:{entity}:{ordinal}'
            if phase['ballistic']:
                neighbors = [i for name, i in slots.items() if name != entity]
                if neighbors:
                    record(prefix + ':ballistic', pair[:, :, slots[entity], neighbors].amax(-1), 'le', core)
        for span in interaction_spans(contract['entities'][entity]):
            interaction = span['interaction']
            role, hand = interaction['role'], interaction['hand']
            core = within & span_core(span, clock, grace)
            conditions = hand_load_conditions(entity, span)
            loads = group_loads(forces[:, :, hands.index(hand), ei], [group for _, group in conditions])
            for (name, _), force in zip(conditions, loads, strict=True):
                record(name, force, 'ge', core, enforced=role in AIRBORNE_ROLES)
    return valid, facts


def search_cost(contract, hands, entities, clock, weights, observation, gaps, *,
                threshold, gap_tolerance, grace, torch):
    indices = {lane: i for i, lane in enumerate(lanes(contract))}
    force = region_loads(observation, hands, entities)
    zero = clock.new_zeros(clock.shape[0])
    numerator = {hand: zero.clone() for hand in hands}
    for ei, entity in enumerate(entities):
        for span in interaction_spans(contract['entities'][entity]):
            weight = torch.where(span_core(span, clock, grace), weights, 0.)
            interaction = span['interaction']
            hand = interaction['hand']
            role = interaction['role']
            groups = ([[r for g in interaction['load_groups'] for r in g]]
                      if role == 'regrasp' else interaction['load_groups'])
            loads = torch.stack(group_loads(force[:, :, hands.index(hand), ei], groups), dim=-1)
            distance = torch.stack([gaps[:, :, [indices[hand, r, entity] for r in group]].amin(-1)
                                    for group in groups], dim=-1)
            value = (distance.clamp_min(0.) / gap_tolerance
                     + (threshold - loads).clamp_min(0.) / threshold).sum(-1)
            known = (observation['unknown'] == 0) & torch.isfinite(loads).all(-1)
            value = torch.where(known, value, torch.nan)
            numerator[hand] += torch.where(weight > 0., value * weight, 0.).sum(1)
    window_weight = weights.sum(1).clamp_min(torch.finfo(clock.dtype).eps)
    costs = {hand: value / window_weight for hand, value in numerator.items()}
    return sum(costs.values(), zero), costs


def coverage(mask):
    return float(mask.mean()) if mask.size else None


def _ordered_median_signed_gap_m(values):
    """Order-statistic median over all observed samples including out-of-range +inf."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return None
    med = float(np.median(valid))
    return med if np.isfinite(med) else None


def _group_unit_normal(group_indices, touched_row, valid_row, normals_row, gaps_row):
    active = [ri for ri in group_indices if touched_row[ri] and valid_row[ri]]
    if not active:
        return None
    mean_vec = normals_row[active].mean(axis=0)
    mag = float(np.linalg.norm(mean_vec))
    if mag > 1e-6:
        return mean_vec / mag
    best_ri = min(active, key=lambda ri: float(gaps_row[ri]))
    vec = normals_row[best_ri]
    mag = float(np.linalg.norm(vec))
    return vec / mag if mag > 1e-6 else None


def _bimanual_overlap_segments(spans):
    """Partition bimanual_grasp spans into maximal contiguous constant-set time segments."""
    if not spans:
        return []
    pts = sorted({float(t) for sp in spans for t in sp['reference_times_s']})
    segments = []
    for t0, t1 in zip(pts[:-1], pts[1:]):
        if t1 <= t0 + 1e-12:
            continue
        active_indices = tuple(
            idx for idx, sp in enumerate(spans)
            if float(sp['reference_times_s'][0]) <= t0 + 1e-12
            and float(sp['reference_times_s'][1]) >= t1 - 1e-12
        )
        if not active_indices:
            continue
        if segments and segments[-1][2] == active_indices and abs(segments[-1][1] - t0) <= 1e-12:
            segments[-1] = (segments[-1][0], t1, active_indices)
        else:
            segments.append((t0, t1, active_indices))
    return segments


def rehearsal_report(contract, hands, entities, capture, samples, *, grace, threshold, observed_samples):
    clock = samples['reference_time_s']
    regions = samples['region_force']
    pair = samples['pair_force']
    has_geom = 'region_signed_gap' in samples
    gaps_all = samples.get('region_signed_gap')
    normals_all = samples.get('region_object_normal')
    normal_valid_all = samples.get('region_normal_valid')
    report = {}
    failures = []
    measured = np.arange(len(clock)) < observed_samples
    stopped_early = bool(observed_samples < len(clock))
    measured_until_s = float(clock[observed_samples - 1]) if observed_samples > 0 and len(clock) > 0 else None
    for ei, entity in enumerate(entities):
        rows = []
        ent_phases = contract['entities'][entity]
        for ordinal, (phase, active) in enumerate(active_phases(contract, entity, clock)):
            lo, hi = phase['reference_times_s']
            core = core_mask(phase, active, clock, grace)
            observed_core = core & measured
            forces = pair[observed_core, list(capture).index(entity)]
            rows.append(dict(reference_times_s=[lo, hi], core_samples=int(core.sum()),
                             observed_core_samples=int(observed_core.sum()), hands=[],
                             pair_force={name: float(forces[:, si].max()) if len(forces) else None
                                         for si, name in enumerate(capture) if name != entity}))
        entity_spans = interaction_spans(ent_phases)
        bimanual_spans = []
        bimanual_rows = []
        for span in entity_spans:
            ordinal = span['phase_indices'][0]
            interaction = span['interaction']
            core = span_core(span, clock, grace)
            side, role = interaction['hand'], interaction['role']
            groups = interaction['load_groups']
            hi_idx = hands.index(side)
            values = regions[core, hi_idx, ei].copy()
            obs_core = measured[core]
            core_count = int(core.sum())
            obs_core_count = int(obs_core.sum())
            truncated_by_early_stop = bool(stopped_early and obs_core_count < core_count)
            values[~obs_core] = 0.
            declared_regions = [region for group in groups for region in group]
            if has_geom:
                gaps = gaps_all[core, hi_idx, ei].copy()
                gaps[~obs_core] = np.inf
                region_touched = (gaps <= REHEARSAL_TOUCH_GAP_M) | (values >= threshold)
                group_indices_list = [[REGIONS.index(r) for r in group] for group in groups]
                active_mask = np.stack([region_touched[:, idx].any(axis=-1) for idx in group_indices_list], axis=-1)
                fractions = [coverage(active_mask[:, i]) for i in range(len(groups))]
                obs_prefix_fractions = [coverage(active_mask[obs_core, i]) for i in range(len(groups))]
                group_median_gaps = []
                for idx in group_indices_list:
                    g_obs = gaps[obs_core][:, idx].min(axis=-1) if obs_core.any() else np.empty(0, dtype=float)
                    group_median_gaps.append(_ordered_median_signed_gap_m(g_obs))
                union_median_gap = None
                if role == 'regrasp':
                    declared_idx = [REGIONS.index(r) for r in declared_regions]
                    u_obs = gaps[obs_core][:, declared_idx].min(axis=-1) if obs_core.any() else np.empty(0, dtype=float)
                    union_median_gap = _ordered_median_signed_gap_m(u_obs)
                    median_gap_limit = REHEARSAL_TOUCH_GAP_M
                    median_gap_passed = union_median_gap is not None and union_median_gap <= median_gap_limit
                else:
                    median_gap_limit = (REHEARSAL_GRASP_MEDIAN_GAP_MAX_M
                                        if role in ('grasp', 'support', 'bimanual_grasp')
                                        else REHEARSAL_CONTACT_MEDIAN_GAP_MAX_M)
                    median_gap_passed = all(mg is not None and mg <= median_gap_limit for mg in group_median_gaps)
                region_force_map = {}
                for i, region in enumerate(REGIONS):
                    obs_gaps = gaps[obs_core, i]
                    finite_gaps = obs_gaps[np.isfinite(obs_gaps)]
                    region_force_map[region] = dict(
                        peak_n=float(values[:, i].max()) if len(values) else None,
                        positive_force_coverage=coverage(values[:, i] >= threshold),
                        touch_coverage=coverage(region_touched[:, i]),
                        median_signed_gap_m=_ordered_median_signed_gap_m(obs_gaps),
                        min_signed_gap_m=float(finite_gaps.min()) if len(finite_gaps) else None,
                    )
                row = dict(
                    hand=side, role=role, evaluation_mode='geometric_touch_band',
                    per_group_coverage=fractions,
                    observed_prefix_group_coverage=obs_prefix_fractions,
                    group_median_signed_gap_m=group_median_gaps,
                    load_groups=[dict(regions=group, touch_coverage=fraction,
                                      median_signed_gap_m=mg,
                                      positive_force_coverage=coverage(
                                          group_loads(values, [group])[0] >= threshold))
                                 for group, fraction, mg in zip(groups, fractions, group_median_gaps)],
                    region_force=region_force_map,
                )
                union = None
                if role == 'grasp':
                    joint = coverage(active_mask.all(axis=-1))
                    row['simultaneous_coverage'] = joint
                    group_passed = (joint is not None and joint >= REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE
                                    and all(value is not None and value >= REHEARSAL_GEOM_GRASP_GROUP_COVERAGE for value in fractions))
                elif role == 'support':
                    union = coverage(active_mask.any(axis=-1))
                    row['union_contact_coverage'] = union
                    group_passed = all(value is not None and value >= REHEARSAL_GEOM_SUPPORT_COVERAGE for value in fractions)
                elif role == 'bimanual_grasp':
                    union = coverage(active_mask.any(axis=-1))
                    row['union_contact_coverage'] = union
                    group_passed = all(value is not None and value >= REHEARSAL_GEOM_GRASP_GROUP_COVERAGE for value in fractions)
                elif role == 'regrasp':
                    union = coverage(active_mask.any(axis=-1))
                    row['union_contact_coverage'] = union
                    row['union_median_signed_gap_m'] = union_median_gap
                    group_passed = union is not None and union >= REHEARSAL_GEOM_REGRASP_UNION_COVERAGE
                else:
                    union = coverage(active_mask.any(axis=-1))
                    row['union_contact_coverage'] = union
                    group_passed = all(value is not None and value >= REHEARSAL_GEOM_CONTACT_COVERAGE for value in fractions)
                if role == 'regrasp':
                    uncontacted_regions = []
                else:
                    uncontacted_regions = [
                        region for region in declared_regions
                        if (row['region_force'][region]['touch_coverage'] or 0.) < REHEARSAL_GEOM_REGION_COVERAGE
                    ]
                row['uncontacted_declared_regions'] = uncontacted_regions
                row['unloaded_declared_regions'] = uncontacted_regions
                opp_cos_median = None
                opp_valid_cov = None
                obs_prefix_opp_valid_cov = None
                min_opp_cov = REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE if role == 'grasp' else 0.25
                opposition_passed = True
                opposition_reason = None
                if role in ('grasp', 'contact') and len(groups) >= 2:
                    step_cos = []
                    if normals_all is not None and normal_valid_all is not None:
                        n_core = normals_all[core, hi_idx, ei]
                        nv_core = normal_valid_all[core, hi_idx, ei] & obs_core[:, None]
                        both_steps = np.flatnonzero(active_mask.all(axis=-1))
                        for s in both_steps:
                            g_normals = []
                            ok = True
                            for g_idx in group_indices_list:
                                gn = _group_unit_normal(g_idx, region_touched[s], nv_core[s], n_core[s], gaps[s])
                                if gn is None:
                                    ok = False
                                    break
                                g_normals.append(gn)
                            if not ok:
                                continue
                            pair_dots = [
                                float(np.dot(g_normals[a], g_normals[b]))
                                for a in range(len(g_normals)) for b in range(a + 1, len(g_normals))
                            ]
                            if pair_dots:
                                step_cos.append(min(pair_dots))
                    opp_valid_cov = float(len(step_cos)) / max(1, core_count)
                    obs_prefix_opp_valid_cov = (float(len(step_cos)) / obs_core_count) if obs_core_count > 0 else None
                    if not step_cos or opp_valid_cov < min_opp_cov:
                        opposition_passed = False
                        opposition_reason = 'insufficient_simultaneous_opposition'
                    else:
                        opp_cos_median = float(np.median(step_cos))
                        if opp_cos_median > REHEARSAL_OPPOSITION_COS_MAX:
                            opposition_passed = False
                            opposition_reason = 'same_side_non_opposing_contact'
                row['opposition_normal_cos_median'] = opp_cos_median
                row['opposition_valid_coverage'] = opp_valid_cov
                row['observed_prefix_opposition_valid_coverage'] = obs_prefix_opp_valid_cov
                row['truncated_by_early_stop'] = truncated_by_early_stop
                row['observed_core_samples'] = obs_core_count
                row['core_samples'] = core_count
                support_normal_passed = True
                support_upward_z_median = None
                support_upward_valid_cov = None
                obs_prefix_support_upward_valid_cov = None
                if role == 'support' and normals_all is not None and normal_valid_all is not None:
                    # region_object_normal points FROM object TO hand (obj_to_hand);
                    # the hand-to-object pushing force direction is -region_object_normal,
                    # so upward gravity support (+Z force on object) corresponds to -normal[2] > 0.
                    n_core = normals_all[core, hi_idx, ei]
                    nv_core = normal_valid_all[core, hi_idx, ei] & obs_core[:, None]
                    any_steps = np.flatnonzero(active_mask.any(axis=-1))
                    step_upward_z = []
                    for s in any_steps:
                        g_up = []
                        for g_idx in group_indices_list:
                            gn = _group_unit_normal(g_idx, region_touched[s], nv_core[s], n_core[s], gaps[s])
                            if gn is not None:
                                g_up.append(-float(gn[2]))
                        if g_up:
                            step_upward_z.append(max(g_up))
                    support_upward_z_median = float(np.median(step_upward_z)) if step_upward_z else None
                    upward_ok_count = sum(z >= REHEARSAL_SUPPORT_UPWARD_Z_MIN for z in step_upward_z)
                    support_upward_valid_cov = float(upward_ok_count) / max(1, core_count)
                    obs_prefix_support_upward_valid_cov = (
                        float(upward_ok_count) / obs_core_count if obs_core_count > 0 else None
                    )
                    row['support_upward_normal_z_median'] = support_upward_z_median
                    row['support_upward_valid_coverage'] = support_upward_valid_cov
                    row['observed_prefix_support_upward_valid_coverage'] = obs_prefix_support_upward_valid_cov
                    if (not step_upward_z
                            or support_upward_z_median < REHEARSAL_SUPPORT_UPWARD_Z_MIN
                            or support_upward_valid_cov < REHEARSAL_SUPPORT_COVERAGE):
                        support_normal_passed = False
                passed = (group_passed and median_gap_passed and not uncontacted_regions
                          and opposition_passed and support_normal_passed)
                if not passed:
                    failure = dict(
                        entity=entity, phase_index=ordinal, phase_indices=span['phase_indices'],
                        hand=side, role=role, per_group_coverage=fractions,
                        observed_prefix_group_coverage=obs_prefix_fractions,
                        truncated_by_early_stop=truncated_by_early_stop,
                        observed_core_samples=obs_core_count,
                        core_samples=core_count,
                        group_median_signed_gap_m=group_median_gaps,
                        region_median_signed_gap_m={
                            region: row['region_force'][region]['median_signed_gap_m']
                            for region in declared_regions
                        },
                    )
                    if role == 'regrasp':
                        failure['union_contact_coverage'] = union
                        failure['union_median_signed_gap_m'] = union_median_gap
                        if not group_passed:
                            failure['reason'] = 'insufficient_regrasp_union_coverage'
                            failure['regrasp_union_coverage_min'] = REHEARSAL_GEOM_REGRASP_UNION_COVERAGE
                    if uncontacted_regions:
                        failure['uncontacted_regions'] = uncontacted_regions
                        failure['unloaded_regions'] = uncontacted_regions
                    if not median_gap_passed:
                        failure['group_median_gap_limit_m'] = median_gap_limit
                        failure.setdefault('reason', 'excessive_group_median_gap_m')
                    if not opposition_passed:
                        failure['reason'] = opposition_reason
                        failure['opposition_normal_cos_median'] = opp_cos_median
                        failure['opposition_valid_coverage'] = opp_valid_cov
                        failure['observed_prefix_opposition_valid_coverage'] = obs_prefix_opp_valid_cov
                        failure['opposition_coverage_min'] = min_opp_cov
                        failure['opposition_cos_max'] = REHEARSAL_OPPOSITION_COS_MAX
                    if not support_normal_passed:
                        failure['reason'] = 'insufficient_upward_support_normal'
                        failure['support_upward_normal_z_median'] = support_upward_z_median
                        failure['support_upward_valid_coverage'] = support_upward_valid_cov
                        failure['observed_prefix_support_upward_valid_coverage'] = obs_prefix_support_upward_valid_cov
                        failure['support_upward_coverage_min'] = REHEARSAL_SUPPORT_COVERAGE
                        failure['support_upward_z_min'] = REHEARSAL_SUPPORT_UPWARD_Z_MIN
                    failures.append(failure)
            else:
                loaded = np.stack([lanes >= threshold for lanes in group_loads(values, groups)], axis=-1)
                fractions = [coverage(loaded[:, i]) for i in range(len(groups))]
                obs_prefix_fractions = [coverage(loaded[obs_core, i]) for i in range(len(groups))]
                row = dict(hand=side, role=role, per_group_coverage=fractions,
                    observed_prefix_group_coverage=obs_prefix_fractions,
                    load_groups=[dict(regions=group, positive_force_coverage=fraction)
                                 for group, fraction in zip(groups, fractions)],
                    region_force={region: dict(peak_n=float(values[:, i].max()) if len(values) else None,
                        positive_force_coverage=coverage(values[:, i] >= threshold))
                        for i, region in enumerate(REGIONS)})
                union = None
                if role == 'grasp':
                    joint = coverage(loaded.all(axis=-1))
                    row['simultaneous_coverage'] = joint
                    group_passed = (joint is not None and joint >= REHEARSAL_GRASP_OPPOSITION_COVERAGE
                                    and all(value is not None and value >= REHEARSAL_GRASP_GROUP_COVERAGE for value in fractions))
                elif role == 'support':
                    union = coverage(loaded.any(axis=-1))
                    row['union_contact_coverage'] = union
                    group_passed = all(value is not None and value >= REHEARSAL_SUPPORT_COVERAGE for value in fractions)
                elif role == 'bimanual_grasp':
                    union = coverage(loaded.any(axis=-1))
                    row['union_contact_coverage'] = union
                    group_passed = all(value is not None and value >= REHEARSAL_GRASP_GROUP_COVERAGE for value in fractions)
                elif role == 'regrasp':
                    union = coverage(loaded.any(axis=-1))
                    row['union_contact_coverage'] = union
                    group_passed = union is not None and union >= REHEARSAL_REGRASP_UNION_COVERAGE
                else:
                    union = coverage(loaded.any(axis=-1))
                    row['union_contact_coverage'] = union
                    group_passed = all(value is not None and value >= REHEARSAL_CONTACT_COVERAGE for value in fractions)
                if role == 'regrasp':
                    unloaded_regions = []
                else:
                    unloaded_regions = [
                        region for region in declared_regions
                        if (row['region_force'][region]['positive_force_coverage'] or 0.) < REHEARSAL_REGION_COVERAGE
                    ]
                row['unloaded_declared_regions'] = unloaded_regions
                passed = group_passed and not unloaded_regions
                if not passed:
                    failure = dict(entity=entity, phase_index=ordinal, phase_indices=span['phase_indices'],
                                   hand=side, role=role, per_group_coverage=fractions,
                                   observed_prefix_group_coverage=obs_prefix_fractions)
                    if role == 'regrasp' and not group_passed:
                        failure['union_contact_coverage'] = union
                        failure['regrasp_union_coverage_min'] = REHEARSAL_REGRASP_UNION_COVERAGE
                        failure['reason'] = 'insufficient_regrasp_union_coverage'
                    if unloaded_regions:
                        failure['unloaded_regions'] = unloaded_regions
                    failures.append(failure)
            row.update(reference_times_s=span['reference_times_s'], phase_indices=span['phase_indices'],
                       core_samples=int(core.sum()), observed_core_samples=int((core & measured).sum()),
                       condition_ids=[name for name, _ in hand_load_conditions(entity, span)])
            rows[ordinal]['hands'].append(row)
            if role == 'bimanual_grasp':
                bimanual_spans.append(span)
                bimanual_rows.append(row)
        # Cross-hand pairing evaluation for overlapping bimanual_grasp spans on this entity.
        for lo, hi, active_indices in _bimanual_overlap_segments(bimanual_spans):
            seg_span = dict(reference_times_s=[lo, hi])
            seg_core = span_core(seg_span, clock, grace)
            seg_obs = measured[seg_core]
            seg_n = max(1, int(seg_core.sum()))
            seg_hands = [bimanual_spans[idx]['interaction']['hand'] for idx in active_indices]
            seg_ordinals = sorted({
                p for idx in active_indices for p in bimanual_spans[idx]['phase_indices']
                if float(ent_phases[p]['reference_times_s'][1]) > lo + 1e-12
                and float(ent_phases[p]['reference_times_s'][0]) < hi - 1e-12
            })
            seg_ordinal = seg_ordinals[0] if seg_ordinals else bimanual_spans[active_indices[0]]['phase_indices'][0]
            bm_min_cov = REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE if has_geom else REHEARSAL_GRASP_OPPOSITION_COVERAGE
            hand_actives = []
            declared_idxs = []
            touched_hs = []
            gaps_hs = []
            n_hs = []
            nv_hs = []
            for idx in active_indices:
                sp = bimanual_spans[idx]
                inter = sp['interaction']
                h_idx = hands.index(inter['hand'])
                decl = [REGIONS.index(r) for grp in inter['load_groups'] for r in grp]
                declared_idxs.append(decl)
                vals_h = regions[seg_core, h_idx, ei].copy()
                vals_h[~seg_obs] = 0.
                if has_geom:
                    g_h = gaps_all[seg_core, h_idx, ei].copy()
                    g_h[~seg_obs] = np.inf
                    t_h = (g_h <= REHEARSAL_TOUCH_GAP_M) | (vals_h >= threshold)
                    hand_actives.append(t_h[:, decl].any(axis=-1))
                    touched_hs.append(t_h)
                    gaps_hs.append(g_h)
                    if normals_all is not None and normal_valid_all is not None:
                        n_hs.append(normals_all[seg_core, h_idx, ei])
                        nv_hs.append(normal_valid_all[seg_core, h_idx, ei] & seg_obs[:, None])
                else:
                    ld_h = np.stack([lanes >= threshold for lanes in group_loads(vals_h, inter['load_groups'])], axis=-1)
                    hand_actives.append(ld_h.any(axis=-1))
            if len(hand_actives) >= 2:
                simultaneous_mask = np.sum(np.stack(hand_actives, axis=0), axis=0) >= 2
            else:
                simultaneous_mask = np.zeros(int(seg_core.sum()), dtype=bool)
            bm_sim_cov = coverage(simultaneous_mask)
            bm_opp_cos_median = None
            bm_opp_valid_cov = None
            bm_passed = True
            bm_reason = None
            if has_geom and normals_all is not None and normal_valid_all is not None:
                step_cos = []
                for s in np.flatnonzero(simultaneous_mask):
                    step_normals = []
                    for k in range(len(active_indices)):
                        if not hand_actives[k][s]:
                            continue
                        hn = _group_unit_normal(declared_idxs[k], touched_hs[k][s], nv_hs[k][s], n_hs[k][s], gaps_hs[k][s])
                        if hn is not None:
                            step_normals.append(hn)
                    if len(step_normals) >= 2:
                        pair_dots = [
                            float(np.dot(step_normals[a], step_normals[b]))
                            for a in range(len(step_normals)) for b in range(a + 1, len(step_normals))
                        ]
                        step_cos.append(min(pair_dots))
                bm_opp_valid_cov = float(len(step_cos)) / seg_n
                if (bm_sim_cov is None or bm_sim_cov < bm_min_cov
                        or not step_cos or bm_opp_valid_cov < bm_min_cov):
                    bm_passed = False
                    bm_reason = 'insufficient_bimanual_simultaneous_opposition'
                else:
                    bm_opp_cos_median = float(np.median(step_cos))
                    if bm_opp_cos_median > REHEARSAL_OPPOSITION_COS_MAX:
                        bm_passed = False
                        bm_reason = 'same_side_non_opposing_bimanual_contact'
            else:
                bm_opp_valid_cov = bm_sim_cov
                if bm_sim_cov is None or bm_sim_cov < bm_min_cov:
                    bm_passed = False
                    bm_reason = 'insufficient_bimanual_simultaneous_opposition'
            for idx in active_indices:
                brow = bimanual_rows[idx]
                prev_sim = brow.get('bimanual_simultaneous_coverage')
                brow['bimanual_simultaneous_coverage'] = (
                    bm_sim_cov if prev_sim is None
                    else (min(prev_sim, bm_sim_cov) if bm_sim_cov is not None else prev_sim)
                )
                prev_vc = brow.get('bimanual_opposition_valid_coverage')
                brow['bimanual_opposition_valid_coverage'] = (
                    bm_opp_valid_cov if prev_vc is None
                    else (min(prev_vc, bm_opp_valid_cov) if bm_opp_valid_cov is not None else prev_vc)
                )
                prev_cos = brow.get('bimanual_opposition_normal_cos_median')
                if bm_opp_cos_median is not None:
                    brow['bimanual_opposition_normal_cos_median'] = (
                        bm_opp_cos_median if prev_cos is None else max(prev_cos, bm_opp_cos_median)
                    )
                else:
                    brow.setdefault('bimanual_opposition_normal_cos_median', None)
            if not bm_passed:
                bm_failure = dict(
                    entity=entity,
                    phase_index=seg_ordinal,
                    phase_indices=seg_ordinals or bimanual_spans[active_indices[0]]['phase_indices'],
                    hand='+'.join(seg_hands),
                    hands=list(seg_hands),
                    role='bimanual_grasp',
                    reference_times_s=[lo, hi],
                    reason=bm_reason,
                    bimanual_simultaneous_coverage=bm_sim_cov,
                    bimanual_opposition_valid_coverage=bm_opp_valid_cov,
                    bimanual_opposition_coverage_min=bm_min_cov,
                )
                if bm_reason == 'same_side_non_opposing_bimanual_contact':
                    bm_failure['bimanual_opposition_normal_cos_median'] = bm_opp_cos_median
                    bm_failure['opposition_cos_max'] = REHEARSAL_OPPOSITION_COS_MAX
                elif bm_opp_cos_median is not None:
                    bm_failure['bimanual_opposition_normal_cos_median'] = bm_opp_cos_median
                failures.append(bm_failure)
        report[entity] = rows
    return dict(passed=not failures and observed_samples == len(clock), entities=report, failures=failures,
                stopped_early=stopped_early, measured_until_reference_s=measured_until_s,
                coverage_thresholds=dict(
                    grasp_per_group=REHEARSAL_GEOM_GRASP_GROUP_COVERAGE if has_geom else REHEARSAL_GRASP_GROUP_COVERAGE,
                    grasp_simultaneous=REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE if has_geom else REHEARSAL_GRASP_OPPOSITION_COVERAGE,
                    contact_per_group=REHEARSAL_GEOM_CONTACT_COVERAGE if has_geom else REHEARSAL_CONTACT_COVERAGE,
                    support_per_group=REHEARSAL_GEOM_SUPPORT_COVERAGE if has_geom else REHEARSAL_SUPPORT_COVERAGE,
                    support_upward_z_min=REHEARSAL_SUPPORT_UPWARD_Z_MIN,
                    bimanual_grasp_per_group=REHEARSAL_GEOM_GRASP_GROUP_COVERAGE if has_geom else REHEARSAL_GRASP_GROUP_COVERAGE,
                    bimanual_grasp_simultaneous=REHEARSAL_GEOM_GRASP_OPPOSITION_COVERAGE if has_geom else REHEARSAL_GRASP_OPPOSITION_COVERAGE,
                    regrasp_union=REHEARSAL_GEOM_REGRASP_UNION_COVERAGE if has_geom else REHEARSAL_REGRASP_UNION_COVERAGE,
                    region_participation=REHEARSAL_GEOM_REGION_COVERAGE if has_geom else REHEARSAL_REGION_COVERAGE,
                    touch_gap_m=REHEARSAL_TOUCH_GAP_M,
                    grasp_median_gap_max_m=REHEARSAL_GRASP_MEDIAN_GAP_MAX_M,
                    contact_median_gap_max_m=REHEARSAL_CONTACT_MEDIAN_GAP_MAX_M,
                    opposition_cos_max=REHEARSAL_OPPOSITION_COS_MAX,
                ))


def bind_surface_lanes(model, coupling, phase_contract):
    """Bind pad centers and collision geoms without choosing an object patch."""
    from .common import read_json
    from .coupling_modes import checked
    from .contact_tracking import rigid_link_collision_geoms
    from scene_adapter.embodiment import RobotEmbodimentSpec

    relations = lanes(phase_contract)
    if not relations:
        return []
    geometry = read_json(checked(coupling['geometry_contract']))
    embodiment = RobotEmbodimentSpec.from_dict(geometry['robot_embodiment'])
    surfaces = embodiment.resolve_surfaces(model)
    bindings = []
    for hand, region, entity in relations:
        surface = surfaces[hand, region]
        geoms = surface['primary_geom_ids'] if region == 'palm' else surface['pad_geom_ids']
        body = surface['body_id']
        if not geoms or not np.all(model.geom_bodyid[geoms] == body):
            raise ValueError(f'Cannot bind pad center for {hand}:{region}')
        object_body = coupling['capture_entities'][entity]['body_id']
        object_geoms = rigid_link_collision_geoms(model, object_body)
        if not object_geoms:
            raise ValueError(f'No whole rigid surface for {entity}')
        bindings.append(dict(hand=hand, region=region, entity=entity, hand_body_id=body,
            object_body_id=object_body, object_geoms=list(map(int, object_geoms)),
            hand_point_local_m=model.geom_pos[geoms].mean(axis=0).tolist()))
    return bindings


def surface_bodies(bindings):
    return sorted({row[field] for row in bindings for field in ('hand_body_id', 'object_body_id')})
