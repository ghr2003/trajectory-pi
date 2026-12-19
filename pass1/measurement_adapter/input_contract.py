"""Pure-data interface checks. No model loading, calibration, or physics."""
import math


def validate_input(task, reference_id, object_entity, target_entity,
                   source_support_geoms, target_support_geoms):
    references = [r for r in task['reference'] if r['reference_id'] == reference_id]
    if len(references) != 1:
        raise ValueError('Exactly one explicitly selected reference is required')
    reference = references[0]
    times = reference['time_s']
    if (len(times) < 2 or any(type(t) not in (int, float) or not math.isfinite(t) for t in times)
            or times[0] != 0 or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError('Reference needs finite increasing video times beginning at zero')
    initial = task['initial_state']
    if initial['native_step'] != 0 or initial['time_s'] != 0:
        raise ValueError('Original bundle initial state must be at step/time zero')
    entities = initial['entities']
    if object_entity == target_entity:
        raise ValueError('Object and target roles must name distinct entities')
    if object_entity not in entities or target_entity not in entities:
        raise ValueError('Unknown native contact entity')
    if entities[object_entity]['kind'] != 'free':
        raise ValueError('Measured object must be a free rigid body')
    if entities[target_entity]['kind'] not in ('free', 'static'):
        raise ValueError('Target must be a free or static rigid body')
    for role in (object_entity, target_entity):
        if not isinstance(entities[role]['body_name'], str) or not entities[role]['body_name']:
            raise ValueError('Entity role needs an explicit model body name')
    support_domain = reference['provenance'].get('source_support_domain')
    if support_domain is not None:
        if (support_domain != {'entity_id': target_entity, 'geom_names': source_support_geoms}
                or entities[target_entity]['kind'] != 'static' or target_entity in reference['object_targets']
                or target_support_geoms):
            raise ValueError('Environment-only contact must bind the physical source support without a destination')
        groups = (source_support_geoms,)
    else:
        groups = (source_support_geoms, target_support_geoms)
    for names in groups:
        if not names or any(not isinstance(n, str) or not n for n in names) or len(names) != len(set(names)):
            raise ValueError('Support group needs unique explicit geometry names')
    if set(source_support_geoms) & set(target_support_geoms or []):
        raise ValueError('Source and target support groups must be disjoint')
    contract = reference['provenance']['whole_hand_contract']
    if contract['model_sha256'] != task['model']['sha256']:
        raise ValueError('Whole-hand contract must bind the freshly compiled model')
    domains = contract['domain_entities']
    if (domains['object'], domains['target']) != (object_entity, target_entity):
        raise ValueError('Native object and target must match the sealed contact domains')
    if reference['provenance'].get('primary_contact_object', object_entity) != object_entity:
        raise ValueError('Native object differs from the published primary contact object')
    if set(reference['object_targets']) - set(entities):
        raise ValueError('A tracked reference entity is absent from the compiled initial state')
    return reference


def tracked_native_channels(reference, entities, object_ids, channels):
    """Scope the scalar contact profile separately from per-object state channels."""
    tracked = sorted(name for name in reference['object_targets'] if entities[name]['kind'] == 'free')
    motion = []
    free_bodies = set()
    for name in tracked:
        if name not in object_ids:
            raise ValueError('Missing native free body for tracked entity: ' + name)
        if object_ids[name] in free_bodies:
            raise ValueError('Two tracked entities refer to the same native free body')
        free_bodies.add(object_ids[name])
        velocity = []
        for field, source in (('position', 'position_world'), ('orientation', 'quaternion_wxyz'),
                              ('linear_velocity', 'linear_velocity_world'), ('angular_velocity', 'angular_velocity_world')):
            channel = channels.get(f'object/{name}/{field}')
            is_velocity = field.endswith('velocity')
            if is_velocity:
                velocity.append(channel is not None)
                if channel is None and len(tracked) == 1:
                    continue  # Historical single-object runtimes may publish pose alone.
            if (not isinstance(channel, dict) or channel.get('path') != f'object_states.{name}.{source}'
                    or channel.get('phase') != 'post_forward_view' or channel.get('metadata_group') != 'object_states'
                    or channel.get('step_offset') != 0):
                raise ValueError(f'Invalid native state channel for {name}/{field}')
            if is_velocity and (channel.get('units') != ('m/s' if field == 'linear_velocity' else 'rad/s')
                                or channel.get('reference_frame') != 'world' or channel.get('reference_point') != 'body_origin'):
                raise ValueError(f'Invalid native motion convention for {name}/{field}')
        if all(velocity):
            motion.append(name)
        elif any(velocity):
            raise ValueError('Incomplete native velocity binding for ' + name)
    return tracked, motion
