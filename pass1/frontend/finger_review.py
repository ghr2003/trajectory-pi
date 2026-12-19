"""Per-phase RGB evidence for digit contact and expected load on a named entity."""

DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
VALUES = dict(touch=('touching', 'possible', 'separated', 'unknown'),
              load=('bearing', 'unloaded', 'unknown'),
              visibility=('visible', 'partial', 'occluded', 'unknown'),
              confidence=('high', 'medium', 'low', 'unknown'))


def validate_finger_review(review, entities=None):
    if not isinstance(review, dict):
        raise ValueError('finger_review must map reviewed objects to five-digit contact predictions')
    for entity, entry in review.items():
        if not isinstance(entity, str) or not entity.strip() or (entities is not None and entity not in entities):
            raise ValueError(f'Unknown finger_review entity {entity!r}')
        if not isinstance(entry, dict) or set(entry) - {'digits', 'groups'}:
            raise ValueError('Expected digits and optional groups for each reviewed object')
        digits = entry.get('digits')
        if not isinstance(digits, dict) or set(digits) != set(DIGITS):
            raise ValueError('Predict touch for all five digits, including uncertain or unloaded digits')
        for digit, row in digits.items():
            if not isinstance(row, dict) or set(row) - VALUES.keys() - {'surface', 'evidence'}:
                raise ValueError(f'Invalid finger review for {entity}/{digit}')
            for key, choices in VALUES.items():
                if row.get(key, 'unknown' if key == 'load' else None) not in choices:
                    raise ValueError(f'{entity}/{digit} requires {key} in {choices}')
            if row['touch'] == 'separated' and row.get('load') == 'bearing':
                raise ValueError(f'A separated digit cannot carry a contact load on {entity}')
            for field in ('surface', 'evidence'):
                if field in row and not (isinstance(row[field], str) and row[field].strip()):
                    raise ValueError(f'Describe the {field} for {entity}/{digit}')
        groups = entry.get('groups', [])
        if not isinstance(groups, list):
            raise ValueError('Expected a list of finger group hypotheses')
        for group in groups:
            if not isinstance(group, dict) or set(group) != {'digits','role','confidence','evidence'}:
                raise ValueError('A finger group needs candidate digits, role, confidence and evidence')
            members = group['digits']
            if (not isinstance(members, list) or len(members) < 2 or not all(d in DIGITS for d in members)
                    or len(set(members)) != len(members)):
                raise ValueError('A group needs distinct candidate digits from the same hand')
            if (group['confidence'] not in VALUES['confidence'] or
                    not all(isinstance(group[k], str) and group[k].strip() for k in ('role','evidence'))):
                raise ValueError('Describe the observed basis and role of the finger group')


def phase_objects(roles, source_phases, entities):
    """Find each phase's material, carrying the last handled objects into release."""
    previous = set()
    for index, phase in enumerate(roles['phases']):
        first, end = phase['source_frames']
        last = end if index == len(roles['phases']) - 1 else end - 1
        expected = {pair.split('__', 1)[1] for label in ('required', 'incidental', 'unknown')
                    for pair in phase.get(label, []) if pair.split('__', 1)[1] in entities}
        overlapping = sorted((s for s in source_phases
                              if s['source_frames'][0] <= last and first <= s['source_frames'][1]),
                             key=lambda s: s['source_frames'][0])
        for source in overlapping:
            objects = set(source.get('finger_review', {}))
            objects.update(row['target'] for row in source.get('regions', {}).values()
                           if row.get('target') in entities)
            expected.update(objects)
            mode = source.get('mode')
            if mode == 'release':
                expected.update(previous)
            elif mode in ('acquire', 'maintain'):
                previous = objects or set(phase.get('finger_review', {})) or expected.copy()
            elif mode == 'free':
                previous = set()
        if not any(s.get('mode') for s in overlapping):
            previous = set(phase.get('finger_review', {})) or expected or previous
        yield phase, expected


def coverage(roles, source_phases=(), entities=()):
    if not roles or not roles.get('phases'):
        return 'unreviewed'
    reviewed = 0
    for phase, expected in phase_objects(roles, source_phases, entities):
        review = phase.get('finger_review')
        if review is not None and expected <= review.keys() and (review or not (phase['required'] or phase['incidental'])):
            reviewed += 1
    return 'complete' if reviewed == len(roles['phases']) else 'partial' if reviewed else 'unreviewed'

