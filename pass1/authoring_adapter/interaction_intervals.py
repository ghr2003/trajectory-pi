"""Resolve canonical hand-region evidence on the source frame clock."""
from frontend.components import checked, read


def interaction_intervals(document, frames, mapping, *, required_only=False):
    semantic = read(checked(document['video_semantic_spec']))
    known = set(map(int, frames))
    intervals = set()
    for entity, record in semantic['entities'].items():
        if entity not in mapping:
            raise ValueError(f'Phase contact target is not bound: {entity}')
        for phase in record['phases']:
            lo, hi = phase['source_frames']
            if not {lo, hi} <= known:
                raise ValueError(f'Phase contact clock is not bound: {entity}')
            for interaction in phase['hand_interactions']:
                if required_only and interaction['role'] != 'grasp':
                    continue
                for group in interaction['load_groups']:
                    for region in group:
                        intervals.add((interaction['hand'], entity, region, lo, hi))
    return [dict(hand=hand, entity=entity, digit=region, source_frames=[lo, hi])
            for hand, entity, region, lo, hi in sorted(intervals)]
