"""Task-relative scope of working surfaces and moving parts at trajectory acceptance."""
from copy import deepcopy


SCHEMA = 'agent_work_part_review.v1'
INSTRUCTION = ('For each task object identify the working or load-bearing part and the behavior needed for the '
               'claimed operation. Compare the source, bound model and actual replay of that part. Geometric '
               'motion alone does not establish pressure, deformation or material effect. For a rigid task '
               'one rigid part and the observed rigid result suffice. Keep unresolved required behavior diagnostic.')


def contract(entities, declared=None):
    return dict(schema=SCHEMA, entities=sorted(set(entities)), declared_parts=declared or {},
                response_field='work_part_review', instruction=INSTRUCTION)


def from_clip(meta, config):
    """Bind existing source annotations and any additional source-backed task requirements."""
    declared = {}
    for source in (meta, config.get('task', {})):
        requirements = source.get('expected_working_parts', {})
        if not isinstance(requirements,dict) or set(requirements) - set(meta['objects']):
            raise ValueError('Expected working parts must belong to the bound clip')
        for entity, parts in requirements.items():
            if not isinstance(parts,list) or not parts:
                raise ValueError('Expected working parts must be a nonempty list')
            named = declared.setdefault(entity, {})
            for part in parts:
                if (not isinstance(part,dict) or not isinstance(part.get('part'),str) or not part['part'].strip()
                        or part.get('role') not in ('working_surface','load_bearing','working_and_load_bearing','incidental')
                        or part.get('behavior') not in ('rigid','relative_motion','contact_deformation','unknown')
                        or not isinstance(part.get('source_basis'),str) or not part['source_basis'].strip()
                        or type(part.get('requires_rebound',False)) is not bool):
                    raise ValueError('Expected work part needs its role, behavior and source basis')
                if named.setdefault(part['part'], part) != part:
                    raise ValueError('Conflicting working-part requirements for '+entity+'/'+part['part'])
    return contract(meta['objects'], {e:list(parts.values()) for e,parts in declared.items()})


def template(request):
    response = {}
    for entity in request['entities']:
        parts = request['declared_parts'].get(entity) or [
            dict(part='', role='working_surface', behavior='unknown', capability='unverified', source_basis='')]
        response[entity] = [{'capability':'unverified', **deepcopy(part), 'replay_outcome':'unknown',
                             'replay_observation':'', 'evidence':{}} for part in parts]
    return response


def mechanism_check(entity, parts, matches_model):
    from scene_adapter.mechanism_review import validate_working_parts

    validate_working_parts(entity, parts, matches_model=matches_model)


def gaps(request, response, actual_evidence, matches_model):
    if request.get('schema') != SCHEMA:
        raise ValueError('Unsupported work-part review version')
    if not isinstance(response, dict):
        return ['Missing work-part review for task objects'] if request['entities'] else []
    unresolved = []
    has_task_part = False
    for entity in request['entities']:
        parts = response.get(entity)
        if not isinstance(parts, list) or not parts:
            unresolved.append('Missing work-part assessment: '+entity)
            continue
        named = {}
        for part in parts:
            if not isinstance(part, dict) or not str(part.get('part') or '').strip():
                unresolved.append('Identify the reviewed working or load-bearing part: '+entity)
                continue
            name = part['part']
            if not isinstance(name, str) or name in named:
                raise ValueError('Work parts must have unique names within an entity')
            named[name] = part
            if part.get('role') not in ('working_surface','load_bearing','working_and_load_bearing','incidental'):
                unresolved.append('Unresolved role: '+entity+'/'+name)
                continue
            if not isinstance(part.get('source_basis'), str) or not part['source_basis'].strip():
                unresolved.append('Unresolved source observations: '+entity+'/'+name)
            if part['role'] == 'incidental':
                continue
            has_task_part = True
            if part.get('behavior') not in ('rigid','relative_motion','contact_deformation') or part.get('capability') != 'represented':
                unresolved.append('Task-relevant work part unrepresented or uncertain: '+entity+'/'+name)
                continue
            if type(part.get('requires_rebound', False)) is not bool or (part.get('requires_rebound') and part['behavior']=='rigid'):
                unresolved.append('Required internal recovery cannot be demonstrated by rigid-body motion: '+entity+'/'+name)
                continue
            if part['behavior'] != 'rigid':
                try:
                    mechanism_check(entity, [part], matches_model)
                except (ValueError, OSError, ImportError) as exc:
                    unresolved.append(f'Unverified mechanism {entity}/{name}: {exc}')
                    continue
            refs = part.get('evidence')
            if not isinstance(refs,dict) or not refs or any(k not in actual_evidence or actual_evidence[k]!=v for k,v in refs.items()):
                unresolved.append('Missing or mismatched actual replay evidence: '+entity+'/'+name)
            if (part.get('replay_outcome') != 'observed' or not isinstance(part.get('replay_observation'),str)
                    or not part['replay_observation'].strip()):
                unresolved.append('Required work-part behavior not demonstrated: '+entity+'/'+name)
        for previous in request['declared_parts'].get(entity, []):
            if previous.get('role') == 'incidental':
                continue
            seen = named.get(previous['part'], {})
            if (seen.get('role') != previous['role']
                    or (previous['behavior'] != 'unknown' and seen.get('behavior') != previous['behavior'])
                    or (previous.get('requires_rebound') and seen.get('requires_rebound') is not True)
                    or previous.get('capability', 'represented') != 'represented'):
                unresolved.append('Published work-part scope requires a revised model or reference: '+entity+'/'+previous['part'])
    if request['entities'] and not has_task_part:
        unresolved.append('Identify the object bearing the task interaction')
    return unresolved
