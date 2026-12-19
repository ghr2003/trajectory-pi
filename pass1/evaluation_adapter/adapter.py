"""Bind fresh video-derived inputs through existing R5 evaluation APIs.

No simulator, estimator, fitting, search, or legacy episode input is loaded.
The caller supplies fresh bundle/compiled/measurement products. A failed CLI
conversion is recorded once and returned to the pipeline without repair.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

POLICY_SHA256 = '7b404c930ee3f1a85695accedb81b281fe7e0cee20b32736a88ef05c1866b6cd'


def fixed_policy():
    raw = Path(__file__).with_name('R5_NUMERIC_POLICY.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY_SHA256:
        raise ValueError('Frozen R5 numerical policy changed')
    return json.loads(raw)


def primary_contact_object(roles, provenance, declared=None):
    """Resolve the one scalar contact domain, independently of all pose tracking."""
    objects = [name for name, role in roles.items() if role == 'manipulated']
    if 'primary_contact_object' in provenance:
        primary = provenance['primary_contact_object']
        if not isinstance(primary, str) or primary not in objects or (declared is not None and primary != declared):
            raise ValueError('Declared primary contact object disagrees with the manipulated contact domain')
        return primary
    if declared is not None and declared in objects:
        return declared
    if len(objects) != 1 or declared is not None:
        raise ValueError('Select one explicit primary contact object among the manipulated entities')
    return objects[0]


def primary_contact_target(roles, provenance, declared=None):
    targets = [name for name, role in roles.items() if role in ('receptacle', 'work_surface')]
    source = provenance.get('source_support_domain')
    if not targets and source is not None:
        targets = [source['entity_id']]
    if 'primary_contact_target' in provenance:
        primary = provenance['primary_contact_target']
        if not isinstance(primary,str) or primary not in targets or (declared is not None and primary != declared):
            raise ValueError('Declared primary contact target disagrees with the environment contact domain')
        return primary
    if declared is not None and declared in targets:
        return declared
    if len(targets) != 1 or declared is not None:
        raise ValueError('Select one explicit primary contact target among the environment entities')
    return targets[0]


def validate_work_surface_binding(bundle, task, reference, domains):
    """Check contact domain identity independently of free-entity tracking."""
    roles = bundle['intent']['entity_roles']
    scene = bundle['scene']['entities']
    initial = task['initial_state'].get('entities', {})
    if initial and any(name not in initial or scene[name]['body_name'] != initial[name]['body_name']
                       for name in domains.values()):
        raise ValueError('Contact domain bodies differ between the scene and compiled initial state')
    provenance = reference['provenance']
    primary_contact_object(roles, provenance, domains['object'])
    primary_contact_target(roles, provenance, domains['target'])
    if roles.get(domains['hand']) != 'actor':
        raise ValueError('Hand contact domain must be an actor')
    target = domains['target']
    source = provenance.get('source_support_domain')
    if not ((roles.get(target) in ('work_surface', 'receptacle') and source is None) or
            (source and source.get('entity_id') == target and roles.get(target) == 'context')):
        raise ValueError('Target contact domain differs from the declared environment')
    moving = {name for name, role in roles.items() if role == 'manipulated' or
              (role == 'workpiece' and scene.get(name, {}).get('kind') == 'free')}
    require_tracks = len(moving) > 1 or 'primary_contact_object' in provenance
    for name in moving:
        for entities in (scene, initial):
            if ((entities or require_tracks) and
                    (name not in entities or entities[name].get('kind', None if require_tracks else 'free') != 'free')):
                raise ValueError('A tracked movable entity must be free in both scene and reset: ' + name)
        if initial and scene[name].get('body_name') != initial[name].get('body_name'):
            raise ValueError('Tracked body differs between the scene and compiled initial state: ' + name)
        if require_tracks and name not in reference['object_targets']:
            raise ValueError('Missing pose reference for movable entity: ' + name)
    surfaces = {entity for entity, role in roles.items() if role == 'work_surface'}
    if not surfaces:
        return
    targets = reference['object_targets']
    for entity in surfaces:
        if any(entities.get(entity, {}).get('kind') != 'static' for entities in (scene, initial)):
            raise ValueError('A work_surface must be static in the declared scene and compiled initial state')
        if entity in targets:
            raise ValueError('A work_surface is contact/support geometry and cannot have a pose tracking goal')
    if roles.get(domains['target']) not in ('work_surface', 'receptacle'):
        raise ValueError('Target geometry must bind the declared work surface or receptacle')
    if domains['target'] in surfaces:
        tool = domains['object']
        if roles.get(domains['hand']) != 'actor' or roles.get(tool) != 'manipulated':
            raise ValueError('Work-surface contact domains need the declared actor and manipulated tool')
        if tool not in targets or any(entities.get(tool, {}).get('kind') != 'free' for entities in (scene, initial)):
            raise ValueError('Work-surface tracking needs the free manipulated tool and its reference trajectory')


def same_pose(a,b):
    # Geometry fitting/rotation serialization introduces sub-nanometre noise.
    return len(a)==len(b) and all(len(row)==len(other) and
        all(math.isclose(x,y,rel_tol=0.,abs_tol=1e-8) for x,y in zip(row,other))
        for row,other in zip(a,b))


def tracking_policy(term_name, *, reference, intent, object_target_policies, policy, initial_entities=None):
    """Map declared entity roles to existing R5 terms, without entity-name rules."""
    if term_name in ('wrist_position', 'wrist_orientation'):
        return policy['tracking_roles'][term_name]
    prefix, entity, component = term_name.split('/')
    if prefix != 'object' or component not in ('position', 'orientation'):
        raise ValueError('Unmapped reference tracking term: ' + term_name)
    role = intent.get('entity_roles', {}).get(entity)
    if role in ('manipulated', 'workpiece'):
        if initial_entities is not None and initial_entities.get(entity, {}).get('kind') != 'free':
            raise ValueError('A pose-tracked movable entity must be free in the compiled scene')
        if object_target_policies.get(entity, {}).get('required', True) is not True:
            raise ValueError('Movable-object R5 tracking remains required')
        name = 'manipulated'
    elif role == 'receptacle':
        declaration = object_target_policies.get(entity, {})
        if declaration.get('required',True) is True:
            if initial_entities is None or initial_entities.get(entity,{}).get('kind')!='free':
                raise ValueError('A pose-tracked receptacle must be free in the compiled scene')
            return policy['tracking_roles']['manipulated_'+component]
        if declaration.get('required') is not False or not declaration.get('evidence_refs'):
            raise ValueError('Preserve-initial receptacle target needs explicit optionality and evidence')
        target = reference['object_targets'][entity]
        poses = [pose for pose, valid in zip(target['poses'], target['valid']) if valid]
        if not poses or any(not same_pose(pose,poses[0]) for pose in poses):
            raise ValueError('R5 preserve-initial target must be explicitly constant')
        if initial_entities is not None and not same_pose(poses[0],initial_entities[entity]['T_world_body']):
            raise ValueError('Preserve-initial target differs from the same fresh initial pose')
        name = 'preserve_initial'
    else:
        raise ValueError('Explicit supported target role required for ' + entity)
    return policy['tracking_roles'][name + '_' + component]


def bind_native(bundle, compiled_task, measurement_profile, measurement_binding, *,
                object_target_policies=None, reference_id=None, interaction_scoring=None):
    """Return sealed native spec, continuous target pack, clock and binding audit.

    Existing builder policies use {entity: {required: bool, evidence_refs: [...]}}.
    No default paths, entity ids, episode length, source camera, poses or reset
    are supplied here. Input lineage remains the upstream pipeline's evidence.
    """
    from video_guided_retarget.evaluation._numeric import plain, digest
    from video_guided_retarget.evaluation.builder import spec_from_compiled_task
    from video_guided_retarget.evaluation.config import normalize_spec
    from video_guided_retarget.evaluation import joint_ranges, hand_shape, reference_shape
    from video_guided_retarget.authoring.reference_shape import PreparedReferenceShape
    from video_guided_retarget.contracts.fidelity import finalize_fidelity_policy

    bundle, task, profile, binding = map(plain, (bundle, compiled_task, measurement_profile, measurement_binding))
    policies = copy.deepcopy(plain(object_target_policies or {}))
    if task['bundle_id'] != bundle['bundle_id'] or task['reference'] != bundle['reference']:
        raise ValueError('Fresh bundle/compiled reference identity mismatch')
    choices = [r for r in task['reference'] if reference_id is None or r['reference_id'] == reference_id]
    if len(choices) != 1:
        raise ValueError('Select exactly one fresh canonical reference')
    ref = choices[0]; controller = task['controller_binding']; intent = bundle['intent']
    if not ref.get('provenance', {}).get('whole_hand_contract'):
        raise ValueError('Fresh model-bound whole-hand contract required')
    domains = ref['provenance']['whole_hand_contract']['domain_entities']
    validate_work_surface_binding(bundle, task, ref, domains)
    if (profile.get('object_entity'), profile.get('target_entity')) != (domains['object'], domains['target']):
        raise ValueError('Native measurement roots must match the sealed object and target contact domains')
    if any(profile.get(k) for k in ('semantic_containment', 'physical_containment', 'cavity')) or binding.get('supported_transfer'):
        raise ValueError('Ordinary native measurement binding required')
    identity = binding['model_identity']
    if (identity['compiled_task_id'] != task['compiled_task_id'] or
            identity['controller_binding_id'] != controller['controller_binding_id']):
        raise ValueError('Fresh measurement/model/controller identity mismatch')
    context = binding['run_context']
    if any(context.get(k) != v for k, v in [('mode', 'formal'), ('evidence_kind', 'physical'), ('origin_kind', 'bundle_initial')]):
        raise ValueError('Original ordinary-physics run context required')
    numeric = fixed_policy()
    spec = spec_from_compiled_task(task, evaluation_spec_id='evaluation:unsealed',
        measurement_spec_id=identity['measurement_spec_id'], channels=binding['channels'],
        scales=numeric['scales'], intent=intent, reference_id=ref['reference_id'],
        motion_terms=numeric['motion_terms'], alignments=binding.get('alignments', {}),
        object_target_policies=policies, interaction=dict(run_context=copy.deepcopy(context)))
    spec.parameters.update(measurement_binding_id=binding['measurement_binding_id'],
        measurement_model_identity=copy.deepcopy(identity),
        camera_registration=copy.deepcopy(binding.get('camera_registration', {})),
        progress_weight=numeric['progress_weight'], unknown_penalty=numeric['unknown_penalty'])
    joint_ranges.configure_native(spec, controller, identity)
    hand_shape.configure_contract(spec, task, binding)
    shape = binding['whole_hand']['shape_features']
    sampler = PreparedReferenceShape(ref, shape, expected_reference_id=ref['reference_id'])
    pack = sampler.make_target_pack(feature_policy=numeric['whole_hand_feature_policy'],
        basis='Frozen R5 nominal-point preferences applied to the fresh video-derived reference; no phase or physical-success classifier.',
        evidence_refs=ref['joint_metadata']['evidence_refs'])
    reference_shape.configure(spec, reference=ref, shape_binding=shape, target_pack=pack,
        feature_channels={t['feature']: t['feature'] for t in numeric['whole_hand_feature_policy']})
    for term in spec.parameters['tracking_terms']:
        term.update(tracking_policy(term['name'], reference=ref, intent=intent,
            object_target_policies=policies, policy=numeric, initial_entities=task['initial_state']['entities']))
    duration = ref['time_s'][-1]; rule = numeric['clock']
    clock = finalize_fidelity_policy(dict(reference_id=ref['reference_id'], reference_duration_s=duration,
        clock=dict(reference_time_knots_s=ref['time_s'], reference_progress_knots=ref['progress'],
            nominal_rate=rule['nominal_rate'], step_dt_s=controller['step_dt_s'],
            max_delay_s=rule['delay_duration_ratio']*duration,
            max_elapsed_s=rule['elapsed_duration_ratio']*duration,
            basis='Frozen R5 duration ratios on the exact fresh reference clock; no tuning or appended tail.'),
        neighborhood=dict(terms=[], mode='disabled'), custody=dict(enabled=False),
        provenance=dict(evaluation_mode='clock_budget_only', confidence_is_probability=False,
            require_command_clock=True, implementation_revision='m05.clock_only_known_and_compact_export.r3',
            basis='Original reference clock only; no new physical or operation-phase gate.')))
    spec.parameters.update(reference_fidelity=clock, profile_revision='video_only_r5_input_adapter_v1')
    if 'interaction_scoring' in profile or interaction_scoring is not None:
        from video_guided_retarget.evaluation.interaction_scoring import validate
        if interaction_scoring is None or 'interaction_scoring' not in profile:
            raise ValueError('Active interaction measurements require the matching evaluation binding')
        validate(interaction_scoring)
        roles = profile['interaction_scoring']['declarations']
        observed = [(r['id'], r['kind']) for r in roles]
        expected = [(d['id'], d['kind']) for d in interaction_scoring['declarations']]
        if observed != expected:
            raise ValueError('Native measurement and evaluation interaction modules differ')
        spec.parameters['interaction_scoring'] = copy.deepcopy(interaction_scoring)
    normalized = normalize_spec(spec)
    for key in ('custody_channel', 'handoff_channel', 'custody_continuity_channels',
                'source_adjustment_channels', 'supported_transfer', 'task_profile'):
        if normalized.get(key):
            raise ValueError('Unrequested task-state consumer: ' + key)
    normalized['evaluation_spec_id'] = 'evaluation:' + digest({k:v for k,v in normalized.items() if k != 'evaluation_spec_id'})
    if normalize_spec(normalized) != normalized:
        raise ValueError('Native specification normalization changed after sealing')
    public = dict(evaluation_spec_id=normalized['evaluation_spec_id'], measurement_spec_id=normalized['measurement_spec_id'],
        parameters={k:v for k,v in normalized.items() if k not in ('evaluation_spec_id', 'measurement_spec_id')})
    audit = dict(reference_id=ref['reference_id'], reference_frames=len(ref['time_s']), duration_s=duration,
        numeric_policy_sha256=POLICY_SHA256, contract_id=ref['provenance']['whole_hand_contract']['contract_id'],
        target_pack_id=pack['target_pack_id'], clock_policy_id=clock['policy_id'],
        source_evidence_preserved=normalized['source_evidence'] == ref.get('evidence', {}),
        run_context_preserved=normalized['run_context'] == context, estimated_metric_scale_accepted=True,
        task_success_claimed=False, raw_input_lineage_certified_by_adapter=False,
        task_success_interpretation='Command completion or an empty required-event set is not physical pickup/placement success.',
        physics_steps_added=0, gpu_jobs=0)
    return dict(NATIVE_EVALUATION_SPEC=public, CLOCK_POLICY=clock, REFERENCE_SHAPE_TARGET_PACK=pack, BINDING_AUDIT=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'bundle', 'compiled-task', 'measurement-profile', 'measurement-binding', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--object-target-policies')
    parser.add_argument('--reference-id')
    parser.add_argument('--interaction-scoring')
    args = parser.parse_args(); out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=False)
    inputs = {}
    def read(name, filename):
        path = Path(filename).resolve(); raw = path.read_bytes()
        inputs[name] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
        return json.loads(raw)
    def write(name, value):
        path = out/(name+'.json'); path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n')
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    try:
        source = Path(args.source_root).resolve(); sys.path.insert(0, str(source/'src'))
        results = bind_native(read('bundle', args.bundle), read('compiled_task', args.compiled_task),
            read('measurement_profile', args.measurement_profile), read('measurement_binding', args.measurement_binding),
            object_target_policies=read('object_target_policies', args.object_target_policies) if args.object_target_policies else {},
            reference_id=args.reference_id, interaction_scoring=(
                read('interaction_scoring', args.interaction_scoring) if args.interaction_scoring else None))
        files = {name:write(name, value) for name, value in results.items()}
        status = dict(status='FRESH_REFERENCE_NATIVE_SPEC_BOUND', inputs=inputs, files=files,
            source_root=str(source), adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            physics_steps_added=0, gpu_jobs=0, input_repairs=0, task_success_claimed=False)
        write('RESULT', status); print(json.dumps(status, ensure_ascii=False)); return 0
    except Exception as error:
        status = dict(status='CONVERSION_FAILED_RECORDED_NO_REPAIR', inputs=inputs,
            error_type=type(error).__name__, error=str(error), input_repairs=0, attempts=1,
            physics_steps_added=0, gpu_jobs=0, task_success_claimed=False)
        write('RESULT', status); print(json.dumps(status, ensure_ascii=False)); return 2


if __name__ == '__main__':
    raise SystemExit(main())
