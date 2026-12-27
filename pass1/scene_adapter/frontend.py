"""Thin frontend/deployment bridge; no hand-written artifact hashes or geom IDs."""
from pathlib import Path
import copy
import math

from .adapter import read_json, sha, require, ref, Inputs
from frontend.retarget_refresh import verified_origin
from pass1.frontend.contracts import initial_support, participating_hands, phases_by_hand, validate_scene_entities


def robot_for_hand(config, side):
    robot = copy.deepcopy(config['robots_by_hand'][side])
    require(isinstance(robot, dict), f'Physical assembly requires a deployed {side} robot model')
    return robot


def build_input_manifest(frontend_path, deployment_path, hints_path):
    frontend_path = Path(frontend_path).resolve()
    run_root = frontend_path.parent
    frontend = read_json(frontend_path); deployment = read_json(deployment_path); hints = read_json(hints_path)
    require(frontend.get('schema') == 'video_only_frontend_manifest_v1' and
            frontend.get('status') == 'conversion_complete', 'Fresh frontend conversion is not complete')
    require(frontend.get('uses_egodex_labels') is False, 'Frontend must declare RGB-only inputs')
    from pass1.frontend.evidence_provenance import enforce_manifest_provenance_integrity
    enforce_manifest_provenance_integrity(frontend)
    require(hints.get('schema') == 'video_only_agent_hints_v1', 'Current RGB hints envelope required')
    require(frontend['hints_sha256'] == sha(hints_path), 'Hints differ from the completed frontend run')
    source = frontend['source']; video = Path(source['video']).resolve()
    require(sha(video) == source['video_sha256'] == hints['reconstruction']['source']['video_sha256'], 'Source video mismatch')
    backend = deployment.get('backend', deployment)
    config = backend.get('scene_adapter', backend)
    required = ['physics', 'collision', 'optimizer_policy']
    require(all(k in config for k in required), 'Deployment backend.scene_adapter needs robot, physics, collision, optimizer_policy')
    runtime_source = config.get('runtime_source', backend.get('runtime_source'))
    require(bool(runtime_source), 'Deployment backend.runtime_source required')
    observation_origin = verified_origin(frontend_path, frontend)
    scope = {'run_root': str(run_root)}
    if observation_origin is not None:
        scope['reused_observations_root'] = str(observation_origin.parent)
    inputs = Inputs(scope, run_root)
    artifacts = {key: {'path': str(inputs.artifact(value)), 'sha256': value['sha256']}
                 for key, value in frontend['artifacts'].items()}
    bound_hints = artifacts.get('hints', ref(hints_path))
    require(bound_hints['sha256'] == frontend['hints_sha256'], 'Archived frontend hints differ from the reviewed hints')
    physics = copy.deepcopy(config['physics'])
    masses = physics['entity_mass_kg'] if 'entity_mass_kg' in physics else {}
    physical = config.get('entities', {})
    entities = {}
    declared = hints['scene_entities']
    require(isinstance(declared, dict) and declared and declared == frontend['scene_entities'],
            'Scene entity declarations differ from the bound reconstruction')
    validate_scene_entities(declared, [obj['id'] for obj in frontend['objects']])
    for obj in frontend['objects']:
        name = obj['id']
        spec = copy.deepcopy(physical.get(name, {}))
        review = declared[name]
        require(review['kind'] in ('free', 'static'),
                f'Physical assembly needs an explicit free/static kind for observed entity {name}')
        spec.update(asset_id=name, role=review['role'], kind=review['kind'])
        for key in ('mass_kg', 'collision_representation'):
            if key in review:
                spec[key] = review[key]
        spec['initial_support'] = initial_support(name, review, declared)
        if 'mass_kg' not in spec:
            if name in masses:
                spec['mass_kg'] = masses[name]
            elif physics.get('default_mass_mode') == 'volume_density':
                density = physics.get('default_density_kg_m3')
                clamp = physics.get('default_mass_clamp_kg')
                require(isinstance(density, (int, float)) and not isinstance(density, bool)
                        and math.isfinite(density) and float(density) > 0,
                        'volume_density default mass requires positive finite default_density_kg_m3')
                require(isinstance(clamp, (list, tuple)) and len(clamp) == 2
                        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in clamp)
                        and 0 < float(clamp[0]) <= float(clamp[1]),
                        'volume_density default mass requires valid default_mass_clamp_kg [min, max]')
                spec['mass_source'] = 'default_volume_density'
            else:
                require('default_mass_kg' in physics, f'Declare entity_mass_kg[{name!r}] or default_mass_kg in physics')
                spec['mass_kg'] = physics['default_mass_kg']
        entities[name] = spec
    intent = {}
    input_mode = str(frontend.get('input_source_mode') or '')
    is_mocap_frontend = input_mode == 'optional_mocap_frontend'
    is_rgbd_frontend = input_mode == 'rgbd_frontend'
    descriptions = [x.get('text', x.get('note', x['role'])) for x in hints['reconstruction'].get('objects', []) if x['role'] in entities]
    if is_mocap_frontend:
        desc_prefix = 'Mocap reference interaction: '
    elif is_rgbd_frontend:
        desc_prefix = 'RGB-D metric interaction: '
    else:
        desc_prefix = 'RGB-reviewed interaction: '
    intent.setdefault('description', desc_prefix + '; '.join(descriptions))
    reviewer = (hints['reconstruction'].get('review') or {}).get('reviewer')
    default_rel_source = (
        'stage1_authoring_relation'
        if is_mocap_frontend or reviewer in ('optional_mocap_frontend', 'pass1_intake_canonical')
        else 'stage1_visual_relation'
    )
    preserved_relations = []
    for rel in hints['reconstruction'].get('relations', []) or []:
        if not isinstance(rel, dict):
            continue
        subj = rel.get('subject')
        obj_end = rel.get('object', rel.get('target'))
        if not (isinstance(subj, str) and subj.strip() and isinstance(obj_end, str) and obj_end.strip()):
            continue
        entry = copy.deepcopy(rel)
        entry.setdefault('source', default_rel_source)
        preserved_relations.append(entry)
    intent.setdefault('relations', preserved_relations)
    sides = participating_hands(hints)
    intent.setdefault('requires_acquisition', any(
        phase.get('mode') == 'acquire' for phases in phases_by_hand(hints).values() for phase in phases))
    intent.setdefault('uncertainties', ['Estimated dimensions and hidden surfaces are model hypotheses'])
    collision = copy.deepcopy(config['collision'])
    from .embodiment import RobotEmbodimentSpec
    embodiment = RobotEmbodimentSpec.from_dict(config['robot_embodiment'])
    robots = {}
    for side in sides:
        robot = robot_for_hand(config,side)
        require(embodiment.hand_for_root(robot['root_body'])[0] == side, 'Robot embodiment side differs')
        if isinstance(robot['model'],str): robot['model']=ref(robot['model'])
        robots[side]=robot
    for name,spec in entities.items():
        if 'initial_support' not in spec:
            raise ValueError('Declare initial support evidence (environment, hand_held, airborne or static): '+name)
    document = dict(schema='video_only.scene_adapter_input.v1', run_id=run_root.name, run_root=str(run_root),
        source=dict(video=ref(video), timeline=artifacts['timeline'], fps=source['fps'],
                    frame_count=source['frame_count'], image_size_wh=source['image_size_wh']),
        prepared=artifacts['prepared_manifest'], joint_result=artifacts['joint_result'],
        retarget_binding=artifacts['sharpa_binding'], assets=artifacts['assets'],
        hands=sides,robots_by_hand=robots,robot_embodiment=embodiment.to_dict(),
        physics=physics,collision=collision,entities=entities,intent=intent,
        initial_calibration=copy.deepcopy(config['initial_calibration']),
        reference_refinement=copy.deepcopy(config['reference_refinement']),
        reference_config=copy.deepcopy(config['reference_config']),
        optimizer_policy=copy.deepcopy(config['optimizer_policy']),runtime_source=runtime_source,
        frontend_manifest=ref(frontend_path),deployment=ref(deployment_path),hints=bound_hints)
    from authoring_adapter.state import initial_state
    document['authoring_state'] = initial_state(dict(frontend=sha(frontend_path),
        source=source['video_sha256'], deployment=sha(deployment_path)))
    resource_state = deployment.get('compute_resources', {}).get('state_dir')
    if resource_state:
        document['collision_cache_root'] = str(Path(resource_state).resolve().parent / '.coacd_cache')
    if observation_origin is not None:
        document['reused_observations_root'] = str(observation_origin.parent)
    return document
