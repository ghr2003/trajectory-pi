"""Adaptive overlapping MoSE3 evidence before dense joint-scene registration."""
import argparse
import copy
from pathlib import Path
import sys

if __package__ in (None,''):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    import core  # noqa: E402,F401
    import pass1  # noqa: E402,F401


def configuration(deployment,hints):
    from motion.contracts import fields,require
    default=deployment.get('motion',{}).get('registration')
    override=hints.get('registration',{}).get('motion')
    if default is None and override is None:return None
    value=copy.deepcopy(default or {});value.update(copy.deepcopy(override or {}))
    allowed={'mode','entities','sampling','inference','alignment','fit','interpolation','resources','reason'}
    fields(value,allowed,{'mode'})
    require(value['mode'] in ('constraints','disabled'),'Motion mode must be constraints or disabled')
    if value['mode']=='disabled':
        require(str(value.get('reason','')).strip(),'Disabled motion needs an explicit reason')
        return value
    fields(value,allowed,allowed-{'entities','reason'})
    from motion.sampling import validate_policy
    from motion.aggregate import policy,robust_policy
    from motion.consume import interpolation_policy
    validate_policy(value['sampling']);policy(value['fit']);interpolation_policy(value['interpolation'])
    alignment=value['alignment'];keys={'method','max_points','max_residual_over_extent','robust','min_visibility_logit','min_depth'}
    fields(alignment,keys,keys);require(alignment['method']=='background_points_sim3','Static depth alignment required')
    robust_policy(alignment['robust'])
    return value


def requests(deployment,hints):
    """Validate policy; actual source IDs require decoding the original frame motion."""
    from motion.contracts import require,positive
    config=configuration(deployment,hints)
    if config is None or config['mode']=='disabled':return config,None,None
    model=deployment.get('motion',{}).get('mose3')
    require(model is not None,'Enabled motion needs an explicitly deployed MoSE3 model')
    dynamic=[o['id'] for o in hints['registration']['objects'] if not o['static']]
    entities=config.get('entities',dynamic)
    require(isinstance(entities,list) and len(set(entities))==len(entities) and set(entities)<=set(dynamic),
            'Select declared dynamic objects for motion evidence')
    if not entities:return config,None,None
    resources=config['resources']
    for key in ('max_frames','max_output_bytes','timeout_s'):positive(resources[key],key,integer=True)
    require(config['sampling']['window_frames']<=resources['max_frames']<=model['max_frames'],
            'Adaptive window exceeds deployed frame budget')
    template=dict(tool='motion',backend='mose3',inference=copy.deepcopy(config['inference']),
                  products=dict(dense_se3=False),resources=copy.deepcopy(resources))
    return config,template,dict(entities=entities,exclude_entities=dynamic)


def run(root):
    from motion.contracts import arrays,binding,checked,read,require,write
    from motion.dependencies import validate_selection,capture
    from motion.producer import source_clock,validate_request,request_limits
    from motion.sampling import select_frames,windows
    root=Path(root).resolve();deployment=read(root/'inputs/DEPLOYMENT.json');hints=read(root/'inputs/HINTS.json')
    config,template,domain=requests(deployment,hints)
    selection_path=root/'inputs/MOTION_SELECTION.json';status=root/'MOTION_PIPELINE.json'
    if selection_path.exists():
        require(config is not None and config['mode']=='constraints','Selected prior requires enabled constraints')
        selected=read(selection_path);validate_selection(selected['selection'],selected['components'],selected['video_sha256'])
        require(selected['selection']['interpolation']==config['interpolation'],'Reused motion policy differs')
        write(status,dict(status='reused_selected_prior',mode='constraints',selection=binding(selection_path),
            model_forward_requested=False,physics_steps=0));return
    if template is None:
        write(status,dict(status='disabled' if config is None or config['mode']=='disabled' else 'no_dynamic_objects',
            reason=(config or {}).get('reason','not configured' if config is None else 'No dynamic objects'),
            model_forward_requested=False,physics_steps=0));return
    manifest=read(root/'FRONTEND_MANIFEST.json');video=Path(manifest['source']['video'])
    from frontend.components import compose,failed_frontend_observations
    if manifest.get('component_assembly'):scene=read(checked(manifest['component_assembly']))
    else:
        snapshot=failed_frontend_observations(root/'FRONTEND_MANIFEST.json',manifest,manifest['source']['video_sha256'])
        write(root/'inputs/OBSERVATION_JOINT_CONFIG.json',read(root/'JOINT_CONFIG.json'))
        snapshot['artifacts']['joint_config']=binding(root/'inputs/OBSERVATION_JOINT_CONFIG.json')
        snapshot['status']='observations_complete';write(root/'OBSERVATIONS.json',snapshot)
        write(root/'inputs/MOTION_COMPONENT_SELECTION.json',dict(base_frontend=str(root/'OBSERVATIONS.json')))
        scene=compose(video,root/'inputs/MOTION_COMPONENT_SELECTION.json')
    dependencies=capture(scene,manifest['source']['video_sha256'],domain['exclude_entities'])
    camera=arrays(dependencies['camera']['camera']);pts,size=source_clock(video)
    require(size==hints['reconstruction']['source']['image_size_wh'] and len(pts)==hints['reconstruction']['source']['frame_count'],
            'Adaptive sampling source geometry changed')
    joint=read(root/'JOINT_CONFIG.json');mandatory=[int(obj['layout_source_frame']) for obj in joint['objects']]
    phases=[];interaction=hints['interaction'];phases.extend(interaction.get('phases',[]))
    for rows in interaction.get('phases_by_hand',{}).values():phases.extend(rows)
    masks={name:dependencies['masks'][name] for name in domain['entities']}
    selected,areas,flow=select_frames(video,pts,masks,phases,config['sampling'],mandatory)
    jobs,missing=windows(selected,areas,camera['anchor_frame_id'],config['sampling'])
    work=root/'motion';work.mkdir(exist_ok=False);write(work/'SCENE.json',scene)
    write(work/'SAMPLING.json',dict(schema='trajectory.motion_sampling.v1',policy=config['sampling'],
        source_video=binding(video),source_frame_ids=selected,windows=jobs,unobserved_windows=missing,
        frame_motion=flow,units='flow raster pixels',aliasing_limit='Original-frame undersampling cannot be recovered from RGB'))
    write(status,dict(status='running',mode='constraints',model_forward_requested=True,physics_steps=0))
    try:
        from frontend import extract as extract_mod
        from motion.aggregate import prepare,merge
        window_specs=[]
        for index,job in enumerate(jobs):
            folder=work/f'window_{index:05d}';folder.mkdir()
            request=copy.deepcopy(template);request['sampling']={key:job[key] for key in ('source_frame_ids','query_source_frame_id')}
            validate_request(request,hints['reconstruction']['source']);request_limits(deployment['motion']['mose3'],request)
            write(folder/'EXTRACT_REQUEST.json',request)
            window_specs.append((job,folder))
        if window_specs:
            if (getattr(extract_mod,'extract',None) is getattr(extract_mod,'_DEFAULT_EXTRACT',None)
                    and hasattr(extract_mod,'extract_motion_batch')):
                extract_mod.extract_motion_batch(
                    video,
                    root/'inputs/DEPLOYMENT.json',
                    [(folder/'EXTRACT_REQUEST.json',folder/'raw') for _,folder in window_specs],
                    work/'mose3_batch',
                )
            else:
                for _,folder in window_specs:
                    extract_mod.extract(video,root/'inputs/DEPLOYMENT.json',folder/'EXTRACT_REQUEST.json',folder/'raw')
        records=[]
        for job,folder in window_specs:
            alignment=dict(config['alignment'],source_frame_id=job['alignment_source_frame_id'],exclude_entities=domain['exclude_entities'])
            aggregation=dict(schema='trajectory.motion_prepare_request.v2',motion_receipt=binding(folder/'raw/RESULT.json'),
                components_receipt=binding(work/'SCENE.json'),entities=[dict(entity_id=job['entity_id'],body_kind='rigid',
                    query_source_frame_id=job['query_source_frame_id'],selection=dict(kind='whole_instance'))],
                alignment=alignment,fit=config['fit'])
            write(folder/'PREPARE_REQUEST.json',aggregation)
            result=prepare(video,folder/'PREPARE_REQUEST.json',folder/'prior');records.append(result['prior'])
        prior=merge(records,work/'prior',sampling_record=binding(work/'SAMPLING.json'))
        selection=dict(prior_receipt=prior,mode='constraints',entities=domain['entities'],interpolation=config['interpolation'])
        validate_selection(selection,scene,manifest['source']['video_sha256'])
        write(selection_path,dict(selection=selection,components=scene,video_sha256=manifest['source']['video_sha256']))
        joint['motion']=binding(selection_path);joint['motion_interpolation']=config['interpolation'];write(root/'JOINT_CONFIG.json',joint)
        write(status,dict(status='prior_selected',mode='constraints',model_forward_requested=True,prior=prior,
            sampling=binding(work/'SAMPLING.json'),selection=binding(selection_path),windows=len(jobs),entities=domain['entities'],physics_steps=0))
    except BaseException as exc:
        write(status,dict(status='failed',error_type=type(exc).__name__,error=str(exc),model_forward_requested=True,physics_steps=0));raise


def summary(root):
    from motion.contracts import read
    root=Path(root);pipeline=root/'MOTION_PIPELINE.json';usage=root/'joint/prepared/MOTION_USAGE.json'
    result=read(pipeline) if pipeline.exists() else dict(status='not_configured',mode=None)
    compact={key:result[key] for key in ('status','mode','reason','entities','windows') if key in result}
    compact['motion_used_frames']=0
    if usage.exists():
        used=read(usage);compact.update(mode=used['mode'],motion_used_frames=used['motion_used_frames'],
            selected_entities=used['selected_entities'],optimizer_objective_changed=used['optimizer_objective_changed'])
        compact['status']='constraints_applied' if used['motion_used_frames'] else 'low_confidence_initialization'
    return compact


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path)
    run(parser.parse_args().root)
