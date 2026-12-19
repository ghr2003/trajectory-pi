#!/usr/bin/env python3
"""Small data adapters for run.py; model inference stays in existing modules."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys

if __package__:
    from .evidence_provenance import build_channel_provenance
    from .run import COMMIT, bank_object, mesh_anchor, participating_hands, read, reference_banks, sha, validate_scene_entities, write
else:
    from evidence_provenance import build_channel_provenance
    from run import COMMIT, bank_object, mesh_anchor, participating_hands, read, reference_banks, sha, validate_scene_entities, write


def fresh_file(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError('expected fresh output file: ' + str(path))
    return path


def artifact(path, root):
    p = fresh_file(path, root)
    return dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)


def unique_file(folder, name):
    paths = [p for p in Path(folder).rglob(name) if p.is_file()]
    if len(paths) != 1:
        raise ValueError(f'expected exactly one new {name} under {folder}; found {len(paths)}')
    return fresh_file(paths[0], folder)


def entity_requests(hints):
    """Use the installed RGB provider's evidence checks without assigning task roles."""
    from rgb_frontend.evidence import object_requests, validate as validate_rgb
    review = hints['reconstruction']
    rows = review.get('objects', [])
    validate_scene_entities(hints['scene_entities'], [r['role'] for r in rows])
    # The provider accepts four legacy role tokens. Only its evidence validator
    # sees them. The model, masks, receipts and joint fit use the submitted IDs.
    hand_review = dict(review, objects=[], relations=[])
    validate_rgb(hand_review)
    requests = []
    for row in rows:
        request, = object_requests(dict(hand_review, objects=[dict(row, role='object')]))
        requests.append(dict(request, role=row['role']))
    for relation in review.get('relations', []):
        if relation['subject'] not in hints['scene_entities'] or relation['object'] not in hints['scene_entities']:
            raise ValueError('Unbound RGB relation endpoint')
        validate_rgb(dict(hand_review, relations=[dict(relation, subject='object', object='target')]))
    return hand_review, requests


def compile_entities(root):
    from rgb_frontend.evidence import compile_inputs
    hints = read(root/'inputs/HINTS.json')
    video = Path(read(root/'FRONTEND_MANIFEST.json')['source']['video'])
    hand_review, requests = entity_requests(hints)
    boxes = {s: read(root/'boxes'/f'{video.stem}_{s}_bbox.json') for s in ('left', 'right')}
    folder = root/'rgb/compiled'
    receipt = compile_inputs(hand_review, video, boxes, folder)
    write(folder/'OBJECT_REQUESTS.json', requests)
    write(folder/'HINTS.json', hints['reconstruction'])
    receipt.update(annotation_sha256=sha(folder/'HINTS.json'), relations=hints['reconstruction'].get('relations', []),
                   object_requests_sha256=sha(folder/'OBJECT_REQUESTS.json'), scene_entities=hints['scene_entities'])
    write(folder/'COMPILE_RECEIPT.json', receipt)


def validate(root, *, input_only=False):
    import numpy as np
    from rgb_frontend.evidence import validate as validate_rgb
    hints = read(root/'inputs/HINTS.json')
    d = read(root/'inputs/DEPLOYMENT.json')
    from motion.frontend import requests
    _,motion_request,_=requests(d,hints)
    if motion_request is not None:
        from motion.producer import deployment_check
        deployment_check(d['motion']['mose3'])
    r = hints['reconstruction']
    if 'scene_entities' in hints:
        entity_requests(hints)
    else:
        validate_rgb(r)
    source = read(root/'FRONTEND_MANIFEST.json')['source']
    if sha(source['video']) != source['video_sha256']:
        raise ValueError('source video changed')
    info = __import__('json').loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=width,height,nb_read_frames', '-of', 'json', source['video']]))['streams'][0]
    if [int(info['width']), int(info['height'])] != r['source']['image_size_wh'] or int(info['nb_read_frames']) != r['source']['frame_count']:
        raise ValueError('RGB hints disagree with decoded frame/pixel geometry')
    n = int(info['nb_read_frames'])
    if n < 3:
        raise ValueError('Pi3 requires at least three increasing source frames')
    from frontend.extract import camera_settings
    camera_settings(d['camera_windows'])
    support = hints['registration'].get('support_plane')
    if support:
        if type(support['frame']) is not int or not 0 <= support['frame'] < n:
            raise ValueError('Reviewed support frame outside source timeline')
        xy = np.asarray(support['polygon_uv'], float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
            raise ValueError('finite RGB support polygon required')
        if np.any(xy < 0) or np.any(xy >= np.asarray(r['source']['image_size_wh'])):
            raise ValueError('support polygon outside original RGB pixels')
    rotation = np.asarray(d['sam3d_scene_to_camera_rotation_hypothesis'], float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6):
        raise ValueError('proper generic SAM3D scene/camera rotation convention required')
    repo = Path(d['rgb_runtime']['egohand_root'])/'vendor/IsaacCapture'
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT:
        raise ValueError('EgoHand pinned upstream commit changed')
    proof_path = os.environ.get('JOINT_RGB_ADMISSION')
    phase_config=None
    if os.environ.get('TRAJECTORY_GPU_RESOURCE_CONFIG'):
        _repo_root = str(Path(__file__).resolve().parents[2])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
        import core  # noqa: F401
        from compute_resources import config_from_environment
        phase_config=config_from_environment()
    if not input_only and phase_config is None:
        if not proof_path:
            raise ValueError('The launcher must provide JOINT_RGB_ADMISSION under its active GPU reservation')
        proof = read(proof_path)
        if proof.get('status') != 'RUNNING' or Path(proof.get('output', '')).resolve() != root/'joint/fit':
            raise ValueError('owned RUNNING admission must bind this fresh joint/fit output')
    for key in ('camera_python', 'pi3_kv_root', 'pi3_checkpoint', 'frontend_python',
                'frontend_code', 'joint_python', 'joint_code', 'hand_python', 'hand_root', 'provider_root'):
        if not Path(d[key]).exists():
            raise FileNotFoundError(d[key])
    for path in d['rgb_runtime'].values():
        if not Path(path).exists():
            raise FileNotFoundError(path)
    files = [Path(__file__).with_name('extract.py'), Path(d['provider_root'])/'provider.py']
    for key in ('frontend_code', 'joint_code'):
        files.extend(sorted(Path(d[key]).rglob('*.py')))
    write(root/'inputs/CODE_IDENTITY.json', dict(
        upstream_egohand_commit=commit, files={str(p.resolve()): sha(p) for p in files},
        supplied_model_paths=d['rgb_runtime'], pi3_checkpoint=d['pi3_checkpoint'],
        fixed_robot_root=d['hand_root'], episode_inputs=[source['video'], str(root/'inputs/HINTS.json')]))
    write(root/'inputs'/('INPUT_VALIDATION.json' if input_only else 'VALIDATION.json'), dict(video_sha256=source['video_sha256'],
        decoded_frame_count=n, image_size_wh=r['source']['image_size_wh'],
        joint_rgb_admission=None if input_only or phase_config is not None else dict(path=str(Path(proof_path).resolve()), sha256=sha(proof_path)),
        gpu_admission_mode='phase_scoped' if phase_config is not None else 'legacy_command_lock',
        uses_egodex_labels=False, physics_steps=0, status='input_contract_checked'))


def boxes(root):
    source = read(root/'FRONTEND_MANIFEST.json')['source']
    stem = Path(source['video']).stem
    out = root/'boxes'
    out.mkdir(exist_ok=False)
    for side in ('left', 'right'):
        name = f'{stem}_{side}_bbox.json'
        original = unique_file(root/'detector', name)
        if not isinstance(read(original), dict):
            raise ValueError('official RGB box file is not a frame dictionary')
        shutil.copyfile(original, out/name)
    provenance = read(root/'camera/intrinsics.provenance.json')
    if provenance.get('provenance') != 'rgb_estimated' or provenance.get('uses_egodex_calibration') is not False or provenance.get('video_sha256') != source['video_sha256']:
        raise ValueError('fresh RGB camera binding mismatch')


def rgb_plan(root):
    from rgb_frontend.commands import egohand, segmentation
    runtime = read(root/'inputs/RGB_RUNTIME.json')
    compiled = root/'rgb/compiled'
    receipt = read(compiled/'COMPILE_RECEIPT.json')
    video = Path(receipt['video'])
    hints=read(root/'inputs/HINTS.json');sides=participating_hands(hints)
    rigid = {r['id'] for r in hints['registration']['objects']}
    jobs = [dict(name='hand', **egohand(runtime, video, compiled, root/'camera/intrinsics.json', root/'rgb/hand'))]
    argv=jobs[0]['argv'];selector=sides[0] if len(sides)==1 else 'both'
    if '--hand' in argv:argv[argv.index('--hand')+1]=selector
    else:argv.extend(['--hand',selector])
    if os.environ.get('RGB_FRONTEND_DEBUG_OVERLAYS')!='1' and '--no_save_videos' not in argv:
        argv.append('--no_save_videos')
    # SAM3 emits actual RGB hand pixels. A bbox-center prompt is an explicit
    # detector/reviewer-derived initialization, never a rasterized joint proxy.
    hand_prompts={}
    for side in sides:
        candidates=[row for row in hints['reconstruction']['hands'] if row['side']==side]
        if not candidates:raise ValueError('Hand segmentation needs a source-bound hand bbox: '+side)
        row=min(candidates,key=lambda item:item['frame']);x0,y0,x1,y1=row['bbox_xyxy']
        request=dict(role='hand_'+side,frame=row['frame'],points_uv=[[(x0+x1)/2,(y0+y1)/2]],
                     point_labels=[1],visible_extent=row['visible_extent'])
        folder=root/'rgb'/('segment_hand_'+side)
        jobs.append(dict(name='hand_pixels_'+side,**segmentation(runtime,video,request,folder)))
        hand_prompts[side]=dict(request=request,bbox_source=row,
            prompt_semantics='bbox-center initialization for learned SAM3 RGB mask; mask accuracy remains estimated')
    write(root/'rgb/HAND_MASK_PROMPTS.json',dict(schema='video_only.hand_mask_prompts.v1',
        video_sha256=sha(video),hints_sha256=sha(root/'inputs/HINTS.json'),hands=hand_prompts))
    for request in read(compiled/'OBJECT_REQUESTS.json'):
        role = request['role']
        folder = root/'rgb'/('segment_' + role)
        jobs.append(dict(name='segment_' + role, **segmentation(runtime, video, request, folder)))
        if role not in rigid:
            continue
        # Same installed SAM3D executable/options; unlike the old wrapper, a
        # partial visible mask is allowed as an explicitly inferred shape.
        # Never relabel it complete or use its occluded contour as observation.
        upstream = Path(runtime['object_root'])/'upstream/do-as-i-do/reconstruction'
        env_root = Path(runtime['sam3d_python']).parent.parent
        target = env_root/'targets/x86_64-linux'
        prompt = mesh_anchor(hints,dict(request,role=role))
        masks = folder/'masks'/f"frame_{prompt['frame']:06d}_masks"
        image = root/'rgb/source_frames'/f"{prompt['frame']:06d}.png"
        jobs.append(dict(name='mesh_' + role, cwd=str(upstream),
            argv=[runtime['sam3d_python'], str(Path(__file__).with_name('sam3d_texture.py')),
                  str(upstream/'modules/sam-3d-objects/generate_mesh_sam3d.py'),
                  '--image_path', str(image), '--masks_dir', str(masks), '--config', runtime['sam3d_pipeline_config'],
                  '--with_mesh_postprocess', 'True', '--with_texture_baking', 'True', '--use_vertex_color', 'False'],
            env=dict(CONDA_PREFIX=str(env_root), CUDA_HOME=str(env_root), CPATH=str(target/'include'),
                     CPLUS_INCLUDE_PATH=str(target/'include'), LIBRARY_PATH=str(target/'lib'),
                     LIDRA_SKIP_INIT='true', PYTHONDONTWRITEBYTECODE='1'),
            path_prepend=str(env_root/'bin'), library_path_prepend=str(target/'lib'),
            input_kind='original RGB frame and same-frame visible mask', hdf_required=False,
            visible_extent=prompt['visible_extent'], mesh_semantics='inferred hypothesis; hidden surfaces unobserved',
            metric_scale_verified=False))
    write(root/'rgb/PLAN.json', dict(jobs=jobs, video=str(video), compiled=str(compiled), runtime=runtime,participating_hands=sides,
        uses_egodex_labels=False, metric_scale_verified=False, reconstruction_not_optimizer_input=True,
        source_receipt=str(compiled/'COMPILE_RECEIPT.json'),
        partial_mesh_policy='generate learned amodal hypothesis, retain original visibility and visible-coverage fitting'))


def joint_config(root):
    hints = read(root/'inputs/HINTS.json')
    d = read(root/'inputs/DEPLOYMENT.json')
    requests = {r['role']: r for r in hints['reconstruction']['objects']}
    objects = []
    for row in hints['registration']['objects']:
        role = row['id']
        request = mesh_anchor(hints,requests[role])
        folder = root/'rgb'/('segment_' + role)/'masks'/f"frame_{request['frame']:06d}_masks"
        layout_path = fresh_file(folder/'layout.json', root)
        layout = read(layout_path)
        if len(layout['objects']) != 1:
            raise ValueError('expected per-object SAM3D layout')
        name = layout['objects'][0]['mesh_obj']
        if Path(name).name != name or not name.endswith('.obj'):
            raise ValueError('unexpected SAM3D mesh filename')
        mesh = unique_file(folder, name)
        binding_path = folder/'MESH_BINDING.json'
        if binding_path.exists():
            binding = read(fresh_file(binding_path, root))
            if (binding.get('schema') != 'joint_rgb_mesh_source_frame_v1'
                    or binding.get('entity') != role or binding.get('source_frame') != request['frame']
                    or binding.get('mesh_sha256') != sha(mesh)
                    or binding.get('layout_sha256') != sha(layout_path)):
                raise ValueError(f'{role}: staged mesh/layout source-frame binding changed')
        objects.append(dict(id=role, mesh=str(mesh), layout=str(layout_path), layout_source_frame=request['frame'],
            mask_pattern=str(root/'rgb'/('segment_' + role)/'masks'/'frame_{frame:06d}_masks'/(role + '.png')),
            static=row['static'], resting_pose=row.get('resting_pose', 'unknown'),
            complete_silhouette_frames=[request['frame']] if request['visible_extent'] == 'complete' else [],
            mesh_layout_convention='sam3d_exported_obj_yup_v1',
            scene_to_camera_rotation_hypothesis=d['sam3d_scene_to_camera_rotation_hypothesis']))
    jr = d.get('joint_registration')
    config = dict(schema='joint_rgb_registration_v1', intrinsics=str(root/'camera/intrinsics.json'),
        camera=str(root/'camera/camera_relative.npz'),
        hand=str(root/'rgb'/(hints['interaction']['hand'] + '_CAMERA_REFERENCE.npz')),
        hand_plan=str(root/'rgb/PLAN.json'), review=str(root/'inputs/SHARED_REVIEW.json'),
        stride=1, surface_samples=384, contour_samples=64, objects=objects,
        relations=hints['registration'].get('relations', []),
        solver=copy.deepcopy(jr['solver']) if jr else {})
    if jr is not None:
        config.update(
            retarget_policy=copy.deepcopy(jr['retarget_policy']),
            confidence=copy.deepcopy(jr['confidence']),
            silhouette=copy.deepcopy(jr['silhouette']),
            motion_interpolation=copy.deepcopy(d.get('motion', {}).get('registration', {}).get('interpolation', {})))
    config['hands']={side:dict(hand=str(root/'rgb'/(side+'_CAMERA_REFERENCE.npz')),
        hand_plan=str(root/'rgb'/(side+'_PLAN.json')) if (root/'rgb'/(side+'_PLAN.json')).is_file()
                   else str(root/'rgb/PLAN.json')) for side in participating_hands(hints)}
    if (root/'FRONTEND_MANIFEST.json').is_file() and 'world_gauge' in d:
        import cv2
        source=read(root/'FRONTEND_MANIFEST.json')['source']
        prompt_file=root/'rgb/HAND_MASK_PROMPTS.json'
        if prompt_file.is_file():
            prompts=read(prompt_file)
            if prompts['video_sha256']!=source['video_sha256'] or prompts['hints_sha256']!=sha(root/'inputs/HINTS.json'):
                raise ValueError('Hand segmentation prompt source identity changed')
        else:
            hand_prompts={}
            for side in participating_hands(hints):
                candidates=[row for row in hints['reconstruction'].get('hands',[]) if row['side']==side]
                if not candidates:raise ValueError('Hand segmentation needs a source-bound hand bbox: '+side)
                row=min(candidates,key=lambda item:item['frame']);x0,y0,x1,y1=row['bbox_xyxy']
                hand_prompts[side]=dict(request=dict(role='hand_'+side,frame=row['frame'],
                    points_uv=[[(x0+x1)/2,(y0+y1)/2]],point_labels=[1],visible_extent=row['visible_extent']),
                    bbox_source=row,prompt_semantics='bbox-center initialization for learned SAM3 RGB mask; mask accuracy remains estimated')
            prompts=dict(schema='video_only.hand_mask_prompts.v1',video_sha256=source['video_sha256'],
                hints_sha256=sha(root/'inputs/HINTS.json'),hands=hand_prompts)
            write(prompt_file,prompts)
        masks={};size=tuple(reversed(source['image_size_wh']))
        for side in participating_hands(hints):
            pattern=str(root/'rgb'/('segment_hand_'+side)/'masks'/'frame_{frame:06d}_masks'/('hand_'+side+'.png'))
            records=[]
            for frame in range(source['frame_count']):
                path=Path(pattern.format(frame=frame));mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape!=size:raise ValueError('Incomplete real hand pixel segmentation: '+str(path))
                if frame==prompts['hands'][side]['request']['frame']:
                    x,y=map(round,prompts['hands'][side]['request']['points_uv'][0])
                    if not 0<=x<size[1] or not 0<=y<size[0] or not mask[y,x]:
                        raise ValueError('Learned hand mask excludes its declared prompt: '+side)
                records.append(dict(frame=frame,path=str(path),sha256=sha(path),visible_pixels=int((mask>0).sum())))
            receipt=root/'rgb'/('HAND_MASK_'+side+'.json')
            write(receipt,dict(schema='video_only.hand_pixel_masks.v1',video_sha256=source['video_sha256'],
                side=side,producer='SAM3 video segmentation',prompt=prompts['hands'][side],
                command_plan=artifact(root/'rgb/PLAN.json',root),frames=records,
                evidence='model-estimated visible RGB pixels',skeleton_proxy=False))
            masks[side]=dict(mask_pattern=pattern,source_receipt=artifact(receipt,root))
        config['hand_occlusion_masks']=masks
        from frontend.extract import estimate_world_gauge
        world_gauge_cfg=copy.deepcopy(d['world_gauge'])
        if hints['registration'].get('gravity_camera_prior') is not None:
            world_gauge_cfg['gravity_camera_prior']=copy.deepcopy(hints['registration']['gravity_camera_prior'])
        config['world_gauge']=estimate_world_gauge(root/'camera/camera_relative.npz',root/'world_gauge',
            world_gauge_cfg,objects,masks,source['image_size_wh'],hints['registration'].get('support_plane'))
    support_plane_hint=hints['registration'].get('support_plane')
    if isinstance(support_plane_hint,dict) and support_plane_hint.get('entity_id'):
        config['support_plane_entity']=support_plane_hint['entity_id']
    if (root/'inputs/MOTION_SELECTION.json').is_file():
        config['motion']=artifact(root/'inputs/MOTION_SELECTION.json',root)
    write(root/'JOINT_CONFIG.json', config)


def collect(root):
    import numpy as np
    manifest = read(root/'FRONTEND_MANIFEST.json')
    hints = read(root/'inputs/HINTS.json')
    anchor = bank_object(hints)
    source = manifest['source']
    config = read(root/'JOINT_CONFIG.json')
    fit = read(root/'joint/fit/RESULT.json')
    prepared = read(root/'joint/prepared/INPUT.json')
    assets = read(root/'joint/assets/ASSETS.json')
    retarget = read(root/'joint/retarget/BINDING.json')
    if sha(source['video']) != source['video_sha256'] or prepared['source']['video_sha256'] != source['video_sha256']:
        raise ValueError('source changed during conversion')
    if fit.get('uses_egodex_labels') is not False or prepared.get('uses_egodex_labels') is not False:
        raise ValueError('joint output does not declare RGB-only provenance')
    for value in (assets, retarget):
        if value['source_video_sha256'] != source['video_sha256']:
            raise ValueError('output source video binding mismatch')
    paths = dict(intrinsics=root/'camera/intrinsics.json', intrinsics_provenance=root/'camera/intrinsics.provenance.json',
        camera=root/'camera/camera_relative.npz', camera_provenance=root/'camera/camera_relative.json',
        timeline=root/'rgb/source_frames/timeline.npz', hand_camera=Path(config['hand']),
        hints=root/'inputs/HINTS.json', review=root/'inputs/SHARED_REVIEW.json',
        code_identity=root/'inputs/CODE_IDENTITY.json', joint_config=root/'JOINT_CONFIG.json',
        prepared_manifest=root/'joint/prepared/INPUT.json', prepared_arrays=root/'joint/prepared/INPUT.npz',
        joint_result=root/'joint/fit/RESULT.json', joint_scene=root/'joint/fit/JOINT_SCENE.npz',
        assets=root/'joint/assets/ASSETS.json', sharpa_reference=root/'joint/retarget/SHARPA_REFERENCE.npz',
        sharpa_binding=root/'joint/retarget/BINDING.json')
    if (root/'inputs/MOTION_SELECTION.json').is_file():
        paths['motion_selection']=root/'inputs/MOTION_SELECTION.json'
        paths['motion_usage']=root/'joint/prepared/MOTION_USAGE.json'
    if (root/'MOTION_PIPELINE.json').is_file():
        paths['motion_pipeline']=root/'MOTION_PIPELINE.json'
    sides=participating_hands(hints)
    if set(fit['hand_sides'])!=set(sides) or set(retarget['hand_sides'])!=set(sides):
        raise ValueError('Joint fit and retarget must cover every participating hand')
    for side in sides:
        paths['hand_camera_'+side]=Path(config.get('hands',{}).get(side,dict(hand=config['hand']))['hand'])
        if 'hands' in retarget:
            paths['hand_reference_'+side]=root/'joint/retarget'/retarget['hands'][side]['reference']
    banks_by_hand = {side: {} for side in sides}
    for side, name, suffix in reference_banks(hints):
        folder = root/'joint'/('bank'+suffix)
        array_key, binding_key = 'reference_bank'+suffix, 'bank_binding'+suffix
        paths[array_key], paths[binding_key] = folder/'REFERENCE_BANK.npz', folder/'BINDING.json'
        if name == anchor and side == sides[0]:
            paths['reference_bank_'+side], paths['bank_binding_'+side] = paths[array_key], paths[binding_key]
        banks_by_hand[side][name] = {'arrays': array_key, 'binding': binding_key}
    if 'normalized_hints_sha256' in manifest:
        paths['normalized_hints'] = paths['hints']
        paths['hints'] = root/'inputs/SUBMITTED_HINTS.json'
        if sha(paths['normalized_hints']) != manifest['normalized_hints_sha256'] or sha(paths['hints']) != manifest['hints_sha256']:
            raise ValueError('Submitted or normalized RGB hints changed during conversion')
    paths['world_gauge']=Path(config['world_gauge'])
    paths['world_gauge_metadata']=Path(config['world_gauge']).with_suffix('.json')
    for side,item in config['hand_occlusion_masks'].items():
        paths['hand_pixel_masks_'+side]=Path(item['source_receipt']['path'])
    artifacts = {key: artifact(path, root) for key, path in paths.items()}
    if fit['prepared_manifest_sha256'] != artifacts['prepared_manifest']['sha256'] or fit['arrays_sha256'] != artifacts['joint_scene']['sha256']:
        raise ValueError('joint output hash binding mismatch')
    if retarget['files']['SHARPA_REFERENCE.npz'] != artifacts['sharpa_reference']['sha256']:
        raise ValueError('reference output hash binding mismatch')
    if 'hands' in retarget:
        primary_side = sides[0]
        if (prepared['hand_side'] != primary_side or retarget['hand_sides'][0] != primary_side or
                artifacts['hand_reference_'+primary_side]['sha256'] != artifacts['sharpa_reference']['sha256']):
            raise ValueError('Primary retarget alias differs from its registered side or per-hand output')
    for side in sides:
        if 'hands' in retarget:
            filename=retarget['hands'][side]['reference']
            if retarget['files'][filename]!=artifacts['hand_reference_'+side]['sha256']:
                raise ValueError('Per-hand reference binding mismatch: '+side)
    for side, by_object in banks_by_hand.items():
        hand_key = 'sharpa_reference' if side == sides[0] else 'hand_reference_'+side
        for name, keys in by_object.items():
            bank = read(paths[keys['binding']])
            if (bank['arrays_sha256'] != artifacts[keys['arrays']]['sha256'] or bank['object_id'] != name
                    or bank.get('hand_side') not in ((None, side) if len(sides) == 1 else (side,))
                    or bank['joint_result_sha256'] != artifacts['joint_result']['sha256']
                    or bank['retarget_sha256'] != artifacts[hand_key]['sha256']):
                raise ValueError(f'Reference bank does not match its fitted hand and object: {side}/{name}')
    with np.load(paths['joint_scene'], allow_pickle=False) as scene, np.load(paths['timeline'], allow_pickle=False) as timeline, np.load(paths['sharpa_reference'], allow_pickle=False) as hand:
        if not np.array_equal(scene['source_frame_id'], timeline['source_frame_id']) or not np.array_equal(hand['source_frame_id'], timeline['source_frame_id']):
            raise ValueError('conversion dropped or added original RGB frames')
        if not np.array_equal(scene['pts_s'], timeline['pts_s']) or not np.array_equal(hand['pts_s'], timeline['pts_s']):
            raise ValueError('conversion changed original RGB timestamps')
        n_frames = len(timeline['source_frame_id'])
        pts_arr = np.asarray(timeline['pts_s'], dtype=float)
        timeline_summary = dict(frame_count=n_frames,
            first_pts_s=float(pts_arr[0]), last_pts_s=float(pts_arr[-1]),
            retimed=False, frame_ids='original decoder order', complete=True)
        obj_ids_list = scene['object_ids'].tolist()
        obj_obs_mask = np.asarray(scene['object_observed_mask'], dtype=bool)
        if 'hands_valid' in scene:
            hands_valid_arr = np.asarray(scene['hands_valid'], dtype=bool)
            scene_hand_sides = [str(s) for s in scene['hand_sides'].tolist()] if 'hand_sides' in scene else list(sides)
        elif 'hand_valid' in scene:
            hands_valid_arr = np.asarray(scene['hand_valid'], dtype=bool)[None, :]
            scene_hand_sides = list(sides[:1])
        else:
            hands_valid_arr = np.asarray(hand['solved'], dtype=bool)[None, :]
            scene_hand_sides = list(sides[:1])
        reference_summary = dict(solved_hand_frames=int(hand['solved'].sum()),
            source_frames=len(hand['source_frame_id']), object_ids=obj_ids_list,
            observed_object_frames=obj_obs_mask.sum(axis=1).tolist())
        reference_summary['hands']={}
        for side in sides:
            key='hand_reference_'+side
            with np.load(paths.get(key,paths['sharpa_reference']),allow_pickle=False) as current:
                if not np.array_equal(current['source_frame_id'],timeline['source_frame_id']) or not np.array_equal(current['pts_s'],timeline['pts_s']):
                    raise ValueError('Per-hand conversion changed the source clock: '+side)
                reference_summary['hands'][side]=dict(solved_frames=int(current['solved'].sum()),source_frames=len(current['source_frame_id']))
    fps_val = source.get('fps')
    if not (isinstance(fps_val, (int, float)) and not isinstance(fps_val, bool) and float(fps_val) > 0):
        if len(pts_arr) >= 2:
            dt_med = float(np.median(np.diff(pts_arr)))
            fps_val = (1.0 / dt_med) if dt_med > 0 else None
        else:
            fps_val = None
    wg_meta = read(paths['world_gauge_metadata']) if paths['world_gauge_metadata'].is_file() else {}
    if not isinstance(wg_meta, dict):
        wg_meta = {}
    has_reviewed_plane = bool((hints.get('registration') or {}).get('support_plane'))
    wg_observed = wg_meta.get('support_observed')
    if wg_observed is True:
        support_plane_observed = True
        if has_reviewed_plane or wg_meta.get('source') == 'reviewed_rgb_multiframe_static_plane_ransac':
            support_surface_source = 'reviewed_rgb_plane_fit'
        else:
            support_surface_source = 'visible_rgb_background_plane_fit'
    elif wg_observed is False:
        support_plane_observed = False
        support_surface_source = 'gravity_camera_prior_only'
    elif has_reviewed_plane:
        support_plane_observed = True
        support_surface_source = 'reviewed_rgb_plane_fit'
    else:
        support_plane_observed = False
        support_surface_source = 'gravity_camera_prior_only'
    support_details = {
        key: wg_meta[key]
        for key in ('source', 'inlier_fraction', 'residual_rmse', 'review_status')
        if key in wg_meta
    }
    channel_provenance = build_channel_provenance(
        modality='rgb',
        total_frames=n_frames,
        fps=float(fps_val) if fps_val is not None else None,
        object_valid_mask=obj_obs_mask,
        object_ids=[str(oid) for oid in obj_ids_list],
        hands_valid_mask=hands_valid_arr,
        hand_sides=scene_hand_sides,
        contact_has_label=False,
        support_surface_source=support_surface_source,
        support_plane_observed=support_plane_observed,
        support_surface_details=support_details or None,
        video_capture_source=str(source.get('video_capture_source') or 'real_capture_rgb_video'),
        synthetic_render=bool(source.get('synthetic_render', False)),
    )
    if 'scene_entities' in hints:
        fitted_ids = reference_summary['object_ids']
        if (len(fitted_ids) != len(hints['scene_entities']) or set(fitted_ids) != set(hints['scene_entities'])
                or prepared['hand_side'] != hints['interaction']['hand']):
            raise ValueError('Fitted entity IDs or hand side differ from the RGB declarations')
        reference_summary['bank_object_id'] = anchor
        reference_summary['bank_status'] = 'created' if any(banks_by_hand.values()) else 'skipped: no operated object'
    reference_summary['banks_by_hand_and_object'] = banks_by_hand
    objects = []
    by_id = {obj['id']: obj for obj in assets['objects']}
    for obj in config['objects']:
        scaled = by_id[obj['id']]
        mesh = artifact(scaled['path'], root)
        if mesh['sha256'] != scaled['sha256']:
            raise ValueError('scaled asset hash mismatch')
        mask_root = root/'rgb'/('segment_' + obj['id'])/'masks'
        masks = [artifact(path, root) for path in sorted(mask_root.glob('frame_*_masks/' + obj['id'] + '.png'))]
        objects.append(dict(id=obj['id'], mesh=mesh, raw_mesh=artifact(obj['mesh'], root),
            layout=artifact(obj['layout'], root), masks=masks, mask_pattern=obj['mask_pattern'],
            reference_static_assumption=obj['static'], physical_mobility='not_set_by_frontend',
            object_frame=scaled['object_frame'], topology_preserved=True))
    metadata = {'scene_entities': hints['scene_entities']} if 'scene_entities' in hints else {}
    metadata['participating_hands']=sides
    from motion.frontend import summary
    metadata['motion_summary']=summary(root)
    write(root/'ARTIFACTS.json', dict(**metadata, artifacts=artifacts, objects=objects, timeline=timeline_summary,
        reference_summary=reference_summary, channel_provenance=channel_provenance, quality_status='review_required',
        model_fit=dict(solver_success=fit.get('solver_success'), status=fit.get('status'),
                       backend=fit.get('backend'), reference_status=fit.get('reference_status')),
        pending_relations=fit.get('pending_relations', []), hand_side=prepared['hand_side'],hand_sides=sides,
        units='estimated_m', metric_scale_verified=False, physics_validated=False,
        assembly_notes={'object_pose': 'Use JOINT_SCENE.T_world_object with exported scaled/centered meshes; no second scale or gauge transform',
                        'wrist_pose': 'T_world_camera @ SHARPA_REFERENCE.root_camera; preserve the existing anatomical convention',
                        'static': 'A reference-fit assumption, never authorization to fix a body in the physical scene',
                        'phases': 'Optional reconstruction hints only; not optimizer scoring or physical success gates'}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['validate', 'validate-inputs', 'compile-entities', 'boxes', 'rgb-plan', 'joint-config', 'collect'])
    p.add_argument('--root', required=True, type=Path)
    a = p.parse_args()
    {'validate': validate, 'validate-inputs': lambda root: validate(root,input_only=True),
     'compile-entities': compile_entities, 'boxes': boxes, 'rgb-plan': rgb_plan,
     'joint-config': joint_config, 'collect': collect}[a.action](a.root.resolve())


if __name__ == '__main__':
    main()
