"""Compose independently extracted RGB observations and prepare the selected inputs for joint fitting."""
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def checked(entry):
    path = Path(entry['path'])
    if not path.is_absolute() or sha(path) != entry['sha256']:
        raise ValueError(f'Changed or unbound component {path}')
    return path


def mesh_appearance(path):
    from joint_rgb.appearance import appearance_dependencies
    return {relative:artifact(source) for relative,source in appearance_dependencies(path).items()}


def identifier(name):
    if not isinstance(name, str) or name == 'robot' or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name):
        raise ValueError(f'Invalid component ID {name!r}')
    return name


def mesh_source_frame(mesh):
    """Recover legacy exporter paths while preserving unknown source frames."""
    match = re.fullmatch(r'frame_(\d+)_masks', Path(mesh['layout']['path']).parent.name)
    folder_frame = int(match[1]) if match else None
    recorded_frame = None
    if mesh.get('receipt'):
        receipt = read(checked(mesh['receipt']))
        if receipt.get('tool') == 'mesh':
            recorded_frame = receipt.get('parameters', {}).get('frame')
    frame = mesh.get('frame')
    if frame is None:
        frame = recorded_frame if recorded_frame is not None else folder_frame
    if frame is not None and (type(frame) is not int or frame < 0):
        raise ValueError('Mesh source frame must be a nonnegative integer or unknown')
    if recorded_frame is not None and frame != recorded_frame:
        raise ValueError('Mesh source frame disagrees with its bound extraction receipt')
    if frame is not None and folder_frame is not None and frame != folder_frame:
        raise ValueError('Mesh source frame disagrees with its bound layout directory')
    return frame


def failed_frontend_observations(path, front, source_hash):
    """Snapshot completed model inputs, never failed registration outputs."""
    root=Path(path).resolve().parent
    completed={s['stage'] for s in front.get('stages',[]) if s.get('status')=='complete' and s.get('returncode')==0}
    if not {'pi3','rgb_models','bind_joint_inputs'}<=completed:
        raise ValueError('Base frontend has no completed model observations bound for joint fitting')
    for name,key in [('COMMAND_PLAN.json','plan_sha256'),('inputs/HINTS.json','normalized_hints_sha256')]:
        if sha(root/name)!=front.get(key):raise ValueError('Changed failed frontend inputs: '+name)
    def generated(value):
        p=Path(value).resolve()
        if not p.is_relative_to(root):raise ValueError('Failed frontend observation lies outside its run: '+str(p))
        return artifact(p)
    cfg=read(root/'JOINT_CONFIG.json');hints=read(root/'inputs/HINTS.json')
    for value in (Path(cfg['intrinsics']).with_suffix('.provenance.json'),Path(cfg['camera']).with_suffix('.json')):
        if read(checked(generated(value))).get('video_sha256')!=source_hash:
            raise ValueError('Failed frontend camera belongs to another video')
    files=dict(joint_config=generated(root/'JOINT_CONFIG.json'),hints=generated(root/'inputs/HINTS.json'),
        timeline=generated(root/'rgb/source_frames/timeline.npz'),intrinsics=generated(cfg['intrinsics']),
        intrinsics_provenance=generated(Path(cfg['intrinsics']).with_suffix('.provenance.json')),
        camera=generated(cfg['camera']),camera_provenance=generated(Path(cfg['camera']).with_suffix('.json')),
        hand_camera=generated(cfg['hand']))
    for side,entry in cfg.get('hands',{}).items():
        files['hand_camera_'+side]=generated(entry['hand'])
        generated(entry['hand_plan'])
    for side,record in cfg.get('hand_occlusion_masks',{}).items():
        files['hand_pixel_masks_'+side]=generated(checked(record['source_receipt']))
    if 'motion_inputs' in completed and (root/'inputs/MOTION_SELECTION.json').is_file():
        files['motion_selection']=generated(root/'inputs/MOTION_SELECTION.json')
    objects=[]
    for obj in cfg['objects']:
        masks=[]
        for frame in range(hints['reconstruction']['source']['frame_count']):
            p=Path(obj['mask_pattern'].format(frame=frame))
            if p.is_file():masks.append(generated(p))
        if not masks:raise ValueError('Completed object masks missing: '+obj['id'])
        objects.append(dict(id=obj['id'],masks=masks,raw_mesh=generated(obj['mesh']),layout=generated(obj['layout'])))
    # Retain the failed receipt as provenance. No conversion_complete flag or
    # authored/physical result is manufactured for these observations.
    return dict(front,artifacts=files,objects=objects,hand_side=hints['interaction'].get('hand',hints['interaction'].get('hands',[None])[0]))


def from_frontend(path, source_hash):
    """Import completed observations from a finished or later-failed RGB run."""
    front = read(path)
    if front.get('status') not in ('conversion_complete','failed','observations_complete') or front.get('source',{}).get('video_sha256') != source_hash:
        raise ValueError('Base frontend is incomplete or belongs to another video')
    if front['status']=='failed':front=failed_frontend_observations(path,front,source_hash)
    files = front['artifacts']
    for key in ('joint_config', 'timeline', 'intrinsics', 'intrinsics_provenance', 'camera', 'camera_provenance', 'hand_camera'):
        checked(files[key])
    cfg = read(files['joint_config']['path'])
    hand_plan = artifact(cfg['hand_plan'])
    if checked(files['hand_camera']).resolve() != Path(cfg['hand']).resolve() or read(hand_plan['path']).get('uses_egodex_labels') is not False:
        raise ValueError('Unbound base hand extraction')
    receipt = artifact(path)
    hints = read(checked(files['hints']))
    anchors = {a['role']: a for a in hints['reconstruction']['objects']}
    from .run import mesh_anchor
    camera = {k: files[key] for k, key in [('camera','camera'), ('intrinsics','intrinsics'),
              ('intrinsics_provenance','intrinsics_provenance'), ('camera_metadata','camera_provenance')]}
    hand = dict(reference=files['hand_camera'], timeline=files['timeline'], hand_plan=hand_plan,
                intrinsics=files['intrinsics'], receipt=receipt)
    objects = {}
    definitions = {obj['id']: obj for obj in cfg['objects']}
    for obj in front['objects']:
        name = identifier(obj['id'])
        frames = []
        for entry in obj['masks']:
            p = checked(entry)
            match = re.fullmatch(r'frame_(\d+)_masks', p.parent.name)
            if not match or p.name != name+'.png':
                raise ValueError('Unexpected mask naming in completed frontend')
            frames.append(dict(frame=int(match[1]), path=str(p), sha256=entry['sha256']))
        raw_mesh=checked(obj['raw_mesh'])
        checked(obj['layout'])
        prompt = anchors[name]
        objects[name] = dict(mask=dict(frames=frames, receipt=receipt, entity=name, prompt_frame=prompt['frame'],
                                       visible_extent=prompt['visible_extent'], prompt=prompt),
                             mesh=dict(mesh=obj['raw_mesh'], layout=obj['layout'], mask_receipt=receipt,
                                       entity=name, receipt=receipt))
        mesh = objects[name]['mesh']
        appearance=mesh_appearance(raw_mesh)
        if appearance:
            mesh['appearance']=appearance
        if 'layout_source_frame' in definitions[name]:
            mesh['frame'] = definitions[name]['layout_source_frame']
        mesh['frame'] = mesh_source_frame(mesh)
        reviewed = mesh_anchor(hints,prompt)
        mesh['visible_extent'] = reviewed['visible_extent'] if mesh['frame'] == reviewed['frame'] else 'unknown'
    hands={front['hand_side']:hand}
    for side,entry in cfg.get('hands',{}).items():
        key='hand_camera_'+side
        if key not in files:raise ValueError('Completed fit did not publish every hand input')
        if checked(files[key]).resolve()!=Path(entry['hand']).resolve():raise ValueError('Per-hand input binding differs')
        hands[side]=dict(reference=files[key],timeline=files['timeline'],hand_plan=artifact(entry['hand_plan']),
                         intrinsics=files['intrinsics'],receipt=receipt)
    for side, hand in hands.items():
        key='hand_pixel_masks_'+side
        if key in files:
            hand['pixel_masks']=files[key]
    result=dict(camera=dict(camera, receipt=receipt), hands=hands, objects=objects)
    if files.get('motion_selection'):
        result['motion']=read(checked(files['motion_selection']))['selection']
    return result


def extraction(path, tool, source_hash):
    value = read(path)
    if value.get('status') != 'complete' or value['tool'] != tool or value['video_sha256'] != source_hash:
        raise ValueError(f'Expected a completed same-video {tool} extraction at {path}')
    files = value['artifacts']
    for entry in files.values():
        checked(entry)
    return files, value.get('parameters', {}), artifact(path)


def compose(video, selection_path):
    request = read(selection_path)
    if set(request) - {'base_frontend','base_components','camera','hands','objects','motion'}:
        raise ValueError('Unknown scene selection field')
    base = selection_path.resolve().parent
    source_hash = sha(video)
    source = dict(path=str(video.resolve()), sha256=source_hash)
    if 'base_frontend' in request and 'base_components' in request:
        raise ValueError('Choose a single scene base')
    scene = dict(camera=None, hands={}, objects={})
    if 'base_frontend' in request:
        scene = from_frontend(base/request['base_frontend'], source_hash)
    if 'base_components' in request:
        prior = read(base/request['base_components'])
        if prior['schema'] != 'rgb_scene_components_v1' or prior['source']['sha256'] != source_hash:
            raise ValueError('Scene base belongs to a different RGB source')
        scene = copy.deepcopy(prior['components'])
    invalidated = []
    if 'camera' in request:
        if request['camera'] is None:
            scene['camera'] = None
        else:
            files, _, receipt = extraction(base/request['camera'], 'camera', source_hash)
            scene['camera'] = dict(files, receipt=receipt)
        if scene['camera']:
            intrinsic_hash = scene['camera']['intrinsics']['sha256']
            for side, hand in list(scene['hands'].items()):
                if side not in request.get('hands', {}) and hand['intrinsics']['sha256'] != intrinsic_hash:
                    del scene['hands'][side]
                    invalidated.append(dict(hand=side, reason='camera intrinsics changed'))
    for side, selected in request.get('hands', {}).items():
        if side not in ('left','right'):
            raise ValueError('Hand selection must identify an observed side')
        if selected is None:
            scene['hands'].pop(side, None)
            continue
        files, _, receipt = extraction(base/selected, 'hand', source_hash)
        if scene['camera'] and files['intrinsics']['sha256'] != scene['camera']['intrinsics']['sha256']:
            raise ValueError('Requested hand and camera use different intrinsics')
        scene['hands'][side] = dict(reference=files[side+'_camera_reference'], timeline=files['timeline'],
                                    intrinsics=files['intrinsics'], hand_plan=files['hand_plan'], receipt=receipt)
    for name, selected in request.get('objects', {}).items():
        identifier(name)
        if selected is None:
            scene['objects'].pop(name, None)
            continue
        if set(selected) - {'mask','mesh'}:
            raise ValueError('Select an extracted mask and/or mesh by receipt')
        obj = scene['objects'].setdefault(name, {})
        for kind in ('mask','mesh'):
            if kind not in selected:
                continue
            if selected[kind] is None:
                obj.pop(kind, None)
                continue
            files, params, receipt = extraction(base/selected[kind], kind, source_hash)
            if kind == 'mask':
                masks = read(files['mask_manifest']['path'])
                if masks['entity'] != name or masks['video_sha256'] != source_hash:
                    raise ValueError('Mask entity or video mismatch')
                frames = masks['frames']
                if len({e['frame'] for e in frames}) != len(frames):
                    raise ValueError('Duplicate mask frame ID')
                for frame in frames:
                    checked(frame)
                obj['mask'] = dict(entity=name, frames=frames, receipt=receipt, prompt_frame=masks['prompt_frame'],
                                   visible_extent=masks['visible_extent'], prompt=params.get('prompt', params))
            else:
                if params.get('entity') != name:
                    raise ValueError(f'{name}: mesh was extracted for a different entity')
                mesh = dict(entity=name, mesh=files['mesh'], layout=files['layout'],
                            mask_receipt=files['mask_receipt'], receipt=receipt,
                            visible_extent=params.get('visible_extent', 'unknown'))
                if 'frame' in params:
                    mesh['frame'] = params['frame']
                mesh['frame'] = mesh_source_frame(mesh)
                appearance=mesh_appearance(checked(mesh['mesh']))
                if appearance:
                    mesh['appearance']=appearance
                obj['mesh'] = mesh
        if 'mesh' in obj:
            if obj.get('mask', {}).get('receipt', {}).get('sha256') != obj['mesh']['mask_receipt']['sha256']:
                if selected.get('mesh') is not None:
                    raise ValueError(f'{name}: mesh came from a different mask extraction')
                del obj['mesh']
                invalidated.append({'entity':name, 'part':'mesh', 'reason':'mask changed'})
    if 'motion' in request:
        if request['motion'] is None:scene.pop('motion',None)
        else:scene['motion']=copy.deepcopy(request['motion'])
    result=dict(schema='rgb_scene_components_v1', source=source, components=scene,
                selection=artifact(selection_path), invalidated=invalidated, physics_steps=0)
    if scene.get('motion'):
        from motion.dependencies import validate_selection
        if 'motion' in request:
            validate_selection(scene['motion'],result,source_hash)
        else:
            # Changed camera invalidates all selected entities; changed masks
            # invalidate only their motion. Mesh/hand-only edits retain it.
            retained=[]
            for name in scene['motion']['entities']:
                one=dict(scene['motion'],entities=[name])
                try:validate_selection(one,result,source_hash)
                except (ValueError,KeyError,FileNotFoundError) as exc:
                    invalidated.append(dict(entity=name,part='motion',reason=str(exc)))
                else:retained.append(name)
            if retained:scene['motion']['entities']=retained
            else:scene.pop('motion')
    return result


def copy_verified(entry, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checked(entry), dest)
    if sha(dest) != entry['sha256']:
        raise ValueError(f'Component changed during copy to {dest}')


def stage_joint_inputs(scene, root, hints):
    """Materialize just the components named for this joint fit under its own fresh run root."""
    c = scene['components']
    if c.get('motion'):
        from motion.dependencies import validate_selection
        validate_selection(c['motion'],scene,scene['source']['sha256'])
        from motion.contracts import write
        # The receipt references shared evidence; it contains no dense arrays.
        write(root/'inputs/MOTION_SELECTION.json',dict(selection=c['motion'],components=scene,
            video_sha256=scene['source']['sha256']))
    from .run import mesh_anchor, participating_hands
    sides=participating_hands(hints)
    primary=sides[0]
    camera = c['camera']
    if not camera or any(s not in c['hands'] for s in sides):
        raise ValueError('This joint fitter needs the shared camera and every participating hand')
    for key, filename in [('intrinsics','intrinsics.json'),('camera','camera_relative.npz'),
                          ('intrinsics_provenance','intrinsics.provenance.json'),('camera_metadata','camera_relative.json')]:
        copy_verified(camera[key], root/'camera'/filename)
    for side in sides:
        hand=c['hands'][side]
        if hand['intrinsics']['sha256'] != camera['intrinsics']['sha256']:
            raise ValueError('The selected hand was estimated with different camera intrinsics')
        if hand['timeline']['sha256']!=c['hands'][primary]['timeline']['sha256']:
            import numpy as np
            with np.load(checked(hand['timeline']),allow_pickle=False) as a, np.load(checked(c['hands'][primary]['timeline']),allow_pickle=False) as b:
                if any(not np.array_equal(a[key],b[key]) for key in ('source_frame_id','pts_s')):
                    raise ValueError('Participating hands must use the same source timeline')
        copy_verified(hand['reference'], root/'rgb'/(side+'_CAMERA_REFERENCE.npz'))
        copy_verified(hand['hand_plan'], root/'rgb'/(side+'_PLAN.json'))
        if 'pixel_masks' in hand:
            mask_receipt=read(checked(hand['pixel_masks']))
            source=hints['reconstruction']['source']
            rows=[row for row in hints['reconstruction']['hands'] if row['side']==side]
            if (mask_receipt['schema']!='video_only.hand_pixel_masks.v1' or
                    mask_receipt['video_sha256']!=source['video_sha256'] or mask_receipt['side']!=side or
                    not rows or mask_receipt['prompt']['bbox_source']!=min(rows,key=lambda row:row['frame'])):
                raise ValueError('Selected hand pixel masks do not match the reviewed same-video hand prompt')
            frames=mask_receipt['frames']
            if sorted(row['frame'] for row in frames)!=list(range(source['frame_count'])):
                raise ValueError('Selected hand pixel masks must cover the entire source clock')
            masks=root/'rgb'/('segment_hand_'+side)/'masks'
            for row in frames:
                copy_verified(row,masks/f"frame_{row['frame']:06d}_masks"/('hand_'+side+'.png'))
    copy_verified(c['hands'][primary]['timeline'], root/'rgb/source_frames/timeline.npz')
    copy_verified(c['hands'][primary]['hand_plan'], root/'rgb/PLAN.json')
    prompts = {a['role']:a for a in hints['reconstruction']['objects']}
    for row in hints['registration']['objects']:
        name = identifier(row['id'])
        obj = c['objects'].get(name, {})
        if not obj.get('mask') or not obj.get('mesh'):
            raise ValueError(f'{name}: select matching mask and mesh before joint fitting')
        mask, mesh, prompt = obj['mask'], obj['mesh'], prompts[name]
        if not (mask['entity'] == mesh['entity'] == name):
            raise ValueError(f'{name}: selected entity and fitted entity differ')
        if mesh['mask_receipt']['sha256'] != mask['receipt']['sha256']:
            raise ValueError(f'{name}: stale mesh for selected mask')
        source_frame = mesh_source_frame(mesh)
        reviewed = mesh_anchor(hints,prompt)
        if source_frame != reviewed['frame']:
            raise ValueError(f"{name}: mesh source frame {source_frame!r} differs from reviewed anchor frame "
                             f"{reviewed['frame']}. Extract the mesh at the reviewed SAM3D frame from "
                             "its bound same-video, same-entity mask series.")
        if (mask['prompt_frame'], mask['visible_extent']) != (prompt['frame'], prompt['visible_extent']):
            raise ValueError(f'{name}: extraction and fitted anchor frame/visibility disagree')
        original_prompt = mask.get('prompt', {})
        for key in ('points_uv', 'point_labels'):
            if key in original_prompt and original_prompt[key] != prompt.get(key):
                raise ValueError(f'{name}: changed segmentation prompt requires a matching mask')
        mask_root = root/'rgb'/('segment_'+name)/'masks'
        for frame in mask['frames']:
            i = frame['frame']
            if type(i) is not int or not 0 <= i < hints['reconstruction']['source']['frame_count']:
                raise ValueError('Mask frame lies outside the source video')
            copy_verified(frame, mask_root/f'frame_{i:06d}_masks'/(name+'.png'))
        anchor = mask_root/f"frame_{reviewed['frame']:06d}_masks"
        if not (anchor/(name+'.png')).is_file():
            raise ValueError(f'{name}: missing mask on its reviewed anchor frame')
        layout = read(checked(mesh['layout']))
        if len(layout['objects']) != 1:
            raise ValueError('Expected a single local mesh in the SAM3D layout')
        mesh_name = layout['objects'][0]['mesh_obj']
        if Path(mesh_name).name != mesh_name or not mesh_name.endswith('.obj'):
            raise ValueError('Expected a single local mesh in the SAM3D layout')
        copy_verified(mesh['layout'], anchor/'layout.json')
        copy_verified(mesh['mesh'], anchor/mesh_name)
        from joint_rgb.appearance import appearance_dependencies
        dependencies=appearance_dependencies(checked(mesh['mesh']))
        appearance=mesh.get('appearance')
        if appearance is None:
            # Legacy scene assemblies did not inventory external appearance.
            appearance={relative:artifact(path) for relative,path in dependencies.items()}
        if set(dependencies)!=set(appearance) or any(
            checked(appearance[relative]).resolve()!=path for relative,path in dependencies.items()
        ):
            raise ValueError(f'{name}: appearance dependencies differ from the bound mesh')
        for relative,entry in appearance.items():
            destination=anchor/relative
            if destination.exists():
                raise ValueError(f'{name}: appearance dependency would replace an artifact: {relative}')
            copy_verified(entry,destination)
        binding = dict(schema='joint_rgb_mesh_source_frame_v1', entity=name, source_frame=source_frame,
                       mesh_sha256=mesh['mesh']['sha256'], layout_sha256=mesh['layout']['sha256'],
                       mask_receipt=mesh['mask_receipt'], mesh_receipt=mesh['receipt'])
        if appearance:
            binding['appearance']={relative:entry['sha256'] for relative,entry in appearance.items()}
        (anchor/'MESH_BINDING.json').write_text(json.dumps(binding, indent=2)+'\n')
