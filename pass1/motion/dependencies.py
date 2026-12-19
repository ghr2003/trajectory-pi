"""Motion depends on camera/masks, not on later mesh or hand edits."""
import copy
from .contracts import PRIOR,arrays,checked,fields,read,require,validate_prior_arrays


def receipt_source(entry,video_sha,*,tool=None,entity=None):
    value=read(checked(entry))
    if value.get('schema')=='video_only_frontend_manifest_v1':
        require(value.get('status') in ('conversion_complete','failed','observations_complete') and
                value.get('uses_egodex_labels') is False and
                value['source']['video_sha256']==video_sha,'source_binding_mismatch: frontend')
    else:
        require(value.get('schema')=='video_only_extraction_v1' and value.get('status')=='complete' and
                value.get('tool')==tool and value.get('video_sha256')==video_sha,'source_binding_mismatch: extraction')
        if entity is not None:require(value['parameters']['entity']==entity,'Mask instance differs')


def capture(components,video_sha,entities):
    require(components.get('schema')=='rgb_scene_components_v1' and
            components['source']['sha256']==video_sha,'source_binding_mismatch: components')
    checked(components['source']);scene=components['components'];camera=scene.get('camera')
    require(camera is not None,'motion alignment needs the selected camera')
    receipt_source(camera['receipt'],video_sha,tool='camera')
    camera_files={k:camera[k] for k in ('camera','camera_metadata','intrinsics','intrinsics_provenance')}
    for value in camera_files.values():checked(value)
    require(read(checked(camera['camera_metadata'])).get('video_sha256')==video_sha and
            read(checked(camera['intrinsics_provenance'])).get('video_sha256')==video_sha,'source_binding_mismatch: camera provenance')
    masks={}
    for name in entities:
        mask=scene.get('objects',{}).get(name,{}).get('mask')
        require(mask is not None and mask['entity']==name,'Missing instance masks: '+name)
        receipt_source(mask['receipt'],video_sha,tool='mask',entity=name)
        ids=[f['frame'] for f in mask['frames']]
        require(len(ids)==len(set(ids)) and all(type(i) is int and i>=0 for i in ids),'Invalid mask frame map')
        for value in mask['frames']:checked(value)
        masks[name]=copy.deepcopy(mask)
    return dict(camera=copy.deepcopy(camera_files),masks=masks)


def mask_signature(mask):
    # Repacking the same checked observations into a new frontend receipt does
    # not change the prior's inputs. Both receipts are still validated above.
    return (mask['entity'],sorted((f['frame'],f['sha256']) for f in mask['frames']))


def validate_selection(selection,components,video_sha):
    fields(selection,{'prior_receipt','mode','entities','interpolation'}, {'prior_receipt','mode','entities','interpolation'})
    require(selection['mode']=='constraints','Motion selection requires dense constraints')
    from .consume import interpolation_policy
    interpolation_policy(selection['interpolation'])
    names=selection['entities']
    require(isinstance(names,list) and names and len(set(names))==len(names) and all(isinstance(n,str) for n in names),
            'Select unique motion entities')
    prior=read(checked(selection['prior_receipt']))
    require(prior.get('schema')==PRIOR and prior.get('status')=='complete' and
            prior['source']['video']['sha256']==video_sha,'prior_stale: source or status differs')
    checked(prior['source']['video'])
    for record in [*prior['motion_receipts'],*prior['alignments']]:checked(record)
    consumed=list(dict.fromkeys([*names,*prior['dependencies'].get('alignment_mask_entities',[])]))
    current=capture(components,video_sha,consumed)
    for key,entry in current['camera'].items():
        require(entry['sha256']==prior['dependencies']['camera'][key]['sha256'],'prior_stale: camera changed')
    for name in consumed:
        require(mask_signature(current['masks'][name])==mask_signature(prior['dependencies']['masks'][name]),
                'prior_stale: alignment or instance masks changed: '+name)
    for name in names:
        require(name in prior['entities'] and name in prior['dependencies']['masks'],'prior_stale: unknown entity '+name)
        require(mask_signature(current['masks'][name])==mask_signature(prior['dependencies']['masks'][name]),
                'prior_stale: instance masks changed: '+name)
        require(prior['entities'][name]['windows'],'Selected entity has no motion windows')
        for window in prior['entities'][name]['windows']:
            validate_prior_arrays(arrays(window['arrays']))
    return prior
