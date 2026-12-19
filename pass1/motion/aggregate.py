"""Preserve windowed SE(3) and tracked material points in one unscaled camera gauge."""
import copy
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from .contracts import PRIOR,arrays,binding,checked,fields,load_raw,positive,read,require,sha,validate_prior_arrays,write
from .dependencies import capture
from .geometry import apply_transform,conjugate,pixel_transform,project_world,robust_fit


def robust_policy(value):
    keys={'iterations','mad_multiplier','mad_to_sigma','residual_floor','min_singular_value','min_singular_ratio'}
    fields(value,keys,keys)
    positive(value['iterations'],'robust iterations',integer=True)
    for key in keys-{'iterations'}:positive(value[key],key)
    return value


def policy(value):
    keys={'policy_id','visibility_logit_min','min_support_points','max_query_points','max_residual_over_extent',
          'seed','boundary_erosion_px','embedding_min_separation','embedding_min_group_fraction',
          'embedding_iterations','target_mask_policy','residual_confidence_scale','reprojection_confidence_scale_px',
          'unknown_mask_weight','min_depth','robust'}
    fields(value,keys,keys)
    require(value['policy_id']=='rigid_tracks_v2' and value['target_mask_policy'] in ('required','allow_unknown'),
            'Unsupported rigid motion policy')
    for key in ('min_support_points','max_query_points','embedding_iterations'):positive(value[key],key,integer=True)
    require(3<=value['min_support_points']<=value['max_query_points'],'Invalid point budget')
    for key in ('max_residual_over_extent','embedding_min_separation','embedding_min_group_fraction',
                'residual_confidence_scale','reprojection_confidence_scale_px','min_depth'):positive(value[key],key)
    require(value['embedding_min_group_fraction']<.5 and value['embedding_min_separation']<2,'Invalid grouping thresholds')
    require(0<=value['unknown_mask_weight']<=1,'Unknown mask confidence weight must be [0,1]')
    require(type(value['seed']) is int and 0<=value['seed']<2**32 and type(value['boundary_erosion_px']) is int
            and value['boundary_erosion_px']>=0 and np.isfinite(value['visibility_logit_min']),'Invalid fit settings')
    robust_policy(value['robust'])
    return copy.deepcopy(value)


def mask_at(mask,frame):
    rows=[row for row in mask['frames'] if row['frame']==frame]
    return None if not rows else np.asarray(Image.open(checked(rows[0])).convert('L'))>0


def sample_mask(mask,uv):
    finite=np.isfinite(uv).all(1);xy=np.zeros(uv.shape,dtype=np.int64);xy[finite]=np.rint(uv[finite]).astype(np.int64)
    valid=finite&(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]<mask.shape[0])
    inside=np.zeros(len(uv),bool);inside[valid]=mask[xy[valid,1],xy[valid,0]]
    return inside


def original_uv(uv,preprocess):
    homogeneous=np.c_[uv,np.ones(len(uv))]@np.asarray(preprocess['model_to_original']).T
    return homogeneous[:,:2]/homogeneous[:,2:]


def ambiguous_embeddings(emb,fit):
    emb=emb[np.isfinite(emb).all(1)]
    norms=np.linalg.norm(emb,axis=1);good=norms>np.finfo(float).eps;emb=emb[good]/norms[good,None]
    if len(emb)<fit['min_support_points']:return True,dict(reason='embedding_support_missing')
    a=emb[0];b=emb[np.argmin(emb@a)];labels=np.zeros(len(emb),bool)
    for _ in range(fit['embedding_iterations']):
        labels=emb@b>emb@a
        if not labels.any() or labels.all():break
        a=emb[~labels].mean(0);b=emb[labels].mean(0)
        a/=max(np.linalg.norm(a),np.finfo(float).eps);b/=max(np.linalg.norm(b),np.finfo(float).eps)
    fractions=[float((~labels).mean()),float(labels.mean())];separation=float(1-np.clip(a@b,-1,1))
    ambiguous=min(fractions)>=fit['embedding_min_group_fraction'] and separation>=fit['embedding_min_separation']
    return ambiguous,dict(fractions=fractions,cosine_separation=separation,
                          meaning='deterministic rigidity screen, not verified object identity')


def align(config,raw,data,components,dependencies,entity_names):
    keys={'method','source_frame_id','exclude_entities','max_points','max_residual_over_extent','robust',
          'min_visibility_logit','min_depth'}
    fields(config,keys|{'polygon_uv'},keys)
    require(config['method']=='background_points_sim3','Alignment requires static depth correspondences')
    robust_policy(config['robust']);positive(config['max_points'],'alignment point budget',integer=True)
    positive(config['max_residual_over_extent'],'alignment residual limit');positive(config['min_depth'],'min_depth')
    require(np.isfinite(config['min_visibility_logit']),'Finite visibility threshold required')
    camera=arrays(dependencies['camera']['camera'])
    from .contracts import se3
    normalized=se3(camera['T_world_camera']);ids=camera['source_frame_id'].tolist()
    source_ids=raw['sampling']['source_frame_ids'];frame=config['source_frame_id']
    anchors=camera['anchor_frame_id'].tolist()
    require(frame in anchors and frame in source_ids and frame in ids,'Alignment needs a sampled Pi3 depth anchor')
    row=source_ids.index(frame);w,h=raw['source']['image_size_wh']
    if 'pts_s' in camera:
        require(abs(float(camera['pts_s'][ids.index(frame)])-raw['sampling']['pts_s'][row])<=1e-6,'Alignment PTS changed')
    exclude=config['exclude_entities'];require(set(entity_names)<=set(exclude),'Exclude dynamic alignment instances')
    background=np.ones((h,w),bool)
    if 'polygon_uv' in config:
        polygon=np.asarray(config['polygon_uv'],float)
        require(polygon.ndim==2 and polygon.shape[1]==2 and len(polygon)>=3 and np.isfinite(polygon).all()
                and np.all(polygon>=0) and np.all(polygon<[w,h]),'Invalid static background polygon')
        image=Image.new('L',(w,h));ImageDraw.Draw(image).polygon([tuple(v) for v in polygon],fill=1)
        background=np.asarray(image).astype(bool)
    for name in exclude:
        selected=mask_at(dependencies['masks'][name],frame)
        if selected is not None:background &= ~selected
    x=data['tracks'][row].reshape(-1,3)
    uv,finite=project_world(x,data['camera_poses'][row],data['intrinsics'],min_depth=config['min_depth'])
    uv_original=original_uv(uv,raw['preprocess'])
    keep=finite&sample_mask(background,uv_original)&(data['visibility'][row].reshape(-1)>=config['min_visibility_logit'])
    choices=np.flatnonzero(keep)
    if len(choices)>config['max_points']:choices=choices[np.linspace(0,len(choices)-1,config['max_points'],dtype=int)]
    depth=camera['anchor_local_points'][anchors.index(frame)];dh,dw=depth.shape[:2]
    depth_uv=np.c_[uv_original[choices],np.ones(len(choices))]@pixel_transform([w,h],[dw,dh]).T
    xy=np.rint(depth_uv[:,:2]).astype(int);inside=(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<dw)&(xy[:,1]<dh)
    choices=choices[inside];xy=xy[inside];local=depth[xy[:,1],xy[:,0]]
    keep=np.isfinite(local).all(1)&(local[:,2]>config['min_depth'])
    x=x[choices[keep]];y=apply_transform(normalized[ids.index(frame)],local[keep])
    try:matrix,residual,inliers=robust_fit(x,y,similarity=True,policy=config['robust'])
    except ValueError as exc:raise ValueError('alignment_unobservable: '+str(exc)) from exc
    extent=float(np.linalg.norm(np.ptp(y[inliers],axis=0)))
    relative=float(np.sqrt(np.mean(residual[inliers]**2))/max(extent,np.finfo(float).eps))
    require(relative<=config['max_residual_over_extent'],'Alignment static points disagree')
    return matrix,dict(status='aligned',method=config['method'],A_U_from_M=matrix.tolist(),
        source_frame_id=frame,support_count=int(inliers.sum()),input_count=len(x),residual_over_extent=relative,
        policy=config,metric_scale_verified=False,depth_source=dependencies['camera']['camera'])


def fit_entity(name,mask,raw,data,matrix,fit):
    ids=raw['sampling']['source_frame_ids'];q=raw['sampling']['query_idx'];count,h,w=data['tracks'].shape[:3]
    query_mask=mask_at(mask,ids[q]);require(query_mask is not None,'Query mask missing for '+name)
    yy,xx=np.indices((h,w));uv=np.c_[xx.ravel(),yy.ravel()]
    selection=sample_mask(query_mask,original_uv(uv,raw['preprocess'])).reshape(h,w)
    if fit['boundary_erosion_px']:selection=binary_erosion(selection,iterations=fit['boundary_erosion_px'])
    choices=np.flatnonzero(selection)
    if len(choices)>fit['max_query_points']:
        choices=np.sort(np.random.default_rng(fit['seed']).choice(choices,fit['max_query_points'],replace=False))
    require(len(choices)>=fit['min_support_points'],'Query mask has insufficient tracked material')
    tracks=data['tracks'].reshape(count,-1,3)[:,choices]
    logits=data['visibility'].reshape(count,-1)[:,choices]
    from scipy.special import expit
    confidence=expit(np.where(np.isfinite(logits),logits,-np.inf))
    valid=np.isfinite(tracks).all(-1)&np.isfinite(tracks[q]).all(-1)[None]
    confidence=np.minimum(confidence,confidence[q][None])*valid
    ambiguous,group=ambiguous_embeddings(data['rigidity_emb'][q].reshape(-1,16)[choices],fit)
    output=dict(source_frame_id=np.array(ids,np.int64),pts_s=np.asarray(raw['sampling']['pts_s'],np.float64),
        query_source_frame_id=np.int64(ids[q]),query_point_ids=choices.astype(np.int64),
        query_uv_original=original_uv(uv[choices],raw['preprocess']),tracks_U=apply_transform(matrix,tracks),
        track_valid=valid,track_confidence=confidence,D_U_from_query=np.full((count,4,4),np.nan),
        fit_valid=np.zeros(count,bool),supported=np.zeros(count,bool),pose_confidence=np.zeros(count),
        support_count=np.zeros(count,np.int64),residual_over_extent=np.full(count,np.nan),
        reprojection_error_px=np.full(count,np.nan),status_code=np.full(count,'insufficient_support',dtype='<U32'))
    details=[]
    for row,frame in enumerate(ids):
        finite=valid[row];target=mask_at(mask,frame)
        projected,in_front=project_world(tracks[row],data['camera_poses'][row],data['intrinsics'],min_depth=fit['min_depth'])
        uv_orig=original_uv(projected,raw['preprocess'])
        observed=finite&in_front&(logits[row]>=fit['visibility_logit_min'])
        if target is not None:observed &= sample_mask(target,uv_orig)
        output['support_count'][row]=int(observed.sum())
        status='ambiguous' if ambiguous else 'insufficient_support'
        fit_points=finite&(confidence[row]>0)
        if not ambiguous and fit_points.sum()>=fit['min_support_points']:
            try:
                delta,residual,inliers=robust_fit(tracks[q,fit_points],tracks[row,fit_points],
                    weights=confidence[row,fit_points],policy=fit['robust'])
                extent=float(np.linalg.norm(np.ptp(tracks[q,fit_points][inliers],axis=0)))
                error=float(np.sqrt(np.mean(residual[inliers]**2))/max(extent,np.finfo(float).eps))
                transformed=apply_transform(delta,tracks[q,fit_points])
                prediction,projectable=project_world(transformed,data['camera_poses'][row],data['intrinsics'],min_depth=fit['min_depth'])
                actual=projected[fit_points]
                good=inliers&projectable&np.isfinite(actual).all(1)
                reproj=float(np.sqrt(np.mean(np.sum((prediction[good]-actual[good])**2,axis=1)))) if good.any() else np.inf
                output['D_U_from_query'][row]=conjugate(matrix,delta);output['fit_valid'][row]=True
                output['residual_over_extent'][row]=error
                if np.isfinite(reproj):output['reprojection_error_px'][row]=reproj
                weight=float(np.mean(confidence[row,fit_points][inliers]))
                weight*=float(np.exp(-error/fit['residual_confidence_scale']-reproj/fit['reprojection_confidence_scale_px']))
                if target is None:weight*=fit['unknown_mask_weight']
                output['pose_confidence'][row]=weight
                status='supported'
                if target is None and fit['target_mask_policy']=='required':status='identity_unknown'
                elif observed.sum()<fit['min_support_points']:status='occluded_prediction'
                elif error>fit['max_residual_over_extent']:status='nonrigid_residual'
                output['supported'][row]=status=='supported'
                # Preserve every prediction; confidence decides how strongly it constrains the fit.
                output['track_confidence'][row]*=np.exp(-error/fit['residual_confidence_scale'])
                if target is None:output['track_confidence'][row]*=fit['unknown_mask_weight']
            except ValueError:status='degenerate'
        if ambiguous:output['track_confidence'][row]=0
        output['status_code'][row]=status
        details.append(dict(entity_id=name,source_frame_id=frame,pts_s=float(output['pts_s'][row]),
            query_source_frame_id=ids[q],status=status,support_count=int(output['support_count'][row]),
            pose_confidence=float(output['pose_confidence'][row]),target_mask='present' if target is not None else 'unknown'))
    validate_prior_arrays(output)
    return output,details,dict(grouping=group,ambiguous=ambiguous)


def prepare(video,request_path,output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);started=time.monotonic();request=read(request_path)
    result=dict(schema='trajectory.motion_prepare_result.v2',status='running',physics_steps=0)
    try:
        keys={'schema','motion_receipt','components_receipt','entities','alignment','fit'}
        fields(request,keys,keys);require(request['schema']=='trajectory.motion_prepare_request.v2','Invalid prepare schema')
        names=[]
        for entity in request['entities']:
            fields(entity,{'entity_id','body_kind','query_source_frame_id','selection'},
                   {'entity_id','body_kind','query_source_frame_id','selection'})
            from frontend.components import identifier
            names.append(identifier(entity['entity_id']))
            require(entity['body_kind']=='rigid' and entity['selection']=={'kind':'whole_instance'},'Rigid instances required')
        require(names and len(names)==len(set(names)),'Select distinct entities')
        video_sha=sha(video);raw,data=load_raw(request['motion_receipt'],video_sha)
        require(all(e['query_source_frame_id']==raw['sampling']['query_source_frame_id'] for e in request['entities']),'Query differs')
        components=read(checked(request['components_receipt']));exclude=request['alignment']['exclude_entities']
        dependencies=capture(components,video_sha,list(dict.fromkeys([*names,*exclude])))
        dependencies['alignment_mask_entities']=exclude
        fit=policy(request['fit']);matrix,alignment=align(request['alignment'],raw,data,components,dependencies,names)
        write(output/'details/alignment.json',alignment);entries={};rows=[];summary=[]
        for name in names:
            numeric,detail,group=fit_entity(name,dependencies['masks'][name],raw,data,matrix,fit)
            dest=output/'priors'/(name+'.npz');dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**numeric)
            entries[name]=dict(windows=[dict(arrays=binding(dest),grouping=group)])
            rows.extend(detail);summary.append(dict(entity_id=name,requested_frames=len(detail),
                supported_frames=int(numeric['supported'].sum()),predicted_frames=int(numeric['fit_valid'].sum())))
        rows_path=output/'details/frames.jsonl';rows_path.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
        prior=dict(schema=PRIOR,status='complete',source=raw['source'],motion_receipts=[request['motion_receipt']],
            components_receipt=request['components_receipt'],dependencies=dependencies,policy=fit,
            alignments=[binding(output/'details/alignment.json')],entities=entries,
            coordinate_frame_id='pipeline_unscaled_camera_world:'+dependencies['camera']['camera']['sha256'],
            unit_basis='bound pipeline camera world, prior to solver alpha',metric_scale_verified=False,
            physics_validated=False,frame_summary=binding(rows_path),shared_upstream=raw['shared_upstream'])
        write(output/'MOTION_PRIOR.json',prior)
        result.update(status='complete',usable_for=['constraints'],entities=summary,prior=binding(output/'MOTION_PRIOR.json'),
                      execution=dict(device='cpu',gpu_jobs=0,wall_s=time.monotonic()-started))
    except Exception as exc:
        result.update(status='failed',error_type=type(exc).__name__,error=str(exc));raise
    finally:write(output/'RESULT.json',result)
    return result


def merge(prior_records,output,*,sampling_record):
    """Join independently aligned windows without erasing their point identities."""
    require(prior_records,'No motion window produced usable instance evidence')
    priors=[read(checked(record)) for record in prior_records];result=copy.deepcopy(priors[0])
    result['entities']={};result['motion_receipts']=[];result['alignments']=[];rows=[]
    for prior in priors:
        for key in ('schema','dependencies','coordinate_frame_id','policy'):
            require(prior[key]==priors[0][key],'Motion windows have inconsistent '+key)
        require(all(prior['source'][key]==priors[0]['source'][key] for key in ('video','image_size_wh','frame_count','pts_origin_s'))
                and prior['source']['timeline']['sha256']==priors[0]['source']['timeline']['sha256'], 'Motion window source clock changed')
        for name,entry in prior['entities'].items():result['entities'].setdefault(name,dict(windows=[]))['windows'].extend(entry['windows'])
        result['motion_receipts'].extend(prior['motion_receipts']);result['alignments'].extend(prior['alignments'])
        rows.extend(checked(prior['frame_summary']).read_text().splitlines())
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'frames.jsonl').write_text('\n'.join(rows)+'\n')
    result.update(frame_summary=binding(output/'frames.jsonl'),sampling=sampling_record,window_priors=prior_records)
    write(output/'MOTION_PRIOR.json',result)
    return binding(output/'MOTION_PRIOR.json')
