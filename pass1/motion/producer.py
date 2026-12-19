"""Thin offline wrapper around pinned upstream MoSE3; no copied model network."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

if __package__ in (None,''):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    import core  # noqa: E402,F401
    import pass1  # noqa: E402,F401
from motion.contracts import RAW,arrays,binding,checked,fields,frame_ids,positive,read,require,sha,validate_raw,write
from motion.geometry import pixel_transform


def validate_request(request,video):
    fields(request,{'tool','backend','sampling','inference','products','resources'},
           {'tool','backend','sampling','inference','products','resources'})
    require(request['tool']=='motion' and request['backend']=='mose3','unsupported motion producer')
    sample=request['sampling'];fields(sample,{'source_frame_ids','query_source_frame_id'},
                                     {'source_frame_ids','query_source_frame_id'})
    ids=frame_ids(sample['source_frame_ids'],video['frame_count'])
    require(type(sample['query_source_frame_id']) is int and sample['query_source_frame_id'] in ids,'invalid_sampling: absent query')
    inference=request['inference'];fields(inference,{'max_size_wh','central_crop','dtype','seed'},
        {'max_size_wh','central_crop','dtype','seed'})
    size=inference['max_size_wh'];require(isinstance(size,list) and len(size)==2 and
        all(type(v) is int and 14<=v<=2048 for v in size),'Invalid model image bounds')
    require(type(inference['central_crop']) is bool and inference['dtype'] in ('bfloat16','float32')
        and type(inference['seed']) is int and 0<=inference['seed']<2**32,'Invalid inference settings')
    fields(request['products'],{'dense_se3'},{'dense_se3'})
    require(type(request['products']['dense_se3']) is bool,'dense_se3 must be boolean')
    resource=request['resources'];fields(resource,{'max_frames','max_output_bytes','timeout_s'},
        {'max_frames','max_output_bytes','timeout_s'})
    for key in resource:positive(resource[key],key,integer=True)
    require(len(ids)<=resource['max_frames'],'resource_limit: too many sampled frames')
    return request


def deployment_check(config,*,verify_weights=False):
    fields(config,{'python','source_root','source_commit','source_manifest','weights_root','weights_revision',
        'weights_manifest','max_frames','max_pixels','max_output_bytes','timeout_s','dtypes','device'},
        {'python','source_root','source_commit','source_manifest','weights_root','weights_revision',
         'weights_manifest','max_frames','max_pixels','max_output_bytes','timeout_s','dtypes','device'})
    require(config['device'].startswith('cuda'),'MoSE3 requires an explicitly deployed CUDA device')
    for key in ('python','source_root','weights_root'):
        require(Path(config[key]).is_absolute() and Path(config[key]).exists(),'model_unavailable: '+key)
    source=read(checked(config['source_manifest']));weights=read(checked(config['weights_manifest']))
    require(source['commit']==config['source_commit'] and weights['revision']==config['weights_revision'],
            'model_unavailable: producer version mismatch')
    for name,expected in source['files'].items():
        path=Path(config['source_root'])/name
        require(path.resolve().is_relative_to(Path(config['source_root']).resolve()) and sha(path)==expected,
                'model_unavailable: changed upstream file '+name)
    for name,row in weights['files'].items():
        path=Path(config['weights_root'])/name
        require(path.resolve().is_relative_to(Path(config['weights_root']).resolve()) and path.is_file()
                and path.stat().st_size==row['bytes'],'weights_mismatch: '+name)
        if verify_weights:require(sha(path)==row['sha256'],'weights_mismatch: '+name)
    require({'config.json','model.safetensors'}<=set(weights['files']),'weights_mismatch: missing model files')
    for key in ('max_frames','max_pixels','max_output_bytes','timeout_s'):positive(config[key],key,integer=True)


def request_limits(config,request):
    size=request['inference']['max_size_wh'];resource=request['resources']
    require(request['inference']['dtype'] in config['dtypes'],'unsupported deployed dtype')
    require(len(request['sampling']['source_frame_ids'])<=config['max_frames'] and
            size[0]*size[1]<=config['max_pixels'] and resource['max_output_bytes']<=config['max_output_bytes']
            and resource['timeout_s']<=config['timeout_s'],'resource_limit: request exceeds deployment')


def plan_job(deployment,request,video,output):
    config=deployment.get('motion',{}).get('mose3')
    require(config is not None,'model_unavailable: configure optional motion.mose3')
    deployment_check(config)
    request_limits(config,request)
    resource=request['resources']
    job_path=output/'MOTION_JOB.json'
    write(job_path,dict(video=video,request=request,config=config))
    return dict(name='mose3',argv=[config['python'],'-B',str(Path(__file__).resolve()),'--job',str(job_path)],
        cwd=config['source_root'],env={},timeout_s=resource['timeout_s'],
        preflight=dict(source_commit=config['source_commit'],weights_revision=config['weights_revision'],
            weights_content_verified=False,reason='Full weight hashes checked by worker before loading; plan does not load a model'))


def plan_batch_job(deployment,entries,video,batch_path):
    config=deployment.get('motion',{}).get('mose3')
    require(config is not None,'model_unavailable: configure optional motion.mose3')
    require(isinstance(entries,list) and len(entries)>0,'Empty motion batch')
    deployment_check(config)
    job_paths=[]
    total_timeout=0
    for request,output in entries:
        request_limits(config,request)
        output=Path(output).resolve()
        job_path=output/'MOTION_JOB.json'
        write(job_path,dict(video=video,request=request,config=config))
        job_paths.append(str(job_path))
        total_timeout+=int(request['resources']['timeout_s'])
    batch_path=Path(batch_path).resolve()
    write(batch_path,dict(video=video,config=config,jobs=job_paths))
    return dict(name='mose3_batch',argv=[config['python'],'-B',str(Path(__file__).resolve()),'--batch-jobs',str(batch_path)],
        cwd=config['source_root'],env={},timeout_s=total_timeout,
        preflight=dict(source_commit=config['source_commit'],weights_revision=config['weights_revision'],
            weights_content_verified=False,reason='Full weight hashes checked once by batch worker before loading; plan does not load a model'))


def source_clock(video):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_frames','-show_streams','-show_entries',
        'stream=width,height:frame=best_effort_timestamp_time','-of','json',str(video)]))
    import numpy as np
    pts=np.array([float(f['best_effort_timestamp_time']) for f in info['frames']],np.float64)
    require(len(pts)>=2 and np.isfinite(pts).all() and (np.diff(pts)>0).all(),'timeline_mismatch: invalid video PTS')
    return pts,[info['streams'][0]['width'],info['streams'][0]['height']]


def infer(model,cfg,inference,frames,ids,request,dense,lease,*,device_ready=False):
    import numpy as np
    height,width=frames.shape[1:3]
    import torch
    require(torch.cuda.is_available(),'model_unavailable: CUDA unavailable')
    device=torch.device(cfg['device'])
    if not device_ready:
        torch.cuda.set_device(device)
        if lease is not None and not lease['exclusive']:
            torch.cuda.set_per_process_memory_fraction(lease['reserved_mib']/lease['total_mib'],device)
        model=model.to(device).eval()
    if inference['dtype']=='bfloat16':require(torch.cuda.is_bf16_supported(),'unsupported deployed bfloat16')
    torch.cuda.reset_peak_memory_stats(device)
    seed=inference['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    from inference import _to_first_camera_frame
    q=ids.index(request['sampling']['query_source_frame_id'])
    images=torch.from_numpy(frames).to(device).permute(0,3,1,2).float().div(255).unsqueeze(0)
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=inference['dtype']=='bfloat16'):
        prediction=model(images,query_frame_idx=q)
    tracks,cameras=_to_first_camera_frame(prediction['tracks_local'][0].float(),prediction['camera_poses'][0].float())
    fx,fy=prediction['track_focal'][0].float().tolist()
    def cpu(tensor):return tensor.detach().cpu().numpy()
    data=dict(images=frames,tracks=cpu(tracks),visibility=cpu(prediction['visibility_logits'][0].float()),
        rigidity_emb=cpu(prediction['rigidity_emb'][0].float()),camera_poses=cpu(cameras),
        intrinsics=np.array([[fx,0,width*.5-.5],[0,fy,height*.5-.5],[0,0,1]],np.float32),query_idx=np.int64(q))
    if dense:
        from mose3.utils.per_point_se3 import fit_per_pixel_se3
        fitted=fit_per_pixel_se3(tracks,prediction['rigidity_emb'][0].float(),query_idx=q,
            num_ref_pts=min(width*height,4096),seed=seed,device=device)
        data.update(se3_quat=cpu(fitted['quat']),se3_trans=cpu(fitted['trans']),se3_valid=cpu(fitted['ok']))
        del fitted
    del images,prediction,tracks,cameras
    torch.cuda.synchronize(device)
    return data,dict(device=str(device),peak_cuda_bytes=torch.cuda.max_memory_allocated(device),
        environment=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__))


def _timeline_bytes(pts):
    import numpy as np
    buf=io.BytesIO()
    np.savez_compressed(buf,source_frame_id=np.arange(len(pts),dtype=np.int64),pts_s=pts)
    raw_bytes=buf.getvalue()
    return raw_bytes,hashlib.sha256(raw_bytes).hexdigest()


def _write_window_outputs(
    root,
    cfg,
    request,
    video_binding,
    pts,
    original_wh,
    width,
    height,
    crop,
    ids,
    dense,
    budget,
    data,
    runtime,
    started,
    *,
    timeline_payload=None,
    wrapper_binding=None,
    weights_manifest_obj=None,
):
    import numpy as np
    q=ids.index(request['sampling']['query_source_frame_id'])
    raw=root/'raw';raw.mkdir();details=root/'details';details.mkdir()
    timeline=details/'timeline.npz'
    if timeline_payload is None:
        timeline_bytes,timeline_sha=_timeline_bytes(pts)
    else:
        timeline_bytes,timeline_sha=timeline_payload
    timeline.write_bytes(timeline_bytes)
    timeline_binding=dict(path=str(timeline.resolve()),sha256=timeline_sha)
    with (details/'timeline.jsonl').open('w') as stream:
        for i,frame in enumerate(ids):stream.write(json.dumps(dict(row=i,source_frame_id=frame,pts_s=float(pts[frame])))+'\n')
    transform=pixel_transform(original_wh,[width,height],crop)
    preprocess=dict(original_size_wh=original_wh,model_size_wh=[width,height],crop_xyxy=crop,
        original_to_model=transform.tolist(),model_to_original=np.linalg.inv(transform).tolist(),
        pixel_convention='integer pixel centers; OpenCV INTER_AREA half-pixel resize',implementation='upstream mose3.utils.video_io')
    write(details/'preprocess.json',preprocess)
    temporary=raw/'predictions.tmp'
    with temporary.open('wb') as stream:np.savez(stream,**data)
    require(sum(a.nbytes for a in data.values())<=budget and temporary.stat().st_size<=budget,'resource_limit: output budget exceeded')
    temporary.replace(raw/'predictions.npz')
    write(raw/'model_config.json',dict(config=cfg,request=request))
    write(raw/'weights_manifest.json',weights_manifest_obj if weights_manifest_obj is not None else read(checked(cfg['weights_manifest'])))
    manifest=dict(schema=RAW,status='complete',source=dict(video=video_binding,image_size_wh=original_wh,
        frame_count=len(pts),timeline=timeline_binding,pts_origin_s=float(pts[0])),
        producer=dict(name='mose3',source_commit=cfg['source_commit'],weights_revision=cfg['weights_revision'],
            source_manifest=cfg['source_manifest'],weights_manifest=cfg['weights_manifest'],
            wrapper=wrapper_binding if wrapper_binding is not None else binding(__file__),
            environment=runtime['environment'],
            config=binding(raw/'model_config.json')),
        sampling=dict(source_frame_ids=ids,pts_s=pts[ids].tolist(),query_idx=q,query_source_frame_id=ids[q]),
        preprocess=preprocess,coordinates=dict(frame_id='mose3_first_camera:'+video_binding['sha256']+':'+str(ids[0]),
            units='mose3_native',metric_scale_verified=False,convention='column vectors; camera-to-M; relative query-to-t',quaternion='wxyz'),
        products=dict(predictions=binding(raw/'predictions.npz'),
            arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in data.items()},
            absent=[] if dense else ['se3_quat','se3_trans','se3_valid']),
        shared_upstream=dict(method='Pi3',included_in_mose3_weights=True,current_pipeline_weight_equivalence='unknown'),
        execution=dict(wall_s=time.monotonic()-started,device=runtime['device'],peak_cuda_bytes=runtime['peak_cuda_bytes'],
            max_output_bytes=budget,uncompressed_bytes=sum(v.nbytes for v in data.values()),
            stored_bytes=(raw/'predictions.npz').stat().st_size,physics_steps=0))
    validate_raw(manifest,data);write(root/'MOTION_MANIFEST.json',manifest)
    return manifest


def run(job_path):
    job=read(job_path);root=Path(job_path).resolve().parent;cfg=job['config'];request=job['request']
    deployment_check(cfg,verify_weights=True)
    video=Path(job['video']['path']);video_sha=sha(video);require(video_sha==job['video']['sha256'],'source_binding_mismatch')
    pts,original_wh=source_clock(video);ids=request['sampling']['source_frame_ids'];frame_ids(ids,len(pts))
    require(original_wh==job['video']['image_size_wh'] and len(pts)==job['video']['frame_count'],'timeline_mismatch: decoder disagreement')
    if cfg['source_root'] not in sys.path:sys.path.insert(0,cfg['source_root'])
    from mose3.utils.video_io import load_video_clip,_central_square_crop_bounds,_target_size
    inference=request['inference'];max_w,max_h=inference['max_size_wh'];crop=None
    if inference['central_crop']:crop=list(_central_square_crop_bounds(*original_wh))
    crop_wh=[crop[2]-crop[0],crop[3]-crop[1]] if crop else original_wh
    width,height=_target_size(*crop_wh,max_w,max_h)
    dense=request['products']['dense_se3'];budget=request['resources']['max_output_bytes']
    estimate=len(ids)*height*width*(3+4*(3+1+16)+(29 if dense else 0))+(8<<20)
    require(estimate<=budget,'resource_limit: uncompressed outputs exceed budget')
    started=time.monotonic()
    frames,picked,decoded_wh=load_video_clip(video,num_frames=len(ids),frame_indices=ids,
        max_w=max_w,max_h=max_h,central_crop=inference['central_crop'])
    require(picked==ids and list(decoded_wh)==original_wh and frames.shape[1:3]==(height,width),'Preprocess identity mismatch')
    from mose3.models.mose3 import MoSE3
    from compute_resources import phase,environment
    model=MoSE3.from_pretrained(cfg['weights_root'],strict=True,local_files_only=True).eval()
    with phase('mose3',root/'GPU_LEASE.json') as lease:
        if lease is not None:
            require(cfg['device'] in ('cuda','cuda:0'),'Admitted worker uses logical cuda:0')
            os.environ.update(environment(lease))
        try:
            data,runtime=infer(model,cfg,inference,frames,ids,request,dense,lease)
        finally:
            del model
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
    video_binding=dict(path=str(video.resolve()),sha256=video_sha)
    return _write_window_outputs(root,cfg,request,video_binding,pts,original_wh,width,height,crop,ids,dense,budget,data,runtime,started)


def run_batch(batch_path):
    import numpy as np
    batch_path=Path(batch_path).resolve();batch=read(batch_path);batch_root=batch_path.parent
    raw_entries=batch.get('jobs')
    require(isinstance(raw_entries,list) and len(raw_entries)>0,'Empty motion batch')
    cfg=batch.get('config');video_meta=batch.get('video')
    entries=[]
    for item in raw_entries:
        if isinstance(item,(str,Path)) or (isinstance(item,dict) and 'job_path' in item):
            jpath=Path(item['job_path'] if isinstance(item,dict) else item).resolve()
            job=read(jpath)
            if cfg is None:cfg=job['config']
            if video_meta is None:video_meta=job['video']
            require(job['config']==cfg,'Batch motion jobs must share one model config')
            require(job['video']==video_meta,'Batch motion jobs must share one video binding')
            entries.append(dict(root=jpath.parent,request=job['request']))
        elif isinstance(item,dict) and 'output_dir' in item and 'request' in item:
            require(cfg is not None and video_meta is not None,'Inline motion batch requires top-level video and config')
            entries.append(dict(root=Path(item['output_dir']).resolve(),request=item['request']))
        else:
            raise ValueError('Invalid motion batch job entry')
    deployment_check(cfg,verify_weights=True)
    video=Path(video_meta['path']);video_sha=sha(video);require(video_sha==video_meta['sha256'],'source_binding_mismatch')
    pts,original_wh=source_clock(video)
    require(original_wh==video_meta['image_size_wh'] and len(pts)==video_meta['frame_count'],'timeline_mismatch: decoder disagreement')
    if cfg['source_root'] not in sys.path:sys.path.insert(0,cfg['source_root'])
    from mose3.utils.video_io import load_video_clip,_central_square_crop_bounds,_target_size
    prepared=[]
    decode_groups={}
    for entry in entries:
        request=entry['request'];ids=request['sampling']['source_frame_ids'];frame_ids(ids,len(pts))
        inference=request['inference'];max_w,max_h=inference['max_size_wh'];crop=None
        if inference['central_crop']:crop=list(_central_square_crop_bounds(*original_wh))
        crop_wh=[crop[2]-crop[0],crop[3]-crop[1]] if crop else original_wh
        width,height=_target_size(*crop_wh,max_w,max_h)
        dense=request['products']['dense_se3'];budget=request['resources']['max_output_bytes']
        estimate=len(ids)*height*width*(3+4*(3+1+16)+(29 if dense else 0))+(8<<20)
        require(estimate<=budget,'resource_limit: uncompressed outputs exceed budget')
        gkey=(max_w,max_h,inference['central_crop'])
        decode_groups.setdefault(gkey,set()).update(ids)
        prepared.append(dict(root=entry['root'],request=request,ids=ids,inference=inference,
            width=width,height=height,crop=crop,dense=dense,budget=budget,gkey=gkey))
    decoded_cache={}
    for gkey,frame_set in decode_groups.items():
        max_w,max_h,central_crop=gkey
        union_ids=sorted(frame_set)
        crop=list(_central_square_crop_bounds(*original_wh)) if central_crop else None
        crop_wh=[crop[2]-crop[0],crop[3]-crop[1]] if crop else original_wh
        width,height=_target_size(*crop_wh,max_w,max_h)
        frames,picked,decoded_wh=load_video_clip(video,num_frames=len(union_ids),frame_indices=union_ids,
            max_w=max_w,max_h=max_h,central_crop=central_crop)
        require(picked==union_ids and list(decoded_wh)==original_wh and frames.shape[1:3]==(height,width),'Preprocess identity mismatch')
        decoded_cache[gkey]=(frames,{fid:idx for idx,fid in enumerate(union_ids)})
    timeline_payload=_timeline_bytes(pts)
    video_binding=dict(path=str(video.resolve()),sha256=video_sha)
    wrapper_binding=binding(__file__)
    weights_manifest_obj=read(checked(cfg['weights_manifest']))
    from mose3.models.mose3 import MoSE3
    from compute_resources import phase,environment
    model=MoSE3.from_pretrained(cfg['weights_root'],strict=True,local_files_only=True).eval()
    manifests=[]
    with phase('mose3',batch_root/'GPU_LEASE.json') as lease:
        if lease is not None:
            require(cfg['device'] in ('cuda','cuda:0'),'Admitted worker uses logical cuda:0')
            os.environ.update(environment(lease))
        try:
            for idx,item in enumerate(prepared):
                win_started=time.monotonic()
                all_frames,pos_map=decoded_cache[item['gkey']]
                window_frames=np.ascontiguousarray(all_frames[[pos_map[f] for f in item['ids']]])
                data,runtime=infer(model,cfg,item['inference'],window_frames,item['ids'],item['request'],
                    item['dense'],lease,device_ready=(idx>0))
                manifest=_write_window_outputs(
                    item['root'],cfg,item['request'],video_binding,pts,original_wh,
                    item['width'],item['height'],item['crop'],item['ids'],item['dense'],item['budget'],
                    data,runtime,win_started,
                    timeline_payload=timeline_payload,wrapper_binding=wrapper_binding,
                    weights_manifest_obj=weights_manifest_obj,
                )
                del data
                manifests.append(manifest)
        finally:
            del model
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
    return manifests


def collect(output,video):
    manifest_path=output/'MOTION_MANIFEST.json';manifest=read(manifest_path)
    require(manifest['source']['video']['sha256']==video['sha256'],'source_binding_mismatch')
    validate_raw(manifest,arrays(manifest['products']['predictions'],manifest['execution']['max_output_bytes']))
    return dict(motion_manifest=binding(manifest_path))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--job',type=Path)
    group.add_argument('--batch-jobs',type=Path)
    args=parser.parse_args()
    if args.job is not None:
        try:
            manifest=run(args.job);print(json.dumps(dict(status=manifest['status'],execution=manifest['execution'])))
        except Exception as exc:
            write(args.job.parent/'MOTION_FAILURE.json',dict(status='failed',error_type=type(exc).__name__,error=str(exc)))
            raise
    else:
        try:
            manifests=run_batch(args.batch_jobs)
            print(json.dumps(dict(status='complete',windows=len(manifests),
                executions=[m['execution'] for m in manifests])))
        except Exception as exc:
            write(args.batch_jobs.parent/'MOTION_BATCH_FAILURE.json',dict(status='failed',error_type=type(exc).__name__,error=str(exc)))
            raise
