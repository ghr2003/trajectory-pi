#!/usr/bin/env python3
"""Run one RGB camera, hand, mask, or mesh extraction in a fresh directory."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time

_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401
from frontend.run import read, sha, write, require_keys, require_mesh_anchor_coverage
from frontend.hand_tracks import export_hand

SCHEMA = 'video_only_extraction_v1'
TOOLS = {'camera', 'hand', 'mask', 'mesh', 'motion'}


def binding(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def checked(value):
    if not isinstance(value, dict) or set(value) != {'path', 'sha256'}:
        raise ValueError('Expected a file binding with path and sha256')
    path = Path(value['path']).resolve()
    if sha(path) != value['sha256']:
        raise ValueError('Changed bound file: ' + str(path))
    return path


def input_receipt(value, tool, video_hash):
    path = checked(value)
    result = read(path)
    if (result.get('schema') != SCHEMA or result.get('status') != 'complete'
            or result.get('tool') != tool or result.get('video_sha256') != video_hash):
        raise ValueError('Expected a completed same-video ' + tool + ' extraction')
    return path, result


def inspect_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, _ = cap.read()
    finally:
        cap.release()
    if not ok or min(width, height, count, fps) <= 0 or not math.isfinite(fps):
        raise ValueError('Video is not a readable RGB clip')
    return dict(path=str(path), sha256=sha(path), frame_count=count,
                fps=fps, image_size_wh=[width, height])


def source_frame(video, frame, output):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        for _ in range(frame + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError('Requested RGB frame is absent')
    finally:
        cap.release()
    if not cv2.imwrite(str(output), image):
        raise OSError('Could not save decoded RGB frame')


def model_job(name, argv, cwd=None, env=None):
    return dict(name=name, argv=[str(v) for v in argv],
                cwd=str(cwd) if cwd else None, env=env or {})


def camera_job(deployment, video, output, extra_anchors=()):
    config={key:deployment[key] for key in ('pi3_kv_root','pi3_checkpoint','camera_windows')}
    camera_settings(config['camera_windows'])
    return model_job('pi3', [deployment['camera_python'], '-B', Path(__file__).resolve(),
        '--camera-worker', '--video', video, '--output', output,
        '--camera-config-json', json.dumps(config), '--anchor-frames-json',json.dumps(list(extra_anchors))])

def camera_settings(value):
    import numpy as np
    fields={'window_frames','overlap_frames','anchor_stride','track_grid_stride','track_fb_error_px',
            'static_residual_depth_fraction','sim3_ransac_iterations','sim3_min_points','sim3_min_inlier_fraction',
            'sim3_residual_scene_fraction','sim3_max_scale_ratio','intrinsics_rmse_scale_px'}
    if set(value)!=fields:raise ValueError('Explicit complete Pi3 window settings required')
    for key in fields:
        if not isinstance(value[key],(int,float)) or not np.isfinite(value[key]) or value[key]<=0:
            raise ValueError('Positive finite camera setting required: '+key)
    for key in ('window_frames','overlap_frames','anchor_stride','track_grid_stride','sim3_ransac_iterations','sim3_min_points'):
        if type(value[key]) is not int:raise ValueError('Integer camera setting required: '+key)
    if not 3<=value['window_frames'] or not 2*value['anchor_stride']<value['overlap_frames']<value['window_frames']:
        raise ValueError('Camera overlap must contain multiple shared anchors')
    if not 0<value['sim3_min_inlier_fraction']<=1 or value['sim3_max_scale_ratio']<=1 or value['sim3_min_points']<4:
        raise ValueError('Invalid Sim3 observability settings')
    return dict(value)


def _camera_intrinsics(local, width, height):
    import numpy as np
    h,w=local.shape[:2];yy,xx=np.mgrid[:h,:w]
    good=np.isfinite(local).all(-1)&(local[...,2]>0)
    if good.sum()<12:raise ValueError('Pi3 depth has too few finite rays')
    xy=local[...,:2][good]/local[...,2:3][good]
    fx,cx=np.linalg.lstsq(np.c_[xy[:,0],np.ones(len(xy))],xx[good]+.5,rcond=None)[0]
    fy,cy=np.linalg.lstsq(np.c_[xy[:,1],np.ones(len(xy))],yy[good]+.5,rcond=None)[0]
    residual=np.hypot(fx*xy[:,0]+cx-xx[good]-.5,fy*xy[:,1]+cy-yy[good]-.5)
    K=np.array([[fx*width/w,0,cx*width/w],[0,fy*height/h,cy*height/h],[0,0,1.]])
    if not np.isfinite(K).all() or min(fx,fy)<=0:raise ValueError('Invalid inferred camera intrinsics')
    return K,float(np.sqrt(np.mean(residual**2))),float(good.mean())


def _static_tracks(images, ids, poses, local, settings):
    """LK forward/backward tracks retained only when 3-D world positions agree.

    This is measured temporal static evidence, independent of camera centers.
    CPU optical-flow/registration bookkeeping uses the resized anchor images;
    the Pi3 model inference remains CUDA. No mask is inferred from a skeleton.
    """
    import cv2
    import numpy as np
    h,w=local[0].shape[:2];stride=settings['track_grid_stride']
    yy,xx=np.mgrid[stride:h-stride:stride,stride:w-stride:stride]
    start=np.c_[xx.ravel(),yy.ravel()].astype(np.float32)
    def gray(frame):
        pixels=np.asarray(frame)
        if pixels.dtype!=np.uint8:
            if not np.isfinite(pixels).all() or pixels.min()<0 or pixels.max()>255:
                raise ValueError('Pi3 resized RGB must have finite nonnegative image values')
            pixels=np.rint(pixels*(255 if pixels.max()<=1 else 1)).astype(np.uint8)
        return cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
    masks={int(f):np.zeros((h,w),bool) for f in ids};tracks=[]
    for i in range(len(ids)-1):
        a,b=int(ids[i]),int(ids[i+1])
        gray_a=gray(images[a]);gray_b=gray(images[b])
        end,ok,_=cv2.calcOpticalFlowPyrLK(gray_a,gray_b,start[:,None,:],None)
        if end is None:continue
        back,reverse,_=cv2.calcOpticalFlowPyrLK(gray_b,gray_a,end,None)
        if back is None:continue
        end=end[:,0];back=back[:,0]
        keep=ok.ravel().astype(bool)&reverse.ravel().astype(bool)&np.isfinite(end).all(1)
        keep&=np.linalg.norm(back-start,axis=1)<=settings['track_fb_error_px']
        keep&=(end[:,0]>=0)&(end[:,0]<w)&(end[:,1]>=0)&(end[:,1]<h)
        first=start[keep].astype(int);second=np.rint(end[keep]).astype(int)
        second=np.clip(second,[0,0],[w-1,h-1])
        p=local[i][first[:,1],first[:,0]];q=local[i+1][second[:,1],second[:,0]]
        finite=np.isfinite(p).all(1)&np.isfinite(q).all(1)&(p[:,2]>0)&(q[:,2]>0)
        pw=p@poses[i,:3,:3].T+poses[i,:3,3];qw=q@poses[i+1,:3,:3].T+poses[i+1,:3,3]
        tolerance=settings['static_residual_depth_fraction']*.5*(p[:,2]+q[:,2])
        valid=finite&(np.linalg.norm(pw-qw,axis=1)<=tolerance)
        first=first[valid];second=second[valid]
        masks[a][first[:,1],first[:,0]]=True;masks[b][second[:,1],second[:,0]]=True
        tracks.append(dict(first_frame=a,second_frame=b,retained_static_points=int(valid.sum()),tracked_points=int(keep.sum())))
    return masks,tracks


def _sim3(source,target,settings):
    import numpy as np
    def fit(x,y):
        mx=x.mean(0);my=y.mean(0);x=x-mx;y=y-my
        U,S,Vt=np.linalg.svd(y.T@x/len(x));D=np.eye(3);D[-1,-1]=np.linalg.det(U@Vt)
        if S[1]<=np.finfo(float).eps:raise ValueError('Static points do not constrain rotation')
        R=U@D@Vt;scale=np.sum(S*np.diag(D))/np.mean(np.sum(x*x,axis=1))
        return scale,R,my-scale*R@mx
    if len(source)<settings['sim3_min_points']:raise ValueError('Insufficient shared temporally static 3D points for Pi3 Sim3')
    center=np.median(target,axis=0)
    extent=float(np.median(np.linalg.norm(target-center,axis=1)))
    if not extent>0:raise ValueError('Degenerate static scene alignment')
    tolerance=settings['sim3_residual_scene_fraction']*extent
    rng=np.random.default_rng(0);best=None
    for _ in range(settings['sim3_ransac_iterations']):
        pick=rng.choice(len(source),4,replace=False)
        try:scale,R,t=fit(source[pick],target[pick])
        except (ValueError,np.linalg.LinAlgError):continue
        if not 1/settings['sim3_max_scale_ratio']<=scale<=settings['sim3_max_scale_ratio']:continue
        residual=np.linalg.norm(source@(scale*R.T)+t-target,axis=1);mask=residual<=tolerance
        score=(int(mask.sum()),-float(np.median(residual[mask])) if mask.any() else -float('inf'))
        if best is None or score>best[0]:best=(score,mask)
    if best is None or best[0][0]<max(settings['sim3_min_points'],settings['sim3_min_inlier_fraction']*len(source)):
        raise ValueError('Pi3 windows lack a reliable static Sim3 alignment')
    scale,R,t=fit(source[best[1]],target[best[1]])
    if not 1/settings['sim3_max_scale_ratio']<=scale<=settings['sim3_max_scale_ratio']:raise ValueError('Refined Pi3 scale exceeds explicit bound')
    residual=np.linalg.norm(source@(scale*R.T)+t-target,axis=1);inliers=residual<=tolerance
    if inliers.sum()<max(settings['sim3_min_points'],settings['sim3_min_inlier_fraction']*len(source)):raise ValueError('Refined Pi3 alignment lost its static consensus')
    return scale,R,t,dict(points=len(source),inliers=int(inliers.sum()),inlier_fraction=float(inliers.mean()),
        residual_rmse=float(np.sqrt(np.mean(residual[inliers]**2))),residual_threshold=tolerance,scale=float(scale),
        rotation=R.tolist(),translation=t.tolist())


def run_windowed_camera(video, output, deployment, extra_anchors=()):
    """Infer overlapping Pi3 windows and fuse them using static scene points."""
    import cv2
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    settings=camera_settings(deployment['camera_windows'])
    root=Path(deployment['pi3_kv_root']);sys.path[:0]=[str(root),str(root/'thirdparty/Pi3')]
    from pi3.models.pi3 import Pi3
    from kv_tracker.pi3_utilts import move_pi3_mlps_to_bfloat32,pi3_inference
    from kv_tracker.image import pi3_resize_image
    if not torch.cuda.is_available():raise RuntimeError('Pi3 windows require CUDA; no CPU model fallback')
    info=inspect_video(video);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    frame_meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)]))['frames']
    times=np.asarray([float(frame['best_effort_timestamp_time']) for frame in frame_meta]);n=len(times)
    if n<3 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('At least three source frames with increasing PTS required')
    extra=set(map(int,extra_anchors))
    if any(f<0 or f>=n for f in extra):raise ValueError('Requested camera anchor outside source timeline')
    cap=cv2.VideoCapture(str(video));ok,frame=cap.read()
    if not ok:raise ValueError('No source RGB frames')
    height,width=frame.shape[:2];small=pi3_resize_image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(224,224))
    images=np.lib.format.open_memmap(out/'RESIZED_SOURCE.npy',mode='w+',dtype=small.dtype,shape=(n,)+small.shape)
    for i in range(n):
        if i:
            ok,frame=cap.read()
            if not ok:raise ValueError('Decoder ended before source timeline')
        images[i]=pi3_resize_image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(224,224))
    extra_frame,_=cap.read();cap.release()
    if extra_frame:raise ValueError('Decoder and source timestamp counts differ')
    images.flush()
    model=move_pi3_mlps_to_bfloat32(Pi3.from_pretrained(deployment['pi3_checkpoint'],local_files_only=True).eval().to('cuda'))
    pose_sum=np.zeros((n,3));rotations=[[] for _ in range(n)];weights=[[] for _ in range(n)]
    confidences=[[] for _ in range(n)];anchors={};windows=[];start=0
    while start<n:
        end=min(n,start+settings['window_frames'])
        aid=np.asarray(sorted({start,(start+end-1)//2,end-1}|{i for i in range(start,end) if i%settings['anchor_stride']==0}|(extra&set(range(start,end)))),int)
        with torch.inference_mode():
            _,pred,_,_,local,offset=pi3_inference(model,[np.asarray(images[aid])],'cuda',store_cache=True)
        pose=pred[0].float().cpu().numpy();depth=local[0].float().cpu().numpy()
        if not np.isfinite(pose).all():raise ValueError('Pi3 anchor pose is nonfinite')
        static,track_report=_static_tracks(images,aid,pose,depth,settings)
        scale=1.;rotation=np.eye(3);translation=np.zeros(3);alignment=None
        if start:
            x=[];y=[]
            for j,frame_id in enumerate(aid):
                if int(frame_id) not in anchors:continue
                old=anchors[int(frame_id)];mask=static[int(frame_id)]&old['static']
                a=depth[j][mask];b=old['local'][mask]
                finite=np.isfinite(a).all(1)&np.isfinite(b).all(1)&(a[:,2]>0)&(b[:,2]>0)
                x.append(a[finite]@pose[j,:3,:3].T+pose[j,:3,3])
                y.append(b[finite]@old['pose'][:3,:3].T+old['pose'][:3,3])
            if not x:raise ValueError('Pi3 windows have no shared static anchors')
            scale,rotation,translation,alignment=_sim3(np.concatenate(x),np.concatenate(y),settings)
        local_poses={int(f):pose[j] for j,f in enumerate(aid)};local_depth={int(f):depth[j] for j,f in enumerate(aid)}
        for frame_id in range(start,end):
            if frame_id not in local_poses:
                with torch.inference_mode():
                    _,p,_,_,l,_=pi3_inference(model,[np.asarray(images[frame_id:frame_id+1])],'cuda',use_cache=True)
                if offset is not None:p=offset@p
                native=p[0,0].float().cpu().numpy();L=l[0,0].float().cpu().numpy()
            else:native=local_poses[frame_id];L=local_depth[frame_id]
            if not np.isfinite(native).all():raise ValueError('Pi3 frame pose is nonfinite')
            K,error,fraction=_camera_intrinsics(L,width,height)
            confidence=fraction*np.exp(-error/settings['intrinsics_rmse_scale_px'])
            if alignment is not None:confidence*=alignment['inlier_fraction']
            T=native.copy();T[:3,:3]=rotation@native[:3,:3];T[:3,3]=scale*rotation@native[:3,3]+translation
            # Both poses contribute continuously in overlap; rotations use an SO(3) mean.
            edge=min(frame_id-start+1,end-frame_id,settings['overlap_frames'])/settings['overlap_frames']
            weight=max(float(confidence*edge),np.finfo(float).eps)
            pose_sum[frame_id]+=weight*T[:3,3];rotations[frame_id].append(T[:3,:3]);weights[frame_id].append(weight)
            confidences[frame_id].append(float(confidence))
            if frame_id in local_depth and (frame_id not in anchors or weight>anchors[frame_id]['weight']):
                anchors[frame_id]=dict(local=scale*L,pose=T,K=K,static=static[frame_id],weight=weight)
        windows.append(dict(first_frame=start,last_frame=end-1,anchor_ids=aid.tolist(),alignment=alignment,static_tracks=track_report))
        if end==n:break
        start=end-settings['overlap_frames']
    T=np.tile(np.eye(4),(n,1,1))
    for i in range(n):
        T[i,:3,3]=pose_sum[i]/sum(weights[i]);T[i,:3,:3]=Rotation.from_matrix(np.asarray(rotations[i])).mean(weights=weights[i]).as_matrix()
    aid=np.asarray(sorted(anchors));K=np.median([anchors[i]['K'] for i in aid],axis=0)
    # Local rays keep their original camera convention. Only the Sim3 scale
    # changes depth; the fused world-from-camera pose owns the world rotation.
    local=[anchors[i]['local'] for i in aid]
    np.savez_compressed(out/'camera_relative.npz',source_frame_id=np.arange(n),pts_s=times,T_world_camera=T,
        valid=np.ones(n,bool),camera_confidence=np.asarray([max(x) for x in confidences]),anchor_frame_id=aid,
        anchor_local_points=np.asarray(local),anchor_static_mask=np.asarray([anchors[i]['static'] for i in aid]),
        K_per_anchor=np.asarray([anchors[i]['K'] for i in aid]))
    meta=dict(provenance='rgb_estimated',uses_egodex_se3=False,uses_egodex_calibration=False,video_sha256=info['sha256'],
        model='Pi3 overlapping KV windows with temporal-static-point Sim3',checkpoint=deployment['pi3_checkpoint'],
        metric_scale_verified=False,translation_units='arbitrary learned reconstruction units',
        camera_convention='world-from-camera; first Pi3 window gauge',world_gauge={'mode':'first_window_unscaled','physical_up_established':False},
        confidence_basis='finite positive-depth fraction times intrinsics ray residual decay times static Sim3 inlier fraction',
        registration_backend='CPU optical-flow and small-matrix Sim3/SO3 fusion; Pi3 model CUDA',settings=settings,windows=windows)
    write(out/'camera_relative.json',meta)
    write(out/'intrinsics.json',dict(model='PINHOLE',image_width=width,image_height=height,camera_matrix={'matrix_3x3':K.tolist()},distortion_coefficients=[]))
    write(out/'intrinsics.provenance.json',dict(meta,distortion='zero distortion assumption'))
    del images
    (out/'RESIZED_SOURCE.npy').unlink()
    return meta


def estimate_world_gauge(camera_path, output, settings, objects, hand_masks, image_size, support_review=None):
    """Fit a common support plane from static anchors in the Pi3 world gauge."""
    import cv2
    import numpy as np
    camera_path=Path(camera_path);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    with np.load(camera_path,allow_pickle=False) as arrays:camera={k:arrays[k] for k in arrays.files}
    fields={'gravity_camera_prior','ransac_iterations','distance_depth_fraction','minimum_points','minimum_inlier_fraction','maximum_tilt_rad','maximum_points'}
    if set(settings)!=fields:raise ValueError('Explicit complete world gauge settings required')
    prior=settings['gravity_camera_prior'];gravity=None
    if prior is not None:
        if set(prior)!={'direction','evidence'} or not isinstance(prior['evidence'],str) or not prior['evidence'].strip():raise ValueError('Gravity prior must state its source evidence')
        direction=np.asarray(prior['direction'],float)
        if direction.shape!=(3,) or not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction),1.):raise ValueError('Camera gravity prior must be a unit downward vector')
        gravity=camera['T_world_camera'][0,:3,:3]@direction
    if gravity is None and support_review is None:raise ValueError('No reviewed plane: explicit camera gravity prior required for automatic plane selection or airborne gauge')
    for key in fields-{'gravity_camera_prior'}:
        if type(settings[key]) not in (int,float) or not np.isfinite(settings[key]) or settings[key]<=0:raise ValueError('Positive finite world gauge setting required: '+key)
    for key in ('ransac_iterations','minimum_points','maximum_points'):
        if type(settings[key]) is not int:raise ValueError('World gauge point/iteration limits must be integers')
    if settings['minimum_points']<3 or not 0<settings['minimum_inlier_fraction']<=1 or not settings['maximum_tilt_rad']<np.pi/2:raise ValueError('Invalid plane consensus settings')
    width,height=image_size
    anchors=camera['anchor_frame_id']
    poses=camera['T_world_camera']
    points=[];frame_ids=[];sampling=[];fingerprints={str(camera_path):sha(camera_path)}
    dynamic_masks=[obj for obj in objects if not obj['static']]+list(hand_masks.values())

    def exclusions(frame):
        excluded=np.zeros((height,width),bool)
        for item in dynamic_masks:
            path=Path(item['mask_pattern'].format(frame=frame))
            mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape!=(height,width):
                raise ValueError('World gauge needs actual same-frame hand/object masks: '+str(path))
            fingerprints[str(path)]=sha(path)
            excluded|=mask>0
        return excluded

    review_frame=None
    if support_review is not None:
        review_frame=support_review['frame']
        polygon=np.asarray(support_review['polygon_uv'],dtype=float)
        if (type(review_frame) is not int or not 0<=review_frame<len(poses) or
                polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all()):
            raise ValueError('Reviewed RGB support needs a source frame and a finite polygon')
        roi=np.zeros((height,width),np.uint8)
        cv2.fillPoly(roi,[np.rint(polygon).astype(np.int32)],1)
        review_exclusions=exclusions(review_frame)
        roi[review_exclusions]=0
        review_pose=poses[review_frame]
        intrinsics=np.asarray(camera['K_per_anchor'],dtype=float)
        if intrinsics.shape!=(len(anchors),3,3) or not np.isfinite(intrinsics).all() or not len(anchors):
            raise ValueError('World gauge needs finite original-resolution intrinsics for the Pi3 anchors')
        # Pull the reviewed support region into every anchor through the common
        # Pi3 world. Interpolate only intrinsics if the review falls between anchors.
        K=np.array([np.interp(review_frame,anchors,column) for column in intrinsics.reshape(-1,9).T]).reshape(3,3)

    for a,frame_id in enumerate(anchors):
        frame_id=int(frame_id)
        L=camera['anchor_local_points'][a];h,w=L.shape[:2]
        valid=np.isfinite(L).all(-1)&(L[...,2]>0)&camera['anchor_static_mask'][a]
        excluded=review_exclusions if frame_id==review_frame else exclusions(frame_id)
        valid&=cv2.resize(excluded.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)==0
        total=int(valid.sum())
        if frame_id==review_frame:
            valid&=cv2.resize(roi,(w,h),interpolation=cv2.INTER_NEAREST)>0
        T=poses[frame_id];p=L[valid]@T[:3,:3].T+T[:3,3]
        if review_frame is not None and frame_id!=review_frame:
            camera_points=(p-review_pose[:3,3])@review_pose[:3,:3]
            projected=camera_points[camera_points[:,2]>0]@K.T
            p=p[camera_points[:,2]>0]
            uv=projected[:,:2]/projected[:,2,None]
            visible=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
            pixels=uv[visible].astype(int)
            p=p[visible][roi[pixels[:,1],pixels[:,0]]>0]
        points.append(p);frame_ids.append(np.full(len(p),frame_id,dtype=int))
        sampling.append(dict(frame=frame_id,static_visible_points=total,support_candidates=len(p)))
    p=np.concatenate(points) if points else np.empty((0,3));rng=np.random.default_rng(0)
    frame_ids=np.concatenate(frame_ids) if frame_ids else np.empty(0,dtype=int)
    if len(p)>settings['maximum_points']:
        sample=np.sort(rng.choice(len(p),settings['maximum_points'],replace=False))
        p,frame_ids=p[sample],frame_ids[sample]
    chosen=None;threshold=None
    if len(p)>=settings['minimum_points']:
        threshold=settings['distance_depth_fraction']*float(np.median(np.linalg.norm(p-camera['T_world_camera'][0,:3,3],axis=1)))
        toward=-gravity if gravity is not None else poses[review_frame,:3,3]-p.mean(0)
        def consensus(normal, example):
            if normal@toward<0:normal=-normal
            if gravity is not None and normal@(-gravity)<np.cos(settings['maximum_tilt_rad']):
                return None
            offset=-normal@example
            return np.abs(p@normal+offset)<=threshold,normal,offset

        seed=p[frame_ids==review_frame] if review_frame is not None else p
        if len(seed)>=3:
            center=seed.mean(0)
            _,singular,vectors=np.linalg.svd(seed-center,full_matrices=False)
            if singular[1]>np.finfo(float).eps:
                chosen=consensus(vectors[-1],center)
        for _ in range(settings['ransac_iterations']):
            a,b,c=p[rng.choice(len(p),3,replace=False)];normal=np.cross(b-a,c-a);norm=np.linalg.norm(normal)
            if norm<=np.finfo(float).eps:continue
            candidate=consensus(normal/norm,a)
            if candidate is not None and (chosen is None or candidate[0].sum()>chosen[0].sum()):
                chosen=candidate
    arrays={};report=dict(schema='video_only.world_gauge.v1',camera=binding(camera_path),sampling=sampling,
        fingerprints=fingerprints,settings=settings,source='explicit_camera_gravity_prior',support_observed=False,
        candidate_points=len(p),distance_threshold=threshold)
    if chosen is not None and chosen[0].sum()>=max(settings['minimum_points'],settings['minimum_inlier_fraction']*len(p)):
        inside=p[chosen[0]];center=inside.mean(0);_,singular,Vt=np.linalg.svd(inside-center,full_matrices=False);normal=Vt[-1]
        if normal@chosen[1]<0:normal=-normal
        offset=-normal@center;residual=np.abs(p@normal+offset);mask=residual<=threshold
        reliable=singular[1]>np.finfo(float).eps and mask.sum()>=max(settings['minimum_points'],settings['minimum_inlier_fraction']*len(p))
        reliable&=gravity is None or normal@(-gravity)>=np.cos(settings['maximum_tilt_rad'])
        if reliable:
            arrays['support_plane']=np.r_[normal,offset]
            if gravity is None:gravity=-normal
            frames,counts=np.unique(frame_ids[mask],return_counts=True)
            report.update(source='reviewed_rgb_multiframe_static_plane_ransac' if support_review else 'visible_static_background_plane_ransac',
                support_observed=True,plane=arrays['support_plane'].tolist(),inliers=int(mask.sum()),points=len(p),
                inlier_fraction=float(mask.mean()),residual_rmse=float(np.sqrt(np.mean(residual[mask]**2))),
                inliers_by_anchor=dict(zip(map(str,frames),map(int,counts))),
                distance_threshold=threshold,review=support_review,review_status='reviewed_region' if support_review else 'optional_review_pending')
    if gravity is None:
        report.update(status='insufficient_support_consensus',source=None,
                      best_inliers=0 if chosen is None else int(chosen[0].sum()))
        write(out/'WORLD_GAUGE.json',report)
        raise ValueError('Cross-anchor static support lacks reliable plane consensus and no explicit camera gravity prior is available')
    arrays['gravity_world']=gravity;report['gravity_world']=gravity.tolist()
    np.savez_compressed(out/'WORLD_GAUGE.npz',**arrays)
    report['arrays']=binding(out/'WORLD_GAUGE.npz');write(out/'WORLD_GAUGE.json',report)
    return str(out/'WORLD_GAUGE.npz')



def hand_job(deployment, video, output, detector, intrinsics, sides):
    root = Path(deployment['rgb_runtime']['egohand_root'])
    official = root/'vendor/IsaacCapture/src/python/isaaccapture_egopost'
    side = sides[0] if len(sides) == 1 else 'both'
    return model_job('egohand', [root/'env/bin/python', '-B',
        official/'inference/scripts/run_egohand_inference_pipeline.py', '--input', video,
        '--output_dir', output, '--bbox_detector_config', detector,
        '--intrinsics_json', intrinsics, '--egohand_ckpt', root/'assets/EgoHand-v1/egohand_s060000.ckpt',
        '--soma_hand_assets', root/'assets/SOMA-X', '--perspective_cropping', '--hand', side,
        '--dtype', 'bfloat16', '--batch_size', '4', '--no-postprocessing_smooth',
        '--no_save_videos', '--no_mesh'], official)


def mask_job(deployment, video, output, request):
    runtime = deployment['rgb_runtime']
    root = Path(runtime['object_root'])/'upstream/do-as-i-do/reconstruction'
    points = ';'.join(f'{x:g},{y:g}' for x, y in request['points_uv'])
    labels = ';'.join(str(x) for x in request['point_labels'])
    args = [runtime['sam_python'], '-B', root/'scripts/run_sam3_video.py', '--video', video,
        '--obj_id', request['entity'], '--frame_idx', request['frame'], '--output_dir', output,
        '--points', points, '--point_labels', labels]
    if runtime.get('sam_checkpoint'):
        args += ['--checkpoint', runtime['sam_checkpoint']]
    return model_job('sam3', args, root)


def mesh_job(deployment, image, masks):
    runtime = deployment['rgb_runtime']
    root = Path(runtime['object_root'])/'upstream/do-as-i-do/reconstruction'
    env_root = Path(runtime['sam3d_python']).parent.parent
    target = env_root/'targets/x86_64-linux'
    env = dict(CONDA_PREFIX=str(env_root), CUDA_HOME=str(env_root), CPATH=str(target/'include'),
        CPLUS_INCLUDE_PATH=str(target/'include'), LIBRARY_PATH=str(target/'lib'),
        LIDRA_SKIP_INIT='true',
        PATH=str(env_root/'bin')+os.pathsep+os.environ.get('PATH', ''),
        LD_LIBRARY_PATH=str(target/'lib')+os.pathsep+os.environ.get('LD_LIBRARY_PATH', ''))
    return model_job('sam3d', [runtime['sam3d_python'], '-B', Path(__file__).with_name('sam3d_texture.py'),
        root/'modules/sam-3d-objects/generate_mesh_sam3d.py', '--image_path', image,
        '--masks_dir', masks, '--config', runtime['sam3d_pipeline_config'],
        '--with_mesh_postprocess', 'True', '--with_texture_baking', 'True',
        '--use_vertex_color', 'False'], root, env)


def validate_request(request, video):
    if not isinstance(request, dict):
        raise ValueError('Extraction request must be an object')
    tool = request.get('tool')
    if not isinstance(tool, str) or tool not in TOOLS:
        raise ValueError('tool must be camera, hand, mask, mesh, or motion')
    if tool == 'motion':
        _repo_root = str(Path(__file__).resolve().parents[2])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
        import pass1  # noqa: F401
        from motion.producer import validate_request as validate_motion
        return validate_motion(request,video)
    fields = {'camera': {'tool'}, 'hand': {'tool', 'sides', 'camera_receipt'},
              'mask': {'tool', 'entity', 'frame', 'points_uv', 'point_labels', 'visible_extent'},
              'mesh': {'tool', 'mask_receipt', 'frame', 'entity'}}
    require_keys(request, fields[tool], 'extraction request')
    request = dict(request)
    if tool == 'hand':
        sides = request.setdefault('sides', ['left', 'right'])
        if (not isinstance(sides, list) or not sides or len(set(sides)) != len(sides)
                or not set(sides) <= {'left', 'right'}):
            raise ValueError('sides must select left, right, or both')
        if 'camera_receipt' not in request:
            raise ValueError('EgoHand requires a same-video camera_receipt for intrinsics')
    if tool == 'mask':
        entity = request.get('entity')
        if (not isinstance(entity, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', entity)
                or entity == 'robot'):
            raise ValueError('entity must be a safe entity ID')
        points, labels = request.get('points_uv'), request.get('point_labels')
        if (not isinstance(points, list) or not points or not isinstance(labels, list)
                or len(points) != len(labels) or any(type(x) is not int or x not in (0, 1) for x in labels)
                or 1 not in labels):
            raise ValueError('Same-frame points need binary labels and a positive prompt')
        width, height = video['image_size_wh']
        for point in points:
            if (not isinstance(point, list) or len(point) != 2
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in point)
                    or not 0 <= point[0] < width or not 0 <= point[1] < height):
                raise ValueError('Prompt point is outside the RGB frame')
        request.setdefault('visible_extent', 'unknown')
        if request['visible_extent'] not in ('complete', 'partial', 'unknown'):
            raise ValueError('visible_extent must be complete, partial, or unknown')
    if tool == 'mesh' and 'mask_receipt' not in request:
        raise ValueError('Mesh extraction requires a mask_receipt')
    if 'frame' in request and (type(request['frame']) is not int
            or not 0 <= request['frame'] < video['frame_count']):
        raise ValueError('Requested frame is outside the clip')
    if tool == 'mask' and 'frame' not in request:
        raise ValueError('Mask prompt requires an RGB frame')
    return request


def copy_intrinsics(camera, output):
    artifacts = camera['artifacts']
    for key, name in [('intrinsics', 'intrinsics.json'),
                      ('intrinsics_provenance', 'intrinsics.provenance.json')]:
        shutil.copyfile(checked(artifacts[key]), output/name)
    return output/'intrinsics.json'


def plan(deployment, request, video, output):
    tool = request['tool']
    if tool == 'motion':
        from motion.producer import plan_job
        return plan_job(deployment,request,video,output)
    if tool == 'camera':
        return camera_job(deployment, video['path'], output/'camera')
    if tool == 'hand':
        _, camera = input_receipt(request['camera_receipt'], 'camera', video['sha256'])
        intrinsics = copy_intrinsics(camera, output)
        validate_intrinsics(intrinsics, video)
        root = Path(deployment['rgb_runtime']['egohand_root'])
        detector = output/'DETECTOR.json'
        write(detector, dict(detector_backend='rtdetr', tracking=True,
            rtdetr_config=dict(weights=str(root/'assets/RT-DETR-Hand-Detector-v1/hand_detector.onnx'),
                               bbox_smoothing=False)))
        return hand_job(deployment, video['path'], output/'hand', detector, intrinsics, request['sides'])
    if tool == 'mask':
        return mask_job(deployment, video['path'], output/'segmentation', request)
    cached_mesh = None
    if 'entity' in request:
        from frontend.components import from_frontend

        entity = request['entity']
        if not isinstance(entity, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', entity) or entity == 'robot':
            raise ValueError('Mesh refresh requires a safe entity ID')
        receipt_path = checked(request['mask_receipt'])
        front = read(receipt_path)
        if front.get('status') != 'conversion_complete' or front.get('uses_egodex_labels') is not False:
            raise ValueError('Mesh refresh requires a completed RGB-only frontend receipt')
        cached = from_frontend(receipt_path, video['sha256'])['objects'].get(entity)
        if cached is None:
            raise ValueError('Mesh refresh entity is absent from the cached frontend')
        manifest = cached['mask']
        cached_mesh = cached.get('mesh')
    else:
        receipt_path, mask = input_receipt(request['mask_receipt'], 'mask', video['sha256'])
        manifest = read(checked(mask['artifacts']['mask_manifest']))
        if (manifest.get('schema') != 'video_only_mask_manifest_v1'
                or manifest.get('video_sha256') != video['sha256']
                or manifest.get('entity') != mask['parameters']['entity']
                or manifest.get('visible_extent') not in ('complete', 'partial', 'unknown')):
            raise ValueError('Mask manifest does not match its same-video receipt')
    frame = request.setdefault('frame', manifest['prompt_frame'])
    ids = [x['frame'] for x in manifest['frames']]
    if (type(frame) is not int or not 0 <= frame < video['frame_count']
            or len(ids) != len(set(ids))
            or any(type(i) is not int or not 0 <= i < video['frame_count'] for i in ids)):
        raise ValueError('Invalid frame map in mask manifest')
    direct_prompt = dict(frame=manifest['prompt_frame'], visible_extent=manifest['visible_extent'])
    extent = direct_prompt['visible_extent'] if frame == direct_prompt['frame'] else 'unknown'
    require_mesh_anchor_coverage(manifest['entity'], direct_prompt, dict(frame=frame, visible_extent=extent),
                                 cached_mesh=cached_mesh)
    matching = [x for x in manifest['frames'] if x['frame'] == frame]
    if len(matching) != 1:
        raise ValueError('Mask manifest does not identify the selected frame')
    selected = matching[0]
    # Validate the whole tracked mask set before consuming one frame.
    for item in manifest['frames']:
        checked({k: item[k] for k in ('path', 'sha256')})
    entity = manifest['entity']
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', entity) or entity == 'robot':
        raise ValueError('Unsafe entity ID in mask receipt')
    masks = output/'masks'/f'frame_{frame:06d}_masks'
    masks.mkdir(parents=True)
    import cv2

    mask_pixels = cv2.imread(selected['path'], cv2.IMREAD_GRAYSCALE)
    if mask_pixels is None or not cv2.countNonZero(mask_pixels):
        raise ValueError('Selected mesh frame has no observed mask pixels')
    shutil.copyfile(selected['path'], masks/(entity+'.png'))
    image = output/'prompt_image.png'
    source_frame(video['path'], frame, image)
    request.update(entity=entity, visible_extent=extent, mask_receipt=binding(receipt_path))
    return mesh_job(deployment, image, masks)


def validate_intrinsics(path, video):
    import numpy as np
    intrinsics = read(path)
    provenance = read(path.with_suffix('.provenance.json'))
    matrix = np.asarray(intrinsics['camera_matrix']['matrix_3x3'], dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or [intrinsics['image_width'], intrinsics['image_height']] != video['image_size_wh']
            or provenance.get('video_sha256') != video['sha256']
            or provenance.get('provenance') != 'rgb_estimated'
            or provenance.get('uses_egodex_calibration') is not False):
        raise ValueError('Camera intrinsics are not bound to this RGB clip')


def collect_camera(output, video):
    import numpy as np
    root = output/'camera'
    validate_intrinsics(root/'intrinsics.json', video)
    with np.load(root/'camera_relative.npz', allow_pickle=False) as data:
        count = video['frame_count']
        if (data['T_world_camera'].shape != (count, 4, 4)
                or data['source_frame_id'].tolist() != list(range(count))
                or not np.isfinite(data['T_world_camera']).all()):
            raise ValueError('Pi3 camera timeline is incomplete')
    metadata = read(root/'camera_relative.json')
    if metadata.get('video_sha256') != video['sha256']:
        raise ValueError('Pi3 metadata/video mismatch')
    return {key: binding(root/name) for key, name in dict(camera='camera_relative.npz',
        camera_metadata='camera_relative.json', intrinsics='intrinsics.json',
        intrinsics_provenance='intrinsics.provenance.json').items()}


def collect_hand(output, video, request, deployment):
    # Use the same normalization as the full RGB worker, for every selected side.
    sys.path.insert(0, deployment['frontend_code'])
    from rgb_frontend.worker import timeline_and_frames
    timeline_and_frames(video['path'], output/'source_frames', set())
    timeline = output/'source_frames/timeline.npz'
    artifacts = dict(timeline=binding(timeline), intrinsics=binding(output/'intrinsics.json'),
                     intrinsics_provenance=binding(output/'intrinsics.provenance.json'),
                     detector=binding(output/'DETECTOR.json'))
    hands = {}
    for side in request['sides']:
        raw = output/'hand'/Path(video['path']).stem/(side+'_results.npz')
        normalized = output/(side+'_CAMERA_REFERENCE.npz')
        hands[side] = export_hand(raw, timeline, normalized)
        artifacts[side+'_camera_reference'] = binding(normalized)
        artifacts[side+'_native_results'] = binding(raw)
        boxes = list((output/'hand').rglob('*_'+side+'_bbox.json'))
        if len(boxes) == 1:
            artifacts['detector_boxes_'+side] = binding(boxes[0])
    hand_plan = output/'HAND_PLAN.json'
    write(hand_plan, dict(video=video['path'], video_sha256=video['sha256'], uses_egodex_labels=False,
        hands=hands, intrinsics=artifacts['intrinsics'], camera_receipt=request['camera_receipt'],
        missing_frames='NaN; no interpolation', metric_scale_verified=False))
    artifacts['hand_plan'] = binding(hand_plan)
    return artifacts


def collect_mask(output, video, request):
    import cv2
    import numpy as np
    entity = request['entity']
    root = output/'segmentation/masks'
    files = sorted(root.glob('frame_*_masks/'+entity+'.png'))
    frames = []
    for path in files:
        frame = int(path.parent.name.removeprefix('frame_').removesuffix('_masks'))
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if (mask is None or list(mask.shape[::-1]) != video['image_size_wh']
                or not 0 <= frame < video['frame_count']):
            raise ValueError('Tracked mask does not match its RGB frame')
        frames.append(dict(frame=frame, **binding(path), width=mask.shape[1], height=mask.shape[0],
                           nonzero_pixels=int(np.count_nonzero(mask))))
    if (not frames or len({x['frame'] for x in frames}) != len(frames)
            or request['frame'] not in {x['frame'] for x in frames}):
        raise ValueError('SAM did not produce a unique prompt-frame mask')
    selected = next(x for x in frames if x['frame'] == request['frame'])
    mask = cv2.imread(selected['path'], cv2.IMREAD_GRAYSCALE) > 0
    # Use the same pixel rounding convention as the existing mask worker.
    points = np.round(request['points_uv']).astype(int)
    if np.any(points[:, 0] >= mask.shape[1]) or np.any(points[:, 1] >= mask.shape[0]):
        raise ValueError('Rounded prompt point is outside the mask')
    hits = mask[points[:, 1], points[:, 0]]
    if not np.array_equal(hits, np.asarray(request['point_labels'], dtype=bool)):
        raise ValueError('SAM prompt mask disagrees with the submitted visible points')
    image = output/'prompt_image.png'
    source_frame(video['path'], request['frame'], image)
    evidence = output/'PROMPT_EVIDENCE.json'
    write(evidence, dict(video_sha256=video['sha256'], entity=entity, frame=request['frame'],
        points_uv=request['points_uv'], point_labels=request['point_labels'], all_prompts_agree=True,
        visible_extent=request['visible_extent'], visible_pixels_only=True, amodal_shape_observed=False))
    manifest = output/'MASK_MANIFEST.json'
    write(manifest, dict(schema='video_only_mask_manifest_v1', entity=entity,
        video_sha256=video['sha256'], prompt_frame=request['frame'],
        visible_extent=request['visible_extent'], visibility_frame=request['frame'],
        tracked_frame_count=len(frames), tracking_complete=len(frames) == video['frame_count'], frames=frames))
    return dict(prompt_evidence=binding(evidence), prompt_image=binding(image),
                prompt_mask={k: selected[k] for k in ('path', 'sha256')}, mask_manifest=binding(manifest))


def collect_mesh(output, request):
    root = output/'masks'/f"frame_{request['frame']:06d}_masks"
    entity = request['entity']
    layout = root/'layout.json'
    mesh = root/entity/(entity+'.obj')
    description = read(layout)
    if not isinstance(description, (dict, list)) or not mesh.is_file() or mesh.stat().st_size == 0:
        raise ValueError('SAM3D did not produce a mesh and layout')
    # OBJ must contain actual finite vertices and at least one face.
    vertices = faces = 0
    with mesh.open() as stream:
        for line in stream:
            if line.startswith('v '):
                xyz = [float(x) for x in line.split()[1:4]]
                if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
                    raise ValueError('Invalid mesh vertex')
                vertices += 1
            elif line.startswith('f '):
                faces += 1
    if vertices < 3 or faces == 0:
        raise ValueError('Mesh has no usable geometry')
    from joint_rgb.appearance import appearance_dependencies

    appearance = {f'appearance:{name}': binding(path) for name, path in appearance_dependencies(mesh).items()}
    return dict(mesh=binding(mesh), layout=binding(layout),
                prompt_image=binding(output/'prompt_image.png'),
                mask_receipt=request['mask_receipt'], **appearance)


def run_job(job, output, lease=None):
    log = output/'model.log'
    env = dict(os.environ, PYOPENGL_PLATFORM='egl', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONDONTWRITEBYTECODE='1')
    env.update(job['env'])
    from compute_resources import environment
    env.update(environment(lease))
    options={} if lease is None else dict(pass_fds=(lease['fd'],))
    if job['cwd']:
        env['PYTHONPATH'] = job['cwd']+os.pathsep+env.get('PYTHONPATH', '')
    with log.open('x') as stream:
        if 'timeout_s' not in job:
            result = subprocess.run(job['argv'], cwd=job['cwd'], env=env,
                                    stdout=stream, stderr=subprocess.STDOUT,**options)
        else:
            result = subprocess.Popen(job['argv'],cwd=job['cwd'],env=env,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,**options)
            def interrupted(signum,frame):raise SystemExit('Motion worker interrupted')
            previous=signal.signal(signal.SIGTERM,interrupted)
            try:
                result.wait(timeout=job['timeout_s'])
            finally:
                if result.poll() is None:
                    os.killpg(result.pid,signal.SIGTERM)
                    try:result.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(result.pid,signal.SIGKILL);result.wait()
                signal.signal(signal.SIGTERM,previous)
    execution = dict(job, returncode=result.returncode, log=binding(log))
    script = Path(job['argv'][2])
    if script.is_file():
        execution['script'] = binding(script)
    return execution


def extract(video, deployment, request_path, output, plan_only=False):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = dict(schema=SCHEMA, status='running', tool=None, started_unix=time.time(), artifacts={})
    write(output/'RESULT.json', result)
    try:
        result.update(request=binding(request_path), deployment=binding(deployment))
        submitted = read(request_path)
        if isinstance(submitted, dict) and isinstance(submitted.get('tool'), str):
            result['tool'] = submitted['tool']
        video = inspect_video(Path(video).resolve())
        result.update(video=video, video_sha256=video['sha256'])
        request = validate_request(submitted, video)
        result.update(tool=request['tool'], parameters=request,
                      uses_egodex_labels=False, metric_scale_verified=False)
        from compute_resources import configure
        deployed=read(deployment);configure(deployed,output)
        job = plan(deployed, request, video, output)
        write(output/'COMMAND_PLAN.json', job)
        result['command_plan'] = binding(output/'COMMAND_PLAN.json')
        if plan_only:
            result.update(status='planned', command_plan=binding(output/'COMMAND_PLAN.json'))
        else:
            result['execution'] = dict(job, log_path=str(output/'model.log'))
            write(output/'RESULT.json', result)
            from compute_resources import phase
            # MoSE3 acquires inside its worker after decoding/loading CPU weights.
            kind='phases' if request['tool']=='motion' else ('camera' if request['tool']=='camera' else 'perception')
            with phase(kind,output/'GPU_LEASE.json') as lease:
                execution = run_job(job, output, lease)
            result['execution'] = execution
            if execution['returncode']:
                raise RuntimeError(f"{job['name']} exited {execution['returncode']}; see {execution['log']['path']}")
            tool = request['tool']
            if tool == 'camera':
                artifacts = collect_camera(output, video)
            elif tool == 'hand':
                artifacts = collect_hand(output, video, request, read(deployment))
            elif tool == 'mask':
                artifacts = collect_mask(output, video, request)
            elif tool == 'motion':
                from motion.producer import collect
                artifacts = collect(output,video)
            else:
                artifacts = collect_mesh(output, request)
            result.update(status='complete', parameters=request, artifacts=artifacts)
            if tool == 'mesh':
                result.update(mesh_layout_convention='sam3d_exported_obj_yup_v1',
                    mesh_semantics='learned amodal hypothesis; hidden surfaces unobserved')
    except BaseException as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        result['finished_unix'] = time.time()
        write(output/'RESULT.json', result)
    return result


_DEFAULT_EXTRACT = extract


def extract_motion_batch(video, deployment, requests_and_outputs, batch_dir):
    """Run multiple same-video MoSE3 motion windows in one persistent worker process."""
    if not requests_and_outputs:
        return []
    batch_dir = Path(batch_dir).resolve()
    batch_dir.mkdir(parents=True, exist_ok=False)
    started = time.time()
    records = []
    try:
        from compute_resources import configure, phase
        from motion.producer import collect, plan_batch_job

        deployed = read(deployment)
        configure(deployed, batch_dir)
        deployment_binding = binding(deployment)
        video_info = inspect_video(Path(video).resolve())
        for request_path, output in requests_and_outputs:
            output = Path(output).resolve()
            output.mkdir(parents=True, exist_ok=False)
            result = dict(schema=SCHEMA, status='running', tool='motion', started_unix=started, artifacts={})
            write(output/'RESULT.json', result)
            record = dict(request_path=Path(request_path).resolve(), output=output, result=result, request=None)
            records.append(record)
            result.update(request=binding(record['request_path']), deployment=deployment_binding,
                          video=video_info, video_sha256=video_info['sha256'],
                          uses_egodex_labels=False, metric_scale_verified=False)
            submitted = read(record['request_path'])
            request = validate_request(submitted, video_info)
            if request['tool'] != 'motion':
                raise ValueError('extract_motion_batch only supports motion requests')
            record['request'] = request
            result['parameters'] = request
        batch_job = plan_batch_job(
            deployed,
            [(r['request'], r['output']) for r in records],
            video_info,
            batch_dir/'MOTION_BATCH.json',
        )
        write(batch_dir/'COMMAND_PLAN.json', batch_job)
        for record in records:
            write(record['output']/'COMMAND_PLAN.json', batch_job)
            record['result']['command_plan'] = binding(record['output']/'COMMAND_PLAN.json')
            record['result']['execution'] = dict(batch_job, log_path=str(batch_dir/'model.log'))
            write(record['output']/'RESULT.json', record['result'])
        with phase('phases', batch_dir/'GPU_LEASE.json') as lease:
            execution = run_job(batch_job, batch_dir, lease)
        for record in records:
            record['result']['execution'] = execution
        if execution['returncode']:
            raise RuntimeError(f"{batch_job['name']} exited {execution['returncode']}; see {execution['log']['path']}")
        for record in records:
            artifacts = collect(record['output'], video_info)
            record['result'].update(status='complete', parameters=record['request'], artifacts=artifacts)
    except BaseException as exc:
        for record in records:
            if record['result'].get('status') != 'complete':
                record['result'].update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        finished = time.time()
        for record in records:
            record['result']['finished_unix'] = finished
            write(record['output']/'RESULT.json', record['result'])
    return [record['result'] for record in records]


def main():
    if '--camera-worker' in sys.argv:
        parser=argparse.ArgumentParser();parser.add_argument('--camera-worker',action='store_true')
        for key in ('video','output','camera-config-json','anchor-frames-json'):parser.add_argument('--'+key,required=True)
        args=parser.parse_args();run_windowed_camera(args.video,args.output,json.loads(args.camera_config_json),json.loads(args.anchor_frames_json));return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video', 'deployment', 'request', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    result = extract(args.video, args.deployment, args.request, args.output, args.plan_only)
    print(json.dumps(dict(status=result['status'], tool=result['tool'], result=str(args.output.resolve()/'RESULT.json'))))


if __name__ == '__main__':
    main()
