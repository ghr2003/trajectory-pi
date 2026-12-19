"""Motion-adaptive source sampling with bounded, overlapping inference windows."""
import numpy as np

from .contracts import checked, fields, positive, require


def validate_policy(value):
    names={'method','flow_size_wh','motion_quantile','max_displacement_px','max_nontranslation_px',
           'max_interval_s','activity_interval_s','activity_modes','window_frames','overlap_frames','farneback'}
    fields(value,names,names)
    require(value['method']=='adaptive_flow','Motion sampling requires adaptive_flow')
    size=value['flow_size_wh']
    require(isinstance(size,list) and len(size)==2 and all(type(x) is int and x>1 for x in size),'Invalid flow raster size')
    require(0<value['motion_quantile']<1,'Flow quantile must lie in (0,1)')
    for key in ('max_displacement_px','max_nontranslation_px','max_interval_s','activity_interval_s'):
        positive(value[key],key)
    for key in ('window_frames','overlap_frames'):positive(value[key],key,integer=True)
    require(2<=value['overlap_frames']<value['window_frames']-2,'Windows need overlap and room for a camera anchor')
    require(isinstance(value['activity_modes'],list) and set(value['activity_modes'])<=
            {'acquire','maintain','release'},'Unsupported source activity mode')
    f=value['farneback'];keys={'pyr_scale','levels','winsize','iterations','poly_n','poly_sigma','flags'}
    fields(f,keys,keys)
    require(0<f['pyr_scale']<1 and f['poly_n'] in (5,7) and type(f['flags']) is int,'Invalid Farneback parameters')
    for key in ('levels','winsize','iterations'):positive(f[key],key,integer=True)
    positive(f['poly_sigma'],'poly_sigma')
    return value


def select_frames(video, pts, masks, phases, policy, mandatory):
    """Measure every original-frame interval before selecting MoSE3 observations."""
    import cv2
    validate_policy(policy)
    pts=np.asarray(pts,float)
    require(pts.ndim==1 and len(pts)>=2 and np.isfinite(pts).all() and np.all(np.diff(pts)>0),'Invalid sampling PTS')
    maps={name:{row['frame']:row for row in value['frames']} for name,value in masks.items()}
    areas={name:np.zeros(len(pts),dtype=np.int64) for name in masks}
    size=tuple(policy['flow_size_wh']);f=policy['farneback'];q=policy['motion_quantile']
    activity=np.zeros(len(pts),bool)
    for phase in phases:
        if phase['mode'] in policy['activity_modes']:
            lo,hi=phase['source_frames'];activity[lo:hi+1]=True
    cap=cv2.VideoCapture(str(video));previous=None;previous_roi=None;rows=[];selected={0,len(pts)-1,*mandatory}
    require(all(type(i) in (int,np.int64) and 0<=i<len(pts) for i in selected),'Sampling anchor outside source')
    last=0;travel=0.;rotation=0.;index=0
    try:
        while True:
            ok,pixels=cap.read()
            if not ok:break
            require(index<len(pts),'Decoded video is longer than bound PTS')
            gray=cv2.resize(cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY),size,interpolation=cv2.INTER_AREA)
            roi=np.zeros(gray.shape,bool)
            for name,by_frame in maps.items():
                row=by_frame.get(index)
                if row is None:continue
                mask=cv2.imread(str(checked(row)),cv2.IMREAD_GRAYSCALE)
                require(mask is not None and mask.shape==pixels.shape[:2],'Sampling mask pixel geometry changed')
                areas[name][index]=int(np.count_nonzero(mask))
                roi |= cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)>0
            if previous is not None:
                flow=cv2.calcOpticalFlowFarneback(previous,gray,None,**f)
                foreground=roi|previous_roi
                background=flow[~foreground]
                camera=np.median(background,axis=0) if len(background) else np.median(flow.reshape(-1,2),axis=0)
                vectors=flow[foreground] if foreground.any() else flow.reshape(-1,2)
                displacement=float(np.quantile(np.linalg.norm(vectors-camera,axis=1),q))
                nontranslation=float(np.quantile(np.linalg.norm(vectors-np.median(vectors,axis=0),axis=1),q))
                travel+=displacement;rotation+=nontranslation
                interval=policy['activity_interval_s'] if activity[index] else policy['max_interval_s']
                fast=displacement>=policy['max_displacement_px'] or nontranslation>=policy['max_nontranslation_px']
                if fast:
                    selected.update((index-1,index));last=index;travel=rotation=0.
                elif travel>=policy['max_displacement_px'] or rotation>=policy['max_nontranslation_px'] or pts[index]-pts[last]>=interval or index in selected:
                    selected.add(index);last=index;travel=rotation=0.
                rows.append(dict(source_frame_id=index,pts_s=float(pts[index]),displacement_px=displacement,
                                 nontranslation_px=nontranslation,activity=bool(activity[index]),fast=fast))
            previous,previous_roi=gray,roi;index+=1
    finally:
        cap.release()
    require(index==len(pts),'Decoded video and bound PTS differ')
    return sorted(selected),areas,rows


def windows(selected, areas, camera_anchors, policy):
    """Each instance/window has a visible query and a depth anchor; no clip truncation."""
    validate_policy(policy)
    anchors=np.asarray(camera_anchors,dtype=int)
    require(anchors.ndim==1 and len(anchors)>0,'Motion needs explicit camera depth anchors')
    width=policy['window_frames']-1;stride=width-policy['overlap_frames'];result=[];missing=[]
    start=0
    while start<len(selected)-1:
        core=selected[start:start+width]
        anchor=int(anchors[np.argmin(np.abs(anchors-(core[0]+core[-1])/2))])
        ids=sorted(set([*core,anchor]))
        for entity,counts in areas.items():
            available=[i for i in ids if counts[i]>0]
            if not available:
                missing.append(dict(entity_id=entity,source_frame_ids=ids,reason='no_visible_query'))
                continue
            query=max(available,key=lambda i:(int(counts[i]),-abs(i-(core[0]+core[-1])/2)))
            result.append(dict(entity_id=entity,source_frame_ids=ids,query_source_frame_id=query,
                               alignment_source_frame_id=anchor))
        if start+width>=len(selected):break
        start+=stride
    return result,missing
