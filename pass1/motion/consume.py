"""Dense initialization and retained SE(3)/material-point constraints for joint fitting."""
import heapq
import json
from pathlib import Path

import numpy as np

from .contracts import arrays,binding,checked,fields,positive,read,require,validate_prior_arrays,write
from .geometry import absolute_seed,fill_poses


def interpolation_policy(value):
    fields(value,{'confidence_decay_s','max_constraint_points_per_frame'},
                 {'confidence_decay_s','max_constraint_points_per_frame'})
    positive(value['confidence_decay_s'],'confidence_decay_s')
    positive(value['max_constraint_points_per_frame'],'max_constraint_points_per_frame',integer=True)
    return value


def baseline_poses(values,times,layout_source_frame,frames):
    """Only a complete layout-frame orientation is an absolute orientation anchor."""
    from scipy.spatial.transform import Rotation, Slerp
    from joint_rgb.geometry import pose
    values=np.asarray(values,float);complete=np.isfinite(values).all(1)
    require(values.shape==(len(times),6) and layout_source_frame in frames,'Missing exact mesh layout anchor')
    anchor=frames.index(layout_source_frame)
    require(complete[anchor],'Mesh layout frame needs a finite pose anchor')
    rotations=np.flatnonzero(np.isfinite(values[:,:3]).all(1));translations=np.flatnonzero(np.isfinite(values[:,3:]).all(1))
    require(len(rotations)>0 and len(translations)>0,'Object has no geometric seed anchor')
    result=np.repeat(np.eye(4)[None],len(times),axis=0)
    if len(rotations)==1:result[:,:3,:3]=Rotation.from_rotvec(values[rotations[0],:3]).as_matrix()
    else:result[:,:3,:3]=Slerp(times[rotations],Rotation.from_rotvec(values[rotations,:3]))(np.clip(times,times[rotations[0]],times[rotations[-1]])).as_matrix()
    for axis in range(3):result[:,axis,3]=np.interp(times,times[translations],values[translations,axis+3])
    # This is an initial guess only. A held endpoint orientation is never a motion observation.
    complete_poses=np.repeat(np.eye(4)[None],len(times),axis=0)
    for i in np.flatnonzero(complete):complete_poses[i]=pose(values[i])
    _,span,outside=fill_poses(complete_poses,complete,times)
    return result,complete,span,outside



def connected_pose_frames(windows):
    """Choose the source frames in the largest measured relative-pose component."""
    neighbors={}
    for window in windows:
        query=int(window['query_source_frame_id'])
        measured=window['fit_valid']&(window['pose_confidence']>0)
        for frame in window['source_frame_id'][measured]:
            frame=int(frame)
            if frame!=query:
                neighbors.setdefault(query,set()).add(frame)
                neighbors.setdefault(frame,set()).add(query)
    best=[]
    pending=set(neighbors)
    while pending:
        start=min(pending)
        connected={start}
        stack=[start]
        while stack:
            frame=stack.pop()
            new=neighbors[frame]-connected
            connected.update(new)
            stack.extend(new)
        if len(connected)>len(best):
            best=sorted(connected)
        pending.difference_update(connected)
    return best


def dense_seeds(numeric,objects,alpha,prior,selection,policy,output):
    from joint_rgb.geometry import pose_vector
    frames=numeric['frame_id'].tolist();times=np.asarray(numeric['time_s'],float)
    index={frame:i for i,frame in enumerate(frames)};rows=[];used=0
    columns={key:[] for key in ('object','query','time','D_U','pose_weight',
        'point_object','point_query','point_time','point_query_U','point_target_U','point_weight')}
    for k,obj in enumerate(objects):
        initial,layout_valid,span,outside=baseline_poses(numeric[f'initial_pose_{k}'],times,obj['layout_source_frame'],frames)
        windows=[] if prior is None or obj['id'] not in selection['entities'] else prior['entities'][obj['id']]['windows']
        graph={};supported=np.zeros(len(frames),bool);confidence=np.zeros(len(frames));observed=np.zeros(len(frames),bool)
        for window in windows:
            value=validate_prior_arrays(arrays(window['arrays']));ids=value['source_frame_id'].tolist()
            require(all(frame in index for frame in ids),'Motion and registration must share complete original frames')
            ii=np.asarray([index[frame] for frame in ids]);q=index[int(value['query_source_frame_id'])]
            require(np.allclose(times[ii],value['pts_s'],rtol=0,atol=1e-6),'Motion and registration PTS differ')
            query=ids.index(int(value['query_source_frame_id']))
            for row,i in enumerate(ii):
                if value['fit_valid'][row] and value['pose_confidence'][row]>0 and i!=q:
                    delta=value['D_U_from_query'][row];weight=float(value['pose_confidence'][row])
                    graph.setdefault(q,[]).append((int(i),delta,weight))
                    graph.setdefault(int(i),[]).append((q,np.linalg.inv(delta),weight))
                    columns['object'].append(k);columns['query'].append(q);columns['time'].append(int(i))
                    columns['D_U'].append(delta);columns['pose_weight'].append(weight)
                    observed[i]=True;observed[q]=True
                    supported[i] |= bool(value['supported'][row]);supported[q] |= bool(value['supported'][query])
                keep=np.flatnonzero(value['track_valid'][row]&value['track_valid'][query]
                                    &(value['track_confidence'][row]>0))
                if i==q or not len(keep):continue
                # Keep all tracked points in the prior archive; fitting has an explicit point budget.
                if len(keep)>policy['max_constraint_points_per_frame']:
                    order=np.argsort(-value['track_confidence'][row,keep],kind='stable')
                    keep=keep[order[:policy['max_constraint_points_per_frame']]]
                n=len(keep)
                columns['point_object'].extend([k]*n);columns['point_query'].extend([q]*n);columns['point_time'].extend([int(i)]*n)
                columns['point_query_U'].extend(value['tracks_U'][query,keep]);columns['point_target_U'].extend(value['tracks_U'][row,keep])
                columns['point_weight'].extend(value['track_confidence'][row,keep])
        poses=initial.copy();reached=np.zeros(len(frames),bool);strength=np.full(len(frames),-1.)
        def propagate(root,quality):
            strength[root]=quality;queue=[(-quality,int(root))]
            while queue:
                negative,current=heapq.heappop(queue);score=-negative
                if score<strength[current]:continue
                reached[current]=True
                for target,delta,weight in graph.get(current,[]):
                    proposed=min(score,weight)
                    if proposed<=strength[target]:continue
                    poses[target]=absolute_seed(delta,poses[current],alpha)
                    strength[target]=proposed;heapq.heappush(queue,(-proposed,target))
        if not obj['static']:
            for root in np.flatnonzero(layout_valid):
                poses[root]=initial[root];propagate(int(root),1.)
            # A disconnected motion segment keeps its relative motion, but lacks an absolute
            # orientation witness. Its initialization confidence stays zero.
            for root in sorted(graph):
                if not reached[root]:propagate(root,0.)
            anchors=reached&observed
            if anchors.any():
                # Preserve the independently bound layout frame even when the model missed it.
                anchors |= layout_valid
                poses,span,outside=fill_poses(poses,anchors,times)
                confidence=np.maximum(strength,0.)
                anchor_ids=np.flatnonzero(anchors)
                confidence=np.interp(times,times[anchor_ids],confidence[anchor_ids])*np.exp(-span/policy['confidence_decay_s'])
                confidence[outside]=0
                supported &= reached
            else:
                poses=initial;confidence[:]=0;supported[:]=False
        else:
            anchor=frames.index(obj['layout_source_frame']);poses[:]=initial[anchor];supported[:]=False
        numeric[f'initial_pose_{k}']=np.asarray([pose_vector(value) for value in poses])
        numeric[f'motion_confidence_{k}']=confidence
        numeric[f'motion_supported_{k}']=supported
        numeric[f'motion_interpolated_{k}']=~observed
        numeric[f'motion_interpolation_span_s_{k}']=span
        used+=int(observed.sum())
        for i,frame in enumerate(frames):rows.append(dict(entity_id=obj['id'],source_frame_id=frame,
            pts_s=float(times[i]),status='motion_prediction' if observed[i] else ('endpoint_initialization' if outside[i] else 'interpolated_initialization'),
            supported=bool(supported[i]),confidence=float(confidence[i]),interpolation_span_s=float(span[i])))
    for key,values in columns.items():
        if key in ('D_U',):value=np.asarray(values,dtype=float).reshape(-1,4,4)
        elif key in ('point_query_U','point_target_U'):value=np.asarray(values,dtype=float).reshape(-1,3)
        elif key in ('pose_weight','point_weight'):value=np.asarray(values,dtype=float)
        else:value=np.asarray(values,dtype=np.int64)
        numeric['motion_'+key]=value
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    details=output/'motion_frames.jsonl';details.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    constraints=output/'MOTION_CONSTRAINTS.npz'
    np.savez_compressed(constraints,**{key:value for key,value in numeric.items() if key.startswith('motion_')})
    report=dict(schema='trajectory.motion_usage.v2',mode='constraints',motion_used_frames=used,
        prior=None if selection is None else selection['prior_receipt'],selected_entities=[] if selection is None else selection['entities'],
        frame_details=binding(details),constraints=binding(constraints),interpolation_policy=policy,
        original_object_scales_preserved=True,observation_masks_preserved=True,optimizer_objective_changed=True,
        physics_validated=False,confidence_semantics='engineering weights from model visibility, residual and interpolation span; not calibrated probabilities')
    write(output/'MOTION_USAGE.json',report)
    return binding(output/'MOTION_USAGE.json')


def consume(config,numeric,objects,alpha,output,fingerprints):
    policy=interpolation_policy(config['motion_interpolation']);prior=selection=None
    if config.get('motion'):
        from .dependencies import validate_selection
        bundle=read(checked(config['motion']));selection=bundle['selection']
        require(selection['interpolation']==policy,'Motion interpolation policy changed after selection')
        prior=validate_selection(selection,bundle['components'],bundle['video_sha256'])
        require(binding(config['camera'])['sha256']==prior['dependencies']['camera']['camera']['sha256']
                and binding(config['intrinsics'])['sha256']==prior['dependencies']['camera']['intrinsics']['sha256'],
                'prior_stale: staged camera changed')
        definitions={obj['id']:obj for obj in config['objects']}
        for name in selection['entities']:
            require(name in definitions,'prior_stale: selected entity not registered')
            for row in prior['dependencies']['masks'][name]['frames']:
                target=Path(definitions[name]['mask_pattern'].format(frame=row['frame']))
                require(binding(target)['sha256']==row['sha256'],'prior_stale: staged mask changed')
        fingerprints[str(checked(config['motion']))]=config['motion']['sha256']
    report=dense_seeds(numeric,objects,alpha,prior,selection,policy,output)
    fingerprints[report['path']]=report['sha256']
    return report
