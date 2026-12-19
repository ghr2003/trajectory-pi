"""Explicit RGB artifacts only; no source HDF, benchmark labels or fitted GT."""
import json
from pathlib import Path
import cv2
import numpy as np
from .appearance import appearance_dependencies
from .geometry import inertia_rotations,plane_to_world,project,pose_vector,sample_colored_obj
from .io import sha,load_npz
from .layout import layout_rotation_seed
from .visual_prepare import contact_evidence,original_rgb,photo_grid_size,photo_ownership


def contour_observation(mask,count=64):
    """Keep visible outer boundaries and holes without joining across occlusions.

    The nominal sample count covers the whole mask. If there are more visible
    components than samples, give each component one point and distribute the
    nominal count along their perimeters. The full contours remain available.
    Their centroid is only an initialization hint, not an observed object center.
    """
    if type(count) is not int or count < 1:
        raise ValueError('contour_samples must be a positive integer')
    contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    pieces=[p.reshape(-1,2) for p in contours if len(p)]
    pieces.sort(key=lambda p:tuple(p.min(0)) + tuple(p.max(0)))
    if not pieces:return None
    boundary=np.concatenate(pieces)
    if len(boundary)<8:return None  # Preserve the existing whole-mask visibility floor.
    if len(pieces)>count:
        count+=len(pieces)
    lengths=np.array([max(float(cv2.arcLength(p.reshape(-1,1,2),True)),1.) for p in pieces])
    quota=(count-len(pieces))*lengths/lengths.sum()
    extra=np.floor(quota).astype(int)
    remainder=count-len(pieces)-int(extra.sum())
    extra[np.argsort(-(quota-extra),kind='stable')[:remainder]]+=1
    samples=[p[np.linspace(0,len(p)-1,int(n)+1).astype(int)] for p,n in zip(pieces,extra)]
    return dict(points=np.concatenate(samples).astype(float), boundary=boundary,
                component_offsets=np.r_[0,np.cumsum([len(p) for p in pieces])],
                sample_component_offsets=np.r_[0,np.cumsum(extra+1)],
                center_uv=boundary.mean(0),box_uv=np.ptp(boundary,axis=0))


def contour(mask,count=64):
    observation=contour_observation(mask,count)
    return None if observation is None else observation['points']


def project_support_polygon_to_plane(polygon_uv, plane, camera_pose, K):
    """Unproject a reviewed 2D RGB support polygon onto the unscaled support plane.

    Returns canonical 2D plane coordinates (`plane_to_world(n, d)[:2, :3]`) in the
    same unscaled world-gauge units as `plane[3]`, so multiplying by `alpha` yields
    metric world XY coordinates. Returns None if any ray fails to intersect the plane
    strictly in front of the camera or if the projected polygon is degenerate.
    """
    poly_uv = np.asarray(polygon_uv, dtype=float)
    plane_arr = np.asarray(plane, dtype=float)
    pose_arr = np.asarray(camera_pose, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    if (poly_uv.ndim != 2 or poly_uv.shape[1] != 2 or len(poly_uv) < 3
            or not np.isfinite(poly_uv).all()):
        return None
    if plane_arr.shape != (4,) or not np.isfinite(plane_arr).all():
        return None
    pnorm = float(np.linalg.norm(plane_arr[:3]))
    if pnorm <= 1e-12:
        return None
    if (pose_arr.shape != (4, 4) or not np.isfinite(pose_arr).all()
            or K_arr.shape != (3, 3) or not np.isfinite(K_arr).all()):
        return None
    normal = plane_arr[:3] / pnorm
    offset = float(plane_arr[3] / pnorm)
    R_cam = pose_arr[:3, :3]
    origin = pose_arr[:3, 3]
    hom = np.column_stack((poly_uv, np.ones(len(poly_uv), dtype=float)))
    try:
        rays_cam = np.linalg.solve(K_arr, hom.T).T
    except np.linalg.LinAlgError:
        return None
    rays_world = rays_cam @ R_cam.T
    denom = rays_world @ normal
    if np.any(np.abs(denom) <= 1e-8):
        return None
    numer = -(float(origin @ normal) + offset)
    t = numer / denom
    if not np.isfinite(t).all() or np.any(t <= 0.0):
        return None
    points_u = origin[None, :] + t[:, None] * rays_world
    basis = plane_to_world(normal, offset)[:2, :3]
    poly_xy = points_u @ basis.T
    x_v, y_v = poly_xy[:, 0], poly_xy[:, 1]
    area_u = 0.5 * abs(float(np.dot(x_v, np.roll(y_v, -1)) - np.dot(y_v, np.roll(x_v, -1))))
    if not np.isfinite(area_u) or area_u <= 1e-12:
        return None
    return dict(
        polygon_xy=poly_xy.astype(float),
        basis=basis.astype(float),
        polygon_uv=poly_uv.astype(float),
        area_unscaled=area_u,
    )


def silhouette_observation(role, points, masks, hand_mask, static_entities, support_targets, kernel, max_side):
    mask = masks[role]
    background = support_targets | (static_entities if role not in static_entities else set())
    occluder = hand_mask.copy()
    for name, other in masks.items():
        if name != role and name not in background:
            occluder |= other
    occluder = cv2.dilate(occluder.astype(np.uint8), kernel) > 0
    allowed = mask | occluder
    height, width = mask.shape
    scale = min(1., max_side / max(width, height))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    # Preserve holes and concavities while letting silhouettes behind foreground occluders go unpenalized.
    allowed_small = cv2.resize(allowed.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    distance = cv2.distanceTransform((~allowed_small).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) / scale
    occlusion = cv2.resize(occluder.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    pixel = np.rint(points).astype(int)
    return distance, occlusion, ~occluder[pixel[:, 1], pixel[:, 0]]


def prepare(config_path,output):
    config_path=Path(config_path);c=json.loads(config_path.read_text());out=Path(output);out.mkdir(parents=True,exist_ok=False)
    if c.get('schema')!='joint_rgb_registration_v1':raise ValueError('schema')
    fingerprints={str(config_path.resolve()):sha(config_path)}
    def read(path):
        p=Path(path);fingerprints[str(p.resolve())]=sha(p);return p
    calib_path=read(c['intrinsics']);calib=json.loads(calib_path.read_text())
    provenance=json.loads(read(calib_path.with_suffix('.provenance.json')).read_text())
    if provenance.get('provenance')!='rgb_estimated' or provenance.get('uses_egodex_calibration') is not False:raise ValueError('RGB intrinsics provenance required')
    K=np.asarray(calib['camera_matrix']['matrix_3x3'],float);W,H=calib['image_width'],calib['image_height']
    review=json.loads(read(c['review']).read_text())
    if review['source']['video_sha256']!=provenance['video_sha256']:raise ValueError('review/video mismatch')
    camera_path=read(c['camera']);camera=load_npz(camera_path)
    meta=json.loads(read(camera_path.with_suffix('.json')).read_text())
    if meta.get('uses_egodex_se3') is not False or meta['video_sha256']!=review['source']['video_sha256']:raise ValueError('RGB camera provenance required')
    sides=review['interaction'].get('hands',[review['interaction']['hand']])
    if len(sides) not in (1,2) or len(set(sides))!=len(sides) or any(s not in ('left','right') for s in sides):raise ValueError('participating hands')
    primary=review['interaction']['hand']
    if primary not in sides:raise ValueError('registration hand missing')
    sides=[primary]+[s for s in sides if s!=primary]
    entries=c['hands']
    if set(entries)!=set(sides):raise ValueError('Every participating hand requires a bound fit input')
    tracks={};video=None
    for side in sides:
        hand_path=read(entries[side]['hand']);track=load_npz(hand_path)
        plan_path=read(entries[side]['hand_plan']);plan=json.loads(plan_path.read_text())
        plan_video=read(plan['video'])
        if plan.get('uses_egodex_labels') is not False or sha(plan_video)!=review['source']['video_sha256']:raise ValueError('RGB hand plan binding required')
        if video is None:video=plan_video
        if not hand_path.resolve().is_relative_to(plan_path.parent.resolve()):raise ValueError('hand output not in bound run')
        if np.any(track['raw_q_accepted_mask']):raise ValueError('hand reference must remain a model prediction')
        tracks[side]=track
    hand=tracks[primary]
    ids=hand['source_frame_id'];times=hand['pts_s'];n=len(ids)
    if len(set(ids))!=n or np.any(np.diff(times)<=0):raise ValueError('timeline')
    if not np.array_equal(ids,camera['source_frame_id']) or not np.array_equal(times,camera['pts_s']):raise ValueError('Camera and hands must share the exact source frame and PTS clock')
    T=np.asarray(camera['T_world_camera'],float)
    if T.shape!=(n,4,4) or not np.isfinite(T).all():raise ValueError('Camera producer must supply dense finite SE3 poses')
    gauge_path=read(c['world_gauge']);gauge=load_npz(gauge_path)
    gauge_meta=json.loads(read(gauge_path.with_suffix('.json')).read_text())
    if gauge_meta['camera']!={'path':str(camera_path.resolve()),'sha256':sha(camera_path)}:raise ValueError('World gauge belongs to a different camera track')
    for path,digest in gauge_meta['fingerprints'].items():
        if sha(read(path))!=digest:raise ValueError('World-gauge evidence changed: '+path)
    gravity=np.asarray(gauge['gravity_world'],float)
    if gravity.shape!=(3,) or not np.isfinite(gravity).all() or not np.isclose(np.linalg.norm(gravity),1.):raise ValueError('Explicit unit gravity direction required')
    hand_points={};hand_valid={}
    for side,track in tracks.items():
        if not np.array_equal(track['source_frame_id'],ids) or not np.array_equal(track['pts_s'],times):raise ValueError('Hands must share the exact source clock')
        J=np.asarray(track['joints_camera'],float)
        if J.shape!=(n,25,3):raise ValueError('SOMA25 hand input required')
        hand_points[side]=J
        hand_valid[side]=track['prediction_present']&track['geometry_finite']&np.isfinite(J).all((1,2))
    J=hand_points[primary];hand_ok=hand_valid[primary]
    if c['stride']!=1:raise ValueError('Dense reference preparation requires stride=1')
    selected=np.arange(n)
    roles=[o['id'] for o in c['objects']]
    if len(set(roles))!=len(roles):raise ValueError('duplicate object roles')
    arrays=dict(gravity_world=gravity,camera_observed_mask=camera['valid'][selected],camera_confidence=camera['camera_confidence'][selected],frame_id=ids[selected],time_s=times[selected],K=K,camera=T[selected],hand=J[selected],hand_valid=hand_ok[selected],image_size_wh=np.array([W,H]))
    arrays.update(hands=np.stack([hand_points[s][selected] for s in sides]),
                  hands_valid=np.stack([hand_valid[s][selected] for s in sides]),hand_sides=np.array(sides))
    hand_masks={}
    for side in sides:
        binding=c['hand_occlusion_masks'][side]
        receipt=binding['source_receipt'];receipt_path=read(receipt['path'])
        if sha(receipt_path)!=receipt['sha256']:raise ValueError('Hand segmentation source receipt changed')
        receipt_data=json.loads(receipt_path.read_text())
        if receipt_data['video_sha256']!=review['source']['video_sha256'] or receipt_data['side']!=side:raise ValueError('Hand mask source identity changed')
        records={row['frame']:row for row in receipt_data['frames']}
        if len(records)!=len(receipt_data['frames']) or set(records)!=set(map(int,ids)):raise ValueError('Hand segmentation receipt must cover each exact source frame once')
        masks=[]
        for frame in ids:
            path=read(binding['mask_pattern'].format(frame=int(frame)))
            record=records[int(frame)]
            if Path(record['path']).resolve()!=path.resolve() or record['sha256']!=sha(path):raise ValueError('Hand segmentation mask changed after its source receipt')
            mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape!=(H,W):raise ValueError('Real hand occlusion masks must share the source image grid')
            masks.append(mask>0)
        hand_masks[side]=np.asarray(masks)
    arrays['hand_mask_area']=np.asarray([hand_masks[side].sum((1,2)) for side in sides])
    arrays['object_mask_area']=np.zeros((len(roles),n))
    assets=[];observations=[];full_masks={};anchor_local=camera['anchor_local_points'];ah,aw=anchor_local.shape[1:3]
    for k,obj in enumerate(c['objects']):
        mesh_path=read(obj['mesh'])
        dependencies=appearance_dependencies(mesh_path)
        resources={relative:fingerprints[str(read(path).resolve())] for relative,path in dependencies.items()}
        resource_hashes={path:resources[relative] for relative,path in dependencies.items()}
        def check_appearance(path):
            path=Path(path)
            if resource_hashes.get(path.resolve())!=sha(path):
                raise ValueError('Mesh texture or material differs from its inventoried bytes')
            return path
        binding_path=mesh_path.parent/'MESH_BINDING.json'
        if binding_path.is_file():
            binding=json.loads(read(binding_path).read_text())
            if 'appearance' in binding and binding['appearance']!=resources:
                raise ValueError('Mesh appearance changed after component staging')
        v,f,samples,normals,colors,color_valid=sample_colored_obj(mesh_path,c.get('surface_samples',384),check_appearance)
        center=(v.min(0)+v.max(0))/2;v-=center;samples-=center
        arrays[f'mesh_{k}']=samples;arrays[f'extrema_{k}']=v[np.unique(np.r_[np.argmin(v,axis=0),np.argmax(v,axis=0)])]
        arrays[f'mesh_normals_{k}']=normals;arrays[f'mesh_colors_{k}']=colors
        arrays[f'mesh_color_valid_{k}']=color_valid
        arrays[f'local_rotation_hypotheses_{k}']=inertia_rotations(v,f)
        arrays[f'support_mesh_{k}']=v
        arrays[f'vertices_{k}']=v;arrays[f'faces_{k}']=f
        all_edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
        edges,inverse=np.unique(all_edges,axis=0,return_inverse=True)
        neighbors=[[] for _ in edges]
        for edge,face in zip(inverse,np.tile(np.arange(len(f)),3)):neighbors[int(edge)].append(int(face))
        adjacency=np.full((len(edges),max(map(len,neighbors))),-1,dtype=np.int64)
        for index,faces in enumerate(neighbors):adjacency[index,:len(faces)]=faces
        arrays[f'edges_{k}']=edges;arrays[f'edge_faces_{k}']=adjacency
        # Layout rotation is only an initialization hypothesis. Its translation
        # and generated scale are deliberately NOT treated as camera geometry.
        layout=json.loads(read(obj['layout']).read_text())
        R,frame_binding=layout_rotation_seed(layout,obj)
        masks={};centers={};boxes={}
        for frame in ids:
            p=Path(obj['mask_pattern'].format(frame=int(frame)))
            if not p.exists():continue
            mask=cv2.imread(str(read(p)),cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape!=(H,W):raise ValueError('mask/image shape mismatch')
            mask=mask>0;visible=contour_observation(mask,c.get('contour_samples',64))
            if visible is None:continue
            arrays['object_mask_area'][k,int(np.flatnonzero(ids==frame)[0])]=mask.sum()
            masks[int(frame)]=mask;centers[int(frame)]=visible['center_uv'];boxes[int(frame)]=visible['box_uv']
            if frame in ids[selected]:
                ti=int(np.flatnonzero(ids[selected]==frame)[0]);key=f'contour_{k}_{ti}';arrays[key]=visible['points']
                raw_key=key+'_boundary';offset_key=key+'_component_offsets'
                arrays[raw_key]=visible['boundary'];arrays[offset_key]=visible['component_offsets']
                moments=cv2.moments(mask.astype(np.uint8),binaryImage=True)
                centroid=[moments['m10']/moments['m00'],moments['m01']/moments['m00']]
                observations.append(dict(object=k,time=ti,key=key,complete=int(frame) in obj.get('complete_silhouette_frames',[]),
                    mask_centroid_uv=centroid,boundary_key=raw_key,component_offsets_key=offset_key,
                    sample_component_offsets=visible['sample_component_offsets'].tolist(),
                    boundary_kind='visible_contours_including_holes',mask_sha256=sha(p)))
        full_masks[obj['id']]=masks
        if not masks:raise ValueError('object has no visible mask: '+obj['id'])
        resting_pose=obj.get('resting_pose','unknown')
        if resting_pose not in ('flat_broad_face','upright_base','unknown'):
            raise ValueError(f"{obj['id']}: invalid resting_pose {resting_pose!r}; expected one of ('flat_broad_face', 'upright_base', 'unknown')")
        assets.append(dict(id=obj['id'],mesh=str(mesh_path),mesh_sha256=sha(mesh_path),mesh_center=center.tolist(),static=bool(obj.get('static',False)),resting_pose=resting_pose,rotation_seed=R.tolist(),center_uv=centers,box_uv=boxes,mesh_frame_binding=frame_binding,layout_source_frame=int(obj['layout_source_frame'])))
    # RGB-estimated depth at hand predictions gives an initialization gauge,
    # not a measurement of actual hand or object dimensions.
    ratios=[]
    for a,frame in enumerate(camera['anchor_frame_id']):
        i=int(np.flatnonzero(ids==frame)[0])
        for side in sides:
            if not hand_valid[side][i]:continue
            joints=hand_points[side][i]
            uv=project(joints,K)*[aw/W,ah/H];xy=np.rint(uv).astype(int)
            good=(xy[:,0]>=0)&(xy[:,0]<aw)&(xy[:,1]>=0)&(xy[:,1]<ah)&(joints[:,2]>0)
            depths=anchor_local[a,xy[good,1],xy[good,0],2];valid=depths>0
            ratios.extend((joints[good,2][valid]/depths[valid]).tolist())
    if not ratios:raise ValueError('no RGB hand/depth initialization support')
    alpha=float(np.median(ratios))
    plane_report=None
    if 'support_plane' in gauge:
        arrays['plane']=np.asarray(gauge['support_plane'],float)
        if arrays['plane'].shape!=(4,) or not np.isfinite(arrays['plane']).all():raise ValueError('Invalid automatic support plane')
        plane_report=dict(source=str(gauge_path),method='rgb_static_depth_ransac')
        if c.get('support_plane_entity'):
            plane_report['entity_id']=c['support_plane_entity']
        support_review=None
        if isinstance(c.get('support_plane'),dict) and 'polygon_uv' in c['support_plane']:
            support_review=c['support_plane']
        elif isinstance(gauge_meta.get('review'),dict) and 'polygon_uv' in gauge_meta['review']:
            support_review=gauge_meta['review']
        if isinstance(support_review,dict) and 'frame' in support_review and 'polygon_uv' in support_review:
            review_frame=support_review['frame']
            matches=np.flatnonzero(ids==review_frame)
            if len(matches):
                ri=int(matches[0])
                footprint=project_support_polygon_to_plane(support_review['polygon_uv'],arrays['plane'],T[ri],K)
                if footprint is not None:
                    arrays['support_plane_polygon_xy']=footprint['polygon_xy']
                    arrays['support_plane_basis']=footprint['basis']
                    arrays['support_plane_polygon_uv']=footprint['polygon_uv']
                    plane_report.update(
                        review_frame=int(review_frame),
                        polygon_uv=footprint['polygon_uv'].tolist(),
                        footprint_available=True,
                        footprint_vertices_count=int(len(footprint['polygon_xy'])),
                        footprint_area_unscaled=float(footprint['area_unscaled']),
                        footprint_area_seed_m2=float(footprint['area_unscaled']*alpha*alpha),
                        footprint_bounds_seed_m=[
                            (footprint['polygon_xy'].min(0)*alpha).tolist(),
                            (footprint['polygon_xy'].max(0)*alpha).tolist(),
                        ],
                    )
        elif 'support_plane_polygon_xy' in gauge:
            poly_xy=np.asarray(gauge['support_plane_polygon_xy'],float)
            if poly_xy.ndim==2 and poly_xy.shape[1]==2 and len(poly_xy)>=3 and np.isfinite(poly_xy).all():
                pnorm=max(float(np.linalg.norm(arrays['plane'][:3])),1e-12)
                basis=(np.asarray(gauge['support_plane_basis'],float)
                       if 'support_plane_basis' in gauge
                       else plane_to_world(arrays['plane'][:3]/pnorm,float(arrays['plane'][3]/pnorm))[:2,:3])
                arrays['support_plane_polygon_xy']=poly_xy
                arrays['support_plane_basis']=basis
                plane_report.update(
                    footprint_available=True,
                    footprint_vertices_count=int(len(poly_xy)),
                    footprint_bounds_seed_m=[(poly_xy.min(0)*alpha).tolist(),(poly_xy.max(0)*alpha).tolist()],
                )
    support='plane' in arrays
    # Masks are immutable image observations. Distances preserve interior holes
    # and concavities; no convex envelope is constructed in either direction.
    dilation=c['silhouette']['occlusion_dilation_px']
    if type(dilation) is not int or dilation<0:raise ValueError('Occlusion dilation must be a nonnegative integer')
    kernel=np.ones((2*dilation+1,2*dilation+1),np.uint8)
    static_entities={asset['id'] for asset in assets if asset['static']}
    support_targets={role:set() for role in roles}
    for relation in c.get('relations', []):
        if relation['kind']=='supported_by' and relation['subject'] in support_targets:
            support_targets[relation['subject']].add(relation['target'])
    photo_size=photo_grid_size(W,H,c['silhouette']['mask_distance_max_side'])
    use_photo=any(arrays[f'mesh_color_valid_{k}'].any() for k in range(len(assets)))
    ownership=[]
    for observation in observations:
        k,ti=observation['object'],observation['time'];frame=int(ids[ti]);key=observation['key']
        role=roles[k]
        masks={name: frames[frame] for name, frames in full_masks.items() if frame in frames}
        hands=np.logical_or.reduce([hand_masks[side][ti] for side in sides])
        arrays[key+'_distance'], arrays[key+'_occlusion'], arrays[key+'_observed'] = silhouette_observation(
            role, arrays[key], masks, hands, static_entities, support_targets[role], kernel,
            c['silhouette']['mask_distance_max_side'])
        if use_photo:
            # The reviewed support plane is behind its supported entity. An
            # amodal support mask alone cannot override visible RGB ownership.
            foreground=[m for name,m in masks.items() if name!=role and name not in support_targets[role]]
            owned=photo_ownership(masks[role],hands,foreground,photo_size)
            ownership.append(owned)
            observation['photo_owned_pixels']=int(owned.sum())
    if use_photo:
        arrays['photo_owned']=np.stack(ownership)
        arrays['photo_rgb']=original_rgb(video,W,H,n,photo_size)
    for k,asset in enumerate(assets):
        poses=[];scales=[]
        for ti,i in enumerate(selected):
            frame=int(ids[i]);uv=asset['center_uv'].get(frame)
            if uv is None:poses.append(np.full(6,np.nan));continue
            a=int(np.argmin(abs(camera['anchor_frame_id']-frame)))
            # Initial depth only; objective never treats it as observed pose.
            xy=np.clip(np.rint(uv*[aw/W,ah/H]).astype(int),[0,0],[aw-1,ah-1])
            z=float(anchor_local[a,xy[1],xy[0],2])*alpha
            if not np.isfinite(z) or z<=0:
                z=float(np.nanmedian(np.concatenate([hand_points[s][hand_valid[s],:,2].reshape(-1) for s in sides])))
            pc=np.linalg.solve(K,np.r_[uv,1])*z;Rw=T[i,:3,:3]@np.asarray(asset['rotation_seed'])
            Tw=np.eye(4);Tw[:3,:3]=Rw;Tw[:3,3]=T[i,:3,:3]@pc+alpha*T[i,:3,3]
            seed=pose_vector(Tw)
            if frame!=asset['layout_source_frame']:seed[:3]=np.nan
            poses.append(seed)
            extent=np.ptp(arrays[f'mesh_{k}']@np.asarray(asset['rotation_seed']).T,axis=0)
            scales.append(np.median(asset['box_uv'][frame]*z/np.array([K[0,0],K[1,1]])/np.maximum(extent[:2],1e-5)))
        if asset['layout_source_frame'] not in full_masks[asset['id']]:raise ValueError('Layout rotation requires its actual visible source frame')
        arrays[f'initial_pose_{k}']=np.array(poses);asset['scale_seed']=float(np.median(scales))
        del asset['center_uv'],asset['box_uv'],asset['rotation_seed']
    from motion.consume import consume
    motion_usage=consume(c,arrays,assets,alpha,out,fingerprints)
    pixel_sigma=c['solver']['pixel_sigma'];model_sigma=c['solver']['support_sigma_m']
    contacts,visual_arrays=contact_evidence(arrays,observations,hand_masks,full_masks,assets,
        review['interaction'],pixel_sigma,model_sigma)
    arrays.update(visual_arrays)
    visual_fit=dict(contact_pixel_sigma=pixel_sigma,contact_sigma_m=model_sigma,
        contact_softmin_temperature_m=model_sigma/2,
        contact_projection_sigma_px=min(pixel_sigma,c['solver']['hand_projection_sigma_px']),
        photo_rgb_sigma=.15,color_range='sRGB unit interval',
        contact_semantics='RGB mask and motion-supported centerline proximity, not measured skin contact')
    relations=[];pending=[]
    for r in c.get('relations',[]):
        if r['kind'] not in ('supported_by','inside_region','separate','depth_order'):raise ValueError('unsupported relation; do not silently ignore: '+r['kind'])
        if r['kind']=='supported_by' and not support:raise ValueError('support relation without plane')
        if r['kind']=='inside_region' and 'halfspaces_local' not in c['objects'][roles.index(r['target'])]:raise ValueError('containment needs a declared free-space interior, not an outer bbox')
        relations.append(r)
    for r in review['reconstruction']['relations']:
        if r['relation']=='inside' and not any(x['kind']=='inside_region' and x['subject']==r['subject'] and x['target']==r['object'] for x in relations):pending.append(dict(relation=r,reason='container cavity not bound; no bbox substitute'))
    manifest=dict(schema='joint_rgb_registration_prepared_v1',source=review['source'],objects=assets,
        object_definitions=c['objects'],observations=observations,contacts=contacts,relations=relations,pending_relations=pending,
        camera_scale_seed=alpha,plane_fit=plane_report,retarget_policy=c['retarget_policy'],solver=c['solver'],silhouette=c['silhouette'],confidence=c['confidence'],fingerprints=fingerprints,
        visual_fit=visual_fit,hand_side=primary,hand_sides=sides,selected_frames=ids[selected].tolist(),total_source_frames=n,
        metric_scale_basis='EgoHand learned bone dimensions; RGB depth provides only initialization',
        metric_scale_verified=False,uses_egodex_labels=False,physics_validated=False)
    if motion_usage is not None:manifest['motion_usage']=motion_usage
    np.savez_compressed(out/'INPUT.npz',**arrays);manifest['arrays_sha256']=sha(out/'INPUT.npz')
    (out/'INPUT.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return manifest
