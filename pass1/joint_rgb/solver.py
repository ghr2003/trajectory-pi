"""Dense scene variables and export; numerical optimization is CUDA-only."""
import json
from pathlib import Path
import numpy as np
from .geometry import pose, transform, plane_to_world
from .io import sha

SOLVER_FIELDS={'pixel_sigma','hand_shift_sigma_m','hand_projection_sigma_px','correction_speed_sigma_m_s',
 'object_acceleration_sigma_m_s2','angular_acceleration_sigma_rad_s2','support_sigma_m','scale_log_sigma',
 'motion_translation_sigma_m','motion_rotation_sigma_rad','motion_point_sigma_m'}
CONFIDENCE_FIELDS={'visibility_weight','reprojection_weight','interpolation_weight','reprojection_scale_px',
 'interpolation_scale_s','visibility_area_quantile','hand_interpolation_damping'}
SILHOUETTE_FIELDS={'edge_samples_per_edge','edge_chunk_size','triangle_chunk_size','frame_batch_size',
 'occlusion_dilation_px','self_occlusion_tolerance_m','max_edge_samples','mask_distance_max_side'}
VISUAL_SCALES={'contact_pixel_sigma','contact_sigma_m','contact_softmin_temperature_m',
               'contact_projection_sigma_px','photo_rgb_sigma'}
HAND_CORRECTION_BOUND_M=0.35


def is_structural_support_relation(manifest, relation, obj_index, has_plane):
    """Treat explicit structural relations and primary-plane-supported static entities as structural."""
    if not has_plane or relation.get('kind') != 'supported_by':
        return False
    if relation.get('enforcement') == 'structural':
        return True
    if not manifest['objects'][obj_index].get('static', False):
        return False
    plane_entity = (manifest.get('plane_fit') or {}).get('entity_id')
    if plane_entity is not None:
        return relation.get('target') == plane_entity
    return True


def dense_hand(values, observed, times, damping):
    good=np.flatnonzero(observed)
    if not len(good):raise ValueError('A participating hand needs at least one finite observation')
    result=values.copy();span=np.zeros(len(times))
    for i in np.flatnonzero(~observed):
        left=good[good<i];right=good[good>i]
        if not len(left) or not len(right):
            j=int(good[np.argmin(abs(times[good]-times[i]))]);result[i]=values[j];span[i]=abs(times[i]-times[j])
        else:
            lo,hi=int(left[-1]),int(right[0]);span[i]=times[hi]-times[lo]
            u=(times[i]-times[lo])/span[i];u=(1-damping)*u+damping*(3*u*u-2*u*u*u)
            result[i]=(1-u)*values[lo]+u*values[hi]
    return result,span


class Problem:
    def __init__(self,m,a):
        self.m,self.a=m,a;self.n=len(a['frame_id']);self.values=[];self.lo=[];self.hi=[]
        self.sides=m['hand_sides'];self.primary=self.sides.index(m['hand_side'])
        self.cfg=m['solver'];self.confidence=m['confidence'];self.silhouette=m['silhouette']
        for value,fields,name in ((self.cfg,SOLVER_FIELDS,'solver'),(self.confidence,CONFIDENCE_FIELDS,'confidence'),(self.silhouette,SILHOUETTE_FIELDS,'silhouette')):
            if set(value)!=fields:raise ValueError(name+' requires exactly '+str(sorted(fields)))
            if any(type(v) not in (int,float) or not np.isfinite(v) or v<0 for v in value.values()):raise ValueError(name+' must be finite and nonnegative')
        if any(v<=0 for v in self.cfg.values()):raise ValueError('Solver scales must be positive')
        if not 0<self.confidence['visibility_area_quantile']<=1 or not 0<=self.confidence['hand_interpolation_damping']<=1:raise ValueError('Invalid confidence interpolation settings')
        if min(self.confidence['reprojection_scale_px'],self.confidence['interpolation_scale_s'])<=0:raise ValueError('Confidence decay scales must be positive')
        if sum(self.confidence[k] for k in ('visibility_weight','reprojection_weight','interpolation_weight'))<=0:raise ValueError('Confidence weights cannot all vanish')
        for key in ('edge_samples_per_edge','edge_chunk_size','triangle_chunk_size','frame_batch_size','max_edge_samples','mask_distance_max_side'):
            if type(self.silhouette[key]) is not int or self.silhouette[key]<1:raise ValueError('Positive silhouette integer required: '+key)
        if type(self.silhouette['occlusion_dilation_px']) is not int:raise ValueError('Occlusion dilation must be an integer')
        self.hand_valid=np.asarray(a['hands_valid'],bool)
        raw=np.asarray(a['hands'],float)
        if raw.shape!=(len(self.sides),self.n,25,3) or self.hand_valid.shape!=raw.shape[:2]:raise ValueError('All hand arrays must share the source clock')
        if not np.isfinite(raw[self.hand_valid]).all():raise ValueError('Observed hand geometry must be finite')
        dense=[dense_hand(v,mask,a['time_s'],self.confidence['hand_interpolation_damping']) for v,mask in zip(raw,self.hand_valid)]
        self.hand_values=np.stack([v for v,_ in dense]);self.hand_span=np.stack([span for _,span in dense])
        self.alpha=self.alloc([np.log(m['camera_scale_seed'])],np.log(m['camera_scale_seed'])-2,np.log(m['camera_scale_seed'])+2)
        self.scales=[];self.slots={};self.hand={};self.observed={(o['object'],o['time']) for o in m['observations']}
        for k,o in enumerate(m['objects']):
            self.scales.append(self.alloc([np.log(o['scale_seed'])],np.log(o['scale_seed'])-2,np.log(o['scale_seed'])+2))
            poses=a[f'initial_pose_{k}']
            if poses.shape!=(self.n,6) or not np.isfinite(poses).all():raise ValueError('Motion consumer must initialize every object pose by explicit SE3 interpolation')
            static=self.alloc(poses[0],-np.inf,np.inf) if o['static'] else None
            for i in range(self.n):self.slots[k,i]=static if static is not None else self.alloc(poses[i],-np.inf,np.inf)
        for h in range(len(self.sides)):
            for i in range(self.n):self.hand[h,i]=self.alloc([0,0,0],-HAND_CORRECTION_BOUND_M,HAND_CORRECTION_BOUND_M)
        self.x0=np.asarray(self.values)
        self.visual_fit=m.get('visual_fit')
        if self.visual_fit is not None:
            self.validate_visual_inputs()

    def validate_visual_inputs(self):
        a=self.a;config=self.visual_fit
        if (not VISUAL_SCALES<=set(config) or
                any(type(config[k]) not in (int,float) or not np.isfinite(config[k]) or config[k]<=0
                    for k in VISUAL_SCALES)):
            raise ValueError('Visual fit requires explicit positive residual scales')
        observations=self.m['observations']
        for k in range(len(self.scales)):
            mesh=a[f'mesh_{k}'];normals=a[f'mesh_normals_{k}'];colors=a[f'mesh_colors_{k}']
            valid=a[f'mesh_color_valid_{k}'];hypotheses=a[f'local_rotation_hypotheses_{k}']
            if (normals.shape!=mesh.shape or colors.shape!=mesh.shape or valid.shape!=mesh.shape[:1]
                    or valid.dtype!=np.bool_ or not np.allclose(np.linalg.norm(normals,axis=-1),1)
                    or not np.isfinite(colors).all() or np.any((colors<0)|(colors>1))):
                raise ValueError('Visual asset points, normals and color witnesses differ')
            if (hypotheses.shape!=(24,3,3) or not np.allclose(hypotheses[0],np.eye(3)) or
                    not np.allclose(hypotheses@hypotheses.transpose(0,2,1),np.eye(3)) or
                    not np.allclose(np.linalg.det(hypotheses),1)):
                raise ValueError('Invalid proper local inertia rotations')
        pairs=a['contact_sample_pairs'];indices=a['contact_indices'];weights=a['contact_weights']
        if (pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype.kind not in 'iu' or
                np.any((pairs<0)|(pairs>=self.hand_values.shape[-2])) or
                indices.ndim!=2 or indices.shape[1]!=4 or indices.dtype.kind not in 'iu' or
                weights.shape!=(len(indices),len(pairs)) or not np.isfinite(weights).all() or
                np.any((weights<0)|(weights>1)) or (len(weights) and not np.all(weights.any(-1)))):
            raise ValueError('Invalid source-clock visual contact arrays')
        limits=np.array([len(self.sides),len(self.scales),self.n,len(observations)])
        if np.any((indices<0)|(indices>=limits)) or any(
            (k,i)!=(observations[j]['object'],observations[j]['time']) or not self.hand_valid[h,i]
            for h,k,i,j in indices):
            raise ValueError('Visual contacts must bind an observed hand and object on the same source frame')
        if ('photo_owned' in a)!=('photo_rgb' in a):
            raise ValueError('Missing owner masks or source color frames')
        if 'photo_rgb' in a:
            rgb=a['photo_rgb'];owned=a['photo_owned']
            if (rgb.ndim!=4 or rgb.shape[0]!=self.n or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8 or
                    min(rgb.shape[1:3])<2 or owned.shape!=(len(observations),*rgb.shape[1:3])
                    or owned.dtype!=np.bool_):
                raise ValueError('Source RGB photo grid must have same-clock ownership for all observations')

    def alloc(self,v,lo,hi):
        v=np.asarray(v).reshape(-1);s=slice(len(self.values),len(self.values)+len(v))
        self.values.extend(v);self.lo.extend(np.broadcast_to(lo,v.shape));self.hi.extend(np.broadcast_to(hi,v.shape));return s

    def decode(self,x):
        alpha=float(np.exp(x[self.alpha][0]));scales=[float(np.exp(x[s][0])) for s in self.scales]
        C=self.a['camera'].copy();C[:,:3,3]*=alpha
        P={key:pose(x[slot]) for key,slot in self.slots.items()}
        roles=[o['id'] for o in self.m['objects']]
        for relation in self.m['relations']:
            if relation['kind']!='supported_by':continue
            k=roles.index(relation['subject'])
            if not is_structural_support_relation(self.m,relation,k,'plane' in self.a):continue
            if not any(relation['frames'][0]<=f<=relation['frames'][1] and (k,i) in self.slots for i,f in enumerate(self.a['frame_id'])):continue
            normal=self.a['plane'][:3];offset=self.a['plane'][3]*alpha
            vertices=self.a[f'support_mesh_{k}']*scales[k]
            for (obj,i),T in P.items():
                if obj!=k or (not self.m['objects'][k]['static'] and not relation['frames'][0]<=self.a['frame_id'][i]<=relation['frames'][1]):continue
                T[:3,3]-=normal*np.min(transform(T,vertices)@normal+offset)
        H={(h,i):transform(C[i],self.hand_values[h,i]+x[s]) for (h,i),s in self.hand.items()}
        return alpha,scales,C,P,H


def summarize_hand_support(hands_world, corrections_camera, frame_ids, hand_sides, *,
                           has_plane, support_entity=None, footprint_gated=False,
                           footprint_polygon_world_xy=None):
    """Record factual per-hand signed height above support plane and camera-frame correction norms."""
    hands_arr = np.asarray(hands_world, dtype=float)
    corr_arr = np.asarray(corrections_camera, dtype=float)
    frames_arr = np.asarray(frame_ids, dtype=int)
    per_hand = {}
    for h, side in enumerate(hand_sides):
        corr_norms = np.linalg.norm(corr_arr[h], axis=-1)
        mean_corr = float(corr_norms.mean()) if len(corr_norms) else 0.0
        max_corr = float(corr_norms.max()) if len(corr_norms) else 0.0
        if has_plane and hands_arr.shape[1] > 0:
            joints_z = hands_arr[h, :, :, 2]
            wrist_z = hands_arr[h, :, 0, 2]
            per_frame_min = joints_z.min(axis=-1)
            worst_idx = int(np.argmin(per_frame_min))
            min_joint_h = float(per_frame_min[worst_idx])
            min_wrist_h = float(wrist_z.min())
            frames_below = int(np.sum(per_frame_min < 0.0))
            max_pen = float(max(0.0, -min_joint_h))
            per_hand[str(side)] = dict(
                min_joint_height_m=min_joint_h,
                min_wrist_height_m=min_wrist_h,
                frames_below_plane=frames_below,
                max_penetration_m=max_pen,
                mean_correction_m=mean_corr,
                max_correction_m=max_corr,
                worst_frame=int(frames_arr[worst_idx]),
            )
        else:
            per_hand[str(side)] = dict(
                min_joint_height_m=None,
                min_wrist_height_m=None,
                frames_below_plane=0,
                max_penetration_m=0.0,
                mean_correction_m=mean_corr,
                max_correction_m=max_corr,
                worst_frame=None,
            )
    result = dict(
        support_plane_present=bool(has_plane),
        support_entity=support_entity,
        footprint_gated=bool(has_plane and footprint_gated),
        hands=per_hand,
    )
    if footprint_polygon_world_xy is not None:
        result['footprint_polygon_world_xy'] = np.asarray(footprint_polygon_world_xy, dtype=float).tolist()
    return result


def _convex_hull_2d(points_xy):
    """Andrew's monotone chain 2D convex hull (CCW vertices, pure NumPy, deterministic)."""
    pts = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 3:
        return None
    # Deduplicate with rounding tolerance to avoid degenerate collinear loops.
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    uniq = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - uniq[-1][0]) > 1e-9 or abs(p[1] - uniq[-1][1]) > 1e-9:
            uniq.append(p)
    if len(uniq) < 3:
        return None

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in uniq:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(uniq):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=float)
    return hull if len(hull) >= 3 else None


def resolve_support_footprint_polygon_xy(problem, alpha):
    """Resolve the full visible tabletop 2D footprint in support-plane coordinates (meters).

    NOTE: `support_plane.polygon_uv` is an unobstructed calibration patch that intentionally
    excludes foreground objects and arms. When a static support entity (e.g. `table`) or
    objects declared `supported_by` that entity are present, the actual solid tabletop spans
    the 2D convex hull of the calibration patch, the support entity's mesh, and resting objects.
    Returns `(polygon_xy_m, basis_np, source_tag)` or `(None, None, None)`.
    """
    a, m = problem.a, problem.m
    if 'plane' not in a:
        return None, None, None
    plane_arr = np.asarray(a['plane'], dtype=float)
    pnorm = float(np.linalg.norm(plane_arr[:3]))
    if pnorm <= 1e-12 or not np.isfinite(plane_arr).all():
        return None, None, None
    n_u = plane_arr[:3] / pnorm
    d_u = float(plane_arr[3] / pnorm)
    basis_np = (
        np.asarray(a['support_plane_basis'], dtype=float)
        if 'support_plane_basis' in a
        else plane_to_world(n_u, d_u)[:2, :3]
    )

    calib_poly_m = None
    if 'support_plane_polygon_xy' in a:
        poly_u = np.asarray(a['support_plane_polygon_xy'], dtype=float)
        if poly_u.ndim == 2 and poly_u.shape[1] == 2 and len(poly_u) >= 3 and np.isfinite(poly_u).all():
            calib_poly_m = poly_u * float(alpha)

    extra_pts = []
    plane_entity = (m.get('plane_fit') or {}).get('entity_id')
    objects = m.get('objects') or []
    roles = [o['id'] for o in objects]

    def _collect_obj_xy(obj_idx, frame_idx=0):
        sm_key = f'support_mesh_{obj_idx}'
        pose_key = f'initial_pose_{obj_idx}'
        if sm_key not in a or pose_key not in a:
            return
        sm = np.asarray(a[sm_key], dtype=float)
        poses = np.asarray(a[pose_key], dtype=float)
        if sm.ndim != 2 or sm.shape[1] != 3 or len(sm) == 0 or poses.ndim != 2 or len(poses) == 0:
            return
        fi = max(0, min(int(frame_idx), len(poses) - 1))
        T_obj = pose(poses[fi])
        scale_obj = float(objects[obj_idx].get('scale_seed', 1.0))
        if not np.isfinite(scale_obj) or scale_obj <= 0.0:
            return
        pts_w = transform(T_obj, sm * scale_obj)
        xy = pts_w @ basis_np.T
        if np.isfinite(xy).all():
            extra_pts.append(xy)

    # 1. Include the segmented support entity mesh itself (e.g., full tabletop `table`).
    if plane_entity is not None and plane_entity in roles:
        _collect_obj_xy(roles.index(plane_entity), frame_idx=0)

    # 2. Include resting footprints of entities explicitly declared `supported_by` the plane entity.
    if plane_entity is not None:
        frame_ids = np.asarray(a['frame_id']) if 'frame_id' in a else None
        for rel in (m.get('relations') or []):
            if rel.get('kind') != 'supported_by':
                continue
            if rel.get('target') != plane_entity:
                continue
            subj = rel.get('subject')
            if subj not in roles:
                continue
            k = roles.index(subj)
            fi = 0
            if frame_ids is not None and isinstance(rel.get('frames'), (list, tuple)) and len(rel['frames']) == 2:
                matches = np.flatnonzero((frame_ids >= rel['frames'][0]) & (frame_ids <= rel['frames'][1]))
                if len(matches):
                    fi = int(matches[0])
            _collect_obj_xy(k, frame_idx=fi)

    if calib_poly_m is None and not extra_pts:
        return None, basis_np, None
    if not extra_pts:
        # Preserve exact calibration polygon (even if non-convex) when no scene support mesh expands it.
        return calib_poly_m, basis_np, 'calibration_polygon'
    all_pts = [calib_poly_m] + extra_pts if calib_poly_m is not None else extra_pts
    hull = _convex_hull_2d(np.concatenate(all_pts, axis=0))
    if hull is None:
        return calib_poly_m, basis_np, 'calibration_polygon' if calib_poly_m is not None else None
    src = 'union_calibration_and_support_entities' if calib_poly_m is not None else 'support_entities_hull'
    return hull, basis_np, src


def export_result(problem,x,prepared,out,stats,confidence):
    a,m=problem.a,problem.m;alpha,scales,C,P,H=problem.decode(x)
    G=plane_to_world(a['plane'][:3],a['plane'][3]*alpha) if 'plane' in a else plane_to_world(-a['gravity_world'],0.)
    hands=np.empty_like(problem.hand_values);corrections=np.empty((len(problem.sides),problem.n,3))
    for (h,i),joints in H.items():hands[h,i]=transform(G,joints);corrections[h,i]=x[problem.hand[h,i]]
    footprint_world_xy=None
    poly_m,basis_u,_=resolve_support_footprint_polygon_xy(problem,alpha)
    if poly_m is not None and 'plane' in a:
        plane_arr=np.asarray(a['plane'],float)
        pnorm=max(float(np.linalg.norm(plane_arr[:3])),1e-12)
        n_u=plane_arr[:3]/pnorm;d_u=float(plane_arr[3]/pnorm)
        pts_m=poly_m@basis_u-(d_u*alpha)*n_u[None,:]
        footprint_world_xy=transform(G,pts_m)[:,:2]
    hand_support_summary=summarize_hand_support(
        hands,corrections,a['frame_id'],problem.sides,
        has_plane='plane' in a,
        support_entity=(m.get('plane_fit') or {}).get('entity_id'),
        footprint_gated=footprint_world_xy is not None,
        footprint_polygon_world_xy=footprint_world_xy,
    )
    primary=problem.primary;O=np.empty((len(m['objects']),problem.n,4,4));observed=np.zeros(O.shape[:2],bool)
    for (k,i),T in P.items():O[k,i]=G@T;observed[k,i]=(k,i) in problem.observed
    np.savez_compressed(out/'JOINT_SCENE.npz',source_frame_id=a['frame_id'],pts_s=a['time_s'],
        hand_joints_world=hands[primary],hand_correction_camera=corrections[primary],hand_valid=problem.hand_valid[primary],
        hand_sides=np.array(problem.sides),hands_joints_world=hands,hands_correction_camera=corrections,hands_valid=problem.hand_valid,
        hand_interpolated_mask=~problem.hand_valid,hand_interpolation_span_s=problem.hand_span,
        T_world_camera=G[None]@C,T_world_object=O,object_scale=np.array(scales),
        object_observed_mask=observed,object_pose_finite=np.isfinite(O).all((2,3)),
        object_interpolated_mask=np.stack([a[f'motion_interpolated_{k}'] for k in range(len(scales))]),
        object_interpolation_span_s=np.stack([a[f'motion_interpolation_span_s_{k}'] for k in range(len(scales))]),
        common_gauge=G,raw_q_accepted_mask=np.zeros(problem.n,bool),camera_scale=alpha,
        camera_observed_mask=a['camera_observed_mask'],camera_confidence=a['camera_confidence'],
        object_ids=np.array([o['id'] for o in m['objects']]),**confidence)
    summary=dict(schema='joint_rgb_registration_result_v1',**stats,
        camera_scale=alpha,object_scale=dict(zip([o['id'] for o in m['objects']],scales)),
        frame_count=problem.n,total_source_frames=m['total_source_frames'],hand_sides=problem.sides,
        hand_support_summary=hand_support_summary,
        prepared_manifest_sha256=sha(prepared/'INPUT.json'),arrays_sha256=sha(out/'JOINT_SCENE.npz'),
        metric_scale_verified=False,metric_scale_basis=m['metric_scale_basis'],
        common_frame_established=True,uses_egodex_labels=False,physics_validated=False,
        optimizer_input_ready=False,reference_status='model_fitted_review_required',pending_relations=m['pending_relations'],
        confidence=dict(method='visibility_reprojection_span_weighted_geometric_mean',settings=m['confidence'],calibrated_probability=False),
        limitations=['Hand masks describe visible image ownership; hidden surface geometry remains uncertain.',
          'A dense interpolated pose is not an observed pose.',
          'Solver convergence and lower residuals do not establish true 3D accuracy.'])
    (out/'RESULT.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');return summary
