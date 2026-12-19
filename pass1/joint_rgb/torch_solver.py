"""CUDA dense pose fit with visible non-convex silhouette and SE3 motion residuals."""
import json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .geometry import plane_to_world
from .io import load_npz,sha
from .solver import Problem,export_result,is_structural_support_relation,resolve_support_footprint_polygon_xy
from .visual_cuda import align_seed_centers,contact_distance,sample_owned_colors
from .orientation import (
    detect_static_support_base,
    diverse_views,
    select_supported_rotation_hypothesis,
    thin_principal_axis,
)
from .rotations import rotation_log


def _hidden(origins, samples, valid, triangles, tolerance, triangle_chunk):
    from .occlusion_cuda import hidden
    return hidden(origins, samples, valid, triangles, tolerance, triangle_chunk)


def rotation(v):
    x,y,z=v.unbind(-1);zero=x*0
    K=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(*v.shape[:-1],3,3)
    theta=(v.square().sum(-1)+1e-20).sqrt()
    A=torch.sinc(theta/torch.pi);B=.5*torch.sinc(theta/(2*torch.pi)).square()
    return torch.eye(3,device=v.device,dtype=v.dtype)+A[...,None,None]*K+B[...,None,None]*(K@K)


def _align_rotation_to_normal(R_mat, local_normal, target_world_normal):
    """Minimal-geodesic differentiable SO(3) projection aligning R_mat @ local_normal -> target_world_normal."""
    u = R_mat @ local_normal
    u = u / torch.linalg.vector_norm(u).clamp_min(1e-12)
    v = target_world_normal / torch.linalg.vector_norm(target_world_normal).clamp_min(1e-12)
    c = (u * v).sum()
    eye = torch.eye(3, device=R_mat.device, dtype=R_mat.dtype)
    if float(c.detach().item()) > -1.0 + 1e-6:
        k = torch.linalg.cross(u, v)
        z = torch.zeros((), device=R_mat.device, dtype=R_mat.dtype)
        K = torch.stack((
            torch.stack((z, -k[2], k[1])),
            torch.stack((k[2], z, -k[0])),
            torch.stack((-k[1], k[0], z)),
        ))
        R_align = eye + K + (K @ K) / (1.0 + c).clamp_min(1e-6)
        return R_align @ R_mat
    # 180-degree fallback: proper SO(3) half-turn about an axis orthogonal to u.
    basis = eye[int(torch.argmin(u.abs()).item())]
    axis = torch.linalg.cross(u, basis)
    axis = axis / torch.linalg.vector_norm(axis).clamp_min(1e-12)
    R_align = 2.0 * torch.outer(axis, axis) - eye
    return R_align @ R_mat


# Human hand landmarks are joint centers (~10-15 mm above outer skin/palm surface).
DEFAULT_HAND_SUPPORT_CLEARANCE_M = 0.015
DEFAULT_HAND_SUPPORT_FOOTPRINT_MARGIN_M = 0.05
DEFAULT_HAND_SUPPORT_SIGMA_CAP_M = 0.0015


def _compute_hand_ray_pullback_init(problem, hs_mask_np, clearance_m):
    """Analytic pinhole camera-ray pullback for tabletop-sunk hand frames.

    For each `(hand, frame)` with active support-plane mask joints starting below
    `clearance_m`, slides the hand toward the camera along its centroid viewing ray
    so the lowest masked joint sits at `clearance_m` with ~0 px centroid drift.
    Frames already above the plane or outside the tabletop footprint stay at 0.
    """
    n_hands, n_frames = problem.hand_values.shape[:2]
    init_corr = np.zeros((n_hands, n_frames, 3), dtype=float)
    if 'plane' not in problem.a or not np.any(hs_mask_np):
        return init_corr
    plane_np = np.asarray(problem.a['plane'], dtype=float)
    pnorm = float(np.linalg.norm(plane_np[:3]))
    if pnorm <= 1e-12 or not np.isfinite(plane_np).all():
        return init_corr
    normal_np = plane_np[:3] / pnorm
    alpha0 = float(problem.m['camera_scale_seed'])
    offset_m = float(plane_np[3] / pnorm) * alpha0
    camera = np.asarray(problem.a['camera'], dtype=float)
    Rc = camera[:, :3, :3]
    tc = camera[:, :3, 3] * alpha0
    for h in range(n_hands):
        for i in range(n_frames):
            jmask = hs_mask_np[h, i]
            if not np.any(jmask):
                continue
            pts_cam = problem.hand_values[h, i]
            pts_w = pts_cam @ Rc[i].T + tc[i]
            heights = pts_w @ normal_np + offset_m
            h_min = float(np.min(heights[jmask]))
            if h_min >= float(clearance_m) - 1e-6:
                continue
            # Aim 2 mm into the smooth zero-residual side of the ReLU boundary so x0 avoids the kink.
            deficit = (float(clearance_m) + 0.002) - h_min
            c_cam = pts_cam.mean(axis=0)
            c_world_dir = Rc[i] @ c_cam
            # Moving by `delta_cam = -lam * c_cam` raises signed height by `lam * (-c_world_dir @ normal_np)`.
            rate = float(-(c_world_dir @ normal_np))
            if rate > 1e-4:
                lam = min(0.60, deficit / rate)
                delta_cam = -lam * c_cam
            else:
                # Fallback: pure plane-normal lift expressed in camera frame when ray is nearly grazing.
                delta_cam = deficit * (Rc[i].T @ normal_np)
            slot = problem.hand[h, i]
            lo_v = np.asarray(problem.lo[slot], dtype=float)
            hi_v = np.asarray(problem.hi[slot], dtype=float)
            if np.all(np.isfinite(lo_v)) and np.all(np.isfinite(hi_v)):
                margin = 0.05 * (hi_v - lo_v)
                delta_cam = np.clip(delta_cam, lo_v + margin, hi_v - margin)
            if np.isfinite(delta_cam).all():
                init_corr[h, i] = delta_cam
    return init_corr


def _polygon_outside_distance_2d(points_xy, polygon_xy):
    """Vectorized Euclidean distance outside a simple 2D polygon (0.0 inside or on edge)."""
    pts = np.asarray(points_xy, dtype=float)
    poly = np.asarray(polygon_xy, dtype=float)
    orig_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    px = flat[:, 0]
    py = flat[:, 1]
    n_verts = len(poly)
    inside = np.zeros(len(flat), dtype=bool)
    min_dist_sq = np.full(len(flat), np.inf, dtype=float)
    for idx in range(n_verts):
        a = poly[idx]
        b = poly[(idx + 1) % n_verts]
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        crosses = (ay > py) != (by > py)
        if np.any(crosses):
            x_int = ax + (py[crosses] - ay) * (bx - ax) / (by - ay)
            inside[crosses] ^= px[crosses] < x_int
        abx = bx - ax
        aby = by - ay
        ab_sq = abx * abx + aby * aby
        if ab_sq <= 1e-30:
            dx = px - ax
            dy = py - ay
        else:
            t = np.clip(((px - ax) * abx + (py - ay) * aby) / ab_sq, 0.0, 1.0)
            dx = px - (ax + t * abx)
            dy = py - (ay + t * aby)
        dist_sq = dx * dx + dy * dy
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
    outside = np.where(inside, 0.0, np.sqrt(np.maximum(min_dist_sq, 0.0)))
    return outside.reshape(orig_shape)


def _build_hand_support_mask(problem, footprint_margin_m):
    """Select (hand, frame, joint) entries subject to tabletop half-space non-penetration."""
    shape = problem.hand_values.shape[:3]
    if 'plane' not in problem.a:
        return np.zeros(shape, dtype=bool), False
    plane_np = np.asarray(problem.a['plane'], dtype=float)
    pnorm = float(np.linalg.norm(plane_np[:3]))
    if pnorm <= 1e-12 or not np.isfinite(plane_np).all():
        return np.zeros(shape, dtype=bool), False
    normal_np = plane_np[:3] / pnorm
    d_u = float(plane_np[3] / pnorm)
    camera = np.asarray(problem.a['camera'], dtype=float)
    Rc = camera[:, :3, :3]
    cam_pos_u = camera[:, :3, 3]
    cam_height_u = cam_pos_u @ normal_np + d_u
    # Only enforce half-space non-penetration when the camera lies on the plane's free-space side.
    cam_above = cam_height_u > 1e-6
    base_valid = np.asarray(problem.hand_valid, dtype=bool) & cam_above[None, :]
    if not np.any(base_valid):
        return np.zeros(shape, dtype=bool), False

    alpha0 = float(problem.m['camera_scale_seed'])
    poly_m, basis_np, _ = resolve_support_footprint_polygon_xy(problem, alpha0)
    if poly_m is not None and basis_np is not None:
        ray_w = np.einsum('nab,hnjb->hnja', Rc, problem.hand_values)
        H_obs = ray_w + (cam_pos_u * alpha0)[None, :, None, :]
        obs_xy_m = H_obs @ basis_np.T
        in_vertical = _polygon_outside_distance_2d(obs_xy_m, poly_m) <= footprint_margin_m

        denom = ray_w @ normal_np
        ray_down = denom < -1e-6
        safe_denom = np.where(ray_down, denom, -1.0)
        t_u = np.where(ray_down, -cam_height_u[None, :, None] / safe_denom, -1.0)
        hit_u = cam_pos_u[None, :, None, :] + t_u[..., None] * ray_w
        hit_xy_m = (hit_u @ basis_np.T) * alpha0
        in_ray = ray_down & (t_u > 0.0) & (_polygon_outside_distance_2d(hit_xy_m, poly_m) <= footprint_margin_m)
        return base_valid[:, :, None] & (in_vertical | in_ray), True

    return np.broadcast_to(base_valid[:, :, None], shape).copy(), False


class TensorProblem:
    def __init__(self,p,device):
        dev=torch.device(device)
        if dev.type!='cuda':raise ValueError('Dense reference fitting requires CUDA; CPU solver removed')
        self._build(p,dev)

    def _build(self,p,device):
        self.p=p;self.device=torch.device(device);self.dtype=torch.float64
        def tensor(v,dtype=None):return torch.as_tensor(np.asarray(v),dtype=dtype or self.dtype,device=self.device)
        self.tensor=tensor;self.camera=tensor(p.a['camera']);self.K=tensor(p.a['K']);self.hand=tensor(p.hand_values)
        self.support_mesh=[tensor(p.a[f'support_mesh_{k}']) for k in range(len(p.scales))]
        self.time=tensor(p.a['time_s']);self.mesh=torch.stack([tensor(p.a[f'mesh_{k}']) for k in range(len(p.m['objects']))])
        self.scale_index=tensor([s.start for s in p.scales],torch.long);self.alpha_index=p.alpha.start
        self.pose_index=tensor([[[j for j in range(p.slots[k,i].start,p.slots[k,i].stop)] for i in range(p.n)] for k in range(len(p.scales))],torch.long)
        self.pose_valid=tensor([[(k,i) in p.slots for i in range(p.n)] for k in range(len(p.scales))],torch.bool)
        self.hand_index=tensor([[[j for j in range(p.hand[h,i].start,p.hand[h,i].stop)] for i in range(p.n)] for h in range(len(p.sides))],torch.long)
        self.hand_valid=tensor(p.hand_valid,torch.bool)
        self.ok=torch.tensor([o['object'] for o in p.m['observations']],device=self.device)
        self.ot=torch.tensor([o['time'] for o in p.m['observations']],device=self.device)
        observations=p.m['observations']
        contours=[p.a[row['key']] for row in observations]
        width=max(map(len,contours))
        points=np.zeros((len(contours),width,2))
        observed=np.zeros((len(contours),width),dtype=bool)
        for index,(row,contour) in enumerate(zip(observations,contours)):
            points[index,:len(contour)]=contour
            observed[index,:len(contour)]=p.a[row['key']+'_observed']
        self.obs=tensor(points)
        self.observed=tensor(observed,torch.bool)
        centers=tensor([row.get('mask_centroid_uv',contour.mean(0))
                        for row,contour in zip(observations,contours)])
        ray_pixels=torch.cat((centers,torch.ones_like(centers[:,:1])),dim=1)
        rays=torch.linalg.solve(self.K,ray_pixels.T).T
        self.seed_rays=rays/rays[:,2:3]
        self.distance_maps=tensor(np.stack([p.a[row['key']+'_distance'] for row in observations]))[:,None]
        self.occlusion_maps=tensor(np.stack([p.a[row['key']+'_occlusion'] for row in observations]))[:,None]
        self.extent=tensor(p.a['image_size_wh']-1)
        self.missing_distance=float(np.hypot(*p.a['image_size_wh']))
        self.meshes=[]
        for k in range(len(p.scales)):
            vertices=tensor(p.a[f'vertices_{k}'])
            corners=vertices[tensor(p.a[f'faces_{k}'],torch.long)]
            first,second,third=corners.unbind(1)
            edge1,edge2=second-first,third-first
            adjacency=tensor(p.a[f'edge_faces_{k}'],torch.long)
            endpoints=vertices[tensor(p.a[f'edges_{k}'],torch.long)]
            ids=tensor([i for i,row in enumerate(observations) if row['object']==k],torch.long)
            self.meshes.append((endpoints,adjacency,corners.mean(1),torch.cross(edge1,edge2,dim=-1),
                                torch.cat((first,edge1,edge2),dim=-1),ids))
        self.plane=tensor(p.a['plane']) if 'plane' in p.a else None
        self.visible=None
        self.support_bias={}
        self.support_temperature_m=.001
        self.motion={key:tensor(value,torch.long if key.endswith(('object','query','time')) else None)
                     for key,value in p.a.items() if key.startswith('motion_') and key in {
                         'motion_object','motion_query','motion_time','motion_D_U','motion_pose_weight',
                         'motion_point_object','motion_point_query','motion_point_time','motion_point_query_U',
                         'motion_point_target_U','motion_point_weight'}}
        self.x0=tensor(p.x0);self.lo=tensor(p.lo);self.hi=tensor(p.hi)
        self.bounded=torch.isfinite(self.lo)&torch.isfinite(self.hi)
        self.mid=torch.where(self.bounded,(self.lo+self.hi)/2,torch.zeros_like(self.lo))
        self.half=torch.where(self.bounded,(self.hi-self.lo)/2,torch.ones_like(self.lo))
        self.relations=[];roles=[o['id'] for o in p.m['objects']]
        for r in p.m['relations']:
            k=roles.index(r['subject'])
            j=roles.index(r['target']) if r['kind']!='supported_by' and 'target' in r else None
            ids=[i for i,f in enumerate(p.a['frame_id']) if r['frames'][0]<=f<=r['frames'][1] and (k,i) in p.slots and (j is None or (j,i) in p.slots)]
            self.relations.append((r,k,j,tensor(ids,torch.long)))
        self.visual=p.visual_fit
        self.photo_rgb=None
        self.contact_count=0
        if self.visual is not None:
            self.normals=torch.stack([tensor(p.a[f'mesh_normals_{k}']) for k in range(len(p.scales))])
            self.color=torch.stack([tensor(p.a[f'mesh_colors_{k}']) for k in range(len(p.scales))])
            self.color_valid=torch.stack([tensor(p.a[f'mesh_color_valid_{k}'],torch.bool) for k in range(len(p.scales))])
            self.contact_index=tensor(p.a['contact_indices'],torch.long)
            self.contact_count=len(self.contact_index)
            self.contact_pairs=tensor(p.a['contact_sample_pairs'],torch.long)
            self.contact_weight=tensor(p.a['contact_weights'])
            self.hand_contact_frame=torch.zeros_like(self.hand_valid)
            self.hand_contact_frame[self.contact_index[:,0],self.contact_index[:,2]]=True
            if 'photo_rgb' in p.a:
                self.photo_rgb=tensor(p.a['photo_rgb'],torch.uint8)
                self.photo_owned=tensor(p.a['photo_owned'],torch.bool)
        self.thin_axes_local=[thin_principal_axis(p.a[f'vertices_{k}'],p.a.get(f'faces_{k}')) for k in range(len(p.scales))]
        hs_cfg=p.m.get('hand_support_nonpenetration') or {}
        self.hand_support_clearance_m=float(hs_cfg.get('clearance_m',DEFAULT_HAND_SUPPORT_CLEARANCE_M))
        default_hs_sigma=min(float(p.cfg['support_sigma_m']),DEFAULT_HAND_SUPPORT_SIGMA_CAP_M)
        self.hand_support_sigma_m=float(hs_cfg.get('sigma_m',default_hs_sigma))
        hs_margin_m=float(hs_cfg.get('footprint_margin_m',DEFAULT_HAND_SUPPORT_FOOTPRINT_MARGIN_M))
        if not np.isfinite(self.hand_support_clearance_m) or not np.isfinite(self.hand_support_sigma_m) or self.hand_support_sigma_m<=0 or not np.isfinite(hs_margin_m) or hs_margin_m<0:
            raise ValueError('Invalid hand_support_nonpenetration settings')
        self.hand_support_alpha=torch.exp(self.x0[self.alpha_index]).detach()
        if bool(hs_cfg.get('enabled',True)) and self.plane is not None:
            hs_mask_np,self.hand_support_footprint_gated=_build_hand_support_mask(p,hs_margin_m)
            if bool(hs_cfg.get('ray_pullback_init',True)) and np.any(hs_mask_np):
                init_corr=_compute_hand_ray_pullback_init(p,hs_mask_np,self.hand_support_clearance_m)
                if np.any(init_corr!=0.0):
                    x0_mod=self.x0.clone()
                    x0_mod[self.hand_index]=tensor(init_corr)
                    self.x0=x0_mod
        else:
            hs_mask_np=np.zeros(p.hand_values.shape[:3],dtype=bool)
            self.hand_support_footprint_gated=False
        self.hand_support_mask=tensor(hs_mask_np,torch.bool)
        self.static_support_bases={}
        self.refresh_static_support_bases(self.x0)

    @torch.no_grad()
    def refresh_static_support_bases(self,x):
        self.static_support_bases.clear()
        if self.plane is None:
            return
        plane_normal=self.plane[:3].detach().cpu().numpy()
        poses=x[self.pose_index]
        seen=set()
        for r,k,_,ids in self.relations:
            if k in seen or not len(ids):
                continue
            if not self.p.m['objects'][k].get('static',False):
                continue
            if not is_structural_support_relation(self.p.m,r,k,True):
                continue
            seen.add(k)
            R_seed=rotation(poses[k,0,:3]).detach().cpu().numpy()
            base=detect_static_support_base(
                self.p.a[f'support_mesh_{k}'],
                self.p.a.get(f'faces_{k}'),
                R_seed,
                plane_normal,
            )
            if base is not None:
                self.static_support_bases[k]=dict(
                    normal_local=self.tensor(base['normal_local']),
                    points_local=self.tensor(base['points_local']),
                    center_local=self.tensor(base['center_local']),
                    meta=base,
                )

    def latent(self,x):
        normalized=((x-self.mid)/self.half).clamp(-1+1e-8,1-1e-8)
        return torch.where(self.bounded,torch.atanh(normalized),x)

    def parameters(self,z):return torch.where(self.bounded,self.mid+self.half*torch.tanh(z),z)

    def decode(self,x,*,exact=False):
        alpha=torch.exp(x[self.alpha_index]);scales=torch.exp(x[self.scale_index]);v=x[self.pose_index]
        R=rotation(v[...,:3]);t=v[...,3:];Rc=self.camera[:,:3,:3];tc=self.camera[:,:3,3]*alpha
        for relation,k,j,ids in self.relations:
            if not len(ids) or not is_structural_support_relation(self.p.m,relation,k,self.plane is not None):continue
            if self.p.m['objects'][k]['static']:ids=torch.nonzero(self.pose_valid[k]).ravel()
            plane=self.plane;normal=plane[:3];offset=plane[3]*alpha
            if self.p.m['objects'][k].get('static',False) and k in self.static_support_bases:
                n_unit=normal/torch.linalg.vector_norm(normal).clamp_min(1e-12)
                R_flat=_align_rotation_to_normal(R[k,ids[0]],self.static_support_bases[k]['normal_local'],-n_unit)
                R_adj=R.clone();R_adj[k,ids]=R_flat[None];R=R_adj
            bottom=torch.einsum('nab,vb->nva',R[k,ids],self.support_mesh[k])*scales[k]+t[k,ids,None]
            minimum=self.support_minimum(bottom@normal+offset,(k,tuple(r for r in relation['frames']),True),exact)
            adjusted=t.clone();adjusted[k,ids]=t[k,ids]-minimum[:,None]*normal;t=adjusted
        points=torch.einsum('knab,kvb->knva',R,self.mesh)*scales[:,None,None,None]+t[:,:,None]
        pc=torch.einsum('nba,knvb->knva',Rc,points-tc[None,:,None])
        h=self.hand+x[self.hand_index][:,:,None]
        H=torch.einsum('nab,hnjb->hnja',Rc,h)+tc[None,:,None]
        return alpha,scales,R,t,points,pc,h,H

    def project(self,p):
        uv=p@self.K.T;return uv[...,:2]/uv[...,2:].clamp_min(1e-5)

    def terms(self,x,*,exact=False):
        p=self.p;cfg=p.cfg;alpha,scales,R,t,points,pc,h,H=self.decode(x,exact=exact);terms={}
        def add(name,value):terms.setdefault(name,[]).append(value.reshape(-1))
        add('camera_scale_prior',(x[self.alpha_index]-self.x0[self.alpha_index])/cfg['scale_log_sigma'])
        add('object_scale_prior',(x[self.scale_index]-self.x0[self.scale_index])/cfg['scale_log_sigma'])
        silhouette, _ = self.silhouette_terms(R,t,alpha,scales)
        for name,value in silhouette.items():add(name,value/cfg['pixel_sigma'])
        add('positive_depth',torch.relu(.01-pc[self.ok,self.ot,:,2])/.01)
        add('hand_translation_prior',x[self.hand_index][self.hand_valid]/cfg['hand_shift_sigma_m'])
        fitting_projection_sigma=cfg['hand_projection_sigma_px']
        if self.contact_count:
            fitting_projection_sigma=torch.where(self.hand_contact_frame[self.hand_valid][:,None,None],
                self.tensor(self.visual['contact_projection_sigma_px']),self.tensor(fitting_projection_sigma))
        add('hand_projection_prior',(self.project(h[self.hand_valid])-self.project(self.hand[self.hand_valid]))/fitting_projection_sigma)
        if self.plane is not None and self.hand_support_mask.any():
            plane_norm=torch.linalg.vector_norm(self.plane[:3]).clamp_min(1e-12)
            normal=self.plane[:3]/plane_norm
            if exact:
                hand_height=H@normal+(self.plane[3]*alpha)/plane_norm
            else:
                # Hold outer-round camera scale fixed inside L-BFGS so tabletop non-penetration
                # lifts sunk hands along their camera rays instead of inflating global scene scale.
                alpha_ref=self.hand_support_alpha
                Rc=self.camera[:,:3,:3]
                tc_ref=self.camera[:,:3,3]*alpha_ref
                H_ref=torch.einsum('nab,hnjb->hnja',Rc,h)+tc_ref[None,:,None]
                hand_height=H_ref@normal+(self.plane[3]*alpha_ref)/plane_norm
            penetration=torch.relu(self.hand_support_clearance_m-hand_height)[self.hand_support_mask]
            add('hand_support_nonpenetration',penetration/self.hand_support_sigma_m)
        if self.contact_count:
            add('hand_object_contact_coupling',self.contact_terms(H,points,pc))
        if self.photo_rgb is not None:
            color,ownership=self.photo_terms(pc)
            add('visible_surface_photometric_rgb',color)
            add('photometric_ownership_retention',ownership)
        valid=torch.ones_like(self.hand_valid[:,1:]);dt=self.time[1:]-self.time[:-1]
        add('hand_correction_velocity',((x[self.hand_index][:,1:]-x[self.hand_index][:,:-1])/dt[None,:,None])[valid]/cfg['correction_speed_sigma_m_s'])
        for k,o in enumerate(p.m['objects']):
            if o['static']:continue
            valid=self.pose_valid[k,2:]&self.pose_valid[k,1:-1]&self.pose_valid[k,:-2]
            velocity=(t[k,1:]-t[k,:-1])/dt[:,None];mean_dt=(dt[1:]+dt[:-1])/2
            add('object_acceleration',((velocity[1:]-velocity[:-1])/mean_dt[:,None])[valid]/cfg['object_acceleration_sigma_m_s2'])
            omega=rotation_log(R[k,1:]@R[k,:-1].transpose(-1,-2))/dt[:,None]
            add('object_angular_acceleration',((omega[1:]-omega[:-1])/mean_dt[:,None])[valid]/cfg['angular_acceleration_sigma_rad_s2'])
        motion=self.motion
        if motion['motion_object'].numel():
            k,q,i=motion['motion_object'],motion['motion_query'],motion['motion_time']
            relative=R[k,i]@R[k,q].transpose(-1,-2)
            translation=t[k,i]-(relative@t[k,q,:,None]).squeeze(-1)
            expected=motion['motion_D_U'];weight=motion['motion_pose_weight'].sqrt()
            add('motion_relative_translation',(translation-alpha*expected[:,:3,3])*weight[:,None]/cfg['motion_translation_sigma_m'])
            add('motion_relative_rotation',rotation_log(relative@expected[:,:3,:3].transpose(-1,-2))*weight[:,None]/cfg['motion_rotation_sigma_rad'])
        if motion['motion_point_object'].numel():
            k,q,i=motion['motion_point_object'],motion['motion_point_query'],motion['motion_point_time']
            relative=R[k,i]@R[k,q].transpose(-1,-2)
            translated=(relative@(alpha*motion['motion_point_query_U']-t[k,q])[:,:,None]).squeeze(-1)+t[k,i]
            add('motion_3d_point',(translated-alpha*motion['motion_point_target_U'])*motion['motion_point_weight'].sqrt()[:,None]/cfg['motion_point_sigma_m'])
        for r,k,j,ids in self.relations:
            if not len(ids):continue
            kind=r['kind'];a=points[k,ids]
            if kind=='supported_by':
                plane=self.plane;support=torch.einsum('nab,vb->nva',R[k,ids],self.support_mesh[k])*scales[k]+t[k,ids,None]
                height=self.support_minimum(support@plane[:3]+plane[3]*alpha,
                    (k,tuple(r['frames']),False),exact)
                add('support_height',height/cfg['support_sigma_m'])
                if (self.p.m['objects'][k].get('static',False)
                        and is_structural_support_relation(self.p.m,r,k,True)
                        and k in self.static_support_bases):
                    base=self.static_support_bases[k]
                    normal=plane[:3]/torch.linalg.vector_norm(plane[:3]).clamp_min(1e-12)
                    rel_local=base['points_local']-base['center_local'][None]
                    world_rel=(rel_local@R[k,ids[0]].T)*scales[k]
                    coplanar_h=(world_rel@normal).unsqueeze(0).expand(len(ids),-1)
                    add('support_coplanar',coplanar_h/cfg['support_sigma_m'])
            elif kind=='inside_region':
                hs=self.tensor(p.m['object_definitions'][j]['halfspaces_local'])
                local=torch.einsum('nba,nvb->nva',R[j,ids],a-t[j,ids,None])/scales[j]
                add('containment',torch.relu(local@hs[:,:3].T+hs[:,3])*scales[j]/r.get('sigma_m',.01))
            elif kind=='separate':
                d=torch.cdist(a,points[j,ids],compute_mode='donot_use_mm_for_euclid_dist').flatten(1).amin(-1)
                add('separation',torch.relu(r['min_gap_m']-d)/r.get('sigma_m',.01))
            elif kind=='depth_order':
                pixel=self.tensor(r['uv']);pa=pc[k,ids];pb=pc[j,ids]
                ia=(self.project(pa)-pixel).square().sum(-1).argmin(-1);ib=(self.project(pb)-pixel).square().sum(-1).argmin(-1)
                row=torch.arange(len(ids),device=self.device)
                add('depth_order',torch.relu(pa[row,ia,2]-pb[row,ib,2]+r.get('margin_m',0))/r.get('sigma_m',.01))
        return {k:torch.cat(v) for k,v in terms.items()}

    def contact_terms(self,H,points,pc):
        hand,entity,frame,obs=self.contact_index.unbind(-1)
        world=H[hand,frame][:,self.contact_pairs].mean(2)
        source=self.project(self.hand[hand,frame][:,self.contact_pairs].mean(2))
        surface=points[entity,frame]
        surface_uv=self.project(pc[entity,frame])
        visible=self.visible['surface'][obs]
        d=contact_distance(world,surface,source,surface_uv,visible,
            sigma_px=self.visual['contact_pixel_sigma'],temperature_m=self.visual['contact_softmin_temperature_m'])
        keep=(self.contact_weight>0)&visible.any(-1,keepdim=True)
        return (d*self.contact_weight.sqrt())[keep]/self.visual['contact_sigma_m']

    def photo_terms(self,pc):
        visible=self.visible['photo']
        uv=self.project(pc[self.ok,self.ot])
        indices=torch.arange(len(self.ot),device=self.device)
        sampled,coverage=sample_owned_colors(self.photo_rgb,self.photo_owned,self.ot,indices,uv,self.extent)
        scale=self.visual['photo_rgb_sigma']
        delta=(sampled-self.color[self.ok])*coverage.clamp_min(torch.finfo(coverage.dtype).eps).sqrt()[...,None]
        # A sample anchored to owned pixels cannot improve by slipping behind an
        # occluder during the inner solve. No foreign pixel becomes a color target.
        return delta[visible]/scale,(1-coverage[visible])/scale

    def support_minimum(self,height,key,exact):
        if exact:
            return height.amin(-1)
        tau=self.support_temperature_m
        return -tau*torch.logsumexp(-height/tau,dim=-1)+self.support_bias[key]

    @torch.no_grad()
    def freeze_support(self,x):
        alpha=torch.exp(x[self.alpha_index]);scales=torch.exp(x[self.scale_index])
        self.hand_support_alpha=alpha.detach()
        poses=x[self.pose_index]
        R=rotation(poses[...,:3]);t=poses[...,3:]
        self.support_bias.clear()
        for r,k,_,ids in self.relations:
            if r['kind']!='supported_by' or not len(ids):
                continue
            structural=is_structural_support_relation(self.p.m,r,k,self.plane is not None)
            scopes=[(False,ids)]
            if structural:
                frames=torch.nonzero(self.pose_valid[k]).ravel() if self.p.m['objects'][k]['static'] else ids
                scopes.append((True,frames))
            for projection,frames in scopes:
                surface=torch.einsum('nab,vb->nva',R[k,frames],self.support_mesh[k])*scales[k]+t[k,frames,None]
                height=surface@self.plane[:3]+self.plane[3]*alpha
                tau=self.support_temperature_m
                self.support_bias[(k,tuple(r['frames']),projection)]=height.amin(-1)+tau*torch.logsumexp(-height/tau,dim=-1)

    @torch.no_grad()
    def visible_edge_points(self,k,R,t,alpha,scale,frames):
        """Collect the same contour candidates in batch, then test FP64 rays."""
        cfg=self.p.silhouette
        endpoints,adj,centers,normal,triangles,_=self.meshes[k]
        camera=self.camera[frames,:3,3]*alpha
        origins=torch.bmm(R.transpose(1,2),(camera-t)[...,None]).squeeze(-1)/scale
        facing=((centers[None]-origins[:,None])*normal).sum(-1)
        present=adj>=0
        signs=facing[:,adj.clamp_min(0)]
        outline=(((signs<0)&present).any(-1)&((signs>=0)&present).any(-1))|(present.sum(-1)==1)
        cumulative=outline.cumsum(-1)
        per_edge=cfg['edge_samples_per_edge']; cap=cfg['max_edge_samples']
        total=cumulative[:,-1]*per_edge
        columns=torch.arange(cap,device=self.device)[None]
        if cap>1:
            # Match the existing CUDA linspace endpoint convention.
            step=(total-1).to(torch.float32)[:,None]/(cap-1)
            sampled=torch.where(columns<cap//2,step*columns,
                (total-1).to(torch.float32)[:,None]-step*(cap-1-columns)).long()
            ordinal=torch.where((total>cap)[:,None],sampled,columns)
        else:
            ordinal=columns.expand(len(total),-1)
        order=torch.searchsorted(cumulative,ordinal//per_edge,right=True)
        selected=endpoints[order.clamp_max(len(endpoints)-1)]
        fraction=((ordinal%per_edge).to(self.dtype)+.5)/per_edge
        samples=selected[:,:,0]+fraction[...,None]*(selected[:,:,1]-selected[:,:,0])
        valid=columns<total[:,None]
        occluded=_hidden(origins,samples,valid,triangles,
            cfg['self_occlusion_tolerance_m']/scale,cfg['triangle_chunk_size'])
        return samples,valid&~occluded

    def project_observations(self,local,R,t,alpha,scales):
        return self.project_rows(local,R[self.ok,self.ot],t[self.ok,self.ot],alpha,scales[self.ok,None,None],self.ot)

    def project_rows(self,local,R,t,alpha,scale,frames):
        world=torch.bmm(local,R.transpose(1,2))*scale+t[:,None]
        camera=self.camera[frames]
        points=torch.bmm(world-camera[:,None,:3,3]*alpha,camera[:,:3,:3])
        return self.project(points),points[...,2]

    def visible_mesh_samples(self,k,R,t,alpha,scale,frames):
        """Exact camera-depth visibility, separate from image occluder ownership."""
        camera=self.camera[frames,:3,3]*alpha
        origin=torch.bmm(R.transpose(1,2),(camera-t)[...,None]).squeeze(-1)/scale
        samples=self.mesh[k].expand(len(frames),-1,-1)
        toward_camera=((origin[:,None]-samples)*self.normals[k]).sum(-1)>0
        _,depth=self.project_rows(samples,R,t,alpha,scale,frames)
        front=toward_camera&(depth>1e-5)
        cfg=self.p.silhouette
        return front&~_hidden(origin,samples,front,self.meshes[k][4],
            cfg['self_occlusion_tolerance_m']/scale,cfg['triangle_chunk_size'])

    def seed_support(self,k,frames):
        support=torch.zeros_like(frames,dtype=torch.bool)
        if self.plane is None:
            return support
        for relation,subject,_,ids in self.relations:
            if subject==k and relation['kind']=='supported_by':
                if is_structural_support_relation(self.p.m,relation,k,True) and self.p.m['objects'][k]['static']:
                    return torch.ones_like(support)
                support|=torch.isin(frames,ids)
        return support

    def orientation_seed_centers(self,k,rotations,translation,alpha,scale,observations):
        source_frames=self.ot[observations]
        support=self.seed_support(k,source_frames)
        bottom=None
        if self.plane is not None and support.any():
            projection=rotations.transpose(-1,-2)@self.plane[:3]
            bottom=(projection@self.support_mesh[k].T*scale).amin(-1)
        return align_seed_centers(translation.expand(rotations.shape[0],-1,-1),
            self.camera[source_frames],self.seed_rays[observations],alpha,
            plane=self.plane if bottom is not None else None,support=support,bottom=bottom)

    def orientation_seed_scores(self,k,rotations,translation,alpha,scale,observations):
        """Score all orientations on every selected source-bound camera view."""
        scores,counts=[],[]
        batch=self.p.silhouette['frame_batch_size']
        for start in range(0,len(observations),batch):
            frames=slice(start,start+batch)
            score,count=self.orientation_seed_batch(k,rotations[:,frames],translation[frames],
                                                    alpha,scale,observations[frames])
            scores.append(score)
            counts.append(count)
        return torch.cat(scores,dim=1).mean(-1),torch.cat(counts,dim=1)

    def orientation_seed_batch(self,k,rotations,translation,alpha,scale,observations):
        count,frames=rotations.shape[:2]
        source_frames=self.ot[observations]
        r=rotations.flatten(0,1)
        aligned,_=self.orientation_seed_centers(k,rotations,translation,alpha,scale,observations)
        t=aligned.flatten(0,1)
        frames_repeated=source_frames.repeat(count)
        obs_repeated=observations.repeat(count)
        loss=lambda value: (1+value.square()).sqrt()-1
        edges,visible=self.visible_edge_points(k,r,t,alpha,scale,frames_repeated)
        uv,depth=self.project_rows(edges,r,t,alpha,scale,frames_repeated)
        grid=(uv/self.extent*2-1).reshape(count,frames,-1,2).transpose(0,1)
        allowed=F.grid_sample(self.occlusion_maps[observations],grid,mode='nearest',
                              padding_mode='zeros',align_corners=True)[:,0].transpose(0,1).flatten(0,1)<.5
        visible&=allowed&(depth>1e-5)&(uv>=0).all(-1)&(uv<=self.extent).all(-1)
        observed=self.observed[obs_repeated]
        distance=torch.cdist(self.obs[obs_repeated],uv,compute_mode='donot_use_mm_for_euclid_dist')
        forward=distance.masked_fill(~visible[:,None],torch.inf).amin(-1).clamp_max(self.missing_distance)
        reverse=F.grid_sample(self.distance_maps[observations],grid,padding_mode='border',
                              align_corners=True)[:,0].transpose(0,1).flatten(0,1)
        reverse_valid=visible&observed.any(-1,keepdim=True)
        pixel_sigma=self.p.cfg['pixel_sigma']
        contour=((loss(forward/pixel_sigma)*observed).sum(-1)+(loss(reverse/pixel_sigma)*reverse_valid).sum(-1))
        contour=contour/(observed.sum(-1)+reverse_valid.sum(-1)).clamp_min(1)
        photo=contour.new_zeros((count,frames))
        photo_count=torch.zeros_like(photo,dtype=torch.long)
        if self.photo_rgb is not None and self.color_valid[k].any():
            local=self.mesh[k].expand(len(r),-1,-1)
            visible=self.visible_mesh_samples(k,r,t,alpha,scale,frames_repeated)
            uv,_=self.project_rows(local,r,t,alpha,scale,frames_repeated)
            sampled,coverage=sample_owned_colors(self.photo_rgb,self.photo_owned,frames_repeated,obs_repeated,uv,self.extent)
            visible&=self.color_valid[k]&(coverage>=1-8*torch.finfo(coverage.dtype).eps)
            photo_count=visible.sum(-1).reshape(count,frames)
            maximum=photo_count.amax(0)
            photo_sigma=self.visual['photo_rgb_sigma']
            difference=loss((sampled-self.color[k])/photo_sigma).mean(-1)
            photo=(difference*visible).sum(-1).reshape(count,frames)
            # Score every hypothesis on the same amount of available color
            # evidence. Hiding a colored surface cannot produce a better match.
            missing=loss(uv.new_tensor(1/photo_sigma))
            photo=(photo+missing*(maximum-photo_count))/maximum.clamp_min(1)
        return contour.reshape(count,frames)+photo,photo_count

    @torch.no_grad()
    def select_rotation_seeds(self,x):
        if self.visual is None:
            return x,[]
        result=x.clone()
        alpha=torch.exp(x[self.alpha_index]);scales=torch.exp(x[self.scale_index])
        poses=x[self.pose_index]
        baseline=rotation(poses[...,:3])
        receipts=[]
        rows=self.p.m['observations']
        for k,obj in enumerate(self.p.m['objects']):
            candidates=sorted((i for i,row in enumerate(rows) if row['object']==k),
                              key=lambda i:rows[i]['time'])
            if not candidates:
                continue
            frame_indices=np.array([rows[i]['time'] for i in candidates])
            source_ids=self.p.a['frame_id'][frame_indices]
            anchor,=np.flatnonzero(source_ids==obj['layout_source_frame'])
            area=self.p.a['object_mask_area'][k,frame_indices]
            contour_visible=self.observed[candidates].sum(-1).cpu().numpy()
            quality=np.sqrt(area/max(1,np.quantile(area,.9)))
            quality*=contour_visible/np.maximum(1,contour_visible.max())
            selected=diverse_views(self.p.a['time_s'][frame_indices],
                baseline[k,frame_indices].cpu().numpy(),self.p.a['camera'][frame_indices,:3,:3],
                quality,int(anchor))
            observations=self.tensor(np.array(candidates)[selected],torch.long)
            frames=self.ot[observations]
            local=self.tensor(self.p.a[f'local_rotation_hypotheses_{k}'])
            rotations=baseline[k,frames][None]@local[:,None]
            score,count=self.orientation_seed_scores(k,rotations,poses[k,frames,3:],alpha,scales[k],observations)
            support=self.seed_support(k,frames)
            source_frames=self.p.a['frame_id'][frames.cpu().numpy()]
            decision=select_supported_rotation_hypothesis(
                score.detach().cpu().numpy(),
                rotations.detach().cpu().numpy(),
                None if self.plane is None else self.plane[:3].detach().cpu().numpy(),
                support.detach().cpu().numpy(),
                self.thin_axes_local[k],
                resting_pose=obj.get('resting_pose','unknown'),
                source_frames=source_frames,
            )
            best=decision['hypothesis']
            pose_count=1 if obj['static'] else self.p.n
            slots=self.pose_index[k,:pose_count,:3]
            corrected=baseline[k,:len(slots)]@local[best]
            result[slots]=rotation_log(corrected)
            if support.any():
                # Use the selected rotation for all RGB-observed support frames.
                # Free-flight and manipulated translations keep the MoSE3 seed.
                all_observations=self.tensor(candidates,torch.long)
                all_frames=self.ot[all_observations]
                mask=self.seed_support(k,all_frames)
                all_observations=all_observations[mask]
                all_frames=all_frames[mask]
                aligned,_=self.orientation_seed_centers(k,(baseline[k,all_frames]@local[best])[None],
                    poses[k,all_frames,3:],alpha,scales[k],all_observations)
                if obj['static']:
                    result[self.pose_index[k,0,3:]]=aligned[0].median(dim=0).values
                else:
                    result[self.pose_index[k,all_frames,3:]]=aligned[0]
            _,coincident=self.orientation_seed_centers(k,rotations[best:best+1],poses[k,frames,3:],
                                                        alpha,scales[k],observations)
            receipts.append(dict(entity=obj['id'],layout_source_frame=obj['layout_source_frame'],
                scored_source_frames=source_frames.tolist(),
                supported_source_frames=source_frames[support.cpu().numpy()].tolist(),
                exact_support_centroid_source_frames=source_frames[coincident[0].cpu().numpy()].tolist(),
                frame_selection='temporal coverage and MoSE3 world / camera-relative rotational diversity',
                center_alignment='observed mask centroid ray and candidate-specific lowest-point support',
                hypothesis=best,hypotheses=len(local),rotation_local=local[best].cpu().tolist(),
                robust_costs=score.cpu().tolist(),visible_photo_samples=count[best].cpu().tolist(),
                propagation='constant local right action on layout/MoSE3 world rotation track; preserves relative rotations',
                resting_pose=decision['resting_pose'],
                used_supported_frames=decision['used_supported_frames'],
                candidate_thin_axis_support_angles_deg=decision['candidate_thin_axis_support_angles_deg'],
                candidate_upright_angles_deg=decision['candidate_upright_angles_deg'],
                compatible_hypotheses=decision['compatible_hypotheses'],
                global_best_hypothesis=decision['global_best_hypothesis'],
                global_best_cost=decision['global_best_cost'],
                selected_cost=decision['selected_cost'],
                rgb_score_gap=decision['rgb_score_gap'],
                orientation_conflict=decision['orientation_conflict'],
                selection_reason=decision['selection_reason']))
        self.refresh_static_support_bases(result)
        return result,receipts

    @torch.no_grad()
    def freeze_visibility(self,x):
        self.freeze_support(x)
        alpha,scales,R,t,*_=self.decode(x,exact=True)
        cap=self.p.silhouette['max_edge_samples']
        points=torch.zeros((len(self.ok),cap,3),device=self.device,dtype=self.dtype)
        valid=torch.zeros((len(self.ok),cap),device=self.device,dtype=torch.bool)
        use_surface=self.contact_count or self.photo_rgb is not None
        surface=torch.zeros((len(self.ok),self.mesh.shape[1]),device=self.device,dtype=torch.bool) if use_surface else None
        for k,(*_,indices) in enumerate(self.meshes):
            if len(indices):
                frames=self.ot[indices]
                local,keep=self.visible_edge_points(k,R[k,frames],t[k,frames],alpha,scales[k],frames)
                points[indices]=local;valid[indices]=keep
                if use_surface:
                    surface[indices]=self.visible_mesh_samples(k,R[k,frames],t[k,frames],alpha,scales[k],frames)
        uv,depth=self.project_observations(points,R,t,alpha,scales)
        grid=uv/self.extent*2-1
        occluded=F.grid_sample(self.occlusion_maps,grid[:,None],mode='nearest',padding_mode='zeros',
                                align_corners=True)[:,0,0]>.5
        valid &= (depth>1e-5)&(uv>=0).all(-1)&(uv<=self.extent).all(-1)&~occluded
        # Compress ragged visibility rows once per outer round.
        cumulative=valid.cumsum(-1)
        count=cumulative[:,-1]
        columns=torch.arange(max(1,int(count.max().item())),device=self.device)
        gather=torch.searchsorted(cumulative,columns[None].expand(len(count),-1).contiguous(),right=True)
        local=points.gather(1,gather.clamp_max(cap-1)[...,None].expand(-1,-1,3))
        result=dict(edges=local,edge_valid=columns<count[:,None])
        if use_surface:
            result['surface']=surface
        if self.photo_rgb is not None:
            uv,_=self.project_observations(self.mesh[self.ok],R,t,alpha,scales)
            _,coverage=sample_owned_colors(self.photo_rgb,self.photo_owned,self.ot,
                torch.arange(len(self.ot),device=self.device),uv,self.extent)
            result['photo']=surface&self.color_valid[self.ok]&(coverage>=1-8*torch.finfo(coverage.dtype).eps)
        return result

    def silhouette_terms(self,R,t,alpha,scales):
        points,visible=self.visible['edges'],self.visible['edge_valid']
        uv,_=self.project_observations(points,R,t,alpha,scales)
        grid=uv/self.extent*2-1
        with torch.no_grad():
            distance=torch.cdist(self.obs,uv,compute_mode='donot_use_mm_for_euclid_dist')
            distance.masked_fill_(~visible[:,None],torch.inf)
            closest=distance.argmin(-1)
        chosen=uv.gather(1,closest[...,None].expand(-1,-1,2))
        # The derivative of the selected distance is the cdist minimum's derivative.
        forward=torch.linalg.vector_norm(self.obs-chosen,dim=-1)
        forward=torch.where(visible.any(-1,keepdim=True),forward,self.missing_distance)
        reverse=F.grid_sample(self.distance_maps,grid[:,None],mode='bilinear',padding_mode='border',
                              align_corners=True)[:,0,0]
        reverse_valid=visible&self.observed.any(-1,keepdim=True)
        square_sum=(forward.square()*self.observed).sum(-1)+(reverse.square()*reverse_valid).sum(-1)
        count=self.observed.sum(-1)+reverse_valid.sum(-1)
        row_error=torch.where(count>0,(square_sum/count.clamp_min(1)).sqrt(),torch.inf)
        errors=torch.full((len(self.p.scales),self.p.n),torch.inf,device=self.device,dtype=self.dtype)
        errors[self.ok,self.ot]=row_error
        return dict(observed_to_model_contour_px=forward[self.observed],
                    model_to_visible_contour_px=reverse[reverse_valid]),errors

    def confidence(self,x):
        """Engineering weights; the original observation masks remain independent."""
        with torch.no_grad():
            alpha,scales,R,t,_,_,hand,_=self.decode(x,exact=True)
            _,object_error=self.silhouette_terms(R,t,alpha,scales)
            hand_error=(self.project(hand)-self.project(self.hand)).square().sum(-1).mean(-1).sqrt()
            hand_error=torch.where(self.hand_valid,hand_error,torch.full_like(hand_error,float('inf')))
            cfg=self.p.confidence
            weights=self.tensor([cfg[k] for k in ('visibility_weight','reprojection_weight','interpolation_weight')]);weights/=weights.sum()
            result={}
            for name,area,error,span in (
                ('hand',self.p.a['hand_mask_area'],hand_error,self.p.hand_span),
                ('object',self.p.a['object_mask_area'],object_error,np.stack([self.p.a[f'motion_interpolation_span_s_{k}'] for k in range(len(scales))]))):
                area=self.tensor(area);denom=torch.quantile(area,cfg['visibility_area_quantile'],dim=1).clamp_min(1)
                visibility=(area/denom[:,None]).clamp(0,1)
                reprojection=torch.exp(-error/cfg['reprojection_scale_px'])
                interpolation=torch.exp(-self.tensor(span)/cfg['interpolation_scale_s'])
                factors=torch.stack([visibility,reprojection,interpolation],-1)
                confidence=torch.prod(factors.pow(weights),dim=-1).clamp(0,1)
                for key,value in (('confidence',confidence),('visibility_fraction',visibility),
                                  ('reprojection_error_px',error),('reprojection_confidence',reprojection),
                                  ('interpolation_confidence',interpolation)):
                    result[name+'_'+key]=value.cpu().numpy()
            return result

    def loss(self,x,*,exact=False):
        return sum((torch.sqrt(1+v.square())-1).sum() for v in self.terms(x,exact=exact).values())

    def report(self,x):
        with torch.no_grad():return {k:dict(count=v.numel(),rms=float(v.square().mean().sqrt().cpu()),max_abs=float(v.abs().max().cpu())) for k,v in self.terms(x,exact=True).items() if v.numel()}

    @torch.no_grad()
    def materialize_structural_rotations(self,x):
        if self.plane is None or not self.static_support_bases:
            return x
        out=x.clone()
        _,_,R,*_=self.decode(out,exact=True)
        for k in self.static_support_bases:
            if self.p.m['objects'][k].get('static',False):
                out[self.pose_index[k,0,:3]]=rotation_log(R[k,0:1])[0]
        return out

    @torch.no_grad()
    def support_clearance_report(self,x):
        """Measure signed clearance and bottom-surface coplanarity for every supported_by entity."""
        if self.plane is None:
            return {}
        alpha,scales,R,t,*_=self.decode(x,exact=True)
        plane_norm=torch.linalg.vector_norm(self.plane[:3]).clamp_min(1e-12)
        normal=self.plane[:3]/plane_norm
        offset=(self.plane[3]*alpha)/plane_norm
        plane_entity=(self.p.m.get('plane_fit') or {}).get('entity_id')
        grouped={}
        for r,k,_,ids in self.relations:
            if r['kind']!='supported_by' or not len(ids):
                continue
            entry=grouped.setdefault(k,dict(
                intervals=[],
                frame_ids=set(),
                support_entity=r.get('target') or plane_entity,
                structural=False,
            ))
            entry['intervals'].append([int(r['frames'][0]),int(r['frames'][1])])
            if is_structural_support_relation(self.p.m,r,k,True):
                entry['structural']=True
            eval_ids=torch.nonzero(self.pose_valid[k]).ravel() if self.p.m['objects'][k].get('static',False) else ids
            entry['frame_ids'].update(int(i) for i in eval_ids.detach().cpu().tolist())
        report={}
        for k,entry in grouped.items():
            obj=self.p.m['objects'][k]
            fids=self.tensor(sorted(entry['frame_ids']),torch.long)
            if not len(fids):
                continue
            verts=self.support_mesh[k]
            world_verts=torch.einsum('nab,vb->nva',R[k,fids],verts)*scales[k]+t[k,fids,None]
            heights=world_verts@normal+offset
            per_frame_min=heights.amin(dim=-1)
            min_clear=float(per_frame_min.amin().cpu())
            max_clear=float(per_frame_min.amax().cpu())
            thin_local=self.tensor(self.thin_axes_local[k])
            world_thin=torch.einsum('nab,b->na',R[k,fids],thin_local)
            thin_angle=float(torch.rad2deg(torch.arccos((world_thin@normal).abs().clamp(0.0,1.0))).mean().cpu())
            base=self.static_support_bases.get(k)
            if base is None:
                R_eval=R[k,fids[0]].detach().cpu().numpy()
                detected=detect_static_support_base(
                    self.p.a[f'support_mesh_{k}'],
                    self.p.a.get(f'faces_{k}'),
                    R_eval,
                    normal.detach().cpu().numpy(),
                )
                if detected is not None:
                    base=dict(
                        normal_local=self.tensor(detected['normal_local']),
                        points_local=self.tensor(detected['points_local']),
                    )
            if base is not None:
                base_world=torch.einsum('nab,vb->nva',R[k,fids],base['points_local'])*scales[k]+t[k,fids,None]
                base_h=base_world@normal+offset
                max_spread=float((base_h.amax(dim=-1)-base_h.amin(dim=-1)).amax().cpu())
                world_base_n=torch.einsum('nab,b->na',R[k,fids],base['normal_local'])
                tilt_deg=float(torch.rad2deg(torch.arccos((-(world_base_n@normal)).clamp(-1.0,1.0))).mean().cpu())
            else:
                q_lo=torch.quantile(heights,0.05,dim=-1)
                max_spread=float((q_lo-per_frame_min).amax().cpu())
                tilt_deg=None
            report[obj['id']]=dict(
                entity=obj['id'],
                static=bool(obj.get('static',False)),
                support_entity=entry['support_entity'],
                frame_intervals=entry['intervals'],
                structural_projection=bool(entry['structural']),
                visual_min_signed_clearance_m=min_clear,
                visual_max_signed_clearance_m=max_clear,
                visual_max_bottom_spread_m=max_spread,
                tilt_deg=tilt_deg,
                thin_axis_support_angle_deg=thin_angle,
            )
        return report


def solve_tensor(prepared,output,device='cuda:0',iterations=800):
    if torch.device(device).type!='cuda':raise ValueError('Reference fitting has one CUDA path')
    if type(iterations) is not int or iterations<1:raise ValueError('Positive iteration budget required')
    prepared=Path(prepared);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    if str(device).startswith('cuda'):
        import os
        proof=Path(os.environ.get('JOINT_RGB_ADMISSION','/nonexistent'))
        rec=json.loads(proof.read_text())
        if rec.get('status')!='RUNNING' or Path(rec.get('output','')).resolve()!=out.resolve():raise ValueError('owned GPU admission required')
        if rec.get('schema')=='trajectory.gpu_lease.v1':
            from compute_resources import validate_active
            validate_active(rec,out)
            if not rec['exclusive']:
                torch.cuda.set_per_process_memory_fraction(rec['reserved_mib']/rec['total_mib'],device)
    m=json.loads((prepared/'INPUT.json').read_text())
    if sha(prepared/'INPUT.npz')!=m['arrays_sha256']:raise ValueError('prepared input changed')
    p=Problem(m,load_npz(prepared/'INPUT.npz'));tp=TensorProblem(p,device)
    if tp.device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    rounds=min(8,iterations)
    remaining=iterations
    round_limit=32
    evaluations=0
    actual_iterations=0
    exact_costs=[]
    best,seed_receipts=tp.select_rotation_seeds(tp.x0)
    tp.visible=tp.freeze_visibility(best)
    with torch.no_grad():
        initial=float(tp.loss(best,exact=True))
    initial_terms=tp.report(best)
    best_cost=initial
    best_visible=tp.visible
    x=best
    for outer in range(rounds):
        steps=min(round_limit,remaining)
        if not steps:
            break
        z=tp.latent(x).detach().requires_grad_(True)
        optimizer=torch.optim.LBFGS([z],max_iter=steps,max_eval=steps*2,history_size=10,
            line_search_fn='strong_wolfe',tolerance_grad=1e-6,tolerance_change=1e-9)
        def closure():
            nonlocal evaluations
            optimizer.zero_grad()
            loss=tp.loss(tp.parameters(z))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite frozen-visibility objective')
            loss.backward()
            evaluations+=1
            return loss
        optimizer.step(closure)
        used=int(optimizer.state[z]['n_iter'])
        actual_iterations+=used
        remaining-=used
        x=tp.parameters(z).detach()
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite CUDA pose fit')
        tp.visible=tp.freeze_visibility(x)
        with torch.no_grad():
            cost=float(tp.loss(x,exact=True))
        exact_costs.append(cost)
        print(json.dumps(dict(visibility_round=outer+1,exact_cost=cost,
                              wall_seconds=time.monotonic()-start)),flush=True)
        prior=best_cost
        if cost<best_cost:
            best,best_cost,best_visible=x,cost,tp.visible
        if used==0 or (cost<prior and (prior-cost)/max(1.,abs(prior))<=1e-4):
            break
    x=tp.materialize_structural_rotations(best)
    tp.visible=best_visible
    terms=tp.report(x)
    support_clearance=tp.support_clearance_report(x)
    confidence=tp.confidence(x)
    torch.cuda.synchronize()
    stats=dict(solver_success=best_cost<initial,status='finished_exact_visibility_validation',
        message='L-BFGS fitting is not a physical success or accuracy certificate',
        nfev=evaluations,iterations=actual_iterations,visibility_rounds=len(exact_costs),
        round_exact_costs=exact_costs,wall_seconds=time.monotonic()-start,
        backend='torch_'+tp.device.type,
        objective='visible_contour_contact_photo_se3_batched_v4' if tp.visual else 'visible_bidirectional_mesh_contour_se3_batched_v3',
        initial_cost=initial,final_cost=best_cost,initial_terms=initial_terms,final_terms=terms,
        support_clearance_report=support_clearance,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        numerical_boundary='FP64 exact outer visibility and final support, batched CUDA objective and autograd')
    if tp.visual is not None:
        stats.update(rotation_seed_selection=seed_receipts,visual_contact_frames=tp.contact_count,
                     visible_photo_points=int(tp.visible['photo'].sum()) if tp.photo_rgb is not None else 0)
    return export_result(p,x.cpu().numpy(),prepared,out,stats,confidence)
