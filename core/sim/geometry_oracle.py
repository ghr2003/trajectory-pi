"""Collision-geometry distance, separate from visible material witnesses.

CUDA support mapping uses actual MuJoCo primitive dimensions/convex mesh hulls.
GJK distance and EPA penetration are bounded iterative queries; degeneracy and
nonconvergence remain unknown. Native geomDistance is an explicit exact fallback
for selected samples, never a silent claim that all geometry ran on CUDA.
"""
import itertools
import math
import numpy as np
from .common import GateError, digest


class GeometryOracle:
    VERSION='mujoco-shapes-batched-gjk-epa-witness-v4'
    def __init__(self,scene):
        self.scene=scene;self.model=scene.m;self._geometry_cache={};self._index_cache={};self._pair_layout_cache={}
        self.identity=digest(dict(scene=scene.identity,version=self.VERSION))

    def _id(self,value):
        if isinstance(value,str):value=int(value) if value.isdigit() else self.model.geom(value).id
        if type(value) is not int or not 0<=value<self.model.ngeom:raise GateError('unknown_collision_geom')
        return value

    def describe(self):
        import mujoco
        return dict(version=self.VERSION,identity=self.identity,
            gpu_shapes=['sphere','capsule','box','ellipsoid','cylinder','convex_mesh','plane_convex'],
            native_shapes='installed MuJoCo mj_geomDistance collision support',
            nonconvex_visual_meshes='material evidence only, never signed collision geometry',
            geoms=[dict(id=i,name=self.model.geom(i).name,body_id=int(self.model.geom_bodyid[i]),
                type=mujoco.mjtGeom(int(self.model.geom_type[i])).name,collision_enabled=bool(self.model.geom_contype[i] or self.model.geom_conaffinity[i])) for i in range(self.model.ngeom)])

    def native_pair(self,geom_a,geom_b,*,distance_limit_m=math.inf,data=None):
        import mujoco
        a,b=self._id(geom_a),self._id(geom_b);points=np.zeros(6)
        try:
            distance=float(mujoco.mj_geomDistance(self.model,self.scene.d if data is None else data,a,b,float(distance_limit_m),points))
            known=math.isfinite(distance) and distance<distance_limit_m
            v=points[3:]-points[:3];norm=np.linalg.norm(v)
            return dict(distance_m=distance if known else None,known=known,closest_points_world_m=points.reshape(2,3).tolist() if known else None,
                normal_world=(v/norm).tolist() if known and norm>1e-12 else None,backend='mujoco_native_geomDistance',
                error_bound_m=None,support='native_collision_geometry',reason=None if known else 'outside_query_limit_or_unsupported')
        except (ValueError,RuntimeError) as exc:
            return dict(distance_m=None,known=False,backend='mujoco_native_geomDistance',reason=str(exc),error_bound_m=None)

    def native_distance(self,poses,pairs,*,distance_limit_m=math.inf):
        """Explicit native query at selected generated poses, with no physics steps.

        This is a CPU fallback for unsupported/degenerate CUDA queries. It uses a
        separate MjData and changes only the world geometry transforms consulted
        by mj_geomDistance; the actual scene state is untouched.
        """
        import mujoco
        import torch as t
        from scipy.spatial.transform import Rotation
        first=next(iter(poses.values()))[0];device=first.device if hasattr(first,'device') else 'cpu'
        shape=tuple(first.shape[:-1]);count=math.prod(shape)
        values={bid:(np.asarray(pos.detach().cpu() if hasattr(pos,'detach') else pos,dtype='float64').reshape(count,3),
                     np.asarray(rot.detach().cpu() if hasattr(rot,'detach') else rot,dtype='float64').reshape(count,3,3)) for bid,(pos,rot) in poses.items()}
        required={self._id(p[k]) for p in pairs for k in ('geom_a','geom_b')}
        local_rot={g:Rotation.from_quat(np.asarray(self.model.geom_quat[g])[[1,2,3,0]]).as_matrix() for g in required}
        data=mujoco.MjData(self.model);rows=[]
        for pair in pairs:
            a,b=self._id(pair['geom_a']),self._id(pair['geom_b']);distance=[];known=[];normal=[];reasons=[];points=[]
            for i in range(count):
                for gid in (a,b):
                    body=int(self.model.geom_bodyid[gid]);position,rotation=values[body]
                    data.geom_xpos[gid]=position[i]+rotation[i]@self.model.geom_pos[gid]
                    data.geom_xmat[gid]=(rotation[i]@local_rot[gid]).reshape(9)
                result=self.native_pair(a,b,distance_limit_m=distance_limit_m,data=data)
                distance.append(result['distance_m'] if result['known'] else float('nan'));known.append(result['known'])
                axis=result.get('normal_world') or [0.,0.,0.]
                # For penetration, the witness displacement points against the
                # direction in which translating B increases signed separation.
                normal.append([-x for x in axis] if result['known'] and result['distance_m']<0 else axis)
                witness=result.get('closest_points_world_m')
                points.append(witness if witness is not None else [[math.nan]*3,[math.nan]*3])
                reasons.append(result.get('reason'))
            rows.append(dict(pair_id=pair['pair_id'],distance=t.tensor(distance,device=device,dtype=t.float64).reshape(shape),
                known=t.tensor(known,device=device,dtype=t.bool).reshape(shape),normal=t.tensor(normal,device=device,dtype=t.float64).reshape(shape+(3,)),
                closest_points_world_m=t.tensor(points,device=device,dtype=t.float64).reshape(shape+(2,3)),
                backend='mujoco_native_geomDistance_selected_pose_fallback',distance_kind='signed_distance',error_bound_m=None,
                continuous_path_proven=False,physics_steps=0,reason=sorted({r for r in reasons if r}),identity=self.identity))
        return rows

    def _constant(self,key,value,t,device,dtype):
        key=(str(device),str(dtype),key)
        if key not in self._index_cache:self._index_cache[key]=t.tensor(value,device=device,dtype=dtype)
        return self._index_cache[key]

    def _shape(self,gid,poses,t,device,dtype):
        from scipy.spatial.transform import Rotation
        m=self.model;body=int(m.geom_bodyid[gid]);position,rotation=poses[body]
        position=t.as_tensor(position,device=device,dtype=dtype);rotation=t.as_tensor(rotation,device=device,dtype=dtype)
        shape=position.shape[:-1]
        if rotation.shape!=shape+(3,3):raise GateError('geometry_pose_layout')
        key=(gid,str(device),str(dtype))
        if key not in self._geometry_cache:
            typ=int(m.geom_type[gid]);mesh=int(m.geom_dataid[gid]) if typ==7 else None;vertices=None
            if mesh is not None:
                begin=int(m.mesh_vertadr[mesh]);count=int(m.mesh_vertnum[mesh])
                vertices=self._constant(('mesh',mesh),np.asarray(m.mesh_vert[begin:begin+count]).tolist(),t,device,dtype)
            self._geometry_cache[key]=dict(type=typ,mesh=mesh,vertices=vertices,
                local=t.tensor(np.asarray(m.geom_pos[gid]),device=device,dtype=dtype),
                local_rotation=t.tensor(Rotation.from_quat(np.asarray(m.geom_quat[gid])[[1,2,3,0]]).as_matrix(),device=device,dtype=dtype),
                size=t.tensor(np.asarray(m.geom_size[gid]),device=device,dtype=dtype))
        static=self._geometry_cache[key]
        center=position+(rotation@static['local'][...,None]).squeeze(-1);world_rotation=rotation@static['local_rotation']
        return dict(type=static['type'],mesh=static['mesh'],center=center.reshape(-1,3),rotation=world_rotation.reshape(-1,3,3),
            size=static['size'].expand(center.numel()//3,-1),vertices=static['vertices'],shape=shape)

    @staticmethod
    def _subset(shape,indices):
        return {k:(v[indices] if k in ('center','rotation','size','mesh_index') else v) for k,v in shape.items()}

    @staticmethod
    def _support(shape,direction,t):
        d=(shape['rotation'].transpose(-1,-2)@direction[...,None]).squeeze(-1)
        n=t.linalg.vector_norm(d,dim=-1,keepdim=True).clamp_min(1e-30);size=shape['size'];typ=shape['type']
        if typ==2:point=d/n*size[:,:1]
        elif typ==3:
            point=d/n*size[:,:1];point=point+t.stack((t.zeros_like(d[:,0]),t.zeros_like(d[:,0]),t.where(d[:,2]>=0,size[:,1],-size[:,1])),-1)
        elif typ==6:point=t.where(d>=0,size,-size)
        elif typ==4:point=size.square()*d/t.linalg.vector_norm(size*d,dim=-1,keepdim=True).clamp_min(1e-30)
        elif typ==5:
            xy=d[:,:2]/t.linalg.vector_norm(d[:,:2],dim=-1,keepdim=True).clamp_min(1e-30)*size[:,:1]
            point=t.cat((xy,t.where(d[:,2:]>=0,size[:,1:2],-size[:,1:2])),-1)
        elif typ==7:
            if 'vertex_bank' in shape:
                bank=shape['vertex_bank'];mesh=shape['mesh_index']
                scores=t.bmm(bank[mesh],d[:,:,None]).squeeze(-1)
                indices=scores.argmax(-1);point=bank[mesh,indices]
            else:
                vertices=shape['vertices'];indices=(d@vertices.T).argmax(-1);point=vertices[indices]
        else:raise GateError('unsupported_geometry:gpu_type_'+str(typ))
        return shape['center']+(shape['rotation']@point[...,None]).squeeze(-1)

    @staticmethod
    def _tetra_weights(vertices,t,tolerance):
        base=vertices[...,0,:];u=vertices[...,1,:]-base;v=vertices[...,2,:]-base;w=vertices[...,3,:]-base
        vw=t.linalg.cross(v,w);det=(u*vw).sum(-1);valid=det.abs()>tolerance**3
        safe=t.where(valid,det,t.ones_like(det));rhs=-base
        a=(rhs*vw).sum(-1)/safe;b=(u*t.linalg.cross(rhs,w)).sum(-1)/safe;c=(u*t.linalg.cross(v,rhs)).sum(-1)/safe
        weights=t.stack((1-a-b-c,a,b,c),-1)
        return weights,valid&t.isfinite(weights).all(-1)

    def _closest(self,simplex,t,tolerance):
        """All simplex faces are batched by dimension; no per-face SVD/host sync."""
        B,N,_=simplex.shape;best=t.full((B,),float('inf'),device=simplex.device,dtype=simplex.dtype)
        point=t.zeros((B,3),device=simplex.device,dtype=simplex.dtype);weights=t.zeros((B,N),device=simplex.device,dtype=simplex.dtype)
        for width in range(1,min(N,4)+1):
            indices=self._constant(('simplex_faces',N,width),list(itertools.combinations(range(N),width)),t,simplex.device,t.long)
            vertices=simplex[:,indices];base=vertices[:,:,0]
            if width==1:
                w=t.ones(vertices.shape[:-1],device=simplex.device,dtype=simplex.dtype);valid=t.ones(w.shape[:-1],device=simplex.device,dtype=t.bool)
            elif width==2:
                edge=vertices[:,:,1]-base;denom=(edge*edge).sum(-1);valid=denom>tolerance**2
                alpha=-(edge*base).sum(-1)/t.where(valid,denom,t.ones_like(denom));w=t.stack((1-alpha,alpha),-1)
            elif width==3:
                u=vertices[:,:,1]-base;v=vertices[:,:,2]-base;aa=(u*u).sum(-1);bb=(v*v).sum(-1);ab=(u*v).sum(-1)
                det=aa*bb-ab.square();valid=det>tolerance**4;safe=t.where(valid,det,t.ones_like(det));ru=-(u*base).sum(-1);rv=-(v*base).sum(-1)
                alpha=(bb*ru-ab*rv)/safe;beta=(aa*rv-ab*ru)/safe;w=t.stack((1-alpha-beta,alpha,beta),-1)
            else:w,valid=self._tetra_weights(vertices,t,tolerance)
            valid &= (w>=-tolerance).all(-1)
            candidate=(vertices*w[...,None]).sum(-2);norm=candidate.square().sum(-1)
            costs=t.where(valid&t.isfinite(norm),norm,t.full_like(norm,float('inf')));cost,selected=costs.min(-1)
            row=t.arange(B,device=simplex.device);selected_point=candidate[row,selected];selected_weights=w[row,selected]
            full=t.zeros_like(weights).scatter(1,indices[selected],selected_weights);use=cost<best
            point=t.where(use[:,None],selected_point,point);weights=t.where(use[:,None],full,weights);best=t.minimum(best,cost)
        return point,weights

    def _round_pair(self,a,b,t,tolerance):
        """Analytic closest points of sphere/capsule swept line segments."""
        def endpoints(shape):
            half=shape['size'][:,1:2] if shape['type']==3 else 0.
            axis=shape['rotation'][:,:,2]*half
            return shape['center']-axis,shape['center']+axis
        p,q=endpoints(a);r,s=endpoints(b);u=q-p;v=s-r;w=p-r
        aa=(u*u).sum(-1);ee=(v*v).sum(-1);bb=(u*v).sum(-1);cc=(u*w).sum(-1);ff=(v*w).sum(-1)
        denom=aa*ee-bb*bb
        sa=t.where(denom>tolerance**4,(bb*ff-cc*ee)/denom.clamp_min(tolerance**4),t.zeros_like(aa)).clamp(0,1)
        tb=t.where(ee>tolerance**2,(bb*sa+ff)/ee.clamp_min(tolerance**2),t.zeros_like(ee))
        sa=t.where(tb<0,(-cc/aa.clamp_min(tolerance**2)).clamp(0,1),sa)
        sa=t.where(tb>1,((bb-cc)/aa.clamp_min(tolerance**2)).clamp(0,1),sa)
        sa=t.where(aa<=tolerance**2,t.zeros_like(sa),sa)
        tb=t.where(aa<=tolerance**2,(ff/ee.clamp_min(tolerance**2)).clamp(0,1),tb.clamp(0,1))
        sa=t.where(ee<=tolerance**2,(-cc/aa.clamp_min(tolerance**2)).clamp(0,1),sa)
        ca=p+sa[:,None]*u;cb=r+tb[:,None]*v;delta=cb-ca;length=t.linalg.vector_norm(delta,dim=-1)
        normal=delta/length[:,None].clamp_min(tolerance)
        # At coincident segment witnesses, choose a valid separating direction:
        # perpendicular to both crossing axes, or to the parallel capsule axis.
        # A fixed X axis may lie along a capsule and is not a contact normal.
        base=t.where((aa>=ee)[:,None],u,v)
        coordinate=t.eye(3,device=base.device,dtype=base.dtype)[base.abs().argmin(-1)]
        perpendicular=t.linalg.cross(base,coordinate)
        crossing=t.linalg.cross(u,v)
        fallback=t.where((crossing.square().sum(-1)>tolerance**4)[:,None],crossing,perpendicular)
        fallback=fallback/t.linalg.vector_norm(fallback,dim=-1,keepdim=True).clamp_min(t.finfo(base.dtype).tiny)
        fallback=t.where(((aa+ee)<=tolerance**2)[:,None],t.tensor([1.,0.,0.],device=base.device,dtype=base.dtype),fallback)
        normal=t.where((length<=tolerance)[:,None],fallback,normal)
        exact=length-a['size'][:,0]-b['size'][:,0]
        plane=(delta*normal.detach()).sum(-1)-a['size'][:,0]-b['size'][:,0]
        value=plane+(exact-plane).detach()
        return value,normal,t.stack((ca+normal*a['size'][:,:1],cb-normal*b['size'][:,:1]),1)

    def _gjk(self,a,b,t,max_iterations,tolerance,control=None,*,initial_direction=None):
        direction=b['center']-a['center'] if initial_direction is None else initial_direction
        direction=t.where(t.linalg.vector_norm(direction,dim=-1,keepdim=True)>1e-12,direction,t.tensor([1.,0.,0.],device=direction.device,dtype=direction.dtype))
        simplex_a=self._support(a,direction,t)[:,None,:];simplex_b=self._support(b,-direction,t)[:,None,:]
        simplex=simplex_a-simplex_b;point=simplex[:,0];B=len(point)
        device=point.device
        active_idx=t.arange(B,device=device)
        active=t.ones(B,device=device,dtype=t.bool)
        intersect=t.zeros_like(active)
        finished=t.zeros_like(active_idx)
        final_point=t.empty_like(point)
        final_simplex=t.empty((B,4,3),device=device,dtype=point.dtype)
        final_a=t.empty_like(final_simplex);final_b=t.empty_like(final_simplex)
        final_intersect=t.empty_like(active);final_finished=t.empty_like(active_idx)
        for iteration in range(max_iterations):
            distance=t.linalg.vector_norm(point,dim=-1);inside=active&(distance<=tolerance)
            intersect |= inside
            vertex_a=self._support(a,-point,t);vertex_b=self._support(b,point,t);vertex=vertex_a-vertex_b
            gap=(point*point).sum(-1)-(point*vertex).sum(-1)
            converged=active&(gap<=tolerance*distance.clamp_min(tolerance))
            finished=t.where(inside|converged,iteration+1,finished)
            active &= ~(inside|converged)
            previous_simplex=simplex;previous_a=simplex_a;previous_b=simplex_b
            simplex=t.cat((simplex,vertex[:,None,:]),1)
            simplex_a=t.cat((simplex_a,vertex_a[:,None,:]),1);simplex_b=t.cat((simplex_b,vertex_b[:,None,:]),1)
            next_point,weights=self._closest(simplex,t,tolerance)
            point=t.where(active[:,None],next_point,point)
            # Match legacy vertex order, including zero-weight ties. Freeze completed
            # rows and pad with the final vertex to preserve the exact EPA seed.
            count=min(4,simplex.shape[1]);indices=weights.topk(count,dim=1).indices
            selector=indices[:,:,None].expand(-1,-1,3)
            def retain(values,previous):
                return t.where(active[:,None,None],values.gather(1,selector),self._pad_simplex(previous,count,t))
            simplex=retain(simplex,previous_simplex)
            simplex_a=retain(simplex_a,previous_a);simplex_b=retain(simplex_b,previous_b)
            last_round=iteration+1==max_iterations
            if iteration==2 or (iteration and iteration%4==0) or last_round:
                # One dynamic-index synchronization per wave. Write through in original
                # row order before dropping inactive rows from all narrowphase tensors.
                final_point[active_idx]=point
                final_simplex[active_idx]=self._pad_simplex(simplex,4,t)
                final_a[active_idx]=self._pad_simplex(simplex_a,4,t)
                final_b[active_idx]=self._pad_simplex(simplex_b,4,t)
                final_intersect[active_idx]=intersect;final_finished[active_idx]=finished
                remaining=active.nonzero(as_tuple=True)[0]
                if not len(remaining) or last_round:break
                if len(remaining)<len(active_idx):
                    active_idx=active_idx[remaining]
                    a,b=self._subset(a,remaining),self._subset(b,remaining)
                    point=point[remaining];simplex=simplex[remaining]
                    simplex_a=simplex_a[remaining];simplex_b=simplex_b[remaining]
                    intersect=intersect[remaining];finished=finished[remaining];active=active[remaining]
        iterations=iteration+1
        count=min(4,iterations+1)
        if not len(remaining):
            # The last packed wave can execute masked rounds after the original stop.
            iterations=int(final_finished.max())
            count=min(4,iterations)
        simplex=final_simplex[:,:count];simplex_a=final_a[:,:count];simplex_b=final_b[:,:count]
        distance=t.linalg.vector_norm(final_point,dim=-1)
        normal=-final_point/distance[:,None].clamp_min(tolerance)
        _,weights=self._closest(simplex,t,tolerance)
        witnesses=t.stack(((simplex_a*weights[:,:,None]).sum(1),(simplex_b*weights[:,:,None]).sum(1)),1)
        return distance,normal,final_finished>0,final_intersect,simplex,iterations,(simplex_a,simplex_b),witnesses

    @staticmethod
    def _pad_simplex(vertices,count,t):
        missing=count-vertices.shape[1]
        return t.cat((vertices,vertices[:,-1:].expand(-1,missing,-1)),1) if missing else vertices

    def _epa_seed(self,a,b,simplex,t,tolerance,simplex_witnesses,control=None,*,workspace=None):
        """Use GJK witnesses and local face normals to seed the penetration hull."""
        B=len(a['center']);device=a['center'].device;dtype=a['center'].dtype
        seed=t.zeros((B,4,3),device=device,dtype=dtype);seed_a=t.zeros_like(seed);seed_b=t.zeros_like(seed);valid=t.zeros(B,device=device,dtype=t.bool)
        if simplex.shape[1]==4:
            weights,rank=self._tetra_weights(simplex,t,tolerance);valid=rank&(weights>=-tolerance).all(-1)
            seed=t.where(valid[:,None,None],simplex,seed)
            seed_a=t.where(valid[:,None,None],simplex_witnesses[0],seed_a);seed_b=t.where(valid[:,None,None],simplex_witnesses[1],seed_b)
        pending=t.nonzero(~valid,as_tuple=False).flatten()
        if not len(pending):return seed,valid,seed_a,seed_b
        order=[(1.,1.,1.),(-1.,-1.,1.),(-1.,1.,-1.),(1.,-1.,-1.)]
        order += [d for d in itertools.product((-1.,0.,1.),repeat=3) if any(d) and d not in order]
        # World axes alone can miss a shallow oblique overlap. A GJK triangle
        # near the origin identifies the local directions on both sides.
        width=simplex.shape[1]
        directions=self._constant('epa_seed_directions',order,t,device,dtype).expand(len(pending),-1,-1)
        if width>=3:
            face_indices=self._constant(('epa_simplex_faces',width),list(itertools.combinations(range(width),3)),t,device,t.long)
            p,q,r=simplex[pending][:,face_indices].unbind(2)
            normal=t.linalg.cross(q-p,r-p)
            directions=t.cat((normal,-normal,directions),1)
        count=directions.shape[1]
        repeated=pending.repeat_interleave(count);aa=self._subset(a,repeated);bb=self._subset(b,repeated)
        directions=directions.reshape(-1,3)
        supports_a=self._support(aa,directions,t).reshape(len(pending),count,3)
        supports_b=self._support(bb,-directions,t).reshape(len(pending),count,3)
        vertices_a=t.cat((simplex_witnesses[0][pending],supports_a),1)
        vertices_b=t.cat((simplex_witnesses[1][pending],supports_b),1)
        vertices=vertices_a-vertices_b
        del aa,bb,repeated,directions
        vertex_count=width+count
        total_combinations=math.comb(vertex_count,4)
        first_count=min(64,total_combinations)
        fast_key=('epa_seed_first',vertex_count)
        full_key=('epa_seed_tetrahedra',vertex_count)
        fast=self._index_cache.get((str(device),str(t.long),fast_key))
        if fast is None:
            fast=self._constant(fast_key,list(itertools.islice(
                itertools.combinations(range(vertex_count),4),first_count)),t,device,t.long)
        full=None
        available,memory=workspace if workspace is not None else self._workspace(t,device)
        found=t.zeros(len(pending),device=device,dtype=t.bool)
        begin=0;chunk_index=0
        while begin<total_combinations:
            unresolved=t.nonzero(~found,as_tuple=False).flatten()
            if not len(unresolved):break
            bytes_per_combination=len(unresolved)*8*(4*3+4*3+4+12)
            if available<bytes_per_combination:raise GateError('insufficient_gpu_workspace_for_epa_seed')
            if begin<first_count:
                combinations=fast
            else:
                if full is None:
                    full=self._index_cache.get((str(device),str(t.long),full_key))
                    if full is None:
                        full=self._constant(full_key,list(itertools.combinations(range(vertex_count),4)),t,device,t.long)
                combinations=full
            width=min(len(combinations)-begin,available//bytes_per_combination,max(1,(512*1024**2)//max(1,len(unresolved)*4*3*8)))
            selection_bank=combinations[begin:begin+width]
            if control:control(dict(kernel='epa_seed',solver_iteration=chunk_index,solver_iterations=chunk_index+math.ceil((total_combinations-begin)/width),active_samples=len(unresolved),seed_combination_batch_size=width,completed_seed_combinations=begin,**memory))
            candidates=vertices[unresolved][:,selection_bank]
            weights,rank=self._tetra_weights(candidates,t,tolerance);inside=rank&(weights>=-tolerance).all(-1)
            ok=inside.any(-1);first=inside.to(t.int64).argmax(-1);chosen=candidates[t.arange(len(unresolved),device=device),first]
            indices=pending[unresolved];seed[indices]=t.where(ok[:,None,None],chosen,seed[indices]);valid[indices]|=ok;found[unresolved]|=ok
            selection=selection_bank[first]
            rows=unresolved[:,None]
            seed_a[indices]=t.where(ok[:,None,None],vertices_a[rows,selection],seed_a[indices])
            seed_b[indices]=t.where(ok[:,None,None],vertices_b[rows,selection],seed_b[indices])
            begin+=width;chunk_index+=1
            del candidates,weights,rank,inside,ok,first,chosen
        return seed,valid,seed_a,seed_b

    def _epa(self,a,b,simplex,t,tolerance,max_iterations,simplex_witnesses,control=None,*,workspace=None):
        """Tensor EPA across samples/pairs, including face and horizon topology."""
        seed,active,seed_a,seed_b=self._epa_seed(a,b,simplex,t,tolerance,simplex_witnesses,control,workspace=workspace)
        B=len(seed);device=seed.device;dtype=seed.dtype;V=4+max_iterations;F=4+2*max_iterations
        final_distance=t.full((B,),float('nan'),device=device,dtype=dtype)
        final_normal=t.zeros((B,3),device=device,dtype=dtype)
        final_known=t.zeros(B,device=device,dtype=t.bool)
        final_witnesses=t.full((B,2,3),float('nan'),device=device,dtype=dtype)
        active_idx=active.nonzero(as_tuple=True)[0]
        if not len(active_idx):return final_distance,final_normal,final_known,1,final_witnesses
        if len(active_idx)<B:
            a,b=self._subset(a,active_idx),self._subset(b,active_idx)
            seed,seed_a,seed_b=seed[active_idx],seed_a[active_idx],seed_b[active_idx]
        B=len(active_idx)
        active=t.ones(B,device=device,dtype=t.bool)
        vertices=t.zeros((B,V,3),device=device,dtype=dtype);vertices[:,:4]=seed
        vertices_a=t.zeros_like(vertices);vertices_b=t.zeros_like(vertices);vertices_a[:,:4]=seed_a;vertices_b[:,:4]=seed_b
        vertex_valid=t.zeros((B,V),device=device,dtype=t.bool);vertex_valid[:,:4]=True
        faces=t.zeros((B,F,3),device=device,dtype=t.long)
        faces[:,:4]=self._constant('epa_initial_faces',[(0,1,2),(0,3,1),(0,2,3),(1,3,2)],t,device,t.long)
        face_valid=t.zeros((B,F),device=device,dtype=t.bool);face_valid[:,:4]=True
        distance=final_distance[active_idx];normal_out=final_normal[active_idx]
        known=final_known[active_idx];witnesses=final_witnesses[active_idx]
        # The metric error limit governs convergence. Hull visibility and vertex
        # identity need floating-point resolution so shallow visible triangles
        # cannot leave holes or disconnect the horizon before convergence.
        scale=t.maximum(a['center'].abs().amax(-1)+b['center'].abs().amax(-1),
                       seed.abs().amax((1,2)))
        roundoff=scale.clamp_min(tolerance)*math.sqrt(t.finfo(dtype).eps)
        row=t.arange(B,device=device);order=t.arange(4*F,device=device)[None]
        for iteration in range(max_iterations):
            if iteration and iteration%4==0:
                final_distance[active_idx]=distance;final_normal[active_idx]=normal_out
                final_known[active_idx]=known;final_witnesses[active_idx]=witnesses
                remaining=active.nonzero(as_tuple=True)[0]
                if not len(remaining):break
                if len(remaining)<B:
                    active_idx=active_idx[remaining]
                    a,b=self._subset(a,remaining),self._subset(b,remaining)
                    vertices=vertices[remaining];vertices_a=vertices_a[remaining];vertices_b=vertices_b[remaining]
                    vertex_valid=vertex_valid[remaining];faces=faces[remaining];face_valid=face_valid[remaining]
                    distance=distance[remaining];normal_out=normal_out[remaining]
                    known=known[remaining];witnesses=witnesses[remaining]
                    roundoff=roundoff[remaining];active=active[remaining]
                    B=len(remaining);row=t.arange(B,device=device)
            tri=vertices[row[:,None,None],faces]
            normal=t.linalg.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0]);length=t.linalg.vector_norm(normal,dim=-1)
            bad=(face_valid&((length<tolerance**2)|~t.isfinite(length))).any(-1);active &= ~bad
            normal=normal/length[:,:,None].clamp_min(tolerance**2);signed=(normal*tri[:,:,0]).sum(-1);flip=signed<0
            normal=t.where(flip[:,:,None],-normal,normal);face_distance=signed.abs()
            nearest=t.where(face_valid,face_distance,t.full_like(face_distance,float('inf'))).argmin(-1)
            axis=normal[row,nearest];depth=face_distance[row,nearest]
            new_a=self._support(a,axis,t);new_b=self._support(b,-axis,t);new=new_a-new_b;gap=(new*axis).sum(-1)-depth
            converged=active&t.isfinite(gap)&(gap<=tolerance)
            _,weights=self._closest(tri[row,nearest],t,tolerance)
            face_ids=faces[row,nearest]
            point_a=(vertices_a[row[:,None],face_ids]*weights[:,:,None]).sum(1)
            point_b=(vertices_b[row[:,None],face_ids]*weights[:,:,None]).sum(1)
            witnesses=t.where(converged[:,None,None],t.stack((point_a,point_b),1),witnesses)
            distance=t.where(converged,-depth,distance);normal_out=t.where(converged[:,None],axis,normal_out);known |= converged;active &= ~converged
            duplicate=(vertex_valid&(t.linalg.vector_norm(vertices-new[:,None],dim=-1)<=roundoff[:,None])).any(-1)
            active &= ~duplicate&t.isfinite(gap)
            visible=face_valid&(((new[:,None]-tri[:,:,0])*normal).sum(-1)>roundoff[:,None])&active[:,None]
            oriented=t.where(flip[:,:,None],faces[:,:,[0,2,1]],faces)
            edge_a=oriented.reshape(B,3*F);edge_b=oriented[:,:,[1,2,0]].reshape(B,3*F)
            edge_valid=visible[:,:,None].expand(-1,-1,3).reshape(B,3*F)
            key=t.minimum(edge_a,edge_b)*V+t.maximum(edge_a,edge_b)
            counts=t.zeros((B,V*V),device=device,dtype=t.int32).scatter_add(1,key,edge_valid.to(t.int32))
            multiplicity=counts.gather(1,key);horizon=edge_valid&(multiplicity==1)
            remaining=face_valid&~visible;new_count=remaining.sum(-1)+horizon.sum(-1)
            topology_ok=horizon.any(-1)&~(edge_valid&(multiplicity>2)).any(-1)&(new_count<=F)
            active &= topology_ok
            idx=4+iteration;vertices[:,idx]=new;vertices_a[:,idx]=new_a;vertices_b[:,idx]=new_b;vertex_valid[:,idx]=active
            new_faces=t.stack((edge_a,edge_b,t.full_like(edge_a,idx)),-1)
            candidates=t.cat((faces,new_faces),1);candidate_valid=t.cat((remaining,horizon),1)
            packed=(order+t.where(candidate_valid,0,4*F)).argsort(-1)[:,:F]
            packed_faces=candidates.gather(1,packed[:,:,None].expand(-1,-1,3));packed_valid=candidate_valid.gather(1,packed)
            faces=t.where(active[:,None,None],packed_faces,faces);face_valid=t.where(active[:,None],packed_valid,face_valid)
        final_distance[active_idx]=distance;final_normal[active_idx]=normal_out
        final_known[active_idx]=known;final_witnesses[active_idx]=witnesses
        return final_distance,final_normal,final_known,iteration+1,final_witnesses

    def _pair_layout(self,pairs,t,device,dtype):
        """Cache immutable geometry/policy metadata, never a pose or a rejection.

        The oracle belongs to one immutable scene.  Including both clearance
        fields in the key prevents a different query policy reusing its bounds.
        """
        key=(str(device),str(dtype),tuple((p['geom_a'],p['geom_b'],
            float(p.get('clearance_m',0.)),float(p.get('allowed_penetration_m',0.))) for p in pairs))
        if key not in self._pair_layout_cache:
            ids=[(self._id(p['geom_a']),self._id(p['geom_b'])) for p in pairs]
            geoms=sorted({g for pair in ids for g in pair});slots={g:i for i,g in enumerate(geoms)}
            def shape_key(g):
                typ=int(self.model.geom_type[g])
                count=int(self.model.mesh_vertnum[int(self.model.geom_dataid[g])]) if typ==7 else 0
                # Mesh identity is data, not a scheduling barrier. Padding with
                # the last existing vertex preserves the exact support hull.
                return typ,1 << (count-1).bit_length() if count else 0
            self._pair_layout_cache[key]=dict(ids=ids,geoms=geoms,
                a=t.tensor([slots[a] for a,b in ids],device=device,dtype=t.long),
                b=t.tensor([slots[b] for a,b in ids],device=device,dtype=t.long),
                radius=t.tensor([float(self.model.geom_rbound[a])+float(self.model.geom_rbound[b]) for a,b in ids],device=device,dtype=dtype),
                threshold=t.tensor([max(0.,float(p.get('clearance_m',0.))-float(p.get('allowed_penetration_m',0.))) for p in pairs],device=device,dtype=dtype),
                bounded=t.tensor([int(self.model.geom_type[a])!=0 and int(self.model.geom_type[b])!=0 for a,b in ids],device=device,dtype=t.bool),
                group_keys=[(*shape_key(a),*shape_key(b)) for a,b in ids],mesh_banks={})
        return self._pair_layout_cache[key]

    def _mesh_bank(self,layout,key,side,shapes,t,device):
        """One immutable bank for each size bucket; poses stay per sample."""
        cache_key=(key,side)
        if cache_key not in layout['mesh_banks']:
            typ,width=(key[:2] if side==0 else key[2:])
            if typ!=7:return None
            geoms=sorted({pair[side] for pair,k in zip(layout['ids'],layout['group_keys']) if k==key})
            meshes={};lookup=t.full((len(layout['geoms']),),-1,device=device,dtype=t.long)
            slots={g:i for i,g in enumerate(layout['geoms'])};vertices=[]
            for g in geoms:
                shape=shapes[g];mesh=shape['mesh']
                if mesh not in meshes:
                    value=shape['vertices'];meshes[mesh]=len(vertices)
                    vertices.append(t.cat((value,value[-1:].expand(width-len(value),3)),0))
                lookup[slots[g]]=meshes[mesh]
            layout['mesh_banks'][cache_key]=(t.stack(vertices),lookup)
        return layout['mesh_banks'][cache_key]

    @staticmethod
    def _workspace(t,device):
        """Use available device memory, including this allocator's reusable cache.

        The pipeline acquires an exclusive physics/geometry lease. The existing
        2 GiB device reserve is left for driver/library work, not a small-card cap.
        Live tensors and allocations from other libraries are already in free.
        """
        free,total=t.cuda.mem_get_info(device)
        reusable=max(0,t.cuda.memory_reserved(device)-t.cuda.memory_allocated(device))
        headroom=2*1024**3
        available=max(0,int(free)+int(reusable)-headroom)
        return available,dict(device_total_bytes=int(total),device_free_bytes=int(free),
            allocator_reusable_bytes=int(reusable),workspace_available_bytes=available,
            driver_headroom_bytes=headroom,scheduling='available_vram_mesh_buckets')

    @staticmethod
    def _query_bytes(key,max_iterations):
        """Peak-shaped workspace estimate, in bytes per exact-query sample.

        Counts the actual support, seed and EPA tensor families. No candidate
        count cap, small warmup batch, probe run or automatic quota reduction.
        """
        ta,va,tb,vb=key;vertices=max(va,vb)
        if ta in (2,3) and tb in (2,3):return 8*128
        if ta==0 or tb==0:return 8*(4*vertices+128)
        # GJK has at most five simplex vertices before reducing to four. EPA
        # gets its own batch below; rare penetration must not cap all queries.
        support=8*(4*vertices+128)
        closest=8*(math.comb(5,3)*(9+6+3+12)+256)
        return max(support,closest)

    @staticmethod
    def _epa_bytes(key,max_iterations):
        vertices=max(key[1],key[3])
        V=4+max_iterations;F=4+2*max_iterations
        support=8*26*(4*vertices+48)
        topology=4*V*V+8*(V*4+F*120)
        # Seed combinations expand against their own available workspace.
        return max(support,topology)+8*256

    @staticmethod
    def _center_bounds(centers,layout,B,t,tolerance_m,include_normals,control):
        """Two-dimensional pair tiles; no retained broadphase autograd graph."""
        P=len(layout['ids']);dtype=centers.dtype;device=centers.device
        pair_tile=max(1,min(P,(512*1024**2)//max(1,B*3*centers.element_size())))
        bound=t.empty((P,B),device=device,dtype=dtype)
        normal=t.empty((P,B,3),device=device,dtype=dtype) if include_normals else None
        with t.no_grad():
            for p0 in range(0,P,pair_tile):
                p1=min(P,p0+pair_tile)
                delta=centers[layout['b'][p0:p1]]-centers[layout['a'][p0:p1]]
                length=t.linalg.vector_norm(delta,dim=-1)
                bound[p0:p1]=length-layout['radius'][p0:p1,None]
                if normal is not None:normal[p0:p1]=delta/length[:,:,None].clamp_min(tolerance_m)
                if control:control(dict(kernel='broadphase_tile',pair_begin=p0,pair_end=p1,pair_count=P,tile_bytes=delta.numel()*delta.element_size()))
        return bound,normal

    def distance(self,poses,pairs,backend='cuda',*,max_iterations=48,tolerance_m=1e-7,control=None,include_normals=True,include_witnesses=False,return_packed=False,retry_epa=False,sample_mask=None):
        if backend!='cuda':raise GateError('geometry_backend_requires_explicit_native_pair')
        if type(max_iterations) is not int or max_iterations<1 or not math.isfinite(tolerance_m) or tolerance_m<=0:raise GateError('invalid_geometry_solver_budget')
        import torch as t
        if not t.cuda.is_available():raise GateError('gpu_required_geometry')
        if not pairs:return []
        first=next(iter(poses.values()))[0];device=first.device if hasattr(first,'device') else 'cuda';dtype=t.float64
        if t.device(device).type!='cuda':raise GateError('gpu_required_geometry_poses')
        if control:control(dict(kernel='broadphase',pair_count=len(pairs)))
        layout=self._pair_layout(pairs,t,device,dtype);ids=layout['ids']
        shapes={g:self._shape(g,poses,t,device,dtype) for g in layout['geoms']}
        sample_shape=shapes[ids[0][0]]['shape'];B=math.prod(sample_shape);P=len(pairs)
        if any(s['shape']!=sample_shape for s in shapes.values()):raise GateError('geometry_pair_layout')
        if not B:raise GateError('empty_geometry_samples')
        # One table per unique geom, not a copy for every pair in a type group.
        tables={field:t.stack([shapes[g][field] for g in layout['geoms']]) for field in ('center','rotation')}
        tables['size']=t.stack([shapes[g]['size'][0] for g in layout['geoms']])
        bound,normal=self._center_bounds(tables['center'],layout,B,t,tolerance_m,include_normals,control)
        far=layout['bounded'][:,None]&t.isfinite(bound)&(bound>layout['threshold'][:,None]+tolerance_m)
        needed_samples=~far
        if sample_mask is not None:
            if sample_mask.shape!=(P,*sample_shape) or sample_mask.dtype!=t.bool or sample_mask.device!=t.device(device):
                raise GateError('geometry_sample_mask_layout')
            needed_samples &= sample_mask.reshape(P,B)
            far &= sample_mask.reshape(P,B)
        distance=bound.clone();distance.masked_fill_(~far,float('nan'));known=far.clone()
        exact_indices=[];exact_values=[]
        witnesses=t.full((P,B,2,3),float('nan'),device=device,dtype=dtype) if include_witnesses else None
        # One pair-level synchronization replaces an all-sample decision per pair.
        active_pairs=t.nonzero(needed_samples.any(-1),as_tuple=False).flatten().tolist();groups={}
        for pi in active_pairs:
            groups.setdefault(layout['group_keys'][pi],[]).append(pi)
        methods=['torch_cuda_bounding_sphere']*P;iterations=[1]*P;reasons=[None]*P
        available,memory=self._workspace(t,device)
        for group_index,(key,group) in enumerate(groups.items()):
            if control:control(dict(kernel='narrowphase_group',pair_index=min(group),pair_count=P,group_index=group_index,group_count=len(groups)))
            group_ids=t.tensor(group,device=device,dtype=t.long);needed=t.nonzero(needed_samples[group_ids].reshape(-1),as_tuple=False).flatten()
            banks=[self._mesh_bank(layout,key,side,shapes,t,device) for side in (0,1)]
            def gather(side,pair_indices,sample_indices):
                # A group shares a shape type/size bucket, not necessarily a mesh.
                slots=layout['a' if side==0 else 'b'][pair_indices]
                out=dict(shapes[ids[group[0]][side]])
                for field in ('center','rotation'):out[field]=tables[field][slots,sample_indices]
                out['size']=tables['size'][slots]
                if banks[side] is not None:
                    bank,lookup=banks[side];out.update(vertex_bank=bank,mesh_index=lookup[slots])
                return out
            bytes_per_sample=3*self._query_bytes(key,max_iterations)
            used_iterations=1;method='torch_cuda_batched_gjk_epa';reason=None
            begin=0;chunk_index=0;query_limit=len(needed)
            while begin<len(needed):
                if available<bytes_per_sample:raise GateError('insufficient_gpu_workspace_for_exact_geometry')
                support_workspace=max(512*1024**2,available//4)
                support_per_sample=max(24,max(1,key[1],key[3])*24)
                chunk_size=min(query_limit,len(needed)-begin,available//bytes_per_sample,max(1,support_workspace//support_per_sample))
                indices=needed[begin:begin+chunk_size];pair_indices=group_ids[indices//B];sample_indices=indices%B
                a=gather(0,pair_indices,sample_indices);b=gather(1,pair_indices,sample_indices);N=len(indices)
                def notify(value):
                    if control:
                        details=dict(memory);details.update(value)
                        control(dict(pair_index=min(group),pair_count=P,group_index=group_index,group_count=len(groups),sample_chunk=chunk_index,sample_chunks=chunk_index+math.ceil((len(needed)-begin)/chunk_size),completed_query_samples=begin,total_query_samples=len(needed),query_batch_size=N,estimated_bytes_per_sample=bytes_per_sample,**details))
                notify(dict(kernel='narrowphase_chunk',active_samples=N))
                ta,tb=a['type'],b['type'];it=1
                if ta in (2,3) and tb in (2,3):
                    value,axis,points=self._round_pair(a,b,t,tolerance_m);valid=t.isfinite(value);method='torch_cuda_batched_analytic_swept_segments'
                elif ta==0 or tb==0:
                    if ta==tb or (tb if ta==0 else ta) not in (2,3,4,5,6,7):
                        value=t.full((N,),float('nan'),device=device,dtype=dtype);axis=t.zeros((N,3),device=device,dtype=dtype);points=t.full((N,2,3),float('nan'),device=device,dtype=dtype);valid=t.zeros(N,device=device,dtype=t.bool);reason='unsupported_plane_geometry'
                    else:
                        plane,other=(a,b) if ta==0 else (b,a);axis=plane['rotation'][:,:,2];nearest=self._support(other,-axis,t)
                        value=((nearest-plane['center'])*axis).sum(-1)
                        plane_point=nearest-value[:,None]*axis
                        points=t.stack((plane_point,nearest) if ta==0 else (nearest,plane_point),1)
                        axis=axis if ta==0 else -axis;valid=t.isfinite(value);method='torch_cuda_batched_plane_support'
                elif ta in (2,3,4,5,6,7) and tb in (2,3,4,5,6,7):
                    detached=lambda s:{k:(v.detach() if hasattr(v,'detach') else v) for k,v in s.items()}
                    da,db=detached(a),detached(b)
                    try:
                        value,axis,valid,inside,simplex,it,simplex_points,points=self._gjk(da,db,t,max_iterations,tolerance_m,notify)
                    except t.OutOfMemoryError:
                        if N<=1:raise
                        available,memory=self._workspace(t,device)
                        query_limit=N//2
                        del a,b,da,db
                        continue
                    penetrating=t.nonzero(inside,as_tuple=False).flatten()
                    if len(penetrating):
                        value=value.clone();axis=axis.clone();valid=valid.clone();epa_begin=0
                        epa_bytes=3*self._epa_bytes(key,max_iterations);epa_limit=len(penetrating)
                        while epa_begin<len(penetrating):
                            if available<epa_bytes:raise GateError('insufficient_gpu_workspace_for_epa')
                            size=min(epa_limit,len(penetrating)-epa_begin,available//epa_bytes)
                            selected=penetrating[epa_begin:epa_begin+size]
                            notify(dict(kernel='epa_capacity',penetrating_samples=len(penetrating),completed_penetrating_samples=epa_begin,epa_batch_size=size,estimated_epa_bytes_per_sample=epa_bytes))
                            try:
                                depth,n,ok,epa_iterations,epa_points=self._epa(self._subset(da,selected),self._subset(db,selected),simplex[selected],t,tolerance_m,max_iterations,(simplex_points[0][selected],simplex_points[1][selected]),notify,workspace=(available,memory))
                            except t.OutOfMemoryError:
                                if size<=1:raise
                                available,memory=self._workspace(t,device)
                                epa_limit=size//2
                                continue
                            value[selected]=depth;axis[selected]=n;valid[selected]=ok;points[selected]=epa_points;it=max(it,epa_iterations)
                            if retry_epa and not bool(ok.all()):
                                # Change the initial support direction without
                                # perturbing either certified collision shape.
                                pending=selected[~ok]
                                retry_budget=2*max_iterations
                                retry_bytes=3*self._epa_bytes(key,retry_budget)
                                while len(pending):
                                    if available<retry_bytes:raise GateError('insufficient_gpu_workspace_for_epa_retry')
                                    batch=pending[:available//retry_bytes];pending=pending[len(batch):]
                                    notify(dict(kernel='epa_iteration_retry',active_samples=len(batch),solver_iterations=retry_budget))
                                    ra,rb=self._subset(da,batch),self._subset(db,batch)
                                    direction=rb['center']-ra['center']
                                    orthogonal=t.eye(3,device=device,dtype=dtype)[direction.abs().argmin(-1)]
                                    scale=t.linalg.vector_norm(direction,dim=-1,keepdim=True).clamp_min(tolerance_m)
                                    alternate=direction+orthogonal*scale
                                    _,_,_,inside_retry,reseed,gjk_iterations,witness_seed,_=self._gjk(
                                        ra,rb,t,retry_budget,tolerance_m,notify,initial_direction=alternate)
                                    it=max(it,gjk_iterations)
                                    changed=t.nonzero(inside_retry,as_tuple=False).flatten()
                                    if len(changed):
                                        retry=self._epa(self._subset(ra,changed),self._subset(rb,changed),reseed[changed],
                                            t,tolerance_m,retry_budget,(witness_seed[0][changed],witness_seed[1][changed]),notify,workspace=(available,memory))
                                        value[batch[changed]],axis[batch[changed]],valid[batch[changed]],iterations_used,points[batch[changed]]=retry
                                        it=max(it,iterations_used)
                            epa_begin+=size
                    # Freeze the actual GJK/EPA barycentric witnesses. Re-running
                    # support at the normal can select a different vertex on a
                    # tied face and give the wrong rotational pose gradient.
                    # Unknown rows have no witness and remain explicitly unknown.
                    axis=axis.detach()
                    safe_points=t.where(valid[:,None,None],points,t.stack((da['center'],db['center']),1))
                    local_a=(da['rotation'].transpose(-1,-2)@(safe_points[:,0]-da['center'])[:,:,None]).squeeze(-1)
                    local_b=(db['rotation'].transpose(-1,-2)@(safe_points[:,1]-db['center'])[:,:,None]).squeeze(-1)
                    world_a=a['center']+(a['rotation']@local_a[:,:,None]).squeeze(-1)
                    world_b=b['center']+(b['rotation']@local_b[:,:,None]).squeeze(-1)
                    local=((world_b-world_a)*axis).sum(-1)
                    value=t.where(valid,local+(value.detach()-local.detach()),value.detach());reason='unconverged_or_degenerate_samples_remain_unknown'
                    if len(penetrating):del depth,n,ok,selected
                    del da,db,simplex,inside,penetrating,local
                else:
                    value=t.full((N,),float('nan'),device=device,dtype=dtype);axis=t.zeros((N,3),device=device,dtype=dtype);points=t.full((N,2,3),float('nan'),device=device,dtype=dtype);valid=t.zeros(N,device=device,dtype=t.bool);it=0;reason='unsupported_geometry'
                global_indices=pair_indices*B+sample_indices
                if witnesses is not None:witnesses.reshape(-1,2,3)[global_indices]=points
                exact_indices.append(global_indices);exact_values.append(value);known.reshape(-1)[global_indices]=valid;used_iterations=max(used_iterations,it)
                if normal is not None:normal.reshape(-1,3)[global_indices]=axis
                del a,b,value,axis,valid
                begin+=N;chunk_index+=1
            for pi in group:methods[pi]=method;iterations[pi]=used_iterations;reasons[pi]=reason
        class ScatterExact(t.autograd.Function):
            @staticmethod
            def forward(ctx,base,indices,*values):
                ctx.indices=indices;ctx.mark_dirty(base)
                for index,value in zip(indices,values):base.reshape(-1)[index]=value
                return base
            @staticmethod
            def backward(ctx,gradient):
                flat=gradient.reshape(-1)
                return (None,None,*(flat[index] for index in ctx.indices))
        if exact_values:distance=ScatterExact.apply(distance,tuple(exact_indices),*exact_values)
        # Transfer only pair-level flags for metadata; never per-sample topology.
        if return_packed:
            return dict(distance=distance.reshape(P,*sample_shape),known=known.reshape(P,*sample_shape),normal=None if normal is None else normal.reshape(P,*sample_shape,3),pair_ids=[p['pair_id'] for p in pairs])
        mixed=far.any(-1).tolist();rows=[];active_set=set(active_pairs)
        for pi,pair in enumerate(pairs):
            kind='conservative_separation_lower_bound' if pi not in active_set else 'mixed_separation_lower_bound_and_signed_distance' if mixed[pi] else 'signed_distance'
            rows.append(dict(pair_id=pair['pair_id'],distance=distance[pi].reshape(sample_shape),known=known[pi].reshape(sample_shape),
                backend=methods[pi],iterations=iterations[pi],closest_points_world_m=None if witnesses is None else witnesses[pi].reshape(sample_shape+(2,3)),distance_kind=kind,error_bound_m=tolerance_m if kind=='signed_distance' else None,
                projection_gradient='frozen_barycentric_witness_plane',continuous_path_proven=False,reason=reasons[pi],identity=self.identity))
            if normal is not None:rows[-1]['normal']=normal[pi].reshape(sample_shape+(3,))
        return rows
