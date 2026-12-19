"""One contact declaration for CUDA geometry proposals and physical feedback."""
import math


def validate_relations(relations):
    ids=set()
    required={'id','hand_surface_id','hand_witness','object_region_id','target_point_local_m',
              'target_normal_local','region_radius_m','surface_tolerance_m','normal_tolerance_rad',
              'position_tolerance_m','min_load_n','source_basis','enforce','require_when'}
    for r in relations:
        if not isinstance(r,dict) or not required<=set(r) or set(r)-required-{'activation'}:
            raise ValueError('Contact relation fields must be '+str(sorted(required)))
        if not isinstance(r['id'],str) or not r['id'] or ':' in r['id'] or r['id'] in ids:
            raise ValueError('Contact relation IDs must be unique nonempty names without colons')
        ids.add(r['id'])
        if type(r['hand_witness']) is not int or r['hand_witness']<0:raise ValueError('Select a catalog hand_witness index')
        for key in ('target_point_local_m','target_normal_local'):
            if not isinstance(r[key],list) or len(r[key])!=3 or not all(type(x) in (int,float) and math.isfinite(x) for x in r[key]):
                raise ValueError(key+' must be finite xyz')
        if sum(x*x for x in r['target_normal_local'])<1e-20:raise ValueError('Nonzero target normal required')
        for key in ('region_radius_m','surface_tolerance_m','normal_tolerance_rad','position_tolerance_m','min_load_n'):
            if type(r[key]) not in (int,float) or not math.isfinite(r[key]) or r[key]<=0:raise ValueError('Positive '+key+' required')
        if r['normal_tolerance_rad']>=math.pi/2:raise ValueError('Contact normal tolerance must distinguish opposite faces')
        if type(r['enforce']) is not bool or r['require_when'] not in ('digit_loaded','hand_loaded') or not r['source_basis']:
            raise ValueError('Declare enforce, source_basis and require_when=digit_loaded|hand_loaded')

        activation=r.get('activation')
        if activation is not None:
            if not isinstance(activation,dict) or set(activation)-{'mode','reference_start_s','reference_end_s','condition'}:
                raise ValueError('Invalid contact activation fields')
            mode=activation.get('mode')
            if mode not in ('reference_interval','always','loaded'):raise ValueError('Unsupported contact activation mode')
            if mode=='reference_interval':
                a,b=activation.get('reference_start_s'),activation.get('reference_end_s')
                if not all(type(x) in (int,float) and math.isfinite(x) for x in (a,b)) or not 0<=a<b:
                    raise ValueError('Contact activation requires a finite reference interval')
            if activation.get('condition',r['require_when']) not in ('digit_loaded','hand_loaded'):
                raise ValueError('Unknown load activation condition')


def activation_mask(relation,reference_times,loads):
    """One activation definition shared by dense observers; no hidden whole-clip rule."""
    import torch
    cfg=relation.get('activation') or {'mode':'loaded','condition':relation['require_when']}
    mode=cfg['mode']
    if mode=='always':return torch.ones_like(reference_times,dtype=torch.bool)
    if mode=='reference_interval':
        return (reference_times>=cfg['reference_start_s'])&(reference_times<=cfg['reference_end_s'])
    channel=2 if cfg.get('condition',relation['require_when'])=='hand_loaded' else 1
    return loads[:,:,channel]>relation['min_load_n']


def rigid_link_collision_geoms(model, body_id):
    """Collision geometry of one rigid link, stopping at each movable child."""
    rigid={int(body_id)}
    for body in range(int(body_id)+1,model.nbody):
        if model.body_parentid[body] in rigid and model.body_jntnum[body]==0:
            rigid.add(body)
    explicit={int(g) for pair in zip(model.pair_geom1,model.pair_geom2) for g in pair}
    return [g for g,body in enumerate(model.geom_bodyid)
            if body in rigid and (model.geom_contype[g] or model.geom_conaffinity[g] or g in explicit)]


def bind(model, owners, relations):
    validate_relations(relations)
    if not relations:return []
    if model is None or owners is None:raise ValueError('Contact tracking needs the bound physical model')
    from contact_surfaces import HAND_SURFACE_KINDS, registry
    entries=registry(model);out=[]
    for r in relations:
        pad=entries.get(r['hand_surface_id']);obj=entries.get(r['object_region_id'])
        if not pad or pad['kind'] not in HAND_SURFACE_KINDS or not obj or obj['kind']!='object_visual_triangles':
            raise ValueError('Use named hand contact surfaces and object regions from surface_catalog')
        if r['hand_witness']>=len(pad['_points']):raise ValueError('hand_witness outside surface catalog')
        hand_geoms=[];digit_geoms=[];object_geoms=rigid_link_collision_geoms(model,obj['body_id'])
        palm = pad['kind']=='palm_collision'
        for gid in range(model.ngeom):
            body=int(model.geom_bodyid[gid]);owner=owners.get(body,'environment')
            if owner!=pad['hand']:continue
            hand_geoms.append(gid)
            if palm:
                if gid in pad['_proxy']:digit_geoms.append(gid)
                continue
            bid=body
            while bid:
                name=model.body(bid).name or ''
                if name.startswith(pad['hand']+'_'+pad['digit']+'_'):
                    digit_geoms.append(gid);break
                bid=int(model.body_parentid[bid])
        if not hand_geoms or not digit_geoms or not object_geoms:raise ValueError('Unbound contact ownership')
        distal=None
        if pad['kind']=='finger_collision' and r['hand_surface_id'].rsplit(':',1)[-1] in ('mp','pp'):
            distal=entries.get(f"surface:{pad['hand']}:{pad['digit']}:dp")
        out.append(dict(r,hand=pad['hand'],digit=pad['digit'],entity=obj['entity'],
            hand_surface_kind=pad['kind'],
            distal_surface=(dict(body_id=distal['body_id'], points_local_m=distal['_points'].tolist(),
                                 normals_local_m=distal['_normals'].tolist())
                            if distal is not None else None),
            hand_body_id=pad['body_id'],object_body_id=obj['body_id'],
            hand_body=model.body(pad['body_id']).name,object_body=model.body(obj['body_id']).name,
            hand_geoms=hand_geoms,digit_geoms=digit_geoms,object_geoms=object_geoms,
            pad_geoms=pad['_proxy'],region_geoms=obj['_proxy'],mesh_identity=pad['mesh_identity'],
            pad_points=pad['_points'].tolist(),pad_normals=pad['_normals'].tolist(),
            hand_point_local_m=pad['_points'][r['hand_witness']].tolist(),
            hand_normal_local=pad['_normals'][r['hand_witness']].tolist(),
            method={'palm_collision':'Native collision load supported by palm geometry and selected object patch',
                    'finger_collision':'Native collision load supported by the selected finger link and target rigid body',
                    'exposed_silicone':'Native collision load supported by nearby exposed CAD witnesses and selected object patch'}[pad['kind']]))
    return out


def geometry_goals(bindings):
    goals=[]
    for r in bindings:
        goals.extend([
            dict(id=r['id']+'_position',kind='point',
                source=dict(body=r['hand_body'],point_local_m=r['hand_point_local_m']),
                target=dict(body=r['object_body'],point_local_m=r['target_point_local_m']),
                tolerance=r['position_tolerance_m']),
            dict(id=r['id']+'_normal',kind='normal',
                source=dict(body=r['hand_body'],normal_local=r['hand_normal_local']),
                target=dict(body=r['object_body'],normal_local=[-x for x in r['target_normal_local']]),
                tolerance=r['normal_tolerance_rad'])])
    return goals


def surface_load_mask(points, normals, eligible, witnesses, witness_normals, distance_m, angle_rad):
    distance=(points[:,None]-witnesses[None]).square().sum(-1)
    gap,index=distance.min(1)
    cosine=(normals*witness_normals[index]).sum(1)
    return eligible&(gap<=distance_m**2)&(cosine>=math.cos(angle_rad))


def link_geom_load(binding):
    kind=binding.get('hand_surface_kind')
    if kind is not None:return kind=='finger_collision'
    return binding.get('hand_surface_id','').startswith('surface:')


def native_loads(trace, bindings):
    """Decode exact native contact records; surface classification runs on CUDA."""
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Surface contact evaluation requires CUDA')
    return _native_loads(trace,bindings,device='cuda')


def _native_loads(trace,bindings,*,device):
    return assemble_native_loads([decode_native_loads(trace,bindings)],bindings,len(trace),device=device)


def decode_native_loads(trace,bindings):
    """Pack relevant exact native contacts without touching CUDA in I/O workers."""
    result=[]
    for r in bindings:
        decoded=[];unknown=[];link=link_geom_load(r)
        hand,digit_geoms,pad,objects=(set(r[key]) for key in ('hand_geoms','digit_geoms','pad_geoms','object_geoms'))
        for ti,s in enumerate(trace):
            contacts=s['observation'].get('contacts')
            if contacts is None:unknown.append(ti);continue
            for c in contacts:
                if not c.get('active_constraint',False):continue
                pair=c.get('geom_ids',[])
                if len(pair)!=2:unknown.append(ti);continue
                for a,b in ((0,1),(1,0)):
                    if pair[a] not in hand or pair[b] not in objects:continue
                    force=c.get('normal_force_n')
                    eligible=pair[a] in pad
                    points=c.get('body_local_points_m');normals=c.get('body_local_normals')
                    if force is None or not math.isfinite(force):
                        unknown.append(ti);continue
                    if eligible and not link and (points is None or normals is None):
                        unknown.append(ti);eligible=False
                    decoded.append((ti,max(0.,force),pair[a] in digit_geoms,eligible,
                        points[a] if eligible and not link else (0.,0.,0.),
                        normals[a] if eligible and not link else (0.,0.,0.)))
        result.append((decoded,unknown))
    return result


def assemble_native_loads(cohorts,bindings,frames,*,device):
    """Classify one sparse native batch on CUDA with candidate-local frame indices."""
    import torch

    out=torch.zeros((len(cohorts)*frames,len(bindings),4),device=device,dtype=torch.float64)
    for ri,r in enumerate(bindings):
        decoded=[];unknown=[];link=link_geom_load(r)
        for branch,rows in enumerate(cohorts):
            entries,missing=rows[ri];start=branch*frames
            decoded.extend((start+step,*fields) for step,*fields in entries)
            unknown.extend(start+step for step in missing)
        if unknown:out[torch.tensor(unknown,device=device),ri,3]=1
        if not decoded:continue
        t=torch.tensor([d[0] for d in decoded],device=device);f=torch.tensor([d[1] for d in decoded],device=device,dtype=torch.float64)
        digit=torch.tensor([d[2] for d in decoded],device=device);eligible=torch.tensor([d[3] for d in decoded],device=device)
        if link:
            out[:,ri,0].scatter_add_(0,t,f*eligible)
            out[:,ri,1].scatter_add_(0,t,f*digit)
            out[:,ri,2].scatter_add_(0,t,f)
            continue
        p=torch.tensor([d[4] for d in decoded],device=device,dtype=torch.float64)
        normal=torch.tensor([d[5] for d in decoded],device=device,dtype=torch.float64)
        witnesses=torch.tensor(r['pad_points'],device=device,dtype=torch.float64)
        normals=torch.tensor(r['pad_normals'],device=device,dtype=torch.float64)
        # Chunk only the sparse contact/witness product; no CPU numerical fallback.
        for begin in range(0,len(decoded),8192):
            sl=slice(begin,begin+8192)
            good=surface_load_mask(p[sl],normal[sl],eligible[sl],witnesses,normals,
                                   r['surface_tolerance_m'],r['normal_tolerance_rad'])
            out[:,ri,0].scatter_add_(0,t[sl],f[sl]*good)
            out[:,ri,1].scatter_add_(0,t[sl],f[sl]*digit[sl])
            out[:,ri,2].scatter_add_(0,t[sl],f[sl])
    return out.reshape(len(cohorts),frames,len(bindings),4)


def native_digit_samples(samples, scene):
    """Native trace decoding only on host; per-digit force aggregation on CUDA."""
    import torch as t
    from .coupling_modes import REGIONS
    if not t.cuda.is_available():raise RuntimeError('Native digit feedback requires CUDA')
    entities=[o['id'] for o in scene.b.objects];digits=REGIONS
    hand_order=list(scene.hands); hand_count=len(hand_order)
    labels=[];decoded=[];unknown=set()
    regions=getattr(scene,'coupling_contract',{}).get('geom_region')
    for gid in range(scene.m.ngeom):
        bid=int(scene.m.geom_bodyid[gid]);owner=scene.owners.get(bid,'environment');digit=-1
        if owner in scene.hands:
            digit=regions[gid] if regions is not None else -1
            current=bid
            while digit < 0 and current:
                name=scene.m.body(current).name or ''
                selected=next((i for i,d in enumerate(digits) if name.startswith(owner+'_'+d+'_')),None)
                if selected is not None:digit=selected;break
                current=int(scene.m.body_parentid[current])
            if digit<0:digit=digits.index('palm')
        labels.append((scene.hands[owner] if owner in scene.hands else -1,digit,
                       entities.index(owner[7:]) if owner.startswith('object:') and owner[7:] in entities else -1))
    for si,sample in enumerate(samples):
        contacts=sample['observation'].get('contacts')
        if contacts is None:unknown.add(si);continue
        for c in contacts:
            if not c.get('active_constraint',False):continue
            pair=c.get('geom_ids');force=c.get('normal_force_n')
            if pair is None or len(pair)!=2 or not all(type(g) is int and 0<=g<len(labels) for g in pair) or force is None or not math.isfinite(force):
                unknown.add(si);continue
            decoded.append((si,*pair,force))
    values=t.zeros((len(samples),hand_count,len(digits),len(entities)),device='cuda',dtype=t.float64)
    if decoded and entities:
        rows=t.tensor(decoded,device='cuda',dtype=t.float64);si=rows[:,0].long();g=rows[:,1:3].long()
        label=t.tensor(labels,device='cuda',dtype=t.long)[g];force=rows[:,3].clamp_min(0)
        for a,b in ((0,1),(1,0)):
            side,digit,entity=label[:,a,0],label[:,a,1],label[:,b,2];valid=(side>=0)&(digit>=0)&(entity>=0)
            idx=(((si[valid]*hand_count+side[valid])*len(digits)+digit[valid])*len(entities)+entity[valid])
            values.flatten().scatter_add_(0,idx,force[valid])
    host=values.cpu().tolist()
    for i,sample in enumerate(samples):
        if i not in unknown:sample['observation']['digit_contact_forces']=dict(hand_order=hand_order,entities=entities,values=host[i],backend='torch_cuda_native_trace')
        else:sample['observation']['digit_contact_forces_unavailable']='Incomplete native contact stream'


def native_coupling(trace,contract):
    """Native-step observations under the same configured geom ownership as Warp."""
    import numpy as np
    names=list(contract['capture_entities']);N=len(contract['entities']);H=len(contract['hands']);C=len(names);T=len(trace)
    pair=np.zeros((1,T,C,C));regions=np.zeros((1,T,H*N,6));unknown=np.zeros((1,T),np.int32)
    linear=np.empty((1,T,C,3));angular=np.empty_like(linear)
    labels=contract['geom_entity'];hand=contract['geom_hand'];region=contract['geom_region']
    objects={names.index(name):i for i,name in enumerate(contract['entities'])}
    for ti,row in enumerate(trace):
        observation=row['observation']
        for ci,name in enumerate(names):
            state=observation['coupling_states'][name]
            linear[0,ti,ci]=state['linear_velocity_world_m_s'];angular[0,ti,ci]=state['angular_velocity_world_rad_s']
        for contact in observation['contacts']:
            if not contact['active_constraint']:continue
            g=contact['geom_ids']
            if any(gi<0 or gi>=len(labels) for gi in g):unknown[0,ti]+=1;continue
            a,b=[labels[gi] for gi in g]
            if a==b:continue
            force=contact['normal_force_n']
            if not np.isfinite(force):unknown[0,ti]+=1;continue
            force=max(0.,force);pair[0,ti,a,b]+=force;pair[0,ti,b,a]+=force
            for side in range(2):
                hg,og=g[side],g[1-side];hi=hand[hg];ri=region[hg];oi=objects.get(labels[og])
                if hi>=0 and ri>=0 and oi is not None:regions[0,ti,hi*N+oi,ri]+=force
    return dict(pair=pair,regions=regions,unknown=unknown,linear=linear,angular=angular)
