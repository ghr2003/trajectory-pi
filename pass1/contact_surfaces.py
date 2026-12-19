"""Named silicone and link witnesses in their own native body coordinates.

Queries use exposed mesh samples against actual object triangles. They do not
claim force, full contact area, or continuous mesh collision certification.
"""
from functools import lru_cache
import hashlib
import json
import numpy as np
import mujoco


def rotation(quat):
    out=np.empty(9);mujoco.mju_quat2Mat(out,quat);return out.reshape(3,3)


def mesh(model,gid):
    mid=int(model.geom_dataid[gid]);a=int(model.mesh_vertadr[mid]);n=int(model.mesh_vertnum[mid])
    vertices=model.mesh_vert[a:a+n].astype(float)@rotation(model.geom_quat[gid]).T+model.geom_pos[gid]
    a=int(model.mesh_faceadr[mid]);n=int(model.mesh_facenum[mid]);faces=model.mesh_face[a:a+n].copy()
    return vertices,faces


from triangle_distance import closest as closest_triangles


HAND_SURFACE_KINDS = {'exposed_silicone', 'finger_collision', 'palm_collision'}


def collision_surface(model, sid, side, digit, body, geom_ids, *, kind):
    points, normals, proxies = [], [], []
    for geom in geom_ids:
        geom_type = mujoco.mjtGeom(int(model.geom_type[geom]))
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            vertices, faces = mesh(model, geom)
            triangles = vertices[faces]
            a, b, c = triangles.transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            norm = np.linalg.norm(normal, axis=1)
            usable = norm > 0
            points.extend(triangles[usable].mean(1))
            normals.extend(normal[usable] / norm[usable, None])
            if not usable.any():
                continue
        else:
            a, b, c = model.geom_size[geom]
            axes = np.vstack((np.eye(3), -np.eye(3)))
            if geom_type in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                extents = [a, b, c]
            elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
                extents = [a, a, a]
            elif geom_type in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                angle = np.linspace(0,2*np.pi,16,endpoint=False)
                directions = np.column_stack((np.cos(angle),np.sin(angle),np.zeros_like(angle)))
                rings = np.linspace(-b,b,5)
                local_points = a * directions[None] + rings[:,None,None] * np.array([0.,0.,1.])
                cap_extent = a + b if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE else b
                caps = axes[[2,5]]
                orient = rotation(model.geom_quat[geom])
                points.extend(np.vstack((local_points.reshape(-1,3),cap_extent*caps)) @ orient.T + model.geom_pos[geom])
                normals.extend(np.vstack((np.tile(directions,(len(rings),1)),caps)) @ orient.T)
                proxies.append(geom)
                continue
            else:
                continue
            orient = rotation(model.geom_quat[geom])
            points.extend((axes * extents) @ orient.T + model.geom_pos[geom])
            normals.extend(axes @ orient.T)
        proxies.append(geom)
    if not points:
        return None
    points, normals = np.asarray(points), np.asarray(normals)
    selected = np.linspace(0, len(points) - 1, min(128, len(points)), dtype=int)
    return dict(id=sid, kind=kind, hand=side, digit=digit, body_id=body,
                mesh_identity=hashlib.sha256(points.tobytes() + normals.tobytes()).hexdigest(),
                witness_count=len(selected), _points=points[selected], _normals=normals[selected], _proxy=proxies,
                collision_geom_names=[model.geom(geom).name for geom in proxies])


def palm_collision_surface(model, side):
    from scene_adapter.embodiment import collision_geom_ids

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{side}_hand_C_MC')
    if body < 0:
        return None
    return collision_surface(model,f'pad:{side}:palm',side,'palm',body,collision_geom_ids(model,body,[],side),
                             kind='palm_collision')


def registry(model, embodiment=None):
    key = None if embodiment is None else json.dumps(embodiment,sort_keys=True)
    return _registry(model,key)


@lru_cache(maxsize=8)
def _registry(model, embodiment_key):
    from scene_adapter.embodiment import RobotEmbodimentSpec, collision_geom_ids

    embodiment = (RobotEmbodimentSpec.sharpa_wave() if embodiment_key is None
                  else RobotEmbodimentSpec.from_dict(json.loads(embodiment_key)))
    bound = embodiment.resolve_surfaces(model) if embodiment_key is not None else {}
    entries={}
    for side, hand in embodiment.hands.items():
        palm_spec = bound.get((side,'palm'))
        palm = (palm_collision_surface(model,side) if palm_spec is None else
                collision_surface(model,f'pad:{side}:palm',side,'palm',palm_spec['body_id'],
                                  palm_spec['primary_geom_ids'],kind='palm_collision'))
        if palm is not None:
            entries[palm['id']] = palm
        for digit, spec in hand['contact_surfaces'].items():
            if digit=='palm':continue
            bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,spec['body'])
            if bid<0:continue
            resolved=bound.get((side,digit))
            primary=resolved['primary_geom_ids'] if resolved is not None else collision_geom_ids(model,bid,[],side)
            links=dict(dp=dict(body_id=bid,geom_ids=primary))
            if resolved is not None:
                links.update(resolved['links'])
            else:
                for segment, link in spec.get('collision_links',{}).items():
                    link_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,link['body'])
                    if link_id>=0:
                        links[segment]=dict(body_id=link_id,geom_ids=collision_geom_ids(model,link_id,[],side))
            for segment, link in links.items():
                sid=f'surface:{side}:{digit}:{segment}'
                entry=collision_surface(model,sid,side,digit,link['body_id'],link['geom_ids'],kind='finger_collision')
                if entry is not None:entries[sid]=entry
            visuals=[g for g in range(model.ngeom) if model.geom_bodyid[g]==bid
                     and model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[g]!=3]
            meshes={g:model.mesh(int(model.geom_dataid[g])).name for g in visuals}
            pads=[g for g,name in meshes.items() if name in spec['pad_mesh_names']]
            shells=[g for g,name in meshes.items() if name in spec['shell_mesh_names']]
            proxy_ids=resolved['pad_geom_ids'] if resolved is not None else [
                mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'{side}_{digit}_fingertip_collision')]
            if len(pads)!=1 or len(shells)!=1 or len(proxy_ids)!=1 or proxy_ids[0]<0:continue
            proxy=proxy_ids[0]
            pad,shell=pads[0],shells[0];vertices,faces=mesh(model,pad)
            centers=vertices[faces].mean(axis=1)
            # Deterministic directions across the whole CAD, not a fingertip site.
            chosen=np.linspace(0,len(centers)-1,min(128,len(centers)),dtype=int)
            origin=model.geom_pos[proxy];axis=rotation(model.geom_quat[proxy])[:,2];half=model.geom_size[proxy,1]
            from contact_witness_cuda import exposed
            shell_vertices,shell_faces=mesh(model,shell)
            points,normals=exposed(vertices,faces,shell_vertices,shell_faces,centers[chosen],origin,axis,half)
            if not len(points):continue
            sid=f'pad:{side}:{digit}'
            entries[sid]=dict(id=sid,kind='exposed_silicone',hand=side,digit=digit,body_id=bid,
                visual_geom=model.geom(pad).name or f'geom#{pad}',proxy_geom=model.geom(proxy).name,
                mesh_identity=hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest(),
                witness_count=len(points),_points=np.asarray(points),_normals=np.asarray(normals),_proxy=[proxy])
    def _rigid_descendant_transform(child,root):
        R_acc=np.eye(3);p_acc=np.zeros(3);cur=child
        while cur and cur!=root:
            if model.body_jntnum[cur]:return None
            R_b=rotation(model.body_quat[cur]);p_b=model.body_pos[cur]
            p_acc=p_acc@R_b.T+p_b;R_acc=R_b@R_acc
            cur=int(model.body_parentid[cur])
        return (R_acc,p_acc) if cur==root else None
    for bid in range(model.nbody):
        body=model.body(bid).name
        if not (body.startswith('rgb_entity_') or (body.startswith('rgb_part_') and model.body_jntnum[bid]>0)):continue
        entity=body[len('rgb_entity_'):] if body.startswith('rgb_entity_') else body[len('rgb_part_'):]
        rigid_children={b:_rigid_descendant_transform(b,bid) for b in range(bid,model.nbody)}
        rigid_children={b:tf for b,tf in rigid_children.items() if tf is not None}
        visuals=[g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in rigid_children and model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[g]!=3]
        collisions=[g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in rigid_children and (model.geom_contype[g] or model.geom_conaffinity[g])]
        triangles=[]
        for g in visuals:
            v,f=mesh(model,g);R_c,p_c=rigid_children[int(model.geom_bodyid[g])]
            v=v@R_c.T+p_c;triangles.extend(v[f])
        if not triangles:continue
        triangles=np.asarray(triangles);centers=triangles.mean(axis=1)
        def add(sid,tris,proxies,selection):
            if not len(tris):return
            entries[sid]=dict(id=sid,kind='object_visual_triangles',entity=entity,body_id=bid,
                triangle_count=len(tris),selection=selection,
                bounds_body_local_m=[tris.reshape(-1,3).min(0).tolist(),tris.reshape(-1,3).max(0).tolist()],
                _triangles=tris,_proxy=proxies)
        add(f'object:{entity}:visual',triangles,collisions,'all rigid visual triangles on this body')
        for g in collisions:
            if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:continue
            v,_=mesh(model,g);R_c,p_c=rigid_children[int(model.geom_bodyid[g])]
            v=v@R_c.T+p_c;R=R_c@rotation(model.geom_quat[g]);p=model.geom_pos[g]@R_c.T+p_c
            # A proxy selects a region; distances still use visible triangles.
            local=(centers-p)@R;bound=(v-p)@R
            mask=np.all((local>=bound.min(0)-.002)&(local<=bound.max(0)+.002),axis=1)
            name=model.geom(g).name or str(g)
            add(f'region:{entity}:{name}',triangles[mask],[g],'visual triangle centroids inside named collision-part bounds (+2mm selection padding); no proxy surface substituted')
    return entries


def catalog(model):
    rows=[]
    for row in registry(model).values():
        item={k:v for k,v in row.items() if not k.startswith('_')}
        if row['kind'] in HAND_SURFACE_KINDS:
            item['witnesses']=[dict(index=i,point_local_m=p.tolist(),normal_local=n.tolist())
                for i,(p,n) in enumerate(zip(row['_points'],row['_normals']))]
        rows.append(item)
    return rows


def measure(model,data,hand_surface_id,object_region_id,tolerance=.001):
    entries=registry(model)
    if hand_surface_id not in entries or object_region_id not in entries:
        raise ValueError('Unknown surface ID; read surface_catalog for this model')
    pad,obj=entries[hand_surface_id],entries[object_region_id]
    if pad['kind'] not in HAND_SURFACE_KINDS or obj['kind']!='object_visual_triangles':raise ValueError('Select a hand contact surface and an object visual region')
    hp,op=pad['body_id'],obj['body_id'];Rh=data.xmat[hp].reshape(3,3);Ro=data.xmat[op].reshape(3,3)
    points=pad['_points']@Rh.T+data.xpos[hp]
    local=(points-data.xpos[op])@Ro
    target,indices,distance=closest_triangles(local,obj['_triangles'])
    i=int(np.argmin(distance));tri=obj['_triangles'][indices[i]]
    normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=max(np.linalg.norm(normal),1e-20)
    signed=float(distance[i]*(-1 if (local[i]-target[i])@normal<0 else 1))
    target_world=target[i]@Ro.T+data.xpos[op];normal_world=Ro@normal;pad_normal=Rh@pad['_normals'][i]
    proxy=None
    for a in pad['_proxy']:
        for b in obj['_proxy']:
            segment=np.zeros(6);gap=float(mujoco.mj_geomDistance(model,data,a,b,10,segment))
            if gap<10 and (proxy is None or gap<proxy):proxy=gap
    if abs(signed)<=tolerance:status='pad_near_surface'
    elif signed < -tolerance:status='pad_sample_inside_surface'
    elif proxy is not None and proxy<=tolerance:status='proxy_only'
    else:status='pad_separated'
    return dict(hand_surface_id=hand_surface_id,object_region_id=object_region_id,status=status,
        hand_witness=i,hand_point_local_m=pad['_points'][i].tolist(),hand_normal_local=pad['_normals'][i].tolist(),
        object_normal_local=normal.tolist(),visual_gap_m=signed,proxy_gap_m=proxy,pad_point_world_m=points[i].tolist(),object_point_world_m=target_world.tolist(),
        object_point_body_local_m=target[i].tolist(),pad_normal_world=pad_normal.tolist(),object_normal_world=normal_world.tolist(),
        opposed_normal_angle_rad=float(np.arccos(np.clip(pad_normal@(-normal_world),-1,1))),
        method='exposed silicone ray samples to actual visual triangles; signed by local triangle normal',
        distance_backend=__import__('triangle_distance').last_backend,
        limitation='Local sampled geometry only. Negative gap is not whole-mesh intersection certification; no force or holding stability measured.',
        other_finger_parts='not_measured',force_measured=False)


def inspect(model,data,pairs):
    rows=[]
    for pair in pairs:
        try:row=measure(model,data,pair['hand_surface_id'],pair['object_region_id'],float(pair.get('tolerance_m',.001)))
        except ValueError as e:row=dict(status='unavailable',reason=str(e),**pair)
        rows.append(row)
    return rows
