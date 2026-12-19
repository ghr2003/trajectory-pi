"""Check structural and measured behavior of a task-relevant native working part."""
import json
import math

from frontend.components import checked
from frontend.working_parts import BEHAVIORS, ROLES

CAPABILITIES = ('represented', 'diagnostic_proxy', 'unverified', 'needs_revision')


def require(condition, message):
    if not condition:
        raise ValueError('Model fidelity review: ' + message)


def read_bound(ref):
    require(isinstance(ref,dict) and isinstance(ref.get('path'),str) and isinstance(ref.get('sha256'),str),
            'bind the evidence path and content hash')
    value=json.loads(checked(ref).read_bytes())
    require(isinstance(value,dict),'expected an object in the bound evidence file')
    return value


def has_text(value):
    return isinstance(value,str) and bool(value.strip())


def measurable_response(evidence, locators, requires_rebound):
    """Evaluate the same material point in the supporting body's moving frame."""
    import numpy as np
    r=read_bound(evidence['response'])
    require(r.get('schema')=='working_surface.load_release.v1' and r.get('geometry')==evidence['geometry'] and
            all(r.get(k)==v for k,v in locators.items()), 'load/release evidence belongs to another model or part')
    require(has_text(r.get('material_point')) and has_text(r.get('measurement_basis')),
            'identify the fixed material point and measurement method')
    tolerance=r.get('position_resolution_m')
    require(type(tolerance) in (float,int) and math.isfinite(tolerance) and tolerance>0,
            'report the positive positional resolution of the measurement')
    rows=r.get('samples')
    require(isinstance(rows,list) and len(rows)==3 and all(isinstance(x,dict) for x in rows)
            and [x.get('stage') for x in rows]==['unloaded','loaded','released'],
            'identify the unloaded, loaded and released samples')
    points=[]
    for row in rows:
        pose=np.asarray(row['T_world_anchor'],dtype=float)
        p=np.asarray(row['surface_point_world_m'],dtype=float)
        require(pose.shape==(4,4) and p.shape==(3,) and np.isfinite(pose).all() and np.isfinite(p).all()
                and np.allclose(pose[3],[0,0,0,1],atol=1e-7) and
                np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-6) and
                np.isclose(np.linalg.det(pose[:3,:3]),1,atol=1e-6),'invalid supporting body pose or material point')
        points.append(pose[:3,:3].T@(p-pose[:3,3]))
    times=[row['time_s'] for row in rows]
    load_key='applied_load_n' if all('applied_load_n' in row for row in rows) else 'applied_torque_nm'
    require(all(load_key in row for row in rows),'use the same added load quantity throughout the measurement')
    loads=[row[load_key] for row in rows]
    require(all(type(x) in (float,int) and math.isfinite(x) for x in times+loads) and times[0]<times[1]<times[2]
            and loads[0]==loads[2]==0 and loads[1]!=0,'expected an added load and release on an increasing clock')
    deflection=np.linalg.norm(points[1]-points[0])
    require(deflection>tolerance,'loaded relative material displacement is unresolved')
    if requires_rebound:
        require(r.get('rebound_observed') is True,'the task requires evidenced return after unloading')
    if r.get('rebound_observed') is True:
        require(deflection-np.linalg.norm(points[2]-points[0])>tolerance,'reported recovery is unresolved')
    else:
        require(r.get('rebound_observed') is False,'record whether return toward the unloaded shape was observed')


def joint_paths(bodies):
    '''Collect active-tree joint IDs from the root through each body.'''
    def ancestors(body):
        seen=[]
        while body is not None:
            require(body in bodies and body not in seen,'invalid compiled body ancestry')
            seen.append(body)
            body=bodies[body]['parent_id']
        return seen
    return {b:{j['id'] for ancestor in ancestors(b) for j in bodies[ancestor]['joints']} for b in bodies}


def constrained_path(eqs,paths,joints):
    for eq in eqs:
        left,right=eq['object_ids']
        if eq['object_type']=='joint' and joints.intersection((left,right)):
            return True
        if eq['type'] in ('weld','connect'):
            if eq['object_type']!='body' or (paths.get(left,set())^paths.get(right,set())) & joints:
                return True
    return False


def validate_mechanism(entity, behavior, evidence, matches_model, requires_rebound):
    require(isinstance(evidence,dict) and isinstance(evidence.get('geometry'),dict),
            f'{entity}: bind a compiled geometry report for the named working part')
    report=read_bound(evidence['geometry'])
    require(matches_model is not None and matches_model(report),'geometry evidence differs from the reviewed scene')
    topology=report.get('model_topology',{})
    bodies={b['id']:b for b in topology.get('bodies',[])}
    scope='entity:'+entity.removeprefix('entity:')
    a=evidence.get('anchor_body_id')
    require(type(a) is int and a in bodies and bodies[a].get('entity_scope')==scope,
            'identify the supporting body of the same entity')
    keys=[k for k in ('working_geom_id','flex_id') if k in evidence]
    require(len(keys)==1 and type(evidence[keys[0]]) is int,'identify one compiled working geometry or flex')
    key=keys[0]
    value=evidence[key]
    method=evidence.get('method')
    require(method in ('structure','load_release'),'choose structural evidence or a measured load/release')
    options=topology.get('physics_options',{})
    eqs=[eq for eq in topology.get('equalities',[]) if options.get('equality_enabled') and eq['active_at_reset']]
    if key=='working_geom_id':
        matches=[b for b in bodies.values() for g in b.get('geoms',[]) if g['id']==value and g.get('collision_candidate') is True]
        require(len(matches)==1 and matches[0].get('entity_scope')==scope,'working collision geometry belongs to another part/entity or is visual only')
        tip=matches[0]
        tip_frame=tip.get('rigid_frame_body_id')
        anchor_frame=bodies[a].get('rigid_frame_body_id')
        require(type(tip_frame) is int and type(anchor_frame) is int and tip_frame!=anchor_frame,
                'the named surface and support are on the same rigid body')
        paths=joint_paths(bodies)
        path_ids=paths[tip['id']]^paths[a]
        joints=[j for b in bodies.values() for j in b['joints'] if j['id'] in path_ids]
        require(joints and all(j['type'] in ('hinge','slide','ball') for j in joints),
                'root motion cannot establish relative motion between the named parts')
        if method=='structure':
            require(not constrained_path(eqs,paths,path_ids),'constraints on this mechanism require measured relative motion under load')
        if (behavior=='contact_deformation' or requires_rebound) and method=='structure':
            require(options.get('spring_enabled') is True and any(j.get('passive',{}).get('stiffness',0)>0 for j in joints),
                    'the working part has no evidenced restoring mechanism on its relative joint path')
    else:
        flex=next((f for f in topology.get('flexes',[]) if f['id']==value),None)
        require(flex and flex.get('compiled_rigid') is False and len(set(flex.get('rigid_frame_body_ids',[])))>1,
                'the identified flex has no evidenced internal mobility')
        require(flex.get('collision_candidate') is True,'working flex contact participation is unverified')
        carriers=set(flex.get('node_body_ids') or [])|set(flex.get('vertex_body_ids') or [])
        require(carriers and all(b in bodies and bodies[b].get('entity_scope')==scope for b in carriers),
                'flex carrier ownership is unverified for this entity')
        if method=='structure':
            paths=joint_paths(bodies)
            flex_joints=set().union(*(paths[b]^paths[a] for b in carriers))
            constrained=any(eq['object_type']=='flex' and value in eq['object_ids'] for eq in eqs) or constrained_path(eqs,paths,flex_joints)
            require(not constrained and all(bodies[b].get('mocap_id',-1)<0 for b in carriers),
                    'constrained or driven flex carriers require measured relative motion under load')
            if behavior=='contact_deformation' or requires_rebound:
                elastic=flex.get('edge_stiffness',0)>0 or flex.get('has_element_stiffness') or flex.get('has_edge_bending_stiffness')
                require(options.get('spring_enabled') is True and elastic,'flex restoring response requires load evidence')
    if method=='load_release':
        measurable_response(evidence,dict(entity=entity,anchor_body_id=a,**{key:value}),requires_rebound)


def validate_working_parts(entity, parts, *, matches_model, expected=()):
    require(isinstance(parts,list) and bool(parts),f'{entity}: identify its working or load-bearing parts, or explain incidental use')
    names=set()
    for p in parts:
        require(isinstance(p,dict) and has_text(p.get('part')) and p['part'] not in names and has_text(p.get('source_basis')),
                f'{entity}: name the part and explain its task role from the source')
        names.add(p['part'])
        role,behavior,capability=p.get('role'),p.get('behavior'),p.get('capability')
        require(role in ROLES and behavior in BEHAVIORS and capability in CAPABILITIES,
                f'{entity}: specify a valid load role, expected behavior and model capability')
        requires_rebound=p.get('requires_rebound',False)
        require(type(requires_rebound) is bool and (not requires_rebound or behavior!='rigid'),
                'a required internal rebound must be reviewed as relative motion or deformation')
        if role!='incidental':
            require(behavior!='unknown' and capability=='represented',
                    f'{entity}.{p["part"]}: critical response requires revision or remains unverified')
            if behavior in ('relative_motion','contact_deformation'):
                validate_mechanism(entity,behavior,p.get('mechanism_evidence'),matches_model,requires_rebound)
    reviewed={p['part']:p for p in parts}
    for item in expected:
        p=reviewed.get(item['part'])
        require(p and p['role']==item['role'] and (item['behavior']=='unknown' or p['behavior']==item['behavior'])
                and (not item.get('requires_rebound') or p.get('requires_rebound') is True),
                f'{entity}: the review omits or changes a source-declared working part or behavior')


