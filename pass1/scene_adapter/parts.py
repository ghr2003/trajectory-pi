"""Named geometry regions and low-dimensional mechanical parts in the same scene."""
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from frontend.working_parts import BEHAVIORS, ROLES
from joint_rgb.appearance import load_obj, copy_resource, add_visual, sha
from .authored_geometry import check_name
from .passive_patches import validate_passive_patches, add_passive_patches


def frame(part):
    value=np.asarray(part.get('T_object_part',np.eye(4)),float)
    if (value.shape!=(4,4) or not np.isfinite(value).all() or not np.allclose(value[3],[0,0,0,1])
            or not np.allclose(value[:3,:3].T@value[:3,:3],np.eye(3)) or not np.isclose(np.linalg.det(value[:3,:3]),1)):
        raise ValueError('Part installation must be a rigid transform')
    return value


def validate_parts(parts):
    names=set()
    for part in parts:
        check_name(part['id'])
        if part['id'] in names:raise ValueError('Duplicate part ID')
        names.add(part['id']); frame(part)
        if part['behavior'] not in BEHAVIORS or part['role'] not in ROLES or not part.get('source_basis'):
            raise ValueError('Name the part behavior, role and source basis')
        mechanism=part.get('mechanism',{'type':'rigid'})
        kind=mechanism['type']
        if kind=='passive_patch':
            validate_passive_patches(mechanism['parameters'])
        elif kind=='joint':
            if mechanism['joint_type'] not in ('hinge','slide'):raise ValueError('Part joint must be hinge or slide')
            axis=np.asarray(mechanism['axis'],float); limits=np.asarray(mechanism['range'],float)
            if axis.shape!=(3,) or not np.isclose(np.linalg.norm(axis),1) or limits.shape!=(2,) or not np.isfinite(limits).all() or limits[0]>=limits[1]:
                raise ValueError('Part joint needs a unit axis and increasing limits')
            if mechanism['mass_kg']<=0 or mechanism.get('stiffness',0)<0 or mechanism.get('damping',0)<0:
                raise ValueError('Part mass and mechanical parameters invalid')
            if not part.get('mesh'):raise ValueError('A movable part needs its own mesh, excluded from the carrier')
        elif kind!='rigid':raise ValueError('Unsupported mechanical representation: '+kind)
        if part['behavior']=='contact_deformation' and kind!='passive_patch':
            raise ValueError('Contact deformation needs an implemented internal mechanism')
        if part['behavior']=='relative_motion' and kind!='joint':
            raise ValueError('Relative motion needs an implemented joint')
        if kind=='rigid' and not part.get('geometry'):raise ValueError('Bind the rigid part to an actual geometry region')
        if kind=='rigid' and not np.allclose(frame(part),np.eye(4)):
            raise ValueError('Mesh-region bindings use the carrier frame; edit the mesh to move that region')
    return parts


def part_mass(parts):
    total=0.
    for part in validate_parts(parts):
        mechanism=part.get('mechanism',{'type':'rigid'})
        if mechanism['type']=='passive_patch':
            p=mechanism['parameters']; total+=len(p['bases_m'])*p['mass_per_element_kg']
        elif mechanism['type']=='joint':total+=mechanism['mass_kg']
    return total


def add_parts(tree,body,entity,parts,folder,friction,fmt, *, inputs, products, patch_records):
    bindings={}
    for part in validate_parts(parts):
        name=entity+'_'+part['id']; mechanism=part.get('mechanism',{'type':'rigid'}); kind=mechanism['type']
        binding=dict(part,body_name=body.get('name'),mechanism_implemented=kind)
        if kind!='rigid':
            T=frame(part)
            child=ET.SubElement(body,'body',name='rgb_part_'+name,pos=fmt(T[:3,3]),
                               xyaxes=fmt(np.r_[T[:3,0],T[:3,1]]))
            binding['body_name']=child.get('name')
            if kind=='passive_patch':
                binding['contact_geoms']=add_passive_patches(tree,child,name,mechanism['parameters'],fmt)
                patch_records.append((binding['contact_geoms'], mechanism['parameters']))
            else:
                limits=np.asarray(mechanism['range'],float)
                compiler=tree.find('compiler')
                if mechanism['joint_type']=='hinge' and (compiler is None or compiler.get('angle','degree')=='degree'):
                    limits=np.degrees(limits)
                ET.SubElement(child,'joint',name='rgb_part_joint_'+name,type=mechanism['joint_type'],
                    axis=fmt(mechanism['axis']),limited='true',range=fmt(limits),
                    stiffness=str(mechanism.get('stiffness',0)),damping=str(mechanism.get('damping',0)))
                mesh=Path(part['mesh']['path'])
                if sha(mesh)!=part['mesh']['sha256']:raise ValueError('Part geometry changed')
                add_visual(tree,child,mesh,folder,'rgb_part_visual_'+name,part.get('rgba'))
                from .adapter import collision_parts, set_carrier_inertia
                source = dict(id=name, path=str(mesh), sha256=part['mesh']['sha256'])
                pieces, decomposition = collision_parts(inputs,products,source,folder.parent/('decomposition_part_'+name))
                asset=tree.find('asset')
                set_carrier_inertia(child,mechanism,mechanism['mass_kg'],pieces)
                from .surface_solver import contact_attributes
                physics=inputs.document['physics']
                rigid_contact=contact_attributes(tree,physics['rigid_contact_solver'],fmt) if 'rigid_contact_solver' in physics else {}
                names=[]
                for index,piece in enumerate(pieces):
                    dest=copy_resource(piece,folder); mesh_name=f'rgb_part_collision_{name}_{index:03d}'
                    ET.SubElement(asset,'mesh',name=mesh_name,file='assets/'+dest.name)
                    ET.SubElement(child,'geom',name=mesh_name,type='mesh',mesh=mesh_name,contype='1',conaffinity='1',
                        density='0',friction=fmt(friction),group='3',rgba='.3 .7 .3 .2',**rigid_contact)
                    names.append(mesh_name)
                binding['contact_geoms']=names
                binding['collision_decomposition']=decomposition
        bindings[part['id']]=binding
    return bindings


def measure_surface(mesh_path, part, T_world_object=None):
    """Normals come from the bound triangles or installed compliant elements."""
    validate_parts([part]); T=np.eye(4) if T_world_object is None else np.asarray(T_world_object,float)
    frame({'T_object_part':T})
    mechanism=part.get('mechanism',{'type':'rigid'})
    if mechanism['type']=='passive_patch':
        p=mechanism['parameters']; bases,axis,_=validate_passive_patches(p)
        points=bases+axis*p['length_m']; directions=np.repeat(axis[None],len(points),axis=0)
        T=T@frame(part); basis='undeformed installed element tips; not a measured deformed state'
        weights=np.ones(len(points))
    else:
        if mechanism['type']=='joint':
            raise ValueError('Moving-part measurement requires its current compiled state; use inspect-scene')
        mesh=load_obj(mesh_path); region=part['geometry']
        if 'face_indices' in region:indices=region['face_indices']
        elif 'groups' in region:indices=[i for i,f in enumerate(mesh['faces']) if f['group'] in region['groups']]
        else:raise ValueError('Select actual face_indices or named OBJ groups')
        if not indices:raise ValueError('Working region contains no faces')
        triangles=np.array([[mesh['vertices'][v] for v,_,_ in mesh['faces'][i]['corners']] for i in indices])
        normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]); weights=np.linalg.norm(normal,axis=1)
        if np.any(weights<=1e-15):raise ValueError('Working region contains degenerate faces')
        directions=normal/weights[:,None]; points=triangles.mean(1); basis='oriented normals of the bound mesh triangles'
    points=points@T[:3,:3].T+T[:3,3]; directions=directions@T[:3,:3].T
    vector=np.average(directions,axis=0,weights=weights); magnitude=np.linalg.norm(vector)
    return dict(schema='trajectory_harness.working_surface.v1',part_id=part['id'],mesh_sha256=sha(mesh_path),
        basis=basis,center_world_m=np.average(points,axis=0,weights=weights).tolist(),
        points_world_m=points.tolist(),directions_world=directions.tolist(),
        mean_direction_world=(vector/magnitude).tolist() if magnitude>1e-8 else None,
        direction_coherence=float(magnitude),source_basis=part['source_basis'])
