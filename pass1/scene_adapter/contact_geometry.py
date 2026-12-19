"""Zero-step geometric witnesses on the final compiled robot reference."""
import itertools

import mujoco
import numpy as np

from .adapter import pose_array
from .interaction_parts import _rotation


def material_clip_planes(model, part, data):
    """Name only the authored crop planes that remove selected collision material."""
    from .interaction_parts import _geom_bounds
    selection = part.get('selection_bounds_local_m')
    if selection is None:
        return []
    crop = np.asarray(selection, dtype=float)
    root = part['body_id']
    whole = {g: _geom_bounds(model, g, root, None, data) for g in part['geom_ids']}
    planes = []
    for side, sign in enumerate((-1, 1)):
        for axis in range(3):
            limit = crop[side, axis]
            for geom, (lo, hi) in whole.items():
                outer = (lo, hi)[side][axis]
                # This tolerance only distinguishes a numerically coincident
                # plane at native precision. No measured coordinate enters the ID.
                scale = max(abs(lo[axis]), abs(hi[axis]), hi[axis] - lo[axis])
                roundoff = 32 * np.spacing(scale)
                if sign * (outer - limit) <= roundoff:
                    continue
                relaxed = crop.copy()
                relaxed[side, axis] = outer
                occupied = _geom_bounds(model, geom, root, relaxed, data)
                if occupied is not None and sign * (occupied[side][axis] - limit) > roundoff:
                    coordinate = float(limit) if limit else 0.
                    planes.append([side, axis, coordinate.hex()])
                    break
    return planes


def reference_arrays(bundle):
    """Verify the immutable binary reference inputs without constructing a model."""
    from frontend.components import checked, read
    import pass1  # noqa: F401
    from library.common import load_clip, arrays
    if bundle['schema']!='reference_bundle.v1' or bundle['status']!='prepared':
        raise ValueError('A prepared native ReferenceBundle is required')
    clip=checked(bundle['artifacts']['clip']);meta,source=load_clip(clip.parent)
    reference=arrays(checked(bundle['artifacts']['reference']))
    if not np.array_equal(reference['timestamps'],source['timestamps']):
        raise ValueError('Reference and source archive clocks differ')
    if str(reference['binding_identity'])!=bundle['model_identity']:
        raise ValueError('Reference belongs to another native scene')
    return meta,source,reference


class ReferenceGeometry:
    def __init__(self, bundle, model=None, data=None, *, binding=None):
        from frontend.components import checked, read
        from .interaction_parts import geometry_contract
        self.bundle=bundle;self.meta,self.source,self.trajectory=reference_arrays(bundle)
        from library.model import Binding
        from library.bimanual import load_formal_reset
        from pathlib import Path
        config_path=checked(bundle['artifacts']['config']);config=read(config_path)
        if binding is None:
            binding=Binding(config['model'],Path(config_path).parent,self.meta,compiled_model=model)
        elif model is not None and binding.model is not model:
            raise ValueError('Supplied Binding and native model differ')
        self.binding=binding;self.model=binding.model
        geometry_contract(bundle,self.model)
        if data is None:
            original_data=binding.data;binding.data=mujoco.MjData(self.model)
            try:
                load_formal_reset(binding,config['formal_reset'],Path(config_path).parent)
                self.data=binding.data
            finally:
                binding.data=original_data
            self.articulation_source='formal_reset unless per-frame passive joints are declared'
        else:
            state=np.empty(mujoco.mj_stateSize(self.model,mujoco.mjtState.mjSTATE_INTEGRATION))
            mujoco.mj_getState(self.model,data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
            self.data=mujoco.MjData(self.model)
            mujoco.mj_setState(self.model,self.data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
            self.articulation_source='snapshot of provided current native data'
        self.base_state=np.empty(mujoco.mj_stateSize(self.model,mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model,self.data,self.base_state,mujoco.mjtState.mjSTATE_INTEGRATION)
        self.entities=bundle['entities'];self.t=np.asarray(self.trajectory['timestamps'],float)
        self.t=self.t-self.t[0];self.progress=self.t/self.t[-1];self.frames=self.source['source_frame'].astype(int)
        self.object_columns={name:i for i,name in enumerate(self.meta['objects'])}
        self.hand_entities=geometry_contract(bundle)['hand_entities']
        self.hand_columns={entity:self.meta['hands'].index(side) for side,entity in self.hand_entities.items()}
        self.joint_names=list(map(str,self.trajectory['joint_names']))
        if self.joint_names!=[self.model.joint(int(j)).name for j in binding.jids]:
            raise ValueError('Reference joint order differs from native Binding')
        self.passive_names=list(map(str,self.source.get('passive_joint_names',[])))
        if bool(self.passive_names)!=('passive_joint_positions' in self.source):
            raise ValueError('Passive articulation reference needs names and per-frame coordinates together')
        if self.passive_names:
            values=self.source['passive_joint_positions']
            if values.shape!=(len(self.t),len(self.passive_names)) or not np.isfinite(values).all():
                raise ValueError('Passive joint reference does not match the shared clock')
            for name in self.passive_names:
                joint=self.model.joint(name).id
                if joint in binding.jids or self.model.jnt_type[joint] not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE):
                    raise ValueError('Passive reference must name a non-controlled scalar joint')

    def valid(self, entity, index):
        if entity in self.hand_columns:
            return bool(np.all(self.source['valid'][index,self.hand_columns[entity]]))
        if entity in self.object_columns:
            return bool(self.source['object_valid'][index,self.object_columns[entity]])
        return self.entities[entity]['kind']=='static'

    def apply(self, index):
        from library.model import set_free
        if type(index) not in (int,np.int64,np.int32) or not 0<=index<len(self.t):raise ValueError('Reference index outside bundle')
        model,data=self.model,self.data
        mujoco.mj_setState(model,data,self.base_state,mujoco.mjtState.mjSTATE_INTEGRATION)
        roots=self.trajectory['root_pose'][index]
        for i,hand in enumerate(self.binding.hands):set_free(model,data,hand['free_id'],roots[i],native=True)
        data.qpos[self.binding.qadr]=self.trajectory['q_command'][index]
        from library.model import pose_quaternion
        for pose,hand in zip(roots,self.binding.hands):
            data.mocap_pos[hand['mocap_id']]=pose[:3,3];data.mocap_quat[hand['mocap_id']]=pose_quaternion(pose,native=True)
        data.ctrl[self.binding.aids]=self.trajectory['q_command'][index]
        for entity in self.binding.objects:
            if entity['free_id'] is not None:
                set_free(model,data,entity['free_id'],self.source['object_pose'][index,entity['source_index']],native=True)
        for j,name in enumerate(self.passive_names):
            data.qpos[model.jnt_qposadr[model.joint(name).id]]=self.source['passive_joint_positions'][index,j]
        data.qvel[:]=0.;data.time=float(self.t[index])
        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)

    def body_pose(self, entity):
        body=self.model.body(self.entities[entity]['body_name']).id
        pose=np.eye(4);pose[:3,:3]=self.data.xmat[body].reshape(3,3);pose[:3,3]=self.data.xpos[body]
        return pose

    def region_witness(self, hand_ids, target):
        """Closest native pair with a returned target point inside the material crop."""
        model, data = self.model, self.data
        root = target['body_id']
        rot = data.xmat[root].reshape(3, 3)
        crop = target.get('selection_bounds_local_m')
        best = None
        explicit={frozenset((int(a),int(b))) for a,b in zip(model.pair_geom1,model.pair_geom2)}
        for a, b in itertools.product(hand_ids, target['geom_ids']):
            if not (model.geom_contype[a] & model.geom_conaffinity[b]
                    or model.geom_contype[b] & model.geom_conaffinity[a] or frozenset((a,b)) in explicit):
                continue
            # A broad-phase bound derived from this pair's location and radii.
            upper = np.linalg.norm(data.geom_xpos[a]-data.geom_xpos[b]) + model.geom_rbound[a] + model.geom_rbound[b]
            limit = np.nextafter(2 * upper, np.inf)
            segment = np.full(6, np.nan)
            gap = float(mujoco.mj_geomDistance(model, data, a, b, limit, segment))
            if not np.isfinite(segment).all() or not np.isfinite(gap) or gap >= limit:
                continue
            local = (segment[3:] - data.xpos[root]) @ rot
            if crop is not None and (np.any(local < crop[0]) or np.any(local > crop[1])):
                continue
            if best is None or gap < best['signed_gap_m']:
                hand_body = int(model.geom_bodyid[a])
                best = dict(status='geometry_observed', hand_geom_id=a, object_geom_id=b, signed_gap_m=gap,
                            hand_body_id=hand_body, hand_point_local_m=((segment[:3] - data.xpos[hand_body])
                                @ data.xmat[hand_body].reshape(3,3)).tolist(), object_point_local_m=local.tolist())
        return best or dict(status='no_in_region_pair_witness')


def _axis_projection(model, geom, root, axis, crop, data):
    """Support extrema along axis of the actual rigid material in root coordinates."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    root_rotation = data.xmat[root].reshape(3,3)
    rot = root_rotation.T @ data.geom_xmat[geom].reshape(3,3)
    pos = (data.geom_xpos[geom]-data.xpos[root]) @ root_rotation
    kind = model.geom_type[geom]
    G = mujoco.mjtGeom
    size = model.geom_size[geom]
    if kind in (G.mjGEOM_MESH, G.mjGEOM_BOX):
        if kind == G.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start:start+count]
        else:
            vertices = np.array(list(itertools.product((-1, 1), repeat=3))) * size
        vertices = vertices @ rot.T + pos
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        if crop is None or (np.all(lo >= crop[0]) and np.all(hi <= crop[1])):
            projection = vertices @ axis
            return [float(projection.min()), float(projection.max())]
        span = hi-lo
        # Same convex material and crop as the part resolver; optimize the
        # requested direction itself, never project the enclosing AABB.
        hull = ConvexHull((vertices-lo)/span)
        bounds = np.column_stack(((np.maximum(lo,crop[0])-lo)/span,(np.minimum(hi,crop[1])-lo)/span))
        result = []
        for sign in (1., -1.):
            optimum = linprog(sign*axis*span,A_ub=hull.equations[:,:3],b_ub=-hull.equations[:,3],
                              bounds=bounds,method='highs')
            if not optimum.success:
                raise ValueError('Cannot certify selected working material along stroke axis')
            result.append(float(lo @ axis + sign*optimum.fun))
        return result
    direction = rot.T @ axis
    center = float(pos @ axis)
    if kind == G.mjGEOM_SPHERE:
        radius = size[0] * np.linalg.norm(direction)
    elif kind == G.mjGEOM_ELLIPSOID:
        radius = np.linalg.norm(size * direction)
    elif kind == G.mjGEOM_CYLINDER:
        radius = size[0]*np.linalg.norm(direction[:2]) + size[1]*abs(direction[2])
    elif kind == G.mjGEOM_CAPSULE:
        radius = size[0]*np.linalg.norm(direction) + size[1]*abs(direction[2])
    else:
        raise ValueError('Working region needs finite supported collision material')
    return [center-radius, center+radius]


def work_region(geometry, parts, module, leg, clock_tolerance):
    from authoring_adapter.reference_clock import knot_index, validate_clock_tolerance
    validate_clock_tolerance(clock_tolerance)
    model=geometry.model;working,surface=parts[module['working_part']],parts[module['surface_part']]
    start,end=leg['path'][0],leg['path'][-1];axis=np.subtract(end[1],start[1]);norm=np.linalg.norm(axis)
    if not norm>0:raise ValueError('A work leg needs nonzero displacement in the moving surface frame')
    axis/=norm;origin=np.asarray(start[1]);intervals=[];indices=[]
    for progress in (start[0],end[0]):
        index=knot_index(geometry.progress,progress,clock_tolerance['progress']);geometry.apply(index)
        surface_pose=geometry.body_pose(surface['entity']);working_pose=geometry.body_pose(working['entity'])
        world_axis=surface_pose[:3,:3]@axis;local_axis=working_pose[:3,:3].T@world_axis
        offset=(working_pose[:3,3]-surface_pose[:3,3])@world_axis-origin@axis
        projections=[_axis_projection(model,g,working['body_id'],local_axis,working.get('selection_bounds_local_m'),geometry.data) for g in working['geom_ids']]
        intervals.append([float(offset+min(p[0] for p in projections)),float(offset+max(p[1] for p in projections))]);indices.append(index)
    return dict(working_part=module['working_part'],surface_part=module['surface_part'],axis_surface_local=axis.tolist(),
        origin_surface_local_m=origin.tolist(),start_reference_index=indices[0],end_reference_index=indices[1],
        start_interval_m=intervals[0],end_interval_m=intervals[1],separable=bool(intervals[0][1]<intervals[1][0]))


def arrival_region(geometry, grasp, destination):
    from .interaction_parts import resolve_parts
    entity=grasp['entity'];index=len(geometry.t)-1
    if not geometry.valid(entity,index) or not geometry.valid(destination,index):return None
    geometry.apply(index);model=geometry.model
    whole=resolve_parts({'transported':{'kind':'rigid_region','entity':entity}},geometry.bundle,model,geometry.data)['transported']
    obj_pose=geometry.body_pose(entity);target_pose=geometry.body_pose(destination)
    rotation=target_pose[:3,:3].T@obj_pose[:3,:3];origin=target_pose[:3,:3].T@(obj_pose[:3,3]-target_pose[:3,3]);bounds=[[],[]]
    for i in range(3):
        extrema=[_axis_projection(model,g,whole['body_id'],rotation[i],None,geometry.data) for g in whole['geom_ids']]
        bounds[0].append(float(origin[i]+min(lo for lo,hi in extrema)));bounds[1].append(float(origin[i]+max(hi for lo,hi in extrema)))
    if np.any(origin<bounds[0]) or np.any(origin>bounds[1]):return None
    return dict(target_entity=destination,target_body_id=model.body(geometry.entities[destination]['body_name']).id,
        reference_index=index,reference_object_origin_target_local_m=origin.tolist(),target_region_local_m=bounds,
        object_entity=entity,geom_ids=whole['geom_ids'],predicate='reference_arrival_region',target_frame='current_native_body')
