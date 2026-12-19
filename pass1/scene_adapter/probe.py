"""Inspect declared geometry at source frames before warmup, without advancing physics."""
import json
from pathlib import Path

from frontend.components import artifact, checked


def collision_geom_sets(model):
    """Return rigid geometry candidates and the subset named in explicit contact pairs."""
    explicit = set(model.pair_geom1.tolist()) | set(model.pair_geom2.tolist())
    candidates = explicit | {g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]}
    return candidates, explicit


def probe(bundle_path, query, *, model=None, data=None, binding=None):
    from .contact_geometry import ReferenceGeometry
    from .interaction_parts import geometry_contract
    bundle_path=Path(bundle_path);bundle=json.loads(bundle_path.read_bytes())
    geometry=ReferenceGeometry(bundle,model,data,binding=binding);model=geometry.model
    bodies={name:model.body(entity['body_name']).id for name,entity in geometry.entities.items()}
    whole=geometry_contract(bundle)['contact_role_policy']
    def belongs_to(body,ancestor):
        while body and body!=ancestor:body=int(model.body_parentid[body])
        return body==ancestor
    candidates,_=collision_geom_sets(model);colliders=sorted(candidates)
    selectors={'entity:'+name:[g for g in colliders if belongs_to(int(model.geom_bodyid[g]),body)] for name,body in bodies.items()}
    selectors.update({'region:'+name:sorted(set(spec['geom_ids'])&candidates) for name,spec in whole['regions'].items()})
    selectors.update({'geom:'+model.geom(g).name:[g] for g in colliders if model.geom(g).name})
    selectors.update({'geom_id:'+str(g):[g] for g in colliders})
    for body in range(model.nbody):
        name=model.body(body).name
        if name:selectors['body:'+name]=[g for g in colliders if model.geom_bodyid[g]==body]
    frames=geometry.frames.tolist();observed={name:[geometry.valid(name,i) for i in range(len(frames))] for name in bodies}
    geometry_observed={g:valid for name,valid in observed.items() for g in selectors['entity:'+name]}
    samples=probe_samples(model,geometry.data,frames,geometry.apply,bodies,selectors,query,observed,geometry_observed=geometry_observed)
    scopes={bid:'entity:'+name for name,bid in bodies.items()}
    for side,name in geometry.hand_entities.items():scopes[bodies[name]]='hand:'+side
    return dict(bundle=artifact(bundle_path),reference_sha256=bundle['reference_sha256'],physics_steps=0,
                registered_selectors=sorted(selectors),source_frames=frames,samples=samples,
                articulation_source=geometry.articulation_source,model_topology=model_topology(model,scopes))


def model_topology(model, scope_roots=None):
    """Inspect compiled body frames, contact geometry and deformation coordinates without stepping."""
    import mujoco
    scopes = dict(scope_roots or {})
    candidates, explicit = collision_geom_sets(model)
    joint_widths = {'free':(7,6), 'ball':(4,3), 'slide':(1,1), 'hinge':(1,1)}
    bodies = []
    for b in range(model.nbody):
        parent = int(model.body_parentid[b]) if b else None
        scopes.setdefault(b, scopes.get(parent))
        joints, geoms = [], []
        j0 = int(model.body_jntadr[b])
        for j in range(j0, j0 + int(model.body_jntnum[b])):
            kind = mujoco.mjtJoint(model.jnt_type[j]).name.removeprefix('mjJNT_').lower()
            nq, nv = joint_widths[kind]
            q, v = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
            joints.append(dict(id=j, name=model.joint(j).name or None, type=kind,
                axis_local=model.jnt_axis[j].tolist(), position_local=model.jnt_pos[j].tolist(),
                limited=bool(model.jnt_limited[j]), range=model.jnt_range[j].tolist(),
                passive=dict(stiffness=float(model.jnt_stiffness[j]),
                             damping_by_dof=model.dof_damping[v:v+nv].tolist(),
                             spring_reference_qpos=model.qpos_spring[q:q+nq].tolist())))
        g0 = int(model.body_geomadr[b])
        for g in range(g0, g0 + int(model.body_geomnum[b])):
            kind = mujoco.mjtGeom(model.geom_type[g]).name.removeprefix('mjGEOM_').lower()
            ct, ca = int(model.geom_contype[g]), int(model.geom_conaffinity[g])
            mesh = model.mesh(int(model.geom_dataid[g])).name if kind == 'mesh' else None
            geoms.append(dict(id=g, name=model.geom(g).name or None, type=kind, mesh_name=mesh or None,
                render_group=int(model.geom_group[g]), contype=ct, conaffinity=ca,
                explicit_contact_pair=g in explicit, collision_candidate=g in candidates))
            if kind in ('sphere', 'capsule', 'cylinder'):
                geoms[-1]['radius_m'] = float(model.geom_size[g, 0])
        mocap = int(model.body_mocapid[b])
        fixed_frame = b if parent is None or joints or mocap >= 0 else bodies[parent]['rigid_frame_body_id']
        bodies.append(dict(id=b, name=model.body(b).name or None, parent_id=parent,
            weld_body_id=int(model.body_weldid[b]), rigid_frame_body_id=fixed_frame, mocap_id=mocap,
            entity_scope=scopes[b], joints=joints, geoms=geoms))

    flexes = []
    for f in range(getattr(model, 'nflex', 0)):
        count = int(model.flex_vertnum[f])
        interpolated = hasattr(model,'flex_interp') and bool(model.flex_interp[f])
        if interpolated:
            start = int(model.flex_nodeadr[f])
            nodes = model.flex_nodebodyid[start:start+int(model.flex_nodenum[f])].tolist()
            vertices = None  # interpolated vertex positions depend on control nodes
            owners = nodes
        else:
            start = int(model.flex_vertadr[f])
            vertices = model.flex_vertbodyid[start:start+count].tolist()
            nodes = []
            owners = vertices
        element = int(model.flex_elemadr[f])
        edge = int(model.flex_edgeadr[f])
        nelem, nedge = int(model.flex_elemnum[f]), int(model.flex_edgenum[f])
        ct, ca = int(model.flex_contype[f]), int(model.flex_conaffinity[f])
        flexes.append(dict(id=f, name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, f),
            dimension=int(model.flex_dim[f]), compiled_rigid=bool(model.flex_rigid[f]),
            contype=ct, conaffinity=ca, collision_candidate=bool(ct or ca),
            render_group=int(model.flex_group[f]),
            vertex_count=count, element_count=nelem,
            interpolation='nodes' if interpolated else 'vertices', vertex_body_ids=vertices,
            node_body_ids=nodes, weld_body_ids=sorted({int(model.body_weldid[o]) for o in owners}),
            rigid_frame_body_ids=sorted({bodies[o]['rigid_frame_body_id'] for o in owners}),
            entity_scopes=sorted({scopes[o] for o in owners if scopes[o] is not None}),
            edge_stiffness=float(model.flex_edgestiffness[f]), edge_damping=float(model.flex_edgedamping[f]),
            rayleigh_damping=float(model.flex_damping[f]),
            has_element_stiffness=bool(model.flex_stiffness[element:element+nelem].any()),
            has_edge_bending_stiffness=bool(model.flex_bending[edge:edge+nedge].any())))
    equalities = []
    for e in range(model.neq):
        kind = mujoco.mjtEq(model.eq_type[e]).name.removeprefix('mjEQ_').lower()
        obj = mujoco.mjtObj(model.eq_objtype[e]).name.removeprefix('mjOBJ_').lower()
        equalities.append(dict(id=e, type=kind, object_type=kind if kind in ('joint','tendon','flex') else obj,
            object_ids=[int(model.eq_obj1id[e]),int(model.eq_obj2id[e])], active_at_reset=bool(model.eq_active0[e])))
    disabled = int(model.opt.disableflags)
    bits = mujoco.mjtDisableBit
    return dict(interpretation='Body joints connect to the parent. Geoms sharing a rigid_frame_body_id move '
                'rigidly together in the compiled body tree, including externally positioned mocap frames. '
                'weld_body_id is the raw MuJoCo collision weld ID. Geom masks and explicit pairs describe contact candidates. '
                'Render groups control display. Flex bindings give local vertex or control-node ownership. '
                'Joint and flex parameters describe the model. Actual deflection under load requires measured motion.',
                bodies=bodies, flexes=flexes, equalities=equalities,
                physics_options=dict(timestep_s=float(model.opt.timestep),
                                     spring_enabled=not bool(disabled & bits.mjDSBL_SPRING),
                                     damper_enabled=not bool(disabled & bits.mjDSBL_DAMPER),
                                     equality_enabled=not bool(disabled & bits.mjDSBL_EQUALITY)))


def probe_samples(model, data, frames, apply_frame, bodies, selectors, query, observed=None, default_entities=None,
                  geometry_observed=None):
    """Evaluate named collision groups against a posed reference row on the original source-frame clock."""
    import mujoco
    from .pair_witness import group_witness
    if set(query)-{'frames','pairs','entities','distance_limit_m'}:
        raise ValueError('Unknown scene probe query field')
    requested = query.get('frames',[])
    limit = float(query.get('distance_limit_m',1.0))
    if not 0 < limit < float('inf'):
        raise ValueError('Positive finite distance limit required')
    pairs = query.get('pairs',[])
    for a,b in pairs:
        if not selectors.get(a) or not selectors.get(b) or set(selectors[a]) & set(selectors[b]):
            raise ValueError(f'Select disjoint, nonempty collision groups: {a}, {b}')
    samples = []
    for frame in requested:
        if type(frame) is not int or frame not in frames:
            raise ValueError(f'Frame {frame} absent from source-aligned reference')
        i = frames.index(frame)
        apply_frame(i)
        mujoco.mj_forward(model,data)
        poses = {}
        for name in query.get('entities',bodies if default_entities is None else default_entities):
            bid = bodies[name]
            poses[name] = dict(position=data.xpos[bid].tolist(), quaternion_wxyz=data.xquat[bid].tolist())
            if observed is not None and name in observed:
                poses[name]['reference_observed'] = observed[name][i]
                if not observed[name][i]:
                    poses[name].update(position=None, quaternion_wxyz=None)
        gaps = []
        pair_cache = {}
        for a,b in pairs:
            if geometry_observed and any(g in geometry_observed and not geometry_observed[g][i]
                                         for group in (a,b) for g in selectors[group]):
                gaps.append(dict(a=a,b=b,signed_gap_m=None,within_query_range=None,nearest_geom_ids=None,
                                 surface_witness=None, reason='missing_reference_object_pose'))
                continue
            gaps.append(dict(a=a, b=b, **group_witness(model, data, selectors[a], selectors[b], limit, pair_cache)))
        samples.append(dict(source_frame=frame,entities=poses,gaps=gaps))
    return samples
