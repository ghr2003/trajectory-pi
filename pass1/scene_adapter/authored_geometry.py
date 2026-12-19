"""Compile reviewed closed convex OBJ groups and independent passive scene boxes."""
from collections import Counter
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np


def convex_volume_moments(path):
    """Integrate oriented tetrahedra of a closed convex OBJ in its local SI frame.

    Returns volume, centroid and unit-density inertia about the centroid.
    An interior integration origin avoids subtracting large world coordinates.
    """
    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        if fields[0] == 'v':
            vertices.append([float(x) for x in fields[1:4]])
        elif fields[0] == 'f':
            ids = [int(x.split('/')[0]) for x in fields[1:]]
            ids = [i-1 if i > 0 else len(vertices)+i for i in ids]
            if len(ids) < 3 or any(i < 0 or i >= len(vertices) for i in ids):
                raise ValueError('Invalid collision face indices: '+str(path))
            faces.extend((ids[0], ids[i], ids[i+1]) for i in range(1,len(ids)-1))
    xyz = np.asarray(vertices, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 4 or not np.isfinite(xyz).all() or not faces:
        raise ValueError('Volume integration needs finite closed collision geometry: '+str(path))
    edges = Counter(edge for a,b,c in faces for edge in ((a,b),(b,c),(c,a)))
    if any(n != 1 or edges[(v,u)] != 1 for (u,v),n in edges.items()):
        raise ValueError('Volume integration needs a closed consistently oriented mesh: '+str(path))
    origin = xyz.mean(axis=0)
    local = xyz-origin
    triangles = local[np.asarray(faces)]
    a,b,c = triangles.transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    norms = np.linalg.norm(normals, axis=1)
    if np.any(norms <= 1e-18):
        raise ValueError('Degenerate collision triangle in '+str(path))
    volume6 = np.einsum('ij,ij->i', a, normals)
    if float(volume6.sum()) < 0:
        volume6 = -volume6
        normals = -normals
    plane_tol = 1e-6 * max(float(np.max(np.abs(local))), 1e-12)
    if float(volume6.sum()) <= 0 or np.any(volume6 < -plane_tol * norms):
        raise ValueError('Collision part must enclose a convex positive volume: '+str(path))
    # Convexity is a geometric requirement, not an AABB/hull replacement.
    for vertex, normal, norm in zip(a, normals, norms):
        if np.max((local-vertex)@normal) > plane_tol * norm:
            raise ValueError('Collision part is not convex: '+str(path))
    volumes = volume6/6
    volume = float(volumes.sum())
    sums = triangles.sum(axis=1)
    centroid = np.einsum('i,ij->j',volumes,sums)/(4*volume)
    # Integral xx^T over tetrahedron (0,a,b,c): V/20*(ss^T+aa^T+bb^T+cc^T).
    second = np.einsum('i,ijk->jk',volumes,
        np.einsum('ni,nj->nij',sums,sums)+np.einsum('nki,nkj->nij',triangles,triangles))/20
    covariance = second-volume*np.outer(centroid,centroid)
    tensor = np.trace(covariance)*np.eye(3)-covariance
    if not np.isfinite(tensor).all() or np.linalg.eigvalsh(tensor)[0] <= 0:
        raise ValueError('Invalid integrated inertia: '+str(path))
    return volume, origin+centroid, tensor


def check_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name):
        raise ValueError('Expected a named geometry identifier')
    return name


def split_convex_groups(path, output):
    """Emit each o group as a closed convex mesh in the visual mesh's body frame."""
    vertices = []
    groups = {}
    faces = None
    for line in Path(path).read_text().splitlines():
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        if fields[0] == 'o':
            if len(fields) != 2 or check_name(fields[1]) in groups:
                raise ValueError('Each collision object needs a distinct name')
            faces = groups[fields[1]] = []
        elif fields[0] == 'v':
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[0] == 'f':
            if faces is None or len(fields) != 4:
                raise ValueError('Collision OBJ needs named groups with triangle faces')
            ids = [int(token.split('/')[0]) for token in fields[1:]]
            if not all(1 <= index <= len(vertices) for index in ids):
                raise ValueError('Collision mesh needs valid positive vertex indices')
            faces.append(ids)
    if not groups:
        raise ValueError('No named collision objects in authored mesh')
    output.mkdir(parents=True, exist_ok=False)
    pieces = []
    for name, faces in groups.items():
        used = sorted({v for face in faces for v in face})
        xyz = np.asarray([vertices[v-1] for v in used])
        ids = {v: i for i, v in enumerate(used)}
        if len(used) < 4 or not np.isfinite(xyz).all() or np.linalg.matrix_rank(xyz-xyz[0]) < 3:
            raise ValueError('Collision group must have finite, noncoplanar vertices: '+name)
        edges = Counter()
        body_center = xyz.mean(axis=0)
        rows = ['v '+' '.join(format(v, '.17g') for v in row) for row in xyz]
        for face in faces:
            a,b,c = [ids[v] for v in face]
            n = np.cross(xyz[b]-xyz[a], xyz[c]-xyz[a])
            norm = np.linalg.norm(n)
            if norm <= 1e-15:
                raise ValueError('Degenerate collision face in '+name)
            n /= norm
            group_tol = max(1e-9, 1e-6 * float(np.max(np.abs(xyz - body_center))))
            if (body_center-xyz[a]) @ n >= group_tol or np.max((xyz-xyz[a]) @ n) > group_tol:
                raise ValueError('Collision group needs outward faces of one convex solid: '+name)
            edges.update([(a,b),(b,c),(c,a)])
            rows.append(f'f {a+1} {b+1} {c+1}')
        if any(count != 1 or edges[(v,u)] != 1 for (u,v),count in edges.items()):
            raise ValueError('Collision group is not a closed oriented mesh: '+name)
        part = output/(name+'.obj')
        part.write_text('\n'.join(rows)+'\n')
        pieces.append(part)
    return pieces


def add_passive_boxes(world, records, existing, friction, fmt, pose_array):
    from scipy.spatial.transform import Rotation

    mapping = {}
    occupied = set(existing) | {'robot', 'world'}
    for name, spec in records.items():
        check_name(name)
        fields = {'kind','T_world_body','half_extents_m','rgba','evidence'}
        if spec.get('kind') == 'free':
            fields.update({'mass_kg','initial_support'})
        if (name in occupied or set(spec) != fields or spec['kind'] not in ('free','static')
                or not isinstance(spec['evidence'],str) or not spec['evidence'].strip()):
            raise ValueError('Invalid or conflicting passive scene body: '+name)
        pose = pose_array(spec['T_world_body'], 'passive body '+name)
        size = np.asarray(spec['half_extents_m'],float)
        rgba = np.asarray(spec['rgba'],float)
        if (pose.shape != (4,4) or size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0)
                or rgba.shape != (4,) or not np.isfinite(rgba).all() or np.any((rgba < 0)|(rgba > 1))):
            raise ValueError('Invalid passive box dimensions, pose or appearance: '+name)
        body_name = 'rgb_context_'+name
        geom_name = 'rgb_context_collision_'+name
        quat = Rotation.from_matrix(pose[:3,:3]).as_quat()
        body = ET.SubElement(world,'body',name=body_name,pos=fmt(pose[:3,3]),quat=fmt(quat[[3,0,1,2]]))
        dynamical = {}
        if spec['kind'] == 'free':
            mass = float(spec['mass_kg'])
            if not np.isfinite(mass) or mass <= 0:
                raise ValueError('Invalid passive free body mass')
            ET.SubElement(body,'freejoint',name='rgb_context_free_'+name)
            dynamical['mass'] = str(mass)
        ET.SubElement(body,'geom',name=geom_name,type='box',size=fmt(size),rgba=fmt(rgba),
                      friction=fmt(friction),contype='1',conaffinity='1',**dynamical)
        mapping[name] = dict(body_name=body_name,kind=spec['kind'],role='context',
                             collision_geoms=[geom_name],source_evidence=spec['evidence'])
    try:
        from pass1.frontend.support_graph import validate_initial_support_targets_dag
    except ImportError:
        from frontend.support_graph import validate_initial_support_targets_dag

    available = {**existing, **mapping}
    # First attach declared raw initial_support onto mapping entries so multi-tier passive free box DAGs validate cleanly
    for name, entity in mapping.items():
        if entity['kind'] == 'static':
            entity['initial_support'] = dict(mode='static', support_body_names=[])
        else:
            support = records[name]['initial_support']
            if not isinstance(support, dict) or set(support) != {'mode', 'support_entities'}:
                raise ValueError(f'Passive free box {name} requires initial_support mode and logical support entities')
            entity['initial_support'] = dict(mode=support['mode'], support_entities=support['support_entities'])
    resolved_passive: dict[str, dict[str, object]] = {}
    for name, entity in mapping.items():
        if entity['kind']=='static':
            continue
        support=records[name]['initial_support']
        mode, targets=support['mode'],support['support_entities']
        if (mode not in ('environment','hand_held','airborne') or not isinstance(targets,list)
                or not all(isinstance(target,str) and bool(target) for target in targets)
                or len(set(targets))!=len(targets) or bool(targets)!=(mode=='environment')):
            raise ValueError(f'Invalid initial support for passive free box {name}')
        bodies, dag_errs = validate_initial_support_targets_dag(
            name=name,
            entities=available,
            targets=targets,
            legacy=False,
        )
        if dag_errs:
            raise ValueError(f'Invalid initial support for passive free box {name}: {"; ".join(dag_errs)}')
        resolved_passive[name] = dict(mode=mode, support_body_names=bodies)
    for name, sup_doc in resolved_passive.items():
        mapping[name]['initial_support'] = sup_doc
    return mapping
