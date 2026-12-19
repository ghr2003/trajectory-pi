"""Resolve exposed contact skin from configured, compiled robot surface meshes."""
import base64
from functools import lru_cache
import hashlib
import zlib

import numpy as np

from .interaction_parts import _rotation


def _pack(array, dtype):
    return base64.b64encode(zlib.compress(np.asarray(array, dtype=dtype).tobytes())).decode('ascii')


def resolve_pad_surface(model, hand, surface_spec):
    import mujoco
    body = int(model.geom_bodyid[hand])
    if model.body(body).name != surface_spec['body']:
        raise ValueError('Contact proxy does not belong to its configured surface body')
    if not surface_spec['pad_mesh_names'] or not surface_spec['shell_mesh_names']:
        raise ValueError('This configured surface has no exposed-skin mesh definition')
    meshes = {}
    for role in ('pad', 'shell'):
        names = surface_spec[role + '_mesh_names']
        candidates = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                      and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                      and model.mesh(int(model.geom_dataid[g])).name in names]
        if len(candidates) != 1:
            raise ValueError(f'Expected exactly one configured {role} surface mesh')
        gid, = candidates
        mesh = int(model.geom_dataid[gid])
        name = model.mesh(mesh).name
        start, num = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start+num].astype(float) @ _rotation(model.geom_quat[gid]).T + model.geom_pos[gid]
        first, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        faces = model.mesh_face[first:first+count]
        if num > 65536 or np.any(faces < 0) or np.any(faces >= num):
            raise ValueError('Invalid compiled contact mesh indices')
        digest = hashlib.sha256(vertices.astype('<f8').tobytes() + faces.astype('<u2').tobytes()).hexdigest()
        meshes[role] = dict(visual_geom_id=gid, mesh_name=name, mesh_sha256=digest,
            identity_basis='compiled_body_local_vertices_and_triangles',
            vertex_count=int(num), triangle_count=int(count), vertices_body_local_m=_pack(vertices,'<f8'),
            triangle_indices=_pack(faces,'<u2'), mesh_scale=model.mesh_scale[mesh].tolist(),
            compiled_geom_pos_body_local_m=model.geom_pos[gid].tolist(),
            compiled_geom_quat_body_local_wxyz=model.geom_quat[gid].tolist())
    return dict(kind='directional_pad_face_v1', selection='outermost_exposed_pad_mesh', body_id=body,
                geometry_encoding='base64_zlib_f64le_vertices_u16le_triangles', meshes=meshes)


@lru_cache(maxsize=8)
def _ray_triangles(vertices, indices):
    def unpack(blob, dtype):
        return np.frombuffer(zlib.decompress(base64.b64decode(blob)), dtype=dtype).reshape(-1,3)
    v = unpack(vertices, '<f8')
    a, b, c = v[unpack(indices, '<u2')].transpose(1,0,2)
    ab, ac = b-a, c-a
    normals = np.cross(ab, ac)
    return a, ab, ac, normals, np.linalg.norm(normals, axis=1)


def _outer_hit(mesh, origin, ray):
    a, ab, ac, normals, areas = _ray_triangles(mesh['vertices_body_local_m'], mesh['triangle_indices'])
    eps = 128 * np.finfo(float).eps
    p = np.cross(ray, ac)
    det = np.einsum('ij,ij->i', ab, p)
    valid = np.abs(det) > eps * areas
    inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
    delta = origin-a
    u = np.einsum('ij,ij->i', delta, p)*inv
    q = np.cross(delta, ab)
    v = (q @ ray)*inv
    t = np.einsum('ij,ij->i', ac, q)*inv
    valid &= (u >= -eps) & (v >= -eps) & (u+v <= 1+eps) & (t > 0)
    if not valid.any():
        return None
    i = int(np.argmax(np.where(valid, t, -np.inf)))
    normal = normals[i] / areas[i]
    if normal @ ray < 0:
        normal = -normal
    return float(t[i]), i, normal


def exposed_skin(surface, origin, radial, toward_material):
    """Outermost visible material on the ray at the *actual contact's* axial station."""
    skin = surface['meshes']['pad']
    pad = _outer_hit(skin, origin, radial)
    if pad is None:
        return None
    shell = _outer_hit(surface['meshes']['shell'], origin, radial)
    eps = 128 * np.finfo(float).eps
    if shell is not None and pad[0]-shell[0] <= eps * max(1., pad[0], shell[0]):
        return None
    distance, index, normal = pad
    cosine = float(normal @ toward_material)
    if cosine <= eps:
        return None
    return dict(evidence='exposed_configured_skin_toward_material', body_id=surface['body_id'],
                visual_geom_id=skin['visual_geom_id'], mesh_sha256=skin['mesh_sha256'],
                triangle_index=index, point_body_local_m=(origin + distance*radial).tolist(),
                outward_normal_body_local=normal.tolist(), outward_to_material_cosine=cosine,
                skin_ray_distance_m=distance, shell_ray_distance_m=None if shell is None else shell[0],
                shell_occludes=False, force_measured=False)


def axial_candidates(surface, ends, radial):
    """Candidate stations where a flat parallel contact can move across a CAD seam."""
    axis = ends[1]-ends[0]
    length = np.linalg.norm(axis)
    axis /= length
    plane_normal = np.cross(axis, radial)
    fractions = [0., 1.]
    for mesh in surface['meshes'].values():
        a, ab, ac, _, _ = _ray_triangles(mesh['vertices_body_local_m'], mesh['triangle_indices'])
        for first, last in ((a,a+ab), (a+ab,a+ac), (a+ac,a)):
            d0, d1 = (first-ends[0]) @ plane_normal, (last-ends[0]) @ plane_normal
            crosses = (d0 <= 0) != (d1 <= 0)
            t = d0[crosses] / (d0[crosses]-d1[crosses])
            p = first[crosses] + t[:,None]*(last[crosses]-first[crosses]) - ends[0]
            u = (p @ axis) / length
            fractions.extend(u[(u > 0) & (u < 1) & (p @ radial > 0)])
    bounds = np.unique(fractions)
    middle = (bounds[1:]+bounds[:-1])/2
    return middle[np.argsort(np.abs(middle-.5))]
