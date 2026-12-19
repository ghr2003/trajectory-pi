"""Signed surface distance between two posed collision geoms. All output is in world metres."""
from itertools import product

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

G = mujoco.mjtGeom
_GEOM_PLANE = int(G.mjGEOM_PLANE)
_GEOM_SPHERE = int(G.mjGEOM_SPHERE)
_GEOM_CAPSULE = int(G.mjGEOM_CAPSULE)
_GEOM_BOX = int(G.mjGEOM_BOX)
_GEOM_MESH = int(G.mjGEOM_MESH)
_GEOM_CYLINDER = int(G.mjGEOM_CYLINDER)
_GEOM_ELLIPSOID = int(G.mjGEOM_ELLIPSOID)
BOUNDED = frozenset((
    _GEOM_SPHERE, _GEOM_CAPSULE, _GEOM_BOX, _GEOM_MESH,
    _GEOM_CYLINDER, _GEOM_ELLIPSOID,
))


def support(model, data, geom, direction):
    """Point on the compiled convex collision surface farthest along a unit vector."""
    rotation = data.geom_xmat[geom].reshape(3, 3)
    axis = direction @ rotation
    size = model.geom_size[geom]
    kind = int(model.geom_type[geom])
    if kind == _GEOM_MESH:
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
        point = vertices[np.argmax(vertices @ axis)]
    elif kind == _GEOM_BOX:
        point = np.sign(axis) * size
    elif kind == _GEOM_ELLIPSOID:
        point = size * size * axis / np.linalg.norm(size * axis)
    elif kind == _GEOM_CYLINDER:
        point = np.zeros(3)
        radial = np.linalg.norm(axis[:2])
        if radial:
            point[:2] = axis[:2] * size[0] / radial
        point[2] = np.sign(axis[2]) * size[1]
    else:
        point = axis * size[0]
        if kind == _GEOM_CAPSULE:
            point[2] += np.sign(axis[2]) * size[1]
    return data.geom_xpos[geom] + rotation @ point


def contains(model, data, geom, point, tol, mesh_planes):
    """A support-plane projection alone cannot detect a point beside a finite face."""
    local = (point-data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3,3)
    kind, size = int(model.geom_type[geom]), model.geom_size[geom]
    if kind == _GEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        if mesh not in mesh_planes:
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            mesh_planes[mesh] = ConvexHull(vertices).equations
        planes = mesh_planes[mesh]
        return np.max(planes[:,:3] @ local + planes[:,3]) <= tol
    if kind == _GEOM_BOX:
        return np.all(np.abs(local) <= size+tol)
    if kind == _GEOM_ELLIPSOID:
        return np.linalg.norm(local/(size+tol)) <= 1.
    if kind == _GEOM_CYLINDER:
        return np.linalg.norm(local[:2]) <= size[0]+tol and abs(local[2]) <= size[1]+tol
    if kind == _GEOM_CAPSULE:
        local[2] -= np.clip(local[2], -size[1], size[1])
    return np.linalg.norm(local) <= size[0]+tol


def closest_facet(hull):
    """Nearest point to the origin on a triangulated hull, with its barycentric weights."""
    triangles = hull.points[hull.simplices]
    a, b, c = triangles.transpose(1, 0, 2)
    normal = hull.equations[:, :3]
    foot = -hull.equations[:, 3, None] * normal
    cross = np.cross(b-a, c-a)
    area2 = np.einsum('ij,ij->i', cross, cross)
    def weight(x, y):
        numerator = np.einsum('ij,ij->i', np.cross(x-foot, y-foot), cross)
        return np.divide(numerator, area2, out=np.zeros_like(numerator), where=area2 > 0)
    weights = np.column_stack((weight(b,c), weight(c,a), weight(a,b)))
    # Also consider edges and vertices when the projection misses the triangle.
    distances = np.linalg.norm(foot, axis=1)
    distances[(area2 == 0) | (weights.min(axis=1) < -1e-12)] = np.inf
    for i, j in ((0,1), (1,2), (2,0)):
        start, end = triangles[:, i], triangles[:, j]
        edge = end-start
        t = np.clip(-np.einsum('ij,ij->i', start, edge) /
                    np.einsum('ij,ij->i', edge, edge), 0., 1.)
        dist = np.linalg.norm(start+t[:,None]*edge, axis=1)
        closer = dist < distances
        weights[closer] = 0.
        weights[closer, i] = 1.-t[closer]
        weights[closer, j] = t[closer]
        distances[closer] = dist[closer]
    i = int(distances.argmin())
    return hull.simplices[i], weights[i]


def convex_witness(model, data, a, b, tol):
    """Bracket distance with an inner hull of A-B and a supporting plane of the actual shapes."""
    points_a, points_b = [], []
    def add(axis):
        points_a.append(support(model, data, a, axis))
        points_b.append(support(model, data, b, -axis))
    # Corners give a three-dimensional starting hull even for aligned long, thin geoms.
    for axis in product((-1., 1.), repeat=3):
        add(np.array(axis) / np.sqrt(3.))
    for axis in np.vstack((np.eye(3), -np.eye(3))):
        add(axis)
    for _ in range(192):
        hull = ConvexHull(np.subtract(points_a, points_b))
        face, weights = closest_facet(hull)
        pa = weights @ np.asarray(points_a)[face]
        pb = weights @ np.asarray(points_b)[face]
        length = np.linalg.norm(pb-pa)
        inside = hull.equations[:, 3].max() <= 0.
        gap = -length if inside else length
        normal = (pb-pa)/gap if length > tol else hull.equations[hull.equations[:,3].argmax(), :3]
        add(normal)
        # When these planes coincide, the interpolated points are surface witnesses.
        error = np.dot(points_a[-1]-points_b[-1] - (pa-pb), normal)
        if abs(error) <= tol:
            if length <= tol:
                point = .5*(pa+pb)
                return 0., point, point, normal, 'convex_touch_within_tolerance'
            return gap, pa, pb, normal, 'convex_support'
    raise ValueError(f'Could not resolve a surface witness for geom IDs {a}, {b} within {tol:g} m')


def tangent_witness(model, data, a, b, point, limit, tol, scale):
    """Recover the normal at coincident native points; accept only a shared supporting plane."""
    axes = []
    for contact in data.contact[:data.ncon]:
        if set(contact.geom) == {a,b} and abs(contact.dist) <= tol:
            axes.append(contact.frame[:3] if contact.geom1 == a else -contact.frame[:3])
    axes.append(data.geom_xpos[b] - data.geom_xpos[a])

    def verified(axis):
        length = np.linalg.norm(axis)
        if length < 1e-12:
            return None
        normal = axis / length
        max_a = (support(model,data,a,normal) - point) @ normal
        min_b = (support(model,data,b,-normal) - point) @ normal
        if max(abs(max_a), abs(min_b)) <= tol:
            return 0., point, point, normal, 'touching_support'
        return None

    for axis in axes:
        result = verified(axis)
        if result is not None:
            return result
    # Probe the signed distance derivative in private posed data, restoring the geom before returning.
    # Unlike subtracting coincident endpoints this also works for tangency along overlapping edges.
    start = data.geom_xpos[b].copy()
    step = 1e-5 * scale
    gradient = np.zeros(3)
    try:
        for i in range(3):
            data.geom_xpos[b,i] = start[i] + step
            plus = mujoco.mj_geomDistance(model,data,a,b,max(limit,4*step),None)
            data.geom_xpos[b,i] = start[i] - step
            minus = mujoco.mj_geomDistance(model,data,a,b,max(limit,4*step),None)
            data.geom_xpos[b,i] = start[i]
            gradient[i] = (plus-minus)/(2*step)
    finally:
        data.geom_xpos[b] = start
    return verified(gradient)


def support_feature_witness(model, data, a, b, tol, mesh_planes):
    """Check actual supporting features when native proximity is ill-conditioned."""
    centers = data.geom_xpos[b]-data.geom_xpos[a]
    directions = [centers]
    for geom in (a,b):
        axes = data.geom_xmat[geom].reshape(3,3).T
        directions.extend(axes)
        directions.extend(-axes)
    # An inscribed sphere in each analytic solid provides a lower bound on penetration.
    def inner_radius(g):
        kind, size = int(model.geom_type[g]), model.geom_size[g]
        if kind in (_GEOM_SPHERE, _GEOM_CAPSULE):
            return size[0]
        if kind == _GEOM_CYLINDER:
            return min(size[:2])
        return min(size) if kind in (_GEOM_BOX, _GEOM_ELLIPSOID) else 0.
    depth_bound = max(0.,inner_radius(a)+inner_radius(b)-np.linalg.norm(centers))
    for contact in data.contact[:data.ncon]:
        if set(contact.geom) == {a,b}:
            directions.append(contact.frame[:3] if contact.geom1 == a else -contact.frame[:3])
    for direction in directions:
        length = np.linalg.norm(direction)
        if length < 1e-12:
            continue
        normal = direction/length
        sa, sb = support(model,data,a,normal), support(model,data,b,-normal)
        gap = (sb-sa) @ normal
        if gap < -depth_bound-tol:
            continue
        delta = gap*normal
        if contains(model,data,b,sa+delta,tol,mesh_planes):
            return gap, sa, sa+delta, normal, 'support_features'
        if contains(model,data,a,sb-delta,tol,mesh_planes):
            return gap, sb-delta, sb, normal, 'support_features'
    return None


def measured_pair(model, data, a, b, limit, mesh_planes):
    """Arguments sorted by native geom type then ID, including for reversed queries."""
    kinds = [int(k) for k in model.geom_type[[a, b]]]
    if kinds[0] == _GEOM_PLANE and kinds[1] in BOUNDED:
        normal = data.geom_xmat[a].reshape(3,3)[:,2]
        pb = support(model, data, b, -normal)
        gap = np.dot(pb-data.geom_xpos[a], normal)
        return gap, pb-gap*normal, pb, normal, 'plane_support'
    bounded = all(kind in BOUNDED for kind in kinds)
    centers = data.geom_xpos[b]-data.geom_xpos[a]
    if bounded and np.linalg.norm(centers)-sum(model.geom_rbound[[a,b]]) >= limit:
        return None
    segment = np.empty(6)
    gap = mujoco.mj_geomDistance(model, data, a, b, limit, segment)
    pa, pb = segment.reshape(2,3)
    length = np.linalg.norm(pb-pa)
    scale = max(*model.geom_rbound[[a,b]], np.linalg.norm(centers), 1e-3)
    tol = max(1e-9, 1e-7*scale)
    if gap < limit and length > tol and abs(length-abs(gap)) <= tol:
        normal = (pb-pa) / np.copysign(length, gap)
        if not bounded or (max(abs((support(model,data,a,normal)-pa) @ normal),
                               abs((support(model,data,b,-normal)-pb) @ normal)) <= tol
                           and contains(model,data,a,pa,tol,mesh_planes)
                           and contains(model,data,b,pb,tol,mesh_planes)):
            return gap, pa, pb, normal, 'native_surface'
    if bounded:
        if (length <= tol and abs(gap) <= tol and contains(model,data,a,pa,tol,mesh_planes)
                and contains(model,data,b,pb,tol,mesh_planes)):
            touching = tangent_witness(model, data, a, b, .5*(pa+pb), limit, tol, scale)
            if touching is not None:
                return touching
        features = support_feature_witness(model, data, a, b, tol, mesh_planes)
        return features if features is not None else convex_witness(model, data, a, b, tol)
    if gap < limit:
        # Terrain / plugin geometry has no general convex support function.
        for contact in data.contact[:data.ncon]:
            if set(contact.geom) == {a,b} and abs(contact.dist-gap) <= tol:
                normal = contact.frame[:3] if contact.geom1 == a else -contact.frame[:3]
                half = .5 * gap * normal
                return gap, contact.pos-half, contact.pos+half, normal, 'native_contact'
        raise ValueError(f'Native geometry returned no reliable surface points for geom IDs {a}, {b}')
    return None


def group_witness(model, data, ids_a, ids_b, limit, cache):
    best = None
    unresolved = []
    for a, b in product(ids_a, ids_b):
        key = tuple(sorted((a,b), key=lambda g: (model.geom_type[g],g)))
        if key not in cache:
            try:
                cache[key] = measured_pair(model, data, *key, limit, cache.setdefault('mesh_planes', {}))
            except (QhullError, ArithmeticError, ValueError) as error:
                cache[key] = error
        result = cache[key]
        if isinstance(result, Exception):
            unresolved.append([a,b])
            continue
        if result is None or result[0] >= limit:
            continue
        rank = (result[0], key)
        if best is None or rank < best[0]:
            best = (rank, a, b, result)
    if unresolved:
        return dict(signed_gap_m=None, within_query_range=None, nearest_geom_ids=None, surface_witness=None,
                    reason='unresolved_surface_geometry', unresolved_geom_pairs=unresolved)
    if best is None:
        return dict(signed_gap_m=None, within_query_range=False, nearest_geom_ids=None,
                    surface_witness=None, reason='outside_range_or_unsupported_pair')
    (_, key), a, b, (gap, pa, pb, normal, method) = best
    if key[0] != a:
        pa, pb, normal = pb, pa, -normal
    witness = dict(point_a_world_m=pa.tolist(), point_b_world_m=pb.tolist(),
                   normal_a_to_b_world=normal.tolist(), move_a_to_touch_world_m=(pb-pa).tolist(),
                   method=method)
    return dict(signed_gap_m=float(gap), within_query_range=True, nearest_geom_ids=[a,b], surface_witness=witness)
