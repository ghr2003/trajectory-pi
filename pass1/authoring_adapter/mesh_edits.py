"""CUDA vertex edits with immutable appearance and collision inputs."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pass1.geometry.appearance import load_obj, transform_obj
from scene_adapter.adapter import ref, require


def axis_index(axis):
    require(type(axis) is int and axis in (0, 1, 2) or isinstance(axis, str) and axis in ('x', 'y', 'z'),
            'Mesh axes must be x, y, z or their zero-based index')
    return 'xyz'.index(axis) if isinstance(axis, str) else axis


def components(vertices, faces):
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    welded = inverse[faces]
    active, ids = np.unique(welded, return_inverse=True)
    edges = ids.reshape(-1, 3)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(active),) * 2)
    count, labels = connected_components(graph, directed=False)
    face_labels = labels[ids.reshape(-1, 3)[:, 0]]
    return count, face_labels, unique[active], labels


def prune_faces(vertices, faces, edit):
    count, labels, unique, vertex_labels = components(vertices, faces)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    volumes = np.abs(np.bincount(labels, weights=np.einsum('ij,ij->i', a, np.cross(b, c)) / 6., minlength=count))
    sizes = np.bincount(labels, minlength=count)
    main = int(np.lexsort((sizes, volumes))[-1])
    has_fraction = 'min_volume_fraction' in edit and edit['min_volume_fraction'] is not None
    has_distance = 'max_distance_m' in edit and edit['max_distance_m'] is not None
    if not has_fraction and not has_distance:
        keep = np.zeros(count, dtype=bool)
        keep[main] = True
        return keep[labels]
    fraction = float(edit.get('min_volume_fraction', 0.))
    distance = float(edit.get('max_distance_m', np.inf))
    require(np.isfinite(fraction) and 0. <= fraction <= 1. and distance >= 0.,
            'Invalid component volume or distance cutoff')
    keep = volumes >= fraction * volumes.sum()
    if np.isfinite(distance):
        from scipy.spatial import cKDTree

        tree = cKDTree(unique[vertex_labels == main])
        nearest = np.full(count, np.inf)
        np.minimum.at(nearest, vertex_labels, tree.query(unique)[0])
        keep &= nearest <= distance
    keep[main] = True
    return keep[labels]


def move_vertices(vertices, edit, torch):
    op = edit['op']
    vector = lambda value: torch.as_tensor(value, dtype=vertices.dtype, device=vertices.device)
    if op == 'anchored_scale':
        axis = axis_index(edit['axis'])
        coordinate = vertices[:, axis]
        low, high = coordinate.min(), coordinate.max()
        anchor = edit['anchor']
        if isinstance(anchor, str):
            require(anchor in ('min', 'max', 'center'), 'Invalid stationary mesh anchor')
            anchor = {'min': low, 'max': high, 'center': (low + high) / 2.}[anchor]
        scale = float(edit['scale'])
        require(np.isfinite(scale) and scale > 0., 'Mesh scaling must be positive and finite')
        vertices[:, axis] = anchor + (coordinate - anchor) * scale
    elif op == 'scoped_box_scale':
        bounds = vector(edit['bounds_m'])
        raw_scale = edit['scale_xyz'] if 'scale_xyz' in edit else edit.get('scale')
        require(raw_scale is not None, 'scoped_box_scale requires scale_xyz (3 positive numbers)')
        scale, anchor = vector(raw_scale), vector(edit['anchor_m'])
        width = float(edit['blend_m'])
        require(bounds.shape == (3, 2) and bool((bounds[:, 0] < bounds[:, 1]).all())
                and scale.shape == anchor.shape == (3,) and bool((scale > 0.).all())
                and np.isfinite(width) and width > 0., 'Invalid scoped box deformation')
        distance = torch.maximum(bounds[:, 0] - vertices, vertices - bounds[:, 1]).clamp(min=0.)
        weight = (.5 * (1. + torch.cos(torch.pi * (distance / width).clamp(max=1.)))).prod(dim=1)
        vertices += weight[:, None] * (vertices - anchor) * (scale - 1.)
    elif op == 'hinge_bend':
        axis, bend = axis_index(edit['along_axis']), axis_index(edit['bend_axis'])
        pivot = vector(edit['pivot_m'])
        width, angle = float(edit['blend_m']), float(edit['angle_rad'])
        require(axis != bend and pivot.shape == (3,) and np.isfinite([width, angle]).all()
                and width > 0., 'Invalid hinge bend')
        delta = vertices - pivot
        phase = (delta[:, axis] / width).clamp(0., 1.)
        rotations = angle * .5 * (1. - torch.cos(torch.pi * phase))
        x, y = (bend + 1) % 3, (bend + 2) % 3
        sine, cosine = torch.sin(rotations), torch.cos(rotations)
        vertices[:, x] = pivot[x] + delta[:, x] * cosine - delta[:, y] * sine
        vertices[:, y] = pivot[y] + delta[:, x] * sine + delta[:, y] * cosine
    else:
        raise ValueError(f'Unsupported mesh edit {op!r}')
    require(bool(torch.isfinite(vertices).all()), 'Mesh edit generated nonfinite vertices')
    return vertices


def normal_transport(vertices, faces, torch):
    corners = vertices[faces]
    normal = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    norms = torch.linalg.vector_norm(normal, dim=1)
    require(bool((norms > 0.).any()), 'Mesh edit collapsed all faces')
    # Accumulate incident face normals in strict ascending face-index order on CPU float64:
    # CUDA `index_add_` uses non-deterministic floating-point atomics that perturb exported
    # OBJ `vn` normals by 1 ULP across runs and break content-addressed caches.
    faces_np = faces.detach().cpu().numpy()
    normal_np = normal.detach().cpu().numpy().astype(np.float64, copy=False)
    smooth_np = np.zeros((int(vertices.shape[0]), 3), dtype=np.float64)
    for corner in range(3):
        np.add.at(smooth_np, faces_np[:, corner], normal_np)
    smooth = torch.as_tensor(smooth_np, dtype=vertices.dtype, device=vertices.device)
    vertex_norms = torch.linalg.vector_norm(smooth, dim=1, keepdim=True)
    unit = smooth / vertex_norms.clamp_min(1e-12)
    degenerate = vertex_norms <= 1e-12
    if bool(degenerate.any()):
        fallback = torch.zeros_like(unit)
        fallback[:, 2] = 1.
        unit = torch.where(degenerate, fallback, unit)
    return unit


def write_edited_obj(source, output, mesh, vertices, normals, keep):
    attachments = transform_obj(source, output, None)
    material_headers = [line for line in output.read_text().splitlines() if line.startswith('mtllib ')]
    lines = material_headers
    chosen = np.asarray([row['corners'][index][0] for row, valid in zip(mesh['faces'], keep, strict=True) if valid
                         for index in range(3)], dtype=int)
    indices = np.unique(chosen)
    remap = dict(zip(indices, range(1, len(indices) + 1), strict=True))
    for index in indices:
        color = mesh['colors'][index] or []
        lines.append('v ' + ' '.join(format(float(value), '.17g') for value in (*vertices[index], *color)))
    lines.extend('vt {:.17g} {:.17g}'.format(*row) for row in mesh['uv'])
    lines.extend('vn {:.17g} {:.17g} {:.17g}'.format(*normals[index]) for index in indices)
    group, material = None, None
    for face, active in zip(mesh['faces'], keep, strict=True):
        if not active:
            continue
        if face['group'] != group:
            group = face['group']
            lines.append('g ' + group)
        if face['material'] != material:
            material = face['material']
            lines.append('usemtl ' + (material or 'off'))
        tokens = []
        for vertex, uv, _ in face['corners']:
            index = remap[vertex]
            tokens.append(f'{index}/{uv + 1 if uv is not None else ""}/{index}')
        lines.append('f ' + ' '.join(tokens))
    output.write_text('\n'.join(lines) + '\n')
    return attachments


def edit_mesh(source, output, operations, *, device='cuda'):
    import torch

    if device == 'cuda':
        require(torch.cuda.is_available(), 'Mesh edits require the configured CUDA runtime')
    mesh = load_obj(source)
    original = mesh['vertices']
    faces = np.asarray([[corner[0] for corner in row['corners']] for row in mesh['faces']], dtype=int)
    require(len(original) and len(faces) and np.isfinite(original).all(), 'Expected a finite nonempty triangle mesh')
    vertices = torch.tensor(original, dtype=torch.float64, device=device)
    keep = np.ones(len(faces), dtype=bool)
    for edit in operations:
        if edit['op'] == 'prune_disconnected':
            keep[keep] &= prune_faces(vertices.cpu().numpy(), faces[keep], edit)
        else:
            vertices = move_vertices(vertices, edit, torch)
    surviving = faces[keep]
    require(len(surviving), 'No mesh faces remain after editing')
    normals = normal_transport(vertices, torch.as_tensor(surviving, device=device), torch).cpu().numpy()
    output = Path(output)
    final = vertices.cpu().numpy()
    appearance = write_edited_obj(source, output, mesh, final, normals, keep)
    visible = final[np.unique(surviving)]
    return dict(**ref(output), appearance=appearance,
                original_bounds_m=[original.min(0).tolist(), original.max(0).tolist()],
                local_bounds_m=[visible.min(0).tolist(), visible.max(0).tolist()],
                component_count=components(final, surviving)[0])
