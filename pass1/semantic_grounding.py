"""Ground RGB phase semantics in the canonical calibrated native scene."""
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import linprog


def camera_points(points, camera):
    return (points - camera[:3, 3]) @ camera[:3, :3]


def project(points, intrinsics):
    homogeneous = points @ intrinsics.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def axes_of(vertices):
    _, _, rows = np.linalg.svd(vertices - vertices.mean(axis=0), full_matrices=False)
    axes = rows.T
    signs = np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(3)])
    axes *= signs
    axes[:, -1] *= np.sign(np.linalg.det(axes))
    return axes


def owned_pixels(owned, image_size_wh):
    height, width = owned.shape
    pixels = np.column_stack(np.nonzero(owned)[::-1])
    # OpenCV area downsampling places cell centers half a cell from the edge.
    return (pixels + .5) * (np.asarray(image_size_wh) / [width, height]) - .5


def silhouette_alignment(vertices, intrinsics, image_size_wh, observations, *, dilation_px):
    """Scale only when independent unoccluded views support the same correction."""
    axes = axes_of(vertices)
    center = vertices.mean(0)
    centered = (vertices - center) @ axes
    spans = np.ptp(centered, axis=0)
    evidence = [[] for _ in spans]
    visibility = []
    for frame, pose, camera, owned, occlusion in observations:
        if occlusion.shape != owned.shape:
            raise ValueError('Prepared ownership and occlusion grids differ')
        pixels = owned_pixels(owned, image_size_wh)
        if not len(pixels):
            continue
        cam_center = camera_points((center @ pose[:3, :3].T + pose[:3, 3])[None], camera)[0]
        camera_axes = camera[:3, :3].T @ pose[:3, :3] @ axes
        homogeneous = intrinsics @ cam_center
        initial = cam_center + centered @ camera_axes.T
        if not np.all(initial @ intrinsics[2] > 0):
            continue
        derivatives = intrinsics @ camera_axes
        tangents = (derivatives[:2] - homogeneous[:2, None] / homogeneous[2] * derivatives[2]) / homogeneous[2]
        lengths = np.linalg.norm(tangents, axis=0)
        touch = binary_dilation(occlusion, structure=np.ones((3, 3), dtype=bool))
        touch[[0, -1], :] = True
        touch[:, [0, -1]] = True
        blocked = touch[owned]
        step = np.asarray(image_size_wh) / np.asarray(owned.shape[::-1])
        before = project(initial, intrinsics)
        for axis, length in enumerate(lengths):
            if length <= np.finfo(float).eps * np.linalg.norm(derivatives) / homogeneous[2]:
                continue
            direction = tangents[:, axis] / length
            contribution = np.abs(direction @ tangents) * spans
            if contribution[axis] <= contribution.sum() - contribution[axis]:
                continue
            values = pixels @ direction
            lo, hi = values.min(), values.max()
            pixel = np.abs(direction) @ step
            margin = (dilation_px + .5) * pixel
            edges = ((values <= lo + pixel / 2), (values >= hi - pixel / 2))
            truncated = [bool(blocked[edge].any()) for edge in edges]
            projection = before @ direction
            delta = float(hi - lo - np.ptp(projection))
            visibility.append(dict(frame=int(frame), axis=axis, truncated_sides=truncated,
                                   span_difference_px=delta, margin_px=float(margin)))
            # A truncated extent is only a lower bound. It provides no
            # upper envelope or evidence that the original extent is too large.
            if hi > lo and not any(truncated):
                evidence[axis].append((delta, margin, frame, direction, lo, hi, cam_center, camera_axes))
    selected = {}
    consistency = []
    bounds = []
    for axis, rows in enumerate(evidence):
        median_delta = float(np.median([row[0] for row in rows])) if rows else None
        median_margin = float(np.median([row[1] for row in rows])) if rows else None
        direction = 'fixed'
        if len(rows) >= 2:
            significant = [np.sign(row[0]) for row in rows if abs(row[0]) > 2 * row[1]]
            if median_delta > 2 * median_margin and significant and min(significant) > 0:
                bounds.append((1., None))
                direction = 'expand'
            elif median_delta < -2 * median_margin and significant and max(significant) < 0:
                bounds.append((np.finfo(float).eps, 1.))
                direction = 'shrink'
            if direction != 'fixed':
                selected[axis] = min(rows, key=lambda row: (abs(row[0] - median_delta), row[2]))
        consistency.append(dict(axis=axis, unoccluded_observations=len(rows),
                                median_span_difference_px=median_delta, median_margin_px=median_margin,
                                decision=direction))
    scale = np.ones(3)
    shift = np.zeros(3)
    dimensions = np.asarray(list(selected), dtype=int)
    if len(dimensions):
        fixed = [axis for axis in range(3) if axis not in selected]
        coefficients, limits = [], []
        for _, margin, _, direction, lo, hi, cam_center, camera_axes in selected.values():
            unchanged = cam_center + centered[:, fixed] @ camera_axes[:, fixed].T
            numerator = direction @ intrinsics[:2]
            planes = (-(numerator - (lo - margin) * intrinsics[2]),
                       numerator - (hi + margin) * intrinsics[2], -intrinsics[2])
            for plane in planes:
                slope = plane @ camera_axes[:, dimensions]
                coefficients.append(np.column_stack((centered[:, dimensions] * slope,
                    np.broadcast_to(slope, (len(vertices), len(dimensions))))))
                limits.append(-unchanged @ plane)
        result = linprog(np.r_[-np.ones(len(dimensions)), np.zeros(len(dimensions))],
                         A_ub=np.concatenate(coefficients), b_ub=np.concatenate(limits),
                         bounds=bounds + [(None, None)] * len(dimensions), method='highs')
        if not result.success:
            raise ValueError('Multi-view silhouette envelopes have no feasible signed scale: ' + result.message)
        scale[dimensions], shift[dimensions] = np.split(result.x, 2)
    matrix = (axes * scale) @ axes.T
    local_translation = center - matrix @ center + axes @ shift
    measurements = []
    for axis, (_, margin, frame, direction, lo, hi, cam_center, camera_axes) in selected.items():
        before = project(cam_center + centered @ camera_axes.T, intrinsics) @ direction
        after = project(cam_center + (centered * scale + shift) @ camera_axes.T, intrinsics) @ direction
        measurements.append(dict(axis=axis, source_frame=int(frame), mask_extent_px=[float(lo), float(hi)],
            envelope_px=[float(lo - margin), float(hi + margin)], before_px=[float(before.min()), float(before.max())],
            after_px=[float(after.min()), float(after.max())]))
    return matrix, local_translation, dict(principal_scale=scale.tolist(),
        principal_translation_m=shift.tolist(), local_translation_m=local_translation.tolist(),
        original_dimensions_m=spans.tolist(), calibrated_dimensions_m=(spans * scale).tolist(),
        silhouette=measurements, axis_evidence=consistency, visibility_evidence=visibility)


def clearance(vertices, poses, plane):
    normals = plane[:3] @ poses[:, :3, :3]
    return np.min(normals @ vertices.T, axis=1) + poses[:, :3, 3] @ plane[:3] + plane[3]


def project_support(vertices, poses, cameras, plane, *, contact=False, strictly_above=False):
    """Translate the least distance on the source ray to satisfy a half-space."""
    result = poses.copy()
    center = result[:, :3, 3]
    ray = center - cameras[:, :3, 3]
    depth = np.linalg.norm(ray, axis=1)
    ray /= depth[:, None]
    normal = plane[:3]
    gap = clearance(vertices, result, plane)
    numerator = -gap
    roundoff = np.finfo(float).eps * (np.linalg.norm(center, axis=1) + np.linalg.norm(vertices, axis=1).max() + abs(plane[3]))
    numerator += roundoff * strictly_above
    if not contact:
        numerator = np.maximum(numerator, 0.)
    slope = ray @ normal
    with np.errstate(divide='ignore', invalid='ignore'):
        correction = numerator / slope
    valid_ray = (np.abs(slope) > np.sqrt(np.finfo(float).eps)) & (depth + correction > 0.)
    axis = np.where(valid_ray[:, None], ray, normal)
    step = np.where(valid_ray, correction, numerator)
    center += step[:, None] * axis
    # One outward rounding unit avoids a negative gap from cancellation.
    residual = -clearance(vertices, result, plane)
    repair = (residual > 0.) | ((residual == 0.) & strictly_above)
    unit = np.spacing(np.maximum(np.linalg.norm(center, axis=1), np.max(np.linalg.norm(vertices, axis=1))))
    center[repair] += (residual[repair] + unit[repair])[:, None] * normal
    return result


def nearest_pair(model, data, hand_geoms, objects, *, ceiling=np.inf, distance_limit=None):
    import mujoco

    nearest = None
    segment = np.empty(6)
    pairs = ((first, second) for first in hand_geoms for second in objects)
    if distance_limit is not None:
        hand_ids = np.asarray(hand_geoms, dtype=int)
        object_ids = np.asarray(objects, dtype=int)
        r0, r1 = model.geom_rbound[hand_ids, None], model.geom_rbound[None, object_ids]
        centers = data.geom_xpos[hand_ids, None] - data.geom_xpos[None, object_ids]
        distance = r0 + r1 + max(0., ceiling)
        possible = (np.einsum('ijk,ijk->ij', centers, centers) <= distance**2) | (r0 <= 0.) | (r1 <= 0.)
        # Disjoint enclosing spheres cannot contain an overlapping pair.
        pairs = ((hand_ids[i], object_ids[j]) for i, j in np.argwhere(possible))
    for first, second in pairs:
        distmax = (max(np.sqrt(np.finfo(float).eps), ceiling)
                   if distance_limit is None else distance_limit)
        distance = mujoco.mj_geomDistance(model, data, int(first), int(second), distmax, segment)
        if distance < ceiling:
            ceiling = distance
            nearest = float(distance), int(first), int(second), segment.copy()
    return nearest
