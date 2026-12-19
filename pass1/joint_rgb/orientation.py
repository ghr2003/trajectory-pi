"""Source-clock view selection, supported rotation seed selection, and resting-base geometry."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError

RESTING_POSES = ('flat_broad_face', 'upright_base', 'unknown')
PRIMARY_SUPPORT_ANGLE_DEG = 25.0
RELAXED_SUPPORT_ANGLE_DEG = 45.0


def diverse_views(times, world_rotations, camera_rotations, quality, layout_index, limit=16):
    """Cover the clip, then choose separated MoSE3 and camera-relative poses."""
    count = len(times)
    if count <= limit:
        return np.arange(count)

    quality = np.clip(np.asarray(quality, dtype=float), 0., 1.)
    duration = times[-1] - times[0]
    clock = (times - times[0]) / duration
    relative = camera_rotations.transpose(0, 2, 1) @ world_rotations
    selected = []
    separation = np.full(count, np.inf)

    def add(index):
        if index in selected:
            return
        selected.append(index)
        world_angle = angular_distance(world_rotations, index)
        view_angle = angular_distance(relative, index)
        distance = np.maximum(world_angle, view_angle) + np.abs(clock[index] - clock)
        np.minimum(separation, distance, out=separation)
        separation[index] = -np.inf

    add(layout_index)
    # Keep the first and last observations, even when the object has little
    # MoSE3 motion or the anchor was selected from a mid-clip working view.
    add(0)
    add(count - 1)
    for start, stop in zip(np.linspace(0, 1, 5)[:-1], np.linspace(0, 1, 5)[1:]):
        eligible = np.flatnonzero((clock >= start) & (clock <= stop) & np.isfinite(separation))
        if len(eligible):
            score = separation[eligible] * (0.5 + 0.5 * quality[eligible])
            add(int(eligible[np.argmax(score)]))
    while len(selected) < limit:
        add(int(np.argmax(separation * (0.5 + 0.5 * quality))))
    return np.sort(selected)


def angular_distance(rotations, index):
    cosine = (np.einsum('nij,ij->n', rotations, rotations[index]) - 1.) / 2.
    return np.arccos(cosine.clip(-1., 1.)) / np.pi


def principal_axes_and_extents(vertices, faces=None):
    """Deterministic principal axes (columns, descending variance) and extents along each axis."""
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3:
        raise ValueError('At least three 3D vertices are required for principal axes')
    moment = None
    if faces is not None and len(faces):
        f = np.asarray(faces, dtype=np.int64)
        triangles = v[f]
        area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        if np.isfinite(area).all() and area.sum() > 0:
            weights = area / area.sum()
            center = weights @ triangles.mean(1)
            shifted = triangles - center
            sums = shifted.sum(1)
            moment = (np.einsum('t,tvi,tvj->ij', weights, shifted, shifted)
                      + np.einsum('t,ti,tj->ij', weights, sums, sums)) / 12.0
    if moment is None:
        shifted = v - v.mean(axis=0)
        moment = (shifted.T @ shifted) / max(len(v), 1)
    _, axes = np.linalg.eigh(moment)
    axes = axes[:, ::-1].copy()
    for i in range(3):
        sign = np.sign(axes[np.abs(axes[:, i]).argmax(), i])
        axes[:, i] *= 1.0 if sign == 0 else sign
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    extents = np.ptp(v @ axes, axis=0)
    return axes, extents


def thin_principal_axis(vertices, faces=None):
    """Return the deterministic unit shortest/thin principal axis of a mesh."""
    axes, extents = principal_axes_and_extents(vertices, faces)
    thin = axes[:, int(np.argmin(extents))].copy()
    norm = float(np.linalg.norm(thin))
    if norm <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return thin / norm


def _is_significant_rgb_conflict(rgb_score_gap, global_best_cost):
    return bool(rgb_score_gap > max(1.5, 0.25 * abs(float(global_best_cost))))


def select_supported_rotation_hypothesis(
    scores,
    rotations,
    plane_normal,
    support_mask,
    thin_axis_local,
    *,
    resting_pose='unknown',
    source_frames=None,
):
    """Select one of the candidate local rotations using 2D scores and supported-frame geometry.

    Only supported frames constrain support-plane compatibility; motion after pickup stays
    purely driven by video/MoSE3 observations.
    """
    if resting_pose not in RESTING_POSES:
        raise ValueError(f'Invalid resting_pose {resting_pose!r}; allowed: {RESTING_POSES}')
    score_arr = np.asarray(scores, dtype=float)
    rot_arr = np.asarray(rotations, dtype=float)
    count = len(score_arr)
    if count < 1 or rot_arr.shape[0] != count or rot_arr.ndim != 4 or rot_arr.shape[2:] != (3, 3):
        raise ValueError('scores (H,) and rotations (H, F, 3, 3) shapes disagree')
    support = np.asarray(support_mask, dtype=bool)
    if support.shape != (rot_arr.shape[1],):
        raise ValueError('support_mask must match scored frame count')

    global_best = int(np.argmin(score_arr))
    if np.isclose(score_arr[global_best], score_arr[0], rtol=1e-10, atol=1e-10):
        global_best = 0
    global_best_cost = float(score_arr[global_best])

    used_supported_frames = []
    if source_frames is not None:
        sf = np.asarray(source_frames, dtype=int)
        used_supported_frames = sf[support].tolist()
    elif support.any():
        used_supported_frames = np.flatnonzero(support).astype(int).tolist()

    has_support = plane_normal is not None and bool(support.any())
    thin_angles = None
    upright_angles = None
    if has_support:
        n = np.asarray(plane_normal, dtype=float).reshape(3)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 1e-12 or not np.isfinite(n).all():
            has_support = False
        else:
            n = n / n_norm

    if has_support:
        sup_rots = rot_arr[:, support]  # (H, S, 3, 3)
        thin_vec = np.asarray(thin_axis_local, dtype=float).reshape(3)
        thin_vec = thin_vec / max(float(np.linalg.norm(thin_vec)), 1e-12)
        world_thin = np.einsum('hsij,j->hsi', sup_rots, thin_vec)
        thin_cos = np.abs(np.einsum('hsi,i->hs', world_thin, n)).clip(0.0, 1.0)
        thin_angles = np.degrees(np.arccos(thin_cos)).mean(axis=1)

        # Hypothesis 0's body-local axis aligned with support normal on supported frames.
        body_up_per_frame = np.einsum('sji,j->si', sup_rots[0], n)
        body_up_mean = body_up_per_frame.mean(axis=0)
        up_norm = float(np.linalg.norm(body_up_mean))
        if up_norm <= 1e-9:
            body_up_mean = body_up_per_frame[0]
            up_norm = max(float(np.linalg.norm(body_up_mean)), 1e-12)
        body_up_0 = body_up_mean / up_norm
        world_up = np.einsum('hsij,j->hsi', sup_rots, body_up_0)
        up_cos = np.einsum('hsi,i->hs', world_up, n).clip(-1.0, 1.0)
        upright_angles = np.degrees(np.arccos(up_cos)).mean(axis=1)

        def pick_best(compatible_ids):
            chosen = min(compatible_ids, key=lambda idx: float(score_arr[idx]))
            if 0 in compatible_ids and np.isclose(score_arr[chosen], score_arr[0], rtol=1e-10, atol=1e-10):
                chosen = 0
            return int(chosen)

        if resting_pose == 'flat_broad_face':
            compatible = [int(i) for i in range(count) if float(thin_angles[i]) <= PRIMARY_SUPPORT_ANGLE_DEG]
            relaxed = False
            if not compatible:
                compatible = [int(i) for i in range(count) if float(thin_angles[i]) <= RELAXED_SUPPORT_ANGLE_DEG]
                relaxed = bool(compatible)
            if compatible:
                selected = pick_best(compatible)
                rgb_gap = float(score_arr[selected] - global_best_cost)
                conflict = _is_significant_rgb_conflict(rgb_gap, global_best_cost)
                if relaxed:
                    reason = ('flat_broad_face_relaxed_45deg_with_rgb_conflict' if conflict
                              else 'flat_broad_face_relaxed_45deg')
                else:
                    reason = ('flat_broad_face_support_compatible_with_rgb_conflict' if conflict
                              else 'flat_broad_face_support_compatible')
            else:
                compatible = list(range(count))
                selected = global_best
                rgb_gap = float(score_arr[selected] - global_best_cost)
                conflict = True
                reason = 'flat_broad_face_no_compatible_candidate_fallback_global_best'
        elif resting_pose == 'upright_base':
            compatible = [int(i) for i in range(count) if float(upright_angles[i]) <= PRIMARY_SUPPORT_ANGLE_DEG]
            relaxed = False
            if not compatible:
                compatible = [int(i) for i in range(count) if float(upright_angles[i]) <= RELAXED_SUPPORT_ANGLE_DEG]
                relaxed = bool(compatible)
            if compatible:
                selected = pick_best(compatible)
                rgb_gap = float(score_arr[selected] - global_best_cost)
                conflict = _is_significant_rgb_conflict(rgb_gap, global_best_cost)
                if relaxed:
                    reason = ('upright_base_relaxed_45deg_with_rgb_conflict' if conflict
                              else 'upright_base_relaxed_45deg')
                else:
                    reason = ('upright_base_support_compatible_with_rgb_conflict' if conflict
                              else 'upright_base_support_compatible')
            else:
                compatible = list(range(count))
                selected = global_best
                rgb_gap = float(score_arr[selected] - global_best_cost)
                conflict = True
                reason = 'upright_base_no_compatible_candidate_fallback_global_best'
        else:
            compatible = list(range(count))
            margin = max(0.05, 0.02 * abs(global_best_cost))
            if (float(score_arr[0]) - global_best_cost) <= margin or np.isclose(
                    score_arr[global_best], score_arr[0], rtol=1e-10, atol=1e-10):
                selected = 0
                reason = 'unknown_retained_initial_within_margin'
            else:
                selected = global_best
                reason = 'unknown_global_best_rgb_evidence'
            rgb_gap = float(score_arr[selected] - global_best_cost)
            conflict = False
    else:
        compatible = list(range(count))
        margin = max(0.05, 0.02 * abs(global_best_cost))
        if (float(score_arr[0]) - global_best_cost) <= margin or np.isclose(
                score_arr[global_best], score_arr[0], rtol=1e-10, atol=1e-10):
            selected = 0
            reason = 'no_supported_frames_retained_initial_within_margin'
        else:
            selected = global_best
            reason = 'no_supported_frames_global_best_rgb_evidence'
        rgb_gap = float(score_arr[selected] - global_best_cost)
        conflict = False

    return dict(
        hypothesis=int(selected),
        resting_pose=resting_pose,
        used_supported_frames=used_supported_frames,
        candidate_thin_axis_support_angles_deg=(None if thin_angles is None else [float(x) for x in thin_angles]),
        candidate_upright_angles_deg=(None if upright_angles is None else [float(x) for x in upright_angles]),
        compatible_hypotheses=compatible,
        global_best_hypothesis=int(global_best),
        global_best_cost=global_best_cost,
        selected_cost=float(score_arr[selected]),
        rgb_score_gap=rgb_gap,
        orientation_conflict=bool(conflict),
        selection_reason=reason,
    )


def _tangent_basis(unit_normal):
    u = np.asarray(unit_normal, dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = ref - float(ref @ u) * u
    t1 /= max(float(np.linalg.norm(t1)), 1e-12)
    t2 = np.cross(u, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-12)
    return t1, t2


def _footprint_2d(pts_2d):
    """Return (convex_hull_area, diameter, ordered_hull_vertex_indices) for 2D points."""
    q = np.asarray(pts_2d, dtype=float)
    if len(q) < 3:
        span = float(np.linalg.norm(q.max(axis=0) - q.min(axis=0))) if len(q) >= 2 else 0.0
        return 0.0, span, None
    try:
        hull = ConvexHull(q)
    except QhullError:
        span = float(np.linalg.norm(q.max(axis=0) - q.min(axis=0)))
        return 0.0, span, None
    hv = q[hull.vertices]
    diffs = hv[:, None, :] - hv[None, :, :]
    span = float(np.sqrt(np.max(np.sum(diffs * diffs, axis=-1))))
    return float(hull.volume), span, hull.vertices


def _sample_closed_polygon_2d(vertices_2d, count):
    """Deterministically sample `count` evenly spaced points along a closed 2D polygon perimeter."""
    poly = np.asarray(vertices_2d, dtype=float)
    n = len(poly)
    if n <= 0:
        return poly
    start = int(np.lexsort((poly[:, 1], poly[:, 0]))[0])
    poly = np.roll(poly, -start, axis=0)
    nxt = np.roll(poly, -1, axis=0)
    seg = np.linalg.norm(nxt - poly, axis=1)
    total = float(seg.sum())
    if total <= 1e-12:
        return poly[:1]
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    targets = np.linspace(0.0, total, max(3, int(count)), endpoint=False)
    samples = []
    for s in targets:
        idx = int(np.searchsorted(cum, s, side='right')) - 1
        idx = max(0, min(idx, n - 1))
        frac = (s - cum[idx]) / max(float(seg[idx]), 1e-12)
        samples.append(poly[idx] + frac * (nxt[idx] - poly[idx]))
    return np.asarray(samples, dtype=float)


def detect_static_support_base(vertices, faces, R_seed, plane_normal, *, max_angle_deg=30.0, perimeter_samples=8):
    """Detect a genuine flat resting-base face near the seeded downward direction.

    Uses 3D convex-hull faces + principal axes in body-local coordinates. Distinguishes flat
    trays and flat-footed vessels from smoothly curved round-bottomed bowls (where the inner
    half-depth cap covers only ~50% of the full cap area by Archimedes' hat-box theorem).
    Returns None when no flat resting base exists near the seeded orientation.
    """
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        return None
    n = np.asarray(plane_normal, dtype=float).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if n_norm <= 1e-12 or not np.isfinite(n).all():
        return None
    n = n / n_norm
    R = np.asarray(R_seed, dtype=float).reshape(3, 3)
    d0 = -(R.T @ n)
    d0_norm = float(np.linalg.norm(d0))
    if d0_norm <= 1e-12:
        return None
    d0 = d0 / d0_norm

    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    if diag <= 1e-12:
        return None

    cos_limit = float(np.cos(np.radians(max_angle_deg)))
    candidates = [d0]
    try:
        axes, _ = principal_axes_and_extents(v, faces)
        for i in range(3):
            for sign in (-1.0, 1.0):
                u = sign * axes[:, i]
                if float(u @ d0) >= cos_limit:
                    candidates.append(u)
    except ValueError:
        pass

    if len(v) >= 4:
        try:
            hull = ConvexHull(v)
            eq = hull.equations[:, :3]
            dots = eq @ d0
            keep = np.flatnonzero(dots >= cos_limit)
            if len(keep):
                tri = hull.points[hull.simplices[keep]]
                areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
                order = keep[np.argsort(-areas)][:48]
                for idx in order:
                    u = eq[idx]
                    un = float(np.linalg.norm(u))
                    if un > 1e-12:
                        candidates.append(u / un)
        except QhullError:
            pass

    dedup = []
    cos_dedup = float(np.cos(np.radians(0.5)))
    for u in candidates:
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        if not any(float(u @ prev) >= cos_dedup for prev in dedup):
            dedup.append(u)

    valid = []
    for u in dedup:
        proj = v @ u
        p_max = float(proj.max())
        extent_u = max(p_max - float(proj.min()), 1e-9)
        t1, t2 = _tangent_basis(u)
        q_all = np.column_stack((v @ t1, v @ t2))
        total_area, total_span, _ = _footprint_2d(q_all)
        if total_area <= 1e-12 or total_span <= 1e-9:
            continue
        delta = max(1e-5, min(0.012 * diag, 0.25 * extent_u))
        band_mask = (p_max - proj) <= delta
        if int(band_mask.sum()) < 3:
            continue
        band_area, band_span, _ = _footprint_2d(q_all[band_mask])
        area_ratio = band_area / total_area
        span_ratio = band_span / total_span
        inner_mask = (p_max - proj) <= (0.5 * delta)
        inner_area = _footprint_2d(q_all[inner_mask])[0] if int(inner_mask.sum()) >= 3 else 0.0
        inner_area_ratio = inner_area / max(band_area, 1e-12)

        is_broad_flat = (area_ratio >= 0.50 and span_ratio >= 0.60)
        is_foot_flat = (area_ratio >= 0.08 and span_ratio >= 0.30 and inner_area_ratio >= 0.68)
        if not (is_broad_flat or is_foot_flat):
            continue
        angle_deg = float(np.degrees(np.arccos(np.clip(float(u @ d0), -1.0, 1.0))))
        valid.append(dict(
            u=u,
            band_mask=band_mask,
            area_ratio=float(area_ratio),
            span_ratio=float(span_ratio),
            inner_area_ratio=float(inner_area_ratio),
            angle_deg=angle_deg,
        ))

    if not valid:
        return None

    best_area = max(row['area_ratio'] for row in valid)
    near_best = [row for row in valid if row['area_ratio'] >= 0.97 * best_area]
    chosen = min(near_best, key=lambda row: row['angle_deg'])

    band_pts = v[chosen['band_mask']]
    center = band_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(band_pts - center, full_matrices=False)
    u_fit = vh[-1].copy()
    if float(u_fit @ chosen['u']) < 0:
        u_fit = -u_fit
    u_fit /= max(float(np.linalg.norm(u_fit)), 1e-12)
    if float(u_fit @ d0) < float(np.cos(np.radians(max_angle_deg + 5.0))):
        u_fit = chosen['u']

    t1, t2 = _tangent_basis(u_fit)
    rel = band_pts - center
    q_band = np.column_stack((rel @ t1, rel @ t2))
    _, _, hull_idx = _footprint_2d(q_band)
    if hull_idx is None or len(hull_idx) < 3:
        return None
    perim_2d = _sample_closed_polygon_2d(q_band[hull_idx], perimeter_samples)
    pts_3d = center[None, :] + perim_2d[:, 0:1] * t1[None, :] + perim_2d[:, 1:2] * t2[None, :]
    pts_center = pts_3d.mean(axis=0)
    return dict(
        normal_local=u_fit,
        points_local=pts_3d,
        center_local=pts_center,
        area_ratio=chosen['area_ratio'],
        span_ratio=chosen['span_ratio'],
        inner_area_ratio=chosen['inner_area_ratio'],
        angle_to_seed_deg=float(np.degrees(np.arccos(np.clip(float(u_fit @ d0), -1.0, 1.0)))),
    )
