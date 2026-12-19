"""Explicit source-clock edits to pose and joint tracks."""
import copy
import math
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from scene_adapter.adapter import require
from .state import trajectory_order


def frame_index(frames, frame):
    require(type(frame) is int, 'Edits use original integer frame IDs')
    slot = np.searchsorted(frames, frame)
    require(slot < len(frames) and frames[slot] == frame, 'Frame is absent from the fitted source clock')
    return int(slot)


def ray_basis(wrist, camera):
    ray = wrist[:, :3, 3] - camera[:, :3, 3]
    norms = np.linalg.norm(ray, axis=1)
    require(np.all(norms > 0.), 'Camera-ray edits require finite nonzero optical rays')
    ray /= norms[:, None]
    horizontal = camera[:, :3, 0]
    tangent = horizontal - np.einsum('ni,ni->n', horizontal, ray)[:, None] * ray
    norm = np.linalg.norm(tangent, axis=1)
    degenerate = norm <= np.sqrt(np.finfo(float).eps)
    tangent[degenerate] = np.cross(camera[degenerate, :3, 1], ray[degenerate])
    horizontal = tangent / np.linalg.norm(tangent, axis=1)[:, None]
    return np.stack((ray, horizontal, np.cross(ray, horizontal)), axis=2)


def window(frames, edit, *, allow_single=True):
    start, end = (frame_index(frames, edit[key]) for key in ('start_frame', 'end_frame'))
    if allow_single:
        require(start <= end, 'Edit interval requires nondecreasing endpoints')
    else:
        require(start < end, 'Edit interval requires distinct increasing endpoints')
    return start, end


def blend_window(frames, edit):
    start, end = window(frames, edit)
    width = edit.get('blend_frames', 0)
    require(type(width) is int and width >= 0, 'blend_frames must be nonnegative')
    distance = np.maximum(np.maximum(frames[start] - frames, frames - frames[end]), 0)
    if width == 0:
        weights = (distance == 0).astype(float)
    else:
        weights = .5 * (1. + np.cos(np.pi * np.minimum(distance / width, 1.)))
    return start, end, weights


def pose_blend(original, target, weight):
    original = np.asarray(original)
    target = np.broadcast_to(target, original.shape)
    result = original.copy()
    result[:, :3, 3] += weight[:, None] * (target[:, :3, 3] - result[:, :3, 3])
    a, b = original[:, :3, :3], target[:, :3, :3]
    delta = Rotation.from_matrix(b @ a.transpose(0, 2, 1)).as_rotvec()
    result[:, :3, :3] = Rotation.from_rotvec(delta * weight[:, None]).as_matrix() @ a
    return result


def interpolated_values(values, time, start, end):
    endpoints = time[[start, end]]
    # Estimate endpoint derivatives from the immediately adjacent trustworthy samples.
    before, after = max(0, start - 1), min(len(time) - 1, end + 1)
    chord = (values[end] - values[start]) / (time[end] - time[start])
    left = chord if before == start else (values[start] - values[before]) / (time[start] - time[before])
    right = chord if after == end else (values[after] - values[end]) / (time[after] - time[end])
    return CubicHermiteSpline(endpoints, values[[start, end]], np.stack([left, right]))(time[start:end + 1])


def _so3_left_jacobian_inv(rotvec, omega):
    """Map world angular velocity omega to rotation-vector rate dr/dt for R(t) = exp(r(t)) R0."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-4:
        alpha = (1.0 / 12.0) + (theta * theta) / 720.0 + (theta ** 4) / 30240.0
    elif theta >= np.pi - 1e-3:
        # Guard near the pi antipodal singularity so derivatives stay finite.
        safe_theta = np.pi - 1e-3
        alpha = 1.0 / (safe_theta * safe_theta) - (1.0 + np.cos(safe_theta)) / (2.0 * safe_theta * np.sin(safe_theta))
    else:
        alpha = 1.0 / (theta * theta) - (1.0 + np.cos(theta)) / (2.0 * theta * np.sin(theta))
    cross1 = np.cross(rotvec, omega)
    return omega - 0.5 * cross1 + alpha * np.cross(rotvec, cross1)


def interpolate_pose(track, time, start, end):
    chosen = slice(start, end + 1)
    track[chosen, :3, 3] = interpolated_values(track[:, :3, 3], time, start, end)
    r0 = track[start, :3, :3].copy()
    r1 = track[end, :3, :3].copy()
    r_end = Rotation.from_matrix(r1 @ r0.T).as_rotvec()
    dt_span = float(time[end] - time[start])
    chord = r_end / dt_span
    before, after = max(0, start - 1), min(len(time) - 1, end + 1)
    omega_start = (
        chord if before == start
        else Rotation.from_matrix(r0 @ track[before, :3, :3].T).as_rotvec() / float(time[start] - time[before])
    )
    omega_end = (
        chord if after == end
        else Rotation.from_matrix(track[after, :3, :3] @ r1.T).as_rotvec() / float(time[after] - time[end])
    )
    dr_start = omega_start
    dr_end = _so3_left_jacobian_inv(r_end, omega_end)
    rotvecs = CubicHermiteSpline(
        time[[start, end]],
        np.vstack((np.zeros(3), r_end)),
        np.vstack((dr_start, dr_end)),
    )(time[chosen])
    interpolated = Rotation.from_rotvec(rotvecs).as_matrix() @ r0
    interpolated[0] = r0
    interpolated[-1] = r1
    track[chosen, :3, :3] = interpolated


def knot_values(frames, time, edit, keys, dimensions):
    start, end = window(frames, edit)
    knots = edit['knots']
    require(isinstance(knots, list) and knots, 'Offset tool requires finite control knots')
    slots = [frame_index(frames, row['frame']) for row in knots]
    require(slots == sorted(set(slots)) and start <= slots[0] <= slots[-1] <= end,
            'Offset knots must be unique, ordered and inside their window')
    values = np.array([np.concatenate([np.asarray(row.get(key, [0.] * size), float).reshape(size)
                                       for key, size in zip(keys, dimensions, strict=True)])
                       for row in knots])
    require(np.isfinite(values).all(), 'Offset knots must be finite')
    edge = edit.get('edge', 'zero')
    require(edge in ('zero', 'hold'), 'Offset edge must be zero or hold')
    query = time[start:end + 1]
    if edge == 'zero':
        if slots[0] > start:
            slots.insert(0, start)
            values = np.vstack((np.zeros(values.shape[1]), values))
        if slots[-1] < end:
            slots.append(end)
            values = np.vstack((values, np.zeros(values.shape[1])))
        # For interior windows, literal endpoint knots are blended to zero outside.
    curve = (PchipInterpolator(time[slots], values)(query.clip(time[slots[0]], time[slots[-1]]))
             if len(slots) > 1 else np.repeat(values[:1], len(query), axis=0))
    curve[0], curve[-1] = values[0], values[-1]
    result = np.zeros((len(time), values.shape[1]))
    result[start:end + 1] = curve
    _, _, weight = blend_window(frames, edit)
    result[:start] = curve[0] * weight[:start, None]
    result[end + 1:] = curve[-1] * weight[end + 1:, None]
    if edge == 'hold':
        result[:start], result[end + 1:] = curve[0], curve[-1]
    else:
        if (start > 0 and np.any(curve[0])) or (end < len(time) - 1 and np.any(curve[-1])):
            require(edit.get('blend_frames', 0) > 0, 'Nonzero interior endpoint offsets need blend_frames')
    return result


def pose_offsets(track, frames, time, edit, camera, targets, raw, *, for_hand=False):
    offsets = knot_values(frames, time, edit, ('translation_m', 'rotvec_rad'), (3, 3))
    mode = edit.get('frame', 'world')
    if mode == 'world':
        basis = np.broadcast_to(np.eye(3), track[:, :3, :3].shape)
    elif mode == 'camera_ray':
        basis = ray_basis(raw, camera)
    elif mode in ('object_local', 'palm_local', 'target_entity'):
        if mode == 'palm_local':
            require(for_hand, 'palm_local belongs to hand edits')
            basis = track[:, :3, :3].copy()
        elif mode == 'object_local' and not for_hand and 'relative_to_entity' not in edit:
            basis = track[:, :3, :3].copy()
        else:
            entity = edit['relative_to_entity']
            require(entity in targets, 'Local edit requires a known relative_to_entity')
            basis = targets[entity][:, :3, :3]
    else:
        raise ValueError('Unrecognized pose offset frame')
    delta = np.einsum('nij,nj->ni', basis, offsets[:, :3])
    angular = np.einsum('nij,nj->ni', basis, offsets[:, 3:])
    track[:, :3, 3] += delta
    track[:, :3, :3] = Rotation.from_rotvec(angular).as_matrix() @ track[:, :3, :3]


def pose_hold(track, frames, edit, targets):
    _, _, weight = blend_window(frames, edit)
    anchor = frame_index(frames, edit['anchor_frame'])
    relation = edit.get('relative_to_entity')
    if relation is not None:
        require(relation in targets and not np.shares_memory(track, targets[relation]),
                'Hold must name a different known moving entity')
        parent = targets[relation]
        target = parent @ np.linalg.solve(parent[anchor], track[anchor])
    else:
        require(edit.get('frame', 'world') == 'world', 'A hold without an entity is world-relative')
        target = np.repeat(track[anchor][None], len(track), axis=0)
    track[:] = pose_blend(track, target, weight)


def gaussian_smooth_array(values, sigma_frames):
    """Deterministic 1D Gaussian low-pass filter with edge reflection (preserves trajectory shape, removes 30 Hz jitter)."""
    arr = np.asarray(values, dtype=float)
    sigma = float(sigma_frames)
    if arr.shape[0] <= 2 or sigma <= 0.0:
        return arr.copy()
    radius = max(1, int(np.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, ((radius, radius),) + ((0, 0),) * (arr.ndim - 1), mode='edge')
    out = np.zeros_like(arr)
    for k_idx, w in enumerate(kernel):
        out += w * padded[k_idx:k_idx + arr.shape[0]]
    return out


def gaussian_smooth_rotations(rotmats, sigma_frames, *, iterations=2):
    """Deterministic SO(3) Gaussian low-pass filter via per-frame tangent-space Karcher mean."""
    arr = np.asarray(rotmats, dtype=float)
    sigma = float(sigma_frames)
    n = arr.shape[0]
    if n <= 2 or sigma <= 0.0:
        return arr.copy()
    radius = max(1, int(np.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate((
        np.repeat(arr[:1], radius, axis=0),
        arr,
        np.repeat(arr[-1:], radius, axis=0),
    ), axis=0)
    current = arr.copy()
    for _ in range(max(1, int(iterations))):
        delta = np.zeros((n, 3), dtype=float)
        cur_t = current.transpose(0, 2, 1)
        for k_idx, w in enumerate(kernel):
            rel = padded[k_idx:k_idx + n] @ cur_t
            delta += w * Rotation.from_matrix(rel).as_rotvec()
        current = Rotation.from_rotvec(delta).as_matrix() @ current
    return Rotation.from_matrix(current).as_matrix()


def pose_smooth(track, frames, edit):
    """Video-faithful Gaussian smoothing of SE(3) translation and/or rotation inside [start_frame, end_frame]."""
    start, end = window(frames, edit, allow_single=False)
    sigma = float(edit.get('sigma_frames', 2.0))
    require(np.isfinite(sigma) and 0.0 < sigma <= 12.0, 'pose_smooth sigma_frames must lie in (0, 12]')
    channels = edit.get('channels', 'both')
    require(
        channels in ('both', 'translation', 'rotation'),
        'pose_smooth channels must be "both", "translation", or "rotation"',
    )
    blend_edit = dict(
        start_frame=edit['start_frame'],
        end_frame=edit['end_frame'],
        blend_frames=int(edit.get('blend_frames', 6)),
    )
    _, _, weight = blend_window(frames, blend_edit)
    # Smooth over the active window + padding so endpoints match adjacent motion without edge pull.
    radius = max(1, int(np.ceil(3.0 * sigma)))
    lo = max(0, start - radius)
    hi = min(len(track), end + radius + 1)
    seg = track[lo:hi]
    smoothed = track.copy()
    if channels in ('both', 'translation'):
        smoothed[lo:hi, :3, 3] = gaussian_smooth_array(seg[:, :3, 3], sigma)
    if channels in ('both', 'rotation'):
        smoothed[lo:hi, :3, :3] = gaussian_smooth_rotations(seg[:, :3, :3], sigma)
    blended = pose_blend(track, smoothed, weight)
    if channels == 'translation':
        track[:, :3, 3] = blended[:, :3, 3]
    elif channels == 'rotation':
        track[:, :3, :3] = blended[:, :3, :3]
    else:
        track[:] = blended


DEFAULT_OBJECT_KINEMATICS_LIMITS = dict(
    max_linear_speed_m_s=1.4,
    max_linear_acceleration_m_s2=32.0,
    max_angular_speed_rad_s=3.8,
    max_angular_acceleration_rad_s2=90.0,
)


def _project_translation_kinematics(p_in, dt, dt_mid, free_idx, s_vel, e_vel, s_acc, e_acc, v_lim, a_lim):
    """Minimum-deviation convex projection of translation onto ||v|| <= v_lim and ||a|| <= a_lim."""
    from scipy.optimize import minimize

    if len(free_idx) == 0:
        return p_in.copy()
    lv0 = np.diff(p_in, axis=0) / dt[:, None]
    ls0 = np.linalg.norm(lv0, axis=1)
    la0 = np.linalg.norm(np.diff(lv0, axis=0) / dt_mid[:, None], axis=1) if len(dt_mid) else np.zeros(0, dtype=float)
    v_ok = (e_vel <= s_vel) or float(ls0[s_vel:e_vel].max(initial=0.0)) <= v_lim
    a_ok = (e_acc <= s_acc) or float(la0[s_acc:e_acc].max(initial=0.0)) <= a_lim
    if v_ok and a_ok:
        return p_in.copy()

    def unpack(xv):
        p = p_in.copy()
        p[free_idx] = xv.reshape(-1, 3)
        return p

    x = p_in[free_idx].reshape(-1).copy()
    for rho in (20.0, 200.0, 2000.0, 20000.0):
        def obj_grad(xv):
            p = unpack(xv)
            diff = p - p_in
            val = 0.5 * float(np.sum(diff * diff))
            gp = diff.copy()

            lv = np.diff(p, axis=0) / dt[:, None]
            if e_vel > s_vel:
                lv_s = lv[s_vel:e_vel]
                ls_s = np.linalg.norm(lv_s, axis=1)
                ex_v = np.maximum(0.0, ls_s - v_lim)
                if np.any(ex_v > 0.0):
                    val += 0.5 * rho * float(np.sum((ex_v / v_lim) ** 2))
                    sc = np.where(ls_s > 1e-12, (rho / (v_lim ** 2)) * ex_v / np.maximum(ls_s, 1e-12), 0.0)
                    gv = (sc[:, None] * lv_s) / dt[s_vel:e_vel, None]
                    gp[s_vel:e_vel] -= gv
                    gp[s_vel + 1:e_vel + 1] += gv

            if e_acc > s_acc and len(dt_mid):
                la_vec = (lv[s_acc + 1:e_acc + 1] - lv[s_acc:e_acc]) / dt_mid[s_acc:e_acc, None]
                la_s = np.linalg.norm(la_vec, axis=1)
                ex_a = np.maximum(0.0, la_s - a_lim)
                if np.any(ex_a > 0.0):
                    val += 0.5 * rho * float(np.sum((ex_a / a_lim) ** 2))
                    sc_a = np.where(la_s > 1e-12, (rho / (a_lim ** 2)) * ex_a / np.maximum(la_s, 1e-12), 0.0)
                    ga = (sc_a[:, None] * la_vec) / dt_mid[s_acc:e_acc, None]
                    g_lv = np.zeros_like(lv)
                    g_lv[s_acc:e_acc] -= ga
                    g_lv[s_acc + 1:e_acc + 1] += ga
                    g_step = g_lv / dt[:, None]
                    gp[:-1] -= g_step
                    gp[1:] += g_step

            return val, gp[free_idx].reshape(-1)

        res = minimize(obj_grad, x, jac=True, method='L-BFGS-B', options=dict(maxiter=400, ftol=1e-12, gtol=1e-9))
        x = res.x
        p_cur = unpack(x)
        lv_c = np.diff(p_cur, axis=0) / dt[:, None]
        ls_c = np.linalg.norm(lv_c, axis=1)
        la_c = np.linalg.norm(np.diff(lv_c, axis=0) / dt_mid[:, None], axis=1) if len(dt_mid) else np.zeros(0, dtype=float)
        if (((e_vel <= s_vel) or float(ls_c[s_vel:e_vel].max(initial=0.0)) <= v_lim * 1.005)
                and ((e_acc <= s_acc) or float(la_c[s_acc:e_acc].max(initial=0.0)) <= a_lim * 1.005)):
            break
    return unpack(x)


def _project_rotation_kinematics(r_in, dt, dt_mid, free_idx, s_vel, e_vel, s_acc, e_acc, w_lim, alpha_lim, r_char):
    """Sequential left-tangent minimum-deviation SO(3) projection onto ||w|| <= w_lim and ||alpha|| <= alpha_lim."""
    from scipy.optimize import minimize

    n = len(r_in)
    if len(free_idx) == 0:
        return r_in.copy()
    r_ref_obj = Rotation.from_matrix(r_in)
    w0 = (r_ref_obj[1:] * r_ref_obj[:-1].inv()).as_rotvec() / dt[:, None]
    ws0 = np.linalg.norm(w0, axis=1)
    aa0 = np.linalg.norm(np.diff(w0, axis=0) / dt_mid[:, None], axis=1) if len(dt_mid) else np.zeros(0, dtype=float)
    w_ok = (e_vel <= s_vel) or float(ws0[s_vel:e_vel].max(initial=0.0)) <= w_lim
    a_ok = (e_acc <= s_acc) or float(aa0[s_acc:e_acc].max(initial=0.0)) <= alpha_lim
    if w_ok and a_ok:
        return r_in.copy()

    r_cur = r_in.copy()
    d_tot = np.zeros((n, 3), dtype=float)
    wt = float(r_char) ** 2
    for outer in range(6):
        r_obj = Rotation.from_matrix(r_cur)
        w_cur = (r_obj[1:] * r_obj[:-1].inv()).as_rotvec() / dt[:, None]
        ws_c = np.linalg.norm(w_cur, axis=1)
        aa_c = np.linalg.norm(np.diff(w_cur, axis=0) / dt_mid[:, None], axis=1) if len(dt_mid) else np.zeros(0, dtype=float)
        if (outer > 0
                and ((e_vel <= s_vel) or float(ws_c[s_vel:e_vel].max(initial=0.0)) <= w_lim * 1.01)
                and ((e_acc <= s_acc) or float(aa_c[s_acc:e_acc].max(initial=0.0)) <= alpha_lim * 1.01)):
            break

        u = np.zeros(len(free_idx) * 3, dtype=float)
        for rho in (20.0, 200.0, 2000.0, 20000.0):
            def obj_grad(uv):
                u_full = np.zeros((n, 3), dtype=float)
                u_full[free_idx] = uv.reshape(-1, 3)
                d_new = d_tot + u_full
                val = 0.5 * wt * float(np.sum(d_new * d_new))
                gu = wt * d_new

                w = w_cur + np.diff(u_full, axis=0) / dt[:, None]
                if e_vel > s_vel:
                    w_s = w[s_vel:e_vel]
                    ws = np.linalg.norm(w_s, axis=1)
                    ex_w = np.maximum(0.0, ws - w_lim)
                    if np.any(ex_w > 0.0):
                        val += 0.5 * rho * float(np.sum((ex_w / w_lim) ** 2))
                        sc = np.where(ws > 1e-12, (rho / (w_lim ** 2)) * ex_w / np.maximum(ws, 1e-12), 0.0)
                        gw = (sc[:, None] * w_s) / dt[s_vel:e_vel, None]
                        gu[s_vel:e_vel] -= gw
                        gu[s_vel + 1:e_vel + 1] += gw

                if e_acc > s_acc and len(dt_mid):
                    a_vec = (w[s_acc + 1:e_acc + 1] - w[s_acc:e_acc]) / dt_mid[s_acc:e_acc, None]
                    a_s = np.linalg.norm(a_vec, axis=1)
                    ex_a = np.maximum(0.0, a_s - alpha_lim)
                    if np.any(ex_a > 0.0):
                        val += 0.5 * rho * float(np.sum((ex_a / alpha_lim) ** 2))
                        sc_a = np.where(a_s > 1e-12, (rho / (alpha_lim ** 2)) * ex_a / np.maximum(a_s, 1e-12), 0.0)
                        ga = (sc_a[:, None] * a_vec) / dt_mid[s_acc:e_acc, None]
                        g_w = np.zeros_like(w)
                        g_w[s_acc:e_acc] -= ga
                        g_w[s_acc + 1:e_acc + 1] += ga
                        g_step = g_w / dt[:, None]
                        gu[:-1] -= g_step
                        gu[1:] += g_step

                return val, gu[free_idx].reshape(-1)

            res = minimize(obj_grad, u, jac=True, method='L-BFGS-B', options=dict(maxiter=400, ftol=1e-12, gtol=1e-9))
            u = res.x
            u_full = np.zeros((n, 3), dtype=float)
            u_full[free_idx] = u.reshape(-1, 3)
            w_lin = w_cur + np.diff(u_full, axis=0) / dt[:, None]
            ws_l = np.linalg.norm(w_lin, axis=1)
            aa_l = np.linalg.norm(np.diff(w_lin, axis=0) / dt_mid[:, None], axis=1) if len(dt_mid) else np.zeros(0, dtype=float)
            if (((e_vel <= s_vel) or float(ws_l[s_vel:e_vel].max(initial=0.0)) <= w_lim * 1.005)
                    and ((e_acc <= s_acc) or float(aa_l[s_acc:e_acc].max(initial=0.0)) <= alpha_lim * 1.005)):
                break

        u_full = np.zeros((n, 3), dtype=float)
        u_full[free_idx] = u.reshape(-1, 3)
        r_cur = (Rotation.from_rotvec(u_full) * Rotation.from_matrix(r_cur)).as_matrix()
        d_tot = (Rotation.from_matrix(r_cur) * r_ref_obj.inv()).as_rotvec()
    return r_cur


def pose_kinematic_project(track, frames, time, edit, *, limits=None):
    """Minimum-deviation projection of SE(3) track onto physical velocity and acceleration bounds."""
    start, end = window(frames, edit, allow_single=False)
    channels = edit.get('channels', 'both')
    require(
        channels in ('both', 'translation', 'rotation'),
        'pose_kinematic_project channels must be "both", "translation", or "rotation"',
    )
    margin = float(edit.get('safety_margin', 0.95))
    require(np.isfinite(margin) and 0.5 <= margin <= 1.0, 'pose_kinematic_project safety_margin must lie in [0.5, 1.0]')
    fix_endpoints = bool(edit.get('fix_endpoints', True))
    r_char = float(edit.get('characteristic_radius_m', 0.08))
    require(np.isfinite(r_char) and 0.0 < r_char <= 2.0,
            'pose_kinematic_project characteristic_radius_m must lie in (0, 2.0]')

    dt = np.diff(np.asarray(time, dtype=float))
    require(len(dt) >= 1 and np.all(dt > 0.0), 'pose_kinematic_project requires strictly increasing timestamps')
    dt_mid = 0.5 * (dt[1:] + dt[:-1]) if len(dt) >= 2 else np.zeros(0, dtype=float)
    lim = dict(DEFAULT_OBJECT_KINEMATICS_LIMITS, **(limits or {}))

    if fix_endpoints:
        free_lo, free_hi = start + 1, end - 1
    else:
        free_lo, free_hi = start, end
    if free_lo > free_hi:
        return
    free_idx = np.arange(free_lo, free_hi + 1, dtype=int)

    # Match measure_grasped_object_kinematics boundary slices (covering boundary handoff kinks).
    s_vel = max(0, start - 1)
    e_vel = min(len(dt), end + 1)
    s_acc = max(0, start - 1)
    e_acc = min(len(dt_mid), end)

    if channels in ('both', 'translation'):
        track[:, :3, 3] = _project_translation_kinematics(
            track[:, :3, 3], dt, dt_mid, free_idx, s_vel, e_vel, s_acc, e_acc,
            float(lim['max_linear_speed_m_s']) * margin,
            float(lim['max_linear_acceleration_m_s2']) * margin,
        )
    if channels in ('both', 'rotation'):
        track[:, :3, :3] = _project_rotation_kinematics(
            track[:, :3, :3], dt, dt_mid, free_idx, s_vel, e_vel, s_acc, e_acc,
            float(lim['max_angular_speed_rad_s']) * margin,
            float(lim['max_angular_acceleration_rad_s2']) * margin,
            r_char,
        )


def smooth_joint_track(q, frames, edit):
    """Video-faithful Gaussian smoothing of finger joint trajectories inside [start_frame, end_frame]."""
    start, end = window(frames, edit, allow_single=False)
    sigma = float(edit.get('sigma_frames', 2.0))
    require(np.isfinite(sigma) and 0.0 < sigma <= 12.0, 'hand_smooth sigma_frames must lie in (0, 12]')
    blend_edit = dict(
        start_frame=edit['start_frame'],
        end_frame=edit['end_frame'],
        blend_frames=int(edit.get('blend_frames', 6)),
    )
    _, _, weight = blend_window(frames, blend_edit)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    lo = max(0, start - radius)
    hi = min(len(q), end + radius + 1)
    q_s = q.copy()
    q_s[lo:hi] = gaussian_smooth_array(q[lo:hi], sigma)
    q[:] = q + weight[:, None] * (q_s - q)


def finger_columns(hand, edit):
    names = hand['joint_names']
    explicit = edit.get('joints', [])
    groups = edit.get('finger_groups', [])
    require(isinstance(explicit, list) and set(explicit) <= set(names) and isinstance(groups, list),
            'Finger edit joint names must come from the declared hand')
    regions = {region for group in groups for region in group} if groups and not isinstance(groups[0], str) else set(groups)
    matches = {i for i, name in enumerate(names) if regions.intersection(name.lower().split('_'))}
    require(not regions or all(any(region in name.lower().split('_') for name in names) for region in regions),
            'Unknown or nonactuated finger group')
    columns = sorted(matches | {names.index(name) for name in explicit})
    require(columns, 'Select at least one joint or finger group')
    return columns


CO_TRANSPORT_BLEND_FRAMES = 8


def _apply_grasp_co_transport(spec, document, products, frames, targets, originals):
    """Deterministically co-transport grasping wrists when object_edits move their grasped object."""
    semantic_entities = spec.get('semantic_spec', {}).get('entities', {})
    if not isinstance(semantic_entities, dict) or not semantic_entities or not products.get('hands'):
        return
    by_hand = {}
    for entity, body in sorted(semantic_entities.items()):
        if entity not in targets or document['entities'].get(entity, {}).get('kind') != 'free':
            continue
        if not isinstance(body, dict):
            continue
        for phase in body.get('phases', ()):
            if not isinstance(phase, dict):
                continue
            bounds = phase.get('source_frames')
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            start, end = frame_index(frames, int(bounds[0])), frame_index(frames, int(bounds[1]))
            if start > end:
                continue
            for interaction in phase.get('hand_interactions', ()):
                if not isinstance(interaction, dict) or interaction.get('role') != 'grasp':
                    continue
                hand_name = interaction.get('hand')
                if hand_name in products['hands']:
                    by_hand.setdefault(hand_name, []).append((start, end, entity))

    for hand_name, spans in by_hand.items():
        ordered_spans = sorted(spans)
        occupied = {}
        valid_spans = []
        overlap = False
        for i_span, (start, end, entity) in enumerate(ordered_spans):
            # Use half-open [start, end) when immediately followed by another entity at frame `end`
            # so back-to-back handoffs [s1, e1] -> [e1, e2] do not falsely reject co-transport.
            has_adjacent_other = (
                i_span + 1 < len(ordered_spans)
                and ordered_spans[i_span + 1][0] == end
                and ordered_spans[i_span + 1][2] != entity
            )
            stop = end if (has_adjacent_other and start < end) else end + 1
            for idx in range(start, stop):
                prev = occupied.get(idx)
                if prev is not None and prev != entity:
                    overlap = True
                    break
                occupied[idx] = entity
            if overlap:
                break
            valid_spans.append((start, end, entity))
        if overlap:
            continue

        merged = []
        for start, end, entity in valid_spans:
            if merged and merged[-1][2] == entity and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end), entity)
            else:
                merged.append((start, end, entity))

        # Aggregate per-entity blend weights via elementwise max (never double-applying overlapping
        # blend tails on re-grasp), and clamp cross-entity adjacent blend widths to half the gap.
        entity_weights = {}
        for i_m, (start, end, entity) in enumerate(merged):
            left_blend = CO_TRANSPORT_BLEND_FRAMES
            right_blend = CO_TRANSPORT_BLEND_FRAMES
            if i_m > 0 and merged[i_m - 1][2] != entity:
                gap_left = max(0, start - merged[i_m - 1][1])
                left_blend = min(left_blend, gap_left // 2)
            if i_m + 1 < len(merged) and merged[i_m + 1][2] != entity:
                gap_right = max(0, merged[i_m + 1][0] - end)
                right_blend = min(right_blend, gap_right // 2)
            width = max(0, min(left_blend, right_blend))
            _, _, weight = blend_window(frames, dict(
                start_frame=int(frames[start]),
                end_frame=int(frames[end]),
                blend_frames=width,
            ))
            if entity in entity_weights:
                entity_weights[entity] = np.maximum(entity_weights[entity], weight)
            else:
                entity_weights[entity] = weight

        wrist = products['hands'][hand_name]['wrist']
        for entity, weight in entity_weights.items():
            before = originals[entity]
            after = targets[entity]
            active = weight > 0.0
            if not np.any(active):
                continue
            r_before = before[:, :3, :3]
            r_after = after[:, :3, :3]
            t_before = before[:, :3, 3]
            t_after = after[:, :3, 3]
            delta_r = r_after @ r_before.transpose(0, 2, 1)
            delta_rotvec = Rotation.from_matrix(delta_r).as_rotvec()
            trans_diff = t_after - t_before
            if (float(np.max(np.linalg.norm(delta_rotvec[active], axis=1))) < 1e-9
                    and float(np.max(np.linalg.norm(trans_diff[active], axis=1))) < 1e-9):
                continue
            p = wrist[:, :3, 3]
            p_target = np.einsum('nij,nj->ni', delta_r, p - t_before) + t_after
            wrist[:, :3, 3] = p + weight[:, None] * (p_target - p)
            wrist[:, :3, :3] = Rotation.from_rotvec(weight[:, None] * delta_rotvec).as_matrix() @ wrist[:, :3, :3]


def apply_object_edits(spec, document, products):
    """Apply only object_edits in dependency order and return pre-edit object track copies."""
    frames, time = products['frames'], products['time_s']
    fit = products['fit']
    cameras = fit['T_world_camera']
    ids = list(map(str, fit['object_ids']))
    targets = {entity: fit['T_world_object'][ids.index(entity_spec['asset_id'])]
               for entity, entity_spec in document['entities'].items()}
    originals = {entity: track.copy() for entity, track in targets.items()}
    for channel, name, edit in trajectory_order(spec):
        if channel != 'object_edits':
            continue
        operation = edit['op']
        require(name in targets and document['entities'][name]['kind'] == 'free', 'Object edits require a free entity')
        track = targets[name]
        if operation == 'pose_holds':
            pose_hold(track, frames, edit, targets)
        elif operation == 'pose_interpolations':
            start, end = window(frames, edit, allow_single=False)
            interpolate_pose(track, time, start, end)
        elif operation == 'pose_offsets':
            pose_offsets(track, frames, time, edit, cameras, targets, originals[name])
        elif operation == 'pose_smooth':
            pose_smooth(track, frames, edit)
        elif operation == 'pose_kinematic_project':
            pose_kinematic_project(track, frames, time, edit)
        else:
            raise ValueError(f'Unsupported object edit {operation!r}')
    return originals


HAND_WINDOW_REPLACEABLE_OPS = ('wrist_offsets', 'finger_offsets', 'hand_smooth')
HAND_CLEARABLE_OPS = ('wrist_offsets', 'finger_offsets', 'hand_smooth', 'hand_holds', 'hand_interpolations')


def should_replace_hand_op(s_old, e_old, s_new, e_new, *, mode='any_overlap'):
    """Return True if prior hand op [s_old, e_old] should be replaced by window [s_new, e_new]."""
    s_old, e_old, s_new, e_new = int(s_old), int(e_old), int(s_new), int(e_new)
    if e_old < s_new or s_old > e_new:
        return False
    if mode == 'any_overlap':
        return True
    if mode == 'contained_or_major':
        if s_old >= s_new - 2 and e_old <= e_new + 2:
            return True
        overlap_len = max(0, min(e_old, e_new) - max(s_old, s_new) + 1)
        old_len = max(1, e_old - s_old + 1)
        return bool(overlap_len / old_len >= 0.75)
    raise ValueError(f'Unknown hand op strip mode: {mode!r}')


def strip_overlapping_hand_ops(existing_ops, start_frame, end_frame,
                               ops_to_replace=HAND_WINDOW_REPLACEABLE_OPS,
                               *, mode='any_overlap'):
    """Remove prior hand ops of matching types overlapping [start_frame, end_frame] under `mode`."""
    kept = []
    removed = 0
    s_new, e_new = int(start_frame), int(end_frame)
    for row in existing_ops or ():
        if row.get('op') in ops_to_replace:
            if should_replace_hand_op(row['start_frame'], row['end_frame'], s_new, e_new, mode=mode):
                removed += 1
                continue
        kept.append(row)
    return kept, removed


def _apply_clear_window(existing_ops, s_clr, e_clr):
    """Strict local clear_window([s_clr, e_clr]):
    - Deletes ops fully contained inside [s_clr, e_clr].
    - Losslessly splits hand_smooth into surviving outside sub-ranges (len >= 2 frames).
    - Raises ValueError on partial overlap with non-splittable ops so frames outside [s_clr, e_clr]
      are never silently wiped and frames inside [s_clr, e_clr] are never silently left modified.
    """
    kept = []
    conflicts = []
    for row in existing_ops or ():
        op_name = row.get('op')
        if op_name not in HAND_CLEARABLE_OPS:
            kept.append(row)
            continue
        s_old, e_old = int(row['start_frame']), int(row['end_frame'])
        if e_old < s_clr or s_old > e_clr:
            kept.append(row)
            continue
        if s_old >= s_clr and e_old <= e_clr:
            continue
        if op_name == 'hand_smooth':
            if s_old < s_clr - 1:
                kept.append({**row, 'start_frame': s_old, 'end_frame': s_clr - 1})
            if e_clr + 1 < e_old:
                kept.append({**row, 'start_frame': e_clr + 1, 'end_frame': e_old})
            continue
        conflicts.append(f'{op_name}[{s_old}, {e_old}]')
    if conflicts:
        joined = ', '.join(conflicts)
        raise ValueError(
            f'clear_window([{s_clr}, {e_clr}]) conflicts with spanning non-splittable hand op(s): {joined}. '
            f'Refusing to silently ignore or wipe frames outside [{s_clr}, {e_clr}]. '
            f'Expand clear_window to cover the full spanning op window or re-author it directly.'
        )
    return kept


def resolve_hand_edit_list(ops):
    """Apply idempotent clear_window / replace_overlapping / replace_overlapping_window semantics."""
    resolved = []
    for raw in ops or ():
        op_name = raw.get('op')
        if op_name == 'clear_window':
            s_clr, e_clr = int(raw['start_frame']), int(raw['end_frame'])
            require(s_clr <= e_clr, 'clear_window requires start_frame <= end_frame')
            resolved = _apply_clear_window(resolved, s_clr, e_clr)
            continue
        if op_name in HAND_WINDOW_REPLACEABLE_OPS:
            if raw.get('replace_overlapping_window'):
                resolved, _ = strip_overlapping_hand_ops(
                    resolved, int(raw['start_frame']), int(raw['end_frame']),
                    ops_to_replace=HAND_WINDOW_REPLACEABLE_OPS,
                    mode='contained_or_major')
            elif raw.get('replace_overlapping'):
                resolved, _ = strip_overlapping_hand_ops(
                    resolved, int(raw['start_frame']), int(raw['end_frame']),
                    ops_to_replace=(op_name,),
                    mode='contained_or_major')
        resolved.append(raw)
    return resolved


def apply_hand_window_replacement(existing_ops, start_frame, end_frame, new_ops):
    """Canonical hand proposal replacement: fold history, strip contained/major overlapping ops, emit compact delta ops."""
    folded = resolve_hand_edit_list(existing_ops)
    s_win, e_win = int(start_frame), int(end_frame)
    base_ops, removed_count = strip_overlapping_hand_ops(
        folded, s_win, e_win, ops_to_replace=HAND_WINDOW_REPLACEABLE_OPS,
        mode='contained_or_major')
    prepared = [dict(row) for row in (new_ops or ())]
    if prepared and prepared[0].get('op') in HAND_WINDOW_REPLACEABLE_OPS and removed_count > 0:
        prepared[0]['replace_overlapping_window'] = True
    elif not prepared and removed_count > 0:
        has_retained_overlap = any(
            row.get('op') in HAND_CLEARABLE_OPS
            and should_replace_hand_op(row['start_frame'], row['end_frame'], s_win, e_win, mode='any_overlap')
            for row in base_ops
        )
        all_removed_strictly_contained = all(
            int(row['start_frame']) >= s_win and int(row['end_frame']) <= e_win
            for row in folded
            if row.get('op') in HAND_WINDOW_REPLACEABLE_OPS
            and should_replace_hand_op(row['start_frame'], row['end_frame'], s_win, e_win, mode='contained_or_major')
        )
        if has_retained_overlap or not all_removed_strictly_contained:
            prepared = [dict(
                op='wrist_offsets', start_frame=s_win, end_frame=e_win,
                frame='world', edge='zero', blend_frames=0,
                replace_overlapping_window=True,
                knots=[dict(frame=s_win, translation_m=[0.0, 0.0, 0.0], rotvec_rad=[0.0, 0.0, 0.0])],
            )]
        else:
            prepared = [dict(op='clear_window', start_frame=s_win, end_frame=e_win)]
    merged = resolve_hand_edit_list([*base_ops, *prepared])
    return merged, prepared, removed_count


JOINT_LIMIT_SAFETY_MARGIN_RAD = 1e-6


def _valid_joint_column_bounds(lo_raw: float, hi_raw: float) -> tuple[bool, bool, float, float]:
    """Return ``(has_lo, has_hi, lo, hi)`` for one joint column, ignoring NaN/unbounded sides."""
    lo_j = float(lo_raw)
    hi_j = float(hi_raw)
    # Reject inverted infinities (+inf lower bound or -inf upper bound).
    if (not math.isnan(lo_j) and lo_j == math.inf) or (not math.isnan(hi_j) and hi_j == -math.inf):
        return False, False, -math.inf, math.inf
    has_lo = math.isfinite(lo_j)
    has_hi = math.isfinite(hi_j)
    if (not has_lo and not has_hi) or (has_lo and has_hi and lo_j > hi_j):
        return False, False, -math.inf, math.inf
    return has_lo, has_hi, lo_j, hi_j


def clamp_hand_joints_to_limits(q, limits, *, margin_rad=JOINT_LIMIT_SAFETY_MARGIN_RAD):
    """Deterministically clamp hand joint array q per column inside [lo + margin, hi - margin] limits."""
    arr = np.asarray(limits, dtype=float)
    if q.ndim != 2 or q.shape[1] == 0 or arr.ndim != 2 or arr.shape != (q.shape[1], 2):
        return dict(clamped_joint_count=0, clamped_sample_count=0, max_clamped_excess_rad=0.0)
    clamped_joint_count = 0
    clamped_sample_count = 0
    max_excess = 0.0
    margin = max(0.0, float(margin_rad))
    for j in range(q.shape[1]):
        has_lo, has_hi, lo_j, hi_j = _valid_joint_column_bounds(arr[j, 0], arr[j, 1])
        if not has_lo and not has_hi:
            continue
        q_col = q[:, j]
        out_lo = (q_col < lo_j) if has_lo else np.zeros(len(q_col), dtype=bool)
        out_hi = (q_col > hi_j) if has_hi else np.zeros(len(q_col), dtype=bool)
        out_col = out_lo | out_hi
        if np.any(out_col):
            clamped_joint_count += 1
            clamped_sample_count += int(np.sum(out_col))
            if has_lo and np.any(out_lo):
                max_excess = max(max_excess, float(np.max(lo_j - q_col[out_lo])))
            if has_hi and np.any(out_hi):
                max_excess = max(max_excess, float(np.max(q_col[out_hi] - hi_j)))
        if has_lo and has_hi:
            span = max(hi_j - lo_j, 0.0)
            safe_margin = min(margin, 0.25 * span)
            q[:, j] = np.clip(q_col, lo_j + safe_margin, hi_j - safe_margin)
        elif has_lo:
            q[:, j] = np.clip(q_col, lo_j + margin, None)
        else:
            q[:, j] = np.clip(q_col, None, hi_j - margin)
    return dict(
        clamped_joint_count=clamped_joint_count,
        clamped_sample_count=clamped_sample_count,
        max_clamped_excess_rad=max_excess,
    )


def get_pre_edit_hand_baseline(hand_row):
    """Single Source of Truth for a hand row's canonical pre-edit ``(wrist, q)`` baseline.

    Prefers the 28-DoF contact-aware E*(t) base tracks (``wrist_base_retarget``,
    ``q_base_retarget``) when present, falling back to immutable raw video / Stage 1
    retarget tracks (``wrist_raw_video``/``wrist_video``/``wrist``,
    ``q_raw_retarget``/``q_video``/``q``). Never mutates any input array.
    """
    wrist = hand_row.get('wrist_base_retarget')
    if wrist is None:
        wrist = hand_row.get('wrist_raw_video')
    if wrist is None:
        wrist = hand_row.get('wrist_video')
    if wrist is None:
        wrist = hand_row['wrist']

    q = hand_row.get('q_base_retarget')
    if q is None:
        q = hand_row.get('q_raw_retarget')
    if q is None:
        q = hand_row.get('q_video')
    if q is None:
        q = hand_row['q']
    return np.asarray(wrist, dtype=np.float64).copy(), np.asarray(q, dtype=np.float64).copy()


def clone_pre_edit_hand_row(hand_row, *, extra=None):
    """Clone one hand row reset to its canonical pre-edit ``(wrist, q)`` baseline.

    Preserves immutable Stage 1 observations (``wrist_raw_video``, ``wrist_video``,
    ``q_video``, ``q_raw_retarget``) and 28-DoF base tracks (``wrist_base_retarget``,
    ``q_base_retarget``) byte-for-byte untouched while copying mutable arrays.
    """
    base_w, base_q = get_pre_edit_hand_baseline(hand_row)
    cloned = {
        k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v))
        for k, v in hand_row.items()
        if k not in ('wrist', 'q')
    }
    cloned['wrist'] = base_w
    cloned['q'] = base_q
    if 'wrist_raw_video' not in cloned:
        raw_w = hand_row.get('wrist_video')
        cloned['wrist_raw_video'] = (
            np.asarray(raw_w, dtype=np.float64).copy() if raw_w is not None else base_w.copy()
        )
    if isinstance(extra, dict):
        cloned.update(extra)
    return cloned


def apply_hand_edits(spec, document, products, originals=None, *, joint_limits=None):
    """Apply grasp co-transport (relative to originals -> current T_world_object), hand_edits, and native limit clamping."""
    frames, time = products['frames'], products['time_s']
    fit = products['fit']
    cameras = fit['T_world_camera']
    ids = list(map(str, fit['object_ids']))
    targets = {entity: fit['T_world_object'][ids.index(entity_spec['asset_id'])]
               for entity, entity_spec in document['entities'].items()}
    if originals is None:
        raw_obj = fit.get('T_world_object_raw')
        if raw_obj is not None:
            originals = {entity: raw_obj[ids.index(entity_spec['asset_id'])].copy()
                         for entity, entity_spec in document['entities'].items()}
        else:
            originals = {entity: track.copy() for entity, track in targets.items()}

    if not products.get('hands_retargeted_to_settled_objects'):
        _apply_grasp_co_transport(spec, document, products, frames, targets, originals)

    resolved_hand_edits = {
        name: resolve_hand_edit_list(rows)
        for name, rows in sorted(spec.get('hand_edits', {}).items())
    }
    for name, rows in resolved_hand_edits.items():
        require(name in products['hands'], 'Hand edits require a declared hand')
        hand = products['hands'][name]
        track, q = hand['wrist'], hand['q']
        for edit in rows:
            operation = edit['op']
            if operation == 'wrist_offsets':
                pose_offsets(track, frames, time, edit, cameras, targets, hand['wrist_raw_video'], for_hand=True)
            elif operation == 'finger_offsets':
                columns = finger_columns(hand, edit)
                values = knot_values(frames, time, edit, ('delta_rad',), (len(columns),))
                q[:, columns] += values
            elif operation == 'hand_interpolations':
                start, end = window(frames, edit, allow_single=False)
                interpolate_pose(track, time, start, end)
                q[start:end + 1] = interpolated_values(q, time, start, end)
            elif operation == 'hand_holds':
                start, end, weight = blend_window(frames, edit)
                anchor = frame_index(frames, edit['anchor_frame'])
                pose_hold(track, frames, edit, targets)
                q += (q[anchor].copy() - q) * weight[:, None]
            elif operation == 'hand_smooth':
                if edit.get('smooth_wrist', True):
                    pose_smooth(track, frames, edit)
                if edit.get('smooth_joints', True):
                    smooth_joint_track(q, frames, edit)
            else:
                raise ValueError(f'Unsupported hand edit {operation!r}')

    # Native exit-stage joint limit clamping prevents 1-ULP smoothing drift and blend-tail overshoots.
    clamp_audit = {}
    for name, hand in sorted((products.get('hands') or {}).items()):
        q = hand.get('q')
        if q is None or q.ndim != 2 or q.shape[1] == 0:
            continue
        limits = None
        if isinstance(joint_limits, dict) and name in joint_limits and joint_limits[name] is not None:
            limits = joint_limits[name]
        elif hand.get('retarget_joint_limits') is not None:
            limits = hand['retarget_joint_limits']
        if limits is None:
            continue
        lim_arr = np.asarray(limits, dtype=float)
        if lim_arr.ndim != 2 or lim_arr.shape != (q.shape[1], 2):
            continue
        has_edits = bool(resolved_hand_edits.get(name))
        out_of_bounds = False
        for j in range(q.shape[1]):
            has_lo, has_hi, lo_j, hi_j = _valid_joint_column_bounds(lim_arr[j, 0], lim_arr[j, 1])
            if (has_lo and bool(np.any(q[:, j] < lo_j))) or (has_hi and bool(np.any(q[:, j] > hi_j))):
                out_of_bounds = True
                break
        if has_edits or out_of_bounds:
            clamp_audit[name] = clamp_hand_joints_to_limits(q, lim_arr)
        else:
            clamp_audit[name] = dict(clamped_joint_count=0, clamped_sample_count=0, max_clamped_excess_rad=0.0)
    products['hand_joint_clamp_audit'] = clamp_audit
    products['clamped_joint_count'] = int(sum(row['clamped_joint_count'] for row in clamp_audit.values()))


def apply_edits(spec, document, products, *, joint_limits=None):
    originals = apply_object_edits(spec, document, products)
    apply_hand_edits(spec, document, products, originals, joint_limits=joint_limits)
