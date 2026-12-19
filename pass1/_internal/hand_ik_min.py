"""Pure single-frame MuJoCo Levenberg-Marquardt hand IK solver (single source of truth).

Shared by:
  - code/pipeline/authoring_adapter/proposals.py (_solve_hand_frame / propose_hand_pose)
  - code/operation_library_v1/library/readonly_probe.py (ctx.solve_hand_ik)

Zero task/object hardcoding and zero black-box strategy: callers supply explicit target
regions/points/normals, clearance bounds, anchors, and wrist-lock flags, and receive
exact white-box residuals, per-region signed gaps, clearances, and joint/wrist deltas.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation


def geom_static_witness(model, data, hand_geom, static_geoms, *, cutoff_m: float = 0.05):
    """Exact minimum signed distance from one hand geom to static support geoms."""
    import mujoco
    from library.coupling_modes import ordered_geom_distance, surface_normal_from_fd

    hand_geom = int(hand_geom)
    best_dist = np.inf
    best_normal = None
    best_pt_hand = None
    segment = np.zeros(6)
    gravity = np.asarray(model.opt.gravity, dtype=float)
    g_norm = float(np.linalg.norm(gravity))
    up_unit = (-gravity / g_norm) if g_norm > 1e-9 else None
    for sg in static_geoms:
        sg = int(sg)
        segment.fill(np.nan)
        dist = ordered_geom_distance(model, data, hand_geom, sg, cutoff_m, segment)
        if not np.isfinite(dist) or dist >= cutoff_m or dist >= best_dist:
            continue
        p_hand, p_static = segment[:3].copy(), segment[3:].copy()
        diff = p_hand - p_static
        length = float(np.linalg.norm(diff))
        geom_up = data.geom_xmat[sg].reshape(3, 3)[:, 2].copy()
        normal = None
        if abs(dist) > 1e-9 and length > 1e-12:
            normal = (diff / length) if dist >= 0.0 else (-diff / length)
        else:
            for contact in data.contact[:data.ncon]:
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if g1 == sg and g2 == hand_geom:
                    c = np.asarray(contact.frame[:3], dtype=float)
                    cn = float(np.linalg.norm(c))
                    if cn > 1e-9:
                        normal = c / cn
                        break
                elif g1 == hand_geom and g2 == sg:
                    c = -np.asarray(contact.frame[:3], dtype=float)
                    cn = float(np.linalg.norm(c))
                    if cn > 1e-9:
                        normal = c / cn
                        break
            if normal is None and model.geom_type[sg] in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX):
                if up_unit is not None and float(geom_up @ up_unit) < 0.0:
                    normal = -geom_up
                else:
                    normal = geom_up
            if normal is None:
                fd_n = surface_normal_from_fd(model, data, hand_geom, sg, eps=5e-4)
                if float(np.linalg.norm(fd_n)) > 1e-6:
                    normal = fd_n
            if normal is None:
                normal = up_unit.copy() if up_unit is not None else geom_up
        if up_unit is not None and float(normal @ up_unit) < 0.0:
            if model.geom_type[sg] in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX):
                up_dot = float(geom_up @ up_unit)
                if up_dot > 0.5:
                    normal = geom_up
                elif up_dot < -0.5:
                    normal = -geom_up
                else:
                    normal = up_unit.copy()
            elif dist < 0.0:
                normal = up_unit.copy()
        best_dist = dist
        best_normal = normal
        best_pt_hand = p_hand if np.isfinite(p_hand).all() else data.geom_xpos[hand_geom].copy()
    return best_dist, best_normal, best_pt_hand


def pad_entity_witness(model, data, pad_geoms, entity_geoms, *, cutoff_m: float = 0.025):
    """Return closest (signed_dist, normal_obj_to_pad, pt_pad, pad_geom_id) within cutoff_m."""
    from library.coupling_modes import ordered_geom_distance, surface_normal_from_fd

    best_dist = np.inf
    best_normal = None
    best_pt_pad = None
    best_pg = None
    witness = np.empty(6)
    for pg in pad_geoms:
        pg = int(pg)
        for eg in entity_geoms:
            eg = int(eg)
            dist = ordered_geom_distance(model, data, pg, eg, cutoff_m, witness)
            if not np.isfinite(dist) or dist >= cutoff_m or dist >= best_dist:
                continue
            p_pad, p_ent = witness[:3].copy(), witness[3:].copy()
            diff = (p_pad - p_ent) if dist >= 0.0 else (p_ent - p_pad)
            norm = float(np.linalg.norm(diff))
            if abs(dist) > 1e-9 and norm > 1e-9:
                normal = diff / norm
            else:
                normal = None
                for contact in data.contact[:data.ncon]:
                    g1, g2 = int(contact.geom1), int(contact.geom2)
                    if g1 == eg and g2 == pg:
                        c = np.asarray(contact.frame[:3], dtype=float)
                        cn = float(np.linalg.norm(c))
                        if cn > 1e-9:
                            normal = c / cn
                            break
                    elif g1 == pg and g2 == eg:
                        c = -np.asarray(contact.frame[:3], dtype=float)
                        cn = float(np.linalg.norm(c))
                        if cn > 1e-9:
                            normal = c / cn
                            break
                if normal is None:
                    fd_n = surface_normal_from_fd(model, data, pg, eg, eps=5e-4)
                    if float(np.linalg.norm(fd_n)) > 1e-6:
                        normal = fd_n
                if normal is None:
                    continue
            best_dist = dist
            best_normal = normal
            best_pt_pad = p_pad if np.isfinite(p_pad).all() else data.geom_xpos[pg].copy()
            best_pg = pg
    return best_dist, best_normal, best_pt_pad, best_pg


def integrate_hand_dof_step(model, data, root_body, dof_indices, q_adrs, limits, dx_step):
    """Integrate a hand DOF velocity-space increment strictly via MuJoCo mj_integratePos."""
    import mujoco
    from library.model import body_pose

    dq_full = np.zeros(model.nv, dtype=float)
    dq_full[dof_indices] = dx_step
    mujoco.mj_integratePos(model, data.qpos, dq_full, 1.0)
    if len(q_adrs):
        data.qpos[q_adrs] = np.clip(data.qpos[q_adrs], limits[:, 0], limits[:, 1])
    mujoco.mj_kinematics(model, data)
    return body_pose(data, root_body), data.qpos[q_adrs].copy()


def _solve_bounded_lm_step(
    J: np.ndarray,
    r: np.ndarray,
    jtj: np.ndarray,
    jtr: np.ndarray,
    damp_diag: np.ndarray,
    step_lo: np.ndarray,
    step_hi: np.ndarray,
) -> np.ndarray:
    """Solve damped Gauss-Newton / LM QP strictly within box bounds `[step_lo, step_hi]`.

    Minimizes `0.5 * ||J dx - r||_2^2 + 0.5 * sum_i damp_diag[i] * dx[i]^2` subject to
    `step_lo <= dx <= step_hi` (with `0 in [step_lo, step_hi]`). Uses the exact unconstrained
    solve whenever it lies inside the box, and switches to `scipy.optimize.lsq_linear` active-set
    (`bvls`) / trust-region reflective (`trf`) when any joint or trust bound is active so the
    resulting step is guaranteed feasible and a descent direction with zero post-clipping distortion.
    """
    n_dof = int(J.shape[1])
    dx = np.zeros(n_dof, dtype=float)
    if n_dof == 0:
        return dx
    fixed_mask = (step_hi - step_lo) <= 1e-12
    if bool(np.all(fixed_mask)):
        return dx
    free_idx = np.flatnonzero(~fixed_mask)
    lb = step_lo[free_idx]
    ub = step_hi[free_idx]
    damp_free = np.maximum(damp_diag[free_idx], 1e-12)

    # Fast path: unconstrained Cholesky/LU solve when no box bound is violated.
    if len(free_idx) == n_dof:
        H_free = jtj + np.diag(damp_free)
        rhs_free = jtr
    else:
        H_free = jtj[np.ix_(free_idx, free_idx)] + np.diag(damp_free)
        rhs_free = jtr[free_idx]
    try:
        dx_unc = np.linalg.solve(H_free, rhs_free)
        if (
            bool(np.isfinite(dx_unc).all())
            and bool(np.all(dx_unc >= lb - 1e-12))
            and bool(np.all(dx_unc <= ub + 1e-12))
        ):
            dx[free_idx] = np.clip(dx_unc, lb, ub)
            return dx
    except np.linalg.LinAlgError:
        pass

    # Active-set box-constrained least squares: [J_free; diag(sqrt(damp_free))] dx ~ [r; 0].
    J_free = J if len(free_idx) == n_dof else J[:, free_idx]
    J_aug = np.vstack((J_free, np.diag(np.sqrt(damp_free))))
    r_aug = np.concatenate((r, np.zeros(len(free_idx), dtype=float)))
    method = 'bvls' if (len(free_idx) <= 60 and J_aug.shape[0] <= 500) else 'trf'
    sol = None
    try:
        res = lsq_linear(J_aug, r_aug, bounds=(lb, ub), method=method, tol=1e-9, max_iter=200)
        if bool(np.isfinite(res.x).all()) and int(res.status) > 0:
            sol = np.asarray(res.x, dtype=float)
    except Exception:
        sol = None
    if sol is None and method != 'trf':
        try:
            res = lsq_linear(J_aug, r_aug, bounds=(lb, ub), method='trf', tol=1e-9, max_iter=200)
            if bool(np.isfinite(res.x).all()):
                sol = np.asarray(res.x, dtype=float)
        except Exception:
            sol = None
    if sol is None:
        # Safe projected steepest-descent fallback (always feasible & descent since 0 in [lb, ub]).
        g_free = rhs_free
        denom = float(np.dot(g_free, H_free @ g_free))
        alpha_sd = (float(np.dot(g_free, g_free)) / denom) if denom > 1e-12 else 0.0
        sol = np.clip(alpha_sd * g_free, lb, ub)
    else:
        sol = np.clip(sol, lb, ub)
    dx[free_idx] = sol
    return dx


def solve_hand_frame_lm(
    model,
    data,
    *,
    free_joint_id: int,
    q_adrs,
    dof_indices,
    limits,
    init_wrist,
    init_q,
    entity_pose,
    entity_geoms,
    other_free_geoms,
    static_geoms,
    hand_geoms,
    region_geom_info: dict,
    rubbing_body_pairs,
    target_specs,
    entity_vertices=None,
    worktop_clearance_m: float = 0.004,
    target_gap_m: float = -0.0008,
    target_tol_m: float = 0.004,
    w_target: float = 1.0,
    w_surface: float = 3.0,
    max_iters: int = 35,
    lock_wrist: bool = False,
    wrist_mode: str | None = None,
    avoid_geoms=None,
    avoid_clearance_m: float = 0.004,
    avoid_weight: float = 20.0,
    ref_wrist=None,
    ref_q=None,
    prev_wrist=None,
    prev_q=None,
    adj_limit: float = 0.0035,
    pose_callback=None,
    entity_name: str = 'entity',
    two_stage: bool = True,
) -> dict:
    """Box-constrained active-set Levenberg-Marquardt single-frame hand IK using exact MuJoCo
    Jacobians, mj_integratePos, optional two-stage continuation, and merit backtracking."""
    import mujoco
    from library.coupling_modes import ordered_geom_distance
    from library.model import pose_quaternion

    target_tol_m = float(target_tol_m)
    if not math.isfinite(target_tol_m) or target_tol_m <= 0.0:
        raise ValueError(f'target_tol_m must be finite and > 0, got {target_tol_m!r}')
    w_target = float(w_target)
    w_surface = float(w_surface)
    if not math.isfinite(w_target) or w_target < 0.0:
        raise ValueError(f'w_target must be finite and >= 0, got {w_target!r}')
    if not math.isfinite(w_surface) or w_surface < 0.0:
        raise ValueError(f'w_surface must be finite and >= 0, got {w_surface!r}')
    if wrist_mode is None:
        eff_wrist_mode = 'lock' if lock_wrist else 'full'
    else:
        eff_wrist_mode = str(wrist_mode).strip().lower()
        if eff_wrist_mode not in ('full', 'translate_only', 'lock'):
            raise ValueError(
                f"wrist_mode must be one of 'full', 'translate_only', 'lock'; got {wrist_mode!r}"
            )
    eff_lock_wrist = (eff_wrist_mode == 'lock')

    q_adrs_arr = np.asarray(q_adrs, dtype=int)
    limits_arr = np.asarray(limits, dtype=float)
    all_dof_indices = [int(i) for i in dof_indices]
    has_wrist_dofs = len(all_dof_indices) >= len(q_adrs_arr) + 6
    if eff_wrist_mode == 'lock' or not has_wrist_dofs:
        active_dof_indices = all_dof_indices[6:] if has_wrist_dofs else all_dof_indices
        wrist_dof_count = 0
        if not has_wrist_dofs:
            eff_wrist_mode = 'lock'
            eff_lock_wrist = True
    elif eff_wrist_mode == 'translate_only':
        active_dof_indices = all_dof_indices[:3] + all_dof_indices[6:]
        wrist_dof_count = 3
    else:
        active_dof_indices = all_dof_indices
        wrist_dof_count = 6
    n_dof = len(active_dof_indices)
    root_body = int(model.jnt_bodyid[int(free_joint_id)])
    free_qpos_adr = int(model.jnt_qposadr[int(free_joint_id)])

    cur_w = np.asarray(init_wrist, dtype=float).copy()
    cur_q = np.asarray(init_q, dtype=float).copy()
    if cur_w.shape != (4, 4) or not bool(np.isfinite(cur_w).all()):
        raise ValueError(f'init_wrist must be a finite (4, 4) pose matrix, got shape={cur_w.shape}')
    if cur_q.ndim != 1 or len(cur_q) != len(q_adrs_arr) or not bool(np.isfinite(cur_q).all()):
        raise ValueError(f'init_q must be a finite 1D vector of length {len(q_adrs_arr)}')

    span_lim = np.maximum(limits_arr[:, 1] - limits_arr[:, 0], 0.0) if len(limits_arr) else np.zeros(0, dtype=float)
    safe_margin = np.minimum(1e-6, 0.25 * span_lim)
    safe_limits = np.column_stack((limits_arr[:, 0] + safe_margin, limits_arr[:, 1] - safe_margin)) if len(limits_arr) else limits_arr

    init_q_clamped_count = 0
    if len(safe_limits) and len(cur_q) == len(safe_limits):
        init_q_clamped_count = int(np.sum((cur_q < limits_arr[:, 0] - 1e-9) | (cur_q > limits_arr[:, 1] + 1e-9)))
        cur_q = np.clip(cur_q, safe_limits[:, 0], safe_limits[:, 1])

    w0 = cur_w.copy() if ref_wrist is None else np.asarray(ref_wrist, dtype=float).copy()
    q0 = cur_q.copy() if ref_q is None else np.asarray(ref_q, dtype=float).copy()
    if len(safe_limits) and len(q0) == len(safe_limits):
        q0 = np.clip(q0, safe_limits[:, 0], safe_limits[:, 1])
    prev_w = None if prev_wrist is None else np.asarray(prev_wrist, dtype=float)
    prev_q_arr = None if prev_q is None else np.asarray(prev_q, dtype=float).copy()
    if prev_q_arr is not None and len(safe_limits) and len(prev_q_arr) == len(safe_limits):
        prev_q_arr = np.clip(prev_q_arr, safe_limits[:, 0], safe_limits[:, 1])

    jacp = np.zeros((3, model.nv), dtype=float)
    entity_geoms_list = [int(g) for g in entity_geoms]
    entity_geoms_set = set(entity_geoms_list)
    other_free_set = {int(g) for g in (other_free_geoms or ())}
    static_geoms_list = [int(g) for g in (static_geoms or ())]
    hand_geoms_list = [int(g) for g in hand_geoms]
    hand_geom_set = set(hand_geoms_list)
    avoid_geoms_list = [int(g) for g in (avoid_geoms or ()) if int(g) not in hand_geom_set]
    avoid_clearance_f = max(0.0, float(avoid_clearance_m))
    avoid_weight_f = max(0.0, float(avoid_weight))
    rubbing_set = {tuple(sorted((int(a), int(b)))) for a, b in (rubbing_body_pairs or ())}

    # Precompute MuJoCo-eligible non-adjacent, non-parent-child hand geom pairs for proactive 2 mm self-collision avoidance.
    from library.collision_pairs import PairFilter, from_model as _pair_filter_meta
    _pair_filter = PairFilter(_pair_filter_meta(model, {}))
    non_adj_pairs = []
    for i in range(len(hand_geoms_list)):
        ga = hand_geoms_list[i]
        ba = int(model.geom_bodyid[ga])
        ra = float(model.geom_rbound[ga])
        for j in range(i + 1, len(hand_geoms_list)):
            gb = hand_geoms_list[j]
            bb = int(model.geom_bodyid[gb])
            if ba == bb or int(model.body_parentid[ba]) == bb or int(model.body_parentid[bb]) == ba:
                continue
            if tuple(sorted((ba, bb))) in rubbing_set:
                continue
            if not _pair_filter.eligible(ga, gb):
                continue
            non_adj_pairs.append((ga, gb, ba, bb, ra + float(model.geom_rbound[gb])))

    def _apply_pose(w_mat, q_vec):
        if pose_callback is not None:
            pose_callback(w_mat, q_vec)
        else:
            data.qpos[free_qpos_adr:free_qpos_adr + 3] = w_mat[:3, 3]
            data.qpos[free_qpos_adr + 3:free_qpos_adr + 7] = pose_quaternion(w_mat, native=True)
            if len(q_adrs_arr):
                data.qpos[q_adrs_arr] = q_vec
            mujoco.mj_fwdPosition(model, data)

    _apply_pose(cur_w, cur_q)
    obj_pose = np.asarray(entity_pose, dtype=float)
    obj_R, obj_t = obj_pose[:3, :3], obj_pose[:3, 3]

    resolved_targets = []
    target_geom_normal = {}
    target_geom_entity_subset: dict[int, set[int]] = {}
    for spec in target_specs:
        normal_world = None
        if spec.get('target_normal_world') is not None:
            vec = np.asarray(spec['target_normal_world'], dtype=float)
            vn = float(np.linalg.norm(vec))
            if vn > 1e-9:
                normal_world = vec / vn
        elif spec.get('target_normal_local') is not None:
            vec = np.asarray(spec['target_normal_local'], dtype=float)
            vn = float(np.linalg.norm(vec))
            if vn > 1e-9:
                normal_world = obj_R @ (vec / vn)
        point_world = None
        box_world_pts = None
        if spec.get('target_point_world_m') is not None:
            point_world = np.asarray(spec['target_point_world_m'], dtype=float)
        elif spec.get('target_point_local_m') is not None:
            point_world = obj_R @ np.asarray(spec['target_point_local_m'], dtype=float) + obj_t
        elif spec.get('local_box_m') is not None:
            box = np.asarray(spec['local_box_m'], dtype=float)
            if entity_vertices is None or len(entity_vertices) == 0:
                raise ValueError(f'local_box_m requires surface mesh vertices for entity {entity_name!r}')
            verts = np.asarray(entity_vertices, dtype=float)
            in_box = ((verts >= box[:, 0]) & (verts <= box[:, 1])).all(axis=1)
            if not bool(in_box.any()):
                raise ValueError(f'No mesh vertices of {entity_name!r} fall inside local_box_m')
            pts_local = verts[in_box]
            if len(pts_local) > 256:
                stride = max(1, len(pts_local) // 256)
                pts_local = pts_local[::stride]
            box_world_pts = pts_local @ obj_R.T + obj_t
        spec_gap = float(spec['target_gap_m']) if spec.get('target_gap_m') is not None else float(target_gap_m)

        # Optional per-target sub-surface geom selection (defaults to full entity_geoms).
        raw_tgeoms = spec.get('target_geoms')
        if raw_tgeoms is None and spec.get('target_geom') is not None:
            raw_tgeoms = spec['target_geom']
        if raw_tgeoms is not None:
            if isinstance(raw_tgeoms, (str, int, np.integer)):
                tgeom_items = [raw_tgeoms]
            else:
                tgeom_items = list(raw_tgeoms)
            spec_entity_geoms: list[int] = []
            seen_tg: set[int] = set()
            for item in tgeom_items:
                if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                    gid = int(item)
                    if gid < 0 or gid >= int(model.ngeom):
                        raise ValueError(
                            f'target_geoms id {gid} out of range [0, {int(model.ngeom)}) for entity {entity_name!r}'
                        )
                else:
                    gname = str(item)
                    gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname))
                    if gid < 0:
                        raise KeyError(f'Unknown target geom {gname!r} for entity {entity_name!r}')
                if entity_geoms_set and gid not in entity_geoms_set:
                    raise ValueError(
                        f'target_geom {item!r} (id={gid}) does not belong to entity {entity_name!r} geoms'
                    )
                if gid not in seen_tg:
                    seen_tg.add(gid)
                    spec_entity_geoms.append(gid)
            if not spec_entity_geoms:
                raise ValueError('target_geoms must be non-empty when provided')
        else:
            spec_entity_geoms = entity_geoms_list

        raw_regions = spec.get('regions')
        if raw_regions is None and spec.get('region') is not None:
            raw_regions = [spec['region']] if isinstance(spec['region'], str) else list(spec['region'])
        if not raw_regions:
            raise ValueError("Each target_spec must provide a non-empty 'regions' list (or singular 'region')")
        for region in raw_regions:
            if region not in region_geom_info:
                raise KeyError(f'Unknown hand region {region!r}; available: {sorted(region_geom_info)}')
            rinfo = region_geom_info[region]
            key = 'primary_geom_ids' if region == 'palm' else 'pad_geom_ids'
            pads = rinfo.get(key) or rinfo.get('pad_geom_ids') or rinfo['geom_ids']
            resolved_targets.append(
                (region, [int(g) for g in pads], point_world, box_world_pts, normal_world, spec_gap, spec_entity_geoms)
            )
            for g in rinfo['geom_ids']:
                gi = int(g)
                target_geom_normal[gi] = normal_world
                target_geom_entity_subset.setdefault(gi, set()).update(spec_entity_geoms)

    w_cross = 12.0
    w_static = 15.0
    w_static_deep = 40.0
    w_self = 12.0
    w_pen_shallow = 12.0
    w_pen_deep = 28.0
    w_rubbing_deep = max(w_self, w_pen_shallow * 3.0)
    rubbing_shallow_limit = min(0.002, float(adj_limit))
    deep_pen_thresh = 0.004
    min_spec_gap = min([float(target_gap_m), *(t[5] for t in resolved_targets)]) if resolved_targets else float(target_gap_m)
    target_shallow_limit = max(0.0015, abs(min(min_spec_gap, 0.0)) + 0.0005)

    if wrist_dof_count == 0:
        reg_diag = np.full(n_dof, 0.04, dtype=float)
        cont_diag = np.full(n_dof, 0.08, dtype=float)
        lm_diag = np.full(n_dof, 0.05, dtype=float) ** 2
    elif wrist_dof_count == 3:
        reg_diag = np.concatenate(([0.12, 0.12, 0.12], np.full(max(0, n_dof - 3), 0.04)))
        cont_diag = np.concatenate(([0.22, 0.22, 0.22], np.full(max(0, n_dof - 3), 0.08)))
        lm_diag = np.concatenate(([1.0, 1.0, 1.0], np.full(max(0, n_dof - 3), 0.05))) ** 2
    else:
        reg_diag = np.concatenate(([0.12, 0.12, 0.12, 0.08, 0.08, 0.08], np.full(max(0, n_dof - 6), 0.04)))
        cont_diag = np.concatenate(([0.22, 0.22, 0.22, 0.14, 0.14, 0.14], np.full(max(0, n_dof - 6), 0.08)))
        lm_diag = np.concatenate(([1.0, 1.0, 1.0, 0.15, 0.15, 0.15], np.full(max(0, n_dof - 6), 0.05))) ** 2
    ft = np.empty(6, dtype=float)

    def _eval_system(need_jac: bool, collect_diag: bool = False, stage: int = 2):
        _apply_pose(cur_w, cur_q)
        is_stage1 = (int(stage) == 1)
        eff_w_surface = (
            min(w_surface, max(0.5, 0.5 * w_target))
            if (is_stage1 and w_surface > 0.0)
            else w_surface
        )
        eff_w_pen_shallow_ent = (0.25 * w_pen_shallow) if is_stage1 else w_pen_shallow
        eff_w_pen_deep_ent = (0.25 * w_pen_deep) if is_stage1 else w_pen_deep

        rows_J = []
        rows_r = []
        wrong_side_geoms = set()
        per_region_gap_mm = {}
        per_region_target_gap_mm = {}
        per_region_gap_err_mm = {}
        per_region_target_err_mm = {}
        per_region_wrong_side = {}
        min_static_m = np.inf
        min_self_m = np.inf
        min_avoid_m = np.inf
        max_obj_pen_m = 0.0

        # 1. Target pad alignment with thin-wall normal-side anchoring and flush surface seating.
        for region, pads, point_world, box_world_pts, n_target, spec_gap, spec_entity_geoms in resolved_targets:
            pad_center = data.geom_xpos[pads].mean(axis=0)
            # Measure witness with a generous 2.0 m cutoff so distant targets remain measurable and never yield zero residual.
            surf_dist, surf_normal, pt_pad, pg = pad_entity_witness(
                model, data, pads, spec_entity_geoms, cutoff_m=2.0)
            has_explicit_goal = (point_world is not None) or (box_world_pts is not None)
            if point_world is not None:
                goal = point_world
            elif box_world_pts is not None:
                nearest_idx = int(np.argmin(np.linalg.norm(box_world_pts - pad_center, axis=1)))
                goal = box_world_pts[nearest_idx]
            elif surf_normal is not None and pt_pad is not None and np.isfinite(surf_dist):
                goal = pt_pad - float(surf_dist) * surf_normal
            else:
                goal = obj_t

            wrong_side = bool(
                n_target is not None
                and surf_normal is not None
                and float(np.dot(surf_normal, n_target)) <= 0.2
            )
            has_pt_pad = (pt_pad is not None and pg is not None and bool(np.isfinite(pt_pad).all()))
            ref_pt = pt_pad if has_pt_pad else pad_center
            if collect_diag:
                per_region_target_gap_mm[region] = round(float(spec_gap) * 1000.0, 3)
                if np.isfinite(surf_dist):
                    per_region_gap_mm[region] = round(float(surf_dist) * 1000.0, 3)
                    per_region_gap_err_mm[region] = round(abs(float(surf_dist) - float(spec_gap)) * 1000.0, 3)
                else:
                    per_region_gap_mm[region] = None
                    per_region_gap_err_mm[region] = None
                if has_explicit_goal:
                    per_region_target_err_mm[region] = round(float(np.linalg.norm(ref_pt - goal)) * 1000.0, 3)
                per_region_wrong_side[region] = wrong_side
            if wrong_side:
                wrong_side_geoms.update(int(g) for g in region_geom_info[region]['geom_ids'])
                cross_goal = goal + 0.008 * n_target
                rows_r.append(w_cross * (cross_goal - pad_center))
                if need_jac:
                    J_pad = np.zeros((3, n_dof))
                    for g in pads:
                        jacp.fill(0.0)
                        mujoco.mj_jacGeom(model, data, jacp, None, int(g))
                        J_pad += jacp[:, active_dof_indices]
                    rows_J.append(w_cross * (J_pad / len(pads)))
            elif surf_normal is not None and pg is not None and surf_dist <= 0.12:
                P_tan = np.eye(3) - np.outer(surf_normal, surf_normal)
                j_pt_pad = None
                if need_jac:
                    jacp.fill(0.0)
                    mujoco.mj_jac(model, data, jacp, None, pt_pad, int(model.geom_bodyid[pg]))
                    j_pt_pad = jacp[:, active_dof_indices].copy()
                if has_explicit_goal:
                    # Track the exact pad witness point against goal tangentially; during Stage-1 coarse
                    # alignment (or when goal sits on another face without explicit target_normal), use 3D pull
                    # on ref_pt (never pad_center, which can sit 15-25 mm behind a capsule tip and impale thin handles).
                    pt_err_vec = goal - ref_pt
                    pt_err_norm = float(np.linalg.norm(pt_err_vec))
                    pt_err_n = abs(float(np.dot(pt_err_vec, surf_normal)))
                    use_3d_pull = (
                        (is_stage1 and pt_err_norm > target_tol_m)
                        or (n_target is None and pt_err_n > max(0.004, target_tol_m))
                    )
                    if use_3d_pull:
                        rows_r.append(w_target * pt_err_vec)
                        if need_jac:
                            rows_J.append(w_target * j_pt_pad)
                    else:
                        rows_r.append(w_target * (P_tan @ pt_err_vec))
                        if need_jac:
                            rows_J.append(w_target * (P_tan @ j_pt_pad))
                rows_r.append(np.array([eff_w_surface * (spec_gap - surf_dist)]))
                j_surf = None
                if need_jac:
                    j_surf = surf_normal @ j_pt_pad
                    rows_J.append((eff_w_surface * j_surf)[None, :])
                if surf_dist < -deep_pen_thresh:
                    rows_r.append(np.array([eff_w_pen_deep_ent * (-deep_pen_thresh - surf_dist)]))
                    if need_jac:
                        rows_J.append((eff_w_pen_deep_ent * j_surf)[None, :])
            else:
                approach_goal = (goal + 0.004 * n_target) if n_target is not None else goal
                rows_r.append(w_target * (approach_goal - pad_center))
                if need_jac:
                    J_pad = np.zeros((3, n_dof))
                    for g in pads:
                        jacp.fill(0.0)
                        mujoco.mj_jacGeom(model, data, jacp, None, int(g))
                        J_pad += jacp[:, active_dof_indices]
                    rows_J.append(w_target * (J_pad / len(pads)))

        # 2. Whole-hand static support clearance (hard barrier below rigid support surface).
        if static_geoms_list:
            internal_clear = (max(worktop_clearance_m, 0.004) + 0.0015) if worktop_clearance_m > 0.0 else 0.0005
            for g in hand_geoms_list:
                dist, normal, pt_hand = geom_static_witness(
                    model, data, g, static_geoms_list, cutoff_m=max(internal_clear + 0.05, 0.06))
                if collect_diag and np.isfinite(dist) and dist < min_static_m:
                    min_static_m = float(dist)
                if normal is not None and dist < internal_clear:
                    rows_r.append(np.array([w_static * (internal_clear - dist)]))
                    j_static = None
                    if need_jac:
                        jacp.fill(0.0)
                        mujoco.mj_jac(model, data, jacp, None, pt_hand, int(model.geom_bodyid[g]))
                        j_static = normal @ jacp[:, active_dof_indices]
                        rows_J.append((w_static * j_static)[None, :])
                    if dist < 0.0:
                        rows_r.append(np.array([w_static_deep * (-dist)]))
                        if need_jac:
                            rows_J.append((w_static_deep * j_static)[None, :])

        # 3. Proactive non-adjacent hand self-collision separation (2 mm clearance band).
        self_min_clear = 0.002
        for ga, gb, ba, bb, r_sum in non_adj_pairs:
            diff_c = data.geom_xpos[gb] - data.geom_xpos[ga]
            if float(np.dot(diff_c, diff_c)) > (r_sum + 0.004) ** 2:
                continue
            d_pair = ordered_geom_distance(model, data, ga, gb, 0.004, ft)
            if collect_diag and np.isfinite(d_pair) and d_pair < min_self_m:
                min_self_m = float(d_pair)
            if d_pair >= self_min_clear:
                continue
            rows_r.append(np.array([w_self * (self_min_clear - d_pair)]))
            if need_jac:
                vec = ft[3:6] - ft[:3]
                vn = float(np.linalg.norm(vec))
                if vn > 1e-8:
                    n_ab = (vec / vn) if d_pair >= 0.0 else (-vec / vn)
                else:
                    cn = float(np.linalg.norm(diff_c))
                    n_ab = (diff_c / cn) if cn > 1e-8 else np.array([1.0, 0.0, 0.0])
                jac1, jac2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jac1, None, ft[:3], ba)
                mujoco.mj_jac(model, data, jac2, None, ft[3:6], bb)
                rows_J.append((w_self * (n_ab @ (jac2[:, active_dof_indices] - jac1[:, active_dof_indices])))[None, :])

        # 3b. Proactive avoidance clearance against explicitly excluded entities/geoms.
        if avoid_geoms_list and (avoid_clearance_f > 0.0 or collect_diag):
            avoid_cutoff = max(avoid_clearance_f + 0.025, 0.05) if collect_diag else (avoid_clearance_f + 0.008)
            w_avoid_deep = max(avoid_weight_f * 2.0, w_pen_deep)
            for hg in hand_geoms_list:
                bh = int(model.geom_bodyid[hg])
                rh = float(model.geom_rbound[hg])
                xh = data.geom_xpos[hg]
                for ag in avoid_geoms_list:
                    diff_ha = xh - data.geom_xpos[ag]
                    r_sum = rh + float(model.geom_rbound[ag])
                    if float(np.dot(diff_ha, diff_ha)) > (r_sum + avoid_cutoff) ** 2:
                        continue
                    d_av = ordered_geom_distance(model, data, hg, ag, avoid_cutoff, ft)
                    if not np.isfinite(d_av) or d_av >= avoid_cutoff:
                        continue
                    if collect_diag and d_av < min_avoid_m:
                        min_avoid_m = float(d_av)
                    if avoid_weight_f <= 0.0 or d_av >= avoid_clearance_f:
                        continue
                    vec_ha = ft[:3] - ft[3:6]
                    vn = float(np.linalg.norm(vec_ha))
                    if vn > 1e-8:
                        n_push = (vec_ha / vn) if d_av >= 0.0 else (-vec_ha / vn)
                    else:
                        cn = float(np.linalg.norm(diff_ha))
                        n_push = (diff_ha / cn) if cn > 1e-8 else np.array([0.0, 0.0, 1.0])
                    rows_r.append(np.array([avoid_weight_f * (avoid_clearance_f - d_av)]))
                    j_av = None
                    if need_jac:
                        jacp.fill(0.0)
                        pt_h = ft[:3] if np.isfinite(ft[:3]).all() else xh
                        mujoco.mj_jac(model, data, jacp, None, pt_h, bh)
                        j_av = n_push @ jacp[:, active_dof_indices]
                        rows_J.append((avoid_weight_f * j_av)[None, :])
                    if d_av < 0.0:
                        rows_r.append(np.array([w_avoid_deep * (-d_av)]))
                        if need_jac:
                            rows_J.append((w_avoid_deep * j_av)[None, :])

        # 4. Piecewise high-stiffness object penetration barrier (>4 mm outweights w_static) and rubbing bounds.
        for contact in data.contact[:data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            dist = float(contact.dist)
            if dist >= 0.0:
                continue
            in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
            if in1 and in2:
                bpair = tuple(sorted((int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2]))))
                if bpair in rubbing_set and dist < -rubbing_shallow_limit:
                    j_rub = None
                    if need_jac:
                        normal = np.asarray(contact.frame[:3], dtype=float)
                        jac1, jac2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                        mujoco.mj_jac(model, data, jac1, None, contact.pos, int(model.geom_bodyid[g1]))
                        mujoco.mj_jac(model, data, jac2, None, contact.pos, int(model.geom_bodyid[g2]))
                        j_rub = normal @ (jac2[:, active_dof_indices] - jac1[:, active_dof_indices])
                    rows_r.append(np.array([w_pen_shallow * (-rubbing_shallow_limit - dist)]))
                    if need_jac:
                        rows_J.append((w_pen_shallow * j_rub)[None, :])
                    if dist < -float(adj_limit):
                        rows_r.append(np.array([w_rubbing_deep * (-float(adj_limit) - dist)]))
                        if need_jac:
                            rows_J.append((w_rubbing_deep * j_rub)[None, :])
            elif (in1 and (g2 in entity_geoms_set or g2 in other_free_set)) or (in2 and (g1 in entity_geoms_set or g1 in other_free_set)):
                if collect_diag and (-dist) > max_obj_pen_m:
                    max_obj_pen_m = float(-dist)
                hg = g1 if in1 else g2
                og = g2 if in1 else g1
                is_target_ent = og in entity_geoms_set
                hg_target_set = target_geom_entity_subset.get(hg)
                is_targeted_subgeom = bool(is_target_ent and hg_target_set is not None and og in hg_target_set)
                if is_targeted_subgeom and hg in wrong_side_geoms:
                    continue
                limit = target_shallow_limit if is_targeted_subgeom else 0.0005
                if dist < -limit:
                    normal = np.asarray(contact.frame[:3], dtype=float)
                    push = -normal if hg == g1 else normal
                    w_ps = eff_w_pen_shallow_ent if is_target_ent else w_pen_shallow
                    w_pd = eff_w_pen_deep_ent if is_target_ent else w_pen_deep
                    rows_r.append(np.array([w_ps * (-limit - dist)]))
                    j_push = None
                    if need_jac:
                        jacp.fill(0.0)
                        mujoco.mj_jac(model, data, jacp, None, contact.pos, int(model.geom_bodyid[hg]))
                        j_push = push @ jacp[:, active_dof_indices]
                        rows_J.append((w_ps * j_push)[None, :])
                    if dist < -deep_pen_thresh:
                        rows_r.append(np.array([w_pd * (-deep_pen_thresh - dist)]))
                        if need_jac:
                            rows_J.append((w_pd * j_push)[None, :])

        # 5. Regularization toward video-grounded smooth posture + gentle inter-frame continuity anchor.
        if wrist_dof_count == 0:
            dq_curr = cur_q - q0
            rows_r.append(-reg_diag * dq_curr)
            if need_jac:
                rows_J.append(np.diag(reg_diag))
            if prev_q_arr is not None:
                rows_r.append(-cont_diag * (cur_q - prev_q_arr))
                if need_jac:
                    rows_J.append(np.diag(cont_diag))
        elif wrist_dof_count == 3:
            dt_curr = cur_w[:3, 3] - w0[:3, 3]
            dq_curr = cur_q - q0
            delta_curr = np.concatenate((dt_curr, dq_curr))
            rows_r.append(-reg_diag * delta_curr)
            if need_jac:
                rows_J.append(np.diag(reg_diag))
            if prev_w is not None and prev_q_arr is not None:
                dt_prev = cur_w[:3, 3] - prev_w[:3, 3]
                dq_prev = cur_q - prev_q_arr
                rows_r.append(-cont_diag * np.concatenate((dt_prev, dq_prev)))
                if need_jac:
                    rows_J.append(np.diag(cont_diag))
        else:
            dt_curr = cur_w[:3, 3] - w0[:3, 3]
            dr_curr = Rotation.from_matrix(w0[:3, :3].T @ cur_w[:3, :3]).as_rotvec()
            dq_curr = cur_q - q0
            delta_curr = np.concatenate((dt_curr, dr_curr, dq_curr))
            rows_r.append(-reg_diag * delta_curr)
            if need_jac:
                rows_J.append(np.diag(reg_diag))
            if prev_w is not None and prev_q_arr is not None:
                dt_prev = cur_w[:3, 3] - prev_w[:3, 3]
                dr_prev = Rotation.from_matrix(prev_w[:3, :3].T @ cur_w[:3, :3]).as_rotvec()
                dq_prev = cur_q - prev_q_arr
                rows_r.append(-cont_diag * np.concatenate((dt_prev, dr_prev, dq_prev)))
                if need_jac:
                    rows_J.append(np.diag(cont_diag))

        diag = None
        if collect_diag:
            diag = dict(
                per_region_gap_mm=per_region_gap_mm,
                per_region_target_gap_mm=per_region_target_gap_mm,
                per_region_gap_err_mm=per_region_gap_err_mm,
                per_region_target_err_mm=per_region_target_err_mm,
                per_region_wrong_side=per_region_wrong_side,
                min_static_clearance_mm=round(min_static_m * 1000.0, 3) if np.isfinite(min_static_m) else None,
                min_self_clearance_mm=round(min_self_m * 1000.0, 3) if np.isfinite(min_self_m) else None,
                min_avoid_clearance_mm=round(min_avoid_m * 1000.0, 3) if np.isfinite(min_avoid_m) else None,
                max_object_penetration_mm=round(max_obj_pen_m * 1000.0, 3),
            )
        if need_jac:
            return np.vstack(rows_J), np.concatenate(rows_r), diag
        return None, np.concatenate(rows_r), diag

    def _build_step_bounds(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        step_lo = np.full(n_dof, -0.22, dtype=float)
        step_hi = np.full(n_dof, 0.22, dtype=float)
        if wrist_dof_count == 3:
            step_lo[:3] = -0.025
            step_hi[:3] = 0.025
        elif wrist_dof_count == 6:
            step_lo[:3] = -0.025
            step_hi[:3] = 0.025
            step_lo[3:6] = -0.15
            step_hi[3:6] = 0.15
        if len(safe_limits) and len(q_vec) == len(safe_limits) and n_dof > wrist_dof_count:
            q_lo = np.minimum(0.0, np.maximum(-0.22, safe_limits[:, 0] - q_vec))
            q_hi = np.maximum(0.0, np.minimum(0.22, safe_limits[:, 1] - q_vec))
            step_lo[wrist_dof_count:wrist_dof_count + len(q_vec)] = q_lo
            step_hi[wrist_dof_count:wrist_dof_count + len(q_vec)] = q_hi
        return step_lo, step_hi

    def _scale_trust_ball(dx_vec: np.ndarray) -> np.ndarray:
        scale = 1.0
        if wrist_dof_count == 3:
            t_norm = float(np.linalg.norm(dx_vec[:3]))
            if t_norm > 0.025:
                scale = min(scale, 0.025 / t_norm)
        elif wrist_dof_count == 6:
            t_norm = float(np.linalg.norm(dx_vec[:3]))
            r_norm = float(np.linalg.norm(dx_vec[3:6]))
            if t_norm > 0.025:
                scale = min(scale, 0.025 / t_norm)
            if r_norm > 0.15:
                scale = min(scale, 0.15 / r_norm)
        return scale * dx_vec

    def _run_stage(stage_num: int, stage_budget: int, *, early_stop_coarse: bool = False) -> tuple[int, str]:
        nonlocal cur_w, cur_q
        lam_local = 1e-2
        stage_iters = 0
        stage_stop = 'max_iters'
        accepted_any = False
        for it_i in range(max(0, int(stage_budget))):
            J, r, diag_it = _eval_system(need_jac=True, collect_diag=early_stop_coarse, stage=stage_num)
            if early_stop_coarse and it_i > 0 and diag_it is not None:
                c_wrong = any(bool(v) for v in (diag_it.get('per_region_wrong_side') or {}).values())
                c_pts = [float(v) for v in (diag_it.get('per_region_target_err_mm') or {}).values() if v is not None]
                c_gaps = [float(v) for v in (diag_it.get('per_region_gap_mm') or {}).values() if v is not None]
                c_pen = float(diag_it.get('max_object_penetration_mm') or 0.0)
                if (
                    not c_wrong
                    and c_pen <= deep_pen_thresh * 1000.0
                    and (not c_pts or max(c_pts) <= max(target_tol_m * 1000.0 * 1.25, 5.0))
                    and (not c_gaps or max(c_gaps) <= 12.0)
                ):
                    stage_stop = 'coarse_aligned'
                    break
            cost = 0.5 * float(np.dot(r, r))
            base_qpos = data.qpos.copy()
            base_w, base_q = cur_w.copy(), cur_q.copy()
            jtj = J.T @ J
            jtr = J.T @ r
            base_diag = np.maximum(lm_diag, 0.25 * np.diag(jtj))
            step_lo, step_hi = _build_step_bounds(base_q)
            accepted = False
            kkt_stationary = False
            pred_descent_0 = None
            dx_step = np.zeros(n_dof, dtype=float)
            for trial in range(10):
                damp_diag = lam_local * base_diag + 1e-6
                dx = _solve_bounded_lm_step(J, r, jtj, jtr, damp_diag, step_lo, step_hi)
                dx_step = _scale_trust_ball(dx)
                step_norm = float(np.linalg.norm(dx_step))
                if trial == 0:
                    pred_descent_0 = 0.5 * float(np.dot(jtr, dx_step))
                    if step_norm < 1e-6:
                        if accepted_any:
                            kkt_stationary = True
                        break
                if step_norm < 1e-9:
                    break
                data.qpos[:] = base_qpos
                w_cand, q_cand = integrate_hand_dof_step(
                    model, data, root_body, active_dof_indices, q_adrs_arr, safe_limits, dx_step)
                if wrist_dof_count == 0:
                    cur_w = base_w.copy()
                elif wrist_dof_count == 3:
                    cur_w = w_cand.copy()
                    cur_w[:3, :3] = base_w[:3, :3]
                else:
                    cur_w = w_cand
                cur_q = q_cand
                _, r_new, _ = _eval_system(need_jac=False, stage=stage_num)
                cost_new = 0.5 * float(np.dot(r_new, r_new))
                if cost_new < cost - 1e-12:
                    accepted = True
                    accepted_any = True
                    lam_local = max(1e-4, lam_local * 0.4)
                    break
                cur_w = base_w.copy()
                cur_q = base_q.copy()
                data.qpos[:] = base_qpos
                lam_local = min(1e6, lam_local * 5.0)
            stage_iters = it_i + 1
            if not accepted and accepted_any and pred_descent_0 is not None and pred_descent_0 < 1e-8:
                kkt_stationary = True
            if kkt_stationary:
                stage_stop = 'step_tol'
                break
            if not accepted:
                stage_stop = 'stalled_no_descent'
                break
            if float(np.linalg.norm(dx_step)) < 1e-5:
                stage_stop = 'step_tol'
                break
        return stage_iters, stage_stop

    _, r_init, diag_init = _eval_system(need_jac=False, collect_diag=True, stage=2)
    initial_cost = 0.5 * float(np.dot(r_init, r_init))
    final_cost = initial_cost
    start_w = cur_w.copy()
    start_q = cur_q.copy()
    iters_done = 0
    s1_iters_done = 0
    s2_iters_done = 0
    stop_reason = 'zero_dof' if n_dof == 0 else 'max_iters'
    total_budget = max(0, int(max_iters))
    if n_dof > 0 and total_budget > 0:
        init_pt_errs = [float(v) for v in ((diag_init or {}).get('per_region_target_err_mm') or {}).values() if v is not None]
        init_gaps = [float(v) for v in ((diag_init or {}).get('per_region_gap_mm') or {}).values() if v is not None]
        init_wrong = any(bool(v) for v in ((diag_init or {}).get('per_region_wrong_side') or {}).values())
        init_deep_pen = float((diag_init or {}).get('max_object_penetration_mm') or 0.0) > deep_pen_thresh * 1000.0
        needs_stage1 = bool(
            two_stage
            and resolved_targets
            and total_budget >= 6
            and (
                init_wrong
                or init_deep_pen
                or (init_pt_errs and max(init_pt_errs) > max(target_tol_m * 1000.0 * 1.5, 6.0))
                or (init_gaps and max(init_gaps) > 15.0)
            )
        )
        if needs_stage1:
            s1_budget = min(10, max(4, total_budget // 3))
            s1_iters_done, _ = _run_stage(1, s1_budget, early_stop_coarse=True)
        s2_budget = max(1, total_budget - s1_iters_done)
        s2_iters_done, stop_reason = _run_stage(2, s2_budget, early_stop_coarse=False)
        iters_done = s1_iters_done + s2_iters_done

        # Non-regression safeguard: if Stage-1 warm start ended unsatisfied, compare against
        # direct Stage-2 from start pose and keep whichever achieves better (satisfied, -cost).
        if s1_iters_done > 0:
            def _is_diag_satisfied(diag_obj, q_vec_chk) -> bool:
                g_m = (diag_obj or {}).get('per_region_gap_mm') or {}
                ge_m = (diag_obj or {}).get('per_region_gap_err_mm') or {}
                pe_m = (diag_obj or {}).get('per_region_target_err_mm') or {}
                ws_m = (diag_obj or {}).get('per_region_wrong_side') or {}
                tol_mm_chk = round(float(target_tol_m) * 1000.0, 3)
                meas_ok = bool(resolved_targets) and all(g_m.get(r) is not None for r, *_ in resolved_targets)
                g_errs = [float(v) for v in ge_m.values() if v is not None]
                p_errs = [float(v) for v in pe_m.values() if v is not None]
                ool_chk = bool(
                    len(safe_limits)
                    and len(q_vec_chk) == len(safe_limits)
                    and np.any((q_vec_chk < limits_arr[:, 0] - 1e-6) | (q_vec_chk > limits_arr[:, 1] + 1e-6))
                )
                return bool(
                    meas_ok
                    and not any(bool(v) for v in ws_m.values())
                    and not ool_chk
                    and g_errs
                    and round(max(g_errs), 3) <= tol_mm_chk
                    and (not p_errs or round(max(p_errs), 3) <= tol_mm_chk)
                )

            _, r_two, diag_two = _eval_system(need_jac=False, collect_diag=True, stage=2)
            sat_two = _is_diag_satisfied(diag_two, cur_q)
            if not sat_two:
                cost_two = 0.5 * float(np.dot(r_two, r_two))
                saved_w_two, saved_q_two = cur_w.copy(), cur_q.copy()
                cur_w, cur_q = start_w.copy(), start_q.copy()
                direct_iters, direct_stop = _run_stage(2, total_budget, early_stop_coarse=False)
                _, r_direct, diag_direct = _eval_system(need_jac=False, collect_diag=True, stage=2)
                sat_direct = _is_diag_satisfied(diag_direct, cur_q)
                cost_direct = 0.5 * float(np.dot(r_direct, r_direct))
                if (sat_direct and not sat_two) or (sat_direct == sat_two and cost_direct < cost_two - 1e-9):
                    s1_iters_done = 0
                    s2_iters_done = direct_iters
                    iters_done = direct_iters
                    stop_reason = direct_stop
                else:
                    cur_w, cur_q = saved_w_two, saved_q_two

    _, r_fin, diag_fin = _eval_system(need_jac=False, collect_diag=True, stage=2)
    final_cost = 0.5 * float(np.dot(r_fin, r_fin))
    if initial_cost is None:
        initial_cost = final_cost
    clamped_cnt = 0
    out_of_limits = False
    if len(safe_limits) and len(cur_q) == len(safe_limits):
        clamped_cnt = int(np.sum((cur_q <= safe_limits[:, 0] + 1e-5) | (cur_q >= safe_limits[:, 1] - 1e-5)))
        out_of_limits = bool(np.any((cur_q < limits_arr[:, 0] - 1e-6) | (cur_q > limits_arr[:, 1] + 1e-6)))

    gap_map = (diag_fin or {}).get('per_region_gap_mm') or {}
    gap_err_map = (diag_fin or {}).get('per_region_gap_err_mm') or {}
    pt_err_map = (diag_fin or {}).get('per_region_target_err_mm') or {}
    ws_map = (diag_fin or {}).get('per_region_wrong_side') or {}
    target_tol_mm = round(float(target_tol_m) * 1000.0, 3)
    targets_measured = bool(resolved_targets) and all(gap_map.get(r) is not None for r, *_ in resolved_targets)
    measured_gap_errs = [float(v) for v in gap_err_map.values() if v is not None]
    max_target_gap_err_mm = round(max(measured_gap_errs), 3) if measured_gap_errs else None
    measured_pt_errs = [float(v) for v in pt_err_map.values() if v is not None]
    max_target_point_err_mm = round(max(measured_pt_errs), 3) if measured_pt_errs else None
    has_wrong_side = any(bool(v) for v in ws_map.values())
    targets_satisfied = bool(
        targets_measured
        and not has_wrong_side
        and not out_of_limits
        and max_target_gap_err_mm is not None
        and max_target_gap_err_mm <= target_tol_mm
        and (max_target_point_err_mm is None or max_target_point_err_mm <= target_tol_mm)
    )

    wrist_delta_mm = round(float(np.linalg.norm(cur_w[:3, 3] - w0[:3, 3])) * 1000.0, 3)
    wrist_rot_delta_deg = round(
        math.degrees(float(np.linalg.norm(Rotation.from_matrix(w0[:3, :3].T @ cur_w[:3, :3]).as_rotvec()))),
        3,
    )
    max_joint_delta_deg = (
        round(math.degrees(float(np.max(np.abs(cur_q - q0)))), 3) if len(cur_q) else 0.0
    )
    return dict(
        wrist_pose=cur_w,
        q_command=cur_q,
        converged=bool(targets_satisfied),
        stop_reason=stop_reason,
        targets_measured=bool(targets_measured),
        targets_satisfied=bool(targets_satisfied),
        target_tol_mm=target_tol_mm,
        max_target_gap_err_mm=max_target_gap_err_mm,
        max_target_point_err_mm=max_target_point_err_mm,
        per_target_err_mm=dict(pt_err_map),
        init_q_clamped_count=int(init_q_clamped_count),
        iterations=int(iters_done),
        stage1_iterations=int(s1_iters_done),
        stage2_iterations=int(s2_iters_done),
        initial_cost=round(float(initial_cost), 6),
        final_cost=round(float(final_cost), 6),
        residual_norm=round(float(np.linalg.norm(r_fin)), 6),
        lock_wrist=bool(eff_lock_wrist),
        wrist_mode=eff_wrist_mode,
        clamped_joint_count=int(clamped_cnt),
        wrist_delta_mm=wrist_delta_mm,
        wrist_rot_delta_deg=wrist_rot_delta_deg,
        max_joint_delta_deg=max_joint_delta_deg,
        **(diag_fin or {}),
    )
