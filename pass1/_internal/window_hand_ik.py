"""White-box multi-frame hand IK solver with DOF masking, PCHIP interpolation, and collision infill.

Reuses the exact MuJoCo Jacobian, witness-distance, and `mj_integratePos` machinery from
`library.hand_ik_solver` and `library.coupling_modes` — zero black-box policy and zero
task/object hardcoding.

Key correctness invariants:
  1. Zero side effects on caller's `MjData` or input arrays (operates on isolated copies).
  2. Strict window isolation: frames strictly outside `[min_frame, max_frame]` are guaranteed
     byte-identical to `base_wrists` / `base_q` (`outside_window_max_delta == 0.0`).
  3. True Jacobian column masking for `wrist_mode` (`'full'`, `'translate_only'`, `'lock'`)
     and `movable_groups`: locked wrist rotation and locked finger joints move literally `0.0`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


_VALID_WRIST_MODES = ('full', 'translate_only', 'lock')


def _body_descendants(model, root_id: int) -> set[int]:
    selected = {int(root_id)}
    for b in range(int(root_id) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in selected:
            selected.add(b)
    return selected


def _body_tree_geoms(model, root_id: int) -> list[int]:
    bodies = _body_descendants(model, root_id)
    colliding = [
        g for g in range(int(model.ngeom))
        if int(model.geom_bodyid[g]) in bodies
        and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
    ]
    if colliding:
        return colliding
    return [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) in bodies]


def _set_free_pose(mujoco, model, data, jnt_id: int, pose: np.ndarray) -> None:
    pose_arr = np.asarray(pose, dtype=np.float64)
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose_arr[:3, :3], dtype=np.float64).reshape(9))
    adr = int(model.jnt_qposadr[int(jnt_id)])
    data.qpos[adr:adr + 3] = pose_arr[:3, 3]
    data.qpos[adr + 3:adr + 7] = quat


def _geom_avoid_witness(model, data, hand_geom: int, avoid_geoms: list[int], *, cutoff_m: float = 0.05):
    """Exact minimum signed distance and outward normal (avoid -> hand) for general avoid entities."""
    import mujoco
    from library.coupling_modes import ordered_geom_distance, surface_normal_from_fd

    hg = int(hand_geom)
    hg_pos = data.geom_xpos[hg]
    hg_rb = float(model.geom_rbound[hg])
    best_dist = np.inf
    best_normal = None
    best_pt_hand = None
    segment = np.zeros(6, dtype=np.float64)

    for ag in avoid_geoms:
        ag = int(ag)
        if ag == hg:
            continue
        if int(model.geom_type[ag]) != int(mujoco.mjtGeom.mjGEOM_PLANE):
            diff_c = hg_pos - data.geom_xpos[ag]
            r_lim = hg_rb + float(model.geom_rbound[ag]) + cutoff_m
            if float(np.dot(diff_c, diff_c)) > r_lim * r_lim:
                continue
        segment.fill(np.nan)
        dist = ordered_geom_distance(model, data, hg, ag, cutoff_m, segment)
        if not np.isfinite(dist) or dist >= cutoff_m or dist >= best_dist:
            continue
        p_hand, p_avoid = segment[:3].copy(), segment[3:].copy()
        diff = (p_hand - p_avoid) if dist >= 0.0 else (p_avoid - p_hand)
        length = float(np.linalg.norm(diff))
        normal = None
        if abs(dist) > 1e-9 and length > 1e-12:
            normal = diff / length
        else:
            for contact in data.contact[:data.ncon]:
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if g1 == ag and g2 == hg:
                    c = np.asarray(contact.frame[:3], dtype=np.float64)
                    cn = float(np.linalg.norm(c))
                    if cn > 1e-9:
                        normal = c / cn
                        break
                elif g1 == hg and g2 == ag:
                    c = -np.asarray(contact.frame[:3], dtype=np.float64)
                    cn = float(np.linalg.norm(c))
                    if cn > 1e-9:
                        normal = c / cn
                        break
            if normal is None:
                fd_n = surface_normal_from_fd(model, data, hg, ag, eps=5e-4)
                if float(np.linalg.norm(fd_n)) > 1e-6:
                    normal = fd_n
            if normal is None:
                cvec = hg_pos - data.geom_xpos[ag]
                cn = float(np.linalg.norm(cvec))
                normal = (cvec / cn) if cn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        best_dist = float(dist)
        best_normal = normal
        best_pt_hand = p_hand if bool(np.isfinite(p_hand).all()) else hg_pos.copy()

    return best_dist, best_normal, best_pt_hand


def _resolve_entity_body_and_geoms(
    mujoco,
    model,
    name: str,
    entity_bodies_map: dict[str, str],
) -> tuple[int, list[int]]:
    """Resolve an entity/body/geom name to (body_id, geom_ids)."""
    bname = entity_bodies_map.get(name)
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)) if bname else -1
    if bid < 0:
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    if bid < 0:
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{name}'))
    if bid >= 0:
        geoms = _body_tree_geoms(model, bid)
        if geoms:
            return bid, geoms
    gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
    if gid >= 0:
        return int(model.geom_bodyid[gid]), [gid]
    return -1, []


def _resolve_time_varying(
    val: Any,
    local_i: int,
    frame_id: int,
    frac: float,
    n_win: int,
    *,
    is_vec3: bool = False,
    field_name: str = 'value',
) -> Any:
    """Resolve a scalar or 3-vector value that may be constant, per-frame sequence, or callable(frame_idx, frac)."""
    if val is None:
        return None
    if callable(val):
        raw = val(int(frame_id), float(frac))
        if raw is None:
            return None
        if is_vec3:
            vec = np.asarray(raw, dtype=np.float64).reshape(-1)
            if vec.shape != (3,) or not bool(np.isfinite(vec).all()):
                raise ValueError(f'{field_name} callable must return a finite 3-vector or None at frame {frame_id}')
            return vec
        out_f = float(raw)
        if not math.isfinite(out_f):
            raise ValueError(f'{field_name} callable must return a finite scalar at frame {frame_id}')
        return out_f

    if is_vec3:
        if isinstance(val, (list, tuple)) and len(val) == n_win and len(val) > 0:
            first_non_none = next((x for x in val if x is not None), None)
            if first_non_none is None:
                return None
            if isinstance(first_non_none, (list, tuple, np.ndarray)):
                item = val[local_i]
                if item is None:
                    return None
                vec = np.asarray(item, dtype=np.float64).reshape(-1)
                if vec.shape != (3,) or not bool(np.isfinite(vec).all()):
                    raise ValueError(f'{field_name}[{local_i}] must be a finite 3-vector or None')
                return vec
        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim == 1 and arr.shape == (3,):
            if not bool(np.isfinite(arr).all()):
                raise ValueError(f'{field_name} must be a finite 3-vector')
            return arr.copy()
        if arr.ndim == 2 and arr.shape == (n_win, 3):
            vec = arr[local_i]
            if not bool(np.isfinite(vec).all()):
                raise ValueError(f'{field_name}[{local_i}] must be a finite 3-vector')
            return vec.copy()
        raise ValueError(
            f'{field_name} must be a 3-vector, shape ({n_win}, 3) sequence, or callable(frame_idx, frac); got shape {arr.shape}'
        )

    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        out_f = float(val)
        if not math.isfinite(out_f):
            raise ValueError(f'{field_name} must be finite')
        return out_f
    if isinstance(val, (list, tuple, np.ndarray)):
        seq = list(val)
        if len(seq) != n_win:
            raise ValueError(
                f'{field_name} sequence length {len(seq)} must match window length {n_win}'
            )
        item = seq[local_i]
        if item is None:
            return None
        out_f = float(item)
        if not math.isfinite(out_f):
            raise ValueError(f'{field_name}[{local_i}] must be finite')
        return out_f
    raise TypeError(f'{field_name} must be a scalar, length-{n_win} sequence, or callable(frame_idx, frac)')


def _resolve_frames_spec(
    frames,
    source_frames: list[int],
    n_total: int,
) -> tuple[list[int], list[int] | None]:
    """Parse `frames` into contiguous `window_indices` and optional explicit non-contiguous local keyframes.

    Accepted forms:
      - 2-tuple `(start_frame, end_frame)` -> inclusive window `[start_frame..end_frame]`
      - 2-element list `[start_frame, end_frame]` -> inclusive window `[start_frame..end_frame]`
      - list of frame IDs/indices (length 1 or >= 3):
        - contiguous -> window indices (stride applies)
        - non-contiguous -> contiguous window spanning `[min..max]` with those explicit local indices as initial nodes
    """
    def _resolve_one(fr: Any) -> int:
        if isinstance(fr, bool) or not isinstance(fr, (int, np.integer)):
            raise TypeError(f'Frame index must be an integer, got {type(fr).__name__}')
        fi = int(fr)
        if source_frames and fi in source_frames:
            return source_frames.index(fi)
        if 0 <= fi < n_total:
            return fi
        raise IndexError(f'Frame {fi} out of range (valid indices 0..{n_total - 1})')

    if isinstance(frames, tuple):
        if len(frames) != 2:
            raise ValueError(f'frames tuple must be (start_frame, end_frame), got length {len(frames)}')
        i0 = _resolve_one(frames[0])
        i1 = _resolve_one(frames[1])
        if i1 < i0:
            raise ValueError(f'start_frame ({frames[0]}) must be <= end_frame ({frames[1]})')
        return list(range(i0, i1 + 1)), None

    if isinstance(frames, (list, np.ndarray)):
        seq = list(frames)
        if not seq:
            raise ValueError('frames list must be non-empty')
        if len(seq) == 1:
            idx = _resolve_one(seq[0])
            return [idx], None
        if len(seq) == 2:
            i0 = _resolve_one(seq[0])
            i1 = _resolve_one(seq[1])
            if i1 < i0:
                raise ValueError(f'start_frame ({seq[0]}) must be <= end_frame ({seq[1]})')
            return list(range(i0, i1 + 1)), None
        resolved = sorted({_resolve_one(f) for f in seq})
        lo, hi = resolved[0], resolved[-1]
        window_indices = list(range(lo, hi + 1))
        if resolved == window_indices:
            return window_indices, None
        explicit_local = [idx - lo for idx in resolved]
        return window_indices, explicit_local

    raise TypeError(f'frames must be a (start_frame, end_frame) tuple or list of frame indices, got {type(frames).__name__}')


def _resolve_movable_joint_cols(
    hm: dict[str, Any],
    movable_groups: list[str] | tuple[str, ...] | set[str] | None,
) -> tuple[list[int], list[str] | None]:
    """Resolve `movable_groups` into sorted active joint column indices for this hand."""
    jnames = list(hm.get('joint_names') or ())
    n_j = len(jnames)
    if movable_groups is None:
        return list(range(n_j)), None
    if isinstance(movable_groups, str):
        groups = [movable_groups]
    elif isinstance(movable_groups, (list, tuple, set)):
        groups = [str(g) for g in movable_groups]
    else:
        raise TypeError(f'movable_groups must be a list of region/joint names or None, got {type(movable_groups).__name__}')

    regions = hm.get('regions') or {}
    active: set[int] = set()
    for grp in groups:
        if grp in regions:
            for col in regions[grp].get('joint_indices') or ():
                active.add(int(col))
        elif grp in jnames:
            active.add(jnames.index(grp))
        else:
            raise KeyError(
                f"Unknown movable group {grp!r} for hand {hm.get('side', '?')!r}; "
                f"available regions: {sorted(regions)}, joints: {jnames}"
            )
    return sorted(active), groups


def _solve_hand_frame_masked(
    model,
    data,
    *,
    free_joint_id: int,
    q_adrs: np.ndarray,
    free_dof_adr: int,
    joint_dof_adrs: list[int],
    active_q_cols: list[int],
    limits: np.ndarray,
    wrist_mode: str,
    init_wrist: np.ndarray,
    init_q: np.ndarray,
    resolved_targets: list[dict[str, Any]],
    all_target_geom_set: set[int],
    static_geoms: list[int],
    avoid_geom_groups: list[tuple[str, list[int], float]],
    other_free_geoms: set[int],
    hand_geoms: list[int],
    rubbing_set: set[tuple[int, int]],
    non_adj_pairs: list[tuple[int, int, int, int, float]],
    worktop_clearance_m: float,
    target_gap_m: float,
    max_iters: int,
    ref_wrist: np.ndarray,
    ref_q: np.ndarray,
    prev_wrist: np.ndarray | None,
    prev_q: np.ndarray | None,
    reg_ref: float,
    reg_prev: float,
    adj_limit: float = 0.0035,
    pose_callback=None,
    jacp_buf: np.ndarray | None = None,
    jac1_buf: np.ndarray | None = None,
    jac2_buf: np.ndarray | None = None,
    ft_buf: np.ndarray | None = None,
) -> dict[str, Any]:
    """Masked single-frame LM hand IK reusing `library.hand_ik_solver` primitives.

    Masks Jacobian columns directly by `wrist_mode` and `active_q_cols` so locked wrist
    rotation / locked finger joints have literally 0.0 velocity & 0.0 position change.
    """
    import mujoco
    from library.coupling_modes import ordered_geom_distance
    from library.hand_ik_solver import (
        geom_static_witness,
        integrate_hand_dof_step,
        pad_entity_witness,
    )
    from library.model import pose_quaternion

    n_j = len(q_adrs)
    active_q_arr = np.asarray(active_q_cols, dtype=int)
    active_q_set = set(active_q_cols)
    locked_q_cols = [c for c in range(n_j) if c not in active_q_set]

    if wrist_mode == 'full':
        wrist_dofs = list(range(free_dof_adr, free_dof_adr + 6))
        n_w_dof = 6
    elif wrist_mode == 'translate_only':
        wrist_dofs = list(range(free_dof_adr, free_dof_adr + 3))
        n_w_dof = 3
    else:  # 'lock'
        wrist_dofs = []
        n_w_dof = 0

    active_dof_indices = wrist_dofs + [int(joint_dof_adrs[c]) for c in active_q_cols]
    n_dof = len(active_dof_indices)
    n_act_q = len(active_q_cols)
    root_body = int(model.jnt_bodyid[int(free_joint_id)])
    free_qpos_adr = int(model.jnt_qposadr[int(free_joint_id)])

    span_lim = np.maximum(limits[:, 1] - limits[:, 0], 0.0) if len(limits) else np.zeros(0, dtype=np.float64)
    safe_margin = np.minimum(1e-6, 0.25 * span_lim)
    safe_limits = (
        np.column_stack((limits[:, 0] + safe_margin, limits[:, 1] - safe_margin))
        if len(limits)
        else limits
    )

    cur_w = np.asarray(init_wrist, dtype=np.float64).copy()
    cur_q = np.asarray(init_q, dtype=np.float64).copy()
    w0 = np.asarray(ref_wrist, dtype=np.float64).copy()
    q0 = np.asarray(ref_q, dtype=np.float64).copy()

    # Enforce strict initial lock invariants (never even safe-limit-clip locked joints!).
    if wrist_mode == 'lock':
        cur_w = w0.copy()
    elif wrist_mode == 'translate_only':
        cur_w[:3, :3] = w0[:3, :3].copy()
    if locked_q_cols:
        cur_q[locked_q_cols] = q0[locked_q_cols]

    if n_act_q and len(safe_limits):
        cur_q[active_q_arr] = np.clip(
            cur_q[active_q_arr],
            safe_limits[active_q_arr, 0],
            safe_limits[active_q_arr, 1],
        )
        q0_clipped_act = np.clip(
            q0[active_q_arr],
            safe_limits[active_q_arr, 0],
            safe_limits[active_q_arr, 1],
        )
    else:
        q0_clipped_act = np.zeros(0, dtype=np.float64)

    prev_w = None if prev_wrist is None else np.asarray(prev_wrist, dtype=np.float64)
    prev_q_act = None
    if prev_q is not None and n_act_q:
        pq = np.asarray(prev_q, dtype=np.float64)[active_q_arr]
        if len(safe_limits):
            pq = np.clip(pq, safe_limits[active_q_arr, 0], safe_limits[active_q_arr, 1])
        prev_q_act = pq

    jacp = jacp_buf if jacp_buf is not None else np.zeros((3, int(model.nv)), dtype=np.float64)
    jac1 = jac1_buf if jac1_buf is not None else np.zeros((3, int(model.nv)), dtype=np.float64)
    jac2 = jac2_buf if jac2_buf is not None else np.zeros((3, int(model.nv)), dtype=np.float64)
    ft = ft_buf if ft_buf is not None else np.empty(6, dtype=np.float64)

    hand_geom_set = set(hand_geoms)
    avoid_geom_set = {g for _, gl, _ in avoid_geom_groups for g in gl}
    static_geom_set = set(static_geoms)

    target_geom_to_entity: dict[int, set[int]] = {}
    for rt in resolved_targets:
        if rt['weight'] <= 0.0:
            continue
        ent_gset = rt['entity_geom_set']
        for g in rt['region_geom_ids']:
            target_geom_to_entity.setdefault(int(g), set()).update(ent_gset)

    # Same weights as library.hand_ik_solver.solve_hand_frame_lm
    w_target = 1.0
    w_surface = 3.0
    w_cross = 12.0
    w_static = 15.0
    w_static_deep = 40.0
    w_avoid = 15.0
    w_avoid_deep = 40.0
    w_self = 12.0
    w_pen_shallow = 12.0
    w_pen_deep = 28.0
    w_rubbing_deep = max(w_self, w_pen_shallow * 3.0)
    rubbing_shallow_limit = min(0.002, float(adj_limit))
    deep_pen_thresh = 0.004

    active_gaps = [rt['spec_gap'] for rt in resolved_targets if rt['weight'] > 0.0]
    min_spec_gap = min([float(target_gap_m), *active_gaps]) if active_gaps else float(target_gap_m)
    target_shallow_limit = max(0.0015, abs(min(min_spec_gap, 0.0)) + 0.0005)

    reg_scale = max(0.0, float(reg_ref))
    prev_scale = max(0.0, float(reg_prev))
    if wrist_mode == 'full':
        base_reg = np.concatenate(([0.12, 0.12, 0.12, 0.08, 0.08, 0.08], np.full(n_act_q, 0.04)))
        base_cont = np.concatenate(([0.22, 0.22, 0.22, 0.14, 0.14, 0.14], np.full(n_act_q, 0.08)))
        lm_diag = np.concatenate(([1.0, 1.0, 1.0, 0.15, 0.15, 0.15], np.full(n_act_q, 0.05))) ** 2
    elif wrist_mode == 'translate_only':
        base_reg = np.concatenate(([0.12, 0.12, 0.12], np.full(n_act_q, 0.04)))
        base_cont = np.concatenate(([0.22, 0.22, 0.22], np.full(n_act_q, 0.08)))
        lm_diag = np.concatenate(([1.0, 1.0, 1.0], np.full(n_act_q, 0.05))) ** 2
    else:
        base_reg = np.full(n_act_q, 0.04, dtype=np.float64)
        base_cont = np.full(n_act_q, 0.08, dtype=np.float64)
        lm_diag = np.full(n_act_q, 0.05, dtype=np.float64) ** 2

    reg_diag = reg_scale * base_reg
    cont_diag = prev_scale * base_cont
    active_q_adrs = q_adrs[active_q_arr] if n_act_q else np.zeros(0, dtype=int)
    active_safe_limits = safe_limits[active_q_arr] if (n_act_q and len(safe_limits)) else np.zeros((0, 2), dtype=np.float64)

    def _apply_pose(w_mat: np.ndarray, q_vec: np.ndarray) -> None:
        if pose_callback is not None:
            pose_callback(w_mat, q_vec)
        else:
            data.qpos[free_qpos_adr:free_qpos_adr + 3] = w_mat[:3, 3]
            data.qpos[free_qpos_adr + 3:free_qpos_adr + 7] = pose_quaternion(w_mat, native=True)
            if len(q_adrs):
                data.qpos[q_adrs] = q_vec
            mujoco.mj_fwdPosition(model, data)

    def _eval_system(need_jac: bool, collect_diag: bool = False):
        _apply_pose(cur_w, cur_q)
        rows_J: list[np.ndarray] = []
        rows_r: list[np.ndarray] = []
        wrong_side_geoms: set[int] = set()

        per_region_gap_mm: dict[str, float | None] = {}
        per_region_target_gap_mm: dict[str, float] = {}
        per_region_gap_err_mm: dict[str, float | None] = {}
        per_region_target_err_mm: dict[str, float | None] = {}
        per_region_wrong_side: dict[str, bool] = {}

        min_static_m = np.inf
        min_avoid_m = np.inf
        min_self_m = np.inf
        max_obj_pen_m = 0.0
        max_static_pen_m = 0.0
        max_avoid_pen_m = 0.0
        max_self_pen_m = 0.0

        # 1. Target pad alignment + surface seating.
        for rt in resolved_targets:
            region = rt['region']
            pads = rt['pads']
            point_world = rt['point_world']
            box_world_pts = rt['box_world_pts']
            n_target = rt['normal_world']
            spec_gap = rt['spec_gap']
            spec_w = rt['weight']
            ent_geoms = rt['entity_geoms']
            obj_t = rt['entity_origin']

            pad_center = data.geom_xpos[pads].mean(axis=0)
            surf_dist, surf_normal, pt_pad, pg = pad_entity_witness(
                model, data, pads, ent_geoms, cutoff_m=2.0
            )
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
            if collect_diag:
                per_region_target_gap_mm[region] = round(float(spec_gap) * 1000.0, 3)
                if np.isfinite(surf_dist):
                    per_region_gap_mm[region] = round(float(surf_dist) * 1000.0, 3)
                    if spec_w > 0.0:
                        per_region_gap_err_mm[region] = round(abs(float(surf_dist) - float(spec_gap)) * 1000.0, 3)
                else:
                    per_region_gap_mm[region] = None
                    if spec_w > 0.0:
                        per_region_gap_err_mm[region] = None
                if has_explicit_goal and spec_w > 0.0:
                    ref_pt = pt_pad if (pt_pad is not None and bool(np.isfinite(pt_pad).all())) else pad_center
                    per_region_target_err_mm[region] = round(float(np.linalg.norm(ref_pt - goal)) * 1000.0, 3)
                if spec_w > 0.0:
                    per_region_wrong_side[region] = wrong_side

            if spec_w <= 0.0:
                continue

            wt_eff = w_target * spec_w
            ws_eff = w_surface * spec_w
            wc_eff = w_cross * spec_w
            surf_cutoff = max(0.12, abs(float(spec_gap)) + 0.05)

            if wrong_side:
                wrong_side_geoms.update(rt['region_geom_ids'])
                cross_goal = goal + 0.008 * n_target
                rows_r.append(wc_eff * (cross_goal - pad_center))
                if need_jac and n_dof > 0:
                    J_pad = np.zeros((3, n_dof), dtype=np.float64)
                    for g in pads:
                        jacp.fill(0.0)
                        mujoco.mj_jacGeom(model, data, jacp, None, int(g))
                        J_pad += jacp[:, active_dof_indices]
                    rows_J.append(wc_eff * (J_pad / len(pads)))
            elif surf_normal is not None and pg is not None and surf_dist <= surf_cutoff:
                P_tan = np.eye(3, dtype=np.float64) - np.outer(surf_normal, surf_normal)
                if has_explicit_goal:
                    rows_r.append(wt_eff * (P_tan @ (goal - pad_center)))
                rows_r.append(np.array([ws_eff * (spec_gap - surf_dist)], dtype=np.float64))
                j_surf = None
                if need_jac and n_dof > 0:
                    if has_explicit_goal:
                        J_pad = np.zeros((3, n_dof), dtype=np.float64)
                        for g in pads:
                            jacp.fill(0.0)
                            mujoco.mj_jacGeom(model, data, jacp, None, int(g))
                            J_pad += jacp[:, active_dof_indices]
                        rows_J.append(wt_eff * (P_tan @ (J_pad / len(pads))))
                    jacp.fill(0.0)
                    mujoco.mj_jac(model, data, jacp, None, pt_pad, int(model.geom_bodyid[pg]))
                    j_surf = surf_normal @ jacp[:, active_dof_indices]
                    rows_J.append((ws_eff * j_surf)[None, :])
                if surf_dist < -deep_pen_thresh:
                    rows_r.append(np.array([w_pen_deep * (-deep_pen_thresh - surf_dist)], dtype=np.float64))
                    if need_jac and n_dof > 0 and j_surf is not None:
                        rows_J.append((w_pen_deep * j_surf)[None, :])
            else:
                approach_goal = (goal + 0.004 * n_target) if n_target is not None else goal
                rows_r.append(wt_eff * (approach_goal - pad_center))
                if need_jac and n_dof > 0:
                    J_pad = np.zeros((3, n_dof), dtype=np.float64)
                    for g in pads:
                        jacp.fill(0.0)
                        mujoco.mj_jacGeom(model, data, jacp, None, int(g))
                        J_pad += jacp[:, active_dof_indices]
                    rows_J.append(wt_eff * (J_pad / len(pads)))

        # 2a. Whole-hand static/worktop clearance barrier.
        if static_geoms:
            internal_clear = (float(worktop_clearance_m) + 0.0005) if worktop_clearance_m > 0.0 else 0.0
            st_cutoff = max(internal_clear + 0.05, 1.0 if collect_diag else 0.06)
            for g in hand_geoms:
                dist, normal, pt_hand = geom_static_witness(model, data, g, static_geoms, cutoff_m=st_cutoff)
                if np.isfinite(dist):
                    if dist < min_static_m:
                        min_static_m = float(dist)
                    if dist < min_avoid_m:
                        min_avoid_m = float(dist)
                    if dist < 0.0 and (-dist) > max_static_pen_m:
                        max_static_pen_m = float(-dist)
                if normal is not None and dist < internal_clear:
                    rows_r.append(np.array([w_static * (internal_clear - dist)], dtype=np.float64))
                    j_static = None
                    if need_jac and n_dof > 0:
                        jacp.fill(0.0)
                        mujoco.mj_jac(model, data, jacp, None, pt_hand, int(model.geom_bodyid[g]))
                        j_static = normal @ jacp[:, active_dof_indices]
                        rows_J.append((w_static * j_static)[None, :])
                    if dist < 0.0:
                        rows_r.append(np.array([w_static_deep * (-dist)], dtype=np.float64))
                        if need_jac and n_dof > 0 and j_static is not None:
                            rows_J.append((w_static_deep * j_static)[None, :])

        # 2b. General explicit avoid_entities clearance barrier.
        for _av_name, av_geoms, av_clear_req in avoid_geom_groups:
            if not av_geoms:
                continue
            av_internal = (float(av_clear_req) + 0.0005) if av_clear_req > 0.0 else 0.0
            av_cutoff = max(av_internal + 0.05, 1.0 if collect_diag else 0.06)
            for g in hand_geoms:
                dist, normal, pt_hand = _geom_avoid_witness(model, data, g, av_geoms, cutoff_m=av_cutoff)
                if np.isfinite(dist):
                    if dist < min_avoid_m:
                        min_avoid_m = float(dist)
                    if dist < 0.0 and (-dist) > max_avoid_pen_m:
                        max_avoid_pen_m = float(-dist)
                if normal is not None and dist < av_internal:
                    rows_r.append(np.array([w_avoid * (av_internal - dist)], dtype=np.float64))
                    j_av = None
                    if need_jac and n_dof > 0:
                        jacp.fill(0.0)
                        mujoco.mj_jac(model, data, jacp, None, pt_hand, int(model.geom_bodyid[g]))
                        j_av = normal @ jacp[:, active_dof_indices]
                        rows_J.append((w_avoid * j_av)[None, :])
                    if dist < 0.0:
                        rows_r.append(np.array([w_avoid_deep * (-dist)], dtype=np.float64))
                        if need_jac and n_dof > 0 and j_av is not None:
                            rows_J.append((w_avoid_deep * j_av)[None, :])

        # 3. Proactive non-adjacent hand self-collision separation (2 mm band).
        self_min_clear = 0.002
        for ga, gb, ba, bb, r_sum in non_adj_pairs:
            diff_c = data.geom_xpos[gb] - data.geom_xpos[ga]
            if float(np.dot(diff_c, diff_c)) > (r_sum + 0.004) ** 2:
                continue
            d_pair = ordered_geom_distance(model, data, ga, gb, 0.004, ft)
            if np.isfinite(d_pair):
                if d_pair < min_self_m:
                    min_self_m = float(d_pair)
                if d_pair < 0.0 and (-d_pair) > max_self_pen_m:
                    max_self_pen_m = float(-d_pair)
            if d_pair >= self_min_clear:
                continue
            rows_r.append(np.array([w_self * (self_min_clear - d_pair)], dtype=np.float64))
            if need_jac and n_dof > 0:
                vec = ft[3:6] - ft[:3]
                vn = float(np.linalg.norm(vec))
                if vn > 1e-8:
                    n_ab = (vec / vn) if d_pair >= 0.0 else (-vec / vn)
                else:
                    cn = float(np.linalg.norm(diff_c))
                    n_ab = (diff_c / cn) if cn > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                jac1.fill(0.0)
                jac2.fill(0.0)
                mujoco.mj_jac(model, data, jac1, None, ft[:3], ba)
                mujoco.mj_jac(model, data, jac2, None, ft[3:6], bb)
                rows_J.append(
                    (w_self * (n_ab @ (jac2[:, active_dof_indices] - jac1[:, active_dof_indices])))[None, :]
                )

        # 4. Active contact penetration barriers (rubbing + target/other objects).
        for contact in data.contact[:data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            dist = float(contact.dist)
            if dist >= 0.0:
                continue
            in1, in2 = g1 in hand_geom_set, g2 in hand_geom_set
            if in1 and in2:
                bpair = tuple(sorted((int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2]))))
                if bpair in rubbing_set and dist < -rubbing_shallow_limit:
                    if (-dist) > max_self_pen_m:
                        max_self_pen_m = float(-dist)
                    j_rub = None
                    if need_jac and n_dof > 0:
                        normal = np.asarray(contact.frame[:3], dtype=np.float64)
                        jac1.fill(0.0)
                        jac2.fill(0.0)
                        mujoco.mj_jac(model, data, jac1, None, contact.pos, int(model.geom_bodyid[g1]))
                        mujoco.mj_jac(model, data, jac2, None, contact.pos, int(model.geom_bodyid[g2]))
                        j_rub = normal @ (jac2[:, active_dof_indices] - jac1[:, active_dof_indices])
                    rows_r.append(np.array([w_pen_shallow * (-rubbing_shallow_limit - dist)], dtype=np.float64))
                    if need_jac and n_dof > 0 and j_rub is not None:
                        rows_J.append((w_pen_shallow * j_rub)[None, :])
                    if dist < -float(adj_limit):
                        rows_r.append(np.array([w_rubbing_deep * (-float(adj_limit) - dist)], dtype=np.float64))
                        if need_jac and n_dof > 0 and j_rub is not None:
                            rows_J.append((w_rubbing_deep * j_rub)[None, :])
            elif in1 != in2:
                hg = g1 if in1 else g2
                og = g2 if in1 else g1
                if og in static_geom_set or og in avoid_geom_set:
                    # Already accounted for in steps 2a / 2b.
                    continue
                if og in all_target_geom_set or og in other_free_geoms:
                    if (-dist) > max_obj_pen_m:
                        max_obj_pen_m = float(-dist)
                    is_targeted_pair = og in target_geom_to_entity.get(hg, ())
                    if is_targeted_pair and hg in wrong_side_geoms:
                        continue
                    limit = target_shallow_limit if is_targeted_pair else 0.0005
                    if dist < -limit:
                        normal = np.asarray(contact.frame[:3], dtype=np.float64)
                        push = -normal if hg == g1 else normal
                        rows_r.append(np.array([w_pen_shallow * (-limit - dist)], dtype=np.float64))
                        j_push = None
                        if need_jac and n_dof > 0:
                            jacp.fill(0.0)
                            mujoco.mj_jac(model, data, jacp, None, contact.pos, int(model.geom_bodyid[hg]))
                            j_push = push @ jacp[:, active_dof_indices]
                            rows_J.append((w_pen_shallow * j_push)[None, :])
                        if dist < -deep_pen_thresh:
                            rows_r.append(np.array([w_pen_deep * (-deep_pen_thresh - dist)], dtype=np.float64))
                            if need_jac and n_dof > 0 and j_push is not None:
                                rows_J.append((w_pen_deep * j_push)[None, :])

        # 5. Masked regularization toward base track + temporal continuity anchor.
        if n_dof > 0:
            dq_curr = cur_q[active_q_arr] - q0_clipped_act if n_act_q else np.zeros(0, dtype=np.float64)
            if wrist_mode == 'full':
                dt_curr = cur_w[:3, 3] - w0[:3, 3]
                dr_curr = Rotation.from_matrix(w0[:3, :3].T @ cur_w[:3, :3]).as_rotvec()
                delta_curr = np.concatenate((dt_curr, dr_curr, dq_curr))
            elif wrist_mode == 'translate_only':
                dt_curr = cur_w[:3, 3] - w0[:3, 3]
                delta_curr = np.concatenate((dt_curr, dq_curr))
            else:
                delta_curr = dq_curr

            if reg_scale > 0.0:
                rows_r.append(-reg_diag * delta_curr)
                if need_jac:
                    rows_J.append(np.diag(reg_diag))

            if prev_scale > 0.0 and (prev_w is not None or prev_q_act is not None):
                dq_prev = (
                    (cur_q[active_q_arr] - prev_q_act)
                    if (n_act_q and prev_q_act is not None)
                    else np.zeros(n_act_q, dtype=np.float64)
                )
                if wrist_mode == 'full' and prev_w is not None:
                    dt_prev = cur_w[:3, 3] - prev_w[:3, 3]
                    dr_prev = Rotation.from_matrix(prev_w[:3, :3].T @ cur_w[:3, :3]).as_rotvec()
                    delta_prev = np.concatenate((dt_prev, dr_prev, dq_prev))
                elif wrist_mode == 'translate_only' and prev_w is not None:
                    dt_prev = cur_w[:3, 3] - prev_w[:3, 3]
                    delta_prev = np.concatenate((dt_prev, dq_prev))
                else:
                    delta_prev = dq_prev
                if len(delta_prev) == n_dof:
                    rows_r.append(-cont_diag * delta_prev)
                    if need_jac:
                        rows_J.append(np.diag(cont_diag))

        diag = None
        if collect_diag:
            max_pen_m = max(max_obj_pen_m, max_static_pen_m, max_avoid_pen_m, max_self_pen_m)
            diag = dict(
                per_region_gap_mm=per_region_gap_mm,
                per_region_target_gap_mm=per_region_target_gap_mm,
                per_region_gap_err_mm=per_region_gap_err_mm,
                per_region_target_err_mm=per_region_target_err_mm,
                per_region_wrong_side=per_region_wrong_side,
                min_static_clearance_mm=round(min_static_m * 1000.0, 3) if np.isfinite(min_static_m) else None,
                min_avoid_clearance_mm=round(min_avoid_m * 1000.0, 3) if np.isfinite(min_avoid_m) else None,
                min_self_clearance_mm=round(min_self_m * 1000.0, 3) if np.isfinite(min_self_m) else None,
                max_object_penetration_mm=round(max_obj_pen_m * 1000.0, 3),
                max_static_penetration_mm=round(max_static_pen_m * 1000.0, 3),
                max_avoid_penetration_mm=round(max_avoid_pen_m * 1000.0, 3),
                max_self_penetration_mm=round(max_self_pen_m * 1000.0, 3),
                max_penetration_mm=round(max_pen_m * 1000.0, 3),
            )
        if not rows_r:
            empty_r = np.zeros(0, dtype=np.float64)
            empty_J = np.zeros((0, n_dof), dtype=np.float64) if need_jac else None
            return empty_J, empty_r, diag
        if need_jac:
            return np.vstack(rows_J), np.concatenate(rows_r), diag
        return None, np.concatenate(rows_r), diag

    lam = 1e-2
    initial_cost = None
    final_cost = 0.0
    iters_done = 0
    stop_reason = 'zero_dof' if n_dof == 0 else 'max_iters'

    if n_dof > 0 and max_iters > 0:
        for it_i in range(int(max_iters)):
            J, r, _ = _eval_system(need_jac=True)
            cost = 0.5 * float(np.dot(r, r))
            if initial_cost is None:
                initial_cost = cost
            final_cost = cost
            if len(r) == 0:
                stop_reason = 'empty_residual'
                break
            base_qpos = data.qpos.copy()
            base_w, base_q_it = cur_w.copy(), cur_q.copy()
            jtj = J.T @ J
            jtr = J.T @ r
            accepted = False
            dx_step = np.zeros(n_dof, dtype=np.float64)
            for _ in range(6):
                H = jtj + lam * np.diag(lm_diag) + 1e-6 * np.eye(n_dof)
                dx = np.linalg.solve(H, jtr)
                scale = 1.0
                if wrist_mode == 'full':
                    t_norm = float(np.linalg.norm(dx[:3]))
                    r_norm = float(np.linalg.norm(dx[3:6]))
                    q_max = float(np.max(np.abs(dx[6:]))) if n_act_q > 0 else 0.0
                    if t_norm > 0.025:
                        scale = min(scale, 0.025 / t_norm)
                    if r_norm > 0.15:
                        scale = min(scale, 0.15 / r_norm)
                    if q_max > 0.22:
                        scale = min(scale, 0.22 / q_max)
                elif wrist_mode == 'translate_only':
                    t_norm = float(np.linalg.norm(dx[:3]))
                    q_max = float(np.max(np.abs(dx[3:]))) if n_act_q > 0 else 0.0
                    if t_norm > 0.025:
                        scale = min(scale, 0.025 / t_norm)
                    if q_max > 0.22:
                        scale = min(scale, 0.22 / q_max)
                else:
                    q_max = float(np.max(np.abs(dx))) if n_act_q > 0 else 0.0
                    if q_max > 0.22:
                        scale = min(scale, 0.22 / q_max)

                dx_step = scale * dx
                data.qpos[:] = base_qpos
                w_cand, q_act_cand = integrate_hand_dof_step(
                    model,
                    data,
                    root_body,
                    active_dof_indices,
                    active_q_adrs,
                    active_safe_limits,
                    dx_step,
                )
                if wrist_mode == 'lock':
                    cur_w = base_w.copy()
                elif wrist_mode == 'translate_only':
                    cur_w = base_w.copy()
                    cur_w[:3, 3] = w_cand[:3, 3]
                else:
                    cur_w = w_cand
                cur_q = base_q_it.copy()
                if n_act_q:
                    cur_q[active_q_arr] = q_act_cand
                if locked_q_cols:
                    cur_q[locked_q_cols] = q0[locked_q_cols]

                _, r_new, _ = _eval_system(need_jac=False)
                cost_new = 0.5 * float(np.dot(r_new, r_new))
                if cost_new < cost:
                    accepted = True
                    final_cost = cost_new
                    lam = max(1e-4, lam * 0.5)
                    break
                cur_w = base_w.copy()
                cur_q = base_q_it.copy()
                lam = min(1e3, lam * 4.0)

            iters_done = it_i + 1
            if not accepted:
                stop_reason = 'stalled_no_descent'
                break
            if float(np.linalg.norm(dx_step)) < 1e-5:
                stop_reason = 'step_tol'
                break

    _, r_fin, diag_fin = _eval_system(need_jac=False, collect_diag=True)
    final_cost = 0.5 * float(np.dot(r_fin, r_fin))
    if initial_cost is None:
        initial_cost = final_cost

    out_of_limits = False
    if n_act_q and len(limits):
        out_of_limits = bool(
            np.any(
                (cur_q[active_q_arr] < limits[active_q_arr, 0] - 1e-6)
                | (cur_q[active_q_arr] > limits[active_q_arr, 1] + 1e-6)
            )
        )

    active_targets = [rt for rt in resolved_targets if rt['weight'] > 0.0]
    gap_map = (diag_fin or {}).get('per_region_gap_mm') or {}
    gap_err_map = (diag_fin or {}).get('per_region_gap_err_mm') or {}
    pt_err_map = (diag_fin or {}).get('per_region_target_err_mm') or {}
    ws_map = (diag_fin or {}).get('per_region_wrong_side') or {}

    if active_targets:
        targets_measured = all(gap_map.get(rt['region']) is not None for rt in active_targets)
        measured_gap_errs = [float(v) for v in gap_err_map.values() if v is not None]
        max_target_gap_err_mm = round(max(measured_gap_errs), 3) if measured_gap_errs else None
        measured_pt_errs = [float(v) for v in pt_err_map.values() if v is not None]
        max_target_point_err_mm = round(max(measured_pt_errs), 3) if measured_pt_errs else None
        has_wrong_side = any(bool(v) for v in ws_map.values())
        converged = bool(
            targets_measured
            and not has_wrong_side
            and not out_of_limits
            and max_target_gap_err_mm is not None
            and max_target_gap_err_mm <= 4.0
            and (max_target_point_err_mm is None or max_target_point_err_mm <= 25.0)
        )
    else:
        max_target_gap_err_mm = None
        max_target_point_err_mm = None
        converged = bool(not out_of_limits and (diag_fin or {}).get('max_penetration_mm', 0.0) <= 1.0)

    return dict(
        wrist_pose=cur_w,
        q_command=cur_q,
        converged=converged,
        stop_reason=stop_reason,
        iterations=int(iters_done),
        initial_cost=round(float(initial_cost), 6),
        final_cost=round(float(final_cost), 6),
        residual_norm=round(float(np.linalg.norm(r_fin)), 6),
        max_target_gap_err_mm=max_target_gap_err_mm,
        max_target_point_err_mm=max_target_point_err_mm,
        **(diag_fin or {}),
    )


def solve_hand_window_ik(
    *,
    model,
    base_qpos: np.ndarray,
    entities: list[str],
    entity_bodies_map: dict[str, str],
    hand_models_map: dict[str, dict[str, Any]],
    hand_wrists_map: dict[str, np.ndarray],
    hand_q_map: dict[str, np.ndarray],
    poses_src: dict[str, np.ndarray],
    source_frames: list[int],
    source_times_s: np.ndarray | None,
    rubbing_body_pairs: set[tuple[int, int]] | list | None,
    entity_vertices_map: dict[str, np.ndarray] | None,
    hand: str,
    entity: str,
    frames,
    targets,
    wrist_mode: str = 'full',
    movable_groups: list[str] | None = None,
    avoid_entities: list[str] | None = None,
    worktop_clearance_m: float = 0.004,
    avoid_clearance_m: float = 0.002,
    target_gap_m: float = -0.0008,
    step_stride: int = 2,
    blend_frames: int = 0,
    max_iters: int = 40,
    base_wrists: np.ndarray | None = None,
    base_q: np.ndarray | None = None,
    reg_ref: float = 1.0,
    reg_prev: float = 1.0,
    collision_infill_threshold_m: float = -0.001,
) -> dict[str, Any]:
    """White-box multi-frame hand window IK solver with DOF masking, PCHIP, and collision infill."""
    import mujoco
    from library.collision_pairs import PairFilter, from_model as _pair_filter_meta
    from library.model import body_pose

    # 1. Validate core arguments.
    if hand not in hand_models_map:
        raise KeyError(f'Unknown hand {hand!r}; available: {sorted(hand_models_map)}')
    hm = hand_models_map[hand]
    if int(hm['free_joint_id']) < 0:
        raise RuntimeError(f'Hand {hand!r} lacks free_joint_id binding')
    if wrist_mode not in _VALID_WRIST_MODES:
        raise ValueError(f'wrist_mode must be one of {_VALID_WRIST_MODES}, got {wrist_mode!r}')

    if not math.isfinite(float(worktop_clearance_m)) or float(worktop_clearance_m) < 0.0:
        raise ValueError('worktop_clearance_m must be finite and non-negative')
    if not math.isfinite(float(avoid_clearance_m)) or float(avoid_clearance_m) < 0.0:
        raise ValueError('avoid_clearance_m must be finite and non-negative')
    if not math.isfinite(float(target_gap_m)):
        raise ValueError('target_gap_m must be finite')
    if isinstance(step_stride, bool) or not isinstance(step_stride, (int, np.integer)) or int(step_stride) < 1:
        raise ValueError('step_stride must be an integer >= 1')
    if isinstance(blend_frames, bool) or not isinstance(blend_frames, (int, np.integer)) or int(blend_frames) < 0:
        raise ValueError('blend_frames must be an integer >= 0')
    if isinstance(max_iters, bool) or not isinstance(max_iters, (int, np.integer)) or int(max_iters) < 0:
        raise ValueError('max_iters must be an integer >= 0')
    if not math.isfinite(float(reg_ref)) or float(reg_ref) < 0.0:
        raise ValueError('reg_ref must be finite and non-negative')
    if not math.isfinite(float(reg_prev)) or float(reg_prev) < 0.0:
        raise ValueError('reg_prev must be finite and non-negative')
    if not math.isfinite(float(collision_infill_threshold_m)):
        raise ValueError('collision_infill_threshold_m must be finite')

    # Resolve base full-clip tracks.
    if base_wrists is not None:
        base_wrists_full = np.asarray(base_wrists, dtype=np.float64).copy()
    elif hand in hand_wrists_map:
        base_wrists_full = np.asarray(hand_wrists_map[hand], dtype=np.float64).copy()
    else:
        raise RuntimeError(f'No base wrist trajectory available for hand {hand!r}')

    n_j = len(hm['joint_names'])
    if base_q is not None:
        base_q_full = np.asarray(base_q, dtype=np.float64).copy()
    elif hand in hand_q_map:
        base_q_full = np.asarray(hand_q_map[hand], dtype=np.float64).copy()
    else:
        base_q_full = np.zeros((len(base_wrists_full), n_j), dtype=np.float64)

    n_total = len(base_wrists_full)
    if base_wrists_full.ndim != 3 or base_wrists_full.shape[1:] != (4, 4) or not bool(np.isfinite(base_wrists_full).all()):
        raise ValueError(f'base_wrists must be finite shape (T, 4, 4), got {base_wrists_full.shape}')
    if base_q_full.shape != (n_total, n_j) or not bool(np.isfinite(base_q_full).all()):
        raise ValueError(f'base_q must be finite shape ({n_total}, {n_j}), got {base_q_full.shape}')

    # Resolve frames -> contiguous window indices & optional explicit keyframe nodes.
    src_frames_list = [int(f) for f in source_frames] if source_frames else list(range(n_total))
    window_indices, explicit_local_nodes = _resolve_frames_spec(frames, src_frames_list, n_total)
    n_win = len(window_indices)
    min_idx, max_idx = window_indices[0], window_indices[-1]
    window_frame_ids = [int(src_frames_list[i]) if i < len(src_frames_list) else int(i) for i in window_indices]

    # Resolve targets list.
    if isinstance(targets, dict):
        target_specs = [targets]
    elif isinstance(targets, (list, tuple)):
        target_specs = list(targets)
    else:
        raise TypeError(f'targets must be a dict or list of dicts, got {type(targets).__name__}')
    for ts in target_specs:
        if not isinstance(ts, dict):
            raise TypeError(f'Each target spec must be a dict, got {type(ts).__name__}')

    # Resolve movable joint subset.
    active_q_cols, norm_movable_groups = _resolve_movable_joint_cols(hm, movable_groups)
    active_q_arr = np.asarray(active_q_cols, dtype=int)
    active_q_set = set(active_q_cols)
    locked_q_cols = [c for c in range(n_j) if c not in active_q_set]

    # Resolve anchor entity and all per-spec target entities.
    anchor_bid, anchor_geoms = _resolve_entity_body_and_geoms(mujoco, model, entity, entity_bodies_map)
    if anchor_bid < 0 or not anchor_geoms:
        raise KeyError(f'Unknown entity {entity!r}; available: {sorted(entities)}')

    target_entity_info: dict[str, tuple[int, list[int]]] = {entity: (anchor_bid, anchor_geoms)}
    for ts in target_specs:
        te = str(ts.get('target_entity') or entity)
        if te not in target_entity_info:
            te_bid, te_geoms = _resolve_entity_body_and_geoms(mujoco, model, te, entity_bodies_map)
            if te_bid < 0 or not te_geoms:
                raise KeyError(f'Unknown target_entity {te!r}; available: {sorted(entities)}')
            target_entity_info[te] = (te_bid, te_geoms)

    all_target_geom_set: set[int] = {g for _, gl in target_entity_info.values() for g in gl}
    all_hand_geoms: set[int] = set()
    for _h_info in hand_models_map.values():
        all_hand_geoms.update(int(g) for g in _h_info.get('all_geom_ids', ()))
        _rb = int(_h_info.get('root_body_id', -1))
        if _rb >= 0:
            all_hand_geoms.update(int(g) for g in _body_tree_geoms(model, _rb))

    all_free_geoms: set[int] = set()
    for _b in range(1, int(model.nbody)):
        if (
            int(model.body_jntnum[_b]) > 0
            and int(model.jnt_type[int(model.body_jntadr[_b])]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ):
            all_free_geoms.update(int(g) for g in _body_tree_geoms(model, _b))

    all_scene_static_geoms = [
        int(g)
        for g in range(int(model.ngeom))
        if (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
        and g not in all_hand_geoms
        and g not in all_free_geoms
        and g not in all_target_geom_set
    ]

    # Resolve worktop/static geoms vs explicit avoid_entities.
    static_geoms_list: list[int] = []
    avoid_geom_groups: list[tuple[str, list[int], float]] = []
    if avoid_entities is None:
        # Default: avoid 'worktop' (and static support geoms).
        wt_bid, wt_geoms = _resolve_entity_body_and_geoms(mujoco, model, 'worktop', entity_bodies_map)
        if wt_geoms:
            static_geoms_list = sorted(set(wt_geoms) - all_target_geom_set - all_hand_geoms)
            # Also include any unnamed static floor/support geoms on worldbody.
            extra_static = [g for g in all_scene_static_geoms if g not in set(static_geoms_list)]
            static_geoms_list.extend(extra_static)
        else:
            static_geoms_list = list(all_scene_static_geoms)
    else:
        if isinstance(avoid_entities, str):
            av_list = [avoid_entities]
        elif isinstance(avoid_entities, (list, tuple, set)):
            av_list = [str(x) for x in avoid_entities]
        else:
            raise TypeError(f'avoid_entities must be a list of entity names or None, got {type(avoid_entities).__name__}')
        seen_static: set[int] = set()
        for av_name in av_list:
            av_bid, av_geoms = _resolve_entity_body_and_geoms(mujoco, model, av_name, entity_bodies_map)
            if not av_geoms:
                if av_name == 'worktop' and all_scene_static_geoms:
                    for g in all_scene_static_geoms:
                        if g not in seen_static:
                            seen_static.add(g)
                            static_geoms_list.append(g)
                    continue
                raise KeyError(f'Unknown avoid entity {av_name!r}; available: {sorted(entities)}')
            is_worktop = (av_name.lower() == 'worktop')
            filtered = [g for g in av_geoms if g not in all_hand_geoms and g not in all_target_geom_set]
            if is_worktop:
                for g in filtered:
                    if g not in seen_static:
                        seen_static.add(g)
                        static_geoms_list.append(g)
            else:
                if filtered:
                    avoid_geom_groups.append((av_name, filtered, float(avoid_clearance_m)))

    avoid_all_set = set(static_geoms_list) | {g for _, gl, _ in avoid_geom_groups for g in gl}
    other_free_geoms = (all_free_geoms - all_target_geom_set - all_hand_geoms) - avoid_all_set

    # Precompute hand non-adjacent self-collision candidate pairs ONCE for the whole window.
    hand_geoms_list = [int(g) for g in hm['all_geom_ids']]
    rubbing_set = {
        tuple(sorted((int(a), int(b))))
        for a, b in (rubbing_body_pairs or ())
    }
    _pair_filter = PairFilter(_pair_filter_meta(model, {}))
    non_adj_pairs: list[tuple[int, int, int, int, float]] = []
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

    # Precompute entity free-joint bindings for fast per-frame posing on isolated MjData.
    ent_free_joints: list[tuple[str, int]] = []
    for ent_name, track in (poses_src or {}).items():
        if track is None or len(track) == 0:
            continue
        bname = entity_bodies_map.get(ent_name)
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)) if bname else -1
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ent_name))
        if bid < 0:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{ent_name}'))
        if bid < 0 or int(model.body_jntnum[bid]) <= 0:
            continue
        jid = int(model.body_jntadr[bid])
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            ent_free_joints.append((ent_name, jid))

    other_hand_bindings = []
    for o_side, o_hm in hand_models_map.items():
        if o_side == hand:
            continue
        other_hand_bindings.append((
            o_side,
            int(o_hm['free_joint_id']),
            np.asarray(o_hm['joint_qpos_adrs'], dtype=int),
            hand_wrists_map.get(o_side),
            hand_q_map.get(o_side),
        ))

    q_adrs = np.asarray(hm['joint_qpos_adrs'], dtype=int)
    joint_dof_adrs = [int(a) for a in hm['joint_dof_adrs']]
    free_joint_id = int(hm['free_joint_id'])
    free_dof_adr = int(hm['free_dof_adr'])
    limits = np.asarray(hm['joint_limits'], dtype=np.float64)
    span_lim = np.maximum(limits[:, 1] - limits[:, 0], 0.0) if len(limits) else np.zeros(0, dtype=np.float64)
    safe_margin = np.minimum(1e-6, 0.25 * span_lim)
    safe_limits = (
        np.column_stack((limits[:, 0] + safe_margin, limits[:, 1] - safe_margin))
        if len(limits)
        else limits
    )

    # Isolated MjData copy (zero side effect on live ctx.data).
    d_work = mujoco.MjData(model)
    init_qpos_copy = np.asarray(base_qpos, dtype=np.float64).copy()

    def _pose_scene_at(abs_idx: int, w_hand: np.ndarray, q_hand: np.ndarray) -> None:
        d_work.qpos[:] = init_qpos_copy
        d_work.qvel[:] = 0.0
        for ent_name, jid in ent_free_joints:
            tr = poses_src[ent_name]
            if abs_idx < len(tr):
                _set_free_pose(mujoco, model, d_work, jid, tr[abs_idx])
        for _o_side, o_fj, o_qadrs, o_w, o_q in other_hand_bindings:
            if o_fj >= 0 and o_w is not None and abs_idx < len(o_w):
                _set_free_pose(mujoco, model, d_work, o_fj, o_w[abs_idx])
            if len(o_qadrs) and o_q is not None and abs_idx < len(o_q):
                d_work.qpos[o_qadrs] = o_q[abs_idx]
        _set_free_pose(mujoco, model, d_work, free_joint_id, w_hand)
        if len(q_adrs):
            d_work.qpos[q_adrs] = q_hand
        mujoco.mj_fwdPosition(model, d_work)

    # Precompute anchor and target entity world poses across the window.
    win_wrist_base = base_wrists_full[window_indices].copy()
    win_q_base = base_q_full[window_indices].copy()
    win_wrists = win_wrist_base.copy()
    win_q = win_q_base.copy()

    ent_poses_win: dict[str, np.ndarray] = {
        te: np.empty((n_win, 4, 4), dtype=np.float64)
        for te in target_entity_info
    }
    for local_i, abs_i in enumerate(window_indices):
        _pose_scene_at(abs_i, win_wrist_base[local_i], win_q_base[local_i])
        for te, (te_bid, _) in target_entity_info.items():
            ent_poses_win[te][local_i] = body_pose(d_work, te_bid)
    obj_poses = ent_poses_win[entity]

    # Helper: resolve target specs at a specific local frame index (supporting time-varying values!).
    regions_info = hm['regions']
    verts_map = entity_vertices_map or {}

    def _build_frame_targets(local_i: int) -> list[dict[str, Any]]:
        frame_id = window_frame_ids[local_i]
        frac = 0.0 if n_win <= 1 else float(local_i) / float(n_win - 1)
        out_targets: list[dict[str, Any]] = []
        for spec in target_specs:
            te = str(spec.get('target_entity') or entity)
            _, te_geoms = target_entity_info[te]
            te_pose = ent_poses_win[te][local_i]
            te_R, te_t = te_pose[:3, :3], te_pose[:3, 3]

            raw_w = spec.get('weight', 1.0)
            spec_w = _resolve_time_varying(raw_w, local_i, frame_id, frac, n_win, is_vec3=False, field_name='weight')
            spec_w = 1.0 if spec_w is None else float(spec_w)
            if spec_w < 0.0:
                raise ValueError(f'target weight must be >= 0 at frame {frame_id}, got {spec_w}')

            raw_gap = spec.get('target_gap_m', target_gap_m)
            spec_gap = _resolve_time_varying(
                raw_gap, local_i, frame_id, frac, n_win, is_vec3=False, field_name='target_gap_m'
            )
            spec_gap = float(target_gap_m) if spec_gap is None else float(spec_gap)

            # Resolve optional target normal (world or local).
            raw_nw = spec.get('world_normal') if spec.get('world_normal') is not None else spec.get('target_normal_world')
            raw_nl = spec.get('local_normal') if spec.get('local_normal') is not None else spec.get('target_normal_local')
            normal_world = None
            if raw_nw is not None:
                vec = _resolve_time_varying(raw_nw, local_i, frame_id, frac, n_win, is_vec3=True, field_name='world_normal')
                if vec is not None:
                    vn = float(np.linalg.norm(vec))
                    if vn > 1e-9:
                        normal_world = vec / vn
            elif raw_nl is not None:
                vec = _resolve_time_varying(raw_nl, local_i, frame_id, frac, n_win, is_vec3=True, field_name='local_normal')
                if vec is not None:
                    vn = float(np.linalg.norm(vec))
                    if vn > 1e-9:
                        normal_world = te_R @ (vec / vn)

            # Resolve optional target point / local_box_m.
            raw_pw = spec.get('world_point') if spec.get('world_point') is not None else spec.get('target_point_world_m')
            raw_pl = spec.get('local_point') if spec.get('local_point') is not None else spec.get('target_point_local_m')
            point_world = None
            box_world_pts = None
            if raw_pw is not None:
                point_world = _resolve_time_varying(raw_pw, local_i, frame_id, frac, n_win, is_vec3=True, field_name='world_point')
            elif raw_pl is not None:
                pt_l = _resolve_time_varying(raw_pl, local_i, frame_id, frac, n_win, is_vec3=True, field_name='local_point')
                if pt_l is not None:
                    point_world = te_R @ pt_l + te_t
            elif spec.get('local_box_m') is not None:
                box = np.asarray(spec['local_box_m'], dtype=np.float64)
                verts = verts_map.get(te)
                if verts is None or len(verts) == 0:
                    raise ValueError(f'local_box_m requires surface mesh vertices for entity {te!r}')
                in_box = ((verts >= box[:, 0]) & (verts <= box[:, 1])).all(axis=1)
                if not bool(in_box.any()):
                    raise ValueError(f'No mesh vertices of {te!r} fall inside local_box_m')
                pts_local = verts[in_box]
                if len(pts_local) > 256:
                    pts_local = pts_local[::max(1, len(pts_local) // 256)]
                box_world_pts = pts_local @ te_R.T + te_t

            raw_regions = spec.get('regions')
            if raw_regions is None and spec.get('region') is not None:
                raw_regions = [spec['region']] if isinstance(spec['region'], str) else list(spec['region'])
            elif isinstance(raw_regions, str):
                raw_regions = [raw_regions]
            if not raw_regions:
                raise ValueError("Each target spec must provide a non-empty 'region' or 'regions'")

            pad_only = bool(spec.get('pad_only', True))
            for reg in raw_regions:
                if reg not in regions_info:
                    raise KeyError(f'Unknown hand region {reg!r} for hand {hand!r}; available: {sorted(regions_info)}')
                rinfo = regions_info[reg]
                if pad_only:
                    key = 'primary_geom_ids' if reg == 'palm' else 'pad_geom_ids'
                    pads = rinfo.get(key) or rinfo.get('pad_geom_ids') or rinfo['geom_ids']
                else:
                    pads = rinfo['geom_ids']
                if not pads:
                    raise ValueError(f'Region {hand}.{reg} has no collision geoms')
                out_targets.append({
                    'region': reg,
                    'pads': [int(g) for g in pads],
                    'region_geom_ids': [int(g) for g in rinfo['geom_ids']],
                    'point_world': point_world,
                    'box_world_pts': box_world_pts,
                    'normal_world': normal_world,
                    'spec_gap': spec_gap,
                    'weight': spec_w,
                    'entity_geoms': te_geoms,
                    'entity_geom_set': set(te_geoms),
                    'entity_origin': te_t,
                })
        return out_targets

    # Reusable Jacobian & distance buffers.
    jacp_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    jac1_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    jac2_buf = np.zeros((3, int(model.nv)), dtype=np.float64)
    ft_buf = np.empty(6, dtype=np.float64)

    def _solve_one_node(
        local_i: int,
        *,
        init_w: np.ndarray,
        init_q_vec: np.ndarray,
        prev_w: np.ndarray | None,
        prev_q_vec: np.ndarray | None,
        iters: int,
    ) -> dict[str, Any]:
        abs_i = window_indices[local_i]
        frame_targets = _build_frame_targets(local_i)
        res = _solve_hand_frame_masked(
            model,
            d_work,
            free_joint_id=free_joint_id,
            q_adrs=q_adrs,
            free_dof_adr=free_dof_adr,
            joint_dof_adrs=joint_dof_adrs,
            active_q_cols=active_q_cols,
            limits=limits,
            wrist_mode=wrist_mode,
            init_wrist=init_w,
            init_q=init_q_vec,
            resolved_targets=frame_targets,
            all_target_geom_set=all_target_geom_set,
            static_geoms=static_geoms_list,
            avoid_geom_groups=avoid_geom_groups,
            other_free_geoms=other_free_geoms,
            hand_geoms=hand_geoms_list,
            rubbing_set=rubbing_set,
            non_adj_pairs=non_adj_pairs,
            worktop_clearance_m=float(worktop_clearance_m),
            target_gap_m=float(target_gap_m),
            max_iters=int(iters),
            ref_wrist=win_wrist_base[local_i],
            ref_q=win_q_base[local_i],
            prev_wrist=prev_w,
            prev_q=prev_q_vec,
            reg_ref=float(reg_ref),
            reg_prev=float(reg_prev),
            pose_callback=lambda w_m, q_v, _abs=abs_i: _pose_scene_at(_abs, w_m, q_v),
            jacp_buf=jacp_buf,
            jac1_buf=jac1_buf,
            jac2_buf=jac2_buf,
            ft_buf=ft_buf,
        )
        return res

    def _eval_one_frame(local_i: int) -> dict[str, Any]:
        """Zero-iteration exact diagnostic evaluation of current (win_wrists[local_i], win_q[local_i])."""
        return _solve_one_node(
            local_i,
            init_w=win_wrists[local_i],
            init_q_vec=win_q[local_i],
            prev_w=None,
            prev_q_vec=None,
            iters=0,
        )

    def _carry_from(prev_node: int, target_node: int) -> tuple[np.ndarray, np.ndarray]:
        if wrist_mode == 'full':
            T_rel = np.linalg.solve(obj_poses[prev_node], win_wrists[prev_node])
            carried_w = obj_poses[target_node] @ T_rel
        elif wrist_mode == 'translate_only':
            p_rel = obj_poses[prev_node, :3, :3].T @ (win_wrists[prev_node, :3, 3] - obj_poses[prev_node, :3, 3])
            carried_w = win_wrist_base[target_node].copy()
            carried_w[:3, 3] = obj_poses[target_node, :3, :3] @ p_rel + obj_poses[target_node, :3, 3]
        else:
            carried_w = win_wrist_base[target_node].copy()

        carried_q = win_q_base[target_node].copy()
        if len(active_q_arr):
            q_step = win_q[prev_node, active_q_arr] + (
                win_q_base[target_node, active_q_arr] - win_q_base[prev_node, active_q_arr]
            )
            if len(safe_limits):
                q_step = np.clip(q_step, safe_limits[active_q_arr, 0], safe_limits[active_q_arr, 1])
            carried_q[active_q_arr] = q_step
        return carried_w, carried_q

    # 2. Choose initial keyframe nodes and solve sequentially with object-local warm start.
    if explicit_local_nodes is not None:
        solved_nodes = sorted(set([0, *explicit_local_nodes, n_win - 1]))
    else:
        solved_nodes = sorted(set([*range(0, n_win, int(step_stride)), n_win - 1]))

    solved_results: dict[int, dict[str, Any]] = {}
    prev_node: int | None = None
    for node in solved_nodes:
        if prev_node is not None:
            carried_w, carried_q = _carry_from(prev_node, node)
            init_w, init_q_v = carried_w, carried_q
        else:
            carried_w, carried_q = None, None
            init_w, init_q_v = win_wrist_base[node].copy(), win_q_base[node].copy()
        res = _solve_one_node(
            node,
            init_w=init_w,
            init_q_vec=init_q_v,
            prev_w=carried_w,
            prev_q_vec=carried_q,
            iters=int(max_iters),
        )
        win_wrists[node] = res['wrist_pose']
        win_q[node] = res['q_command']
        solved_results[node] = res
        prev_node = node

    # 3. Object-local SE(3) & active-joint PCHIP interpolation (respecting wrist_mode & movable_groups!).
    if source_times_s is not None and len(source_times_s) >= n_total:
        t_cand = np.asarray(source_times_s, dtype=np.float64)[window_indices]
        if len(t_cand) == n_win and bool(np.isfinite(t_cand).all()) and (n_win <= 1 or bool(np.all(np.diff(t_cand) > 0.0))):
            t_all = t_cand
        else:
            t_all = np.arange(n_win, dtype=np.float64)
    else:
        t_all = np.arange(n_win, dtype=np.float64)

    def _interpolate_from_nodes(nodes: list[int]) -> None:
        if len(nodes) >= n_win or len(nodes) < 2:
            return
        nodes_set = set(nodes)
        t_nodes = t_all[nodes]

        if wrist_mode == 'full':
            rel_nodes = np.array([np.linalg.solve(obj_poses[k], win_wrists[k]) for k in nodes], dtype=np.float64)
            p_rel_nodes = rel_nodes[:, :3, 3]
            R_rel_0 = rel_nodes[0, :3, :3]
            r_rel_nodes = np.empty((len(nodes), 3), dtype=np.float64)
            r_rel_nodes[0] = 0.0
            for idx_n in range(1, len(nodes)):
                rv = Rotation.from_matrix(rel_nodes[idx_n, :3, :3] @ R_rel_0.T).as_rotvec()
                prev_rv = r_rel_nodes[idx_n - 1]
                ang = float(np.linalg.norm(rv))
                if ang > 1e-9:
                    alt = rv * ((ang - 2.0 * np.pi) / ang)
                    if float(np.linalg.norm(alt - prev_rv)) < float(np.linalg.norm(rv - prev_rv)):
                        rv = alt
                r_rel_nodes[idx_n] = rv
            p_rel_all = PchipInterpolator(t_nodes, p_rel_nodes)(t_all)
            r_rel_all = PchipInterpolator(t_nodes, r_rel_nodes)(t_all)
            R_rel_all = Rotation.from_rotvec(r_rel_all).as_matrix() @ R_rel_0
            for local_i in range(n_win):
                if local_i in nodes_set:
                    continue
                T_rel = np.eye(4, dtype=np.float64)
                T_rel[:3, :3] = R_rel_all[local_i]
                T_rel[:3, 3] = p_rel_all[local_i]
                win_wrists[local_i] = obj_poses[local_i] @ T_rel
        elif wrist_mode == 'translate_only':
            p_rel_nodes = np.array(
                [obj_poses[k, :3, :3].T @ (win_wrists[k, :3, 3] - obj_poses[k, :3, 3]) for k in nodes],
                dtype=np.float64,
            )
            p_rel_all = PchipInterpolator(t_nodes, p_rel_nodes)(t_all)
            for local_i in range(n_win):
                if local_i in nodes_set:
                    continue
                win_wrists[local_i, :3, :3] = win_wrist_base[local_i, :3, :3].copy()
                win_wrists[local_i, :3, 3] = obj_poses[local_i, :3, :3] @ p_rel_all[local_i] + obj_poses[local_i, :3, 3]
        else:
            # 'lock': never touch wrist poses
            for local_i in range(n_win):
                if local_i not in nodes_set:
                    win_wrists[local_i] = win_wrist_base[local_i].copy()

        if len(active_q_arr):
            q_act_all = PchipInterpolator(t_nodes, win_q[nodes][:, active_q_arr])(t_all)
            if len(safe_limits):
                q_act_all = np.clip(q_act_all, safe_limits[active_q_arr, 0], safe_limits[active_q_arr, 1])
            for local_i in range(n_win):
                if local_i in nodes_set:
                    continue
                win_q[local_i, active_q_arr] = q_act_all[local_i]
        if locked_q_cols:
            win_q[:, locked_q_cols] = win_q_base[:, locked_q_cols]

    _interpolate_from_nodes(solved_nodes)

    # 4. Automatic infill for interpolated frames with collision penetration or residual spike.
    infilled_nodes: list[int] = []
    solved_set = set(solved_nodes)
    pen_limit_mm = max(0.0, -float(collision_infill_threshold_m) * 1000.0)
    max_infill_rounds = min(n_win - len(solved_set), max(12, n_win // 2 + 2))

    if len(solved_set) < n_win:
        for _ in range(max_infill_rounds):
            worst_idx = None
            worst_score = 0.0
            for local_i in range(n_win):
                if local_i in solved_set:
                    continue
                ev = _eval_one_frame(local_i)
                # Penetration violation beyond collision_infill_threshold_m.
                non_target_pen_mm = max(
                    float(ev.get('max_static_penetration_mm') or 0.0),
                    float(ev.get('max_avoid_penetration_mm') or 0.0),
                    float(ev.get('max_self_penetration_mm') or 0.0),
                )
                # For object penetration, allow intentional target_gap_m seating plus 1.0 mm tolerance.
                obj_pen_mm = float(ev.get('max_object_penetration_mm') or 0.0)
                obj_thresh_mm = max(pen_limit_mm, abs(min(float(target_gap_m), 0.0)) * 1000.0 + 1.0)
                pen_excess = max(
                    0.0,
                    non_target_pen_mm - pen_limit_mm,
                    obj_pen_mm - obj_thresh_mm,
                )
                # Also catch clear worktop/avoid clearance drops when neighbor nodes had clean margin.
                st_min = ev.get('min_static_clearance_mm')
                st_def = 0.0
                if static_geoms_list and st_min is not None and worktop_clearance_m > 0.0:
                    st_def = max(0.0, (worktop_clearance_m * 1000.0 - 1.0) - float(st_min))
                av_min = ev.get('min_avoid_clearance_mm')
                av_def = 0.0
                if avoid_geom_groups and av_min is not None and avoid_clearance_m > 0.0:
                    av_def = max(0.0, (avoid_clearance_m * 1000.0 - 1.0) - float(av_min))

                # Residual spike relative to nearest solved bracket.
                left_n = max((k for k in solved_nodes if k < local_i), default=solved_nodes[0])
                right_n = min((k for k in solved_nodes if k > local_i), default=solved_nodes[-1])
                nbr_res = max(
                    float(solved_results[left_n]['residual_norm']),
                    float(solved_results[right_n]['residual_norm']),
                )
                res_spike = max(0.0, float(ev['residual_norm']) - max(nbr_res * 1.75 + 0.02, 0.05))

                score = max(pen_excess * 10.0, st_def * 5.0, av_def * 5.0, res_spike * 2.0)
                if score > worst_score:
                    worst_score = score
                    worst_idx = local_i

            if worst_idx is None or worst_score <= 1e-4:
                break

            left_n = max((k for k in solved_nodes if k < worst_idx), default=None)
            carried_w, carried_q = _carry_from(left_n, worst_idx) if left_n is not None else (None, None)
            res_inf = _solve_one_node(
                worst_idx,
                init_w=win_wrists[worst_idx].copy(),
                init_q_vec=win_q[worst_idx].copy(),
                prev_w=carried_w,
                prev_q_vec=carried_q,
                iters=int(max_iters),
            )
            win_wrists[worst_idx] = res_inf['wrist_pose']
            win_q[worst_idx] = res_inf['q_command']
            solved_results[worst_idx] = res_inf
            solved_set.add(worst_idx)
            infilled_nodes.append(worst_idx)
            solved_nodes = sorted(solved_set)
            _interpolate_from_nodes(solved_nodes)

    infilled_nodes.sort()

    # 5. Optional in-window C1 cosine edge feathering (strictly inside [start_frame, end_frame]).
    bf = int(blend_frames)
    if bf > 0 and n_win >= 2:
        for local_i in range(n_win):
            d_lo = local_i
            d_hi = (n_win - 1) - local_i
            w_lo = 0.5 * (1.0 - math.cos(math.pi * d_lo / float(bf))) if d_lo < bf else 1.0
            w_hi = 0.5 * (1.0 - math.cos(math.pi * d_hi / float(bf))) if d_hi < bf else 1.0
            alpha = w_lo * w_hi
            if alpha >= 1.0 - 1e-12:
                continue
            if wrist_mode == 'full':
                dp = win_wrists[local_i, :3, 3] - win_wrist_base[local_i, :3, 3]
                dr = Rotation.from_matrix(
                    win_wrists[local_i, :3, :3] @ win_wrist_base[local_i, :3, :3].T
                ).as_rotvec()
                win_wrists[local_i, :3, 3] = win_wrist_base[local_i, :3, 3] + alpha * dp
                win_wrists[local_i, :3, :3] = (
                    Rotation.from_rotvec(alpha * dr).as_matrix() @ win_wrist_base[local_i, :3, :3]
                )
            elif wrist_mode == 'translate_only':
                dp = win_wrists[local_i, :3, 3] - win_wrist_base[local_i, :3, 3]
                win_wrists[local_i, :3, 3] = win_wrist_base[local_i, :3, 3] + alpha * dp
                win_wrists[local_i, :3, :3] = win_wrist_base[local_i, :3, :3].copy()
            else:
                win_wrists[local_i] = win_wrist_base[local_i].copy()

            if len(active_q_arr):
                dq = win_q[local_i, active_q_arr] - win_q_base[local_i, active_q_arr]
                win_q[local_i, active_q_arr] = win_q_base[local_i, active_q_arr] + alpha * dq
            if locked_q_cols:
                win_q[local_i, locked_q_cols] = win_q_base[local_i, locked_q_cols]

    # Final belt-and-suspenders enforcement of DOF lock invariants across the entire window.
    if wrist_mode == 'lock':
        win_wrists[:] = win_wrist_base
    elif wrist_mode == 'translate_only':
        win_wrists[:, :3, :3] = win_wrist_base[:, :3, :3]
    if locked_q_cols:
        win_q[:, locked_q_cols] = win_q_base[:, locked_q_cols]

    # 6. Splice strictly into [min_idx..max_idx] and verify byte-exact outside-window isolation.
    out_wrists = base_wrists_full.copy()
    out_q = base_q_full.copy()
    out_wrists[window_indices] = win_wrists
    out_q[window_indices] = win_q

    outside_mask = np.ones(n_total, dtype=bool)
    outside_mask[min_idx:max_idx + 1] = False
    if bool(outside_mask.any()):
        dw_out = float(np.max(np.abs(out_wrists[outside_mask] - base_wrists_full[outside_mask])))
        dq_out = float(np.max(np.abs(out_q[outside_mask] - base_q_full[outside_mask]))) if n_j > 0 else 0.0
        outside_window_max_delta = max(dw_out, dq_out)
    else:
        outside_window_max_delta = 0.0

    # 7. Final post-interpolation / post-feathering diagnostics across every frame in the window.
    infilled_set = set(infilled_nodes)
    all_frame_diags: list[dict[str, Any]] = []
    worst_row: dict[str, Any] | None = None
    worst_key = (-1.0, -1.0)
    max_residual_norm = 0.0

    for local_i in range(n_win):
        ev = _eval_one_frame(local_i)
        fid = window_frame_ids[local_i]
        if local_i in infilled_set:
            kind = 'infilled'
        elif local_i in solved_set:
            kind = 'solved'
        else:
            kind = 'interpolated'
        row = {
            'frame': int(fid),
            'kind': kind,
            'converged': bool(solved_results[local_i]['converged']) if local_i in solved_results else bool(ev['converged']),
            'residual_norm': float(ev['residual_norm']),
            'per_region_gap_mm': dict(ev.get('per_region_gap_mm') or {}),
            'min_static_clearance_mm': ev.get('min_static_clearance_mm'),
            'min_avoid_clearance_mm': ev.get('min_avoid_clearance_mm'),
            'max_penetration_mm': float(ev.get('max_penetration_mm') or 0.0),
        }
        all_frame_diags.append(row)
        max_residual_norm = max(max_residual_norm, row['residual_norm'])
        rkey = (row['residual_norm'], row['max_penetration_mm'])
        if rkey > worst_key:
            worst_key = rkey
            worst_row = {
                'frame': row['frame'],
                'residual_norm': row['residual_norm'],
                'per_region_gap_mm': row['per_region_gap_mm'],
                'min_static_clearance_mm': row['min_static_clearance_mm'],
                'min_avoid_clearance_mm': row['min_avoid_clearance_mm'],
                'max_penetration_mm': row['max_penetration_mm'],
            }

    solved_conv_cnt = sum(1 for k in solved_nodes if bool(solved_results[k]['converged']))
    converged_fraction = round(float(solved_conv_cnt) / float(max(1, len(solved_nodes))), 4)

    # Compact per-frame summary list (all frames for short windows, or sampled + worst + endpoints).
    if len(all_frame_diags) <= 32:
        frame_metrics = all_frame_diags
    else:
        keep_idx = set(np.linspace(0, n_win - 1, 24, dtype=int).tolist())
        keep_idx.update(infilled_nodes)
        if worst_row is not None:
            for li, r in enumerate(all_frame_diags):
                if r['frame'] == worst_row['frame']:
                    keep_idx.add(li)
                    break
        frame_metrics = [all_frame_diags[li] for li in sorted(keep_idx)]

    # Actionable white-box warnings across all window frames.
    warnings: list[str] = []
    unconv_frames = [window_frame_ids[k] for k in solved_nodes if not bool(solved_results[k]['converged'])]
    if unconv_frames:
        warnings.append(
            f'{len(unconv_frames)}/{len(solved_nodes)} solved frame(s) did not satisfy target gap/point tolerance '
            f'(first frames: {unconv_frames[:5]})'
        )
    if all_frame_diags:
        pen_warn_thresh = max(1.0, abs(min(float(target_gap_m), 0.0)) * 1000.0 + 0.5)
        worst_pen_row = max(all_frame_diags, key=lambda r: r['max_penetration_mm'])
        if worst_pen_row['max_penetration_mm'] > pen_warn_thresh:
            warnings.append(
                f"Residual penetration {worst_pen_row['max_penetration_mm']:.2f} mm remains at frame {worst_pen_row['frame']}"
            )
        if static_geoms_list and worktop_clearance_m > 0.0:
            st_rows = [r for r in all_frame_diags if r['min_static_clearance_mm'] is not None]
            if st_rows:
                worst_st_row = min(st_rows, key=lambda r: r['min_static_clearance_mm'])
                if worst_st_row['min_static_clearance_mm'] < worktop_clearance_m * 1000.0 - 0.5:
                    warnings.append(
                        f"Min static/worktop clearance {worst_st_row['min_static_clearance_mm']:.2f} mm < "
                        f"requested {worktop_clearance_m * 1000.0:.2f} mm at frame {worst_st_row['frame']}"
                    )
        if avoid_geom_groups and avoid_clearance_m > 0.0:
            av_rows = [r for r in all_frame_diags if r['min_avoid_clearance_mm'] is not None]
            if av_rows:
                worst_av_row = min(av_rows, key=lambda r: r['min_avoid_clearance_mm'])
                if worst_av_row['min_avoid_clearance_mm'] < avoid_clearance_m * 1000.0 - 0.5:
                    warnings.append(
                        f"Min avoid-entity clearance {worst_av_row['min_avoid_clearance_mm']:.2f} mm < "
                        f"requested {avoid_clearance_m * 1000.0:.2f} mm at frame {worst_av_row['frame']}"
                    )

    return {
        'wrist_poses': out_wrists,
        'q_command': out_q,
        'hand': hand,
        'entity': entity,
        'wrist_mode': wrist_mode,
        'movable_groups': norm_movable_groups,
        'window_frames': window_frame_ids,
        'solved_frames': [window_frame_ids[k] for k in solved_nodes],
        'infilled_frames': [window_frame_ids[k] for k in infilled_nodes],
        'outside_window_max_delta': float(outside_window_max_delta),
        'converged_fraction': float(converged_fraction),
        'max_residual_norm': round(float(max_residual_norm), 6),
        'worst_frame': worst_row,
        'frame_metrics': frame_metrics,
        'warnings': warnings,
    }
