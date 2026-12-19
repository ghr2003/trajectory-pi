"""White-box kinematics, geometry alignment, and all-chain fidelity API (`ctx.kin`).

Strictly white-box and embodiment-agnostic: zero hardcoded digit names, object names,
or action verbs; zero hidden multi-start search loops.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from ._arm_alignment import (
    SceneArmAlignment,
    query_scene_arm_reachability,
    resolve_scene_arm_alignment,
)
from ._kin_comotion import (
    compute_contact_lag,
    resolve_object_reference_track,
    solve_object_contact_comotion,
)
from ._mesh_witness import (
    _point_to_triangles_closest_and_dist,
    is_inconsistent_mesh_witness,
    recover_convex_mesh_pair_witness,
)
from .candidate import UNMEASURED, Candidate, RolloutResult, unfreeze_for_json
from .kinematics_math import (
    mat3_to_quat_wxyz,
    quat_angle_diff_rad,
    quat_normalize_wxyz,
    quat_wxyz_to_mat3,
)

_DLS_DEFAULT_DAMPING = 1e-2  # hardware/arm_hand_kinematics.py:ArmIK.solve
_DLS_DEFAULT_MAX_JOINT_STEP_RAD = 0.25  # hardware/arm_hand_kinematics.py:MAX_JOINT_STEP_RAD
# Sub-micron geometric tie tolerance (m) for blending normals on coplanar/edge hull triangles and box/cylinder rims.
_SURFACE_SDF_TIE_TOL_M = 1e-7
# Physical scene-extent multiplier for mujoco.mj_geomDistance distmax_m so any pair inside model.stat.extent is bounded.
_DEFAULT_DISTMAX_EXTENT_SCALE = 4.0


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def _collect_subtree_bodies(model: mujoco.MjModel, root_bid: int) -> list[int]:
    sel = {int(root_bid)}
    for b in range(int(root_bid) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in sel:
            sel.add(b)
    return sorted(sel)


def _build_joint_to_actuator_map(model: mujoco.MjModel) -> dict[int, int]:
    j2a: dict[int, int] = {}
    trn_joint = int(mujoco.mjtTrn.mjTRN_JOINT)
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) == trn_joint:
            jid = int(model.actuator_trnid[aid, 0])
            if jid >= 0 and jid not in j2a:
                j2a[jid] = aid
    return j2a


def _joint_limits(model: mujoco.MjModel, jid: int, aid: int | None) -> tuple[float, float]:
    lo, hi = -math.inf, math.inf
    if bool(model.jnt_limited[jid]):
        lo = max(lo, float(model.jnt_range[jid, 0]))
        hi = min(hi, float(model.jnt_range[jid, 1]))
    if aid is not None and 0 <= aid < int(model.nu) and bool(model.actuator_ctrllimited[aid]):
        lo = max(lo, float(model.actuator_ctrlrange[aid, 0]))
        hi = min(hi, float(model.actuator_ctrlrange[aid, 1]))
    return (lo, hi)


def discover_active_chains(
    model: mujoco.MjModel,
    model_meta: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Dynamically enumerate all actuated kinematic chains from ``model`` and ``model_meta``."""
    if model is None:
        return []
    meta = model_meta or {}
    j2a = _build_joint_to_actuator_map(model)
    free_type = int(mujoco.mjtJoint.mjJNT_FREE)

    body_children: dict[int, list[int]] = {}
    for b in range(1, int(model.nbody)):
        p = int(model.body_parentid[b])
        body_children.setdefault(p, []).append(b)

    body_joints: dict[int, list[int]] = {}
    for jid in range(int(model.njnt)):
        if int(model.jnt_type[jid]) != free_type:
            bid = int(model.jnt_bodyid[jid])
            body_joints.setdefault(bid, []).append(jid)

    body_col_geoms: dict[int, list[int]] = {}
    body_all_geoms: dict[int, list[int]] = {}
    for gid in range(int(model.ngeom)):
        bid = int(model.geom_bodyid[gid])
        body_all_geoms.setdefault(bid, []).append(gid)
        if int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0:
            body_col_geoms.setdefault(bid, []).append(gid)

    region_tags_by_body: dict[int, list[str]] = {}
    region_geoms_by_body: dict[int, list[int]] = {}
    for reg_spec in (meta.get('regions') or {}).values():
        if not isinstance(reg_spec, Mapping):
            continue
        rbid = reg_spec.get('body_id')
        rtag = reg_spec.get('region')
        if isinstance(rbid, (int, np.integer)) and rtag:
            region_tags_by_body.setdefault(int(rbid), []).append(str(rtag))
            for g in (reg_spec.get('geom_ids') or ()):
                region_geoms_by_body.setdefault(int(rbid), []).append(int(g))

    def _subtree_has_joints(root_b: int, allowed_jids: set[int] | None) -> bool:
        for b in _collect_subtree_bodies(model, root_b):
            for jid in body_joints.get(b, ()):
                if allowed_jids is None or jid in allowed_jids:
                    return True
        return False

    def _branch_roots_from(root_b: int, allowed_jids: set[int] | None) -> list[int]:
        roots: list[int] = []
        for child in body_children.get(root_b, ()):
            if _subtree_has_joints(child, allowed_jids):
                # Walk down unjointed single-child adapter links if they only bridge to branched chains.
                cur = child
                while (
                    not any((allowed_jids is None or j in allowed_jids) for j in body_joints.get(cur, ()))
                    and len([c for c in body_children.get(cur, ()) if _subtree_has_joints(c, allowed_jids)]) > 1
                ):
                    for subc in body_children.get(cur, ()):
                        if _subtree_has_joints(subc, allowed_jids):
                            roots.append(subc)
                    cur = -1
                    break
                if cur >= 0:
                    roots.append(cur)
        return roots

    def _make_chain_record(
        chain_idx: int,
        side: str,
        parent_root_bid: int,
        sub_root_bid: int,
        jids_list: list[int],
        hand_entry: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        sub_bodies = _collect_subtree_bodies(model, sub_root_bid)
        aids_list: list[int] = []
        jnames: list[str] = []
        anames: list[str] = []
        lows: list[float] = []
        highs: list[float] = []

        hand_jid_pos: dict[int, int] = {}
        if isinstance(hand_entry, Mapping) and isinstance(hand_entry.get('joint_ids'), Sequence):
            for pos_i, hj in enumerate(hand_entry['joint_ids']):
                hand_jid_pos[int(hj)] = pos_i

        for jid in jids_list:
            jname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f'j_{jid}')
            jnames.append(jname)
            aid = j2a.get(jid, -1)
            if aid < 0 and jid in hand_jid_pos:
                h_aids = hand_entry.get('actuator_ids') or ()
                p_i = hand_jid_pos[jid]
                if p_i < len(h_aids):
                    aid = int(h_aids[p_i])
            aids_list.append(int(aid))
            if aid >= 0:
                anames.append(str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f'act_{aid}'))
            else:
                anames.append('')
            lo, hi = _joint_limits(model, jid, aid if aid >= 0 else None)
            if jid in hand_jid_pos:
                p_i = hand_jid_pos[jid]
                h_lo = hand_entry.get('lower') or ()
                h_hi = hand_entry.get('upper') or ()
                if p_i < len(h_lo) and math.isfinite(float(h_lo[p_i])):
                    lo = max(lo, float(h_lo[p_i]))
                if p_i < len(h_hi) and math.isfinite(float(h_hi[p_i])):
                    hi = min(hi, float(h_hi[p_i]))
            lows.append(float(lo))
            highs.append(float(hi))

        geoms: list[int] = []
        rtags: list[str] = []
        for b in sub_bodies:
            for g in body_col_geoms.get(b, body_all_geoms.get(b, ())):
                if g not in geoms:
                    geoms.append(int(g))
            for g in region_geoms_by_body.get(b, ()):
                if g not in geoms:
                    geoms.append(int(g))
            for rt in region_tags_by_body.get(b, ()):
                if rt not in rtags:
                    rtags.append(rt)

        # Endpoint body: deepest body in subtree that carries a geom or joint.
        depth_map: dict[int, int] = {sub_root_bid: 0}
        for b in sub_bodies:
            if b == sub_root_bid:
                continue
            pb = int(model.body_parentid[b])
            depth_map[b] = depth_map.get(pb, 0) + 1
        candidates_end = [b for b in sub_bodies if body_col_geoms.get(b) or body_joints.get(b)] or sub_bodies
        endpoint_bid = max(candidates_end, key=lambda b: (depth_map.get(b, 0), b))

        return dict(
            chain_id=f'chain_{chain_idx}',
            chain_idx=int(chain_idx),
            side=str(side),
            root_body_id=int(parent_root_bid),
            root_body_name=str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_root_bid) or f'body_{parent_root_bid}'),
            branch_body_id=int(sub_root_bid),
            endpoint_body_id=int(endpoint_bid),
            endpoint_body_name=str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, endpoint_bid) or f'body_{endpoint_bid}'),
            body_ids=tuple(int(b) for b in sub_bodies),
            joint_ids=tuple(int(j) for j in jids_list),
            joint_names=tuple(jnames),
            actuator_ids=tuple(int(a) for a in aids_list),
            actuator_names=tuple(anames),
            lower=tuple(lows),
            upper=tuple(highs),
            geom_ids=tuple(int(g) for g in geoms),
            region_tags=tuple(rtags),
        )

    chains: list[dict[str, Any]] = []
    hands_meta = meta.get('hands')
    if isinstance(hands_meta, Sequence) and hands_meta and isinstance(hands_meta[0], Mapping):
        for h_entry in hands_meta:
            side = str(h_entry.get('side') or 'default')
            palm_bid = int(h_entry.get('body_id', 0))
            hand_jids_list = [int(j) for j in (h_entry.get('joint_ids') or ())]
            allowed = set(hand_jids_list) if hand_jids_list else None
            branch_roots = _branch_roots_from(palm_bid, allowed)
            used_jids: set[int] = set()
            for br in branch_roots:
                sub_b = _collect_subtree_bodies(model, br)
                sub_jids: list[int] = []
                for b in sub_b:
                    for jid in body_joints.get(b, ()):
                        if allowed is None or jid in allowed:
                            if jid not in used_jids:
                                sub_jids.append(jid)
                                used_jids.add(jid)
                if sub_jids:
                    chains.append(_make_chain_record(len(chains), side, palm_bid, br, sub_jids, h_entry))
            rem_jids = [j for j in hand_jids_list if j not in used_jids]
            if rem_jids:
                first_b = int(model.jnt_bodyid[rem_jids[0]])
                chains.append(_make_chain_record(len(chains), side, palm_bid, first_b, rem_jids, h_entry))
        return chains

    # Generic fallback for arbitrary MJCF without binding metadata
    for b in body_children.get(0, ()):
        if int(model.body_mocapid[b]) >= 0:
            sub_roots = _branch_roots_from(b, None)
            if sub_roots:
                for sr in sub_roots:
                    sub_b = _collect_subtree_bodies(model, sr)
                    sub_jids = [j for sb in sub_b for j in body_joints.get(sb, ())]
                    if sub_jids:
                        chains.append(_make_chain_record(len(chains), 'default', b, sr, sub_jids))
                continue
        if _subtree_has_joints(b, None):
            sub_b = _collect_subtree_bodies(model, b)
            sub_jids = [j for sb in sub_b for j in body_joints.get(sb, ())]
            if sub_jids:
                chains.append(_make_chain_record(len(chains), 'default', 0, b, sub_jids))
    return chains


def _resolve_body_or_geom(
    model: mujoco.MjModel,
    item: Any,
    model_meta: Mapping[str, Any] | None = None,
) -> tuple[int, int | None]:
    """Return ``(body_id, optional_geom_id)`` from body/geom id, name, entity ID, or dict descriptor."""
    if isinstance(item, Mapping):
        if item.get('geom_id') is not None:
            gid = int(item['geom_id'])
            if not (0 <= gid < int(model.ngeom)):
                raise ValueError(f'geom_id out of bounds: {gid}')
            return int(model.geom_bodyid[gid]), gid
        if item.get('body_id') is not None:
            bid = int(item['body_id'])
            if not (0 <= bid < int(model.nbody)):
                raise ValueError(f'body_id out of bounds: {bid}')
            return bid, None
        if item.get('endpoint_body_id') is not None:
            bid = int(item['endpoint_body_id'])
            if not (0 <= bid < int(model.nbody)):
                raise ValueError(f'endpoint_body_id out of bounds: {bid}')
            return bid, None
        if item.get('geom') is not None:
            gval = item['geom']
            if isinstance(gval, (int, np.integer)) and not isinstance(gval, bool):
                gid = int(gval)
                if not (0 <= gid < int(model.ngeom)):
                    raise ValueError(f'geom_id out of bounds: {gid}')
                return int(model.geom_bodyid[gid]), gid
            gs = str(gval).strip()
            gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gs))
            if gid >= 0:
                return int(model.geom_bodyid[gid]), gid
            if gs.isdigit():
                gid = int(gs)
                if not (0 <= gid < int(model.ngeom)):
                    raise ValueError(f'geom_id out of bounds: {gid}')
                return int(model.geom_bodyid[gid]), gid
            raise KeyError(f'Unknown MuJoCo geom: {gval!r}')
        for key in ('body', 'endpoint_body_name', 'link_name', 'id'):
            if item.get(key) is not None:
                val = item[key]
                if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                    return _resolve_body_or_geom(model, int(val), model_meta=model_meta)
                return _resolve_body_or_geom(model, str(val), model_meta=model_meta)
        raise ValueError(f'Unsupported link/object descriptor: {item!r}')
    if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
        bid = int(item)
        if not (0 <= bid < int(model.nbody)):
            raise ValueError(f'body_id out of bounds: {bid}')
        return bid, None
    s = str(item)
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, s))
    if bid >= 0:
        return bid, None
    gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, s))
    if gid >= 0:
        return int(model.geom_bodyid[gid]), gid

    raw_key = s.removeprefix('object:').removeprefix('hand:').strip()
    if raw_key and raw_key != s:
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, raw_key))
        if bid >= 0:
            return bid, None
        gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, raw_key))
        if gid >= 0:
            return int(model.geom_bodyid[gid]), gid
    if isinstance(model_meta, Mapping) and raw_key:
        for obj in (model_meta.get('objects') or ()):
            if isinstance(obj, Mapping) and str(obj.get('id') or '') == raw_key and obj.get('body_id') is not None:
                bid = int(obj['body_id'])
                if 0 <= bid < int(model.nbody):
                    return bid, None
        for hm in (model_meta.get('hands') or ()):
            if isinstance(hm, Mapping) and str(hm.get('side') or '') == raw_key and hm.get('body_id') is not None:
                bid = int(hm['body_id'])
                if 0 <= bid < int(model.nbody):
                    return bid, None
        regions = model_meta.get('regions')
        if isinstance(regions, Mapping):
            reg = regions.get(s) or regions.get(raw_key)
            if isinstance(reg, Mapping) and reg.get('body_id') is not None:
                bid = int(reg['body_id'])
                if 0 <= bid < int(model.nbody):
                    return bid, None
    if raw_key:
        pref_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rgb_entity_{raw_key}'))
        if pref_bid >= 0:
            return pref_bid, None
        if raw_key.isdigit():
            bid = int(raw_key)
            if 0 <= bid < int(model.nbody):
                return bid, None
    raise KeyError(f'Unknown MuJoCo body, geom, or scene entity: {item!r}')


def _body_geoms_for_surface(model: mujoco.MjModel, body_id: int, geom_id: int | None) -> list[int]:
    if geom_id is not None:
        return [int(geom_id)]
    col = [
        g for g in range(int(model.ngeom))
        if int(model.geom_bodyid[g]) == int(body_id)
        and (int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0)
    ]
    if col:
        return col
    return [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) == int(body_id)]


def _mesh_hull_cache_entry(model: mujoco.MjModel, mesh_id: int) -> dict[str, Any]:
    adr = int(model.mesh_vertadr[mesh_id])
    num = int(model.mesh_vertnum[mesh_id])
    verts = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
    if len(verts) == 0:
        return {
            'verts': verts,
            'center': np.zeros(3),
            'tri_verts': np.zeros((0, 3, 3)),
            'tri_normals': np.zeros((0, 3)),
            'equations': np.zeros((0, 4)),
        }
    center = np.mean(verts, axis=0)
    try:
        hull = ConvexHull(verts)
        eqs = np.asarray(hull.equations, dtype=np.float64)
        tris = np.asarray(verts[hull.simplices], dtype=np.float64)
        tri_normals = np.zeros((len(tris), 3), dtype=np.float64)
        for idx, tri in enumerate(tris):
            fc = np.mean(tri, axis=0)
            fn = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            fn_norm = float(np.linalg.norm(fn))
            if fn_norm > 1e-12:
                fn = fn / fn_norm
                if float(np.dot(fn, fc - center)) < 0.0:
                    fn = -fn
            elif idx < len(eqs):
                fn = _unit_vec(eqs[idx, :3])
            tri_normals[idx] = fn
        return {
            'verts': verts,
            'center': center,
            'tri_verts': tris,
            'tri_normals': tri_normals,
            'equations': eqs,
        }
    except Exception:
        return {
            'verts': verts,
            'center': center,
            'tri_verts': np.zeros((0, 3, 3)),
            'tri_normals': np.zeros((0, 3)),
            'equations': np.zeros((0, 4)),
        }


def _geom_local_surface_sdf_and_normal(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gid: int,
    p_world: np.ndarray,
    hull_cache: dict[int, dict[str, Any]],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return ``(signed_surface_dist_m, center_world_m, outward_normal_world)`` for ``p_world``."""
    gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    gmat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    p_loc = gmat.T @ (p_world - gpos)
    gtype = int(model.geom_type[gid])
    sz = np.asarray(model.geom_size[gid], dtype=np.float64)

    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        entry = hull_cache.get(mid)
        if entry is None:
            entry = _mesh_hull_cache_entry(model, mid)
            hull_cache[mid] = entry
        verts = entry['verts']
        center_w = gpos + gmat @ entry['center']
        if len(verts) == 0:
            return float(np.linalg.norm(p_world - center_w)), center_w, _unit_vec(p_world - center_w)
        tris = entry['tri_verts']
        tri_normals = entry['tri_normals']
        eqs = entry['equations']
        if len(tris) > 0:
            closest, dists = _point_to_triangles_closest_and_dist(p_loc, tris)
            best_idx = int(np.argmin(dists))
            d_min = float(dists[best_idx])
            inside = bool(len(eqs) > 0 and float(np.max(eqs[:, :3] @ p_loc + eqs[:, 3])) <= 1e-9)
            if not inside and d_min > 1e-9:
                n_loc = _unit_vec(p_loc - closest[best_idx])
            else:
                near_mask = dists <= (d_min + _SURFACE_SDF_TIE_TOL_M)
                n_sum = np.sum(tri_normals[near_mask], axis=0)
                n_loc = _unit_vec(n_sum) if float(np.linalg.norm(n_sum)) > 1e-9 else tri_normals[best_idx]
            if float(np.linalg.norm(n_loc)) < 1e-9:
                n_loc = _unit_vec(p_loc - entry['center'])
            signed_d = (-d_min if inside else d_min)
            return signed_d, center_w, _unit_vec(gmat @ n_loc)
        v_dists = np.linalg.norm(verts - p_loc[None, :], axis=1)
        min_v_dist = float(np.min(v_dists))
        n_loc = _unit_vec(p_loc - entry['center'])
        return min_v_dist, center_w, _unit_vec(gmat @ n_loc)

    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(sz[0])
        n_loc = _unit_vec(p_loc)
        return float(np.linalg.norm(p_loc)) - r, gpos.copy(), _unit_vec(gmat @ n_loc)

    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r, half_len = float(sz[0]), float(sz[1])
        z_clamped = float(np.clip(p_loc[2], -half_len, half_len))
        axis_pt = np.array([0.0, 0.0, z_clamped], dtype=np.float64)
        diff = p_loc - axis_pt
        d_rad = float(np.linalg.norm(diff))
        n_loc = _unit_vec(diff) if d_rad > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return d_rad - r, gpos.copy(), _unit_vec(gmat @ n_loc)

    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        clamped = np.clip(p_loc, -sz, sz)
        diff_ext = p_loc - clamped
        ext_d = float(np.linalg.norm(diff_ext))
        if ext_d > 1e-12:
            n_loc = diff_ext / ext_d
            return ext_d, gpos.copy(), _unit_vec(gmat @ n_loc)
        gaps = sz - np.abs(p_loc)
        min_gap = float(np.min(gaps))
        tie_axes = np.flatnonzero(gaps <= (min_gap + _SURFACE_SDF_TIE_TOL_M))
        n_loc = np.zeros(3, dtype=np.float64)
        for ax in tie_axes:
            n_loc[int(ax)] = 1.0 if p_loc[int(ax)] >= 0.0 else -1.0
        n_loc = _unit_vec(n_loc)
        return -min_gap, gpos.copy(), _unit_vec(gmat @ n_loc)

    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r, half_len = float(sz[0]), float(sz[1])
        rho = float(math.hypot(p_loc[0], p_loc[1]))
        d_rad = rho - r
        d_ax = abs(float(p_loc[2])) - half_len
        r_hat = (
            np.array([p_loc[0] / rho, p_loc[1] / rho, 0.0], dtype=np.float64)
            if rho > 1e-12
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        z_sgn = 1.0 if p_loc[2] >= 0.0 else -1.0
        z_hat = np.array([0.0, 0.0, z_sgn], dtype=np.float64)
        if d_rad > 1e-12 or d_ax > 1e-12:
            w_r = max(d_rad, 0.0)
            w_z = max(d_ax, 0.0)
            ext_d = float(math.hypot(w_r, w_z))
            if w_r > 1e-12 and w_z > 1e-12:
                n_loc = _unit_vec(w_r * r_hat + w_z * z_hat)
            elif w_z >= w_r:
                n_loc = z_hat
            else:
                n_loc = r_hat
            return ext_d, gpos.copy(), _unit_vec(gmat @ n_loc)
        signed_d = max(d_rad, d_ax)
        if abs(d_rad - d_ax) <= _SURFACE_SDF_TIE_TOL_M:
            n_loc = _unit_vec(r_hat + z_hat)
        elif d_ax > d_rad:
            n_loc = z_hat
        else:
            n_loc = r_hat
        return signed_d, gpos.copy(), _unit_vec(gmat @ n_loc)

    if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        grad = p_loc / np.maximum(sz * sz, 1e-12)
        n_loc = _unit_vec(grad)
        scaled = float(np.linalg.norm(p_loc / np.maximum(sz, 1e-9)))
        return (scaled - 1.0) * float(np.min(sz)), gpos.copy(), _unit_vec(gmat @ n_loc)

    if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
        n_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return float(p_loc[2]), gpos.copy(), _unit_vec(gmat @ n_loc)

    return float(np.linalg.norm(p_loc)), gpos.copy(), _unit_vec(gmat @ _unit_vec(p_loc))


def _chain_contact_partition(
    chains: Sequence[Mapping[str, Any]],
    step_series: Mapping[str, Any] | None,
    t0: float | None,
    t1: float | None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Partition chains into active vs idle using ``contact_table`` forces if measured."""
    if not isinstance(step_series, Mapping):
        return UNMEASURED, {}
    ct = step_series.get('contact_table')
    if not isinstance(ct, Mapping):
        return UNMEASURED, {}
    offsets = np.asarray(ct.get('step_offsets', ()), dtype=np.int64)
    if offsets.size < 2:
        return UNMEASURED, {}

    ref_t = np.asarray(step_series.get('reference_times_s', ()), dtype=np.float64).reshape(-1)
    if ref_t.size == 0:
        ref_t = np.asarray(step_series.get('times_s', ()), dtype=np.float64).reshape(-1)
    n_steps = min(len(offsets) - 1, len(ref_t)) if len(ref_t) else (len(offsets) - 1)
    if n_steps <= 0:
        return UNMEASURED, {}

    if len(ref_t) >= n_steps and t0 is not None and t1 is not None:
        step_mask = (ref_t[:n_steps] >= float(t0) - 1e-9) & (ref_t[:n_steps] <= float(t1) + 1e-9)
        step_indices = np.flatnonzero(step_mask)
    else:
        step_indices = np.arange(n_steps, dtype=np.int64)
    if step_indices.size == 0:
        step_indices = np.arange(n_steps, dtype=np.int64)

    c_sides = ct.get('hand_side') or ()
    c_regs = ct.get('hand_region') or ()
    c_gids = np.asarray(ct.get('hand_geom_id', ()), dtype=np.int32)
    c_fns = np.asarray(ct.get('normal_force_n', ()), dtype=np.float64)

    chain_lookup: dict[str, tuple[str, set[int], set[str]]] = {
        str(ch['chain_id']): (
            str(ch['side']),
            {int(g) for g in (ch.get('geom_ids') or ())},
            {str(r) for r in (ch.get('region_tags') or ())},
        )
        for ch in chains
    }
    stats: dict[str, dict[str, Any]] = {
        cid: {'in_contact': False, 'peak_force_n': 0.0, 'active_steps': 0}
        for cid in chain_lookup
    }

    for si in step_indices:
        a, b = int(offsets[si]), int(offsets[si + 1])
        hit_this_step: set[str] = set()
        for ci in range(a, b):
            fn = float(c_fns[ci]) if ci < len(c_fns) else 0.0
            if not (math.isfinite(fn) and fn > 0.0):
                continue
            hs = str(c_sides[ci]) if ci < len(c_sides) else ''
            hr = str(c_regs[ci]) if ci < len(c_regs) else ''
            hg = int(c_gids[ci]) if ci < len(c_gids) else -1
            for cid, (c_side, c_gset, c_rset) in chain_lookup.items():
                if hs != c_side:
                    continue
                if (hg >= 0 and hg in c_gset) or (hr and hr in c_rset):
                    st = stats[cid]
                    st['in_contact'] = True
                    if fn > st['peak_force_n']:
                        st['peak_force_n'] = fn
                    hit_this_step.add(cid)
        for cid in hit_this_step:
            stats[cid]['active_steps'] += 1

    return 'measured', stats


def compute_all_chain_fidelity(
    *,
    model: mujoco.MjModel,
    model_meta: Mapping[str, Any] | None,
    chains: Sequence[Mapping[str, Any]],
    ref_tracks: Mapping[str, Any] | None,
    row_or_dense: Any,
    step_series: Mapping[str, Any] | None = None,
    t0: float | None = None,
    t1: float | None = None,
    sample_hand_ref_fn: Any = None,
    evaluated: bool = False,
    max_fk_samples: int | None = None,
) -> dict[str, Any]:
    """Compute per-chain joint drift, endpoint alignment, and active/idle partition."""
    if sample_hand_ref_fn is None:
        from .telemetry import sample_hand_reference_track as sample_hand_ref_fn

    if not chains:
        return dict(
            chains=[],
            worst_idle_chain=None,
            worst_active_chain=None,
            contact_partition_status=UNMEASURED,
            status=UNMEASURED,
        )

    is_rollout = bool(evaluated) or isinstance(row_or_dense, RolloutResult)
    has_step_series = isinstance(step_series, Mapping)

    # 1. Resolve timestamps & actual/commanded joint matrices per side
    times_s = np.zeros((0,), dtype=np.float64)
    q_mat_by_side: dict[str, np.ndarray] = {}
    q_jnames_by_side: dict[str, list[str]] = {}
    q_aids_by_side: dict[str, list[int]] = {}
    eff_ref_tracks: dict[str, Any] = dict(ref_tracks or {})

    if has_step_series:
        times_s = np.asarray(step_series.get('reference_times_s', ()), dtype=np.float64).reshape(-1)
        if times_s.size == 0:
            times_s = np.asarray(step_series.get('times_s', ()), dtype=np.float64).reshape(-1)
        p1_tracks = step_series.get('pass1_hand_tracks')
        if isinstance(p1_tracks, Mapping):
            for hs, trk in p1_tracks.items():
                eff_ref_tracks.setdefault(str(hs), trk)
        wk = step_series.get('wrist_kinematics_steps') or {}
        hands_meta_map = {str(h['side']): h for h in ((model_meta or {}).get('hands') or ()) if isinstance(h, Mapping)}
        for hs, hkin in wk.items():
            if not isinstance(hkin, Mapping):
                continue
            jq = hkin.get('joint_qpos')
            if not isinstance(jq, np.ndarray) or jq.ndim != 2:
                jq = hkin.get('joint_cmd')
            if isinstance(jq, np.ndarray) and jq.ndim == 2:
                q_mat_by_side[str(hs)] = np.asarray(jq, dtype=np.float64)
                hm = hands_meta_map.get(str(hs), {})
                q_jnames_by_side[str(hs)] = [str(n) for n in (hm.get('joint_names') or ())]
                q_aids_by_side[str(hs)] = [int(a) for a in (hm.get('actuator_ids') or ())]
    else:
        dense: Mapping[str, Any] | None = None
        if isinstance(row_or_dense, Candidate):
            dense = row_or_dense.dense_commands
        elif isinstance(row_or_dense, RolloutResult):
            dense = row_or_dense.dense_commands
        elif isinstance(row_or_dense, Mapping):
            dense = row_or_dense.get('dense_commands') if isinstance(row_or_dense.get('dense_commands'), Mapping) else row_or_dense

        if isinstance(dense, Mapping):
            raw_t = dense.get('reference_time_s')
            if raw_t is None:
                raw_t = dense.get('reference_times_s', ())
            times_s = np.asarray(raw_t, dtype=np.float64).reshape(-1)
            ctrl = dense.get('actuator_target')
            if isinstance(ctrl, np.ndarray) and ctrl.ndim == 2:
                n_ctrl = len(ctrl)
                if len(times_s) > n_ctrl:
                    times_s = times_s[:n_ctrl]
                elif len(times_s) == 0:
                    times_s = np.arange(n_ctrl, dtype=np.float64)
                act_names = [str(x) for x in (dense.get('actuator_names') or ())]
                hands_meta_map = {str(h['side']): h for h in ((model_meta or {}).get('hands') or ()) if isinstance(h, Mapping)}
                if hands_meta_map:
                    for hs, hm in hands_meta_map.items():
                        aids = [int(a) for a in (hm.get('actuator_ids') or ()) if 0 <= int(a) < ctrl.shape[1]]
                        if aids:
                            q_mat_by_side[hs] = np.asarray(ctrl[:, aids], dtype=np.float64)
                            q_jnames_by_side[hs] = [str(n) for n in (hm.get('joint_names') or ())]
                            q_aids_by_side[hs] = aids
                else:
                    q_mat_by_side['default'] = np.asarray(ctrl, dtype=np.float64)
                    q_jnames_by_side['default'] = act_names
                    q_aids_by_side['default'] = list(range(ctrl.shape[1]))

    # Slice time window
    w0 = float(t0) if t0 is not None else (float(times_s[0]) if times_s.size else 0.0)
    w1 = float(t1) if t1 is not None else (float(times_s[-1]) if times_s.size else w0)
    if times_s.size:
        tmask = (times_s >= w0 - 1e-9) & (times_s <= w1 + 1e-9)
        if not np.any(tmask):
            nearest_i = int(np.argmin(np.abs(times_s - 0.5 * (w0 + w1))))
            tmask[nearest_i] = True
        step_idx = np.flatnonzero(tmask)
        query_t = times_s[step_idx]
    else:
        step_idx = np.zeros((0,), dtype=np.int64)
        query_t = np.zeros((0,), dtype=np.float64)

    # 2. Sample reference tracks at query_t
    sampled_ref: dict[str, Any] = {}
    if query_t.size > 0:
        for hs, raw_trk in eff_ref_tracks.items():
            if raw_trk is not None:
                trk = sample_hand_ref_fn(raw_trk, hs, query_t)
                if trk is not None:
                    sampled_ref[str(hs)] = trk

    # 3. Contact partition ONLY when evaluated RolloutResult with contact_table
    if is_rollout and has_step_series:
        part_status, part_stats = _chain_contact_partition(chains, step_series, w0, w1)
    else:
        part_status, part_stats = UNMEASURED, {}

    # 4. Compute joint drift & endpoint direction angle per chain
    d_act = mujoco.MjData(model) if model is not None else None
    d_ref = mujoco.MjData(model) if model is not None else None
    if max_fk_samples is not None and int(max_fk_samples) > 0 and len(step_idx) > int(max_fk_samples):
        stride = max(1, len(step_idx) // int(max_fk_samples))
        fk_sample_local = list(range(0, len(step_idx), stride))
        if (len(step_idx) - 1) not in fk_sample_local:
            fk_sample_local.append(len(step_idx) - 1)
    else:
        fk_sample_local = list(range(len(step_idx)))

    chain_rows: list[dict[str, Any]] = []
    any_measured = False
    for ch in chains:
        cid = str(ch['chain_id'])
        side = str(ch['side'])
        jids = [int(j) for j in ch['joint_ids']]
        jnames = [str(n) for n in ch['joint_names']]
        aids = [int(a) for a in ch['actuator_ids']]

        q_mat = q_mat_by_side.get(side)
        if q_mat is None and len(q_mat_by_side) == 1:
            q_mat = next(iter(q_mat_by_side.values()))
        side_jnames = q_jnames_by_side.get(side, [])
        side_aids = q_aids_by_side.get(side, [])

        # Match chain columns in q_mat & ref_track
        cols_q: list[int] = []
        cols_r: list[int] = []
        cols_jids: list[int] = []
        trk = sampled_ref.get(side)
        ref_jnames = list(getattr(trk, 'joint_names', ()) or ()) if trk is not None else []
        ref_jmat = getattr(trk, 'joints_rad', None) if trk is not None else None

        for jid, jn, aid in zip(jids, jnames, aids):
            cq = side_jnames.index(jn) if jn in side_jnames else (side_aids.index(aid) if (aid >= 0 and aid in side_aids) else -1)
            if cq < 0 and aid >= 0 and q_mat is not None and aid < q_mat.shape[1]:
                cq = aid
            cr = ref_jnames.index(jn) if jn in ref_jnames else (cq if (ref_jmat is not None and 0 <= cq < ref_jmat.shape[1]) else -1)
            if cq >= 0 and q_mat is not None and cq < q_mat.shape[1]:
                cols_q.append(cq)
                cols_r.append(cr)
                cols_jids.append(int(jid))

        mean_deg: float | str = UNMEASURED
        max_deg: float | str = UNMEASURED
        ep_ang_deg: float | str = UNMEASURED

        if cols_q and step_idx.size > 0 and q_mat is not None and int(step_idx[-1]) < len(q_mat):
            valid_pairs = [
                (cq, cr, jid)
                for cq, cr, jid in zip(cols_q, cols_r, cols_jids)
                if cr >= 0 and ref_jmat is not None and cr < ref_jmat.shape[1]
            ]
            if valid_pairs:
                cq_arr = np.asarray([p[0] for p in valid_pairs], dtype=int)
                cr_arr = np.asarray([p[1] for p in valid_pairs], dtype=int)
                q_seg = q_mat[step_idx][:, cq_arr]
                r_seg = ref_jmat[:, cr_arr]
                ok = np.isfinite(q_seg) & np.isfinite(r_seg)
                if np.any(ok):
                    diff_deg = np.degrees(np.abs(q_seg - r_seg))
                    fin_vals = diff_deg[ok]
                    mean_deg = round(float(np.mean(fin_vals)), 4)
                    max_deg = round(float(np.max(fin_vals)), 4)
                    any_measured = True

                    # Endpoint direction angle via pure FK on scratch MjData
                    root_bid = int(ch.get('root_body_id', 0))
                    end_bid = int(ch.get('endpoint_body_id', 0))
                    if d_act is not None and d_ref is not None and end_bid > 0 and end_bid != root_bid:
                        qadrs = [int(model.jnt_qposadr[p[2]]) for p in valid_pairs]
                        angles_ep: list[float] = []
                        for li in fk_sample_local:
                            si = int(step_idx[li])
                            q_v = q_mat[si, cq_arr]
                            r_v = ref_jmat[li, cr_arr]
                            if not (np.all(np.isfinite(q_v)) and np.all(np.isfinite(r_v))):
                                continue
                            for k_j, qa in enumerate(qadrs):
                                d_act.qpos[qa] = float(q_v[k_j])
                                d_ref.qpos[qa] = float(r_v[k_j])
                            mujoco.mj_kinematics(model, d_act)
                            mujoco.mj_kinematics(model, d_ref)
                            v_act = np.asarray(d_act.xpos[end_bid] - d_act.xpos[root_bid], dtype=np.float64)
                            v_ref = np.asarray(d_ref.xpos[end_bid] - d_ref.xpos[root_bid], dtype=np.float64)
                            na = float(np.linalg.norm(v_act))
                            nr = float(np.linalg.norm(v_ref))
                            if na > 1e-9 and nr > 1e-9:
                                cos_v = float(np.clip(np.dot(v_act, v_ref) / (na * nr), -1.0, 1.0))
                                angles_ep.append(math.degrees(math.acos(cos_v)))
                        if angles_ep:
                            ep_ang_deg = round(float(np.max(angles_ep)), 4)

        if part_status == 'measured':
            st = part_stats.get(cid, {})
            in_contact: bool | str = bool(st.get('in_contact', False))
            peak_fn: float | str = round(float(st.get('peak_force_n', 0.0)), 4)
        else:
            in_contact = UNMEASURED
            peak_fn = UNMEASURED

        chain_rows.append(dict(
            chain_id=cid,
            side=side,
            endpoint_body_id=int(ch['endpoint_body_id']),
            joint_ids=list(ch['joint_ids']),
            is_in_contact=in_contact,
            peak_force_n=peak_fn,
            mean_joint_drift_deg=mean_deg,
            max_joint_drift_deg=max_deg,
            endpoint_dir_angle_deg=ep_ang_deg,
        ))

    worst_idle: dict[str, Any] | None = None
    worst_active: dict[str, Any] | None = None
    if part_status == 'measured':
        idle_rows = [r for r in chain_rows if r['is_in_contact'] is False and isinstance(r['max_joint_drift_deg'], (int, float))]
        active_rows = [r for r in chain_rows if r['is_in_contact'] is True and isinstance(r['max_joint_drift_deg'], (int, float))]
        if idle_rows:
            wi = max(idle_rows, key=lambda r: float(r['max_joint_drift_deg']))
            worst_idle = {'chain_id': wi['chain_id'], 'side': wi['side'], 'max_joint_drift_deg': wi['max_joint_drift_deg']}
        if active_rows:
            wa = max(active_rows, key=lambda r: float(r['max_joint_drift_deg']))
            worst_active = {'chain_id': wa['chain_id'], 'side': wa['side'], 'max_joint_drift_deg': wa['max_joint_drift_deg']}

    return dict(
        chains=chain_rows,
        worst_idle_chain=worst_idle,
        worst_active_chain=worst_active,
        contact_partition_status=part_status,
        status='measured' if any_measured else UNMEASURED,
    )


class KinematicsWorkbenchAPI:
    """White-box kinematics and geometry inspection surface exposed as ``ctx.kin``."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._arm_alignment: SceneArmAlignment | None = None
        self._arm_same_frame: bool = True
        self._arm_scene_origin: tuple[np.ndarray, np.ndarray] | None = None
        self._hull_cache: dict[int, dict[str, Any]] = {}
        self._chains: list[dict[str, Any]] = discover_active_chains(ctx.model, ctx._static_meta)

    @property
    def chains(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._chains)

    @property
    def is_arm_enforced(self) -> bool:
        """True strictly when the scene model itself owns robot arm joints (``same_frame=True``)."""
        align = self._resolve_arm_backend()
        return bool(align.same_frame and align.kind != 'none')

    def _resolve_arm_backend(self) -> SceneArmAlignment:
        if self._arm_alignment is not None:
            return self._arm_alignment
        align = resolve_scene_arm_alignment(
            self._ctx.model,
            self._ctx.data,
            model_meta=self._ctx._static_meta,
            scene=self._ctx._scene,
            ref_tracks=self._ctx._ref_tracks,
            allow_legacy_bimanual=True,
        )
        self._arm_alignment = align
        self._arm_same_frame = bool(align.same_frame)
        self._arm_scene_origin = align.scene_origin
        return align

    def arm_reachability(
        self,
        side: str,
        wrist_pos: Any,
        wrist_quat: Any,
        prev_arm_q: Any = None,
        *,
        include_wrist_camera: bool | None = None,
    ) -> dict[str, Any]:
        """Single-configuration continuous DLS arm IK & clearance check via ``hardware.arm_hand_kinematics``."""
        pos = np.asarray(wrist_pos, dtype=np.float64).reshape(3)
        quat = quat_normalize_wxyz(np.asarray(wrist_quat, dtype=np.float64).reshape(4))
        prev_q = np.asarray(prev_arm_q, dtype=np.float64).reshape(-1) if prev_arm_q is not None else None

        align = self._resolve_arm_backend()
        if align.kind == 'dual':
            res = query_scene_arm_reachability(
                align,
                str(side),
                pos,
                quat,
                prev_arm_q=prev_q,
                include_wrist_camera=include_wrist_camera,
            )
            if res is not None:
                return res

        if align.kind == 'bimanual' and align.backend is not None:
            bim, ahk = align.backend
            if str(side) in bim.arms:
                arm = bim.arms[str(side)]
                R_tgt = quat_wxyz_to_mat3(quat)
                frame = ahk.Frame([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
                goal = ahk.Goal(pos, R_tgt[:, 0], R_tgt[:, 1])
                if prev_q is not None and len(prev_q) == len(arm.names):
                    start_q = np.clip(prev_q, arm.lo, arm.hi)
                else:
                    start_q = np.clip(bim.robot.d.qpos[arm.adr], arm.lo, arm.hi)
                arm.base()
                ik_res = arm.solve(frame, goal, start_q)
                arm.at(ik_res.q)
                p_ach = np.asarray(bim.robot.d.xpos[arm.palm], dtype=np.float64).copy()
                q_ach = mat3_to_quat_wxyz(np.asarray(bim.robot.d.xmat[arm.palm], dtype=np.float64).reshape(3, 3))
                pos_err_m = float(np.linalg.norm(pos - p_ach))
                rot_err_rad = float(quat_angle_diff_rad(quat, q_ach))
                joint_margin = float(np.min(np.minimum(ik_res.q - arm.lo, arm.hi - ik_res.q)))

                q_map = {n: float(v) for n, v in zip(arm.names, ik_res.q)}
                clr = bim.reachability.lowest_link_clearance(q_map, side=str(side))
                col = bim.reachability.check_collisions(q_map, side=str(side))

                cand_clearances: list[tuple[float, tuple[str, str]]] = []
                if math.isfinite(clr.clearance_m):
                    cand_clearances.append((float(clr.clearance_m), (str(clr.lowest_body), str(bim.reachability.table_geom_name))))
                for col_item in (*col.self_collisions, *col.table_collisions, *col.env_collisions):
                    cand_clearances.append((float(col_item.dist_m), (str(col_item.body1), str(col_item.body2))))
                if cand_clearances:
                    min_clr_m, clr_pair = min(cand_clearances, key=lambda x: x[0])
                else:
                    min_clr_m = float(col.min_contact_dist_m) if math.isfinite(col.min_contact_dist_m) else float('inf')
                    clr_pair = None

                lim_eps = float(getattr(ahk, 'DEFAULT_LIMIT_EPS_RAD', 1e-9))
                pose_ok = bool(ik_res.success)
                clearance_ok = bool(clr.clear and col.collision_free)
                needs_reconfig = bool((not pose_ok) or (not clearance_ok))
                reachable = bool(pose_ok and clearance_ok and joint_margin >= -lim_eps)
                return dict(
                    status='measured',
                    measured=True,
                    same_frame=True,
                    enforced=True,
                    side=str(side),
                    reachable=reachable,
                    pose_ok=pose_ok,
                    clearance_ok=clearance_ok,
                    needs_reconfigure=needs_reconfig,
                    arm_q=np.asarray(ik_res.q, dtype=np.float64).copy(),
                    nearest_reachable_pose={'pos_m': p_ach.tolist(), 'quat_wxyz': q_ach.tolist()},
                    min_clearance_m=round(float(min_clr_m), 6) if math.isfinite(min_clr_m) else math.inf,
                    clearance_pair=clr_pair,
                    joint_margin_rad=round(float(joint_margin), 6),
                    pos_err_m=round(float(pos_err_m), 6),
                    rot_err_rad=round(float(rot_err_rad), 6),
                )

        return dict(
            status=UNMEASURED,
            measured=False,
            same_frame=bool(align.same_frame),
            enforced=False,
            side=str(side),
            reachable=None,
            needs_reconfigure=None,
            arm_q=None,
            nearest_reachable_pose={'pos_m': pos.tolist(), 'quat_wxyz': quat.tolist()},
            min_clearance_m=UNMEASURED,
            clearance_pair=None,
            joint_margin_rad=UNMEASURED,
            pos_err_m=UNMEASURED,
            rot_err_rad=UNMEASURED,
            reason='arm_kinematics_twin_unavailable',
        )

    def surface_alignment(
        self,
        *args: Any,
        distmax_m: float = 5.0,
    ) -> list[dict[str, Any]]:
        """Read-only convex-hull / primitive surface center, distance, and outward normal alignment.

        Accepts either ``surface_alignment(link_ids, obj_id)`` (uses ``ctx.model, ctx.data``) or
        ``surface_alignment(model, data, link_ids, obj_id)``.
        """
        if len(args) == 2:
            model, data, link_ids, obj_id = self._ctx.model, self._ctx.data, args[0], args[1]
        elif len(args) == 4:
            model, data, link_ids, obj_id = args[0], args[1], args[2], args[3]
        else:
            raise TypeError(
                'surface_alignment expects (link_ids, obj_id) or (model, data, link_ids, obj_id), '
                f'got {len(args)} positional arguments'
            )
        m = self._ctx.model if model is None else model
        d = self._ctx.data if data is None else data
        meta_for_res = self._ctx._static_meta if m is self._ctx.model else None
        obj_bid, obj_explicit_gid = _resolve_body_or_geom(m, obj_id, model_meta=meta_for_res)
        obj_geoms = _body_geoms_for_surface(m, obj_bid, obj_explicit_gid)
        if not obj_geoms:
            raise ValueError(f'Object {obj_id!r} has no MuJoCo geoms')
        obj_name = str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, obj_bid) or f'body_{obj_bid}')

        items = [link_ids] if isinstance(link_ids, (int, str, np.integer, Mapping)) else list(link_ids)
        fromto = np.zeros(6, dtype=np.float64)
        eff_distmax = max(float(distmax_m), float(getattr(m.stat, 'extent', 1.0) or 1.0) * _DEFAULT_DISTMAX_EXTENT_SCALE)
        results: list[dict[str, Any]] = []

        for item in items:
            l_bid, l_explicit_gid = _resolve_body_or_geom(m, item, model_meta=meta_for_res)
            l_geoms = _body_geoms_for_surface(m, l_bid, l_explicit_gid)
            l_name = str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, l_bid) or f'body_{l_bid}')
            if not l_geoms:
                results.append(dict(
                    link_body_id=l_bid,
                    link_name=l_name,
                    link_geom_id=None,
                    obj_body_id=obj_bid,
                    obj_name=obj_name,
                    obj_geom_id=None,
                    status=UNMEASURED,
                ))
                continue

            best_tuple: tuple[float, int, int, np.ndarray, np.ndarray] | None = None
            for gl in l_geoms:
                for go in obj_geoms:
                    fromto.fill(0.0)
                    dist = float(mujoco.mj_geomDistance(m, d, gl, go, eff_distmax, fromto))
                    p0 = fromto[:3].copy()
                    p1 = fromto[3:6].copy()
                    inconsistent = is_inconsistent_mesh_witness(m, d, gl, go, dist, p0, p1, eff_distmax)
                    if inconsistent:
                        repaired = recover_convex_mesh_pair_witness(m, d, gl, go)
                        if repaired is None:
                            # Never allow a provably corrupted / NaN mesh witness to poison min.
                            continue
                        dist, p0, p1 = repaired
                    elif not (math.isfinite(dist) and bool(np.all(np.isfinite(p0))) and bool(np.all(np.isfinite(p1)))):
                        continue
                    elif best_tuple is not None and dist > 0.0 and dist >= best_tuple[0]:
                        continue
                    if best_tuple is None or dist < best_tuple[0]:
                        best_tuple = (dist, gl, go, p0, p1)

            if best_tuple is None:
                results.append(dict(
                    link_body_id=l_bid,
                    link_name=l_name,
                    link_geom_id=None,
                    obj_body_id=obj_bid,
                    obj_name=obj_name,
                    obj_geom_id=None,
                    status=UNMEASURED,
                ))
                continue
            dist, gl, go, p0, p1 = best_tuple

            # Disambiguate fromto endpoint order across MuJoCo 3.3.7 and 4.0.1
            d_p0_l, c_l, n_l_p0 = _geom_local_surface_sdf_and_normal(m, d, gl, p0, self._hull_cache)
            d_p1_l, _, n_l_p1 = _geom_local_surface_sdf_and_normal(m, d, gl, p1, self._hull_cache)
            d_p0_o, c_o, n_o_p0 = _geom_local_surface_sdf_and_normal(m, d, go, p0, self._hull_cache)
            d_p1_o, _, n_o_p1 = _geom_local_surface_sdf_and_normal(m, d, go, p1, self._hull_cache)

            if (abs(d_p0_l) + abs(d_p1_o)) <= (abs(d_p1_l) + abs(d_p0_o)):
                pt_link, pt_obj = p0, p1
                n_link, n_obj = n_l_p0, n_o_p1
            else:
                pt_link, pt_obj = p1, p0
                n_link, n_obj = n_l_p1, n_o_p0

            # Fallback if degenerate normal on coincident/flat geom
            sep = pt_obj - pt_link
            sep_norm = float(np.linalg.norm(sep))
            if float(np.linalg.norm(n_link)) < 1e-9:
                n_link = _unit_vec(sep if dist >= 0.0 else -sep) if sep_norm > 1e-12 else _unit_vec(c_o - c_l)
            if float(np.linalg.norm(n_obj)) < 1e-9:
                n_obj = -n_link

            n_dot = float(np.clip(np.dot(n_link, -n_obj), -1.0, 1.0))
            n_ang_rad = float(math.acos(n_dot))
            sep_dir = _unit_vec(sep) if sep_norm > 1e-12 else _unit_vec(c_o - c_l)

            results.append(dict(
                status='measured',
                link_body_id=l_bid,
                link_name=l_name,
                link_geom_id=int(gl),
                obj_body_id=obj_bid,
                obj_name=obj_name,
                obj_geom_id=int(go),
                signed_distance_m=round(float(dist), 6),
                link_center_world_m=[round(float(x), 6) for x in c_l],
                obj_center_world_m=[round(float(x), 6) for x in c_o],
                point_link_world_m=[round(float(x), 6) for x in pt_link],
                point_obj_world_m=[round(float(x), 6) for x in pt_obj],
                link_outward_normal_world=[round(float(x), 6) for x in n_link],
                obj_outward_normal_world=[round(float(x), 6) for x in n_obj],
                separation_dir_world=[round(float(x), 6) for x in sep_dir],
                normal_dot=round(n_dot, 6),
                normal_angle_rad=round(n_ang_rad, 6),
                normal_angle_deg=round(math.degrees(n_ang_rad), 4),
            ))
        return results

    def _row_series(self, row_or_dense: Any) -> tuple[Any, dict[str, Any] | None]:
        """Unwrap ``EditOutcome``/``Candidate``/``RolloutResult`` and load cached native ``STEP_SERIES`` if present."""
        from ._primitives import unwrap_candidate

        row_or_dense = unwrap_candidate(row_or_dense)
        ss = None
        if isinstance(row_or_dense, RolloutResult) and row_or_dense.batch_ref:
            from ._state_query import _load_step_series_cached
            ss = _load_step_series_cached(self._ctx, row_or_dense.batch_ref, row_or_dense.cid)
        return row_or_dense, ss

    def phase_coverage(
        self,
        row: Any,
        *,
        steps: int | None = None,
        history: bool = True,
        force_n: float | None = None,
        grace_s: float | None = None,
    ) -> dict[str, Any]:
        """Advisory replay load coverage from native ``STEP_SERIES`` using frozen contract SSOT.

        ``steps`` counts native control steps from the start of ``row`` (not state indices); omit for all
        observed samples. When ``history=True`` (default), stitches contiguous committed prefixes from
        the current head ledger. Defaults for ``force_n`` and ``grace_s`` resolve from the live scene
        contract policy when available. Never runs physics or replaces independent replay verification.
        """
        from ._kin_coverage import collect_phase_coverage

        return collect_phase_coverage(
            self._ctx,
            self,
            row,
            steps=steps,
            history=history,
            force_n=force_n,
            grace_s=grace_s,
        )

    def hand_fk(
        self,
        side: str,
        pos: Any,
        quat: Any,
        ctrl: Any,
        geom_ids: Sequence[int] | np.ndarray | None = None,
        *,
        jac: bool = False,
    ) -> dict[str, np.ndarray]:
        """Batch command-pose FK of collision geom centers/frames on private ``MjData`` (zero ``ctx.data`` edits).

        Inputs: ``pos[N,3]`` world meters, ``quat[N,4]`` wxyz, ``ctrl[N,model.nu]`` radians (or matching 1D single pose).
        Returns ``geom_ids[G]``, ``actuator_ids[J]``, ``xyz[N,G,3]``, ``rot[N,G,3,3]``; if ``jac=True``, also
        ``jac[N,G,3,6+J]`` wrt world wrist translation, world rotvec about wrist, then selected actuator targets.
        """
        from ._kin_hand_geom import compute_hand_fk

        return compute_hand_fk(
            self._ctx.model,
            self._chains,
            side,
            pos,
            quat,
            ctrl,
            geom_ids,
            jac=jac,
        )

    def hand_gaps(
        self,
        side: str,
        pos: Any,
        quat: Any,
        ctrl: Any,
        obj_id: Any,
        obj_pose: Any,
        geom_ids: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Batch command-pose signed gaps (m), surface witnesses, and local gradients vs a free rigid object.

        Accepts the same hand inputs as ``hand_fk`` plus ``obj_id`` and ``obj_pose`` ``(7,)`` or ``(N,7)`` world
        ``xyz+wxyz``. Returns ``gap[N,G]``, ``gradient[N,G,6+J]`` (``hand_fk`` column order), ``point[N,G,3]`` on hand,
        ``other[N,G,3]`` on object, ``obj_geom[N,G]``, ``geom_ids[G]``, ``actuator_ids[J]``. Pure kinematic; no physics
        stepping or ``ctx.data`` mutation.
        """
        from ._kin_hand_geom import compute_hand_gaps

        m = self._ctx.model
        obj_b, obj_g = _resolve_body_or_geom(m, obj_id, model_meta=self._ctx._static_meta)
        obj_geoms = _body_geoms_for_surface(m, obj_b, obj_g)
        return compute_hand_gaps(
            m,
            self._chains,
            side,
            pos,
            quat,
            ctrl,
            obj_b,
            obj_geoms,
            obj_pose,
            geom_ids,
            sdf_normal_fn=_geom_local_surface_sdf_and_normal,
            hull_cache=self._hull_cache,
        )

    def scan_hand_gaps(
        self,
        cand: Any,
        side: str,
        obj_id: Any,
        times_s: Sequence[float] | np.ndarray,
        geom_ids: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Evaluate command-pose signed gaps of ``cand`` against ``obj_id``'s reference track at ``times_s``.

        Returns all ``hand_gaps`` arrays plus sampled command times ``t``, command indices ``ix``,
        interpolated ``obj_pose``, object-frame witness points ``local[N,G,3]``, and object-frame
        separation directions ``direction_local[N,G,3]``.
        """
        from ._kin_hand_geom import scan_hand_gaps_along_reference

        return scan_hand_gaps_along_reference(self._ctx, self, cand, side, obj_id, times_s, geom_ids)

    def fit_hand_landmarks(
        self,
        cand: Any,
        side: str,
        geom_ids: Sequence[int] | np.ndarray,
        t_range: Sequence[float],
        goal_world_m: Any,
        *,
        weight: Any = 1.0,
        sigma_m: float = 0.001,
        pos_m: Any = 0.004,
        rot_rad: Any = 0.035,
        joint_rad: Any = 0.12,
        iters: int = 6,
        smooth_s: float = 0.025,
        ramp_s: float = 0.1,
    ) -> tuple[Candidate, dict[str, Any]]:
        """Damped Gauss-Newton IK fitting selected collision-geom centers toward ``goal_world_m`` over ``t_range``.

        Returns ``(edited_cand, info)`` without mutating ``cand`` or ``ctx.data``. Regularization scales
        ``pos_m``, ``rot_rad``, ``joint_rad`` can be scalars or per-axis arrays (0 locks an axis); deltas are
        clipped to actuator bounds, optionally Gaussian-smoothed (``smooth_s``), and quintic-tapered (``ramp_s``).
        """
        from ._kin_hand_geom import fit_hand_landmarks as _fit_hand_landmarks

        return _fit_hand_landmarks(
            self._ctx,
            self,
            cand,
            side,
            geom_ids,
            t_range,
            goal_world_m,
            weight=weight,
            sigma_m=sigma_m,
            pos_m=pos_m,
            rot_rad=rot_rad,
            joint_rad=joint_rad,
            iters=iters,
            smooth_s=smooth_s,
            ramp_s=ramp_s,
        )

    def force_to_ctrl_delta(
        self,
        side: str,
        pos: Any,
        quat: Any,
        ctrl: Any,
        body_ids: Any,
        points_world_m: Any,
        forces_world_n: Any,
        *,
        clip_to_bounds: bool = True,
    ) -> dict[str, np.ndarray]:
        """Pure stateless virtual-work mapping from desired hand-on-world forces to position-servo ``delta_ctrl``.

        Computes ``tau = sum_k J_k^T f_k`` on a private ``MjData`` without IK, stepping physics, or mutating
        ``ctx.data``. Respects compiled ``actuator_gainprm``, ``actuator_biasprm``, ``actuator_gear``,
        ``actuator_forcerange``, and ``actuator_ctrlrange``; returns ``body_ids``, ``actuator_ids``,
        ``delta_ctrl``, ``ctrl_target``, ``joint_torque_nm``, ``clamped_torque_nm``, ``force_saturated``,
        and ``ctrl_saturated``.
        """
        from ._kin_hand_geom import compute_force_to_ctrl_delta as _compute_force_to_ctrl_delta

        return _compute_force_to_ctrl_delta(
            self._ctx.model,
            self._chains,
            side,
            pos,
            quat,
            ctrl,
            body_ids,
            points_world_m,
            forces_world_n,
            clip_to_bounds=clip_to_bounds,
        )

    def all_chain_fidelity(
        self,
        row_or_dense: Any,
        t0: float | None = None,
        t1: float | None = None,
        *,
        max_fk_samples: int | None = None,
    ) -> dict[str, Any]:
        """Compute posture drift for every active chain and partition active vs idle if evaluated."""
        row_or_dense, ss = self._row_series(row_or_dense)
        return unfreeze_for_json(compute_all_chain_fidelity(
            model=self._ctx.model,
            model_meta=self._ctx._static_meta,
            chains=self._chains,
            ref_tracks=self._ctx._ref_tracks,
            row_or_dense=row_or_dense,
            step_series=ss,
            t0=t0,
            t1=t1,
            max_fk_samples=max_fk_samples,
        ))

    def object_reference_track(
        self,
        obj_id: Any,
        *,
        t0: float | None = None,
        t1: float | None = None,
    ) -> dict[str, Any]:
        """Return authoritative reference 6-DoF pose trajectory for ``obj_id``."""
        return resolve_object_reference_track(self._ctx, obj_id, t0=t0, t1=t1)

    def contact_lag(
        self,
        row: Any = 'actual',
        t: float | None = None,
        *,
        t_range: Sequence[float] | None = None,
        times_s: Sequence[float] | None = None,
        side: str | None = None,
    ) -> dict[str, Any]:
        """Measure per-chain commanded-vs-actual joint lag (q_cmd - q_actual) and contact normal forces."""
        return compute_contact_lag(
            self._ctx, self, row=row, t=t, t_range=t_range, times_s=times_s, side=side
        )

    def clearance_map(
        self,
        obj_id: Any,
        side: str | None = None,
        t: float | Sequence[float] | None = None,
        ref: Any = 'actual',
    ) -> Any:
        """Read-only per-chain signed clearance, outward normal, contact force, and joint lag snapshot (``PrimitiveOutcome``)."""
        from ._primitives import compute_clearance_map
        return compute_clearance_map(self._ctx, self, obj_id, side=side, t=t, ref=ref)

    def align_and_preload(
        self,
        cand: Any,
        obj_id: Any,
        chain_ids: Any,
        t_range: Sequence[float],
        preload_n: float | Mapping[str, float] | Sequence[float] = 2.0,
        *,
        clearance_m: float | Mapping[str, float] | Sequence[float] = 0.0,
        track_object: bool = False,
        anchor_t: float | None = None,
        ramp_s: float = 0.05,
    ) -> Any:
        """Align selected chains onto ``obj_id`` and apply physical virtual-work force preload (``EditOutcome``)."""
        from ._primitives import align_and_preload_chains
        return align_and_preload_chains(
            self._ctx,
            self,
            cand,
            obj_id,
            chain_ids,
            t_range,
            preload_n=preload_n,
            clearance_m=clearance_m,
            track_object=track_object,
            anchor_t=anchor_t,
            ramp_s=ramp_s,
        )

    def follow_object_contacts(
        self,
        cand: Candidate | RolloutResult,
        obj_id: Any,
        chain_ids: Any,
        *,
        t_range: Sequence[float],
        anchor_t: float | None = None,
        normal_preload_m: float | Mapping[str, float] | Sequence[float] = 0.0,
        ramp_s: float = 0.05,
        move_wrist: bool = True,
        move_joints: bool = True,
        damping: float = _DLS_DEFAULT_DAMPING,
        max_joint_step_rad: float = _DLS_DEFAULT_MAX_JOINT_STEP_RAD,
        sample_dt_s: float | None = None,
        return_info: bool = False,
    ) -> Candidate | tuple[Candidate, dict[str, Any]]:
        """Co-move active chains (and optionally wrists) along ``obj_id``'s reference 6-DoF trajectory with inward surface-normal preload."""
        from ._primitives import unwrap_candidate
        return solve_object_contact_comotion(
            self._ctx,
            self,
            unwrap_candidate(cand),
            obj_id,
            chain_ids,
            t_range=t_range,
            anchor_t=anchor_t,
            normal_preload_m=normal_preload_m,
            ramp_s=ramp_s,
            move_wrist=move_wrist,
            move_joints=move_joints,
            damping=damping,
            max_joint_step_rad=max_joint_step_rad,
            sample_dt_s=sample_dt_s,
            return_info=return_info,
        )


__all__ = [
    'KinematicsWorkbenchAPI',
    'compute_all_chain_fidelity',
    'discover_active_chains',
]
