"""Contact plan diffing: canonical contact-plan digest, region/anchor matching, and 3-regime classification."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .kinematics_math import quat_wxyz_to_mat3

DEFAULT_POS_TOL_M = 0.015
DEFAULT_NORMAL_TOL_DEG = 60.0
DEFAULT_PENETRATION_DEPTH_M = 0.002
DEFAULT_LOAD_BEARING_FORCE_N = 0.05

_FOUR_COLOR_RGBA = {
    'green': [0.15, 0.85, 0.25, 0.92],
    'yellow': [0.95, 0.82, 0.12, 0.92],
    'red': [0.95, 0.18, 0.18, 0.92],
    'blue': [0.22, 0.55, 0.98, 0.88],
}

_SINGLE_ITEM_HINT_KEYS = (
    'hand_geom', 'geom_a', 'hand_side', 'hand', 'hand_region', 'region',
)


def _to_vec3(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(3)
        return arr if np.all(np.isfinite(arr)) else None
    except (TypeError, ValueError):
        return None


def _to_json_vec(arr: np.ndarray | None) -> list[float] | None:
    if arr is None:
        return None
    return [round(float(x), 6) for x in arr.reshape(-1)]


def _normalize_anchor(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        return [round(float(x), 6) for x in raw.reshape(-1)]
    if isinstance(raw, (list, tuple)):
        out = []
        for x in raw:
            if isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool):
                fx = float(x)
                if not math.isfinite(fx):
                    raise ValueError(f'non-finite numeric value in anchor: {raw!r}')
                out.append(round(fx, 6))
            else:
                out.append(copy.deepcopy(x))
        return out
    return copy.deepcopy(raw)


def _parse_optional_vec3(
    item: Mapping[str, Any],
    keys: tuple[str, ...],
    *,
    item_idx: int,
) -> list[float] | None:
    """Strictly parse an optional finite 3D vector across alias keys; raise ValueError naming exact field on invalid input."""
    parsed: list[tuple[str, list[float]]] = []
    for k in keys:
        if k not in item or item[k] is None:
            continue
        raw = item[k]
        if isinstance(raw, (str, bytes, Mapping, bool, np.bool_)):
            raise ValueError(f'items[{item_idx}].{k} must be a finite 3-element numeric vector, got {raw!r}')
        if isinstance(raw, np.ndarray) and (
            raw.dtype == np.bool_
            or (raw.dtype == object and any(isinstance(el, (bool, np.bool_)) for el in raw.flat))
        ):
            raise ValueError(f'items[{item_idx}].{k} must be a finite 3-element numeric vector (booleans not allowed), got {raw!r}')
        if isinstance(raw, Sequence) and any(isinstance(el, (bool, np.bool_)) for el in raw):
            raise ValueError(f'items[{item_idx}].{k} must be a finite 3-element numeric vector (booleans not allowed), got {raw!r}')
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'items[{item_idx}].{k} must be a finite 3-element numeric vector, got {raw!r}') from exc
        if arr.ndim != 1 or arr.shape != (3,) or not np.all(np.isfinite(arr)):
            raise ValueError(f'items[{item_idx}].{k} must be a finite 3-element numeric vector, got {raw!r}')
        parsed.append((k, [round(float(x), 6) for x in arr]))
    if len(parsed) > 1:
        first_v = parsed[0][1]
        for k2, v2 in parsed[1:]:
            if v2 != first_v:
                raise ValueError(
                    f'items[{item_idx}] has conflicting vector aliases {parsed[0][0]}={first_v!r} vs {k2}={v2!r}'
                )
    return parsed[0][1] if parsed else None


def _resolve_alias_str(item: Mapping[str, Any], keys: tuple[str, ...], *, field_label: str, item_idx: int) -> str | None:
    found: dict[str, str] = {}
    for k in keys:
        if k in item and item[k] is not None:
            raw = item[k]
            if isinstance(raw, (list, tuple, dict, set)):
                raise TypeError(f'plan item {item_idx} field {k!r} must be a string, got {type(raw).__name__}')
            val = str(raw).strip()
            if val:
                found[k] = val
    uniq = set(found.values())
    if len(uniq) > 1:
        raise ValueError(f'plan item {item_idx} has conflicting {field_label} aliases: {found!r}')
    return next(iter(uniq)) if uniq else None


def _resolve_nonneg_float(item: Mapping[str, Any], key: str, *, item_idx: int) -> float | None:
    if key not in item or item[key] is None:
        return None
    raw = item[key]
    if isinstance(raw, bool):
        raise TypeError(f'plan item {item_idx} field {key!r} must be numeric, got bool')
    try:
        fv = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'plan item {item_idx} field {key!r} must be a finite number, got {raw!r}') from exc
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f'plan item {item_idx} field {key!r} must be finite and >= 0, got {raw!r}')
    return fv


def _parse_hand_owner(owner: str) -> tuple[bool, str | None]:
    o = str(owner or '').strip()
    if not o:
        return False, None
    ol = o.lower()
    if ol.startswith('hand:'):
        side = o.split(':', 1)[1].strip() or None
        return True, side
    if ol in ('left', 'right', 'left_hand', 'right_hand'):
        return True, ('left' if 'left' in ol else 'right')
    return False, None


def _clean_entity_label(owner: str, body: str) -> str:
    if owner.startswith('object:'):
        return owner.split(':', 1)[1]
    return owner or body


def _canonical_item_semantics(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        'hand_side': str(item.get('hand_side') or ''),
        'hand_region': str(item.get('hand_region') or ''),
        'hand_geom': str(item.get('hand_geom') or ''),
        'entity': str(item.get('entity') or ''),
        'obj_body': str(item.get('obj_body') or ''),
        'obj_geoms': sorted(set(str(g) for g in (item.get('obj_geoms') or ()) if str(g))),
        'surface_pos_local_m': item.get('surface_pos_local_m'),
        'surface_normal_local': item.get('surface_normal_local'),
        'surface_pos_world_m': item.get('surface_pos_world_m'),
        'surface_normal_world': item.get('surface_normal_world'),
        'anchor': item.get('anchor'),
        'gap_m': round(float(item.get('gap_m') or 0.0), 6),
        'min_force_n': round(float(item['min_force_n']), 6) if item.get('min_force_n') is not None else None,
        'role': str(item.get('role') or 'contact'),
    }


def _digest_from_normalized_items(items: Sequence[Mapping[str, Any]]) -> str | None:
    if not items:
        return None
    rows = [_canonical_item_semantics(it) for it in items]
    rows.sort(key=lambda r: json.dumps(r, sort_keys=True, separators=(',', ':'), allow_nan=False))
    payload = json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def normalize_contact_plan(plan: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Normalize planned contact targets with strict alias validation, region dedup, and 64-hex digest."""
    meta_cdig = None
    meta_cid = None
    meta_plan_id = None
    if isinstance(plan, Mapping):
        container_key = None
        for k in ('items', 'targets', 'contacts', 'relations'):
            if k in plan and plan[k] is not None:
                container_key = k
                break
        if container_key is not None:
            raw_seq = plan[container_key]
            if isinstance(raw_seq, (str, bytes)) or not isinstance(raw_seq, Sequence):
                raise TypeError(f'contact plan {container_key!r} must be a sequence of mappings, got {type(raw_seq).__name__}')
            raw_items: Sequence[Any] = raw_seq
        elif any(k in plan for k in _SINGLE_ITEM_HINT_KEYS):
            raw_items = [plan]
        else:
            raw_items = ()
        meta_cdig = plan.get('compiled_digest')
        meta_cid = plan.get('candidate_id')
        meta_plan_id = plan.get('contact_plan_id')
    elif isinstance(plan, Sequence) and not isinstance(plan, (str, bytes)):
        raw_items = plan
    else:
        raise TypeError('plan must be a mapping or sequence of contact item dicts')

    items: list[dict[str, Any]] = []
    seen_region_keys: set[str] = set()
    collapsed_dup_count = 0

    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, Mapping):
            raise TypeError(f'plan item {idx} must be a mapping')
        it = dict(raw)
        h_geom = _resolve_alias_str(it, ('hand_geom', 'geom_a'), field_label='hand_geom', item_idx=idx)
        h_side = _resolve_alias_str(it, ('hand_side', 'hand'), field_label='hand_side', item_idx=idx)
        h_reg = _resolve_alias_str(it, ('hand_region', 'region'), field_label='hand_region', item_idx=idx)
        if not h_geom and not (h_side and h_reg):
            raise ValueError(
                f'plan item {idx} requires either hand_geom or both hand_side (alias hand) and hand_region (alias region)'
            )

        raw_og_seq = it.get('obj_geoms')
        o_geoms: list[str] = []
        if raw_og_seq is not None:
            if isinstance(raw_og_seq, (str, bytes)) or not isinstance(raw_og_seq, Sequence):
                raise TypeError(f'plan item {idx} field obj_geoms must be a sequence of strings')
            for g in raw_og_seq:
                gs = str(g).strip()
                if gs and gs not in o_geoms:
                    o_geoms.append(gs)

        m_og = _resolve_alias_str(
            it,
            ('matched_obj_geom', 'obj_geom', 'obj_subgeom', 'target_geom', 'geom_b'),
            field_label='obj_geom',
            item_idx=idx,
        )
        if m_og and m_og not in o_geoms:
            o_geoms.insert(0, m_og)

        ent = _resolve_alias_str(
            it,
            ('entity', 'obj_entity', 'object_id', 'object'),
            field_label='entity',
            item_idx=idx,
        )
        if ent and ent.startswith('object:'):
            ent = ent.split(':', 1)[1].strip() or None
        obj_body = _resolve_alias_str(it, ('obj_body',), field_label='obj_body', item_idx=idx)
        gap_m = _resolve_nonneg_float(it, 'gap_m', item_idx=idx)
        eff_gap_m = float(gap_m) if gap_m is not None else 0.0
        min_force_n = _resolve_nonneg_float(it, 'min_force_n', item_idx=idx)

        pos_loc = _parse_optional_vec3(it, ('surface_pos_local_m',), item_idx=idx)
        norm_loc = _parse_optional_vec3(it, ('surface_normal_local',), item_idx=idx)
        pos_w = _parse_optional_vec3(it, ('surface_pos_world_m', 'pos_world_m'), item_idx=idx)
        norm_w = _parse_optional_vec3(it, ('surface_normal_world', 'normal_world'), item_idx=idx)
        anchor = _normalize_anchor(it.get('anchor'))
        has_explicit_anchor = (pos_loc is not None or pos_w is not None)

        norm_item = dict(
            item_idx=len(items),
            raw_item_idx=idx,
            hand_geom=h_geom,
            hand_side=h_side,
            hand_region=h_reg,
            entity=ent,
            obj_body=obj_body,
            obj_body_id=it.get('obj_body_id'),
            matched_obj_geom=m_og,
            obj_geoms=tuple(o_geoms),
            surface_pos_local_m=pos_loc,
            surface_normal_local=norm_loc,
            surface_pos_world_m=pos_w,
            surface_normal_world=norm_w,
            anchor=anchor,
            has_explicit_anchor=has_explicit_anchor,
            gap_m=eff_gap_m,
            min_force_n=min_force_n,
            role=str(it.get('role') or ('near_gap' if eff_gap_m > 0.0 else 'contact')),
        )

        # Collapse identical duplicate functional-region items (including non-geometric anchor labels)
        # so repeating a zone target cannot inflate scores.
        if not has_explicit_anchor:
            sem_for_dedup = dict(_canonical_item_semantics(norm_item))
            sem_for_dedup.pop('anchor', None)
            sem_key = json.dumps(
                sem_for_dedup,
                sort_keys=True,
                separators=(',', ':'),
                allow_nan=False,
            )
            if sem_key in seen_region_keys:
                collapsed_dup_count += 1
                continue
            seen_region_keys.add(sem_key)
        items.append(norm_item)

    cp_digest = _digest_from_normalized_items(items)
    return dict(
        items=items,
        contact_plan_digest=cp_digest,
        contact_plan_digest_short=cp_digest[:16] if cp_digest else None,
        contact_plan_id=str(meta_plan_id).strip() if meta_plan_id else None,
        raw_item_count=len(raw_items),
        collapsed_duplicate_count=collapsed_dup_count,
        compiled_digest=str(meta_cdig).strip() if meta_cdig else None,
        candidate_id=str(meta_cid).strip() if meta_cid else None,
    )


def compute_contact_plan_digest(plan: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> str | None:
    """Single source of truth 64-hex SHA-256 contact-plan semantic digest (independent of candidate identity)."""
    norm = normalize_contact_plan(plan)
    return norm['contact_plan_digest']


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _classify_contact_regime(row: Mapping[str, Any], load_threshold_n: float) -> str:
    fn = _safe_float(row.get('normal_force_n'))
    sd = _safe_float(row.get('signed_distance_m'))
    in_c = row.get('in_contact')
    if (in_c is False and (fn is None or fn <= 0.0)) or (sd is not None and sd > 1e-9 and (fn is None or fn <= 0.0)):
        return 'near_gap'
    if fn is not None and fn >= load_threshold_n:
        return 'load_bearing'
    return 'active_contact'


def _verify_provenance_binding(
    norm_plan: Mapping[str, Any],
    contact_frame_or_rows: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    expected_compiled_digest: str | None,
    actual_compiled_digest: str | None,
    expected_candidate_id: str | None,
    actual_candidate_id: str | None,
) -> tuple[str | None, str | None]:
    obs_cdig = str(contact_frame_or_rows.get('compiled_digest') or '').strip() or None if isinstance(contact_frame_or_rows, Mapping) else None
    obs_cid = str(contact_frame_or_rows.get('candidate_id') or '').strip() or None if isinstance(contact_frame_or_rows, Mapping) else None
    exp_digests = [d for d in (norm_plan.get('compiled_digest'), expected_compiled_digest) if d and str(d).strip()]
    act_digests = [d for d in (obs_cdig, actual_compiled_digest) if d and str(d).strip()]
    if len(set(str(d).strip() for d in exp_digests)) > 1:
        raise ValueError(f'Conflicting expected compiled_digest values: {exp_digests!r}')
    if len(set(str(d).strip() for d in act_digests)) > 1:
        raise ValueError(f'Conflicting actual compiled_digest values: {act_digests!r}')
    if exp_digests and act_digests and str(exp_digests[0]).strip() != str(act_digests[0]).strip():
        raise ValueError(f'compiled_digest mismatch in contact_diff: {exp_digests[0]!r} != {act_digests[0]!r}')
    exp_cids = [c for c in (norm_plan.get('candidate_id'), expected_candidate_id) if c and str(c).strip()]
    act_cids = [c for c in (obs_cid, actual_candidate_id) if c and str(c).strip()]
    if exp_cids and act_cids and str(exp_cids[0]).strip() != str(act_cids[0]).strip():
        raise ValueError(f'candidate_id mismatch in contact_diff: {exp_cids[0]!r} != {act_cids[0]!r}')
    return (str(act_digests[0]).strip() if act_digests else None), (str(act_cids[0]).strip() if act_cids else None)


def _resolve_plan_item_world(item: Mapping[str, Any], model: Any, data: Any) -> tuple[np.ndarray | None, np.ndarray | None, int | None]:
    obj_bid = item.get('obj_body_id')
    if obj_bid is None and model is not None:
        if item.get('obj_body'):
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(item['obj_body'])))
            if bid >= 0:
                obj_bid = bid
        if obj_bid is None and item.get('matched_obj_geom'):
            gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(item['matched_obj_geom'])))
            if gid >= 0:
                obj_bid = int(model.geom_bodyid[gid])
        if obj_bid is None and item.get('entity'):
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(item['entity'])))
            if bid >= 0:
                obj_bid = bid
    pos_local = _to_vec3(item.get('surface_pos_local_m'))
    norm_local = _to_vec3(item.get('surface_normal_local'))
    if model is not None and data is not None and obj_bid is not None and 0 <= int(obj_bid) < int(model.nbody):
        R_o = np.asarray(data.xmat[int(obj_bid)], dtype=np.float64).reshape(3, 3)
        t_o = np.asarray(data.xpos[int(obj_bid)], dtype=np.float64)
        pw = (R_o @ pos_local + t_o) if pos_local is not None else _to_vec3(item.get('surface_pos_world_m'))
        nw = None
        if norm_local is not None:
            nw_raw = R_o @ norm_local
            nm = float(np.linalg.norm(nw_raw))
            if nm > 1e-12:
                nw = nw_raw / nm
        else:
            nw = _to_vec3(item.get('surface_normal_world'))
        return pw, nw, int(obj_bid)
    return _to_vec3(item.get('surface_pos_world_m')), _to_vec3(item.get('surface_normal_world')), (int(obj_bid) if obj_bid is not None else None)


def _extract_row_sides(row: Mapping[str, Any], geom_region_map: Mapping[int, tuple[str, str]], geom_name_region_map: Mapping[str, tuple[str, str]]) -> dict[str, Any] | None:
    ga = str(row.get('geom_a') or '')
    gb = str(row.get('geom_b') or '')
    gia = row.get('geom_id_a')
    gib = row.get('geom_id_b')
    oa = str(row.get('owner_a') or '')
    ob = str(row.get('owner_b') or '')
    ba = str(row.get('body_a') or '')
    bb = str(row.get('body_b') or '')

    a_h, a_side = _parse_hand_owner(oa)
    b_h, b_side = _parse_hand_owner(ob)
    if not a_h and ga in geom_name_region_map:
        a_h, a_side = True, geom_name_region_map[ga][0]
    if not b_h and gb in geom_name_region_map:
        b_h, b_side = True, geom_name_region_map[gb][0]
    if a_h and b_h:
        return dict(kind='hand_self_collision', hand_side=a_side or b_side, hand_geom=ga, obj_geom=gb, obj_owner=ob, obj_body=bb, hand_is_a=True, hand_region=None)
    if not a_h and not b_h:
        return None
    hand_is_a = a_h
    h_side = a_side if hand_is_a else b_side
    h_geom = ga if hand_is_a else gb
    h_gid = gia if hand_is_a else gib
    o_geom = gb if hand_is_a else ga
    o_owner = ob if hand_is_a else oa
    o_body = bb if hand_is_a else ba

    h_reg = str(row.get('hand_region_a' if hand_is_a else 'hand_region_b') or row.get('hand_region') or '').strip() or None
    if h_reg is None and h_gid is not None and int(h_gid) in geom_region_map:
        mapped = geom_region_map[int(h_gid)]
        h_side = h_side or mapped[0]
        h_reg = mapped[1]
    if h_reg is None and h_geom in geom_name_region_map:
        mapped = geom_name_region_map[h_geom]
        h_side = h_side or mapped[0]
        h_reg = mapped[1]

    return dict(
        kind='hand_target',
        hand_side=h_side,
        hand_region=h_reg,
        hand_geom=h_geom,
        obj_geom=o_geom,
        obj_owner=o_owner,
        obj_body=o_body,
        obj_entity=_clean_entity_label(o_owner, o_body),
        hand_is_a=hand_is_a,
    )


def _row_matches_plan_constraints(
    it: Mapping[str, Any],
    ent: Mapping[str, Any],
    *,
    pw_plan: np.ndarray | None,
    nw_plan: np.ndarray | None,
    allowed_g: set[str],
    is_gap_target: bool,
    include_near: bool,
    eff_pos_tol: float,
    eff_norm_tol: float,
) -> tuple[bool, float]:
    if not include_near and ent['regime'] == 'near_gap' and not is_gap_target:
        return False, math.inf
    if it['hand_geom']:
        if ent['hand_geom'] != it['hand_geom']:
            return False, math.inf
        if it['hand_side'] and ent['hand_side'] and ent['hand_side'] != it['hand_side']:
            return False, math.inf
    else:
        # Fail closed when hand_side or hand_region is missing on candidate row!
        if not ent['hand_side'] or not ent['hand_region']:
            return False, math.inf
        if it['hand_side'] and ent['hand_side'] != it['hand_side']:
            return False, math.inf
        if it['hand_region'] and ent['hand_region'] != it['hand_region']:
            return False, math.inf
    if allowed_g and ent['obj_geom'] not in allowed_g:
        return False, math.inf
    if it['obj_body'] and ent['obj_body'] != it['obj_body'] and ent['obj_entity'] != it['obj_body']:
        return False, math.inf
    if it['entity'] and ent['obj_entity'] != it['entity'] and ent['obj_body'] != it['entity'] and ent['obj_geom'] != it['entity']:
        return False, math.inf

    row = ent['row']
    if is_gap_target:
        if ent['regime'] != 'near_gap':
            return False, math.inf
        sd_v = _safe_float(row.get('signed_distance_m'))
        if sd_v is None or abs(sd_v - it['gap_m']) > eff_pos_tol:
            return False, math.inf
    else:
        if ent['regime'] == 'near_gap':
            return False, math.inf

    act_pw = _to_vec3(row.get('position_world_m'))
    pos_err = float(np.linalg.norm(act_pw - pw_plan)) if (act_pw is not None and pw_plan is not None) else 0.0
    if pos_err > eff_pos_tol:
        return False, math.inf

    act_nw = _to_vec3(row.get('normal_world'))
    if nw_plan is not None and act_nw is not None and np.linalg.norm(act_nw) > 1e-12:
        u_n = act_nw / float(np.linalg.norm(act_nw))
        obj_out = (-u_n) if ent['hand_is_a'] else u_n
        n_err = math.degrees(math.acos(float(np.clip(np.dot(obj_out, nw_plan), -1.0, 1.0))))
        if n_err > eff_norm_tol:
            return False, math.inf

    return True, pos_err


def diff_contacts(
    plan: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    contact_frame_or_rows: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
    lookup: Mapping[str, Any] | None = None,
    expected_compiled_digest: str | None = None,
    actual_compiled_digest: str | None = None,
    expected_candidate_id: str | None = None,
    actual_candidate_id: str | None = None,
    pos_tol_m: float | None = None,
    normal_tol_deg: float | None = None,
    penetration_depth_m: float | None = None,
    load_bearing_force_n: float = DEFAULT_LOAD_BEARING_FORCE_N,
    include_near: bool = True,
) -> dict[str, Any]:
    """Compare planned contacts against measured rows with region/anchor matching, force checks & provenance safety."""
    norm_plan = normalize_contact_plan(plan)
    bound_digest, bound_cid = _verify_provenance_binding(
        norm_plan,
        contact_frame_or_rows,
        expected_compiled_digest=expected_compiled_digest,
        actual_compiled_digest=actual_compiled_digest,
        expected_candidate_id=expected_candidate_id,
        actual_candidate_id=actual_candidate_id,
    )

    if isinstance(contact_frame_or_rows, Mapping):
        raw_rows = list(contact_frame_or_rows.get('contacts') or ()) + list(contact_frame_or_rows.get('near_pairs') or ())
    elif isinstance(contact_frame_or_rows, Sequence) and not isinstance(contact_frame_or_rows, (str, bytes)):
        raw_rows = list(contact_frame_or_rows)
    else:
        raise TypeError('contact_frame_or_rows must be a Mapping or Sequence of contact dicts')

    geom_region_map = dict((lookup or {}).get('geom_region_map') or {})
    gnames = dict((lookup or {}).get('geom_names') or {})
    geom_name_region_map: dict[str, tuple[str, str]] = {
        str(gnames[gid]): tuple(val)
        for gid, val in geom_region_map.items()
        if gid in gnames and gnames[gid]
    }

    eff_pos_tol = float(pos_tol_m) if pos_tol_m is not None else DEFAULT_POS_TOL_M
    eff_norm_tol = float(normal_tol_deg) if normal_tol_deg is not None else DEFAULT_NORMAL_TOL_DEG
    eff_pen_depth = abs(float(penetration_depth_m)) if penetration_depth_m is not None else DEFAULT_PENETRATION_DEPTH_M
    eff_load_n = float(load_bearing_force_n)

    classified_rows: list[dict[str, Any]] = []
    near_gap_rows: list[dict[str, Any]] = []
    active_contact_rows: list[dict[str, Any]] = []
    load_bearing_rows: list[dict[str, Any]] = []
    self_collisions: list[dict[str, Any]] = []
    penetrations: list[dict[str, Any]] = []

    for r in raw_rows:
        if not isinstance(r, Mapping):
            continue
        regime = _classify_contact_regime(r, eff_load_n)
        sides = _extract_row_sides(r, geom_region_map, geom_name_region_map)
        if sides is None:
            continue
        if sides['kind'] == 'hand_self_collision':
            self_collisions.append(dict(r, regime=regime))
            continue
        sd_val = _safe_float(r.get('signed_distance_m'))
        if sd_val is not None and (-sd_val) > eff_pen_depth:
            penetrations.append(dict(r, **sides, regime=regime, depth_m=round(-sd_val, 6)))
        entry = dict(row=r, regime=regime, **sides)
        classified_rows.append(entry)
        if regime == 'near_gap':
            near_gap_rows.append(entry)
        elif regime == 'load_bearing':
            load_bearing_rows.append(entry)
        else:
            active_contact_rows.append(entry)

    established: list[dict[str, Any]] = []
    near_gap_matches: list[dict[str, Any]] = []
    active_contact_matches: list[dict[str, Any]] = []
    load_bearing_matches: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    unexpected_extra: list[dict[str, Any]] = []
    render_markers: list[dict[str, Any]] = []
    matched_row_indices: set[int] = set()

    # Match explicit point-anchor items first (1-to-1 within pos_tol_m), then functional region items (zone-level).
    ordered_items = [it for it in norm_plan['items'] if it.get('has_explicit_anchor')] + [
        it for it in norm_plan['items'] if not it.get('has_explicit_anchor')
    ]

    for it in ordered_items:
        pw_plan, nw_plan, _ = _resolve_plan_item_world(it, model, data)
        allowed_g = set(it['obj_geoms'])
        is_gap_target = it['gap_m'] > 0.0
        min_req_fn = it.get('min_force_n')

        candidates: list[tuple[int, dict[str, Any], float]] = []
        for idx, ent in enumerate(classified_rows):
            if idx in matched_row_indices:
                continue
            ok, pos_err = _row_matches_plan_constraints(
                it,
                ent,
                pw_plan=pw_plan,
                nw_plan=nw_plan,
                allowed_g=allowed_g,
                is_gap_target=is_gap_target,
                include_near=include_near,
                eff_pos_tol=eff_pos_tol,
                eff_norm_tol=eff_norm_tol,
            )
            if ok:
                candidates.append((idx, ent, pos_err))

        if it.get('has_explicit_anchor'):
            # Explicit point anchor: 1-to-1 closest match within pos_tol_m; when min_force_n is
            # specified on a contact target, prefer the closest candidate meeting min_force_n so a
            # closer weak contact never hides a valid loaded contact inside pos_tol_m.
            best = None
            if candidates:
                if (not is_gap_target) and (min_req_fn is not None):
                    force_ok = [
                        c for c in candidates
                        if ((_safe_float(c[1]['row'].get('normal_force_n')) or 0.0) + 1e-9 >= float(min_req_fn))
                    ]
                    best = min(force_ok, key=lambda t: t[2]) if force_ok else min(candidates, key=lambda t: t[2])
                else:
                    best = min(candidates, key=lambda t: t[2])
            if best is not None:
                best_idx, best_entry, best_err = best
                obs_fn = _safe_float(best_entry['row'].get('normal_force_n')) or 0.0
                obs_pw_v = _to_vec3(best_entry['row'].get('position_world_m'))
                rec_pw_v = obs_pw_v if obs_pw_v is not None else pw_plan
                if (not is_gap_target) and (min_req_fn is not None) and (obs_fn + 1e-9 < float(min_req_fn)):
                    matched_row_indices.add(best_idx)
                    miss_rec = dict(
                        plan_index=it['item_idx'],
                        hand_side=it['hand_side'] or best_entry['hand_side'],
                        hand_region=it['hand_region'] or best_entry['hand_region'],
                        hand_geom=it['hand_geom'] or best_entry['hand_geom'],
                        obj_geom=it['matched_obj_geom'] or best_entry['obj_geom'],
                        entity=it['entity'] or best_entry['obj_entity'],
                        gap_m=it['gap_m'],
                        reason='below_min_force_n',
                        required_min_force_n=round(float(min_req_fn), 6),
                        observed_normal_force_n=round(obs_fn, 6),
                        contact_point_count=1,
                        pos_world_m=_to_json_vec(rec_pw_v),
                    )
                    missing.append(miss_rec)
                    render_markers.append(dict(kind='missing', color='yellow', rgba=list(_FOUR_COLOR_RGBA['yellow']), **miss_rec))
                    continue

                matched_row_indices.add(best_idx)
                best_regime = best_entry['regime']
                rec = dict(
                    plan_index=it['item_idx'],
                    match_mode='point_anchor',
                    hand_side=best_entry['hand_side'],
                    hand_region=best_entry['hand_region'],
                    hand_geom=best_entry['hand_geom'],
                    obj_geom=best_entry['obj_geom'],
                    entity=best_entry['obj_entity'],
                    regime=best_regime,
                    pos_error_m=round(best_err, 6),
                    contact_point_count=1,
                    normal_force_n=best_entry['row'].get('normal_force_n'),
                    total_normal_force_n=round(obs_fn, 6),
                    peak_normal_force_n=round(obs_fn, 6),
                    signed_distance_m=best_entry['row'].get('signed_distance_m'),
                    pos_world_m=_to_json_vec(rec_pw_v),
                    point_positions_world_m=[_to_json_vec(rec_pw_v)] if rec_pw_v is not None else [],
                )
                if best_regime == 'near_gap':
                    near_gap_matches.append(rec)
                    render_markers.append(dict(kind='near_gap', color='blue', rgba=list(_FOUR_COLOR_RGBA['blue']), **rec))
                else:
                    established.append(rec)
                    if best_regime == 'load_bearing':
                        load_bearing_matches.append(rec)
                    else:
                        active_contact_matches.append(rec)
                    render_markers.append(dict(kind='established', color='green', rgba=list(_FOUR_COLOR_RGBA['green']), **rec))
            else:
                miss_rec = dict(
                    plan_index=it['item_idx'],
                    hand_side=it['hand_side'],
                    hand_region=it['hand_region'],
                    hand_geom=it['hand_geom'],
                    obj_geom=it['matched_obj_geom'],
                    entity=it['entity'],
                    gap_m=it['gap_m'],
                    required_min_force_n=round(float(min_req_fn), 6) if min_req_fn is not None else None,
                    pos_world_m=_to_json_vec(pw_plan),
                )
                missing.append(miss_rec)
                render_markers.append(dict(kind='missing', color='yellow', rgba=list(_FOUR_COLOR_RGBA['yellow']), **miss_rec))
            continue

        # Functional region item: aggregate ALL discrete contact points in this planned zone.
        if candidates:
            for idx, _ent, _err in candidates:
                matched_row_indices.add(idx)

            forces = [float(_safe_float(ent['row'].get('normal_force_n')) or 0.0) for _, ent, _ in candidates]
            total_fn = float(sum(forces))
            peak_fn = float(max(forces)) if forces else 0.0
            # Representative row: highest normal force for contacts, closest signed_distance for gap targets.
            if is_gap_target:
                rep_idx, rep_ent, rep_err = min(
                    candidates,
                    key=lambda t: abs(float(_safe_float(t[1]['row'].get('signed_distance_m')) or 0.0) - it['gap_m']),
                )
            else:
                rep_idx, rep_ent, rep_err = max(
                    candidates,
                    key=lambda t: (float(_safe_float(t[1]['row'].get('normal_force_n')) or 0.0), -t[2]),
                )
            del rep_idx

            pts_world: list[list[float]] = []
            for _, ent, _ in candidates:
                pv = _to_vec3(ent['row'].get('position_world_m'))
                if pv is not None:
                    jv = _to_json_vec(pv)
                    if jv is not None:
                        pts_world.append(jv)

            if pts_world:
                mean_pw = [round(float(x), 6) for x in np.mean(np.asarray(pts_world, dtype=np.float64), axis=0)]
            else:
                mean_pw = _to_json_vec(pw_plan)

            matched_h_geoms = sorted({str(ent['hand_geom']) for _, ent, _ in candidates if ent.get('hand_geom')})
            matched_o_geoms = sorted({str(ent['obj_geom']) for _, ent, _ in candidates if ent.get('obj_geom')})

            if (not is_gap_target) and (min_req_fn is not None) and (total_fn + 1e-9 < float(min_req_fn)):
                miss_rec = dict(
                    plan_index=it['item_idx'],
                    hand_side=it['hand_side'] or rep_ent['hand_side'],
                    hand_region=it['hand_region'] or rep_ent['hand_region'],
                    hand_geom=it['hand_geom'] or rep_ent['hand_geom'],
                    obj_geom=it['matched_obj_geom'] or rep_ent['obj_geom'],
                    entity=it['entity'] or rep_ent['obj_entity'],
                    gap_m=it['gap_m'],
                    reason='below_min_force_n',
                    required_min_force_n=round(float(min_req_fn), 6),
                    observed_normal_force_n=round(total_fn, 6),
                    peak_normal_force_n=round(peak_fn, 6),
                    contact_point_count=len(candidates),
                    matched_hand_geoms=matched_h_geoms,
                    matched_obj_geoms=matched_o_geoms,
                    pos_world_m=mean_pw,
                    point_positions_world_m=pts_world,
                )
                missing.append(miss_rec)
                render_markers.append(dict(kind='missing', color='yellow', rgba=list(_FOUR_COLOR_RGBA['yellow']), **miss_rec))
                continue

            if is_gap_target:
                zone_regime = 'near_gap'
            elif total_fn >= eff_load_n or any(ent['regime'] == 'load_bearing' for _, ent, _ in candidates):
                zone_regime = 'load_bearing'
            else:
                zone_regime = 'active_contact'

            rec = dict(
                plan_index=it['item_idx'],
                match_mode='functional_region',
                hand_side=rep_ent['hand_side'],
                hand_region=rep_ent['hand_region'],
                hand_geom=rep_ent['hand_geom'],
                obj_geom=rep_ent['obj_geom'],
                entity=rep_ent['obj_entity'],
                regime=zone_regime,
                pos_error_m=round(rep_err, 6),
                contact_point_count=len(candidates),
                normal_force_n=round(total_fn, 6),
                total_normal_force_n=round(total_fn, 6),
                peak_normal_force_n=round(peak_fn, 6),
                point_normal_forces_n=[round(f, 6) for f in forces],
                matched_hand_geoms=matched_h_geoms,
                matched_obj_geoms=matched_o_geoms,
                signed_distance_m=rep_ent['row'].get('signed_distance_m'),
                pos_world_m=mean_pw,
                point_positions_world_m=pts_world,
            )
            if zone_regime == 'near_gap':
                near_gap_matches.append(rec)
                render_markers.append(dict(kind='near_gap', color='blue', rgba=list(_FOUR_COLOR_RGBA['blue']), **rec))
            else:
                established.append(rec)
                if zone_regime == 'load_bearing':
                    load_bearing_matches.append(rec)
                else:
                    active_contact_matches.append(rec)
                render_markers.append(dict(kind='established', color='green', rgba=list(_FOUR_COLOR_RGBA['green']), **rec))
        else:
            miss_rec = dict(
                plan_index=it['item_idx'],
                hand_side=it['hand_side'],
                hand_region=it['hand_region'],
                hand_geom=it['hand_geom'],
                obj_geom=it['matched_obj_geom'],
                entity=it['entity'],
                gap_m=it['gap_m'],
                required_min_force_n=round(float(min_req_fn), 6) if min_req_fn is not None else None,
                pos_world_m=_to_json_vec(pw_plan),
            )
            missing.append(miss_rec)
            render_markers.append(dict(kind='missing', color='yellow', rgba=list(_FOUR_COLOR_RGBA['yellow']), **miss_rec))

    # Preserve original plan_index order in established/missing lists for deterministic reporting.
    established.sort(key=lambda r: int(r.get('plan_index', 0)))
    missing.sort(key=lambda r: int(r.get('plan_index', 0)))
    near_gap_matches.sort(key=lambda r: int(r.get('plan_index', 0)))
    active_contact_matches.sort(key=lambda r: int(r.get('plan_index', 0)))
    load_bearing_matches.sort(key=lambda r: int(r.get('plan_index', 0)))

    for idx, ent in enumerate(classified_rows):
        if idx in matched_row_indices or ent['regime'] == 'near_gap':
            continue
        extra_rec = dict(
            hand_side=ent['hand_side'],
            hand_region=ent['hand_region'],
            hand_geom=ent['hand_geom'],
            obj_geom=ent['obj_geom'],
            entity=ent['obj_entity'],
            regime=ent['regime'],
            normal_force_n=ent['row'].get('normal_force_n'),
            pos_world_m=_to_json_vec(_to_vec3(ent['row'].get('position_world_m'))),
        )
        unexpected_extra.append(extra_rec)
        render_markers.append(dict(kind='unexpected_extra', color='red', rgba=list(_FOUR_COLOR_RGBA['red']), **extra_rec))

    return dict(
        schema='trajectory.contact_diff.v2',
        contact_plan_digest=norm_plan['contact_plan_digest'],
        contact_plan_digest_short=norm_plan['contact_plan_digest_short'],
        collapsed_duplicate_items=norm_plan['collapsed_duplicate_count'],
        compiled_digest=bound_digest,
        candidate_id=bound_cid,
        established=established,
        missing=missing,
        unexpected_extra=unexpected_extra,
        penetrations=penetrations,
        self_collisions=self_collisions,
        regimes=dict(
            near_gap=near_gap_matches,
            active_contact=active_contact_matches,
            load_bearing=load_bearing_matches,
            observed_counts=dict(
                near_gap=len(near_gap_rows),
                active_contact=len(active_contact_rows),
                load_bearing=len(load_bearing_rows),
            ),
        ),
        render_markers=render_markers,
    )


__all__ = [
    'DEFAULT_LOAD_BEARING_FORCE_N',
    'DEFAULT_NORMAL_TOL_DEG',
    'DEFAULT_PENETRATION_DEPTH_M',
    'DEFAULT_POS_TOL_M',
    'compute_contact_plan_digest',
    'diff_contacts',
    'normalize_contact_plan',
]
