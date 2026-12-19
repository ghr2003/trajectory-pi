"""High-SNR, sub-second physical lookahead primitives shared by Pass 1 and Pass 2."""
from __future__ import annotations

import json, math, re, time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = 'pass1.risk_clues.v1'
_DISABLE_CONTACT = int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT) | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
_FILTER_PARENT = int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
_UNBOUNDED = (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD))
_PINNED_CAVEAT = (
    'Objects are kinematically pinned to reference poses during kinematic_object_pd (qvel=0, zero external forces). '
    'Exposes sustained force/penetration/wrist hazards only; does NOT prove unaided grasp feasibility and never '
    'treats pinned-object missing loads as grasp failure.'
)
_MAX_UNAIDED_STEPS, _TOP_K = 6000, 12
_CANONICAL_DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm', 'other')
_FINGER_ORDER = ('thumb', 'index', 'ring', 'pinky', 'middle')
_DIGIT_REGEX = {
    'thumb': re.compile(r'(?:thumb|pollex|(?:^|[_\-.\s])th(?:\d+|base|hub|prox|proximal|mid|middle|dist|distal|tip|pad|knuckle|metacarp|mc|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'index': re.compile(r'(?:index|(?:^|[_\-.\s])ff(?:\d+|base|knuckle|prox|proximal|mid|middle|dist|distal|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'ring': re.compile(r'(?:(?:^|[^a-z])ring|(?:^|[_\-.\s])rf(?:\d+|base|knuckle|prox|proximal|mid|middle|dist|distal|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'pinky': re.compile(r'(?:pinky|pinkie|(?:^|[^a-z])little|(?:^|[_\-.\s])lf(?:\d+|base|knuckle|prox|proximal|mid|middle|dist|distal|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'middle': re.compile(r'(?:(?:^|[^a-z])middle|(?:^|[_\-.\s])mf(?:\d+|base|knuckle|prox|proximal|mid|middle|dist|distal|tip|pad|pp|mp|dp)?(?:$|[_\-.\s]))'),
    'palm': re.compile(r'(?:palm|metacarp|wrist)'),
}
_CAMEL_RE = re.compile(r'([a-z0-9])([A-Z])')


def build_collision_filter(model: mujoco.MjModel) -> Callable[[int, int], bool]:
    """Return MuJoCo rigid geom-pair collision eligibility predicate (g1, g2) -> bool."""
    ngeom, dflags = int(model.ngeom), int(model.opt.disableflags)
    disabled, fparent = bool(dflags & _DISABLE_CONTACT), not bool(dflags & _FILTER_PARENT)
    body_id, gtype = tuple(map(int, model.geom_bodyid)), tuple(map(int, model.geom_type))
    ctype, caff = tuple(map(int, model.geom_contype)), tuple(map(int, model.geom_conaffinity))
    parent_id, weld_id = tuple(map(int, model.body_parentid)), tuple(map(int, model.body_weldid))
    excluded = frozenset(map(int, model.exclude_signature))
    explicit = frozenset((a, b) if a < b else (b, a) for a, b in zip(map(int, model.pair_geom1), map(int, model.pair_geom2)))

    def _eligible(g1: int, g2: int) -> bool:
        g1, g2 = int(g1), int(g2)
        if disabled or g1 == g2 or not (0 <= g1 < ngeom and 0 <= g2 < ngeom):
            return False
        b1, b2 = body_id[g1], body_id[g2]
        if b1 == b2 or (gtype[g1] in _UNBOUNDED and gtype[g2] in _UNBOUNDED):
            return False
        if ((g1, g2) if g1 < g2 else (g2, g1)) in explicit:
            return True
        w1, w2 = weld_id[b1], weld_id[b2]
        if w1 == w2 or (fparent and w1 != 0 and w2 != 0 and (
            w1 == weld_id[parent_id[w2]] or w2 == weld_id[parent_id[w1]] or parent_id[b1] == b2 or parent_id[b2] == b1
        )):
            return False
        lo, hi = (b1, b2) if b1 < b2 else (b2, b1)
        return (((lo << 16) + hi) not in excluded) and bool((ctype[g1] & caff[g2]) or (ctype[g2] & caff[g1]))

    return _eligible


def _gname(m: mujoco.MjModel, g: int) -> str:
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f'geom:{int(g)}'


def _norm_token_str(name: str) -> str:
    return _CAMEL_RE.sub(r'\1_\2', str(name or '')).lower()


def _normalize_digit_label(raw: str | None) -> str | None:
    if not raw:
        return None
    low = _norm_token_str(raw).strip()
    if low in _CANONICAL_DIGITS:
        return low
    for d in _FINGER_ORDER:
        if _DIGIT_REGEX[d].search(low):
            return d
    if _DIGIT_REGEX['palm'].search(low):
        return 'palm'
    return None


def _infer_hand_geom_digit(model: mujoco.MjModel, gid: int, root_body_id: int) -> str:
    """Infer canonical hand digit label from geom and body chain names (hardware-agnostic)."""
    bid = int(model.geom_bodyid[gid])
    gname = _norm_token_str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)) or '')
    chain_names: list[str] = [gname] if gname else []
    palm_names: list[str] = [gname] if gname else []
    geom_weld = int(model.body_weldid[bid])
    cur = bid
    visited: set[int] = set()
    while cur > 0 and cur not in visited:
        visited.add(cur)
        bname = _norm_token_str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, cur) or '')
        if bname:
            chain_names.append(bname)
            if cur == bid or int(model.body_weldid[cur]) == geom_weld:
                palm_names.append(bname)
        if cur == root_body_id:
            break
        cur = int(model.body_parentid[cur])
    for txt in chain_names:
        for d in _FINGER_ORDER:
            if _DIGIT_REGEX[d].search(txt):
                return d
    for txt in palm_names:
        if _DIGIT_REGEX['palm'].search(txt):
            return 'palm'
    return 'other'


def _extract_contract_geom_digits(
    model: mujoco.MjModel,
    hand_sides: Sequence[str],
    whole_hand_contract: Mapping[str, Any] | None,
) -> dict[int, tuple[str, str]]:
    """Extract (side, fine_digit) per geom from whole_hand_contract if available."""
    out: dict[int, tuple[str, str]] = {}
    if not isinstance(whole_hand_contract, Mapping):
        return out
    ngeom = int(model.ngeom)
    sides_sorted = sorted((str(s) for s in hand_sides), key=len, reverse=True)

    def _assign(gids: Sequence[Any], gnames: Sequence[Any], side: str, digit: str) -> None:
        for raw_g in gids:
            try:
                g = int(raw_g)
            except (TypeError, ValueError):
                continue
            if 0 <= g < ngeom:
                out[g] = (side, digit)
        for raw_n in gnames:
            if raw_n:
                g = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(raw_n)))
                if 0 <= g < ngeom:
                    out[g] = (side, digit)

    policy = whole_hand_contract.get('contact_role_policy')
    regions = policy.get('regions') if isinstance(policy, Mapping) else None
    if isinstance(regions, Mapping):
        for rkey, rspec in regions.items():
            if not isinstance(rspec, Mapping):
                continue
            side = rspec.get('side') or rspec.get('hand')
            raw_digit = rspec.get('digit') or rspec.get('region')
            rk = str(rkey)
            if not side:
                for s in sides_sorted:
                    if rk.startswith(s + '_') or rk.startswith(s + ':'):
                        side = s
                        if not raw_digit:
                            raw_digit = rk[len(s) + 1:]
                        break
            if not side:
                continue
            digit = _normalize_digit_label(str(raw_digit or rk))
            if digit is None:
                continue
            _assign(rspec.get('geom_ids') or (), rspec.get('geom_names') or (), str(side), digit)

    emb = whole_hand_contract.get('robot_embodiment')
    emb_hands = emb.get('hands') if isinstance(emb, Mapping) else None
    if isinstance(emb_hands, Mapping):
        for side, hspec in emb_hands.items():
            if not isinstance(hspec, Mapping):
                continue
            surfs = hspec.get('contact_surfaces')
            if not isinstance(surfs, Mapping):
                continue
            for rname, surf in surfs.items():
                if not isinstance(surf, Mapping):
                    continue
                digit = _normalize_digit_label(str(rname))
                if digit is None:
                    continue
                gnames = list(surf.get('collision_geom_names') or ())
                gids = list(surf.get('geom_ids') or ())
                clinks = surf.get('collision_links')
                if isinstance(clinks, Mapping):
                    for lspec in clinks.values():
                        if isinstance(lspec, Mapping):
                            gnames.extend(lspec.get('collision_geom_names') or ())
                            gids.extend(lspec.get('geom_ids') or ())
                for raw_g in gids:
                    try:
                        g = int(raw_g)
                    except (TypeError, ValueError):
                        continue
                    if 0 <= g < ngeom and g not in out:
                        out[g] = (str(side), digit)
                for raw_n in gnames:
                    if raw_n:
                        g = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(raw_n)))
                        if 0 <= g < ngeom and g not in out:
                            out[g] = (str(side), digit)
    return out


def _req_id(m: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    if (idx := int(mujoco.mj_name2id(m, kind, str(name)))) < 0:
        raise ValueError(f'Unknown MuJoCo {kind.name}: {name!r}')
    return idx


def _norm_quat(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / np.maximum(n, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))


def _restore_state(m: mujoco.MjModel, d: mujoco.MjData, state: np.ndarray) -> None:
    arr = np.asarray(state, np.float64).ravel()
    ni, nf = int(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)), int(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_resetData(m, d)
    if arr.size not in (ni, nf):
        raise ValueError(f'state length {arr.size} matches neither mjSTATE_INTEGRATION ({ni}) nor mjSTATE_FULLPHYSICS ({nf})')
    mujoco.mj_setState(m, d, arr, mujoco.mjtState.mjSTATE_INTEGRATION if arr.size == ni else mujoco.mjtState.mjSTATE_FULLPHYSICS)
    d.xfrc_applied[:] = d.qfrc_applied[:] = 0.0


def resolve_hand_and_object_bindings(
    model: mujoco.MjModel, config_model: Mapping[str, Any],
    whole_hand_contract: Mapping[str, Any] | None = None, retarget_joint_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Resolve hands, objects, actuators, retarget columns, and collision geom owners."""
    cfg = config_model['model'] if ('hands' not in config_model and isinstance(config_model.get('model'), Mapping)) else config_model
    explicit = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
    collidable = [g for g in range(int(model.ngeom)) if int(model.geom_contype[g]) or int(model.geom_conaffinity[g]) or g in explicit]
    rt_idx = {str(n): i for i, n in enumerate(retarget_joint_names)} if retarget_joint_names is not None else None
    c_ents = (whole_hand_contract or {}).get('entities', {}) if isinstance(whole_hand_contract, Mapping) else {}
    hand_info, obj_info, geom_owner, claimed, rt_cursor = [], [], {}, set(), 0

    def _sub(bname: str, fj_name: Any):
        bid = _req_id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        s = {bid}
        for b in range(bid + 1, int(model.nbody)):
            if int(model.body_parentid[b]) in s:
                s.add(b)
        claimed.update(s)
        fj = (_req_id(model, mujoco.mjtObj.mjOBJ_JOINT, str(fj_name)) if fj_name
              else next((j for j in range(int(model.njnt)) if int(model.jnt_bodyid[j]) == bid and int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)), -1))
        return bid, sorted(s), fj, [g for g in collidable if int(model.geom_bodyid[g]) in s]

    for h in cfg.get('hands', ()):
        side, root = str(h['side']), str(h['root_body'])
        bid, bids, fj, gids = _sub(root, h.get('free_joint'))
        mname = str(h.get('mocap_body') or h.get('wrist_driver') or '')
        mid = int(model.body_mocapid[_req_id(model, mujoco.mjtObj.mjOBJ_BODY, mname)]) if mname else -1
        jnames = [str(n) for n in h.get('joint_names', ())]
        jids = [_req_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnames]
        aids = [_req_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(n)) for n in h.get('actuator_names', jnames)]
        rt_cols = [rt_idx[n] for n in jnames] if (rt_idx is not None and all(n in rt_idx for n in jnames)) else list(range(rt_cursor, rt_cursor + len(jids)))
        rt_cursor += len(jids)
        geom_owner.update({g: ('hand', side) for g in gids})
        hand_info.append(dict(
            side=side, root_body=root, body_id=bid, body_ids=bids, free_jid=fj, mocap_body=mname, mocap_id=mid,
            free_qadr=int(model.jnt_qposadr[fj]) if fj >= 0 else -1, free_dadr=int(model.jnt_dofadr[fj]) if fj >= 0 else -1,
            joint_names=jnames, jids=jids, aids=aids, rt_cols=rt_cols,
            qadr=[int(model.jnt_qposadr[j]) for j in jids], dadr=[int(model.jnt_dofadr[j]) for j in jids], geom_ids=gids,
        ))
    for o in cfg.get('objects', ()):
        oid, bname = str(o['id']), str(o.get('body') or o.get('body_name'))
        bid, bids, fj, gids = _sub(bname, o.get('free_joint'))
        gids = gids or ([int(g) for g in c_ents[oid].get('geom_ids', ())] if isinstance(c_ents.get(oid), Mapping) else [])
        geom_owner.update({g: ('obj', oid) for g in gids})
        obj_info.append(dict(id=oid, body=bname, body_id=bid, body_ids=bids, free_jid=fj, geom_ids=gids,
                             qadr=int(model.jnt_qposadr[fj]) if fj >= 0 else -1, dadr=int(model.jnt_dofadr[fj]) if fj >= 0 else -1))
    sup_ids = [gid for n in cfg.get('support_geoms', ()) if (gid := int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(n)))) >= 0]
    static_set = set(sup_ids)
    for ename, espec in c_ents.items():
        if isinstance(espec, Mapping) and espec.get('kind') == 'static':
            for g in map(int, espec.get('geom_ids', ())):
                static_set.add(g)
                geom_owner.setdefault(g, ('static', str(ename)))
    for g in collidable:
        if int(model.geom_bodyid[g]) not in claimed and int(model.body_weldid[int(model.geom_bodyid[g])]) == 0:
            static_set.add(g)
            geom_owner.setdefault(g, ('static', _gname(model, g)))
    static_ids = sorted(static_set)
    hand_sides = [h['side'] for h in hand_info]
    geom_digit = _extract_contract_geom_digits(model, hand_sides, whole_hand_contract)
    for h in hand_info:
        for g in h['geom_ids']:
            if g not in geom_digit:
                geom_digit[g] = (h['side'], _infer_hand_geom_digit(model, g, h['body_id']))
    return dict(
        hand_info=hand_info, obj_info=obj_info, hand_sides=hand_sides, obj_ids=[o['id'] for o in obj_info],
        static_geom_ids=static_ids, support_geom_ids=sorted(set(sup_ids or static_ids)), geom_owner=geom_owner,
        geom_digit=geom_digit,
        retarget_dim=int(len(retarget_joint_names) if retarget_joint_names is not None else rt_cursor),
        n_hands=len(hand_info), n_objs=len(obj_info),
    )


def _poses_to_pq(poses: np.ndarray, n_t: int, n_it: int, label: str) -> tuple[np.ndarray, np.ndarray]:
    if n_it == 0:
        return np.zeros((n_t, 0, 3)), np.zeros((n_t, 0, 4))
    arr = np.asarray(poses, np.float64)
    if arr.ndim == 4 and arr.shape == (n_t, n_it, 4, 4):
        return arr[:, :, :3, 3].copy(), _norm_quat(Rotation.from_matrix(arr[:, :, :3, :3].reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(n_t, n_it, 4))
    if arr.ndim == 3 and arr.shape == (n_t, n_it, 7):
        return arr[:, :, :3].copy(), _norm_quat(arr[:, :, 3:7].copy())
    raise ValueError(f'{label} expected ({n_t}, {n_it}, 4, 4) or ({n_t}, {n_it}, 7), got {arr.shape}')


def _map_q_to_ctrl(m: mujoco.MjModel, bindings: Mapping[str, Any], q_cmds: np.ndarray, n_t: int, base: np.ndarray) -> np.ndarray:
    nu, out = int(m.nu), np.repeat(np.asarray(base, np.float64)[None, :int(m.nu)], n_t, axis=0)
    if nu == 0:
        return out
    q = np.asarray(q_cmds, np.float64)
    if q.ndim != 2 or q.shape[0] != n_t:
        raise ValueError(f'hand_q_cmds expected 2D array with T={n_t}, got {q.shape}')
    rt_dim, hands = int(bindings.get('retarget_dim', 0)), bindings['hand_info']
    if q.shape[1] == rt_dim and rt_dim > 0:
        for h in hands:
            if h['aids']:
                out[:, h['aids']] = q[:, h['rt_cols']]
    elif q.shape[1] == nu:
        out[:] = q
    elif q.shape[1] == sum(len(h['aids']) for h in hands):
        col = 0
        for h in hands:
            out[:, h['aids']] = q[:, col:col + len(h['aids'])]
            col += len(h['aids'])
    else:
        raise ValueError(f'hand_q_cmds width {q.shape[1]} incompatible with retarget_dim={rt_dim} and model.nu={nu}')
    return out


def _interp_poses(src_t: np.ndarray, pos: np.ndarray, quat: np.ndarray, dst_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_dst, n_it = len(dst_t), pos.shape[1]
    if n_it == 0 or len(src_t) == 1:
        return (np.zeros((n_dst, 0, 3)), np.zeros((n_dst, 0, 4))) if n_it == 0 else (np.repeat(pos[:1], n_dst, axis=0), np.repeat(quat[:1], n_dst, axis=0))
    tc, op, oq = np.clip(dst_t, src_t[0], src_t[-1]), np.empty((n_dst, n_it, 3)), np.empty((n_dst, n_it, 4))
    for i in range(n_it):
        op[:, i] = np.column_stack([np.interp(tc, src_t, pos[:, i, ax]) for ax in range(3)])
        oq[:, i] = Slerp(src_t, Rotation.from_quat(quat[:, i, [1, 2, 3, 0]]))(tc).as_quat()[:, [3, 0, 1, 2]]
    return op, oq


def _airborne_mask(sem: Any, obj_ids: Sequence[str], times: np.ndarray, frames: np.ndarray) -> np.ndarray:
    mask = np.zeros((len(times), len(obj_ids)), dtype=bool)
    if sem is None or not len(obj_ids) or not len(times):
        return mask
    omap, grouped = {o: i for i, o in enumerate(obj_ids)}, {i: [] for i in range(len(obj_ids))}
    if isinstance(sem, Mapping) and isinstance(sem.get('entities'), Mapping):
        for o, sp in sem['entities'].items():
            if o in omap and isinstance(sp, Mapping):
                grouped[omap[o]].extend(sp.get('phases', ()))
    elif isinstance(sem, Sequence) and not isinstance(sem, (str, bytes)) and len(sem):
        seq = list(sem)
        if isinstance(seq[0], Mapping) and ('source_frames' in seq[0] or 'reference_times_s' in seq[0]):
            for r in (x for x in seq if isinstance(x, Mapping)):
                ent = r.get('entity') or r.get('object_id') or r.get('id')
                for oi in (range(len(obj_ids)) if ent is None else ([omap[str(ent)]] if str(ent) in omap else ())):
                    grouped[oi].append(r)
        elif len(seq) == len(times):
            for k, r in enumerate(seq):
                if isinstance(r, Mapping) and 'support_entities' in r:
                    mask[k, :] = not r['support_entities']
                elif isinstance(r, Mapping):
                    for o, oi in omap.items():
                        if isinstance(sub := r.get(o), Mapping) and 'support_entities' in sub and not sub['support_entities']:
                            mask[k, oi] = True
            return mask
    for oi, phases in grouped.items():
        for pi, ph in enumerate(phases):
            if not isinstance(ph, Mapping) or ph.get('support_entities') is None or len(ph['support_entities']) > 0:
                continue
            last = pi == len(phases) - 1
            if len(sf := ph.get('source_frames') or ()) == 2:
                mask[(frames >= int(sf[0])) & ((frames <= int(sf[1])) if last else (frames < int(sf[1]))), oi] = True
            elif len(rt := ph.get('reference_times_s') or ()) == 2:
                mask[(times >= float(rt[0]) - 1e-9) & ((times <= float(rt[1]) + 1e-9) if last else (times < float(rt[1]) - 1e-9)), oi] = True
    return mask


def _merge_runs(events: Sequence[dict[str, Any]], key_fn, red_fn, min_f: int = 1, min_dur: float = 0.0, dt_s: float = 0.0):
    groups: dict[Any, list[dict[str, Any]]] = {}
    for ev in events:
        groups.setdefault(key_fn(ev), []).append(ev)
    out = []
    for rows in groups.values():
        rows.sort(key=lambda r: r['idx'])
        run = [rows[0]]
        for r in rows[1:] + [None]:
            if r is not None and r['idx'] == run[-1]['idx'] + 1:
                run.append(r)
            else:
                if len(run) >= min_f or (min_dur > 0.0 and (run[-1]['t_s'] - run[0]['t_s']) + dt_s >= min_dur - 1e-9):
                    out.append(red_fn(run))
                if r is not None:
                    run = [r]
    return out


def _apply_step(m, d, hands, hp, hq, ctrl, pin=None) -> None:
    for hi, h in enumerate(hands):
        if h['mocap_id'] >= 0:
            d.mocap_pos[h['mocap_id']], d.mocap_quat[h['mocap_id']] = hp[hi], hq[hi]
    if m.nu:
        d.ctrl[:] = ctrl
    if pin is not None:
        for oi, o in enumerate(pin[0]):
            if o['qadr'] >= 0:
                d.qpos[o['qadr']:o['qadr'] + 3], d.qpos[o['qadr'] + 3:o['qadr'] + 7] = pin[1][oi], pin[2][oi]
                d.qvel[o['dadr']:o['dadr'] + 6] = 0.0
    d.xfrc_applied[:] = d.qfrc_applied[:] = 0.0


def _measure_contacts(m, d, owner, collides, f6):
    ho_f, he_f, sp, op = {}, {}, {}, {}
    for ci in range(int(d.ncon)):
        c = d.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (o1 := owner.get(g1)) is None or (o2 := owner.get(g2)) is None:
            continue
        (k1, n1), (k2, n2) = o1, o2
        if k1 == 'hand' and k2 == 'hand' and c.dist < 0.0 and collides(g1, g2):
            pmm, hk = -float(c.dist) * 1000.0, (n1, n2) if n1 <= n2 else (n2, n1)
            if hk not in sp or pmm > sp[hk][0]:
                sp[hk] = (pmm, g1, g2)
        elif ((k1 == 'obj' and k2 == 'static') or (k2 == 'obj' and k1 == 'static')) and c.dist < 0.0:
            oid = n1 if k1 == 'obj' else n2
            op[oid] = max(op.get(oid, 0.0), -float(c.dist) * 1000.0)
        elif (k1 == 'hand' and k2 == 'obj') or (k2 == 'hand' and k1 == 'obj'):
            mujoco.mj_contactForce(m, d, ci, f6)
            key = (n1, n2) if k1 == 'hand' else (n2, n1)
            ho_f[key] = ho_f.get(key, 0.0) + float(np.linalg.norm(f6[:3]))
        elif (k1 == 'hand' and k2 == 'static') or (k2 == 'hand' and k1 == 'static'):
            mujoco.mj_contactForce(m, d, ci, f6)
            sd = n1 if k1 == 'hand' else n2
            he_f[sd] = he_f.get(sd, 0.0) + float(np.linalg.norm(f6[:3]))
    return ho_f, he_f, sp, op


def _scan_static(m, init_state, bindings, collides, sub_t, obj_pos, obj_quat, airborne):
    d = mujoco.MjData(m)
    _restore_state(m, d, init_state)
    objs, sgids = bindings['obj_info'], bindings['static_geom_ids']

    def _pairs(ga, gb):
        if not (ps := [(a, b) for a in ga for b in gb if collides(a, b)]):
            return None
        g1, g2 = np.fromiter((p[0] for p in ps), np.int32, len(ps)), np.fromiter((p[1] for p in ps), np.int32, len(ps))
        r1, r2 = m.geom_rbound[g1], m.geom_rbound[g2]
        return g1, g2, (r1 + r2).astype(np.float64), (r1 <= 0.0) | (r2 <= 0.0) | np.isin(m.geom_type[g1], _UNBOUNDED) | np.isin(m.geom_type[g2], _UNBOUNDED)

    obj_pairs = [(objs[i]['id'], objs[j]['id'], *a) for i in range(len(objs)) for j in range(i + 1, len(objs)) if (a := _pairs(objs[i]['geom_ids'], objs[j]['geom_ids']))]
    sup_pairs = [(i, objs[i]['id'], *a) for i in range(len(objs)) if airborne[:, i].any() and sgids and (a := _pairs(objs[i]['geom_ids'], sgids))]
    raw_oo, raw_sup, ft, band_m, sup_m = [], [], np.empty(6, np.float64), 0.005, 0.0015

    for k, tk in enumerate(sub_t):
        for oi, o in enumerate(objs):
            if o['qadr'] >= 0:
                d.qpos[o['qadr']:o['qadr'] + 3], d.qpos[o['qadr'] + 3:o['qadr'] + 7] = obj_pos[k, oi], obj_quat[k, oi]
        mujoco.mj_kinematics(m, d)
        gpos = d.geom_xpos
        for id_a, id_b, g1, g2, rsum, unb in obj_pairs:
            diff, min_m, wpair, normals = gpos[g2] - gpos[g1], band_m, (-1, -1), []
            for idx in np.flatnonzero(unb | (np.einsum('ij,ij->i', diff, diff) <= (rsum + band_m) ** 2)):
                ga, gb = int(g1[idx]), int(g2[idx])
                if (dist := float(mujoco.mj_geomDistance(m, d, ga, gb, band_m, ft))) < band_m:
                    if dist < min_m:
                        min_m, wpair = dist, (ga, gb)
                    if (nrm := float(np.linalg.norm(v := ft[3:6] - ft[0:3]))) > 1e-12:
                        normals.append((-1.0 if dist < 0.0 else 1.0) * (v / nrm))
                    elif (cn := float(np.linalg.norm(cv := gpos[gb] - gpos[ga]))) > 1e-12:
                        normals.append(cv / cn)
            if wpair[0] < 0:
                continue
            min_mm, n_close, opp_cos = min_m * 1000.0, len(normals), 1.0
            if n_close >= 2:
                dots = (nm := np.asarray(normals, np.float64)) @ nm.T
                np.fill_diagonal(dots, 1.0)
                opp_cos = float(dots.min())
            is_pen, is_opp = min_mm < -0.2, (n_close >= 2 and opp_cos <= -0.30)
            if is_pen or is_opp:
                raw_oo.append(dict(idx=k, t_s=float(tk), pair=(id_a, id_b), worst_mm=min_mm, n_close_hulls=n_close, opposing_cos=opp_cos,
                                   geoms=[_gname(m, wpair[0]), _gname(m, wpair[1])],
                                   kind='penetration_and_hull_pinch' if (is_pen and is_opp) else ('penetration' if is_pen else 'hull_pinch')))
        for oi, oid, g1, g2, rsum, unb in sup_pairs:
            if not airborne[k, oi]:
                continue
            diff, min_m, wpair = gpos[g2] - gpos[g1], sup_m + 1.0, (-1, -1)
            for idx in np.flatnonzero(unb | (np.einsum('ij,ij->i', diff, diff) <= (rsum + sup_m + 0.0005) ** 2)):
                ga, gb = int(g1[idx]), int(g2[idx])
                if (dist := float(mujoco.mj_geomDistance(m, d, ga, gb, sup_m + 0.0005, None))) <= sup_m and dist < min_m:
                    min_m, wpair = dist, (ga, gb)
            if wpair[0] >= 0:
                raw_sup.append(dict(idx=k, t_s=float(tk), entity=oid, worst_mm=min_m * 1000.0, geoms=[_gname(m, wpair[0]), _gname(m, wpair[1])]))

    def _red_oo(run):
        w, ks = min(run, key=lambda r: (r['worst_mm'], r['opposing_cos'])), {r['kind'] for r in run}
        hp, hc = any('penetration' in x for x in ks), any('hull_pinch' in x for x in ks)
        return dict(t_start_s=run[0]['t_s'], t_end_s=run[-1]['t_s'], pair=list(run[0]['pair']), worst_mm=round(float(w['worst_mm']), 3),
                    worst_t_s=w['t_s'], geoms=list(w['geoms']), n_close_hulls=max(int(r['n_close_hulls']) for r in run),
                    opposing_cos=round(min(float(r['opposing_cos']) for r in run), 4),
                    kind='penetration_and_hull_pinch' if (hp and hc) else ('penetration' if hp else 'hull_pinch'), n_frames=len(run))

    oo_all = _merge_runs(raw_oo, lambda r: r['pair'], _red_oo)
    if len(oo_all) > _TOP_K:
        pinches = sorted(
            [r for r in oo_all if float(r['opposing_cos']) <= -0.30],
            key=lambda r: (float(r['worst_mm']), float(r['opposing_cos']), float(r['t_start_s'])),
        )
        rem = sorted(
            [r for r in oo_all if float(r['opposing_cos']) > -0.30],
            key=lambda r: (float(r['worst_mm']), float(r['t_start_s'])),
        )
        kept = pinches[:_TOP_K] + rem[:max(0, _TOP_K - len(pinches[:_TOP_K]))]
    else:
        kept = oo_all
    oo = sorted(kept, key=lambda r: (r['worst_mm'], r['opposing_cos']))
    sup = sorted(_merge_runs(raw_sup, lambda r: r['entity'], lambda run: dict(
        t_start_s=run[0]['t_s'], t_end_s=run[-1]['t_s'], entity=run[0]['entity'],
        worst_mm=round(float((w := min(run, key=lambda r: r['worst_mm']))['worst_mm']), 3),
        worst_t_s=w['t_s'], geoms=list(w['geoms']), n_frames=len(run),
    )), key=lambda r: r['worst_mm'])
    return oo[:_TOP_K], sup[:_TOP_K]


def _scan_pd(m, init_state, bindings, collides, sub_t, hp, hq, ctrl_src, op, oq):
    d = mujoco.MjData(m)
    _restore_state(m, d, init_state)
    dt, hands, objs, owner = float(m.opt.timestep), bindings['hand_info'], bindings['obj_info'], bindings['geom_owner']
    if abs(float(d.time) - float(sub_t[0])) > dt:
        d.time, d.qvel[:] = float(sub_t[0]), 0.0
        for hi, h in enumerate(hands):
            if h['free_qadr'] >= 0:
                d.qpos[h['free_qadr']:h['free_qadr'] + 3], d.qpos[h['free_qadr'] + 3:h['free_qadr'] + 7] = hp[0, hi], hq[0, hi]
            if h['qadr']:
                d.qpos[h['qadr']] = ctrl_src[0, h['aids']]
    t0, n_steps = float(sub_t[0]), max(1, int(math.ceil((float(sub_t[-1]) - float(sub_t[0])) / dt)) + 1)
    sim_t = t0 + np.arange(n_steps, dtype=np.float64) * dt
    hp_s, hq_s = _interp_poses(sub_t, hp, hq, sim_t)
    op_s, oq_s = _interp_poses(sub_t, op, oq, sim_t)
    tc = np.clip(sim_t, sub_t[0], sub_t[-1])
    ctrl_s = (np.zeros((n_steps, 0)) if ctrl_src.shape[1] == 0 else np.repeat(ctrl_src[:1], n_steps, axis=0) if len(sub_t) == 1
              else np.column_stack([np.interp(tc, sub_t, ctrl_src[:, c]) for c in range(ctrl_src.shape[1])]))
    step_src: dict[int, list[int]] = {}
    for k, st in enumerate(np.clip(np.rint((sub_t - t0) / dt).astype(np.int64), 0, n_steps - 1)):
        step_src.setdefault(int(st), []).append(k)

    raw_ho, raw_we, raw_he, raw_sp, f6, aborted = [], [], [], [], np.empty(6, np.float64), False
    for s in range(n_steps):
        _apply_step(m, d, hands, hp_s[s], hq_s[s], ctrl_s[s], (objs, op_s[s], oq_s[s]))
        if (k_list := step_src.get(s)):
            mujoco.mj_forward(m, d)
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                aborted = True
                break
            ho_f, he_f, sp_best, _ = _measure_contacts(m, d, owner, collides, f6)
            w_mm = {h['side']: float(np.linalg.norm(d.xpos[h['body_id']] - d.mocap_pos[h['mocap_id']]) * 1000.0) for h in hands if h['mocap_id'] >= 0}
            for k in k_list:
                tk = float(sub_t[k])
                raw_ho.extend(dict(idx=k, t_s=tk, hand=sd, entity=oid, val=v) for (sd, oid), v in ho_f.items() if v >= 30.0)
                raw_we.extend(dict(idx=k, t_s=tk, hand=sd, val=v) for sd, v in w_mm.items() if v >= 15.0)
                raw_he.extend(dict(idx=k, t_s=tk, hand=sd, val=v) for sd, v in he_f.items() if v >= 20.0)
                raw_sp.extend(dict(idx=k, t_s=tk, hands=hk, val=pmm, g1=g1, g2=g2) for hk, (pmm, g1, g2) in sp_best.items() if pmm >= 2.5)
            if s < n_steps - 1:
                mujoco.mj_step2(m, d)
        elif s < n_steps - 1:
            mujoco.mj_step(m, d)
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            aborted = True
            break

    src_dt = float(np.median(np.diff(sub_t))) if len(sub_t) >= 2 else dt
    mf_std = 3 if src_dt >= 0.015 else max(3, int(math.ceil(0.15 / max(src_dt, 1e-6))))
    mf_sp = 3 if src_dt >= 0.015 else max(3, int(math.ceil(0.10 / max(src_dt, 1e-6))))
    _red = lambda run, extra, u: dict(
        t_start_s=run[0]['t_s'], t_end_s=run[-1]['t_s'], duration_s=round((run[-1]['t_s'] - run[0]['t_s']) + src_dt, 4),
        **extra, n_frames=len(run), peak_t_s=(pk := max(run, key=lambda r: r['val']))['t_s'],
        **{f'peak_{u}': round(float(pk['val']), 3), f'mean_{u}': round(float(np.mean([r['val'] for r in run])), 3)},
    )
    ho = sorted(_merge_runs(raw_ho, lambda r: (r['hand'], r['entity']), lambda r: _red(r, dict(hand=r[0]['hand'], entity=r[0]['entity']), 'n'), mf_std, 0.15, src_dt), key=lambda r: -r['peak_n'])
    we = sorted(_merge_runs(raw_we, lambda r: r['hand'], lambda r: _red(r, dict(hand=r[0]['hand']), 'mm'), mf_std, 0.15, src_dt), key=lambda r: -r['peak_mm'])
    he = sorted(_merge_runs(raw_he, lambda r: r['hand'], lambda r: _red(r, dict(hand=r[0]['hand']), 'n'), mf_std, 0.15, src_dt), key=lambda r: -r['peak_n'])
    sp = sorted(_merge_runs(raw_sp, lambda r: r['hands'], lambda r: dict(
        t_start_s=r[0]['t_s'], t_end_s=r[-1]['t_s'], duration_s=round((r[-1]['t_s'] - r[0]['t_s']) + src_dt, 4),
        hands=list(r[0]['hands']), peak_mm=round(float((pk := max(r, key=lambda x: x['val']))['val']), 3),
        peak_t_s=pk['t_s'], geoms=[_gname(m, pk['g1']), _gname(m, pk['g2'])], n_frames=len(r),
    ), mf_sp, 0.10, src_dt), key=lambda r: -r['peak_mm'])
    return ho[:_TOP_K], we[:_TOP_K], he[:_TOP_K], sp[:_TOP_K], aborted


def scan_reference_hazards(
    model: mujoco.MjModel, init_state: np.ndarray, bindings: Mapping[str, Any], src_times_s: np.ndarray,
    hand_root_poses: np.ndarray, hand_q_cmds: np.ndarray, obj_poses: np.ndarray, *,
    src_frames: np.ndarray | None = None, semantics: Sequence[Mapping[str, Any]] | None = None,
    t_start: float | None = None, t_end: float | None = None, run_pd: bool = True, run_static: bool = True,
) -> dict[str, Any]:
    """Scan reference motion for static geometry hazards and sustained kinematic-object PD hazards."""
    t_wall0, times = time.perf_counter(), np.asarray(src_times_s, np.float64).ravel()
    if times.size == 0:
        raise ValueError('src_times_s must be non-empty')
    n_t = int(times.size)
    frames = np.arange(n_t, dtype=np.int64) if src_frames is None else np.asarray(src_frames, np.int64).ravel()
    hp, hq = _poses_to_pq(hand_root_poses, n_t, int(bindings['n_hands']), 'hand_root_poses')
    op, oq = _poses_to_pq(obj_poses, n_t, int(bindings['n_objs']), 'obj_poses')
    d_tmp = mujoco.MjData(model)
    _restore_state(model, d_tmp, init_state)
    ctrl_all, air_all = _map_q_to_ctrl(model, bindings, hand_q_cmds, n_t, d_tmp.ctrl), _airborne_mask(semantics, bindings['obj_ids'], times, frames)
    lo, hi = (float(times[0]) if t_start is None else float(t_start)), (float(times[-1]) if t_end is None else float(t_end))
    idx = np.flatnonzero((times >= lo - 1e-9) & (times <= hi + 1e-9))
    idx = idx if idx.size else np.array([int(np.argmin(np.abs(times - lo)))], dtype=np.int64)
    sub_t, collides = times[idx], build_collision_filter(model)
    oo, sup = _scan_static(model, init_state, bindings, collides, sub_t, op[idx], oq[idx], air_all[idx]) if run_static else ([], [])
    ho, we, he, sp, pd_aborted = _scan_pd(model, init_state, bindings, collides, sub_t, hp[idx], hq[idx], ctrl_all[idx], op[idx], oq[idx]) if run_pd else ([], [], [], [], False)
    wall_s = time.perf_counter() - t_wall0
    lines = [f'Window [{sub_t[0]:.3f}, {sub_t[-1]:.3f}]s ({len(sub_t)} src frames, {wall_s:.3f}s)']
    if oo:
        pinches = sorted(
            [w for w in oo if float(w['opposing_cos']) <= -0.30],
            key=lambda w: (float(w['worst_mm']), float(w['opposing_cos']), float(w['t_start_s'])),
        )
        rem_oo = sorted(
            [w for w in oo if float(w['opposing_cos']) > -0.30],
            key=lambda w: (float(w['worst_mm']), float(w['t_start_s'])),
        )
        top_oo = sorted(
            pinches[:5] + rem_oo[:max(0, 5 - len(pinches[:5]))],
            key=lambda w: (float(w['t_start_s']), float(w['t_end_s']), float(w['worst_mm'])),
        )
        for i, w in enumerate(top_oo):
            pfx = f'static_obj_obj({len(oo)})' if i == 0 else f'static_obj_obj[{i + 1}/{len(oo)}]'
            gtxt = '/'.join(w.get('geoms') or ())
            lines.append(
                f"{pfx}: [{w['t_start_s']:.2f},{w['t_end_s']:.2f}]s {w['pair'][0]}<->{w['pair'][1]} "
                f"{w['worst_mm']:.2f}mm ({w['kind']}, cos={w['opposing_cos']:.2f}, {gtxt})"
            )
    if sup:
        for i, w in enumerate(sup[:3]):
            pfx = f'static_support_boundary({len(sup)})' if i == 0 else f'static_support_boundary[{i + 1}/{len(sup)}]'
            lines.append(
                f"{pfx}: [{w['t_start_s']:.2f},{w['t_end_s']:.2f}]s {w['entity']} "
                f"{w['worst_mm']:.2f}mm ({'/'.join(w.get('geoms') or ())})"
            )
    for label, lst, fmt in (
        ('pd_hand_obj_force', ho, lambda w: f"[{w['t_start_s']:.2f},{w['t_end_s']:.2f}]s {w['hand']}<->{w['entity']} peak {w['peak_n']:.1f}N"),
        ('pd_wrist_err', we, lambda w: f"[{w['t_start_s']:.2f},{w['t_end_s']:.2f}]s {w['hand']} peak {w['peak_mm']:.1f}mm"),
        ('pd_hand_env_force', he, lambda w: f"[{w['t_start_s']:.2f},{w['t_end_s']:.2f}]s {w['hand']} peak {w['peak_n']:.1f}N"),
        ('pd_self_pen', sp, lambda w: f"[{w['t_start_s']:.2f},{w['t_end_s']:.2f}]s {'/'.join(w['hands'])} peak {w['peak_mm']:.2f}mm ({'/'.join(w.get('geoms') or ())})"),
    ):
        for i, w in enumerate(lst[:3]):
            pfx = f'{label}({len(lst)})' if i == 0 else f'{label}[{i + 1}/{len(lst)}]'
            lines.append(f'{pfx}: {fmt(w)}')
    if len(lines) == 1:
        lines.append('No sustained high-SNR reference hazards detected.')
    return dict(
        provenance='kinematic_object_pd_and_static_geom_scan', object_kinematically_pinned=True,
        proves_unaided_grasp_feasibility=False, advisory_only=True,
        scanned_window_s=[float(sub_t[0]), float(sub_t[-1])], n_src_frames_scanned=int(len(sub_t)), wall_time_s=round(wall_s, 4),
        static_obj_obj_penetrations_and_hull_pinches=oo, static_support_boundary_clearances=sup,
        pd_sustained_high_hand_obj_forces=ho, pd_sustained_wrist_errors=we,
        pd_sustained_hand_env_forces=he, pd_sustained_self_penetrations=sp,
        pd_aborted_nonfinite=pd_aborted, pinned_object_caveat=_PINNED_CAVEAT, summary_lines=lines,
    )


def format_lookahead_summary(unaided: Mapping[str, Any] | None, hazards: Mapping[str, Any] | None) -> str:
    """Format concise plain-text lookahead summary keeping unaided and reference buckets distinct."""
    blocks = []
    if unaided is not None:
        w = unaided.get('window_s', [0.0, 0.0])
        out = [f"[unaided_lookahead] [{w[0]:.3f}, {w[1]:.3f}]s trust={unaided.get('source_trust', 'pilot_unaided')} advisory_only=True admission_eligible=False"]
        if unaided.get('early_stopped'):
            out.append(f"  early_stopped: {unaided.get('early_stop_reason')} @ {unaided.get('early_stop_time_s')}s")
        if isinstance(fd := unaided.get('first_deviation'), Mapping):
            out.append(f"  first_deviation: {fd['entity']} ({fd['kind']}) @ {fd['time_s']:.3f}s pos={fd['pos_err_mm']:.1f}mm rot={fd['rot_err_deg']:.1f}deg")
        out.extend(f"  obj {o}: max_pos={s['max_pos_err_mm']:.1f}mm@{s['max_pos_t_s']:.2f}s, max_rot={s['max_rot_err_deg']:.1f}deg@{s['max_rot_t_s']:.2f}s, table_pen={s['max_table_pen_mm']:.2f}mm"
                   for o, s in (unaided.get('objects') or {}).items())
        if float(unaided.get('max_self_pen_mm', 0.0)) > 0.0:
            out.append(f"  max_self_pen: {float(unaided['max_self_pen_mm']):.2f}mm")
        if losses := (unaided.get('contact_loss_events') or []):
            out.append(f"  contact_loss({len(losses)}): first {losses[0]['hand']}<->{losses[0]['entity']} @ {losses[0]['time_s']:.3f}s (peak {losses[0]['prior_peak_force_n']:.1f}N)")
        if kf_txt := unaided.get('keyframe_summary'):
            out.extend('  ' + str(line) for line in str(kf_txt).splitlines() if str(line).strip())
        blocks.append('\n'.join(out))
    if hazards is not None:
        w = hazards.get('scanned_window_s', [0.0, 0.0])
        out = [f"[reference_hazards] [{w[0]:.3f}, {w[1]:.3f}]s wall={hazards.get('wall_time_s', 0.0):.3f}s (object_kinematically_pinned=True, proves_unaided_grasp_feasibility=False)"]
        keys = (('static_obj_obj', 'static_obj_obj_penetrations_and_hull_pinches'), ('support_boundary', 'static_support_boundary_clearances'),
                ('pd_hand_obj', 'pd_sustained_high_hand_obj_forces'), ('pd_wrist_err', 'pd_sustained_wrist_errors'),
                ('pd_hand_env', 'pd_sustained_hand_env_forces'), ('pd_self_pen', 'pd_sustained_self_penetrations'))
        out.append('  counts: ' + (', '.join(f'{lb}={len(hazards.get(k) or ())}' for lb, k in keys if hazards.get(k)) or 'none'))
        out.extend('  ' + str(line) for line in (hazards.get('summary_lines') or [])[1:])
        blocks.append('\n'.join(out))
    return '\n'.join(blocks) if blocks else 'No lookahead data available.'


def build_pass1_risk_clues_document(
    reference_driven_clues: Mapping[str, Any], *, unaided_windows: Sequence[Mapping[str, Any]] | None = None,
    unaided_source_artifact: str | None = None, state_ref: str | None = None,
) -> dict[str, Any]:
    """Build strictly dual-bucketed pass1.risk_clues.v1 advisory document."""
    wins = [dict(w) for w in (unaided_windows or ())]
    note = ('Short-window unaided measurements cover only the reported windows and are advisory pilot evidence (admission_eligible=False), not full-clip certification.'
            if wins else 'No unaided free-dynamics short-window rollouts were supplied; reference-driven clues alone cannot certify unaided grasp feasibility.')
    ref_b = dict(reference_driven_clues)
    ref_b.setdefault('object_kinematically_pinned', True)
    ref_b.setdefault('proves_unaided_grasp_feasibility', False)
    ref_b.setdefault('advisory_only', True)
    return dict(
        schema=SCHEMA, advisory_only=True, binding=False, hard_gate=False, state_ref=state_ref, reference_driven_clues=ref_b,
        unaided_short_window_measured=dict(
            measured=bool(wins), source_trust='pilot_unaided' if wins else 'unmeasured',
            admission_eligible=False, source_artifact=unaided_source_artifact, windows=wins, unmeasured_note=note,
        ),
        summary_text=format_lookahead_summary(wins[0] if wins else None, ref_b),
    )


def scan_scene_dir_pass1_risk_clues(
    scene_dir: Path | str, vss_path: Path | str | None = None, *,
    unaided_windows: Sequence[Mapping[str, Any]] | None = None,
    unaided_source_artifact: str | None = None, state_ref: str | None = None,
) -> dict[str, Any]:
    """Load standard scene_dir artifacts and produce a pass1.risk_clues.v1 document."""
    root = Path(scene_dir)
    _pick = lambda cands, lb: next((p for p in cands if p.is_file()), None) or (_ for _ in ()).throw(FileNotFoundError(f'Missing {lb} in {root}'))
    model = mujoco.MjModel.from_binary_path(str(mjb)) if (mjb := root / 'scene.mjb').is_file() else mujoco.MjModel.from_xml_path(str(_pick((root / 'scene.xml',), 'scene.mjb/scene.xml')))
    reset_p = _pick((root / 'formal_reset' / 'FORMAL_RESET.npz', root / 'FORMAL_RESET.npz'), 'FORMAL_RESET.npz')
    with np.load(reset_p) as z:
        init_state = np.asarray(z[next((k for k in ('integration_state', 'fullphysics_state', 'state') if k in z.files), z.files[0])], np.float64)
    cfg = json.loads(_pick((root / 'reference' / 'config.json', root / 'config.json'), 'config.json').read_text(encoding='utf-8'))
    contract = json.loads(cpath.read_text(encoding='utf-8')) if (cpath := root / 'WHOLE_HAND_CONTRACT.json').is_file() else None
    ret_p = _pick((root / 'reference' / 'retarget.npz', root / 'retarget.npz'), 'retarget.npz')
    with np.load(ret_p, allow_pickle=False) as z:
        hand_roots, hand_q = np.asarray(z['root_pose'], np.float64), np.asarray(z['q_command'], np.float64)
        rt_names = [str(x) for x in z['joint_names']] if 'joint_names' in z.files else None
        ret_t = np.asarray(z['timestamps'], np.float64) if 'timestamps' in z.files else None
    traj_p = _pick((root / 'reference' / 'clip' / 'trajectory.npz', root / 'clip' / 'trajectory.npz'), 'trajectory.npz')
    with np.load(traj_p, allow_pickle=False) as z:
        src_t = np.asarray(z['timestamps'], np.float64) if 'timestamps' in z.files else ret_t
        if src_t is None:
            raise ValueError(f'Missing timestamps in {traj_p} and {ret_p}')
        src_t = src_t - float(src_t[0])
        obj_poses = np.asarray(z['object_pose'], np.float64) if 'object_pose' in z.files else np.zeros((len(src_t), 0, 4, 4))
        src_frames = np.asarray(z['source_frame'], np.int64) if 'source_frame' in z.files else None
    sem_p = Path(vss_path) if vss_path is not None else (root / 'VIDEO_SEMANTIC_SPEC.json')
    sem = json.loads(sem_p.read_text(encoding='utf-8')) if sem_p.is_file() else None
    bindings = resolve_hand_and_object_bindings(model, cfg, contract, retarget_joint_names=rt_names)
    hazards = scan_reference_hazards(model, init_state, bindings, src_t, hand_roots, hand_q, obj_poses, src_frames=src_frames, semantics=sem)
    return build_pass1_risk_clues_document(hazards, unaided_windows=unaided_windows, unaided_source_artifact=unaided_source_artifact, state_ref=state_ref or str(reset_p))
