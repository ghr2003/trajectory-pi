"""Internal single-truth contact lookup, slip/CoP accumulator, and contact telemetry."""
from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .candidate import UNMEASURED, _STATIC_ENV_OWNERS
from .kinematics_math import quat_wxyz_to_mat3


def _finite_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool) or v == UNMEASURED:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def build_contact_lookup(scene: Any = None, *, model_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Derive generic contract-backed geom/body/owner/region lookup without digit hardcoding."""
    hands: list[str] = []
    tracked_entities: list[str] = []
    static_entities: set[str] = set()
    geom_region_map: dict[int, tuple[str, str]] = {}
    body_region_map: dict[str, str] = {}
    geom_names: dict[int, str] = {}
    support_geoms: set[int] = set()
    regions_by_hand: dict[str, list[str]] = {}
    joint_names_by_hand: dict[str, list[str]] = {}

    binding = getattr(scene, 'b', None) if scene is not None else None
    if binding is not None:
        b_hands = getattr(binding, 'hands', None)
        if isinstance(b_hands, Mapping):
            hands = [str(k) for k in b_hands.keys()]
            for hk, hv in b_hands.items():
                if isinstance(hv, Mapping) and hv.get('joint_names'):
                    joint_names_by_hand[str(hk)] = [str(n) for n in hv['joint_names']]
        elif isinstance(b_hands, (list, tuple)):
            hands = [str(h['side']) for h in b_hands if isinstance(h, Mapping) and h.get('side')]
            for h in b_hands:
                if isinstance(h, Mapping) and h.get('side'):
                    side_k = str(h['side'])
                    jnames = h.get('joint_names')
                    if jnames:
                        joint_names_by_hand[side_k] = [str(n) for n in jnames]
                    elif getattr(scene, 'm', None) is not None and h.get('jids') is not None:
                        joint_names_by_hand[side_k] = [
                            str(mujoco.mj_id2name(scene.m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or f'j_{j}')
                            for j in h['jids']
                        ]
        b_objs = getattr(binding, 'objects', None)
        if isinstance(b_objs, Mapping):
            tracked_entities = [str(k) for k in b_objs.keys()]
        elif isinstance(b_objs, (list, tuple)):
            tracked_entities = [str(o['id']) for o in b_objs if isinstance(o, Mapping) and o.get('id')]
        support_geoms = {int(g) for g in (getattr(binding, 'support_geoms', ()) or ())}

    for ent in getattr(scene, 'observed_entities', ()) if scene is not None else ():
        if isinstance(ent, Mapping) and ent.get('id') and ent.get('free_id') is None:
            static_entities.add(str(ent['id']))

    contract = getattr(scene, 'coupling_contract', None) or {} if scene is not None else {}
    c_hands = list(contract.get('hands') or hands)
    region_names = list(contract.get('region_names') or ())
    geom_region = contract.get('geom_region')
    geom_hand = contract.get('geom_hand')

    if geom_region is not None and geom_hand is not None and region_names:
        for gid, (hi, ri) in enumerate(zip(geom_hand, geom_region)):
            hi_i, ri_i = int(hi), int(ri)
            if 0 <= hi_i < len(c_hands) and 0 <= ri_i < len(region_names):
                side = str(c_hands[hi_i])
                reg = str(region_names[ri_i])
                geom_region_map[int(gid)] = (side, reg)
                if reg not in regions_by_hand.setdefault(side, []):
                    regions_by_hand[side].append(reg)

    if isinstance(model_meta, Mapping):
        if not hands and isinstance(model_meta.get('hands'), (Mapping, Sequence)):
            mh = model_meta['hands']
            hands = list(mh.keys()) if isinstance(mh, Mapping) else [str(x) for x in mh]
        reg_meta = model_meta.get('regions')
        if isinstance(reg_meta, Mapping):
            for gid_raw, spec in reg_meta.items():
                try:
                    gid = int(gid_raw)
                except (TypeError, ValueError):
                    continue
                if gid in geom_region_map:
                    continue
                if isinstance(spec, (list, tuple)) and len(spec) == 2:
                    side, reg = str(spec[0]), str(spec[1])
                elif isinstance(spec, Mapping) and spec.get('hand') and spec.get('region'):
                    side, reg = str(spec['hand']), str(spec['region'])
                else:
                    continue
                geom_region_map[gid] = (side, reg)
                if reg not in regions_by_hand.setdefault(side, []):
                    regions_by_hand[side].append(reg)

    model = getattr(scene, 'm', None) if scene is not None else None
    if model is not None and hasattr(model, 'ngeom'):
        owners = getattr(scene, 'owners', {}) or {}
        for gid in range(int(model.ngeom)):
            gname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or '')
            if gname:
                geom_names[gid] = gname
            bid = int(model.geom_bodyid[gid])
            owner = owners.get(bid)
            if owner in hands and gid not in geom_region_map:
                bname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or '')
                token = bname.split(':')[-1].strip() or gname.split(':')[-1].strip() or 'region'
                geom_region_map[gid] = (str(owner), token)
                body_region_map[bname] = token
                if token not in regions_by_hand.setdefault(str(owner), []):
                    regions_by_hand[str(owner)].append(token)

    return dict(
        hands=hands,
        tracked_entities=tracked_entities,
        static_entities=static_entities,
        geom_region_map=geom_region_map,
        body_region_map=body_region_map,
        geom_names=geom_names,
        support_geoms=support_geoms,
        regions_by_hand=regions_by_hand,
        joint_names_by_hand=joint_names_by_hand,
    )


def _normalize_contact_owner(owner: str, hands_set: set[str]) -> str:
    if not owner:
        return 'environment'
    if owner in hands_set:
        return f'hand:{owner}'
    if owner.startswith('hand:'):
        return owner
    if owner.startswith('object:'):
        return owner.removeprefix('object:')
    return str(owner)


def _resolve_contact_region(
    contact: Mapping[str, Any],
    side_idx: int,
    hand_side: str,
    lookup: Mapping[str, Any],
) -> str:
    explicit = contact.get('hand_region')
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    gids = contact.get('geom_ids') or ()
    grm = lookup.get('geom_region_map') or {}
    if side_idx < len(gids) and gids[side_idx] is not None:
        mapped = grm.get(int(gids[side_idx])) or grm.get(str(int(gids[side_idx])))
        if isinstance(mapped, (list, tuple)) and len(mapped) == 2 and str(mapped[0]) == hand_side:
            return str(mapped[1])
    bodies = contact.get('bodies') or ()
    brm = lookup.get('body_region_map') or {}
    if side_idx < len(bodies):
        bname = str(bodies[side_idx])
        if bname in brm:
            return str(brm[bname])
    geoms = contact.get('geoms') or ()
    if side_idx < len(geoms) and geoms[side_idx]:
        tok = str(geoms[side_idx]).split(':')[-1].strip()
        if tok:
            return tok
    return 'unknown'


def _resolve_contact_geom_name(contact: Mapping[str, Any], idx: int, lookup: Mapping[str, Any]) -> str:
    geoms = contact.get('geoms') or ()
    if isinstance(geoms, (list, tuple, np.ndarray)) and idx < len(geoms) and geoms[idx]:
        return str(geoms[idx])
    gids = contact.get('geom_ids') or ()
    if isinstance(gids, (list, tuple, np.ndarray)) and idx < len(gids) and gids[idx] is not None:
        gid = int(gids[idx])
        gnames = lookup.get('geom_names') or {}
        if gid in gnames and gnames[gid]:
            return str(gnames[gid])
        if gid >= 0:
            return f'geom_{gid}'
    return ''


def _parse_tangential_velocity_speed(contact: Mapping[str, Any]) -> tuple[np.ndarray | None, float | None, bool]:
    tv_raw = contact.get('tangential_relative_velocity_world_m_s')
    if isinstance(tv_raw, (list, tuple, np.ndarray)) and len(tv_raw) == 3:
        try:
            vec = np.asarray(tv_raw, dtype=np.float64)
        except (TypeError, ValueError):
            return None, None, False
        if vec.shape == (3,) and np.all(np.isfinite(vec)):
            return vec, float(np.linalg.norm(vec)), True
    return None, None, False


def _extract_contact_local_point_obj(contact: Mapping[str, Any], other_idx: int) -> np.ndarray | None:
    if contact.get('body_local_pos_m') is not None:
        try:
            arr = np.asarray(contact['body_local_pos_m'], dtype=np.float64)
            if arr.shape == (3,) and np.all(np.isfinite(arr)):
                return arr
        except (TypeError, ValueError):
            pass
    blp = contact.get('body_local_points_m')
    if isinstance(blp, (list, tuple, np.ndarray)) and len(blp) == 2 and 0 <= other_idx < 2:
        try:
            arr = np.asarray(blp[other_idx], dtype=np.float64)
            if arr.shape == (3,) and np.all(np.isfinite(arr)):
                return arr
        except (TypeError, ValueError):
            pass
    return None


class HandContactAccumulator:
    """Shared per-step accumulator for tangential slip, CoP migration, and deduplicated reversals."""

    def __init__(
        self,
        *,
        reversal_min_force_n: float = 0.05,
        reversal_min_speed_m_s: float = 0.005,
        reversal_debounce_steps: int = 2,
    ) -> None:
        self.reg_local_stats: dict[tuple[str, str], dict[str, Any]] = {}
        self.reg_slide_stats: dict[tuple[str, str], dict[str, Any]] = {}
        self.pair_stats: dict[tuple[str, str], dict[str, Any]] = {}
        self.pair_reversal_stats: dict[tuple[str, str], dict[str, Any]] = {}
        self._reversal_min_force_n = float(reversal_min_force_n)
        self._reversal_min_speed_m_s = float(reversal_min_speed_m_s)
        self._reversal_debounce_steps = max(1, int(reversal_debounce_steps))

        self._step_reg_cop: dict[tuple[str, str], list[Any]] = {}
        self._step_reg_tv: dict[tuple[str, str], list[Any]] = {}
        self._step_pair_cop: dict[tuple[str, str], list[Any]] = {}
        self._step_pair_tv: dict[tuple[str, str], list[Any]] = {}
        self._step_pair_meta: dict[tuple[str, str], tuple[str, str, str, str, str]] = {}
        self._step_he_tv_vec: dict[tuple[str, str], list[Any]] = {}

    def begin_step(self) -> None:
        self._step_reg_cop.clear()
        self._step_reg_tv.clear()
        self._step_pair_cop.clear()
        self._step_pair_tv.clear()
        self._step_pair_meta.clear()
        self._step_he_tv_vec.clear()

    def add_sample(
        self,
        *,
        owner_id: str,
        hand_side: str,
        hand_region: str,
        hand_geom: str,
        obj_subgeom: str,
        p_loc: np.ndarray | None,
        body_local_pos: np.ndarray | None,
        weight_fn: float,
        tv_vec: np.ndarray | None,
        tv_speed: float | None,
        tv_known: bool,
    ) -> None:
        if not (math.isfinite(weight_fn) and weight_fn > 0.0):
            return
        w = float(weight_fn)
        reg_key = f'{hand_side}:{hand_region}'
        pair_id = f'{hand_side}:{hand_region}:{hand_geom}->{obj_subgeom}'
        rk = (owner_id, reg_key)
        pk = (owner_id, pair_id)
        he_key = (hand_side, owner_id)
        self._step_pair_meta[pk] = (hand_side, hand_region, hand_geom, owner_id, obj_subgeom)

        eff_pos = p_loc if (p_loc is not None and p_loc.shape == (3,) and np.all(np.isfinite(p_loc))) else None
        eff_blp = (
            body_local_pos
            if (body_local_pos is not None and body_local_pos.shape == (3,) and np.all(np.isfinite(body_local_pos)))
            else eff_pos
        )

        if eff_pos is not None:
            acc_r = self._step_reg_cop.get(rk)
            if acc_r is None:
                self._step_reg_cop[rk] = [eff_pos * w, w, eff_pos.copy(), eff_pos.copy()]
            else:
                acc_r[0] += eff_pos * w
                acc_r[1] += w
                acc_r[2] = np.minimum(acc_r[2], eff_pos)
                acc_r[3] = np.maximum(acc_r[3], eff_pos)

        acc_p = self._step_pair_cop.get(pk)
        if acc_p is None:
            self._step_pair_cop[pk] = [
                eff_pos * w if eff_pos is not None else np.zeros(3, dtype=np.float64),
                w if eff_pos is not None else 0.0,
                eff_pos.copy() if eff_pos is not None else None,
                eff_pos.copy() if eff_pos is not None else None,
                eff_blp * w if eff_blp is not None else np.zeros(3, dtype=np.float64),
                w if eff_blp is not None else 0.0,
                eff_blp.copy() if eff_blp is not None else None,
                eff_blp.copy() if eff_blp is not None else None,
                w,
                w,
            ]
        else:
            if eff_pos is not None:
                acc_p[0] += eff_pos * w
                acc_p[1] += w
                acc_p[2] = eff_pos.copy() if acc_p[2] is None else np.minimum(acc_p[2], eff_pos)
                acc_p[3] = eff_pos.copy() if acc_p[3] is None else np.maximum(acc_p[3], eff_pos)
            if eff_blp is not None:
                acc_p[4] += eff_blp * w
                acc_p[5] += w
                acc_p[6] = eff_blp.copy() if acc_p[6] is None else np.minimum(acc_p[6], eff_blp)
                acc_p[7] = eff_blp.copy() if acc_p[7] is None else np.maximum(acc_p[7], eff_blp)
            acc_p[8] += w
            acc_p[9] = max(acc_p[9], w)

        rtv = self._step_reg_tv.get(rk)
        if rtv is None:
            self._step_reg_tv[rk] = [w * float(tv_speed), w, False] if (tv_known and tv_speed is not None and math.isfinite(tv_speed)) else [0.0, 0.0, True]
        elif tv_known and tv_speed is not None and math.isfinite(tv_speed):
            rtv[0] += w * float(tv_speed)
            rtv[1] += w
        else:
            rtv[2] = True

        ptv = self._step_pair_tv.get(pk)
        if ptv is None:
            self._step_pair_tv[pk] = [w * float(tv_speed), w, False] if (tv_known and tv_speed is not None and math.isfinite(tv_speed)) else [0.0, 0.0, True]
        elif tv_known and tv_speed is not None and math.isfinite(tv_speed):
            ptv[0] += w * float(tv_speed)
            ptv[1] += w
        else:
            ptv[2] = True

        if tv_known and tv_vec is not None and np.all(np.isfinite(tv_vec)):
            hev = self._step_he_tv_vec.get(he_key)
            if hev is None:
                self._step_he_tv_vec[he_key] = [tv_vec * w, w]
            else:
                hev[0] += tv_vec * w
                hev[1] += w

    def commit_step(self, step_t: int, dt_s: float | None) -> None:
        valid_dt = dt_s is not None and math.isfinite(dt_s) and dt_s > 0.0
        for rk, (w_sum, fn_sum, p_min, p_max) in self._step_reg_cop.items():
            if fn_sum <= 0.0:
                continue
            p_step = w_sum / fn_sum
            st = self.reg_local_stats.get(rk)
            if st is None:
                self.reg_local_stats[rk] = dict(
                    count=1,
                    sum_xyz=p_step.copy(),
                    min_xyz=p_min.copy(),
                    max_xyz=p_max.copy(),
                    last_step=int(step_t),
                    last_pos=p_step.copy(),
                    cop_m=0.0,
                )
            else:
                st['count'] += 1
                st['sum_xyz'] += p_step
                st['min_xyz'] = np.minimum(st['min_xyz'], p_min)
                st['max_xyz'] = np.maximum(st['max_xyz'], p_max)
                if int(step_t) - int(st['last_step']) == 1:
                    st['cop_m'] += float(np.linalg.norm(p_step - st['last_pos']))
                st['last_step'] = int(step_t)
                st['last_pos'] = p_step.copy()

        for rk, (sv_sum, w_sum, missing) in self._step_reg_tv.items():
            sl = self.reg_slide_stats.setdefault(rk, dict(slide_m=0.0, tv_known=False, tv_missing=False))
            if missing or w_sum <= 0.0:
                sl['tv_missing'] = True
            else:
                sl['tv_known'] = True
                if valid_dt:
                    sl['slide_m'] += (sv_sum / w_sum) * float(dt_s)

        for pk, acc_p in self._step_pair_cop.items():
            w_sum, fn_sum, p_min, p_max, blp_sum, blp_w, blp_min, blp_max, f_sum, f_peak = acc_p
            meta = self._step_pair_meta[pk]
            pst = self.pair_stats.get(pk)
            if pst is None:
                pst = dict(
                    hand_side=meta[0],
                    hand_region=meta[1],
                    hand_geom=meta[2],
                    obj_entity=meta[3],
                    obj_subgeom=meta[4],
                    count=0,
                    pos_count=0,
                    sum_xyz=np.zeros(3, dtype=np.float64),
                    min_xyz=None,
                    max_xyz=None,
                    last_step=None,
                    last_pos=None,
                    cop_m=0.0,
                    force_sum=0.0,
                    peak_force=0.0,
                    slide_m=0.0,
                    tv_known=False,
                    tv_missing=False,
                )
                self.pair_stats[pk] = pst
            pst['count'] += 1
            pst['force_sum'] += float(f_sum)
            pst['peak_force'] = max(float(pst['peak_force']), float(f_peak))
            if blp_w > 0.0 and blp_min is not None and blp_max is not None:
                b_step = blp_sum / blp_w
                pst['pos_count'] += 1
                pst['sum_xyz'] += b_step
                pst['min_xyz'] = blp_min.copy() if pst['min_xyz'] is None else np.minimum(pst['min_xyz'], blp_min)
                pst['max_xyz'] = blp_max.copy() if pst['max_xyz'] is None else np.maximum(pst['max_xyz'], blp_max)
            if fn_sum > 0.0:
                p_step = w_sum / fn_sum
                if pst['last_step'] is not None and int(step_t) - int(pst['last_step']) == 1 and pst['last_pos'] is not None:
                    pst['cop_m'] += float(np.linalg.norm(p_step - pst['last_pos']))
                pst['last_step'] = int(step_t)
                pst['last_pos'] = p_step.copy()
            ptv = self._step_pair_tv.get(pk)
            if ptv is not None:
                sv_sum_p, w_sum_p, missing_p = ptv
                if missing_p or w_sum_p <= 0.0:
                    pst['tv_missing'] = True
                else:
                    pst['tv_known'] = True
                    if valid_dt:
                        pst['slide_m'] += (sv_sum_p / w_sum_p) * float(dt_s)

        for he_key, (v_sum, fn_sum) in self._step_he_tv_vec.items():
            if fn_sum < self._reversal_min_force_n:
                continue
            v_mean = v_sum / fn_sum
            spd = float(np.linalg.norm(v_mean))
            rst = self.pair_reversal_stats.setdefault(
                he_key,
                dict(reversals=0, ref_dir=None, cand_count=0, cand_dir=None, active_steps=0),
            )
            rst['active_steps'] += 1
            if spd < self._reversal_min_speed_m_s:
                rst['cand_count'] = 0
                rst['cand_dir'] = None
                continue
            u_dir = v_mean / spd
            if rst['ref_dir'] is None:
                rst['ref_dir'] = u_dir
                rst['cand_count'] = 0
                rst['cand_dir'] = None
                continue
            dot = float(np.dot(u_dir, rst['ref_dir']))
            if dot < -0.25:
                rst['cand_count'] += 1
                if rst['cand_dir'] is None:
                    rst['cand_dir'] = u_dir
                if rst['cand_count'] >= self._reversal_debounce_steps:
                    rst['reversals'] += 1
                    rst['ref_dir'] = rst['cand_dir']
                    rst['cand_count'] = 0
                    rst['cand_dir'] = None
            else:
                rst['cand_count'] = 0
                rst['cand_dir'] = None
                if dot > 0.25:
                    rst['ref_dir'] = u_dir


def _compute_contact_telemetry_core(
    *,
    T: int,
    times_s: np.ndarray,
    trace_rows: Sequence[Mapping[str, Any]],
    lookup: Mapping[str, Any],
    hands_list: list[str],
    tracked_entities: list[str],
    static_entities: set[str],
    objects_poses: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    hands_set = set(str(h) for h in hands_list)
    tracked_set = set(tracked_entities)
    env_owner_names = static_entities | _STATIC_ENV_OWNERS

    acc = HandContactAccumulator()
    per_digit_force_n: dict[str, np.ndarray] = {}
    re_load_map: dict[tuple[str, str, str], np.ndarray] = {}
    re_act_map: dict[tuple[str, str, str], np.ndarray] = {}
    contacts_measured = np.zeros(T, dtype=bool)
    max_self_pen_mm = 0.0
    max_obj_table_pen_mm = 0.0
    palm_table_max_force_n = 0.0
    has_signed_dist = False
    evolution_steps: dict[tuple[str, str], list[tuple[int, float, tuple[str, ...], str, float]]] = {}

    def _to_object_local(owner_id: str, step_t: int, p_world: np.ndarray | None) -> np.ndarray | None:
        if p_world is None or p_world.shape != (3,) or not np.all(np.isfinite(p_world)):
            return None
        od = objects_poses.get(owner_id)
        if isinstance(od, Mapping):
            p_arr = od.get('actual_pos_m')
            q_arr = od.get('actual_quat_wxyz')
            if isinstance(p_arr, np.ndarray) and isinstance(q_arr, np.ndarray) and 0 <= step_t < len(p_arr):
                t_vec = np.asarray(p_arr[step_t], dtype=np.float64)
                qv = np.asarray(q_arr[step_t], dtype=np.float64)
                if np.all(np.isfinite(t_vec)) and np.all(np.isfinite(qv)) and np.linalg.norm(qv) > 1e-12:
                    R = quat_wxyz_to_mat3(qv)
                    return R.T @ (p_world - t_vec)
        return p_world

    for ti, row in enumerate(trace_rows[:T]):
        obs = (row.get('observation') or {}) if isinstance(row, Mapping) else {}
        sd_step = _finite_float(obs.get('max_self_pen_mm'))
        ot_step = _finite_float(obs.get('max_obj_table_pen_mm'))
        if sd_step is not None:
            has_signed_dist = True
            max_self_pen_mm = max(max_self_pen_mm, max(0.0, sd_step))
        if ot_step is not None:
            has_signed_dist = True
            max_obj_table_pen_mm = max(max_obj_table_pen_mm, max(0.0, ot_step))

        clist = obs.get('contacts')
        if clist is None:
            continue
        contacts_measured[ti] = True
        acc.begin_step()
        step_reg_forces: dict[tuple[str, str], dict[str, float]] = {}
        dt_i = (
            float(times_s[ti]) - float(times_s[ti - 1])
            if (ti >= 1 and ti < len(times_s) and math.isfinite(float(times_s[ti])) and math.isfinite(float(times_s[ti - 1])) and float(times_s[ti]) > float(times_s[ti - 1]))
            else None
        )
        for c in clist:
            if not isinstance(c, Mapping):
                continue
            owners = c.get('owners') or ()
            if len(owners) != 2:
                continue
            o0 = _normalize_contact_owner(str(owners[0]), hands_set)
            o1 = _normalize_contact_owner(str(owners[1]), hands_set)
            sdist = _finite_float(c.get('signed_distance_m'))
            if sdist is not None:
                has_signed_dist = True
                if sdist < 0.0:
                    pen_mm = -sdist * 1000.0
                    if o0.startswith('hand:') and o1.startswith('hand:'):
                        max_self_pen_mm = max(max_self_pen_mm, pen_mm)
                    if (o0 in tracked_set and o1 in env_owner_names) or (o1 in tracked_set and o0 in env_owner_names):
                        max_obj_table_pen_mm = max(max_obj_table_pen_mm, pen_mm)

            if not c.get('active_constraint', True):
                continue
            fn_val = _finite_float(c.get('normal_force_n'))
            if fn_val is None or fn_val <= 0.0:
                continue
            pw = (
                c.get('position_world_m')
                if c.get('position_world_m') is not None
                else (c.get('position_world') if c.get('position_world') is not None else (c.get('pos_world') if c.get('pos_world') is not None else c.get('pos')))
            )
            pw_arr: np.ndarray | None = None
            if pw is not None and len(pw) == 3:
                try:
                    cand = np.asarray(pw, dtype=np.float64)
                    if cand.shape == (3,) and np.all(np.isfinite(cand)):
                        pw_arr = cand
                except (TypeError, ValueError):
                    pw_arr = None
            tv_vec, tv_speed, tv_known = _parse_tangential_velocity_speed(c)
            # Single-direction guard when reconstructing directed rows from STEP_SERIES prevents 2x hand-hand counting
            dir_pairs = ((0, 1, o0, o1),) if c.get('_directed_from_step_series') else ((0, 1, o0, o1), (1, 0, o1, o0))
            for s_idx, other_idx, this_o, other_o in dir_pairs:
                if not (this_o.startswith('hand:') and other_o != this_o):
                    continue
                hside = this_o.removeprefix('hand:')
                reg = _resolve_contact_region(c, s_idx, hside, lookup)
                hgeom = _resolve_contact_geom_name(c, s_idx, lookup)
                ogeom = _resolve_contact_geom_name(c, other_idx, lookup)
                p_loc = _to_object_local(other_o, ti, pw_arr)
                blp_obj = _extract_contact_local_point_obj(c, other_idx)

                dkey = f'{hside}:{reg}'
                darr = per_digit_force_n.setdefault(dkey, np.zeros(T, dtype=np.float64))
                darr[ti] += fn_val
                re_k = (hside, reg, other_o)
                larr = re_load_map.setdefault(re_k, np.zeros(T, dtype=np.float64))
                larr[ti] += fn_val
                aarr = re_act_map.setdefault(re_k, np.zeros(T, dtype=bool))
                aarr[ti] = True
                if other_o in env_owner_names and ('palm' in reg.lower()):
                    palm_table_max_force_n = max(palm_table_max_force_n, fn_val)

                rf_map = step_reg_forces.setdefault((hside, other_o), {})
                rf_map[reg] = rf_map.get(reg, 0.0) + fn_val

                acc.add_sample(
                    owner_id=other_o,
                    hand_side=hside,
                    hand_region=reg,
                    hand_geom=hgeom,
                    obj_subgeom=ogeom,
                    p_loc=p_loc,
                    body_local_pos=blp_obj,
                    weight_fn=fn_val,
                    tv_vec=tv_vec,
                    tv_speed=tv_speed,
                    tv_known=tv_known,
                )
        t_step = float(times_s[ti]) if ti < len(times_s) and math.isfinite(float(times_s[ti])) else 0.0
        for (hside, owner_id), rmap in step_reg_forces.items():
            primary_reg = max(rmap.items(), key=lambda kv: (kv[1], kv[0]))[0]
            active_regs = tuple(sorted(rmap.keys()))
            evolution_steps.setdefault((hside, owner_id), []).append(
                (ti, t_step, active_regs, primary_reg, sum(rmap.values()))
            )
        acc.commit_step(ti, dt_i)

    def _longest_active_s(act_mask: np.ndarray) -> float:
        best_s = 0.0
        cur_start: float | None = None
        for ti in range(len(act_mask)):
            t_cur = float(times_s[ti]) if ti < len(times_s) and math.isfinite(float(times_s[ti])) else None
            if bool(act_mask[ti]):
                if cur_start is None:
                    cur_start = t_cur
                if cur_start is not None and t_cur is not None:
                    best_s = max(best_s, max(0.0, t_cur - cur_start))
            else:
                cur_start = None
        return round(best_s, 6)

    global_ratios: dict[str, float] = {}
    for dkey, arr in sorted(per_digit_force_n.items()):
        if np.any(contacts_measured):
            global_ratios[dkey] = round(float(np.mean(arr[contacts_measured] > 0.0)), 4)

    by_object: dict[str, dict[str, Any]] = {}
    obj_load_sums: dict[str, dict[str, float]] = {}
    persistence_by_obj: dict[str, dict[str, dict[str, Any]]] = {}

    for (hside, reg, owner_id), l_col in sorted(re_load_map.items()):
        a_col = re_act_map[(hside, reg, owner_id)]
        k_col = contacts_measured
        reg_key = f'{hside}:{reg}'
        is_dyn = owner_id in tracked_set
        is_env = (owner_id in env_owner_names) and not is_dyn
        ent_entry = by_object.setdefault(
            owner_id,
            dict(
                is_dynamic=bool(is_dyn),
                is_environment=bool(is_env),
                region_ratios={},
                peak_force_n={},
                mean_active_force_n={},
                active_steps={},
            ),
        )
        n_known = int(np.sum(k_col))
        if n_known > 0:
            act_k = a_col & k_col
            n_act = int(np.sum(act_k))
            frac = round(float(n_act) / float(n_known), 4)
            ent_entry['region_ratios'][reg_key] = frac
            ent_entry['active_steps'][reg_key] = n_act
            fin_loads = l_col[k_col & np.isfinite(l_col)]
            if fin_loads.size:
                ent_entry['peak_force_n'][reg_key] = round(float(np.max(fin_loads)), 4)
                act_loads = l_col[act_k & np.isfinite(l_col)]
                ent_entry['mean_active_force_n'][reg_key] = round(float(np.mean(act_loads)), 4) if act_loads.size else 0.0
                obj_load_sums.setdefault(owner_id, {})[reg_key] = float(np.sum(np.maximum(fin_loads, 0.0)))
            persistence_by_obj.setdefault(owner_id, {})[reg_key] = dict(
                active_fraction=frac,
                max_contiguous_active_s=_longest_active_s(act_k),
                loaded_slide_mm=UNMEASURED if n_act > 0 else None,
                loaded_slide_source=UNMEASURED,
                cop_migration_mm=None,
                loaded_sample_count=n_act,
            )

    local_contact_positions: dict[str, dict[str, Any]] = {}
    for (owner_id, reg_key), st in sorted(acc.reg_local_stats.items()):
        cnt = int(st['count'])
        if cnt <= 0:
            continue
        frame_tag = 'object_local' if owner_id in objects_poses else 'world'
        o_entry = local_contact_positions.setdefault(owner_id, dict(frame=frame_tag, by_region={}))
        o_entry.setdefault('by_region', {})[reg_key] = dict(
            mean_xyz_m=[round(float(v), 5) for v in (st['sum_xyz'] / float(cnt))],
            min_xyz_m=[round(float(v), 5) for v in st['min_xyz']],
            max_xyz_m=[round(float(v), 5) for v in st['max_xyz']],
            sample_count=cnt,
        )
        cop_mm = round(float(st['cop_m']) * 1000.0, 4)
        p_ent = persistence_by_obj.setdefault(owner_id, {}).get(reg_key)
        if isinstance(p_ent, dict):
            p_ent['cop_migration_mm'] = cop_mm

    for (owner_id, reg_key), sl in sorted(acc.reg_slide_stats.items()):
        p_ent = persistence_by_obj.setdefault(owner_id, {}).get(reg_key)
        if isinstance(p_ent, dict):
            if sl['tv_known'] and not sl['tv_missing']:
                p_ent['loaded_slide_mm'] = round(float(sl['slide_m']) * 1000.0, 4)
                p_ent['loaded_slide_source'] = 'tangential_relative_velocity_world_m_s'
            else:
                p_ent['loaded_slide_mm'] = UNMEASURED
                p_ent['loaded_slide_source'] = UNMEASURED

    pair_persistence_by_obj: dict[str, dict[str, dict[str, Any]]] = {}
    for (owner_id, pair_id), pst in sorted(acc.pair_stats.items()):
        cnt = int(pst['count'])
        if cnt <= 0:
            continue
        frame_tag = 'object_local' if owner_id in objects_poses else 'world'
        o_entry = local_contact_positions.setdefault(owner_id, dict(frame=frame_tag, by_region={}))
        by_cp = o_entry.setdefault('by_contact_pair', {})
        pos_cnt = int(pst['pos_count'])
        mean_fn = round(float(pst['force_sum']) / float(cnt), 4)
        peak_fn = round(float(pst['peak_force']), 4)
        if pos_cnt > 0 and pst['min_xyz'] is not None and pst['max_xyz'] is not None:
            by_cp[pair_id] = dict(
                hand_side=pst['hand_side'],
                hand_region=pst['hand_region'],
                hand_geom=pst['hand_geom'],
                obj_entity=pst['obj_entity'],
                obj_subgeom=pst['obj_subgeom'],
                mean_xyz_m=[round(float(v), 5) for v in (pst['sum_xyz'] / float(pos_cnt))],
                min_xyz_m=[round(float(v), 5) for v in pst['min_xyz']],
                max_xyz_m=[round(float(v), 5) for v in pst['max_xyz']],
                mean_normal_force_n=mean_fn,
                peak_normal_force_n=peak_fn,
                sample_count=cnt,
            )
        if pst['tv_known'] and not pst['tv_missing']:
            p_slide_val: float | str = round(float(pst['slide_m']) * 1000.0, 4)
            p_slide_src = 'tangential_relative_velocity_world_m_s'
        else:
            p_slide_val = UNMEASURED
            p_slide_src = UNMEASURED
        pair_persistence_by_obj.setdefault(owner_id, {})[pair_id] = dict(
            hand_side=pst['hand_side'],
            hand_region=pst['hand_region'],
            hand_geom=pst['hand_geom'],
            obj_entity=pst['obj_entity'],
            obj_subgeom=pst['obj_subgeom'],
            loaded_slide_mm=p_slide_val,
            loaded_slide_source=p_slide_src,
            cop_migration_mm=round(float(pst['cop_m']) * 1000.0, 4),
            mean_normal_force_n=mean_fn,
            peak_normal_force_n=peak_fn,
            loaded_sample_count=cnt,
        )

    debounced_reversals_by_pair: dict[str, int] = {}
    for (hside, owner_id), rst in sorted(acc.pair_reversal_stats.items()):
        debounced_reversals_by_pair[f'hand:{hside}->{owner_id}'] = int(rst['reversals'])
        rmap = persistence_by_obj.get(owner_id) or {}
        for rk, p_ent in rmap.items():
            if rk.startswith(f'{hside}:'):
                p_ent['debounced_loaded_reversals'] = int(rst['reversals'])

    grand_load_n = sum(sum(rm.values()) for rm in obj_load_sums.values())
    normal_load_shares: dict[str, dict[str, Any]] = {}
    for owner_id, rmap in sorted(obj_load_sums.items()):
        o_sum = sum(rmap.values())
        reg_shares = {rk: round(rv / o_sum, 4) if o_sum > 0.0 else 0.0 for rk, rv in sorted(rmap.items())}
        normal_load_shares[owner_id] = dict(
            object_load_sum_n=round(o_sum, 4),
            object_share_of_total=round(o_sum / grand_load_n, 4) if grand_load_n > 0.0 else 0.0,
            region_shares=reg_shares,
        )

    all_pers_owners = sorted(set(persistence_by_obj.keys()) | set(pair_persistence_by_obj.keys()))
    persistence_and_slide: dict[str, dict[str, Any]] = {}
    for owner_id in all_pers_owners:
        p_entry: dict[str, Any] = dict(by_region=copy.deepcopy(persistence_by_obj.get(owner_id) or {}))
        if owner_id in pair_persistence_by_obj:
            p_entry['by_contact_pair'] = copy.deepcopy(pair_persistence_by_obj[owner_id])
        persistence_and_slide[owner_id] = p_entry

    primary_contact_evolution: dict[str, list[dict[str, Any]]] = {}
    for (hside, owner_id), items in sorted(evolution_steps.items()):
        intervals: list[dict[str, Any]] = []
        for ti_s, t_s, active_regs, primary_reg, f_sum_step in items:
            if (
                intervals
                and intervals[-1]['entity'] == owner_id
                and intervals[-1]['primary_region'] == primary_reg
                and tuple(intervals[-1]['active_regions']) == active_regs
                and ti_s == intervals[-1]['end_step'] + 1
            ):
                intervals[-1]['end_step'] = ti_s
                intervals[-1]['end_time_s'] = round(t_s, 6)
                intervals[-1]['peak_force_n'] = round(max(intervals[-1]['peak_force_n'], f_sum_step), 4)
            else:
                intervals.append(
                    dict(
                        entity=owner_id,
                        primary_region=primary_reg,
                        active_regions=list(active_regs),
                        start_step=ti_s,
                        end_step=ti_s,
                        start_time_s=round(t_s, 6),
                        end_time_s=round(t_s, 6),
                        peak_force_n=round(f_sum_step, 4),
                    )
                )
        primary_contact_evolution.setdefault(hside, []).extend(intervals)
    for hside in primary_contact_evolution:
        primary_contact_evolution[hside].sort(key=lambda r: (r['start_step'], r['entity']))

    return dict(
        global_region_ratios=global_ratios,
        by_object=by_object,
        local_contact_positions=local_contact_positions,
        normal_load_shares=normal_load_shares,
        persistence_and_slide=persistence_and_slide,
        debounced_loaded_reversals_by_pair=debounced_reversals_by_pair,
        debounced_loaded_reversals=int(sum(debounced_reversals_by_pair.values())),
        primary_contact_evolution=primary_contact_evolution,
        max_self_pen_mm=round(max_self_pen_mm, 4) if has_signed_dist else 0.0,
        max_obj_table_pen_mm=round(max_obj_table_pen_mm, 4) if has_signed_dist else 0.0,
        palm_table_max_force_n=round(palm_table_max_force_n, 4),
    )


__all__ = [
    'HandContactAccumulator',
    '_compute_contact_telemetry_core',
    '_extract_contact_local_point_obj',
    '_finite_float',
    '_normalize_contact_owner',
    '_parse_tangential_velocity_speed',
    '_resolve_contact_geom_name',
    '_resolve_contact_region',
    'build_contact_lookup',
]
