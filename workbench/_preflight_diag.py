"""Read-only preflight clearance & clock-drift diagnostics mounted at ``ctx.diag``.

Design invariants:
- Strictly read-only: executes all MuJoCo geometry queries on a private ``MjData(ctx.model)``
  (zero mutation of ``ctx.data`` or ``ctx._data``).
- Zero imports from ``workbench.timing`` (uses an injected monotonic ``clock_fn`` callback
  provided by read-only host ``workbench/context.py``).
- Respects MuJoCo exact collision filtering: ``contype`` / ``conaffinity`` bitmasks,
  parent-child body exclusions, and ``<contact><exclude>`` (``model.exclude_signature``).
- Uses SSOT ``_raw_geom_pair_distance`` (backed by ``_mesh_witness.py``) so MuJoCo 3.3.7
  multi-hull CoACD witness artifacts never produce bogus ``0.0`` clearance ghosts.
- Includes BOTH moving dynamic objects and stationary free obstacles (plus static env geoms
  when ``exclude_static_env=False``).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np

from ._kin_hand_geom import _raw_geom_pair_distance, resolve_affine_position_servo_map
from ._kin_polish import _interp_pose_track
from .candidate import Candidate, RolloutResult, UNMEASURED
from .kinematics_math import quat_hemisphere_align, quat_normalize_wxyz
from .sandbox import _ExplicitNamespaceProxy, _FrozenProxyMeta

_MUJOCO_EXCLUDE_SHIFT: int = 16


def _excluded_body_pair_set(model: mujoco.MjModel) -> frozenset[tuple[int, int]]:
    """Decode MuJoCo ``<contact><exclude>`` signatures into sorted ``(b1, b2)`` body-ID pairs."""
    n_ex = int(getattr(model, 'nexclude', 0) or 0)
    if n_ex <= 0:
        return frozenset()
    sigs = np.asarray(model.exclude_signature, dtype=np.int64).reshape(-1)
    pairs: set[tuple[int, int]] = set()
    for sig in sigs[:n_ex].tolist():
        b1 = int(sig) >> _MUJOCO_EXCLUDE_SHIFT
        b2 = int(sig) & ((1 << _MUJOCO_EXCLUDE_SHIFT) - 1)
        if b1 > b2:
            b1, b2 = b2, b1
        pairs.add((b1, b2))
    return frozenset(pairs)


def _geoms_can_collide(
    model: mujoco.MjModel,
    g1: int,
    g2: int,
    excluded_pairs: frozenset[tuple[int, int]],
) -> bool:
    """Mirror MuJoCo ``mj_collideGeoms`` pair eligibility (bitmasks, body hierarchy, ``<exclude>``)."""
    if g1 == g2:
        return False
    ct1, ca1 = int(model.geom_contype[g1]), int(model.geom_conaffinity[g1])
    ct2, ca2 = int(model.geom_contype[g2]), int(model.geom_conaffinity[g2])
    if ((ct1 & ca2) == 0) and ((ct2 & ca1) == 0):
        return False
    b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
    if b1 == b2:
        return False
    w1, w2 = int(model.body_weldid[b1]), int(model.body_weldid[b2])
    if w1 == w2:
        return False
    # MuJoCo parent-child filter applies only to non-world welded bodies (worldbody=0 ALWAYS collides with free/mocap bodies!)
    if w1 > 0 and w2 > 0:
        pw1 = int(model.body_weldid[int(model.body_parentid[w1])])
        pw2 = int(model.body_weldid[int(model.body_parentid[w2])])
        if pw1 == w2 or pw2 == w1:
            return False
    pair_key = (b1, b2) if b1 < b2 else (b2, b1)
    if pair_key in excluded_pairs:
        return False
    return True


def _populate_private_data(
    ctx: Any,
    cand_or_row: Any,
    t_s: float | None,
) -> tuple[mujoco.MjData, float, str]:
    """Populate a private ``MjData`` at ``t_s`` from ``RolloutResult``, ``Candidate``, or ``ctx._data``."""
    m = ctx.model
    d_priv = mujoco.MjData(m)
    mujoco.mj_resetData(m, d_priv)
    int_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)

    if t_s is not None and (isinstance(t_s, (bool, np.bool_)) or not math.isfinite(float(t_s))):
        raise ValueError(f't_s must be finite float or None, got {t_s!r}')
    win_t0 = float(ctx._window_s[0])
    if isinstance(cand_or_row, RolloutResult):
        obs = ctx._load_observed_rollout_states(cand_or_row)
        rt = obs['reference_times_s']
        si = obs['state_integration']
        sc = obs['state_ctrl']
        target_t = float(rt[0]) if t_s is None else float(t_s)
        idx = int(np.argmin(np.abs(rt - target_t)))
        mujoco.mj_setState(m, d_priv, si[idx], int_spec)
        if sc is not None and idx < len(sc) and int(m.nu) > 0 and sc.shape[1] == int(m.nu):
            d_priv.ctrl[:] = sc[idx]
        mujoco.mj_forward(m, d_priv)
        return d_priv, float(rt[idx]), 'rollout_state'

    # Start from authoritative internal initial/formal_reset state (never touches ctx.data)
    buf = np.empty(int(mujoco.mj_stateSize(m, int_spec)), dtype=np.float64)
    mujoco.mj_getState(m, ctx._data, buf, int_spec)
    mujoco.mj_setState(m, d_priv, buf, int_spec)

    if cand_or_row is None:
        mujoco.mj_forward(m, d_priv)
        eff_t = win_t0 if t_s is None else float(t_s)
        return d_priv, eff_t, 'formal_reset_state'

    if isinstance(cand_or_row, Candidate):
        dense = cand_or_row.dense_commands
        rt = np.asarray(dense['reference_time_s'], dtype=np.float64)[:-1]
        if rt.size == 0:
            raise ValueError('Candidate has empty command sequence')
        target_t = float(rt[0]) if t_s is None else float(t_s)
        idx = int(np.argmin(np.abs(rt - target_t)))
        eff_t = float(rt[idx])
        hand_order = list(dense.get('hand_order') or ())
        w_pos = np.asarray(dense['wrist_position_world_m'], dtype=np.float64)
        w_quat = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64)
        act_t = np.asarray(dense['actuator_target'], dtype=np.float64)

        # Build weld-equality lookup so any mocap body welded to a hand root body is updated in lockstep
        weld_mocap_by_body: dict[int, int] = {}
        for ei in range(int(m.neq)):
            if int(m.eq_type[ei]) != int(mujoco.mjtEq.mjEQ_WELD):
                continue
            b_a, b_b = int(m.eq_obj1id[ei]), int(m.eq_obj2id[ei])
            if 0 <= b_a < int(m.nbody) and 0 <= b_b < int(m.nbody):
                ma, mb = int(m.body_mocapid[b_a]), int(m.body_mocapid[b_b])
                if ma >= 0 and mb < 0:
                    weld_mocap_by_body[b_b] = ma
                elif mb >= 0 and ma < 0:
                    weld_mocap_by_body[b_a] = mb

        for h_slot, side in enumerate(hand_order):
            h_meta = next((h for h in ctx.meta['hands'] if str(h.get('side')) == str(side)), None)
            if h_meta is None:
                continue
            p_w = w_pos[idx, h_slot]
            q_w = quat_normalize_wxyz(w_quat[idx, h_slot].reshape(1, 4))[0]
            root_bid = int(h_meta['body_id'])
            # SSOT parity with _kin_hand_geom.compute_hand_fk: write free-joint root qpos AND mocap pose!
            j_adr = int(m.body_jntadr[root_bid])
            j_num = int(m.body_jntnum[root_bid])
            for ji in range(j_adr, j_adr + j_num):
                if int(m.jnt_type[ji]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qa = int(m.jnt_qposadr[ji])
                    d_priv.qpos[qa : qa + 3] = p_w
                    d_priv.qpos[qa + 3 : qa + 7] = q_w
                    break
            mid = int(m.body_mocapid[root_bid]) if 0 <= root_bid < int(m.nbody) else -1
            if mid < 0:
                mid = weld_mocap_by_body.get(root_bid, -1)
            if 0 <= mid < int(m.nmocap):
                d_priv.mocap_pos[mid] = p_w
                d_priv.mocap_quat[mid] = q_w
            aids = np.asarray(h_meta['actuator_ids'], dtype=np.int64)
            jids = np.asarray(h_meta['joint_ids'], dtype=np.int64)
            if aids.size > 0 and aids.size == jids.size and list(m.actuator_trnid[aids, 0]) == jids.tolist():
                u_vec = act_t[idx, aids]
                d_priv.ctrl[aids] = u_vec
                try:
                    servo = resolve_affine_position_servo_map(m, aids, jids, str(side))
                    q_adrs = np.asarray(m.jnt_qposadr[jids], dtype=np.int64)
                    d_priv.qpos[q_adrs] = servo['q_offset'] + servo['dq_du'] * u_vec
                except ValueError:
                    pass

        # Update dynamic object & passive mechanism poses to their reference pose at eff_t when available
        for obj in (ctx.meta.get('objects') or ()):
            oid = str(obj.get('id') or '')
            bid = obj.get('body_id')
            if not oid or bid is None:
                continue
            try:
                tr_o = ctx.kin.object_reference_track(oid)
                op, oq = _interp_pose_track(tr_o['times_s'], tr_o['pos_world_m'], tr_o['quat_wxyz'], np.array([eff_t]))
                j_adr = int(m.body_jntadr[int(bid)])
                if j_adr >= 0 and int(m.jnt_type[j_adr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qa = int(m.jnt_qposadr[j_adr])
                    d_priv.qpos[qa : qa + 3] = op[0]
                    d_priv.qpos[qa + 3 : qa + 7] = oq[0]
            except (KeyError, ValueError, TypeError, AttributeError):
                pass
        try:
            for pm in (ctx.kin.discover_passive_mechanisms() or ()):
                jname = str(pm.get('joint_name') or '')
                jid_p = pm.get('joint_id')
                if not jname or jid_p is None:
                    continue
                ref_pj = ctx.kin.passive_joint_reference_track(jname)
                if isinstance(ref_pj, Mapping) and ref_pj.get('times_s') is not None and ref_pj.get('qpos') is not None:
                    q_val = float(np.interp(eff_t, np.asarray(ref_pj['times_s'], dtype=np.float64), np.asarray(ref_pj['qpos'], dtype=np.float64)))
                    d_priv.qpos[int(m.jnt_qposadr[int(jid_p)])] = q_val
        except (KeyError, ValueError, TypeError, AttributeError):
            pass

        mujoco.mj_forward(m, d_priv)
        return d_priv, eff_t, 'candidate_kinematic_pose'

    raise TypeError(f'Expected Candidate, RolloutResult, or None; got {type(cand_or_row).__name__}')


def screen_clearance(
    ctx: Any,
    cand_or_row: Any = None,
    *,
    t_s: float | None = None,
    sides: Sequence[str] | None = None,
    entities: Sequence[str] | None = None,
    dist_cutoff_m: float = 0.05,
    exclude_static_env: bool = False,
    max_nearest: int = 10,
) -> dict[str, Any]:
    """Screen hand-vs-scene signed clearances on a private ``MjData`` with exact MuJoCo exclusions & witness repair."""
    if isinstance(dist_cutoff_m, (bool, np.bool_)) or not (math.isfinite(float(dist_cutoff_m)) and float(dist_cutoff_m) > 0.0):
        raise ValueError(f'dist_cutoff_m must be finite positive float, got {dist_cutoff_m!r}')
    if isinstance(max_nearest, (bool, np.bool_)) or int(max_nearest) < 1:
        raise ValueError(f'max_nearest must be positive int, got {max_nearest!r}')

    m = ctx.model
    d_priv, eff_t, pose_source = _populate_private_data(ctx, cand_or_row, t_s)
    excluded = _excluded_body_pair_set(m)

    req_sides = {str(s).strip().lower() for s in sides} if sides is not None else None
    hand_geoms: list[tuple[str, int, str]] = []
    all_hand_bodies: set[int] = set()
    for h in (ctx.meta.get('hands') or ()):
        side = str(h.get('side') or '').strip().lower()
        for b in (h.get('body_ids') or ()):
            all_hand_bodies.add(int(b))
        if req_sides is not None and side not in req_sides:
            continue
        hb_set = {int(b) for b in (h.get('body_ids') or ())}
        for g in range(int(m.ngeom)):
            if int(m.geom_bodyid[g]) in hb_set and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0):
                gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f'geom_{g}'
                hand_geoms.append((side, g, gname))

    # Map every non-hand collision geom (dynamic objects, stationary free obstacles, AND static env geoms)
    body_to_entity: dict[int, str] = {}
    for o in (ctx.meta.get('objects') or ()):
        oid = str(o.get('id') or '')
        for b in (o.get('body_ids') or ()):
            body_to_entity[int(b)] = oid

    req_entities = {str(e).strip() for e in entities} if entities is not None else None
    scene_geoms: list[tuple[str, int, str, bool]] = []
    for g in range(int(m.ngeom)):
        bid = int(m.geom_bodyid[g])
        if bid in all_hand_bodies:
            continue
        if int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
            continue
        root_of_b = int(m.body_rootid[bid])
        is_static = (bid == 0) or (
            int(m.body_dofnum[bid]) == 0
            and int(m.body_dofnum[root_of_b]) == 0
            and bid not in body_to_entity
            and root_of_b not in body_to_entity
        )
        if exclude_static_env and is_static:
            continue
        ent_lbl = body_to_entity.get(bid)
        if not ent_lbl:
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ('world' if bid == 0 else f'body_{bid}')
            ent_lbl = f'static:{bname}' if is_static else bname
        if req_entities is not None and ent_lbl not in req_entities and ent_lbl.removeprefix('static:') not in req_entities:
            continue
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f'geom_{g}'
        scene_geoms.append((ent_lbl, g, gname, is_static))

    cutoff = float(dist_cutoff_m)
    seg = np.zeros(6, dtype=np.float64)
    pairs_out: list[dict[str, Any]] = []
    by_hand: dict[str, dict[str, Any]] = {}

    for side, hg, hg_name in hand_geoms:
        h_pos = d_priv.geom_xpos[hg]
        h_rb = float(m.geom_rbound[hg])
        for ent_lbl, sg, sg_name, is_static in scene_geoms:
            if not _geoms_can_collide(m, hg, sg, excluded):
                continue
            # Fast bounding-sphere cull (exact lower bound on Euclidean surface distance)
            s_rb = float(m.geom_rbound[sg])
            if h_rb > 0.0 and s_rb > 0.0:
                if float(np.linalg.norm(h_pos - d_priv.geom_xpos[sg])) - (h_rb + s_rb) > cutoff:
                    continue
            res = _raw_geom_pair_distance(m, d_priv, hg, sg, cutoff, seg)
            if res is None:
                continue
            dist_m, _pa, _pb, repaired = res
            is_pen = float(dist_m) < 0.0
            dist_mm = round(float(dist_m) * 1e3, 3)
            rec = {
                'side': side,
                'hand_geom': hg_name,
                'entity': ent_lbl,
                'scene_geom': sg_name,
                'is_static': bool(is_static),
                'clearance_mm': dist_mm,
                'is_penetrating': is_pen,
                'witness_repaired': bool(repaired),
                '_raw_dist_m': float(dist_m),
            }
            pairs_out.append(rec)
            cur = by_hand.get(side)
            if cur is None or float(dist_m) < cur['_min_dist_m']:
                by_hand[side] = {
                    '_min_dist_m': float(dist_m),
                    'min_clearance_mm': dist_mm,
                    'n_penetrations': (cur['n_penetrations'] if cur else 0) + (1 if is_pen else 0),
                    'worst_pair': {k: v for k, v in rec.items() if k != '_raw_dist_m'},
                }
            elif is_pen:
                cur['n_penetrations'] += 1

    pairs_out.sort(key=lambda r: (float(r['_raw_dist_m']), r['side'], r['entity'], r['hand_geom']))
    clean_pairs = [{k: v for k, v in r.items() if k != '_raw_dist_m'} for r in pairs_out]
    pens = [p for p in clean_pairs if bool(p['is_penetrating'])]
    for side_doc in by_hand.values():
        side_doc.pop('_min_dist_m', None)
    min_mm = float(clean_pairs[0]['clearance_mm']) if clean_pairs else None
    return {
        't_s': round(eff_t, 6),
        'pose_source': pose_source,
        'dist_cutoff_m': cutoff,
        'n_pairs_within_cutoff': len(clean_pairs),
        'n_penetrations': len(pens),
        'min_clearance_mm': min_mm,
        'penetrations': pens[: int(max_nearest)],
        'nearest_pairs': clean_pairs[: int(max_nearest)],
        'by_hand': by_hand,
    }


def _estimate_cross_corr_lag_s(
    t_grid: np.ndarray,
    sig_act: np.ndarray,
    sig_ref: np.ndarray,
) -> tuple[float | None, float | None]:
    """Estimate lag (seconds; >0 means actual lags behind ref, <0 means actual leads/early) via normalized xcorr."""
    n = int(t_grid.size)
    if n < 5 or sig_act.size != n or sig_ref.size != n:
        return None, None
    dt = float(np.median(np.diff(t_grid)))
    if not (math.isfinite(dt) and dt > 1e-6):
        return None, None
    a = np.asarray(sig_act, dtype=np.float64) - float(np.mean(sig_act))
    r = np.asarray(sig_ref, dtype=np.float64) - float(np.mean(sig_ref))
    na = float(np.linalg.norm(a))
    nr = float(np.linalg.norm(r))
    if not (math.isfinite(na) and math.isfinite(nr) and na > 1e-6 and nr > 1e-6):
        return None, None
    # Restrict search lag to at most half the window so overlap has >= 50% samples
    max_shift = max(1, n // 2)
    best_lag = 0
    best_corr = -2.0
    for k in range(-max_shift, max_shift + 1):
        # Positive k: actual(t) ≈ ref(t - k*dt) -> actual is DELAYED by +k*dt
        if k >= 0:
            a_sl = a[k:]
            r_sl = r[: n - k]
        else:
            a_sl = a[: n + k]
            r_sl = r[-k:]
        denom = float(np.linalg.norm(a_sl) * np.linalg.norm(r_sl))
        if denom <= 1e-9:
            continue
        corr = float(np.dot(a_sl, r_sl)) / denom
        if corr > best_corr:
            best_corr = corr
            best_lag = k
    if best_corr < -1.0:
        return None, None
    return round(float(best_lag * dt), 4), round(float(best_corr), 4)


def diagnose_clock_drift(
    ctx: Any,
    cand_or_row: Any,
    *,
    side: str | None = None,
    obj_id: Any = None,
    n_samples: int = 61,
    clock_fn: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Diagnose command/rollout clock monotonicity, sim-vs-reference clock drift, and hand/mechanism phase lag."""
    t_wall0 = float(clock_fn()) if callable(clock_fn) else None
    if isinstance(n_samples, (bool, np.bool_)) or int(n_samples) < 5:
        raise ValueError(f'n_samples must be int >= 5, got {n_samples!r}')

    win_t0, win_t1 = float(ctx._window_s[0]), float(ctx._window_s[1])
    out: dict[str, Any] = {
        'window_s': [round(win_t0, 6), round(win_t1, 6)],
        'sim_clock_drift': UNMEASURED,
        'phase_lag_by_hand': {},
        'phase_lag_by_passive_joint': {},
    }

    rt: np.ndarray
    obs: Mapping[str, Any] | None = None
    dense_cand: Mapping[str, Any] | None = None
    if isinstance(cand_or_row, RolloutResult):
        obs = ctx._load_observed_rollout_states(cand_or_row)
        rt = np.asarray(obs['reference_times_s'], dtype=np.float64).reshape(-1)
        out['source'] = 'rollout'
        sim_t = obs.get('actual_times_s')
        if sim_t is None:
            sim_t = obs.get('times_s')
        if sim_t is None:
            si_raw = obs.get('state_integration')
            if isinstance(si_raw, np.ndarray) and si_raw.ndim == 2 and si_raw.shape[1] >= 1:
                # MuJoCo mjSTATE_INTEGRATION slot 0 is authoritative mjSTATE_TIME (data.time)
                sim_t = si_raw[:, 0]
        if sim_t is not None:
            st = np.asarray(sim_t, dtype=np.float64).reshape(-1)
            if st.size == rt.size and st.size > 0 and bool(np.isfinite(st).all()) and bool(np.isfinite(rt).all()):
                rel_diff = (st - st[0]) - (rt - rt[0])
                out['sim_clock_drift'] = {
                    'start_offset_s': round(float(st[0] - rt[0]), 6),
                    'max_abs_elapsed_drift_s': round(float(np.max(np.abs(rel_diff))), 6),
                    'end_elapsed_drift_s': round(float(rel_diff[-1]), 6),
                }
    elif isinstance(cand_or_row, Candidate):
        dense_cand = cand_or_row.dense_commands
        rt = np.asarray(dense_cand['reference_time_s'], dtype=np.float64)[:-1]
        out['source'] = 'candidate'
    else:
        raise TypeError(f'Expected Candidate or RolloutResult; got {type(cand_or_row).__name__}')

    # Compute timeline diagnostics FIRST so non-monotone or flat timelines report cleanly instead of crashing!
    fin_rt = bool(rt.size > 0 and np.isfinite(rt).all())
    diffs = np.diff(rt) if rt.size >= 2 else np.array([], dtype=np.float64)
    n_non_mono = int(np.sum((~np.isfinite(diffs)) | (diffs <= 0.0))) if diffs.size > 0 else 0
    span_s = float(rt[-1] - rt[0]) if (rt.size >= 2 and fin_rt) else 0.0
    out['timeline'] = {
        'n_steps': int(rt.size),
        't_start_s': round(float(rt[0]), 6) if (rt.size > 0 and math.isfinite(float(rt[0]))) else None,
        't_end_s': round(float(rt[-1]), 6) if (rt.size > 0 and math.isfinite(float(rt[-1]))) else None,
        'span_s': round(span_s, 6) if math.isfinite(span_s) else None,
        'dropped_head_s': round(max(0.0, float(rt[0]) - win_t0), 6) if (rt.size > 0 and math.isfinite(float(rt[0]))) else None,
        'dropped_tail_s': round(max(0.0, win_t1 - float(rt[-1])), 6) if (rt.size > 0 and math.isfinite(float(rt[-1]))) else None,
        'dt_min_s': round(float(np.min(diffs)), 6) if (diffs.size > 0 and bool(np.isfinite(diffs).all())) else None,
        'dt_median_s': round(float(np.median(diffs)), 6) if (diffs.size > 0 and bool(np.isfinite(diffs).all())) else None,
        'dt_max_s': round(float(np.max(diffs)), 6) if (diffs.size > 0 and bool(np.isfinite(diffs).all())) else None,
        'n_non_monotone': n_non_mono,
    }

    # Only run intent & phase cross-correlation when timeline is finite, strictly increasing, and non-degenerate!
    can_phase_xcorr = bool(fin_rt and rt.size >= 5 and n_non_mono == 0 and span_s > 1e-6)
    if can_phase_xcorr and obs is not None:
        si_obs = obs['state_integration']
        m = ctx.model
        d_priv = mujoco.MjData(m)
        ts_grid = np.linspace(float(rt[0]), float(rt[-1]), int(n_samples))
        intent = ctx.intent(float(rt[0]), float(rt[-1]), num_samples=int(n_samples))
        htracks = intent.get('hand_tracks') or {}
        hands_to_check = [
            h for h in (ctx.meta.get('hands') or ())
            if side is None or str(h.get('side')) == str(side)
        ]
        wrist_act: dict[str, np.ndarray] = {str(h['side']): np.empty((len(ts_grid), 3), dtype=np.float64) for h in hands_to_check}
        passive_specs: list[dict[str, Any]] = []
        try:
            for pm in (ctx.kin.discover_passive_mechanisms() or ()):
                if obj_id is not None and str(pm.get('root_entity_id') or '') != str(obj_id):
                    continue
                jn = str(pm.get('joint_name') or '')
                jid_p = pm.get('joint_id')
                if not jn or jid_p is None:
                    continue
                ref_pj = ctx.kin.passive_joint_reference_track(jn, t0=float(rt[0]), t1=float(rt[-1]))
                if isinstance(ref_pj, Mapping) and ref_pj.get('times_s') is not None and ref_pj.get('qpos') is not None:
                    passive_specs.append({
                        'joint_name': jn,
                        'qadr': int(m.jnt_qposadr[int(jid_p)]),
                        'q_ref': np.interp(ts_grid, np.asarray(ref_pj['times_s'], dtype=np.float64), np.asarray(ref_pj['qpos'], dtype=np.float64)),
                        'q_act': np.empty((len(ts_grid),), dtype=np.float64),
                    })
        except (KeyError, ValueError, TypeError, AttributeError):
            passive_specs = []

        for i, tv in enumerate(ts_grid):
            o_idx = int(np.argmin(np.abs(rt - float(tv))))
            mujoco.mj_resetData(m, d_priv)
            mujoco.mj_setState(m, d_priv, si_obs[o_idx], int(mujoco.mjtState.mjSTATE_INTEGRATION))
            mujoco.mj_kinematics(m, d_priv)
            for h in hands_to_check:
                wrist_act[str(h['side'])][i] = d_priv.xpos[int(h['body_id'])]
            for ps in passive_specs:
                ps['q_act'][i] = float(d_priv.qpos[ps['qadr']])

        for h in hands_to_check:
            s_key = str(h['side'])
            ref_h = htracks.get(s_key)
            if ref_h is None:
                continue
            sp_act = np.linalg.norm(np.gradient(wrist_act[s_key], ts_grid, axis=0), axis=1)
            sp_ref = np.linalg.norm(np.gradient(np.asarray(ref_h.pos_world_m, dtype=np.float64), ts_grid, axis=0), axis=1)
            lag_s, corr = _estimate_cross_corr_lag_s(ts_grid, sp_act, sp_ref)
            out['phase_lag_by_hand'][s_key] = {
                'estimated_lag_s': lag_s,
                'peak_corr': corr,
                'signal': 'wrist_speed_m_s',
            }
        for ps in passive_specs:
            lag_s, corr = _estimate_cross_corr_lag_s(ts_grid, ps['q_act'], ps['q_ref'])
            out['phase_lag_by_passive_joint'][ps['joint_name']] = {
                'estimated_lag_s': lag_s,
                'peak_corr': corr,
                'signal': 'passive_qpos',
            }
    elif can_phase_xcorr and dense_cand is not None:
        ts_grid = np.linspace(float(rt[0]), float(rt[-1]), int(n_samples))
        intent = ctx.intent(float(rt[0]), float(rt[-1]), num_samples=int(n_samples))
        htracks = intent.get('hand_tracks') or {}
        hand_order = list(dense_cand.get('hand_order') or ())
        w_pos = np.asarray(dense_cand['wrist_position_world_m'], dtype=np.float64)
        for h_slot, s_key in enumerate(hand_order):
            if side is not None and str(s_key) != str(side):
                continue
            ref_h = htracks.get(str(s_key))
            if ref_h is None:
                continue
            p_cmd = np.column_stack([np.interp(ts_grid, rt, w_pos[:, h_slot, d]) for d in range(3)])
            sp_cmd = np.linalg.norm(np.gradient(p_cmd, ts_grid, axis=0), axis=1)
            sp_ref = np.linalg.norm(np.gradient(np.asarray(ref_h.pos_world_m, dtype=np.float64), ts_grid, axis=0), axis=1)
            lag_s, corr = _estimate_cross_corr_lag_s(ts_grid, sp_cmd, sp_ref)
            out['phase_lag_by_hand'][str(s_key)] = {
                'estimated_lag_s': lag_s,
                'peak_corr': corr,
                'signal': 'commanded_wrist_speed_m_s',
            }

    if t_wall0 is not None and callable(clock_fn):
        out['diag_wall_s'] = round(max(0.0, float(clock_fn()) - t_wall0), 6)
    return out


class _ImmutableDiagCallable(metaclass=_FrozenProxyMeta):
    """Read-only callable wrapper preventing arbitrary attribute injection (`fn.pwned = ...`) in sandbox."""

    __slots__ = ('_fn', '_label')

    def __init__(self, fn: Callable[..., Any], label: str) -> None:
        object.__setattr__(self, '_fn', fn)
        object.__setattr__(self, '_label', str(label))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return object.__getattribute__(self, '_fn')(*args, **kwargs)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('Sandboxed diagnostic callable is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('Sandboxed diagnostic callable is read-only')

    def __repr__(self) -> str:
        return f"<DiagCallable {object.__getattribute__(self, '_label')!r}>"


def build_diag_namespace(
    ctx: Any,
    *,
    clock_fn: Callable[[], float] | None = None,
) -> _ExplicitNamespaceProxy:
    """Build immutable ``_ExplicitNamespaceProxy('ctx.diag', ...)`` with zero internal handle leakage."""

    def _screen_clearance(
        cand_or_row: Any = None,
        *,
        t_s: float | None = None,
        sides: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        dist_cutoff_m: float = 0.05,
        exclude_static_env: bool = False,
        max_nearest: int = 10,
    ) -> dict[str, Any]:
        return screen_clearance(
            ctx,
            cand_or_row,
            t_s=t_s,
            sides=sides,
            entities=entities,
            dist_cutoff_m=dist_cutoff_m,
            exclude_static_env=exclude_static_env,
            max_nearest=max_nearest,
        )

    def _diagnose_clock_drift(
        cand_or_row: Any,
        *,
        side: str | None = None,
        obj_id: Any = None,
        n_samples: int = 61,
    ) -> dict[str, Any]:
        return diagnose_clock_drift(
            ctx,
            cand_or_row,
            side=side,
            obj_id=obj_id,
            n_samples=n_samples,
            clock_fn=clock_fn,
        )

    return _ExplicitNamespaceProxy(
        'ctx.diag',
        {
            'screen_clearance': _ImmutableDiagCallable(_screen_clearance, 'ctx.diag.screen_clearance'),
            'diagnose_clock_drift': _ImmutableDiagCallable(_diagnose_clock_drift, 'ctx.diag.diagnose_clock_drift'),
        },
    )


__all__ = [
    'build_diag_namespace',
    'diagnose_clock_drift',
    'screen_clearance',
]
