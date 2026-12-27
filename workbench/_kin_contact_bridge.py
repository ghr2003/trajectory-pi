"""Embodiment-agnostic clearance-projected contact span synthesis (entry -> loaded carry -> exit).

Design invariants (strictly white-box & red-line compliant):
- Zero hardcoded digit names, actuator names, object IDs, or geometric templates: works on any
  multi-chain manipulator and any rigid object tracked by ``object_reference_track``.
- Zero ``ctx.data`` mutation and zero hidden ``mj_step``: delegates 100% to SSOT
  ``fit_contact_keyframe``, ``apply_contact_preload``, ``transport_hand_keyframe``, and
  ``interpolate_hand_path``.
- When given a list of preload dictionaries, computes the collision-free entry/exit
  transition keyframes ONCE and shares them across all preload candidates for single-turn
  parallel ``ctx.eval_native(cands)`` screening.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from ._kin_comotion import _interp_pose_track
from ._kin_contact_ik import (
    _blend_keyframes,
    _extract_cand_and_dense,
    _quintic_ramp,
    _require_finite_float_not_bool,
    _require_float_sequence,
    _require_int_not_bool,
    _resolve_obj_pose7,
    apply_contact_preload,
    fit_contact_keyframe,
    interpolate_hand_path,
    sample_hand_keyframe,
    transport_hand_keyframe,
)
from .candidate import Candidate, _copy_mutable_dense
from .kinematics_math import quat_hemisphere_align, quat_normalize_wxyz, quat_slerp_wxyz

# Physically grounded public defaults (all overridable via function arguments):
# - _DEFAULT_ENTRY_S / _DEFAULT_EXIT_S: 0.30 s collision-free entry & exit horizon
# - _DEFAULT_ENTRY_LIFT_M: 10 mm mid-transition clearance lift along world +Z
# - _DEFAULT_CLEAR_M: 5.0 mm target clearance against object during entry/exit
# - _DEFAULT_DIGIT_CLEAR_M: 0.8 mm inter-chain self-clearance (matches POS_TOL_M)
# - _DEFAULT_LEAD_S: 0.12 s preload ramp-in / unload ramp-out inside [start_s, end_s]
# - _DEFAULT_SMOOTH_S: 0.030 s command smoothing (matches _kin_contact_ik)
# - _DEFAULT_PRIOR_SCALE: (15 mm, 0.14 rad, 0.24 rad) matches _kin_contact_ik
# - _DEFAULT_GAP_SIGMA_M: 0.8 mm matches _kin_contact_ik
_DEFAULT_ENTRY_S: float = 0.30
_DEFAULT_EXIT_S: float = 0.30
_DEFAULT_ENTRY_LIFT_M: float = 0.010
_DEFAULT_CLEAR_M: float = 0.005
_DEFAULT_DIGIT_CLEAR_M: float = 0.0008
_DEFAULT_LEAD_S: float = 0.12
_DEFAULT_SMOOTH_S: float = 0.030
_DEFAULT_PRIOR_SCALE: tuple[float, float, float] = (0.015, 0.14, 0.24)
_DEFAULT_GAP_SIGMA_M: float = 0.0008
_DEFAULT_TRANSITION_KNOTS: int = 5
_MIN_TRANSITION_ROOM_S: float = 0.08


def _sample_obj_pose7(tr_times: np.ndarray, tr_pos: np.ndarray, tr_quat: np.ndarray, t_s: float) -> np.ndarray:
    p_o, q_o = _interp_pose_track(tr_times, tr_pos, tr_quat, np.array([float(t_s)], dtype=np.float64))
    return np.concatenate([p_o[0], q_o[0]]).astype(np.float64)


def synthesize_contact_span(
    ctx: Any,
    kin_api: Any,
    cand: Any,
    side: str,
    obj_id: Any,
    t_span: Sequence[float],
    keyframe: Mapping[str, Any],
    *,
    normal_forces: Mapping[int | str, float] | Sequence[Mapping[int | str, float]] | None = None,
    entry_s: float = _DEFAULT_ENTRY_S,
    exit_s: float = _DEFAULT_EXIT_S,
    entry_lift_m: float = _DEFAULT_ENTRY_LIFT_M,
    clear_m: float = _DEFAULT_CLEAR_M,
    digit_clear_m: float | None = _DEFAULT_DIGIT_CLEAR_M,
    lead_s: float = _DEFAULT_LEAD_S,
    smooth_s: float = _DEFAULT_SMOOTH_S,
    guide_source: str = 'video',
    guide_alpha: float = 1.0,
    transition_knots: int = _DEFAULT_TRANSITION_KNOTS,
    prior_scale: Sequence[float] = _DEFAULT_PRIOR_SCALE,
    gap_sigma_m: float = _DEFAULT_GAP_SIGMA_M,
    floor_z_m: float | None = 0.0,
    max_iters: int = 10,
) -> Candidate | list[Candidate]:
    """Build collision-free entry, object-relative loaded carry, and exit trajectory in one call.

    - ``normal_forces=None`` or single ``{chain_id_or_geom: N}`` dict -> returns one ``Candidate``.
    - ``normal_forces=[dict_0, dict_1, ...]`` -> shares the clearance-projected entry/exit
      transition fits across all preload levels and returns ``list[Candidate]``.
    """
    oid = str(obj_id)
    side_s = str(side)
    cand_obj, dense = _extract_cand_and_dense(cand)
    nu = int(ctx.model.nu)

    span_arr = _require_float_sequence('t_span', t_span)
    if span_arr.size != 2 or float(span_arr[1]) <= float(span_arr[0]):
        raise ValueError(f't_span must be finite (start_s, end_s) with end_s > start_s, got {t_span!r}')
    start_s, end_s = float(span_arr[0]), float(span_arr[1])

    ent_s = _require_finite_float_not_bool('entry_s', entry_s, min_val=0.0)
    ext_s = _require_finite_float_not_bool('exit_s', exit_s, min_val=0.0)
    lift_m = _require_finite_float_not_bool('entry_lift_m', entry_lift_m)
    clr_m = _require_finite_float_not_bool('clear_m', clear_m, min_val=0.0)
    dclr_m = (
        None
        if digit_clear_m is None
        else _require_finite_float_not_bool('digit_clear_m', digit_clear_m, min_val=0.0)
    )
    ld_s = _require_finite_float_not_bool('lead_s', lead_s, min_val=0.0)
    sm_s = _require_finite_float_not_bool('smooth_s', smooth_s, min_val=0.0)
    g_src = str(guide_source or 'base').strip().lower()
    if g_src not in ('video', 'base', 'geometry'):
        raise ValueError(f"guide_source must be 'video', 'base', or 'geometry', got {guide_source!r}")
    g_alpha = _require_finite_float_not_bool('guide_alpha', guide_alpha, min_val=0.0, max_val=1.0)
    n_tknots = _require_int_not_bool('transition_knots', transition_knots, min_val=2)
    ps_arr = _require_float_sequence('prior_scale', prior_scale)
    if ps_arr.size != 3 or bool(np.any(ps_arr <= 0.0)):
        raise ValueError(f'prior_scale must be 3 positive floats, got {prior_scale!r}')
    ps_tuple = (float(ps_arr[0]), float(ps_arr[1]), float(ps_arr[2]))
    g_sig = _require_finite_float_not_bool('gap_sigma_m', gap_sigma_m, min_val=0.0, strict_min=True)
    fl_z = None if floor_z_m is None else _require_finite_float_not_bool('floor_z_m', floor_z_m)
    n_iters = _require_int_not_bool('max_iters', max_iters, min_val=1)

    t_ref = np.asarray(dense['reference_time_s'][:-1], dtype=np.float64)
    if t_ref.size < 2:
        raise ValueError('Candidate control horizon too short')
    dt_med = float(np.median(np.diff(t_ref)))
    t_lo = float(t_ref[0])
    t_hi = float(t_ref[-1])
    if start_s < t_lo - 1e-4 or end_s > t_hi + 1e-4:
        raise ValueError(f't_span=({start_s:.4f}, {end_s:.4f}) exceeds candidate window [{t_lo:.4f}, {t_hi:.4f}]')
    start_s = max(t_lo, start_s)
    end_s = min(t_hi, end_s)
    span_dur = end_s - start_s
    if span_dur < max(dt_med, 1e-3):
        raise ValueError(f't_span=({start_s:.4f}, {end_s:.4f}) is narrower than one control step ({max(dt_med, 1e-3):.4f}s)')

    obj_tr = kin_api.object_reference_track(oid)
    tr_t = np.asarray(obj_tr['times_s'], dtype=np.float64).reshape(-1)
    tr_p = np.asarray(obj_tr['pos_world_m'], dtype=np.float64)
    tr_q = np.asarray(obj_tr['quat_wxyz'], dtype=np.float64)

    base_obj_pose = _resolve_obj_pose7(
        ctx,
        kin_api,
        oid,
        None,
        keyframe=keyframe,
        fallback_t_s=keyframe.get('t_s', start_s),
    )

    # Normalize single vs multi-preload sweep
    is_batch = isinstance(normal_forces, (list, tuple))
    if is_batch:
        if len(normal_forces) == 0:
            raise ValueError('normal_forces sequence must be non-empty')
        force_options: list[Mapping[int | str, float] | None] = list(normal_forces)
    else:
        force_options = [normal_forces]

    preloaded_keys: list[dict[str, Any]] = []
    for f_opt in force_options:
        if f_opt is None or (isinstance(f_opt, Mapping) and len(f_opt) == 0):
            preloaded_keys.append(dict(keyframe))
        else:
            if not isinstance(f_opt, Mapping):
                raise TypeError(f'Each normal_forces entry must be a dict/mapping or None, got {type(f_opt).__name__}')
            preloaded_keys.append(apply_contact_preload(ctx, kin_api, side_s, oid, base_obj_pose, keyframe, f_opt))

    # Build per-channel guide candidate for entry/exit transition priors (never silently drops wrist guide if 1 actuator lacks video!)
    guide_cand = cand_obj
    if g_src == 'video' and g_alpha > 0.0:
        v_tracks = getattr(ctx, '_video_ref_tracks', None)
        tr_v = None
        if isinstance(v_tracks, Mapping):
            tr_v = v_tracks.get(side_s)
            if tr_v is None:
                low_s = side_s.lower()
                for vk, vv in v_tracks.items():
                    if str(vk).lower() == low_s:
                        tr_v = vv
                        break
        if tr_v is not None:
            try:
                guide_cand = cand_obj.blend_window('video', (t_lo, t_hi), scope=side_s, alpha=g_alpha, ramp_s=0.0).cand
            except ValueError:
                # Partial video coverage (e.g. wrist track present while one auxiliary actuator lacks a video track):
                # blend the side's wrist + every actuator channel actually present in tr_v without losing wrist guidance.
                hand_order = [str(h) for h in dense['hand_order']]
                if side_s in hand_order:
                    h_slot = hand_order.index(side_s)
                    mut_g = _copy_mutable_dense(dense)
                    v_ts = np.asarray(tr_v.times_s, dtype=np.float64).reshape(-1)
                    v_pos_raw = np.asarray(tr_v.pos_world_m, dtype=np.float64)
                    v_quat_raw = np.asarray(tr_v.quat_wxyz, dtype=np.float64)
                    if v_ts.size >= 1 and v_pos_raw.ndim == 2 and v_quat_raw.ndim == 2:
                        vp, vq = _interp_pose_track(v_ts, v_pos_raw, v_quat_raw, t_ref)
                        bp = np.asarray(mut_g['wrist_position_world_m'][:, h_slot, :], dtype=np.float64)
                        bq = quat_normalize_wxyz(np.asarray(mut_g['wrist_quaternion_wxyz'][:, h_slot, :], dtype=np.float64))
                        vq_n = quat_normalize_wxyz(vq)
                        dots = np.sum(bq * vq_n, axis=-1)
                        vq_aligned = np.where(dots[:, None] < 0.0, -vq_n, vq_n)
                        w_vec = np.full((t_ref.size,), g_alpha, dtype=np.float64)
                        mut_g['wrist_position_world_m'][:, h_slot, :] = ((1.0 - g_alpha) * bp + g_alpha * vp).astype('<f4')
                        mut_g['wrist_quaternion_wxyz'][:, h_slot, :] = quat_hemisphere_align(
                            quat_slerp_wxyz(bq, vq_aligned, w_vec)
                        ).astype('<f4')
                    guide_cand = cand_obj.with_dense(mut_g)
                    # Also blend any available video actuator subset belonging to side_s
                    tr_aids = getattr(tr_v, 'actuator_ids', None)
                    tr_j = getattr(tr_v, 'joints_rad', None)
                    if tr_aids is not None and tr_j is not None:
                        side_aids = {
                            int(a)
                            for c in kin_api.chains
                            if str(c.get('side')) == side_s
                            for a in (c.get('actuator_ids') or ())
                        }
                        avail_aids = [int(a) for a in np.asarray(tr_aids).reshape(-1).tolist() if int(a) in side_aids]
                        if avail_aids:
                            try:
                                guide_cand = guide_cand.blend_window(
                                    'video', (t_lo, t_hi), scope=avail_aids, alpha=g_alpha, ramp_s=0.0
                                ).cand
                            except ValueError:
                                pass

    def _move_key(kf: Mapping[str, Any], t_s: float) -> dict[str, Any]:
        tgt_pose = _sample_obj_pose7(tr_t, tr_p, tr_q, t_s)
        moved = transport_hand_keyframe(kf, base_obj_pose, tgt_pose, nu=nu)
        moved['t_s'] = float(t_s)
        return moved

    # Compute collision-free entry and exit transition knots ONCE (shared across all preload options)
    shared_transition_knots: list[tuple[float, dict[str, Any]]] = []
    hold_boundary_ts: list[float] = []
    ramp_in_s = 0.0
    ramp_out_s = 0.0
    eff_lead = min(max(1e-3, ld_s), 0.4 * span_dur)
    ratios = np.linspace(0.0, 1.0, n_tknots + 1)[1:]  # strictly positive fractions in (0, 1]

    for anchor_t, direction, horizon_s, bound_t in (
        (start_s, -1.0, ent_s, t_lo),
        (end_s, 1.0, ext_s, t_hi),
    ):
        room = min(abs(anchor_t - bound_t), horizon_s)
        if room < _MIN_TRANSITION_ROOM_S or horizon_s <= 0.0:
            hold_boundary_ts.append(anchor_t)
            if g_src == 'geometry':
                # Pure geometry mode: never blend drifted external cand/c0 into the core [start_s, end_s] span.
                blend_edge = 0.0
            else:
                # Cap edge blend to <= 25% of span_dur so interior always reaches 1.0 saturation even on narrow spans (P2-4)
                blend_edge = min(0.06, 0.25 * span_dur, abs(anchor_t - bound_t)) if abs(anchor_t - bound_t) > 1e-3 else 0.0
        else:
            shared_transition_knots.append((anchor_t, _move_key(keyframe, anchor_t)))
            blend_edge = min(0.14, 0.30 * room)
            prev_kf = dict(keyframe)
            prev_pose = base_obj_pose
            for ratio_raw in ratios.tolist():
                ratio = float(ratio_raw)
                u_t = float(np.clip(anchor_t + direction * room * ratio, t_lo, t_hi))
                obj_p_u = _sample_obj_pose7(tr_t, tr_p, tr_q, u_t)
                if g_src == 'geometry':
                    # Purely geometric entry/exit transition directly from transported keyframe:
                    # zero blend toward drifted video or cand tracks; lift monotonically along world +Z.
                    ref_kf = _move_key(keyframe, u_t)
                    if lift_m != 0.0:
                        ref_kf['pos_m'] = np.asarray(ref_kf['pos_m'], dtype=np.float64).copy()
                        ref_kf['pos_m'][2] += ratio * lift_m
                    transported_prev = transport_hand_keyframe(prev_kf, prev_pose, obj_p_u, nu=nu)
                    init_kf = _blend_keyframes(transported_prev, ref_kf, 0.5)
                else:
                    guide_kf = sample_hand_keyframe(guide_cand, side_s, u_t)
                    w_mix = float(_quintic_ramp((ratio - 0.08) / 0.65))
                    ref_kf = _blend_keyframes(_move_key(keyframe, u_t), guide_kf, w_mix)
                    # Smooth bell-shaped lift peaking at ratio ~ 0.35 for clear entry/exit
                    if lift_m != 0.0:
                        bell = math.exp(-(((ratio - 0.35) / 0.22) ** 2))
                        ref_kf['pos_m'] = np.asarray(ref_kf['pos_m'], dtype=np.float64).copy()
                        ref_kf['pos_m'][2] += lift_m * bell
                    if ratio > 0.70:
                        base_kf_u = sample_hand_keyframe(cand_obj, side_s, u_t)
                        ref_kf = _blend_keyframes(ref_kf, base_kf_u, (ratio - 0.70) / 0.30)
                    transported_prev = transport_hand_keyframe(prev_kf, prev_pose, obj_p_u, nu=nu)
                    init_kf = _blend_keyframes(transported_prev, ref_kf, 0.25)
                opening_m = clr_m * min(1.0, ratio / 0.25)
                fitted_u = fit_contact_keyframe(
                    ctx,
                    kin_api,
                    side_s,
                    oid,
                    obj_p_u,
                    ref_kf,
                    init_key=init_kf,
                    clear_m=opening_m,
                    digit_clear_m=dclr_m,
                    floor_z_m=fl_z,
                    prior_scale=ps_tuple,
                    gap_sigma_m=g_sig,
                    max_iters=n_iters,
                )
                fitted_u['t_s'] = u_t
                shared_transition_knots.append((u_t, fitted_u))
                prev_kf = fitted_u
                prev_pose = obj_p_u
        if direction < 0.0:
            ramp_in_s = blend_edge
        else:
            ramp_out_s = blend_edge

    loaded_ts = sorted(set([*hold_boundary_ts, start_s + eff_lead, end_s - eff_lead]))

    out_cands: list[Candidate] = []
    for loaded_kf in preloaded_keys:
        knots = list(shared_transition_knots)
        for lt in loaded_ts:
            knots.append((lt, _move_key(loaded_kf, lt)))
        knots.sort(key=lambda kv: kv[0])
        # Deduplicate near-identical timestamps cleanly (keep later / loaded entry)
        deduped: list[tuple[float, dict[str, Any]]] = []
        for kt, kdict in knots:
            if deduped and abs(kt - deduped[-1][0]) < 1e-4:
                deduped[-1] = (kt, kdict)
            else:
                deduped.append((kt, kdict))
        built = interpolate_hand_path(
            ctx,
            cand_obj,
            side_s,
            deduped,
            obj_track=obj_tr,
            smooth_s=sm_s,
            ramp_in_s=ramp_in_s,
            end_s=deduped[-1][0],
            ramp_out_s=ramp_out_s,
        )
        out_cands.append(built)

    return out_cands if is_batch else out_cands[0]
