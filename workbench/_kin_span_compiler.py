"""First-principles contact-span discovery, 6D contact-wrench force balancing, and multi-span compilation.

Design invariants (strictly white-box, embodiment-agnostic, and red-line compliant):
- Zero hardcoded digit/region/actuator/object names, task heuristics, or development-video routing:
  every hand, chain, pad, mass, gravity vector, friction coefficient, and 6-DoF wrist stiffness is
  discovered dynamically from ``ctx.model`` and ``ctx.meta``.
- Zero ``ctx.data`` mutation and zero hidden ``mj_step`` rollouts: every kinematics, gap, and force
  mapping call delegates to SSOT read-only ``ctx.kin`` primitives on private ``MjData``.
- First-principles physics throughout:
  * Characteristic torque lever arm ``L_c = max(rms(||p_i - r_com||), 1e-3 m)`` (dimensionless 6D
    wrench matrix ``G``).
  * Effective surface sliding friction ``mu_eff`` read directly from MuJoCo ``model.geom_friction``
    and ``model.geom_priority`` using MuJoCo's pair-combining rule.
  * Default carry normal force derived from Newton's 2nd Law + Coulomb friction
    ``F_n = max(min_carry_force_n, safety_factor * m * (||g|| + a_p90) / (K * max(mu_eff, 0.1)))``.
  * Exact SE(3)-covariant gravity compensation (tracks world ``model.opt.gravity`` as the object
    rotates), continuous solo-to-bimanual blending during staggered partner overlaps, and exact
    6-DoF ``mjTRN_SITE`` wrist-spring compliance feedforward ``K_w = H diag(kp) H^T`` when a hand
    uses 6-DoF site wrist actuators.
- Shared geometry IK across ``force_scales`` sweeps: keyframe fitting, optional manifold excursion
  tracking, and clearance-projected entry/exit transitions are computed once and reused across all
  requested force scales for fast parallel ``ctx.eval_native(cands)`` screening.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ._kin_comotion import _clip_f4_safe_1d, _interp_pose_track
from ._kin_contact_ik import (
    _chain_endpoint_collision_geom,
    _extract_cand_and_dense,
    _quat_wxyz_to_rot,
    _quintic_ramp,
    _require_bool,
    _require_finite_float_not_bool,
    _require_float_sequence,
    _require_int_not_bool,
    _resolve_hand_contact_geom_id,
    _resolve_obj_pose7,
    _rot_to_quat_wxyz,
    _unpack_keyframe,
    fit_contact_keyframe,
    sample_hand_keyframe,
    transport_hand_keyframe,
)
from ._kin_hand_geom import _as_float_array, _resolve_hand_kinematics, get_static_meta_fast
from ._kin_memo import (
    canonical_digest,
    chains_signature_for_sides,
    compute_model_fingerprint,
)
from .candidate import Candidate, _copy_mutable_dense
from .kin_api import _resolve_body_or_geom
from .kinematics_math import Pose, quat_hemisphere_align, quat_normalize_wxyz

# Public physical / numerical defaults (all overridable via function arguments):
_DEFAULT_NEAR_MARGIN_M: float = 0.018
_DEFAULT_TIP_BIAS_M: float = 0.002
_DEFAULT_ACCEL_SMOOTH_S: float = 0.04
_DEFAULT_BALANCE_RATIO: float = 0.92
_DEFAULT_GRAVITY_COMP: float = 1.0
_DEFAULT_WRENCH_REG: float = 0.01
_DEFAULT_MAX_WRIST_FF_M: float = 0.03
_DEFAULT_MAX_WRIST_FF_RAD: float = 0.25
_DEFAULT_SAFETY_FACTOR: float = 2.0
_DEFAULT_MIN_CARRY_FORCE_N: float = 3.0
_DEFAULT_CONTACT_FORCE_N: float = 1.0
_DEFAULT_INERTIAL_ACCEL_CAP_G: float = 2.0
_DEFAULT_ENTRY_S: float = 0.25
_DEFAULT_EXIT_S: float = 0.25
_DEFAULT_CLEAR_M: float = 0.005
_DEFAULT_DIGIT_CLEAR_M: float = 0.0006
_DEFAULT_LOCAL_SIGMA_M: float = 0.018
_DEFAULT_LEAD_S: float = 0.015
_DEFAULT_SMOOTH_S: float = 0.025
_DEFAULT_GUARD_MARGIN_M: float = 0.006
_DEFAULT_TRANSITION_KNOTS: int = 5
_DEFAULT_MAX_ITERS: int = 14

# Derived / numerical guard constants (documented physical & algorithmic rationale):
# - _MIN_CHAR_ARM_M: 1 mm lower floor preventing divide-by-zero when all contacts coincide with CoM.
# - _STD_GRAVITY_M_S2: SI standard gravity g_0 = 9.80665 m/s^2 for zero-gravity acceleration-cap scaling.
# - _MIN_FRICTION_MU: 0.10 conservative Coulomb denominator floor preventing unbounded normal force on near-frictionless geoms.
# - _CONTACT_FIT_GAP_M: 0.06 mm target surface contact gap (non-penetrating within 0.1 mm numeric precision).
# - _SCALAR_REPORT_NEAR_GAP_MM: 2.0 mm proximity cutoff selecting active contact geoms from fit_contact_keyframe geom_reports.
# - _TRANSITION_TAIL_RATIO: transition tail fades to 0 at u = 1 + 1/1.8 = 1.5556x transition duration; 1.56x guarantees complete decay.
# - _ADJACENT_GAP_TRANSITION_FRAC: 0.30 * gap ensures 2 * 1.56 * 0.30 = 0.936 < 1.0 (strict non-overlap of adjacent same-hand spans).
# - _CARRY_SEED_FRAC / _CARRY_PRE_CONTACT_FRAC / _CARRY_POST_CONTACT_FRAC: canonical dimensionless phase fractions inside [a, l] / [l, h] / [h, b].
# - _MAX_CARRY_SEED_OFFSET_S / _START_AT_T0_SEED_OFFSET_S / _MAX_CONTACT_SEED_OFFSET_S: onset seed offset caps (0.40 s / 0.15 s / 0.35 s)
#   keeping default seed_t_s near settled local contact onset on long multi-second spans instead of drifting into later phases.
# - _ROT_LEAD_RATIO: conservative 0.60 rotational-to-translational velocity lead ratio preventing angular overshoot on sharp turns.
# - _EXCURSION_KNOTS / _EXCURSION_QUANTILE: 8-knot manifold continuation to 80th-percentile staged wrist excursion.
# - _GRAV_RAMP_S / _GRAV_RELEASE_LEAD_S: 0.15 s C^2 gravity-load transfer horizon around lift/placement transitions.
# - _EDGE_EASE_MAX_S / _START_EASE_MAX_S: maximum C^2 boundary blend duration when no full clearance transition exists.
_MIN_CHAR_ARM_M: float = 1e-3
_STD_GRAVITY_M_S2: float = 9.80665
_MIN_FRICTION_MU: float = 0.10
_CONTACT_FIT_GAP_M: float = 6e-5
_SCALAR_REPORT_NEAR_GAP_MM: float = 2.0
_TRANSITION_TAIL_SLOPE: float = 1.8
_TRANSITION_TAIL_RATIO: float = 1.56
_ADJACENT_GAP_TRANSITION_FRAC: float = 0.30
_MIN_TRANSITION_DUR_S: float = 0.02
_WINDOW_EDGE_EPS_S: float = 0.01
_CARRY_SEED_FRAC: float = 0.30
_MAX_CARRY_SEED_OFFSET_S: float = 0.40
_START_AT_T0_SEED_OFFSET_S: float = 0.15
_MAX_CONTACT_SEED_OFFSET_S: float = 0.35
_CARRY_PRE_CONTACT_FRAC: float = 0.30
_CARRY_POST_CONTACT_FRAC: float = 0.50
_ROT_LEAD_RATIO: float = 0.60
_EXCURSION_KNOTS: int = 8
_EXCURSION_QUANTILE: float = 0.80
_EXCURSION_SMOOTH_S: float = 0.10
_EXCURSION_EDGE_RAMP_S: float = 0.60
_IDLE_RESTORE_EDGE_RAMP_S: float = 0.40
_IDLE_RESTORE_SMOOTH_S: float = 0.05
_GRAV_RAMP_S: float = 0.15
_GRAV_RELEASE_TAIL_S: float = 0.12
_TRACK_SMOOTH_S: float = 0.03
_EDGE_EASE_MAX_S: float = 0.06
_START_EASE_MAX_S: float = 0.08
_BOUNDARY_TAPER_MAX_S: float = 0.06
_GUARD_STRIDE_S: float = 0.045
_GUARD_RAMP_S: float = 0.08
_FIT_GAP_SIGMA_M: float = 0.00025
_FIT_PRIOR_SCALE: tuple[float, float, float] = (0.014, 0.14, 0.27)
_TRANSITION_GAP_SIGMA_M: float = 0.0004
_GUARD_PRIOR_SCALE: tuple[float, float, float] = (0.001, 0.01, 0.22)
_GUARD_GAP_SIGMA_M: float = 0.0006

_ALLOWED_SPAN_OVERRIDE_KEYS: frozenset[str] = frozenset({
    'skip',
    'seed_t_s',
    'start_s',
    'end_s',
    'pads',
    'normal_force_n',
    'offset_world_m',
    'entry_s',
    'exit_s',
    'entry_lift_m',
    'exit_lift_m',
    'clear_m',
    'digit_clear_m',
    'floor_z_m',
    'balance_ratio',
    'gravity_comp',
    'lead_s',
    'smooth_s',
    'follow_excursion',
    'pin_excursion',
    'restore_idle',
    'guard_after_release',
    'guard_margin_m',
})


def _skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 cross-product matrix ``[v]_x`` such that ``[v]_x @ f == v x f``."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def _blur_1d(arr: np.ndarray, sigma_steps: float) -> np.ndarray:
    if sigma_steps <= 0.0 or arr.shape[0] < 2:
        return arr.copy()
    return np.asarray(gaussian_filter1d(arr, float(sigma_steps), axis=0, mode='nearest'), dtype=np.float64)


def _blur_quat_wxyz(q_arr: np.ndarray, sigma_steps: float) -> np.ndarray:
    q_al = quat_hemisphere_align(quat_normalize_wxyz(np.asarray(q_arr, dtype=np.float64)))
    if sigma_steps <= 0.0 or q_al.shape[0] < 2:
        return q_al
    q_sm = gaussian_filter1d(q_al, float(sigma_steps), axis=0, mode='nearest')
    return quat_hemisphere_align(quat_normalize_wxyz(q_sm))


def _slerp_arrays_wxyz(q_from: np.ndarray, q_to: np.ndarray, weights: np.ndarray) -> np.ndarray:
    qf = quat_normalize_wxyz(np.asarray(q_from, dtype=np.float64))
    qt = quat_normalize_wxyz(np.asarray(q_to, dtype=np.float64))
    w = np.clip(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0, 1.0)
    rf = _quat_wxyz_to_rot(qf)
    rt = _quat_wxyz_to_rot(qt)
    r_out = Rotation.from_rotvec((rt * rf.inv()).as_rotvec() * w[:, None]) * rf
    q_out = _rot_to_quat_wxyz(r_out)
    dots = np.sum(q_out * qf, axis=1)
    q_out[dots < 0.0] *= -1.0
    return q_out


def _sample_pose7(tr_t: np.ndarray, tr_p: np.ndarray, tr_q: np.ndarray, t_s: float) -> np.ndarray:
    p_o, q_o = _interp_pose_track(tr_t, tr_p, tr_q, np.array([float(t_s)], dtype=np.float64))
    return np.concatenate([p_o[0], q_o[0]]).astype(np.float64)


def _unit_up_vector(model: mujoco.MjModel) -> np.ndarray:
    g = np.asarray(model.opt.gravity, dtype=np.float64).reshape(3)
    gn = float(np.linalg.norm(g))
    if gn > 1e-8 and math.isfinite(gn):
        return -g / gn
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _pair_sliding_friction(model: mujoco.MjModel, g1: int, g2: int) -> float:
    """MuJoCo exact pair sliding friction rule from ``geom_priority`` and ``geom_friction[:, 0]``."""
    p1 = int(model.geom_priority[g1])
    p2 = int(model.geom_priority[g2])
    mu1 = float(model.geom_friction[g1, 0])
    mu2 = float(model.geom_friction[g2, 0])
    if p1 > p2:
        mu = mu1
    elif p2 > p1:
        mu = mu2
    else:
        mu = max(mu1, mu2)
    return mu if (math.isfinite(mu) and mu > 0.0) else _MIN_FRICTION_MU


def _resolve_live_friction_mu(
    model: mujoco.MjModel,
    pads: Sequence[int],
    obj_hit_by_gid: Mapping[int, int] | None = None,
) -> float:
    """Read conservative effective sliding friction directly from compiled MuJoCo ``geom_friction``."""
    mus: list[float] = []
    if obj_hit_by_gid is not None:
        for pg in pads:
            og = int(obj_hit_by_gid.get(int(pg), -1))
            if og >= 0:
                mus.append(_pair_sliding_friction(model, int(pg), og))
    if not mus:
        for pg in pads:
            v = float(model.geom_friction[int(pg), 0])
            if math.isfinite(v) and v > 0.0:
                mus.append(v)
    return min(mus) if mus else _MIN_FRICTION_MU


def _resolve_hand_meta_entry(ctx: Any, side: str) -> Mapping[str, Any]:
    hands = get_static_meta_fast(ctx).get('hands') or ()
    for h in hands:
        if isinstance(h, Mapping) and str(h.get('side') or '') == str(side):
            return h
    return {}


def _resolve_wrist_site_actuators_local(
    model: mujoco.MjModel,
    body_id: int,
    hand_meta: Mapping[str, Any] | None = None,
) -> list[int]:
    """Return the 6 site+refsite wrist actuator IDs for ``body_id`` if present, else ``[]``."""
    body = int(body_id)
    raw_ids = (hand_meta or {}).get('wrist_actuator_ids') if isinstance(hand_meta, Mapping) else None
    if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes)) and len(raw_ids) == 6:
        cand_ids = [int(a) for a in raw_ids]
    else:
        cand_ids = []
        trn_site = int(mujoco.mjtTrn.mjTRN_SITE)
        for aid in range(int(model.nu)):
            if int(model.actuator_trntype[aid]) != trn_site:
                continue
            sid = int(model.actuator_trnid[aid, 0])
            rid = int(model.actuator_trnid[aid, 1]) if model.actuator_trnid.shape[1] > 1 else -1
            if sid < 0 or rid < 0:
                continue
            if int(model.site_bodyid[sid]) != body:
                continue
            ref_body = int(model.site_bodyid[rid])
            if int(model.body_mocapid[ref_body]) < 0:
                continue
            cand_ids.append(int(aid))

    if len(cand_ids) != 6 or len(set(cand_ids)) != 6:
        return []

    trn_site = int(mujoco.mjtTrn.mjTRN_SITE)
    dyn_none = int(mujoco.mjtDyn.mjDYN_NONE)
    bias_aff = int(mujoco.mjtBias.mjBIAS_AFFINE)
    for aid in cand_ids:
        if not (0 <= aid < int(model.nu)):
            return []
        if int(model.actuator_trntype[aid]) != trn_site:
            return []
        if int(model.actuator_dyntype[aid]) != dyn_none:
            return []
        if int(model.actuator_biastype[aid]) != bias_aff:
            return []
        if float(model.actuator_biasprm[aid, 1]) >= 0.0 or not math.isfinite(float(model.actuator_biasprm[aid, 1])):
            return []
        sid = int(model.actuator_trnid[aid, 0])
        rid = int(model.actuator_trnid[aid, 1]) if model.actuator_trnid.shape[1] > 1 else -1
        if sid < 0 or rid < 0:
            return []
        if int(model.site_bodyid[sid]) != body:
            return []
        ref_body = int(model.site_bodyid[rid])
        if int(model.body_mocapid[ref_body]) < 0:
            return []
    return cand_ids


def _compute_wrist_stiffness_world(
    model: mujoco.MjModel,
    root_body_id: int,
    root_jnt_id: int,
    wrist_aids: Sequence[int],
    p_hand: np.ndarray,
    q_hand: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Assemble exact 6x6 world wrist stiffness ``K_w = H diag(k) H^T`` on private ``MjData``."""
    if len(wrist_aids) != 6:
        return None
    d = mujoco.MjData(model)
    qadr = int(model.jnt_qposadr[root_jnt_id])
    d.qpos[qadr : qadr + 3] = p_hand
    d.qpos[qadr + 3 : qadr + 7] = q_hand
    for aid in wrist_aids:
        rid = int(model.actuator_trnid[int(aid), 1])
        ref_body = int(model.site_bodyid[rid])
        mid = int(model.body_mocapid[ref_body])
        d.mocap_pos[mid] = p_hand
        d.mocap_quat[mid] = q_hand
    mujoco.mj_kinematics(model, d)

    h_mat = np.zeros((6, 6), dtype=np.float64)
    k_vec = np.zeros((6,), dtype=np.float64)
    for col, aid in enumerate(wrist_aids):
        a = int(aid)
        sid = int(model.actuator_trnid[a, 0])
        rid = int(model.actuator_trnid[a, 1])
        rot_ref = np.asarray(d.site_xmat[rid], dtype=np.float64).reshape(3, 3)
        r_site = np.asarray(d.site_xpos[sid], dtype=np.float64) - p_hand
        gear = np.asarray(model.actuator_gear[a], dtype=np.float64)
        g_f = rot_ref @ gear[:3]
        g_t = rot_ref @ gear[3:] + np.cross(r_site, g_f)
        h_mat[:3, col] = g_f
        h_mat[3:, col] = g_t
        k_vec[col] = -float(model.actuator_biasprm[a, 1])
    k_world = (h_mat * k_vec[None, :]) @ h_mat.T
    if not bool(np.isfinite(k_world).all()):
        return None
    return k_world, h_mat, k_vec


def _solve_wrist_compliance_ff(
    model: mujoco.MjModel,
    wrist_aids: Sequence[int],
    stiffness_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    wrench_world_6: np.ndarray,
    *,
    max_pos_m: float,
    max_rot_rad: float,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Solve ``K_w [dp; dr] = wrench_world_6`` with smooth norm clamping and force-limit diagnostics."""
    zero3 = np.zeros((3,), dtype=np.float64)
    if stiffness_tuple is None or len(wrist_aids) != 6:
        return zero3, zero3, False, False
    k_world, h_mat, k_vec = stiffness_tuple
    try:
        cond = float(np.linalg.cond(k_world))
        if math.isfinite(cond) and cond < 1e10:
            delta_6 = np.linalg.solve(k_world, wrench_world_6)
        else:
            delta_6 = np.linalg.pinv(k_world) @ wrench_world_6
    except np.linalg.LinAlgError:
        delta_6 = np.linalg.pinv(k_world) @ wrench_world_6
    if not bool(np.isfinite(delta_6).all()):
        return zero3, zero3, False, False

    f_req = k_vec * (h_mat.T @ delta_6)
    w_sat = False
    for col, aid in enumerate(wrist_aids):
        a = int(aid)
        if bool(model.actuator_forcelimited[a]):
            lo_f, hi_f = float(model.actuator_forcerange[a, 0]), float(model.actuator_forcerange[a, 1])
            if f_req[col] < lo_f - 1e-9 or f_req[col] > hi_f + 1e-9:
                w_sat = True
                break

    dp = delta_6[:3].copy()
    dr = delta_6[3:].copy()
    dp_n = float(np.linalg.norm(dp))
    if dp_n > max_pos_m and dp_n > 1e-12:
        dp *= max_pos_m / dp_n
    dr_n = float(np.linalg.norm(dr))
    if dr_n > max_rot_rad and dr_n > 1e-12:
        dr *= max_rot_rad / dr_n
    return dp, dr, True, w_sat


def _extract_entity_phase_map(phase_contract: Mapping[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    """Normalize ``phase_contract`` into ``{entity_id: [phase_dict, ...]}`` across supported schemas."""
    if not isinstance(phase_contract, Mapping):
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    entities = phase_contract.get('entities')
    if isinstance(entities, Mapping) and entities:
        for eid, plist in entities.items():
            if not isinstance(plist, Sequence) or isinstance(plist, (str, bytes)):
                continue
            rows: list[dict[str, Any]] = []
            for p in plist:
                if not isinstance(p, Mapping):
                    continue
                ts = p.get('reference_times_s') or p.get('time_range_s')
                if not isinstance(ts, Sequence) or len(ts) != 2:
                    continue
                t0, t1 = float(ts[0]), float(ts[1])
                if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
                    continue
                h_ints = p.get('hand_interactions')
                parsed_ints: list[dict[str, Any]] = []
                seen_hands_in_phase: set[str] = set()
                if isinstance(h_ints, Sequence) and not isinstance(h_ints, (str, bytes)):
                    for hi in h_ints:
                        if not isinstance(hi, Mapping):
                            continue
                        hs = str(hi.get('hand') or '').strip()
                        if not hs:
                            continue
                        role = str(hi.get('role') or 'contact').strip().lower()
                        lg_raw = hi.get('load_groups') or ()
                        lgs = [
                            tuple(str(tag) for tag in grp)
                            for grp in lg_raw
                            if isinstance(grp, Sequence) and not isinstance(grp, (str, bytes))
                        ]
                        parsed_ints.append({'hand': hs, 'role': role, 'load_groups': lgs})
                        seen_hands_in_phase.add(hs)
                # Fallback: also honor support_entities=['hand:<side>', ...] when hand_interactions omits a supporting hand
                sup_ents = p.get('support_entities')
                if isinstance(sup_ents, Sequence) and not isinstance(sup_ents, (str, bytes)):
                    is_stat = bool(p.get('stationary', False))
                    for se in sup_ents:
                        se_s = str(se or '').strip()
                        if se_s.startswith('hand:'):
                            hs = se_s[5:].strip()
                            if hs and hs not in seen_hands_in_phase:
                                parsed_ints.append({'hand': hs, 'role': 'contact' if is_stat else 'carry', 'load_groups': []})
                                seen_hands_in_phase.add(hs)
                rows.append({'t0': t0, 't1': t1, 'hand_interactions': parsed_ints})
            if rows:
                rows.sort(key=lambda r: (r['t0'], r['t1']))
                out[str(eid)] = rows
        return out

    raw_phases = phase_contract.get('phases') or phase_contract.get('interactions') or ()
    if isinstance(raw_phases, Sequence) and not isinstance(raw_phases, (str, bytes)):
        for p in raw_phases:
            if not isinstance(p, Mapping):
                continue
            eid = str(p.get('entity') or p.get('object') or '').strip()
            ts = p.get('reference_times_s') or p.get('time_range_s')
            if not eid or not isinstance(ts, Sequence) or len(ts) != 2:
                continue
            t0, t1 = float(ts[0]), float(ts[1])
            if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
                continue
            parsed_ints = []
            h_ints = p.get('hand_interactions')
            if isinstance(h_ints, Sequence) and not isinstance(h_ints, (str, bytes)):
                for hi in h_ints:
                    if isinstance(hi, Mapping) and hi.get('hand'):
                        lg_raw = hi.get('load_groups') or ()
                        lgs = [
                            tuple(str(tag) for tag in grp)
                            for grp in lg_raw
                            if isinstance(grp, Sequence) and not isinstance(grp, (str, bytes))
                        ]
                        parsed_ints.append({
                            'hand': str(hi['hand']).strip(),
                            'role': str(hi.get('role') or 'contact').strip().lower(),
                            'load_groups': lgs,
                        })
            else:
                hands_l = p.get('hands') or ([p['hand']] if p.get('hand') else ())
                role_s = str(p.get('role') or 'contact').strip().lower()
                for hs in hands_l:
                    if str(hs).strip():
                        parsed_ints.append({'hand': str(hs).strip(), 'role': role_s, 'load_groups': []})
            out.setdefault(eid, []).append({'t0': t0, 't1': t1, 'hand_interactions': parsed_ints})
        for rows in out.values():
            rows.sort(key=lambda r: (r['t0'], r['t1']))
    return out


def _effective_active_interval(
    l_s: float,
    h_s: float,
    start_s: float,
    end_s: float,
) -> tuple[float, float]:
    """SSOT effective active load interval intersecting ``[l_s, h_s]`` with ``[start_s, end_s]``."""
    ov_l = max(float(l_s), float(start_s))
    ov_h = min(float(h_s), float(end_s))
    if ov_h - ov_l > 1e-4:
        return ov_l, ov_h
    return float(start_s), float(end_s)


def _default_seed_time_s(
    a: float,
    b: float,
    l_s: float,
    h_s: float,
    t_lo: float,
    t_hi: float,
    *,
    carry: bool,
) -> float:
    """SSOT default keyframe seed time near settled contact onset (bounded for multi-second spans)."""
    if carry:
        max_off = _START_AT_T0_SEED_OFFSET_S if a <= t_lo + _WINDOW_EDGE_EPS_S else _MAX_CARRY_SEED_OFFSET_S
        raw_t = l_s + min(_CARRY_SEED_FRAC * (h_s - l_s), max_off)
    else:
        raw_t = a + min(0.5 * (b - a), _MAX_CONTACT_SEED_OFFSET_S)
    return float(np.clip(raw_t, t_lo, t_hi))


def _estimate_carry_normal_force(
    *,
    mass_kg: float,
    gravity_mag: float,
    accel_p90_m_s2: float,
    friction_mu: float,
    total_pads: int,
    safety_factor: float,
    min_carry_force_n: float,
    inertial_accel_cap_g: float,
) -> float:
    """Newton's 2nd Law + Coulomb friction per-pad normal force estimate."""
    g_ref = max(gravity_mag, _STD_GRAVITY_M_S2)
    a_cap = min(max(0.0, accel_p90_m_s2), inertial_accel_cap_g * g_ref)
    f_inertial = max(0.0, mass_kg) * (max(0.0, gravity_mag) + a_cap)
    denom = max(1, int(total_pads)) * max(friction_mu, _MIN_FRICTION_MU)
    f_req = (safety_factor * f_inertial) / denom
    return max(float(min_carry_force_n), float(f_req))


def _resolve_hand_bounds_for_aids(
    model: mujoco.MjModel,
    hand_meta: Mapping[str, Any],
    aids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hardware [lo, hi] control bounds for ``aids`` intersecting ``ctrlrange`` and ``hand_meta``."""
    n = int(aids.size)
    lo = np.full((n,), -math.inf, dtype=np.float64)
    hi = np.full((n,), math.inf, dtype=np.float64)
    for idx, aid in enumerate(aids.tolist()):
        a = int(aid)
        if bool(model.actuator_ctrllimited[a]):
            lo[idx] = max(lo[idx], float(model.actuator_ctrlrange[a, 0]))
            hi[idx] = min(hi[idx], float(model.actuator_ctrlrange[a, 1]))
    h_aids = hand_meta.get('actuator_ids') if isinstance(hand_meta, Mapping) else None
    h_lo = hand_meta.get('lower') if isinstance(hand_meta, Mapping) else None
    h_hi = hand_meta.get('upper') if isinstance(hand_meta, Mapping) else None
    if isinstance(h_aids, Sequence) and isinstance(h_lo, Sequence) and isinstance(h_hi, Sequence):
        pos_map = {int(a): i for i, a in enumerate(h_aids)}
        for idx, aid in enumerate(aids.tolist()):
            slot = pos_map.get(int(aid))
            if slot is not None and slot < len(h_lo) and slot < len(h_hi):
                v_lo, v_hi = float(h_lo[slot]), float(h_hi[slot])
                if math.isfinite(v_lo):
                    lo[idx] = max(lo[idx], v_lo)
                if math.isfinite(v_hi):
                    hi[idx] = min(hi[idx], v_hi)
    return lo, hi


def _clip_ctrl_columns_f4_safe(ctrl_mat: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    out = np.asarray(ctrl_mat, dtype=np.float64).copy()
    for col in range(out.shape[1]):
        l_c, h_c = float(lo[col]), float(hi[col])
        if math.isfinite(l_c) or math.isfinite(h_c):
            lo_eff = l_c if math.isfinite(l_c) else -1e30
            hi_eff = h_c if math.isfinite(h_c) else 1e30
            if lo_eff <= hi_eff:
                out[:, col] = _clip_f4_safe_1d(out[:, col], lo_eff, hi_eff)
    return out


# ---------------------------------------------------------------------------
# Public Primitive 1: discover_contact_spans
# ---------------------------------------------------------------------------

def discover_contact_spans(
    ctx: Any,
    kin_api: Any,
    cand: Any = None,
    *,
    entities: Sequence[str] | None = None,
    sides: Sequence[str] | None = None,
    near_margin_m: float = _DEFAULT_NEAR_MARGIN_M,
    tip_bias_m: float = _DEFAULT_TIP_BIAS_M,
    accel_smooth_s: float = _DEFAULT_ACCEL_SMOOTH_S,
    safety_factor: float = _DEFAULT_SAFETY_FACTOR,
    min_carry_force_n: float = _DEFAULT_MIN_CARRY_FORCE_N,
    contact_force_n: float = _DEFAULT_CONTACT_FORCE_N,
    inertial_accel_cap_g: float = _DEFAULT_INERTIAL_ACCEL_CAP_G,
) -> list[dict[str, Any]]:
    """Discover contiguous ``(entity_id, side)`` contact spans, contact pads, and physics diagnostics.

    Parses ``ctx.meta['phase_contract']`` dynamically (clipping every sub-phase strictly to the
    active candidate window ``[t_lo, t_hi]``), pairs required ``load_groups`` + near-surface chains
    with exact ``hand_gaps`` collision geoms, detects bimanual overlapping carry partners, reads
    mass/gravity/friction directly from ``ctx.model``, and estimates first-principles per-pad normal
    forces from Newton's 2nd Law + Coulomb friction. Strictly read-only on ``ctx.data``.
    """
    near_m = _require_finite_float_not_bool('near_margin_m', near_margin_m, min_val=0.0)
    tip_b = _require_finite_float_not_bool('tip_bias_m', tip_bias_m, min_val=0.0)
    acc_sm = _require_finite_float_not_bool('accel_smooth_s', accel_smooth_s, min_val=0.0)
    sf_val = _require_finite_float_not_bool('safety_factor', safety_factor, min_val=0.0, strict_min=True)
    min_cf = _require_finite_float_not_bool('min_carry_force_n', min_carry_force_n, min_val=0.0)
    pas_cf = _require_finite_float_not_bool('contact_force_n', contact_force_n, min_val=0.0)
    cap_g = _require_finite_float_not_bool('inertial_accel_cap_g', inertial_accel_cap_g, min_val=0.0)

    ent_filter: set[str] | None = None
    if entities is not None:
        if isinstance(entities, (str, bytes)) or not isinstance(entities, Sequence):
            raise TypeError('entities must be a sequence of entity_id strings or None')
        ent_filter = {str(e) for e in entities}
    side_filter: set[str] | None = None
    if sides is not None:
        if isinstance(sides, (str, bytes)) or not isinstance(sides, Sequence):
            raise TypeError('sides must be a sequence of side strings or None')
        side_filter = {str(s) for s in sides}

    base_cand = ctx.base() if cand is None else cand
    cand_obj, dense = _extract_cand_and_dense(base_cand)
    t_ref = np.asarray(dense['reference_time_s'][:-1], dtype=np.float64)
    if t_ref.size < 2:
        return []
    t_lo, t_hi = float(t_ref[0]), float(t_ref[-1])
    dt_med = float(np.median(np.diff(t_ref))) if t_ref.size > 1 else float(get_static_meta_fast(ctx).get('dt_s') or 0.01)
    min_seg_dur = max(dt_med, 1e-3)

    phase_map = _extract_entity_phase_map((ctx.meta or {}).get('phase_contract'))
    if not phase_map:
        return []

    hand_order = [str(h) for h in (dense.get('hand_order') or ())]
    meta_hands = [str(h['side']) for h in (get_static_meta_fast(ctx).get('hands') or ()) if isinstance(h, Mapping) and h.get('side')]
    avail_sides = list(dict.fromkeys(meta_hands or hand_order))
    if side_filter is not None:
        avail_sides = [s for s in avail_sides if s in side_filter]

    # 1. Clip sub-phases strictly to [t_lo, t_hi] FIRST, then group contiguous phases per (entity_id, side)
    clipped_spans: list[tuple[str, str, list[tuple[float, float, str, list[tuple[str, ...]]]]]] = []
    for eid, plist in phase_map.items():
        if ent_filter is not None and eid not in ent_filter:
            continue
        for s in avail_sides:
            cur: list[tuple[float, float, str, list[tuple[str, ...]]]] = []
            for p in plist:
                p0_c = max(t_lo, float(p['t0']))
                p1_c = min(t_hi, float(p['t1']))
                if p1_c - p0_c <= min_seg_dur:
                    continue
                matches = [hi for hi in p['hand_interactions'] if hi['hand'] == s]
                if matches:
                    hi0 = matches[0]
                    if cur and p0_c > cur[-1][1] + max(2.0 * dt_med, 0.05):
                        clipped_spans.append((eid, s, cur))
                        cur = []
                    cur.append((p0_c, p1_c, hi0['role'], hi0['load_groups']))
                elif cur:
                    clipped_spans.append((eid, s, cur))
                    cur = []
            if cur:
                clipped_spans.append((eid, s, cur))

    clipped_spans.sort(
        key=lambda item: (
            not any(seg[2] != 'contact' for seg in item[2]),
            float(item[2][0][0]),
            item[0],
            item[1],
        )
    )

    model = ctx.model
    g_mag = float(np.linalg.norm(np.asarray(model.opt.gravity, dtype=np.float64)))
    all_chains = list(kin_api.chains)
    track_cache: dict[str, Mapping[str, Any]] = {}
    out_spans: list[dict[str, Any]] = []

    for eid, s, segs in clipped_spans:
        if eid not in track_cache:
            track_cache[eid] = kin_api.object_reference_track(eid)
        tr = track_cache[eid]
        tr_t = np.asarray(tr['times_s'], dtype=np.float64).reshape(-1)
        tr_p = np.asarray(tr['pos_world_m'], dtype=np.float64)
        tr_q = np.asarray(tr['quat_wxyz'], dtype=np.float64)
        body_id = int(tr['body_id'])
        mass_kg = float(model.body_mass[body_id])

        a = float(segs[0][0])
        b = float(segs[-1][1])
        active_segs = [seg for seg in segs if seg[2] != 'contact']
        carry = bool(active_segs)
        if carry:
            l_s = float(active_segs[0][0])
            h_s = float(active_segs[-1][1])
        else:
            l_s, h_s = a, b
        seed_t = _default_seed_time_s(a, b, l_s, h_s, t_lo, t_hi, carry=carry)

        # Observable object motion & smoothed inertial acceleration over [l_s, h_s]
        p_a = _sample_pose7(tr_t, tr_p, tr_q, a)
        span_mask = (tr_t >= a - 1e-6) & (tr_t <= b + 1e-6)
        if np.any(span_mask):
            disp_m = float(np.max(np.linalg.norm(tr_p[span_mask] - p_a[:3], axis=1)))
            r_a_inv = _quat_wxyz_to_rot(p_a[3:7]).inv()
            rot_deg = float(np.degrees(np.max((_quat_wxyz_to_rot(tr_q[span_mask]) * r_a_inv).magnitude())))
        else:
            disp_m = 0.0
            rot_deg = 0.0

        act_mask = (tr_t >= l_s - 1e-6) & (tr_t <= h_s + 1e-6)
        sub_t = tr_t[act_mask]
        sub_p = tr_p[act_mask]
        accel_p90 = 0.0
        if sub_t.size >= 5:
            dt_tr = float(np.median(np.diff(sub_t)))
            if math.isfinite(dt_tr) and dt_tr > 1e-6:
                sig = acc_sm / dt_tr if acc_sm > 0.0 else 0.0
                p_sm = _blur_1d(sub_p, sig)
                vel = np.gradient(p_sm, sub_t, axis=0)
                acc = np.gradient(vel, sub_t, axis=0)
                acc_norm = np.linalg.norm(acc, axis=1)
                if bool(np.isfinite(acc_norm).any()):
                    accel_p90 = float(np.percentile(acc_norm[np.isfinite(acc_norm)], 90))

        # Match required load_groups + near-surface chains to exact collision geoms via hand_gaps
        seed_kf = sample_hand_keyframe(cand_obj, s, seed_t)
        seed_obj = _sample_pose7(tr_t, tr_p, tr_q, seed_t)
        g_res = kin_api.hand_gaps(s, seed_kf['pos_m'], seed_kf['quat_wxyz'], seed_kf['ctrl'], eid, seed_obj)
        g_ids = [int(x) for x in np.asarray(g_res['geom_ids']).reshape(-1).tolist()]
        g_vals = np.asarray(g_res['gap'][0], dtype=np.float64)
        g_obj_hits = [int(x) for x in np.asarray(g_res['obj_geom'][0]).reshape(-1).tolist()]
        gap_by_gid = {gid: float(gv) for gid, gv in zip(g_ids, g_vals) if math.isfinite(float(gv))}
        obj_hit_by_gid = {gid: og for gid, og in zip(g_ids, g_obj_hits)}

        side_chains = [ch for ch in all_chains if str(ch.get('side')) == s]
        by_tag: dict[str, list[int]] = {}
        geom_to_chain: dict[int, str] = {}
        tip_set: set[int] = set()
        valid_gset = set(gap_by_gid.keys())
        for ch in side_chains:
            cid = str(ch['chain_id'])
            for gid in ch.get('geom_ids') or ():
                gi = int(gid)
                geom_to_chain[gi] = cid
            for tag in ch.get('region_tags') or ():
                by_tag.setdefault(str(tag), []).extend(int(g) for g in (ch.get('geom_ids') or ()) if int(g) in valid_gset)
            ep_g = _chain_endpoint_collision_geom(model, ch, valid_gset)
            if ep_g is not None:
                tip_set.add(int(ep_g))

        for reg in (get_static_meta_fast(ctx).get('regions') or {}).values():
            if isinstance(reg, Mapping) and str(reg.get('hand') or '') == s and reg.get('region'):
                rtag = str(reg['region'])
                for gid in reg.get('geom_ids') or ():
                    gi = int(gid)
                    if gi in valid_gset and gi not in by_tag.get(rtag, ()):
                        by_tag.setdefault(rtag, []).append(gi)

        def _closest_geom(cands_g: Sequence[int]) -> int:
            return min(cands_g, key=lambda j: (gap_by_gid[j] - (tip_b if j in tip_set else 0.0), j))

        needed_groups: list[tuple[str, ...]] = []
        seen_grps: set[tuple[str, ...]] = set()
        for seg in (active_segs or segs):
            for grp in seg[3]:
                if grp and grp not in seen_grps:
                    seen_grps.add(grp)
                    needed_groups.append(grp)

        pads: list[int] = []
        used_chains: set[str] = set()
        for grp in needed_groups:
            cand_ids = list(dict.fromkeys(g for tag in grp for g in by_tag.get(tag, ()) if g in valid_gset))
            if cand_ids:
                best_g = _closest_geom(cand_ids)
                if best_g not in pads:
                    pads.append(best_g)
                    if best_g in geom_to_chain:
                        used_chains.add(geom_to_chain[best_g])

        if carry or not pads:
            for ch in side_chains:
                cid = str(ch['chain_id'])
                if cid in used_chains:
                    continue
                c_ids = [int(g) for g in (ch.get('geom_ids') or ()) if int(g) in valid_gset]
                if not c_ids:
                    continue
                best_g = _closest_geom(c_ids)
                if gap_by_gid[best_g] < near_m:
                    pads.append(best_g)
                    used_chains.add(cid)

        if not pads and side_chains:
            ranked_chains: list[tuple[float, int]] = []
            for ch in side_chains:
                c_ids = [int(g) for g in (ch.get('geom_ids') or ()) if int(g) in valid_gset]
                if c_ids:
                    bg = _closest_geom(c_ids)
                    ranked_chains.append((gap_by_gid[bg], bg))
            ranked_chains.sort(key=lambda x: (x[0], x[1]))
            for _gv, bg in ranked_chains[: min(2, len(ranked_chains))]:
                if bg not in pads:
                    pads.append(bg)

        friction_mu = _resolve_live_friction_mu(model, pads, obj_hit_by_gid)
        min_gap_mm = round(min((gap_by_gid[pg] for pg in pads), default=math.nan) * 1e3, 3)
        from ._kin_articulated import inspect_body_load_scope
        load_scope = inspect_body_load_scope(model, body_id)

        out_spans.append({
            'span_idx': len(out_spans),
            'entity_id': eid,
            'body_id': body_id,
            'kinematic_mode': str(load_scope['kinematic_mode']),
            'is_whole_free_rigid': bool(load_scope['is_whole_free_rigid']),
            'side': s,
            'carry': carry,
            'roles': list(dict.fromkeys(seg[2] for seg in segs)),
            't_span_s': (round(a, 6), round(b, 6)),
            'active_span_s': (round(l_s, 6), round(h_s, 6)),
            'seed_t_s': round(seed_t, 6),
            'pads': pads,
            'chain_ids': [geom_to_chain.get(pg, '') for pg in pads],
            'load_groups': [list(grp) for grp in needed_groups],
            'partner_span_indices': [],
            'partner_sides': [],
            'mass_kg': round(mass_kg, 6),
            'friction_mu': round(friction_mu, 4),
            'displacement_m': round(disp_m, 4),
            'rotation_deg': round(rot_deg, 2),
            'accel_p90_m_s2': round(accel_p90, 3),
            'min_gap_mm': min_gap_mm if math.isfinite(min_gap_mm) else None,
            'est_normal_force_n': 0.0,
        })

    # 2. Detect bimanual overlapping carry partners & compute first-principles est_normal_force_n
    for i, sp_i in enumerate(out_spans):
        if sp_i['carry']:
            li, hi = sp_i['active_span_s']
            partners_idx: list[int] = []
            partners_sides: list[str] = []
            total_pads = len(sp_i['pads'])
            for j, sp_j in enumerate(out_spans):
                if i == j or not sp_j['carry'] or sp_j['entity_id'] != sp_i['entity_id'] or sp_j['side'] == sp_i['side']:
                    continue
                lj, hj = sp_j['active_span_s']
                if min(hi, hj) > max(li, lj) + 1e-4:
                    partners_idx.append(j)
                    if sp_j['side'] not in partners_sides:
                        partners_sides.append(sp_j['side'])
                    total_pads += len(sp_j['pads'])
            sp_i['partner_span_indices'] = partners_idx
            sp_i['partner_sides'] = partners_sides
            est_f = _estimate_carry_normal_force(
                mass_kg=float(sp_i['mass_kg']),
                gravity_mag=g_mag,
                accel_p90_m_s2=float(sp_i['accel_p90_m_s2']),
                friction_mu=float(sp_i['friction_mu']),
                total_pads=max(1, total_pads),
                safety_factor=sf_val,
                min_carry_force_n=min_cf,
                inertial_accel_cap_g=cap_g,
            )
            sp_i['est_normal_force_n'] = round(est_f, 3)
        else:
            sp_i['est_normal_force_n'] = round(pas_cf, 3)

    return out_spans


# ---------------------------------------------------------------------------
# Public Primitive 2: balance_contact_forces
# ---------------------------------------------------------------------------

def _normalize_contacts_arg(
    contacts: Any,
) -> tuple[dict[str, tuple[Any, Any]], bool]:
    """Normalize ``{side: (keyframe, forces)}`` or ``(side, keyframe, forces)``."""
    if isinstance(contacts, Mapping):
        if not contacts:
            raise ValueError('contacts mapping must be non-empty')
        out: dict[str, tuple[Any, Any]] = {}
        for side_raw, entry in contacts.items():
            side_s = str(side_raw).strip()
            if not side_s:
                raise ValueError('contacts side key must be non-empty string')
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise TypeError(
                    f'contacts[{side_raw!r}] must be a (keyframe, normal_forces_n) 2-tuple, got {type(entry).__name__}'
                )
            out[side_s] = (entry[0], entry[1])
        return out, False
    if isinstance(contacts, (tuple, list)) and len(contacts) == 3 and isinstance(contacts[0], str):
        side_s = contacts[0].strip()
        if not side_s:
            raise ValueError('contacts side must be non-empty string')
        return {side_s: (contacts[1], contacts[2])}, True
    raise TypeError(
        "contacts must be {side: (keyframe, normal_forces_n)} or (side, keyframe, normal_forces_n)"
    )


def _resolve_pad_forces_for_hand(
    model: mujoco.MjModel,
    chains: Sequence[Mapping[str, Any]],
    side: str,
    keyframe: Any,
    normal_forces_n: Any,
    chain_gid_set: set[int],
) -> tuple[list[int], list[float]]:
    """Resolve scalar float OR ``{chain_id/region_tag/geom_id: N}`` mapping to ``(geom_ids, forces_n)``."""
    if isinstance(normal_forces_n, Mapping):
        if not normal_forces_n:
            raise ValueError(f'normal_forces_n for side {side!r} must be non-empty')
        gids: list[int] = []
        forces: list[float] = []
        seen: dict[int, Any] = {}
        for raw_k, raw_v in normal_forces_n.items():
            gid = _resolve_hand_contact_geom_id(model, chains, side, raw_k, chain_gid_set, label=f'contacts[{side!r}]')
            if gid in seen:
                raise ValueError(
                    f'Duplicate resolved geom_id {gid} in contacts[{side!r}] (keys {seen[gid]!r} and {raw_k!r})'
                )
            fv = _require_finite_float_not_bool(f'contacts[{side!r}][{raw_k!r}]', raw_v, min_val=0.0)
            seen[gid] = raw_k
            gids.append(gid)
            forces.append(fv)
        return gids, forces

    scalar_f = _require_finite_float_not_bool(f'contacts[{side!r}].normal_force_n', normal_forces_n, min_val=0.0)
    if not isinstance(keyframe, Mapping) or not isinstance(keyframe.get('geom_reports'), Sequence):
        raise ValueError(
            f'Scalar normal_force_n for side {side!r} requires a keyframe with geom_reports '
            '(from fit_contact_keyframe), or pass an explicit {chain_id_or_geom_id: force_n} dict'
        )
    reports = [r for r in keyframe['geom_reports'] if isinstance(r, Mapping) and r.get('geom_id') is not None]
    near_gids = [
        int(r['geom_id']) for r in reports
        if int(r['geom_id']) in chain_gid_set and r.get('gap_mm') is not None and float(r['gap_mm']) <= _SCALAR_REPORT_NEAR_GAP_MM
    ]
    chosen = list(dict.fromkeys(near_gids or [int(r['geom_id']) for r in reports if int(r['geom_id']) in chain_gid_set]))
    if not chosen:
        raise ValueError(
            f'Scalar normal_force_n for side {side!r} found no valid contact geoms in keyframe["geom_reports"]; '
            'pass an explicit {chain_id_or_geom_id: force_n} dict'
        )
    return chosen, [scalar_f] * len(chosen)


def _solve_wrench_pseudoinverse(g_mat: np.ndarray, reg: float) -> np.ndarray:
    """Compute ``G^+ = G^T (G G^T + reg * I_6)^{-1}`` (or exact SVD ``pinv`` when ``reg == 0``)."""
    if reg <= 0.0:
        return np.linalg.pinv(g_mat)
    a_mat = g_mat @ g_mat.T + float(reg) * np.eye(6, dtype=np.float64)
    return np.linalg.solve(a_mat, g_mat).T


def balance_contact_forces(
    ctx: Any,
    kin_api: Any,
    obj_id: Any,
    obj_pose: Sequence[float] | np.ndarray | Pose | Mapping[str, Any] | None,
    contacts: Any,
    *,
    balance_ratio: float = _DEFAULT_BALANCE_RATIO,
    gravity_comp: float = _DEFAULT_GRAVITY_COMP,
    external_wrench_world: Sequence[float] | np.ndarray | None = None,
    wrench_reg: float = _DEFAULT_WRENCH_REG,
    wrist_feedforward: bool = True,
    max_wrist_ff_m: float = _DEFAULT_MAX_WRIST_FF_M,
    max_wrist_ff_rad: float = _DEFAULT_MAX_WRIST_FF_RAD,
    clip_to_bounds: bool = True,
) -> dict[str, Any]:
    """Balance single-hand or bimanual contact forces via dimensionless 6D wrench-matrix projection.

    Accepts ``contacts`` as ``{side: (keyframe, normal_forces_n)}`` (single or multi-hand) or
    ``(side, keyframe, normal_forces_n)``, where ``normal_forces_n`` is either a scalar force (N)
    applied across ``keyframe['geom_reports']`` or a ``{chain_id/region_tag/geom_id: N}`` dict.
    Projects raw inward contact forces by ``I - balance_ratio * G^+ G`` to cancel unbalanced net
    wrenches, distributes gravity compensation ``-gravity_comp * m * model.opt.gravity`` (or an
    explicit 6D ``external_wrench_world``) via minimum-norm ``G^+``, delegates joint control deltas
    to SSOT ``force_to_ctrl_delta``, and applies exact 6-DoF ``mjTRN_SITE`` wrist compliance
    feedforward when available. Strictly read-only on ``ctx.data``.
    """
    m = ctx.model
    nu = int(m.nu)
    bal_r = _require_finite_float_not_bool('balance_ratio', balance_ratio, min_val=0.0, max_val=1.0)
    grav_c = _require_finite_float_not_bool('gravity_comp', gravity_comp, min_val=0.0)
    w_reg = _require_finite_float_not_bool('wrench_reg', wrench_reg, min_val=0.0)
    do_wff = _require_bool('wrist_feedforward', wrist_feedforward)
    max_dp = _require_finite_float_not_bool('max_wrist_ff_m', max_wrist_ff_m, min_val=0.0)
    max_dr = _require_finite_float_not_bool('max_wrist_ff_rad', max_wrist_ff_rad, min_val=0.0)
    do_clip = _require_bool('clip_to_bounds', clip_to_bounds)

    contacts_map, was_single_tuple = _normalize_contacts_arg(contacts)
    first_kf = next(iter(contacts_map.values()))[0]
    first_t_s = first_kf.get('t_s') if isinstance(first_kf, Mapping) else None
    pose7 = _resolve_obj_pose7(ctx, kin_api, obj_id, obj_pose, keyframe=first_kf, fallback_t_s=first_t_s)

    static_meta = get_static_meta_fast(ctx)
    obj_body_id, obj_explicit_gid = _resolve_body_or_geom(m, obj_id, static_meta)
    from .kin_api import KinematicsWorkbenchAPI, _body_geoms_for_surface
    from ._kin_articulated import (
        diagnose_wrench_counterexample,
        effective_pair_friction,
        inspect_body_load_scope,
    )

    scope_info = inspect_body_load_scope(m, obj_body_id)
    if external_wrench_world is None and not scope_info['is_whole_free_rigid']:
        raise ValueError(
            f'Object {obj_id!r} (body={scope_info["body_name"]!r}) is a constrained/articulated '
            f'mechanism (free_joint={scope_info["free_joint_id"] is not None}, '
            f'moving_children={scope_info["moving_child_names"]}); free-floating 6D gravity '
            'balancing does not apply. Use ctx.kin.solve_mechanism_drive(...) or '
            'ctx.kin.compile_mechanism_drive(...) for 1-DoF mechanisms, or pass explicit '
            'external_wrench_world.'
        )
    mass_kg = float(m.body_mass[obj_body_id])
    r_obj = _quat_wxyz_to_rot(pose7[3:7])
    r_com = pose7[:3] + r_obj.apply(np.asarray(m.body_ipos[obj_body_id], dtype=np.float64))

    if external_wrench_world is not None:
        w_ext = _as_float_array('external_wrench_world', external_wrench_world).reshape(-1)
        if w_ext.size != 6 or not bool(np.isfinite(w_ext).all()):
            raise ValueError('external_wrench_world must be a finite 6D vector [Fx, Fy, Fz, Tx, Ty, Tz]')
        w_target = w_ext.copy()
    else:
        g_vec = np.asarray(m.opt.gravity, dtype=np.float64).reshape(3)
        w_target = np.concatenate([-grav_c * mass_kg * g_vec, np.zeros(3, dtype=np.float64)])

    prepared_hands: list[dict[str, Any]] = []
    for side_s, (kf_raw, nf_raw) in contacts_map.items():
        p, q, u, t_s = _unpack_keyframe(kf_raw, nu)
        root_bid, root_jnt, chain_gids, _aids, _jids = _resolve_hand_kinematics(m, kin_api.chains, side_s, None)
        chain_gid_set = set(chain_gids.tolist())
        req_gids, req_forces = _resolve_pad_forces_for_hand(m, kin_api.chains, side_s, kf_raw, nf_raw, chain_gid_set)
        wrist_aids = (
            _resolve_wrist_site_actuators_local(m, root_bid, _resolve_hand_meta_entry(ctx, side_s))
            if do_wff
            else []
        )
        prepared_hands.append({
            'side': side_s,
            'root_body_id': root_bid,
            'root_jnt_id': root_jnt,
            'pos_m': p,
            'quat_wxyz': q,
            'ctrl': u,
            't_s': t_s,
            'geom_ids': req_gids,
            'req_forces_n': req_forces,
            'wrist_aids': wrist_aids,
        })

    _use_fast_bal = (
        isinstance(kin_api, KinematicsWorkbenchAPI)
        and 'hand_gaps' not in kin_api.__dict__
        and 'force_to_ctrl_delta' not in kin_api.__dict__
        and type(kin_api).hand_gaps is KinematicsWorkbenchAPI.hand_gaps
        and type(kin_api).force_to_ctrl_delta is KinematicsWorkbenchAPI.force_to_ctrl_delta
    )
    memo = getattr(kin_api, '_ik_memo', None) if _use_fast_bal else None
    memo_key: str | None = None
    if memo is not None and memo.enabled and memo.max_entries > 0:
        obj_geoms_key = tuple(int(g) for g in _body_geoms_for_surface(m, obj_body_id, obj_explicit_gid))
        memo_key = canonical_digest(
            'balance_contact_forces.v1',
            compute_model_fingerprint(m),
            chains_signature_for_sides(kin_api.chains, [e['side'] for e in prepared_hands]),
            str(obj_id),
            int(obj_body_id),
            obj_geoms_key,
            pose7,
            was_single_tuple,
            bal_r,
            grav_c,
            external_wrench_world is not None,
            w_target,
            w_reg,
            do_wff,
            max_dp,
            max_dr,
            do_clip,
            tuple(
                (
                    e['side'],
                    e['pos_m'],
                    e['quat_wxyz'],
                    e['ctrl'],
                    e['t_s'],
                    tuple(int(g) for g in e['geom_ids']),
                    tuple(float(f) for f in e['req_forces_n']),
                    tuple(int(a) for a in e['wrist_aids']),
                )
                for e in prepared_hands
            ),
        )
        cached = memo.get(memo_key)
        if cached is not None:
            if len(cached['keyframes']) == 1 or was_single_tuple:
                cached['keyframe'] = next(iter(cached['keyframes'].values()))
            return cached

    hand_entries: list[dict[str, Any]] = []
    all_pts: list[np.ndarray] = []
    all_f_raw: list[np.ndarray] = []

    for prep in prepared_hands:
        side_s = prep['side']
        p = prep['pos_m']
        q = prep['quat_wxyz']
        u = prep['ctrl']
        req_gids = prep['geom_ids']
        req_forces = prep['req_forces_n']

        g_res = kin_api.hand_gaps(side_s, p, q, u, obj_id, pose7, req_gids)
        pts_w = np.asarray(g_res['point'][0], dtype=np.float64)
        n_out = np.asarray(g_res['gradient'][0, :, :3], dtype=np.float64)
        obj_gids_s = [int(x) for x in np.asarray(g_res['obj_geom'][0]).reshape(-1).tolist()]
        if not (bool(np.isfinite(pts_w).all()) and bool(np.isfinite(n_out).all())):
            raise ValueError(
                f'Degenerate contact witness/normal for side {side_s!r} geoms {req_gids} against {obj_id!r}; '
                'fit a near-contact keyframe before balancing forces'
            )
        f_raw = -np.asarray(req_forces, dtype=np.float64)[:, None] * n_out
        start_col = sum(len(e['geom_ids']) for e in hand_entries)
        hand_entries.append({
            'side': side_s,
            'root_body_id': prep['root_body_id'],
            'root_jnt_id': prep['root_jnt_id'],
            'pos_m': p,
            'quat_wxyz': q,
            'ctrl': u,
            't_s': prep['t_s'],
            'geom_ids': req_gids,
            'obj_geom_ids': obj_gids_s,
            'req_forces_n': req_forces,
            'wrist_aids': prep['wrist_aids'],
            'points_w': pts_w,
            'normals_w': n_out,
            'f_raw': f_raw,
            'slice': slice(start_col, start_col + len(req_gids)),
        })
        all_pts.append(pts_w)
        all_f_raw.append(f_raw)

    pts_cat = np.concatenate(all_pts, axis=0)
    f_raw_cat = np.concatenate(all_f_raw, axis=0)
    arms = pts_cat - r_com[None, :]
    rms_arm = float(np.sqrt(np.mean(np.sum(arms * arms, axis=1)))) if len(arms) else 0.0
    char_arm_m = max(rms_arm, _MIN_CHAR_ARM_M)

    eye3 = np.eye(3, dtype=np.float64)
    g_mat = np.hstack([np.vstack((eye3, _skew(arm) / char_arm_m)) for arm in arms])
    g_pinv = _solve_wrench_pseudoinverse(g_mat, w_reg)

    f_raw_flat = f_raw_cat.reshape(-1)
    f_internal = (f_raw_flat - bal_r * (g_pinv @ (g_mat @ f_raw_flat))).reshape(-1, 3)

    w_target_scaled = np.concatenate([w_target[:3], w_target[3:] / char_arm_m])
    f_load = (g_pinv @ w_target_scaled).reshape(-1, 3)
    f_total = f_internal + f_load

    def _world_wrench(forces_k3: np.ndarray) -> np.ndarray:
        return np.concatenate([
            np.sum(forces_k3, axis=0),
            np.sum(np.cross(arms, forces_k3), axis=0),
        ])

    w_raw_actual = _world_wrench(f_raw_cat)
    w_int_res = _world_wrench(f_internal)
    w_load_ach = _world_wrench(f_load)

    keyframes_out: dict[str, dict[str, Any]] = {}
    per_hand_out: dict[str, dict[str, Any]] = {}

    for ent in hand_entries:
        side_s = ent['side']
        sl = ent['slice']
        p = ent['pos_m']
        q = ent['quat_wxyz']
        u = ent['ctrl']
        pts_s = ent['points_w']
        nrm_s = ent['normals_w']
        f_int_s = f_internal[sl]
        f_load_s = f_load[sl]
        f_tot_s = f_total[sl]
        gids_s = ent['geom_ids']
        body_ids_s = [int(m.geom_bodyid[gid]) for gid in gids_s]

        fc_res = kin_api.force_to_ctrl_delta(
            side_s,
            p,
            q,
            u,
            body_ids_s,
            pts_s,
            f_tot_s,
            clip_to_bounds=do_clip,
        )

        fn_s = -np.sum(f_tot_s * nrm_s, axis=1)
        ft_vec = f_tot_s + fn_s[:, None] * nrm_s
        ft_s = np.linalg.norm(ft_vec, axis=1)
        fric_ratios = [
            (float(ft_s[i]) / float(fn_s[i])) if float(fn_s[i]) > 1e-6 else (math.inf if float(ft_s[i]) > 1e-6 else 0.0)
            for i in range(len(gids_s))
        ]
        max_fric_ratio = max(fric_ratios) if fric_ratios else 0.0

        dp_ff = np.zeros(3, dtype=np.float64)
        dr_ff = np.zeros(3, dtype=np.float64)
        wff_applied = False
        w_sat = False
        if do_wff:
            wrist_aids = ent['wrist_aids']
            if len(wrist_aids) == 6:
                stiff = _compute_wrist_stiffness_world(m, ent['root_body_id'], ent['root_jnt_id'], wrist_aids, p, q)
                f_net_s = np.sum(f_tot_s, axis=0)
                tau_net_s = np.sum(np.cross(pts_s - p[None, :], f_tot_s), axis=0)
                dp_ff, dr_ff, wff_applied, w_sat = _solve_wrist_compliance_ff(
                    m,
                    wrist_aids,
                    stiff,
                    np.concatenate([f_net_s, tau_net_s]),
                    max_pos_m=max_dp,
                    max_rot_rad=max_dr,
                )

        p_out = p + dp_ff
        q_out = _rot_to_quat_wxyz(Rotation.from_rotvec(dr_ff) * _quat_wxyz_to_rot(q)) if wff_applied else q.copy()
        ctrl_out = np.asarray(fc_res['ctrl_target'][0], dtype=np.float64).copy()

        kf_out = {
            't_s': ent['t_s'],
            'pos_m': p_out,
            'quat_wxyz': q_out,
            'ctrl': ctrl_out,
            'obj_pose': pose7.copy(),
            'obj_pose_obj_id': str(obj_id),
        }
        keyframes_out[side_s] = kf_out
        per_hand_out[side_s] = {
            'geom_ids': list(gids_s),
            'actuator_ids': fc_res['actuator_ids'].tolist(),
            'points_world_m': pts_s.copy(),
            'normals_world': nrm_s.copy(),
            'internal_forces_world_n': f_int_s.copy(),
            'load_forces_world_n': f_load_s.copy(),
            'total_forces_world_n': f_tot_s.copy(),
            'normal_forces_n': fn_s.copy(),
            'tangential_forces_n': ft_s.copy(),
            'max_friction_ratio': round(float(max_fric_ratio), 4) if math.isfinite(max_fric_ratio) else math.inf,
            'delta_ctrl': fc_res['delta_ctrl'][0].copy(),
            'joint_torque_nm': fc_res['joint_torque_nm'][0].copy(),
            'clamped_torque_nm': fc_res['clamped_torque_nm'][0].copy(),
            'force_saturated': bool(np.any(fc_res['force_saturated'])),
            'ctrl_saturated': bool(np.any(fc_res['ctrl_saturated'])),
            'wrist_ff_applied': bool(wff_applied),
            'wrist_pos_ff_m': dp_ff.copy(),
            'wrist_rot_ff_rad': dr_ff.copy(),
            'wrist_force_saturated': bool(w_sat),
        }

    result: dict[str, Any] = {
        'obj_id': str(obj_id),
        'obj_pose': pose7.copy(),
        'mass_kg': round(mass_kg, 6),
        'characteristic_arm_m': round(char_arm_m, 6),
        'keyframes': keyframes_out,
        'per_hand': per_hand_out,
        'net_raw_wrench': w_raw_actual,
        'net_internal_wrench_residual': w_int_res,
        'target_load_wrench': w_target,
        'achieved_load_wrench': w_load_ach,
    }
    # Automatically attach polygonal Coulomb friction-cone counterexample diagnosis whenever
    # the unconstrained 6D load solution has noticeable residual or violates any contact pair cone
    # (computed using MuJoCo's exact pair/priority friction rule).
    all_n_in = np.concatenate([-ent['normals_w'] for ent in hand_entries], axis=0)
    all_mus_list: list[float] = []
    any_cone_warn = False
    for ent in hand_entries:
        side_s = ent['side']
        ph = per_hand_out[side_s]
        fn_arr = np.asarray(ph['normal_forces_n'], dtype=np.float64)
        ft_arr = np.asarray(ph['tangential_forces_n'], dtype=np.float64)
        for k_idx, (h_gid, o_gid) in enumerate(zip(ent['geom_ids'], ent['obj_geom_ids'])):
            mu_k = (
                effective_pair_friction(m, h_gid, o_gid)
                if int(o_gid) >= 0
                else max(0.0, float(m.geom_friction[int(h_gid), 0]))
            )
            all_mus_list.append(mu_k)
            if float(fn_arr[k_idx]) <= 0.0 or float(ft_arr[k_idx]) > mu_k * float(fn_arr[k_idx]) + 1e-9:
                any_cone_warn = True
    all_mus = np.asarray(all_mus_list, dtype=np.float64)
    load_res_norm = float(np.linalg.norm(w_load_ach[:3] - w_target[:3])) + float(
        np.linalg.norm(w_load_ach[3:] - w_target[3:]) / char_arm_m
    )
    w_target_norm_n = float(np.linalg.norm(w_target[:3])) + float(np.linalg.norm(w_target[3:]) / char_arm_m)
    if w_target_norm_n > 1e-6 and (any_cone_warn or load_res_norm > 1e-3 * w_target_norm_n):
        result['wrench_counterexample'] = diagnose_wrench_counterexample(
            pts_cat,
            all_n_in,
            all_mus,
            r_com,
            w_target,
        )
    if len(keyframes_out) == 1 or was_single_tuple:
        result['keyframe'] = next(iter(keyframes_out.values()))
    if memo is not None and memo_key is not None:
        memo.put(memo_key, result)
    return result


# ---------------------------------------------------------------------------
# Public Primitive 3: compile_contact_spans
# ---------------------------------------------------------------------------

def _validate_overrides(
    overrides: Mapping[int, Mapping[str, Any]] | None,
    n_spans: int,
) -> dict[int, dict[str, Any]]:
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise TypeError(f'overrides must be a mapping {{span_idx: {{...}}}}, got {type(overrides).__name__}')
    clean: dict[int, dict[str, Any]] = {}
    for k_raw, v_raw in overrides.items():
        idx = _require_int_not_bool('overrides key', k_raw, min_val=0)
        if idx >= n_spans:
            raise ValueError(f'overrides key {idx} out of range for {n_spans} discovered span(s)')
        if not isinstance(v_raw, Mapping):
            raise TypeError(f'overrides[{idx}] must be a dict/mapping, got {type(v_raw).__name__}')
        unknown = sorted(set(str(kk) for kk in v_raw.keys()) - _ALLOWED_SPAN_OVERRIDE_KEYS)
        if unknown:
            raise ValueError(
                f'Unknown override key(s) {unknown} for span {idx}; allowed: {sorted(_ALLOWED_SPAN_OVERRIDE_KEYS)}'
            )
        clean[idx] = {str(kk): vv for kk, vv in v_raw.items()}
    return clean


def _build_disjoint_side_partner_groups(compiled: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group overlapping co-carrying spans on the same entity with strict disjoint-side guarantee.

    Prevents transitive merging of two same-side spans in a 3-span relay (e.g. right -> left -> right)
    by greedily pairing the strongest active-overlap partners whose side sets remain strictly disjoint
    and mutually overlapping.
    """
    n_comp = len(compiled)
    pairs: list[tuple[float, int, int]] = []
    for i in range(n_comp):
        if not compiled[i]['carry']:
            continue
        for j in range(i + 1, n_comp):
            if not compiled[j]['carry']:
                continue
            if compiled[i]['entity_id'] != compiled[j]['entity_id']:
                continue
            if compiled[i]['side'] == compiled[j]['side']:
                continue
            ov = min(float(compiled[i]['h_eff']), float(compiled[j]['h_eff'])) - max(float(compiled[i]['l_eff']), float(compiled[j]['l_eff']))
            if ov > 1e-4:
                pairs.append((ov, i, j))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    groups: dict[int, list[int]] = {i: [i] for i in range(n_comp)}
    comp_of: list[int] = list(range(n_comp))
    for _ov, i, j in pairs:
        ri, rj = comp_of[i], comp_of[j]
        if ri == rj:
            continue
        m_i = groups[ri]
        m_j = groups[rj]
        sides_i = {compiled[k]['side'] for k in m_i}
        sides_j = {compiled[k]['side'] for k in m_j}
        if not sides_i.isdisjoint(sides_j):
            continue
        # Require pairwise effective active overlap across the merged group
        mutual = all(
            min(float(compiled[a]['h_eff']), float(compiled[b]['h_eff'])) - max(float(compiled[a]['l_eff']), float(compiled[b]['l_eff'])) > 1e-4
            for a in m_i
            for b in m_j
        )
        if not mutual:
            continue
        keep, drop = (ri, rj) if ri < rj else (rj, ri)
        groups[keep].extend(groups[drop])
        for idx in groups[drop]:
            comp_of[idx] = keep
        del groups[drop]

    return [[compiled[idx] for idx in sorted(members)] for _k, members in sorted(groups.items())]


def _compute_gravity_basis_for_members(
    ctx: Any,
    kin_api: Any,
    members: Sequence[Mapping[str, Any]],
    w_reg: float,
) -> dict[int, dict[str, Any]]:
    """Precompute exact 3-axis SE(3)-covariant gravity force/ctrl/wrist-ff basis for a span subset."""
    model = ctx.model
    nu = int(model.nu)
    lead_sp = members[0]
    grp_pose = lead_sp['base_pose']
    r_grp = _quat_wxyz_to_rot(grp_pose[3:7])
    r_com = grp_pose[:3] + r_grp.apply(np.asarray(model.body_ipos[lead_sp['body_id']], dtype=np.float64))

    pts_list: list[np.ndarray] = []
    slices: list[slice] = []
    rot_grp_to_sp: list[Rotation] = []
    col_cursor = 0
    for sp in members:
        r_sp_from_grp = _quat_wxyz_to_rot(sp['base_pose'][3:7]) * r_grp.inv()
        rot_grp_to_sp.append(r_sp_from_grp)
        kf_at_grp = transport_hand_keyframe(sp['fit_kf'], sp['base_pose'], grp_pose, nu=nu)
        g_res = kin_api.hand_gaps(sp['side'], kf_at_grp['pos_m'], kf_at_grp['quat_wxyz'], kf_at_grp['ctrl'], sp['entity_id'], grp_pose, sp['pads'])
        pts_w = np.asarray(g_res['point'][0], dtype=np.float64)
        pts_list.append(pts_w)
        slices.append(slice(col_cursor, col_cursor + len(sp['pads'])))
        col_cursor += len(sp['pads'])

    pts_cat = np.concatenate(pts_list, axis=0)
    arms = pts_cat - r_com[None, :]
    char_arm = max(float(np.sqrt(np.mean(np.sum(arms * arms, axis=1)))) if len(arms) else 0.0, _MIN_CHAR_ARM_M)
    eye3 = np.eye(3, dtype=np.float64)
    g_mat = np.hstack([np.vstack((eye3, _skew(arm) / char_arm)) for arm in arms])
    g_pinv = _solve_wrench_pseudoinverse(g_mat, w_reg)
    f_basis_all = g_pinv[:, :3].T.reshape(3, len(pts_cat), 3)

    out: dict[int, dict[str, Any]] = {}
    for sp, sl, r_sp_from_grp in zip(members, slices, rot_grp_to_sp):
        f_b_grp = f_basis_all[:, sl, :]
        f_b_sp = np.empty_like(f_b_grp)
        for ax in range(3):
            f_b_sp[ax] = r_sp_from_grp.apply(f_b_grp[ax])
        g_sp = kin_api.hand_gaps(sp['side'], sp['fit_kf']['pos_m'], sp['fit_kf']['quat_wxyz'], sp['fit_kf']['ctrl'], sp['entity_id'], sp['base_pose'], sp['pads'])
        pts_sp = np.asarray(g_sp['point'][0], dtype=np.float64)
        body_ids_sp = [int(model.geom_bodyid[gid]) for gid in sp['pads']]
        p_b = np.tile(sp['fit_kf']['pos_m'], (3, 1))
        q_b = np.tile(sp['fit_kf']['quat_wxyz'], (3, 1))
        u_b = np.tile(sp['fit_kf']['ctrl'], (3, 1))
        fc_b = kin_api.force_to_ctrl_delta(
            sp['side'],
            p_b,
            q_b,
            u_b,
            body_ids_sp,
            pts_sp,
            f_b_sp,
            clip_to_bounds=False,
        )
        dp_b: np.ndarray | None = None
        dr_b: np.ndarray | None = None
        if sp['wrist_stiff'] is not None:
            dp_b = np.zeros((3, 3), dtype=np.float64)
            dr_b = np.zeros((3, 3), dtype=np.float64)
            for ax in range(3):
                fn_ax = np.sum(f_b_sp[ax], axis=0)
                tn_ax = np.sum(np.cross(pts_sp - sp['fit_kf']['pos_m'][None, :], f_b_sp[ax]), axis=0)
                dp_ax, dr_ax, ok_ax, _ = _solve_wrist_compliance_ff(
                    model,
                    sp['wrist_aids'],
                    sp['wrist_stiff'],
                    np.concatenate([fn_ax, tn_ax]),
                    max_pos_m=1e6,
                    max_rot_rad=1e6,
                )
                if ok_ax:
                    dp_b[ax] = dp_ax
                    dr_b[ax] = dr_ax
        out[int(sp['orig_idx'])] = {
            'du_basis': fc_b['delta_ctrl'].copy(),
            'dp_basis': dp_b,
            'dr_basis': dr_b,
            'grp_pose': grp_pose.copy(),
        }
    return out


def _solve_internal_force_for_members(
    ctx: Any,
    kin_api: Any,
    members: Sequence[Mapping[str, Any]],
    scale: float,
    *,
    w_reg: float,
    do_wff: bool,
    max_dp: float,
    max_dr: float,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Solve 6D contact-wrench internal force + linear ctrl/wrist-ff deltas for a disjoint-side subset."""
    model = ctx.model
    nu = int(model.nu)
    lead_sp = members[0]
    grp_pose = lead_sp['base_pose']
    r_grp = _quat_wxyz_to_rot(grp_pose[3:7])

    contacts_arg: dict[str, tuple[dict[str, Any], dict[int, float]]] = {}
    for sp in members:
        if sp['side'] in contacts_arg:
            raise RuntimeError(f"Duplicate hand side {sp['side']!r} inside coupled balance group for {lead_sp['entity_id']!r}")
        kf_grp = transport_hand_keyframe(sp['fit_kf'], sp['base_pose'], grp_pose, nu=nu)
        nf_dict = {int(pg): float(bf * scale) for pg, bf in zip(sp['pads'], sp['base_pad_forces'])}
        contacts_arg[sp['side']] = (kf_grp, nf_dict)

    bal_res = balance_contact_forces(
        ctx,
        kin_api,
        lead_sp['entity_id'],
        grp_pose,
        contacts_arg,
        balance_ratio=lead_sp['balance_ratio'],
        gravity_comp=lead_sp['gravity_comp'],
        wrench_reg=w_reg,
        wrist_feedforward=do_wff,
        max_wrist_ff_m=max_dp,
        max_wrist_ff_rad=max_dr,
        clip_to_bounds=True,
    )
    report = {
        'entity_id': lead_sp['entity_id'],
        'sides': [sp['side'] for sp in members],
        'characteristic_arm_m': bal_res['characteristic_arm_m'],
        'net_internal_wrench_residual': bal_res['net_internal_wrench_residual'].tolist(),
        'achieved_load_wrench': bal_res['achieved_load_wrench'].tolist(),
        'per_hand_max_friction_ratio': {s_k: ph['max_friction_ratio'] for s_k, ph in bal_res['per_hand'].items()},
        'per_hand_ctrl_saturated': {s_k: ph['ctrl_saturated'] for s_k, ph in bal_res['per_hand'].items()},
    }

    sols: dict[int, dict[str, Any]] = {}
    for sp in members:
        ph = bal_res['per_hand'][sp['side']]
        r_sp_from_grp = _quat_wxyz_to_rot(sp['base_pose'][3:7]) * r_grp.inv()
        f_int_sp = r_sp_from_grp.apply(ph['internal_forces_world_n'])
        g_sp = kin_api.hand_gaps(sp['side'], sp['fit_kf']['pos_m'], sp['fit_kf']['quat_wxyz'], sp['fit_kf']['ctrl'], sp['entity_id'], sp['base_pose'], sp['pads'])
        pts_sp = np.asarray(g_sp['point'][0], dtype=np.float64)
        body_ids_sp = [int(model.geom_bodyid[gid]) for gid in sp['pads']]
        fc_int = kin_api.force_to_ctrl_delta(
            sp['side'],
            sp['fit_kf']['pos_m'],
            sp['fit_kf']['quat_wxyz'],
            sp['fit_kf']['ctrl'],
            body_ids_sp,
            pts_sp,
            f_int_sp,
            clip_to_bounds=False,
        )
        dp_int = np.zeros(3, dtype=np.float64)
        dr_int = np.zeros(3, dtype=np.float64)
        if sp['wrist_stiff'] is not None:
            f_net_i = np.sum(f_int_sp, axis=0)
            t_net_i = np.sum(np.cross(pts_sp - sp['fit_kf']['pos_m'][None, :], f_int_sp), axis=0)
            dp_int, dr_int, _, _ = _solve_wrist_compliance_ff(
                model,
                sp['wrist_aids'],
                sp['wrist_stiff'],
                np.concatenate([f_net_i, t_net_i]),
                max_pos_m=max_dp,
                max_rot_rad=max_dr,
            )
        sols[int(sp['orig_idx'])] = {
            'du_int': fc_int['delta_ctrl'][0].copy(),
            'dp_int': dp_int,
            'dr_int': dr_int,
        }
    return sols, report


def _build_excursion_delta_knots(
    ctx: Any,
    kin_api: Any,
    cand_obj: Candidate,
    side: str,
    entity_id: str,
    base_pose: np.ndarray,
    fit_kf: Mapping[str, Any],
    pads: Sequence[int],
    aids: np.ndarray,
    t_ref: np.ndarray,
    t_lo: float,
    t_hi: float,
    x_pos: np.ndarray,
    x_rot: Rotation,
    base_wrist_pos: np.ndarray,
    active_l: float,
    active_h: float,
    start_s: float,
    end_s: float,
    dt_act: float,
    follow_excursion: float,
    pin_excursion: float | None,
    digit_clear_m: float | None,
    local_sigma_m: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute manifold-projected staged excursion knots ONCE per span (independent of force_scale)."""
    w_rel = x_rot * _quat_wxyz_to_rot(base_pose[3:7]).inv()
    rel = w_rel.inv().apply(base_wrist_pos - x_pos)
    sel = np.flatnonzero((t_ref >= active_l - 1e-6) & (t_ref <= active_h + 1e-6))
    if sel.size < 3:
        return None
    anchor = fit_kf['pos_m'] - base_pose[:3]
    shift = rel[sel] - anchor[None, :]
    mag = np.linalg.norm(shift, axis=1)
    distant = int(sel[int(np.argsort(mag)[min(len(sel) - 1, int(_EXCURSION_QUANTILE * len(sel)))])])
    delta = rel[distant] - anchor
    d_norm_sq = float(np.dot(delta, delta))
    if d_norm_sq < 1e-8:
        return None

    proj_raw = np.clip(((rel - anchor[None, :]) @ delta) / d_norm_sq, 0.0, 1.0)
    ramp_in = _quintic_ramp((t_ref - start_s) / _EXCURSION_EDGE_RAMP_S) if start_s > t_lo + _WINDOW_EDGE_EPS_S else np.ones_like(t_ref)
    ramp_out = _quintic_ramp((end_s - t_ref) / _EXCURSION_EDGE_RAMP_S) if end_s < t_hi - _WINDOW_EDGE_EPS_S else np.ones_like(t_ref)
    progress = _blur_1d(proj_raw, _EXCURSION_SMOOTH_S / dt_act) * follow_excursion * ramp_in * ramp_out
    if float(np.max(progress)) < 1e-4:
        return None

    dist_pose = np.concatenate([x_pos[distant], _rot_to_quat_wxyz(x_rot[distant])])
    ref_kf = transport_hand_keyframe(
        sample_hand_keyframe(cand_obj, side, float(t_ref[distant])),
        dist_pose,
        base_pose,
        nu=int(ctx.model.nu),
    )

    pins: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    pin_sig = 0.001
    if pin_excursion is not None and pin_excursion > 0.0:
        pin_sig = float(pin_excursion)
        fk0 = kin_api.hand_fk(side, fit_kf['pos_m'], fit_kf['quat_wxyz'], fit_kf['ctrl'], list(pads), jac=False)
        g0 = kin_api.hand_gaps(side, fit_kf['pos_m'], fit_kf['quat_wxyz'], fit_kf['ctrl'], entity_id, base_pose, list(pads))
        pins = {}
        for ii, gid in enumerate(pads):
            pt_w = np.asarray(g0['point'][0, ii], dtype=np.float64)
            if bool(np.isfinite(pt_w).all()):
                loc_p = fk0['rot'][0, ii].T @ (pt_w - fk0['xyz'][0, ii])
                pins[int(gid)] = (loc_p, pt_w.copy())

    knots = [0.0]
    pd_list = [np.zeros(3, dtype=np.float64)]
    qd_list = [np.zeros(3, dtype=np.float64)]
    ad_list = [np.zeros(len(aids), dtype=np.float64)]
    cur_u = dict(fit_kf)
    r0 = _quat_wxyz_to_rot(fit_kf['quat_wxyz'])
    r1 = _quat_wxyz_to_rot(ref_kf['quat_wxyz'])
    drot_01 = (r1 * r0.inv()).as_rotvec()

    for ratio in np.linspace(1.0 / _EXCURSION_KNOTS, 1.0, _EXCURSION_KNOTS).tolist():
        aq = Rotation.from_rotvec(drot_01 * float(ratio)) * r0
        prior_k = {
            't_s': fit_kf.get('t_s'),
            'pos_m': fit_kf['pos_m'] + delta * float(ratio),
            'quat_wxyz': _rot_to_quat_wxyz(aq),
            'ctrl': fit_kf['ctrl'] * (1.0 - float(ratio)) + ref_kf['ctrl'] * float(ratio),
        }
        cur_u = fit_contact_keyframe(
            ctx,
            kin_api,
            side,
            entity_id,
            base_pose,
            prior_k,
            init_key=cur_u,
            pins=pins,
            pin_sigma_m=pin_sig,
            gaps={int(g): 8e-5 for g in pads},
            clear_m=0.001,
            digit_clear_m=digit_clear_m,
            floor_z_m=None,
            gap_sigma_m=0.0003,
            local_sigma_m=local_sigma_m,
            max_iters=10,
        )
        knots.append(float(ratio))
        pd_list.append(cur_u['pos_m'] - fit_kf['pos_m'])
        qd_list.append((_quat_wxyz_to_rot(cur_u['quat_wxyz']) * r0.inv()).as_rotvec())
        ad_list.append(cur_u['ctrl'][aids] - fit_kf['ctrl'][aids])

    pd_arr = np.asarray(pd_list, dtype=np.float64)
    qd_arr = np.asarray(qd_list, dtype=np.float64)
    ad_arr = np.asarray(ad_list, dtype=np.float64)
    k_arr = np.asarray(knots, dtype=np.float64)

    pd_t = np.stack([np.interp(progress, k_arr, pd_arr[:, c]) for c in range(3)], axis=1)
    qd_t = np.stack([np.interp(progress, k_arr, qd_arr[:, c]) for c in range(3)], axis=1)
    ad_t = np.stack([np.interp(progress, k_arr, ad_arr[:, c]) for c in range(len(aids))], axis=1)
    return w_rel.apply(pd_t), w_rel.apply(qd_t), ad_t, progress


def _build_transition_offsets(
    ctx: Any,
    kin_api: Any,
    side: str,
    entity_id: str,
    t_ref: np.ndarray,
    x_pos: np.ndarray,
    x_rot: Rotation,
    goal_unloaded: np.ndarray,
    q_unloaded: np.ndarray,
    ctrl_unloaded: np.ndarray,
    base_p: np.ndarray,
    base_q: np.ndarray,
    base_a_full: np.ndarray,
    aids: np.ndarray,
    up_vec: np.ndarray,
    *,
    sign: float,
    duration_s: float,
    bound_t: float,
    lift_m: float,
    clear_m: float,
    digit_clear_m: float | None,
    floor_z_m: float | None,
    transition_knots: int,
    max_iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute clearance-projected entry (``sign=-1``) or exit (``sign=+1``) transition offsets ONCE."""
    knots = [0.0]
    pd_l = [np.zeros(3, dtype=np.float64)]
    qd_l = [np.zeros(3, dtype=np.float64)]
    ad_l = [np.zeros(len(aids), dtype=np.float64)]
    fracs = np.linspace(0.0, 1.0, transition_knots + 1)[1:]
    for frac_raw in fracs.tolist():
        frac = float(frac_raw)
        ts = bound_t + sign * duration_s * frac
        ii = int(np.clip(np.searchsorted(t_ref, ts), 0, len(t_ref) - 1))
        mix = float(_quintic_ramp(frac))
        r0 = _quat_wxyz_to_rot(q_unloaded[ii])
        r1 = _quat_wxyz_to_rot(base_q[ii])
        p_lin = goal_unloaded[ii] * (1.0 - mix) + base_p[ii] * mix
        p0 = p_lin + (lift_m * (math.sin(math.pi * frac) ** 2)) * up_vec
        q0_r = Rotation.from_rotvec((r1 * r0.inv()).as_rotvec() * mix) * r0
        a0 = ctrl_unloaded[ii] * (1.0 - mix) + base_a_full[ii, aids] * mix
        u_full = base_a_full[ii].copy()
        u_full[aids] = a0
        prior_k = {
            't_s': float(t_ref[ii]),
            'pos_m': p0,
            'quat_wxyz': _rot_to_quat_wxyz(q0_r),
            'ctrl': u_full,
        }
        obj_ii = np.concatenate([x_pos[ii], _rot_to_quat_wxyz(x_rot[ii])])
        fitted = fit_contact_keyframe(
            ctx,
            kin_api,
            side,
            entity_id,
            obj_ii,
            prior_k,
            clear_m=clear_m * min(1.0, frac * 2.0),
            digit_clear_m=digit_clear_m,
            floor_z_m=floor_z_m,
            gap_sigma_m=_TRANSITION_GAP_SIGMA_M,
            max_iters=min(max_iters, 8),
        )
        knots.append(frac)
        pd_l.append(fitted['pos_m'] - p_lin)
        qd_l.append((_quat_wxyz_to_rot(fitted['quat_wxyz']) * q0_r.inv()).as_rotvec())
        ad_l.append(fitted['ctrl'][aids] - a0)

    u_norm = sign * (t_ref - bound_t) / duration_s
    blend = _quintic_ramp(u_norm)
    tail = 1.0 - _quintic_ramp((u_norm - 1.0) * _TRANSITION_TAIL_SLOPE)
    k_arr = np.asarray(knots, dtype=np.float64)
    pd_arr = np.asarray(pd_l, dtype=np.float64)
    qd_arr = np.asarray(qd_l, dtype=np.float64)
    ad_arr = np.asarray(ad_l, dtype=np.float64)

    pd_t = np.stack([np.interp(u_norm, k_arr, pd_arr[:, c]) for c in range(3)], axis=1) * tail[:, None]
    qd_t = np.stack([np.interp(u_norm, k_arr, qd_arr[:, c]) for c in range(3)], axis=1) * tail[:, None]
    ad_t = np.stack([np.interp(u_norm, k_arr, ad_arr[:, c]) for c in range(len(aids))], axis=1) * tail[:, None]
    return blend, pd_t, qd_t, ad_t


def _apply_post_release_clearance_guard(
    ctx: Any,
    kin_api: Any,
    cand_obj: Candidate,
    compiled_spans: Sequence[Mapping[str, Any]],
) -> Candidate:
    """Chain-only post-release clearance guard preventing released objects from snagging later motions."""
    _, dense_ro = _extract_cand_and_dense(cand_obj)
    dense = _copy_mutable_dense(dense_ro)
    t_ref = np.asarray(dense['reference_time_s'][:-1], dtype=np.float64)
    t_act = np.asarray(dense['actual_time_s'][:-1], dtype=np.float64)
    dt_act = float(np.median(np.diff(t_act))) if t_act.size > 1 else float(get_static_meta_fast(ctx).get('dt_s') or 0.01)
    a_mat = np.asarray(dense['actuator_target'], dtype=np.float64).copy()
    modified = False

    for sp in compiled_spans:
        if not sp['guard_after_release'] or not sp['carry']:
            continue
        after_t = float(sp['eff_end_s']) + max(float(sp['eff_exit_s']), 0.05)
        if after_t >= float(t_ref[-1]) - dt_act:
            continue
        side = str(sp['side'])
        eid = str(sp['entity_id'])
        aids = sp['aids']
        margin = float(sp['guard_margin_m'])
        stride = max(1, int(round(_GUARD_STRIDE_S / max(dt_act, 1e-4))))
        tr_t, tr_p, tr_q = sp['tr_t'], sp['tr_p'], sp['tr_q']

        start_i = int(np.searchsorted(t_ref, after_t))
        times_chk: list[float] = []
        deltas_chk: list[np.ndarray] = []
        for idx in range(start_i, len(t_ref), stride):
            ts = float(t_ref[idx])
            kf = sample_hand_keyframe(cand_obj, side, ts)
            pose_i = _sample_pose7(tr_t, tr_p, tr_q, ts)
            g_res = kin_api.hand_gaps(side, kf['pos_m'], kf['quat_wxyz'], kf['ctrl'], eid, pose_i)
            g_vals = np.asarray(g_res['gap'][0], dtype=np.float64)
            fin = g_vals[np.isfinite(g_vals)]
            if fin.size and float(np.min(fin)) < margin:
                fit_g = fit_contact_keyframe(
                    ctx,
                    kin_api,
                    side,
                    eid,
                    pose_i,
                    kf,
                    clear_m=margin,
                    digit_clear_m=sp['digit_clear_m'],
                    floor_z_m=sp['floor_z_m'],
                    gap_sigma_m=_GUARD_GAP_SIGMA_M,
                    prior_scale=_GUARD_PRIOR_SCALE,
                    max_iters=7,
                )
                deltas_chk.append(fit_g['ctrl'][aids] - kf['ctrl'][aids])
            else:
                deltas_chk.append(np.zeros(len(aids), dtype=np.float64))
            times_chk.append(ts)

        if times_chk and any(bool(np.any(np.abs(d) > 1e-7)) for d in deltas_chk):
            d_arr = np.asarray(deltas_chk, dtype=np.float64)
            t_arr = np.asarray(times_chk, dtype=np.float64)
            u_add = np.stack([np.interp(t_ref, t_arr, d_arr[:, c]) for c in range(len(aids))], axis=1)
            u_add *= _quintic_ramp((t_ref - after_t) / _GUARD_RAMP_S)[:, None]
            u_add = _blur_1d(u_add, max(1.0, stride * 0.5))
            a_col = _clip_ctrl_columns_f4_safe(a_mat[:, aids] + u_add, sp['lo_bounds'], sp['hi_bounds'])
            a_mat[:, aids] = a_col
            modified = True

    if not modified:
        return cand_obj
    dense['actuator_target'] = a_mat
    return cand_obj.with_dense(dense)


def compile_contact_spans(
    ctx: Any,
    kin_api: Any,
    cand: Any = None,
    spans: Sequence[Mapping[str, Any]] | None = None,
    *,
    overrides: Mapping[int, Mapping[str, Any]] | None = None,
    force_scales: float | Sequence[float] = 1.0,
    safety_factor: float = _DEFAULT_SAFETY_FACTOR,
    min_carry_force_n: float = _DEFAULT_MIN_CARRY_FORCE_N,
    contact_force_n: float = _DEFAULT_CONTACT_FORCE_N,
    inertial_accel_cap_g: float = _DEFAULT_INERTIAL_ACCEL_CAP_G,
    balance_ratio: float = _DEFAULT_BALANCE_RATIO,
    gravity_comp: float = _DEFAULT_GRAVITY_COMP,
    wrench_reg: float = _DEFAULT_WRENCH_REG,
    wrist_feedforward: bool = True,
    max_wrist_ff_m: float = _DEFAULT_MAX_WRIST_FF_M,
    max_wrist_ff_rad: float = _DEFAULT_MAX_WRIST_FF_RAD,
    entry_s: float = _DEFAULT_ENTRY_S,
    exit_s: float = _DEFAULT_EXIT_S,
    entry_lift_m: float = 0.0,
    exit_lift_m: float = 0.0,
    clear_m: float = _DEFAULT_CLEAR_M,
    digit_clear_m: float | None = _DEFAULT_DIGIT_CLEAR_M,
    local_sigma_m: float | None = _DEFAULT_LOCAL_SIGMA_M,
    floor_z_m: float | None = 0.0,
    lead_s: float = _DEFAULT_LEAD_S,
    smooth_s: float = _DEFAULT_SMOOTH_S,
    follow_excursion: float = 0.0,
    restore_idle: float = 0.0,
    guard_after_release: bool = False,
    guard_margin_m: float = _DEFAULT_GUARD_MARGIN_M,
    transition_knots: int = _DEFAULT_TRANSITION_KNOTS,
    max_iters: int = _DEFAULT_MAX_ITERS,
    return_report: bool = False,
) -> Candidate | list[Candidate] | dict[str, Any]:
    """Compile all active contract spans into balanced, clearance-projected ``Candidate``(s) in one call.

    - ``cand=None`` uses ``ctx.base()``; ``spans=None`` runs ``discover_contact_spans``.
    - ``force_scales`` accepts a scalar float (returns one ``Candidate``) or a 1D sequence such as
      ``(0.8, 1.0, 1.5)`` (shares all keyframe/excursion/transition IK across scales and returns
      ``list[Candidate]`` ready for parallel ``ctx.eval_native(cands)``).
    - ``return_report=True`` returns ``{'candidates', 'candidate' (when scalar), 'spans', 'balance_reports'}``.
    - Strictly read-only on ``ctx.data`` with zero hidden ``mj_step`` rollouts.
    """
    sf_val = _require_finite_float_not_bool('safety_factor', safety_factor, min_val=0.0, strict_min=True)
    min_cf = _require_finite_float_not_bool('min_carry_force_n', min_carry_force_n, min_val=0.0)
    pas_cf = _require_finite_float_not_bool('contact_force_n', contact_force_n, min_val=0.0)
    cap_g = _require_finite_float_not_bool('inertial_accel_cap_g', inertial_accel_cap_g, min_val=0.0)
    bal_def = _require_finite_float_not_bool('balance_ratio', balance_ratio, min_val=0.0, max_val=1.0)
    grav_def = _require_finite_float_not_bool('gravity_comp', gravity_comp, min_val=0.0)
    w_reg = _require_finite_float_not_bool('wrench_reg', wrench_reg, min_val=0.0)
    do_wff = _require_bool('wrist_feedforward', wrist_feedforward)
    max_dp = _require_finite_float_not_bool('max_wrist_ff_m', max_wrist_ff_m, min_val=0.0)
    max_dr = _require_finite_float_not_bool('max_wrist_ff_rad', max_wrist_ff_rad, min_val=0.0)
    ent_def = _require_finite_float_not_bool('entry_s', entry_s, min_val=0.0)
    ext_def = _require_finite_float_not_bool('exit_s', exit_s, min_val=0.0)
    elift_def = _require_finite_float_not_bool('entry_lift_m', entry_lift_m)
    xlift_def = _require_finite_float_not_bool('exit_lift_m', exit_lift_m)
    clr_def = _require_finite_float_not_bool('clear_m', clear_m, min_val=0.0)
    dclr_def = None if digit_clear_m is None else _require_finite_float_not_bool('digit_clear_m', digit_clear_m, min_val=0.0)
    lsig_def = None if local_sigma_m is None else _require_finite_float_not_bool('local_sigma_m', local_sigma_m, min_val=0.0, strict_min=True)
    flz_def = None if floor_z_m is None else _require_finite_float_not_bool('floor_z_m', floor_z_m)
    lead_def = _require_finite_float_not_bool('lead_s', lead_s, min_val=0.0)
    sm_def = _require_finite_float_not_bool('smooth_s', smooth_s, min_val=0.0)
    foll_def = _require_finite_float_not_bool('follow_excursion', follow_excursion, min_val=0.0, max_val=1.0)
    rest_def = _require_finite_float_not_bool('restore_idle', restore_idle, min_val=0.0, max_val=1.0)
    grd_def = _require_bool('guard_after_release', guard_after_release)
    gmrg_def = _require_finite_float_not_bool('guard_margin_m', guard_margin_m, min_val=0.0)
    n_tknots = _require_int_not_bool('transition_knots', transition_knots, min_val=2)
    n_iters = _require_int_not_bool('max_iters', max_iters, min_val=1)
    want_report = _require_bool('return_report', return_report)

    is_batch_scales = isinstance(force_scales, (list, tuple, np.ndarray))
    scales_arr = _require_float_sequence('force_scales', force_scales)
    if bool(np.any(scales_arr < 0.0)):
        raise ValueError(f'force_scales must be >= 0.0, got {scales_arr.tolist()}')
    scales_list = [float(x) for x in scales_arr.tolist()]

    base_cand = ctx.base() if cand is None else cand
    cand_obj, dense_ro = _extract_cand_and_dense(base_cand)
    t_ref = np.asarray(dense_ro['reference_time_s'][:-1], dtype=np.float64)
    t_act = np.asarray(dense_ro['actual_time_s'][:-1], dtype=np.float64)
    if t_ref.size < 3:
        raise ValueError('Candidate horizon must have at least 3 control steps')
    t_lo, t_hi = float(t_ref[0]), float(t_ref[-1])
    dt_act = float(np.median(np.diff(t_act))) if t_act.size > 1 else float(get_static_meta_fast(ctx).get('dt_s') or 0.01)
    if not (math.isfinite(dt_act) and dt_act > 0.0):
        raise ValueError('Candidate actual_time_s must strictly advance')

    if spans is None:
        span_list = discover_contact_spans(
            ctx,
            kin_api,
            cand_obj,
            safety_factor=sf_val,
            min_carry_force_n=min_cf,
            contact_force_n=pas_cf,
            inertial_accel_cap_g=cap_g,
        )
    else:
        if isinstance(spans, (str, bytes, Mapping)) or not isinstance(spans, Sequence):
            raise TypeError(f'spans must be a sequence of span dicts or None, got {type(spans).__name__}')
        span_list = []
        for si, sp_raw in enumerate(spans):
            if not isinstance(sp_raw, Mapping):
                raise TypeError(f'spans[{si}] must be a mapping, got {type(sp_raw).__name__}')
            span_list.append(dict(sp_raw))

    if not span_list:
        raise ValueError(
            "compile_contact_spans found no active contact spans in phase_contract "
            "(pass explicit spans or inspect ctx.meta['phase_contract'])"
        )

    ov_map = _validate_overrides(overrides, len(span_list))
    model = ctx.model
    nu = int(model.nu)
    hand_order = [str(h) for h in (dense_ro.get('hand_order') or ())]
    hand_slots = {s: i for i, s in enumerate(hand_order)}
    up_vec = _unit_up_vector(model)
    g_vec = np.asarray(model.opt.gravity, dtype=np.float64).reshape(3)
    g_mag = float(np.linalg.norm(g_vec))

    # 1. Validate spans/overrides, resolve per-span timing & pads, and fit contact keyframes ONCE
    compiled: list[dict[str, Any]] = []
    for idx, sp_in in enumerate(span_list):
        ov = ov_map.get(idx, {})
        if 'skip' in ov:
            if _require_bool(f'overrides[{idx}].skip', ov['skip']):
                continue

        if 'entity_id' not in sp_in or not isinstance(sp_in['entity_id'], str) or not sp_in['entity_id'].strip():
            raise ValueError(f'spans[{idx}].entity_id must be a non-empty string')
        if 'side' not in sp_in or not isinstance(sp_in['side'], str) or not sp_in['side'].strip():
            raise ValueError(f'spans[{idx}].side must be a non-empty string')
        eid = sp_in['entity_id'].strip()
        side = sp_in['side'].strip()
        if side not in hand_slots:
            raise ValueError(f'Span {idx} references unknown hand side {side!r}; available: {hand_order}')

        carry = _require_bool(f'spans[{idx}].carry', sp_in['carry']) if 'carry' in sp_in else True

        if 't_span_s' not in sp_in:
            raise ValueError(f'spans[{idx}] missing required t_span_s=(start_s, end_s)')
        ts_arr = _require_float_sequence(f'spans[{idx}].t_span_s', sp_in['t_span_s'])
        if ts_arr.size != 2 or float(ts_arr[1]) <= float(ts_arr[0]):
            raise ValueError(f'spans[{idx}].t_span_s must be finite (t0, t1) with t1 > t0, got {sp_in["t_span_s"]!r}')
        a = max(t_lo, min(t_hi, float(ts_arr[0])))
        b = max(t_lo, min(t_hi, float(ts_arr[1])))

        raw_act = sp_in.get('active_span_s')
        if raw_act is None:
            l_s, h_s = a, b
        else:
            act_arr = _require_float_sequence(f'spans[{idx}].active_span_s', raw_act)
            if act_arr.size != 2 or float(act_arr[1]) < float(act_arr[0]):
                raise ValueError(f'spans[{idx}].active_span_s must be finite (l, h) with h >= l, got {raw_act!r}')
            l_s = max(a, min(b, float(act_arr[0])))
            h_s = max(l_s, min(b, float(act_arr[1])))

        if 'start_s' in ov:
            start_s = _require_finite_float_not_bool(f'overrides[{idx}].start_s', ov['start_s'], min_val=t_lo, max_val=t_hi)
        elif carry:
            if a <= t_lo + _WINDOW_EDGE_EPS_S:
                start_s = t_lo
            else:
                start_s = a + _CARRY_PRE_CONTACT_FRAC * (l_s - a) if (l_s - a) > _MIN_TRANSITION_DUR_S else a
        else:
            start_s = t_lo if a <= t_lo + _WINDOW_EDGE_EPS_S else a

        if 'end_s' in ov:
            end_s = _require_finite_float_not_bool(f'overrides[{idx}].end_s', ov['end_s'], min_val=t_lo, max_val=t_hi)
        elif carry:
            if b >= t_hi - _WINDOW_EDGE_EPS_S:
                end_s = t_hi
            else:
                end_s = h_s + _CARRY_POST_CONTACT_FRAC * (b - h_s) if (b - h_s) > _MIN_TRANSITION_DUR_S else b
        else:
            end_s = t_hi if b >= t_hi - _WINDOW_EDGE_EPS_S else b

        if end_s <= start_s + max(dt_act, 1e-3):
            raise ValueError(f'Span {idx} ({eid}/{side}) has non-positive effective duration [{start_s:.4f}, {end_s:.4f}]')

        l_seed, h_seed = _effective_active_interval(l_s, h_s, start_s, end_s)
        if 'seed_t_s' in ov:
            seed_t = _require_finite_float_not_bool(f'overrides[{idx}].seed_t_s', ov['seed_t_s'], min_val=t_lo, max_val=t_hi)
        elif sp_in.get('seed_t_s') is not None:
            seed_t_raw = _require_finite_float_not_bool(f'spans[{idx}].seed_t_s', sp_in['seed_t_s'])
            if ('start_s' in ov or 'end_s' in ov) and not (start_s - 1e-6 <= seed_t_raw <= end_s + 1e-6):
                seed_t = _default_seed_time_s(start_s, end_s, l_seed, h_seed, t_lo, t_hi, carry=carry)
            else:
                seed_t = float(np.clip(seed_t_raw, t_lo, t_hi))
        else:
            seed_t = _default_seed_time_s(start_s, end_s, l_seed, h_seed, t_lo, t_hi, carry=carry)

        root_bid, root_jnt, chain_gids, aids, _jids = _resolve_hand_kinematics(model, kin_api.chains, side, None)
        chain_gid_set = set(chain_gids.tolist())
        raw_pads = ov.get('pads', sp_in.get('pads') or ())
        if isinstance(raw_pads, (str, bytes)) or not isinstance(raw_pads, Sequence) or not raw_pads:
            raise ValueError(f'Span {idx} ({eid}/{side}) has empty pads; pass overrides[{idx}]["pads"]')
        pads: list[int] = []
        for p_item in raw_pads:
            gid = _resolve_hand_contact_geom_id(model, kin_api.chains, side, p_item, chain_gid_set, label=f'span[{idx}].pads')
            if gid not in pads:
                pads.append(gid)

        sp_ent = _require_finite_float_not_bool(f'overrides[{idx}].entry_s', ov['entry_s'], min_val=0.0) if 'entry_s' in ov else ent_def
        sp_ext = _require_finite_float_not_bool(f'overrides[{idx}].exit_s', ov['exit_s'], min_val=0.0) if 'exit_s' in ov else ext_def
        sp_elift = _require_finite_float_not_bool(f'overrides[{idx}].entry_lift_m', ov['entry_lift_m']) if 'entry_lift_m' in ov else elift_def
        sp_xlift = _require_finite_float_not_bool(f'overrides[{idx}].exit_lift_m', ov['exit_lift_m']) if 'exit_lift_m' in ov else xlift_def
        sp_clr = _require_finite_float_not_bool(f'overrides[{idx}].clear_m', ov['clear_m'], min_val=0.0) if 'clear_m' in ov else clr_def
        sp_dclr = (
            (None if ov['digit_clear_m'] is None else _require_finite_float_not_bool(f'overrides[{idx}].digit_clear_m', ov['digit_clear_m'], min_val=0.0))
            if 'digit_clear_m' in ov else dclr_def
        )
        sp_flz = (
            (None if ov['floor_z_m'] is None else _require_finite_float_not_bool(f'overrides[{idx}].floor_z_m', ov['floor_z_m']))
            if 'floor_z_m' in ov else flz_def
        )
        sp_bal = (
            _require_finite_float_not_bool(f'overrides[{idx}].balance_ratio', ov['balance_ratio'], min_val=0.0, max_val=1.0)
            if 'balance_ratio' in ov else (bal_def if carry else 0.0)
        )
        sp_grav = (
            _require_finite_float_not_bool(f'overrides[{idx}].gravity_comp', ov['gravity_comp'], min_val=0.0)
            if 'gravity_comp' in ov else (grav_def if carry else 0.0)
        )
        sp_lead = _require_finite_float_not_bool(f'overrides[{idx}].lead_s', ov['lead_s'], min_val=0.0) if 'lead_s' in ov else lead_def
        sp_sm = _require_finite_float_not_bool(f'overrides[{idx}].smooth_s', ov['smooth_s'], min_val=0.0) if 'smooth_s' in ov else sm_def
        sp_foll = _require_finite_float_not_bool(f'overrides[{idx}].follow_excursion', ov['follow_excursion'], min_val=0.0, max_val=1.0) if 'follow_excursion' in ov else foll_def
        sp_pin_exc = (
            None
            if ov.get('pin_excursion') is None
            else _require_finite_float_not_bool(f'overrides[{idx}].pin_excursion', ov['pin_excursion'], min_val=0.0)
        )
        sp_rest = _require_finite_float_not_bool(f'overrides[{idx}].restore_idle', ov['restore_idle'], min_val=0.0, max_val=1.0) if 'restore_idle' in ov else rest_def
        sp_grd = _require_bool(f'overrides[{idx}].guard_after_release', ov['guard_after_release']) if 'guard_after_release' in ov else grd_def
        sp_gmrg = _require_finite_float_not_bool(f'overrides[{idx}].guard_margin_m', ov['guard_margin_m'], min_val=0.0) if 'guard_margin_m' in ov else gmrg_def

        offset_w = np.zeros(3, dtype=np.float64)
        if 'offset_world_m' in ov:
            ow = _as_float_array(f'overrides[{idx}].offset_world_m', ov['offset_world_m']).reshape(-1)
            if ow.size != 3 or not bool(np.isfinite(ow).all()):
                raise ValueError(f'overrides[{idx}].offset_world_m must be finite 3D xyz in meters')
            offset_w = ow.copy()

        tr = kin_api.object_reference_track(eid)
        tr_t = np.asarray(tr['times_s'], dtype=np.float64).reshape(-1)
        tr_p = np.asarray(tr['pos_world_m'], dtype=np.float64)
        tr_q = np.asarray(tr['quat_wxyz'], dtype=np.float64)
        body_id = int(tr['body_id'])
        mass_kg = float(model.body_mass[body_id])

        base_pose = _sample_pose7(tr_t, tr_p, tr_q, start_s)
        seed_pose = _sample_pose7(tr_t, tr_p, tr_q, seed_t)
        seed_kf = sample_hand_keyframe(cand_obj, side, seed_t)
        prior_kf = transport_hand_keyframe(seed_kf, seed_pose, base_pose, nu=nu)
        prior_kf['pos_m'] = prior_kf['pos_m'] + offset_w

        fit_clear = min(sp_clr, 0.0008 if carry else 0.0025) if sp_clr > 0.0 else 0.0
        fit_kf = fit_contact_keyframe(
            ctx,
            kin_api,
            side,
            eid,
            base_pose,
            prior_kf,
            gaps={int(pg): _CONTACT_FIT_GAP_M for pg in pads},
            clear_m=fit_clear,
            digit_clear_m=sp_dclr,
            floor_z_m=sp_flz,
            gap_sigma_m=_FIT_GAP_SIGMA_M,
            local_sigma_m=lsig_def,
            prior_scale=_FIT_PRIOR_SCALE,
            max_iters=n_iters,
        )

        # Base force per pad (strictly validated override, validated span estimate, or live Newton + Coulomb)
        if 'normal_force_n' in ov:
            nf_ov = ov['normal_force_n']
            if isinstance(nf_ov, Mapping):
                nf_map: dict[int, float] = {}
                for rk, rv in nf_ov.items():
                    gid = _resolve_hand_contact_geom_id(model, kin_api.chains, side, rk, chain_gid_set, label=f'overrides[{idx}].normal_force_n')
                    nf_map[gid] = _require_finite_float_not_bool(f'overrides[{idx}].normal_force_n[{rk!r}]', rv, min_val=0.0)
                base_pad_forces = [nf_map.get(pg, min_cf if carry else pas_cf) for pg in pads]
            else:
                nf_sc = _require_finite_float_not_bool(f'overrides[{idx}].normal_force_n', nf_ov, min_val=0.0)
                base_pad_forces = [nf_sc] * len(pads)
        elif 'est_normal_force_n' in sp_in and sp_in['est_normal_force_n'] is not None:
            est_f = _require_finite_float_not_bool(f'spans[{idx}].est_normal_force_n', sp_in['est_normal_force_n'], min_val=0.0)
            base_pad_forces = [est_f] * len(pads)
        elif carry:
            if 'friction_mu' in sp_in and sp_in['friction_mu'] is not None:
                mu_live = _require_finite_float_not_bool(f'spans[{idx}].friction_mu', sp_in['friction_mu'], min_val=0.0, strict_min=True)
            else:
                g_mu = kin_api.hand_gaps(side, fit_kf['pos_m'], fit_kf['quat_wxyz'], fit_kf['ctrl'], eid, base_pose, pads)
                hit_map = {int(pg): int(og) for pg, og in zip(pads, np.asarray(g_mu['obj_geom'][0]).reshape(-1).tolist())}
                mu_live = _resolve_live_friction_mu(model, pads, hit_map)
            acc_val = (
                _require_finite_float_not_bool(f'spans[{idx}].accel_p90_m_s2', sp_in['accel_p90_m_s2'], min_val=0.0)
                if sp_in.get('accel_p90_m_s2') is not None
                else 0.0
            )
            base_f_val = _estimate_carry_normal_force(
                mass_kg=mass_kg,
                gravity_mag=g_mag,
                accel_p90_m_s2=acc_val,
                friction_mu=mu_live,
                total_pads=len(pads),
                safety_factor=sf_val,
                min_carry_force_n=min_cf,
                inertial_accel_cap_g=cap_g,
            )
            base_pad_forces = [base_f_val] * len(pads)
        else:
            base_pad_forces = [pas_cf] * len(pads)

        hand_meta = _resolve_hand_meta_entry(ctx, side)
        lo_b, hi_b = _resolve_hand_bounds_for_aids(model, hand_meta, aids)
        wrist_aids = _resolve_wrist_site_actuators_local(model, root_bid, hand_meta)
        wrist_stiff = (
            _compute_wrist_stiffness_world(model, root_bid, root_jnt, wrist_aids, fit_kf['pos_m'], fit_kf['quat_wxyz'])
            if (do_wff and len(wrist_aids) == 6)
            else None
        )

        compiled.append({
            'orig_idx': idx,
            'entity_id': eid,
            'body_id': body_id,
            'mass_kg': mass_kg,
            'side': side,
            'hand_slot': hand_slots[side],
            'root_body_id': root_bid,
            'root_jnt_id': root_jnt,
            'aids': aids,
            'lo_bounds': lo_b,
            'hi_bounds': hi_b,
            'wrist_aids': wrist_aids,
            'wrist_stiff': wrist_stiff,
            'carry': carry,
            'a': a,
            'b': b,
            'l_s': l_s,
            'h_s': h_s,
            'start_s': start_s,
            'end_s': end_s,
            'eff_end_s': end_s,
            'seed_t_s': seed_t,
            'pads': pads,
            'base_pad_forces': base_pad_forces,
            'base_pose': base_pose,
            'fit_kf': fit_kf,
            'tr_t': tr_t,
            'tr_p': tr_p,
            'tr_q': tr_q,
            'entry_s': sp_ent,
            'exit_s': sp_ext,
            'eff_entry_s': min(sp_ent, max(0.0, (start_s - t_lo) / _TRANSITION_TAIL_RATIO)),
            'eff_exit_s': min(sp_ext, max(0.0, (t_hi - end_s) / _TRANSITION_TAIL_RATIO)),
            'entry_lift_m': sp_elift,
            'exit_lift_m': sp_xlift,
            'clear_m': sp_clr,
            'digit_clear_m': sp_dclr,
            'floor_z_m': sp_flz,
            'balance_ratio': sp_bal,
            'gravity_comp': sp_grav,
            'lead_s': sp_lead,
            'smooth_s': sp_sm,
            'follow_excursion': sp_foll,
            'pin_excursion': sp_pin_exc,
            'restore_idle': sp_rest,
            'guard_after_release': sp_grd,
            'guard_margin_m': sp_gmrg,
        })

    if not compiled:
        raise ValueError('All spans were skipped via overrides; nothing to compile')

    # 2. Same-hand consecutive & overlapping span boundary protection + SSOT effective active interval (l_eff, h_eff)
    by_side: dict[str, list[dict[str, Any]]] = {}
    for sp in compiled:
        by_side.setdefault(sp['side'], []).append(sp)
    for side_spans in by_side.values():
        side_spans.sort(key=lambda d: (d['start_s'], d['end_s']))
        for k_i in range(len(side_spans) - 1):
            prev_sp = side_spans[k_i]
            next_sp = side_spans[k_i + 1]
            gap = next_sp['start_s'] - prev_sp['end_s']
            if gap > 0.0:
                cap = _ADJACENT_GAP_TRANSITION_FRAC * gap
                prev_sp['eff_exit_s'] = min(prev_sp['eff_exit_s'], cap)
                next_sp['eff_entry_s'] = min(next_sp['eff_entry_s'], cap)
            else:
                prev_sp['eff_exit_s'] = 0.0
                next_sp['eff_entry_s'] = 0.0
                prev_sp['eff_end_s'] = min(prev_sp['eff_end_s'], next_sp['start_s'])
                if prev_sp['eff_end_s'] <= prev_sp['start_s'] + max(dt_act, 1e-3):
                    raise ValueError(
                        f"Overlapping spans {prev_sp['orig_idx']} and {next_sp['orig_idx']} on side {prev_sp['side']!r} "
                        f"leave non-positive duration [{prev_sp['start_s']:.4f}, {prev_sp['eff_end_s']:.4f}]"
                    )

    # Compute SSOT effective active interval [l_eff, h_eff] inside [start_s, eff_end_s] and smooth object track
    n_sm_track = _TRACK_SMOOTH_S / dt_act
    for sp in compiled:
        sp['l_eff'], sp['h_eff'] = _effective_active_interval(sp['l_s'], sp['h_s'], sp['start_s'], sp['eff_end_s'])
        x_p_full, x_q_full = _interp_pose_track(sp['tr_t'], sp['tr_p'], sp['tr_q'], t_ref)
        if sp['carry']:
            move_dur = max(0.06, sp['l_eff'] - sp['start_s'] + 0.01)
            move_w = _quintic_ramp((t_ref - sp['start_s']) / move_dur)
            x_p_full = sp['base_pose'][:3][None, :] + (x_p_full - sp['base_pose'][:3][None, :]) * move_w[:, None]
            x_q_full = _slerp_arrays_wxyz(np.tile(sp['base_pose'][3:7], (len(t_ref), 1)), x_q_full, move_w)
        sp['x_pos'] = _blur_1d(x_p_full, n_sm_track)
        sp['x_rot'] = _quat_wxyz_to_rot(_blur_quat_wxyz(x_q_full, n_sm_track))

    # 3. Group co-carrying bimanual partners with strict disjoint-side guarantee & validate coupled overrides
    partner_groups = _build_disjoint_side_partner_groups(compiled)
    group_by_orig_idx: dict[int, list[dict[str, Any]]] = {}
    for grp_members in partner_groups:
        if len(grp_members) > 1:
            bals = [sp['balance_ratio'] for sp in grp_members]
            gravs = [sp['gravity_comp'] for sp in grp_members]
            idxs = [sp['orig_idx'] for sp in grp_members]
            if max(bals) - min(bals) > 1e-9:
                raise ValueError(
                    f"Co-carrying bimanual spans {idxs} on {grp_members[0]['entity_id']!r} have conflicting "
                    f"balance_ratio {bals}; pass matching balance_ratio overrides for all partners or set top-level balance_ratio"
                )
            if max(gravs) - min(gravs) > 1e-9:
                raise ValueError(
                    f"Co-carrying bimanual spans {idxs} on {grp_members[0]['entity_id']!r} have conflicting "
                    f"gravity_comp {gravs}; pass matching gravity_comp overrides for all partners or set top-level gravity_comp"
                )
        for sp in grp_members:
            group_by_orig_idx[sp['orig_idx']] = grp_members

    # 4. Precompute shared geometry IK ONCE per span (excursion + entry/exit clearance transitions + ramps)
    base_p_all = np.asarray(dense_ro['wrist_position_world_m'], dtype=np.float64)
    base_q_all = quat_normalize_wxyz(np.asarray(dense_ro['wrist_quaternion_wxyz'], dtype=np.float64))
    base_a_all = np.asarray(dense_ro['actuator_target'], dtype=np.float64)

    for sp in compiled:
        h_slot = sp['hand_slot']
        aids = sp['aids']
        fit_kf = sp['fit_kf']
        base_pose = sp['base_pose']
        eff_end = sp['eff_end_s']
        w_rel = sp['x_rot'] * _quat_wxyz_to_rot(base_pose[3:7]).inv()

        goal_0 = sp['x_pos'] + w_rel.apply(fit_kf['pos_m'] - base_pose[:3])
        q_0 = _rot_to_quat_wxyz(w_rel * _quat_wxyz_to_rot(fit_kf['quat_wxyz']))
        ctrl_0 = np.tile(fit_kf['ctrl'][aids], (len(t_ref), 1))

        if sp['follow_excursion'] > 0.0 and sp['carry']:
            exc_res = _build_excursion_delta_knots(
                ctx,
                kin_api,
                cand_obj,
                sp['side'],
                sp['entity_id'],
                base_pose,
                fit_kf,
                sp['pads'],
                aids,
                t_ref,
                t_lo,
                t_hi,
                sp['x_pos'],
                sp['x_rot'],
                base_p_all[:, h_slot],
                sp['l_eff'],
                sp['h_eff'],
                sp['start_s'],
                eff_end,
                dt_act,
                sp['follow_excursion'],
                sp['pin_excursion'],
                sp['digit_clear_m'],
                lsig_def,
            )
            if exc_res is not None:
                exc_dp, exc_dq, exc_da, _ = exc_res
                goal_0 = goal_0 + exc_dp
                q_0 = _rot_to_quat_wxyz(Rotation.from_rotvec(exc_dq) * _quat_wxyz_to_rot(q_0))
                ctrl_0 = ctrl_0 + exc_da

        idle_cols: list[int] = []
        if sp['restore_idle'] > 0.0:
            pad_set = set(sp['pads'])
            unused_aids = {
                int(a)
                for ch in kin_api.chains
                if str(ch.get('side')) == sp['side'] and not pad_set.intersection(int(g) for g in (ch.get('geom_ids') or ()))
                for a in (ch.get('actuator_ids') or ())
            }
            aids_list = aids.tolist()
            idle_cols = [aids_list.index(a) for a in unused_aids if a in aids_list]
        if idle_cols:
            r_in_idle = _quintic_ramp((t_ref - sp['start_s']) / _IDLE_RESTORE_EDGE_RAMP_S) if sp['start_s'] > t_lo + _WINDOW_EDGE_EPS_S else np.ones_like(t_ref)
            r_out_idle = _quintic_ramp((eff_end - t_ref) / _IDLE_RESTORE_EDGE_RAMP_S) if eff_end < t_hi - _WINDOW_EDGE_EPS_S else np.ones_like(t_ref)
            mix_r = sp['restore_idle'] * r_in_idle * r_out_idle
            base_idle_sm = _blur_1d(base_a_all[:, aids[idle_cols]], _IDLE_RESTORE_SMOOTH_S / dt_act)
            ctrl_0[:, idle_cols] = ctrl_0[:, idle_cols] + mix_r[:, None] * (base_idle_sm - ctrl_0[:, idle_cols])

        has_entry_trans = sp['eff_entry_s'] > _MIN_TRANSITION_DUR_S and sp['start_s'] > t_lo + _WINDOW_EDGE_EPS_S
        has_exit_trans = sp['eff_exit_s'] > _MIN_TRANSITION_DUR_S and eff_end < t_hi - _WINDOW_EDGE_EPS_S
        transitions: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for active_t, sign, dur, bound_t, lift_m in (
            (has_entry_trans, -1.0, sp['eff_entry_s'], sp['start_s'], sp['entry_lift_m']),
            (has_exit_trans, 1.0, sp['eff_exit_s'], eff_end, sp['exit_lift_m']),
        ):
            if not active_t:
                continue
            transitions.append(
                _build_transition_offsets(
                    ctx,
                    kin_api,
                    sp['side'],
                    sp['entity_id'],
                    t_ref,
                    sp['x_pos'],
                    sp['x_rot'],
                    goal_0,
                    q_0,
                    ctrl_0,
                    base_p_all[:, h_slot],
                    base_q_all[:, h_slot],
                    base_a_all,
                    aids,
                    up_vec,
                    sign=sign,
                    duration_s=dur,
                    bound_t=bound_t,
                    lift_m=lift_m,
                    clear_m=sp['clear_m'],
                    digit_clear_m=sp['digit_clear_m'],
                    floor_z_m=sp['floor_z_m'],
                    transition_knots=n_tknots,
                    max_iters=n_iters,
                )
            )

        sp['w_rel'] = w_rel
        sp['goal_0'] = goal_0
        sp['q_0'] = q_0
        sp['ctrl_0'] = ctrl_0
        sp['has_entry_trans'] = has_entry_trans
        sp['has_exit_trans'] = has_exit_trans
        sp['transitions'] = transitions

        l_eff = sp['l_eff']
        h_eff = sp['h_eff']
        if sp['carry']:
            ramp_in = min(0.11, max(0.035, 0.55 * max(0.0, l_eff - sp['start_s'])))
            ramp_out = min(0.12, max(0.04, 0.48 * max(0.0, eff_end - h_eff)))
        else:
            dur_s = max(0.04, eff_end - sp['start_s'])
            ramp_in = min(0.055, 0.30 * dur_s)
            ramp_out = min(0.055, 0.30 * dur_s)
        alpha = _quintic_ramp((t_ref - sp['start_s']) / ramp_in) * (
            _quintic_ramp((eff_end - t_ref) / ramp_out) if eff_end < t_hi - _WINDOW_EDGE_EPS_S else 1.0
        )
        grav_env = (
            _quintic_ramp((t_ref - (l_eff - _GRAV_RAMP_S)) / _GRAV_RAMP_S)
            * (_quintic_ramp(((h_eff + _GRAV_RELEASE_TAIL_S) - t_ref) / _GRAV_RAMP_S) if h_eff < t_hi - _WINDOW_EDGE_EPS_S else 1.0)
            if (sp['carry'] and sp['gravity_comp'] > 0.0)
            else np.zeros_like(alpha)
        )
        sp['alpha'] = alpha
        sp['grav_env'] = grav_env
        sp['weight'] = grav_env * sp['gravity_comp']

    # 5. Precompute SE(3)-covariant 3-axis gravity basis ONCE (both coupled-group AND solo for staggered bimanual blending!)
    for grp_members in partner_groups:
        lead_sp = grp_members[0]
        if not lead_sp['carry'] or lead_sp['gravity_comp'] <= 0.0 or g_mag < 1e-8:
            for sp in grp_members:
                sp['grav_basis_grp'] = None
                sp['grav_basis_solo'] = None
            continue
        grp_bases = _compute_gravity_basis_for_members(ctx, kin_api, grp_members, w_reg)
        for sp in grp_members:
            sp['grav_basis_grp'] = grp_bases[sp['orig_idx']]
            if len(grp_members) > 1:
                sp['grav_basis_solo'] = _compute_gravity_basis_for_members(ctx, kin_api, [sp], w_reg)[sp['orig_idx']]
            else:
                sp['grav_basis_solo'] = sp['grav_basis_grp']

    # 6. Materialize one Candidate per force_scale sharing all fitted keyframes & transitions
    out_cands: list[Candidate] = []
    balance_reports_by_scale: list[dict[str, Any]] = []

    for scale in scales_list:
        dense = _copy_mutable_dense(dense_ro)
        p_out = np.asarray(dense['wrist_position_world_m'], dtype=np.float64).copy()
        q_out = quat_normalize_wxyz(np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64)).copy()
        a_out = np.asarray(dense['actuator_target'], dtype=np.float64).copy()
        scale_bal_reports: list[dict[str, Any]] = []

        span_sol_grp: dict[int, dict[str, Any]] = {}
        span_sol_solo: dict[int, dict[str, Any]] = {}
        for grp_members in partner_groups:
            sols_g, rep_g = _solve_internal_force_for_members(
                ctx, kin_api, grp_members, scale, w_reg=w_reg, do_wff=do_wff, max_dp=max_dp, max_dr=max_dr
            )
            scale_bal_reports.append(rep_g)
            span_sol_grp.update(sols_g)
            if len(grp_members) > 1:
                for sp in grp_members:
                    sols_s, _ = _solve_internal_force_for_members(
                        ctx, kin_api, [sp], scale, w_reg=w_reg, do_wff=do_wff, max_dp=max_dp, max_dr=max_dr
                    )
                    span_sol_solo.update(sols_s)
            else:
                span_sol_solo.update(sols_g)

        for sp in sorted(compiled, key=lambda d: (d['side'], d['start_s'])):
            h_slot = sp['hand_slot']
            aids = sp['aids']
            w_rel = sp['w_rel']
            alpha = sp['alpha']
            weight = sp['weight']
            eff_end = sp['eff_end_s']
            sol_g = span_sol_grp[sp['orig_idx']]
            sol_s = span_sol_solo[sp['orig_idx']]

            # Separate contact presence (coop_int_w) vs gravity-load participation (coop_grav_w) so a partner
            # in pre-contact (alpha=1, grav_env=0) shares internal contact force without halving solo gravity!
            grp_members = group_by_orig_idx[sp['orig_idx']]
            if len(grp_members) > 1:
                coop_int_w = np.ones((len(t_ref),), dtype=np.float64)
                coop_grav_w = np.ones((len(t_ref),), dtype=np.float64)
                for other in grp_members:
                    if other['orig_idx'] != sp['orig_idx']:
                        coop_int_w = coop_int_w * other['alpha']
                        coop_grav_w = coop_grav_w * (other['alpha'] * other['grav_env'])
            else:
                coop_int_w = np.ones((len(t_ref),), dtype=np.float64)
                coop_grav_w = np.ones((len(t_ref),), dtype=np.float64)
            solo_int_w = 1.0 - coop_int_w
            solo_grav_w = 1.0 - coop_grav_w

            goal = sp['goal_0'].copy()
            q = sp['q_0'].copy()
            ctrl = sp['ctrl_0'].copy()

            # 1) Continuous solo <-> bimanual internal contact force + exact SE(3)-covariant gravity load
            du_int_t = solo_int_w[:, None] * sol_s['du_int'][None, :] + coop_int_w[:, None] * sol_g['du_int'][None, :]
            dp_int_t = solo_int_w[:, None] * w_rel.apply(sol_s['dp_int']) + coop_int_w[:, None] * w_rel.apply(sol_g['dp_int'])
            dr_int_t = solo_int_w[:, None] * w_rel.apply(sol_s['dr_int']) + coop_int_w[:, None] * w_rel.apply(sol_g['dr_int'])

            du_tot = alpha[:, None] * du_int_t
            dp_w_tot = alpha[:, None] * dp_int_t
            dr_w_tot = alpha[:, None] * dr_int_t

            if sp['grav_basis_grp'] is not None:
                w_amp = (weight * alpha)[:, None]
                mg_tile = np.tile(-sp['mass_kg'] * g_vec, (len(t_ref), 1))

                bg = sp['grav_basis_grp']
                w_grp = sp['x_rot'] * _quat_wxyz_to_rot(bg['grp_pose'][3:7]).inv()
                v_grp = w_grp.inv().apply(mg_tile)
                du_g_grp = v_grp @ bg['du_basis']

                bs = sp['grav_basis_solo']
                if len(grp_members) > 1 and bs is not None:
                    w_solo = sp['x_rot'] * _quat_wxyz_to_rot(bs['grp_pose'][3:7]).inv()
                    v_solo = w_solo.inv().apply(mg_tile)
                    du_g_solo = v_solo @ bs['du_basis']
                    du_tot = du_tot + w_amp * (solo_grav_w[:, None] * du_g_solo + coop_grav_w[:, None] * du_g_grp)
                    if bg['dp_basis'] is not None and bs['dp_basis'] is not None:
                        dp_g_sp = solo_grav_w[:, None] * (v_solo @ bs['dp_basis']) + coop_grav_w[:, None] * (v_grp @ bg['dp_basis'])
                        dr_g_sp = solo_grav_w[:, None] * (v_solo @ bs['dr_basis']) + coop_grav_w[:, None] * (v_grp @ bg['dr_basis'])
                        dp_w_tot = dp_w_tot + w_amp * w_rel.apply(dp_g_sp)
                        dr_w_tot = dr_w_tot + w_amp * w_rel.apply(dr_g_sp)
                else:
                    du_tot = du_tot + w_amp * du_g_grp
                    if bg['dp_basis'] is not None and bg['dr_basis'] is not None:
                        dp_w_tot = dp_w_tot + w_amp * w_rel.apply(v_grp @ bg['dp_basis'])
                        dr_w_tot = dr_w_tot + w_amp * w_rel.apply(v_grp @ bg['dr_basis'])

            # Enforce per-actuator forcerange ceiling on delta_ctrl to prevent control windup
            f_lim = np.asarray(model.actuator_forcelimited[aids], dtype=bool)
            if bool(f_lim.any()):
                kp_a = np.asarray(model.actuator_gainprm[aids, 0], dtype=np.float64)
                f_lo = np.asarray(model.actuator_forcerange[aids, 0], dtype=np.float64)
                f_hi = np.asarray(model.actuator_forcerange[aids, 1], dtype=np.float64)
                for c_i in range(len(aids)):
                    if bool(f_lim[c_i]) and kp_a[c_i] > 1e-12:
                        du_tot[:, c_i] = np.clip(du_tot[:, c_i] * kp_a[c_i], f_lo[c_i], f_hi[c_i]) / kp_a[c_i]

            if do_wff:
                dp_norms = np.linalg.norm(dp_w_tot, axis=1)
                over_p = dp_norms > max_dp
                if bool(over_p.any()):
                    dp_w_tot[over_p] *= (max_dp / dp_norms[over_p])[:, None]
                dr_norms = np.linalg.norm(dr_w_tot, axis=1)
                over_r = dr_norms > max_dr
                if bool(over_r.any()):
                    dr_w_tot[over_r] *= (max_dr / dr_norms[over_r])[:, None]
                goal = goal + dp_w_tot
                if bool(np.any(np.abs(dr_w_tot) > 1e-12)):
                    q = _rot_to_quat_wxyz(Rotation.from_rotvec(dr_w_tot) * _quat_wxyz_to_rot(q))

            ctrl = ctrl + du_tot

            # 2) Apply precomputed clearance-projected entry/exit transitions
            for blend, pd_t, qd_t, ad_t in sp['transitions']:
                goal = goal + (base_p_all[:, h_slot] - goal) * blend[:, None] + pd_t
                ctrl = ctrl + (base_a_all[:, aids] - ctrl) * blend[:, None] + ad_t
                q_mix = _slerp_arrays_wxyz(q, base_q_all[:, h_slot], blend)
                q = _rot_to_quat_wxyz(Rotation.from_rotvec(qd_t) * _quat_wxyz_to_rot(q_mix))

            # 3) Command smoothing (delta-preserving on moving base) & interior-enveloped kinematic velocity lead
            has_entry_trans = sp['has_entry_trans']
            has_exit_trans = sp['has_exit_trans']
            w_lo = max(t_lo, (sp['start_s'] - _TRANSITION_TAIL_RATIO * sp['eff_entry_s']) if has_entry_trans else sp['start_s'])
            w_hi = min(t_hi, (eff_end + _TRANSITION_TAIL_RATIO * sp['eff_exit_s']) if has_exit_trans else eff_end)
            win_dur = max(dt_act, w_hi - w_lo)
            span_dur_s = max(0.04, eff_end - sp['start_s'])

            sig_steps = sp['smooth_s'] / dt_act if sp['smooth_s'] > 0.0 else 0.0
            if sig_steps > 0.0:
                goal = base_p_all[:, h_slot] + _blur_1d(goal - base_p_all[:, h_slot], sig_steps)
                q = _blur_quat_wxyz(q, sig_steps)
                ctrl = base_a_all[:, aids] + _blur_1d(ctrl - base_a_all[:, aids], sig_steps)

            if sp['lead_s'] > 0.0 and len(t_ref) >= 3:
                # Always fade velocity lead in from w_lo (including when w_lo == t_lo) so t=0 never jumps off qpos_0!
                lead_in = max(sp['start_s'] - w_lo, min(_BOUNDARY_TAPER_MAX_S, 0.25 * win_dur), dt_act)
                lead_env = _quintic_ramp((t_ref - w_lo) / lead_in)
                if w_hi < t_hi - 1e-4:
                    lead_out = max(w_hi - eff_end, min(_BOUNDARY_TAPER_MAX_S, 0.25 * win_dur), dt_act)
                    lead_env = lead_env * _quintic_ramp((w_hi - t_ref) / lead_out)
                lead_steps = sp['lead_s'] / dt_act
                goal = goal + (np.gradient(goal, axis=0) * lead_steps) * lead_env[:, None]
                q_next = np.vstack((q[1:], q[-1:]))
                dq_step = (_quat_wxyz_to_rot(q_next) * _quat_wxyz_to_rot(q).inv()).as_rotvec()
                dq_step[-1] = 0.0
                q = _rot_to_quat_wxyz(
                    Rotation.from_rotvec(dq_step * (_ROT_LEAD_RATIO * lead_steps) * lead_env[:, None]) * _quat_wxyz_to_rot(q)
                )

            # 4) C^2 boundary taper onto base at [w_lo, w_hi] guarantees ZERO step jump on moving base tracks,
            #    ZERO t=0 jump when entry_s hits t_lo, and ZERO teleport across truncated overlapping same-hand spans!
            edge_w = np.ones((len(t_ref),), dtype=np.float64)
            if w_lo <= t_lo + _WINDOW_EDGE_EPS_S:
                ease_dur = min(_START_EASE_MAX_S, 0.25 * max(span_dur_s, win_dur))
                edge_w = edge_w * _quintic_ramp((t_ref - t_lo) / max(ease_dur, dt_act))
            else:
                taper_in = min(_BOUNDARY_TAPER_MAX_S if has_entry_trans else _EDGE_EASE_MAX_S, 0.25 * win_dur)
                edge_w = edge_w * _quintic_ramp((t_ref - w_lo) / max(taper_in, dt_act))
            if w_hi < t_hi - 1e-4:
                taper_out = min(_BOUNDARY_TAPER_MAX_S if has_exit_trans else _EDGE_EASE_MAX_S, 0.25 * win_dur)
                edge_w = edge_w * _quintic_ramp((w_hi - t_ref) / max(taper_out, dt_act))

            if bool(np.any(edge_w < 1.0 - 1e-12)):
                goal = base_p_all[:, h_slot] + edge_w[:, None] * (goal - base_p_all[:, h_slot])
                q = _slerp_arrays_wxyz(base_q_all[:, h_slot], q, edge_w)
                ctrl = base_a_all[:, aids] + edge_w[:, None] * (ctrl - base_a_all[:, aids])

            # 5) Write back inside span's strictly bounded window with float32-safe hardware clamping
            mask = (t_ref >= w_lo - 1e-6) & (t_ref <= w_hi + 1e-6)
            if bool(np.any(mask)):
                p_out[mask, h_slot] = goal[mask]
                q_out[mask, h_slot] = quat_hemisphere_align(quat_normalize_wxyz(q[mask]))
                a_out[np.ix_(mask, aids)] = _clip_ctrl_columns_f4_safe(ctrl[mask], sp['lo_bounds'], sp['hi_bounds'])

        dense['wrist_position_world_m'] = p_out
        dense['wrist_quaternion_wxyz'] = q_out
        dense['actuator_target'] = a_out
        rec = {
            'op': 'compile_contact_spans',
            'force_scale': round(scale, 6),
            'n_spans': len(compiled),
            'spans': [
                {
                    'span_idx': sp['orig_idx'],
                    'entity_id': sp['entity_id'],
                    'side': sp['side'],
                    'carry': sp['carry'],
                    't_span_s': [round(sp['start_s'], 4), round(sp['eff_end_s'], 4)],
                    'pads': list(sp['pads']),
                }
                for sp in compiled
            ],
        }
        cand_built = cand_obj.with_dense(dense, edit_record=rec)
        if any(sp['guard_after_release'] for sp in compiled):
            cand_built = _apply_post_release_clearance_guard(ctx, kin_api, cand_built, compiled)
        out_cands.append(cand_built)
        balance_reports_by_scale.append({'force_scale': scale, 'groups': scale_bal_reports})

    if want_report:
        span_summary = [
            {
                'span_idx': sp['orig_idx'],
                'entity_id': sp['entity_id'],
                'side': sp['side'],
                'carry': sp['carry'],
                'start_s': round(sp['start_s'], 4),
                'end_s': round(sp['eff_end_s'], 4),
                'seed_t_s': round(sp['seed_t_s'], 4),
                'eff_entry_s': round(sp['eff_entry_s'], 4),
                'eff_exit_s': round(sp['eff_exit_s'], 4),
                'pads': list(sp['pads']),
                'base_pad_forces_n': [round(f, 3) for f in sp['base_pad_forces']],
                'fit_converged': bool(sp['fit_kf'].get('converged', False)),
                'fit_wrist_delta_mm': sp['fit_kf'].get('wrist_delta_mm'),
                'fit_wrist_delta_deg': sp['fit_kf'].get('wrist_delta_deg'),
                'wrist_ff_enabled': sp['wrist_stiff'] is not None,
            }
            for sp in compiled
        ]
        rep: dict[str, Any] = {
            'candidates': out_cands,
            'force_scales': scales_list,
            'spans': span_summary,
            'balance_reports': balance_reports_by_scale,
        }
        if not is_batch_scales:
            rep['candidate'] = out_cands[0]
        return rep

    return out_cands if is_batch_scales else out_cands[0]


__all__ = [
    'balance_contact_forces',
    'compile_contact_spans',
    'discover_contact_spans',
]
