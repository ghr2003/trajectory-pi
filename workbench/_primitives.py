"""PyRUA-Dex-inspired ergonomic white-box primitives and structured Outcome wrappers.

Design principles (strictly embodiment-agnostic, zero hardware verbs, zero hidden search):
  1. Every primitive completes a cohesive physical or trajectory operation in one call
     with 4-5 intuitive arguments and sane physical defaults.
  2. Every call returns a structured Outcome (`PrimitiveOutcome` / `EditOutcome`) with
     `__bool__`, `.brief()`, and a crisp 1-line diagnostic summary (`str(out)`).
  3. `EditOutcome` transparently delegates Candidate editing methods and auto-unwraps
     inside `eval_native` / `ctx.kin` so agents can inspect, chain, or batch-evaluate
     with zero boilerplate or TypeError friction.
  4. Force preload uses exact virtual work (`tau = J^T (-F_n * n_obj)`) mapped through
     real `model.actuator_gainprm` and bounded by physical `actuator_forcerange` and
     `actuator_ctrlrange`, reporting exact saturation and achievable force estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .candidate import (
    UNMEASURED,
    Candidate,
    RolloutResult,
    _as_iterable,
    _copy_mutable_dense,
    _validate_edit_args,
    _window_ramp_weights,
    freeze_readonly,
    unfreeze_for_json,
)
from ._kin_comotion import (
    _build_actuator_qpos_map,
    _clip_f4_safe_1d,
    _interp_pose_track,
)
from .kinematics_math import (
    mat3_to_quat_wxyz,
    quat_hemisphere_align,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    quat_slerp_wxyz,
    quat_wxyz_to_mat3,
    rotvec_to_quat_wxyz,
)

# Public physical/diagnostic reporting constants (never hard physical gates):
# - CONTACT_GAP_REPORT_MM = 0.5 mm: strictly inside hardware POS_TOL_M = 0.8 mm (hardware/arm_hand_kinematics.py).
CONTACT_GAP_REPORT_MM: float = 0.5


def _require_finite_float(val: Any, name: str) -> float:
    """Validate scalar numeric input, explicitly rejecting bool / np.bool_ and non-finite values."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise TypeError(f'{name} must be a finite real number (not bool), got {type(val).__name__}')
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f'{name} must be finite, got {val!r}')
    return out


def _require_finite_array(val: Any, name: str) -> np.ndarray:
    """Convert to float64 ndarray while explicitly rejecting bool scalars, bool sequences, or bool arrays."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f'{name} must be numeric (not bool), got {type(val).__name__}')
    if isinstance(val, (list, tuple)):
        for elem in val:
            if isinstance(elem, (bool, np.bool_)):
                raise TypeError(f'{name} contains bool element; numeric floats required')
    arr_raw = np.asarray(val)
    if arr_raw.dtype == np.bool_ or (arr_raw.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in arr_raw.flat)):
        raise TypeError(f'{name} must be numeric (not bool dtype)')
    arr = np.asarray(arr_raw, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f'{name} must be finite, got {val!r}')
    return arr


def _position_servo_params(model: mujoco.MjModel | None, aid: int) -> tuple[bool, float, float, float, float]:
    """Return (is_position_servo, kp, b0, b1, gear) directly from compiled MuJoCo actuator parameters.

    A valid stateless MuJoCo affine position servo satisfies:
      - actuator_dyntype == mjDYN_NONE (no internal activation state)
      - actuator_gaintype == mjGAIN_FIXED with gainprm[0] = kp > 0
      - actuator_biastype == mjBIAS_AFFINE with biasprm[1] = b1 < 0
      - non-zero scalar transmission gear = actuator_gear[aid, 0]
    Equilibrium actuator force (qvel=0): f_act = kp * ctrl + b0 + b1 * (gear * q), joint torque = gear * f_act.
    """
    if model is None or not (0 <= aid < int(model.nu)):
        return False, 0.0, 0.0, 0.0, 0.0
    dtype = int(model.actuator_dyntype[aid])
    gtype = int(model.actuator_gaintype[aid])
    btype = int(model.actuator_biastype[aid])
    if (
        dtype != int(mujoco.mjtDyn.mjDYN_NONE)
        or gtype != int(mujoco.mjtGain.mjGAIN_FIXED)
        or btype != int(mujoco.mjtBias.mjBIAS_AFFINE)
    ):
        return False, 0.0, 0.0, 0.0, 0.0
    kp = float(model.actuator_gainprm[aid, 0])
    b0 = float(model.actuator_biasprm[aid, 0])
    b1 = float(model.actuator_biasprm[aid, 1])
    gear = float(model.actuator_gear[aid, 0])
    if not (math.isfinite(kp) and math.isfinite(b0) and math.isfinite(b1) and math.isfinite(gear)):
        return False, 0.0, 0.0, 0.0, 0.0
    if kp <= 1e-9 or b1 >= -1e-9 or abs(gear) <= 1e-9:
        return False, kp, b0, b1, gear
    return True, kp, b0, b1, gear


def unwrap_candidate(obj: Any) -> Any:
    """Unwrap ``EditOutcome`` (or pass through ``Candidate`` / ``RolloutResult`` / ``Mapping``)."""
    if isinstance(obj, EditOutcome):
        return obj.cand
    return obj


@dataclass(frozen=True)
class PrimitiveOutcome:
    """Decision-grade structured outcome for read-only workbench primitives."""

    ok: bool
    reason: str
    data: Mapping[str, Any]
    summary_line: str = ''

    def __bool__(self) -> bool:
        return bool(self.ok)

    def brief(self) -> dict[str, Any]:
        return {
            'ok': bool(self.ok),
            'reason': str(self.reason),
            'data': unfreeze_for_json(self.data),
        }

    def __str__(self) -> str:
        return self.summary_line or f"[{self.reason}] ok={self.ok}"

    def __repr__(self) -> str:
        return self.__str__()


@dataclass(frozen=True)
class EditOutcome:
    """Decision-grade outcome wrapping an immutable ``Candidate`` with transparent chaining."""

    ok: bool
    reason: str
    cand: Candidate
    data: Mapping[str, Any]
    summary_line: str = ''

    def __bool__(self) -> bool:
        return bool(self.ok)

    def brief(self) -> dict[str, Any]:
        return {
            'ok': bool(self.ok),
            'reason': str(self.reason),
            'data': unfreeze_for_json(self.data),
        }

    # Seamless Candidate delegation so callers can chain edits or inspect dense commands directly.
    @property
    def dense_commands(self) -> Mapping[str, Any]:
        return self.cand.dense_commands

    @property
    def window_s(self) -> tuple[float, float]:
        return self.cand.window_s

    @property
    def edits(self) -> tuple[dict[str, Any], ...]:
        return self.cand.edits

    def as_dense(self, *, provenance: Mapping[str, Any] | None = None) -> Candidate:
        return self.cand.as_dense(provenance=provenance)

    def edit_window(
        self,
        t_range: Sequence[float] | None = None,
        ramp_s: float = 0.05,
        wrist_delta: Mapping[str, Any] | None = None,
        joint_delta: Mapping[str, Any] | None = None,
    ) -> 'EditOutcome':
        return self.cand.edit_window(
            t_range=t_range,
            ramp_s=ramp_s,
            wrist_delta=wrist_delta,
            joint_delta=joint_delta,
        )

    def blend_window(
        self,
        other: Any,
        t_range: Sequence[float] | None = None,
        alpha: float = 1.0,
        ramp_s: float = 0.05,
        scope: Any = 'all',
    ) -> 'EditOutcome':
        return self.cand.blend_window(
            other,
            t_range=t_range,
            alpha=alpha,
            ramp_s=ramp_s,
            scope=scope,
        )

    def __str__(self) -> str:
        return self.summary_line or f"[edit] ok={self.ok} reason={self.reason}"

    def __repr__(self) -> str:
        return self.__str__()


def _actuator_hardware_bounds(model: mujoco.MjModel | None, nu: int) -> tuple[np.ndarray, np.ndarray]:
    """Return physical per-actuator [lo, hi] control bounds (respecting actuator_gear for non-unit servos)."""
    lo = np.full((nu,), -math.inf, dtype=np.float64)
    hi = np.full((nu,), math.inf, dtype=np.float64)
    if model is None:
        return lo, hi
    n_act = min(nu, int(model.nu))
    for aid in range(n_act):
        if bool(model.actuator_ctrllimited[aid]):
            c_lo, c_hi = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
            if math.isfinite(c_lo):
                lo[aid] = max(lo[aid], c_lo)
            if math.isfinite(c_hi):
                hi[aid] = min(hi[aid], c_hi)
        is_pos, kp, b0, b1, gear = _position_servo_params(model, aid)
        if (
            is_pos
            and abs(gear - 1.0) <= 1e-6
            and abs(b0) <= 1e-6
            and abs(b1 + kp) <= 1e-6
            and int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT)
        ):
            jid = int(model.actuator_trnid[aid, 0])
            if 0 <= jid < int(model.njnt) and bool(model.jnt_limited[jid]):
                j_lo, j_hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
                if math.isfinite(j_lo):
                    lo[aid] = max(lo[aid], j_lo)
                if math.isfinite(j_hi):
                    hi[aid] = min(hi[aid], j_hi)
    return lo, hi


def _resolve_target_actuators(
    cand: Candidate,
    target: Any,
    dense: Mapping[str, Any],
) -> tuple[list[int], list[str]]:
    """Resolve chain IDs, side names, actuator/joint names, or indices to actuator slots."""
    hook = getattr(cand, '_runtime_hook', None)
    ctx = getattr(hook, '_ctx', None) if hook is not None else None
    ctrl = dense.get('actuator_target')
    nu = int(ctrl.shape[1]) if isinstance(ctrl, np.ndarray) and ctrl.ndim == 2 else 0
    act_names = list(_as_iterable(dense.get('actuator_names')))
    if not act_names and ctx is not None:
        act_names = [
            str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f'act_{i}')
            for i in range(min(nu, int(ctx.model.nu)))
        ]

    def _label(aid: int) -> str:
        return str(act_names[aid]) if aid < len(act_names) else f'act_{aid}'

    if isinstance(target, str) and ctx is not None:
        tok = target.strip()
        tl = tok.lower()
        chains = getattr(ctx.kin, 'chains', ())
        # Exact chain_id match
        for ch in chains:
            if str(ch.get('chain_id', '')).lower() == tl:
                aids = [int(a) for a in ch.get('actuator_ids', ()) if 0 <= int(a) < nu]
                if not aids:
                    raise ValueError(f'Chain {target!r} has no valid actuators')
                return aids, [_label(a) for a in aids]
        # Exact side match (or root_body_name prefix fallback) -> all actuators on that side
        side_aids: list[int] = []
        for ch in chains:
            ch_s = str(ch.get('side', '')).lower()
            ch_rb = str(ch.get('root_body_name', '')).lower()
            if ch_s == tl or ch_rb.startswith(f'{tl}_'):
                for a in ch.get('actuator_ids', ()):
                    ai = int(a)
                    if 0 <= ai < nu and ai not in side_aids:
                        side_aids.append(ai)
        if side_aids:
            return side_aids, [_label(a) for a in side_aids]

    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        aids_all: list[int] = []
        lbls_all: list[str] = []
        for item in target:
            sub_ids, sub_lbls = _resolve_target_actuators(cand, item, dense)
            for sid, slbl in zip(sub_ids, sub_lbls):
                if sid not in aids_all:
                    aids_all.append(sid)
                    lbls_all.append(slbl)
        return aids_all, lbls_all

    return cand._resolve_actuator_indices_fallback(target, dense)


def _parse_wrist_delta_spec(spec: Any) -> tuple[np.ndarray | None, np.ndarray | None, str, str, np.ndarray | None]:
    """Parse shorthand or dict wrist delta into (pos3, rotvec3, frame, frame_source, pivot3)."""
    if isinstance(spec, Mapping):
        pos = None if spec.get('pos') is None else _require_finite_array(spec['pos'], 'wrist_delta.pos').reshape(3)
        rot = None if spec.get('rotvec') is None else _require_finite_array(spec['rotvec'], 'wrist_delta.rotvec').reshape(3)
        piv = None if spec.get('pivot') is None else _require_finite_array(spec['pivot'], 'wrist_delta.pivot').reshape(3)
        frame = str(spec.get('frame') or 'world')
        fsrc = str(spec.get('frame_source') or 'ref')
        return pos, rot, frame, fsrc, piv

    arr = _require_finite_array(spec, 'wrist_delta').reshape(-1)
    if arr.size == 3:
        return arr.copy(), None, 'world', 'ref', None
    if arr.size == 6:
        return arr[:3].copy(), arr[3:6].copy(), 'world', 'ref', None
    raise ValueError(f'wrist_delta shorthand must have length 3 or 6 (or dict), got shape {arr.shape}')


def edit_candidate_window(
    cand: Candidate,
    t_range: Sequence[float] | None = None,
    ramp_s: float = 0.05,
    wrist_delta: Mapping[str, Any] | None = None,
    joint_delta: Mapping[str, Any] | None = None,
) -> EditOutcome:
    """Apply simultaneous smooth-ramped wrist and/or chain-joint deltas over ``t_range``."""
    cand = unwrap_candidate(cand)
    r_s_in = _require_finite_float(ramp_s, 'ramp_s')
    if t_range is not None:
        tr_seq = list(t_range)
        if len(tr_seq) != 2:
            raise ValueError(f't_range must be (t0, t1), got {t_range!r}')
        t_range = (_require_finite_float(tr_seq[0], 't_range[0]'), _require_finite_float(tr_seq[1], 't_range[1]'))
    _, r_s, tr = _validate_edit_args('ref', r_s_in, t_range, cand.window_s)
    dense = _copy_mutable_dense(cand.dense_commands)
    times_s = cand._command_times(dense)
    w = _window_ramp_weights(times_s, tr, r_s)

    pos = dense.get('wrist_position_world_m')
    quat = dense.get('wrist_quaternion_wxyz')
    ctrl = dense.get('actuator_target')
    hook = getattr(cand, '_runtime_hook', None)
    model = getattr(hook, 'model', None) if hook is not None else None

    if wrist_delta is None and joint_delta is None:
        data = {
            't_range_s': [round(tr[0], 4), round(tr[1], 4)],
            'ramp_s': round(r_s, 4),
            'wrists': {},
            'joints': {},
            'clipped_actuators': [],
        }
        summary = f"[edit_window] ok=True reason=noop t=[{tr[0]:.3f},{tr[1]:.3f}]s"
        return EditOutcome(ok=True, reason='noop', cand=cand, data=freeze_readonly(data), summary_line=summary)

    edited_wrists: dict[str, dict[str, Any]] = {}
    if wrist_delta is not None:
        if not isinstance(wrist_delta, Mapping):
            raise TypeError(f'wrist_delta must be a mapping {{side: delta}}, got {type(wrist_delta).__name__}')
        if not isinstance(pos, np.ndarray) or pos.ndim != 3 or not isinstance(quat, np.ndarray) or quat.ndim != 3:
            raise ValueError('Candidate dense_commands missing 3D wrist arrays')
        for side_key, spec in wrist_delta.items():
            dpos, drot, frame, fsrc, piv = _parse_wrist_delta_spec(spec)
            fs_valid, _, _ = _validate_edit_args(fsrc, r_s, tr, cand.window_s)
            slot = cand._resolve_mocap_slot(str(side_key), dense)
            origins, rots = cand._resolve_frame(frame, fs_valid, times_s)
            if drot is not None and float(np.linalg.norm(drot)) > 0.0:
                rv_w = np.einsum('tij,j->ti', rots, drot) * w[:, None]
                dq = rotvec_to_quat_wxyz(rv_w)
                quat[:, slot, :] = quat_hemisphere_align(quat_mul_wxyz(dq, quat[:, slot, :]))
                if piv is not None:
                    piv_w = origins + np.einsum('tij,j->ti', rots, piv)
                    pos[:, slot, :] = piv_w + np.einsum('tij,tj->ti', quat_wxyz_to_mat3(dq), pos[:, slot, :] - piv_w)
            if dpos is not None and float(np.linalg.norm(dpos)) > 0.0:
                pos[:, slot, :] += w[:, None] * np.einsum('tij,j->ti', rots, dpos)
            edited_wrists[str(side_key)] = {
                'pos_m': [round(float(x), 5) for x in dpos] if dpos is not None else None,
                'rotvec_rad': [round(float(x), 5) for x in drot] if drot is not None else None,
                'frame': frame,
            }

    clipped_actuators: list[str] = []
    edited_joints: dict[str, int] = {}
    if joint_delta is not None:
        if not isinstance(joint_delta, Mapping):
            raise TypeError(f'joint_delta must be a mapping {{target: delta_rad}}, got {type(joint_delta).__name__}')
        if not isinstance(ctrl, np.ndarray) or ctrl.ndim != 2:
            raise ValueError('Candidate dense_commands missing 2D actuator_target')
        nu = int(ctrl.shape[1])
        lo_all, hi_all = _actuator_hardware_bounds(model, nu)
        touched_aids: list[tuple[int, str]] = []
        for target_key, raw_delta in joint_delta.items():
            aids, lbls = _resolve_target_actuators(cand, target_key, dense)
            arr = _require_finite_array(raw_delta, f'joint_delta[{target_key!r}]')
            vec = np.full((len(aids),), float(arr), dtype=np.float64) if arr.ndim == 0 else arr.reshape(-1)
            if len(vec) != len(aids):
                raise ValueError(f'joint_delta[{target_key!r}] must be finite scalar or length {len(aids)}')
            ctrl[:, aids] = ctrl[:, aids] + w[:, None] * vec[None, :]
            edited_joints[str(target_key)] = len(aids)
            for aid, lbl in zip(aids, lbls):
                touched_aids.append((aid, lbl))
        for aid, lbl in dict(touched_aids).items():
            before = ctrl[:, aid].copy()
            clipped = _clip_f4_safe_1d(before, float(lo_all[aid]), float(hi_all[aid]))
            if float(np.max(np.abs(clipped - before))) > 1e-6:
                clipped_actuators.append(lbl)
            ctrl[:, aid] = clipped

    if isinstance(pos, np.ndarray):
        dense['wrist_position_world_m'] = np.asarray(pos, dtype=np.float64).astype('<f4')
    if isinstance(quat, np.ndarray):
        dense['wrist_quaternion_wxyz'] = np.asarray(quat, dtype=np.float64).astype('<f4')
    if isinstance(ctrl, np.ndarray):
        dense['actuator_target'] = np.asarray(ctrl, dtype=np.float64).astype('<f4')

    rec = {
        'op': 'edit_window',
        't_range': [round(tr[0], 6), round(tr[1], 6)],
        'ramp_s': round(r_s, 6),
        'wrists': list(edited_wrists.keys()),
        'joints': dict(edited_joints),
    }
    new_cand = cand.with_dense(dense, edit_record=rec)
    reason = 'edited_clipped_at_bounds' if clipped_actuators else 'edited'
    data = {
        't_range_s': [round(tr[0], 4), round(tr[1], 4)],
        'ramp_s': round(r_s, 4),
        'wrists': edited_wrists,
        'joints': edited_joints,
        'clipped_actuators': clipped_actuators,
    }
    summary = (
        f"[edit_window] ok=True reason={reason} t=[{tr[0]:.3f},{tr[1]:.3f}]s "
        f"wrists={list(edited_wrists.keys())} joints={list(edited_joints.keys())}"
        + (f" clipped={len(clipped_actuators)}" if clipped_actuators else '')
    )
    cand._emit_log(summary)
    return EditOutcome(ok=True, reason=reason, cand=new_cand, data=freeze_readonly(data), summary_line=summary)


def _resolve_blend_source_dense(
    cand: Candidate,
    other: Any,
    target_times: np.ndarray,
    dense_self: Mapping[str, Any],
    *,
    req_wrist_slots: Sequence[int],
    req_act_slots: Sequence[int],
    hand_order: Sequence[str],
) -> dict[str, np.ndarray]:
    """Resolve blend source onto ``target_times`` by side name & actuator slot; fail-closed on missing video tracks."""
    other = unwrap_candidate(other)
    if isinstance(other, RolloutResult):
        other = other.as_candidate()
    n_steps = len(target_times)
    pos_self = np.asarray(dense_self['wrist_position_world_m'], dtype=np.float64)
    quat_self = np.asarray(dense_self['wrist_quaternion_wxyz'], dtype=np.float64)
    ctrl_self = np.asarray(dense_self['actuator_target'], dtype=np.float64)
    n_hands = int(pos_self.shape[1])
    nu = int(ctrl_self.shape[1])

    if isinstance(other, Candidate):
        d2 = other.dense_commands
        t2 = other._command_times(d2)
        p2 = np.asarray(d2['wrist_position_world_m'], dtype=np.float64)
        q2 = np.asarray(d2['wrist_quaternion_wxyz'], dtype=np.float64)
        u2 = np.asarray(d2['actuator_target'], dtype=np.float64)
        if p2.shape[1] != n_hands or u2.shape[1] != nu:
            raise ValueError(
                f'blend_window source shape mismatch: hands ({p2.shape[1]} vs {n_hands}), actuators ({u2.shape[1]} vs {nu})'
            )
        if len(t2) == n_steps and float(np.max(np.abs(t2 - target_times))) <= 1e-9:
            return {'pos': p2.copy(), 'quat': q2.copy(), 'ctrl': u2.copy()}
        p_al = np.zeros((n_steps, n_hands, 3), dtype=np.float64)
        q_al = np.zeros((n_steps, n_hands, 4), dtype=np.float64)
        for hi in range(n_hands):
            p_al[:, hi, :], q_al[:, hi, :] = _interp_pose_track(t2, p2[:, hi, :], q2[:, hi, :], target_times)
        clamped_t = np.clip(target_times, t2[0], t2[-1])
        u_al = np.zeros((n_steps, nu), dtype=np.float64)
        for ai in range(nu):
            u_al[:, ai] = np.interp(clamped_t, t2, u2[:, ai])
        return {'pos': p_al, 'quat': q_al, 'ctrl': u_al}

    if not isinstance(other, str):
        raise TypeError(f'Unsupported blend_window source {type(other).__name__}')

    tok = other.strip().lower()
    hook = getattr(cand, '_runtime_hook', None)
    ctx = getattr(hook, '_ctx', None) if hook is not None else None
    if ctx is None:
        raise ValueError(f'Blending with named source {other!r} requires a bound WorkbenchContext')
    if tok == 'base':
        return _resolve_blend_source_dense(
            cand, ctx.base(), target_times, dense_self,
            req_wrist_slots=req_wrist_slots, req_act_slots=req_act_slots, hand_order=hand_order,
        )
    if tok != 'video':
        raise ValueError(f"Unsupported blend_window source string {other!r}; expected 'base' or 'video'")

    # Start from self so unrequested slots remain untouched; populate strictly by side name & actuator_id.
    p_al = pos_self.copy()
    q_al = quat_self.copy()
    u_al = ctrl_self.copy()
    avail_wrists: set[int] = set()
    avail_acts: set[int] = set()

    # 1) SSOT primary source: ctx._video_ref_tracks (populated by workbench/telemetry.py with exact actuator_ids)
    eff_model = getattr(ctx, 'model', None)

    def _q_to_ctrl(ai: int, q_arr: np.ndarray) -> np.ndarray | None:
        if eff_model is not None and 0 <= ai < int(eff_model.nu):
            if int(eff_model.actuator_trntype[ai]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                return None
            jid = int(eff_model.actuator_trnid[ai, 0])
            if not (0 <= jid < int(eff_model.njnt)):
                return None
            from ._kin_hand_geom import resolve_affine_position_servo_map

            try:
                smap = resolve_affine_position_servo_map(
                    eff_model,
                    np.array([int(ai)], dtype=np.int32),
                    np.array([int(jid)], dtype=np.int32),
                    'blend_video',
                )
                return (q_arr - float(smap['q_offset'][0])) / float(smap['dq_du'][0])
            except ValueError:
                return None
        return q_arr

    vtracks = getattr(ctx, '_video_ref_tracks', None)
    if isinstance(vtracks, Mapping) and vtracks:
        vtracks_ci = {str(k).strip().lower(): v for k, v in vtracks.items()}
        for hi, side_s in enumerate(hand_order):
            tr_s = vtracks.get(side_s)
            if tr_s is None:
                tr_s = vtracks_ci.get(str(side_s).strip().lower())
            if tr_s is None:
                continue
            tr_t = np.asarray(tr_s.times_s, dtype=np.float64).reshape(-1)
            if tr_t.size == 0:
                continue
            p_al[:, hi, :], q_al[:, hi, :] = _interp_pose_track(tr_t, tr_s.pos_world_m, tr_s.quat_wxyz, target_times)
            avail_wrists.add(hi)
            if getattr(tr_s, 'joints_rad', None) is not None and getattr(tr_s, 'actuator_ids', None) is not None:
                j_arr = np.asarray(tr_s.joints_rad, dtype=np.float64)
                aids_s = [int(a) for a in tr_s.actuator_ids]
                clamped_t = np.clip(target_times, tr_t[0], tr_t[-1])
                for ji, ai in enumerate(aids_s):
                    if 0 <= ai < nu and ji < j_arr.shape[1]:
                        u_conv = _q_to_ctrl(ai, np.interp(clamped_t, tr_t, j_arr[:, ji]))
                        if u_conv is not None:
                            u_al[:, ai] = u_conv
                        avail_acts.add(ai)

    # 2) Fallback: ctx._scene (strictly aligned by side name via scene.b.hands / scene.hands and actuator map scene.b.aids)
    scene = getattr(ctx, '_scene', None)
    if scene is not None and getattr(scene, 'roots_video', None) is not None and getattr(scene, 't', None) is not None:
        sc_t = np.asarray(scene.t, dtype=np.float64).reshape(-1)
        rv = np.asarray(scene.roots_video, dtype=np.float64)  # (F, H_sc, 4, 4)
        sc_b = getattr(scene, 'b', None)
        sc_side_to_slot: dict[str, int] = {}
        if sc_b is not None and isinstance(getattr(sc_b, 'hands', None), Sequence):
            for sh_i, h_ent in enumerate(sc_b.hands):
                if isinstance(h_ent, Mapping) and h_ent.get('side') is not None:
                    sc_side_to_slot[str(h_ent['side']).strip().lower()] = sh_i
        elif isinstance(getattr(scene, 'hands', None), Mapping):
            for s_k, sh_i in scene.hands.items():
                sc_side_to_slot[str(s_k).strip().lower()] = int(sh_i)

        if sc_t.size > 0 and rv.ndim == 4:
            for hi, side_s in enumerate(hand_order):
                if hi in avail_wrists:
                    continue
                sh_i = sc_side_to_slot.get(str(side_s).strip().lower())
                if sh_i is None or not (0 <= sh_i < rv.shape[1]):
                    continue
                p_sc = rv[:, sh_i, :3, 3]
                q_sc = np.stack([mat3_to_quat_wxyz(rv[fi, sh_i, :3, :3]) for fi in range(rv.shape[0])], axis=0)
                p_al[:, hi, :], q_al[:, hi, :] = _interp_pose_track(sc_t, p_sc, q_sc, target_times)
                avail_wrists.add(hi)

        qv_raw = getattr(scene, 'q_video', None)
        if qv_raw is not None and sc_t.size > 0:
            qv = np.asarray(qv_raw, dtype=np.float64).reshape(sc_t.size, -1)
            clamped_t = np.clip(target_times, sc_t[0], sc_t[-1])
            sc_aids = getattr(sc_b, 'aids', None) if sc_b is not None else None
            if sc_aids is not None and len(sc_aids) == qv.shape[1]:
                for col_i, ai_raw in enumerate(sc_aids):
                    ai = int(ai_raw)
                    if 0 <= ai < nu and ai not in avail_acts:
                        u_conv = _q_to_ctrl(ai, np.interp(clamped_t, sc_t, qv[:, col_i]))
                        if u_conv is not None:
                            u_al[:, ai] = u_conv
                        avail_acts.add(ai)
            elif sc_b is None and qv.shape[1] == nu:
                for ai in range(nu):
                    if ai not in avail_acts:
                        u_conv = _q_to_ctrl(ai, np.interp(clamped_t, sc_t, qv[:, ai]))
                        if u_conv is not None:
                            u_al[:, ai] = u_conv
                        avail_acts.add(ai)

    missing_w = [hand_order[s] for s in req_wrist_slots if s not in avail_wrists]
    missing_a = [a for a in req_act_slots if a not in avail_acts]
    if missing_w or missing_a:
        raise ValueError(
            f"Named source 'video' missing tracks for requested scope "
            f"(missing_wrists={missing_w}, missing_actuators={missing_a})"
        )
    return {'pos': p_al, 'quat': q_al, 'ctrl': u_al}


def blend_candidate_window(
    cand: Candidate,
    other: Any,
    t_range: Sequence[float] | None = None,
    alpha: float = 1.0,
    ramp_s: float = 0.05,
    scope: Any = 'all',
) -> EditOutcome:
    """Smoothly blend ``cand`` toward ``other`` (Candidate / 'base' / 'video') over ``t_range``."""
    cand = unwrap_candidate(cand)
    a = _require_finite_float(alpha, 'alpha')
    if not (0.0 <= a <= 1.0):
        raise ValueError(f'alpha must be in [0, 1], got {alpha!r}')
    r_s_in = _require_finite_float(ramp_s, 'ramp_s')
    if t_range is not None:
        tr_seq = list(t_range)
        if len(tr_seq) != 2:
            raise ValueError(f't_range must be (t0, t1), got {t_range!r}')
        t_range = (_require_finite_float(tr_seq[0], 't_range[0]'), _require_finite_float(tr_seq[1], 't_range[1]'))
    _, r_s, tr = _validate_edit_args('ref', r_s_in, t_range, cand.window_s)
    dense = _copy_mutable_dense(cand.dense_commands)
    times_s = cand._command_times(dense)
    w = a * _window_ramp_weights(times_s, tr, r_s)

    pos = np.asarray(dense['wrist_position_world_m'], dtype=np.float64)
    quat = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64)
    ctrl = np.asarray(dense['actuator_target'], dtype=np.float64)
    n_hands = pos.shape[1]
    nu = ctrl.shape[1]
    hand_order = list(_as_iterable(dense.get('hand_order')))
    if len(hand_order) != n_hands:
        hand_order = [f'hand_{i}' for i in range(n_hands)]

    wrist_slots: list[int] = []
    act_slots: list[int] = []
    if isinstance(scope, str):
        sl = scope.strip().lower()
        if sl == 'all':
            wrist_slots = list(range(n_hands))
            act_slots = list(range(nu))
        elif sl == 'wrists':
            wrist_slots = list(range(n_hands))
        elif sl == 'joints':
            act_slots = list(range(nu))
        elif sl in [h.lower() for h in hand_order]:
            hi = next(i for i, h in enumerate(hand_order) if h.lower() == sl)
            wrist_slots = [hi]
            act_slots, _ = _resolve_target_actuators(cand, sl, dense)
        else:
            act_slots, _ = _resolve_target_actuators(cand, scope, dense)
    else:
        act_slots, _ = _resolve_target_actuators(cand, scope, dense)

    src = _resolve_blend_source_dense(
        cand, other, times_s, dense,
        req_wrist_slots=wrist_slots, req_act_slots=act_slots, hand_order=hand_order,
    )

    for slot in wrist_slots:
        pos[:, slot, :] = (1.0 - w[:, None]) * pos[:, slot, :] + w[:, None] * src['pos'][:, slot, :]
        q_a = quat_normalize_wxyz(quat[:, slot, :])
        q_b = quat_normalize_wxyz(src['quat'][:, slot, :])
        dots = np.sum(q_a * q_b, axis=-1)
        q_b_aligned = np.where(dots[:, None] < 0.0, -q_b, q_b)
        quat[:, slot, :] = quat_hemisphere_align(quat_slerp_wxyz(q_a, q_b_aligned, w))

    hook = getattr(cand, '_runtime_hook', None)
    model = getattr(hook, 'model', None) if hook is not None else None
    lo_all, hi_all = _actuator_hardware_bounds(model, nu)
    for aid in act_slots:
        blended = (1.0 - w) * ctrl[:, aid] + w * src['ctrl'][:, aid]
        ctrl[:, aid] = _clip_f4_safe_1d(blended, float(lo_all[aid]), float(hi_all[aid]))

    dense['wrist_position_world_m'] = pos.astype('<f4')
    dense['wrist_quaternion_wxyz'] = quat.astype('<f4')
    dense['actuator_target'] = ctrl.astype('<f4')
    src_label = other if isinstance(other, str) else type(other).__name__
    rec = {
        'op': 'blend_window',
        'source': str(src_label),
        't_range': [round(tr[0], 6), round(tr[1], 6)],
        'alpha': round(a, 6),
        'ramp_s': round(r_s, 6),
        'scope': str(scope) if isinstance(scope, str) else list(scope),
    }
    new_cand = cand.with_dense(dense, edit_record=rec)
    data = {
        'source': str(src_label),
        't_range_s': [round(tr[0], 4), round(tr[1], 4)],
        'alpha': round(a, 4),
        'wrists_blended': [hand_order[s] for s in wrist_slots],
        'actuators_blended': len(act_slots),
    }
    summary = (
        f"[blend_window] ok=True reason=blended src={src_label} alpha={a:.2f} "
        f"t=[{tr[0]:.3f},{tr[1]:.3f}]s wrists={data['wrists_blended']} act={len(act_slots)}"
    )
    cand._emit_log(summary)
    return EditOutcome(ok=True, reason='blended', cand=new_cand, data=freeze_readonly(data), summary_line=summary)


def compute_clearance_map(
    ctx: Any,
    kin: Any,
    obj_id: Any,
    side: str | None = None,
    t: float | Sequence[float] | None = None,
    ref: Any = 'actual',
) -> PrimitiveOutcome:
    """Read-only per-chain clearance, outward normal, contact force, and joint lag snapshot."""
    from .kin_api import _resolve_body_or_geom

    ref = unwrap_candidate(ref)
    obj_bid, _ = _resolve_body_or_geom(ctx.model, obj_id, model_meta=ctx._static_meta)
    obj_name = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, obj_bid) or f'body_{obj_bid}')
    obj_geoms = {
        gid for gid in range(int(ctx.model.ngeom)) if int(ctx.model.geom_bodyid[gid]) == obj_bid
    }

    side_norm = None if side is None else str(side).strip().lower()
    chains = [
        c for c in kin.chains
        if side_norm is None
        or str(c.get('side', '')).lower() == side_norm
        or str(c.get('root_body_name', '')).lower().startswith(f'{side_norm}_')
    ]
    if not chains:
        raise ValueError(f'No active kinematic chains matched side={side!r}')

    if t is None:
        query_times: list[float | None] = [None]
    elif isinstance(t, (bool, np.bool_)):
        raise TypeError('t must be a finite float or sequence of floats (not bool)')
    elif isinstance(t, (int, float, np.number)):
        query_times = [_require_finite_float(t, 't')]
    elif isinstance(t, Sequence) and not isinstance(t, (str, bytes)):
        query_times = [_require_finite_float(x, f't[{pos_i}]') for pos_i, x in enumerate(t)]
        if not query_times:
            raise ValueError('t sequence must be non-empty')
    else:
        raise TypeError(f'Unsupported t type {type(t).__name__}')

    act_to_qadr = _build_actuator_qpos_map(ctx.model)
    wrench = np.zeros(6, dtype=np.float64)
    snapshots: list[dict[str, Any]] = []
    any_penetrating = False
    any_contact = False

    for qt in query_times:
        d_tmp = ctx._resolve_data_for_ref(ref, qt)
        mujoco.mj_forward(ctx.model, d_tmp)
        al_list = kin._surface_alignment(
            ctx.model, d_tmp, [int(c['endpoint_body_id']) for c in chains], obj_bid
        )

        # Accumulate live MuJoCo normal force per hand body against obj_geoms.
        force_by_body: dict[int, float] = {}
        for ci in range(int(d_tmp.ncon)):
            con = d_tmp.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in obj_geoms) == (g2 in obj_geoms):
                continue
            other_g = g2 if g1 in obj_geoms else g1
            other_b = int(ctx.model.geom_bodyid[other_g])
            wrench.fill(0.0)
            mujoco.mj_contactForce(ctx.model, d_tmp, ci, wrench)
            fn = max(0.0, float(wrench[0]))
            force_by_body[other_b] = force_by_body.get(other_b, 0.0) + fn

        from ._kin_contact_ik import _chain_endpoint_collision_geom

        chain_rows: list[dict[str, Any]] = []
        for ch, al in zip(chains, al_list):
            ep_gid = _chain_endpoint_collision_geom(ctx.model, ch)
            if al.get('status') != 'measured':
                chain_rows.append({
                    'chain_id': str(ch['chain_id']),
                    'side': str(ch['side']),
                    'endpoint_body': str(ch['endpoint_body_name']),
                    'endpoint_geom_id': ep_gid,
                    'status': UNMEASURED,
                })
                continue
            clr_mm = round(float(al['signed_distance_m']) * 1e3, 3)
            chain_bodies = {int(b) for b in ch.get('body_ids', (ch['endpoint_body_id'],))}
            fn_n = round(sum(force_by_body.get(b, 0.0) for b in chain_bodies), 3)

            lags_deg: list[float] = []
            from ._kin_hand_geom import resolve_affine_position_servo_map

            trn_joint = int(mujoco.mjtTrn.mjTRN_JOINT)
            for aid in ch.get('actuator_ids', ()):
                ai = int(aid)
                qadr = act_to_qadr.get(ai)
                if qadr is not None and 0 <= ai < int(ctx.model.nu) and int(ctx.model.actuator_trntype[ai]) == trn_joint:
                    jid = int(ctx.model.actuator_trnid[ai, 0])
                    if 0 <= jid < int(ctx.model.njnt):
                        try:
                            smap = resolve_affine_position_servo_map(
                                ctx.model,
                                np.array([ai], dtype=np.int32),
                                np.array([jid], dtype=np.int32),
                                'clearance_map',
                            )
                            q_eq = float(d_tmp.ctrl[ai]) * float(smap['dq_du'][0]) + float(smap['q_offset'][0])
                            lags_deg.append(abs(math.degrees(q_eq - float(d_tmp.qpos[qadr]))))
                        except ValueError:
                            # Non-position actuator (e.g. torque motor): ctrl is not in joint-angle units.
                            continue
            max_lag = round(max(lags_deg), 2) if lags_deg else UNMEASURED

            in_c = (clr_mm <= CONTACT_GAP_REPORT_MM) or (fn_n > 1e-4)
            if clr_mm < -CONTACT_GAP_REPORT_MM:
                any_penetrating = True
            if in_c:
                any_contact = True

            chain_rows.append({
                'chain_id': str(ch['chain_id']),
                'side': str(ch['side']),
                'endpoint_body': str(ch['endpoint_body_name']),
                'endpoint_geom_id': ep_gid,
                'clearance_mm': clr_mm,
                'normal_force_n': fn_n,
                'max_joint_lag_deg': max_lag,
                'in_contact': in_c,
                'point_link_world_m': al['point_link_world_m'],
                'point_obj_world_m': al['point_obj_world_m'],
                'obj_outward_normal_world': al['obj_outward_normal_world'],
            })

        snapshots.append({
            't_s': round(float(d_tmp.time), 5) if qt is None else round(float(qt), 5),
            'obj_id': str(obj_id),
            'obj_body_name': obj_name,
            'chains': chain_rows,
        })

    reason = 'penetrating' if any_penetrating else ('in_contact' if any_contact else 'separated')
    if len(snapshots) == 1:
        snap = snapshots[0]
        data: dict[str, Any] = snap
        lines = [f"[clearance_map] obj={obj_id} t={snap['t_s']:.3f}s reason={reason}"]
        for row in snap['chains']:
            g_tag = f", g={row['endpoint_geom_id']}" if row.get('endpoint_geom_id') is not None else ''
            if row.get('status') == UNMEASURED:
                lines.append(f"  {row['chain_id']} ({row['side']}{g_tag}): unmeasured")
            else:
                lines.append(
                    f"  {row['chain_id']} ({row['side']}{g_tag}): clr={row['clearance_mm']:+.2f}mm "
                    f"Fn={row['normal_force_n']:.2f}N lag={row['max_joint_lag_deg']}deg"
                )
        summary = '\n'.join(lines)
    else:
        data = {'obj_id': str(obj_id), 'obj_body_name': obj_name, 'snapshots': snapshots}
        summary = f"[clearance_map] obj={obj_id} n_times={len(snapshots)} reason={reason}"

    return PrimitiveOutcome(ok=True, reason=reason, data=freeze_readonly(data), summary_line=summary)


__all__ = [
    'CONTACT_GAP_REPORT_MM',
    'EditOutcome',
    'PrimitiveOutcome',
    'blend_candidate_window',
    'compute_clearance_map',
    'edit_candidate_window',
    'unwrap_candidate',
]
