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
    _DLS_DEFAULT_DAMPING,
    _DLS_DEFAULT_MAX_JOINT_STEP_RAD,
    _PRESS_IK_CONVERGE_TOL_M,
    _PRESS_IK_MAX_ITERS,
    _apply_kinematic_state,
    _build_actuator_qpos_map,
    _clip_f4_safe_1d,
    _interp_pose_track,
    _resolve_requested_chains,
    _unit_vec,
    resolve_object_reference_track,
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
# - IK_OK_RESIDUAL_MM = 3.0 mm: diagnostic status threshold flagging high kinematic residual in EditOutcome.ok.
CONTACT_GAP_REPORT_MM: float = 0.5
IK_OK_RESIDUAL_MM: float = 3.0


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

    def translate(self, *args: Any, **kwargs: Any) -> Candidate:
        return self.cand.translate(*args, **kwargs)

    def rotate(self, *args: Any, **kwargs: Any) -> Candidate:
        return self.cand.rotate(*args, **kwargs)

    def set_pose(self, *args: Any, **kwargs: Any) -> Candidate:
        return self.cand.set_pose(*args, **kwargs)

    def add_joints(self, *args: Any, **kwargs: Any) -> Candidate:
        return self.cand.add_joints(*args, **kwargs)

    def set_joints(self, *args: Any, **kwargs: Any) -> Candidate:
        return self.cand.set_joints(*args, **kwargs)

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


def _resolve_scalar_or_per_chain(
    chains: Sequence[Mapping[str, Any]],
    raw: float | Mapping[str, float] | Sequence[float],
    *,
    name: str,
) -> dict[str, float]:
    cids = [str(c['chain_id']) for c in chains]
    if isinstance(raw, (bool, np.bool_)):
        raise TypeError(f'{name} must be numeric (not bool), got {type(raw).__name__}')
    if isinstance(raw, (int, float, np.number)):
        v = _require_finite_float(raw, name)
        return {cid: v for cid in cids}
    if isinstance(raw, Mapping):
        out: dict[str, float] = {}
        for cid in cids:
            val = raw.get(cid, 0.0)
            out[cid] = _require_finite_float(val, f'{name}[{cid!r}]')
        return out
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        vals = [_require_finite_float(x, f'{name}[{pos_i}]') for pos_i, x in enumerate(raw)]
        if len(vals) != len(cids):
            raise ValueError(f'{name} sequence must have length {len(cids)}, got {len(vals)}')
        return {cid: v for cid, v in zip(cids, vals)}
    raise TypeError(f'Unsupported {name} type {type(raw).__name__}')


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
                        u_al[:, ai] = np.interp(clamped_t, tr_t, j_arr[:, ji])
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
                        u_al[:, ai] = np.interp(clamped_t, sc_t, qv[:, col_i])
                        avail_acts.add(ai)
            elif sc_b is None and qv.shape[1] == nu:
                for ai in range(nu):
                    if ai not in avail_acts:
                        u_al[:, ai] = np.interp(clamped_t, sc_t, qv[:, ai])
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
        al_list = kin.surface_alignment(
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

        chain_rows: list[dict[str, Any]] = []
        for ch, al in zip(chains, al_list):
            if al.get('status') != 'measured':
                chain_rows.append({
                    'chain_id': str(ch['chain_id']),
                    'side': str(ch['side']),
                    'endpoint_body': str(ch['endpoint_body_name']),
                    'status': UNMEASURED,
                })
                continue
            clr_mm = round(float(al['signed_distance_m']) * 1e3, 3)
            chain_bodies = {int(b) for b in ch.get('body_ids', (ch['endpoint_body_id'],))}
            fn_n = round(sum(force_by_body.get(b, 0.0) for b in chain_bodies), 3)

            lags_deg: list[float] = []
            for aid in ch.get('actuator_ids', ()):
                ai = int(aid)
                qadr = act_to_qadr.get(ai)
                if qadr is not None and 0 <= ai < int(ctx.model.nu):
                    lags_deg.append(abs(math.degrees(float(d_tmp.ctrl[ai]) - float(d_tmp.qpos[qadr]))))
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
            if row.get('status') == UNMEASURED:
                lines.append(f"  {row['chain_id']} ({row['side']}): unmeasured")
            else:
                lines.append(
                    f"  {row['chain_id']} ({row['side']}): clr={row['clearance_mm']:+.2f}mm "
                    f"Fn={row['normal_force_n']:.2f}N lag={row['max_joint_lag_deg']}deg"
                )
        summary = '\n'.join(lines)
    else:
        data = {'obj_id': str(obj_id), 'obj_body_name': obj_name, 'snapshots': snapshots}
        summary = f"[clearance_map] obj={obj_id} n_times={len(snapshots)} reason={reason}"

    return PrimitiveOutcome(ok=True, reason=reason, data=freeze_readonly(data), summary_line=summary)


def align_and_preload_chains(
    ctx: Any,
    kin: Any,
    cand: Candidate | RolloutResult | EditOutcome,
    obj_id: Any,
    chain_ids: Any,
    t_range: Sequence[float],
    preload_n: float | Mapping[str, float] | Sequence[float] = 2.0,
    *,
    clearance_m: float | Mapping[str, float] | Sequence[float] = 0.0,
    track_object: bool = False,
    anchor_t: float | None = None,
    ramp_s: float = 0.05,
) -> EditOutcome:
    """Align selected chains onto ``obj_id``'s surface and apply exact physical virtual-work preload.

    - Default ``track_object=False`` keeps hand root poses strictly locked to ``cand`` (preserving
      Real-RGB wrist orientation) while solving per-chain bounded DLS IK onto ``obj_id``'s closest
      surface point + ``clearance_m * n_obj`` at each knot.
    - When ``track_object=True``, anchors each chain (and the participating hand root) in
      object-local coordinates at ``anchor_t`` (using actual simulated state when ``cand`` is a
      ``RolloutResult``!) and transports them rigidly along ``obj_id``'s reference trajectory.
    - Converts ``preload_n`` (Newtons, inward along ``-n_obj``) to exact actuator offset
      ``dq = clip(J^T (-preload_n * n_obj), forcerange) / actuator_gainprm``, clipped to physical
      ``ctrlrange``/``jnt_range`` with transparent per-chain saturation & force estimates.
    - Non-requested chains remain bit-for-bit untouched.
    """
    src_rollout = cand if isinstance(cand, RolloutResult) else None
    cand_eff = unwrap_candidate(cand)
    if isinstance(cand_eff, RolloutResult):
        cand_eff = cand_eff.as_candidate()
    if not isinstance(cand_eff, Candidate):
        raise TypeError(f'cand must be Candidate, EditOutcome, or RolloutResult, got {type(cand).__name__}')

    if len(t_range) != 2:
        raise ValueError(f't_range must be (t0, t1), got {t_range!r}')
    t0 = _require_finite_float(t_range[0], 't_range[0]')
    t1 = _require_finite_float(t_range[1], 't_range[1]')
    if t1 <= t0:
        raise ValueError(f'Invalid t_range=({t0}, {t1}); require finite t1 > t0')
    r_s = _require_finite_float(ramp_s, 'ramp_s')
    if r_s < 0.0:
        raise ValueError(f'ramp_s must be finite and >= 0, got {ramp_s!r}')

    dense = _copy_mutable_dense(cand_eff.dense_commands)
    step_t = cand_eff._command_times(dense)
    if step_t.size == 0:
        raise ValueError('Candidate has empty dense command trajectory')
    t_anc = t0 if anchor_t is None else _require_finite_float(anchor_t, 'anchor_t')
    if t_anc < float(step_t[0]) - 1e-6 or t_anc > float(step_t[-1]) + 1e-6:
        raise ValueError(
            f'anchor_t={t_anc:.4f}s outside candidate time range [{float(step_t[0]):.4f}, {float(step_t[-1]):.4f}]s'
        )

    chains = _resolve_requested_chains(ctx.model, kin.chains, chain_ids, model_meta=ctx._static_meta)
    preload_map = _resolve_scalar_or_per_chain(chains, preload_n, name='preload_n')
    for cid_k, pn_v in preload_map.items():
        if pn_v < 0.0:
            raise ValueError(
                f'preload_n[{cid_k!r}] must be >= 0.0 (got {pn_v}); use positive clearance_m to back off'
            )
    clearance_map_m = _resolve_scalar_or_per_chain(chains, clearance_m, name='clearance_m')
    obj_track = resolve_object_reference_track(ctx, obj_id)
    obj_bid = int(obj_track['body_id'])

    pos_base = np.asarray(dense['wrist_position_world_m'], dtype=np.float64)
    quat_base = np.asarray(dense['wrist_quaternion_wxyz'], dtype=np.float64)
    ctrl_base = np.asarray(dense['actuator_target'], dtype=np.float64)
    n_steps, n_hands, _ = pos_base.shape
    nu = ctrl_base.shape[1]
    hand_order = list(dense.get('hand_order') or ctx._default_hand_names())
    if len(hand_order) != n_hands:
        raise ValueError(f'hand_order length ({len(hand_order)}) != wrist array hands ({n_hands})')
    hand_mocap_ids = ctx._hand_mocap_ids(hand_order)

    def _match_hand_order_side(ch: Mapping[str, Any]) -> str | None:
        raw_s = str(ch.get('side', '')).strip().lower()
        rb_n = str(ch.get('root_body_name', '')).strip().lower()
        for h_name in hand_order:
            hl = str(h_name).strip().lower()
            if raw_s == hl or rb_n.startswith(f'{hl}_') or raw_s.startswith(f'{hl}_'):
                return str(h_name)
        return None

    hand_root_bids: dict[str, int] = {}
    for h_meta in (ctx._static_meta.get('hands') or ()):
        if isinstance(h_meta, Mapping) and h_meta.get('side') is not None and h_meta.get('body_id') is not None:
            hand_root_bids[str(h_meta['side'])] = int(h_meta['body_id'])
    active_sides_set: set[str] = set()
    for ch in chains:
        matched_h = _match_hand_order_side(ch)
        if matched_h is not None:
            active_sides_set.add(matched_h)
            hand_root_bids.setdefault(matched_h, int(ch['root_body_id']))
        else:
            hand_root_bids.setdefault(str(ch['side']), int(ch['root_body_id']))

    active_sides = sorted(active_sides_set)
    side_to_slot = {s: next(i for i, h in enumerate(hand_order) if h == s) for s in active_sides}
    act_to_qadr = _build_actuator_qpos_map(ctx.model)
    lo_hw, hi_hw = _actuator_hardware_bounds(ctx.model, nu)

    # Knot grid: native object reference knots inside (t0, t1) + exact {t0, t1, t_anc}.
    obj_rt = obj_track['times_s']
    inner = obj_rt[(obj_rt > t0 + 1e-9) & (obj_rt < t1 - 1e-9)]
    knot_t = np.unique(np.concatenate([[t0, t1, t_anc], inner]))
    if knot_t.size < 2:
        knot_t = np.array([t0, t1], dtype=np.float64)
    anchor_k = int(np.argmin(np.abs(knot_t - t_anc)))
    n_knots = int(knot_t.size)

    pos_knot_base = np.zeros((n_knots, n_hands, 3), dtype=np.float64)
    quat_knot_base = np.zeros((n_knots, n_hands, 4), dtype=np.float64)
    for hi in range(n_hands):
        pos_knot_base[:, hi, :], quat_knot_base[:, hi, :] = _interp_pose_track(
            step_t, pos_base[:, hi, :], quat_base[:, hi, :], knot_t
        )
    ctrl_knot_base = np.zeros((n_knots, nu), dtype=np.float64)
    clamped_kt = np.clip(knot_t, step_t[0], step_t[-1])
    for ai in range(nu):
        ctrl_knot_base[:, ai] = np.interp(clamped_kt, step_t, ctrl_base[:, ai])

    obj_pos_knot, obj_quat_knot = _interp_pose_track(
        obj_track['times_s'], obj_track['pos_world_m'], obj_track['quat_wxyz'], knot_t
    )

    # Build isolated MjData at anchor_t (preserving actual simulated state if cand is a RolloutResult!).
    if src_rollout is not None and track_object:
        d_anc = ctx._resolve_data_for_ref(src_rollout, t_anc)
        mujoco.mj_forward(ctx.model, d_anc)
        p_obj0 = np.asarray(d_anc.xpos[obj_bid], dtype=np.float64).copy()
        R_obj0 = np.asarray(d_anc.xmat[obj_bid], dtype=np.float64).reshape(3, 3).copy()
        d_tmp = d_anc
    else:
        d_tmp = mujoco.MjData(ctx.model)
        ctx._apply_flat_state(d_tmp, ctx._initial_state)
        _apply_kinematic_state(
            ctx,
            d_tmp,
            hand_order=hand_order,
            hand_mocap_ids=hand_mocap_ids,
            hand_root_bids=hand_root_bids,
            wrist_pos=pos_knot_base[anchor_k],
            wrist_quat=quat_knot_base[anchor_k],
            ctrl_vec=ctrl_knot_base[anchor_k],
            act_to_qadr=act_to_qadr,
            obj_bid=obj_bid,
            obj_pos=obj_pos_knot[anchor_k],
            obj_quat=obj_quat_knot[anchor_k],
        )
        p_obj0 = obj_pos_knot[anchor_k]
        R_obj0 = quat_wxyz_to_mat3(obj_quat_knot[anchor_k])
        actual_obj_pos = np.asarray(d_tmp.xpos[obj_bid], dtype=np.float64)
        actual_obj_mat = np.asarray(d_tmp.xmat[obj_bid], dtype=np.float64).reshape(3, 3)
        if float(np.linalg.norm(actual_obj_pos - p_obj0)) > 1e-4 or float(np.max(np.abs(actual_obj_mat - R_obj0))) > 1e-4:
            raise ValueError(
                f'Object {obj_id!r} (body_id={obj_bid}) could not be positioned at anchor_t={t_anc:.4f}s'
            )

    al_anc = kin.surface_alignment(ctx.model, d_tmp, [int(ch['endpoint_body_id']) for ch in chains], obj_bid)

    chain_specs: list[dict[str, Any]] = []
    active_aids_set: set[int] = set()
    for ch, al in zip(chains, al_anc):
        if al.get('status') != 'measured':
            raise ValueError(f"surface_alignment unmeasured for chain {ch['chain_id']!r} against {obj_id!r}")
        l_bid = int(ch['endpoint_body_id'])
        p_obj_w = np.asarray(al['point_obj_world_m'], dtype=np.float64)
        n_obj_w = _unit_vec(np.asarray(al['obj_outward_normal_world'], dtype=np.float64))
        p_link_w = np.asarray(al['point_link_world_m'], dtype=np.float64)
        p_link0 = np.asarray(d_tmp.xpos[l_bid], dtype=np.float64).copy()
        R_link0 = np.asarray(d_tmp.xmat[l_bid], dtype=np.float64).reshape(3, 3).copy()

        act_pairs: list[tuple[int, int, int, float, float, str]] = []
        for jid, aid, lo, hi in zip(ch['joint_ids'], ch['actuator_ids'], ch['lower'], ch['upper']):
            ai = int(aid)
            if 0 <= ai < nu:
                ji = int(jid)
                dof_i = int(ctx.model.jnt_dofadr[ji])
                qadr_i = int(ctx.model.jnt_qposadr[ji])
                # Stage 1 IK bounds live in joint-angle space (jnt_range), independent of actuator gear.
                j_lo = float(ctx.model.jnt_range[ji, 0]) if bool(ctx.model.jnt_limited[ji]) else -math.inf
                j_hi = float(ctx.model.jnt_range[ji, 1]) if bool(ctx.model.jnt_limited[ji]) else math.inf
                lo_eff = max(float(lo), j_lo)
                hi_eff = min(float(hi), j_hi)
                aname = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_ACTUATOR, ai) or f'act_{ai}')
                act_pairs.append((ai, qadr_i, dof_i, lo_eff, hi_eff, aname))
                active_aids_set.add(ai)
        if not act_pairs:
            raise ValueError(f"Chain {ch['chain_id']!r} has no actuated joints")

        chain_specs.append({
            'chain_id': str(ch['chain_id']),
            'side': str(ch['side']),
            'endpoint_body_id': l_bid,
            'p_obj_loc': R_obj0.T @ (p_obj_w - p_obj0),
            'n_obj_loc': R_obj0.T @ n_obj_w,
            'p_link_loc': R_link0.T @ (p_link_w - p_link0),
            'preload_n': float(preload_map[str(ch['chain_id'])]),
            'clearance_m': float(clearance_map_m[str(ch['chain_id'])]),
            'act_pairs': act_pairs,
        })

    wrist_rel_by_slot: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if track_object:
        for side_s, slot in side_to_slot.items():
            if src_rollout is not None:
                rb = hand_root_bids[side_s]
                p_w0 = np.asarray(d_tmp.xpos[rb], dtype=np.float64).copy()
                R_w0 = np.asarray(d_tmp.xmat[rb], dtype=np.float64).reshape(3, 3).copy()
            else:
                p_w0 = pos_knot_base[anchor_k, slot]
                R_w0 = quat_wxyz_to_mat3(quat_knot_base[anchor_k, slot])
            wrist_rel_by_slot[slot] = (R_obj0.T @ (p_w0 - p_obj0), R_obj0.T @ R_w0)

    pos_knot_sol = pos_knot_base.copy()
    quat_knot_sol = quat_knot_base.copy()
    ctrl_knot_sol = ctrl_knot_base.copy()
    jacp = np.zeros((3, int(ctx.model.nv)), dtype=np.float64)

    # Telemetry accumulators per chain
    per_chain_errs_m: dict[str, list[float]] = {s['chain_id']: [] for s in chain_specs}
    per_chain_est_f: dict[str, list[float]] = {s['chain_id']: [] for s in chain_specs}
    per_chain_fsat: dict[str, set[str]] = {s['chain_id']: set() for s in chain_specs}
    per_chain_csat: dict[str, set[str]] = {s['chain_id']: set() for s in chain_specs}
    per_chain_zgain: dict[str, set[str]] = {s['chain_id']: set() for s in chain_specs}

    d_work = mujoco.MjData(ctx.model)
    ctx._apply_flat_state(d_work, ctx._initial_state)

    forward_order = list(range(anchor_k, n_knots))
    backward_order = list(range(anchor_k - 1, -1, -1))
    lam_sq = _DLS_DEFAULT_DAMPING * _DLS_DEFAULT_DAMPING

    anchor_q_aligned: dict[str, np.ndarray] | None = None
    for seq in (forward_order, backward_order):
        prev_q_aligned: dict[str, np.ndarray] | None = (
            {cid_k: arr.copy() for cid_k, arr in anchor_q_aligned.items()}
            if (seq is backward_order and anchor_q_aligned is not None)
            else None
        )
        for k in seq:
            p_obj_k = obj_pos_knot[k]
            q_obj_k = obj_quat_knot[k]
            R_obj_k = quat_wxyz_to_mat3(q_obj_k)

            if track_object:
                for slot, (p_rel, R_rel) in wrist_rel_by_slot.items():
                    pos_knot_sol[k, slot] = p_obj_k + R_obj_k @ p_rel
                    q_co = mat3_to_quat_wxyz(R_obj_k @ R_rel)
                    if float(np.dot(q_co, quat_knot_base[k, slot])) < 0.0:
                        q_co = -q_co
                    quat_knot_sol[k, slot] = q_co

            ctrl_k = ctrl_knot_base[k].copy()
            _apply_kinematic_state(
                ctx,
                d_work,
                hand_order=hand_order,
                hand_mocap_ids=hand_mocap_ids,
                hand_root_bids=hand_root_bids,
                wrist_pos=pos_knot_sol[k],
                wrist_quat=quat_knot_sol[k],
                ctrl_vec=ctrl_k,
                act_to_qadr=act_to_qadr,
                obj_bid=obj_bid,
                obj_pos=p_obj_k,
                obj_quat=q_obj_k,
            )

            next_q_aligned: dict[str, np.ndarray] = {}
            for spec in chain_specs:
                cid = spec['chain_id']
                pairs = spec['act_pairs']
                aids_c = [p[0] for p in pairs]
                qadrs_c = [p[1] for p in pairs]
                dofs_c = [p[2] for p in pairs]
                lo_c = np.array([p[3] for p in pairs], dtype=np.float64)
                hi_c = np.array([p[4] for p in pairs], dtype=np.float64)
                names_c = [p[5] for p in pairs]
                l_bid = spec['endpoint_body_id']

                if prev_q_aligned is not None and cid in prev_q_aligned:
                    q_c = np.clip(prev_q_aligned[cid].copy(), lo_c, hi_c)
                else:
                    q_seed_list: list[float] = []
                    for qi, ai in enumerate(aids_c):
                        is_pos_s, kp_s, b0_s, b1_s, gear_s = _position_servo_params(ctx.model, ai)
                        if is_pos_s:
                            # Invert zero-force equilibrium: kp * ctrl + b0 + b1 * gear * q = 0
                            q_eq = -(kp_s * float(ctrl_k[ai]) + b0_s) / (b1_s * gear_s)
                            q_seed_list.append(q_eq)
                        else:
                            q_seed_list.append(float(d_work.qpos[qadrs_c[qi]]))
                    q_c = np.clip(np.array(q_seed_list, dtype=np.float64), lo_c, hi_c)
                for qi, qadr in enumerate(qadrs_c):
                    d_work.qpos[qadr] = float(q_c[qi])
                mujoco.mj_kinematics(ctx.model, d_work)
                mujoco.mj_comPos(ctx.model, d_work)

                if track_object:
                    p_surf_w = p_obj_k + R_obj_k @ spec['p_obj_loc']
                    n_surf_w = _unit_vec(R_obj_k @ spec['n_obj_loc'])
                    p_link_loc = spec['p_link_loc']
                else:
                    al_k = kin.surface_alignment(ctx.model, d_work, [l_bid], obj_bid)[0]
                    if al_k.get('status') != 'measured':
                        p_surf_w = p_obj_k + R_obj_k @ spec['p_obj_loc']
                        n_surf_w = _unit_vec(R_obj_k @ spec['n_obj_loc'])
                        p_link_loc = spec['p_link_loc']
                    else:
                        p_surf_w = np.asarray(al_k['point_obj_world_m'], dtype=np.float64)
                        n_surf_w = _unit_vec(np.asarray(al_k['obj_outward_normal_world'], dtype=np.float64))
                        p_lk_w = np.asarray(al_k['point_link_world_m'], dtype=np.float64)
                        p_lk0 = np.asarray(d_work.xpos[l_bid], dtype=np.float64)
                        R_lk0 = np.asarray(d_work.xmat[l_bid], dtype=np.float64).reshape(3, 3)
                        p_link_loc = R_lk0.T @ (p_lk_w - p_lk0)

                p_tgt_w = p_surf_w + spec['clearance_m'] * n_surf_w
                eye_m = lam_sq * np.eye(len(aids_c), dtype=np.float64)

                # Stage 1: Bounded DLS IK onto surface + clearance target.
                for _ in range(_PRESS_IK_MAX_ITERS):
                    mujoco.mj_kinematics(ctx.model, d_work)
                    mujoco.mj_comPos(ctx.model, d_work)
                    p_cur_w = np.asarray(d_work.xpos[l_bid], dtype=np.float64) + (
                        np.asarray(d_work.xmat[l_bid], dtype=np.float64).reshape(3, 3) @ p_link_loc
                    )
                    err = p_tgt_w - p_cur_w
                    if float(np.linalg.norm(err)) <= _PRESS_IK_CONVERGE_TOL_M:
                        break
                    jacp.fill(0.0)
                    mujoco.mj_jac(ctx.model, d_work, jacp, None, p_cur_w, l_bid)
                    J_sub = jacp[:, dofs_c]
                    dq = np.linalg.solve(J_sub.T @ J_sub + eye_m, J_sub.T @ err)
                    dq = np.clip(dq, -_DLS_DEFAULT_MAX_JOINT_STEP_RAD, _DLS_DEFAULT_MAX_JOINT_STEP_RAD)
                    q_next = np.clip(q_c + dq, lo_c, hi_c)
                    if float(np.max(np.abs(q_next - q_c))) < 1e-7:
                        q_c = q_next
                        break
                    q_c = q_next
                    for qi, qadr in enumerate(qadrs_c):
                        d_work.qpos[qadr] = float(q_c[qi])

                mujoco.mj_kinematics(ctx.model, d_work)
                mujoco.mj_comPos(ctx.model, d_work)
                p_fin_w = np.asarray(d_work.xpos[l_bid], dtype=np.float64) + (
                    np.asarray(d_work.xmat[l_bid], dtype=np.float64).reshape(3, 3) @ p_link_loc
                )
                per_chain_errs_m[cid].append(float(np.linalg.norm(p_tgt_w - p_fin_w)))
                next_q_aligned[cid] = q_c.copy()

                # Stage 2: Exact MuJoCo position-servo mapping + virtual-work preload (respecting gear & biastype).
                f_req = spec['preload_n']
                ctrl_c = np.array([float(ctrl_k[ai]) for ai in aids_c], dtype=np.float64)
                want_preload = abs(f_req) > 1e-9 and spec['clearance_m'] <= 0.0
                if want_preload:
                    jacp.fill(0.0)
                    mujoco.mj_jac(ctx.model, d_work, jacp, None, p_fin_w, l_bid)
                    J_sub = jacp[:, dofs_c]
                    # Unit moment-arm vector u_n = J^T (-n_obj_w); tau_des = f_req * u_n
                    u_n = J_sub.T @ (-n_surf_w)
                    tau_des = f_req * u_n
                    tau_ach = np.zeros_like(tau_des)
                else:
                    u_n = np.zeros(len(aids_c), dtype=np.float64)
                    tau_des = np.zeros(len(aids_c), dtype=np.float64)
                    tau_ach = np.zeros(len(aids_c), dtype=np.float64)

                for qi, (ai, aname) in enumerate(zip(aids_c, names_c)):
                    is_pos_s, kp, b0, b1, gear = _position_servo_params(ctx.model, ai)
                    if not is_pos_s:
                        per_chain_zgain[cid].add(aname)
                        continue
                    f_act_eff = 0.0
                    if want_preload:
                        f_act_req = float(tau_des[qi]) / gear
                        f_act_eff = f_act_req
                        if bool(ctx.model.actuator_forcelimited[ai]):
                            flo = float(ctx.model.actuator_forcerange[ai, 0])
                            fhi = float(ctx.model.actuator_forcerange[ai, 1])
                            f_clamped = min(max(f_act_req, flo), fhi)
                            if abs(f_clamped - f_act_req) > 1e-6:
                                per_chain_fsat[cid].add(aname)
                            f_act_eff = f_clamped
                    # Exact equilibrium control target: kp * ctrl + b0 + b1 * (gear * q_c) = f_act_eff
                    u_raw = (f_act_eff - b0 - b1 * (gear * float(q_c[qi]))) / kp
                    u_clamped = float(_clip_f4_safe_1d(np.array([u_raw]), float(lo_hw[ai]), float(hi_hw[ai]))[0])
                    if abs(u_clamped - u_raw) > 1e-6:
                        per_chain_csat[cid].add(aname)
                    ctrl_c[qi] = u_clamped
                    if want_preload:
                        f_ach = kp * u_clamped + b0 + b1 * (gear * float(q_c[qi]))
                        if bool(ctx.model.actuator_forcelimited[ai]):
                            flo = float(ctx.model.actuator_forcerange[ai, 0])
                            fhi = float(ctx.model.actuator_forcerange[ai, 1])
                            f_ach = min(max(f_ach, flo), fhi)
                        tau_ach[qi] = gear * f_ach

                if want_preload:
                    denom = float(np.dot(u_n, u_n))
                    est_f = float(np.dot(tau_ach, u_n) / denom) if denom > 1e-12 else 0.0
                    per_chain_est_f[cid].append(est_f)
                else:
                    per_chain_est_f[cid].append(0.0)

                for qi, ai in enumerate(aids_c):
                    ctrl_k[ai] = float(ctrl_c[qi])

            ctrl_knot_sol[k] = ctrl_k
            prev_q_aligned = next_q_aligned
            if k == anchor_k and anchor_q_aligned is None:
                anchor_q_aligned = {cid_k: arr.copy() for cid_k, arr in next_q_aligned.items()}

    # Blend smoothly onto dense candidate grid; untouched chains remain bit-for-bit identical.
    w = _window_ramp_weights(step_t, (t0, t1), r_s)
    pos_out = pos_base.copy()
    quat_out = quat_base.copy()
    ctrl_out = ctrl_base.copy()

    if track_object:
        for slot in side_to_slot.values():
            p_interp, q_interp = _interp_pose_track(knot_t, pos_knot_sol[:, slot, :], quat_knot_sol[:, slot, :], step_t)
            pos_out[:, slot, :] = (1.0 - w[:, None]) * pos_base[:, slot, :] + w[:, None] * p_interp
            q_base_n = quat_normalize_wxyz(quat_base[:, slot, :])
            dots = np.sum(q_base_n * q_interp, axis=-1)
            q_aligned = np.where(dots[:, None] < 0.0, -q_interp, q_interp)
            quat_out[:, slot, :] = quat_hemisphere_align(quat_slerp_wxyz(q_base_n, q_aligned, w))

    active_aids_sorted = sorted(active_aids_set)
    step_t_clamped = np.clip(step_t, knot_t[0], knot_t[-1])
    for ai in active_aids_sorted:
        c_interp = np.interp(step_t_clamped, knot_t, ctrl_knot_sol[:, ai])
        blended = (1.0 - w) * ctrl_base[:, ai] + w * c_interp
        ctrl_out[:, ai] = _clip_f4_safe_1d(blended, float(lo_hw[ai]), float(hi_hw[ai]))

    dense['wrist_position_world_m'] = pos_out.astype('<f4')
    dense['wrist_quaternion_wxyz'] = quat_out.astype('<f4')
    dense['actuator_target'] = ctrl_out.astype('<f4')

    rec = {
        'op': 'align_and_preload',
        'obj_id': str(obj_track['entity_id']),
        'chain_ids': [s['chain_id'] for s in chain_specs],
        't_range': [round(t0, 6), round(t1, 6)],
        'preload_n': {k: round(float(v), 4) for k, v in preload_map.items()},
        'clearance_m': {k: round(float(v), 6) for k, v in clearance_map_m.items()},
        'track_object': bool(track_object),
        'ramp_s': round(r_s, 6),
    }
    cand_out = cand_eff.with_dense(dense, edit_record=rec)

    per_chain_report: dict[str, dict[str, Any]] = {}
    worst_err_mm = 0.0
    any_sat = False
    for spec in chain_specs:
        cid = spec['chain_id']
        errs = per_chain_errs_m[cid]
        max_e = max(errs) * 1e3 if errs else 0.0
        mean_e = float(np.mean(errs)) * 1e3 if errs else 0.0
        worst_err_mm = max(worst_err_mm, max_e)
        fsat = sorted(per_chain_fsat[cid])
        csat = sorted(per_chain_csat[cid])
        zgain = sorted(per_chain_zgain[cid])
        if fsat or csat:
            any_sat = True
        est_fs = per_chain_est_f[cid]
        eff_req_preload = 0.0 if spec['clearance_m'] > 0.0 else spec['preload_n']
        per_chain_report[cid] = {
            'max_err_mm': round(max_e, 3),
            'mean_err_mm': round(mean_e, 3),
            'requested_preload_n': round(eff_req_preload, 3),
            'preload_skipped_positive_clearance': bool(spec['clearance_m'] > 0.0 and spec['preload_n'] > 0.0),
            'est_achievable_force_n': round(float(np.mean(est_fs)), 3) if est_fs else 0.0,
            'force_saturated_joints': fsat,
            'ctrl_saturated_joints': csat,
            'zero_gain_joints': zgain,
        }

    ok = worst_err_mm <= IK_OK_RESIDUAL_MM
    any_unsupported = any(bool(v['zero_gain_joints']) for v in per_chain_report.values())
    if not ok:
        reason = 'high_ik_residual'
    elif any_unsupported:
        reason = 'unsupported_actuator_type'
    elif any_sat:
        reason = 'aligned_with_saturation'
    elif any(abs(s['preload_n']) > 1e-9 and s['clearance_m'] <= 0.0 for s in chain_specs):
        reason = 'aligned_and_preloaded'
    else:
        reason = 'aligned'

    data = {
        'obj_entity_id': obj_track['entity_id'],
        't_range_s': [round(t0, 4), round(t1, 4)],
        'track_object': bool(track_object),
        'wrist_moved_sides': active_sides if track_object else [],
        'idle_chains_untouched': True,
        'worst_err_mm': round(worst_err_mm, 3),
        'chains': per_chain_report,
    }
    sat_total = sum(len(v['force_saturated_joints']) + len(v['ctrl_saturated_joints']) for v in per_chain_report.values())
    est_str = ', '.join(
        f"{cid}:{v['est_achievable_force_n']:.1f}/{v['requested_preload_n']:.1f}N"
        for cid, v in per_chain_report.items()
    )
    summary = (
        f"[align_and_preload] ok={ok} reason={reason} obj={obj_track['entity_id']} "
        f"t=[{t0:.3f},{t1:.3f}]s err={worst_err_mm:.2f}mm force=[{est_str}] "
        f"sat={sat_total} wrist_locked={not track_object}"
    )
    cand_eff._emit_log(summary)
    return EditOutcome(ok=ok, reason=reason, cand=cand_out, data=freeze_readonly(data), summary_line=summary)


__all__ = [
    'CONTACT_GAP_REPORT_MM',
    'EditOutcome',
    'IK_OK_RESIDUAL_MM',
    'PrimitiveOutcome',
    'align_and_preload_chains',
    'blend_candidate_window',
    'compute_clearance_map',
    'edit_candidate_window',
    'unwrap_candidate',
]
