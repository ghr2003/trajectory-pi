"""Immutable white-box ``Candidate`` trajectory & tail policy (re-exporting read-only results)."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from ._results import (
    UNMEASURED,
    BatchResult,
    RolloutResult,
    format_contact_telemetry_summary,
    format_drift_summary,
    format_failure,
    format_finger_contact_ratios,
    format_force_summary,
    format_smoothness_summary,
    freeze_readonly,
    resolve_failure_info,
    unfreeze_for_json,
)
from .kinematics_math import (
    Pose,
    mat3_to_quat_wxyz,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    quat_slerp_wxyz,
    quat_wxyz_to_mat3,
    rotvec_to_quat_wxyz,
    smoothstep,
)

VALID_FRAME_SOURCES = ('ref', 'actual')
VALID_TAIL_MODES = ('pass1_ref', 'hold_last')
VALID_GENERATOR_IDS = ('dense_direct',)
VALID_REPRESENTATIONS = ('dense',)
_STATIC_ENV_OWNERS = frozenset(('environment', 'environment:world', 'world', 'table', 'worktop', 'floor', 'support', 'ground'))


def _as_iterable(val: Any) -> tuple[Any, ...]:
    if val is None:
        return ()
    if isinstance(val, np.ndarray):
        return tuple(val.tolist())
    return tuple(val)


def _first_nonempty(*vals: Any) -> Any:
    for v in vals:
        if v is None:
            continue
        if isinstance(v, np.ndarray):
            if v.size > 0:
                return v
        elif len(v) > 0:
            return v
    return ()


def _window_ramp_weights(times_s: np.ndarray, t_range: tuple[float, float], ramp_s: float) -> np.ndarray:
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    t0, t1 = float(t_range[0]), float(t_range[1])
    if not (math.isfinite(t0) and math.isfinite(t1)) or t1 < t0:
        raise ValueError(f'Invalid t_range={t_range!r}')
    r = float(ramp_s)
    if not math.isfinite(r) or r < 0.0:
        raise ValueError(f'ramp_s must be finite and >= 0, got {ramp_s!r}')
    if len(t) == 0:
        return np.zeros((0,), dtype=np.float64)
    inside = (t >= t0 - 1e-12) & (t <= t1 + 1e-12)
    if not np.any(inside):
        return np.zeros_like(t)
    if r <= 1e-12 or (t1 - t0) <= 1e-12:
        return np.where(inside, 1.0, 0.0)
    eff_r = min(r, 0.5 * (t1 - t0))
    return np.where(inside, np.minimum(smoothstep((t - t0) / eff_r), smoothstep((t1 - t) / eff_r)), 0.0)


def _validate_edit_args(frame_source: Any, ramp_s: Any, t_range: Any, window_s: tuple[float, float]) -> tuple[str, float, tuple[float, float]]:
    fs = str(frame_source)
    if fs not in VALID_FRAME_SOURCES:
        raise ValueError(f'frame_source must be one of {VALID_FRAME_SOURCES}, got {frame_source!r}')
    if isinstance(ramp_s, bool) or not math.isfinite(float(ramp_s)) or float(ramp_s) < 0.0:
        raise ValueError(f'ramp_s must be finite and >= 0.0, got {ramp_s!r}')
    if t_range is None:
        tr = (float(window_s[0]), float(window_s[1]))
    elif isinstance(t_range, (list, tuple, np.ndarray)) and len(t_range) == 2:
        tr = (float(t_range[0]), float(t_range[1]))
        if not (math.isfinite(tr[0]) and math.isfinite(tr[1])) or tr[1] < tr[0]:
            raise ValueError(f'Invalid t_range={t_range!r}')
    else:
        raise ValueError(f't_range must be a (t_start, t_end) pair, got {t_range!r}')
    return fs, float(ramp_s), tr


def _coerce_target_poses(target_poses: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(target_poses, Pose):
        p = np.asarray(target_poses.pos, dtype=np.float64).reshape(1, 3).copy()
        q = np.asarray(target_poses.quat, dtype=np.float64).reshape(1, 4).copy()
    elif isinstance(target_poses, Sequence) and not isinstance(target_poses, (str, bytes, np.ndarray)):
        if len(target_poses) == 0:
            raise ValueError('target_poses must not be empty')
        ps, qs = [], []
        for item in target_poses:
            pi, qi = _coerce_target_poses(item)
            if len(pi) != 1:
                raise ValueError('Sequence entries for target_poses must each represent a single pose')
            ps.append(pi[0])
            qs.append(qi[0])
        return np.stack(ps, axis=0), np.stack(qs, axis=0)
    else:
        arr = np.asarray(target_poses, dtype=np.float64)
        if arr.shape == (7,):
            p, q = arr[:3].reshape(1, 3).copy(), arr[3:].reshape(1, 4).copy()
        elif arr.shape == (4, 4):
            p, q = arr[:3, 3].reshape(1, 3).copy(), mat3_to_quat_wxyz(arr[:3, :3]).reshape(1, 4)
        elif arr.ndim == 2 and arr.shape[1] == 7 and len(arr) >= 1:
            p, q = arr[:, :3].copy(), arr[:, 3:].copy()
        elif arr.ndim == 3 and arr.shape[1:] == (4, 4) and len(arr) >= 1:
            p = arr[:, :3, 3].copy()
            q = np.stack([mat3_to_quat_wxyz(arr[i, :3, :3]) for i in range(len(arr))], axis=0)
        else:
            raise ValueError(f'Unsupported target_poses shape {arr.shape}; expected Pose, (7,), (4,4), (M,7), or (M,4,4)')
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError('target_poses contains non-finite values')
    return p, quat_normalize_wxyz(q)


def _copy_mutable_dense(dense: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in dense.items():
        if isinstance(v, np.ndarray):
            out[k] = np.array(v, copy=True)
        elif isinstance(v, (list, tuple)):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def apply_tail_policy(
    dense: dict[str, Any],
    window_s: tuple[float, float],
    tail_mode: str,
    *,
    hand_indices: Sequence[int] | None = None,
    actuator_indices: Sequence[int] | None = None,
    wrist_pos_axes_by_hand: Mapping[int, Sequence[int]] | None = None,
    wrist_rot_hands: Sequence[int] | None = None,
    wrist_rot_axes_by_hand: Mapping[int, Sequence[int]] | None = None,
    seed_wrist_quaternion_wxyz: np.ndarray | None = None,
    wrist_rot_static_R_by_hand: Mapping[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Apply ``'pass1_ref'`` or ``'hold_last'`` after ``window_s[1]`` (using control step timestamps ``[:n_cmd]``)."""
    raw_ref_t = dense.get('reference_time_s')
    if raw_ref_t is None:
        raw_ref_t = dense.get('reference_times_s')
    ref_t = np.asarray(_as_iterable(raw_ref_t), dtype=np.float64).reshape(-1)
    if ref_t.size == 0:
        return dense
    pos = dense.get('wrist_position_world_m')
    ctrl = dense.get('actuator_target')
    n_cmd = len(pos) if isinstance(pos, np.ndarray) and len(pos) else (len(ctrl) if isinstance(ctrl, np.ndarray) else len(ref_t))
    in_win = np.flatnonzero(ref_t[:n_cmd] <= float(window_s[1]) + 1e-9)
    if len(in_win) == 0 or int(in_win[-1]) + 1 >= n_cmd:
        return dense
    cut_idx = int(in_win[-1])

    scoped = (
        hand_indices is not None or actuator_indices is not None
        or wrist_pos_axes_by_hand is not None or wrist_rot_hands is not None or wrist_rot_axes_by_hand is not None
    )
    if tail_mode == 'pass1_ref':
        if wrist_rot_axes_by_hand is not None:
            rot_slots = [int(slot) for slot, axes in wrist_rot_axes_by_hand.items() if len(axes) > 0]
        elif wrist_rot_hands is not None:
            rot_slots = [int(i) for i in wrist_rot_hands]
        elif hand_indices is not None:
            rot_slots = [int(i) for i in hand_indices]
        else:
            rot_slots = []
        quat = dense.get('wrist_quaternion_wxyz')
        if rot_slots and isinstance(quat, np.ndarray) and quat.ndim == 3 and len(quat) > cut_idx + 1:
            out_q = np.array(quat, copy=True)
            changed_q = False
            for slot in rot_slots:
                if not (0 <= slot < out_q.shape[1]):
                    continue
                for k in range(cut_idx + 1, len(out_q)):
                    if float(np.dot(out_q[k, slot], out_q[k - 1, slot])) < 0.0:
                        out_q[k, slot] = -out_q[k, slot]
                        changed_q = True
            if changed_q:
                dense['wrist_quaternion_wxyz'] = out_q
        return dense

    if not scoped:
        for k in ('wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target'):
            arr = dense.get(k)
            if isinstance(arr, np.ndarray) and len(arr) > cut_idx + 1:
                out = np.array(arr, copy=True)
                out[cut_idx + 1:] = out[cut_idx]
                dense[k] = out
        return dense

    if isinstance(pos, np.ndarray) and pos.ndim == 3 and len(pos) > cut_idx + 1:
        if wrist_pos_axes_by_hand is not None and any(len(axes) > 0 for axes in wrist_pos_axes_by_hand.values()):
            out_p = np.array(pos, copy=True)
            for slot, axes in wrist_pos_axes_by_hand.items():
                s_i = int(slot)
                if 0 <= s_i < out_p.shape[1]:
                    for ax_i in axes:
                        a_i = int(ax_i)
                        if 0 <= a_i < out_p.shape[2]:
                            out_p[cut_idx + 1:, s_i, a_i] = out_p[cut_idx, s_i, a_i]
            dense['wrist_position_world_m'] = out_p
        elif hand_indices is not None and len(hand_indices) > 0:
            out_p = np.array(pos, copy=True)
            for slot in hand_indices:
                s_i = int(slot)
                if 0 <= s_i < out_p.shape[1]:
                    out_p[cut_idx + 1:, s_i, :] = out_p[cut_idx, s_i, :]
            dense['wrist_position_world_m'] = out_p

    quat = dense.get('wrist_quaternion_wxyz')
    if isinstance(quat, np.ndarray) and quat.ndim == 3 and len(quat) > cut_idx + 1:
        if wrist_rot_axes_by_hand is not None and any(len(axes) > 0 for axes in wrist_rot_axes_by_hand.values()):
            out_q = np.array(quat, copy=True)
            seed_q = (
                np.asarray(seed_wrist_quaternion_wxyz, dtype=np.float64)
                if isinstance(seed_wrist_quaternion_wxyz, np.ndarray) and seed_wrist_quaternion_wxyz.shape == out_q.shape
                else None
            )
            for slot, axes in wrist_rot_axes_by_hand.items():
                s_i = int(slot)
                if not (0 <= s_i < out_q.shape[1]):
                    continue
                open_set = {int(ax) for ax in axes if 0 <= int(ax) < 3}
                if not open_set:
                    continue
                if len(open_set) == 3:
                    out_q[cut_idx + 1:, s_i, :] = out_q[cut_idx, s_i, :]
                else:
                    if seed_q is None:
                        raise ValueError(f'Partial wrist_rot_axes_by_hand ({sorted(open_set)}) requires seed_wrist_quaternion_wxyz')
                    R_T = (
                        np.asarray(wrist_rot_static_R_by_hand[s_i], dtype=np.float64).reshape(3, 3)
                        if wrist_rot_static_R_by_hand is not None and s_i in wrist_rot_static_R_by_hand
                        else np.eye(3, dtype=np.float64)
                    )
                    R_delta_H = R_T @ (quat_wxyz_to_mat3(seed_q[cut_idx, s_i]).T @ quat_wxyz_to_mat3(out_q[cut_idx, s_i])) @ R_T.T
                    q_dH = mat3_to_quat_wxyz(R_delta_H)
                    if q_dH[0] < 0.0:
                        q_dH = -q_dH
                    sin_h = float(np.linalg.norm(q_dH[1:]))
                    ang_d = 2.0 * math.atan2(sin_h, max(-1.0, min(1.0, float(q_dH[0]))))
                    rv_H = (ang_d / sin_h) * q_dH[1:] if sin_h > 1e-12 else 2.0 * q_dH[1:]
                    R_hold_H = quat_wxyz_to_mat3(rotvec_to_quat_wxyz(np.array([rv_H[ax] if ax in open_set else 0.0 for ax in range(3)])))
                    R_hold_M = R_T.T @ R_hold_H @ R_T
                    for k in range(cut_idx + 1, len(out_q)):
                        q_k = mat3_to_quat_wxyz(quat_wxyz_to_mat3(seed_q[k, s_i]) @ R_hold_M)
                        if float(np.dot(q_k, out_q[k - 1, s_i])) < 0.0:
                            q_k = -q_k
                        out_q[k, s_i, :] = q_k
            dense['wrist_quaternion_wxyz'] = out_q
        else:
            rot_slots = [int(i) for i in wrist_rot_hands] if wrist_rot_hands is not None else ([int(i) for i in hand_indices] if hand_indices is not None else [])
            if rot_slots:
                out_q = np.array(quat, copy=True)
                for s_i in rot_slots:
                    if 0 <= s_i < out_q.shape[1]:
                        out_q[cut_idx + 1:, s_i, :] = out_q[cut_idx, s_i, :]
                dense['wrist_quaternion_wxyz'] = out_q

    if isinstance(ctrl, np.ndarray) and ctrl.ndim == 2 and len(ctrl) > cut_idx + 1 and actuator_indices:
        out_c = np.array(ctrl, copy=True)
        for aid in actuator_indices:
            a_i = int(aid)
            if 0 <= a_i < out_c.shape[1]:
                out_c[cut_idx + 1:, a_i] = out_c[cut_idx, a_i]
        dense['actuator_target'] = out_c
    return dense


class Candidate:
    """Strictly immutable copy-on-edit dense candidate trajectory."""

    __slots__ = (
        'base_cid', 'tail_mode', 'cut_time_s', 'window_s', 'start_state_digest',
        'dense_commands', 'edits', '_runtime_hook',
        'generator_id', 'representation', 'provenance', 'is_fitted',
    )

    def __init__(
        self,
        *,
        base_cid: str | None = None,
        tail_mode: str = 'pass1_ref',
        cut_time_s: float = 0.0,
        window_s: tuple[float, float] = (0.0, 0.0),
        start_state_digest: str = '',
        dense_commands: Mapping[str, Any] = (),
        edits: Sequence[Mapping[str, Any]] = (),
        runtime_hook: Any = None,
        generator_id: str = 'dense_direct',
        representation: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        is_fitted: bool = True,
    ):
        if tail_mode not in VALID_TAIL_MODES:
            raise ValueError(f'tail_mode must be in {VALID_TAIL_MODES}, got {tail_mode!r}')
        gen_id = str(generator_id)
        if gen_id not in VALID_GENERATOR_IDS:
            raise ValueError(f'generator_id must be in {VALID_GENERATOR_IDS}, got {generator_id!r}')
        rep = 'dense' if representation is None else str(representation)
        if rep not in VALID_REPRESENTATIONS:
            raise ValueError(f'representation must be in {VALID_REPRESENTATIONS}, got {representation!r}')
        vals = dict(
            base_cid=str(base_cid) if base_cid is not None else None,
            tail_mode=str(tail_mode),
            cut_time_s=float(cut_time_s),
            window_s=(float(window_s[0]), float(window_s[1])),
            start_state_digest=str(start_state_digest) if start_state_digest is not None else '',
            dense_commands=freeze_readonly(dict(dense_commands or {})),
            edits=tuple(freeze_readonly(dict(e)) for e in _as_iterable(edits)),
            _runtime_hook=runtime_hook,
            generator_id=gen_id,
            representation=rep,
            provenance=freeze_readonly(dict(provenance)) if isinstance(provenance, Mapping) else None,
            is_fitted=bool(is_fitted),
        )
        for k, v in vals.items():
            object.__setattr__(self, k, v)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('Candidate is immutable; edit methods return a new Candidate copy')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('Candidate is immutable')

    def _emit_log(self, line: str) -> None:
        if self._runtime_hook is not None and callable(getattr(self._runtime_hook, 'log', None)):
            self._runtime_hook.log(line)

    def _command_times(self, dense: Mapping[str, Any]) -> np.ndarray:
        ref_t = dense.get('reference_time_s')
        if ref_t is None:
            ref_t = dense.get('reference_times_s')
        if ref_t is None:
            raise ValueError('Candidate dense_commands missing reference_time_s')
        arr = np.asarray(ref_t, dtype=np.float64).reshape(-1)
        pos, ctrl = dense.get('wrist_position_world_m'), dense.get('actuator_target')
        n_cmd = len(pos) if isinstance(pos, np.ndarray) and len(pos) else (len(ctrl) if isinstance(ctrl, np.ndarray) else len(arr))
        return arr[:n_cmd]

    def _resolve_mocap_slot(self, entity: str, dense: Mapping[str, Any]) -> int:
        names = list(_first_nonempty(dense.get('hand_order'), dense.get('mocap_names'), ()))
        el = str(entity).strip().lower()
        for idx, n in enumerate(names):
            if str(n).strip().lower() == el:
                return idx
        for idx, n in enumerate(names):
            if el in str(n).strip().lower():
                return idx
        pos = dense.get('wrist_position_world_m')
        if isinstance(pos, np.ndarray) and pos.ndim == 3 and pos.shape[1] == 1 and not names:
            return 0
        raise KeyError(f'Unknown controllable pose entity {entity!r}; available: {names}')

    def _resolve_frame(self, frame: str, frame_source: str, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if str(frame).strip().lower() == 'world':
            return np.zeros((len(times_s), 3), dtype=np.float64), np.broadcast_to(np.eye(3, dtype=np.float64), (len(times_s), 3, 3)).copy()
        if self._runtime_hook is not None and callable(getattr(self._runtime_hook, 'resolve_frame_poses', None)):
            return self._runtime_hook.resolve_frame_poses(str(frame), frame_source, times_s)
        raise ValueError(f'Cannot resolve non-world frame {frame!r} without a bound runtime hook')

    def with_dense(
        self,
        dense: Mapping[str, Any],
        *,
        edit_record: Mapping[str, Any] | None = None,
        window_s: tuple[float, float] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> Candidate:
        win = (float(window_s[0]), float(window_s[1])) if window_s is not None else self.window_s
        clean_dense = _copy_mutable_dense(dense)
        clean_dense.pop('already_canonical', None)
        prov = unfreeze_for_json(self.provenance) if isinstance(self.provenance, Mapping) else {}
        if isinstance(prov, dict):
            prov.pop('already_canonical', None)
        if isinstance(provenance, Mapping):
            prov.update(unfreeze_for_json(provenance))
        edits = (*self.edits, dict(edit_record)) if isinstance(edit_record, Mapping) else self.edits
        return Candidate(
            base_cid=self.base_cid, tail_mode=self.tail_mode, cut_time_s=self.cut_time_s,
            window_s=win, start_state_digest=self.start_state_digest, dense_commands=clean_dense,
            edits=edits, runtime_hook=self._runtime_hook, generator_id='dense_direct',
            representation='dense', provenance=prov or None, is_fitted=True,
        )

    def as_dense(self, *, provenance: Mapping[str, Any] | None = None) -> Candidate:
        if not self.dense_commands:
            raise ValueError('Cannot convert Candidate with empty dense_commands via as_dense()')
        merged_prov = dict(provenance or {})
        merged_prov.setdefault('source', 'as_dense')
        return self.with_dense(self.dense_commands, provenance=merged_prov)

    def translate(
        self, entity: str, delta_xyz: Sequence[float] | np.ndarray, *,
        t_range=None, frame: str = 'world', frame_source: str = 'ref', ramp_s: float = 0.05,
    ) -> Candidate:
        fs, r_s, tr = _validate_edit_args(frame_source, ramp_s, t_range, self.window_s)
        delta = np.asarray(delta_xyz, dtype=np.float64).reshape(3)
        if not np.isfinite(delta).all():
            raise ValueError(f'delta_xyz must be finite, got {delta_xyz!r}')
        dense = _copy_mutable_dense(self.dense_commands)
        pos = dense.get('wrist_position_world_m')
        if not isinstance(pos, np.ndarray) or pos.ndim != 3:
            raise ValueError('Candidate dense_commands has no 3D wrist_position_world_m')
        slot = self._resolve_mocap_slot(entity, dense)
        times_s = self._command_times(dense)
        w = _window_ramp_weights(times_s, tr, r_s)
        _, rots = self._resolve_frame(frame, fs, times_s)
        pos[:, slot, :] += w[:, None] * np.einsum('tij,j->ti', rots, delta)
        rec = dict(op='translate', entity=str(entity), delta_xyz=[round(float(x), 6) for x in delta], frame=str(frame), frame_source=fs, t_range=[round(tr[0], 6), round(tr[1], 6)], ramp_s=round(r_s, 6))
        self._emit_log(f"[edit] translate({entity}, delta={[round(float(x), 4) for x in delta]}, t=[{tr[0]:.3f},{tr[1]:.3f}]s)")
        return self.with_dense(dense, edit_record=rec)

    def rotate(
        self, entity: str, rotvec: Sequence[float] | np.ndarray, *,
        pivot=None, t_range=None, frame: str = 'world', frame_source: str = 'ref', ramp_s: float = 0.05,
    ) -> Candidate:
        fs, r_s, tr = _validate_edit_args(frame_source, ramp_s, t_range, self.window_s)
        rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
        if not np.isfinite(rv).all():
            raise ValueError(f'rotvec must be finite, got {rotvec!r}')
        piv = np.asarray(pivot, dtype=np.float64).reshape(3) if pivot is not None else None
        if piv is not None and not np.isfinite(piv).all():
            raise ValueError(f'pivot must be finite, got {pivot!r}')
        dense = _copy_mutable_dense(self.dense_commands)
        quat, pos = dense.get('wrist_quaternion_wxyz'), dense.get('wrist_position_world_m')
        if not isinstance(quat, np.ndarray) or quat.ndim != 3:
            raise ValueError('Candidate dense_commands has no 3D wrist_quaternion_wxyz')
        slot = self._resolve_mocap_slot(entity, dense)
        times_s = self._command_times(dense)
        w = _window_ramp_weights(times_s, tr, r_s)
        origins, rots = self._resolve_frame(frame, fs, times_s)
        rv_w = np.einsum('tij,j->ti', rots, rv) * w[:, None]
        dq = rotvec_to_quat_wxyz(rv_w)
        quat[:, slot, :] = quat_mul_wxyz(dq, quat[:, slot, :])
        if piv is not None and isinstance(pos, np.ndarray) and pos.ndim == 3:
            piv_w = origins + np.einsum('tij,j->ti', rots, piv)
            pos[:, slot, :] = piv_w + np.einsum('tij,tj->ti', quat_wxyz_to_mat3(dq), pos[:, slot, :] - piv_w)
        rec = dict(op='rotate', entity=str(entity), rotvec=[round(float(x), 6) for x in rv], pivot=[round(float(x), 6) for x in piv] if piv is not None else None, frame=str(frame), frame_source=fs, t_range=[round(tr[0], 6), round(tr[1], 6)], ramp_s=round(r_s, 6))
        self._emit_log(f"[edit] rotate({entity}, rotvec={[round(float(x), 4) for x in rv]}, t=[{tr[0]:.3f},{tr[1]:.3f}]s)")
        return self.with_dense(dense, edit_record=rec)

    def set_pose(
        self, entity: str, target_poses: Any, *,
        t_range=None, frame: str = 'world', frame_source: str = 'ref', ramp_s: float = 0.05,
    ) -> Candidate:
        fs, r_s, tr = _validate_edit_args(frame_source, ramp_s, t_range, self.window_s)
        tgt_p_in, tgt_q_in = _coerce_target_poses(target_poses)
        dense = _copy_mutable_dense(self.dense_commands)
        pos, quat = dense.get('wrist_position_world_m'), dense.get('wrist_quaternion_wxyz')
        if not isinstance(pos, np.ndarray) or pos.ndim != 3 or not isinstance(quat, np.ndarray) or quat.ndim != 3:
            raise ValueError('Candidate dense_commands missing wrist arrays')
        slot = self._resolve_mocap_slot(entity, dense)
        times_s = self._command_times(dense)
        T, M = len(times_s), len(tgt_p_in)
        w = _window_ramp_weights(times_s, tr, r_s)
        in_range_idx = np.flatnonzero((times_s >= tr[0] - 1e-12) & (times_s <= tr[1] + 1e-12))

        if M == 1:
            tgt_p_local, tgt_q_local = np.broadcast_to(tgt_p_in, (T, 3)).copy(), np.broadcast_to(tgt_q_in, (T, 4)).copy()
        elif M == T:
            tgt_p_local, tgt_q_local = tgt_p_in.copy(), tgt_q_in.copy()
        elif M == len(in_range_idx):
            tgt_p_local = np.zeros((T, 3), dtype=np.float64)
            tgt_q_local = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1))
            tgt_p_local[in_range_idx], tgt_q_local[in_range_idx] = tgt_p_in, tgt_q_in
        else:
            raise ValueError(f'target_poses length ({M}) must be 1, {T}, or {len(in_range_idx)}')

        if str(frame).strip().lower() == 'world':
            tgt_p_w, tgt_q_w = tgt_p_local, tgt_q_local
        else:
            origins, rots = self._resolve_frame(frame, fs, times_s)
            tgt_p_w = origins + np.einsum('tij,tj->ti', rots, tgt_p_local)
            tgt_q_w = quat_mul_wxyz(np.stack([mat3_to_quat_wxyz(rots[i]) for i in range(T)], axis=0), tgt_q_local) if T > 0 else tgt_q_local

        pos[:, slot, :] = (1.0 - w[:, None]) * pos[:, slot, :] + w[:, None] * tgt_p_w
        quat[:, slot, :] = quat_slerp_wxyz(quat[:, slot, :], tgt_q_w, w)
        rec = dict(op='set_pose', entity=str(entity), n_poses=int(M), frame=str(frame), frame_source=fs, t_range=[round(tr[0], 6), round(tr[1], 6)], ramp_s=round(r_s, 6))
        self._emit_log(f"[edit] set_pose({entity}, n_poses={M}, t=[{tr[0]:.3f},{tr[1]:.3f}]s)")
        return self.with_dense(dense, edit_record=rec)

    def _resolve_actuator_indices_fallback(self, target: Any, dense: Mapping[str, Any]) -> tuple[list[int], list[str]]:
        if self._runtime_hook is not None and callable(getattr(self._runtime_hook, 'resolve_actuator_indices', None)):
            return self._runtime_hook.resolve_actuator_indices(target, dense)
        ctrl = dense.get('actuator_target')
        nu = int(ctrl.shape[1]) if isinstance(ctrl, np.ndarray) and ctrl.ndim == 2 else 0
        act_names = list(_as_iterable(dense.get('actuator_names')))
        jnt_names = list(_as_iterable(dense.get('joint_names')))
        if isinstance(target, (int, np.integer)) and not isinstance(target, bool):
            idx = int(target)
            if not (0 <= idx < nu):
                raise IndexError(f'actuator slot {idx} out of range [0, {nu})')
            lbl = act_names[idx] if idx < len(act_names) else (jnt_names[idx] if idx < len(jnt_names) else str(idx))
            return [idx], [str(lbl)]
        if isinstance(target, str):
            tl = target.strip().lower()
            if tl == 'all':
                return list(range(nu)), [str(act_names[i] if i < len(act_names) else i) for i in range(nu)]
            matches = [
                i for i in range(nu)
                if tl in (act_names[i].lower() if i < len(act_names) else '') or tl in (jnt_names[i].lower() if i < len(jnt_names) else '')
            ]
            if matches:
                return matches, [str(act_names[i] if i < len(act_names) else i) for i in matches]
            raise KeyError(f'Unknown actuator/joint target {target!r}')
        if isinstance(target, Sequence):
            aids, lbls = [], []
            for item in target:
                s_ids, s_lbls = self._resolve_actuator_indices_fallback(item, dense)
                for sid, slbl in zip(s_ids, s_lbls):
                    if sid not in aids:
                        aids.append(sid)
                        lbls.append(slbl)
            return aids, lbls
        raise TypeError(f'Unsupported joint target type {type(target).__name__}')

    def _edit_joints(self, op: str, target: Any, values: Any, *, t_range=None, ramp_s: float = 0.05) -> Candidate:
        _, r_s, tr = _validate_edit_args('ref', ramp_s, t_range, self.window_s)
        dense = _copy_mutable_dense(self.dense_commands)
        act_ids, labels = self._resolve_actuator_indices_fallback(target, dense)
        val_arr = np.asarray(values, dtype=np.float64)
        vec = np.full((len(act_ids),), float(val_arr), dtype=np.float64) if val_arr.ndim == 0 else val_arr.reshape(-1)
        if len(vec) != len(act_ids) or not np.isfinite(vec).all():
            raise ValueError(f'{op} values must be finite and length 1 or {len(act_ids)}')
        w = _window_ramp_weights(self._command_times(dense), tr, r_s)
        ctrl = dense['actuator_target']
        if op == 'add_joints':
            ctrl[:, act_ids] = ctrl[:, act_ids] + w[:, None] * vec[None, :]
        else:
            ctrl[:, act_ids] = (1.0 - w[:, None]) * ctrl[:, act_ids] + w[:, None] * vec[None, :]
        rec = dict(op=op, target=str(target) if isinstance(target, str) else list(labels), actuator_count=len(act_ids), t_range=[round(tr[0], 6), round(tr[1], 6)], ramp_s=round(r_s, 6))
        self._emit_log(f"[edit] {op}({target!r}, n={len(act_ids)}, t=[{tr[0]:.3f},{tr[1]:.3f}]s)")
        return self.with_dense(dense, edit_record=rec)

    def add_joints(self, target: Any, delta_rad: float | Sequence[float] | np.ndarray, *, t_range=None, ramp_s: float = 0.05) -> Candidate:
        return self._edit_joints('add_joints', target, delta_rad, t_range=t_range, ramp_s=ramp_s)

    def set_joints(self, target: Any, values_rad: float | Sequence[float] | np.ndarray, *, t_range=None, ramp_s: float = 0.05) -> Candidate:
        return self._edit_joints('set_joints', target, values_rad, t_range=t_range, ramp_s=ramp_s)

    def edit_window(
        self,
        t_range: Sequence[float] | None = None,
        ramp_s: float = 0.05,
        wrist_delta: Mapping[str, Any] | None = None,
        joint_delta: Mapping[str, Any] | None = None,
    ) -> Any:
        """Apply smooth-ramped wrist and/or chain-joint deltas over ``t_range``; returns ``EditOutcome``."""
        from ._primitives import edit_candidate_window
        return edit_candidate_window(self, t_range=t_range, ramp_s=ramp_s, wrist_delta=wrist_delta, joint_delta=joint_delta)

    def blend_window(
        self,
        other: Any,
        t_range: Sequence[float] | None = None,
        alpha: float = 1.0,
        ramp_s: float = 0.05,
        scope: Any = 'all',
    ) -> Any:
        """Smoothly blend ``self`` toward ``other`` (Candidate/'base'/'video') over ``t_range``; returns ``EditOutcome``."""
        from ._primitives import blend_candidate_window
        return blend_candidate_window(self, other, t_range=t_range, alpha=alpha, ramp_s=ramp_s, scope=scope)

    def __repr__(self) -> str:
        w0, w1 = self.window_s
        return f"Candidate(base={self.base_cid!r}, generator={self.generator_id!r}, rep={self.representation!r}, tail={self.tail_mode!r}, win=[{w0:.2f},{w1:.2f}]s, edits={len(self.edits)})"


__all__ = [
    'BatchResult',
    'Candidate',
    'RolloutResult',
    'UNMEASURED',
    'VALID_FRAME_SOURCES',
    'VALID_GENERATOR_IDS',
    'VALID_REPRESENTATIONS',
    'VALID_TAIL_MODES',
    'apply_tail_policy',
    'format_contact_telemetry_summary',
    'format_drift_summary',
    'format_failure',
    'format_finger_contact_ratios',
    'format_force_summary',
    'format_smoothness_summary',
    'freeze_readonly',
    'resolve_failure_info',
    'unfreeze_for_json',
]
