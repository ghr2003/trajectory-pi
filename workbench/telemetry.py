"""Single-truth physics, SO(3) kinematics, contact/slip, and slice telemetry."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ._contact_telemetry import (
    HandContactAccumulator,
    _compute_contact_telemetry_core,
    _normalize_contact_owner,
    build_contact_lookup,
)
from ._step_series import (
    _extract_object_poses_from_rows,
    _has_valid_contact_offsets,
    build_candidate_step_series,
    load_step_series,
    save_step_series_npz,
    slice_step_series_and_compute_telemetry,
    slice_step_series_range,
    slice_step_series_window,
    slice_step_series_window_and_compute_telemetry,
)
from .candidate import UNMEASURED, _STATIC_ENV_OWNERS, unfreeze_for_json
from .kinematics_math import (
    Pose,
    mat3_to_quat_wxyz,
    quat_angle_diff_rad,
    quat_hemisphere_align,
    quat_normalize_wxyz,
    quat_rotvec_diff_wxyz,
    quat_slerp_wxyz,
)


def _safe_stat_peak_p99(values: np.ndarray) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    fin = values[np.isfinite(values)]
    if fin.size == 0:
        return None, None
    return round(float(np.max(fin)), 6), round(float(np.percentile(fin, 99.0)), 6)


def _mat4_to_pos_quat_wxyz(m4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(m4, dtype=np.float64).reshape(4, 4)
    return m[:3, 3].copy(), mat3_to_quat_wxyz(m[:3, :3])


@dataclass(frozen=True)
class HandReferenceTrack:
    """Single-truth hand reference trajectory over window timestamps."""

    hand_name: str
    times_s: np.ndarray
    pos_world_m: np.ndarray
    quat_wxyz: np.ndarray
    joints_rad: np.ndarray | None = None
    joint_names: tuple[str, ...] = ()
    actuator_names: tuple[str, ...] = ()
    actuator_ids: np.ndarray | None = None
    source_priority: str = 'reference'
    hand_path_length_m: np.ndarray | None = None

    def __post_init__(self) -> None:
        t = np.asarray(self.times_s, dtype=np.float64).reshape(-1).copy()
        p = np.asarray(self.pos_world_m, dtype=np.float64).reshape(-1, 3).copy()
        q = quat_hemisphere_align(quat_normalize_wxyz(np.asarray(self.quat_wxyz, dtype=np.float64).reshape(-1, 4)))
        if len(p) != len(t) or len(q) != len(t):
            raise ValueError(f'HandReferenceTrack length mismatch: len(t)={len(t)}, pos={p.shape}, quat={q.shape}')
        j = np.asarray(self.joints_rad, dtype=np.float64).copy() if self.joints_rad is not None else None
        aids = np.asarray(self.actuator_ids, dtype=np.int32).reshape(-1).copy() if self.actuator_ids is not None else None
        if self.hand_path_length_m is not None:
            pl = np.asarray(self.hand_path_length_m, dtype=np.float64).reshape(-1).copy()
        elif len(p) >= 1:
            diffs = np.linalg.norm(np.diff(p, axis=0), axis=-1)
            pl = np.concatenate([np.zeros((1,), dtype=np.float64), np.cumsum(np.where(np.isfinite(diffs), diffs, 0.0))])
        else:
            pl = np.zeros((0,), dtype=np.float64)
        for arr in (t, p, q, j, aids, pl):
            if isinstance(arr, np.ndarray):
                arr.flags.writeable = False
        object.__setattr__(self, 'times_s', t)
        object.__setattr__(self, 'pos_world_m', p)
        object.__setattr__(self, 'quat_wxyz', q)
        object.__setattr__(self, 'joints_rad', j)
        object.__setattr__(self, 'joint_names', tuple(str(x) for x in self.joint_names))
        object.__setattr__(self, 'actuator_names', tuple(str(x) for x in self.actuator_names))
        object.__setattr__(self, 'actuator_ids', aids)
        object.__setattr__(self, 'hand_path_length_m', pl)

    @property
    def side(self) -> str:
        return self.hand_name

    @property
    def pose7_wxyz(self) -> np.ndarray:
        out = np.column_stack((self.pos_world_m, self.quat_wxyz))
        out.flags.writeable = False
        return out

    def sample(self, query_times_s: Sequence[float] | np.ndarray) -> dict[str, np.ndarray | None]:
        """Vectorized linear/SLERP interpolation onto arbitrary monotonically ordered query times."""
        qt = np.asarray(query_times_s, dtype=np.float64).reshape(-1)
        if qt.size == 0 or self.times_s.size == 0:
            return dict(
                times_s=qt,
                pos_world_m=np.zeros((qt.size, 3), dtype=np.float64),
                quat_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (qt.size, 1)),
                joints_rad=None,
                hand_path_length_m=np.zeros((qt.size,), dtype=np.float64),
            )
        rt = self.times_s
        if rt.size == 1:
            pos_out = np.broadcast_to(self.pos_world_m[:1], (qt.size, 3)).copy()
            quat_out = np.broadcast_to(self.quat_wxyz[:1], (qt.size, 4)).copy()
            pl_out = np.broadcast_to(self.hand_path_length_m[:1], (qt.size,)).copy() if self.hand_path_length_m is not None else np.zeros((qt.size,), dtype=np.float64)
            j_out = np.broadcast_to(self.joints_rad[:1], (qt.size, self.joints_rad.shape[1])).copy() if (self.joints_rad is not None and self.joints_rad.ndim == 2) else None
            return dict(times_s=qt, pos_world_m=pos_out, quat_wxyz=quat_out, joints_rad=j_out, hand_path_length_m=pl_out)

        clamped = np.clip(qt, rt[0], rt[-1])
        pos_out = np.stack([np.interp(clamped, rt, self.pos_world_m[:, d]) for d in range(3)], axis=-1)
        right = np.clip(np.searchsorted(rt, clamped, side='right'), 1, len(rt) - 1)
        left = right - 1
        denom = rt[right] - rt[left]
        u = np.where(denom > 1e-12, np.clip((clamped - rt[left]) / np.where(denom > 1e-12, denom, 1.0), 0.0, 1.0), 0.0)
        quat_out = quat_hemisphere_align(quat_slerp_wxyz(self.quat_wxyz[left], self.quat_wxyz[right], u))
        pl_out = np.interp(clamped, rt, self.hand_path_length_m) if self.hand_path_length_m is not None and len(self.hand_path_length_m) == len(rt) else np.zeros((qt.size,), dtype=np.float64)
        j_out = None
        if self.joints_rad is not None and self.joints_rad.ndim == 2 and len(self.joints_rad) == len(rt):
            if self.joints_rad.shape[1] == 0:
                j_out = np.empty((qt.size, 0), dtype=np.float64)
            else:
                j_out = np.stack([np.interp(clamped, rt, self.joints_rad[:, d]) for d in range(self.joints_rad.shape[1])], axis=-1)
        return dict(times_s=qt, pos_world_m=pos_out, quat_wxyz=quat_out, joints_rad=j_out, hand_path_length_m=pl_out)

    def pose_at(self, t_s: float) -> Pose:
        s = self.sample([float(t_s)])
        return Pose(pos=s['pos_world_m'][0], quat=s['quat_wxyz'][0])

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'hand_name': self.hand_name,
            'times_s': self.times_s,
            'pos': self.pos_world_m,
            'pos_world_m': self.pos_world_m,
            'quat_wxyz': self.quat_wxyz,
            'pose7_wxyz': self.pose7_wxyz,
            'joint_names': self.joint_names,
            'actuator_names': self.actuator_names,
            'source_priority': self.source_priority,
        }
        if self.joints_rad is not None:
            out['joints_rad'] = self.joints_rad
        if self.hand_path_length_m is not None:
            out['hand_path_length_m'] = self.hand_path_length_m
        if self.actuator_ids is not None:
            out['actuator_ids'] = self.actuator_ids
        return out

    def keys(self) -> tuple[str, ...]:
        return tuple(self.to_dict().keys())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()

    def __getitem__(self, key: str) -> Any:
        d = self.to_dict()
        if key not in d:
            raise KeyError(key)
        return d[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def sample_hand_reference_track(
    source: Any,
    hand_name: str,
    times_s: Sequence[float] | np.ndarray,
    *,
    source_priority: str = 'reference',
    prefer_video: bool = False,
) -> HandReferenceTrack | None:
    """Build and sample a ``HandReferenceTrack`` from a track mapping, dense dict, or Scene.

    When ``prefer_video=True`` and ``source`` is a Scene, extracts strictly from
    ``source.roots_video`` / ``source.q_video`` and returns ``None`` if absent
    (never silently falling back to Stage-3 ``source.roots``).
    """
    qt = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if isinstance(source, HandReferenceTrack):
        s = source.sample(qt)
        eff_sp = str(source_priority) if (source_priority and source_priority != 'reference') else source.source_priority
        return HandReferenceTrack(
            hand_name=source.hand_name,
            times_s=qt,
            pos_world_m=s['pos_world_m'],
            quat_wxyz=s['quat_wxyz'],
            joints_rad=s['joints_rad'],
            joint_names=source.joint_names,
            actuator_names=source.actuator_names,
            actuator_ids=source.actuator_ids,
            source_priority=eff_sp,
            hand_path_length_m=s['hand_path_length_m'],
        )
    if isinstance(source, Mapping):
        rt_raw = source.get('times_s')
        if rt_raw is None:
            rt_raw = source.get('reference_times_s')
        if rt_raw is None:
            rt_raw = source.get('reference_time_s')
        if rt_raw is None:
            return None
        rt = np.asarray(rt_raw, dtype=np.float64).reshape(-1)
        if rt.size == 0:
            return None
        if source.get('pose7_wxyz') is not None:
            p7 = np.asarray(source['pose7_wxyz'], dtype=np.float64)
            rp, rq = p7[:, :3], p7[:, 3:7]
        else:
            rp_raw = source.get('pos_world_m')
            if rp_raw is None:
                rp_raw = source.get('pos')
            rq_raw = source.get('quat_wxyz')
            if rq_raw is None:
                rq_raw = source.get('quat')
            if rp_raw is None or rq_raw is None:
                return None
            rp = np.asarray(rp_raw, dtype=np.float64).reshape(rt.size, 3)
            rq = np.asarray(rq_raw, dtype=np.float64).reshape(rt.size, 4)
        joints = np.asarray(source['joints_rad'], dtype=np.float64) if source.get('joints_rad') is not None else None
        eff_sp = (
            str(source_priority)
            if (source_priority and source_priority != 'reference')
            else str(source.get('source_priority') or 'reference')
        )
        base_trk = HandReferenceTrack(
            hand_name=str(hand_name),
            times_s=rt,
            pos_world_m=rp,
            quat_wxyz=rq,
            joints_rad=joints,
            joint_names=tuple(source.get('joint_names') or ()),
            actuator_names=tuple(source.get('actuator_names') or ()),
            source_priority=eff_sp,
        )
        return sample_hand_reference_track(base_trk, hand_name, qt, source_priority=base_trk.source_priority)

    # Real M0 core.sim.bimanual.Scene introspection: (roots, q, t, b)
    scene_t = getattr(source, 't', None)
    binding = getattr(source, 'b', None)
    if scene_t is not None and binding is not None and hasattr(binding, 'hands'):
        rt = np.asarray(scene_t, dtype=np.float64).reshape(-1)
        if rt.size == 0:
            return None
        slot: int | None = None
        hand_entry: Mapping[str, Any] | None = None
        scene_hands = getattr(source, 'hands', None)
        if isinstance(scene_hands, Mapping) and hand_name in scene_hands:
            slot = int(scene_hands[hand_name])
        if isinstance(binding.hands, Mapping) and hand_name in binding.hands:
            hand_entry = binding.hands[hand_name]
            if slot is None and isinstance(hand_entry, Mapping) and 'slot' in hand_entry:
                slot = int(hand_entry['slot'])
        elif isinstance(binding.hands, (list, tuple)):
            for idx_h, h in enumerate(binding.hands):
                if isinstance(h, Mapping) and str(h.get('side')) == hand_name:
                    hand_entry = h
                    if slot is None:
                        slot = idx_h
                    break

        if isinstance(hand_entry, Mapping) and slot is not None:
            if prefer_video:
                base_vid = extract_scene_video_hand_track(
                    source,
                    hand_name=str(hand_name),
                    slot=int(slot),
                    hand_entry=hand_entry,
                    times_s=rt,
                    source_priority=source_priority,
                )
                if base_vid is None:
                    return None
                return sample_hand_reference_track(base_vid, hand_name, qt, source_priority=source_priority)

            aids_b = getattr(binding, 'aids', None)
            rp: np.ndarray | None = None
            rq: np.ndarray | None = None
            root_t = rt
            roots = getattr(source, 'roots', None)
            scene_q = getattr(source, 'q', None)
            if isinstance(roots, (list, tuple)) and 0 <= slot < len(roots):
                sampler = roots[slot]
                s_p = getattr(sampler, 'p', None)
                s_t = getattr(sampler, 't', None)
                if s_p is not None and np.asarray(s_p).ndim == 3 and np.asarray(s_p).shape[1:] == (4, 4):
                    mat_seq = np.asarray(s_p, dtype=np.float64)
                    if s_t is not None and len(s_t) == len(mat_seq):
                        root_t = np.asarray(s_t, dtype=np.float64).reshape(-1)
                elif hasattr(sampler, 'at'):
                    mat_seq = np.stack([np.asarray(sampler.at(float(tv)), dtype=np.float64) for tv in rt], axis=0)
                else:
                    mat_seq = None
                if mat_seq is not None and len(mat_seq) == len(root_t):
                    rp = mat_seq[:, :3, 3]
                    rq = mat3_to_quat_wxyz(mat_seq[:, :3, :3])
            if rp is None and getattr(source, 'clip', None) is not None:
                clip = source.clip
                wrists = getattr(clip, 'wrists', None)
                if wrists is not None and 0 <= slot < wrists.shape[1]:
                    rp = np.asarray(wrists[:, slot, :3, 3], dtype=np.float64)
                    rq = mat3_to_quat_wxyz(np.asarray(wrists[:, slot, :3, :3], dtype=np.float64))
                    scene_q = getattr(clip, 'q', scene_q)

            if rp is not None and rq is not None:
                j_slice = hand_entry.get('slice')
                j_arr: np.ndarray | None = None
                if scene_q is not None and isinstance(j_slice, slice):
                    try:
                        q_mat = np.asarray(scene_q, dtype=np.float64)
                    except (TypeError, ValueError):
                        q_mat = None
                    if q_mat is not None and q_mat.ndim == 2 and len(q_mat) == len(rt):
                        sliced = q_mat[:, j_slice]
                        if sliced.ndim == 2 and sliced.shape[1] > 0 and np.all(np.isfinite(sliced)):
                            j_arr = sliced
                act_ids: np.ndarray | None = None
                if hand_entry.get('aids') is not None:
                    act_ids = np.asarray(hand_entry['aids'], dtype=np.int32).reshape(-1)
                elif aids_b is not None and isinstance(j_slice, slice):
                    act_ids = np.asarray(aids_b[j_slice], dtype=np.int32).reshape(-1)
                model = getattr(source, 'm', None)
                act_names: tuple[str, ...] = tuple(hand_entry.get('actuator_names') or ())
                if not act_names and model is not None and act_ids is not None:
                    act_names = tuple(str(model.actuator(int(aid)).name) for aid in act_ids)
                base_trk = HandReferenceTrack(
                    hand_name=str(hand_name),
                    times_s=root_t,
                    pos_world_m=rp,
                    quat_wxyz=rq,
                    joints_rad=j_arr,
                    joint_names=tuple(hand_entry.get('joint_names') or ()),
                    actuator_names=act_names,
                    actuator_ids=act_ids,
                    source_priority=source_priority,
                )
                return sample_hand_reference_track(base_trk, hand_name, qt, source_priority=source_priority)
    return None


def extract_scene_video_hand_track(
    source: Any,
    *,
    hand_name: str,
    slot: int,
    hand_entry: Mapping[str, Any],
    times_s: Sequence[float] | np.ndarray | None = None,
    source_priority: str = 'raw_video_reference',
) -> HandReferenceTrack | None:
    """Single-authority validated extractor for one hand from ``scene.roots_video`` / ``scene.q_video``.

    Strictly returns ``None`` when ``roots_video`` is absent, malformed, non-finite,
    or ``slot`` is out of bounds; never falls back to Stage-3 ``scene.roots``.
    """
    roots_v = getattr(source, 'roots_video', None)
    if roots_v is None:
        return None
    raw_t = times_s if times_s is not None else getattr(source, 't', None)
    if raw_t is None:
        return None
    try:
        rt = np.asarray(raw_t, dtype=np.float64).reshape(-1)
        rv_np = np.asarray(roots_v, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if rt.size == 0 or not np.all(np.isfinite(rt)):
        return None
    if rt.size > 1 and not np.all(np.diff(rt) > 0.0):
        return None
    if (
        rv_np.ndim != 4
        or rv_np.shape[0] != rt.size
        or slot < 0
        or slot >= rv_np.shape[1]
        or rv_np.shape[-2:] != (4, 4)
        or not np.all(np.isfinite(rv_np[:, slot]))
    ):
        return None

    rp = np.asarray(rv_np[:, slot, :3, 3], dtype=np.float64).copy()
    rq = mat3_to_quat_wxyz(np.asarray(rv_np[:, slot, :3, :3], dtype=np.float64))
    if not np.all(np.isfinite(rq)):
        return None

    j_slice = hand_entry.get('slice')
    j_arr: np.ndarray | None = None
    scene_q = getattr(source, 'q_video', None)
    if scene_q is not None and isinstance(j_slice, slice):
        try:
            q_mat = np.asarray(scene_q, dtype=np.float64)
        except (TypeError, ValueError):
            q_mat = None
        if q_mat is not None and q_mat.ndim == 2 and q_mat.shape[0] == rt.size:
            sliced = q_mat[:, j_slice]
            if sliced.ndim == 2 and sliced.shape[1] > 0 and np.all(np.isfinite(sliced)):
                j_arr = sliced.copy()

    binding = getattr(source, 'b', None)
    aids_b = getattr(binding, 'aids', None)
    act_ids: np.ndarray | None = None
    if hand_entry.get('aids') is not None:
        act_ids = np.asarray(hand_entry['aids'], dtype=np.int32).reshape(-1)
    elif aids_b is not None and isinstance(j_slice, slice):
        act_ids = np.asarray(aids_b[j_slice], dtype=np.int32).reshape(-1)
    model = getattr(source, 'm', None)
    act_names: tuple[str, ...] = tuple(hand_entry.get('actuator_names') or ())
    if not act_names and model is not None and act_ids is not None:
        act_names = tuple(str(model.actuator(int(aid)).name) for aid in act_ids)

    return HandReferenceTrack(
        hand_name=str(hand_name),
        times_s=rt.copy(),
        pos_world_m=rp,
        quat_wxyz=rq,
        joints_rad=j_arr,
        joint_names=tuple(str(n) for n in (hand_entry.get('joint_names') or ())),
        actuator_names=act_names,
        actuator_ids=act_ids,
        source_priority=str(source_priority or 'raw_video_reference'),
    )


def _extract_hand_q_command_from_applied(
    qc_list: Any,
    obs_hands: Mapping[str, Any] | Any,
    hand: str,
    hi: int,
) -> np.ndarray | None:
    """Extract per-hand joint command vector from ``applied_command['q_command']``.

    Supports BOTH:
    - Real ``core/sim/bimanual.py:Scene.run`` flat 1D concatenated vector (sliced by per-hand joint counts
      in ``obs_hands`` insertion order);
    - Nested 2D per-hand sequence ``qc_list[hi]``.
    """
    if not isinstance(qc_list, (list, tuple, np.ndarray)):
        return None
    if isinstance(qc_list, np.ndarray):
        if qc_list.ndim == 2:
            if hi < qc_list.shape[0]:
                arr = np.asarray(qc_list[hi], dtype=np.float64).reshape(-1)
                return arr if arr.size > 0 else None
            return None
        is_nested = False
    else:
        if len(qc_list) == 0:
            return None
        is_nested = isinstance(qc_list[0], (list, tuple, np.ndarray))

    if is_nested:
        if hi < len(qc_list) and qc_list[hi] is not None:
            try:
                arr = np.asarray(qc_list[hi], dtype=np.float64).reshape(-1)
                return arr if arr.size > 0 else None
            except (TypeError, ValueError):
                return None
        return None

    # Flat 1D concatenated vector across all hands in obs_hands order
    try:
        flat = np.asarray(qc_list, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if flat.size == 0:
        return None

    h_keys = list(obs_hands.keys()) if isinstance(obs_hands, Mapping) else []
    if len(h_keys) <= 1:
        return flat

    counts: list[int] = []
    for hk in h_keys:
        oh = obs_hands.get(hk) if isinstance(obs_hands, Mapping) else None
        cnt = 0
        if isinstance(oh, Mapping):
            qa = oh.get('q_actual')
            if isinstance(qa, (list, tuple, np.ndarray)):
                cnt = int(np.asarray(qa).reshape(-1).size)
            elif isinstance(oh.get('joint_names'), (list, tuple)):
                cnt = len(oh['joint_names'])
        counts.append(cnt)

    if hand in h_keys and all(c > 0 for c in counts) and sum(counts) == int(flat.size):
        idx_h = h_keys.index(hand)
        start = sum(counts[:idx_h])
        end = start + counts[idx_h]
        return flat[start:end]
    return None


def _has_finite_numeric_values(raw: Any) -> bool:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, Mapping)):
        return False
    try:
        arr = np.asarray(raw, dtype=np.float64)
        return arr.size > 0 and bool(np.any(np.isfinite(arr)))
    except (TypeError, ValueError):
        if isinstance(raw, (list, tuple)):
            return any(_has_finite_numeric_values(el) for el in raw)
        return False


def _row_has_joint_command(row: Mapping[str, Any]) -> bool:
    if not isinstance(row, Mapping):
        return False
    applied = row.get('applied_command')
    if isinstance(applied, Mapping) and _has_finite_numeric_values(applied.get('q_command')):
        return True
    cmd = row.get('command')
    if isinstance(cmd, Mapping) and isinstance(cmd.get('hands'), Mapping):
        for hv in cmd['hands'].values():
            if isinstance(hv, Mapping) and any(_has_finite_numeric_values(hv.get(k)) for k in ('q_command', 'ctrl', 'joint_targets')):
                return True
    obs = row.get('observation')
    if isinstance(obs, Mapping) and isinstance(obs.get('hands'), Mapping):
        for hv in obs['hands'].values():
            if isinstance(hv, Mapping) and _has_finite_numeric_values(hv.get('q_command')):
                return True
    return False


def _strip_row_commands(row: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out['applied_command'] = None
    out['command'] = None
    obs = out.get('observation')
    if isinstance(obs, Mapping) and isinstance(obs.get('hands'), Mapping):
        new_hands = {}
        for hk, hv in obs['hands'].items():
            if isinstance(hv, Mapping):
                nh = dict(hv)
                nh.pop('q_command', None)
                new_hands[hk] = nh
            else:
                new_hands[hk] = hv
        new_obs = dict(obs)
        new_obs['hands'] = new_hands
        out['observation'] = new_obs
    return out


def _copy_row_commands(dst: Mapping[str, Any], src: Mapping[str, Any]) -> dict[str, Any]:
    out = _strip_row_commands(dst)
    if isinstance(src.get('applied_command'), Mapping):
        out['applied_command'] = copy.deepcopy(dict(src['applied_command']))
    if isinstance(src.get('command'), Mapping):
        out['command'] = copy.deepcopy(dict(src['command']))
    src_obs = src.get('observation')
    dst_obs = out.get('observation')
    if isinstance(src_obs, Mapping) and isinstance(src_obs.get('hands'), Mapping) and isinstance(dst_obs, Mapping) and isinstance(dst_obs.get('hands'), Mapping):
        new_hands = dict(dst_obs['hands'])
        for hk, sh in src_obs['hands'].items():
            if hk in new_hands and isinstance(new_hands[hk], Mapping) and isinstance(sh, Mapping) and sh.get('q_command') is not None:
                nh = dict(new_hands[hk])
                nh['q_command'] = copy.deepcopy(sh['q_command'])
                new_hands[hk] = nh
        new_obs = dict(dst_obs)
        new_obs['hands'] = new_hands
        out['observation'] = new_obs
    return out


def _extract_hand_kinematic_arrays_from_trace(hand: str, T: int, trace_rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray | None]:
    w_qpos_pos = np.full((T, 3), np.nan, dtype=np.float64)
    w_qpos_quat = np.full((T, 4), np.nan, dtype=np.float64)
    w_cmd_pos = np.full((T, 3), np.nan, dtype=np.float64)
    w_cmd_quat = np.full((T, 4), np.nan, dtype=np.float64)
    wrist_force_norm_n = np.full((T,), np.nan, dtype=np.float64)
    wrist_torque_norm_nm = np.full((T,), np.nan, dtype=np.float64)
    jq_by_step: dict[int, np.ndarray] = {}
    jc_by_step: dict[int, np.ndarray] = {}

    for ti, row in enumerate(trace_rows[:T]):
        if not isinstance(row, Mapping):
            continue
        obs_all = row.get('observation') or {}
        obs_hands = obs_all.get('hands') or {}
        obs_h = obs_hands.get(hand) if isinstance(obs_hands, Mapping) else None
        if isinstance(obs_h, Mapping):
            rm4 = obs_h.get('root_pose') if obs_h.get('root_pose') is not None else obs_h.get('root_mat4')
            if rm4 is not None:
                try:
                    a4 = np.asarray(rm4, dtype=np.float64)
                    if a4.shape == (4, 4):
                        w_qpos_pos[ti], w_qpos_quat[ti] = _mat4_to_pos_quat_wxyz(a4)
                except (TypeError, ValueError):
                    pass
            if not np.all(np.isfinite(w_qpos_pos[ti])):
                wp = obs_h.get('wrist_position_world_m')
                if wp is None:
                    wp = obs_h.get('wrist_pos') if obs_h.get('wrist_pos') is not None else obs_h.get('pos')
                if wp is not None and len(wp) >= 3:
                    w_qpos_pos[ti] = np.asarray(wp[:3], dtype=np.float64)
            if not np.all(np.isfinite(w_qpos_quat[ti])):
                wq = obs_h.get('wrist_quaternion_wxyz')
                if wq is None:
                    wq = obs_h.get('wrist_quat_wxyz') if obs_h.get('wrist_quat_wxyz') is not None else obs_h.get('quat_wxyz')
                if wq is not None and len(wq) == 4:
                    w_qpos_quat[ti] = np.asarray(wq, dtype=np.float64)
            qa_raw = obs_h.get('q_actual') if obs_h.get('q_actual') is not None else obs_h.get('qpos')
            if qa_raw is not None:
                try:
                    qa_arr = np.asarray(qa_raw, dtype=np.float64).reshape(-1)
                    if qa_arr.size > 0:
                        jq_by_step[ti] = qa_arr
                except (TypeError, ValueError):
                    pass
            qc_raw = obs_h.get('q_command')
            if qc_raw is not None:
                try:
                    qc_arr = np.asarray(qc_raw, dtype=np.float64).reshape(-1)
                    if qc_arr.size > 0:
                        jc_by_step[ti] = qc_arr
                except (TypeError, ValueError):
                    pass
            ww = obs_h.get('weld_wrench')
            if isinstance(ww, Mapping):
                def _vec3_norm_no_bool(raw_v: Any) -> float | None:
                    if not isinstance(raw_v, (list, tuple, np.ndarray)):
                        return None
                    if isinstance(raw_v, np.ndarray):
                        if raw_v.dtype == np.bool_:
                            return None
                        if raw_v.dtype == object and any(isinstance(el, (bool, np.bool_)) for el in raw_v.flat):
                            return None
                    elif any(isinstance(el, (bool, np.bool_)) for el in raw_v):
                        return None
                    try:
                        arr_v = np.asarray(raw_v, dtype=np.float64)
                    except (TypeError, ValueError):
                        return None
                    if arr_v.shape == (3,) and bool(np.all(np.isfinite(arr_v))):
                        return float(np.linalg.norm(arr_v))
                    return None

                fn_w = ww.get('force_norm_n')
                fn_set = False
                if fn_w is not None and not isinstance(fn_w, (bool, np.bool_)):
                    try:
                        fv = float(fn_w)
                        if math.isfinite(fv):
                            wrist_force_norm_n[ti] = fv
                            fn_set = True
                    except (TypeError, ValueError):
                        pass
                if not fn_set:
                    fn_vec = _vec3_norm_no_bool(ww.get('force_world_n'))
                    if fn_vec is not None:
                        wrist_force_norm_n[ti] = fn_vec
                tn_w = ww.get('torque_norm_nm')
                tn_set = False
                if tn_w is not None and not isinstance(tn_w, (bool, np.bool_)):
                    try:
                        tv = float(tn_w)
                        if math.isfinite(tv):
                            wrist_torque_norm_nm[ti] = tv
                            tn_set = True
                    except (TypeError, ValueError):
                        pass
                if not tn_set:
                    tn_vec = _vec3_norm_no_bool(ww.get('torque_world_nm'))
                    if tn_vec is not None:
                        wrist_torque_norm_nm[ti] = tn_vec

        applied = row.get('applied_command')
        if isinstance(applied, Mapping):
            h_keys = list(obs_hands.keys()) if isinstance(obs_hands, Mapping) else []
            hi = h_keys.index(hand) if hand in h_keys else 0
            wp_list = applied.get('wrist_position_world_m')
            wq_list = applied.get('wrist_quaternion_wxyz')
            rp_list = applied.get('root_pose')
            qc_list = applied.get('q_command')
            if not np.all(np.isfinite(w_cmd_pos[ti])):
                if isinstance(wp_list, (list, tuple, np.ndarray)) and hi < len(wp_list) and wp_list[hi] is not None:
                    w_cmd_pos[ti] = np.asarray(wp_list[hi][:3], dtype=np.float64)
                elif isinstance(rp_list, (list, tuple, np.ndarray)) and hi < len(rp_list) and rp_list[hi] is not None:
                    try:
                        m4c = np.asarray(rp_list[hi], dtype=np.float64)
                        if m4c.shape == (4, 4):
                            w_cmd_pos[ti] = m4c[:3, 3]
                    except (TypeError, ValueError):
                        pass
            if not np.all(np.isfinite(w_cmd_quat[ti])):
                if isinstance(wq_list, (list, tuple, np.ndarray)) and hi < len(wq_list) and wq_list[hi] is not None:
                    w_cmd_quat[ti] = np.asarray(wq_list[hi], dtype=np.float64)
                elif isinstance(rp_list, (list, tuple, np.ndarray)) and hi < len(rp_list) and rp_list[hi] is not None:
                    try:
                        m4c = np.asarray(rp_list[hi], dtype=np.float64)
                        if m4c.shape == (4, 4):
                            w_cmd_quat[ti] = _mat4_to_pos_quat_wxyz(m4c)[1]
                    except (TypeError, ValueError):
                        pass
            if ti not in jc_by_step and qc_list is not None:
                qc_arr = _extract_hand_q_command_from_applied(qc_list, obs_hands, hand, hi)
                if qc_arr is not None and qc_arr.size > 0:
                    jc_by_step[ti] = qc_arr

        cmd = row.get('command')
        if isinstance(cmd, Mapping):
            ch = (cmd.get('hands') or {}).get(hand) if isinstance(cmd.get('hands'), Mapping) else None
            wh = (cmd.get('wrist_targets') or {}).get(hand) if isinstance(cmd.get('wrist_targets'), Mapping) else None
            if not np.all(np.isfinite(w_cmd_pos[ti])):
                cp = None
                if isinstance(ch, Mapping):
                    for _k in ('wrist_position_world_m', 'wrist_pos', 'pos'):
                        if ch.get(_k) is not None:
                            cp = ch.get(_k)
                            break
                if cp is None and isinstance(wh, Mapping):
                    cp = wh.get('pos')
                if cp is not None and len(cp) >= 3:
                    w_cmd_pos[ti] = np.asarray(cp[:3], dtype=np.float64)
            if not np.all(np.isfinite(w_cmd_quat[ti])):
                cq = None
                if isinstance(ch, Mapping):
                    for _k in ('wrist_quaternion_wxyz', 'wrist_quat_wxyz', 'quat_wxyz'):
                        if ch.get(_k) is not None:
                            cq = ch.get(_k)
                            break
                if cq is None and isinstance(wh, Mapping):
                    cq = wh.get('quat_wxyz')
                if cq is not None and len(cq) == 4:
                    w_cmd_quat[ti] = np.asarray(cq, dtype=np.float64)
            if ti not in jc_by_step and isinstance(ch, Mapping):
                hc_raw = None
                for _k in ('q_command', 'ctrl', 'joint_targets'):
                    if ch.get(_k) is not None:
                        hc_raw = ch.get(_k)
                        break
                if hc_raw is not None:
                    try:
                        hc_arr = np.asarray(hc_raw, dtype=np.float64).reshape(-1)
                        if hc_arr.size > 0:
                            jc_by_step[ti] = hc_arr
                    except (TypeError, ValueError):
                        pass

    def _assemble(by_step: dict[int, np.ndarray]) -> np.ndarray | None:
        if not by_step:
            return None
        dims: dict[int, int] = {}
        for arr in by_step.values():
            dims[int(arr.size)] = dims.get(int(arr.size), 0) + 1
        target_dim = max(dims.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if target_dim <= 0:
            return None
        mat = np.full((T, target_dim), np.nan, dtype=np.float64)
        for s_i, arr in by_step.items():
            if int(arr.size) == target_dim and 0 <= int(s_i) < T:
                mat[int(s_i)] = arr
        return mat

    return dict(
        wrist_qpos_pos=w_qpos_pos,
        wrist_qpos_quat=w_qpos_quat,
        joint_qpos=_assemble(jq_by_step),
        wrist_cmd_pos=w_cmd_pos,
        wrist_cmd_quat=w_cmd_quat,
        joint_cmd=_assemble(jc_by_step),
        wrist_force_norm_n=wrist_force_norm_n,
        wrist_torque_norm_nm=wrist_torque_norm_nm,
    )


def _kinematic_window_metrics(
    times_s: np.ndarray,
    kin: Mapping[str, np.ndarray | None],
    mask: np.ndarray,
    *,
    reference_times_s: np.ndarray | None = None,
    native_steps: np.ndarray | None = None,
    joint_names: Sequence[str] | None = None,
    seam_steps: set[int] | None = None,
) -> dict[str, Any]:
    sub_idx = np.flatnonzero(mask)
    if sub_idx.size < 2:
        return {}
    t_sub = times_s[sub_idx]
    ref_arr = reference_times_s if (reference_times_s is not None and len(reference_times_s) == len(times_s)) else times_s
    nat_arr = native_steps if (native_steps is not None and len(native_steps) == len(times_s)) else np.arange(len(times_s), dtype=np.int64)
    jnames_list = [str(n) for n in (joint_names or ())]
    dt = np.diff(t_sub)
    valid_dt = np.isfinite(dt) & (dt > 1e-12)
    out: dict[str, Any] = {}

    def _pose_deriv(pos_arr: np.ndarray | None, quat_arr: np.ndarray | None, prefix: str) -> None:
        if pos_arr is not None:
            p = pos_arr[sub_idx]
            p_fin = np.all(np.isfinite(p[:-1]), axis=-1) & np.all(np.isfinite(p[1:]), axis=-1) & valid_dt
            if np.any(p_fin):
                dp = p[1:] - p[:-1]
                vel_vec = np.full_like(dp, np.nan)
                vel_vec[p_fin] = dp[p_fin] / dt[p_fin, None]
                spd = np.linalg.norm(vel_vec, axis=-1)
                pk_v, p99_v = _safe_stat_peak_p99(spd[p_fin])
                out[f'{prefix}_lin_vel_peak_m_s'] = pk_v
                out[f'{prefix}_lin_vel_p99_m_s'] = p99_v
                if t_sub.size >= 3:
                    dt_avg = 0.5 * (dt[:-1] + dt[1:])
                    acc_ok = p_fin[:-1] & p_fin[1:] & np.isfinite(dt_avg) & (dt_avg > 1e-12)
                    if np.any(acc_ok):
                        dv = vel_vec[1:][acc_ok] - vel_vec[:-1][acc_ok]
                        acc_mag = np.linalg.norm(dv / dt_avg[acc_ok, None], axis=-1)
                        pk_a, p99_a = _safe_stat_peak_p99(acc_mag)
                        out[f'{prefix}_lin_acc_peak_m_s2'] = pk_a
                        out[f'{prefix}_lin_acc_p99_m_s2'] = p99_a
        if quat_arr is not None:
            q = quat_arr[sub_idx]
            n_prev = np.linalg.norm(q[:-1], axis=-1)
            n_next = np.linalg.norm(q[1:], axis=-1)
            q_fin = (
                np.all(np.isfinite(q[:-1]), axis=-1)
                & np.all(np.isfinite(q[1:]), axis=-1)
                & (n_prev > 1e-12)
                & (n_next > 1e-12)
                & valid_dt
            )
            if np.any(q_fin):
                omega_vec = np.full((t_sub.size - 1, 3), np.nan, dtype=np.float64)
                ang_vel = np.full((t_sub.size - 1,), np.nan, dtype=np.float64)
                drv = quat_rotvec_diff_wxyz(q[:-1][q_fin], q[1:][q_fin])
                omega_vec[q_fin] = drv / dt[q_fin, None]
                ang_vel[q_fin] = np.linalg.norm(omega_vec[q_fin], axis=-1)
                pk_wv, p99_wv = _safe_stat_peak_p99(ang_vel[q_fin])
                out[f'{prefix}_ang_vel_peak_rad_s'] = pk_wv
                out[f'{prefix}_ang_vel_p99_rad_s'] = p99_wv
                if t_sub.size >= 3:
                    dt_avg = 0.5 * (dt[:-1] + dt[1:])
                    a_ok = q_fin[:-1] & q_fin[1:] & np.isfinite(dt_avg) & (dt_avg > 1e-12)
                    if np.any(a_ok):
                        d_omega = omega_vec[1:][a_ok] - omega_vec[:-1][a_ok]
                        ang_acc = np.linalg.norm(d_omega, axis=-1) / dt_avg[a_ok]
                        pk_wa, p99_wa = _safe_stat_peak_p99(ang_acc)
                        out[f'{prefix}_ang_acc_peak_rad_s2'] = pk_wa
                        out[f'{prefix}_ang_acc_p99_rad_s2'] = p99_wa

    def _joint_deriv(j_arr: np.ndarray | None, prefix: str) -> None:
        if j_arr is None or j_arr.ndim != 2 or j_arr.shape[1] == 0:
            return
        q = j_arr[sub_idx]
        # Element-wise finiteness mask so a single NaN joint NEVER suppresses valid spikes on other joints.
        q_fin_2d = np.isfinite(q[:-1]) & np.isfinite(q[1:])
        if not np.any(q_fin_2d):
            return
        raw_delta = np.where(q_fin_2d, np.abs(q[1:] - q[:-1]), -np.inf)
        step_has_fin = np.any(q_fin_2d, axis=-1)
        step_delta = np.max(raw_delta, axis=-1)[step_has_fin]
        pk_sd, p99_sd = _safe_stat_peak_p99(step_delta)
        out[f'{prefix}_step_delta_max_rad'] = pk_sd
        out[f'{prefix}_step_delta_peak_rad'] = pk_sd
        out[f'{prefix}_step_delta_p99_rad'] = p99_sd
        if pk_sd is not None:
            safe_delta = np.where(q_fin_2d, np.abs(q[1:] - q[:-1]), -1.0)
            flat_best = int(np.argmax(safe_delta))
            k_rel, j_best = divmod(flat_best, safe_delta.shape[1])
            from_local = int(sub_idx[k_rel])
            to_local = int(sub_idx[k_rel + 1])
            nat_s = int(nat_arr[to_local])
            is_seam_step = bool(to_local <= 1 or (seam_steps and any(abs(nat_s - ss) <= 1 for ss in seam_steps)))
            j_lbl = jnames_list[j_best] if j_best < len(jnames_list) else f'joint_{j_best}'
            out[f'{prefix}_step_delta_peak'] = dict(
                value_rad=pk_sd,
                p99_rad=p99_sd,
                joint_index=int(j_best),
                joint_name=j_lbl,
                local_step=to_local,
                from_local_step=from_local,
                native_step=nat_s,
                actual_time_s=round(float(times_s[to_local]), 6) if math.isfinite(float(times_s[to_local])) else UNMEASURED,
                reference_time_s=round(float(ref_arr[to_local]), 6) if math.isfinite(float(ref_arr[to_local])) else UNMEASURED,
                is_seam=is_seam_step,
            )

        jv_ok_2d = q_fin_2d & valid_dt[:, None]
        if np.any(jv_ok_2d):
            vel_arr = np.full_like(q[:-1], np.nan)
            vel_arr[jv_ok_2d] = (q[1:] - q[:-1])[jv_ok_2d] / np.broadcast_to(dt[:, None], q[:-1].shape)[jv_ok_2d]
            abs_vel = np.where(jv_ok_2d, np.abs(vel_arr), -np.inf)
            vel_step_has = np.any(jv_ok_2d, axis=-1)
            vel_max = np.max(abs_vel, axis=-1)[vel_step_has]
            pk_jv, p99_jv = _safe_stat_peak_p99(vel_max)
            out[f'{prefix}_vel_peak_rad_s'] = pk_jv
            out[f'{prefix}_vel_p99_rad_s'] = p99_jv
            if t_sub.size >= 3:
                dt_avg = 0.5 * (dt[:-1] + dt[1:])
                dt_avg_ok = np.isfinite(dt_avg) & (dt_avg > 1e-12)
                ja_ok_2d = jv_ok_2d[:-1] & jv_ok_2d[1:] & dt_avg_ok[:, None]
                if np.any(ja_ok_2d):
                    acc_arr = np.full_like(vel_arr[:-1], np.nan)
                    acc_arr[ja_ok_2d] = (vel_arr[1:] - vel_arr[:-1])[ja_ok_2d] / np.broadcast_to(dt_avg[:, None], acc_arr.shape)[ja_ok_2d]
                    abs_acc_inf = np.where(ja_ok_2d, np.abs(acc_arr), -np.inf)
                    acc_step_has = np.any(ja_ok_2d, axis=-1)
                    acc_max = np.max(abs_acc_inf, axis=-1)[acc_step_has]
                    pk_ja, p99_ja = _safe_stat_peak_p99(acc_max)
                    out[f'{prefix}_acc_peak_rad_s2'] = pk_ja
                    out[f'{prefix}_acc_p99_rad_s2'] = p99_ja
                    if pk_ja is not None:
                        safe_acc = np.where(ja_ok_2d, np.abs(acc_arr), -1.0)
                        flat_a = int(np.argmax(safe_acc))
                        k_a, aj_best = divmod(flat_a, safe_acc.shape[1])
                        center_local = int(sub_idx[k_a + 1])
                        nat_a = int(nat_arr[center_local])
                        is_seam_a = bool(center_local <= 1 or (seam_steps and any(abs(nat_a - ss) <= 1 for ss in seam_steps)))
                        aj_lbl = jnames_list[aj_best] if aj_best < len(jnames_list) else f'joint_{aj_best}'
                        out[f'{prefix}_acc_peak'] = dict(
                            value_rad_s2=pk_ja,
                            p99_rad_s2=p99_ja,
                            joint_index=int(aj_best),
                            joint_name=aj_lbl,
                            local_step=center_local,
                            native_step=nat_a,
                            actual_time_s=round(float(times_s[center_local]), 6) if math.isfinite(float(times_s[center_local])) else UNMEASURED,
                            reference_time_s=round(float(ref_arr[center_local]), 6) if math.isfinite(float(ref_arr[center_local])) else UNMEASURED,
                            is_seam=is_seam_a,
                        )

    _pose_deriv(kin.get('wrist_qpos_pos'), kin.get('wrist_qpos_quat'), 'wrist_qpos')
    _pose_deriv(kin.get('wrist_cmd_pos'), kin.get('wrist_cmd_quat'), 'wrist_cmd')
    _joint_deriv(kin.get('joint_qpos'), 'joint_qpos')
    _joint_deriv(kin.get('joint_cmd'), 'joint_cmd')
    return out


def _extract_contract_phase_entries(phase_contract: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(phase_contract, Mapping):
        return []
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, float, float]] = set()
    raw_phases = phase_contract.get('phases') or phase_contract.get('interactions') or ()
    if isinstance(raw_phases, (list, tuple)):
        for p in raw_phases:
            if not isinstance(p, Mapping):
                continue
            b = p.get('reference_times_s') or p.get('time_range_s')
            if not isinstance(b, (list, tuple)) or len(b) != 2:
                continue
            p0, p1 = float(b[0]), float(b[1])
            eid = str(p.get('entity') or p.get('object') or '')
            if isinstance(p.get('hand_interactions'), (list, tuple)):
                for row in p['hand_interactions']:
                    if not isinstance(row, Mapping):
                        continue
                    role_s = str(row.get('role') or '')
                    hand_s = str(row.get('hand') or '')
                    dk = (eid, role_s, hand_s, round(p0, 6), round(p1, 6))
                    if dk in seen:
                        continue
                    seen.add(dk)
                    entries.append(dict(
                        phase_id=str(p.get('phase_id') or p.get('id') or f'{eid}:{role_s}:{hand_s}@{round(p0, 4)}'),
                        role=role_s or None,
                        entity=eid or None,
                        hands=[hand_s] if hand_s else [],
                        reference_times_s=[p0, p1],
                    ))
            else:
                roles_raw = p.get('roles') if isinstance(p.get('roles'), (list, tuple, set)) else (p.get('role'),)
                for r in roles_raw:
                    role_s = str(r) if r is not None else ''
                    hands_l = list(p.get('hands') or ([p['hand']] if p.get('hand') else ()))
                    dk = (eid, role_s, ','.join(str(h) for h in hands_l), round(p0, 6), round(p1, 6))
                    if dk in seen:
                        continue
                    seen.add(dk)
                    entries.append(dict(
                        phase_id=str(p.get('phase_id') or p.get('id') or f'{role_s}@{round(p0, 4)}'),
                        role=role_s or None,
                        entity=eid or None,
                        hands=[str(h) for h in hands_l],
                        reference_times_s=[p0, p1],
                    ))
    entities_map = phase_contract.get('entities')
    if isinstance(entities_map, Mapping):
        for eid, plist in entities_map.items():
            if not isinstance(plist, (list, tuple)):
                continue
            eid_s = str(eid)
            for p in plist:
                if not isinstance(p, Mapping):
                    continue
                b = p.get('reference_times_s') or p.get('time_range_s')
                if not isinstance(b, (list, tuple)) or len(b) != 2:
                    continue
                p0, p1 = float(b[0]), float(b[1])
                if isinstance(p.get('hand_interactions'), (list, tuple)):
                    for row in p['hand_interactions']:
                        if not isinstance(row, Mapping):
                            continue
                        role_s = str(row.get('role') or '')
                        hand_s = str(row.get('hand') or '')
                        dk = (eid_s, role_s, hand_s, round(p0, 6), round(p1, 6))
                        if dk in seen:
                            continue
                        seen.add(dk)
                        entries.append(dict(
                            phase_id=f'{eid_s}:{role_s}:{hand_s}@{round(p0, 4)}',
                            role=role_s or None,
                            entity=eid_s,
                            hands=[hand_s] if hand_s else [],
                            reference_times_s=[p0, p1],
                        ))
                else:
                    roles_raw = p.get('roles') if isinstance(p.get('roles'), (list, tuple, set)) else (p.get('role'),)
                    for r in roles_raw:
                        role_s = str(r) if r is not None else ''
                        hands_l = list(p.get('hands') or ([p['hand']] if p.get('hand') else ()))
                        dk = (eid_s, role_s, ','.join(str(h) for h in hands_l), round(p0, 6), round(p1, 6))
                        if dk in seen:
                            continue
                        seen.add(dk)
                        entries.append(dict(
                            phase_id=str(p.get('phase_id') or p.get('id') or f'{eid_s}:{role_s}@{round(p0, 4)}'),
                            role=role_s or None,
                            entity=eid_s,
                            hands=[str(h) for h in hands_l],
                            reference_times_s=[p0, p1],
                        ))
    return entries


def _compute_wrist_path_and_rot_ratios(
    *,
    w_pos: np.ndarray | None,
    w_quat: np.ndarray | None,
    sampled_rp: np.ndarray | None,
    sampled_rq: np.ndarray | None,
    mask: np.ndarray,
    stationary_pos_eps_m: float | None = None,
    stationary_rot_eps_deg: float | None = None,
) -> dict[str, Any]:
    sub_idx = np.flatnonzero(mask)
    sub_T = int(sub_idx.size)
    f32_eps = float(np.finfo(np.float32).eps)

    act_path_m: float | None = None
    has_act_pos = False
    if sub_T >= 2 and w_pos is not None and w_pos.shape[0] > int(sub_idx[-1]):
        wp = w_pos[sub_idx]
        p_ok = np.all(np.isfinite(wp[:-1]), axis=-1) & np.all(np.isfinite(wp[1:]), axis=-1)
        if np.any(p_ok):
            act_path_m = float(np.sum(np.linalg.norm(wp[1:][p_ok] - wp[:-1][p_ok], axis=-1)))
            has_act_pos = True

    act_rot_deg: float | None = None
    has_act_rot = False
    if sub_T >= 2 and w_quat is not None and w_quat.shape[0] > int(sub_idx[-1]):
        wq = w_quat[sub_idx]
        q_ok = (
            np.all(np.isfinite(wq[:-1]), axis=-1)
            & np.all(np.isfinite(wq[1:]), axis=-1)
            & (np.linalg.norm(wq[:-1], axis=-1) > 1e-12)
            & (np.linalg.norm(wq[1:], axis=-1) > 1e-12)
        )
        if np.any(q_ok):
            act_rot_deg = float(np.degrees(np.sum(quat_angle_diff_rad(wq[:-1][q_ok], wq[1:][q_ok]))))
            has_act_rot = True

    actual_wrist_available = bool(has_act_pos or has_act_rot)

    ref_path_m: float | None = None
    if sub_T >= 2 and sampled_rp is not None and sampled_rp.shape[0] > int(sub_idx[-1]):
        rp = sampled_rp[sub_idx]
        rp_ok = np.all(np.isfinite(rp[:-1]), axis=-1) & np.all(np.isfinite(rp[1:]), axis=-1)
        if np.any(rp_ok):
            ref_path_m = float(np.sum(np.linalg.norm(rp[1:][rp_ok] - rp[:-1][rp_ok], axis=-1)))

    ref_rot_deg: float | None = None
    if sub_T >= 2 and sampled_rq is not None and sampled_rq.shape[0] > int(sub_idx[-1]):
        rq = sampled_rq[sub_idx]
        rq_ok = (
            np.all(np.isfinite(rq[:-1]), axis=-1)
            & np.all(np.isfinite(rq[1:]), axis=-1)
            & (np.linalg.norm(rq[:-1], axis=-1) > 1e-12)
            & (np.linalg.norm(rq[1:], axis=-1) > 1e-12)
        )
        if np.any(rq_ok):
            ref_rot_deg = float(np.degrees(np.sum(quat_angle_diff_rad(rq[:-1][rq_ok], rq[1:][rq_ok]))))

    eff_stat_eps = float(stationary_pos_eps_m) if stationary_pos_eps_m is not None else (f32_eps * math.sqrt(3.0) * float(max(1, sub_T - 1)))
    eff_rot_eps_deg = float(stationary_rot_eps_deg) if stationary_rot_eps_deg is not None else math.degrees(2.0 * f32_eps * float(max(1, sub_T - 1)))

    if not actual_wrist_available:
        h_status = UNMEASURED
        path_ratio: float | str = UNMEASURED
        rot_path_ratio: float | str = UNMEASURED
    else:
        if ref_path_m is None:
            h_status = UNMEASURED
            path_ratio = UNMEASURED
        elif ref_path_m <= eff_stat_eps:
            h_status = 'ref_stationary'
            path_ratio = UNMEASURED
        elif not has_act_pos:
            h_status = UNMEASURED
            path_ratio = UNMEASURED
        else:
            h_status = 'active'
            path_ratio = round(act_path_m / ref_path_m, 6)

        if not has_act_rot or ref_rot_deg is None or ref_rot_deg <= eff_rot_eps_deg:
            rot_path_ratio = UNMEASURED
        else:
            rot_path_ratio = round(act_rot_deg / ref_rot_deg, 6)

    return dict(
        actual_wrist_available=actual_wrist_available,
        status=h_status,
        actual_path_length_m=round(act_path_m, 6) if (has_act_pos and act_path_m is not None) else None,
        ref_path_length_m=round(ref_path_m, 6) if ref_path_m is not None else None,
        path_length_ratio=path_ratio,
        wrist_path_length_ratio=path_ratio,
        wrist_qpos_rot_path_deg=round(act_rot_deg, 6) if (has_act_rot and act_rot_deg is not None) else None,
        ref_rot_path_deg=round(ref_rot_deg, 6) if ref_rot_deg is not None else None,
        wrist_rot_path_ratio_vs_ref=rot_path_ratio,
    )


def _compute_dual_caliber_smoothness(
    *,
    times_s: np.ndarray,
    reference_times_s: np.ndarray,
    hands_list: list[str],
    kin_by_hand: Mapping[str, Mapping[str, np.ndarray | None]],
    ref_tracks: Mapping[str, Any] | None,
    phase_contract: Mapping[str, Any] | None,
    stationary_pos_eps_m: float | None = None,
    stationary_rot_eps_deg: float | None = None,
    native_steps: np.ndarray | None = None,
    joint_names_by_hand: Mapping[str, Sequence[str]] | None = None,
    seam_steps: set[int] | None = None,
    prev_boundary_rows: Sequence[Mapping[str, Any]] | None = None,
    sub_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    T = int(len(times_s))
    if T == 0 or not hands_list:
        return dict(by_hand={}, seam=dict(status='unavailable'), path_length_ratio=UNMEASURED)

    r_lo = float(reference_times_s[0]) if len(reference_times_s) else 0.0
    r_hi = float(reference_times_s[-1]) if len(reference_times_s) else 0.0
    phase_windows: list[tuple[str, str | None, float, float]] = []
    seen_wk: set[tuple[str | None, float, float]] = set()
    for p in _extract_contract_phase_entries(phase_contract):
        b = p.get('reference_times_s')
        if not isinstance(b, (list, tuple)) or len(b) != 2:
            continue
        p0, p1 = float(b[0]), float(b[1])
        if p1 >= r_lo - 1e-9 and p0 <= r_hi + 1e-9:
            w0, w1 = max(r_lo, p0), min(r_hi, p1)
            role = str(p.get('role')) if p.get('role') else None
            wk = (role, round(w0, 6), round(w1, 6))
            if wk in seen_wk:
                continue
            seen_wk.add(wk)
            phase_windows.append((str(p.get('phase_id') or f'phase_{len(phase_windows)}'), role, w0, w1))

    all_mask = np.ones(T, dtype=bool)
    by_hand: dict[str, dict[str, Any]] = {}
    overall_ratios: list[float] = []
    resolved_jnames: dict[str, tuple[str, ...]] = {}

    for h_side in sorted(hands_list):
        kin = kin_by_hand.get(h_side) or {}
        raw_trk = ref_tracks.get(h_side) if isinstance(ref_tracks, Mapping) else None
        jnames_h: tuple[str, ...] = ()
        if isinstance(joint_names_by_hand, Mapping) and joint_names_by_hand.get(h_side):
            jnames_h = tuple(str(x) for x in joint_names_by_hand[h_side])
        elif isinstance(raw_trk, Mapping) and raw_trk.get('joint_names'):
            jnames_h = tuple(str(x) for x in raw_trk['joint_names'])
        elif getattr(raw_trk, 'joint_names', None):
            jnames_h = tuple(str(x) for x in raw_trk.joint_names)
        if not jnames_h:
            for src_rows in (sub_rows or (), prev_boundary_rows or ()):
                for rr in src_rows:
                    if not isinstance(rr, Mapping):
                        continue
                    obs_h = ((rr.get('observation') or {}).get('hands') or {}).get(h_side)
                    if isinstance(obs_h, Mapping) and obs_h.get('joint_names'):
                        jnames_h = tuple(str(x) for x in obs_h['joint_names'])
                        break
                if jnames_h:
                    break
        resolved_jnames[h_side] = jnames_h

        m_full = _kinematic_window_metrics(
            times_s,
            kin,
            all_mask,
            reference_times_s=reference_times_s,
            native_steps=native_steps,
            joint_names=jnames_h,
            seam_steps=seam_steps,
        )
        w_pos = kin.get('wrist_qpos_pos')
        w_quat = kin.get('wrist_qpos_quat')
        sampled_rp: np.ndarray | None = None
        sampled_rq: np.ndarray | None = None
        ref_acc_peak: float | None = None
        if raw_trk is not None:
            trk_obj = sample_hand_reference_track(raw_trk, h_side, reference_times_s)
            if trk_obj is not None:
                sampled_rp = trk_obj.pos_world_m
                sampled_rq = trk_obj.quat_wxyz
                ref_m = _kinematic_window_metrics(reference_times_s, {'wrist_qpos_pos': sampled_rp, 'wrist_qpos_quat': sampled_rq}, all_mask)
                ref_acc_peak = ref_m.get('wrist_qpos_lin_acc_peak_m_s2')

        full_ratios = _compute_wrist_path_and_rot_ratios(
            w_pos=w_pos,
            w_quat=w_quat,
            sampled_rp=sampled_rp,
            sampled_rq=sampled_rq,
            mask=all_mask,
            stationary_pos_eps_m=stationary_pos_eps_m,
            stationary_rot_eps_deg=stationary_rot_eps_deg,
        )
        if isinstance(full_ratios.get('path_length_ratio'), (int, float)):
            overall_ratios.append(float(full_ratios['path_length_ratio']))

        win_entries: list[dict[str, Any]] = []
        for pid, prole, w0, w1 in phase_windows:
            wmask = (reference_times_s >= w0 - 1e-9) & (reference_times_s <= w1 + 1e-9)
            if int(np.sum(wmask)) >= 2:
                wm = _kinematic_window_metrics(
                    times_s,
                    kin,
                    wmask,
                    reference_times_s=reference_times_s,
                    native_steps=native_steps,
                    joint_names=jnames_h,
                    seam_steps=seam_steps,
                )
                w_ratios = _compute_wrist_path_and_rot_ratios(
                    w_pos=w_pos,
                    w_quat=w_quat,
                    sampled_rp=sampled_rp,
                    sampled_rq=sampled_rq,
                    mask=wmask,
                    stationary_pos_eps_m=stationary_pos_eps_m,
                    stationary_rot_eps_deg=stationary_rot_eps_deg,
                )
                wm.update(w_ratios)
                wm['window_id'] = pid
                if prole is not None:
                    wm['role'] = prole
                wm['window_s'] = [round(w0, 6), round(w1, 6)]
                win_entries.append(wm)
        if not win_entries and T >= 2:
            wm_all = dict(m_full)
            wm_all.update(full_ratios)
            wm_all['window_id'] = 'full_window'
            wm_all['window_s'] = [round(r_lo, 6), round(r_hi, 6)]
            win_entries.append(wm_all)

        h_summary = dict(full_ratios, windows=win_entries)
        h_summary.update(m_full)
        if ref_acc_peak is not None:
            h_summary['ref_wrist_lin_acc_peak_m_s2'] = ref_acc_peak
        by_hand[h_side] = h_summary

    # Compute exact seam smoothness: cross-prefix boundary when prev_boundary_rows exist, else prefix_start boundary.
    def _row_act_time(rr: Mapping[str, Any]) -> float:
        return float((rr.get('observation') or {}).get('time_s', rr.get('actual_time_s', rr.get('time_s', 0.0))))

    def _rows_overlap_at_seam(r_prev: Mapping[str, Any], r_next: Mapping[str, Any]) -> bool:
        ns_p = r_prev.get('native_step')
        ns_n = r_next.get('native_step')
        if (
            isinstance(ns_p, (int, np.integer)) and not isinstance(ns_p, bool)
            and isinstance(ns_n, (int, np.integer)) and not isinstance(ns_n, bool)
            and int(ns_p) == int(ns_n)
        ):
            return True
        try:
            return abs(_row_act_time(r_prev) - _row_act_time(r_next)) <= 1e-9
        except (TypeError, ValueError):
            return False

    seam_doc: dict[str, Any] = dict(status='unavailable')
    prev_tail = list(prev_boundary_rows or ())[-3:]
    stitched: list[Mapping[str, Any]] = []
    seam_local_idx = 0
    if prev_tail and sub_rows and len(sub_rows) >= 1:
        if _rows_overlap_at_seam(prev_tail[-1], sub_rows[0]):
            # Real T+1 native traces duplicate the seam boundary point at prev_tail[-1] and sub_rows[0].
            # Preserve exact state continuity [prev_before_seam, seam_row, post_seam] AND exact
            # single-step cross-seam command delta without leaking intra-prefix command deltas:
            # - Case A (real Scene.run): sub_rows[0] has no applied_command while prev_tail[-1] carries
            #   the last command reaching the seam -> copy prev_tail[-1]'s command onto seam_row and
            #   strip prev_before_seam's command so delta is uniquely |cmd(sub_rows[1]) - cmd(prev_tail[-1])|.
            # - Case B (custom rows): sub_rows[0] already carries prefix-2's first command -> place
            #   prev_tail[-1]'s command onto prev_before_seam and strip sub_rows[1]'s command so delta is
            #   uniquely |cmd(sub_rows[0]) - cmd(prev_tail[-1])|.
            if len(prev_tail) >= 2:
                prev_before = prev_tail[-2]
                prev_seam = prev_tail[-1]
                sub0 = sub_rows[0]
                sub_rest = list(sub_rows[1:2])
                if not _row_has_joint_command(sub0) and _row_has_joint_command(prev_seam):
                    seam_merged = _copy_row_commands(sub0, prev_seam)
                    stitched = [_strip_row_commands(prev_before), seam_merged, *sub_rest]
                elif _row_has_joint_command(sub0) and _row_has_joint_command(prev_seam):
                    stitched = [_copy_row_commands(prev_before, prev_seam), sub0, *[_strip_row_commands(r) for r in sub_rest]]
                else:
                    stitched = [prev_before, sub0, *sub_rest]
                seam_local_idx = 1
        else:
            prev_use = prev_tail[-2:]
            stitched = prev_use + list(sub_rows[:2])
            seam_local_idx = len(prev_use)
    if len(stitched) >= 2:
        n_st = len(stitched)
        st_act = np.asarray([_row_act_time(r) for r in stitched], dtype=np.float64)
        st_ref = np.asarray(
            [float(r.get('reference_time_s', st_act[i])) for i, r in enumerate(stitched)],
            dtype=np.float64,
        )
        st_nat = np.asarray(
            [int(r['native_step']) if isinstance(r.get('native_step'), (int, np.integer)) and not isinstance(r.get('native_step'), bool) else i for i, r in enumerate(stitched)],
            dtype=np.int64,
        )
        seam_nat_step = int(st_nat[seam_local_idx])
        seam_by_hand: dict[str, dict[str, Any]] = {}
        w_accs: list[float] = []
        j_deltas: list[float] = []
        j_accs: list[float] = []
        for h_side in sorted(hands_list):
            st_kin = _extract_hand_kinematic_arrays_from_trace(h_side, n_st, stitched)
            sm_h = _kinematic_window_metrics(
                st_act,
                st_kin,
                np.ones(n_st, dtype=bool),
                reference_times_s=st_ref,
                native_steps=st_nat,
                joint_names=resolved_jnames.get(h_side, ()),
                seam_steps={seam_nat_step},
            )
            entry_h: dict[str, Any] = {}
            for k in (
                'wrist_qpos_lin_acc_peak_m_s2',
                'joint_cmd_step_delta_peak_rad',
                'joint_cmd_step_delta_peak',
                'joint_qpos_acc_peak_rad_s2',
                'joint_qpos_acc_peak',
            ):
                if k in sm_h and sm_h[k] is not None:
                    entry_h[k] = sm_h[k]
            if isinstance(entry_h.get('wrist_qpos_lin_acc_peak_m_s2'), (int, float)):
                w_accs.append(float(entry_h['wrist_qpos_lin_acc_peak_m_s2']))
            if isinstance(entry_h.get('joint_cmd_step_delta_peak_rad'), (int, float)):
                j_deltas.append(float(entry_h['joint_cmd_step_delta_peak_rad']))
            if isinstance(entry_h.get('joint_qpos_acc_peak_rad_s2'), (int, float)):
                j_accs.append(float(entry_h['joint_qpos_acc_peak_rad_s2']))
            if entry_h:
                seam_by_hand[h_side] = entry_h
        if seam_by_hand:
            seam_doc = dict(
                status='measured',
                seam_kind='cross_prefix',
                seam_native_step=seam_nat_step,
                seam_actual_time_s=round(float(st_act[seam_local_idx]), 6),
                seam_reference_time_s=round(float(st_ref[seam_local_idx]), 6),
                seam_wrist_lin_acc_m_s2=round(max(w_accs), 4) if w_accs else None,
                seam_joint_step_delta_rad=round(max(j_deltas), 6) if j_deltas else None,
                seam_joint_qpos_acc_rad_s2=round(max(j_accs), 4) if j_accs else None,
                by_hand=seam_by_hand,
            )
    elif T >= 2:
        start_mask = np.zeros(T, dtype=bool)
        start_mask[: min(T, 3)] = True
        seam_by_hand_0: dict[str, dict[str, Any]] = {}
        w_accs_0: list[float] = []
        j_deltas_0: list[float] = []
        j_accs_0: list[float] = []
        nat_0 = int(native_steps[0]) if (native_steps is not None and len(native_steps) > 0) else 0
        for h_side in sorted(hands_list):
            kin = kin_by_hand.get(h_side) or {}
            sm_h0 = _kinematic_window_metrics(
                times_s,
                kin,
                start_mask,
                reference_times_s=reference_times_s,
                native_steps=native_steps,
                joint_names=resolved_jnames.get(h_side, ()),
                seam_steps={nat_0, nat_0 + 1},
            )
            entry_h0: dict[str, Any] = {}
            for k in (
                'wrist_qpos_lin_acc_peak_m_s2',
                'joint_cmd_step_delta_peak_rad',
                'joint_cmd_step_delta_peak',
                'joint_qpos_acc_peak_rad_s2',
                'joint_qpos_acc_peak',
            ):
                if k in sm_h0 and sm_h0[k] is not None:
                    entry_h0[k] = sm_h0[k]
            if isinstance(entry_h0.get('wrist_qpos_lin_acc_peak_m_s2'), (int, float)):
                w_accs_0.append(float(entry_h0['wrist_qpos_lin_acc_peak_m_s2']))
            if isinstance(entry_h0.get('joint_cmd_step_delta_peak_rad'), (int, float)):
                j_deltas_0.append(float(entry_h0['joint_cmd_step_delta_peak_rad']))
            if isinstance(entry_h0.get('joint_qpos_acc_peak_rad_s2'), (int, float)):
                j_accs_0.append(float(entry_h0['joint_qpos_acc_peak_rad_s2']))
            if entry_h0:
                seam_by_hand_0[h_side] = entry_h0
        if seam_by_hand_0:
            seam_doc = dict(
                status='measured',
                seam_kind='prefix_start',
                seam_native_step=nat_0,
                seam_actual_time_s=round(float(times_s[0]), 6),
                seam_reference_time_s=round(float(reference_times_s[0]), 6) if len(reference_times_s) else round(float(times_s[0]), 6),
                seam_wrist_lin_acc_m_s2=round(max(w_accs_0), 4) if w_accs_0 else None,
                seam_joint_step_delta_rad=round(max(j_deltas_0), 6) if j_deltas_0 else None,
                seam_joint_qpos_acc_rad_s2=round(max(j_accs_0), 4) if j_accs_0 else None,
                by_hand=seam_by_hand_0,
            )

    return dict(
        by_hand=by_hand,
        path_length_ratio=round(max(overall_ratios), 6) if overall_ratios else UNMEASURED,
        seam=seam_doc,
    )


def _compute_wrist_drift_against_tracks(
    kin_by_hand: Mapping[str, Mapping[str, Any]],
    hands_list: Sequence[str],
    ref_times: np.ndarray,
    ref_tracks: Mapping[str, Any] | None,
    *,
    reference_source: str,
) -> dict[str, dict[str, Any]]:
    """Compute per-hand wrist/joint max drift and peak reference timestamps against ``ref_tracks``."""
    drift_by_hand: dict[str, dict[str, Any]] = {}
    for h_side in hands_list:
        kin = kin_by_hand[h_side]
        raw_trk = ref_tracks.get(h_side) if isinstance(ref_tracks, Mapping) else None
        trk_obj = sample_hand_reference_track(raw_trk, h_side, ref_times) if raw_trk is not None else None
        pos_mm: Any = UNMEASURED
        pos_t_s: Any = UNMEASURED
        rot_deg: Any = UNMEASURED
        rot_t_s: Any = UNMEASURED
        jnt_deg: Any = UNMEASURED
        if trk_obj is not None and kin.get('wrist_qpos_pos') is not None:
            dp = np.linalg.norm(kin['wrist_qpos_pos'] - trk_obj.pos_world_m, axis=-1)
            fin = np.isfinite(dp)
            if np.any(fin):
                fin_idx = np.flatnonzero(fin)
                best_i = int(fin_idx[int(np.argmax(dp[fin_idx]))])
                pos_mm = round(float(dp[best_i]) * 1000.0, 3)
                if best_i < len(ref_times) and math.isfinite(float(ref_times[best_i])):
                    pos_t_s = round(float(ref_times[best_i]), 6)
        if trk_obj is not None and kin.get('wrist_qpos_quat') is not None:
            wq = kin['wrist_qpos_quat']
            ok = np.all(np.isfinite(wq), axis=-1) & (np.linalg.norm(wq, axis=-1) > 1e-12)
            if np.any(ok):
                ok_idx = np.flatnonzero(ok)
                ang = quat_angle_diff_rad(wq[ok_idx], trk_obj.quat_wxyz[ok_idx])
                best_rel = int(np.argmax(ang))
                best_i = int(ok_idx[best_rel])
                rot_deg = round(math.degrees(float(ang[best_rel])), 3)
                if best_i < len(ref_times) and math.isfinite(float(ref_times[best_i])):
                    rot_t_s = round(float(ref_times[best_i]), 6)
        if trk_obj is not None and trk_obj.joints_rad is not None and kin.get('joint_qpos') is not None:
            jq = kin['joint_qpos']
            rj = trk_obj.joints_rad
            if jq.shape == rj.shape:
                ok = np.isfinite(jq) & np.isfinite(rj)
                if np.any(ok):
                    jnt_deg = round(math.degrees(float(np.max(np.abs(jq[ok] - rj[ok])))), 3)
        drift_by_hand[h_side] = dict(
            wrist_pos_drift_mm=pos_mm,
            wrist_pos_drift_time_s=pos_t_s,
            wrist_rot_drift_deg=rot_deg,
            wrist_rot_drift_time_s=rot_t_s,
            joint_drift_deg=jnt_deg,
            reference_source=reference_source if trk_obj is not None else UNMEASURED,
        )
    return drift_by_hand


def compute_segment_telemetry(
    trace_slice: Sequence[Mapping[str, Any]],
    ref_tracks: Mapping[str, Any] | None = None,
    phase_contract: Mapping[str, Any] | None = None,
    *,
    video_ref_tracks: Mapping[str, Any] | None = None,
    expected_steps: int | None = None,
    commit_steps: int | None = None,
    lookup: Mapping[str, Any] | None = None,
    tracked_entities: Sequence[str] | None = None,
    static_entities: Sequence[str] | None = None,
    include_lookahead_tail: bool = False,
    prev_boundary_rows: Sequence[Mapping[str, Any]] | None = None,
    seam_steps: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Single-truth segment telemetry recomputed strictly over ``[0, commit_steps]``."""
    rows_all = list(trace_slice or ())
    total_steps = len(rows_all)
    if total_steps == 0:
        return dict(
            slice_mode='recomputed_prefix',
            n_steps=0,
            commit_steps=0,
            total_steps=0,
            smoothness=dict(by_hand={}, path_length_ratio=UNMEASURED, seam=dict(status='unavailable')),
            contact_telemetry={},
            wrist_drift_vs_pass1={},
            wrist_drift_vs_video={},
            wrist_max_force_by_hand={},
            wrist_max_force_n=UNMEASURED,
            wrist_max_torque_by_hand={},
            wrist_max_torque_nm=UNMEASURED,
            palm_table_max_force_n=0.0,
            max_self_pen_mm=0.0,
            max_obj_table_pen_mm=0.0,
            lookahead_tail=None,
        )

    eff_commit = total_steps if commit_steps is None else max(0, min(total_steps, int(commit_steps)))
    if expected_steps is not None and eff_commit > int(expected_steps):
        eff_commit = int(expected_steps)
    sub_rows = rows_all[:eff_commit]
    T = len(sub_rows)

    times_l: list[float] = []
    ref_l: list[float] = []
    nat_l: list[int] = []
    for idx_r, r in enumerate(sub_rows):
        obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
        t_act = obs.get('time_s', r.get('actual_time_s', r.get('time_s', 0.0)))
        t_ref = r.get('reference_time_s', t_act)
        raw_ns = r.get('native_step') if isinstance(r, Mapping) else None
        ns_i = int(raw_ns) if isinstance(raw_ns, (int, np.integer)) and not isinstance(raw_ns, bool) else idx_r
        times_l.append(float(t_act) if t_act is not None else math.nan)
        ref_l.append(float(t_ref) if t_ref is not None else math.nan)
        nat_l.append(ns_i)
    times_s = np.asarray(times_l, dtype=np.float64)
    ref_times = np.asarray(ref_l, dtype=np.float64)
    native_steps = np.asarray(nat_l, dtype=np.int64)

    eff_lookup: dict[str, Any] = dict(
        hands=list((lookup or {}).get('hands') or ()),
        geom_region_map=dict((lookup or {}).get('geom_region_map') or {}),
        body_region_map=dict((lookup or {}).get('body_region_map') or {}),
        geom_names=dict((lookup or {}).get('geom_names') or {}),
        joint_names_by_hand=dict((lookup or {}).get('joint_names_by_hand') or {}),
    )
    hands_set = set(str(h) for h in eff_lookup['hands'])
    if isinstance(ref_tracks, Mapping):
        hands_set.update(str(h) for h in ref_tracks.keys())
    for r in sub_rows:
        obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
        if isinstance(obs.get('hands'), Mapping):
            hands_set.update(str(k) for k in obs['hands'].keys())
        for c in (obs.get('contacts') or ()):
            if isinstance(c, Mapping):
                for raw_o in (c.get('owners') or ()):
                    so = str(raw_o)
                    if so.startswith('hand:'):
                        hands_set.add(so.removeprefix('hand:'))
    hands_list = sorted(hands_set)

    static_set = set(str(e) for e in (static_entities or ())) | _STATIC_ENV_OWNERS
    if tracked_entities is not None:
        tracked_list = [str(e) for e in tracked_entities]
    else:
        dyn_found: set[str] = set()
        for r in sub_rows:
            obs = (r.get('observation') or {}) if isinstance(r, Mapping) else {}
            for src_k in ('object_states', 'objects', 'coupling_states'):
                tbl = obs.get(src_k)
                if isinstance(tbl, Mapping):
                    for ek in tbl.keys():
                        ek_n = _normalize_contact_owner(str(ek), hands_set)
                        if not ek_n.startswith('hand:') and ek_n not in static_set:
                            dyn_found.add(ek_n)
            for c in (obs.get('contacts') or ()):
                if isinstance(c, Mapping):
                    for raw_o in (c.get('owners') or ()):
                        ek_n = _normalize_contact_owner(str(raw_o), hands_set)
                        if not ek_n.startswith('hand:') and ek_n not in static_set:
                            dyn_found.add(ek_n)
        tracked_list = sorted(dyn_found)

    objects_poses = _extract_object_poses_from_rows(sub_rows, tracked_list)

    kin_by_hand = {h: _extract_hand_kinematic_arrays_from_trace(h, T, sub_rows) for h in hands_list}
    seam_set = {int(s) for s in (seam_steps or ())} if seam_steps else None
    smoothness = _compute_dual_caliber_smoothness(
        times_s=times_s,
        reference_times_s=ref_times,
        hands_list=hands_list,
        kin_by_hand=kin_by_hand,
        ref_tracks=ref_tracks,
        phase_contract=phase_contract,
        native_steps=native_steps,
        joint_names_by_hand=eff_lookup.get('joint_names_by_hand'),
        seam_steps=seam_set,
        prev_boundary_rows=prev_boundary_rows,
        sub_rows=sub_rows,
    )
    contact_telemetry = _compute_contact_telemetry_core(
        T=T,
        times_s=times_s,
        trace_rows=sub_rows,
        lookup=eff_lookup,
        hands_list=hands_list,
        tracked_entities=tracked_list,
        static_entities=static_set,
        objects_poses=objects_poses,
    )

    wrist_max_force_by_hand: dict[str, float | str] = {}
    wrist_forces_finite: list[float] = []
    wrist_max_torque_by_hand: dict[str, float | str] = {}
    wrist_torques_finite: list[float] = []
    for h_side in hands_list:
        kin = kin_by_hand[h_side]
        wfn = kin.get('wrist_force_norm_n')
        if isinstance(wfn, np.ndarray) and wfn.size and np.any(np.isfinite(wfn)):
            w_peak = round(float(np.max(wfn[np.isfinite(wfn)])), 4)
            wrist_max_force_by_hand[h_side] = w_peak
            wrist_forces_finite.append(w_peak)
        else:
            wrist_max_force_by_hand[h_side] = UNMEASURED
        wtn = kin.get('wrist_torque_norm_nm')
        if isinstance(wtn, np.ndarray) and wtn.size and np.any(np.isfinite(wtn)):
            t_peak = round(float(np.max(wtn[np.isfinite(wtn)])), 4)
            wrist_max_torque_by_hand[h_side] = t_peak
            wrist_torques_finite.append(t_peak)
        else:
            wrist_max_torque_by_hand[h_side] = UNMEASURED

    drift_by_hand = _compute_wrist_drift_against_tracks(
        kin_by_hand, hands_list, ref_times, ref_tracks, reference_source='stage3_retarget'
    )
    drift_vs_video = _compute_wrist_drift_against_tracks(
        kin_by_hand, hands_list, ref_times, video_ref_tracks, reference_source='raw_video'
    )

    tail_out: dict[str, Any] | None = None
    if include_lookahead_tail and eff_commit < total_steps:
        tail_res = compute_segment_telemetry(
            rows_all[eff_commit:],
            ref_tracks,
            phase_contract,
            video_ref_tracks=video_ref_tracks,
            lookup=eff_lookup,
            tracked_entities=tracked_list,
            static_entities=sorted(static_set),
            include_lookahead_tail=False,
        )
        tail_out = dict(
            start_step=eff_commit,
            n_steps=total_steps - eff_commit,
            smoothness=tail_res['smoothness'],
            contact_telemetry=tail_res['contact_telemetry'],
        )

    return dict(
        slice_mode='recomputed_prefix',
        n_steps=T,
        commit_steps=eff_commit,
        total_steps=total_steps,
        committed_window_s=[float(ref_times[0]), float(ref_times[-1])] if len(ref_times) else [0.0, 0.0],
        smoothness=smoothness,
        contact_telemetry=contact_telemetry,
        wrist_drift_vs_pass1=drift_by_hand,
        wrist_drift_vs_video=drift_vs_video,
        wrist_max_force_by_hand=wrist_max_force_by_hand,
        wrist_max_force_n=round(max(wrist_forces_finite), 4) if wrist_forces_finite else UNMEASURED,
        wrist_max_torque_by_hand=wrist_max_torque_by_hand,
        wrist_max_torque_nm=round(max(wrist_torques_finite), 4) if wrist_torques_finite else UNMEASURED,
        palm_table_max_force_n=contact_telemetry.get('palm_table_max_force_n', 0.0),
        max_self_pen_mm=contact_telemetry.get('max_self_pen_mm', 0.0),
        max_obj_table_pen_mm=contact_telemetry.get('max_obj_table_pen_mm', 0.0),
        lookahead_tail=tail_out,
    )


def detect_slice_phase_transitions_and_extrema(
    slice_telemetry: Mapping[str, Any],
    *,
    phase_contract: Mapping[str, Any] | None = None,
    prior_phase_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generic phase-transition & slice extrema extractor over a committed slice (zero task hardcoding)."""
    win = list(slice_telemetry.get('committed_window_s') or [0.0, 0.0])
    w0, w1 = (float(win[0]), float(win[1])) if len(win) == 2 else (0.0, 0.0)
    prior_ids = set(str(x) for x in ((prior_phase_state or {}).get('activated_phase_ids') or ()))

    transitions: list[dict[str, Any]] = []
    for p in _extract_contract_phase_entries(phase_contract):
        bounds = p.get('reference_times_s')
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            continue
        p0, p1 = float(bounds[0]), float(bounds[1])
        pid = str(p.get('phase_id') or '')
        if p0 <= w1 + 1e-9 and p1 > w0 + 1e-9 and pid not in prior_ids:
            transitions.append(dict(
                phase_id=pid,
                role=p.get('role'),
                entity=p.get('entity'),
                hands=list(p.get('hands') or ()),
                reference_times_s=[round(p0, 6), round(p1, 6)],
            ))

    smooth = slice_telemetry.get('smoothness') or {}
    drift = slice_telemetry.get('wrist_drift_vs_pass1') or {}
    ct = slice_telemetry.get('contact_telemetry') or {}
    evo_all = ct.get('primary_contact_evolution') or {}
    wforce_by_hand = slice_telemetry.get('wrist_max_force_by_hand') or {}
    wtorque_by_hand = slice_telemetry.get('wrist_max_torque_by_hand') or {}

    by_hand_acc: dict[str, Any] = {}
    pos_drifts: list[float] = []
    rot_drifts: list[float] = []
    for h_side, hm in (smooth.get('by_hand') or {}).items():
        if not isinstance(hm, Mapping):
            continue
        hs = str(h_side)
        hd = drift.get(hs) if isinstance(drift.get(hs), Mapping) else {}
        pd = hd.get('wrist_pos_drift_mm', UNMEASURED)
        rd = hd.get('wrist_rot_drift_deg', UNMEASURED)
        if isinstance(pd, (int, float)):
            pos_drifts.append(float(pd))
        if isinstance(rd, (int, float)):
            rot_drifts.append(float(rd))
        by_hand_acc[hs] = dict(
            wrist_qpos_lin_acc_peak_m_s2=hm.get('wrist_qpos_lin_acc_peak_m_s2'),
            wrist_qpos_ang_acc_peak_rad_s2=hm.get('wrist_qpos_ang_acc_peak_rad_s2'),
            joint_cmd_step_delta_peak_rad=hm.get('joint_cmd_step_delta_peak_rad'),
            joint_cmd_step_delta_p99_rad=hm.get('joint_cmd_step_delta_p99_rad'),
            joint_cmd_step_delta_peak=hm.get('joint_cmd_step_delta_peak'),
            joint_qpos_acc_peak_rad_s2=hm.get('joint_qpos_acc_peak_rad_s2'),
            joint_qpos_acc_p99_rad_s2=hm.get('joint_qpos_acc_p99_rad_s2'),
            joint_qpos_acc_peak=hm.get('joint_qpos_acc_peak'),
            path_length_ratio=hm.get('path_length_ratio', UNMEASURED),
            max_wrist_pos_drift=pd,
            max_wrist_rot_drift=rd,
            wrist_max_force_n=wforce_by_hand.get(hs, UNMEASURED),
            wrist_max_torque_nm=wtorque_by_hand.get(hs, UNMEASURED),
            primary_contact_evolution=list(evo_all.get(hs) or ()),
        )

    return dict(
        schema='trajectory.slice_phase_analysis.v2',
        slice_window_s=[round(w0, 6), round(w1, 6)],
        slice_mode=slice_telemetry.get('slice_mode', 'recomputed_prefix'),
        commit_steps=slice_telemetry.get('commit_steps', 0),
        slice_phase_transitions=transitions,
        slice_extrema_facts=dict(
            by_hand=by_hand_acc,
            seam=smooth.get('seam') or dict(status='unavailable'),
            max_wrist_pos_drift=round(max(pos_drifts), 3) if pos_drifts else UNMEASURED,
            max_wrist_rot_drift=round(max(rot_drifts), 3) if rot_drifts else UNMEASURED,
            wrist_max_force_n=slice_telemetry.get('wrist_max_force_n', UNMEASURED),
            wrist_max_torque_nm=slice_telemetry.get('wrist_max_torque_nm', UNMEASURED),
            palm_table_max_force_n=slice_telemetry.get('palm_table_max_force_n', 0.0),
            max_self_pen_mm=slice_telemetry.get('max_self_pen_mm', 0.0),
            max_obj_table_pen_mm=slice_telemetry.get('max_obj_table_pen_mm', 0.0),
            primary_contact_evolution=evo_all,
            debounced_loaded_reversals=ct.get('debounced_loaded_reversals', 0),
            debounced_loaded_reversals_by_pair=dict(ct.get('debounced_loaded_reversals_by_pair') or {}),
        ),
    )


def _is_dynamic_object_entity(entity: str, static_set: set[str]) -> bool:
    s = str(entity or '').strip()
    if not s or s.startswith('hand:'):
        return False
    return s not in static_set and s.lower() not in static_set


def _is_table_clearance_pair(pair: Any) -> bool:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return False
    tokens = (str(pair[0] or '').lower(), str(pair[1] or '').lower())
    return any(
        t in ('table_top', 'rgb_source_support', 'support_plane', 'worktop', 'ground', 'floor', 'table')
        or 'table' in t
        for t in tokens
    )


def _compute_slip_vec_diag(
    step_series: Mapping[str, Any] | None,
    trace_rows: Sequence[Mapping[str, Any]],
    *,
    model_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute sustained loaded hand-object tangential slip per (hand, object) pair.

    Excludes static environment/self contacts & 1-frame brushes when sustained contacts exist,
    and reports the worst sustained pair (never pooling across distinct objects to dilute slip).
    """
    static_set = set(_STATIC_ENV_OWNERS)
    if isinstance(step_series, Mapping):
        for s_e in (step_series.get('static_entities') or ()):
            static_set.add(str(s_e))
    if isinstance(model_meta, Mapping):
        for s_e in (model_meta.get('static_entities') or model_meta.get('observed_static_entities') or ()):
            static_set.add(str(s_e))

    # Map (hand_side, obj_entity) -> {step_idx: (weighted_vel_vec3, sum_fn)}
    pair_step_vel: dict[tuple[str, str], dict[int, tuple[np.ndarray, float]]] = {}

    if isinstance(step_series, Mapping):
        ct = step_series.get('contact_table') or {}
        tv = np.asarray(ct.get('tangential_relative_velocity_world_m_s', ()), dtype=np.float64)
        tvk = np.asarray(ct.get('tangential_velocity_known', ()), dtype=bool)
        fns = np.asarray(ct.get('normal_force_n', ()), dtype=np.float64)
        h_sides = ct.get('hand_side') or ()
        o_ents = ct.get('obj_entity') or ()
        n_rows = len(tv) if (tv.ndim == 2 and tv.shape[1] == 3) else 0
        if n_rows > 0 and tvk.size == n_rows and fns.size == n_rows:
            raw_offs_present = 'step_offsets' in ct and ct.get('step_offsets') is not None
            offsets = np.zeros((0,), dtype=np.int64)
            if raw_offs_present:
                try:
                    raw_offs_arr = np.asarray(ct.get('step_offsets'))
                except (TypeError, ValueError):
                    raw_offs_arr = np.zeros((0,), dtype=object)
                if raw_offs_arr.dtype != np.bool_ and np.issubdtype(raw_offs_arr.dtype, np.integer):
                    offsets = raw_offs_arr.astype(np.int64, copy=False).reshape(-1)
                valid_offs = (
                    offsets.size >= 2
                    and int(offsets[0]) >= 0
                    and bool(np.all(np.diff(offsets) >= 0))
                    and int(offsets[-1]) <= n_rows
                )
                n_steps = int(offsets.size - 1) if valid_offs else 0
                has_offsets = valid_offs
            else:
                has_offsets = False
                n_steps = 1
            for ti in range(n_steps):
                c0 = int(offsets[ti]) if has_offsets else 0
                c1 = int(offsets[ti + 1]) if has_offsets else n_rows
                for ci in range(c0, c1):
                    if not tvk[ci]:
                        continue
                    fn_v = float(fns[ci])
                    if not (math.isfinite(fn_v) and fn_v > 0.0):
                        continue
                    v = tv[ci]
                    if not np.all(np.isfinite(v)):
                        continue
                    obj_e = str(o_ents[ci]).strip() if ci < len(o_ents) else ''
                    if not obj_e or not _is_dynamic_object_entity(obj_e, static_set):
                        continue
                    h_s = str(h_sides[ci]).strip() if ci < len(h_sides) else 'hand'
                    key = (h_s or 'hand', obj_e)
                    step_map = pair_step_vel.setdefault(key, {})
                    prev = step_map.get(ti)
                    if prev is None:
                        step_map[ti] = (v * fn_v, fn_v)
                    else:
                        step_map[ti] = (prev[0] + v * fn_v, prev[1] + fn_v)
    elif trace_rows:
        hands_set: set[str] = set()
        for row in trace_rows:
            obs = (row.get('observation') or {}) if isinstance(row, Mapping) else {}
            if isinstance(obs.get('hands'), Mapping):
                hands_set.update(str(k) for k in obs['hands'].keys())
        for ti, row in enumerate(trace_rows):
            obs = (row.get('observation') or {}) if isinstance(row, Mapping) else {}
            for c in (obs.get('contacts') or ()):
                if not isinstance(c, Mapping) or not c.get('active_constraint', True):
                    continue
                fn = c.get('normal_force_n')
                tv_raw = c.get('tangential_relative_velocity_world_m_s')
                if fn is None or float(fn) <= 0.0 or not isinstance(tv_raw, (list, tuple, np.ndarray)) or len(tv_raw) != 3:
                    continue
                vec = np.asarray(tv_raw, dtype=np.float64)
                if not np.all(np.isfinite(vec)):
                    continue
                owners = c.get('owners') or ()
                if len(owners) != 2:
                    continue
                o0 = _normalize_contact_owner(str(owners[0]), hands_set)
                o1 = _normalize_contact_owner(str(owners[1]), hands_set)
                if o0.startswith('hand:') and _is_dynamic_object_entity(o1, static_set):
                    pair_key = (o0.removeprefix('hand:'), o1)
                elif o1.startswith('hand:') and _is_dynamic_object_entity(o0, static_set):
                    pair_key = (o1.removeprefix('hand:'), o0)
                else:
                    continue
                fn_v = float(fn)
                step_map = pair_step_vel.setdefault(pair_key, {})
                prev = step_map.get(ti)
                if prev is None:
                    step_map[ti] = (vec * fn_v, fn_v)
                else:
                    step_map[ti] = (prev[0] + vec * fn_v, prev[1] + fn_v)

    if not pair_step_vel:
        return dict(
            world_m_s=[0.0, 0.0, 0.0],
            speed_m_s=0.0,
            peak_speed_m_s=0.0,
            sustained=False,
            sustained_steps=0,
            contact_steps=0,
            status=UNMEASURED,
        )

    pair_summaries: list[dict[str, Any]] = []
    for (h_s, obj_e), step_map in sorted(pair_step_vel.items()):
        steps_sorted = sorted(step_map.keys())
        runs: list[list[int]] = []
        for s_idx in steps_sorted:
            if not runs or s_idx != runs[-1][-1] + 1:
                runs.append([s_idx])
            else:
                runs[-1].append(s_idx)
        sust_recs: list[tuple[float, np.ndarray]] = []
        all_recs: list[tuple[float, np.ndarray]] = []
        for run in runs:
            is_sust = len(run) >= 2
            for s_idx in run:
                v_sum, f_sum = step_map[s_idx]
                v_avg = v_sum / max(f_sum, 1e-12)
                rec = (float(np.linalg.norm(v_avg)), v_avg)
                all_recs.append(rec)
                if is_sust:
                    sust_recs.append(rec)
        pool = sust_recs if sust_recs else all_recs
        spds = np.asarray([r[0] for r in pool], dtype=np.float64)
        med = float(np.median(spds))
        med_i = int(np.argmin(np.abs(spds - med)))
        rep_spd, rep_vec = pool[med_i]
        pair_summaries.append(dict(
            hand_side=h_s,
            entity=obj_e,
            sustained=bool(len(sust_recs) > 0),
            sustained_steps=int(len(sust_recs)),
            contact_steps=int(len(all_recs)),
            speed_m_s=round(rep_spd, 6),
            peak_speed_m_s=round(float(np.max(spds)), 6),
            world_m_s=[round(float(x), 6) for x in rep_vec],
        ))

    sustained_pairs = [p for p in pair_summaries if p['sustained']]
    candidates = sustained_pairs if sustained_pairs else pair_summaries
    worst = max(candidates, key=lambda p: (float(p['speed_m_s']), float(p['peak_speed_m_s'])))
    return dict(
        world_m_s=worst['world_m_s'],
        speed_m_s=worst['speed_m_s'],
        peak_speed_m_s=worst['peak_speed_m_s'],
        sustained=worst['sustained'],
        sustained_steps=worst['sustained_steps'],
        contact_steps=worst['contact_steps'],
        hand_side=worst['hand_side'],
        entity=worst['entity'],
        by_pair={f"{p['hand_side']}:{p['entity']}": {k: p[k] for k in ('speed_m_s', 'peak_speed_m_s', 'sustained', 'sustained_steps', 'contact_steps')} for p in pair_summaries},
        status='measured',
    )


def _extract_pose_quat_from_obj_state(st: Mapping[str, Any], pose_keys: Sequence[str], quat_keys: Sequence[str]) -> np.ndarray | None:
    for pk in pose_keys:
        raw = st.get(pk)
        if raw is not None:
            try:
                m4 = np.asarray(raw, dtype=np.float64)
                if m4.shape == (4, 4) and np.all(np.isfinite(m4)):
                    return mat3_to_quat_wxyz(m4[:3, :3])
            except (TypeError, ValueError):
                pass
    for qk in quat_keys:
        raw = st.get(qk)
        if raw is not None:
            try:
                q = np.asarray(raw, dtype=np.float64).reshape(-1)
                if q.size == 4 and np.all(np.isfinite(q)) and float(np.linalg.norm(q)) > 1e-12:
                    return quat_normalize_wxyz(q)
            except (TypeError, ValueError):
                pass
    return None


def _compute_torque_deficit_diag(
    trace_rows: Sequence[Mapping[str, Any]],
    model: Any = None,
    model_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute loaded-object world-frame rotational error axis (never wrist mocap weld wrench).

    Without a direct object external-torque sensor, ``magnitude_n_m`` is honestly reported as
    ``'unmeasured'``; rotational error direction and geodesic angle (rad/deg) are reported when
    both actual and target/reference object orientations exist under active hand-object contact.
    """
    del model, model_meta
    if not trace_rows:
        return dict(
            world_dir=[0.0, 0.0, 0.0],
            magnitude_n_m=UNMEASURED,
            rot_err_rad=UNMEASURED,
            rot_err_deg=UNMEASURED,
            status=UNMEASURED,
        )

    static_set = set(_STATIC_ENV_OWNERS)
    hands_set: set[str] = set()
    for row in trace_rows:
        obs = (row.get('observation') or {}) if isinstance(row, Mapping) else {}
        if isinstance(obs.get('hands'), Mapping):
            hands_set.update(str(k) for k in obs['hands'].keys())

    best_ang = -1.0
    best_rv = np.zeros(3, dtype=np.float64)
    best_ent: str | None = None
    best_t: float | None = None

    for row in trace_rows:
        obs = (row.get('observation') or {}) if isinstance(row, Mapping) else {}
        loaded_objs: set[str] = set()
        for c in (obs.get('contacts') or ()):
            if not isinstance(c, Mapping) or not c.get('active_constraint', True):
                continue
            fn = c.get('normal_force_n')
            if fn is None or float(fn) <= 0.0:
                continue
            owners = c.get('owners') or ()
            if len(owners) != 2:
                continue
            o0 = _normalize_contact_owner(str(owners[0]), hands_set)
            o1 = _normalize_contact_owner(str(owners[1]), hands_set)
            if o0.startswith('hand:') and _is_dynamic_object_entity(o1, static_set):
                loaded_objs.add(o1)
            elif o1.startswith('hand:') and _is_dynamic_object_entity(o0, static_set):
                loaded_objs.add(o0)
        if not loaded_objs:
            continue

        obj_sources = (obs.get('object_states'), obs.get('coupling_states'), obs.get('objects'))
        for ename in sorted(loaded_objs):
            st: Mapping[str, Any] | None = None
            for src in obj_sources:
                if isinstance(src, Mapping) and isinstance(src.get(ename), Mapping):
                    st = src[ename]
                    break
            if st is None:
                continue
            q_act = _extract_pose_quat_from_obj_state(st, ('root_pose', 'pose_mat4'), ('quat_wxyz',))
            q_tgt = _extract_pose_quat_from_obj_state(
                st,
                ('target_pose', 'ref_pose', 'reference_pose'),
                ('target_quat_wxyz', 'ref_quat_wxyz'),
            )
            if q_act is None or q_tgt is None:
                continue
            rv = np.asarray(quat_rotvec_diff_wxyz(q_tgt, q_act), dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(rv)):
                continue
            ang = float(np.linalg.norm(rv))
            if ang > best_ang:
                best_ang = ang
                best_rv = rv.copy()
                best_ent = ename
                rt = row.get('reference_time_s', obs.get('time_s'))
                best_t = float(rt) if isinstance(rt, (int, float)) and math.isfinite(float(rt)) else None

    if best_ang >= 0.0:
        wdir = (best_rv / best_ang).tolist() if best_ang > 1e-12 else [0.0, 0.0, 0.0]
        return dict(
            world_dir=[round(float(x), 6) for x in wdir],
            magnitude_n_m=UNMEASURED,
            rot_err_rad=round(best_ang, 6),
            rot_err_deg=round(math.degrees(best_ang), 4),
            entity=best_ent,
            time_s=round(best_t, 6) if best_t is not None else UNMEASURED,
            status='measured',
        )
    return dict(
        world_dir=[0.0, 0.0, 0.0],
        magnitude_n_m=UNMEASURED,
        rot_err_rad=UNMEASURED,
        rot_err_deg=UNMEASURED,
        status=UNMEASURED,
    )


def build_eval_diagnostics(
    *,
    first_failure: Mapping[str, Any] | None = None,
    trace_rows: Sequence[Mapping[str, Any]] = (),
    step_series: Mapping[str, Any] | None = None,
    telemetry: Mapping[str, Any] | None = None,
    model: Any = None,
    model_meta: Mapping[str, Any] | None = None,
    ref_tracks: Mapping[str, Any] | None = None,
    arm_reachability_fn: Any = None,
    arm_check_stride: int = 1,
    precomputed_chain_drift: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble compact authoritative ``trajectory.eval_diagnostics.v1`` summary."""
    ff_clean = unfreeze_for_json(dict(first_failure)) if isinstance(first_failure, Mapping) else {'status': 'none'}
    slip_vec = _compute_slip_vec_diag(step_series, trace_rows, model_meta=model_meta)
    torque_deficit = _compute_torque_deficit_diag(trace_rows, model=model, model_meta=model_meta)

    # Arm reachability violations across trajectory frames (full frame-by-frame by default; honest unmeasured if unavailable)
    # Distinguishes immutable t=0 tabletop baseline clearance slack (pyrua/src/pyrua/codebox/box.py:37 TABLE_START_SLACK = 0.001)
    # from new violations introduced along the trajectory (never exempts IK failures, joint limits, or non-table collisions).
    from hardware.arm_hand_kinematics import DEFAULT_LIMIT_EPS_RAD, TABLE_START_SLACK_M

    arm_by_side: dict[str, dict[str, Any]] = {}
    total_arm_viol = 0
    total_new_arm_viol = 0
    arm_status = UNMEASURED
    arm_same_frame = False
    arm_enforced = False
    eff_stride = max(1, int(arm_check_stride))
    wk = (step_series.get('wrist_kinematics_steps') or {}) if isinstance(step_series, Mapping) else {}
    if callable(arm_reachability_fn) and isinstance(wk, Mapping) and wk:
        for side, hkin in sorted(wk.items()):
            if not isinstance(hkin, Mapping):
                continue
            wp = hkin.get('wrist_qpos_pos')
            wq = hkin.get('wrist_qpos_quat')
            if not (isinstance(wp, np.ndarray) and isinstance(wq, np.ndarray) and len(wp) > 0 and len(wq) == len(wp)):
                continue
            n_f = len(wp)
            sample_idx = list(range(0, n_f, eff_stride))
            if (n_f - 1) not in sample_idx:
                sample_idx.append(n_f - 1)
            viol_frames = 0
            new_viol_frames = 0
            reconfig_frames = 0
            max_pos_err = 0.0
            min_clr = math.inf
            baseline_t0_reachable: bool | None = None
            baseline_t0_clr: float | None = None
            baseline_t0_table_slack_eligible = False
            prev_q = None
            measured_any = False
            for frame_pos, si in enumerate(sample_idx):
                if not (np.all(np.isfinite(wp[si])) and np.all(np.isfinite(wq[si]))):
                    if frame_pos == 0:
                        baseline_t0_reachable = False
                        baseline_t0_clr = None
                        baseline_t0_table_slack_eligible = False
                    continue
                res = arm_reachability_fn(str(side), wp[si], wq[si], prev_arm_q=prev_q)
                if not isinstance(res, Mapping) or res.get('status') == UNMEASURED or res.get('reachable') is None:
                    measured_any = False
                    break
                measured_any = True
                if bool(res.get('same_frame', True)):
                    arm_same_frame = True
                if bool(res.get('enforced', res.get('same_frame', True))):
                    arm_enforced = True
                if res.get('arm_q') is not None:
                    prev_q = res['arm_q']
                is_reach = bool(res.get('reachable'))
                mc = res.get('min_clearance_m')
                mc_f = float(mc) if isinstance(mc, (int, float)) and math.isfinite(float(mc)) else None
                pose_ok = res.get('pose_ok') is True
                j_margin = res.get('joint_margin_rad')
                j_ok = isinstance(j_margin, (int, float)) and float(j_margin) >= -DEFAULT_LIMIT_EPS_RAD
                clr_pair = res.get('clearance_pair')
                is_table_pair = _is_table_clearance_pair(clr_pair) if clr_pair is not None else True
                if frame_pos == 0:
                    baseline_t0_reachable = is_reach
                    baseline_t0_clr = mc_f
                    baseline_t0_table_slack_eligible = bool(
                        (not is_reach)
                        and pose_ok
                        and j_ok
                        and mc_f is not None
                        and mc_f < 0.0
                        and is_table_pair
                    )
                if not is_reach:
                    viol_frames += 1
                    is_inherited_t0_slack = (
                        baseline_t0_table_slack_eligible
                        and baseline_t0_clr is not None
                        and mc_f is not None
                        and pose_ok
                        and j_ok
                        and is_table_pair
                        and mc_f >= baseline_t0_clr - TABLE_START_SLACK_M
                    )
                    if not is_inherited_t0_slack:
                        new_viol_frames += 1
                if bool(res.get('needs_reconfigure')):
                    reconfig_frames += 1
                pe = res.get('pos_err_m')
                if isinstance(pe, (int, float)) and math.isfinite(float(pe)):
                    max_pos_err = max(max_pos_err, float(pe))
                if mc_f is not None:
                    min_clr = min(min_clr, mc_f)
            if measured_any:
                arm_status = 'measured'
                total_arm_viol += viol_frames
                total_new_arm_viol += new_viol_frames
                arm_by_side[str(side)] = dict(
                    violation_frames=int(viol_frames),
                    new_violation_frames=int(new_viol_frames),
                    baseline_t0_reachable=baseline_t0_reachable,
                    baseline_t0_clearance_m=round(baseline_t0_clr, 6) if baseline_t0_clr is not None else UNMEASURED,
                    max_pos_err_m=round(max_pos_err, 6),
                    min_clearance_m=round(min_clr, 6) if math.isfinite(min_clr) else UNMEASURED,
                    needs_reconfigure_frames=int(reconfig_frames),
                )
            else:
                arm_by_side[str(side)] = dict(
                    violation_frames=0,
                    new_violation_frames=0,
                    baseline_t0_reachable=None,
                    baseline_t0_clearance_m=UNMEASURED,
                    max_pos_err_m=UNMEASURED,
                    min_clearance_m=UNMEASURED,
                    needs_reconfigure_frames=0,
                )

    if not arm_by_side and isinstance(wk, Mapping):
        for side in sorted(wk.keys()):
            arm_by_side[str(side)] = dict(
                violation_frames=0,
                new_violation_frames=0,
                baseline_t0_reachable=None,
                baseline_t0_clearance_m=UNMEASURED,
                max_pos_err_m=UNMEASURED,
                min_clearance_m=UNMEASURED,
                needs_reconfigure_frames=0,
            )

    arm_viol_doc = dict(
        by_side=arm_by_side,
        total_violation_frames=int(total_arm_viol),
        total_new_violation_frames=int(total_new_arm_viol),
        same_frame=bool(arm_same_frame),
        enforced=bool(arm_enforced),
        status=arm_status,
    )

    # All-chain posture drift
    if isinstance(precomputed_chain_drift, Mapping):
        chain_drift = unfreeze_for_json(dict(precomputed_chain_drift))
    elif model is not None:
        from .kin_api import compute_all_chain_fidelity, discover_active_chains

        chains = discover_active_chains(model, model_meta)
        chain_drift = compute_all_chain_fidelity(
            model=model,
            model_meta=model_meta,
            chains=chains,
            ref_tracks=ref_tracks,
            row_or_dense=None,
            step_series=step_series,
            sample_hand_ref_fn=sample_hand_reference_track,
            evaluated=True,
        )
    else:
        chain_drift = dict(
            chains=[],
            worst_idle_chain=None,
            worst_active_chain=None,
            contact_partition_status=UNMEASURED,
            status=UNMEASURED,
        )

    # Contact load summary
    ct = (telemetry or {}).get('contact_telemetry') if isinstance(telemetry, Mapping) else None
    by_obj_raw = ct.get('by_object') if isinstance(ct, Mapping) else None
    by_obj_summary: dict[str, Any] = {}
    if isinstance(by_obj_raw, Mapping):
        for oid, odata in sorted(by_obj_raw.items()):
            if not isinstance(odata, Mapping):
                continue
            pk_raw = odata.get('peak_force_n', 0.0)
            pk_val = (
                max((float(v) for v in pk_raw.values() if isinstance(v, (int, float))), default=0.0)
                if isinstance(pk_raw, Mapping)
                else (float(pk_raw) if isinstance(pk_raw, (int, float)) else 0.0)
            )
            mf_raw = odata.get('mean_active_force_n', odata.get('mean_force_n', 0.0))
            mf_val = (
                max((float(v) for v in mf_raw.values() if isinstance(v, (int, float))), default=0.0)
                if isinstance(mf_raw, Mapping)
                else (float(mf_raw) if isinstance(mf_raw, (int, float)) else 0.0)
            )
            as_raw = odata.get('active_steps', 0)
            as_val = (
                max((int(v) for v in as_raw.values() if isinstance(v, (int, float))), default=0)
                if isinstance(as_raw, Mapping)
                else (int(as_raw) if isinstance(as_raw, (int, float)) else 0)
            )
            rr_raw = odata.get('region_ratios')
            rr_val = (
                max((float(v) for v in rr_raw.values() if isinstance(v, (int, float))), default=0.0)
                if isinstance(rr_raw, Mapping)
                else float(odata.get('active_ratio', 0.0) or 0.0)
            )
            by_obj_summary[str(oid)] = dict(
                peak_force_n=round(pk_val, 4),
                mean_force_n=round(mf_val, 4),
                active_steps=as_val,
                active_ratio=round(rr_val, 4),
                region_ratios=dict(rr_raw) if isinstance(rr_raw, Mapping) else {},
            )
    has_measured_contacts = False
    if isinstance(ct, Mapping) and ct.get('status') != UNMEASURED and isinstance(by_obj_raw, Mapping):
        if len(trace_rows) > 0:
            has_measured_contacts = any(
                isinstance(r, Mapping)
                and isinstance(r.get('observation'), Mapping)
                and r['observation'].get('contacts') is not None
                for r in trace_rows
            )
        elif isinstance(step_series, Mapping):
            n_ss = int(step_series.get('n_steps', 0) or 0)
            has_measured_contacts = bool(
                n_ss > 0 and _has_valid_contact_offsets(step_series.get('contact_table'), n_ss)
            )
        elif by_obj_summary:
            has_measured_contacts = True
    contact_status = 'measured' if has_measured_contacts else UNMEASURED

    from ._stability_diag import compute_in_hand_stability

    in_hand_stability = compute_in_hand_stability(step_series, model=model, model_meta=model_meta)

    return unfreeze_for_json(dict(
        schema='trajectory.eval_diagnostics.v1',
        first_failure=ff_clean,
        slip_vec=slip_vec,
        torque_deficit_axis=torque_deficit,
        arm_reachability_violations=arm_viol_doc,
        all_chain_posture_drift=chain_drift,
        contact_load_summary=dict(by_object=by_obj_summary, status=contact_status),
        in_hand_stability=in_hand_stability,
    ))


__all__ = [
    'HandContactAccumulator',
    'HandReferenceTrack',
    'build_candidate_step_series',
    'build_contact_lookup',
    'build_eval_diagnostics',
    'compute_segment_telemetry',
    'detect_slice_phase_transitions_and_extrema',
    'extract_scene_video_hand_track',
    'load_step_series',
    'sample_hand_reference_track',
    'save_step_series_npz',
    'slice_step_series_and_compute_telemetry',
    'slice_step_series_range',
    'slice_step_series_window',
    'slice_step_series_window_and_compute_telemetry',
]
