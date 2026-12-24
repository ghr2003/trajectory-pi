"""White-box object reference track resolution and pose interpolation helpers.

Embodiment- and object-agnostic kinematics helpers: zero hardware-bound action verbs,
zero hardcoded digit/object names, and zero hidden search loops.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import mujoco
import numpy as np

from .kinematics_math import (
    quat_hemisphere_align,
    quat_normalize_wxyz,
    quat_slerp_wxyz,
)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def _clip_f4_safe_1d(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip 1D array to scalar hardware bounds while staying inside [lo, hi] after float32 quantization."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if math.isfinite(lo):
        lo32 = np.float32(lo)
        if float(lo32) < lo:
            lo32 = np.nextafter(lo32, np.float32(np.inf))
        out = np.maximum(out, float(lo32))
    if math.isfinite(hi):
        hi32 = np.float32(hi)
        if float(hi32) > hi:
            hi32 = np.nextafter(hi32, np.float32(-np.inf))
        out = np.minimum(out, float(hi32))
    return out


def _interp_pose_track(
    times_s: np.ndarray,
    pos_m: np.ndarray,
    quat_wxyz: np.ndarray,
    query_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized linear/SLERP pose interpolation with hemisphere alignment."""
    rt = np.asarray(times_s, dtype=np.float64).reshape(-1)
    p = np.asarray(pos_m, dtype=np.float64).reshape(-1, 3)
    q = quat_hemisphere_align(quat_normalize_wxyz(np.asarray(quat_wxyz, dtype=np.float64).reshape(-1, 4)))
    qt = np.asarray(query_t, dtype=np.float64).reshape(-1)
    if rt.size == 0 or qt.size == 0:
        return np.zeros((qt.size, 3), dtype=np.float64), np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (qt.size, 1))
    if rt.size == 1:
        return (
            np.broadcast_to(p[:1], (qt.size, 3)).copy(),
            np.broadcast_to(q[:1], (qt.size, 4)).copy(),
        )
    clamped = np.clip(qt, rt[0], rt[-1])
    p_out = np.stack([np.interp(clamped, rt, p[:, d]) for d in range(3)], axis=-1)
    right = np.clip(np.searchsorted(rt, clamped, side='right'), 1, len(rt) - 1)
    left = right - 1
    denom = rt[right] - rt[left]
    u = np.where(denom > 1e-12, np.clip((clamped - rt[left]) / np.where(denom > 1e-12, denom, 1.0), 0.0, 1.0), 0.0)
    q_out = quat_hemisphere_align(quat_slerp_wxyz(q[left], q[right], u))
    return p_out, q_out


def _scene_coupling_bundle(ctx: Any) -> tuple[Any, Any, Any]:
    scene = getattr(ctx, '_scene', None)
    if scene is None:
        return None, None, None
    return scene, getattr(scene, 'coupling_contract', None), getattr(scene, 'coupling', None)


def resolve_object_reference_track(
    ctx: Any,
    obj_id: Any,
    *,
    t0: float | None = None,
    t1: float | None = None,
) -> dict[str, Any]:
    """Return authoritative reference 6-DoF pose trajectory for ``obj_id`` from scene coupling data."""
    from .kin_api import _resolve_body_or_geom

    scene, contract, arrays = _scene_coupling_bundle(ctx)
    if scene is None:
        raise ValueError('Object reference trajectories require a bound Scene')
    if not isinstance(contract, Mapping) or not isinstance(arrays, Mapping):
        raise ValueError('Bound Scene has no coupling reference_body_pose track')
    cap_entities = contract.get('capture_entities')
    if not isinstance(cap_entities, Mapping) or 'reference_time_s' not in arrays or 'reference_body_pose' not in arrays:
        raise ValueError('Scene coupling contract missing capture_entities or reference_body_pose')

    obj_bid, _ = _resolve_body_or_geom(ctx.model, obj_id, model_meta=ctx._static_meta)
    cap_keys = list(cap_entities.keys())
    raw_key = str(obj_id).strip().removeprefix('object:') if isinstance(obj_id, str) else ''

    matched_key: str | None = None
    if raw_key and raw_key in cap_entities:
        matched_key = raw_key
    else:
        for k in cap_keys:
            entry = cap_entities.get(k)
            if isinstance(entry, Mapping) and entry.get('body_id') is not None and int(entry['body_id']) == int(obj_bid):
                matched_key = str(k)
                break
    if matched_key is None:
        raise KeyError(
            f'Object {obj_id!r} (body_id={obj_bid}) has no reference_body_pose in capture_entities={cap_keys}'
        )

    idx = cap_keys.index(matched_key)
    rt = np.asarray(arrays['reference_time_s'], dtype=np.float64).reshape(-1)
    poses = np.asarray(arrays['reference_body_pose'][:, idx], dtype=np.float64).reshape(-1, 7)
    pos = poses[:, :3].copy()
    quat = quat_hemisphere_align(quat_normalize_wxyz(poses[:, 3:7]))

    if t0 is not None or t1 is not None:
        lo = float(rt[0] if t0 is None else t0)
        hi = float(rt[-1] if t1 is None else t1)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
            raise ValueError(f'Invalid time range ({t0}, {t1})')
        inner = rt[(rt > lo) & (rt < hi)]
        q_t = np.unique(np.concatenate([[lo], inner, [hi]])) if hi > lo else np.array([lo], dtype=np.float64)
        pos, quat = _interp_pose_track(rt, pos, quat, q_t)
        rt = q_t

    poses_wxyz = np.concatenate([pos, quat], axis=-1)
    for arr in (rt, pos, quat, poses_wxyz):
        arr.flags.writeable = False
    body_name = str(mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, obj_bid) or f'body_{obj_bid}')
    return {
        'entity_id': matched_key,
        'body_id': int(obj_bid),
        'body_name': body_name,
        'times_s': rt,
        'pos_world_m': pos,
        'quat_wxyz': quat,
        'poses_wxyz': poses_wxyz,
    }


def resolve_passive_joint_reference_track(
    ctx: Any,
    joint_name: str,
    *,
    t0: float | None = None,
    t1: float | None = None,
) -> dict[str, Any] | None:
    """Return authoritative scalar passive-joint reference track from scene coupling data, or ``None``."""
    scene, contract, arrays = _scene_coupling_bundle(ctx)
    if scene is None or not isinstance(contract, Mapping) or not isinstance(arrays, Mapping):
        return None
    pnames = [str(n) for n in (contract.get('passive_joint_names') or ())]
    if not pnames or 'reference_time_s' not in arrays or 'reference_passive_qpos' not in arrays:
        return None
    target_name = str(joint_name).strip()
    if target_name not in pnames:
        return None
    idx = pnames.index(target_name)
    rt = np.asarray(arrays['reference_time_s'], dtype=np.float64).reshape(-1)
    q_all = np.asarray(arrays['reference_passive_qpos'], dtype=np.float64)
    if q_all.ndim != 2 or q_all.shape[0] != rt.size or idx >= q_all.shape[1]:
        raise ValueError(
            f'Malformed reference_passive_qpos shape {q_all.shape} for {rt.size} times and {len(pnames)} joints'
        )
    q_tr = q_all[:, idx].copy()
    if not bool(np.isfinite(q_tr).all()):
        raise ValueError(f'Non-finite values in reference_passive_qpos for joint {target_name!r}')
    if t0 is not None or t1 is not None:
        lo = float(rt[0] if t0 is None else t0)
        hi = float(rt[-1] if t1 is None else t1)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
            raise ValueError(f'Invalid time range ({t0}, {t1})')
        inner = rt[(rt > lo) & (rt < hi)]
        q_t = np.unique(np.concatenate([[lo], inner, [hi]])) if hi > lo else np.array([lo], dtype=np.float64)
        q_tr = np.interp(np.clip(q_t, rt[0], rt[-1]), rt, q_tr)
        rt = q_t
    else:
        rt = rt.copy()
    rt.flags.writeable = False
    q_tr.flags.writeable = False
    return {
        'joint_name': target_name,
        'times_s': rt,
        'qpos': q_tr,
        'source': 'coupling_contract.reference_passive_qpos',
    }


def _build_actuator_qpos_map(model: mujoco.MjModel) -> dict[int, int]:
    """Map joint actuator id -> qpos address for 1-DoF joint actuators."""
    out: dict[int, int] = {}
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        if 0 <= jid < int(model.njnt):
            jtype = int(model.jnt_type[jid])
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                out[aid] = int(model.jnt_qposadr[jid])
    return out


__all__ = [
    '_build_actuator_qpos_map',
    '_clip_f4_safe_1d',
    '_interp_pose_track',
    '_unit_vec',
    'resolve_object_reference_track',
    'resolve_passive_joint_reference_track',
]
