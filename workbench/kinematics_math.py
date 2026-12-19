"""Stateless white-box SO(3), SE(3), and MuJoCo kinematics helpers (`ctx.math`).

Strictly white-box: zero hidden IK loops, zero hidden optimizers, zero implicit smoothing.
All quaternions use MuJoCo `[w, x, y, z]` scalar-first ordering.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np


_IDENT_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _readonly_copy(arr: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def quat_normalize_wxyz(quat: Any) -> np.ndarray:
    """Normalize `(..., 4)` wxyz quaternions; zero-norm inputs become `[1, 0, 0, 0]`."""
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f'Expected quaternion last dim 4, got shape {q.shape}')
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    valid = np.isfinite(norm) & (norm > 1e-12)
    safe = np.where(valid, norm, 1.0)
    out = np.where(valid, q / safe, _IDENT_QUAT)
    return out


def quat_hemisphere_align(quats: Any, ref: Any = None, *, axis: int = 0) -> np.ndarray:
    """Align `(..., 4)` wxyz quaternions to shortest-arc hemisphere (`dot >= 0`).

    If `ref` is provided, each quaternion in `quats` is aligned against `ref` (broadcastable).
    Otherwise, sequential alignment is performed along `axis` (`dot(q[t-1], q[t]) < 0 => -q[t]`).
    """
    q = quat_normalize_wxyz(quats).copy()
    if ref is not None:
        r = quat_normalize_wxyz(ref)
        dots = np.sum(q * r, axis=-1, keepdims=True)
        return np.where(dots < 0.0, -q, q)

    if q.ndim < 2:
        return q if q[0] >= 0.0 else -q
    ax = axis % q.ndim
    if ax == q.ndim - 1:
        raise ValueError('Cannot sequentially align along the quaternion component axis (-1)')
    q_moved = np.moveaxis(q, ax, 0)
    n_steps = q_moved.shape[0]
    if n_steps == 0:
        return q
    if n_steps == 1:
        if q_moved.ndim == 2 and q_moved[0, 0] < 0.0:
            q_moved[0] = -q_moved[0]
        return np.moveaxis(q_moved, 0, ax)
    for t in range(1, n_steps):
        dots = np.sum(q_moved[t - 1] * q_moved[t], axis=-1, keepdims=True)
        q_moved[t] = np.where(dots < 0.0, -q_moved[t], q_moved[t])
    return np.moveaxis(q_moved, 0, ax)


def quat_conj_wxyz(quat: Any) -> np.ndarray:
    """Quaternion conjugate `[w, -x, -y, -z]`."""
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f'Expected quaternion last dim 4, got shape {q.shape}')
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul_wxyz(a: Any, b: Any) -> np.ndarray:
    """Hamilton product `a * b` in `[w, x, y, z]` convention."""
    qa = quat_normalize_wxyz(a)
    qb = quat_normalize_wxyz(b)
    aw, ax, ay, az = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    bw, bx, by, bz = qb[..., 0], qb[..., 1], qb[..., 2], qb[..., 3]
    out = np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )
    return quat_normalize_wxyz(out)


def rotvec_to_quat_wxyz(rotvec: Any) -> np.ndarray:
    """Exponential map from `(..., 3)` axis-angle rotvec (rad) to unit `(..., 4)` wxyz quat."""
    rv = np.asarray(rotvec, dtype=np.float64)
    if rv.shape[-1] != 3:
        raise ValueError(f'Expected rotvec last dim 3, got shape {rv.shape}')
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = ang <= 1e-12
    safe_ang = np.where(small, 1.0, ang)
    scale = np.where(small, 0.5 - (ang * ang) / 48.0, np.sin(0.5 * ang) / safe_ang)
    w = np.cos(0.5 * ang)
    return quat_normalize_wxyz(np.concatenate([w, rv * scale], axis=-1))


def quat_to_rotvec_wxyz(quat: Any) -> np.ndarray:
    """Principal logarithm from unit `(..., 4)` wxyz quat to `(..., 3)` axis-angle rotvec (rad)."""
    q = quat_normalize_wxyz(quat)
    w = q[..., 0]
    v = q[..., 1:]
    flip = w < 0.0
    w_pos = np.where(flip, -w, w)
    v_pos = np.where(flip[..., None], -v, v)
    v_norm = np.linalg.norm(v_pos, axis=-1)
    theta = 2.0 * np.arctan2(v_norm, np.maximum(w_pos, 0.0))
    small = v_norm <= 1e-12
    safe_v = np.where(small, 1.0, v_norm)
    scale = np.where(small, 2.0, theta / safe_v)
    return v_pos * scale[..., None]


def quat_rotvec_diff_wxyz(q_target: Any, q_source: Any) -> np.ndarray:
    """World-frame relative rotation vector `log(R_target @ R_source.T)` in radians.

    Satisfies `exp(rotvec) * q_source == q_target` (up to double cover) and `||rotvec|| == angle_diff`.
    """
    qt = quat_normalize_wxyz(q_target)
    qs = quat_normalize_wxyz(q_source)
    q_rel = quat_mul_wxyz(qt, quat_conj_wxyz(qs))
    return quat_to_rotvec_wxyz(q_rel)


def quat_angle_diff_rad(q0: Any, q1: Any) -> np.ndarray:
    """Geodesic angle `2 * atan2(||v_rel||, |w_rel|)` in `[0, pi]` between wxyz quaternions."""
    qa = quat_normalize_wxyz(q0)
    qb = quat_normalize_wxyz(q1)
    w1, v1 = qa[..., :1], qa[..., 1:]
    w2, v2 = qb[..., :1], qb[..., 1:]
    w_rel = w1[..., 0] * w2[..., 0] + np.sum(v1 * v2, axis=-1)
    v_rel = w1 * v2 - w2 * v1 - np.cross(v1, v2)
    return 2.0 * np.arctan2(np.linalg.norm(v_rel, axis=-1), np.abs(w_rel))


def quat_slerp_wxyz(q0: Any, q1: Any, u: Any) -> np.ndarray:
    """Double-cover-safe vectorized SLERP between `[w, x, y, z]` unit quaternions.

    Enforces shortest-arc hemisphere alignment (`dot(q0, q1) < 0 => q1 = -q1`) and
    supports scalar or array `u` in `[0, 1]`.
    """
    a = quat_normalize_wxyz(q0)
    b = quat_normalize_wxyz(q1)
    w_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    a, b, w_b = np.broadcast_arrays(a, b, w_arr[..., None])
    w_s = w_b[..., 0]

    dot = np.sum(a * b, axis=-1)
    b_aligned = np.where(dot[..., None] < 0.0, -b, b)
    dot_abs = np.clip(np.abs(dot), 0.0, 1.0)

    # IEEE-754 near-collinear threshold matching canonical SLERP (sin(theta) < 1e-7).
    close = dot_abs > (1.0 - 1e-7)
    theta = np.arccos(np.where(close, 1.0, dot_abs))
    sin_t = np.sin(theta)
    safe_sin = np.where(close | (np.abs(sin_t) < 1e-12), 1.0, sin_t)
    s0 = np.where(close, 1.0 - w_s, np.sin((1.0 - w_s) * theta) / safe_sin)
    s1 = np.where(close, w_s, np.sin(w_s * theta) / safe_sin)
    out = s0[..., None] * a + s1[..., None] * b_aligned
    return quat_normalize_wxyz(out)


def mat3_to_quat_wxyz(R: Any) -> np.ndarray:
    """Vectorized pure-NumPy Shepperd conversion `(..., 3, 3) -> (..., 4)` `[w, x, y, z]`."""
    arr = np.asarray(R, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (3, 3):
        raise ValueError(f'Expected rotation matrices (..., 3, 3), got {arr.shape}')
    orig_shape = arr.shape[:-2]
    M = arr.reshape(-1, 3, 3)
    n = M.shape[0]
    if n == 0:
        return np.empty((*orig_shape, 4), dtype=np.float64)

    r00, r01, r02 = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2]
    r10, r11, r12 = M[:, 1, 0], M[:, 1, 1], M[:, 1, 2]
    r20, r21, r22 = M[:, 2, 0], M[:, 2, 1], M[:, 2, 2]

    t0 = 1.0 + r00 + r11 + r22
    t1 = 1.0 + r00 - r11 - r22
    t2 = 1.0 - r00 + r11 - r22
    t3 = 1.0 - r00 - r11 + r22

    branch = np.argmax(np.stack((t0, t1, t2, t3), axis=-1), axis=-1)
    q = np.empty((n, 4), dtype=np.float64)

    m0 = branch == 0
    if np.any(m0):
        s = 2.0 * np.sqrt(np.maximum(t0[m0], 1e-30))
        inv_s = 1.0 / s
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (r21[m0] - r12[m0]) * inv_s
        q[m0, 2] = (r02[m0] - r20[m0]) * inv_s
        q[m0, 3] = (r10[m0] - r01[m0]) * inv_s

    m1 = branch == 1
    if np.any(m1):
        s = 2.0 * np.sqrt(np.maximum(t1[m1], 1e-30))
        inv_s = 1.0 / s
        q[m1, 0] = (r21[m1] - r12[m1]) * inv_s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (r10[m1] + r01[m1]) * inv_s
        q[m1, 3] = (r02[m1] + r20[m1]) * inv_s

    m2 = branch == 2
    if np.any(m2):
        s = 2.0 * np.sqrt(np.maximum(t2[m2], 1e-30))
        inv_s = 1.0 / s
        q[m2, 0] = (r02[m2] - r20[m2]) * inv_s
        q[m2, 1] = (r10[m2] + r01[m2]) * inv_s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (r12[m2] + r21[m2]) * inv_s

    m3 = branch == 3
    if np.any(m3):
        s = 2.0 * np.sqrt(np.maximum(t3[m3], 1e-30))
        inv_s = 1.0 / s
        q[m3, 0] = (r10[m3] - r01[m3]) * inv_s
        q[m3, 1] = (r02[m3] + r20[m3]) * inv_s
        q[m3, 2] = (r12[m3] + r21[m3]) * inv_s
        q[m3, 3] = 0.25 * s

    return quat_normalize_wxyz(q).reshape((*orig_shape, 4))


def quat_wxyz_to_mat3(quat: Any) -> np.ndarray:
    """Convert `(..., 4)` `[w, x, y, z]` unit quaternion to `(..., 3, 3)` rotation matrix."""
    q = quat_normalize_wxyz(quat)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    row1 = np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    row2 = np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def smoothstep(x: Any, edge0: float = 0.0, edge1: float = 1.0, *, order: int = 5) -> np.ndarray | float:
    """Clamped C1 cubic (`order=3`) or C2 quintic (`order=5`, default) smoothstep."""
    e0, e1 = float(edge0), float(edge1)
    if not (math.isfinite(e0) and math.isfinite(e1)):
        raise ValueError(f'edge0 and edge1 must be finite, got ({edge0!r}, {edge1!r})')
    if order not in (3, 5):
        raise ValueError(f'smoothstep order must be 3 or 5, got {order!r}')
    is_scalar = np.ndim(x) == 0
    arr = np.asarray(x, dtype=np.float64)
    span = e1 - e0
    if abs(span) <= 1e-12:
        out = np.where(arr >= e1, 1.0, 0.0)
    else:
        u = np.clip((arr - e0) / span, 0.0, 1.0)
        if order == 3:
            out = u * u * (3.0 - 2.0 * u)
        else:
            out = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    return float(out) if is_scalar else out


def world_to_frame(points: Any, origin: Any, rot: Any) -> np.ndarray:
    """Transform `(..., 3)` world points into a local frame `(origin, rot)`."""
    pts = np.asarray(points, dtype=np.float64)
    orig = np.asarray(origin, dtype=np.float64).reshape(3)
    R = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    return (pts - orig) @ R


def frame_to_world(points: Any, origin: Any, rot: Any) -> np.ndarray:
    """Transform `(..., 3)` local-frame points into world coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    orig = np.asarray(origin, dtype=np.float64).reshape(3)
    R = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    return pts @ R.T + orig


class Pose:
    """Immutable white-box SE(3) pose `(pos, rot, quat)` in `[w, x, y, z]` order."""

    __slots__ = ('pos', 'rot', 'quat')

    def __init__(self, pos: Any, rot: Any = None, *, quat: Any = None):
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(3)
        if rot is not None:
            rot_arr = np.asarray(rot, dtype=np.float64).reshape(3, 3)
            quat_arr = quat_hemisphere_align(mat3_to_quat_wxyz(rot_arr)) if quat is None else quat_normalize_wxyz(np.asarray(quat, dtype=np.float64).reshape(4))
        elif quat is not None:
            quat_arr = quat_normalize_wxyz(np.asarray(quat, dtype=np.float64).reshape(4))
            rot_arr = quat_wxyz_to_mat3(quat_arr)
        else:
            rot_arr = np.eye(3, dtype=np.float64)
            quat_arr = _IDENT_QUAT.copy()
        object.__setattr__(self, 'pos', _readonly_copy(pos_arr))
        object.__setattr__(self, 'rot', _readonly_copy(rot_arr))
        object.__setattr__(self, 'quat', _readonly_copy(quat_arr))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('Pose is immutable')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('Pose is immutable')

    def to_local(self, points: Any) -> np.ndarray:
        return world_to_frame(points, self.pos, self.rot)

    def to_world(self, points: Any) -> np.ndarray:
        return frame_to_world(points, self.pos, self.rot)

    def inv(self) -> Pose:
        rt = self.rot.T
        return Pose(-(rt @ self.pos), rt)

    def compose(self, other: Pose) -> Pose:
        o = other if isinstance(other, Pose) else _coerce_single_pose(other)
        return Pose(self.pos + self.rot @ o.pos, self.rot @ o.rot)

    def as_pose7(self) -> np.ndarray:
        return np.concatenate([self.pos, self.quat]).astype(np.float64)

    def as_mat4(self) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.rot
        m[:3, 3] = self.pos
        return m

    @classmethod
    def from_pose7(cls, pose7: Any) -> Pose:
        arr = np.asarray(pose7, dtype=np.float64).reshape(7)
        return cls(arr[:3], quat=arr[3:7])

    @classmethod
    def from_mat4(cls, mat4: Any) -> Pose:
        m = np.asarray(mat4, dtype=np.float64).reshape(4, 4)
        return cls(m[:3, 3], m[:3, :3])

    def __repr__(self) -> str:
        p, q = self.pos, self.quat
        return f'Pose(pos=[{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}], quat=[{q[0]:.4f},{q[1]:.4f},{q[2]:.4f},{q[3]:.4f}])'


def _coerce_single_pose(obj: Any) -> Pose:
    if isinstance(obj, Pose):
        return obj
    arr = np.asarray(obj, dtype=np.float64)
    if arr.shape == (7,):
        return Pose.from_pose7(arr)
    if arr.shape == (4, 4):
        return Pose.from_mat4(arr)
    raise ValueError(f'Expected Pose, (7,) pose7, or (4,4) matrix; got shape {arr.shape}')


def _coerce_pose_sequence(obj: Any) -> tuple[list[Pose], str]:
    if isinstance(obj, Pose):
        return [obj], 'single_pose'
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], Pose):
        return [p if isinstance(p, Pose) else _coerce_single_pose(p) for p in obj], 'pose_list'
    arr = np.asarray(obj, dtype=np.float64)
    if arr.shape in ((7,), (4, 4)):
        return [_coerce_single_pose(arr)], 'pose7_single'
    if arr.ndim == 2 and arr.shape[1] == 7:
        return [Pose.from_pose7(row) for row in arr], 'pose7_seq'
    if arr.ndim == 3 and arr.shape[1:] == (4, 4):
        return [Pose.from_mat4(mat) for mat in arr], 'pose7_seq'
    raise ValueError(f'Unsupported pose sequence shape {arr.shape}')


def rigid_carry(source_poses: Any, anchor_start_pose: Any, anchor_target_poses: Any) -> Any:
    """Pure SE(3) rigid-body carry: `T_out(t) = T_anchor_target(t) @ inv(T_anchor_start) @ T_source(t)`."""
    src_list, src_mode = _coerce_pose_sequence(source_poses)
    anchor0_inv = _coerce_single_pose(anchor_start_pose).inv()
    tgt_list, tgt_mode = _coerce_pose_sequence(anchor_target_poses)
    n = len(tgt_list)
    if len(src_list) not in (1, n):
        raise ValueError(f'source_poses length ({len(src_list)}) must be 1 or match target length ({n})')
    out = [tgt_list[i].compose(anchor0_inv.compose(src_list[0] if len(src_list) == 1 else src_list[i])) for i in range(n)]
    if tgt_mode == 'single_pose' and src_mode == 'single_pose':
        return out[0]
    if tgt_mode == 'pose_list' or (tgt_mode == 'single_pose' and src_mode == 'pose_list'):
        return out
    if tgt_mode == 'pose7_single' and len(out) == 1:
        return out[0].as_pose7()
    return np.stack([p.as_pose7() for p in out], axis=0)


def _resolve_body_id(model: mujoco.MjModel, body_ref: int | str) -> int:
    if isinstance(body_ref, (int, np.integer)) and not isinstance(body_ref, bool):
        bid = int(body_ref)
        if not (0 <= bid < int(model.nbody)):
            raise ValueError(f'Body id out of range: {bid}')
        return bid
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(body_ref)))
    if bid < 0:
        raise KeyError(f'Unknown MuJoCo body: {body_ref!r}')
    return bid


def mj_jac_view(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bodies: int | str | Sequence[int | str],
    points: Any = None,
    *,
    local_points: bool = False,
) -> dict[str, dict[str, Any]]:
    """Transparent read-only wrapper around `mujoco.mj_jac` / `mujoco.mj_jacBody`.

    Zero optimization, zero IK solving: returns `{body_name: {'body_id', 'point_world_m', 'jacp', 'jacr'}}`
    with read-only `(3, nv)` float64 arrays.
    """
    if model is None or data is None:
        raise ValueError('mj_jac_view requires valid MuJoCo model and data')
    single = isinstance(bodies, (int, str, np.integer)) and not isinstance(bodies, bool)
    body_seq: list[int | str] = [bodies] if single else list(bodies)
    if not body_seq:
        return {}

    pts_arr: np.ndarray | None = None
    if points is not None:
        raw_p = np.asarray(points, dtype=np.float64)
        if raw_p.shape == (3,):
            pts_arr = np.broadcast_to(raw_p[None, :], (len(body_seq), 3)).copy()
        elif raw_p.ndim == 2 and raw_p.shape == (len(body_seq), 3):
            pts_arr = raw_p.copy()
        else:
            raise ValueError(f'points shape {raw_p.shape} incompatible with {len(body_seq)} bodies')
        if not np.isfinite(pts_arr).all():
            raise ValueError('points contains non-finite values')

    nv = int(model.nv)
    out: dict[str, dict[str, Any]] = {}
    for idx, bref in enumerate(body_seq):
        bid = _resolve_body_id(model, bref)
        bname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f'body_{bid}')
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)
        if pts_arr is None:
            mujoco.mj_jacBody(model, data, jacp, jacr, bid)
            pt_w = np.asarray(data.xpos[bid], dtype=np.float64).copy()
        else:
            pt = pts_arr[idx]
            if local_points:
                pt_w = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3) @ pt + np.asarray(data.xpos[bid], dtype=np.float64)
            else:
                pt_w = pt
            mujoco.mj_jac(model, data, jacp, jacr, pt_w, bid)
        jacp.flags.writeable = False
        jacr.flags.writeable = False
        pt_ro = _readonly_copy(pt_w)
        out[bname] = {
            'body_id': bid,
            'point_world_m': pt_ro,
            'jacp': jacp,
            'jacr': jacr,
        }
    return out


def mesh_local_points(
    model: mujoco.MjModel,
    entity: int | str | Sequence[int | str],
    *,
    include_subtree: bool = True,
    include_primitives: bool = False,
) -> dict[str, Any]:
    """Extract mesh (and optionally primitive geom extrema) vertices for `entity` in body-local frame (read-only).

    Supports body name/id, geom name/id, or sequence of body/geom names/ids.
    """
    if model is None:
        raise ValueError('mesh_local_points requires a valid MuJoCo model')

    def _descendants(root_bid: int) -> set[int]:
        sel = {int(root_bid)}
        if not include_subtree:
            return sel
        changed = True
        while changed:
            changed = False
            for b in range(int(model.nbody)):
                if b not in sel and int(model.body_parentid[b]) in sel:
                    sel.add(b)
                    changed = True
        return sel

    geom_ids: list[int] = []
    ref_body_id: int | None = None
    items = [entity] if isinstance(entity, (int, str, np.integer)) and not isinstance(entity, bool) else list(entity)
    for item in items:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            bid = _resolve_body_id(model, int(item))
            if ref_body_id is None:
                ref_body_id = bid
            bset = _descendants(bid)
            geom_ids.extend(g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) in bset)
        else:
            s = str(item)
            gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, s))
            if gid >= 0:
                geom_ids.append(gid)
                if ref_body_id is None:
                    ref_body_id = int(model.geom_bodyid[gid])
            else:
                bid = _resolve_body_id(model, s)
                if ref_body_id is None:
                    ref_body_id = bid
                bset = _descendants(bid)
                geom_ids.extend(g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) in bset)

    # Deduplicate while preserving deterministic order.
    seen_g: set[int] = set()
    uniq_geoms = [g for g in geom_ids if not (g in seen_g or seen_g.add(g))]
    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    pts_chunks: list[np.ndarray] = []
    geom_names: list[str] = []

    def _rel_transform_to_ref(body_id: int) -> tuple[np.ndarray, np.ndarray]:
        if ref_body_id is None or body_id == ref_body_id or body_id < 0:
            return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        chain: list[int] = []
        cur = int(body_id)
        while cur > 0 and cur != ref_body_id:
            chain.append(cur)
            cur = int(model.body_parentid[cur])
        if cur != ref_body_id:
            # Target geom sits outside ref_body_id subtree -> use world-chain diff
            R_ref = np.eye(3, dtype=np.float64)
            t_ref = np.zeros(3, dtype=np.float64)
            rc = int(ref_body_id)
            ref_chain: list[int] = []
            while rc > 0:
                ref_chain.append(rc)
                rc = int(model.body_parentid[rc])
            for b in reversed(ref_chain):
                R_b = quat_wxyz_to_mat3(np.asarray(model.body_quat[b], dtype=np.float64))
                t_b = np.asarray(model.body_pos[b], dtype=np.float64)
                t_ref = t_ref + R_ref @ t_b
                R_ref = R_ref @ R_b
            R_sub = np.eye(3, dtype=np.float64)
            t_sub = np.zeros(3, dtype=np.float64)
            for b in reversed(chain):
                R_b = quat_wxyz_to_mat3(np.asarray(model.body_quat[b], dtype=np.float64))
                t_b = np.asarray(model.body_pos[b], dtype=np.float64)
                t_sub = t_sub + R_sub @ t_b
                R_sub = R_sub @ R_b
            return R_ref.T @ R_sub, R_ref.T @ (t_sub - t_ref)
        R_acc = np.eye(3, dtype=np.float64)
        t_acc = np.zeros(3, dtype=np.float64)
        for b in reversed(chain):
            R_b = quat_wxyz_to_mat3(np.asarray(model.body_quat[b], dtype=np.float64))
            t_b = np.asarray(model.body_pos[b], dtype=np.float64)
            t_acc = t_acc + R_acc @ t_b
            R_acc = R_acc @ R_b
        return R_acc, t_acc

    cardinal_dirs = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        dtype=np.float64,
    )
    for gid in uniq_geoms:
        gtype = int(model.geom_type[gid])
        R_g = quat_wxyz_to_mat3(np.asarray(model.geom_quat[gid], dtype=np.float64))
        t_g = np.asarray(model.geom_pos[gid], dtype=np.float64)
        R_rel, t_rel = _rel_transform_to_ref(int(model.geom_bodyid[gid]))
        R_tot = R_rel @ R_g
        t_tot = R_rel @ t_g + t_rel
        if not (np.all(np.isfinite(R_tot)) and np.all(np.isfinite(t_tot))):
            continue
        pts_ref: np.ndarray | None = None
        if gtype == mesh_type:
            mid = int(model.geom_dataid[gid])
            if 0 <= mid < int(model.nmesh):
                adr = int(model.mesh_vertadr[mid])
                cnt = int(model.mesh_vertnum[mid])
                if cnt > 0:
                    verts = np.asarray(model.mesh_vert[adr:adr + cnt], dtype=np.float64)
                    if verts.size > 0 and np.all(np.isfinite(verts)):
                        pts_ref = verts @ R_tot.T + t_tot
        elif include_primitives:
            sz = np.asarray(model.geom_size[gid], dtype=np.float64)
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                if np.all(np.isfinite(sz[:3])) and np.all(sz[:3] >= 0.0) and np.any(sz[:3] > 0.0):
                    hx, hy, hz = float(sz[0]), float(sz[1]), float(sz[2])
                    corners = np.array(
                        [[sx * hx, sy * hy, sz_ * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz_ in (-1.0, 1.0)],
                        dtype=np.float64,
                    )
                    pts_ref = corners @ R_tot.T + t_tot
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                r = float(sz[0])
                if math.isfinite(r) and r > 0.0:
                    pts_ref = t_tot[None, :] + r * cardinal_dirs
            elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                if np.all(np.isfinite(sz[:3])) and np.all(sz[:3] > 0.0):
                    a = sz[:3]
                    local_pts = []
                    for u in cardinal_dirs:
                        v = R_tot.T @ u
                        denom = float(np.linalg.norm(a * v))
                        local_pts.append((a * a * v) / denom if denom > 0.0 else np.zeros(3, dtype=np.float64))
                    pts_ref = np.asarray(local_pts, dtype=np.float64) @ R_tot.T + t_tot
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                r, h = float(sz[0]), float(sz[1])
                if math.isfinite(r) and math.isfinite(h) and r >= 0.0 and h >= 0.0 and (r > 0.0 or h > 0.0):
                    local_pts = []
                    for u in cardinal_dirs:
                        v = R_tot.T @ u
                        sgn = 1.0 if float(v[2]) >= 0.0 else -1.0
                        local_pts.append(np.array([0.0, 0.0, sgn * h], dtype=np.float64) + r * v)
                    pts_ref = np.asarray(local_pts, dtype=np.float64) @ R_tot.T + t_tot
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                r, h = float(sz[0]), float(sz[1])
                if math.isfinite(r) and math.isfinite(h) and r >= 0.0 and h >= 0.0 and (r > 0.0 or h > 0.0):
                    local_pts = []
                    for u in cardinal_dirs:
                        v = R_tot.T @ u
                        sgn = 1.0 if float(v[2]) >= 0.0 else -1.0
                        rho = float(math.hypot(float(v[0]), float(v[1])))
                        px = r * float(v[0]) / rho if rho > 0.0 else 0.0
                        py = r * float(v[1]) / rho if rho > 0.0 else 0.0
                        local_pts.append(np.array([px, py, sgn * h], dtype=np.float64))
                    pts_ref = np.asarray(local_pts, dtype=np.float64) @ R_tot.T + t_tot
        if pts_ref is None or pts_ref.size == 0 or not np.all(np.isfinite(pts_ref)):
            continue
        pts_chunks.append(pts_ref)
        geom_names.append(str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f'geom_{gid}'))

    if pts_chunks:
        pts_all = np.concatenate(pts_chunks, axis=0)
        bbox_min = np.min(pts_all, axis=0)
        bbox_max = np.max(pts_all, axis=0)
    else:
        pts_all = np.zeros((0, 3), dtype=np.float64)
        bbox_min = np.zeros(3, dtype=np.float64)
        bbox_max = np.zeros(3, dtype=np.float64)

    return {
        'body_id': ref_body_id,
        'geom_names': tuple(geom_names),
        'points_local_m': _readonly_copy(pts_all),
        'bbox_min_m': _readonly_copy(bbox_min),
        'bbox_max_m': _readonly_copy(bbox_max),
        'point_count': int(pts_all.shape[0]),
    }


__all__ = [
    'Pose',
    'frame_to_world',
    'mat3_to_quat_wxyz',
    'mesh_local_points',
    'mj_jac_view',
    'quat_angle_diff_rad',
    'quat_conj_wxyz',
    'quat_hemisphere_align',
    'quat_mul_wxyz',
    'quat_normalize_wxyz',
    'quat_rotvec_diff_wxyz',
    'quat_slerp_wxyz',
    'quat_to_rotvec_wxyz',
    'quat_wxyz_to_mat3',
    'rigid_carry',
    'rotvec_to_quat_wxyz',
    'smoothstep',
    'world_to_frame',
]
