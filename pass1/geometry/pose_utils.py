"""Pure SE(3) Lie-group geodesic interpolation and dense pose gap filling."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def se3(value: np.ndarray) -> np.ndarray:
    a = np.asarray(value)
    require(a.shape[-2:] == (4, 4) and a.dtype.kind in "fi" and np.isfinite(a).all(), "Invalid finite SE(3) shape")
    r = a[..., :3, :3]
    require(
        bool(
            np.allclose(a[..., 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0)
            and np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=2e-4, rtol=0)
            and np.allclose(np.linalg.det(r), 1, atol=2e-4, rtol=0)
        ),
        "Invalid SE(3) rotation or homogeneous row",
    )
    return a


def interpolate_se3(first: np.ndarray, last: np.ndarray, fraction: float) -> np.ndarray:
    """Lie-group geodesic T0 exp(u log(T0^-1 T1)), including translation coupling."""
    first = se3(first)
    last = se3(last)
    relative = np.linalg.inv(first) @ last
    omega = Rotation.from_matrix(relative[:3, :3]).as_rotvec()

    def _left_jacobian(vector: np.ndarray) -> np.ndarray:
        theta = float(np.linalg.norm(vector))
        x, y, z = vector
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        if theta < np.sqrt(np.finfo(float).eps):
            return np.eye(3) + 0.5 * skew + (skew @ skew) / 6.0
        return (
            np.eye(3)
            + (1.0 - np.cos(theta)) / (theta**2) * skew
            + (theta - np.sin(theta)) / (theta**3) * (skew @ skew)
        )

    velocity = np.linalg.solve(_left_jacobian(omega), relative[:3, 3])
    u = float(fraction)
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec(u * omega).as_matrix()
    step[:3, 3] = _left_jacobian(u * omega) @ (u * velocity)
    return se3(first @ step)


def fill_poses(
    poses: np.ndarray,
    valid: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate only between evidence anchors; endpoint holds are marked outside."""
    poses = np.asarray(poses, float).copy()
    valid = np.asarray(valid, bool)
    times = np.asarray(times, float)
    require(
        poses.shape == (len(times), 4, 4)
        and valid.shape == times.shape
        and times.ndim == 1
        and bool(np.isfinite(times).all())
        and bool(np.all(np.diff(times) > 0)),
        "Invalid dense pose clock or masks",
    )
    ids = np.flatnonzero(valid)
    require(len(ids) > 0, "No finite pose anchor for trajectory initialization")
    se3(poses[ids])
    span = np.zeros(len(times))
    outside = np.zeros(len(times), bool)
    for i in np.flatnonzero(~valid):
        insertion = int(np.searchsorted(ids, i))
        if insertion == 0 or insertion == len(ids):
            nearest = int(ids[0] if insertion == 0 else ids[-1])
            poses[i] = poses[nearest]
            span[i] = abs(times[i] - times[nearest])
            outside[i] = True
        else:
            a, b = int(ids[insertion - 1]), int(ids[insertion])
            span[i] = times[b] - times[a]
            poses[i] = interpolate_se3(poses[a], poses[b], (times[i] - times[a]) / span[i])
    return poses, span, outside
