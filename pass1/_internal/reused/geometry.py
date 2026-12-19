"""SE(3) validation, wrist-local conversion, and anatomical alignment."""

from __future__ import annotations

import numpy as np


def validate_transforms(transforms: np.ndarray, *, atol: float = 2e-2) -> None:
    transforms = np.asarray(transforms)
    if transforms.ndim != 4 or transforms.shape[1:] != (21, 4, 4):
        raise ValueError(f"Expected transforms [T,21,4,4], got {transforms.shape}")
    if not np.isfinite(transforms).all():
        raise ValueError("Transforms contain NaN or infinity")
    expected = np.array([0.0, 0.0, 0.0, 1.0])
    if not np.allclose(transforms[..., 3, :], expected, atol=atol):
        raise ValueError(
            "Transforms do not use homogeneous matrices with translation in [:3,3]"
        )
    rotations = transforms[..., :3, :3]
    gram = np.swapaxes(rotations, -1, -2) @ rotations
    if not np.allclose(gram, np.eye(3), atol=atol):
        raise ValueError("At least one SE(3) rotation is not orthonormal")
    if not np.allclose(np.linalg.det(rotations), 1.0, atol=atol):
        raise ValueError('SE(3) rotation contains a reflection')


def wrist_local_positions(transforms: np.ndarray) -> np.ndarray:
    """Compute ``inv(T_world_wrist) @ T_world_joint`` and return translations."""
    validate_transforms(transforms)
    wrist_inv = np.linalg.inv(transforms[:, 0])
    local = wrist_inv[:, None] @ transforms
    return local[..., :3, 3]


def align_anatomical_frame(points: np.ndarray, side: str, *, return_basis=False):
    """Adapt Sharpa palm alignment to EgoDex right-handed metric coordinates.

    Alignment is recomputed from wrist/middle/index/pinky landmarks, so it is
    invariant to episode ARKit origins and robust to wrist-frame convention
    differences. Degenerate frames are returned as NaN for later rejection.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-2:] != (21, 3):
        raise ValueError(f"Expected [...,21,3], got {points.shape}")
    out = np.full_like(points, np.nan)
    bases = np.full((len(points), 3, 3), np.nan)
    for t, p in enumerate(points):
        centered = p - p[0]
        x = p[9] - p[0]
        lateral = p[17] - p[5]
        nx, nl = np.linalg.norm(x), np.linalg.norm(lateral)
        if nx < 1e-8 or nl < 1e-8:
            continue
        x, lateral = x / nx, lateral / nl
        z = np.cross(x, lateral)
        nz = np.linalg.norm(z)
        if nz < 1e-8:
            continue
        z /= nz
        y = np.cross(z, x)
        y /= np.linalg.norm(y)
        # EgoDex contains right-handed metric SE(3), unlike the SDK's
        # MediaPipe camera landmark convention. (z,y,x) has determinant -1
        # and reflects flexion to the back of the robot hand. Use a proper
        # right-handed basis; neutral URDF + positive MCP flexion verifies it.
        basis = np.column_stack((-z, y, x))
        # This is the explicit right-hand correction in Sharpa's TeleopHand.
        if side == "right":
            basis[:, :2] *= -1.0
        out[t] = centered @ basis
        bases[t] = basis
    return (out, bases) if return_basis else out
