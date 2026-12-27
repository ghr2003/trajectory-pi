"""Shared pure geometry, OBJ/texture appearance, SE(3) pose math, and video frame inspection."""
from __future__ import annotations

from .appearance import (
    add_visual,
    appearance_dependencies,
    copy_resource,
    export_mujoco_texture,
    load_obj,
    sha,
    transform_obj,
)
from .mesh_io import (
    inspect_obj_mesh,
    load_npz,
    principal_axes_and_extents,
    relative_pose,
    thin_principal_axis,
    validate_known_meshes,
)
from .pose_utils import fill_poses, interpolate_se3, require, se3
from .video_frames import inspect as inspect_video_frames

__all__ = [
    "add_visual",
    "appearance_dependencies",
    "copy_resource",
    "export_mujoco_texture",
    "fill_poses",
    "inspect_obj_mesh",
    "inspect_video_frames",
    "interpolate_se3",
    "load_npz",
    "load_obj",
    "principal_axes_and_extents",
    "relative_pose",
    "require",
    "se3",
    "sha",
    "thin_principal_axis",
    "transform_obj",
    "validate_known_meshes",
]
