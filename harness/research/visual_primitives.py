"""Unbiased, read-only visual primitives for the research sandbox and trusted judge.

Provides three orthogonal building blocks without prescribing viewing heuristics:
1. ``decode_native_rgb_frame``: decode native-resolution demonstration RGB frames plus exact
   per-frame camera intrinsics ``K`` and pose ``T_world_camera`` (OpenCV RDF convention).
2. ``project_world_points_to_image``: exact pinhole projection of 3D world coordinates into
   native pixel coordinates using ``T_world_camera`` and ``K``.
3. ``render_free_sim_frame``: offscreen MuJoCo rendering on an isolated temporary ``MjData``
   copy (never mutates simulation physics state) with free spherical or external pinhole camera.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image

from core.review.closeup_roi import (
    DEFAULT_CAMERA_TRACK_TOL_S as _DEFAULT_CAMERA_TRACK_TOL_S,
    MAX_RENDER_DIM,
    MIN_RENDER_DIM,
    decode_native_rgb_frame,
    lookup_camera_frame as _lookup_camera_frame,
    probe_video_native_size as _probe_video_native_size,
    project_world_points_to_image,
)


def _validate_integration_state_vec(model: mujoco.MjModel, raw_vec: Any) -> np.ndarray:
    arr = np.asarray(raw_vec, dtype=np.float64).reshape(-1)
    int_sz = int(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    if arr.size != int_sz:
        raise ValueError(f"Expected mjSTATE_INTEGRATION length {int_sz}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("mjSTATE_INTEGRATION vector contains non-finite values")
    return arr.copy()


def _is_safe_single_segment(token: Any) -> bool:
    if not isinstance(token, str):
        return False
    s = token.strip()
    if not s or s != token or s in (".", ".."):
        return False
    if "/" in s or "\\" in s or "\x00" in s:
        return False
    return True


def _resolve_render_state_dict(
    scene: Any,
    ref: Any,
    t_s: float,
    *,
    staged: bool = False,
    staged_resolver: Any = None,
    batch_root: str | Path | None = None,
) -> tuple[dict[str, np.ndarray] | np.ndarray, str, float]:
    """Resolve an isolated state snapshot for rendering without mutating ``scene.d``."""
    t_q = float(t_s)
    if staged:
        if not callable(staged_resolver):
            raise RuntimeError("staged=True requested but no staged_snapshot_resolver is available")
        snap = staged_resolver(t_q)
        if not isinstance(snap, Mapping):
            raise RuntimeError(f"staged_snapshot_resolver returned invalid snapshot at t={t_q}")
        if "integration_state" in snap and snap["integration_state"] is not None:
            return _validate_integration_state_vec(scene.m, snap["integration_state"]), "staged", t_q
        if "qpos" not in snap:
            raise RuntimeError(f"staged_snapshot_resolver returned snapshot without qpos/integration_state at t={t_q}")
        return {k: np.array(v, copy=True) for k, v in snap.items() if isinstance(v, np.ndarray)}, "staged", t_q

    if ref is None:
        return (
            {
                "qpos": np.array(scene.d.qpos, dtype=np.float64, copy=True),
                "qvel": np.array(scene.d.qvel, dtype=np.float64, copy=True),
                "mocap_pos": np.array(scene.d.mocap_pos, dtype=np.float64, copy=True),
                "mocap_quat": np.array(scene.d.mocap_quat, dtype=np.float64, copy=True),
            },
            "scene_current",
            float(scene.d.time),
        )

    if isinstance(ref, np.ndarray):
        return _validate_integration_state_vec(scene.m, ref), "integration_state", t_q

    if isinstance(ref, Mapping):
        if "integration_state" in ref and ref["integration_state"] is not None:
            return _validate_integration_state_vec(scene.m, ref["integration_state"]), "integration_state", t_q
        if "qpos" in ref:
            out: dict[str, np.ndarray] = {"qpos": np.asarray(ref["qpos"], dtype=np.float64).copy()}
            for k in ("qvel", "mocap_pos", "mocap_quat"):
                if k in ref and ref[k] is not None:
                    out[k] = np.asarray(ref[k], dtype=np.float64).copy()
            return out, "state_dict", t_q
        if "state_integration" in ref and "reference_times_s" in ref:
            rt = np.asarray(ref["reference_times_s"], dtype=np.float64).reshape(-1)
            st = np.asarray(ref["state_integration"], dtype=np.float64)
            if rt.size > 0 and st.ndim == 2 and st.shape[0] == rt.size and np.all(np.isfinite(rt)):
                k_i = int(np.argmin(np.abs(rt - t_q)))
                return _validate_integration_state_vec(scene.m, st[k_i]), "series_dict", float(rt[k_i])

    # Support ONLY genuine evaluated RolloutResult objects, strictly confined inside batch_root (no symlinks/traversal!).
    from workbench._results import RolloutResult as _RolloutResult

    if isinstance(ref, _RolloutResult):
        bref = getattr(ref, "batch_ref", None)
        rcid = getattr(ref, "cid", None)
        if batch_root is None or not (_is_safe_single_segment(bref) and _is_safe_single_segment(rcid)):
            raise PermissionError(
                "Evaluated RolloutResult requires valid single-segment batch_ref/cid inside authorized batch_root"
            )
        root_res = Path(batch_root).resolve()
        cand_dir = root_res / str(bref) / "candidates" / str(rcid)
        ss_npz = cand_dir / "STEP_SERIES.npz"
        for probe_p in (root_res / str(bref), root_res / str(bref) / "candidates", cand_dir, ss_npz):
            if probe_p.is_symlink():
                raise PermissionError(f"Symlink prohibited inside render_sim batch_root: {probe_p}")
        ss_res = ss_npz.resolve()
        if not ss_res.is_relative_to(root_res):
            raise PermissionError(f"render_sim STEP_SERIES path escapes authorized batch_root: {ss_res}")
        if ss_res.is_file():
            with np.load(ss_res, allow_pickle=False) as z:
                if "state_integration" in z.files and "reference_times_s" in z.files:
                    rt = np.asarray(z["reference_times_s"], dtype=np.float64).reshape(-1)
                    st = np.asarray(z["state_integration"], dtype=np.float64)
                    if rt.size > 0 and st.ndim == 2 and st.shape[0] == rt.size and np.all(np.isfinite(rt)):
                        k_i = int(np.argmin(np.abs(rt - t_q)))
                        return _validate_integration_state_vec(scene.m, st[k_i]), "rollout_step_series", float(rt[k_i])

    raise TypeError(
        "ref must be None, an evaluated RolloutResult (with materialized STEP_SERIES.npz inside batch_root), "
        "a state dict (with 'qpos' or 'integration_state'), or a 1D mjSTATE_INTEGRATION array; "
        f"got {type(ref).__name__}"
    )


def _apply_state_to_temp_data(model: mujoco.MjModel, data: mujoco.MjData, snap: dict[str, np.ndarray] | np.ndarray) -> None:
    mujoco.mj_resetData(model, data)
    if isinstance(snap, np.ndarray):
        vec = _validate_integration_state_vec(model, snap)
        mujoco.mj_setState(model, data, vec, int(mujoco.mjtState.mjSTATE_INTEGRATION))
    else:
        qpos = np.asarray(snap["qpos"], dtype=np.float64).reshape(-1)
        if qpos.size != int(model.nq) or not np.all(np.isfinite(qpos)):
            raise ValueError(f"qpos must be finite with length {int(model.nq)}, got shape {qpos.shape}")
        data.qpos[:] = qpos
        if "qvel" in snap and np.asarray(snap["qvel"]).size == int(model.nv):
            qv = np.asarray(snap["qvel"], dtype=np.float64).reshape(-1)
            if np.all(np.isfinite(qv)):
                data.qvel[:] = qv
        if "mocap_pos" in snap and int(model.nmocap) > 0:
            mp = np.asarray(snap["mocap_pos"], dtype=np.float64).reshape(data.mocap_pos.shape)
            if np.all(np.isfinite(mp)):
                data.mocap_pos[:] = mp
        if "mocap_quat" in snap and int(model.nmocap) > 0:
            mq = np.asarray(snap["mocap_quat"], dtype=np.float64).reshape(data.mocap_quat.shape)
            if np.all(np.isfinite(mq)):
                data.mocap_quat[:] = mq
    mujoco.mj_forward(model, data)


def render_free_sim_frame(
    scene: Any,
    ref: Any = None,
    t_s: float = 0.0,
    *,
    lookat: Sequence[float] | None = None,
    distance: float | None = None,
    azimuth: float | None = None,
    elevation: float | None = None,
    fovy: float | None = None,
    cam_pose: np.ndarray | None = None,
    K: np.ndarray | None = None,
    width: int = 640,
    height: int = 480,
    collision: bool = False,
    headlight_gain: float | None = None,
    brightness_gain: float | None = None,
    staged: bool = False,
    staged_resolver: Any = None,
    source_size_wh: Sequence[int] | None = None,
    batch_root: str | Path | None = None,
) -> dict[str, Any]:
    """Render an arbitrary viewpoint of a MuJoCo state on an isolated temporary ``MjData`` copy.

    Never modifies ``scene.d`` and always restores any temporary ``scene.m.vis`` visual settings.
    """
    w = int(width)
    h = int(height)
    if w < MIN_RENDER_DIM or w > MAX_RENDER_DIM or h < MIN_RENDER_DIM or h > MAX_RENDER_DIM:
        raise ValueError(f"width/height must be within [{MIN_RENDER_DIM}, {MAX_RENDER_DIM}], got ({w}, {h})")
    t_q = float(t_s)
    if not math.isfinite(t_q):
        raise ValueError(f"t_s must be finite, got {t_s!r}")

    snap, source_kind, actual_t = _resolve_render_state_dict(
        scene, ref, t_q, staged=bool(staged), staged_resolver=staged_resolver, batch_root=batch_root
    )
    rm = scene.m
    rd = mujoco.MjData(rm)
    _apply_state_to_temp_data(rm, rd, snap)

    orig_offw = int(rm.vis.global_.offwidth)
    orig_offh = int(rm.vis.global_.offheight)
    orig_fovy = float(rm.vis.global_.fovy)
    orig_amb = np.array(rm.vis.headlight.ambient, dtype=np.float32, copy=True)
    orig_dif = np.array(rm.vis.headlight.diffuse, dtype=np.float32, copy=True)
    orig_spec = np.array(rm.vis.headlight.specular, dtype=np.float32, copy=True)

    try:
        rm.vis.global_.offwidth = max(orig_offw, w)
        rm.vis.global_.offheight = max(orig_offh, h)
        if fovy is not None:
            fv = float(fovy)
            if not (1.0 <= fv <= 150.0):
                raise ValueError(f"fovy must be in [1.0, 150.0], got {fv}")
            rm.vis.global_.fovy = fv
        if headlight_gain is not None:
            hg = float(headlight_gain)
            if not (math.isfinite(hg) and hg > 0.0):
                raise ValueError(f"headlight_gain must be finite and > 0, got {headlight_gain!r}")
            rm.vis.headlight.ambient[:] = np.clip(orig_amb * hg, 0.0, 1.0)
            rm.vis.headlight.diffuse[:] = np.clip(orig_dif * hg, 0.0, 1.0)
            rm.vis.headlight.specular[:] = np.clip(orig_spec * hg, 0.0, 1.0)

        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        if collision:
            opt.geomgroup[:] = 1
            opt.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTPOINT)] = 1
            opt.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)] = 1

        renderer = mujoco.Renderer(rm, height=h, width=w)
        try:
            if cam_pose is not None:
                T_wc = np.asarray(cam_pose, dtype=np.float64)
                if T_wc.shape != (4, 4) or not np.all(np.isfinite(T_wc)):
                    raise ValueError(f"cam_pose must be finite (4, 4), got {T_wc.shape}")
                camera_mode = "external_pinhole"
                if K is not None:
                    K_arr = np.asarray(K, dtype=np.float64)
                    if K_arr.shape != (3, 3) or not np.all(np.isfinite(K_arr)):
                        raise ValueError(f"K must be finite (3, 3), got {K_arr.shape}")
                    import core  # noqa: F401
                    from library.review_triptych import _source_projection

                    src_wh = (
                        (int(source_size_wh[0]), int(source_size_wh[1]))
                        if source_size_wh is not None and len(source_size_wh) == 2
                        else (w, h)
                    )
                    inner_box, focal_px, affine_mat = _source_projection(K_arr, src_wh, (w, h))
                    offset_xy = ((w - inner_box[0]) // 2, (h - inner_box[1]) // 2)
                    renderer.update_scene(rd, scene_option=opt)
                    for gl in renderer.scene.camera:
                        gl.pos[:] = T_wc[:3, 3]
                        gl.forward[:] = T_wc[:3, 2]
                        gl.up[:] = -T_wc[:3, 1]
                        gl.orthographic = 0
                        gl.frustum_center = 0
                        near = float(gl.frustum_near)
                        gl.frustum_top = near * float(h) / (2.0 * float(focal_px))
                        gl.frustum_bottom = -gl.frustum_top
                    raw_px = renderer.render()
                    if inner_box == (w, h) and offset_xy == (0, 0):
                        warped = Image.fromarray(raw_px).transform(
                            inner_box, Image.Transform.AFFINE, affine_mat, Image.Resampling.BILINEAR
                        )
                        rgb = np.asarray(warped, dtype=np.uint8)
                    else:
                        warped = Image.fromarray(raw_px).transform(
                            inner_box, Image.Transform.AFFINE, affine_mat, Image.Resampling.BILINEAR
                        )
                        canvas = Image.new("RGB", (w, h), (0, 0, 0))
                        canvas.paste(warped, offset_xy)
                        rgb = np.asarray(canvas, dtype=np.uint8)
                else:
                    renderer.update_scene(rd, scene_option=opt)
                    for gl in renderer.scene.camera:
                        gl.pos[:] = T_wc[:3, 3]
                        gl.forward[:] = T_wc[:3, 2]
                        gl.up[:] = -T_wc[:3, 1]
                        gl.orthographic = 0
                        gl.frustum_center = 0
                    rgb = np.array(renderer.render(), dtype=np.uint8, copy=True)
            else:
                camera_mode = "free_spherical"
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(cam)
                cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
                if lookat is not None:
                    la = np.asarray(lookat, dtype=np.float64).reshape(3)
                    if not np.all(np.isfinite(la)):
                        raise ValueError("lookat must contain 3 finite floats")
                    cam.lookat[:] = la
                else:
                    cam.lookat[:] = np.asarray(rm.stat.center, dtype=np.float64)
                cam.distance = float(distance) if distance is not None else max(0.35, float(rm.stat.extent) * 1.2)
                cam.azimuth = float(azimuth) if azimuth is not None else 90.0
                cam.elevation = float(elevation) if elevation is not None else -25.0
                if not (math.isfinite(cam.distance) and cam.distance > 0.0):
                    raise ValueError(f"distance must be finite and > 0, got {cam.distance!r}")
                renderer.update_scene(rd, camera=cam, scene_option=opt)
                rgb = np.array(renderer.render(), dtype=np.uint8, copy=True)
        finally:
            renderer.close()
    finally:
        rm.vis.global_.offwidth = orig_offw
        rm.vis.global_.offheight = orig_offh
        rm.vis.global_.fovy = orig_fovy
        rm.vis.headlight.ambient[:] = orig_amb
        rm.vis.headlight.diffuse[:] = orig_dif
        rm.vis.headlight.specular[:] = orig_spec

    if brightness_gain is not None:
        bg = float(brightness_gain)
        if not (math.isfinite(bg) and bg > 0.0):
            raise ValueError(f"brightness_gain must be finite and > 0, got {brightness_gain!r}")
        rgb = np.clip(np.round(rgb.astype(np.float32) * bg), 0, 255).astype(np.uint8)

    return {
        "rgb": np.ascontiguousarray(rgb, dtype=np.uint8),
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "time_s": round(float(actual_t), 6),
        "camera_mode": camera_mode,
        "source_kind": source_kind,
        "collision": bool(collision),
    }


__all__ = [
    "MAX_RENDER_DIM",
    "MIN_RENDER_DIM",
    "decode_native_rgb_frame",
    "project_world_points_to_image",
    "render_free_sim_frame",
]
