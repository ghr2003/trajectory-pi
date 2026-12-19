"""Canonical shared alignment and thread-safe caching for ``DualArmKinematics`` across Workbench & workers."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping

import mujoco
import numpy as np

from .candidate import UNMEASURED
from .kinematics_math import quat_normalize_wxyz, quat_wxyz_to_mat3

_TWIN_XML_ENV_VARS: tuple[str, ...] = ('SPLINE_FR3_TWIN_XML', 'SPLINE_TWIN_XML', 'FR3_HAND_TWIN_XML')
# Bounded per-process cache size for distinct external FR3 twin env-var configurations (avoids unbounded XML model retention).
_MAX_EXTERNAL_TWIN_CACHE = 8

_EXT_KIN_CACHE_LOCK = threading.Lock()
_EXT_KIN_CACHE: dict[tuple[str, ...], tuple[Any, threading.RLock]] = {}


@dataclass(frozen=True)
class SceneArmAlignment:
    kind: str  # 'dual' | 'bimanual' | 'none'
    backend: Any
    same_frame: bool
    static_table_z_m: float | None
    scene_origin: tuple[np.ndarray, np.ndarray] | None
    lock: threading.RLock | None
    ahk: Any


def _external_env_key() -> tuple[str, ...]:
    return (
        *(os.environ.get(k, '').strip() for k in _TWIN_XML_ENV_VARS),
        os.environ.get('SPLINE_HARDWARE_ASSETS_ROOT', '').strip(),
    )


def _load_cached_external_twin(ahk: Any) -> tuple[Any, threading.RLock] | tuple[None, None]:
    """Load & cache external FR3 twin with its authentic hardware table geometry (NEVER pass scene ``tbl_z``)."""
    dual_cls = getattr(ahk, 'DualArmKinematics', None)
    if dual_cls is None:
        return None, None
    env_key = _external_env_key()
    with _EXT_KIN_CACHE_LOCK:
        hit = _EXT_KIN_CACHE.get(env_key)
    if hit is not None:
        return hit

    cand_ext: Any = None
    for env_k in _TWIN_XML_ENV_VARS:
        raw_p = os.environ.get(env_k, '').strip()
        if raw_p and Path(raw_p).is_file():
            try:
                c_try = dual_cls.from_xml_path(raw_p)
                if getattr(c_try, 'arm_joints', None):
                    cand_ext = c_try
                    break
            except Exception:
                pass
    if cand_ext is None:
        loader_fn = getattr(ahk, 'load_dual_arm_kinematics', None)
        if callable(loader_fn):
            try:
                c_try = loader_fn()
                if getattr(c_try, 'arm_joints', None):
                    cand_ext = c_try
            except Exception:
                pass
    if cand_ext is None:
        return None, None

    entry = (cand_ext, threading.RLock())
    with _EXT_KIN_CACHE_LOCK:
        existing = _EXT_KIN_CACHE.get(env_key)
        if existing is not None:
            return existing
        if len(_EXT_KIN_CACHE) > _MAX_EXTERNAL_TWIN_CACHE:
            _EXT_KIN_CACHE.clear()
        _EXT_KIN_CACHE[env_key] = entry
    return entry


def collect_scene_hand_samples(
    model: mujoco.MjModel,
    data: mujoco.MjData | None,
    *,
    model_meta: Mapping[str, Any] | None = None,
    scene: Any = None,
    ref_tracks: Mapping[str, Any] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Collect ``(N, H, 4, 4)`` scene hand pose samples: ``ref_tracks`` first, fallback to ``hands_meta``/``data``."""
    meta_hands = (model_meta or {}).get('hands') or ()
    b_hands = getattr(getattr(scene, 'b', None), 'hands', None) or ()
    hand_entries: list[Mapping[str, Any]] = [
        h for h in (meta_hands if meta_hands else b_hands)
        if isinstance(h, Mapping) and h.get('side')
    ]
    hand_sides = [str(h['side']) for h in hand_entries]
    if not hand_sides and ref_tracks:
        hand_sides = [str(s) for s in sorted(ref_tracks.keys())]
    if not hand_sides:
        return [], np.zeros((0, 0, 4, 4), dtype=np.float64)

    if ref_tracks and all(hs in ref_tracks and ref_tracks[hs] is not None for hs in hand_sides):
        pos_list: list[np.ndarray] = []
        quat_list: list[np.ndarray] = []
        min_len: int | None = None
        for hs in hand_sides:
            trk = ref_tracks[hs]
            p_raw = trk.get('pos_world_m', ()) if isinstance(trk, Mapping) else getattr(trk, 'pos_world_m', ())
            q_raw = trk.get('quat_wxyz', ()) if isinstance(trk, Mapping) else getattr(trk, 'quat_wxyz', ())
            p_arr = np.asarray(p_raw, dtype=np.float64)
            q_arr = np.asarray(q_raw, dtype=np.float64)
            if p_arr.ndim == 2 and p_arr.shape[1] == 3 and q_arr.ndim == 2 and q_arr.shape[1] == 4 and len(p_arr) > 0:
                cur_len = min(len(p_arr), len(q_arr))
                min_len = cur_len if min_len is None else min(min_len, cur_len)
                pos_list.append(p_arr)
                quat_list.append(q_arr)
            else:
                pos_list = []
                break
        if pos_list and min_len is not None and min_len > 0:
            n_h = len(hand_sides)
            wrists = np.broadcast_to(np.eye(4, dtype=np.float64), (min_len, n_h, 4, 4)).copy()
            for hi in range(n_h):
                for ti in range(min_len):
                    wrists[ti, hi, :3, :3] = quat_wxyz_to_mat3(quat_list[hi][ti])
                    wrists[ti, hi, :3, 3] = pos_list[hi][ti]
            return hand_sides, wrists

    if data is None or not hand_entries:
        return [], np.zeros((0, 0, 4, 4), dtype=np.float64)

    b_map = {str(h.get('side')): h for h in b_hands if isinstance(h, Mapping) and h.get('side')}
    n_h = len(hand_sides)
    wrists_1 = np.broadcast_to(np.eye(4, dtype=np.float64), (1, n_h, 4, 4)).copy()
    valid_any = False
    for hi, hm in enumerate(hand_entries):
        hs = str(hm['side'])
        bid = int(hm.get('body_id', b_map.get(hs, {}).get('body_id', -1)))
        mid = hm.get('mocap_id', b_map.get(hs, {}).get('mocap_id'))
        if 0 <= bid < int(model.nbody):
            wrists_1[0, hi, :3, :3] = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
            wrists_1[0, hi, :3, 3] = np.asarray(data.xpos[bid], dtype=np.float64)
            valid_any = True
        elif mid is not None and 0 <= int(mid) < int(model.nmocap):
            wrists_1[0, hi, :3, :3] = quat_wxyz_to_mat3(np.asarray(data.mocap_quat[int(mid)], dtype=np.float64))
            wrists_1[0, hi, :3, 3] = np.asarray(data.mocap_pos[int(mid)], dtype=np.float64)
            valid_any = True
    if not valid_any:
        return [], np.zeros((0, 0, 4, 4), dtype=np.float64)
    return hand_sides, wrists_1


def resolve_scene_arm_alignment(
    model: mujoco.MjModel,
    data: mujoco.MjData | None,
    *,
    model_meta: Mapping[str, Any] | None = None,
    scene: Any = None,
    ref_tracks: Mapping[str, Any] | None = None,
    allow_legacy_bimanual: bool = False,
) -> SceneArmAlignment:
    """Resolve same-frame or externally aligned ``DualArmKinematics`` for ``model``/``scene``."""
    try:
        import hardware.arm_hand_kinematics as ahk
    except Exception:
        return SceneArmAlignment('none', None, True, None, None, None, None)

    dual_cls = getattr(ahk, 'DualArmKinematics', None)
    if dual_cls is not None:
        try:
            cand_self = dual_cls(model)
            if getattr(cand_self, 'arm_joints', None):
                return SceneArmAlignment(
                    kind='dual',
                    backend=cand_self,
                    same_frame=True,
                    static_table_z_m=None,
                    scene_origin=None,
                    lock=threading.RLock(),
                    ahk=ahk,
                )
        except Exception:
            pass

        cand_ext, ext_lock = _load_cached_external_twin(ahk)
        if cand_ext is not None:
            find_z_fn = getattr(ahk, 'find_scene_support_z', None)
            tbl_z = find_z_fn(model, data) if callable(find_z_fn) else None
            scene_origin = None
            align_fn = getattr(ahk, 'resolve_scene_twin_alignment', None)
            if callable(align_fn) and tbl_z is not None:
                hand_sides, sample_wrists = collect_scene_hand_samples(
                    model,
                    data,
                    model_meta=model_meta,
                    scene=scene,
                    ref_tracks=ref_tracks,
                )
                if hand_sides and sample_wrists.size > 0:
                    assert ext_lock is not None
                    with ext_lock:
                        scene_origin = align_fn(
                            cand_ext,
                            hand_sides,
                            sample_wrists,
                            static_table_z_m=tbl_z,
                            same_frame=False,
                        )
            return SceneArmAlignment(
                kind='dual',
                backend=cand_ext,
                same_frame=False,
                static_table_z_m=tbl_z,
                scene_origin=scene_origin,
                lock=ext_lock,
                ahk=ahk,
            )

    if allow_legacy_bimanual:
        twin_cls = getattr(ahk, 'TwinRobot', None)
        bim_cls = getattr(ahk, 'BimanualKinematics', None)
        if twin_cls is not None and bim_cls is not None:
            try:
                robot = twin_cls(model)
                if getattr(robot, 'arm', None) and getattr(robot, 'palm', None):
                    bim = bim_cls(robot)
                    if getattr(bim, 'arms', None):
                        return SceneArmAlignment(
                            kind='bimanual',
                            backend=(bim, ahk),
                            same_frame=True,
                            static_table_z_m=None,
                            scene_origin=None,
                            lock=threading.RLock(),
                            ahk=ahk,
                        )
            except Exception:
                pass

    return SceneArmAlignment('none', None, True, None, None, None, ahk)


def query_scene_arm_reachability(
    alignment: SceneArmAlignment,
    side: str,
    wrist_pos: Any,
    wrist_quat: Any,
    prev_arm_q: Any = None,
    *,
    include_wrist_camera: bool | None = None,
) -> dict[str, Any] | None:
    """Thread-safe ``DualArmKinematics`` reachability query honoring ``alignment.scene_origin``."""
    if alignment.kind != 'dual' or alignment.backend is None:
        return None
    if str(side) not in getattr(alignment.backend, 'arm_joints', {}):
        return None

    pos = np.asarray(wrist_pos, dtype=np.float64).reshape(3)
    quat = quat_normalize_wxyz(np.asarray(wrist_quat, dtype=np.float64).reshape(4))
    prev_q = np.asarray(prev_arm_q, dtype=np.float64).reshape(-1) if prev_arm_q is not None else None
    scene_origin = None if alignment.same_frame else alignment.scene_origin
    if not alignment.same_frame and alignment.static_table_z_m is None:
        return dict(
            status=UNMEASURED,
            measured=False,
            same_frame=bool(alignment.same_frame),
            enforced=False,
            side=str(side),
            reachable=None,
            reason='scene_support_plane_unmeasured',
        )
    if not alignment.same_frame and scene_origin is None:
        return dict(
            status=UNMEASURED,
            measured=False,
            same_frame=bool(alignment.same_frame),
            enforced=False,
            side=str(side),
            reachable=None,
            reason='scene_twin_alignment_unmeasured',
        )
    tbl_z_arg = None if (alignment.same_frame or scene_origin is not None) else alignment.static_table_z_m
    eff_include_cam = bool(alignment.same_frame) if include_wrist_camera is None else bool(include_wrist_camera)

    check_fn = getattr(alignment.ahk, 'check_arm_reachability_in_scene', None) if alignment.ahk is not None else None
    lock = alignment.lock
    if callable(check_fn):
        if lock is not None:
            with lock:
                raw_res = check_fn(
                    alignment.backend,
                    str(side),
                    pos,
                    quat,
                    prev_arm_q=prev_q,
                    scene_origin=scene_origin,
                    table_z_m=tbl_z_arg,
                    include_wrist_camera=eff_include_cam,
                )
        else:
            raw_res = check_fn(
                alignment.backend,
                str(side),
                pos,
                quat,
                prev_arm_q=prev_q,
                scene_origin=scene_origin,
                table_z_m=tbl_z_arg,
                include_wrist_camera=eff_include_cam,
            )
        if raw_res is None:
            return None
        res = dict(raw_res)
    else:
        if lock is not None:
            with lock:
                res = dict(
                    alignment.backend.arm_reachability(
                        str(side),
                        pos,
                        quat,
                        prev_arm_q=prev_q,
                        include_wrist_camera=eff_include_cam,
                    )
                )
        else:
            res = dict(
                alignment.backend.arm_reachability(
                    str(side),
                    pos,
                    quat,
                    prev_arm_q=prev_q,
                    include_wrist_camera=eff_include_cam,
                )
            )

    res['side'] = str(side)
    res['same_frame'] = bool(alignment.same_frame)
    res['enforced'] = bool(alignment.same_frame)
    res.setdefault('status', 'measured')
    res.setdefault('measured', True)
    return res


def make_worker_arm_reachability_fn(
    scene: Any,
    *,
    ref_tracks: Mapping[str, Any] | None = None,
    model_meta: Mapping[str, Any] | None = None,
) -> Callable[..., dict[str, Any]] | None:
    """Build a worker reachability callback strictly for robot-arm scenes (``same_frame=True``).

    External floating-hand scenes (``same_frame=False``) skip per-rollout FR3 IK enforcement and
    compute overhead; explicit on-demand queries remain available via ``ctx.kin.arm_reachability``.
    """
    if scene is None or getattr(scene, 'm', None) is None:
        return None
    align = resolve_scene_arm_alignment(
        scene.m,
        getattr(scene, 'd', None),
        model_meta=model_meta,
        scene=scene,
        ref_tracks=ref_tracks,
        allow_legacy_bimanual=False,
    )
    if align.kind != 'dual' or not align.same_frame or not getattr(align.backend, 'arm_joints', None):
        return None

    def _check(side: str, wp: Any, wq: Any, prev_arm_q: Any = None) -> dict[str, Any]:
        res = query_scene_arm_reachability(align, str(side), wp, wq, prev_arm_q=prev_arm_q)
        if res is None:
            return {'status': UNMEASURED, 'reachable': None}
        return res

    return _check
