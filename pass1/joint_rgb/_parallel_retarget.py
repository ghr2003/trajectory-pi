"""Zero-approximation multi-process per-hand worker orchestration for joint_rgb.retarget."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import contextlib
import multiprocessing
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

RETARGET_WORKERS_ENV = "SPLINE_RETARGET_WORKERS"
_PARALLEL_THREAD_ENV_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@contextlib.contextmanager
def _scoped_parallel_thread_env():
    """Cap BLAS/OpenMP threads to 1 in spawned worker processes before numpy imports."""
    previous = {key: os.environ.get(key) for key in _PARALLEL_THREAD_ENV_KEYS}
    for key in _PARALLEL_THREAD_ENV_KEYS:
        os.environ[key] = "1"
    try:
        yield
    finally:
        for key, prev in previous.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def resolve_retarget_workers(num_hands: int, max_workers: int | None = None) -> int:
    """Resolve deterministic worker count for independent per-hand retargeting.

    Each hand (`left` / `right`) has zero cross-hand coupling in `joint_rgb.retarget`,
    so running up to `num_hands` isolated `spawn` processes yields bit-identical outputs.
    """
    n = int(num_hands)
    if max_workers is None:
        raw = os.environ.get(RETARGET_WORKERS_ENV)
        if raw is not None and raw.strip():
            try:
                parsed = int(raw.strip())
            except ValueError as exc:
                raise ValueError(f"{RETARGET_WORKERS_ENV} must be a positive integer, got {raw!r}") from exc
            if parsed < 1:
                raise ValueError(f"{RETARGET_WORKERS_ENV} must be >= 1, got {parsed}")
            requested = parsed
        else:
            requested = max(1, os.cpu_count() or 1)
    else:
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError(f"max_workers must be a positive integer, got {max_workers!r}")
        requested = max_workers
    if n <= 1:
        return 1
    return min(n, requested)


def _run_hand_retarget_worker(task: Mapping[str, Any]) -> dict[str, Any]:
    """Execute calibrated SDK retarget + fill for one independent hand side."""
    # Insert in reverse so task['sys_paths'] priority order is preserved at sys.path[0..k-1].
    for extra_path in reversed(task.get("sys_paths") or ()):
        path_str = str(extra_path)
        if path_str and path_str not in sys.path:
            sys.path.insert(0, path_str)

    from egodex_sharpa.backend import DexRetargetingBackend
    from frontend.components import sha
    from joint_rgb.retarget import calibrated_retarget, fill_retarget, solver_joint_limits

    side = str(task["side"])
    config = Path(task["config_path"])
    urdf = Path(task["urdf_path"])
    out = Path(task["out_dir"])
    limits = np.asarray(task["limits"], dtype=float)
    limit_model = task["limit_model"]

    backend = task.get("preloaded_backend")
    if backend is None:
        backend = DexRetargetingBackend(config, urdf)
    backend.joint_limits = limits
    physical_by_name = dict(zip(backend.joint_names, limits))
    engine = backend.engine
    target_names = [engine.joint_names[index] for index in engine.optimizer.idx_pin2target]
    engine.joint_limits = solver_joint_limits(np.asarray([physical_by_name[name] for name in target_names]))
    engine.optimizer.set_joint_limit(engine.joint_limits, epsilon=0.0)

    joints = np.asarray(task["joints"], dtype=float)
    correction = np.asarray(task["correction"], dtype=float)
    valid = np.asarray(task["valid"], dtype=bool)
    T_world_camera = np.asarray(task["T_world_camera"], dtype=float)
    source_frame_id = np.asarray(task["source_frame_id"])
    pts_s = np.asarray(task["pts_s"], dtype=float)
    indices = np.asarray(task["indices"], dtype=int)
    fixed_root = np.asarray(task["fixed_root"], dtype=float)
    confidence = np.asarray(task["confidence"], dtype=float)
    policy = dict(task["policy"])

    normal = dict(
        joints_camera=joints + correction[:, None, :],
        geometry_valid=valid,
        T_world_camera=T_world_camera,
        source_frame_id=source_frame_id,
        pts_s=pts_s,
    )
    ref, calibration = calibrated_retarget(normal, backend, side, indices, fixed_root, confidence)
    fill_retarget(ref, T_world_camera, confidence, policy)

    filename = side.upper() + "_SHARPA_REFERENCE.npz"
    out_file = out / filename
    np.savez_compressed(out_file, **ref)
    file_hash = sha(out_file)
    binding = dict(
        reference=filename,
        config_sha256=sha(config),
        native_limit_model=limit_model,
        urdf_sha256=sha(urdf / f"{side}_sharpa_wave_with_wrist.urdf"),
        solved_frames=int(ref["solved"].sum()),
        calibration=calibration,
    )
    return dict(
        side=side,
        filename=filename,
        sha256=file_hash,
        binding=binding,
        frames=int(len(ref["solved"])),
    )


def retarget_hands_parallel(
    tasks: Sequence[Mapping[str, Any]],
    *,
    max_workers: int | None = None,
    worker_fn: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run per-hand retarget tasks in parallel (`spawn`) when `>= 2` hands, or in-process otherwise.

    Returns results strictly in the input task order.
    """
    task_list = [dict(t) for t in tasks]
    if not task_list:
        return []
    fn = _run_hand_retarget_worker if worker_fn is None else worker_fn
    workers = resolve_retarget_workers(len(task_list), max_workers=max_workers)
    if workers <= 1 or len(task_list) <= 1:
        return [fn({**t, "parallel_worker": False}) for t in task_list]

    spawn_ctx = multiprocessing.get_context("spawn")
    with _scoped_parallel_thread_env():
        with ProcessPoolExecutor(max_workers=workers, mp_context=spawn_ctx) as pool:
            futures = [
                pool.submit(
                    fn,
                    {k: v for k, v in t.items() if k != "preloaded_backend"} | {"parallel_worker": True},
                )
                for t in task_list
            ]
            return [fut.result() for fut in futures]
