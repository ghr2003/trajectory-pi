"""Pass-2-only safe wrapper for MuJoCo's native C++ multithreaded ``mujoco.rollout``.

This module is strictly isolated from Research Lab sandboxes, extension builtins, and
``workbench.sandbox.ALLOWED_IMPORTS``. It exposes only ``Rollout``, ``rollout``,
``shutdown_persistent_pool``, and ``max_nthread`` inside an explicit read-only namespace,
bounds thread counts by available host CPU cores, verifies strict ``MjModel``/``MjData``
structural signatures to prevent C++ memory corruption, enforces cross-version positive
``nstep``/``chunk_size`` bounds, blocks ``skip_checks=True`` and ``ctx.data`` mutation,
and guarantees deterministic thread-pool teardown when a ``run_workbench_python`` call exits.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Sequence

import mujoco
import numpy as np

PASS2_ONLY_IMPORTS: frozenset[str] = frozenset({'mujoco.rollout'})

_DATA_MODEL_DIM_CHECKS: tuple[tuple[str, str], ...] = (
    ('nq', 'qpos'),
    ('nv', 'qvel'),
    ('na', 'act'),
    ('nu', 'ctrl'),
    ('nbody', 'xpos'),
    ('ngeom', 'geom_xpos'),
    ('nsite', 'site_xpos'),
    ('nmocap', 'mocap_pos'),
    ('nsensordata', 'sensordata'),
    ('ntendon', 'ten_length'),
    ('neq', 'eq_active'),
    ('nuserdata', 'userdata'),
)


def _host_max_nthread(override: int | None = None) -> int:
    if override is not None:
        if isinstance(override, (bool, np.bool_)) or not isinstance(override, (int, np.integer)):
            raise TypeError('max_nthread must be a positive integer')
        val = int(override)
        if val < 1:
            raise ValueError('max_nthread must be >= 1')
        return val
    return max(1, int(os.cpu_count() or 1))


def _validate_nthread(nthread: Any, max_nthread: int) -> int:
    if nthread is None:
        return 0
    if isinstance(nthread, (bool, np.bool_)) or not isinstance(nthread, (int, np.integer)):
        raise ValueError('nthread must be a non-negative integer (not bool)')
    val = int(nthread)
    if val < 0:
        raise ValueError(f'nthread must be non-negative, got {val}')
    if val > max_nthread:
        raise ValueError(
            f'nthread ({val}) exceeds available CPU cores ({max_nthread}); '
            f'inspect mujoco.rollout.max_nthread'
        )
    return val


def _assert_model_data_compatible(ref_model: mujoco.MjModel, other_models: Sequence[mujoco.MjModel], datas: Sequence[mujoco.MjData]) -> None:
    """Verify exact structural compatibility across all models and MjData instances before C++ rollout."""
    ref_sig = getattr(ref_model, 'signature', None)
    for m in other_models:
        if ref_sig is not None:
            m_sig = getattr(m, 'signature', None)
            if m_sig != ref_sig:
                raise ValueError('All MjModel instances passed to mujoco.rollout must share identical model.signature')
        for dim_attr, _ in _DATA_MODEL_DIM_CHECKS:
            if int(getattr(m, dim_attr)) != int(getattr(ref_model, dim_attr)):
                raise ValueError(f'Incompatible MjModel dimensions for {dim_attr}')

    for d in datas:
        if ref_sig is not None:
            d_sig = getattr(d, 'signature', None)
            if d_sig != ref_sig:
                raise ValueError(
                    'MjData instance does not match MjModel structural signature; '
                    'construct data via mujoco.MjData(model)'
                )
        for dim_attr, data_attr in _DATA_MODEL_DIM_CHECKS:
            expected = int(getattr(ref_model, dim_attr))
            arr = getattr(d, data_attr)
            actual = int(arr.shape[0]) if hasattr(arr, 'shape') and len(arr.shape) > 0 else -1
            if actual != expected:
                raise ValueError(
                    f'MjData.{data_attr} leading dimension ({actual}) does not match '
                    f'MjModel.{dim_attr} ({expected})'
                )


def _validate_models_and_datas(
    model: Any,
    data: Any,
    *,
    protected_datas: tuple[Any, ...],
    max_nthread: int,
    required_min_datas: int = 1,
) -> tuple[Any, list[mujoco.MjData]]:
    if isinstance(model, mujoco.MjModel):
        norm_model: Any = model
        model_list = [model]
    elif isinstance(model, (list, tuple)) and len(model) > 0 and all(isinstance(m, mujoco.MjModel) for m in model):
        model_list = list(model)
        norm_model = model_list
    else:
        raise TypeError('model must be a mujoco.MjModel or a non-empty sequence of mujoco.MjModel')

    if isinstance(data, mujoco.MjData):
        data_list = [data]
    elif isinstance(data, (list, tuple)) and len(data) > 0 and all(isinstance(d, mujoco.MjData) for d in data):
        data_list = list(data)
    else:
        raise TypeError('data must be a mujoco.MjData or a non-empty sequence of mujoco.MjData')

    if len(data_list) > max_nthread:
        raise ValueError(
            f'data length ({len(data_list)}) exceeds mujoco.rollout.max_nthread ({max_nthread})'
        )
    if len(data_list) < required_min_datas:
        raise ValueError(
            f'data length ({len(data_list)}) must be >= nthread ({required_min_datas})'
        )

    seen_ids: set[int] = set()
    for d in data_list:
        for pd in protected_datas:
            if d is pd:
                raise PermissionError(
                    'Passing ctx.data directly to mujoco.rollout is forbidden; '
                    'create private mujoco.MjData(ctx.model) instances instead'
                )
        did = id(d)
        if did in seen_ids:
            raise ValueError('data sequence must contain distinct mujoco.MjData instances')
        seen_ids.add(did)

    _assert_model_data_compatible(model_list[0], model_list[1:], data_list)
    return norm_model, data_list


def _validate_positive_optional_int(val: Any, name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f'{name} must be a positive integer (not bool)')
    ival = int(val)
    if ival < 1:
        raise ValueError(f'{name} must be a positive integer (>= 1), got {ival}')
    return ival


def _validate_rollout_arrays(
    *,
    initial_state: Any,
    initial_warmstart: Any,
    control: Any,
    state: Any,
    sensordata: Any,
) -> None:
    """Reject empty-batch, empty-step, or non-real arrays before C++ rollout (blocks upstream SIGSEGV on nbatch=0)."""
    if initial_state is None:
        raise ValueError('initial_state must be a non-empty numeric numpy array')
    for name, arr in (('initial_state', initial_state), ('initial_warmstart', initial_warmstart)):
        if arr is None:
            continue
        if isinstance(arr, (bool, np.bool_)):
            raise ValueError(f'{name} must be a numeric numpy array (not bool)')
        if isinstance(arr, np.ndarray):
            if arr.dtype == np.bool_ or arr.dtype.kind in ('b', 'O', 'c', 'U', 'S', 'V'):
                raise ValueError(f'{name} must have real numeric dtype, got {arr.dtype}')
            if arr.ndim > 2:
                raise ValueError(f'{name} can have at most 2 dimensions, got {arr.ndim}')
            if arr.ndim == 2 and arr.shape[0] < 1:
                raise ValueError(f'{name} batch dimension must be >= 1, got shape {arr.shape}')
            if arr.ndim == 1 and name == 'initial_state' and arr.shape[0] < 1:
                raise ValueError(f'{name} must be non-empty, got shape {arr.shape}')
    for name, arr in (('control', control), ('state', state), ('sensordata', sensordata)):
        if arr is None:
            continue
        if isinstance(arr, (bool, np.bool_)):
            raise ValueError(f'{name} must be a numeric numpy array (not bool)')
        if isinstance(arr, np.ndarray):
            if arr.dtype == np.bool_ or arr.dtype.kind in ('b', 'O', 'c', 'U', 'S', 'V'):
                raise ValueError(f'{name} must have real numeric dtype, got {arr.dtype}')
            if arr.ndim > 3:
                raise ValueError(f'{name} can have at most 3 dimensions, got {arr.ndim}')
            if arr.ndim == 3:
                if arr.shape[0] < 1:
                    raise ValueError(f'{name} batch dimension must be >= 1, got shape {arr.shape}')
                if arr.shape[1] < 1:
                    raise ValueError(f'{name} step dimension must be >= 1, got shape {arr.shape}')
            elif arr.ndim == 2 and arr.shape[0] < 1:
                raise ValueError(f'{name} step dimension must be >= 1, got shape {arr.shape}')


def _validate_rollout_kwargs(
    *,
    control_spec: Any,
    skip_checks: Any,
    nstep: Any,
    chunk_size: Any,
    state: Any,
    sensordata: Any,
) -> tuple[int, int | None, int | None]:
    if bool(skip_checks):
        raise ValueError('skip_checks=True is forbidden in sandboxed mujoco.rollout')
    if isinstance(control_spec, (bool, np.bool_)) or not isinstance(control_spec, (int, np.integer)):
        raise TypeError('control_spec must be an integer mjSTATE bitmask (not bool)')
    norm_nstep = _validate_positive_optional_int(nstep, 'nstep')
    norm_chunk = _validate_positive_optional_int(chunk_size, 'chunk_size')
    for name, buf in (('state', state), ('sensordata', sensordata)):
        if isinstance(buf, np.ndarray) and not buf.flags.writeable:
            raise ValueError(f'Output buffer {name!r} must be writeable')
    return int(control_spec), norm_nstep, norm_chunk


def build_pass2_rollout_namespace(
    *,
    protected_datas: Sequence[Any] = (),
    max_nthread: int | None = None,
    namespace_proxy_cls: type[Any],
    frozen_meta_cls: type[type],
) -> tuple[Any, Callable[[], None]]:
    """Build a scoped, read-only Pass-2 ``mujoco.rollout`` proxy and deterministic cleanup callback."""
    import mujoco.rollout as _real_rollout

    cap = _host_max_nthread(max_nthread)
    protected = tuple(d for d in protected_datas if d is not None)
    tracked_rollouts: dict[int, Any] = {}
    scoped_persistent: list[Any] = [None]
    scope_closed: list[bool] = [False]

    def _assert_scope_open() -> None:
        if scope_closed[0]:
            raise RuntimeError('mujoco.rollout execution scope has already closed')

    class _SafeRollout(metaclass=frozen_meta_cls):
        """Scoped read-only wrapper around ``mujoco.rollout.Rollout`` with bounded threads and cleanup."""

        __slots__ = ('_inner', '_nthread', '_closed')

        def __init__(self, *, nthread: int | None = None) -> None:
            _assert_scope_open()
            nt = _validate_nthread(nthread, cap)
            inner = _real_rollout.Rollout(nthread=nt)
            object.__setattr__(self, '_inner', inner)
            object.__setattr__(self, '_nthread', nt)
            object.__setattr__(self, '_closed', False)
            tracked_rollouts[id(self)] = self

        @property
        def nthread(self) -> int:
            return int(object.__getattribute__(self, '_nthread'))

        def __enter__(self) -> '_SafeRollout':
            _assert_scope_open()
            if object.__getattribute__(self, '_closed'):
                raise RuntimeError('rollout requested after thread pool shutdown')
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            self.close()

        def close(self) -> None:
            tracked_rollouts.pop(id(self), None)
            if not object.__getattribute__(self, '_closed'):
                object.__setattr__(self, '_closed', True)
                inner = object.__getattribute__(self, '_inner')
                object.__setattr__(self, '_inner', None)
                if inner is not None:
                    inner.close()

        def rollout(
            self,
            model: Any,
            data: Any,
            initial_state: Any,
            control: Any = None,
            *,
            control_spec: int = int(mujoco.mjtState.mjSTATE_CTRL.value),
            skip_checks: bool = False,
            nstep: int | None = None,
            initial_warmstart: Any = None,
            state: Any = None,
            sensordata: Any = None,
            chunk_size: int | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            _assert_scope_open()
            if object.__getattribute__(self, '_closed'):
                raise RuntimeError('rollout requested after thread pool shutdown')
            inner = object.__getattribute__(self, '_inner')
            if inner is None:
                raise RuntimeError('rollout requested after thread pool shutdown')
            nt = int(object.__getattribute__(self, '_nthread'))
            cspec, norm_nstep, norm_chunk = _validate_rollout_kwargs(
                control_spec=control_spec,
                skip_checks=skip_checks,
                nstep=nstep,
                chunk_size=chunk_size,
                state=state,
                sensordata=sensordata,
            )
            _validate_rollout_arrays(
                initial_state=initial_state,
                initial_warmstart=initial_warmstart,
                control=control,
                state=state,
                sensordata=sensordata,
            )
            norm_model, data_list = _validate_models_and_datas(
                model,
                data,
                protected_datas=protected,
                max_nthread=cap,
                required_min_datas=max(1, nt),
            )
            return inner.rollout(
                norm_model,
                data_list,
                initial_state,
                control,
                control_spec=cspec,
                skip_checks=False,
                nstep=norm_nstep,
                initial_warmstart=initial_warmstart,
                state=state,
                sensordata=sensordata,
                chunk_size=norm_chunk,
            )

        def __setattr__(self, name: str, value: Any) -> None:
            raise AttributeError('Sandboxed Rollout instance is read-only')

        def __delattr__(self, name: str) -> None:
            raise AttributeError('Sandboxed Rollout instance is read-only')

        def __repr__(self) -> str:
            nt = int(object.__getattribute__(self, '_nthread'))
            closed = bool(object.__getattribute__(self, '_closed'))
            return f'<SafeRollout nthread={nt} closed={closed}>'

    def _safe_shutdown_persistent_pool() -> None:
        pool = scoped_persistent[0]
        scoped_persistent[0] = None
        if pool is not None:
            pool.close()

    def _safe_rollout(
        model: Any,
        data: Any,
        initial_state: Any,
        control: Any = None,
        *,
        control_spec: int = int(mujoco.mjtState.mjSTATE_CTRL.value),
        skip_checks: bool = False,
        nstep: int | None = None,
        initial_warmstart: Any = None,
        state: Any = None,
        sensordata: Any = None,
        chunk_size: int | None = None,
        persistent_pool: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        _assert_scope_open()
        if not isinstance(persistent_pool, (bool, np.bool_)):
            raise TypeError('persistent_pool must be a bool')
        cspec, norm_nstep, norm_chunk = _validate_rollout_kwargs(
            control_spec=control_spec,
            skip_checks=skip_checks,
            nstep=nstep,
            chunk_size=chunk_size,
            state=state,
            sensordata=sensordata,
        )
        _validate_rollout_arrays(
            initial_state=initial_state,
            initial_warmstart=initial_warmstart,
            control=control,
            state=state,
            sensordata=sensordata,
        )
        norm_model, data_list = _validate_models_and_datas(
            model,
            data,
            protected_datas=protected,
            max_nthread=cap,
            required_min_datas=1,
        )
        nthread = len(data_list) if len(data_list) > 1 else 0
        use_persist = bool(persistent_pool)
        if use_persist:
            pool = scoped_persistent[0]
            if pool is None or object.__getattribute__(pool, '_closed') or pool.nthread != nthread:
                if pool is not None:
                    pool.close()
                pool = _SafeRollout(nthread=nthread)
                scoped_persistent[0] = pool
            runner = pool
        else:
            runner = _SafeRollout(nthread=nthread)
        try:
            return runner.rollout(
                norm_model,
                data_list,
                initial_state,
                control,
                control_spec=cspec,
                skip_checks=False,
                nstep=norm_nstep,
                initial_warmstart=initial_warmstart,
                state=state,
                sensordata=sensordata,
                chunk_size=norm_chunk,
            )
        finally:
            if not use_persist:
                runner.close()

    def _cleanup() -> None:
        scope_closed[0] = True
        try:
            _safe_shutdown_persistent_pool()
        finally:
            for inst in list(tracked_rollouts.values()):
                try:
                    inst.close()
                except Exception:
                    pass
            tracked_rollouts.clear()

    ns_proxy = namespace_proxy_cls(
        'mujoco.rollout',
        {
            'Rollout': _SafeRollout,
            'rollout': _safe_rollout,
            'shutdown_persistent_pool': _safe_shutdown_persistent_pool,
            'max_nthread': cap,
        },
    )
    return ns_proxy, _cleanup


__all__ = [
    'PASS2_ONLY_IMPORTS',
    'build_pass2_rollout_namespace',
]
