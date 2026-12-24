"""Native CPU MuJoCo evaluation, ``<f4`` base_plan cache, ``ProcessPoolExecutor``, & batch IO."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import importlib
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from core.sim.passive_joints import enrich_observation_passive_joints
from .candidate import (
    UNMEASURED,
    BatchResult,
    Candidate,
    RolloutResult,
    apply_tail_policy,
    resolve_failure_info,
    unfreeze_for_json,
)
from .prefix_state_cache import (
    PhysicsPrefixStateCache,
    build_prefix_namespace_key,
    get_default_prefix_state_cache,
)
from .sandbox import model_physics_fingerprint
from .telemetry import (
    build_candidate_step_series,
    build_contact_lookup,
    build_eval_diagnostics,
    compute_segment_telemetry,
    load_step_series,
    save_step_series_npz,
    slice_step_series_and_compute_telemetry,
)
from .timing import StageTimer

# ---------------------------------------------------------------------------
# In-process <f4 base_plan prefix cache
# ---------------------------------------------------------------------------

_BASE_PLAN_CACHE_LOCK = threading.Lock()
_BASE_PLAN_PREFIX_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_BASE_PLAN_CACHE_STATS: dict[str, int] = {'hits': 0, 'misses': 0, 'evictions': 0}
_MAX_BASE_PLAN_CACHE_ENTRIES = 64

# ---------------------------------------------------------------------------
# Optional M5 worker trace compression callback slot (zero overhead when empty)
# ---------------------------------------------------------------------------

_COMPRESSOR_LOCK = threading.Lock()
_WORKER_TRACE_COMPRESSORS: list[Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], Any]] = []
_WORKER_TRACE_COMPRESSOR_SPECS: list[tuple[str, str, dict[str, Any] | None]] = []
_WORKER_TRACE_RESULT_HANDLERS: list[Callable[[Sequence[Any], Mapping[str, Any]], Any]] = []


def register_worker_trace_compressor(fn: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], Any]) -> None:
    """Register an in-process callback invoked with ``(trace_rows, meta)`` after candidate rollout."""
    if not callable(fn):
        raise TypeError('worker trace compressor must be callable')
    with _COMPRESSOR_LOCK:
        if fn not in _WORKER_TRACE_COMPRESSORS:
            _WORKER_TRACE_COMPRESSORS.append(fn)


def unregister_worker_trace_compressor(fn: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], Any]) -> None:
    with _COMPRESSOR_LOCK:
        if fn in _WORKER_TRACE_COMPRESSORS:
            _WORKER_TRACE_COMPRESSORS.remove(fn)


def register_worker_trace_compressor_spec(
    module_path: str,
    func_name: str,
    config_dict: Mapping[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any] | None]:
    """Register a picklable ``(module_path, func_name, config)`` extractor for spawned worker pools."""
    spec = (str(module_path), str(func_name), dict(config_dict) if config_dict is not None else None)
    with _COMPRESSOR_LOCK:
        if spec not in _WORKER_TRACE_COMPRESSOR_SPECS:
            _WORKER_TRACE_COMPRESSOR_SPECS.append(spec)
    return spec


def unregister_worker_trace_compressor_spec(module_path: str, func_name: str) -> None:
    with _COMPRESSOR_LOCK:
        _WORKER_TRACE_COMPRESSOR_SPECS[:] = [
            s for s in _WORKER_TRACE_COMPRESSOR_SPECS if not (s[0] == str(module_path) and s[1] == str(func_name))
        ]


def register_worker_trace_result_handler(fn: Callable[[Sequence[Any], Mapping[str, Any]], Any]) -> None:
    """Register a main-process handler receiving compact worker compressor outputs."""
    if not callable(fn):
        raise TypeError('worker trace result handler must be callable')
    with _COMPRESSOR_LOCK:
        if fn not in _WORKER_TRACE_RESULT_HANDLERS:
            _WORKER_TRACE_RESULT_HANDLERS.append(fn)


def unregister_worker_trace_result_handler(fn: Callable[[Sequence[Any], Mapping[str, Any]], Any]) -> None:
    with _COMPRESSOR_LOCK:
        if fn in _WORKER_TRACE_RESULT_HANDLERS:
            _WORKER_TRACE_RESULT_HANDLERS.remove(fn)


def _invoke_spec_compressor(
    spec: tuple[str, str, Mapping[str, Any] | None],
    trace_rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> Any:
    mod_path, fn_name, cfg = spec
    mod = importlib.import_module(str(mod_path))
    fn = getattr(mod, str(fn_name))
    try:
        sig = inspect.signature(fn)
        n_pos = sum(
            1 for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        has_var = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if cfg is not None or n_pos >= 3 or has_var:
            return fn(trace_rows, meta, cfg)
    except (TypeError, ValueError):
        if cfg is not None:
            return fn(trace_rows, meta, cfg)
    return fn(trace_rows, meta)


def _run_worker_trace_compressors(
    trace_rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    extra_cb: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], Any] | None = None,
    specs: Sequence[tuple[str, str, Mapping[str, Any] | None]] | None = None,
) -> list[Any]:
    with _COMPRESSOR_LOCK:
        cbs = list(_WORKER_TRACE_COMPRESSORS)
        reg_specs = list(_WORKER_TRACE_COMPRESSOR_SPECS)
    all_specs = list(reg_specs)
    for sp in (specs or ()):
        if sp is not None and sp not in all_specs:
            all_specs.append(tuple(sp))  # type: ignore[arg-type]
    if extra_cb is not None:
        cbs.append(extra_cb)
    outputs: list[Any] = []
    for cb in cbs:
        outputs.append(cb(trace_rows, meta))
    for sp in all_specs:
        outputs.append(_invoke_spec_compressor(sp, trace_rows, meta))
    return outputs


def make_base_plan_cache_key(
    *,
    scene_identity: str,
    start_state_digest: str,
    base_source: str,
    prior_digest: str,
    window_s: tuple[float, float],
) -> tuple[str, str, str, str, float, float]:
    return (
        str(scene_identity),
        str(start_state_digest),
        str(base_source),
        str(prior_digest),
        round(float(window_s[0]), 6),
        round(float(window_s[1]), 6),
    )


def clear_base_plan_cache() -> None:
    with _BASE_PLAN_CACHE_LOCK:
        _BASE_PLAN_PREFIX_CACHE.clear()
        _BASE_PLAN_CACHE_STATS['hits'] = 0
        _BASE_PLAN_CACHE_STATS['misses'] = 0
        _BASE_PLAN_CACHE_STATS['evictions'] = 0


def get_base_plan_cache_stats() -> dict[str, int]:
    with _BASE_PLAN_CACHE_LOCK:
        return dict(_BASE_PLAN_CACHE_STATS, size=len(_BASE_PLAN_PREFIX_CACHE))


def _coerce_f4_dense_prefix(dense: Mapping[str, Any], window_s: tuple[float, float]) -> dict[str, Any]:
    """Slice ``dense`` strictly to ``window_s[1]`` preserving canonical ``(T,)`` controls vs ``(T+1,)`` clocks."""
    raw_ref = dense.get('reference_time_s')
    if raw_ref is None:
        raw_ref = dense.get('reference_times_s', ())
    ref_t = np.asarray(raw_ref, dtype='<f8').reshape(-1)
    n_ref = len(ref_t)
    if n_ref > 0:
        keep = ref_t <= float(window_s[1]) + 1e-9
        end_clock = int(np.flatnonzero(keep)[-1]) + 1 if np.any(keep) else n_ref
    else:
        end_clock = 0

    ctrl_probe = dense.get('actuator_target')
    if not isinstance(ctrl_probe, np.ndarray):
        ctrl_probe = dense.get('wrist_position_world_m')
    n_ctrl_orig = len(ctrl_probe) if isinstance(ctrl_probe, np.ndarray) else 0
    is_canonical_t_plus_1 = n_ref >= 2 and n_ctrl_orig == (n_ref - 1)
    if is_canonical_t_plus_1:
        if end_clock < 2 and n_ref >= 2:
            end_clock = 2
        end_ctrl = max(0, end_clock - 1)
    else:
        end_ctrl = end_clock

    out: dict[str, Any] = {}
    for k, v in dense.items():
        if k in ('wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target') and isinstance(v, np.ndarray):
            arr = np.asarray(v[:end_ctrl], dtype='<f4') if end_ctrl > 0 else np.asarray(v[:0], dtype='<f4')
            arr_ro = arr.copy()
            arr_ro.flags.writeable = False
            out[k] = arr_ro
        elif k == 'control_valid' and isinstance(v, np.ndarray):
            arr = np.asarray(v[:end_ctrl], dtype='|b1') if end_ctrl > 0 else np.asarray(v[:0], dtype='|b1')
            arr_ro = arr.copy()
            arr_ro.flags.writeable = False
            out[k] = arr_ro
        elif k in ('reference_time_s', 'reference_times_s', 'actual_time_s') and isinstance(v, (np.ndarray, list, tuple)):
            arr = np.asarray(v[:end_clock], dtype='<f8') if end_clock > 0 else np.asarray(v, dtype='<f8')
            arr_ro = arr.copy()
            arr_ro.flags.writeable = False
            out['reference_time_s' if k == 'reference_times_s' else k] = arr_ro
        elif isinstance(v, np.ndarray):
            if end_ctrl > 0 and len(v) == n_ctrl_orig and n_ctrl_orig > 0:
                arr_ro = np.array(v[:end_ctrl], copy=True)
            elif end_clock > 0 and len(v) == n_ref and n_ref > 0:
                arr_ro = np.array(v[:end_clock], copy=True)
            else:
                arr_ro = np.array(v, copy=True)
            arr_ro.flags.writeable = False
            out[k] = arr_ro
        else:
            out[k] = copy.deepcopy(v)
    return out


def _extend_dense_with_tail(base_dense: Mapping[str, Any], tail_dense: Mapping[str, Any], window_s: tuple[float, float]) -> dict[str, Any]:
    """Extend a shorter anchored prefix with read-only ``nominal`` tail preserving ``(T,)`` vs ``(T+1,)``."""
    base_ref = np.asarray(base_dense.get('reference_time_s', ()), dtype='<f8').reshape(-1)
    tail_ref = np.asarray(tail_dense.get('reference_time_s', ()), dtype='<f8').reshape(-1)
    if base_ref.size == 0 or tail_ref.size == 0:
        return dict(base_dense)
    base_end = float(base_ref[-1])
    if base_end >= float(window_s[1]) - 1e-9:
        return dict(base_dense)
    extra_mask = (tail_ref > base_end + 1e-9) & (tail_ref <= float(window_s[1]) + 1e-9)
    if not np.any(extra_mask):
        return dict(base_dense)

    out = dict(base_dense)
    idx_clock = np.flatnonzero(extra_mask)
    new_ref = np.concatenate([base_ref, tail_ref[idx_clock]])
    out['reference_time_s'] = new_ref

    ba_act = base_dense.get('actual_time_s')
    ta_act = tail_dense.get('actual_time_s')
    if isinstance(ba_act, np.ndarray) and isinstance(ta_act, np.ndarray) and len(ta_act) > int(idx_clock[-1]):
        out['actual_time_s'] = np.concatenate([np.asarray(ba_act, dtype='<f8'), np.asarray(ta_act[idx_clock], dtype='<f8')], axis=0)

    is_t_plus_1_tail = len(tail_ref) >= 2 and isinstance(tail_dense.get('actuator_target'), np.ndarray) and len(tail_dense['actuator_target']) == len(tail_ref) - 1
    idx_ctrl = np.clip(idx_clock - 1, 0, len(tail_ref) - 2) if is_t_plus_1_tail else idx_clock
    for ak in ('wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target', 'control_valid'):
        ba = base_dense.get(ak)
        ta = tail_dense.get(ak)
        if isinstance(ba, np.ndarray) and isinstance(ta, np.ndarray) and len(idx_ctrl) > 0 and len(ta) > int(idx_ctrl[-1]):
            dt = '|b1' if ak == 'control_valid' else '<f4'
            out[ak] = np.concatenate([np.asarray(ba, dtype=dt), np.asarray(ta[idx_ctrl], dtype=dt)], axis=0)
    out['tail_extended'] = True
    out['anchored_end_s'] = round(base_end, 6)
    return out


def get_or_compile_base_prefix_plan(
    *,
    scene_identity: str,
    start_state_digest: str,
    base_source: str,
    prior_digest: str,
    window_s: tuple[float, float],
    build_fn: Callable[[], Mapping[str, Any]],
    nominal_tail_fn: Callable[[], Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Fetch or build ``<f4`` prefix-only ``base_plan`` with automatic nominal tail extension."""
    key = make_base_plan_cache_key(
        scene_identity=scene_identity,
        start_state_digest=start_state_digest,
        base_source=base_source,
        prior_digest=prior_digest,
        window_s=window_s,
    )
    with _BASE_PLAN_CACHE_LOCK:
        cached = _BASE_PLAN_PREFIX_CACHE.get(key)
        if cached is not None:
            _BASE_PLAN_PREFIX_CACHE.move_to_end(key)
            _BASE_PLAN_CACHE_STATS['hits'] += 1
            return cached, True

    built = _coerce_f4_dense_prefix(build_fn(), window_s)
    if nominal_tail_fn is not None:
        built = _extend_dense_with_tail(built, nominal_tail_fn(), window_s)
        built = _coerce_f4_dense_prefix(built, window_s)

    with _BASE_PLAN_CACHE_LOCK:
        if key in _BASE_PLAN_PREFIX_CACHE:
            _BASE_PLAN_PREFIX_CACHE.move_to_end(key)
            _BASE_PLAN_CACHE_STATS['hits'] += 1
            return _BASE_PLAN_PREFIX_CACHE[key], True
        _BASE_PLAN_CACHE_STATS['misses'] += 1
        _BASE_PLAN_PREFIX_CACHE[key] = built
        while len(_BASE_PLAN_PREFIX_CACHE) > _MAX_BASE_PLAN_CACHE_ENTRIES:
            _BASE_PLAN_PREFIX_CACHE.popitem(last=False)
            _BASE_PLAN_CACHE_STATS['evictions'] += 1
    return built, False


def _dense_digest(dense: Mapping[str, Any], window_s: tuple[float, float], tail_mode: str) -> str:
    h = hashlib.sha256()
    h.update(f'{round(float(window_s[0]), 6)}:{round(float(window_s[1]), 6)}:{tail_mode}'.encode('utf-8'))
    for k in ('reference_time_s', 'actual_time_s', 'wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target'):
        arr = dense.get(k)
        if arr is None:
            h.update(f'{k}:NONE|'.encode('utf-8'))
            continue
        has_nonreal = _has_nonreal_clock_dtype(arr)
        if isinstance(arr, np.ndarray):
            h.update(f'{k}:ND:{arr.dtype.str}:{arr.shape}:NR={int(has_nonreal)}|'.encode('utf-8'))
            if has_nonreal or arr.dtype.kind not in ('i', 'u', 'f'):
                h.update(repr(arr.tolist()).encode('utf-8'))
            else:
                dt = '<f8' if 'time' in k else '<f4'
                h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
        else:
            h.update(f'{k}:RAW:{type(arr).__name__}:NR={int(has_nonreal)}|'.encode('utf-8'))
            h.update(repr(arr).encode('utf-8'))
    return h.hexdigest()


def _coerce_candidate(cand: Any, *, window_s: tuple[float, float], tail_mode: str) -> Candidate:
    if isinstance(cand, Candidate):
        return cand
    if isinstance(cand, Mapping):
        if 'dense_commands' in cand and isinstance(cand['dense_commands'], Mapping):
            return Candidate(dense_commands=cand['dense_commands'], window_s=window_s, tail_mode=tail_mode)
        return Candidate(dense_commands=cand, window_s=window_s, tail_mode=tail_mode)
    raise TypeError(f'eval_native expects Candidate or dense Mapping, got {type(cand).__name__}')


def _compute_state_sha256(state: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(state, dtype='<f8').tobytes()).hexdigest()


def _has_nonreal_clock_dtype(obj: Any) -> bool:
    """Recursively detect bool, complex, structured-void, or datetime/timedelta clock types inside sequences/ndarrays."""
    if isinstance(obj, (bool, np.bool_, complex, np.complexfloating, np.void, np.datetime64, np.timedelta64)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ('b', 'c', 'V', 'M', 'm'):
            return True
        if obj.dtype == object:
            return any(_has_nonreal_clock_dtype(el) for el in obj.flat)
        return False
    if isinstance(obj, (list, tuple, Sequence)) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_has_nonreal_clock_dtype(el) for el in obj)
    if hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, bytearray, Mapping)):
        if isinstance(obj, (set, frozenset)) or type(obj).__name__ == 'deque':
            return any(_has_nonreal_clock_dtype(el) for el in obj)
    return False


def _contains_bool_element(obj: Any) -> bool:
    """Recursively detect bool / np.bool_ scalars inside nested Python sequences (incl. deque) or object ndarrays."""
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype == object:
            return any(_contains_bool_element(el) for el in obj.flat)
        return False
    if isinstance(obj, (list, tuple, Sequence)) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_contains_bool_element(el) for el in obj)
    if hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, bytearray, Mapping)):
        # Catch non-Sequence iterables such as collections.deque (which is Sequence on 3.12) or custom collections
        if isinstance(obj, (set, frozenset)) or type(obj).__name__ == 'deque':
            return any(_contains_bool_element(el) for el in obj)
    return False


def _slice_dense_to_window(dense: Mapping[str, Any], window_s: tuple[float, float]) -> dict[str, Any]:
    """Slice ``dense`` arrays to ``window_s[1]`` preserving original dtypes and ``(T,)`` vs ``(T+1,)`` layout."""
    raw_ref = dense.get('reference_time_s')
    if raw_ref is None:
        raw_ref = dense.get('reference_times_s', ())
    raw_act = dense.get('actual_time_s')
    # Never coerce bool, complex, or non-1D clock arrays into float64 here: preserve untouched for SSOT clock validator!
    if _has_nonreal_clock_dtype(raw_ref) or (raw_act is not None and _has_nonreal_clock_dtype(raw_act)):
        return dict(dense)
    try:
        ref_arr = np.asarray(raw_ref, dtype='<f8')
        if ref_arr.ndim != 1:
            return dict(dense)
        if raw_act is not None and np.asarray(raw_act, dtype='<f8').ndim != 1:
            return dict(dense)
    except (TypeError, ValueError):
        return dict(dense)
    ref_t = ref_arr
    n_ref = len(ref_t)
    if n_ref == 0 or float(ref_t[-1]) <= float(window_s[1]) + 1e-9:
        return dict(dense)

    keep = ref_t <= float(window_s[1]) + 1e-9
    end_clock = int(np.flatnonzero(keep)[-1]) + 1 if np.any(keep) else 1

    ctrl_probe = dense.get('actuator_target')
    if not isinstance(ctrl_probe, np.ndarray):
        ctrl_probe = dense.get('wrist_position_world_m')
    n_ctrl_orig = len(ctrl_probe) if isinstance(ctrl_probe, np.ndarray) else 0
    is_canonical_t_plus_1 = n_ref >= 2 and n_ctrl_orig == (n_ref - 1)
    if is_canonical_t_plus_1:
        if end_clock < 2 and n_ref >= 2:
            end_clock = 2
        end_ctrl = max(1, end_clock - 1)
    else:
        end_ctrl = max(1, end_clock)

    out: dict[str, Any] = {}
    for k, v in dense.items():
        if k in ('wrist_position_world_m', 'wrist_quaternion_wxyz', 'actuator_target', 'control_valid') and isinstance(v, np.ndarray):
            out[k] = np.array(v[:end_ctrl], copy=True)
        elif k in ('reference_time_s', 'reference_times_s', 'actual_time_s') and isinstance(v, (np.ndarray, list, tuple)):
            arr = np.asarray(v, dtype='<f8')
            out['reference_time_s' if k == 'reference_times_s' else k] = np.array(arr[:end_clock], copy=True)
        elif isinstance(v, np.ndarray):
            if len(v) == n_ctrl_orig and n_ctrl_orig > 0:
                out[k] = np.array(v[:end_ctrl], copy=True)
            elif len(v) == n_ref and n_ref > 0:
                out[k] = np.array(v[:end_clock], copy=True)
            else:
                out[k] = np.array(v, copy=True)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate_dense_clock_invariants(
    dense: Mapping[str, Any],
    *,
    planned_ctrl_steps: int | None = None,
    dt_s: float | None = None,
    require_present: bool = True,
) -> tuple[str | None, str | None]:
    """SSOT fail-closed clock invariant validator shared by ``eval_native`` and research ``_worker``.

    Rejects missing/length-mismatched/non-finite/non-monotonic/accelerated clocks (including 1-step
    raw-dict jumps where ``len(actual_time_s) != T + 1`` or ``diff(ref) > diff(act)``).
    """
    if not isinstance(dense, Mapping):
        return 'invalid_dense_mapping', 'dense command payload must be a mapping'
    if planned_ctrl_steps is None:
        raw_ctrl = dense.get('actuator_target')
        if isinstance(raw_ctrl, (np.ndarray, list, tuple)):
            arr_c = np.asarray(raw_ctrl)
            T = int(arr_c.shape[0]) if arr_c.ndim >= 1 else 0
        else:
            T = 0
    else:
        T = int(planned_ctrl_steps)

    raw_act = dense.get('actual_time_s')
    raw_ref = dense.get('reference_time_s')
    has_act = raw_act is not None
    has_ref = raw_ref is not None
    if T < 1:
        if not has_act and not has_ref:
            return None, None
        expected_len = 1
    else:
        if not has_act and not has_ref:
            if require_present:
                return 'missing_clock_arrays', 'actual_time_s and reference_time_s are required for non-empty commands'
            return None, None
        if has_ref and not has_act:
            return 'missing_actual_clock', 'actual_time_s is required whenever reference_time_s is supplied'
        if has_act and not has_ref:
            return 'missing_reference_clock', 'reference_time_s is required whenever actual_time_s is supplied'
        expected_len = T + 1

    for cname, craw in (('actual_time_s', raw_act), ('reference_time_s', raw_ref)):
        if _has_nonreal_clock_dtype(craw):
            return 'invalid_clock_dtype', f'{cname} must be real numeric float64, not bool or complex'
    try:
        act_arr = np.asarray(raw_act, dtype=np.float64)
        ref_arr = np.asarray(raw_ref, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return 'invalid_clock_values', f'Clock arrays could not be converted to float64: {exc}'
    if act_arr.ndim != 1 or ref_arr.ndim != 1:
        return (
            'invalid_clock_shape',
            f'actual_time_s (shape={tuple(act_arr.shape)}) and reference_time_s (shape={tuple(ref_arr.shape)}) must be 1D arrays',
        )
    act = act_arr
    ref = ref_arr

    if act.size != expected_len or ref.size != expected_len:
        return (
            'clock_length_mismatch',
            f'actual_time_s (len={act.size}) and reference_time_s (len={ref.size}) must both have length {expected_len}',
        )
    if not (bool(np.isfinite(act).all()) and bool(np.isfinite(ref).all())):
        return 'nonfinite_clock', 'actual_time_s and reference_time_s must contain only finite values'
    if act.size >= 2:
        da = np.diff(act)
        dr = np.diff(ref)
        if bool(np.any(da <= 0.0)):
            return 'nonincreasing_actual_clock', 'actual_time_s must be strictly increasing'
        if dt_s is not None and math.isfinite(float(dt_s)) and float(dt_s) > 0.0:
            if bool(np.any(da > float(dt_s) + 1e-6)):
                return (
                    'forged_actual_clock_step',
                    f'actual_time_s step ({float(np.max(da)):.6f}s) exceeds simulation dt_s ({float(dt_s):.6f}s)',
                )
        if bool(np.any(dr < -1e-12)):
            return 'nonmonotone_reference_clock', 'reference_time_s must be monotonically non-decreasing'
        if bool(np.any(dr > da + 1e-6)):
            return (
                'forged_accelerated_clock',
                'Clock invariant violated (forged_accelerated_clock): reference_time_s must not advance faster than actual_time_s',
            )
    return None, None


def _default_simulate_dense(
    *,
    scene: Any,
    dense: Mapping[str, Any],
    start_step: int = 0,
    start_state: np.ndarray | None = None,
    state_sink: dict[str, Any] | None = None,
    step_check_fn: Callable[[int, Mapping[str, Any]], bool] | None = None,
    use_prefix_cache: bool = True,
    prefix_cache: PhysicsPrefixStateCache | None = None,
) -> list[dict[str, Any]]:
    """Simulate dense commands against an M0 ``core.sim.bimanual.Scene`` or lightweight fallback."""
    if scene is not None and hasattr(scene, 'run') and hasattr(scene, 'snapshot'):
        import mujoco
        from core.sim.command_plan import VERSION as COMPILER_VERSION, compile_dense
        from core.sim.common import GateError

        state = np.array(start_state, copy=True) if start_state is not None else np.array(scene.snapshot(), copy=True)
        saved = scene.snapshot()
        try:
            scene.restore(state)
            pos = np.asarray(dense['wrist_position_world_m'], dtype='<f4')
            quat = np.asarray(dense['wrist_quaternion_wxyz'], dtype='<f4')
            ctrl_raw = np.asarray(dense['actuator_target'], dtype='<f4')
            T = len(ctrl_raw)
            has_ref = dense.get('reference_time_s') is not None
            has_act = dense.get('actual_time_s') is not None
            ref_t_raw = np.asarray(dense.get('reference_time_s', ()), dtype='<f8').reshape(-1) if has_ref else np.zeros((0,), dtype='<f8')
            act_t_raw = np.asarray(dense.get('actual_time_s', ()), dtype='<f8').reshape(-1) if has_act else np.zeros((0,), dtype='<f8')

            dt_s = float(getattr(scene, 'dt', 0.0)) or (float(act_t_raw[1] - act_t_raw[0]) if len(act_t_raw) >= 2 else 0.002)
            if not has_act and not has_ref:
                t0_act = float(scene.d.time)
                act_t = t0_act + np.arange(T + 1, dtype='<f8') * dt_s
                ref_t = act_t.copy()
            else:
                clk_err, clk_reason = validate_dense_clock_invariants(
                    dense,
                    planned_ctrl_steps=T,
                    dt_s=dt_s,
                    require_present=True,
                )
                if clk_err is not None:
                    raise GateError(f'invalid_command:{clk_err}:{clk_reason}')
                act_t = act_t_raw
                ref_t = ref_t_raw

            model = getattr(scene, 'm', None)
            binding_obj = getattr(scene, 'b', None)
            b_hands = getattr(binding_obj, 'hands', None) if binding_obj is not None else None

            if isinstance(b_hands, (list, tuple)):
                hand_order = [str(h['side']) for h in b_hands if isinstance(h, Mapping) and h.get('side')]
            elif isinstance(b_hands, Mapping):
                hand_order = [str(k) for k in b_hands.keys()]
            else:
                hand_order = list(dense.get('hand_order') or dense.get('mocap_names') or ())

            if model is not None:
                actuator_names = [str(model.actuator(i).name) for i in range(int(model.nu))]
            else:
                actuator_names = list(dense.get('actuator_names') or ())

            if binding_obj is not None and hasattr(binding_obj, 'jids') and model is not None:
                joint_names = [str(model.joint(int(j)).name) for j in binding_obj.jids]
            else:
                joint_names = list(dense.get('joint_names') or actuator_names)

            if model is not None and ctrl_raw.shape[1] != int(model.nu):
                aids = getattr(binding_obj, 'aids', None) if binding_obj is not None else None
                if aids is not None and ctrl_raw.shape[1] == len(aids):
                    u_full = np.broadcast_to(np.asarray(scene.d.ctrl, dtype='<f4'), (T, int(model.nu))).copy()
                    u_full[:, np.asarray(aids, dtype=int)] = ctrl_raw
                    ctrl = u_full
                else:
                    ctrl = ctrl_raw
            else:
                ctrl = ctrl_raw

            # Build strict physical bounds (zero silent clipping!) so compile_dense validates honestly
            lo_full = None
            hi_full = None
            if model is not None and int(model.nu) > 0:
                lo_full = np.full(int(model.nu), -np.inf, dtype=np.float64)
                hi_full = np.full(int(model.nu), np.inf, dtype=np.float64)
                limited = np.asarray(model.actuator_ctrllimited, dtype=bool)
                cr = np.asarray(model.actuator_ctrlrange, dtype=np.float64)
                lo_full = np.where(limited, cr[:, 0], lo_full)
                hi_full = np.where(limited, cr[:, 1], hi_full)
                aids_b = getattr(binding_obj, 'aids', None) if binding_obj is not None else None
                if aids_b is not None and hasattr(scene, 'lower') and hasattr(scene, 'upper'):
                    aids_arr = np.asarray(aids_b, dtype=int)
                    lo_full[aids_arr] = np.maximum(lo_full[aids_arr], np.asarray(scene.lower, dtype=np.float64))
                    hi_full[aids_arr] = np.minimum(hi_full[aids_arr], np.asarray(scene.upper, dtype=np.float64))

            from core.sim import bimanual as bimanual_mod
            state_sha = _compute_state_sha256(state)
            scene_id = str(getattr(scene, 'identity', '') or '')
            raw_b = dense.get('binding') if isinstance(dense.get('binding'), Mapping) else None
            if isinstance(raw_b, Mapping) and 'task_id' in raw_b and 'experiment_protocol_ref' in raw_b:
                binding_dict = dict(
                    raw_b,
                    command_compiler_version=COMPILER_VERSION,
                    start_state_digest=state_sha,
                    scene_identity=scene_id,
                )
            else:
                binding_dict = dict(
                    task_id=str(getattr(scene, 'task_id', None) or 'workbench'),
                    run_id=str(getattr(scene, 'run_id', None) or 'workbench_eval'),
                    release_id=str(getattr(scene, 'release_id', None) or 'dev'),
                    scene_identity=scene_id,
                    physics_identity=scene_id,
                    experiment_protocol_ref={'artifact_id': 'workbench_protocol'},
                    task_target_ref={'artifact_id': 'workbench_target'},
                    budget_account_id='workbench_budget',
                    reference_intent_ref={'artifact_id': 'workbench_intent'},
                    evaluation_contract_ref={'artifact_id': 'workbench_eval_contract'},
                    start_ref={
                        'kind': 'formal_reset',
                        'state_sha256': state_sha,
                        'scene_identity': scene_id,
                        'native_step': int(start_step),
                    },
                    base_command_ref=None,
                    command_compiler_version=COMPILER_VERSION,
                    observer_version=str(getattr(bimanual_mod, 'VERSION', 'bimanual.v1') or 'bimanual.v1'),
                    dependency_manifest_ref={'artifact_id': 'workbench_deps'},
                    start_state_digest=state_sha,
                )
            plan = compile_dense(
                wrist_position_world_m=pos,
                wrist_quaternion_wxyz=quat,
                actuator_target=ctrl,
                actual_time_s=act_t,
                reference_time_s=ref_t,
                hand_order=hand_order,
                joint_names=joint_names,
                actuator_names=actuator_names,
                binding=binding_dict,
                actual_start_step=int(start_step),
                dt_s=dt_s,
                lower=lo_full,
                upper=hi_full,
            )

            eff_cache = (
                (prefix_cache if prefix_cache is not None else get_default_prefix_state_cache())
                if (use_prefix_cache and T >= 1 and model is not None)
                else None
            )
            ns_key: tuple[Any, ...] | None = None
            hit: dict[str, Any] | None = None
            if eff_cache is not None:
                ns_key = build_prefix_namespace_key(
                    model_physics_fingerprint=model_physics_fingerprint(model),
                    scene_identity=scene_id,
                    start_state_sha256=state_sha,
                    start_step=int(start_step),
                    dt_s=dt_s,
                    compiler_version=str(plan.manifest.get('compiler_version', COMPILER_VERSION)),
                    observer_version=str(binding_dict.get('observer_version', '')),
                    hand_order=hand_order,
                    actuator_names=actuator_names,
                    joint_names=joint_names,
                    measurement_pairs=(plan.manifest.get('provenance') or {}).get('measurement_pairs', ()),
                )
                hit = eff_cache.lookup_longest_prefix(
                    ns_key,
                    pos=plan.arrays['wrist_position_world_m'],
                    quat=plan.arrays['wrist_quaternion_wxyz'],
                    ctrl=plan.arrays['actuator_target'],
                    valid=plan.arrays['control_valid'],
                    act_t=plan.arrays['actual_time_s'],
                    ref_t=plan.arrays['reference_time_s'],
                    target_compiled_digest=plan.digest,
                )

            rows_out: list[dict[str, Any]] = []
            states_int: list[np.ndarray] = []
            states_ctrl: list[np.ndarray] = []
            stopped_early = False
            reused_steps = 0
            capture_states = (state_sink is not None) or (eff_cache is not None)

            if hit is not None:
                k_hit = int(hit['reused_control_steps'])
                cached_rows = hit['trace_rows']
                cached_int = hit['state_integration']
                cached_ctrl = hit['state_ctrl']
                # P0-1 fix: refresh every cached row's reference_time_s & applied_command['reference_time_s']
                # from the current full plan.clock so retimed/offset clocks and cross-length hits match cold run bit-for-bit!
                for ri in range(k_hit + 1):
                    obs_t_i = float(cached_rows[ri]['observation']['time_s'])
                    cached_rows[ri]['reference_time_s'] = plan.clock.at(obs_t_i)
                    if ri >= 1:
                        ac_i = cached_rows[ri].get('applied_command')
                        if isinstance(ac_i, dict):
                            prev_t = float(cached_rows[ri - 1]['observation']['time_s'])
                            ac_i['reference_time_s'] = plan.clock.at(prev_t)
                # Always replay history-dependent step_check_fn step-by-step across cached prefix!
                stop_at_prefix: int | None = None
                if step_check_fn is not None:
                    for ti in range(1, k_hit + 1):
                        if step_check_fn(ti, cached_rows[ti]):
                            stop_at_prefix = ti
                            break
                if stop_at_prefix is not None:
                    if eff_cache is not None and stop_at_prefix < k_hit:
                        eff_cache.adjust_reused_steps(k_hit - stop_at_prefix)
                    rows_out = cached_rows[: stop_at_prefix + 1]
                    if capture_states:
                        states_int = [cached_int[i] for i in range(stop_at_prefix + 1)]
                        states_ctrl = [cached_ctrl[i] for i in range(stop_at_prefix + 1)]
                    stopped_early = True
                    reused_steps = int(stop_at_prefix)
                else:
                    rows_out = list(cached_rows)
                    if capture_states:
                        states_int = [cached_int[i] for i in range(k_hit + 1)]
                        states_ctrl = [cached_ctrl[i] for i in range(k_hit + 1)]
                    reused_steps = int(k_hit)
                    if k_hit < T:
                        resume_state = np.array(cached_int[k_hit], dtype=np.float64, copy=True)
                        resume_sha = _compute_state_sha256(resume_state)
                        tail_binding = dict(binding_dict, start_state_digest=resume_sha)
                        tail_plan = compile_dense(
                            wrist_position_world_m=plan.arrays['wrist_position_world_m'][k_hit:],
                            wrist_quaternion_wxyz=plan.arrays['wrist_quaternion_wxyz'][k_hit:],
                            actuator_target=plan.arrays['actuator_target'][k_hit:],
                            actual_time_s=plan.arrays['actual_time_s'][k_hit:],
                            reference_time_s=plan.arrays['reference_time_s'][k_hit:],
                            hand_order=hand_order,
                            joint_names=joint_names,
                            actuator_names=actuator_names,
                            binding=tail_binding,
                            actual_start_step=int(start_step) + k_hit,
                            dt_s=dt_s,
                            provenance=plan.manifest.get('provenance'),
                            lower=lo_full,
                            upper=hi_full,
                            already_canonical=True,
                        )
                        # P0-1 fix: pass full plan.clock (NOT tail_plan.clock) so segment boundaries & ULP rounding match cold run identically!
                        tail_gen = scene.run(resume_state, int(start_step) + k_hit, int(T - k_hit), tail_plan, plan.clock)
                        for local_i, row in enumerate(tail_gen):
                            if local_i == 0:
                                continue
                            enrich_observation_passive_joints(row.get('observation'), scene)
                            ac = row.get('applied_command')
                            if isinstance(ac, dict):
                                ac['compiled_digest'] = plan.digest
                                ac['command_index'] = int(k_hit + local_i - 1)
                            rows_out.append(row)
                            if capture_states:
                                states_int.append(np.asarray(scene.snapshot(), dtype=np.float64))
                                states_ctrl.append(np.array(scene.d.ctrl, dtype=np.float64, copy=True))
                            global_ti = k_hit + local_i
                            if step_check_fn is not None and step_check_fn(global_ti, row):
                                stopped_early = True
                                break
            else:
                rows_gen = scene.run(state, int(start_step), int(T), plan, plan.clock)
                for ti, row in enumerate(rows_gen):
                    enrich_observation_passive_joints(row.get('observation'), scene)
                    rows_out.append(row)
                    if capture_states:
                        states_int.append(np.asarray(scene.snapshot(), dtype=np.float64))
                        states_ctrl.append(np.array(scene.d.ctrl, dtype=np.float64, copy=True))
                    if step_check_fn is not None and ti >= 1:
                        if step_check_fn(ti, row):
                            stopped_early = True
                            break

            int_sz = len(states_int[0]) if states_int else 0
            nu_sz = len(states_ctrl[0]) if states_ctrl else 0
            st_int_arr = np.stack(states_int, axis=0) if states_int else np.zeros((0, int_sz), dtype=np.float64)
            st_ctrl_arr = np.stack(states_ctrl, axis=0) if states_ctrl else np.zeros((0, nu_sz), dtype=np.float64)

            if eff_cache is not None and ns_key is not None and len(rows_out) >= 2 and reused_steps < (len(rows_out) - 1):
                eff_cache.store_prefix(
                    ns_key,
                    pos=plan.arrays['wrist_position_world_m'],
                    quat=plan.arrays['wrist_quaternion_wxyz'],
                    ctrl=plan.arrays['actuator_target'],
                    valid=plan.arrays['control_valid'],
                    act_t=plan.arrays['actual_time_s'],
                    ref_t=plan.arrays['reference_time_s'],
                    state_integration=st_int_arr,
                    state_ctrl=st_ctrl_arr,
                    trace_rows=rows_out,
                )

            if state_sink is not None:
                state_sink['state_integration'] = st_int_arr
                state_sink['state_ctrl'] = st_ctrl_arr
                state_sink['stopped_early'] = bool(stopped_early)
                state_sink['planned_steps'] = int(T) + 1
                state_sink['prefix_cache_reused_steps'] = int(reused_steps)
            return rows_out
        finally:
            scene.restore(saved)

    # Pure pass-through trace fallback when called without live M0 Scene
    ref_t = np.asarray(dense.get('reference_time_s', ()), dtype=np.float64).reshape(-1)
    act_t = np.asarray(dense.get('actual_time_s', ref_t), dtype=np.float64).reshape(-1)
    pos = dense.get('wrist_position_world_m')
    quat = dense.get('wrist_quaternion_wxyz')
    ctrl = dense.get('actuator_target')
    hand_order = list(dense.get('hand_order') or dense.get('mocap_names') or ())
    if not hand_order and isinstance(pos, np.ndarray) and pos.ndim == 3:
        hand_order = [f'hand_{i}' for i in range(pos.shape[1])]
    n_steps = len(ctrl) if isinstance(ctrl, np.ndarray) else len(ref_t)
    rows_out: list[dict[str, Any]] = []
    for ti in range(n_steps):
        hands_obs: dict[str, Any] = {}
        for hi, hname in enumerate(hand_order):
            he: dict[str, Any] = {}
            if isinstance(pos, np.ndarray) and pos.ndim == 3 and ti < len(pos) and hi < pos.shape[1]:
                he['wrist_position_world_m'] = pos[ti, hi].tolist()
            if isinstance(quat, np.ndarray) and quat.ndim == 3 and ti < len(quat) and hi < quat.shape[1]:
                he['wrist_quaternion_wxyz'] = quat[ti, hi].tolist()
            if isinstance(ctrl, np.ndarray) and ctrl.ndim == 2 and ti < len(ctrl):
                he['q_actual'] = ctrl[ti].tolist()
                he['q_command'] = ctrl[ti].tolist()
            hands_obs[hname] = he
        rows_out.append(dict(
            reference_time_s=float(ref_t[ti]) if ti < len(ref_t) else float(ti),
            actual_time_s=float(act_t[ti]) if ti < len(act_t) else float(ti),
            observation=dict(
                time_s=float(act_t[ti]) if ti < len(act_t) else float(ti),
                hands=hands_obs,
                contacts=[],
            ),
            command=dict(hands=copy.deepcopy(hands_obs)),
        ))
    return rows_out


def _write_json_atomic(path: Path, doc: Any) -> None:
    if path.parent.is_symlink() or path.is_symlink():
        raise PermissionError(f'Symlink forbidden for atomic write target: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    clean = unfreeze_for_json(doc)
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def _savez_atomic_no_symlink(path: Path, **arrays: Any) -> None:
    if path.parent.is_symlink() or path.is_symlink():
        raise PermissionError(f'Symlink forbidden for npz write target: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    with open(tmp, 'wb') as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _resolve_worker_arm_reachability_fn(
    scene: Any,
    *,
    ref_tracks: Mapping[str, Any] | None = None,
    model_meta: Mapping[str, Any] | None = None,
) -> Any:
    from ._arm_alignment import make_worker_arm_reachability_fn

    return make_worker_arm_reachability_fn(
        scene,
        ref_tracks=ref_tracks,
        model_meta=model_meta,
    )


def _call_worker_eval_fn(
    worker_eval_fn: Callable[..., dict[str, Any]],
    dense: Mapping[str, Any],
    *,
    window_s: tuple[float, float],
    scene: Any,
    stop_on_failure: bool,
    use_prefix_cache: bool = True,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {'window_s': window_s, 'scene': scene}
    try:
        sig = inspect.signature(worker_eval_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_varkw or 'stop_on_failure' in sig.parameters:
            kwargs['stop_on_failure'] = bool(stop_on_failure)
        if has_varkw or 'use_prefix_cache' in sig.parameters:
            kwargs['use_prefix_cache'] = bool(use_prefix_cache)
    except (TypeError, ValueError):
        pass
    return worker_eval_fn(dense, **kwargs)


# Per-worker read-only compiled Scene cache (always restored to exact start_state per rollout).
_WORKER_SCENE_CACHE: dict[Any, Any] = {}
_MAX_WORKER_SCENE_CACHE = 4


def _get_or_create_worker_scene(scene_factory: Callable[[], Any]) -> Any:
    key = getattr(scene_factory, 'cache_key', None)
    if key is None:
        return scene_factory()
    cached = _WORKER_SCENE_CACHE.get(key)
    if cached is not None:
        return cached
    scene = scene_factory()
    if len(_WORKER_SCENE_CACHE) >= _MAX_WORKER_SCENE_CACHE:
        oldest = next(iter(_WORKER_SCENE_CACHE))
        _WORKER_SCENE_CACHE.pop(oldest, None)
    _WORKER_SCENE_CACHE[key] = scene
    return scene


def _evaluate_single_candidate_impl(payload: dict[str, Any]) -> dict[str, Any]:
    worker_cpu0 = time.process_time()
    worker_timer = StageTimer(
        expected_stages=("scene_setup_s", "sim_and_contract_s", "telemetry_and_diag_s", "disk_persist_s"),
    )
    cid = str(payload['cid'])
    cand_dir = Path(payload['cand_dir'])
    cand_dir.mkdir(parents=True, exist_ok=True)
    dense = payload['dense']
    window_s = tuple(float(x) for x in payload['window_s'])
    tail_mode = str(payload['tail_mode'])
    start_step = int(payload.get('start_step', 0))
    stop_on_failure = bool(payload.get('stop_on_failure', True))
    ref_tracks = payload.get('ref_tracks')
    phase_contract = payload.get('phase_contract')
    lookup = payload.get('lookup')
    worker_eval_fn = payload.get('worker_eval_fn')
    materialize_features = bool(payload.get('materialize_features', True))
    use_prefix_cache = bool(payload.get('use_prefix_cache', True))

    _ctrl_raw_top = dense.get('actuator_target')
    planned_ctrl_steps = (
        int(np.asarray(_ctrl_raw_top).shape[0])
        if isinstance(_ctrl_raw_top, (np.ndarray, list, tuple)) and np.asarray(_ctrl_raw_top).ndim >= 1
        else 0
    )
    worker_cold_start = False
    with worker_timer.stage("scene_setup_s"):
        scene = payload.get('scene')
        if scene is None and payload.get('scene_factory') is not None:
            sf_key = getattr(payload['scene_factory'], 'cache_key', None)
            worker_cold_start = sf_key is None or sf_key not in _WORKER_SCENE_CACHE
            scene = _get_or_create_worker_scene(payload['scene_factory'])

    state_integration: np.ndarray | None = None
    state_ctrl: np.ndarray | None = None
    contract_sub_timing: Mapping[str, Any] | None = None
    prefix_reused_steps = 0

    with worker_timer.stage("sim_and_contract_s"):
        _scene_dt_chk: float | None = None
        _dt_candidates = (
            getattr(scene, 'dt', None) if scene is not None else None,
            getattr(getattr(getattr(scene, 'm', None), 'opt', None), 'timestep', None) if scene is not None else None,
            (payload.get('model_meta') or {}).get('dt_s') if isinstance(payload.get('model_meta'), Mapping) else None,
        )
        for _raw_sdt in _dt_candidates:
            if isinstance(_raw_sdt, (int, float)) and not isinstance(_raw_sdt, bool) and math.isfinite(float(_raw_sdt)) and float(_raw_sdt) > 0.0:
                _scene_dt_chk = float(_raw_sdt)
                break
        _clock_err, _clock_reason = validate_dense_clock_invariants(
            dense,
            planned_ctrl_steps=planned_ctrl_steps,
            dt_s=_scene_dt_chk,
            require_present=True,
        )

        if _clock_err is not None:
            _ref_raw_err = dense.get('reference_time_s')
            try:
                _ref_chk_err = np.asarray(_ref_raw_err, dtype=np.float64).reshape(-1) if _ref_raw_err is not None else np.zeros((0,), dtype=np.float64)
            except Exception:
                _ref_chk_err = np.zeros((0,), dtype=np.float64)
            trace_rows = []
            qualified = False
            horizon_complete = False
            max_valid_time_s = float(_ref_chk_err[0]) if _ref_chk_err.size > 0 and math.isfinite(float(_ref_chk_err[0])) else float(window_s[0])
            first_failure = dict(
                status='invalid_command',
                condition_id=_clock_err,
                reason=_clock_reason or f'Clock invariant violated ({_clock_err})',
                reference_time_s=round(max_valid_time_s, 6),
            )
            checkpoints_list = []
            best_checkpoint_id = None
            metrics_extra = {'status': 'failed'}
            features_arrs = {}
        elif worker_eval_fn is not None:
            raw_res = _call_worker_eval_fn(
                worker_eval_fn,
                dense,
                window_s=window_s,
                scene=scene,
                stop_on_failure=stop_on_failure,
                use_prefix_cache=use_prefix_cache,
            )
            trace_rows = list(raw_res.get('trace_rows') or raw_res.get('trace') or ())
            qualified = bool(raw_res.get('qualified', True))
            horizon_complete = bool(raw_res.get('horizon_complete', len(trace_rows) > 0))
            max_valid_time_s = float(raw_res.get('max_valid_time_s', window_s[1]))
            raw_ff = raw_res.get('first_failure')
            resolved_ff = dict(resolve_failure_info(raw_ff))
            if isinstance(raw_ff, Mapping):
                for extra_k in ('actual', 'threshold', 'reason', 'step_index', 'entity', 'local_step', 'native_step'):
                    if extra_k in raw_ff and (extra_k not in resolved_ff or resolved_ff[extra_k] is None):
                        resolved_ff[extra_k] = raw_ff[extra_k]
            first_failure = resolved_ff
            checkpoints_list = [dict(c) for c in (raw_res.get('checkpoints') or ()) if isinstance(c, Mapping)]
            best_checkpoint_id = str(raw_res['best_checkpoint_id']) if raw_res.get('best_checkpoint_id') else None
            metrics_extra = dict(raw_res.get('metrics') or {})
            features_arrs = dict(raw_res.get('features') or {})
            if isinstance(raw_res.get('state_integration'), np.ndarray):
                state_integration = raw_res['state_integration']
            if isinstance(raw_res.get('state_ctrl'), np.ndarray):
                state_ctrl = raw_res['state_ctrl']
            if isinstance(raw_res.get('stage_timing'), Mapping):
                contract_sub_timing = dict(raw_res['stage_timing'])
                c_meta = contract_sub_timing.get('meta')
                if isinstance(c_meta, Mapping) and bool(c_meta.get('scene_created_in_call', False)):
                    worker_cold_start = True
            prefix_reused_steps = int(raw_res.get('prefix_cache_reused_steps') or 0)
        else:
            ref_t = np.asarray(dense.get('reference_time_s', ()), dtype=np.float64).reshape(-1)
            checkpoints_list = []
            best_checkpoint_id = None
            metrics_extra = {}
            features_arrs = {}
            state_sink: dict[str, Any] = {}
            try:
                trace_rows = _default_simulate_dense(
                    scene=scene,
                    dense=dense,
                    start_step=start_step,
                    start_state=payload.get('start_state'),
                    state_sink=state_sink if scene is not None else None,
                    use_prefix_cache=use_prefix_cache,
                )
                if isinstance(state_sink.get('state_integration'), np.ndarray) and len(state_sink['state_integration']) > 0:
                    state_integration = state_sink['state_integration']
                if isinstance(state_sink.get('state_ctrl'), np.ndarray) and len(state_sink['state_ctrl']) > 0:
                    state_ctrl = state_sink['state_ctrl']
                prefix_reused_steps = int(state_sink.get('prefix_cache_reused_steps') or 0)
                qualified = True
                horizon_complete = bool(len(trace_rows) > 0)
                max_valid_time_s = float(ref_t[-1]) if ref_t.size > 0 else float(window_s[1])
                first_failure = {'status': 'none'}
            except Exception as exc:
                trace_rows = []
                qualified = False
                horizon_complete = False
                max_valid_time_s = float(ref_t[0]) if ref_t.size > 0 else float(window_s[0])
                first_failure = dict(
                    status='invalid_command',
                    condition_id='actuator_bounds',
                    reason=f'{type(exc).__name__}: {exc}',
                    reference_time_s=round(max_valid_time_s, 6),
                )

    with worker_timer.stage("telemetry_and_diag_s"):
        if lookup is None and scene is not None:
            lookup = build_contact_lookup(scene)

        video_ref_tracks = None
        if scene is not None:
            try:
                from harness.pass1_loader import load_video_tracks_from_scene

                video_ref_tracks = load_video_tracks_from_scene(scene) or None
            except Exception:
                video_ref_tracks = None

        tel = compute_segment_telemetry(
            trace_rows,
            ref_tracks=ref_tracks,
            phase_contract=phase_contract,
            video_ref_tracks=video_ref_tracks,
            lookup=lookup,
        )
        step_series = build_candidate_step_series(
            trace_rows,
            ref_tracks=ref_tracks,
            phase_contract=phase_contract,
            lookup=lookup,
            start_step=start_step,
            state_integration=state_integration,
            state_ctrl=state_ctrl,
        )

        eff_model = getattr(scene, 'm', None) if scene is not None else None
        eff_model_meta = payload.get('model_meta')
        if eff_model is not None and eff_model_meta is None:
            try:
                from core.sim.model_meta import extract_model_meta
                eff_model_meta = extract_model_meta(eff_model, binding=getattr(scene, 'b', None))
            except Exception:
                eff_model_meta = None

        diag = build_eval_diagnostics(
            first_failure=first_failure,
            trace_rows=trace_rows,
            step_series=step_series,
            telemetry=tel,
            model=eff_model,
            model_meta=eff_model_meta,
            ref_tracks=ref_tracks,
            arm_reachability_fn=_resolve_worker_arm_reachability_fn(
                scene,
                ref_tracks=ref_tracks,
                model_meta=eff_model_meta,
            ),
        )

    compiled_digest = str(payload.get('compiled_digest') or _dense_digest(dense, window_s, tail_mode))
    with worker_timer.stage("disk_persist_s"):
        save_step_series_npz(step_series, cand_dir)
        ctrl_arrs = {k: np.asarray(v) for k, v in dense.items() if isinstance(v, np.ndarray)}
        _savez_atomic_no_symlink(cand_dir / 'CONTROLS.npz', **ctrl_arrs)
        if features_arrs and materialize_features:
            np_feats = {k: np.asarray(v) for k, v in features_arrs.items() if isinstance(v, np.ndarray)}
            if np_feats:
                _savez_atomic_no_symlink(cand_dir / 'FEATURES.npz', **np_feats)

        _write_json_atomic(
            cand_dir / 'COMMAND.json',
            dict(
                schema='trajectory.command_plan.v2',
                compiled_digest=compiled_digest,
                window_s=list(window_s),
                tail_mode=tail_mode,
            ),
        )

    drift_by_hand = tel.get('wrist_drift_vs_pass1') or {}
    wpos_vals = [v['wrist_pos_drift_mm'] for v in drift_by_hand.values() if isinstance(v.get('wrist_pos_drift_mm'), (int, float))]
    wrot_vals = [v['wrist_rot_drift_deg'] for v in drift_by_hand.values() if isinstance(v.get('wrist_rot_drift_deg'), (int, float))]
    jnt_vals = [v['joint_drift_deg'] for v in drift_by_hand.values() if isinstance(v.get('joint_drift_deg'), (int, float))]

    ct = tel.get('contact_telemetry') or {}
    fcr = ct.get('global_region_ratios') or UNMEASURED
    n_native_steps = int(tel.get('n_steps', len(trace_rows)))
    metrics_doc = dict(metrics_extra)
    if bool(metrics_doc.get('early_stopped', False)):
        metrics_doc['status'] = 'failed'
    else:
        metrics_doc.setdefault('status', 'predicted')
    metrics_doc['n_steps'] = len(trace_rows)
    metrics_doc['native_steps'] = n_native_steps
    metrics_doc['max_self_pen_mm'] = tel.get('max_self_pen_mm', 0.0)
    metrics_doc['max_obj_table_pen_mm'] = tel.get('max_obj_table_pen_mm', 0.0)
    metrics_doc['wrist_max_force_n'] = tel.get('wrist_max_force_n', UNMEASURED)
    metrics_doc['wrist_max_torque_nm'] = tel.get('wrist_max_torque_nm', UNMEASURED)
    metrics_doc['palm_table_max_force_n'] = tel.get('palm_table_max_force_n', 0.0)
    metrics_doc['diagnostics'] = diag
    tel['diagnostics'] = diag

    scalar_row = dict(
        cid=cid,
        batch_ref=str(payload['batch_ref']),
        backend='native',
        row_index=int(payload['row_index']),
        requested_indices=list(payload['requested_indices']),
        clamped_indices=list(payload.get('clamped_indices') or ()),
        qualified=qualified,
        horizon_complete=horizon_complete,
        native_steps=n_native_steps,
        max_valid_time_s=round(max_valid_time_s, 6),
        first_failure=first_failure,
        checkpoints=checkpoints_list,
        best_checkpoint_id=best_checkpoint_id,
        compiled_digest=compiled_digest,
        window_s=list(window_s),
        candidate_dir=str(cand_dir),
        materialized=materialize_features,
        wrist_pos_drift_mm=max(wpos_vals) if wpos_vals else UNMEASURED,
        wrist_rot_drift_deg=max(wrot_vals) if wrot_vals else UNMEASURED,
        joint_drift_deg=max(jnt_vals) if jnt_vals else UNMEASURED,
        drift_by_hand=drift_by_hand,
        finger_contact_ratios=fcr if isinstance(fcr, Mapping) and fcr else UNMEASURED,
        max_self_pen_mm=tel.get('max_self_pen_mm', 0.0),
        max_obj_table_pen_mm=tel.get('max_obj_table_pen_mm', 0.0),
        wrist_max_force_n=tel.get('wrist_max_force_n', UNMEASURED),
        wrist_max_torque_nm=tel.get('wrist_max_torque_nm', UNMEASURED),
        palm_table_max_force_n=tel.get('palm_table_max_force_n', 0.0),
        smoothness=tel.get('smoothness') or {},
        contact_telemetry=ct,
        slice_telemetry=tel,
        metrics=metrics_doc,
        diagnostics=diag,
        known={'diagnostics': diag},
        command_plan_ref={'path': str(cand_dir / 'COMMAND.json'), 'sha256': compiled_digest},
    )

    model_digest = str(payload.get('model_digest') or '')
    if not model_digest and scene is not None and getattr(scene, 'm', None) is not None:
        model_digest = model_physics_fingerprint(scene.m)
    comp_meta = dict(
        cid=cid,
        batch_ref=str(payload['batch_ref']),
        compiled_digest=compiled_digest,
        window_s=list(window_s),
        qualified=qualified,
        horizon_complete=horizon_complete,
        first_failure=first_failure,
        max_valid_time_s=round(max_valid_time_s, 6),
        model_digest=model_digest,
        source_video_family_id=payload.get('source_video_family_id'),
    )
    extra_spec = payload.get('on_worker_trace_compress_spec')
    specs_list = list(payload.get('compressor_specs') or ())
    if extra_spec is not None:
        specs_list.append(tuple(extra_spec))
    with worker_timer.stage("telemetry_and_diag_s"):
        compressed_out = _run_worker_trace_compressors(
            trace_rows,
            comp_meta,
            payload.get('on_worker_trace_compress'),
            specs=specs_list,
        )
    if compressed_out:
        scalar_row['compressed_trace_records'] = len(compressed_out)
        scalar_row['compressed_trace_outputs'] = compressed_out

    executed_ctrl_steps = max(0, n_native_steps - 1) if n_native_steps > 0 else 0
    worker_timer.set_cpu("worker_cpu_s", max(0.0, time.process_time() - worker_cpu0))
    if contract_sub_timing is not None:
        worker_timer.set_child("contract_eval", contract_sub_timing)
    worker_timer.set_meta(
        cid=cid,
        cold_start=bool(worker_cold_start),
        planned_control_steps=int(planned_ctrl_steps),
        executed_control_steps=int(executed_ctrl_steps),
        early_stopped=bool(metrics_doc.get('early_stopped', False)),
        prefix_cache_reused_steps=int(prefix_reused_steps),
    )
    scalar_row['worker_timing'] = worker_timer.finish()
    scalar_row = unfreeze_for_json(scalar_row)
    _write_json_atomic(cand_dir / 'OBSERVATION.json', {k: v for k, v in scalar_row.items() if k != 'compressed_trace_outputs'})
    return scalar_row


def _can_pickle_worker_payload(payload: Mapping[str, Any]) -> bool:
    import pickle

    probe = {k: v for k, v in payload.items() if k != 'scene'}
    if probe.get('scene_factory') is None and probe.get('worker_eval_fn') is None:
        return False
    try:
        pickle.dumps(probe)
        return True
    except Exception:
        return False


def eval_native_batch(
    candidates: Candidate | Sequence[Candidate] | Sequence[Mapping[str, Any]],
    *,
    batch_root: str | Path,
    window_s: tuple[float, float] = (0.0, 1.0),
    slice_to_window: bool = False,
    stop_on_failure: bool = True,
    tail_mode: str = 'pass1_ref',
    scene: Any = None,
    scene_factory: Callable[[], Any] | None = None,
    worker_eval_fn: Callable[..., dict[str, Any]] | None = None,
    ref_tracks: Mapping[str, Any] | None = None,
    phase_contract: Mapping[str, Any] | None = None,
    lookup: Mapping[str, Any] | None = None,
    model_meta: Mapping[str, Any] | None = None,
    start_step: int = 0,
    start_state: np.ndarray | None = None,
    max_workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
    batch_ref: str | None = None,
    ids: Sequence[str] | None = None,
    label: str | None = None,
    top_k_materialize: int | None = None,
    model_digest: str | None = None,
    source_video_family_id: str | None = None,
    on_worker_trace_compress: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], Any] | None = None,
    on_worker_trace_compress_spec: tuple[str, str, Mapping[str, Any] | None] | None = None,
    on_worker_trace_results: Callable[[Sequence[Any], Mapping[str, Any]], Any] | None = None,
    as_candidate_hook: Callable[..., Any] | None = None,
    use_prefix_cache: bool = True,
) -> BatchResult:
    """Evaluate 1..N candidates with deduplication, ``ProcessPoolExecutor``, and ``STEP_SERIES.npz``."""
    raw_list = [candidates] if isinstance(candidates, (Candidate, Mapping)) else list(candidates)
    if not raw_list:
        raise ValueError('eval_native_batch requires at least one candidate')

    custom_ids: list[str] | None = None
    if ids is not None:
        custom_ids = [_validate_single_path_segment('cid', x) for x in ids]
        if len(custom_ids) != len(raw_list):
            raise ValueError(f'ids length {len(custom_ids)} does not match candidates length {len(raw_list)}')

    t_start = time.perf_counter()
    batch_timer = StageTimer(
        expected_stages=("prep_and_dedup_s", "dispatch_and_sim_s", "assemble_and_persist_s"),
    )
    bref = _validate_single_path_segment('batch_ref', batch_ref or f'batch_{int(time.time() * 1000)}_{os.getpid()}')
    raw_root = Path(batch_root)
    batch_dir = _assert_no_symlink_under(raw_root, (bref,))
    cands_dir = _assert_no_symlink_under(raw_root, (bref, 'candidates'))
    cands_dir.mkdir(parents=True, exist_ok=True)

    with batch_timer.stage("prep_and_dedup_s"):
        cand_objs = [_coerce_candidate(c, window_s=window_s, tail_mode=tail_mode) for c in raw_list]
        with _COMPRESSOR_LOCK:
            active_specs = list(_WORKER_TRACE_COMPRESSOR_SPECS)
            result_handlers = list(_WORKER_TRACE_RESULT_HANDLERS)
        if on_worker_trace_results is not None:
            result_handlers.append(on_worker_trace_results)
        eff_model_digest = str(model_digest or '')
        if not eff_model_digest and scene is not None and getattr(scene, 'm', None) is not None:
            eff_model_digest = model_physics_fingerprint(scene.m)
        unique_payloads: list[dict[str, Any]] = []
        digest_to_row: dict[str, int] = {}
        seen_cids: set[str] = set()
        req_to_row = np.zeros((len(cand_objs),), dtype=np.int32)
        req_indices_by_row: list[list[int]] = []

        for req_idx, cand in enumerate(cand_objs):
            eff_cand_win = tuple(float(x) for x in window_s) if slice_to_window else cand.window_s
            dense_raw = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in cand.dense_commands.items()}
            if slice_to_window:
                dense_raw = _slice_dense_to_window(dense_raw, eff_cand_win)
            dense = apply_tail_policy(
                dense_raw,
                eff_cand_win,
                cand.tail_mode,
            )
            cdig = _dense_digest(dense, eff_cand_win, cand.tail_mode)
            if cdig in digest_to_row:
                r_idx = digest_to_row[cdig]
                req_to_row[req_idx] = r_idx
                req_indices_by_row[r_idx].append(req_idx)
            else:
                r_idx = len(unique_payloads)
                digest_to_row[cdig] = r_idx
                req_to_row[req_idx] = r_idx
                req_indices_by_row.append([req_idx])
                cid = custom_ids[req_idx] if custom_ids is not None else f'cand_{r_idx:03d}_{cdig[:8]}'
                if cid in seen_cids:
                    raise ValueError(f'Duplicate candidate id {cid!r} for distinct candidates in eval_native_batch')
                seen_cids.add(cid)
                cand_dir_resolved = _assert_no_symlink_under(raw_root, (bref, 'candidates', cid))
                mat_flag = True if top_k_materialize is None else (r_idx < max(0, int(top_k_materialize)))
                clip_rep = cand.provenance.get('clip_report') if isinstance(cand.provenance, Mapping) else None
                n_clamped = int(clip_rep.get('clipped_elements', 0)) if isinstance(clip_rep, Mapping) else 0
                unique_payloads.append(dict(
                    cid=cid,
                    batch_ref=bref,
                    row_index=r_idx,
                    dense=dense,
                    window_s=eff_cand_win,
                    tail_mode=cand.tail_mode,
                    compiled_digest=cdig,
                    clamped_count=n_clamped,
                    cand_dir=str(cand_dir_resolved),
                    start_step=int(start_step),
                    start_state=np.array(start_state, copy=True) if start_state is not None else None,
                    stop_on_failure=bool(stop_on_failure),
                    ref_tracks=ref_tracks,
                    phase_contract=phase_contract,
                    lookup=lookup,
                    model_meta=unfreeze_for_json(model_meta) if isinstance(model_meta, Mapping) else None,
                    scene=scene if scene_factory is None else None,
                    scene_factory=scene_factory,
                    worker_eval_fn=worker_eval_fn,
                    model_digest=eff_model_digest,
                    source_video_family_id=source_video_family_id,
                    on_worker_trace_compress=on_worker_trace_compress,
                    on_worker_trace_compress_spec=on_worker_trace_compress_spec,
                    compressor_specs=active_specs,
                    materialize_features=mat_flag,
                    use_prefix_cache=bool(use_prefix_cache),
                ))

        for r_idx, p in enumerate(unique_payloads):
            p['requested_indices'] = req_indices_by_row[r_idx]

    n_workers = max(1, int(max_workers))
    parallel_mode = 'inline'
    with batch_timer.stage("dispatch_and_sim_s"):
        if n_workers > 1 and len(unique_payloads) >= 2 and _can_pickle_worker_payload(unique_payloads[0]):
            spawn_payloads = [{k: v for k, v in p.items() if k != 'scene'} for p in unique_payloads]
            if executor is not None:
                parallel_mode = 'persistent_pool'
                row_docs = list(executor.map(_evaluate_single_candidate_impl, spawn_payloads))
            else:
                parallel_mode = 'process_pool'
                ctx_mp = mp.get_context('spawn')
                with ProcessPoolExecutor(max_workers=min(n_workers, len(spawn_payloads)), mp_context=ctx_mp) as pool:
                    row_docs = list(pool.map(_evaluate_single_candidate_impl, spawn_payloads))
        else:
            row_docs = [_evaluate_single_candidate_impl(p) for p in unique_payloads]

    with batch_timer.stage("assemble_and_persist_s"):
        clamped_counts = np.asarray([int(p.get('clamped_count', 0)) for p in unique_payloads], dtype=np.int32)
        rows_out: list[RolloutResult] = []
        scalar_index: dict[str, dict[str, Any]] = {}

        for r_doc, up in zip(row_docs, unique_payloads):
            cid = str(r_doc['cid'])
            c_outs = r_doc.get('compressed_trace_outputs')
            if c_outs and result_handlers:
                res_meta = dict(
                    cid=cid,
                    batch_ref=bref,
                    compiled_digest=r_doc.get('compiled_digest'),
                    window_s=r_doc.get('window_s'),
                    qualified=bool(r_doc.get('qualified')),
                    horizon_complete=bool(r_doc.get('horizon_complete')),
                    first_failure=r_doc.get('first_failure'),
                    max_valid_time_s=r_doc.get('max_valid_time_s'),
                    model_digest=eff_model_digest,
                    source_video_family_id=source_video_family_id,
                )
                for rh in result_handlers:
                    rh(c_outs, res_meta)
            r_metrics = r_doc.get('metrics') or {}
            scalar_index[cid] = dict(
                cid=cid,
                row_index=int(r_doc['row_index']),
                qualified=bool(r_doc['qualified']),
                horizon_complete=bool(r_doc['horizon_complete']),
                early_stopped=bool(r_metrics.get('early_stopped', False)),
                first_deviation_local_step=r_metrics.get('first_deviation_local_step'),
                stopped_step=r_metrics.get('stopped_step'),
                metrics_status=r_metrics.get('status'),
                native_steps=int(r_doc.get('native_steps', 0)),
                max_valid_time_s=float(r_doc['max_valid_time_s']),
                compiled_digest=r_doc['compiled_digest'],
                candidate_dir=r_doc['candidate_dir'],
                materialized=bool(r_doc.get('materialized', True)),
                gc_evicted=False,
                first_failure=r_doc['first_failure'],
                checkpoints=r_doc.get('checkpoints') or [],
                best_checkpoint_id=r_doc.get('best_checkpoint_id'),
                max_self_pen_mm=r_doc.get('max_self_pen_mm', UNMEASURED),
                max_obj_table_pen_mm=r_doc.get('max_obj_table_pen_mm', UNMEASURED),
                wrist_max_force_n=r_doc.get('wrist_max_force_n', UNMEASURED),
                wrist_max_torque_nm=r_doc.get('wrist_max_torque_nm', UNMEASURED),
                palm_table_max_force_n=r_doc.get('palm_table_max_force_n', UNMEASURED),
                diagnostics=r_doc.get('diagnostics'),
            )
            rows_out.append(RolloutResult(
                cid=cid,
                batch_ref=bref,
                backend='native',
                row_index=int(r_doc['row_index']),
                requested_indices=tuple(r_doc['requested_indices']),
                qualified=bool(r_doc['qualified']),
                horizon_complete=bool(r_doc['horizon_complete']),
                native_steps=int(r_doc.get('native_steps', 0)),
                max_valid_time_s=float(r_doc['max_valid_time_s']),
                first_failure=r_doc['first_failure'],
                checkpoints=r_doc.get('checkpoints') or (),
                best_checkpoint_id=r_doc.get('best_checkpoint_id'),
                features={},
                known=r_doc.get('known') or ({'diagnostics': r_doc['diagnostics']} if r_doc.get('diagnostics') else {}),
                metrics=r_doc['metrics'],
                max_self_pen_mm=r_doc.get('max_self_pen_mm', UNMEASURED),
                max_obj_table_pen_mm=r_doc.get('max_obj_table_pen_mm', UNMEASURED),
                wrist_max_force_n=r_doc.get('wrist_max_force_n', UNMEASURED),
                wrist_max_torque_nm=r_doc.get('wrist_max_torque_nm', UNMEASURED),
                palm_table_max_force_n=r_doc.get('palm_table_max_force_n', UNMEASURED),
                wrist_pos_drift_mm=r_doc.get('wrist_pos_drift_mm', UNMEASURED),
                wrist_rot_drift_deg=r_doc.get('wrist_rot_drift_deg', UNMEASURED),
                joint_drift_deg=r_doc.get('joint_drift_deg', UNMEASURED),
                drift_by_hand=r_doc.get('drift_by_hand'),
                finger_contact_ratios=r_doc.get('finger_contact_ratios', UNMEASURED),
                window_s=r_doc['window_s'],
                compiled_digest=r_doc['compiled_digest'],
                command_plan_ref=r_doc.get('command_plan_ref'),
                dense_commands=up['dense'] if bool(r_doc.get('materialized', True)) else None,
                materialized=bool(r_doc.get('materialized', True)),
                smoothness=r_doc.get('smoothness'),
                contact_telemetry=r_doc.get('contact_telemetry'),
                slice_telemetry=r_doc.get('slice_telemetry'),
                as_candidate_hook=as_candidate_hook,
            ))

        from ._results import _rank_rollout_key

        best_row = min(rows_out, key=_rank_rollout_key) if rows_out else None
        batch_diag = {
            'schema': 'trajectory.eval_diagnostics.v1',
            'n_unique': len(rows_out),
            'qualified_count': sum(1 for r in rows_out if r.qualified),
            'best_cid': best_row.cid if best_row is not None else None,
            'best': unfreeze_for_json((best_row.metrics or {}).get('diagnostics')) if best_row is not None else None,
            'by_cid': {r.cid: unfreeze_for_json((r.metrics or {}).get('diagnostics')) for r in rows_out},
        }
        _write_json_atomic(
            batch_dir / 'ROWS.json',
            [{k: v for k, v in r.items() if k != 'compressed_trace_outputs'} for r in row_docs],
        )

    worker_timings: list[dict[str, Any]] = []
    worker_cpu_vals: list[float] = []
    worker_cpu_complete = True
    planned_steps_total = 0
    executed_steps_total = 0
    early_stopped_count = 0
    any_worker_cold = False
    prefix_reused_total = 0
    for r_doc in row_docs:
        wt = r_doc.get('worker_timing') if isinstance(r_doc.get('worker_timing'), Mapping) else None
        if wt is not None:
            worker_timings.append(dict(wt))
            w_cpu = (wt.get('cpu') or {}).get('worker_cpu_s') if isinstance(wt.get('cpu'), Mapping) else None
            if isinstance(w_cpu, (int, float)) and not isinstance(w_cpu, bool):
                worker_cpu_vals.append(float(w_cpu))
            else:
                worker_cpu_complete = False
            w_meta = wt.get('meta') if isinstance(wt.get('meta'), Mapping) else {}
            planned_steps_total += int(w_meta.get('planned_control_steps') or 0)
            executed_steps_total += int(w_meta.get('executed_control_steps') or 0)
            if bool(w_meta.get('early_stopped', False)):
                early_stopped_count += 1
            if bool(w_meta.get('cold_start', False)):
                any_worker_cold = True
            prefix_reused_total += int(w_meta.get('prefix_cache_reused_steps') or 0)
        else:
            worker_cpu_complete = False
            n_st = int(r_doc.get('native_steps', 0) or 0)
            executed_steps_total += max(0, n_st - 1) if n_st > 0 else 0
            if bool((r_doc.get('metrics') or {}).get('early_stopped', False)):
                early_stopped_count += 1

    batch_timer.set_cpu(
        "worker_cpu_sum_s",
        sum(worker_cpu_vals) if (worker_cpu_complete and worker_timings) else None,
    )
    batch_timer.set_child("workers", worker_timings)
    batch_timer.set_meta(
        call_type="eval_native_batch",
        batch_ref=bref,
        window_s=[float(window_s[0]), float(window_s[1])],
        parallel_mode=parallel_mode,
        max_workers=n_workers,
        cold_start=bool(any_worker_cold),
        counts={
            "n_requested": len(cand_objs),
            "n_unique": len(rows_out),
            "n_dedup_skipped": max(0, len(cand_objs) - len(rows_out)),
            "planned_steps": int(planned_steps_total),
            "executed_steps": int(executed_steps_total),
            "integrated_steps": max(0, int(executed_steps_total) - int(prefix_reused_total)),
            "early_stopped_count": int(early_stopped_count),
            "prefix_cache_reused_steps": int(prefix_reused_total),
            "render_calls": 0,
        },
    )
    eval_wall_total = time.perf_counter() - t_start
    stage_timing_doc = batch_timer.finish(total_wall_s=eval_wall_total)

    handle_doc = dict(
        schema='trajectory.batch_handle.v1',
        batch_ref=bref,
        label=label,
        backend='native',
        control_window_s=[float(window_s[0]), float(window_s[1])],
        tail_mode=tail_mode,
        n_requested=len(cand_objs),
        n_unique=len(rows_out),
        requested_to_row=req_to_row.tolist(),
        clamped_counts=clamped_counts.tolist(),
        ids=[r.cid for r in rows_out],
        scalar_index=scalar_index,
        diagnostics=batch_diag,
        parallel_mode=parallel_mode,
        eval_wall_s=round(eval_wall_total, 4),
        stage_timing=stage_timing_doc,
    )
    _write_json_atomic(batch_dir / 'BATCH_HANDLE.json', handle_doc)

    return BatchResult(
        batch_ref=bref,
        backend='native',
        n_requested=len(cand_objs),
        requested_to_row=req_to_row,
        clamped_counts=clamped_counts,
        rows=rows_out,
        features={},
        known={'diagnostics': batch_diag},
        field_meta={},
        effective_params=dict(
            parallel_mode=parallel_mode,
            max_workers=n_workers,
            label=label,
            top_k_materialize=top_k_materialize,
            stop_on_failure=bool(stop_on_failure),
            diagnostics=batch_diag,
            stage_timing=stage_timing_doc,
        ),
        control_window_s=window_s,
        tail_mode=tail_mode,
    )


# ---------------------------------------------------------------------------
# Fast scalar-index load_batch(load_features=False) + GC validation & disk recovery
# ---------------------------------------------------------------------------

def _validate_single_path_segment(name: str, value: Any) -> str:
    """Validate that ``value`` is a single safe relative path component (no '/', '\\\\', '..', NUL, or absolute root)."""
    s = str(value or '')
    if not s or s in ('.', '..') or '/' in s or '\\' in s or '\x00' in s or Path(s).is_absolute():
        raise PermissionError(f'Unsafe {name!r} path segment rejected: {value!r}')
    return s


def _assert_no_symlink_under(root: Path, rel_parts: Sequence[str]) -> Path:
    """Walk ``root / rel_parts`` strictly rejecting any symlink or escape outside ``root.resolve()``."""
    if root.is_symlink():
        raise PermissionError(f'Symlink forbidden for batch_root: {root}')
    root_res = root.resolve()
    cur = root
    for part in rel_parts:
        seg = _validate_single_path_segment('path_part', part)
        cur = cur / seg
        if cur.is_symlink():
            raise PermissionError(f'Symlink forbidden inside batch tree: {cur}')
    cur_res = cur.resolve()
    try:
        cur_res.relative_to(root_res)
    except ValueError as exc:
        raise PermissionError(f'Path escape rejected: {cur_res} is outside {root_res}') from exc
    return cur_res


def resolve_batch_dir_strict(
    batch_ref_or_path: str | Path,
    *,
    batch_root: str | Path | None = None,
    allow_external_path: bool = False,
) -> Path:
    """Resolve a batch directory with strict ``batch_root`` containment unless explicitly allowed."""
    if batch_root is not None and not allow_external_path:
        bref = _validate_single_path_segment('batch_ref', str(batch_ref_or_path))
        return _assert_no_symlink_under(Path(batch_root), (bref,))
    p = Path(batch_ref_or_path)
    if p.is_symlink():
        raise PermissionError(f'Symlink forbidden for batch_dir: {p}')
    if (p / 'BATCH_HANDLE.json').is_file():
        return p.resolve()
    if batch_root is not None:
        bref = _validate_single_path_segment('batch_ref', str(batch_ref_or_path))
        return _assert_no_symlink_under(Path(batch_root), (bref,))
    return p.resolve()


def resolve_candidate_dir_strict(
    batch_root: str | Path | None,
    batch_ref: str | Path,
    cid: str,
    *,
    require_registered: bool = True,
) -> Path:
    """Strictly confine ``(batch_ref, cid)`` inside ``batch_root``, forbidding symlinks & unregistered forged rows."""
    if batch_root is None:
        raise PermissionError('batch_root is required for strict candidate resolution')
    bdir = resolve_batch_dir_strict(batch_ref, batch_root=batch_root, allow_external_path=False)
    cid_s = _validate_single_path_segment('cid', cid)
    cdir = _assert_no_symlink_under(bdir, ('candidates', cid_s))
    if require_registered:
        handle_path = bdir / 'BATCH_HANDLE.json'
        if handle_path.is_symlink() or not handle_path.is_file():
            raise PermissionError(f'Batch {str(batch_ref)!r} has no authoritative BATCH_HANDLE.json under batch_root')
        handle_doc = json.loads(handle_path.read_text(encoding='utf-8'))
        scalar_idx = handle_doc.get('scalar_index') or {}
        ids_list = handle_doc.get('ids') or ()
        if cid_s not in scalar_idx and cid_s not in ids_list:
            raise PermissionError(f'Candidate {cid_s!r} is not registered in batch {str(batch_ref)!r}')
    return cdir


def _resolve_batch_dir(batch_ref_or_path: str | Path, *, batch_root: str | Path | None = None) -> Path:
    return resolve_batch_dir_strict(batch_ref_or_path, batch_root=batch_root, allow_external_path=False)


def _assert_regular_file_not_symlink(path: Path, *, required: bool = False, label: str | None = None) -> bool:
    """Reject any symlink leaf with ``PermissionError``; return True iff regular non-symlink file exists."""
    if path.is_symlink():
        raise PermissionError(f'Symlink forbidden for {label or path.name}: {path}')
    if path.is_file():
        return True
    if required:
        raise FileNotFoundError(f'Required file missing or garbage-collected: {path}')
    return False


def validate_batch_materialized(batch_dir: Path, handle_doc: Mapping[str, Any], *, require_payloads: bool = False) -> None:
    """Pre-validate that batch & candidate artifacts have not been GC-evicted or symlinked."""
    if bool(handle_doc.get('gc_evicted', False)):
        raise FileNotFoundError(f"Batch {handle_doc.get('batch_ref')!r} has been garbage-collected (gc_evicted=True)")
    _assert_regular_file_not_symlink(batch_dir / 'ROWS.json', required=False, label='ROWS.json')
    scalar_idx = handle_doc.get('scalar_index') or {}
    for cid, meta in scalar_idx.items():
        if isinstance(meta, Mapping) and bool(meta.get('gc_evicted', False)):
            raise FileNotFoundError(f'Candidate {cid!r} in batch {handle_doc.get("batch_ref")!r} was garbage-collected')
        if isinstance(meta, Mapping):
            cid_s = _validate_single_path_segment('cid', str(cid))
            cdir = _assert_no_symlink_under(batch_dir, ('candidates', cid_s))
            for leaf_name in ('CONTROLS.npz', 'FEATURES.npz', 'OBSERVATION.json', 'STATES.npz'):
                _assert_regular_file_not_symlink(cdir / leaf_name, required=False, label=leaf_name)
            _assert_regular_file_not_symlink(cdir / 'STEP_SERIES.npz', required=bool(require_payloads), label='STEP_SERIES.npz')
            _assert_regular_file_not_symlink(cdir / 'STEP_SERIES_META.json', required=bool(require_payloads), label='STEP_SERIES_META.json')


def load_candidate_controls(
    batch_ref: str | Path,
    cid: str,
    *,
    batch_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load persisted ``CONTROLS.npz`` + ``OBSERVATION.json`` metadata directly from disk without recursion."""
    bdir = _resolve_batch_dir(batch_ref, batch_root=batch_root)
    cid_s = _validate_single_path_segment('cid', cid)
    handle_path = bdir / 'BATCH_HANDLE.json'
    _assert_regular_file_not_symlink(handle_path, required=True, label='BATCH_HANDLE.json')
    handle_doc = json.loads(handle_path.read_text(encoding='utf-8'))
    validate_batch_materialized(bdir, handle_doc, require_payloads=False)
    scalar_idx = handle_doc.get('scalar_index') or {}
    meta = scalar_idx.get(cid_s)
    if meta is None:
        raise KeyError(f'Unknown candidate cid {cid_s!r} in batch {handle_doc.get("batch_ref")!r}')
    if bool(meta.get('gc_evicted', False)):
        raise FileNotFoundError(f'Candidate {cid_s!r} was garbage-collected')
    cdir = _assert_no_symlink_under(bdir, ('candidates', cid_s))
    ctrl_path = cdir / 'CONTROLS.npz'
    _assert_regular_file_not_symlink(ctrl_path, required=True, label='CONTROLS.npz')
    with np.load(ctrl_path, allow_pickle=False) as z:
        dense = {k: np.array(z[k], copy=True) for k in z.files}
    obs_path = cdir / 'OBSERVATION.json'
    obs_doc = json.loads(obs_path.read_text(encoding='utf-8')) if _assert_regular_file_not_symlink(obs_path, required=False, label='OBSERVATION.json') else {}
    return dict(
        cid=cid_s,
        batch_ref=str(handle_doc.get('batch_ref', bdir.name)),
        candidate_dir=str(cdir),
        dense_commands=dense,
        window_s=tuple(obs_doc.get('window_s') or handle_doc.get('control_window_s') or (0.0, 0.0)),
        tail_mode=str(handle_doc.get('tail_mode', 'pass1_ref')),
        compiled_digest=str(meta.get('compiled_digest') or obs_doc.get('compiled_digest') or ''),
    )


def load_batch(
    batch_ref: str | Path,
    *,
    load_features: bool = False,
    batch_root: str | Path | None = None,
    as_candidate_hook: Callable[..., Any] | None = None,
) -> BatchResult:
    """Load persisted batch; ``load_features=False`` reads scalar_index/ROWS only (fast path)."""
    bdir = _resolve_batch_dir(batch_ref, batch_root=batch_root)
    handle_path = bdir / 'BATCH_HANDLE.json'
    _assert_regular_file_not_symlink(handle_path, required=True, label='BATCH_HANDLE.json')
    handle_doc = json.loads(handle_path.read_text(encoding='utf-8'))
    validate_batch_materialized(bdir, handle_doc, require_payloads=bool(load_features))

    rows_path = bdir / 'ROWS.json'
    row_docs = json.loads(rows_path.read_text(encoding='utf-8')) if _assert_regular_file_not_symlink(rows_path, required=False, label='ROWS.json') else []
    scalar_idx = handle_doc.get('scalar_index') or {}
    if not row_docs and scalar_idx:
        row_docs = [dict(scalar_idx[cid]) for cid in (handle_doc.get('ids') or sorted(scalar_idx.keys()))]

    rows_out: list[RolloutResult] = []
    bref_str = str(handle_doc.get('batch_ref', bdir.name))
    for r_doc in row_docs:
        cid = _validate_single_path_segment('cid', str(r_doc['cid']))
        cdir = _assert_no_symlink_under(bdir, ('candidates', cid))
        feats_loaded: dict[str, Any] = {}
        dense_loaded: dict[str, Any] | None = None
        if load_features:
            fpath = cdir / 'FEATURES.npz'
            if _assert_regular_file_not_symlink(fpath, required=False, label='FEATURES.npz'):
                with np.load(fpath, allow_pickle=False) as z:
                    feats_loaded = {k: np.array(z[k], copy=True) for k in z.files}
            cpath = cdir / 'CONTROLS.npz'
            if _assert_regular_file_not_symlink(cpath, required=False, label='CONTROLS.npz'):
                with np.load(cpath, allow_pickle=False) as z:
                    dense_loaded = {k: np.array(z[k], copy=True) for k in z.files}

        def _default_disk_as_candidate(row_obj: RolloutResult, tail: str | None = None, _bref=bref_str, _bdir=bdir, _root=batch_root):
            ref_arg = _bref if _root is not None else _bdir
            loaded = load_candidate_controls(ref_arg, row_obj.cid, batch_root=_root)
            return Candidate(
                base_cid=row_obj.cid,
                tail_mode=str(tail or loaded['tail_mode'] or 'pass1_ref'),
                window_s=tuple(loaded['window_s']),
                dense_commands=loaded['dense_commands'],
                provenance=dict(source='load_candidate_controls', batch_ref=loaded['batch_ref'], parent_cid=row_obj.cid),
            )

        rows_out.append(RolloutResult(
            cid=cid,
            batch_ref=str(handle_doc.get('batch_ref', bdir.name)),
            backend=str(handle_doc.get('backend', 'native')),
            row_index=int(r_doc.get('row_index', len(rows_out))),
            requested_indices=tuple(r_doc.get('requested_indices') or (len(rows_out),)),
            qualified=bool(r_doc.get('qualified', False)),
            horizon_complete=bool(r_doc.get('horizon_complete', False)),
            native_steps=int(r_doc.get('native_steps', 0)),
            max_valid_time_s=float(r_doc.get('max_valid_time_s', 0.0)),
            first_failure=r_doc.get('first_failure'),
            checkpoints=r_doc.get('checkpoints') or (),
            best_checkpoint_id=r_doc.get('best_checkpoint_id'),
            features=feats_loaded,
            known=r_doc.get('known') or ({'diagnostics': r_doc['diagnostics']} if r_doc.get('diagnostics') else {}),
            metrics=r_doc.get('metrics') or {},
            max_self_pen_mm=r_doc.get('max_self_pen_mm', UNMEASURED),
            max_obj_table_pen_mm=r_doc.get('max_obj_table_pen_mm', UNMEASURED),
            wrist_max_force_n=r_doc.get('wrist_max_force_n', UNMEASURED),
            wrist_max_torque_nm=r_doc.get('wrist_max_torque_nm', UNMEASURED),
            palm_table_max_force_n=r_doc.get('palm_table_max_force_n', UNMEASURED),
            wrist_pos_drift_mm=r_doc.get('wrist_pos_drift_mm', UNMEASURED),
            wrist_rot_drift_deg=r_doc.get('wrist_rot_drift_deg', UNMEASURED),
            joint_drift_deg=r_doc.get('joint_drift_deg', UNMEASURED),
            drift_by_hand=r_doc.get('drift_by_hand'),
            finger_contact_ratios=r_doc.get('finger_contact_ratios', UNMEASURED),
            window_s=r_doc.get('window_s') or handle_doc.get('control_window_s'),
            compiled_digest=r_doc.get('compiled_digest'),
            command_plan_ref=r_doc.get('command_plan_ref'),
            dense_commands=dense_loaded,
            materialized=bool(r_doc.get('materialized', True)),
            smoothness=r_doc.get('smoothness'),
            contact_telemetry=r_doc.get('contact_telemetry'),
            slice_telemetry=r_doc.get('slice_telemetry'),
            as_candidate_hook=as_candidate_hook or _default_disk_as_candidate,
        ))

    return BatchResult(
        batch_ref=str(handle_doc.get('batch_ref', bdir.name)),
        backend=str(handle_doc.get('backend', 'native')),
        n_requested=int(handle_doc.get('n_requested', len(rows_out))),
        requested_to_row=np.asarray(handle_doc.get('requested_to_row') or list(range(len(rows_out))), dtype=np.int32),
        clamped_counts=np.asarray(handle_doc.get('clamped_counts') or [0] * len(rows_out), dtype=np.int32),
        rows=rows_out,
        features={},
        known={'diagnostics': handle_doc['diagnostics']} if isinstance(handle_doc.get('diagnostics'), Mapping) else {},
        field_meta={},
        effective_params=dict(
            load_features=bool(load_features),
            scalar_index_only=not bool(load_features),
            diagnostics=handle_doc.get('diagnostics'),
        ),
        control_window_s=handle_doc.get('control_window_s'),
        tail_mode=handle_doc.get('tail_mode'),
    )


def admit_candidate(
    batch_ref: str | Path,
    cid: str,
    *,
    commit_steps: int | None = None,
    batch_root: str | Path | None = None,
    include_lookahead_tail: bool = False,
) -> dict[str, Any]:
    """Validate non-GC'd candidate artifacts and recompute strict ``[:commit_steps]`` telemetry."""
    bdir = _resolve_batch_dir(batch_ref, batch_root=batch_root)
    cid_s = _validate_single_path_segment('cid', cid)
    handle_path = bdir / 'BATCH_HANDLE.json'
    _assert_regular_file_not_symlink(handle_path, required=True, label='BATCH_HANDLE.json')
    handle_doc = json.loads(handle_path.read_text(encoding='utf-8'))
    validate_batch_materialized(bdir, handle_doc, require_payloads=True)
    scalar_idx = handle_doc.get('scalar_index') or {}
    if cid_s not in scalar_idx:
        raise KeyError(f'Unknown candidate cid {cid_s!r} in batch {handle_doc.get("batch_ref")!r}')
    meta = scalar_idx[cid_s]
    row_metrics: dict[str, Any] = {}
    if any(k not in meta for k in ('early_stopped', 'first_deviation_local_step', 'stopped_step', 'metrics_status')):
        rows_path = bdir / 'ROWS.json'
        if _assert_regular_file_not_symlink(rows_path, required=False, label='ROWS.json'):
            for r_item in json.loads(rows_path.read_text(encoding='utf-8')):
                if isinstance(r_item, Mapping) and str(r_item.get('cid')) == cid_s:
                    row_metrics = dict(r_item.get('metrics') or {})
                    break
    cdir = _assert_no_symlink_under(bdir, ('candidates', cid_s))
    step_series = load_step_series(cdir)
    tel = slice_step_series_and_compute_telemetry(step_series, commit_steps, include_lookahead_tail=include_lookahead_tail)
    early_stopped = bool(meta.get('early_stopped', row_metrics.get('early_stopped', False)))
    first_dev_local = meta.get('first_deviation_local_step', row_metrics.get('first_deviation_local_step'))
    stopped_step = meta.get('stopped_step', row_metrics.get('stopped_step'))
    metrics_status = meta.get('metrics_status', row_metrics.get('status'))
    if early_stopped and not metrics_status:
        metrics_status = 'failed'
    return dict(
        cid=cid_s,
        batch_ref=str(handle_doc.get('batch_ref', bdir.name)),
        compiled_digest=meta.get('compiled_digest'),
        qualified=bool(meta.get('qualified', False)),
        horizon_complete=bool(meta.get('horizon_complete', False)),
        early_stopped=early_stopped,
        first_failure=meta.get('first_failure'),
        first_deviation_local_step=first_dev_local,
        stopped_step=stopped_step,
        metrics_status=metrics_status,
        max_valid_time_s=meta.get('max_valid_time_s'),
        best_checkpoint_id=meta.get('best_checkpoint_id'),
        native_steps=int(tel.get('n_steps', 0)),
        max_self_pen_mm=tel.get('max_self_pen_mm', 0.0),
        max_obj_table_pen_mm=tel.get('max_obj_table_pen_mm', 0.0),
        wrist_max_force_n=tel.get('wrist_max_force_n', UNMEASURED),
        wrist_max_torque_nm=tel.get('wrist_max_torque_nm', UNMEASURED),
        palm_table_max_force_n=tel.get('palm_table_max_force_n', 0.0),
        telemetry=tel,
        candidate_dir=str(cdir),
    )


__all__ = [
    'admit_candidate',
    'clear_base_plan_cache',
    'eval_native_batch',
    'get_base_plan_cache_stats',
    'get_or_compile_base_prefix_plan',
    'load_batch',
    'load_candidate_controls',
    'make_base_plan_cache_key',
    'register_worker_trace_compressor',
    'register_worker_trace_compressor_spec',
    'register_worker_trace_result_handler',
    'resolve_batch_dir_strict',
    'resolve_candidate_dir_strict',
    'unregister_worker_trace_compressor',
    'unregister_worker_trace_compressor_spec',
    'unregister_worker_trace_result_handler',
    'validate_batch_materialized',
]
