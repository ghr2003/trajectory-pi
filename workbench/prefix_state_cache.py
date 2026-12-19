"""Lossless ``<f4``-normalized physics-state prefix cache (strictly separated from verdicts).

Design invariants (§3.2):
- Caches ONLY deterministic forward-physics states (``mjSTATE_INTEGRATION``, ``ctrl``,
  and raw step observations) — NEVER contract verdicts, qualified flags, or judge scores.
- Namespace key binds model physics fingerprint, scene identity, full 64-hex start
  state SHA-256, start step, exact dt, compiler/observer versions, entity/actuator
  orderings, and measurement pairs. Same-timestamp different-branch states NEVER match.
- Prefix match uses bitwise exact comparison on canonicalized ``<f4`` controls and
  ``<f8`` dual clocks. Any divergence at step ``d`` truncates reuse strictly to ``<= d``;
  matching tails after ``d`` NEVER reuse old future states.
- Callers MUST replay any stateful/history-dependent observers (e.g. ``step_check_fn``)
  and full contract evaluators over the complete trace; formal reset replay bypasses
  this cache completely.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import pickle
import threading
from typing import Any, Mapping, Sequence

import numpy as np

CACHE_IMPL_VERSION = "physics_prefix_state_cache.v1"
# Capacity bounds derived from empirical 1390-step rollout pickle measurement (~5.64 MB/entry):
# 16 entries ~= 90 MB < 128 MiB ceiling per worker process (exposed via PhysicsPrefixStateCache __init__).
DEFAULT_MAX_CACHE_ENTRIES = 16
DEFAULT_MAX_CACHE_BYTES = 128 * 1024 * 1024


def _serialize_trace_row(row: Mapping[str, Any]) -> bytes:
    return pickle.dumps(dict(row), protocol=pickle.HIGHEST_PROTOCOL)


def _deserialize_trace_row(blob: bytes, *, compiled_digest: str | None = None) -> dict[str, Any]:
    out = pickle.loads(blob)
    if compiled_digest is not None:
        ac = out.get("applied_command")
        if isinstance(ac, dict):
            ac["compiled_digest"] = compiled_digest
    return out


def build_prefix_namespace_key(
    *,
    model_physics_fingerprint: str,
    scene_identity: str,
    start_state_sha256: str,
    start_step: int,
    dt_s: float,
    compiler_version: str,
    observer_version: str,
    hand_order: Sequence[str],
    actuator_names: Sequence[str],
    joint_names: Sequence[str],
    measurement_pairs: Any = (),
) -> tuple[Any, ...]:
    mp_canon = json.dumps(measurement_pairs or [], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return (
        CACHE_IMPL_VERSION,
        str(compiler_version),
        str(observer_version),
        str(model_physics_fingerprint),
        str(scene_identity),
        str(start_state_sha256),
        int(start_step),
        float(dt_s).hex(),
        tuple(str(x) for x in hand_order),
        tuple(str(x) for x in actuator_names),
        tuple(str(x) for x in joint_names),
        mp_canon,
    )


def _entry_key_digest(
    ns_key: tuple[Any, ...],
    pos: np.ndarray,
    quat: np.ndarray,
    ctrl: np.ndarray,
    valid: np.ndarray,
    act_t: np.ndarray,
    ref_t: np.ndarray,
) -> str:
    h = hashlib.sha256()
    h.update(repr(ns_key).encode("utf-8"))
    for arr in (pos, quat, ctrl, valid, act_t, ref_t):
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.dtype.str.encode("ascii"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class _PrefixCacheEntry:
    ns_key: tuple[Any, ...]
    entry_id: str
    pos: np.ndarray          # (<f4, T, n_hands, 3)
    quat: np.ndarray         # (<f4, T, n_hands, 4)
    ctrl: np.ndarray         # (<f4, T, nu)
    valid: np.ndarray        # (|b1, T)
    act_t: np.ndarray        # (<f8, T+1)
    ref_t: np.ndarray        # (<f8, T+1)
    state_integration: np.ndarray  # (<f8, T+1, int_sz)
    state_ctrl: np.ndarray         # (<f8, T+1, nu)
    trace_row_blobs: tuple[bytes, ...]
    approx_bytes: int

    @property
    def n_cached_control_steps(self) -> int:
        return int(self.ctrl.shape[0])


def _longest_exact_prefix_steps(
    entry: _PrefixCacheEntry,
    *,
    pos: np.ndarray,
    quat: np.ndarray,
    ctrl: np.ndarray,
    valid: np.ndarray,
    act_t: np.ndarray,
    ref_t: np.ndarray,
) -> int:
    """Return length ``k`` of the longest bitwise-identical contiguous control prefix starting at step 0."""
    if (
        pos.ndim != entry.pos.ndim
        or quat.ndim != entry.quat.ndim
        or ctrl.ndim != entry.ctrl.ndim
        or pos.shape[1:] != entry.pos.shape[1:]
        or quat.shape[1:] != entry.quat.shape[1:]
        or ctrl.shape[1:] != entry.ctrl.shape[1:]
    ):
        return 0
    if act_t.size < 2 or ref_t.size < 2 or entry.act_t.size < 2 or entry.ref_t.size < 2:
        return 0
    # Start clocks at index 0 must match bit-for-bit
    if (
        int(act_t[0:1].view(np.uint64)[0]) != int(entry.act_t[0:1].view(np.uint64)[0])
        or int(ref_t[0:1].view(np.uint64)[0]) != int(entry.ref_t[0:1].view(np.uint64)[0])
    ):
        return 0

    max_k = min(
        int(ctrl.shape[0]),
        int(pos.shape[0]),
        int(quat.shape[0]),
        int(valid.shape[0]),
        int(act_t.size) - 1,
        int(ref_t.size) - 1,
        entry.n_cached_control_steps,
        int(entry.act_t.size) - 1,
        int(entry.ref_t.size) - 1,
    )
    if max_k <= 0:
        return 0

    p_eq = np.all(pos[:max_k].view(np.uint32) == entry.pos[:max_k].view(np.uint32), axis=tuple(range(1, pos.ndim)))
    q_eq = np.all(quat[:max_k].view(np.uint32) == entry.quat[:max_k].view(np.uint32), axis=tuple(range(1, quat.ndim)))
    u_eq = np.all(ctrl[:max_k].view(np.uint32) == entry.ctrl[:max_k].view(np.uint32), axis=tuple(range(1, ctrl.ndim)))
    v_eq = valid[:max_k] == entry.valid[:max_k]
    a_eq = act_t[1 : max_k + 1].view(np.uint64) == entry.act_t[1 : max_k + 1].view(np.uint64)
    r_eq = ref_t[1 : max_k + 1].view(np.uint64) == entry.ref_t[1 : max_k + 1].view(np.uint64)

    all_eq = p_eq & q_eq & u_eq & v_eq & a_eq & r_eq
    mismatches = np.flatnonzero(~all_eq)
    if mismatches.size == 0:
        return max_k
    return int(mismatches[0])


class PhysicsPrefixStateCache:
    """Thread-safe bounded LRU cache of exact deterministic MuJoCo physics prefixes."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_CACHE_ENTRIES,
        max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1024:
            raise ValueError(f"max_bytes must be an int >= 1024, got {max_bytes!r}")
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._total_bytes = 0
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _PrefixCacheEntry] = OrderedDict()
        self._stats: dict[str, int] = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "reused_steps_total": 0,
            "stores": 0,
            "evictions": 0,
        }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0
            for k in self._stats:
                self._stats[k] = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(
                self._stats,
                size=len(self._entries),
                max_entries=self._max_entries,
                total_bytes=self._total_bytes,
                max_bytes=self._max_bytes,
            )

    def lookup_longest_prefix(
        self,
        ns_key: tuple[Any, ...],
        *,
        pos: np.ndarray,
        quat: np.ndarray,
        ctrl: np.ndarray,
        valid: np.ndarray,
        act_t: np.ndarray,
        ref_t: np.ndarray,
        target_compiled_digest: str,
    ) -> dict[str, Any] | None:
        pos_c = np.ascontiguousarray(pos, dtype="<f4")
        quat_c = np.ascontiguousarray(quat, dtype="<f4")
        ctrl_c = np.ascontiguousarray(ctrl, dtype="<f4")
        valid_c = np.ascontiguousarray(valid, dtype="|b1")
        act_c = np.ascontiguousarray(act_t, dtype="<f8").reshape(-1)
        ref_c = np.ascontiguousarray(ref_t, dtype="<f8").reshape(-1)
        if not (
            np.all(np.isfinite(pos_c))
            and np.all(np.isfinite(quat_c))
            and np.all(np.isfinite(ctrl_c))
            and np.all(np.isfinite(act_c))
            and np.all(np.isfinite(ref_c))
        ):
            with self._lock:
                self._stats["lookups"] += 1
                self._stats["misses"] += 1
            return None

        best_entry: _PrefixCacheEntry | None = None
        best_k = 0
        with self._lock:
            self._stats["lookups"] += 1
            for entry in reversed(self._entries.values()):
                if entry.ns_key != ns_key:
                    continue
                k = _longest_exact_prefix_steps(
                    entry,
                    pos=pos_c,
                    quat=quat_c,
                    ctrl=ctrl_c,
                    valid=valid_c,
                    act_t=act_c,
                    ref_t=ref_c,
                )
                if k > best_k:
                    best_k = k
                    best_entry = entry
                    if best_k == int(ctrl_c.shape[0]):
                        break
            if best_entry is None or best_k < 1:
                self._stats["misses"] += 1
                return None
            self._entries.move_to_end(best_entry.entry_id)
            self._stats["hits"] += 1
            self._stats["reused_steps_total"] += best_k
            n_obs = best_k + 1
            blobs_slice = best_entry.trace_row_blobs[:n_obs]
            st_int = best_entry.state_integration[:n_obs].copy()
            st_ctrl = best_entry.state_ctrl[:n_obs].copy()

        cloned_rows = [
            _deserialize_trace_row(b, compiled_digest=(target_compiled_digest if idx >= 1 else None))
            for idx, b in enumerate(blobs_slice)
        ]
        return {
            "reused_control_steps": int(best_k),
            "trace_rows": cloned_rows,
            "state_integration": st_int,
            "state_ctrl": st_ctrl,
        }

    def adjust_reused_steps(self, unused_steps: int) -> None:
        """Subtract cached prefix steps not consumed when step_check_fn stops inside the cached prefix."""
        dec = max(0, int(unused_steps))
        if dec <= 0:
            return
        with self._lock:
            self._stats["reused_steps_total"] = max(0, self._stats["reused_steps_total"] - dec)

    def store_prefix(
        self,
        ns_key: tuple[Any, ...],
        *,
        pos: np.ndarray,
        quat: np.ndarray,
        ctrl: np.ndarray,
        valid: np.ndarray,
        act_t: np.ndarray,
        ref_t: np.ndarray,
        state_integration: np.ndarray,
        state_ctrl: np.ndarray,
        trace_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        n_obs = len(trace_rows)
        if n_obs < 2:
            return
        n_ctrl = n_obs - 1
        act_1d = np.ascontiguousarray(act_t, dtype="<f8").reshape(-1)
        ref_1d = np.ascontiguousarray(ref_t, dtype="<f8").reshape(-1)
        if (
            state_integration.shape[0] != n_obs
            or state_ctrl.shape[0] != n_obs
            or ctrl.shape[0] < n_ctrl
            or pos.shape[0] < n_ctrl
            or quat.shape[0] < n_ctrl
            or valid.shape[0] < n_ctrl
            or act_1d.size < n_obs
            or ref_1d.size < n_obs
        ):
            return

        pos_s = np.ascontiguousarray(pos[:n_ctrl], dtype="<f4").copy()
        quat_s = np.ascontiguousarray(quat[:n_ctrl], dtype="<f4").copy()
        ctrl_s = np.ascontiguousarray(ctrl[:n_ctrl], dtype="<f4").copy()
        valid_s = np.ascontiguousarray(valid[:n_ctrl], dtype="|b1").copy()
        act_s = act_1d[:n_obs].copy()
        ref_s = ref_1d[:n_obs].copy()
        st_int_s = np.ascontiguousarray(state_integration[:n_obs], dtype="<f8").copy()
        st_ctrl_s = np.ascontiguousarray(state_ctrl[:n_obs], dtype="<f8").copy()
        if not all(np.all(np.isfinite(a)) for a in (pos_s, quat_s, ctrl_s, act_s, ref_s, st_int_s, st_ctrl_s)):
            return
        for arr in (pos_s, quat_s, ctrl_s, valid_s, act_s, ref_s, st_int_s, st_ctrl_s):
            arr.flags.writeable = False

        eid = _entry_key_digest(ns_key, pos_s, quat_s, ctrl_s, valid_s, act_s, ref_s)
        stored_blobs = tuple(_serialize_trace_row(r) for r in trace_rows)
        approx_b = (
            sum(len(b) for b in stored_blobs)
            + sum(arr.nbytes for arr in (pos_s, quat_s, ctrl_s, valid_s, act_s, ref_s, st_int_s, st_ctrl_s))
        )
        if approx_b > self._max_bytes:
            return
        entry = _PrefixCacheEntry(
            ns_key=ns_key,
            entry_id=eid,
            pos=pos_s,
            quat=quat_s,
            ctrl=ctrl_s,
            valid=valid_s,
            act_t=act_s,
            ref_t=ref_s,
            state_integration=st_int_s,
            state_ctrl=st_ctrl_s,
            trace_row_blobs=stored_blobs,
            approx_bytes=approx_b,
        )
        with self._lock:
            old = self._entries.pop(eid, None)
            if old is not None:
                self._total_bytes = max(0, self._total_bytes - old.approx_bytes)
            self._entries[eid] = entry
            self._total_bytes += approx_b
            self._stats["stores"] += 1
            while len(self._entries) > self._max_entries or (
                self._total_bytes > self._max_bytes and len(self._entries) > 1
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - evicted.approx_bytes)
                self._stats["evictions"] += 1


_DEFAULT_PREFIX_STATE_CACHE = PhysicsPrefixStateCache(max_entries=DEFAULT_MAX_CACHE_ENTRIES)


def get_default_prefix_state_cache() -> PhysicsPrefixStateCache:
    return _DEFAULT_PREFIX_STATE_CACHE


def clear_prefix_state_cache() -> None:
    _DEFAULT_PREFIX_STATE_CACHE.clear()


def get_prefix_state_cache_stats() -> dict[str, int]:
    return _DEFAULT_PREFIX_STATE_CACHE.stats()


__all__ = [
    "CACHE_IMPL_VERSION",
    "DEFAULT_MAX_CACHE_BYTES",
    "DEFAULT_MAX_CACHE_ENTRIES",
    "PhysicsPrefixStateCache",
    "build_prefix_namespace_key",
    "clear_prefix_state_cache",
    "get_default_prefix_state_cache",
    "get_prefix_state_cache_stats",
]
