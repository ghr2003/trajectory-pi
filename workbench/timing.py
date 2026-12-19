"""Host-side monotonic stage timing and offline summary utilities.

Strict accounting invariants:
- Uses local monotonic clocks only (never subtracts timestamps across machines).
- Top-level stages are strictly disjoint (overlapping stage entry raises RuntimeError).
- Parent vs child timings and parallel worker CPU vs host wall time are stored in
  separate namespaces and NEVER summed together.
- Missing / uncollected sub-stages remain ``None`` and are listed in ``unmeasured_stages``
  (never fabricated as zero); unattributed remainder is reported explicitly.
- Records are persisted only to local archive files and never injected into model prompts.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

TIMING_SCHEMA = "trajectory.stage_timing.v1"
_APPEND_LOCK = threading.Lock()


def _finite_nonneg(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _round_opt(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


class StageTimer:
    """Disjoint monotonic stage timer keeping parent, child, and CPU metrics strictly separate."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.perf_counter,
        expected_stages: Sequence[str] = (),
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self._clock = clock
        self._t0 = float(clock())
        self._stages: dict[str, float | None] = {str(name): None for name in expected_stages}
        self._active_stage: str | None = None
        self._children: dict[str, Any] = {}
        self._cpu: dict[str, float | None] = {}
        self._meta: dict[str, Any] = _sanitize_json_value(meta) if isinstance(meta, Mapping) else {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        key = str(name)
        if self._active_stage is not None:
            raise RuntimeError(
                f"Overlapping disjoint stage {key!r} while stage {self._active_stage!r} is active; "
                "record nested calls under children instead"
            )
        self._active_stage = key
        t_enter = float(self._clock())
        try:
            yield
        finally:
            dt = max(0.0, float(self._clock()) - t_enter)
            self._active_stage = None
            prev = self._stages.get(key)
            self._stages[key] = dt if prev is None else (prev + dt)

    def record_stage(self, name: str, duration_s: float | None) -> None:
        """Record an externally measured local monotonic disjoint stage (or ``None`` if unmeasured)."""
        key = str(name)
        if self._active_stage is not None:
            raise RuntimeError(
                f"Cannot record disjoint stage {key!r} while stage {self._active_stage!r} is active"
            )
        if duration_s is None:
            self._stages.setdefault(key, None)
            return
        val = _finite_nonneg(duration_s)
        if val is None:
            raise ValueError(f"Stage duration for {key!r} must be finite non-negative or None, got {duration_s!r}")
        prev = self._stages.get(key)
        self._stages[key] = val if prev is None else (prev + val)

    def mark_unmeasured(self, *names: str) -> None:
        for name in names:
            key = str(name)
            if self._stages.get(key) is None:
                self._stages[key] = None

    def set_cpu(self, name: str, cpu_s: float | None) -> None:
        """Record CPU time separately from wall time (never summed with wall stages)."""
        key = str(name)
        if cpu_s is None:
            self._cpu[key] = None
            return
        val = _finite_nonneg(cpu_s)
        if val is None:
            raise ValueError(f"CPU metric {key!r} must be finite non-negative or None, got {cpu_s!r}")
        self._cpu[key] = val

    def set_child(self, name: str, payload: Any) -> None:
        """Attach nested child timing or parallel worker breakdown (excluded from top-level sum)."""
        self._children[str(name)] = _sanitize_json_value(payload)

    def set_meta(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            self._meta[str(k)] = _sanitize_json_value(v)

    def finish(self, *, total_wall_s: float | None = None) -> dict[str, Any]:
        if self._active_stage is not None:
            raise RuntimeError(f"Cannot finish StageTimer while stage {self._active_stage!r} is active")
        if total_wall_s is not None:
            tot = _finite_nonneg(total_wall_s)
            if tot is None:
                raise ValueError(f"total_wall_s must be finite non-negative, got {total_wall_s!r}")
        else:
            tot = max(0.0, float(self._clock()) - self._t0)

        attributed = 0.0
        stages_out: dict[str, float | None] = {}
        unmeasured: list[str] = []
        for k, v in self._stages.items():
            if v is None:
                stages_out[k] = None
                unmeasured.append(k)
            else:
                fv = max(0.0, float(v))
                attributed += fv
                stages_out[k] = _round_opt(fv)

        # Reject double-counted external stage records exceeding total wall time (allow <= 1e-4 s clock jitter).
        if attributed > tot + 1e-4:
            raise RuntimeError(
                f"Disjoint stage sum ({attributed:.6f}s) exceeds total_wall_s ({tot:.6f}s); "
                "refusing double-counted timing report"
            )
        unattributed = max(0.0, tot - attributed)
        doc: dict[str, Any] = {
            "schema": TIMING_SCHEMA,
            "clock": "monotonic_local",
            "total_wall_s": round(tot, 6),
            "attributed_s": round(min(attributed, tot), 6),
            "unattributed_s": round(unattributed, 6),
            "stages": stages_out,
            "unmeasured_stages": unmeasured,
            "cpu": {k: _round_opt(v) for k, v in self._cpu.items()},
            "children": _sanitize_json_value(self._children),
            "meta": _sanitize_json_value(self._meta),
        }
        return doc


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item) and getattr(obj, "ndim", 1) == 0:
        obj = obj.item()
    elif hasattr(obj, "tolist") and callable(obj.tolist):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def append_timing_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one JSONL timing record to a local archive file (thread-safe, strict JSON)."""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_sanitize_json_value(dict(record)), ensure_ascii=False, allow_nan=False) + "\n"
    with _APPEND_LOCK:
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line)


def _percentile(sorted_vals: Sequence[float], q: float) -> float | None:
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * float(q)
    lo = int(math.floor(pos))
    hi = min(n - 1, int(math.ceil(pos)))
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _format_window_key(raw: Any) -> str:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        a = _finite_nonneg(raw[0])
        b = _finite_nonneg(raw[1])
        if a is not None and b is not None:
            return f"{a:.3f}..{b:.3f}"
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "unknown"


def _extract_wall_s(rec: Mapping[str, Any]) -> float | None:
    for key in ("total_wall_s", "host_total_wall_s", "eval_wall_s", "wall_s"):
        v = _finite_nonneg(rec.get(key))
        if v is not None:
            return v
    timing_sub = rec.get("timing")
    if isinstance(timing_sub, Mapping):
        return _finite_nonneg(timing_sub.get("total_wall_s"))
    return None


def _extract_stages(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(rec.get("stages"), Mapping):
        return rec["stages"]
    timing_sub = rec.get("timing")
    if isinstance(timing_sub, Mapping) and isinstance(timing_sub.get("stages"), Mapping):
        return timing_sub["stages"]
    return {}


def _extract_unattributed_s(rec: Mapping[str, Any]) -> float | None:
    v = _finite_nonneg(rec.get("unattributed_s"))
    if v is not None:
        return v
    timing_sub = rec.get("timing")
    if isinstance(timing_sub, Mapping):
        return _finite_nonneg(timing_sub.get("unattributed_s"))
    return None


def _summarize_bucket(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    walls = sorted(w for w in (_extract_wall_s(r) for r in items) if w is not None)
    unattrs = [u for u in (_extract_unattributed_s(r) for r in items) if u is not None]
    stage_sums: dict[str, float] = {}
    stage_measured: dict[str, int] = {}
    stage_unmeasured: dict[str, int] = {}
    for r in items:
        for sk, sv in _extract_stages(r).items():
            skey = str(sk)
            fv = _finite_nonneg(sv)
            if fv is None:
                stage_unmeasured[skey] = stage_unmeasured.get(skey, 0) + 1
            else:
                stage_sums[skey] = stage_sums.get(skey, 0.0) + fv
                stage_measured[skey] = stage_measured.get(skey, 0) + 1
    all_stage_keys = sorted(set(stage_sums.keys()) | set(stage_unmeasured.keys()))
    stages_summary: dict[str, dict[str, Any]] = {}
    for sk in all_stage_keys:
        m_cnt = stage_measured.get(sk, 0)
        u_cnt = stage_unmeasured.get(sk, 0)
        stages_summary[sk] = {
            "total_s": round(stage_sums[sk], 6) if m_cnt > 0 else None,
            "measured_count": m_cnt,
            "unmeasured_count": u_cnt,
        }
    return {
        "count": len(items),
        "measured_wall_count": len(walls),
        "total_wall_s": round(sum(walls), 6) if walls else None,
        "median_wall_s": _round_opt(_percentile(walls, 0.50)),
        "p95_wall_s": _round_opt(_percentile(walls, 0.95)),
        "unattributed_total_s": round(sum(unattrs), 6) if unattrs else None,
        "stages": stages_summary,
    }


def summarize_timing_records(
    records: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Summarize local timing records by window, branch, and call type with top-K expensive refs."""
    rows = [r for r in records if isinstance(r, Mapping)]
    by_window: dict[str, list[Mapping[str, Any]]] = {}
    by_branch: dict[str, list[Mapping[str, Any]]] = {}
    by_call_type: dict[str, list[Mapping[str, Any]]] = {}

    ranked: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        meta = r.get("meta") if isinstance(r.get("meta"), Mapping) else {}
        win_key = _format_window_key(r.get("window_s") if r.get("window_s") is not None else meta.get("window_s"))
        branch_key = str(r.get("branch_id") or meta.get("branch_id") or "unknown")
        ctype_key = str(r.get("call_type") or meta.get("call_type") or "unknown")
        by_window.setdefault(win_key, []).append(r)
        by_branch.setdefault(branch_key, []).append(r)
        by_call_type.setdefault(ctype_key, []).append(r)

        w = _extract_wall_s(r)
        if w is not None:
            ranked.append((
                w,
                {
                    "call_id": r.get("call_id") or meta.get("call_id"),
                    "batch_refs": list(r.get("batch_refs") or meta.get("batch_refs") or ()),
                    "call_type": ctype_key,
                    "branch_id": branch_key,
                    "window_s": win_key,
                    "total_wall_s": round(w, 6),
                    "unattributed_s": _round_opt(_extract_unattributed_s(r)),
                },
            ))

    ranked.sort(key=lambda pair: pair[0], reverse=True)
    k = max(0, int(top_k))
    return {
        "schema": "trajectory.timing_summary.v1",
        "overall": _summarize_bucket(rows),
        "by_window": {k_: _summarize_bucket(v_) for k_, v_ in sorted(by_window.items())},
        "by_branch": {k_: _summarize_bucket(v_) for k_, v_ in sorted(by_branch.items())},
        "by_call_type": {k_: _summarize_bucket(v_) for k_, v_ in sorted(by_call_type.items())},
        "top_expensive": [entry for _, entry in ranked[:k]],
    }


__all__ = [
    "StageTimer",
    "TIMING_SCHEMA",
    "append_timing_jsonl",
    "summarize_timing_records",
]
