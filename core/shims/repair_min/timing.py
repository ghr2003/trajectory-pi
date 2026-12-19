"""Thread-safe micro-timing accumulators for file sync."""
from contextlib import contextmanager
import math
import threading
import time

_SYNC_LOCK = threading.Lock()
_SYNC_TOTALS = {"hash_s": 0.0, "fsync_s": 0.0, "write_s": 0.0, "fsync_calls": 0, "hash_calls": 0}


def record_file_sync(kind, duration_s):
    if not isinstance(duration_s, (int, float)) or isinstance(duration_s, bool) or not math.isfinite(duration_s):
        return
    dt = max(0.0, float(duration_s))
    with _SYNC_LOCK:
        if kind == "hash":
            _SYNC_TOTALS["hash_s"] += dt
            _SYNC_TOTALS["hash_calls"] += 1
        elif kind == "fsync":
            _SYNC_TOTALS["fsync_s"] += dt
            _SYNC_TOTALS["fsync_calls"] += 1
        elif kind == "write":
            _SYNC_TOTALS["write_s"] += dt
        else:
            raise ValueError(f"Unsupported file sync kind: {kind!r}")


def file_sync_snapshot():
    with _SYNC_LOCK:
        h, fs, w = _SYNC_TOTALS["hash_s"], _SYNC_TOTALS["fsync_s"], _SYNC_TOTALS["write_s"]
        return {"file_sync_s": h + fs + w, "hash_s": h, "fsync_s": fs, "write_s": w,
                "fsync_calls": _SYNC_TOTALS["fsync_calls"], "hash_calls": _SYNC_TOTALS["hash_calls"]}
