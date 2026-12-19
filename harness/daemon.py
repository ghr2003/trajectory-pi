"""Persistent DomainDaemon process owning worker pools, JSON-RPC stream, and background workers."""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Callable, Mapping

import core  # noqa: F401
from trajectory_protocol.bindings import digest
from trajectory_protocol.errors import ProtocolError, require
from trajectory_protocol.validation import strict_loads

from .ledger import read_strict_json


class DomainDaemon:
    """Persistent process owning shared pools, JSON-RPC stream, and background worker slots."""

    def __init__(self, config_path: Path | str | Mapping[str, Any]):
        from .service import DomainTools

        self.tools = DomainTools(config_path)
        self.tools.daemon = self
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="repair")
        self.call_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="rpc-call")
        self.control_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="rpc-control")

        repair_cfg = self.tools.config.get("repair") or {}
        daemon_cfg = repair_cfg.get("daemon") or {
            "native_workers": int((repair_cfg.get("budget") or {}).get("native_parallel_workers", 4) or 4)
        }
        workers = int(daemon_cfg["native_workers"])
        require(workers > 0, "invalid_request", "daemon.native_workers must be positive")
        self._native_workers = workers
        self._native_pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._native_pool_lock = threading.Lock()
        self._egl_renderer: Any = None
        self._egl_renderer_lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._forced_shutdown = False
        self.write_lock = threading.Lock()
        self.rpc_lock = threading.Lock()
        self.call_lock = threading.Lock()

        # Adopt any background workers already registered on self.tools [P1-4]
        self._bg_worker_factories: dict[str, Callable[[Any], Any]] = dict(self.tools._bg_worker_factories)
        self._bg_workers: dict[str, Any] = dict(self.tools._bg_workers)
        self._bg_lock = threading.Lock()

        self.events = self.tools.root / "EVENTS.jsonl"
        self.checkpoint = self.tools.root / "DAEMON.json"
        self.sequence = 0
        if self.checkpoint.exists():
            self.sequence = int(read_strict_json(self.checkpoint).get("sequence") or 0)
        self.record("started", {"pid": os.getpid(), "release": self.tools.release_info})

    def register_background_worker(self, name: str, factory: Callable[[DomainDaemon], Any]) -> Any:
        """Register and start a decoupled background worker (e.g. M5 daemon_prefetch)."""
        wname = str(name or "").strip()
        if not wname:
            raise ValueError("Background worker name must be non-empty")
        if not callable(factory):
            raise TypeError("Background worker factory must be callable")
        with self._bg_lock:
            self._bg_worker_factories[wname] = factory
            instance = factory(self)
            start_fn = getattr(instance, "start", None)
            if callable(start_fn):
                start_fn()
            self._bg_workers[wname] = instance
            return instance

    def get_background_worker(self, name: str) -> Any:
        with self._bg_lock:
            return self._bg_workers.get(name)

    def _ensure_native_pool(self) -> concurrent.futures.ProcessPoolExecutor:
        pool = self._native_pool
        if pool is not None and not getattr(pool, "_broken", False) and not getattr(pool, "_shutdown", False):
            return pool
        with self._native_pool_lock:
            pool = self._native_pool
            if pool is None or getattr(pool, "_broken", False) or getattr(pool, "_shutdown", False):
                if pool is not None:
                    try:
                        pool.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                self._native_pool = concurrent.futures.ProcessPoolExecutor(
                    max_workers=self._native_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                )
        return self._native_pool

    @property
    def native_pool(self) -> concurrent.futures.ProcessPoolExecutor:
        return self._ensure_native_pool()

    def get_egl_renderer(self) -> Any:
        if self._egl_renderer is not None:
            return self._egl_renderer
        with self._egl_renderer_lock:
            if self._egl_renderer is None:
                try:
                    from workbench.renderer import PersistentRenderer

                    self._egl_renderer = PersistentRenderer()
                except ImportError:
                    self._egl_renderer = None
        return self._egl_renderer

    def _close_background_workers(self) -> None:
        with self._bg_lock:
            workers = list(self._bg_workers.items())
            self._bg_workers.clear()
        for _, worker in workers:
            for method_name in ("stop", "close", "shutdown"):
                fn = getattr(worker, method_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception as exc:
                        sys.stderr.write(f"[bg_worker_close_warning] {exc}\n")
                    break

    def close(self, *, force: bool = False) -> None:
        self._forced_shutdown = bool(self._forced_shutdown or force)
        self._shutdown_event.set()
        self._close_background_workers()
        for pool in (self.call_pool, self.control_pool, self.worker):
            try:
                pool.shutdown(wait=not force, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=not force)
        with self._native_pool_lock:
            if self._native_pool is not None:
                try:
                    self._native_pool.shutdown(wait=not force, cancel_futures=True)
                except TypeError:
                    self._native_pool.shutdown(wait=not force)
                self._native_pool = None
        with self._egl_renderer_lock:
            if self._egl_renderer is not None:
                close_fn = getattr(self._egl_renderer, "close", None)
                if callable(close_fn):
                    close_fn()
                self._egl_renderer = None
        self.tools.close()

    def record(self, event: str, payload: Mapping[str, Any]) -> None:
        with self.write_lock:
            self.sequence += 1
            row = {"sequence": self.sequence, "event": event, "payload": dict(payload)}
            self.events.parent.mkdir(parents=True, exist_ok=True)
            with self.events.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            fd, tmp_p = tempfile.mkstemp(prefix=".daemon-", dir=str(self.checkpoint.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as s:
                    json.dump({"sequence": self.sequence, "last_event": event}, s)
                    s.flush()
                    os.fsync(s.fileno())
                os.replace(tmp_p, self.checkpoint)
            finally:
                if os.path.exists(tmp_p):
                    os.unlink(tmp_p)

    def _emit_rpc(self, sink: Any, req_id: Any, result: Any = None, error: Any = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}
        if error is not None:
            payload["error"] = error
        else:
            payload["result"] = result
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
        with self.rpc_lock:
            sink.write(line)
            sink.flush()

    def serve(self, source: Any, sink: Any) -> None:
        from .python_bridge import catalog
        from .rpc_server import dispatch

        rpc_sink = sink
        closed_dup = False
        if sink is sys.stdout:
            try:
                dup_fd = os.dup(sink.fileno())
                os.dup2(sys.stderr.fileno(), sink.fileno())
                rpc_sink = os.fdopen(dup_fd, "w", encoding="utf-8", buffering=1)
                closed_dup = True
            except OSError:
                pass
            sys.stdout = sys.stderr

        inflight: list[concurrent.futures.Future[Any]] = []

        def _handle_call(req_id: Any, method: str, parameters: Any) -> None:
            try:
                name = parameters.get("name", "") if isinstance(parameters, Mapping) else ""
                if method == "internal_repair_read":
                    # A direct read may itself carry nested finish arguments. Only unwrap a legacy envelope.
                    p = parameters
                    if isinstance(p, Mapping) and "view" not in p and isinstance(p.get("parameters"), Mapping):
                        p = p["parameters"]
                    result = self.tools.internal_repair_read(p)
                elif method == "internal_repair_goal":
                    p = parameters.get("parameters") if isinstance(parameters, Mapping) and isinstance(parameters.get("parameters"), Mapping) else parameters
                    result = self.tools.internal_repair_goal(p)
                elif method == "budget" or name == "python":
                    result = dispatch(self.tools, parameters, budget=(method == "budget"))
                else:
                    with self.call_lock:
                        result = dispatch(self.tools, parameters, budget=False)
                self.record("response", {"id": req_id, "is_error": isinstance(result, dict) and result.get("isError", False)})
                self._emit_rpc(rpc_sink, req_id, result=result)
            except Exception as exc:
                self._emit_rpc(rpc_sink, req_id, error={"code": -32000, "message": str(exc)})

        try:
            while not self._shutdown_event.is_set():
                line = source.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                req_id: Any = None
                try:
                    request = strict_loads(line)
                    if not isinstance(request, Mapping) or request.get("jsonrpc") != "2.0":
                        raise ValueError("Expected JSON-RPC 2.0 request object")
                    req_id = request.get("id")
                    method = request["method"]
                    parameters = request.get("params", {})
                    self.record("request", {"id": req_id, "method": method, "request_sha256": digest(parameters)})
                    if method in ("call", "budget", "internal_repair_read", "internal_repair_goal"):
                        inflight = [f for f in inflight if not f.done()]
                        pool = self.call_pool if method == "call" else self.control_pool
                        inflight.append(pool.submit(_handle_call, req_id, method, parameters))
                        continue
                    if method == "catalog":
                        result = catalog(self.tools.config)
                    elif method == "release":
                        result = self.tools.release_info
                    else:
                        raise ValueError(f"Unknown daemon method {method!r}")
                    self.record("response", {"id": req_id, "is_error": isinstance(result, dict) and result.get("isError", False)})
                    self._emit_rpc(rpc_sink, req_id, result=result)
                except (ValueError, KeyError, TypeError, ProtocolError, json.JSONDecodeError) as exc:
                    self._emit_rpc(rpc_sink, req_id, error={"code": -32600, "message": str(exc)})
        finally:
            for f in inflight:
                f.result()
            self.close(force=self._forced_shutdown)
            self.record("stopped", {"pid": os.getpid(), "forced": self._forced_shutdown})
            if closed_dup:
                rpc_sink.close()
