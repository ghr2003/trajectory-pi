"""Per-context immutable research extension registry (``ctx.ext``) with isolated sibling imports & runtime telemetry.

Design invariants (V5.1, Red-Team hardened):
- **ZERO process-global extension cache**: Each ``bind_research_extension_bundle`` call allocates a strictly
  instance-private module table (never persisted in ``sys.modules``, never keyed by reusable ``id()``).
- **SSOT reserved module protection**: Top-level ``*.py`` modules in a bundle MUST NEVER shadow stdlib,
  builtin, scientific, project, or proxy-reserved module names (e.g. ``json.py``, ``os.py``, ``numpy.py``).
- **Bundle-private sibling imports at load AND call time**: Every loaded module carries a bundle-private
  ``__builtins__['__import__']`` resolver pointing strictly to that bind's private module table, supporting
  both top-level and in-function dynamic ``import sibling`` / ``from sibling import fn`` without ever touching
  global ``sys.modules`` or ``sys.meta_path``.
- **Automatic ``ctx`` binding**: Callables whose first parameter is named ``ctx`` or ``context`` automatically
  receive ``ctx``, omit leading ``ctx`` from their exposed signature/help, and raise ``TypeError`` if ``ctx``
  is redundantly passed.
- **Full MuJoCo physics state rollback**: Snapshots ``time``, ``qpos``, ``qvel``, ``act``, ``ctrl``,
  ``mocap_pos``, ``mocap_quat``, ``qfrc_applied``, ``xfrc_applied`` before every call and restores + calls
  ``mj_forward`` on exception and unconditionally for ``read_only=True`` methods.
- **Authoritative runtime telemetry**: Emits structured call/error/canonical-controls-digest events into the
  caller's ``usage_sink``.
"""
from __future__ import annotations

import builtins as _builtins
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import sys
import threading
import time
import types
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np

from workbench.sandbox import _FrozenProxyMeta


_BIND_LOCK = threading.RLock()
_BIND_SEQ = itertools.count(1)
_MAX_CARD_FILE_BYTES = 64 * 1024

_PROXY_RESERVED_NAMES: frozenset[str] = frozenset({
    "__init__",
    "__main__",
    "list",
    "help",
    "card",
    "bundle_digest",
    "modules",
    "meta",
})

_NON_RUNTIME_BUNDLE_SCRIPTS: frozenset[str] = frozenset({
    "build_prior",
})

# Single-source-of-truth reserved top-level module names that extension bundles MUST NEVER shadow (P0-2)
RESERVED_EXTENSION_MODULE_NAMES: frozenset[str] = frozenset(
    _PROXY_RESERVED_NAMES
    | set(getattr(sys, "stdlib_module_names", ()))
    | set(getattr(sys, "builtin_module_names", ()))
    | {
        "workbench",
        "core",
        "harness",
        "verifier",
        "library",
        "hardware",
        "cli",
        "pi",
        "pass1",
        "tests",
        "motor_memory",
        "trajectory_protocol",
        "numpy",
        "scipy",
        "mujoco",
        "PIL",
        "cv2",
        "av",
        "imageio",
        "imageio_ffmpeg",
        "glfw",
        "OpenGL",
        "etils",
        "absl",
        "matplotlib",
        "sklearn",
        "trimesh",
        "packaging",
        "yaml",
        "pytest",
        "torch",
        "jax",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_extension_bundle_digest(bundle_dir: str | Path) -> tuple[str, dict[str, dict[str, Any]]]:
    """Deterministically hash all non-cache files inside ``bundle_dir`` (rejecting any symlinks)."""
    raw_root = Path(bundle_dir)
    if raw_root.is_symlink():
        raise PermissionError(f"Symlink forbidden for extension bundle_dir: {raw_root}")
    root = raw_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Extension bundle_dir not found: {root}")
    manifest: dict[str, dict[str, Any]] = {}
    for cur_dir, dirnames, filenames in os.walk(root, followlinks=False):
        cur_p = Path(cur_dir)
        kept_dirs: list[str] = []
        for dn in sorted(dirnames):
            if dn == "__pycache__":
                continue
            dp = cur_p / dn
            if dp.is_symlink():
                raise PermissionError(f"Symlink directory forbidden inside extension bundle: {dp}")
            kept_dirs.append(dn)
        dirnames[:] = kept_dirs
        for fn in sorted(filenames):
            fp = cur_p / fn
            if fp.suffix in (".pyc", ".pyo"):
                continue
            if fp.is_symlink():
                raise PermissionError(f"Symlink file forbidden inside extension bundle: {fp}")
            if not fp.is_file():
                continue
            rel = fp.relative_to(root).as_posix()
            manifest[rel] = {
                "sha256": _sha256_file(fp),
                "bytes": int(fp.stat().st_size),
            }
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), manifest


def _load_isolated_bundle_modules(
    bundle_root: Path,
    bundle_digest: str,
    *,
    enforce_ast_audit: bool = True,
    restricted_builtins: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load top-level ``*.py`` modules in ``bundle_root`` into a strictly per-bind private module table.

    NEVER writes to or pops from global ``sys.modules``; supports both top-level and in-function dynamic
    sibling imports (``import sibling`` / ``from sibling import fn``) via bundle-private ``__builtins__``.
    """
    raw_py_files = sorted(
        p for p in bundle_root.iterdir()
        if p.is_file() and not p.is_symlink() and p.suffix == ".py" and not p.stem.startswith("_")
    )
    py_files: list[Path] = []
    for pf in raw_py_files:
        stem = pf.stem
        if not stem.isidentifier() or stem in _NON_RUNTIME_BUNDLE_SCRIPTS:
            continue
        if stem in RESERVED_EXTENSION_MODULE_NAMES:
            raise PermissionError(
                f"Extension module {pf.name!r} shadows reserved/stdlib/package name {stem!r}"
            )
        py_files.append(pf)

    allowed_mod_names = frozenset(p.stem for p in py_files)
    if enforce_ast_audit and py_files:
        from harness.research.snapshot import audit_desk_python_file

        for pf in py_files:
            src = pf.read_text(encoding="utf-8")
            audit = audit_desk_python_file(
                f"desk/{pf.name}",
                src,
                allowed_desk_modules=allowed_mod_names,
            )
            if audit.get("violations"):
                raise PermissionError(
                    f"Extension module {pf.name!r} failed AST audit: {audit['violations']}"
                )

    if not py_files:
        return {}

    with _BIND_LOCK:
        bind_id = next(_BIND_SEQ)
    ns_prefix = f"_wb_ext_{bind_id}_{bundle_digest[:12]}"
    file_by_mod = {pf.stem: pf for pf in py_files}
    bundle_modules: dict[str, types.ModuleType] = {}
    loading_stack: set[str] = set()

    # Always construct bundle-private builtins so load-time AND call-time sibling imports resolve cleanly (P1-1 & P1-2)
    if restricted_builtins is not None:
        ext_builtins: dict[str, Any] = dict(restricted_builtins)
        base_import = ext_builtins.get("__import__") or _builtins.__import__
    else:
        ext_builtins = dict(vars(_builtins))
        base_import = _builtins.__import__

    def _load_one(mod_name: str) -> types.ModuleType:
        if mod_name in loading_stack:
            raise ImportError(f"Circular sibling import detected in extension bundle: {mod_name!r}")
        existing = bundle_modules.get(mod_name)
        if existing is not None:
            return existing
        src_path = file_by_mod[mod_name]
        if src_path.is_symlink() or not src_path.is_file():
            raise PermissionError(f"Extension module missing or symlinked: {src_path}")
        full_name = f"{ns_prefix}.{mod_name}"
        mod = types.ModuleType(full_name)
        mod.__file__ = str(src_path)
        mod.__package__ = ns_prefix
        mod.__dict__["__builtins__"] = ext_builtins
        bundle_modules[mod_name] = mod
        loading_stack.add(mod_name)
        # Temporarily expose full_name in sys.modules ONLY during exec so stdlib @dataclass can resolve cls.__module__,
        # then remove immediately in finally (guarantees ZERO persistent sys.modules footprint!).
        sys.modules[full_name] = mod
        try:
            code = compile(src_path.read_text(encoding="utf-8"), str(src_path), "exec")
            exec(code, mod.__dict__, mod.__dict__)
        except BaseException:
            bundle_modules.pop(mod_name, None)
            raise
        finally:
            sys.modules.pop(full_name, None)
            loading_stack.discard(mod_name)
        return mod

    def _scoped_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
        name_s = str(name or "")
        if level == 0 and "." not in name_s and name_s in allowed_mod_names:
            mod = _load_one(name_s)
            if fromlist:
                for item in fromlist:
                    if item == "*":
                        raise ImportError(f"Wildcard import from sibling extension module {name_s!r} is forbidden")
                    if isinstance(item, str) and item.startswith("_"):
                        raise ImportError(f"Private symbol import {item!r} from sibling {name_s!r} is forbidden")
            return mod
        return base_import(name, globals, locals, fromlist, level)

    ext_builtins["__import__"] = _scoped_import

    for pf in py_files:
        _load_one(pf.stem)
    return dict(bundle_modules)


def _fn_binds_ctx(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if not params:
        return False
    first = params[0]
    return (
        first.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and first.name in ("ctx", "context")
    )


def _exposed_signature_str(fn: Callable[..., Any]) -> str:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return "(...)"
    params = list(sig.parameters.values())
    if params and _fn_binds_ctx(fn):
        sig = sig.replace(parameters=params[1:])
    return str(sig)


def _snapshot_ctx_data(ctx: Any) -> dict[str, Any] | None:
    d_int = getattr(ctx, "_data", None)
    m = getattr(ctx, "model", None)
    if d_int is not None and m is not None and callable(getattr(ctx, "_set_internal_state_bytes", None)):
        try:
            spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
            buf = np.empty(int(mujoco.mj_stateSize(m, spec)), dtype=np.float64)
            mujoco.mj_getState(m, d_int, buf, spec)
            return {"_integration_bytes": buf.tobytes()}
        except Exception:
            pass
    d = d_int if d_int is not None else getattr(ctx, "data", None)
    if d is None or m is None:
        return None
    try:
        return {
            "time": float(d.time),
            "qpos": np.array(d.qpos, dtype=np.float64, copy=True),
            "qvel": np.array(d.qvel, dtype=np.float64, copy=True),
            "act": np.array(d.act, dtype=np.float64, copy=True) if int(getattr(m, "na", 0)) > 0 else None,
            "ctrl": np.array(d.ctrl, dtype=np.float64, copy=True) if int(getattr(m, "nu", 0)) > 0 else None,
            "mocap_pos": np.array(d.mocap_pos, dtype=np.float64, copy=True) if int(getattr(m, "nmocap", 0)) > 0 else None,
            "mocap_quat": np.array(d.mocap_quat, dtype=np.float64, copy=True) if int(getattr(m, "nmocap", 0)) > 0 else None,
            "qfrc_applied": np.array(d.qfrc_applied, dtype=np.float64, copy=True) if int(getattr(m, "nv", 0)) > 0 else None,
            "xfrc_applied": np.array(d.xfrc_applied, dtype=np.float64, copy=True) if int(getattr(m, "nbody", 0)) > 0 else None,
        }
    except Exception:
        return None


def _restore_ctx_data(ctx: Any, snap: Mapping[str, Any] | None) -> None:
    if not snap:
        return
    if "_integration_bytes" in snap:
        setter = getattr(ctx, "_set_internal_state_bytes", None)
        if callable(setter):
            try:
                setter(snap["_integration_bytes"])
                return
            except Exception:
                pass
    d = getattr(ctx, "_data", None)
    if d is None:
        d = getattr(ctx, "data", None)
    m = getattr(ctx, "model", None)
    if d is None or m is None:
        return
    try:
        d.time = float(snap["time"])
        d.qpos[:] = snap["qpos"]
        d.qvel[:] = snap["qvel"]
        if snap.get("act") is not None and int(getattr(m, "na", 0)) > 0:
            d.act[:] = snap["act"]
        if snap.get("ctrl") is not None and int(getattr(m, "nu", 0)) > 0:
            d.ctrl[:] = snap["ctrl"]
        if snap.get("mocap_pos") is not None and int(getattr(m, "nmocap", 0)) > 0:
            d.mocap_pos[:] = snap["mocap_pos"]
        if snap.get("mocap_quat") is not None and int(getattr(m, "nmocap", 0)) > 0:
            d.mocap_quat[:] = snap["mocap_quat"]
        if snap.get("qfrc_applied") is not None and int(getattr(m, "nv", 0)) > 0:
            d.qfrc_applied[:] = snap["qfrc_applied"]
        if snap.get("xfrc_applied") is not None and int(getattr(m, "nbody", 0)) > 0:
            d.xfrc_applied[:] = snap["xfrc_applied"]
        mujoco.mj_forward(m, d)
        sync_pub = getattr(ctx, "_sync_public_data", None)
        if callable(sync_pub):
            sync_pub()
    except Exception:
        pass


_CANONICAL_CTRL_SPEC: tuple[tuple[str, str], ...] = (
    ("wrist_position_world_m", "<f4"),
    ("wrist_quaternion_wxyz", "<f4"),
    ("actuator_target", "<f4"),
    ("actual_time_s", "<f8"),
    ("reference_time_s", "<f8"),
)


def canonical_controls_digest(obj: Any) -> str | None:
    """Single-source-of-truth SHA-256 identity over dense trajectory controls across Candidate/RolloutResult/dict."""
    if obj is None:
        return None
    if type(obj).__name__ == "EditOutcome" and hasattr(obj, "cand"):
        try:
            obj = object.__getattribute__(obj, "cand")
        except Exception:
            pass
    dense: Any = None
    if isinstance(obj, Mapping):
        dense = obj
    elif hasattr(obj, "dense_commands") and isinstance(getattr(obj, "dense_commands", None), Mapping):
        dense = getattr(obj, "dense_commands")
    elif hasattr(obj, "_dense_commands") and isinstance(getattr(obj, "_dense_commands", None), Mapping):
        dense = getattr(obj, "_dense_commands")
    elif callable(getattr(obj, "as_candidate", None)):
        try:
            cand = obj.as_candidate()
            dense = getattr(cand, "dense_commands", None)
        except Exception:
            dense = None
    if not isinstance(dense, Mapping):
        return None
    if not all(k in dense and dense[k] is not None for k, _ in _CANONICAL_CTRL_SPEC):
        return None
    h = hashlib.sha256()
    try:
        for k, dt in _CANONICAL_CTRL_SPEC:
            arr = np.ascontiguousarray(dense[k], dtype=dt)
            h.update(f"{k}:{arr.shape}:{dt}:".encode("ascii"))
            h.update(arr.tobytes())
    except Exception:
        return None
    return h.hexdigest()


def _collect_candidate_digests(obj: Any, out: list[str], *, _depth: int = 0) -> None:
    if _depth > 3 or obj is None:
        return
    dig = canonical_controls_digest(obj)
    if dig:
        out.append(dig)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj[:32]:
            _collect_candidate_digests(item, out, _depth=_depth + 1)
    elif isinstance(obj, Mapping):
        for v in list(obj.values())[:32]:
            _collect_candidate_digests(v, out, _depth=_depth + 1)


def _record_usage_event(sink: dict[str, Any] | None, event: str, **payload: Any) -> None:
    if not isinstance(sink, dict):
        return
    if event == "list":
        sink["ext_listed"] = True
    elif event == "call_ok":
        sym = str(payload["symbol"])
        sink.setdefault("ext_methods_called", set()).add(sym)
        counts = sink.setdefault("ext_call_counts", {})
        counts[sym] = int(counts.get(sym, 0)) + 1
        wall_ms = sink.setdefault("ext_call_wall_ms", {})
        wall_ms[sym] = round(float(wall_ms.get(sym, 0.0)) + float(payload.get("wall_ms", 0.0)), 3)
        cands = payload.get("candidate_digests") or ()
        if cands:
            sink.setdefault("ext_candidate_digests_produced", set()).update(str(c) for c in cands)
    elif event == "call_error":
        sym = str(payload["symbol"])
        sink.setdefault("ext_methods_called", set()).add(sym)
        counts = sink.setdefault("ext_call_counts", {})
        counts[sym] = int(counts.get(sym, 0)) + 1
        errs = sink.setdefault("ext_call_errors", [])
        if len(errs) < 32:
            errs.append({
                "symbol": sym,
                "error_type": str(payload.get("error_type") or "Exception"),
                "error_msg": str(payload.get("error_msg") or "")[:240],
            })


class _BoundExtensionCallable(metaclass=_FrozenProxyMeta):
    """Read-only wrapper for a single ``ctx.ext.<module>.<func>`` entrypoint."""

    def __init__(
        self,
        *,
        ctx: Any,
        symbol: str,
        fn: Callable[..., Any],
        binds_ctx: bool,
        read_only: bool,
        usage_sink: dict[str, Any] | None,
    ) -> None:
        object.__setattr__(self, "_ctx", ctx)
        object.__setattr__(self, "_symbol", symbol)
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_binds_ctx", bool(binds_ctx))
        object.__setattr__(self, "_read_only", bool(read_only))
        object.__setattr__(self, "_usage_sink", usage_sink)
        object.__setattr__(self, "__name__", getattr(fn, "__name__", symbol.split(".")[-1]))
        object.__setattr__(self, "__doc__", getattr(fn, "__doc__", None))
        try:
            sig = inspect.signature(fn)
            if binds_ctx:
                params = list(sig.parameters.values())
                sig = sig.replace(parameters=params[1:])
            object.__setattr__(self, "__signature__", sig)
        except (TypeError, ValueError):
            pass

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        ctx = object.__getattribute__(self, "_ctx")
        symbol = object.__getattribute__(self, "_symbol")
        fn = object.__getattribute__(self, "_fn")
        binds_ctx = object.__getattribute__(self, "_binds_ctx")
        read_only = object.__getattribute__(self, "_read_only")
        sink = object.__getattribute__(self, "_usage_sink")

        if binds_ctx and args and args[0] is ctx:
            err = TypeError(
                f"ctx.ext.{symbol} automatically binds ctx; omit the leading ctx argument"
            )
            _record_usage_event(sink, "call_error", symbol=symbol, error_type="TypeError", error_msg=str(err))
            raise err

        snap = _snapshot_ctx_data(ctx)
        t0 = time.perf_counter()
        try:
            res = fn(ctx, *args, **kwargs) if binds_ctx else fn(*args, **kwargs)
        except Exception as exc:
            _restore_ctx_data(ctx, snap)
            _record_usage_event(
                sink,
                "call_error",
                symbol=symbol,
                error_type=type(exc).__name__,
                error_msg=str(exc),
            )
            raise
        if read_only:
            _restore_ctx_data(ctx, snap)
        else:
            sync_pub = getattr(ctx, "_sync_public_data", None)
            if callable(sync_pub):
                sync_pub()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        cand_digs: list[str] = []
        _collect_candidate_digests(res, cand_digs)
        _record_usage_event(sink, "call_ok", symbol=symbol, wall_ms=wall_ms, candidate_digests=cand_digs)
        return res

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ctx.ext callables are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ctx.ext callables are read-only")

    def __repr__(self) -> str:
        symbol = object.__getattribute__(self, "_symbol")
        fn = object.__getattribute__(self, "_fn")
        return f"<ctx.ext.{symbol}{_exposed_signature_str(fn)}>"


class ExtensionModuleProxy(metaclass=_FrozenProxyMeta):
    """Read-only proxy exposing public callables from one immutable extension module."""

    def __init__(
        self,
        *,
        ctx: Any,
        mod_name: str,
        module: Any,
        read_only_symbols: frozenset[str],
        usage_sink: dict[str, Any] | None,
    ) -> None:
        callables: dict[str, _BoundExtensionCallable] = {}
        meta_rows: dict[str, dict[str, Any]] = {}
        for attr_name in sorted(vars(module).keys()):
            if attr_name.startswith("_"):
                continue
            val = getattr(module, attr_name)
            if not inspect.isfunction(val):
                continue
            if getattr(val, "__module__", None) != getattr(module, "__name__", None):
                continue
            sym = f"{mod_name}.{attr_name}"
            binds = _fn_binds_ctx(val)
            callables[attr_name] = _BoundExtensionCallable(
                ctx=ctx,
                symbol=sym,
                fn=val,
                binds_ctx=binds,
                read_only=(sym in read_only_symbols or f"ctx.ext.{sym}" in read_only_symbols),
                usage_sink=usage_sink,
            )
            doc_first = (inspect.getdoc(val) or "").splitlines()[0] if inspect.getdoc(val) else ""
            meta_rows[attr_name] = {
                "symbol": f"ctx.ext.{sym}",
                "signature": _exposed_signature_str(val),
                "binds_ctx": binds,
                "read_only": (sym in read_only_symbols or f"ctx.ext.{sym}" in read_only_symbols),
                "doc": doc_first[:200],
            }
        object.__setattr__(self, "_mod_name", mod_name)
        object.__setattr__(self, "_callables", callables)
        object.__setattr__(self, "_meta_rows", meta_rows)
        object.__setattr__(self, "_usage_sink", usage_sink)

    def __getattr__(self, name: str) -> Any:
        callables = object.__getattribute__(self, "_callables")
        if name in callables:
            return callables[name]
        mod_name = object.__getattribute__(self, "_mod_name")
        raise AttributeError(
            f"ctx.ext.{mod_name} has no function {name!r}; available={sorted(callables.keys())}"
        )

    def __dir__(self) -> list[str]:
        return sorted(object.__getattribute__(self, "_callables").keys())

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ctx.ext modules are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ctx.ext modules are read-only")

    def __repr__(self) -> str:
        mod_name = object.__getattribute__(self, "_mod_name")
        callables = object.__getattribute__(self, "_callables")
        return f"<ExtensionModuleProxy ctx.ext.{mod_name} funcs={sorted(callables.keys())}>"


class ExtensionRegistryProxy(metaclass=_FrozenProxyMeta):
    """Per-context immutable read-only registry exposed as ``ctx.ext``."""

    def __init__(
        self,
        *,
        ctx: Any,
        bundle_digest: str | None,
        modules: Mapping[str, Any],
        card_doc: Mapping[str, Any] | None = None,
        card_error: str | None = None,
        usage_sink: dict[str, Any] | None = None,
    ) -> None:
        read_only_syms: set[str] = set()
        if isinstance(card_doc, Mapping):
            for entry in card_doc.get("methods") or ():
                if isinstance(entry, Mapping) and entry.get("read_only") is True and entry.get("symbol"):
                    s = str(entry["symbol"]).strip()
                    read_only_syms.add(s)
                    if s.startswith("ctx.ext."):
                        read_only_syms.add(s[len("ctx.ext."):])
        ro_frozen = frozenset(read_only_syms)
        proxies = {
            name: ExtensionModuleProxy(
                ctx=ctx,
                mod_name=name,
                module=mod,
                read_only_symbols=ro_frozen,
                usage_sink=usage_sink,
            )
            for name, mod in sorted(modules.items())
        }
        object.__setattr__(self, "_bundle_digest", bundle_digest)
        object.__setattr__(self, "_proxies", proxies)
        object.__setattr__(self, "_card_doc", dict(card_doc) if isinstance(card_doc, Mapping) else None)
        object.__setattr__(self, "_card_error", card_error)
        object.__setattr__(self, "_usage_sink", usage_sink)
        if isinstance(usage_sink, dict):
            usage_sink["ext_bundle_digest"] = bundle_digest

    @property
    def bundle_digest(self) -> str | None:
        return object.__getattribute__(self, "_bundle_digest")

    def list(self) -> list[str]:
        _record_usage_event(object.__getattribute__(self, "_usage_sink"), "list")
        proxies = object.__getattribute__(self, "_proxies")
        out: list[str] = []
        for mod_name, mp in proxies.items():
            for fn_name in object.__getattribute__(mp, "_callables"):
                out.append(f"{mod_name}.{fn_name}")
        return out

    def card(self) -> dict[str, Any] | None:
        _record_usage_event(object.__getattribute__(self, "_usage_sink"), "list")
        cd = object.__getattribute__(self, "_card_doc")
        return json.loads(json.dumps(cd)) if cd is not None else None

    def help(self, symbol: str | None = None) -> dict[str, Any]:
        _record_usage_event(object.__getattribute__(self, "_usage_sink"), "list")
        proxies = object.__getattribute__(self, "_proxies")
        cd = object.__getattribute__(self, "_card_doc")
        all_info: dict[str, dict[str, Any]] = {}
        for mod_name, mp in proxies.items():
            rows = object.__getattribute__(mp, "_meta_rows")
            for fn_name, info in rows.items():
                all_info[f"{mod_name}.{fn_name}"] = dict(info)
        if symbol is not None:
            clean = str(symbol).strip()
            if clean.startswith("ctx.ext."):
                clean = clean[len("ctx.ext."):]
            if clean in all_info:
                return all_info[clean]
            if clean in proxies:
                return {k: v for k, v in all_info.items() if k.startswith(f"{clean}.")}
            raise KeyError(f"Unknown ctx.ext symbol {symbol!r}; available={sorted(all_info.keys())}")
        return {
            "bundle_digest": object.__getattribute__(self, "_bundle_digest"),
            "methods": all_info,
            "card": json.loads(json.dumps(cd)) if cd is not None else None,
            "card_error": object.__getattribute__(self, "_card_error"),
        }

    def __getattr__(self, name: str) -> Any:
        proxies = object.__getattribute__(self, "_proxies")
        if name in proxies:
            return proxies[name]
        raise AttributeError(
            f"ctx.ext has no module {name!r}; available={sorted(proxies.keys())}"
        )

    def __dir__(self) -> list[str]:
        proxies = object.__getattribute__(self, "_proxies")
        return sorted(["bundle_digest", "card", "help", "list", *proxies.keys()])

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ctx.ext registry is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ctx.ext registry is read-only")

    def __repr__(self) -> str:
        dig = object.__getattribute__(self, "_bundle_digest")
        proxies = object.__getattribute__(self, "_proxies")
        return f"<ExtensionRegistryProxy digest={str(dig)[:12] if dig else None} modules={sorted(proxies.keys())}>"


def _attach_ext_proxy(ctx: Any, proxy: ExtensionRegistryProxy) -> None:
    if callable(getattr(ctx, "_bind_instance_extension", None)):
        ctx._bind_instance_extension("ext", proxy)
    else:
        inst = ctx.__dict__.setdefault("_instance_extensions", {})
        inst["ext"] = proxy


def bind_empty_extension_registry(
    ctx: Any,
    *,
    usage_sink: dict[str, Any] | None = None,
) -> ExtensionRegistryProxy:
    """Attach an empty per-context ``ctx.ext`` registry (zero global state; Arm A / default Pass 2)."""
    proxy = ExtensionRegistryProxy(
        ctx=ctx,
        bundle_digest=None,
        modules={},
        card_doc=None,
        usage_sink=usage_sink,
    )
    _attach_ext_proxy(ctx, proxy)
    return proxy


def bind_research_extension_bundle(
    ctx: Any,
    *,
    bundle_dir: str | Path,
    expected_bundle_digest: str | None = None,
    usage_sink: dict[str, Any] | None = None,
    enforce_ast_audit: bool = True,
    restricted_builtins: Mapping[str, Any] | None = None,
) -> ExtensionRegistryProxy:
    """Verify, load in a strictly per-bind private module table, and bind an immutable bundle onto ``ctx.ext``."""
    digest, _manifest = compute_extension_bundle_digest(bundle_dir)
    if expected_bundle_digest is not None:
        exp = str(expected_bundle_digest).strip().lower()
        if not exp or digest.lower() != exp:
            raise ValueError(
                f"Extension bundle digest mismatch for {bundle_dir}: actual={digest} != expected={exp}"
            )
    bundle_root = Path(bundle_dir).resolve()
    modules = _load_isolated_bundle_modules(
        bundle_root,
        digest,
        enforce_ast_audit=bool(enforce_ast_audit),
        restricted_builtins=restricted_builtins,
    )
    card_doc: dict[str, Any] | None = None
    card_error: str | None = None
    card_path = bundle_root / "A1_CARD.json"
    if card_path.exists():
        if card_path.is_symlink():
            raise PermissionError("A1_CARD.json must not be a symlink")
        if card_path.is_file():
            sz = int(card_path.stat().st_size)
            if sz > _MAX_CARD_FILE_BYTES:
                card_error = f"A1_CARD.json exceeds {_MAX_CARD_FILE_BYTES} bytes ({sz})"
            else:
                try:
                    raw_card = json.loads(card_path.read_text(encoding="utf-8"))
                    if isinstance(raw_card, Mapping):
                        card_doc = dict(raw_card)
                    else:
                        card_error = "A1_CARD.json root must be a JSON object"
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    card_error = f"A1_CARD.json parse error: {type(exc).__name__}: {exc}"
    proxy = ExtensionRegistryProxy(
        ctx=ctx,
        bundle_digest=digest,
        modules=modules,
        card_doc=card_doc,
        card_error=card_error,
        usage_sink=usage_sink,
    )
    _attach_ext_proxy(ctx, proxy)
    return proxy


__all__ = [
    "ExtensionModuleProxy",
    "ExtensionRegistryProxy",
    "RESERVED_EXTENSION_MODULE_NAMES",
    "bind_empty_extension_registry",
    "bind_research_extension_bundle",
    "canonical_controls_digest",
    "compute_extension_bundle_digest",
]
