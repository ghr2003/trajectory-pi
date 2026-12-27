"""Isolated subprocess worker executing one research/solve Python turn under Landlock + AST sandbox.

Invoked strictly by ``harness.research.runner`` via ``python -B -m harness.research._worker --result-fd N``.
- Communicates its authoritative JSON result exclusively over the dedicated inherited ``--result-fd`` pipe
  (immune to untrusted code writing forged JSON to stdout fd 1).
- Runs untrusted code under ``workbench.sandbox`` AST validation + safe builtins (blocking ``os``, ``sys``,
  ``subprocess``, ``open``, ``eval``, ``exec``, private ``_`` attrs, and ``workbench.native_eval`` bypass).
- Stores budget counters in unreachable closure variables behind read-only proxy objects.
"""
from __future__ import annotations

import argparse
import ast
import base64
import builtins as _builtins
from concurrent.futures import ProcessPoolExecutor
import contextlib
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import resource
import sys
import time
import traceback
import types
from typing import Any, Mapping, Sequence

import numpy as np

from workbench.sandbox import _FrozenProxyMeta

from .isolation import apply_linux_landlock, apply_resource_limits, assert_path_within


def _audit_workbench_content(
    rel_py: str,
    raw_bytes: bytes,
    trusted_w0_workbench: Mapping[str, Mapping[str, Any]],
) -> None:
    """Verify workbench Python source text before writing or importing (exact W0 sha256 or delta AST audit)."""
    from .snapshot import ALLOWED_WORKBENCH_FILES, _audit_python_ast_and_vocab, _is_editable_workbench_rel

    cur_sha = hashlib.sha256(raw_bytes).hexdigest()
    w0_entry = trusted_w0_workbench.get(rel_py)
    if isinstance(w0_entry, Mapping) and str(w0_entry.get("sha256") or "") == cur_sha:
        return
    if not _is_editable_workbench_rel(rel_py):
        raise ImportError(f"Blocked unauthorized workbench modification: {rel_py!r}")
    base_text = (
        str(w0_entry.get("base_text") or "")
        if (rel_py in ALLOWED_WORKBENCH_FILES and isinstance(w0_entry, Mapping))
        else ""
    )
    aud = _audit_python_ast_and_vocab(
        rel_py,
        raw_bytes.decode("utf-8"),
        base_text=base_text,
        allow_relative_imports=True,
        check_full_vocab=False,
    )
    if not aud["ok"]:
        raise ImportError(f"Blocked untrusted workbench module {rel_py!r}: {aud['violations']}")


def _audit_workbench_module_file(
    wb_root: Path,
    rel_py: str,
    trusted_w0_workbench: Mapping[str, Mapping[str, Any]],
) -> None:
    """Verify a workbench submodule before import: exact W0 sha256 passes; edits undergo delta AST audit."""
    src_file = assert_path_within(wb_root, rel_py)
    if not src_file.is_file():
        return
    _audit_workbench_content(rel_py, src_file.read_bytes(), trusted_w0_workbench)


def _audit_workbench_tree(
    wb_root: Path,
    trusted_w0_workbench: Mapping[str, Mapping[str, Any]],
) -> None:
    """Verify wb_root top-level isolation and every ``workbench/**/*.py`` file before loading internals (R10G-P0-1)."""
    if wb_root.is_dir():
        for entry in sorted(wb_root.iterdir()):
            if entry.name == "workbench":
                if entry.is_symlink() or not entry.is_dir():
                    raise PermissionError(f"workbench entry under {wb_root} must be a real directory")
                continue
            if entry.name == ".DS_Store":
                continue
            raise PermissionError(
                f"Disallowed top-level entry {entry.name!r} in workbench worktree root {wb_root} "
                f"(prevents stdlib/third-party module shadowing)"
            )
    wb_dir = wb_root / "workbench"
    if not wb_dir.is_dir():
        return
    for p in sorted(wb_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        if p.is_symlink():
            raise PermissionError(f"Symlink forbidden inside workbench: {p}")
        if not p.is_file():
            continue
        rel_py = p.relative_to(wb_root).as_posix()
        _audit_workbench_module_file(wb_root, rel_py, trusted_w0_workbench)


def _build_research_sandbox_validator_and_builtins(
    *,
    stdout_write: Any,
    desk_dir: Path | None,
    wb_root: Path,
    trusted_w0_workbench: Mapping[str, Mapping[str, Any]],
    namespace_ref: dict[str, Any],
    import_log: dict[str, set[str]] | None = None,
    mode: str = "research",
) -> tuple[Any, dict[str, Any], Any]:
    """Extend workbench.sandbox with strictly whitelisted & AST-audited research/desk imports."""
    from .snapshot import (
        _ALLOWED_WB_REL_MODULES,
        _ALLOWED_WORKBENCH_PRIVATE_HELPERS,
        _BLOCKED_WB_REL_SYMBOLS,
        _RESERVED_DESK_MODULE_NAMES,
        _audit_python_ast_and_vocab,
    )
    from workbench.sandbox import (
        _ExplicitNamespaceProxy,
        _FORBIDDEN_MODULE_ATTRS,
        _INTERNAL_NUMPY_C_RUNTIME_MODULES,
        ALLOWED_IMPORTS,
        ALLOWED_WORKBENCH_SUBMODULE_NAMES,
        FORBIDDEN_DUNDERS,
        FORBIDDEN_FRAME_ATTRS,
        FORBIDDEN_FROM_IMPORT_NAMES,
        FORBIDDEN_IO_ATTRS,
        FORBIDDEN_NAMES,
        MAX_CODE_CHARS,
        SAFE_INTROSPECTION_DUNDERS,
        _is_safe_attr_name,
        is_allowed_scientific_submodule,
        make_safe_builtins,
        wrap_module_proxy,
    )

    _BLOCKED_DIRECT_CALLS = FORBIDDEN_NAMES | {"eval_native_batch"}
    _BLOCKED_ATTR_MODULES = _FORBIDDEN_MODULE_ATTRS
    # Single Source of Truth (SSOT) from workbench.sandbox
    _ALLOWED_WB_SUBMODS = frozenset(f"workbench.{name}" for name in ALLOWED_WORKBENCH_SUBMODULE_NAMES)

    sandboxed_modules: dict[str, types.ModuleType] = {}
    sandbox_finder_ref: list[Any] = [None]
    _probing_reserved: set[str] = set()

    def _is_installed_or_reserved_module(top_name: str) -> bool:
        """Dynamic shadow defense (R2-P0-1): block desk/*.py from shadowing any reserved, loaded, or installed package."""
        if not isinstance(top_name, str) or not top_name:
            return True
        if top_name in _RESERVED_DESK_MODULE_NAMES:
            return True
        if top_name in sys.modules and top_name not in sandboxed_modules:
            return True
        if top_name in _probing_reserved:
            return False
        _probing_reserved.add(top_name)
        try:
            own_finder = sandbox_finder_ref[0]
            for finder in list(sys.meta_path):
                if finder is own_finder:
                    continue
                find_spec_fn = getattr(finder, "find_spec", None)
                if not callable(find_spec_fn):
                    continue
                try:
                    spec = find_spec_fn(top_name, None)
                except Exception:
                    continue
                if spec is not None:
                    return True
            return False
        finally:
            _probing_reserved.discard(top_name)

    def _current_desk_modules() -> set[str]:
        out: set[str] = set()
        if desk_dir is not None and desk_dir.is_dir():
            for pyf in desk_dir.glob("*.py"):
                if (
                    pyf.is_file()
                    and not pyf.is_symlink()
                    and not pyf.name.startswith("_")
                    and pyf.stem.isidentifier()
                    and not _is_installed_or_reserved_module(pyf.stem)
                ):
                    out.add(pyf.stem)
        return out

    def _is_allowed_mod(name: str) -> bool:
        if not isinstance(name, str) or not name:
            return False
        parts = [p for p in name.split(".") if p]
        if any(p in _BLOCKED_ATTR_MODULES for p in parts):
            return False
        if name in ALLOWED_IMPORTS:
            return True
        if name in _current_desk_modules():
            return True
        # Bare 'workbench' is forbidden (it re-exports eval_native_batch); allow only vetted submodules!
        if name in _ALLOWED_WB_SUBMODS or name.startswith("workbench._research_") or name == "hardware.arm_hand_kinematics":
            return True
        if is_allowed_scientific_submodule(name):
            return True
        return False

    def _audit_untrusted_module_before_import(mod_name: str) -> Path | None:
        desk_mods = _current_desk_modules()
        if desk_dir is not None and mod_name in desk_mods:
            from .snapshot import audit_desk_python_file

            src_file = assert_path_within(desk_dir, f"{mod_name}.py")
            if src_file.is_file():
                # Keep 100% of sandbox security/escape AST checks ALWAYS active in every mode.
                # Only enforce Red-Line #1 deliverable hardcode blocking on research-mode desk modules
                # (delivered frozen_A1 bundles are already Red-Line #1 gated at freeze, l0-ext-smoke,
                # and ctx.ext bind time; ephemeral solver-authored scratch scripts in solve mode are not deliverables).
                aud = audit_desk_python_file(
                    f"desk/{mod_name}.py",
                    src_file.read_text(encoding="utf-8"),
                    allowed_desk_modules=frozenset(desk_mods),
                    check_redline_hardcodes=(mode != "solve"),
                )
                if not aud["ok"]:
                    raise ImportError(f"Blocked untrusted desk module {mod_name!r}: {aud['violations']}")
                return src_file
        elif mod_name.startswith("workbench._research_") or mod_name in _ALLOWED_WB_SUBMODS:
            rel_py = mod_name.replace(".", "/") + ".py"
            _audit_workbench_module_file(
                wb_root,
                rel_py,
                trusted_w0_workbench if mod_name in _ALLOWED_WB_SUBMODS else {},
            )
            if mod_name.startswith("workbench._research_"):
                src_file = assert_path_within(wb_root, rel_py)
                if src_file.is_file():
                    return src_file
        return None

    def _collect_pending_desk_writes(tree: ast.AST) -> set[str]:
        """Static helper: recognize same-turn `files.write('desk/<stem>.py', ...)` for pre-exec validation only.

        Runtime `_safe_import` STILL enforces on-disk existence under `desk/` and full `audit_desk_python_file`.
        """
        pending: set[str] = set()
        if desk_dir is None:
            return pending
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
                continue
            if n.func.attr != "write" or not (isinstance(n.func.value, ast.Name) and n.func.value.id == "files"):
                continue
            arg0 = n.args[0] if n.args else next((kw.value for kw in n.keywords if kw.arg == "rel_path"), None)
            if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
                continue
            raw_p = arg0.value.strip().lstrip("/")
            if not raw_p.startswith("desk/") or not raw_p.endswith(".py"):
                continue
            sub = raw_p[len("desk/") : -3]
            if "/" not in sub and "\\" not in sub and sub.isidentifier() and not sub.startswith("_"):
                if not _is_installed_or_reserved_module(sub):
                    pending.add(sub)
        return pending

    def _validate(code: str) -> ast.Module:
        if not isinstance(code, str) or len(code) > MAX_CODE_CHARS:
            raise ValueError(f"Code exceeds max length ({MAX_CODE_CHARS})")
        tree = ast.parse(code, mode="exec")
        pending_desk = _collect_pending_desk_writes(tree)

        def _is_preexec_allowed_mod(mod_name: str) -> bool:
            return _is_allowed_mod(mod_name) or (mod_name in pending_desk)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "__future__" or not _is_preexec_allowed_mod(alias.name):
                        hint = (
                            " (for desk/<mod>.py, use bare 'import <mod>' without 'desk.' prefix)"
                            if str(alias.name).startswith("desk.")
                            else ""
                        )
                        raise ValueError(f"Disallowed import {alias.name!r} in research sandbox{hint}")
            elif isinstance(node, ast.ImportFrom):
                if node.level != 0 or not node.module or not _is_preexec_allowed_mod(node.module):
                    hint = (
                        " (for desk/<mod>.py, use 'from <mod> import fn' without 'desk.' prefix)"
                        if str(node.module or "").startswith("desk.")
                        else ""
                    )
                    raise ValueError(f"Disallowed import from {node.module!r} in research sandbox{hint}")
                for alias in node.names:
                    if node.module == "__future__" and alias.name != "annotations":
                        raise ValueError(f"Disallowed __future__ import {alias.name!r} in research sandbox")
                    if node.module == "mujoco" and alias.name in ("rollout", "_rollout"):
                        raise ValueError(f"Disallowed imported symbol {alias.name!r} from 'mujoco' in research sandbox")
                    if alias.name == "*":
                        raise ValueError(
                            f"Disallowed imported symbol '*' from {node.module!r} "
                            f"(wildcard imports are forbidden; use 'import {node.module}' or explicit 'from {node.module} import name')"
                        )
                    if (
                        alias.name.startswith("_")
                        or alias.name in _BLOCKED_ATTR_MODULES
                        or alias.name in _BLOCKED_DIRECT_CALLS
                        or alias.name in FORBIDDEN_IO_ATTRS
                    ):
                        raise ValueError(f"Disallowed imported symbol {alias.name!r} from {node.module!r}")
            elif isinstance(node, ast.Attribute):
                if node.attr in ("rollout", "_rollout"):
                    raise ValueError(f"Forbidden attribute access: {node.attr!r} in research sandbox")
                if (
                    not _is_safe_attr_name(node.attr)
                    or node.attr == "eval_native_batch"
                    or node.attr in _BLOCKED_ATTR_MODULES
                ):
                    raise ValueError(f"Forbidden attribute access: {node.attr!r}")
                if node.attr in SAFE_INTROSPECTION_DUNDERS and not isinstance(node.ctx, ast.Load):
                    raise ValueError(f"Read-only attribute cannot be modified: {node.attr!r}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_DIRECT_CALLS:
                    hint = (
                        " (save reusable helpers to desk/<mod>.py and use 'import <mod>' instead)"
                        if node.func.id in ("exec", "eval")
                        else (" (use files.read/write or lab.open instead)" if node.func.id == "open" else "")
                    )
                    raise ValueError(f"Forbidden call to {node.func.id!r}{hint}")
            elif isinstance(node, ast.Name):
                if (
                    node.id in _BLOCKED_DIRECT_CALLS
                    or node.id in FORBIDDEN_DUNDERS
                    or (node.id.startswith("__") and node.id.endswith("__"))
                ):
                    raise ValueError(f"Forbidden identifier {node.id!r}")
        return tree

    real_import = _builtins.__import__
    safe_b = make_safe_builtins(stdout_write, namespace_ref=namespace_ref)

    def _exec_sandboxed_module(mod_name: str, src_file: Path) -> types.ModuleType:
        """Execute untrusted desk/*.py or workbench/_research_*.py strictly under safe_builtins (P0-2 Chain C)."""
        if mod_name in sandboxed_modules:
            return sandboxed_modules[mod_name]
        if mod_name in sys.modules:
            raise ImportError(f"Refusing to shadow loaded module in sys.modules: {mod_name!r}")
        mod = types.ModuleType(mod_name)
        mod.__file__ = str(src_file)
        mod.__package__ = mod_name.rpartition(".")[0]
        mod.__dict__["__builtins__"] = safe_b
        sandboxed_modules[mod_name] = mod
        sys.modules[mod_name] = mod
        try:
            code_obj = compile(src_file.read_text(encoding="utf-8"), str(src_file), "exec")
            exec(code_obj, mod.__dict__, mod.__dict__)
        except Exception:
            sandboxed_modules.pop(mod_name, None)
            sys.modules.pop(mod_name, None)
            raise
        if "." in mod_name:
            parent_name, _, child_attr = mod_name.rpartition(".")
            parent_mod = sys.modules.get(parent_name)
            if parent_mod is not None:
                setattr(parent_mod, child_attr, mod)
        return mod

    wb_virtual_entries: dict[str, Any] = {}

    def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
        if level == 0 and name in _INTERNAL_NUMPY_C_RUNTIME_MODULES and not fromlist:
            return real_import(name, globals, locals, (), 0)
        caller_pkg = globals.get("__package__") if isinstance(globals, Mapping) else None
        is_wb_internal = caller_pkg == "workbench"
        clean_from = tuple(fromlist) if fromlist else ()

        if level == 1 and is_wb_internal:
            if not name:
                if not clean_from:
                    raise ImportError("Disallowed bare relative import from workbench")
                ns_items: dict[str, Any] = {}
                for item in clean_from:
                    if (
                        not isinstance(item, str)
                        or not item
                        or item == "*"
                        or item in _BLOCKED_WB_REL_SYMBOLS
                        or (item not in _ALLOWED_WB_REL_MODULES and not item.startswith("_research_"))
                    ):
                        raise ImportError(f"Disallowed relative workbench import: {item!r}")
                    sub_full = f"workbench.{item}"
                    sub_src = _audit_untrusted_module_before_import(sub_full)
                    if import_log is not None:
                        import_log.setdefault("workbench", set()).add(sub_full)
                    if sub_src is not None:
                        sub_mod = _exec_sandboxed_module(sub_full, sub_src)
                    else:
                        sub_mod = real_import(sub_full, globals, locals, ("__name__",), 0)
                    ns_items[item] = wrap_module_proxy(
                        sub_mod,
                        allow_mod_fn=_is_allowed_mod,
                        allow_attr_fn=_res_is_safe_attr,
                    )
                return _ExplicitNamespaceProxy("workbench", ns_items)
            if name in _BLOCKED_WB_REL_SYMBOLS or (
                name not in _ALLOWED_WB_REL_MODULES and not name.startswith("_research_")
            ):
                raise ImportError(f"Disallowed relative workbench import: '.{name}'")
            name = f"workbench.{name}"
            level = 0

        if name == "__future__":
            if level != 0 or not clean_from or any(item != "annotations" for item in clean_from):
                raise ImportError(f"Disallowed __future__ import: {clean_from!r}")
            return wrap_module_proxy(
                real_import("__future__", globals, locals, clean_from, 0),
                allow_mod_fn=_is_allowed_mod,
                allow_attr_fn=_res_is_safe_attr,
            )

        if level != 0 or not _is_allowed_mod(name):
            raise ImportError(f"Disallowed import: {name!r}")
        if name == "mujoco" and any(x in ("rollout", "_rollout") for x in clean_from):
            raise ImportError("Disallowed imported module: 'mujoco.rollout'")

        approved_wb_private_from: set[str] = set()
        if clean_from:
            for item in clean_from:
                if (
                    not isinstance(item, str)
                    or not item
                    or item == "*"
                    or item in _BLOCKED_ATTR_MODULES
                    or item in _BLOCKED_DIRECT_CALLS
                    or item in FORBIDDEN_IO_ATTRS
                    or item in FORBIDDEN_DUNDERS
                    or (item.startswith("__") and item.endswith("__"))
                ):
                    raise ImportError(f"Disallowed symbol import: {item!r} from {name!r}")
                if item.startswith("_") and not item.startswith("_research_"):
                    if (
                        is_wb_internal
                        and (name in _ALLOWED_WB_SUBMODS or name.startswith("workbench._research_"))
                        and item in _ALLOWED_WORKBENCH_PRIVATE_HELPERS
                    ):
                        approved_wb_private_from.add(item)
                    else:
                        raise ImportError(f"Disallowed symbol import: {item!r} from {name!r}")
        sandbox_src = _audit_untrusted_module_before_import(name)
        if import_log is not None:
            if name.startswith("workbench.") or name == "workbench":
                import_log.setdefault("workbench", set()).add(name)
            elif sandbox_src is not None and desk_dir is not None:
                try:
                    sandbox_src.resolve().relative_to(desk_dir.resolve())
                    import_log.setdefault("desk", set()).add(name)
                except ValueError:
                    pass
        if not clean_from and name.startswith("workbench."):
            sub_attr = name.split(".", 1)[1]
            if "." in sub_attr:
                raise ImportError(f"Disallowed nested workbench import: {name!r}")
            if sandbox_src is not None:
                sub_mod = _exec_sandboxed_module(name, sandbox_src)
            else:
                sub_mod = real_import(name, globals, locals, ("__name__",), 0)
            wb_virtual_entries[sub_attr] = wrap_module_proxy(
                sub_mod,
                allow_mod_fn=_is_allowed_mod,
                allow_attr_fn=_res_is_safe_attr,
            )
            return _ExplicitNamespaceProxy("workbench", wb_virtual_entries)
        if not clean_from and name == "hardware.arm_hand_kinematics":
            sub_mod = real_import(name, globals, locals, ("__name__",), 0)
            return _ExplicitNamespaceProxy(
                "hardware",
                {
                    "arm_hand_kinematics": wrap_module_proxy(
                        sub_mod,
                        allow_mod_fn=_is_allowed_mod,
                        allow_attr_fn=_res_is_safe_attr,
                    )
                },
            )
        if sandbox_src is not None:
            mod = _exec_sandboxed_module(name, sandbox_src)
        else:
            mod = real_import(name, globals, locals, clean_from, 0)
        if clean_from:
            for item in clean_from:
                obj = _builtins.getattr(mod, item, None)
                if isinstance(obj, types.ModuleType) and not _is_allowed_mod(obj.__name__):
                    raise ImportError(f"Disallowed imported module: {obj.__name__!r}")
        attr_fn = (
            (lambda a, _ok=frozenset(approved_wb_private_from): _res_is_safe_attr(a) or (a in _ok))
            if approved_wb_private_from
            else _res_is_safe_attr
        )
        return wrap_module_proxy(mod, allow_mod_fn=_is_allowed_mod, allow_attr_fn=attr_fn)

    safe_b["__import__"] = _safe_import

    # Harden getattr/hasattr/dir against dynamic module-attribute escapes (NEW-P0-1 & R10F-P0-1)
    def _res_is_safe_attr(attr_name: Any) -> bool:
        return (
            _is_safe_attr_name(attr_name)
            and attr_name not in ("eval_native_batch", "rollout", "_rollout")
            and attr_name not in _BLOCKED_ATTR_MODULES
        )

    def _res_safe_getattr(obj: Any, name: Any, *default: Any) -> Any:
        if len(default) > 1:
            raise TypeError(f"getattr expected at most 3 arguments, got {2 + len(default)}")
        if not _res_is_safe_attr(name):
            raise AttributeError(f"Blocked attribute access: {name!r}")
        val = _builtins.getattr(obj, name, default[0]) if default else _builtins.getattr(obj, name)
        if isinstance(val, types.ModuleType):
            if not _is_allowed_mod(val.__name__):
                raise AttributeError(f"Blocked module attribute access: {name!r} -> {val.__name__!r}")
            return wrap_module_proxy(val, allow_mod_fn=_is_allowed_mod, allow_attr_fn=_res_is_safe_attr)
        return val

    def _res_safe_hasattr(obj: Any, name: Any) -> bool:
        if not _res_is_safe_attr(name) or not _builtins.hasattr(obj, name):
            return False
        try:
            val = _builtins.getattr(obj, name)
        except Exception:
            return True
        if isinstance(val, types.ModuleType) and not _is_allowed_mod(val.__name__):
            return False
        return True

    def _res_safe_dir(obj: Any = _builtins.Ellipsis) -> list[str]:
        if obj is _builtins.Ellipsis:
            return sorted(k for k in (namespace_ref or {}).keys() if _res_is_safe_attr(k))
        return [n for n in _builtins.dir(obj) if _res_is_safe_attr(n)]

    safe_b["getattr"] = _res_safe_getattr
    safe_b["hasattr"] = _res_safe_hasattr
    safe_b["dir"] = _res_safe_dir

    # Wrap all pre-injected modules in exec_ns (np, mujoco, math, json, etc.) in default-deny _SafeModuleProxy (R10F-P0-1)
    for k_ns, v_ns in list(namespace_ref.items()):
        if isinstance(v_ns, types.ModuleType):
            namespace_ref[k_ns] = wrap_module_proxy(v_ns, allow_mod_fn=_is_allowed_mod, allow_attr_fn=_res_is_safe_attr)

    # MetaPathFinder/Loader installed at sys.meta_path[0] to intercept ALL imports — including
    # real builtins.__import__ from edited ALLOWED_WORKBENCH_FILES (NEW-P0-3, R10F-P0-2, R10F-P1-1)!
    import importlib.abc as _imp_abc
    import importlib.machinery as _imp_mach

    class _SandboxedModuleLoader(_imp_abc.Loader):
        def __init__(self, src_file: Path) -> None:
            self._src_file = src_file

        def create_module(self, spec: Any) -> types.ModuleType:
            mod = types.ModuleType(spec.name)
            mod.__file__ = str(self._src_file)
            mod.__package__ = spec.name.rpartition(".")[0]
            mod.__dict__["__builtins__"] = safe_b
            return mod

        def exec_module(self, module: types.ModuleType) -> None:
            module.__dict__["__builtins__"] = safe_b
            sandboxed_modules[module.__name__] = module
            try:
                code_obj = compile(self._src_file.read_text(encoding="utf-8"), str(self._src_file), "exec")
                exec(code_obj, module.__dict__, module.__dict__)
            except Exception:
                sandboxed_modules.pop(module.__name__, None)
                raise

    class _SandboxMetaFinder(_imp_abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            rel_base = fullname.replace(".", "/")
            top_name = fullname.split(".", 1)[0]
            if top_name != "workbench" and wb_root.is_dir():
                if (
                    (wb_root / f"{top_name}.py").is_file()
                    or (wb_root / top_name).is_dir()
                    or (wb_root / (rel_base + ".py")).is_file()
                ):
                    raise ImportError(f"Blocked top-level worktree module shadowing: {fullname!r}")
            if fullname.startswith("workbench._research_"):
                if (wb_root / rel_base).is_dir():
                    raise ImportError(f"Package/namespace directories under workbench._research_* are forbidden: {fullname!r}")
                src_file = _audit_untrusted_module_before_import(fullname)
                if src_file is None:
                    raise ImportError(f"Research workbench module not found or failed audit: {fullname!r}")
                if import_log is not None:
                    import_log.setdefault("workbench", set()).add(fullname)
                return _imp_mach.ModuleSpec(fullname, _SandboxedModuleLoader(src_file), origin=str(src_file))
            if fullname.startswith("workbench."):
                if (wb_root / rel_base).is_dir():
                    raise ImportError(f"Subpackages/namespace directories under workbench/ are forbidden: {fullname!r}")
                rel_py = rel_base + ".py"
                cand_p = wb_root / rel_py
                if cand_p.is_file():
                    # ALWAYS verify live on-disk SHA-256 + AST audit — NEVER skip for trusted_w0_workbench keys (R10F-P0-2)!
                    _audit_workbench_module_file(wb_root, rel_py, trusted_w0_workbench)
                    if rel_py in trusted_w0_workbench or fullname in _ALLOWED_WB_SUBMODS:
                        if import_log is not None:
                            import_log.setdefault("workbench", set()).add(fullname)
                        return None
                    raise ImportError(f"Blocked unauthorized workbench submodule import: {fullname!r}")
            if desk_dir is not None and desk_dir.is_dir():
                top = fullname.split(".", 1)[0]
                if _is_installed_or_reserved_module(top):
                    return None
                if (desk_dir / top).is_dir() or (desk_dir / rel_base).is_dir():
                    raise ImportError(f"Package/namespace directories under desk/ are forbidden: {fullname!r}")
                cand_top = desk_dir / f"{top}.py"
                cand_rel = desk_dir / (rel_base + ".py")
                if cand_top.is_file() or cand_rel.is_file():
                    if top.startswith("_") or "." in fullname:
                        raise ImportError(f"Disallowed desk module import: {fullname!r}")
                    src_file = _audit_untrusted_module_before_import(fullname)
                    if src_file is None:
                        raise ImportError(f"Desk module failed audit: {fullname!r}")
                    if import_log is not None:
                        import_log.setdefault("desk", set()).add(fullname)
                    return _imp_mach.ModuleSpec(fullname, _SandboxedModuleLoader(src_file), origin=str(src_file))
            return None

    finder_inst = _SandboxMetaFinder()
    sandbox_finder_ref[0] = finder_inst
    return _validate, safe_b, finder_inst


class _KinUsageProxy(metaclass=_FrozenProxyMeta):
    """Transparent read-only proxy recording observable ``ctx.kin.<name>`` attribute reads & calls."""

    __slots__ = ("_target", "_accessed", "_called", "_allow_mod_fn", "_allow_attr_fn", "_wrap_mod_fn")

    def __init__(
        self,
        target: Any,
        accessed: set[str],
        called: set[str],
        *,
        allow_mod_fn: Callable[[str], bool] | None = None,
        allow_attr_fn: Callable[[Any], bool] | None = None,
        wrap_mod_fn: Callable[..., Any] | None = None,
    ) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_accessed", accessed)
        object.__setattr__(self, "_called", called)
        object.__setattr__(self, "_allow_mod_fn", allow_mod_fn)
        object.__setattr__(self, "_allow_attr_fn", allow_attr_fn)
        object.__setattr__(self, "_wrap_mod_fn", wrap_mod_fn)

    def __getattr__(self, item: str) -> Any:
        allow_attr = object.__getattribute__(self, "_allow_attr_fn")
        if item.startswith("_") or (allow_attr is not None and not allow_attr(item)):
            raise AttributeError(f"Private or blocked attribute access forbidden: {item!r}")
        tgt = object.__getattribute__(self, "_target")
        val = getattr(tgt, item)
        if isinstance(val, types.ModuleType):
            allow_mod = object.__getattribute__(self, "_allow_mod_fn")
            wrap_mod = object.__getattribute__(self, "_wrap_mod_fn")
            if allow_mod is not None and not allow_mod(val.__name__):
                raise AttributeError(f"Blocked module attribute access on ctx.kin: {item!r} -> {val.__name__!r}")
            if wrap_mod is not None:
                return wrap_mod(val, allow_mod_fn=allow_mod, allow_attr_fn=allow_attr)
            raise AttributeError(f"Blocked module attribute access on ctx.kin: {item!r}")
        object.__getattribute__(self, "_accessed").add(item)
        if callable(val):
            called_set = object.__getattribute__(self, "_called")

            def _tracked(*args: Any, **kwargs: Any) -> Any:
                called_set.add(item)
                return val(*args, **kwargs)

            _tracked.__name__ = getattr(val, "__name__", item)
            _tracked.__doc__ = getattr(val, "__doc__", None)
            return _tracked
        return val

    def __dir__(self) -> list[str]:
        allow_attr = object.__getattribute__(self, "_allow_attr_fn")
        return [
            n for n in dir(object.__getattribute__(self, "_target"))
            if not n.startswith("_") and (allow_attr is None or allow_attr(n))
        ]

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ctx.kin is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ctx.kin is read-only")

    def __repr__(self) -> str:
        return repr(object.__getattribute__(self, "_target"))


class _ImmutableProxy(metaclass=_FrozenProxyMeta):
    """Thin read-only proxy exposing ONLY explicitly listed public callables."""

    __slots__ = ("_methods",)

    def __init__(self, methods: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_methods", dict(methods))

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(f"Private attribute access forbidden: {item!r}")
        m = object.__getattribute__(self, "_methods")
        if item in m:
            return m[item]
        raise AttributeError(item)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Sandbox API proxy is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Sandbox API proxy is read-only")

    def __dir__(self) -> list[str]:
        return sorted(object.__getattribute__(self, "_methods").keys())


def _create_scoped_files_api(
    *,
    read_roots: Mapping[str, Path],
    write_roots: Mapping[str, Path],
    max_read_bytes: int = 2 * 1024 * 1024,
    max_write_bytes: int = 2 * 1024 * 1024,
    active_eval_flag: list[bool] | None = None,
    trusted_w0_workbench: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[_ImmutableProxy, list[dict[str, str]]]:
    r_roots = {str(k): Path(v).resolve() for k, v in read_roots.items()}
    w_roots = {str(k): Path(v).resolve() for k, v in write_roots.items()}
    access_log: list[dict[str, str]] = []

    def _resolve(rel_path: str, *, write: bool) -> Path:
        raw = str(rel_path or "").strip().lstrip("/")
        if not raw:
            raise ValueError("Relative path must start with a mounted root name (e.g. 'desk/notes.md')")
        parts = raw.split("/", 1)
        root_key = parts[0]
        sub = parts[1] if len(parts) > 1 else ""
        roots = w_roots if write else r_roots
        if root_key not in roots:
            raise PermissionError(
                f"Root {root_key!r} is not {'writable' if write else 'readable'}; allowed={sorted(roots.keys())}"
            )
        return assert_path_within(roots[root_key], sub) if sub else roots[root_key]

    def _list(rel_path: str = "desk") -> list[str]:
        target = _resolve(rel_path, write=False)
        if not target.exists():
            return []
        if target.is_file():
            return [rel_path]
        out: list[str] = []
        prefix = str(rel_path).rstrip("/")
        for p in sorted(target.rglob("*")):
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo") or p.is_symlink():
                continue
            if p.is_file():
                out.append(f"{prefix}/{p.relative_to(target).as_posix()}")
        access_log.append({"op": "list", "path": rel_path})
        return out

    def _read(rel_path: str) -> str:
        target = _resolve(rel_path, write=False)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        if target.stat().st_size > max_read_bytes:
            raise ValueError(f"File exceeds max_read_bytes ({max_read_bytes}): {rel_path}")
        access_log.append({"op": "read", "path": rel_path})
        return target.read_text(encoding="utf-8")

    def _write(rel_path: str, content: str) -> dict[str, Any]:
        target = _resolve(rel_path, write=True)
        raw = str(content).encode("utf-8")
        if len(raw) > max_write_bytes:
            raise ValueError(f"Write exceeds max_write_bytes ({max_write_bytes}): {rel_path}")
        if "worktree" in w_roots:
            try:
                wt_rel = target.relative_to(w_roots["worktree"]).as_posix()
            except ValueError:
                wt_rel = ""
            if wt_rel:
                if active_eval_flag is not None and active_eval_flag[0]:
                    raise PermissionError("Writing to worktree/ during eval_native is forbidden")
                from .snapshot import _is_editable_workbench_rel
                if not _is_editable_workbench_rel(wt_rel):
                    raise PermissionError(
                        f"File {wt_rel!r} is outside editable workbench whitelist "
                        f"(write scratch/notes under desk/ or scratch/ instead)"
                    )
                if wt_rel.endswith(".py") and trusted_w0_workbench is not None:
                    try:
                        _audit_workbench_content(wt_rel, raw, trusted_w0_workbench)
                    except ImportError as exc:
                        raise PermissionError(str(exc)) from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        access_log.append({"op": "write", "path": rel_path})
        return {"path": rel_path, "bytes": len(raw)}

    def _exists(rel_path: str) -> bool:
        try:
            target = _resolve(rel_path, write=False)
            return target.exists() and not target.is_symlink()
        except Exception:
            return False

    def _stat(rel_path: str) -> dict[str, Any]:
        target = _resolve(rel_path, write=False)
        if not target.exists() or target.is_symlink():
            raise FileNotFoundError(f"Path not found: {rel_path}")
        st = target.stat()
        access_log.append({"op": "stat", "path": rel_path})
        return {"path": rel_path, "is_file": target.is_file(), "is_dir": target.is_dir(), "bytes": int(st.st_size)}

    def _read_lines(rel_path: str, start_line: int = 1, end_line: int = 120) -> str:
        text = _read(rel_path)
        s = max(1, int(start_line))
        e = max(s, int(end_line))
        lines = text.splitlines()
        chunk = lines[s - 1 : e]
        return "\n".join(f"{i}: {ln}" for i, ln in enumerate(chunk, start=s))

    def _search(
        rel_path: str,
        pattern: str,
        *,
        max_hits: int = 50,
        limit: int | None = None,
        regex: bool = False,
    ) -> list[dict[str, Any]]:
        def _require_int_cap(name: str, val: Any) -> int:
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
            return int(val)

        validated_max_hits = _require_int_cap("max_hits", max_hits)
        validated_limit = _require_int_cap("limit", limit) if limit is not None else None
        target = _resolve(rel_path, write=False)
        if not target.exists():
            return []
        pat = str(pattern or "")
        if not pat:
            return []
        rx = re.compile(pat) if regex else None
        raw_cap = validated_limit if validated_limit is not None else validated_max_hits
        hit_limit = max(1, min(200, raw_cap))
        hits: list[dict[str, Any]] = []
        prefix = str(rel_path).rstrip("/")
        files_iter = [target] if target.is_file() else sorted(target.rglob("*"))
        for p in files_iter:
            if len(hits) >= hit_limit:
                break
            if "__pycache__" in p.parts or p.is_symlink() or not p.is_file():
                continue
            if p.suffix.lower() not in (".py", ".mjs", ".js", ".json", ".md", ".txt", ".xml", ".yaml", ".yml", ".toml", ".jsonl"):
                continue
            if p.stat().st_size > max_read_bytes:
                continue
            try:
                content = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel_out = prefix if target.is_file() else f"{prefix}/{p.relative_to(target).as_posix()}"
            for lineno, line in enumerate(content.splitlines(), start=1):
                matched = bool(rx.search(line)) if rx is not None else (pat in line)
                if matched:
                    hits.append({"path": rel_out, "line": lineno, "text": line[:300]})
                    if len(hits) >= hit_limit:
                        break
        access_log.append({"op": "search", "path": rel_path})
        return hits

    def _read_npz(
        rel_path: str,
        *,
        keys: Sequence[str] | None = None,
        row_slice: tuple[int | None, int | None] | None = None,
    ) -> dict[str, Any]:
        target = _resolve(rel_path, write=False)
        if not target.is_file():
            raise FileNotFoundError(f"NPZ file not found: {rel_path}")
        if target.suffix.lower() != ".npz":
            raise ValueError(f"read_npz only supports .npz files, got {rel_path}")
        if target.stat().st_size > 64 * 1024 * 1024:
            raise ValueError(f"NPZ file exceeds 64 MiB safety limit: {rel_path}")
        out_arrays: dict[str, Any] = {}
        meta_keys: dict[str, dict[str, Any]] = {}
        req_keys = set(keys) if keys is not None else None
        sl = slice(row_slice[0], row_slice[1]) if row_slice is not None else None
        with np.load(target, allow_pickle=False) as z:
            all_k = list(z.files)
            for k in all_k:
                arr = z[k]
                meta_keys[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                if req_keys is not None and k not in req_keys:
                    continue
                sliced = arr[sl] if (sl is not None and arr.ndim >= 1) else arr
                out_arrays[k] = np.array(sliced, copy=True)
        access_log.append({"op": "read_npz", "path": rel_path})
        return {"path": rel_path, "available_keys": meta_keys, "arrays": out_arrays}

    def _write_npz(rel_path: str, arrays: Mapping[str, Any]) -> dict[str, Any]:
        target = _resolve(rel_path, write=True)
        raw_root = str(rel_path or "").strip().lstrip("/").split("/", 1)[0]
        if raw_root not in ("desk", "scratch"):
            raise PermissionError(f"write_npz is only permitted under 'desk/' or 'scratch/', got {rel_path!r}")
        if target.suffix.lower() != ".npz":
            raise ValueError(f"write_npz requires .npz suffix, got {rel_path}")
        if not isinstance(arrays, Mapping) or not arrays:
            raise ValueError("write_npz requires a non-empty mapping of name -> array")
        clean: dict[str, np.ndarray] = {}
        total_bytes = 0
        for k, v in arrays.items():
            a = np.asarray(v)
            if a.dtype == object or bool(getattr(a.dtype, "hasobject", False)):
                raise ValueError(f"Object dtype arrays (including nested structured object dtype) are forbidden in write_npz ({k!r})")
            total_bytes += int(a.nbytes)
            clean[str(k)] = a
        if total_bytes > 32 * 1024 * 1024:
            raise ValueError(f"write_npz exceeds 32 MiB limit ({total_bytes} bytes)")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, **clean)
        access_log.append({"op": "write_npz", "path": rel_path})
        return {"path": rel_path, "keys": sorted(clean.keys()), "bytes": int(target.stat().st_size)}

    def _write_image(rel_path: str, image_array: Any, *, quality: int = 95) -> dict[str, Any]:
        target = _resolve(rel_path, write=True)
        raw_root = str(rel_path or "").strip().lstrip("/").split("/", 1)[0]
        if raw_root not in ("desk", "scratch"):
            raise PermissionError(f"write_image is only permitted under 'desk/' or 'scratch/', got {rel_path!r}")
        ext = target.suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            raise ValueError(f"write_image supports .png/.jpg/.jpeg, got {rel_path!r}")
        arr = np.asarray(image_array)
        if arr.size == 0:
            raise ValueError("write_image array must be non-empty")
        if arr.ndim == 2:
            if np.issubdtype(arr.dtype, np.floating):
                if not np.all(np.isfinite(arr)):
                    raise ValueError("write_image array contains non-finite values")
                max_v = float(np.max(arr))
                min_v = float(np.min(arr))
                scale = 255.0 if (min_v >= 0.0 and max_v <= 1.0) else 1.0
                arr_u8 = np.clip(np.round(arr * scale), 0, 255).astype(np.uint8)
            else:
                arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
            mode_img = "L"
        elif arr.ndim == 3 and arr.shape[2] in (3, 4):
            if np.issubdtype(arr.dtype, np.floating):
                if not np.all(np.isfinite(arr)):
                    raise ValueError("write_image array contains non-finite values")
                max_v = float(np.max(arr))
                min_v = float(np.min(arr))
                scale = 255.0 if (min_v >= 0.0 and max_v <= 1.0) else 1.0
                arr_u8 = np.clip(np.round(arr * scale), 0, 255).astype(np.uint8)
            else:
                arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
            mode_img = "RGB" if arr_u8.shape[2] == 3 else "RGBA"
        else:
            raise ValueError(f"write_image expects (H,W), (H,W,3), or (H,W,4) array, got shape {arr.shape}")
        h_img, w_img = int(arr_u8.shape[0]), int(arr_u8.shape[1])
        if h_img < 1 or w_img < 1 or h_img > 4096 or w_img > 4096:
            raise ValueError(f"write_image dimensions must be within [1, 4096], got ({h_img}, {w_img})")
        from PIL import Image

        im = Image.fromarray(np.ascontiguousarray(arr_u8), mode=mode_img)
        fmt = "PNG" if ext == ".png" else "JPEG"
        if fmt == "JPEG" and im.mode != "RGB":
            im = im.convert("RGB")
        buf = io.BytesIO()
        save_kw: dict[str, Any] = {"format": fmt}
        if fmt == "JPEG":
            save_kw["quality"] = max(10, min(100, int(quality)))
        im.save(buf, **save_kw)
        raw_bytes = buf.getvalue()
        n_bytes = len(raw_bytes)
        if n_bytes > max_write_bytes:
            raise ValueError(f"Written image exceeds max_write_bytes ({max_write_bytes}): {rel_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = target.parent / f".{target.name}.tmp.{os.getpid()}"
        tmp_p.write_bytes(raw_bytes)
        tmp_p.replace(target)
        access_log.append({"op": "write_image", "path": rel_path})
        return {"path": rel_path, "width": w_img, "height": h_img, "bytes": n_bytes}

    proxy = _ImmutableProxy({
        "list": _list,
        "read": _read,
        "read_lines": _read_lines,
        "write": _write,
        "exists": _exists,
        "stat": _stat,
        "search": _search,
        "read_npz": _read_npz,
        "write_npz": _write_npz,
        "write_image": _write_image,
    })
    return proxy, access_log


def _create_research_lab_api(
    *,
    mode: str,
    allowed_cases: Mapping[str, Mapping[str, Any]],
    scratch_dir: Path,
    desk_dir: Path | None = None,
    ext_bundle_dir: Path | None = None,
    wb_root: Path,
    trusted_w0_workbench: Mapping[str, Mapping[str, Any]],
    max_candidates: int,
    max_controlled_steps: int,
    native_workers: int = 1,
    cpu_timeout_s: int | None = None,
    meter_writer: Any | None = None,
    active_eval_flag: list[bool] | None = None,
    safe_builtins_ref: list[dict[str, Any] | None] | None = None,
) -> tuple[_ImmutableProxy, dict[str, Any]]:
    allowed = {str(k): dict(v) for k, v in allowed_cases.items()}
    scratch = Path(scratch_dir).resolve()
    desk = Path(desk_dir).resolve() if desk_dir is not None else None
    ext_bundle = Path(ext_bundle_dir).resolve() if ext_bundle_dir is not None else None
    eff_native_workers = max(1, int(native_workers))
    eff_cpu_timeout_s = float(cpu_timeout_s) if (cpu_timeout_s is not None and int(cpu_timeout_s) > 0) else None
    state: dict[str, Any] = {
        "controlled_candidates": 0,
        "controlled_steps": 0,
        "dedup_skipped_candidates": 0,
        "early_stopped_saved_steps": 0,
        "eval_cpu_s": 0.0,
        "child_eval_cpu_s": 0.0,
        "parallel_eval_batches": 0,
        "max_parallel_workers_used": 1,
        "accounting_incomplete": False,
        "native_pool": None,
        "fork_count": 0,
        "opened_cases": [],
        "submission": None,
        "open_contexts": [],
        "attached_images": [],
        "evaluated_digests": set(),
        "kin_attrs_accessed": set(),
        "kin_methods_called": set(),
        "help_queries": [],
        "help_query_count": 0,
        "ext_usage_sink": {
            "ext_bundle_digest": None,
            "ext_load_error": None,
            "ext_listed": False,
            "ext_methods_called": set(),
            "ext_call_counts": {},
            "ext_call_wall_ms": {},
            "ext_call_errors": [],
            "ext_candidate_digests_produced": set(),
        },
        "skills_usage_sink": {
            "skills_bundle_digest": None,
            "skills_load_error": None,
            "skills_listed": False,
            "skills_read": set(),
            "skills_read_counts": {},
            "skills_read_errors": [],
        },
        "evaluated_candidate_digests": set(),
        "submitted_candidate_digests": set(),
        "ext_candidate_digests_evaluated": set(),
        "ext_candidate_submitted_count": 0,
        "first_physics_pass_eval_seq": None,
        "eval_seq_counter": 0,
        "eval_receipts": [],
    }

    ru_turn_start = resource.getrusage(resource.RUSAGE_SELF)

    def _aggregate_cpu_so_far_s() -> float:
        ru_now = resource.getrusage(resource.RUSAGE_SELF)
        self_now = max(0.0, (ru_now.ru_utime - ru_turn_start.ru_utime) + (ru_now.ru_stime - ru_turn_start.ru_stime))
        # RUSAGE_SELF already includes inline eval CPU; add ONLY child worker pool CPU to avoid 2x double-counting!
        return self_now + float(state["child_eval_cpu_s"])

    def _snapshot_current_code_py_sha256s() -> dict[str, str]:
        """Compute live SHA-256 of every A1/W1 .py file AT THE EXACT MOMENT eval_native executes (defeats post-eval edits)."""
        out_shas: dict[str, str] = {}
        wb_dir_live = Path(wb_root).resolve() / "workbench"
        if wb_dir_live.is_dir():
            for fp in sorted(wb_dir_live.rglob("*.py")):
                if "__pycache__" in fp.parts or fp.is_symlink() or not fp.is_file():
                    continue
                try:
                    rel = fp.relative_to(Path(wb_root).resolve()).as_posix()
                    out_shas[f"W1/{rel}"] = hashlib.sha256(fp.read_bytes()).hexdigest()
                except OSError:
                    continue
        if desk is not None and desk.is_dir():
            for fp in sorted(desk.rglob("*.py")):
                if "__pycache__" in fp.parts or fp.is_symlink() or not fp.is_file():
                    continue
                try:
                    rel = fp.relative_to(desk).as_posix()
                    out_shas[f"A1/{rel}"] = hashlib.sha256(fp.read_bytes()).hexdigest()
                except OSError:
                    continue
        return out_shas

    def _emit_meter(reserved_in_flight: bool) -> None:
        if callable(meter_writer):
            meter_writer({
                "controlled_candidates": int(state["controlled_candidates"]),
                "controlled_steps": int(state["controlled_steps"]),
                "dedup_skipped_candidates": int(state["dedup_skipped_candidates"]),
                "early_stopped_saved_steps": int(state["early_stopped_saved_steps"]),
                "eval_cpu_s": round(float(state["eval_cpu_s"]), 4),
                "reserved_in_flight": bool(reserved_in_flight),
            })

    def _get_or_create_turn_pool() -> ProcessPoolExecutor:
        # Always re-audit worktree before spawning or reusing pool workers (P0-1)
        _audit_workbench_tree(wb_root, trusted_w0_workbench)
        pool = state.get("native_pool")
        if pool is not None and not getattr(pool, "_broken", False) and not getattr(pool, "_shutdown", False):
            return pool
        ctx_mp = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=eff_native_workers, mp_context=ctx_mp)
        state["native_pool"] = pool
        return pool

    def _budget_status() -> dict[str, Any]:
        out_b: dict[str, Any] = {
            "used_candidates": int(state["controlled_candidates"]),
            "remaining_candidates": max(0, int(max_candidates) - int(state["controlled_candidates"])),
            "max_candidates": int(max_candidates),
            "used_steps": int(state["controlled_steps"]),
            "remaining_steps": max(0, int(max_controlled_steps) - int(state["controlled_steps"])),
            "max_controlled_steps": int(max_controlled_steps),
            "native_workers": int(eff_native_workers),
        }
        if eff_cpu_timeout_s is not None:
            used_cpu = round(float(_aggregate_cpu_so_far_s()), 3)
            out_b["used_cpu_s"] = used_cpu
            out_b["remaining_cpu_s"] = round(max(0.0, float(eff_cpu_timeout_s) - used_cpu), 3)
            out_b["cpu_timeout_s"] = round(float(eff_cpu_timeout_s), 3)
        return out_b

    def _list_cases() -> list[str]:
        return sorted(allowed.keys())

    def _load_case_acceptance_contract(spec_doc: Mapping[str, Any], phase_contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from harness.opening_contract_summary import build_acceptance_contract_summary

        nc_doc: Mapping[str, Any] | None = None
        ec_doc: Mapping[str, Any] | None = None
        obs_p = spec_doc.get("observer_path")
        if obs_p:
            p_obs = Path(str(obs_p))
            if not p_obs.is_symlink() and p_obs.is_file():
                try:
                    parsed = json.loads(p_obs.read_text(encoding="utf-8"))
                    if isinstance(parsed, Mapping):
                        nc_doc = parsed
                except (OSError, ValueError, TypeError):
                    nc_doc = None
        ec_p = spec_doc.get("evaluation_contract_path")
        if ec_p:
            p_ec = Path(str(ec_p))
            if not p_ec.is_symlink() and p_ec.is_file():
                try:
                    parsed = json.loads(p_ec.read_text(encoding="utf-8"))
                    if isinstance(parsed, Mapping):
                        ec_doc = parsed
                except (OSError, ValueError, TypeError):
                    ec_doc = None
        return build_acceptance_contract_summary(
            native_contract=nc_doc,
            evaluation_contract=ec_doc,
            phase_contract=phase_contract,
        )

    def _open(case_id: str) -> dict[str, Any]:
        cid = str(case_id)
        if cid not in allowed:
            raise PermissionError(f"Case {cid!r} is not authorized; allowed={sorted(allowed.keys())}")
        state["opened_cases"].append(cid)
        spec = allowed[cid]
        pub_meta = json.loads(Path(spec["public_case_json"]).read_text(encoding="utf-8"))
        with np.load(pub_meta["draft_controls_npz"], allow_pickle=False) as z:
            draft_arrays = {k: np.array(z[k], copy=True) for k in z.files}
        acc_summary = _load_case_acceptance_contract(spec)
        return {
            "case_id": cid,
            "role": pub_meta["role"],
            "native_step": int(pub_meta["native_step"]),
            "actual_window_s": list(pub_meta["actual_window_s"]),
            "reference_window_s": list(pub_meta["reference_window_s"]),
            "n_control_steps": int(pub_meta["n_control_steps"]),
            "n_state_steps": int(pub_meta["n_state_steps"]),
            "start_state_sha256": pub_meta["start_state_sha256"],
            "draft_controls": draft_arrays,
            "draft_series_dir": pub_meta["draft_series_dir"],
            "draft_series_early_stopped": pub_meta.get("draft_series_early_stopped"),
            "draft_series_observed_state_steps": pub_meta.get("draft_series_observed_state_steps"),
            "acceptance_contract": acc_summary,
            # P0-1: NEVER expose dev reference solutions to solve-mode sessions (eval-snapshot / A/B)!
            "has_dev_reference_solution": bool(pub_meta.get("has_dev_reference_solution", False)) if mode == "research" else False,
            "dev_reference_controls_npz": pub_meta.get("dev_reference_controls_npz") if mode == "research" else None,
        }

    def _fork(case_id: str, variant: Mapping[str, Any] | None = None) -> Any:
        if variant is not None:
            if mode != "research":
                raise PermissionError("Sealed test cases prohibit initial-state or scene variants")
            raise NotImplementedError(
                "Scene/initial-state variants are not implemented in this version; "
                "refusing to run unmodified scene while claiming a perturbed experiment"
            )
        cid = str(case_id)
        if cid not in allowed:
            raise PermissionError(f"Case {cid!r} is not authorized; allowed={sorted(allowed.keys())}")
        spec = allowed[cid]
        pub_meta = json.loads(Path(spec["public_case_json"]).read_text(encoding="utf-8"))

        _audit_workbench_tree(wb_root, trusted_w0_workbench)

        import core  # noqa: F401
        from core.sim.bimanual import Scene, state_hash as bimanual_state_hash
        from harness.native_contract_eval import SceneFactory
        from harness.pass1_loader import load_pass1_tracks_from_scene, load_video_tracks_from_scene
        from workbench.candidate import Candidate
        from workbench.context import WorkbenchContext
        from .cases import resolve_scene_visual_hooks

        scene = Scene(spec["clip_path"], spec["config_path"], spec["reference_path"])
        with np.load(pub_meta["start_state_npz"], allow_pickle=False) as st_z:
            start_state = np.asarray(st_z["integration_state"], dtype=np.float64).reshape(-1)
            native_step = int(st_z["native_step"])
            act_t0 = float(st_z["actual_time_s"])
            ref_t0 = float(st_z["reference_time_s"])

        scene.restore(start_state)
        if not np.array_equal(np.asarray(scene.snapshot(), dtype=np.float64).reshape(-1), start_state):
            raise RuntimeError(f"Fork start_state restore mismatch for case {cid}")
        start_sha = bimanual_state_hash(start_state)
        if start_sha != str(pub_meta["start_state_sha256"]):
            raise RuntimeError(f"Fork start_state digest mismatch for case {cid}")

        win_s = (float(pub_meta["reference_window_s"][0]), float(pub_meta["reference_window_s"][1]))
        state["fork_count"] += 1
        branch_dir = scratch / f"fork_{state['fork_count']:03d}_{cid}"
        branch_dir.mkdir(parents=True, exist_ok=True)

        in_metered_eval = [False]
        orig_scene_run = scene.run
        orig_scene_apply = scene.apply_compiled

        def _guarded_scene_run(*args: Any, **kwargs: Any) -> Any:
            if not in_metered_eval[0]:
                raise PermissionError("Direct unmetered simulation stepping is forbidden; use ctx.eval_native(...)")
            return orig_scene_run(*args, **kwargs)

        def _guarded_scene_apply(*args: Any, **kwargs: Any) -> Any:
            if not in_metered_eval[0]:
                raise PermissionError("Direct unmetered simulation stepping is forbidden; use ctx.eval_native(...)")
            return orig_scene_apply(*args, **kwargs)

        scene.run = _guarded_scene_run  # type: ignore[method-assign]
        scene.apply_compiled = _guarded_scene_apply  # type: ignore[method-assign]

        sf = SceneFactory(spec["clip_path"], spec["config_path"], spec["reference_path"])

        def _guarded_scene_factory(*args: Any, **kwargs: Any) -> Any:
            if not in_metered_eval[0]:
                raise PermissionError("Direct unmetered scene factory invocation is forbidden; use ctx.eval_native(...)")
            return sf(*args, **kwargs)

        raw_worker_eval = None
        worker_eval = None
        if spec.get("observer_path") and Path(spec["observer_path"]).is_file():
            from .eval_contract import build_research_contract_evaluator

            raw_worker_eval, _ev_meta = build_research_contract_evaluator(
                clip_path=spec["clip_path"],
                config_path=spec["config_path"],
                reference_path=spec["reference_path"],
                observer_path=spec["observer_path"],
                evaluation_contract_path=spec.get("evaluation_contract_path"),
                expected_evaluation_contract_sha256=spec.get("evaluation_contract_sha256"),
                expected_evaluation_contract_canonical_sha256=spec.get("evaluation_contract_canonical_sha256"),
                evaluation_contract_explicitly_none=(spec.get("evaluation_contract_status") == "explicitly_none"),
                start_state=start_state,
                start_step=native_step,
                window_s=win_s,
            )

            def _guarded_worker_eval(*args: Any, **kwargs: Any) -> Any:
                if not in_metered_eval[0]:
                    raise PermissionError("Direct unmetered worker evaluation is forbidden; use ctx.eval_native(...)")
                return raw_worker_eval(*args, **kwargs)

            worker_eval = _guarded_worker_eval

        cc = getattr(scene, "coupling_contract", None)
        pc = cc.get("phase_interaction_contract") if isinstance(cc, Mapping) else None
        ref_tracks = load_pass1_tracks_from_scene(scene) or None
        video_ref_tracks = load_video_tracks_from_scene(scene) or None
        rgb_resolver, staged_resolver, camera_track = resolve_scene_visual_hooks(
            scene, spec["clip_path"], spec["config_path"], spec["reference_path"]
        )

        ctx = WorkbenchContext(
            scene=scene,
            workspace_root=branch_dir / "workspace",
            batch_root=branch_dir / "batches",
            render_dir=branch_dir / "renders",
            window_s=win_s,
            base_source="pass1_ref",
            phase_contract=pc if isinstance(pc, Mapping) else None,
            ref_tracks=ref_tracks,
            staged_ref_tracks=ref_tracks,
            video_ref_tracks=video_ref_tracks,
            head_preview={
                "revision": 0,
                "start_ref": {
                    "native_step": native_step,
                    "actual_time_s": act_t0,
                    "reference_time_s": ref_t0,
                    "state_sha256": start_sha,
                },
            },
            start_state=start_state,
            start_state_digest=start_sha,
            scene_factory=_guarded_scene_factory,
            worker_eval_fn=worker_eval,
            rgb_resolver=rgb_resolver,
            staged_snapshot_resolver=staged_resolver,
            camera_track=camera_track,
        )
        ctx._research_mode = True
        if not np.array_equal(ctx._initial_state, start_state):
            ctx.close()
            raise RuntimeError(f"WorkbenchContext._initial_state diverged from checkpoint on {cid}")

        # Populate SSOT read-only ctx.meta['opening_summary'] matching Production Pass-2 structure.
        from harness.opening_contract_summary import (
            build_scene_hand_physics_cards,
            build_source_trust_summary,
            extract_compact_phases,
            format_opening_checkup_lines,
        )
        from harness.pass1_loader import resolve_hand_reference_provenance

        ref_prov_map: dict[str, Any] | None = None
        ref_p_str = spec.get("reference_path")
        if ref_p_str:
            import zipfile

            ref_p = Path(str(ref_p_str))
            if ref_p.is_file() and not ref_p.is_symlink():
                try:
                    with np.load(ref_p, allow_pickle=False) as rz:
                        if "hand_reference_provenance" in rz.files:
                            raw_hp = rz["hand_reference_provenance"]
                            raw_val = raw_hp.item() if getattr(raw_hp, "ndim", 0) == 0 else raw_hp
                            if isinstance(raw_val, (bytes, bytearray)):
                                raw_val = raw_val.decode("utf-8", errors="ignore")
                            ref_prov_map = {"hand_reference_provenance": str(raw_val)}
                except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
                    ref_prov_map = None
        hand_prov_fork = resolve_hand_reference_provenance(
            retarget=ref_prov_map,
            config_path=spec.get("config_path"),
            scene=scene,
        )
        source_trust_fork = build_source_trust_summary(hand_prov_fork)

        m_fork = ctx.model
        dt_fork = float(getattr(scene, "dt", float(m_fork.opt.timestep)))
        hand_chains_fork, physics_card_fork = build_scene_hand_physics_cards(m_fork, scene, dt_s=dt_fork)
        bound_objs = getattr(getattr(scene, "b", None), "objects", ()) or ()
        obj_ids_fork = [str(o["id"]) for o in bound_objs if isinstance(o, Mapping) and "id" in o]
        phases_fork, total_phases_fork, phases_trunc_fork = extract_compact_phases(
            pc if isinstance(pc, Mapping) else None
        )
        fork_opening: dict[str, Any] = {
            "schema": "trajectory.opening_summary.v1",
            "head_revision": 0,
            "task_clock": {
                "dt_s": dt_fork,
                "start_reference_s": float(win_s[0]),
                "task_end_reference_s": float(win_s[1]),
                "short_window_s": [float(win_s[0]), float(win_s[1])],
                "remaining_s": max(0.0, float(win_s[1]) - float(win_s[0])),
            },
            "source_trust": source_trust_fork,
            "objects": obj_ids_fork,
            "hand_chains": hand_chains_fork,
            "command_shapes": {
                "wrist_position_world_m": ["N", "H", 3],
                "wrist_quaternion_wxyz": ["N", "H", 4],
                "actuator_target": ["N", int(m_fork.nu)],
                "actual_time_s": ["N+1"],
                "reference_time_s": ["N+1"],
            },
            "physics_card": physics_card_fork,
            "acceptance_contract": _load_case_acceptance_contract(spec, pc if isinstance(pc, Mapping) else None),
            "phases": phases_fork,
            "total_phases": total_phases_fork,
            "phases_truncated": phases_trunc_fork,
            "baseline_eval": None,
        }
        fork_opening["opening_checkup_lines"] = format_opening_checkup_lines(fork_opening)
        if callable(getattr(ctx, "set_opening_summary", None)):
            ctx.set_opening_summary(fork_opening)

        orig_eval = ctx.eval_native
        default_ctrl_steps = int(pub_meta["n_control_steps"])
        from workbench.candidate import apply_tail_policy as _wb_apply_tail_policy
        from workbench.native_eval import (
            _coerce_candidate as _wb_coerce_candidate,
            _dense_digest as _wb_dense_digest,
            _slice_dense_to_window as _wb_slice_dense_to_window,
        )

        def _pure_str(v: Any) -> str:
            s = v if type(v) is str else str(v)
            return s if type(s) is str else str.__str__(s)

        def _pure_float(v: Any) -> float:
            if isinstance(v, bool):
                raise TypeError(f"Expected numeric float, got bool {v!r}")
            f = v if type(v) is float else float(v)
            return f if type(f) is float else float.__float__(f)

        def _pure_int(v: Any) -> int:
            if isinstance(v, bool):
                raise TypeError(f"Expected int, got bool {v!r}")
            i = v if type(v) is int else int(v)
            return i if type(i) is int else int.__int__(i)

        def _sanitize_pure_data(obj: Any, *, depth: int = 0) -> Any:
            if depth > 12:
                raise ValueError("Nested candidate data exceeds maximum depth")
            if obj is None:
                return None
            if isinstance(obj, bool):
                return bool(obj)
            if isinstance(obj, (int, np.integer)):
                return int(0 + int(obj))
            if isinstance(obj, (float, np.floating)):
                return float(0.0 + float(obj))
            if isinstance(obj, str):
                return f"{obj}"
            if isinstance(obj, np.ndarray):
                if obj.dtype == object:
                    raise ValueError("Object-dtype arrays are forbidden inside eval_native candidates")
                return np.array(obj, copy=True, subok=False)
            if isinstance(obj, Mapping):
                return {f"{k}": _sanitize_pure_data(v, depth=depth + 1) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_sanitize_pure_data(v, depth=depth + 1) for v in obj]
            raise TypeError(f"Unsupported custom type inside eval_native candidate payload: {type(obj).__name__}")

        def _metered_eval(
            X: Any,
            window_s: Any = None,
            stop_on_failure: bool = True,
            *,
            max_workers: int | None = None,
            ids: Any = None,
            label: str | None = None,
            top_k_materialize: int = 8,
        ) -> Any:
            """Strict metered eval_native wrapper: pure-builtin coercion, worktree write lock & exact reservation."""
            if in_metered_eval[0] or (active_eval_flag is not None and active_eval_flag[0]):
                raise PermissionError("Reentrant eval_native invocation is forbidden")
            if active_eval_flag is not None:
                active_eval_flag[0] = True
            try:
                if max_workers is not None:
                    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers <= 0:
                        raise ValueError(f"max_workers must be a positive int or None, got {max_workers!r}")
                    req_workers = min(eff_native_workers, _pure_int(max_workers))
                else:
                    req_workers = eff_native_workers

                clean_stop_on_failure = bool(stop_on_failure)
                clean_top_k = _pure_int(top_k_materialize)
                if clean_top_k < 0:
                    raise ValueError(f"top_k_materialize must be >= 0, got {clean_top_k!r}")
                clean_label = None if label is None else _pure_str(label)

                if window_s is not None:
                    w_seq = list(window_s)
                    if len(w_seq) != 2:
                        raise ValueError(f"window_s must be a 2-tuple (t0, t1), got length {len(w_seq)}")
                    w0, w1 = _pure_float(w_seq[0]), _pure_float(w_seq[1])
                    if not (math.isfinite(w0) and math.isfinite(w1)) or w1 <= w0:
                        raise ValueError(f"window_s must satisfy finite t0 < t1, got ({w0}, {w1})")
                    clean_window_s: tuple[float, float] | None = (w0, w1)
                else:
                    clean_window_s = None

                from workbench._primitives import EditOutcome as _EditOutcome

                def _unwrap_trusted_edit_outcome(obj: Any) -> Any:
                    if type(obj) is _EditOutcome:
                        return object.__getattribute__(obj, "cand")
                    return obj

                X_unwrapped = _unwrap_trusted_edit_outcome(X)
                is_single_item = isinstance(X_unwrapped, (Candidate, Mapping))
                items_list: list[Any] = [X_unwrapped] if is_single_item else [_unwrap_trusted_edit_outcome(it) for it in X_unwrapped]
                if not items_list:
                    raise ValueError("eval_native requires at least one candidate")

                if ids is not None:
                    raw_ids = list(ids)
                    if len(raw_ids) != len(items_list):
                        raise ValueError(
                            f"ids length {len(raw_ids)} does not match candidates length {len(items_list)}"
                        )
                    clean_ids: list[str] | None = [_pure_str(x) for x in raw_ids]
                else:
                    clean_ids = None

                slice_to_window = clean_window_s is not None
                eff_win = clean_window_s if clean_window_s is not None else (float(win_s[0]), float(win_s[1]))

                # Materialize pure-builtin Candidate copies BEFORE _audit_workbench_tree and BEFORE pre-reservation
                # so NO user object callback (__str__/__deepcopy__/__getitem__) can run inside orig_eval (R2 P0-1 & P1-2)!
                coerced_cands: list[Candidate] = []
                seen_in_batch: set[str] = set()
                planned_new_cands = 0
                planned_new_steps = 0
                batch_dups = 0
                for item in items_list:
                    tail_m = _pure_str(getattr(item, "tail_mode", "pass1_ref") or "pass1_ref")
                    cand_raw = _wb_coerce_candidate(item, window_s=eff_win, tail_mode=tail_m)
                    cand_w0 = _pure_float(cand_raw.window_s[0])
                    cand_w1 = _pure_float(cand_raw.window_s[1])
                    if not (math.isfinite(cand_w0) and math.isfinite(cand_w1)) or cand_w1 <= cand_w0:
                        raise ValueError(f"Candidate window_s must satisfy finite t0 < t1, got ({cand_w0}, {cand_w1})")
                    clean_dense = _sanitize_pure_data(dict(cand_raw.dense_commands))
                    clean_prov: dict[str, Any] = {}
                    if isinstance(cand_raw.provenance, Mapping):
                        clip_rep = cand_raw.provenance.get("clip_report")
                        if isinstance(clip_rep, Mapping) and "clipped_elements" in clip_rep:
                            clean_prov["clip_report"] = {"clipped_elements": _pure_int(clip_rep["clipped_elements"])}
                    clean_cand = Candidate(
                        base_cid=None if cand_raw.base_cid is None else _pure_str(cand_raw.base_cid),
                        tail_mode=_pure_str(cand_raw.tail_mode),
                        cut_time_s=_pure_float(cand_raw.cut_time_s),
                        window_s=(cand_w0, cand_w1),
                        start_state_digest=_pure_str(cand_raw.start_state_digest),
                        dense_commands=clean_dense,
                        edits=(),
                        generator_id=_pure_str(cand_raw.generator_id),
                        representation=_pure_str(cand_raw.representation),
                        provenance=clean_prov,
                        is_fitted=bool(cand_raw.is_fitted),
                    )
                    coerced_cands.append(clean_cand)
                    eff_cand_win = eff_win if slice_to_window else clean_cand.window_s
                    dense_raw = {
                        k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                        for k, v in clean_cand.dense_commands.items()
                    }
                    if slice_to_window:
                        dense_raw = _wb_slice_dense_to_window(dense_raw, eff_cand_win)
                    dense_eff = _wb_apply_tail_policy(dense_raw, eff_cand_win, clean_cand.tail_mode)
                    dig = _wb_dense_digest(dense_eff, eff_cand_win, clean_cand.tail_mode)
                    if dig in seen_in_batch:
                        batch_dups += 1
                        continue
                    seen_in_batch.add(dig)
                    planned_new_cands += 1
                    n_ctrl = (
                        int(np.asarray(dense_eff["actuator_target"]).shape[0])
                        if "actuator_target" in dense_eff
                        else default_ctrl_steps
                    )
                    planned_new_steps += max(0, n_ctrl)

                rem_steps_before = max(0, int(max_controlled_steps) - int(state["controlled_steps"]))
                rem_cands_before = max(0, int(max_candidates) - int(state["controlled_candidates"]))
                use_parallel = bool(req_workers > 1 and planned_new_cands >= 2)
                eff_workers_this = min(req_workers, planned_new_cands) if use_parallel else 1
                print(
                    f"[meter] planned_cands={planned_new_cands} (rem_before={rem_cands_before}) "
                    f"planned_steps={planned_new_steps} (rem_before={rem_steps_before}) "
                    f"window_s=[{eff_win[0]:.4f},{eff_win[1]:.4f}] stop_on_failure={clean_stop_on_failure} "
                    f"workers={eff_workers_this}",
                    flush=True,
                )
                # Unconditional worktree AST/integrity audit AFTER pure-builtin coercion & BEFORE eval/child spawn!
                _audit_workbench_tree(wb_root, trusted_w0_workbench)
                code_shas_at_eval = _snapshot_current_code_py_sha256s() if mode == "research" else {}

                if state["controlled_candidates"] + planned_new_cands > max_candidates:
                    raise RuntimeError(
                        f"Research/solve candidate budget exceeded (pre-reservation): "
                        f"{state['controlled_candidates'] + planned_new_cands} > {max_candidates} "
                        f"(planned={planned_new_cands}, remaining={rem_cands_before})"
                    )
                if state["controlled_steps"] + planned_new_steps > max_controlled_steps:
                    raise RuntimeError(
                        f"Controlled simulation step budget exceeded (pre-reservation): "
                        f"{state['controlled_steps'] + planned_new_steps} > {max_controlled_steps} "
                        f"(planned={planned_new_steps}, remaining={rem_steps_before})"
                    )
                if eff_cpu_timeout_s is not None and _aggregate_cpu_so_far_s() >= eff_cpu_timeout_s:
                    raise RuntimeError(
                        f"Research/solve aggregate CPU budget exceeded before eval: "
                        f"{_aggregate_cpu_so_far_s():.3f}s >= {eff_cpu_timeout_s:.3f}s"
                    )

                # Pre-deduct reservation AND flush trusted --meter-fd BEFORE running MuJoCo so crash/timeout NEVER erases spend!
                state["controlled_candidates"] += planned_new_cands
                state["controlled_steps"] += planned_new_steps
                _emit_meter(reserved_in_flight=True)

                pass_items: Any = coerced_cands[0] if is_single_item else coerced_cands
                ru_ev0 = resource.getrusage(resource.RUSAGE_SELF)
                in_metered_eval[0] = True
                br = None
                eval_failed = False
                try:
                    if use_parallel:
                        ctx._scene_factory = sf
                        ctx._worker_eval_fn = raw_worker_eval
                        ctx._native_pool_getter = _get_or_create_turn_pool
                    br = orig_eval(
                        pass_items,
                        window_s=clean_window_s,
                        max_workers=eff_workers_this,
                        ids=clean_ids,
                        label=clean_label,
                        top_k_materialize=clean_top_k,
                        stop_on_failure=clean_stop_on_failure,
                    )
                except BaseException:
                    eval_failed = True
                    state["accounting_incomplete"] = True
                    raise
                finally:
                    ctx._scene_factory = _guarded_scene_factory
                    ctx._worker_eval_fn = worker_eval
                    ctx._native_pool_getter = None
                    in_metered_eval[0] = False
                    ru_ev1 = resource.getrusage(resource.RUSAGE_SELF)
                    self_delta_cpu = max(0.0, (ru_ev1.ru_utime - ru_ev0.ru_utime) + (ru_ev1.ru_stime - ru_ev0.ru_stime))
                    batch_worker_cpu = None
                    actual_mode = "inline"
                    if br is not None:
                        ep = getattr(br, "effective_params", None)
                        st = ep.get("stage_timing") if isinstance(ep, Mapping) else None
                        st_cpu = st.get("cpu") if isinstance(st, Mapping) else None
                        st_meta = st.get("meta") if isinstance(st, Mapping) else None
                        if isinstance(st_cpu, Mapping):
                            wcs = st_cpu.get("worker_cpu_sum_s")
                            if isinstance(wcs, (int, float)) and not isinstance(wcs, bool) and math.isfinite(float(wcs)):
                                batch_worker_cpu = max(0.0, float(wcs))
                        if isinstance(st_meta, Mapping):
                            actual_mode = str(st_meta.get("parallel_mode") or "inline")
                            if actual_mode in ("persistent_pool", "process_pool"):
                                state["parallel_eval_batches"] += 1
                                state["max_parallel_workers_used"] = max(
                                    int(state["max_parallel_workers_used"]),
                                    int(eff_workers_this),
                                )
                    ran_in_child_pool = actual_mode in ("persistent_pool", "process_pool") and batch_worker_cpu is not None
                    if ran_in_child_pool:
                        state["child_eval_cpu_s"] += float(batch_worker_cpu)
                        state["eval_cpu_s"] += float(batch_worker_cpu)
                    else:
                        state["eval_cpu_s"] += self_delta_cpu
                    if eval_failed:
                        _emit_meter(reserved_in_flight=True)

                # Settle exact executed control intervals (initial state observation at t0 is NOT a control step!)
                from workbench.research_ext import canonical_controls_digest

                settled_digests: set[str] = set()
                actual_steps_this = 0
                ext_prod = state["ext_usage_sink"]["ext_candidate_digests_produced"]
                for row_i, r in enumerate(br.rows):
                    rdig = str(getattr(r, "compiled_digest", "") or getattr(r, "candidate_id", ""))
                    if rdig and rdig in settled_digests:
                        continue
                    if rdig:
                        settled_digests.add(rdig)
                    state["eval_seq_counter"] += 1
                    ctrl_dig = canonical_controls_digest(r)
                    if not ctrl_dig:
                        req_idxs = getattr(r, "requested_indices", None)
                        cand_idx = int(req_idxs[0]) if (req_idxs and len(req_idxs) > 0) else row_i
                        if 0 <= cand_idx < len(coerced_cands):
                            ctrl_dig = canonical_controls_digest(coerced_cands[cand_idx])
                    if ctrl_dig:
                        state["evaluated_candidate_digests"].add(ctrl_dig)
                        if ctrl_dig in ext_prod:
                            state["ext_candidate_digests_evaluated"].add(ctrl_dig)
                    if state["first_physics_pass_eval_seq"] is None and bool(getattr(r, "qualified", False)) and bool(getattr(r, "horizon_complete", False)):
                        # Strict full-window & non-accelerated clock check (sub-window or 1-step forged clock jump MUST NOT pass).
                        _dt_raw = ctx._static_meta.get("dt_s")
                        _dt_val = float(_dt_raw) if isinstance(_dt_raw, (int, float)) and math.isfinite(float(_dt_raw)) and float(_dt_raw) > 0.0 else 0.0
                        _step_tol = _dt_val + 1e-6
                        _rw = getattr(r, "window_s", None)
                        _mvt_raw = getattr(r, "max_valid_time_s", None)
                        _mvt_ok = (
                            isinstance(_mvt_raw, (int, float))
                            and not isinstance(_mvt_raw, bool)
                            and math.isfinite(float(_mvt_raw))
                            and float(_mvt_raw) >= float(win_s[1]) - _step_tol
                        )
                        _req_idxs = getattr(r, "requested_indices", None)
                        _c_idx = int(_req_idxs[0]) if (_req_idxs and len(_req_idxs) > 0) else row_i
                        _clock_ok = True
                        if 0 <= _c_idx < len(coerced_cands):
                            _cd_raw = coerced_cands[_c_idx]
                            _cd = getattr(_cd_raw, "dense_commands", _cd_raw)
                            if not isinstance(_cd, Mapping):
                                _clock_ok = False
                            else:
                                from workbench.native_eval import validate_dense_clock_invariants

                                _clk_err, _ = validate_dense_clock_invariants(
                                    _cd,
                                    dt_s=_dt_val if _dt_val > 0.0 else None,
                                    require_present=True,
                                )
                                if _clk_err is not None:
                                    _clock_ok = False
                                elif _dt_val > 0.0:
                                    _n_exec_ctrl = max(0, int(getattr(r, "native_steps", 0) or 0) - 1)
                                    _min_span_s = max(0.0, float(win_s[1]) - float(win_s[0]))
                                    if float(_n_exec_ctrl) * _dt_val < _min_span_s - _step_tol:
                                        _clock_ok = False
                        _covers_full = (
                            _mvt_ok
                            and _clock_ok
                            and isinstance(_rw, (list, tuple))
                            and len(_rw) == 2
                            and float(_rw[0]) <= float(win_s[0]) + _step_tol
                            and float(_rw[1]) >= float(win_s[1]) - _step_tol
                        )
                        if _covers_full:
                            state["first_physics_pass_eval_seq"] = int(state["eval_seq_counter"])
                    n_state_obs = max(0, int(getattr(r, "native_steps", 0) or 0))
                    actual_steps_this += max(0, n_state_obs - 1) if n_state_obs > 0 else 0
                    if rdig:
                        state["evaluated_digests"].add(rdig)

                n_unique_exec = int(getattr(br, "n_unique", len(settled_digests)) or 0)
                n_qual_batch = sum(1 for r in br.rows if bool(getattr(r, "qualified", False)))
                n_hc_batch = sum(1 for r in br.rows if bool(getattr(r, "horizon_complete", False)))
                mvt_vals = [
                    float(getattr(r, "max_valid_time_s"))
                    for r in br.rows
                    if isinstance(getattr(r, "max_valid_time_s", None), (int, float))
                    and math.isfinite(float(getattr(r, "max_valid_time_s")))
                ]
                best_mvt = round(max(mvt_vals), 4) if mvt_vals else None
                ff_conds: list[str] = []
                for r in br.rows:
                    ff = getattr(r, "first_failure", None)
                    if isinstance(ff, Mapping):
                        cstr = str(ff.get("condition_id") or ff.get("status") or "").split(":", 1)[0].strip()
                        if cstr:
                            ff_conds.append(cstr)
                state["eval_receipts"].append({
                    "case_id": str(case_id),
                    "window_s": [round(float(eff_win[0]), 4), round(float(eff_win[1]), 4)],
                    "n_candidates": len(items_list),
                    "n_unique": n_unique_exec,
                    "n_qualified": int(n_qual_batch),
                    "n_horizon_complete": int(n_hc_batch),
                    "best_max_valid_time_s": best_mvt,
                    "first_failure_conditions": ff_conds[:8],
                    "candidate_digests": sorted(settled_digests)[:8],
                    "code_file_sha256s_at_eval": code_shas_at_eval,
                })
                state["controlled_candidates"] += (n_unique_exec - planned_new_cands)
                state["controlled_steps"] += (actual_steps_this - planned_new_steps)
                state["dedup_skipped_candidates"] += max(batch_dups, max(0, len(items_list) - n_unique_exec))
                state["early_stopped_saved_steps"] += max(0, planned_new_steps - actual_steps_this)
                _emit_meter(reserved_in_flight=False)
                cpu_suffix = (
                    f" rem_cpu_s={max(0.0, eff_cpu_timeout_s - _aggregate_cpu_so_far_s()):.1f}"
                    if eff_cpu_timeout_s is not None
                    else ""
                )
                print(
                    f"[meter_done] mode={actual_mode} unique={n_unique_exec} steps={actual_steps_this}{cpu_suffix}",
                    flush=True,
                )
                if state["controlled_candidates"] > max_candidates:
                    raise RuntimeError(
                        f"Research/solve candidate budget exceeded: {state['controlled_candidates']} > {max_candidates}"
                    )
                if state["controlled_steps"] > max_controlled_steps:
                    raise RuntimeError(
                        f"Controlled simulation step budget exceeded: {state['controlled_steps']} > {max_controlled_steps}"
                    )
                if eff_cpu_timeout_s is not None and _aggregate_cpu_so_far_s() > eff_cpu_timeout_s:
                    raise RuntimeError(
                        f"Research/solve aggregate CPU budget exceeded across parallel workers: "
                        f"{_aggregate_cpu_so_far_s():.3f}s > {eff_cpu_timeout_s:.3f}s"
                    )
                return br
            finally:
                if active_eval_flag is not None:
                    active_eval_flag[0] = False

        ctx.eval_native = _metered_eval  # type: ignore[method-assign]
        if callable(getattr(ctx, "_lock_eval_native", None)):
            ctx._lock_eval_native()

        # Bind read-only unbiased visual primitives (native-res RGB + free-camera offscreen sim copy)
        from .cases import resolve_clip_video_path
        from .visual_primitives import decode_native_rgb_frame, render_free_sim_frame

        case_video_path = resolve_clip_video_path(spec["clip_path"], spec["config_path"])

        def _read_rgb(t_s: float) -> dict[str, Any]:
            return decode_native_rgb_frame(case_video_path, float(t_s), camera_track=camera_track)

        def _render_sim(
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
            source_size_wh: Sequence[int] | None = None,
        ) -> dict[str, Any]:
            eff_src_wh = source_size_wh
            if eff_src_wh is None and isinstance(camera_track, Mapping) and camera_track.get("size") is not None:
                eff_src_wh = camera_track["size"]
            return render_free_sim_frame(
                scene,
                ref=ref,
                t_s=float(t_s),
                lookat=lookat,
                distance=distance,
                azimuth=azimuth,
                elevation=elevation,
                fovy=fovy,
                cam_pose=cam_pose,
                K=K,
                width=int(width),
                height=int(height),
                collision=bool(collision),
                headlight_gain=headlight_gain,
                brightness_gain=brightness_gain,
                staged=bool(staged),
                staged_resolver=staged_resolver,
                source_size_wh=eff_src_wh,
                batch_root=ctx._batch_root,
            )

        ctx.read_rgb = _read_rgb  # type: ignore[attr-defined]
        ctx.render_sim = _render_sim  # type: ignore[attr-defined]
        # Bind per-context immutable ctx.ext registry strictly AFTER metered eval_native & visual hooks!
        # Arm A (empty desk) gets an empty registry; Arm B gets the AST-audited & sandbox-builtins frozen desk bundle.
        from workbench.research_ext import (
            bind_empty_extension_registry,
            bind_research_extension_bundle,
            compute_extension_bundle_digest,
        )

        eff_safe_b = safe_builtins_ref[0] if (safe_builtins_ref and safe_builtins_ref[0] is not None) else None
        if mode == "solve":
            # SSOT isolation (P0-1): in solve mode, ctx.ext binds EXCLUSIVELY to the read-only delivered
            # ext_bundle_dir (never Solver's writable desk/), preventing scratch desk/*.py from crashing
            # lab.fork(), polluting ext telemetry, or tampering with delivered extensions!
            ext_has_entries = bool(ext_bundle is not None and ext_bundle.is_dir() and any(ext_bundle.iterdir()))
            if ext_has_entries and ext_bundle is not None:
                compute_extension_bundle_digest(ext_bundle)
            has_ext_py = bool(
                ext_bundle is not None
                and ext_bundle.is_dir()
                and any(
                    p.is_file() and not p.is_symlink() and p.suffix == ".py" and not p.stem.startswith("_")
                    for p in ext_bundle.iterdir()
                )
            )
            if has_ext_py and ext_bundle is not None:
                bind_research_extension_bundle(
                    ctx,
                    bundle_dir=ext_bundle,
                    usage_sink=state["ext_usage_sink"],
                    enforce_ast_audit=True,
                    restricted_builtins=eff_safe_b,
                )
            else:
                bind_empty_extension_registry(ctx, usage_sink=state["ext_usage_sink"])
        else:
            has_top_py = bool(
                desk is not None
                and desk.is_dir()
                and any(
                    p.is_file() and not p.is_symlink() and p.suffix == ".py" and not p.stem.startswith("_")
                    for p in desk.iterdir()
                )
            )
            if has_top_py and desk is not None:
                try:
                    bind_research_extension_bundle(
                        ctx,
                        bundle_dir=desk,
                        usage_sink=state["ext_usage_sink"],
                        enforce_ast_audit=True,
                        restricted_builtins=eff_safe_b,
                    )
                except Exception as ext_exc:
                    state["ext_usage_sink"]["ext_load_error"] = f"{type(ext_exc).__name__}: {ext_exc}"[:240]
                    bind_empty_extension_registry(ctx, usage_sink=state["ext_usage_sink"])
            else:
                bind_empty_extension_registry(ctx, usage_sink=state["ext_usage_sink"])

        # V3.2: Bind read-only physical-fingerprint skills registry (`ctx.skills`) right after `ctx.ext`!
        # In solve mode, binds strictly to read-only `ext_bundle` (never Solver's writable desk/);
        # in research mode, binds to `desk` with non-fatal load_error capture so draft edits never break fork().
        from workbench.research_skills import (
            bind_empty_skills_registry,
            bind_research_skills_bundle,
        )

        if mode == "solve":
            ext_skills_path = (ext_bundle / "skills") if ext_bundle is not None else None
            has_ext_skills = bool(
                ext_bundle is not None
                and ext_skills_path is not None
                and (ext_skills_path.exists() or ext_skills_path.is_symlink())
                and (
                    ext_skills_path.is_symlink()
                    or not ext_skills_path.is_dir()
                    or any(ext_skills_path.iterdir())
                )
            )
            if has_ext_skills and ext_bundle is not None:
                bind_research_skills_bundle(
                    ctx,
                    bundle_dir=ext_bundle,
                    w1_dir=wb_root,
                    usage_sink=state["skills_usage_sink"],
                    enforce_audit=True,
                )
            else:
                bind_empty_skills_registry(ctx, usage_sink=state["skills_usage_sink"])
        else:
            desk_skills_path = (desk / "skills") if desk is not None else None
            has_desk_skills = bool(
                desk is not None
                and desk_skills_path is not None
                and not desk_skills_path.is_symlink()
                and desk_skills_path.is_dir()
                and any(
                    p.is_file() and not p.is_symlink() and p.suffix == ".md"
                    for p in desk_skills_path.iterdir()
                )
            )
            if has_desk_skills and desk is not None:
                try:
                    bind_research_skills_bundle(
                        ctx,
                        bundle_dir=desk,
                        w1_dir=wb_root,
                        usage_sink=state["skills_usage_sink"],
                        enforce_audit=True,
                    )
                except (PermissionError, ValueError, TypeError, OSError, KeyError, RuntimeError) as sk_exc:
                    state["skills_usage_sink"]["skills_load_error"] = f"{type(sk_exc).__name__}: {sk_exc}"[:240]
                    bind_empty_skills_registry(ctx, usage_sink=state["skills_usage_sink"])
            else:
                bind_empty_skills_registry(ctx, usage_sink=state["skills_usage_sink"])
        if getattr(ctx, "_kin", None) is not None:
            from workbench.sandbox import _FORBIDDEN_MODULE_ATTRS, _is_safe_attr_name, wrap_module_proxy

            def _kin_safe_attr(attr_name: Any) -> bool:
                return _is_safe_attr_name(attr_name) and attr_name != "eval_native_batch" and attr_name not in _FORBIDDEN_MODULE_ATTRS

            ctx._kin = _KinUsageProxy(  # type: ignore[assignment]
                ctx._kin,
                state["kin_attrs_accessed"],
                state["kin_methods_called"],
                allow_mod_fn=lambda _m: False,
                allow_attr_fn=_kin_safe_attr,
                wrap_mod_fn=wrap_module_proxy,
            )
        if callable(getattr(ctx, "help", None)):
            _orig_help = ctx.help

            def _tracked_help(topic: str | None = None, *, search: str | None = None) -> str:
                state["help_query_count"] += 1
                t_s = str(topic).strip() if topic is not None and str(topic).strip() else ""
                s_s = str(search).strip() if search is not None and str(search).strip() else ""
                if t_s and s_s:
                    q_tok = f"{t_s}|search={s_s}"[:64]
                elif t_s:
                    q_tok = t_s[:64]
                elif s_s:
                    q_tok = f"search={s_s}"[:64]
                else:
                    q_tok = "<root>"
                if len(state["help_queries"]) < 64:
                    state["help_queries"].append(q_tok)
                return _orig_help(topic=topic, search=search)

            ctx.help = _tracked_help  # type: ignore[method-assign]
        state["open_contexts"].append(ctx)
        return ctx

    def _extract_controls_payload(ref_obj: Any) -> dict[str, np.ndarray] | None:
        from workbench._primitives import EditOutcome as _EditOutcome
        from workbench.candidate import Candidate, RolloutResult

        if type(ref_obj) is _EditOutcome:
            ref_obj = object.__getattribute__(ref_obj, "cand")
        if isinstance(ref_obj, RolloutResult):
            dense_obj: Any = ref_obj.as_candidate().dense_commands
        elif isinstance(ref_obj, Candidate):
            dense_obj = ref_obj.dense_commands
        elif isinstance(ref_obj, Mapping):
            dense_obj = ref_obj
        else:
            return None
        req_keys = ("wrist_position_world_m", "wrist_quaternion_wxyz", "actuator_target", "actual_time_s", "reference_time_s")
        if not all(k in dense_obj for k in req_keys):
            return None
        arrs = {
            "wrist_position_world_m": np.ascontiguousarray(dense_obj["wrist_position_world_m"], dtype="<f4"),
            "wrist_quaternion_wxyz": np.ascontiguousarray(dense_obj["wrist_quaternion_wxyz"], dtype="<f4"),
            "actuator_target": np.ascontiguousarray(dense_obj["actuator_target"], dtype="<f4"),
            "actual_time_s": np.ascontiguousarray(dense_obj["actual_time_s"], dtype="<f8"),
            "reference_time_s": np.ascontiguousarray(dense_obj["reference_time_s"], dtype="<f8"),
        }
        if "control_valid" in dense_obj and dense_obj["control_valid"] is not None:
            arrs["control_valid"] = np.ascontiguousarray(dense_obj["control_valid"])
        return arrs

    def _resolve_selected_desk_assets(inc_norm: Any) -> list[dict[str, Any]]:
        if desk_dir is None or not Path(desk_dir).is_dir() or inc_norm is None:
            return []
        desk_p = Path(desk_dir).resolve()
        all_files: dict[str, Path] = {}
        for fp in sorted(desk_p.rglob("*")):
            if "__pycache__" in fp.parts or fp.suffix in (".pyc", ".pyo") or fp.is_symlink() or not fp.is_file():
                continue
            all_files[fp.relative_to(desk_p).as_posix()] = fp

        picked: list[str] = []
        if inc_norm in ("*", ".") or inc_norm == ["*"] or inc_norm == ["."]:
            picked = sorted(all_files.keys())
        elif isinstance(inc_norm, (list, tuple)):
            seen_p: set[str] = set()
            for item in inc_norm:
                rel = str(item or "").strip().lstrip("/")
                if rel.startswith("desk/"):
                    rel = rel[len("desk/"):]
                if not rel or ".." in Path(rel).parts:
                    continue
                if rel in ("*", "."):
                    seen_p.update(all_files.keys())
                elif rel in all_files:
                    seen_p.add(rel)
                else:
                    prefix = rel.rstrip("/") + "/"
                    seen_p.update(k for k in all_files if k.startswith(prefix))
            picked = sorted(seen_p)

        out_assets: list[dict[str, Any]] = []
        for rel in picked:
            fp = all_files[rel]
            raw_b = fp.read_bytes()
            is_empty = len(raw_b) == 0
            if not is_empty:
                try:
                    is_empty = len(raw_b.decode("utf-8").strip()) == 0
                except UnicodeDecodeError:
                    is_empty = False
            out_assets.append({
                "rel_path": rel,
                "sha256": hashlib.sha256(raw_b).hexdigest(),
                "bytes": len(raw_b),
                "is_empty": bool(is_empty),
            })
        return out_assets

    def _submit(
        ref: Any = None,
        *,
        include: Sequence[str] | str | None = None,
        include_workbench: bool | None = None,
        deliver: bool = True,
        track: str | None = None,
        case_id: str | None = None,
        summary: str = "",
        findings: Sequence[str] = (),
    ) -> dict[str, Any]:
        if mode == "research":
            valid_tracks = ("dev_candidate", "method_workbench", "negative_finding", "combined")
            norm_track_raw = str(track or "").strip().lower() or None
            if norm_track_raw is not None and norm_track_raw not in valid_tracks:
                raise ValueError(f"Unsupported lab.submit track {track!r}; expected one of {valid_tracks}")

            # Legacy compatibility: extract include / include_workbench from ref dict when passed via ref={"include": ...}
            ref_legacy_method = (
                isinstance(ref, Mapping)
                and ("include" in ref or "include_workbench" in ref)
                and _extract_controls_payload(ref) is None
            )
            eff_include_arg = ref.get("include") if (include is None and ref_legacy_method) else include
            eff_inc_wb_arg = ref.get("include_workbench") if (include_workbench is None and ref_legacy_method) else include_workbench

            inc_norm: Any = eff_include_arg
            if isinstance(eff_include_arg, (list, tuple, set)):
                inc_norm = [str(x) for x in eff_include_arg]
            elif isinstance(eff_include_arg, str):
                inc_norm = [eff_include_arg] if eff_include_arg not in ("*", ".") else eff_include_arg

            sub_path = scratch / "RESEARCH_SUBMISSION.json"
            prev_doc: dict[str, Any] = {}
            prev_dev_cands: list[dict[str, Any]] = []
            prev_method: dict[str, Any] | None = None
            prev_neg_findings: list[dict[str, Any]] = []
            if sub_path.is_file() and not sub_path.is_symlink():
                try:
                    loaded_doc = json.loads(sub_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_doc, Mapping):
                        prev_doc = dict(loaded_doc)
                except Exception:
                    prev_doc = {}

            if isinstance(prev_doc.get("dev_candidates"), list):
                for x in prev_doc["dev_candidates"]:
                    if not isinstance(x, Mapping):
                        continue
                    x_cid = str(x.get("case_id") or "")
                    x_npz = str(x.get("controls_npz") or "")
                    if x_cid not in allowed or not x_npz:
                        continue
                    try:
                        checked_p = assert_path_within(scratch, x_npz)
                        if checked_p.is_file() and not checked_p.is_symlink() and checked_p.suffix.lower() == ".npz":
                            prev_dev_cands.append({**dict(x), "controls_npz": str(checked_p)})
                    except Exception:
                        continue

            if isinstance(prev_doc.get("method_deliverable"), Mapping):
                prev_method = dict(prev_doc["method_deliverable"])
            elif prev_doc.get("track") in ("method_workbench", "combined") and prev_doc.get("deliver") is not False:
                if prev_doc.get("include") is not None or prev_doc.get("include_workbench") is True:
                    prev_method = {
                        "deliver": True,
                        "withdrawn": False,
                        "include": prev_doc.get("include"),
                        "include_workbench": bool(prev_doc.get("include_workbench") is True),
                        "selected_assets": _resolve_selected_desk_assets(prev_doc.get("include")),
                        "summary": str(prev_doc.get("summary") or ""),
                    }

            if isinstance(prev_doc.get("negative_findings"), list):
                for nf in prev_doc["negative_findings"]:
                    if isinstance(nf, Mapping):
                        prev_neg_findings.append({
                            "summary": str(nf.get("summary") or ""),
                            "findings": [str(f) for f in (nf.get("findings") or ())],
                        })
            elif prev_doc.get("track") == "negative_finding" or prev_doc.get("deliver") is False:
                nf_sum = str(prev_doc.get("summary") or "")
                nf_list = [str(f) for f in (prev_doc.get("findings") or ())]
                if nf_sum or nf_list:
                    prev_neg_findings.append({"summary": nf_sum, "findings": nf_list})

            ctrl_arrs = _extract_controls_payload(ref) if ref is not None else None
            dev_candidates = list(prev_dev_cands)
            new_dev_entry: dict[str, Any] | None = None
            if ctrl_arrs is not None:
                target_cid = str(
                    case_id
                    or (state["opened_cases"][-1] if state["opened_cases"] else (next(iter(allowed.keys())) if allowed else "dev"))
                )
                if target_cid not in allowed:
                    raise PermissionError(f"dev_candidate case_id {target_cid!r} is not authorized; allowed={sorted(allowed.keys())}")
                safe_cid = re.sub(r"[^A-Za-z0-9_.-]+", "_", target_cid).strip("._-") or "dev"
                ctrl_path = scratch / f"DEV_CANDIDATE_{safe_cid}.npz"
                np.savez(ctrl_path, **ctrl_arrs)
                c_sha = hashlib.sha256(ctrl_path.read_bytes()).hexdigest()
                pub_meta_c = json.loads(Path(allowed[target_cid]["public_case_json"]).read_text(encoding="utf-8"))
                new_dev_entry = {
                    "case_id": target_cid,
                    "controls_npz": str(ctrl_path),
                    "controls_sha256": c_sha,
                    "start_state_sha256": pub_meta_c.get("start_state_sha256"),
                    "native_step": int(pub_meta_c.get("native_step", 0)),
                    "n_control_steps": int(ctrl_arrs["actuator_target"].shape[0]),
                    "actual_window_s": [round(float(ctrl_arrs["actual_time_s"][0]), 6), round(float(ctrl_arrs["actual_time_s"][-1]), 6)],
                    "reference_window_s": [round(float(ctrl_arrs["reference_time_s"][0]), 6), round(float(ctrl_arrs["reference_time_s"][-1]), 6)],
                    "scope": "local_branch_window",
                    "summary": str(summary),
                }
                dev_candidates = [
                    x for x in dev_candidates
                    if not (
                        x.get("case_id") == target_cid
                        or (
                            x.get("controls_sha256") == c_sha
                            and x.get("start_state_sha256") == new_dev_entry["start_state_sha256"]
                        )
                    )
                ]
                dev_candidates.append(new_dev_entry)

            norm_track = norm_track_raw
            if norm_track == "combined" and not deliver:
                raise ValueError("lab.submit(track='combined', deliver=False) is ambiguous; withdraw method_workbench explicitly or submit dev_candidate/negative_finding separately")
            if norm_track is None:
                if not deliver:
                    norm_track = "negative_finding"
                elif new_dev_entry is not None and inc_norm is None and eff_inc_wb_arg is None:
                    norm_track = "dev_candidate"
                elif new_dev_entry is not None and (inc_norm is not None or eff_inc_wb_arg is True):
                    norm_track = "combined"
                elif inc_norm is not None or eff_inc_wb_arg is not None:
                    norm_track = "method_workbench"
                else:
                    # Note-only lab.submit(summary=..., findings=[...]) with no ref/include/include_workbench:
                    # preserve any existing method_deliverable untouched instead of silently clearing it!
                    norm_track = "method_workbench"

            eff_summary = str(summary or (ref if isinstance(ref, str) else ""))
            eff_findings = [str(x) for x in (findings or ())]

            # Orthogonal persistence: method_deliverable, dev_candidates, and negative_findings NEVER implicitly wipe one another!
            method_deliverable = prev_method
            negative_findings = list(prev_neg_findings)

            if norm_track == "negative_finding":
                nf_rec = {"summary": eff_summary, "findings": eff_findings}
                if (nf_rec["summary"] or nf_rec["findings"]) and not any(
                    x.get("summary") == nf_rec["summary"] and list(x.get("findings") or ()) == nf_rec["findings"]
                    for x in negative_findings
                ):
                    negative_findings.append(nf_rec)
            elif norm_track == "method_workbench" and not deliver:
                # Explicit method withdrawal ONLY when caller specifies track="method_workbench" and deliver=False
                method_deliverable = {
                    "deliver": False,
                    "withdrawn": True,
                    "include": [],
                    "include_workbench": False,
                    "selected_assets": [],
                    "summary": eff_summary,
                }
            elif norm_track in ("method_workbench", "combined"):
                has_explicit_method_args = (inc_norm is not None) or (eff_inc_wb_arg is not None)
                if has_explicit_method_args or prev_method is None:
                    # Explicit opt-in for workbench edits: omitted include_workbench ALWAYS defaults to False (never pulls stale diffs!)
                    eff_inc_wb = bool(eff_inc_wb_arg is True)
                    method_deliverable = {
                        "deliver": True,
                        "withdrawn": False,
                        "include": inc_norm,
                        "include_workbench": eff_inc_wb,
                        "selected_assets": _resolve_selected_desk_assets(inc_norm),
                        "summary": eff_summary,
                    }

            # Keep top-level mirrors consistent with active method_deliverable (never clobbered by dev_candidate or negative_finding)
            top_include = method_deliverable.get("include") if (isinstance(method_deliverable, Mapping) and method_deliverable.get("deliver") is True) else None
            top_inc_wb = bool(method_deliverable.get("include_workbench") is True) if (isinstance(method_deliverable, Mapping) and method_deliverable.get("deliver") is True) else False
            top_deliver = bool(isinstance(method_deliverable, Mapping) and method_deliverable.get("deliver") is True)

            sub_doc: dict[str, Any] = {
                "schema": "trajectory.research_submission.v3",
                "kind": "research_submission",
                "track": norm_track,
                "deliver": top_deliver,
                "summary": eff_summary,
                "findings": eff_findings,
                "include": top_include,
                "include_workbench": top_inc_wb,
                "method_deliverable": method_deliverable,
                "dev_candidates": dev_candidates,
                "negative_findings": negative_findings,
                "ref": ref if isinstance(ref, (str, dict, list, type(None))) and ctrl_arrs is None else (
                    {"dev_candidate_case_id": new_dev_entry["case_id"]} if new_dev_entry is not None else str(type(ref).__name__)
                ),
            }
            sub_path.write_text(json.dumps(sub_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            state["submission"] = sub_doc
            ret: dict[str, Any] = {
                "accepted": True,
                "kind": "research_submission",
                "track": norm_track,
                "path": str(sub_path),
                "has_method_selection": bool(top_deliver and (top_include or top_inc_wb)),
                "dev_candidate_count": len(dev_candidates),
                "negative_finding_count": len(negative_findings),
            }
            if new_dev_entry is not None:
                ret["dev_candidate"] = new_dev_entry
            return ret

        ctrl_arrs = _extract_controls_payload(ref)
        if ctrl_arrs is None:
            if ref is None:
                raise TypeError("lab.submit in solve mode requires a Candidate, RolloutResult, or dense controls dict")
            raise ValueError("Submitted controls missing required arrays or invalid type for solve mode")

        ctrl_path = scratch / "SUBMITTED_CONTROLS.npz"
        np.savez(ctrl_path, **ctrl_arrs)
        from workbench.research_ext import canonical_controls_digest

        sub_ctrl_dig = canonical_controls_digest(ctrl_arrs)
        if sub_ctrl_dig:
            already_sub = sub_ctrl_dig in state["submitted_candidate_digests"]
            state["submitted_candidate_digests"].add(sub_ctrl_dig)
            if not already_sub and sub_ctrl_dig in state["ext_usage_sink"]["ext_candidate_digests_produced"]:
                state["ext_candidate_submitted_count"] += 1
        sub_doc = {
            "kind": "solve_submission",
            "case_id": str(case_id or (state["opened_cases"][-1] if state["opened_cases"] else next(iter(allowed.keys())))),
            "controls_npz": str(ctrl_path),
            "controls_sha256": hashlib.sha256(ctrl_path.read_bytes()).hexdigest(),
            "n_control_steps": int(ctrl_arrs["actuator_target"].shape[0]),
            "n_clock_points": int(ctrl_arrs["reference_time_s"].shape[0]),
            "summary": str(summary),
        }
        sub_path = scratch / "SOLVE_SUBMISSION.json"
        sub_path.write_text(json.dumps(sub_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        state["submission"] = sub_doc
        ret_solve: dict[str, Any] = {"accepted": True, "kind": "solve_submission", "controls_npz": str(ctrl_path)}
        # White-box read-only posture summary (SSOT review_rollout, zero extra rollout, never pollutes telemetry or blocks submission)
        _prev_kin_attrs = set(state["kin_attrs_accessed"])
        _prev_kin_methods = set(state["kin_methods_called"])
        try:
            from workbench.candidate import RolloutResult as _RolloutResult

            if isinstance(ref, _RolloutResult) and state["open_contexts"]:
                # Match the context owning ref.batch_ref (fall back to most recent context)
                row_bref = str(getattr(ref, "batch_ref", "") or "")
                ctx_live = state["open_contexts"][-1]
                if row_bref:
                    for cand_ctx in reversed(state["open_contexts"]):
                        b_root = getattr(cand_ctx, "_batch_root", None)
                        if b_root is not None and (Path(b_root) / row_bref).exists():
                            ctx_live = cand_ctx
                            break
                raw_kin = getattr(getattr(ctx_live, "_kin", None), "_target", None) or getattr(ctx_live, "_kin", None)
                if raw_kin is not None and callable(getattr(raw_kin, "review_rollout", None)):
                    ref_ts = ctrl_arrs["reference_time_s"]
                    t_end_obs = float(ref_ts[-1])
                    obs_max_t = getattr(ref, "max_valid_time_s", None)
                    if obs_max_t is not None and math.isfinite(float(obs_max_t)):
                        t_end_obs = min(t_end_obs, float(obs_max_t))
                    t_win = (float(ref_ts[0]), t_end_obs)
                    if t_win[1] > t_win[0]:
                        hand_sides = [str(h["side"]) for h in (ctx_live.meta.get("hands") or ()) if isinstance(h, Mapping) and h.get("side")]
                        posture_by_side: dict[str, Any] = {}
                        for hside in hand_sides:
                            rv = raw_kin.review_rollout(ref, hside, t_win, n_samples=25)
                            c_rev = rv.get("chain_tip_review") or {}
                            worst_ch = None
                            worst_mm = -1.0
                            worst_ts = None
                            for cid_k, cval in c_rev.items():
                                if isinstance(cval, Mapping):
                                    pk = float(cval.get("peak_mm") or 0.0)
                                    if pk > worst_mm:
                                        worst_mm = pk
                                        worst_ch = str(cid_k)
                                        worst_ts = cval.get("peak_t_s")
                            posture_by_side[hside] = {
                                "wrist_pos_peak_mm": (rv.get("wrist_pos_mm") or {}).get("peak"),
                                "wrist_rot_peak_deg": (rv.get("wrist_rot_deg") or {}).get("peak"),
                                "posture_peak_mm": (rv.get("posture_mm") or {}).get("peak"),
                                "worst_chain": worst_ch,
                                "worst_chain_peak_mm": round(worst_mm, 1) if worst_mm >= 0.0 else None,
                                "worst_chain_t_s": worst_ts,
                            }
                        if posture_by_side:
                            ret_solve["posture_review"] = posture_by_side
        except Exception:
            pass
        finally:
            state["kin_attrs_accessed"].clear()
            state["kin_attrs_accessed"].update(_prev_kin_attrs)
            state["kin_methods_called"].clear()
            state["kin_methods_called"].update(_prev_kin_methods)
        return ret_solve

    def _attach_image(rel_path: str, *, caption: str = "") -> dict[str, Any]:
        """Attach a rendered PNG/JPEG plot from scratch/ or desk/ for visual inspection on the next turn."""
        raw = str(rel_path or "").strip().lstrip("/")
        if raw.startswith("scratch/"):
            target = assert_path_within(scratch, raw[len("scratch/"):])
        elif raw.startswith("desk/"):
            if desk is None:
                raise PermissionError(f"Root 'desk' is not mounted for attach_image: {rel_path}")
            target = assert_path_within(desk, raw[len("desk/"):])
        else:
            target = assert_path_within(scratch, raw)
        if not target.is_file() or target.is_symlink():
            raise FileNotFoundError(f"Image not found under scratch/ or desk/: {rel_path}")
        blob = target.read_bytes()
        if len(blob) > 2 * 1024 * 1024:
            raise ValueError(f"Attached image exceeds 2 MiB limit: {rel_path}")
        if blob[:8] == b"\x89PNG\r\n\x1a\n":
            mime = "image/png"
        elif blob[:2] == b"\xff\xd8":
            mime = "image/jpeg"
        else:
            raise ValueError(f"Unsupported image format (must be PNG or JPEG): {rel_path}")
        img_sha = hashlib.sha256(blob).hexdigest()
        state["attached_images"].append({
            "artifact_id": f"attached_{len(state['attached_images']):02d}_{img_sha[:8]}",
            "mimeType": mime,
            "data": base64.b64encode(blob).decode("ascii"),
            "sha256": img_sha,
            "caption": str(caption)[:200],
            "path": raw,
            "times_s": [],
        })
        return {"attached": True, "path": rel_path, "sha256": img_sha, "bytes": len(blob)}

    proxy = _ImmutableProxy({
        "list_cases": _list_cases,
        "open": _open,
        "fork": _fork,
        "budget_status": _budget_status,
        "submit": _submit,
        "attach_image": _attach_image,
    })
    return proxy, state


def _collect_wire_images(
    contexts: Sequence[Any],
    attached_images: Sequence[Mapping[str, Any]] = (),
    *,
    max_images: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    all_imgs: list[dict[str, Any]] = []
    for ctx in contexts:
        for rec in getattr(ctx, "_receipts", ()) or ():
            chunks = getattr(rec, "wire_chunks", None) or ()
            for ci, ch in enumerate(chunks):
                b64 = ch.get("wire_b64") if isinstance(ch, Mapping) else None
                if isinstance(b64, str) and b64:
                    all_imgs.append({
                        "artifact_id": f"{getattr(rec, 'artifact_id', '')}#chunk{ci}",
                        "mimeType": str(ch.get("wire_mime_type") or "image/jpeg"),
                        "data": b64,
                        "sha256": hashlib.sha256(base64.b64decode(b64)).hexdigest(),
                        "times_s": list(ch.get("times_s") or ()),
                    })
    for ai in attached_images:
        all_imgs.append(dict(ai))
    cap = max(0, int(max_images))
    return all_imgs[:cap], len(all_imgs)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--result-fd", type=int, default=None)
    ap.add_argument("--meter-fd", type=int, default=None)
    args, _ = ap.parse_known_args(argv)

    # Prevent spawned worker subprocesses from inheriting trusted IPC fds (P2-4)
    if args.result_fd is not None:
        os.set_inheritable(int(args.result_fd), False)
    meter_fd_int = int(args.meter_fd) if args.meter_fd is not None else None
    if meter_fd_int is not None:
        os.set_inheritable(meter_fd_int, False)

    def _write_meter_sidecar(doc: Mapping[str, Any]) -> None:
        if meter_fd_int is None:
            return
        try:
            # Append-only single-write JSONL line (eliminates seek/truncate SIGKILL race, P1-4!)
            raw = (json.dumps(dict(doc), ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            os.write(meter_fd_int, raw)
        except Exception:
            pass

    req = json.loads(sys.stdin.read())
    t0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ru_child0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    from workbench.timing import StageTimer

    worker_timer = StageTimer(
        expected_stages=("bootstrap_and_audit_s", "exec_code_s", "collect_and_teardown_s"),
    )

    with worker_timer.stage("bootstrap_and_audit_s"):
        apply_resource_limits(
            cpu_seconds=req.get("cpu_timeout_s"),
            fsize_bytes=req.get("fsize_limit_bytes"),
        )
        landlock_abi = 0
        if bool(req.get("enforce_landlock", False)):
            landlock_abi = apply_linux_landlock(
                ro_roots=req.get("ro_roots") or (),
                rw_roots=req.get("rw_roots") or (),
                include_system=True,
            )

        wb_root = Path(req["workbench_root"]).resolve()
        trusted_w0_workbench = req.get("trusted_w0_workbench") or {}
        # Load trusted system scientific libs AND audit wb_root top-level + workbench/ BEFORE putting wb_root on sys.path (R10G-P0-1)!
        import mujoco
        from scipy.spatial.transform import Rotation

        _audit_workbench_tree(wb_root, trusted_w0_workbench)

        # Under Landlock, strip the pre-Landlock REPO_ROOT tail bootstrap entry (using normpath, NOT resolve,
        # so symlinked pkg_bridge/pass1 stays intact!) so spawned children strictly use wb_root + pkg_bridge.
        blocked_bootstrap: set[str] = set()
        if bool(req.get("enforce_landlock", False)):
            repo_root_p = Path(__file__).resolve().parents[2]
            blocked_bootstrap = {
                os.path.normpath(str(repo_root_p)),
                os.path.normpath(str(repo_root_p / "pass1")),
            }
        sys.path[:] = [str(wb_root)] + [
            p for p in sys.path if p and os.path.normpath(p) != os.path.normpath(str(wb_root)) and os.path.normpath(p) not in blocked_bootstrap
        ]
        cur_pp = os.environ.get("PYTHONPATH", "")
        pp_parts = [
            p for p in cur_pp.split(os.pathsep)
            if p and os.path.normpath(p) != os.path.normpath(str(wb_root)) and os.path.normpath(p) not in blocked_bootstrap
        ]
        os.environ["PYTHONPATH"] = os.pathsep.join([str(wb_root), *pp_parts])
        for mod_name in list(sys.modules.keys()):
            if mod_name == "workbench" or mod_name.startswith("workbench."):
                del sys.modules[mod_name]

        import workbench
        from workbench.kinematics_math import Pose

        loaded_wb_path = Path(workbench.__file__).resolve()
        try:
            loaded_wb_path.relative_to(wb_root)
        except ValueError as exc:
            raise RuntimeError(f"Workbench import isolation violated: loaded {loaded_wb_path}, expected under {wb_root}") from exc

        scratch_dir = Path(req["scratch_dir"]).resolve()
        scratch_dir.mkdir(parents=True, exist_ok=True)
        read_roots = {k: Path(v) for k, v in (req.get("read_roots") or {}).items()}
        write_roots = {k: Path(v) for k, v in (req.get("write_roots") or {}).items()}
        desk_path = read_roots.get("desk")
        # Never add desk_path to sys.path: _SandboxMetaFinder is the SOLE loader for desk/*.py (R10F-P1-1)!

        active_eval_flag: list[bool] = [False]
        safe_builtins_ref: list[dict[str, Any] | None] = [None]
        files_proxy, file_accesses = _create_scoped_files_api(
            read_roots=read_roots,
            write_roots=write_roots,
            active_eval_flag=active_eval_flag,
            trusted_w0_workbench=trusted_w0_workbench,
        )
        lab_proxy, lab_state = _create_research_lab_api(
            mode=str(req.get("mode") or "research"),
            allowed_cases=req.get("allowed_cases") or {},
            scratch_dir=scratch_dir,
            desk_dir=desk_path,
            ext_bundle_dir=Path(req["ext_bundle_dir"]) if req.get("ext_bundle_dir") else None,
            wb_root=wb_root,
            trusted_w0_workbench=trusted_w0_workbench,
            max_candidates=int(req.get("max_candidates", 16)),
            max_controlled_steps=int(req.get("max_controlled_steps", 6000)),
            native_workers=max(1, int(req.get("native_workers", 1) or 1)),
            cpu_timeout_s=req.get("cpu_timeout_s"),
            meter_writer=_write_meter_sidecar,
            active_eval_flag=active_eval_flag,
            safe_builtins_ref=safe_builtins_ref,
        )

        stdout_buf = io.StringIO()
        status = "ok"
        err_msg: str | None = None
        exec_ns: dict[str, Any] = {
            "lab": lab_proxy,
            "files": files_proxy,
            "np": np,
            "mujoco": mujoco,
            "math": math,
            "json": json,
            "Rotation": Rotation,
            "Pose": Pose,
        }
        import_log: dict[str, set[str]] = {"desk": set(), "workbench": set()}
        validator, safe_builtins, sandbox_finder = _build_research_sandbox_validator_and_builtins(
            stdout_write=stdout_buf.write,
            desk_dir=desk_path,
            wb_root=wb_root,
            trusted_w0_workbench=trusted_w0_workbench,
            namespace_ref=exec_ns,
            import_log=import_log,
            mode=str(req.get("mode") or "research"),
        )
        safe_builtins_ref[0] = safe_builtins
        exec_ns["__builtins__"] = safe_builtins

        code_str = str(req.get("code") or "")
        tree = None
        try:
            tree = validator(code_str)
        except (ValueError, SyntaxError) as exc:
            status = "validation_error"
            err_msg = f"Sandbox validation error: {exc}"

    if tree is not None:
        with worker_timer.stage("exec_code_s"):
            turn_mod_name = f"__research_turn_{os.getpid()}__"
            exec_ns.setdefault("__name__", turn_mod_name)

            class _TurnModShim:
                pass

            turn_shim = _TurnModShim()
            turn_shim.__dict__ = exec_ns
            sys.modules[turn_mod_name] = turn_shim  # type: ignore[assignment]
            sys.meta_path.insert(0, sandbox_finder)
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    exec(compile(tree, "<research_turn>", "exec"), exec_ns, exec_ns)
            except Exception:
                status = "error"
                err_msg = traceback.format_exc(limit=12)
            finally:
                sys.modules.pop(turn_mod_name, None)
                try:
                    sys.meta_path.remove(sandbox_finder)
                except ValueError:
                    pass

    workbench_ops_by_ctx: list[dict[str, Any]] = []
    with worker_timer.stage("collect_and_teardown_s"):
        images, total_avail_images = _collect_wire_images(
            lab_state["open_contexts"],
            lab_state["attached_images"],
            max_images=int(req.get("max_images_per_turn", 8)),
        )
        pool = lab_state.get("native_pool")
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            lab_state["native_pool"] = None
        for ctx in lab_state["open_contexts"]:
            if callable(getattr(ctx, "_consume_op_timing", None)):
                try:
                    workbench_ops_by_ctx.append(ctx._consume_op_timing())
                except Exception:
                    pass
            try:
                ctx.close()
            except Exception:
                pass
        lab_state["open_contexts"].clear()

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    ru_child1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_cpu_s = max(0.0, (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime))
    child_cpu_s = max(0.0, (ru_child1.ru_utime - ru_child0.ru_utime) + (ru_child1.ru_stime - ru_child0.ru_stime))
    cpu_s = round(self_cpu_s + child_cpu_s, 4)
    eval_cpu_s = round(float(lab_state["eval_cpu_s"]), 4)
    private_cpu_s = round(max(0.0, cpu_s - eval_cpu_s), 4)
    wall_s = round(time.perf_counter() - t0, 4)

    worker_timer.set_cpu("cpu_s", cpu_s)
    worker_timer.set_cpu("self_cpu_s", round(self_cpu_s, 4))
    worker_timer.set_cpu("child_cpu_s", round(child_cpu_s, 4))
    worker_timer.set_cpu("eval_cpu_s", eval_cpu_s)
    worker_timer.set_cpu("private_cpu_s", private_cpu_s)
    if workbench_ops_by_ctx:
        worker_timer.set_child("workbench_ops", workbench_ops_by_ctx)
    worker_timer.set_meta(
        call_type=f"worker_{req.get('mode') or 'research'}",
        cold_start=True,
        landlock_abi=int(landlock_abi),
        native_workers_configured=max(1, int(req.get("native_workers", 1) or 1)),
        parallel_eval_batches=int(lab_state.get("parallel_eval_batches", 0)),
        max_parallel_workers_used=int(lab_state.get("max_parallel_workers_used", 1)),
        fork_count=int(lab_state["fork_count"]),
        controlled_candidates=int(lab_state["controlled_candidates"]),
        controlled_steps=int(lab_state["controlled_steps"]),
        status=status,
    )
    worker_stage_timing = worker_timer.finish()

    raw_stdout_str = stdout_buf.getvalue()
    _MAX_WORKER_STDOUT_CHARS = 131072
    if len(raw_stdout_str) > _MAX_WORKER_STDOUT_CHARS:
        _head_n = int(_MAX_WORKER_STDOUT_CHARS * 0.72)
        _tail_n = int(_MAX_WORKER_STDOUT_CHARS * 0.20)
        _omit_n = len(raw_stdout_str) - _head_n - _tail_n
        bounded_stdout = f"{raw_stdout_str[:_head_n]}\n... [worker omitted {_omit_n} chars from raw stdout] ...\n{raw_stdout_str[-_tail_n:]}"
    else:
        bounded_stdout = raw_stdout_str

    desk_files_listed = any(
        a.get("op") == "list" and str(a.get("path") or "").strip().lstrip("/").startswith("desk")
        for a in file_accesses
    )
    desk_files_read = sorted({
        str(a.get("path") or "").strip()
        for a in file_accesses
        if a.get("op") in ("read", "read_npz", "search")
        and str(a.get("path") or "").strip().lstrip("/").startswith("desk")
    })
    ext_sink = lab_state["ext_usage_sink"]
    skills_sink = lab_state["skills_usage_sink"]
    usage_trace = {
        "desk_files_listed": bool(desk_files_listed),
        "desk_files_read": desk_files_read,
        "desk_modules_imported": sorted(import_log.get("desk") or ()),
        "workbench_submodules_imported": sorted(import_log.get("workbench") or ()),
        "kin_attrs_accessed": sorted(lab_state["kin_attrs_accessed"]),
        "kin_methods_called": sorted(lab_state["kin_methods_called"]),
        "help_queries": list(lab_state["help_queries"]),
        "help_query_count": int(lab_state["help_query_count"]),
        "candidates_evaluated": int(lab_state["controlled_candidates"]),
        "candidate_submitted": bool(lab_state["submission"] is not None),
        "ext_bundle_digest": ext_sink.get("ext_bundle_digest"),
        "ext_load_error": ext_sink.get("ext_load_error"),
        "ext_listed": bool(ext_sink.get("ext_listed", False)),
        "ext_methods_called": sorted(ext_sink.get("ext_methods_called") or ()),
        "ext_call_counts": dict(sorted((ext_sink.get("ext_call_counts") or {}).items())),
        "ext_call_wall_ms": dict(sorted((ext_sink.get("ext_call_wall_ms") or {}).items())),
        "ext_call_errors": list(ext_sink.get("ext_call_errors") or ()),
        "ext_candidate_digests_produced": sorted(ext_sink.get("ext_candidate_digests_produced") or ()),
        "evaluated_candidate_digests": sorted(lab_state.get("evaluated_candidate_digests") or ()),
        "submitted_candidate_digests": sorted(lab_state.get("submitted_candidate_digests") or ()),
        "ext_candidate_digests_evaluated": sorted(lab_state.get("ext_candidate_digests_evaluated") or ()),
        "ext_candidate_submitted_count": int(lab_state.get("ext_candidate_submitted_count", 0)),
        "first_physics_pass_eval_seq": lab_state.get("first_physics_pass_eval_seq"),
        "skills_bundle_digest": skills_sink.get("skills_bundle_digest"),
        "skills_load_error": skills_sink.get("skills_load_error"),
        "skills_listed": bool(skills_sink.get("skills_listed", False)),
        "skills_read": sorted(skills_sink.get("skills_read") or ()),
        "skills_read_counts": dict(sorted((skills_sink.get("skills_read_counts") or {}).items())),
        "skills_read_errors": list(skills_sink.get("skills_read_errors") or ()),
    }

    result = {
        "status": status,
        "error": err_msg,
        "stdout": bounded_stdout,
        "workbench_file": str(loaded_wb_path),
        "landlock_abi": int(landlock_abi),
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "eval_cpu_s": eval_cpu_s,
        "private_cpu_s": private_cpu_s,
        "parallel_eval_batches": int(lab_state.get("parallel_eval_batches", 0)),
        "max_parallel_workers_used": int(lab_state.get("max_parallel_workers_used", 1)),
        "budget_accounting_incomplete": bool(lab_state.get("accounting_incomplete", False)),
        "stage_timing": worker_stage_timing,
        "controlled_candidates": int(lab_state["controlled_candidates"]),
        "controlled_steps": int(lab_state["controlled_steps"]),
        "dedup_skipped_candidates": int(lab_state["dedup_skipped_candidates"]),
        "early_stopped_saved_steps": int(lab_state["early_stopped_saved_steps"]),
        "fork_count": int(lab_state["fork_count"]),
        "opened_cases": list(lab_state["opened_cases"]),
        "eval_receipts": list(lab_state.get("eval_receipts") or ()),
        "file_accesses": file_accesses[-64:],
        "usage_trace": usage_trace,
        "submission": lab_state["submission"],
        "images": images,
        "total_available_images": int(total_avail_images),
        "dropped_image_count": max(0, int(total_avail_images) - len(images)),
    }
    payload_bytes = (json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8")
    if meter_fd_int is not None:
        try:
            os.close(meter_fd_int)
        except Exception:
            pass
    if args.result_fd is not None:
        with os.fdopen(int(args.result_fd), "wb") as out_fh:
            out_fh.write(payload_bytes)
    else:
        sys.stdout.buffer.write(payload_bytes)


if __name__ == "__main__":
    main()
