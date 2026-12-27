"""Workbench sandbox: AST validation, safe introspection, and read-only MjModel isolation."""
from __future__ import annotations

import ast
import builtins as _builtins
import copy
import hashlib
import importlib.util as _importlib_util
import itertools
from pathlib import Path
import signal
import struct
import sys
import threading
import time
import types
from contextlib import contextmanager
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._sandbox_rollout import PASS2_ONLY_IMPORTS, build_pass2_rollout_namespace

MAX_CODE_CHARS = 128 * 1024

ALLOWED_IMPORTS = frozenset({
    '__future__',
    'math', 'cmath', 'statistics', 'itertools', 'functools', 'collections',
    'heapq', 'bisect', 'random', 'json', 'copy', 're', 'dataclasses', 'typing',
    'numpy', 'mujoco', 'scipy', 'scipy.spatial', 'scipy.spatial.transform',
    'scipy.spatial.distance', 'scipy.optimize', 'scipy.linalg', 'scipy.interpolate',
    'scipy.signal', 'scipy.ndimage',
    'workbench.kinematics_math',
})

# Single Source of Truth (SSOT) for pure-kinematics / analysis workbench submodules
# permitted across sandboxed extensions (`ctx.ext`), research worker (`_worker.py`), and snapshot gates (`snapshot.py`).
ALLOWED_WORKBENCH_SUBMODULE_NAMES = frozenset({
    'candidate',
    'kinematics_math',
    'kin_api',
    '_kin_comotion',
    '_kin_hand_geom',
    '_kin_memo',
    '_kin_contact_ik',
    '_kin_contact_bridge',
    '_kin_span_compiler',
    '_kin_articulated',
    '_kin_articulated_core',
    '_kin_articulated_drive',
    '_kin_articulated_inspect',
    '_kin_axial_gait',
    '_kin_polish',
    '_kin_posture_free',
    '_kin_surface_seed',
    '_kin_ilc',
    '_preflight_diag',
    '_stability_diag',
    '_meta_cards',
    'contact_diff',
})

ALLOWED_EXTENSION_WORKBENCH_IMPORTS = frozenset(
    {f'workbench.{name}' for name in ALLOWED_WORKBENCH_SUBMODULE_NAMES}
    | {'core.sim.passive_joints', 'hardware.arm_hand_kinematics'}
)

_ALLOWED_EXTENSION_WB_REL_NAMES = ALLOWED_WORKBENCH_SUBMODULE_NAMES

FORBIDDEN_DUNDERS = frozenset({
    '__subclasses__', '__globals__', '__builtins__', '__class__', '__bases__',
    '__mro__', '__import__', '__loader__', '__spec__', '__dict__', '__code__',
    '__closure__', '__getattribute__', '__setattr__', '__delattr__', '__del__',
    '__get__', '__set__', '__delete__', '__set_name__',
    '__reduce__', '__reduce_ex__', '__self__', '__func__', '__wrapped__', '__traceback__',
    '__file__', '__cached__', '__package__', '__path__', '__init_subclass__',
    '__orig_bases__', '__getstate__', '__setstate__', '__slots__', '__weakref__',
})

FORBIDDEN_FRAME_ATTRS = frozenset({
    'tb_frame', 'f_globals', 'f_builtins', 'f_locals', 'f_back', 'f_code',
    'gi_frame', 'gi_code', 'cr_frame', 'cr_code', 'ag_frame', 'ag_code',
})

FORBIDDEN_IO_ATTRS = frozenset({
    'from_xml_path', 'from_xml_string', 'from_string', 'from_binary_path', 'from_binary_string',
    'mj_saveModel', 'mj_saveLastXML', 'to_xml',
    'mj_printModel', 'mj_printData', 'tofile', 'fromfile', 'savetxt', 'save',
    'savez', 'savez_compressed', 'load', 'memmap',
    'loadtxt', 'genfromtxt', 'fromregex', 'save_npz', 'load_npz',
    'from_file', 'to_file', 'mj_loadPluginLibrary', 'mj_loadAllPluginLibraries',
    'mj_loadTexture', 'mju_writeLog', 'mju_getXMLDependencies',
})

FORBIDDEN_NAMES = frozenset({
    'open', 'eval', 'exec', 'compile', '__import__', 'input', 'breakpoint',
    'globals', 'locals', 'vars', 'setattr', 'delattr', 'memoryview',
    'get_type_hints', 'ForwardRef', 'evaluate_forward_ref',
})

FORBIDDEN_FROM_IMPORT_NAMES = frozenset({
    'os', 'sys', 'subprocess', 'shutil', 'pathlib', 'io', 'builtins',
    'importlib', 'ctypes', 'socket', 'pickle', 'signal', 'threading',
    'multiprocessing', 'posix', 'nt', 'tempfile', 'glob', 'inspect',
    'traceback', 'gc', 'codecs', 'operator', 'marshal', 'types',
    'get_type_hints', 'ForwardRef', 'evaluate_forward_ref',
})

# Static defense-in-depth denylist for module-attribute traversal chains (R10F-P0-1);
# primary enforcement is default-deny via _SafeModuleProxy on every imported/injected module.
_FORBIDDEN_MODULE_ATTRS = FORBIDDEN_FROM_IMPORT_NAMES | frozenset({
    'ctypeslib', 'enum', 'bltns', 'zipfile', 'bz2', 'lzma', 'platform',
    'fileinput', 'f2py', 'testing', 'distutils', 'sysconfig', 'cgl',
    'atexit', 'warnings', 'linecache', 'contextlib', 'weakref',
    'test', 'LowLevelCallable', 'lib', 'npyio', 'DataSource',
})

# Blocked dangerous callable attribute names (intentionally preserves 'open' for lab.open and 'compile' for re.compile).
_FORBIDDEN_ATTR_CALLS = frozenset({
    'eval', 'exec', 'setattr', 'delattr', 'globals', 'locals', 'vars', 'memoryview', 'breakpoint',
    'test', 'LowLevelCallable', 'DataSource', 'format', 'format_map', 'mro',
    'get_type_hints', 'ForwardRef', 'evaluate_forward_ref',
})

# Attributes allowed strictly when resolved as an explicitly whitelisted child of their parent module
# (e.g., scipy.signal -> ALLOWED_IMPORTS, while stdlib 'signal' remains strictly blocked).
_CONTEXTUAL_ALLOWED_MODULE_ATTRS: dict[str, frozenset[str]] = {
    'scipy': frozenset({'signal'}),
}
_CONTEXTUAL_ATTR_NAMES: frozenset[str] = frozenset(
    name for names in _CONTEXTUAL_ALLOWED_MODULE_ATTRS.values() for name in names
)

# Strict scientific submodule allowlist (excludes numpy.f2py/testing/distutils/ctypeslib, scipy.io, etc.)
ALLOWED_SCIENTIFIC_SUBMODULES = frozenset({
    'numpy.linalg', 'numpy.fft', 'numpy.random', 'numpy.polynomial', 'numpy.ma',
    'scipy.spatial', 'scipy.spatial.transform', 'scipy.spatial.distance',
    'scipy.optimize', 'scipy.linalg', 'scipy.interpolate',
    'scipy.signal', 'scipy.ndimage', 'scipy.stats', 'scipy.sparse',
    'scipy.integrate', 'scipy.special',
    'collections.abc',
})

# Internal NumPy C-API runtime helper modules loaded implicitly by ndarray.all()/sum()/mean()/repr().
# Unreachable from user AST (leading '_' and '__import__' are blocked by validate_code).
_INTERNAL_NUMPY_C_RUNTIME_MODULES = frozenset({
    'numpy._core._methods', 'numpy.core._methods',
    'numpy._core.arrayprint', 'numpy.core.arrayprint',
    'numpy._core.umath', 'numpy.core.umath',
    'numpy._core.multiarray', 'numpy.core.multiarray',
    'numpy._core.numeric', 'numpy.core.numeric',
    'numpy._core.fromnumeric', 'numpy.core.fromnumeric',
    'numpy._core._dtype', 'numpy.core._dtype',
    'numpy._core._ufunc_config', 'numpy.core._ufunc_config',
    'numpy._core.overrides', 'numpy.core.overrides',
})


def is_allowed_scientific_submodule(mod_name: str) -> bool:
    if not isinstance(mod_name, str) or not mod_name:
        return False
    parts = mod_name.split('.')
    if any((not p or p.startswith('_') or p in _FORBIDDEN_MODULE_ATTRS) for p in parts):
        return False
    if mod_name in ALLOWED_SCIENTIFIC_SUBMODULES:
        return True
    return any(mod_name.startswith(prefix + '.') for prefix in ALLOWED_SCIENTIFIC_SUBMODULES)


_OPT_SCALARS = (
    'timestep', 'apirate', 'impratio', 'tolerance', 'ls_tolerance',
    'noslip_tolerance', 'ccd_tolerance', 'density', 'viscosity', 'o_margin',
    'integrator', 'cone', 'jacobian', 'solver', 'iterations', 'ls_iterations',
    'noslip_iterations', 'ccd_iterations', 'disableflags', 'enableflags',
)
_OPT_ARRAYS = ('gravity', 'wind', 'magnetic', 'o_solref', 'o_solimp', 'o_friction')
_STAT_SCALARS = ('meaninertia', 'meanmass', 'meansize', 'extent')


SAFE_INTROSPECTION_DUNDERS = frozenset({'__doc__', '__name__', '__qualname__', '__str__', '__repr__', '__len__'})


def _is_safe_attr_name(name: Any) -> bool:
    if not isinstance(name, str) or not name:
        return False
    if name in SAFE_INTROSPECTION_DUNDERS:
        return True
    return (
        not name.startswith('_')
        and name not in FORBIDDEN_DUNDERS
        and name not in FORBIDDEN_FRAME_ATTRS
        and name not in FORBIDDEN_IO_ATTRS
        and name not in _FORBIDDEN_MODULE_ATTRS
        and name not in _FORBIDDEN_ATTR_CALLS
    )


def _is_blocked_sandbox_object(val: Any) -> bool:
    """Block dangerous runtime objects even if reached via non-denylisted aliases (R11 P0-1/P2-3)."""
    cls = val if isinstance(val, type) else type(val)
    cls_name = getattr(cls, '__name__', '')
    cls_mod = getattr(cls, '__module__', '') or ''
    if cls_name in ('PytestTester', 'LowLevelCallable'):
        return True
    if cls_mod.startswith(('numpy._pytesttester', 'scipy._lib._testutils')):
        return True
    return False


def _is_allowed_returned_module(mod_name: str) -> bool:
    if not isinstance(mod_name, str) or not mod_name:
        return False
    if mod_name in ALLOWED_IMPORTS:
        return True
    return is_allowed_scientific_submodule(mod_name)


class _FrozenProxyMeta(type):
    """Metaclass making proxy class objects themselves read-only (blocks ``type(proxy).attr = ...``)."""

    def __setattr__(cls, name: str, value: Any) -> None:
        raise AttributeError(f'{cls.__name__} class attributes are read-only')

    def __delattr__(cls, name: str) -> None:
        raise AttributeError(f'{cls.__name__} class attributes are read-only')


class _SafeModuleProxy(metaclass=_FrozenProxyMeta):
    """Read-only default-deny proxy for modules exposed to sandboxed Python code (R10F-P0-1).

    Any attribute resolving to a ``types.ModuleType`` is blocked unless explicitly allowed by
    ``allow_mod_fn``, and allowed child modules are recursively wrapped.
    """

    __slots__ = ('_mod', '_allow_mod', '_allow_attr', '_child_overrides')

    def __init__(
        self,
        mod: types.ModuleType,
        *,
        allow_mod_fn: Callable[[str], bool] = _is_allowed_returned_module,
        allow_attr_fn: Callable[[Any], bool] = _is_safe_attr_name,
        child_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        object.__setattr__(self, '_mod', mod)
        object.__setattr__(self, '_allow_mod', allow_mod_fn)
        object.__setattr__(self, '_allow_attr', allow_attr_fn)
        object.__setattr__(self, '_child_overrides', dict(child_overrides) if child_overrides else None)

    def __getattr__(self, name: str) -> Any:
        raw_mod = object.__getattribute__(self, '_mod')
        allow_attr = object.__getattribute__(self, '_allow_attr')
        overrides = object.__getattribute__(self, '_child_overrides')
        contextual = name in _CONTEXTUAL_ALLOWED_MODULE_ATTRS.get(raw_mod.__name__, frozenset())
        if not contextual and not allow_attr(name):
            raise AttributeError(f'Blocked attribute access: {name!r}')
        if overrides:
            child_key = f'{raw_mod.__name__}.{name}'
            if child_key in overrides:
                return overrides[child_key]
        val = _builtins.getattr(raw_mod, name)
        if _is_blocked_sandbox_object(val):
            raise AttributeError(f'Blocked sandbox object attribute: {name!r}')
        if isinstance(val, types.ModuleType):
            if overrides and val.__name__ in overrides:
                return overrides[val.__name__]
            allow_mod = object.__getattribute__(self, '_allow_mod')
            if not allow_mod(val.__name__):
                raise AttributeError(f'Blocked module attribute access: {name!r} -> {val.__name__!r}')
            return _SafeModuleProxy(val, allow_mod_fn=allow_mod, allow_attr_fn=allow_attr, child_overrides=overrides)
        if contextual:
            raise AttributeError(f'Blocked non-module contextual attribute access: {name!r}')
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('Sandboxed module proxy is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('Sandboxed module proxy is read-only')

    def __dir__(self) -> list[str]:
        raw_mod = object.__getattribute__(self, '_mod')
        allow_attr = object.__getattribute__(self, '_allow_attr')
        allow_mod = object.__getattribute__(self, '_allow_mod')
        overrides = object.__getattribute__(self, '_child_overrides')
        contextual_allowed = _CONTEXTUAL_ALLOWED_MODULE_ATTRS.get(raw_mod.__name__, frozenset())
        out: list[str] = []
        seen: set[str] = set()
        for n in _builtins.dir(raw_mod):
            if n not in contextual_allowed and not allow_attr(n):
                continue
            if overrides and f'{raw_mod.__name__}.{n}' in overrides:
                out.append(n)
                seen.add(n)
                continue
            try:
                v = _builtins.getattr(raw_mod, n)
            except Exception:
                continue
            if _is_blocked_sandbox_object(v):
                continue
            if isinstance(v, types.ModuleType) and not allow_mod(v.__name__):
                continue
            out.append(n)
            seen.add(n)
        if overrides:
            prefix = f'{raw_mod.__name__}.'
            for k in sorted(overrides.keys()):
                if k.startswith(prefix):
                    child = k[len(prefix):]
                    if '.' not in child and child not in seen and allow_attr(child):
                        out.append(child)
                        seen.add(child)
        return out

    def __repr__(self) -> str:
        raw_mod = object.__getattribute__(self, '_mod')
        return f'<SafeModule {raw_mod.__name__!r}>'


class _ExplicitNamespaceProxy(metaclass=_FrozenProxyMeta):
    """Read-only virtual namespace exposing ONLY explicitly whitelisted entries (even with leading `_`)."""

    __slots__ = ('_name', '_entries')

    def __init__(self, name: str, entries: Mapping[str, Any]) -> None:
        object.__setattr__(self, '_name', str(name))
        object.__setattr__(self, '_entries', dict(entries))

    def __getattr__(self, item: str) -> Any:
        entries = object.__getattribute__(self, '_entries')
        if item in entries:
            return entries[item]
        raise AttributeError(f'Blocked namespace attribute access: {item!r}')

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('Sandboxed namespace proxy is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('Sandboxed namespace proxy is read-only')

    def __dir__(self) -> list[str]:
        return sorted(object.__getattribute__(self, '_entries').keys())

    def __repr__(self) -> str:
        return f"<SafeNamespace {object.__getattribute__(self, '_name')!r}>"


def wrap_module_proxy(
    obj: Any,
    *,
    allow_mod_fn: Callable[[str], bool] = _is_allowed_returned_module,
    allow_attr_fn: Callable[[Any], bool] = _is_safe_attr_name,
    child_overrides: Mapping[str, Any] | None = None,
) -> Any:
    if isinstance(obj, types.ModuleType):
        if child_overrides and obj.__name__ in child_overrides:
            return child_overrides[obj.__name__]
        return _SafeModuleProxy(
            obj,
            allow_mod_fn=allow_mod_fn,
            allow_attr_fn=allow_attr_fn,
            child_overrides=child_overrides,
        )
    return obj


def _safe_hasattr(obj: Any, name: Any) -> bool:
    if isinstance(obj, _SafeModuleProxy):
        raw_mod = object.__getattribute__(obj, '_mod')
        contextual = isinstance(name, str) and name in _CONTEXTUAL_ALLOWED_MODULE_ATTRS.get(raw_mod.__name__, frozenset())
        if not contextual and not _is_safe_attr_name(name):
            return False
        try:
            _builtins.getattr(obj, name)
            return True
        except AttributeError:
            return False
    if isinstance(obj, _ExplicitNamespaceProxy):
        if not _is_safe_attr_name(name):
            return False
        try:
            _builtins.getattr(obj, name)
            return True
        except AttributeError:
            return False
    if not _is_safe_attr_name(name):
        return False
    if not _builtins.hasattr(obj, name):
        return False
    try:
        val = _builtins.getattr(obj, name)
    except Exception:
        return True
    if _is_blocked_sandbox_object(val):
        return False
    if isinstance(val, types.ModuleType) and not _is_allowed_returned_module(val.__name__):
        return False
    return True


def _safe_getattr(obj: Any, name: Any, *default: Any) -> Any:
    if len(default) > 1:
        raise TypeError(f'getattr expected at most 3 arguments, got {2 + len(default)}')
    if isinstance(obj, _SafeModuleProxy):
        raw_mod = object.__getattribute__(obj, '_mod')
        contextual = isinstance(name, str) and name in _CONTEXTUAL_ALLOWED_MODULE_ATTRS.get(raw_mod.__name__, frozenset())
        if not contextual and not _is_safe_attr_name(name):
            raise AttributeError(f'Blocked attribute access: {name!r}')
        return _builtins.getattr(obj, name, default[0]) if default else _builtins.getattr(obj, name)
    if isinstance(obj, _ExplicitNamespaceProxy):
        if not _is_safe_attr_name(name):
            raise AttributeError(f'Blocked attribute access: {name!r}')
        return _builtins.getattr(obj, name, default[0]) if default else _builtins.getattr(obj, name)
    if not _is_safe_attr_name(name):
        raise AttributeError(f'Blocked attribute access: {name!r}')
    val = _builtins.getattr(obj, name, default[0]) if default else _builtins.getattr(obj, name)
    if _is_blocked_sandbox_object(val):
        raise AttributeError(f'Blocked sandbox object attribute: {name!r}')
    if isinstance(val, types.ModuleType):
        if not _is_allowed_returned_module(val.__name__):
            raise AttributeError(f'Blocked module attribute access: {name!r} -> {val.__name__!r}')
        return _SafeModuleProxy(val)
    return val


def _safe_dir(obj: Any = _builtins.Ellipsis) -> list[str]:
    if obj is _builtins.Ellipsis:
        return []
    return [name for name in _builtins.dir(obj) if _is_safe_attr_name(name)]


def validate_code(
    code: str,
    *,
    filename: str = '<workbench>',
    allow_pass2_rollout: bool = False,
) -> ast.Module:
    """Strictly validate Workbench Python code via AST allow/denylists."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError('Workbench code must be a non-empty string')
    if len(code) > MAX_CODE_CHARS:
        raise ValueError(f'Workbench code exceeds maximum length ({MAX_CODE_CHARS} chars)')
    try:
        tree = ast.parse(code, filename=filename, mode='exec')
    except SyntaxError as exc:
        raise ValueError(f'Syntax error in workbench code (line {exc.lineno}): {exc.msg}') from exc

    allowed_imports = (ALLOWED_IMPORTS | PASS2_ONLY_IMPORTS) if allow_pass2_rollout else ALLOWED_IMPORTS
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == '__future__' or alias.name not in allowed_imports:
                    raise ValueError(f'Disallowed import {alias.name!r}; allowed: {sorted(allowed_imports)}')
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ValueError('Relative imports are forbidden in workbench')
            if node.module not in allowed_imports:
                raise ValueError(f'Disallowed import from {node.module!r}; allowed: {sorted(allowed_imports)}')
            for alias in node.names:
                if node.module == '__future__' and alias.name != 'annotations':
                    raise ValueError(f'Disallowed __future__ import {alias.name!r}; only annotations is allowed')
                if alias.name == '*':
                    raise ValueError(
                        f"Wildcard imports are forbidden in workbench (use 'import {node.module}' or explicit 'from {node.module} import name')"
                    )
                if not allow_pass2_rollout and node.module == 'mujoco' and alias.name == 'rollout':
                    raise ValueError("Disallowed imported symbol 'rollout' from 'mujoco'")
                contextual_ok = alias.name in _CONTEXTUAL_ALLOWED_MODULE_ATTRS.get(node.module, frozenset())
                if (
                    alias.name.startswith('_')
                    or (not contextual_ok and (
                        alias.name in FORBIDDEN_FROM_IMPORT_NAMES
                        or alias.name in _FORBIDDEN_MODULE_ATTRS
                    ))
                    or alias.name in FORBIDDEN_NAMES
                    or alias.name in FORBIDDEN_IO_ATTRS
                ):
                    raise ValueError(f'Disallowed imported symbol {alias.name!r} from {node.module!r}')
        elif isinstance(node, ast.Attribute):
            if node.attr not in _CONTEXTUAL_ATTR_NAMES and not _is_safe_attr_name(node.attr):
                raise ValueError(f'Forbidden attribute access: {node.attr!r}')
            if node.attr in SAFE_INTROSPECTION_DUNDERS and not isinstance(node.ctx, ast.Load):
                raise ValueError(f'Read-only attribute cannot be modified: {node.attr!r}')
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
                raise ValueError(f'Forbidden call to {node.func.id!r}')
        elif isinstance(node, ast.Name):
            if (
                node.id in FORBIDDEN_NAMES
                or node.id in FORBIDDEN_DUNDERS
                or (node.id.startswith('__') and node.id.endswith('__'))
            ):
                raise ValueError(f'Forbidden identifier {node.id!r}')
    return tree


def split_tail_expr(tree: ast.Module) -> tuple[ast.Module, ast.Expression | None]:
    """Split a validated module into `(body_module, optional_tail_expression)`."""
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        body_mod = ast.Module(body=list(tree.body[:-1]), type_ignores=list(tree.type_ignores))
        tail_expr = ast.Expression(body=tree.body[-1].value)
        ast.fix_missing_locations(body_mod)
        ast.fix_missing_locations(tail_expr)
        return body_mod, tail_expr
    return tree, None


def make_safe_import(
    *,
    allow_extension_workbench: bool = False,
    allow_pass2_rollout: bool = False,
    pass2_rollout_proxy: Any = None,
    sandbox_builtins_ref: list[dict[str, Any]] | None = None,
) -> Callable[..., Any]:
    if allow_extension_workbench and allow_pass2_rollout:
        raise ValueError('allow_pass2_rollout cannot be enabled for extension workbench sandboxes')
    real_import = _builtins.__import__
    wb_virtual_entries: dict[str, Any] = {}
    hw_virtual_entries: dict[str, Any] = {}
    sandboxed_research_mods: dict[str, types.ModuleType] = {}
    rollout_proxy_holder: list[Any] = [pass2_rollout_proxy]

    def _get_rollout_proxy() -> Any:
        if rollout_proxy_holder[0] is None:
            proxy, _ = build_pass2_rollout_namespace(
                namespace_proxy_cls=_ExplicitNamespaceProxy,
                frozen_meta_cls=_FrozenProxyMeta,
            )
            rollout_proxy_holder[0] = proxy
        return rollout_proxy_holder[0]

    def _is_raw_mod_allowed(mod_name: str) -> bool:
        if mod_name in ALLOWED_IMPORTS or is_allowed_scientific_submodule(mod_name):
            return True
        if allow_extension_workbench:
            if mod_name in ALLOWED_EXTENSION_WORKBENCH_IMPORTS:
                return True
            if mod_name.startswith('workbench._research_') and '.' not in mod_name[len('workbench.'):]:
                return True
        return False

    def _is_ext_allowed(mod_name: str) -> bool:
        if _is_raw_mod_allowed(mod_name):
            return True
        if allow_pass2_rollout and mod_name in PASS2_ONLY_IMPORTS:
            return True
        return False

    def _load_sandboxed_research_mod(full_name: str) -> types.ModuleType:
        if full_name in sandboxed_research_mods:
            return sandboxed_research_mods[full_name]
        spec = _importlib_util.find_spec(full_name)
        if spec is None or not spec.origin:
            raise ImportError(f'No module named {full_name!r}')
        src_p = Path(spec.origin)
        if src_p.is_symlink() or not src_p.is_file():
            raise PermissionError(f'Refusing symlink or non-file research module: {full_name!r}')
        src_text = src_p.read_text(encoding='utf-8')
        # SSOT AST audit BEFORE compile/exec (blocks R3-P0-1 RCE via Pass 2 & direct make_extension_safe_builtins!)
        from harness.research.snapshot import _audit_python_ast_and_vocab

        aud = _audit_python_ast_and_vocab(
            f'workbench/{src_p.name}',
            src_text,
            base_text='',
            allow_relative_imports=True,
            check_full_vocab=False,
        )
        if not aud.get('ok'):
            raise PermissionError(
                f'Untrusted workbench research module {full_name!r} failed AST audit: {aud.get("violations")}'
            )
        mod = types.ModuleType(full_name)
        mod.__file__ = str(src_p)
        mod.__package__ = 'workbench'
        if sandbox_builtins_ref and sandbox_builtins_ref[0] is not None:
            mod.__dict__['__builtins__'] = sandbox_builtins_ref[0]
        sandboxed_research_mods[full_name] = mod
        # Temporarily expose in sys.modules ONLY during exec so @dataclass in workbench._research_*.py resolves cls.__module__
        inserted = full_name not in sys.modules
        if inserted:
            sys.modules[full_name] = mod
        try:
            code = compile(src_text, str(src_p), 'exec')
            exec(code, mod.__dict__, mod.__dict__)
        except BaseException:
            sandboxed_research_mods.pop(full_name, None)
            raise
        finally:
            if inserted:
                sys.modules.pop(full_name, None)
        return mod

    def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
        if level == 0 and name in _INTERNAL_NUMPY_C_RUNTIME_MODULES and not fromlist:
            return real_import(name, globals, locals, (), 0)
        clean_from = tuple(fromlist) if fromlist else ()

        # Allow relative imports inside sandboxed workbench._research_* modules to vetted workbench siblings
        caller_pkg = globals.get('__package__') if isinstance(globals, Mapping) else None
        if allow_extension_workbench and level == 1 and caller_pkg == 'workbench':
            if not name:
                if not clean_from:
                    raise ImportError('Disallowed bare relative import from workbench')
                ns_items: dict[str, Any] = {}
                for item in clean_from:
                    if not isinstance(item, str) or (
                        item not in _ALLOWED_EXTENSION_WB_REL_NAMES and not item.startswith('_research_')
                    ):
                        raise ImportError(f'Disallowed relative workbench import: {item!r}')
                    sub_full = f'workbench.{item}'
                    sub_mod = (
                        _load_sandboxed_research_mod(sub_full)
                        if item.startswith('_research_')
                        else real_import(sub_full, globals, locals, ('__name__',), 0)
                    )
                    ns_items[item] = _SafeModuleProxy(sub_mod, allow_mod_fn=_is_ext_allowed)
                return _ExplicitNamespaceProxy('workbench', ns_items)
            if name not in _ALLOWED_EXTENSION_WB_REL_NAMES and not name.startswith('_research_'):
                raise ImportError(f'Disallowed relative workbench import: {name!r}')
            name = f'workbench.{name}'
            level = 0

        if name == '__future__':
            if level != 0 or not clean_from or any(item != 'annotations' for item in clean_from):
                raise ImportError(f'Disallowed __future__ import: {clean_from!r}')
            return _SafeModuleProxy(real_import('__future__', globals, locals, clean_from, 0), allow_mod_fn=_is_ext_allowed)

        # Support ``from workbench import candidate, _research_foo`` when extension workbench imports are enabled
        if allow_extension_workbench and level == 0 and name == 'workbench' and clean_from:
            ns_items = {}
            for item in clean_from:
                if not isinstance(item, str) or (
                    item not in _ALLOWED_EXTENSION_WB_REL_NAMES and not item.startswith('_research_')
                ):
                    raise ImportError(f'Disallowed symbol import: {item!r} from {name!r}')
                sub_full = f'workbench.{item}'
                sub_mod = (
                    _load_sandboxed_research_mod(sub_full)
                    if item.startswith('_research_')
                    else real_import(sub_full, globals, locals, ('__name__',), 0)
                )
                ns_items[item] = _SafeModuleProxy(sub_mod, allow_mod_fn=_is_ext_allowed)
            return _ExplicitNamespaceProxy('workbench', ns_items)

        if level != 0 or not isinstance(name, str) or not _is_ext_allowed(name):
            raise ImportError(f'Disallowed import: {name!r}')

        if clean_from:
            contextual_allowed = _CONTEXTUAL_ALLOWED_MODULE_ATTRS.get(name, frozenset())
            for item in clean_from:
                if (
                    not isinstance(item, str) or item == '*' or item.startswith('_')
                    or (item not in contextual_allowed and item in _FORBIDDEN_MODULE_ATTRS)
                    or item in FORBIDDEN_NAMES or item in FORBIDDEN_IO_ATTRS
                ):
                    raise ImportError(f'Disallowed symbol import: {item!r} from {name!r}')

        if not allow_pass2_rollout and name == 'mujoco' and 'rollout' in clean_from:
            raise ImportError("Disallowed imported module: 'mujoco.rollout'")

        if allow_pass2_rollout and level == 0 and name == 'mujoco.rollout':
            rproxy = _get_rollout_proxy()
            if clean_from:
                allowed_syms = set(_builtins.dir(rproxy))
                for item in clean_from:
                    if item not in allowed_syms:
                        raise ImportError(f'Disallowed symbol import: {item!r} from {name!r}')
                return rproxy
            mj_mod = real_import('mujoco', globals, locals, (), 0)
            return _SafeModuleProxy(
                mj_mod,
                allow_mod_fn=_is_raw_mod_allowed,
                child_overrides={'mujoco.rollout': rproxy},
            )

        if allow_pass2_rollout and level == 0 and name == 'mujoco':
            rproxy = _get_rollout_proxy()
            mj_mod = real_import('mujoco', globals, locals, (), 0)
            if clean_from:
                for item in clean_from:
                    if item == 'rollout':
                        continue
                    obj = _builtins.getattr(mj_mod, item, None)
                    if _is_blocked_sandbox_object(obj):
                        raise ImportError(f'Disallowed imported object: {item!r} from {name!r}')
                    if isinstance(obj, types.ModuleType) and not _is_raw_mod_allowed(obj.__name__):
                        raise ImportError(f'Disallowed imported module: {obj.__name__!r}')
            return _SafeModuleProxy(
                mj_mod,
                allow_mod_fn=_is_raw_mod_allowed,
                child_overrides={'mujoco.rollout': rproxy},
            )

        if not clean_from and name.startswith('workbench.'):
            sub_attr = name.split('.', 1)[1]
            if '.' in sub_attr:
                raise ImportError(f'Disallowed nested workbench import: {name!r}')
            sub_mod = (
                _load_sandboxed_research_mod(name)
                if sub_attr.startswith('_research_')
                else real_import(name, globals, locals, ('__name__',), 0)
            )
            wb_virtual_entries[sub_attr] = _SafeModuleProxy(sub_mod, allow_mod_fn=_is_ext_allowed)
            return _ExplicitNamespaceProxy('workbench', wb_virtual_entries)

        if not clean_from and name == 'hardware.arm_hand_kinematics':
            sub_mod = real_import(name, globals, locals, ('__name__',), 0)
            hw_virtual_entries['arm_hand_kinematics'] = _SafeModuleProxy(sub_mod, allow_mod_fn=_is_ext_allowed)
            return _ExplicitNamespaceProxy('hardware', hw_virtual_entries)

        if allow_extension_workbench and name.startswith('workbench._research_'):
            module = _load_sandboxed_research_mod(name)
        else:
            module = real_import(name, globals, locals, clean_from, 0)
        if clean_from:
            for item in clean_from:
                obj = _builtins.getattr(module, item, None)
                if _is_blocked_sandbox_object(obj):
                    raise ImportError(f'Disallowed imported object: {item!r} from {name!r}')
                if isinstance(obj, types.ModuleType) and not _is_ext_allowed(obj.__name__):
                    raise ImportError(f'Disallowed imported module: {obj.__name__!r}')
        return _SafeModuleProxy(module, allow_mod_fn=_is_raw_mod_allowed)

    return _safe_import


_SAFE_BUILTIN_NAMES = (
    'abs', 'all', 'any', 'bin', 'bool', 'bytearray', 'bytes', 'callable', 'chr',
    'complex', 'dict', 'divmod', 'enumerate', 'filter', 'float', 'format',
    'frozenset', 'hash', 'hex', 'int', 'iter', 'len',
    'list', 'map', 'max', 'min', 'next', 'oct', 'ord', 'pow', 'range', 'repr',
    'reversed', 'round', 'set', 'slice', 'sorted', 'str', 'sum', 'tuple',
    'zip', 'AssertionError', 'AttributeError', 'Exception', 'ImportError',
    'IndexError', 'KeyError', 'NotImplementedError', 'RuntimeError',
    'StopIteration', 'TimeoutError', 'TypeError', 'ValueError', 'ZeroDivisionError',
)


class _SafeTypeProxy(metaclass=_FrozenProxyMeta):
    """Read-only 1-arg ``type()`` proxy that never leaks raw ``builtins.type`` or metaclass objects (R3-P1-1)."""

    __slots__ = ()

    def __call__(self, *args: Any) -> Any:
        if len(args) != 1:
            raise PermissionError('Dynamic 3-argument type() class construction is forbidden in sandbox')
        res = _builtins.type(args[0])
        if res is _builtins.type or (_builtins.isinstance(res, _builtins.type) and _builtins.issubclass(res, _builtins.type)):
            return self
        return res

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('sandbox type() builtin is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('sandbox type() builtin is read-only')

    def __repr__(self) -> str:
        return "<sandbox type>"


_SAFE_TYPE = _SafeTypeProxy()


def _unwrap_safe_classinfo(classinfo: Any) -> Any:
    if classinfo is _SAFE_TYPE:
        return _builtins.type
    if _builtins.isinstance(classinfo, tuple):
        return tuple(_unwrap_safe_classinfo(x) for x in classinfo)
    return classinfo


def _safe_isinstance(obj: Any, classinfo: Any) -> bool:
    return _builtins.isinstance(obj, _unwrap_safe_classinfo(classinfo))


def _safe_issubclass(cls: Any, classinfo: Any) -> bool:
    if cls is _SAFE_TYPE:
        cls = _builtins.type
    return _builtins.issubclass(cls, _unwrap_safe_classinfo(classinfo))


def make_safe_builtins(
    stdout_write: Callable[[str], Any],
    *,
    namespace_ref: dict[str, Any] | None = None,
    allow_extension_workbench: bool = False,
    allow_pass2_rollout: bool = False,
    pass2_rollout_proxy: Any = None,
) -> dict[str, Any]:
    """Build sandbox builtins with captured stdout and safe `dir`/`getattr`/`hasattr`/`type`/`__build_class__`."""

    def _safe_print(*args: Any, sep: str = ' ', end: str = '\n', file: Any = None, flush: bool = False) -> None:
        if file is not None and file is not sys.stdout:
            raise ValueError('Custom print file target is forbidden in workbench')
        stdout_write(str(sep).join(str(a) for a in args) + str(end))

    def _bound_safe_dir(obj: Any = _builtins.Ellipsis) -> list[str]:
        if obj is _builtins.Ellipsis:
            return sorted(k for k in (namespace_ref or {}).keys() if _is_safe_attr_name(k))
        return _safe_dir(obj)

    def _safe_build_class(func: Any, name: str, *bases: Any, **kwds: Any) -> Any:
        if kwds:
            raise PermissionError(f'Custom class keywords/metaclasses are forbidden in sandbox: {sorted(kwds.keys())}')
        for b in bases:
            if not _builtins.isinstance(b, _builtins.type) or _builtins.type(b) is not _builtins.type or _builtins.issubclass(b, (BaseException, _builtins.type)):
                raise PermissionError(f'Disallowed base class in sandbox: {b!r}')
        cls = _builtins.__build_class__(func, name, *bases)
        bad_attrs: list[str] = []
        for k, v in cls.__dict__.items():
            if k not in FORBIDDEN_DUNDERS:
                continue
            # CPython auto-attaches getset_descriptor __dict__/__weakref__ to every normal Python class/dataclass
            if k in ('__dict__', '__weakref__') and isinstance(v, types.GetSetDescriptorType):
                continue
            bad_attrs.append(k)
        if bad_attrs:
            raise PermissionError(f'Forbidden dunder attributes on sandbox class {name!r}: {sorted(bad_attrs)}')
        return cls

    out = {name: _builtins.getattr(_builtins, name) for name in _SAFE_BUILTIN_NAMES}
    builtins_ref: list[dict[str, Any]] = [out]
    out.update({
        '__build_class__': _safe_build_class,
        '__import__': make_safe_import(
            allow_extension_workbench=allow_extension_workbench,
            allow_pass2_rollout=allow_pass2_rollout,
            pass2_rollout_proxy=pass2_rollout_proxy,
            sandbox_builtins_ref=builtins_ref,
        ),
        'dir': _bound_safe_dir,
        'getattr': _safe_getattr,
        'hasattr': _safe_hasattr,
        'isinstance': _safe_isinstance,
        'issubclass': _safe_issubclass,
        'print': _safe_print,
        'type': _SAFE_TYPE,
    })
    return out


def make_extension_safe_builtins(
    stdout_write: Callable[[str], Any] = lambda _s: None,
    *,
    namespace_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single authoritative sandbox builtins factory for ctx.ext / L0 smoke / render-ext-card / Pass 2 service."""
    return make_safe_builtins(
        stdout_write,
        namespace_ref=namespace_ref,
        allow_extension_workbench=True,
    )


def _lock_ndarrays_readonly(obj: Any) -> None:
    for name in _builtins.dir(obj):
        if name.startswith('_'):
            continue
        try:
            val = _builtins.getattr(obj, name)
        except Exception:
            continue
        if isinstance(val, np.ndarray) and val.flags.writeable:
            try:
                val.flags.writeable = False
            except ValueError:
                pass


def clone_readonly_model(src_model: Any) -> Any:
    """Create an independent copy of `MjModel` with every writable ndarray locked read-only."""
    if src_model is None:
        return None
    cloned = copy.copy(src_model)
    _lock_ndarrays_readonly(cloned)
    for sub_name in ('opt', 'vis', 'stat'):
        sub = _builtins.getattr(cloned, sub_name, None)
        if sub is not None:
            _lock_ndarrays_readonly(sub)
    return cloned


def model_physics_fingerprint(model: Any) -> str:
    """Deterministic SHA-256 fingerprint over all MjModel arrays and physics option scalars."""
    if model is None:
        return 'none'
    h = hashlib.sha256()
    for name in sorted(_builtins.dir(model)):
        if name.startswith('_'):
            continue
        try:
            val = _builtins.getattr(model, name)
        except Exception:
            continue
        if isinstance(val, np.ndarray):
            h.update(f'{name}:{val.shape}:{val.dtype}'.encode('ascii', errors='ignore'))
            h.update((val if val.flags.c_contiguous else np.ascontiguousarray(val)).tobytes())

    opt = _builtins.getattr(model, 'opt', None)
    if opt is not None:
        for fname in _OPT_SCALARS:
            val = _builtins.getattr(opt, fname, None)
            if val is not None:
                h.update(f'opt.{fname}'.encode('ascii'))
                h.update(struct.pack('<d', float(val)))
        for fname in _OPT_ARRAYS:
            val = _builtins.getattr(opt, fname, None)
            if isinstance(val, np.ndarray):
                h.update(f'opt.{fname}'.encode('ascii'))
                h.update(np.ascontiguousarray(val, dtype=np.float64).tobytes())

    stat = _builtins.getattr(model, 'stat', None)
    if stat is not None:
        for fname in _STAT_SCALARS:
            val = _builtins.getattr(stat, fname, None)
            if val is not None:
                h.update(f'stat.{fname}'.encode('ascii'))
                h.update(struct.pack('<d', float(val)))
        center = _builtins.getattr(stat, 'center', None)
        if isinstance(center, np.ndarray):
            h.update(b'stat.center')
            h.update(np.ascontiguousarray(center, dtype=np.float64).tobytes())
    return h.hexdigest()


@contextmanager
def timeout_guard(timeout_s: float | None):
    """Best-effort execution deadline guard (SIGALRM on main thread, monotonic deadline elsewhere)."""
    if timeout_s is None or float(timeout_s) <= 0.0:
        yield None
        return
    limit = float(timeout_s)
    deadline = time.monotonic() + limit
    is_main = threading.current_thread() is threading.main_thread()
    old_handler = None
    armed = False
    if is_main and hasattr(signal, 'SIGALRM') and hasattr(signal, 'setitimer'):
        def _on_alarm(_signum, _frame):
            raise TimeoutError(f'Workbench execution exceeded timeout ({limit:.2f}s)')

        old_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, limit)
        armed = True
    try:
        yield deadline
    finally:
        if armed:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)


_EXEC_SEQ = itertools.count(1)


def execute_sandboxed(
    code: str,
    *,
    globals_map: Mapping[str, Any],
    stdout_write: Callable[[str], Any],
    timeout_s: float | None = 90.0,
    filename: str = '<workbench>',
    allow_pass2_rollout: bool = False,
    protected_datas: Sequence[Any] = (),
) -> Any:
    """Validate and execute `code`, returning the optional tail expression value."""
    tree = validate_code(code, filename=filename, allow_pass2_rollout=allow_pass2_rollout)
    body_mod, tail_expr = split_tail_expr(tree)
    exec_mod_name = f'__workbench_exec_{next(_EXEC_SEQ)}__'
    exec_mod = types.ModuleType(exec_mod_name)
    ns = exec_mod.__dict__

    rollout_proxy: Any = None
    rollout_cleanup: Callable[[], None] | None = None
    child_overrides: dict[str, Any] | None = None
    allow_mod_fn: Callable[[str], bool] = _is_allowed_returned_module
    if allow_pass2_rollout:
        rollout_proxy, rollout_cleanup = build_pass2_rollout_namespace(
            protected_datas=protected_datas,
            namespace_proxy_cls=_ExplicitNamespaceProxy,
            frozen_meta_cls=_FrozenProxyMeta,
        )
        child_overrides = {'mujoco.rollout': rollout_proxy}

    try:
        for k, v in globals_map.items():
            if (
                isinstance(v, types.ModuleType)
                and not (child_overrides and v.__name__ in child_overrides)
                and not allow_mod_fn(v.__name__)
            ):
                raise PermissionError(f'Disallowed module injected into sandbox globals: {k!r} -> {v.__name__!r}')
            ns[k] = wrap_module_proxy(v, allow_mod_fn=allow_mod_fn, child_overrides=child_overrides)
        ns['__builtins__'] = make_safe_builtins(
            stdout_write,
            namespace_ref=ns,
            allow_pass2_rollout=allow_pass2_rollout,
            pass2_rollout_proxy=rollout_proxy,
        )
        # Expose temporary module ONLY while executing so stdlib @dataclass can resolve cls.__module__, then remove!
        sys.modules[exec_mod_name] = exec_mod
        with timeout_guard(timeout_s):
            if body_mod.body:
                exec(compile(body_mod, filename, 'exec'), ns, ns)
            if tail_expr is not None:
                return eval(compile(tail_expr, filename, 'eval'), ns, ns)
    finally:
        sys.modules.pop(exec_mod_name, None)
        if rollout_cleanup is not None:
            rollout_cleanup()
    return None


__all__ = [
    'ALLOWED_EXTENSION_WORKBENCH_IMPORTS',
    'ALLOWED_IMPORTS',
    'ALLOWED_SCIENTIFIC_SUBMODULES',
    'MAX_CODE_CHARS',
    'PASS2_ONLY_IMPORTS',
    '_FrozenProxyMeta',
    '_SafeModuleProxy',
    'clone_readonly_model',
    'execute_sandboxed',
    'is_allowed_scientific_submodule',
    'make_extension_safe_builtins',
    'make_safe_builtins',
    'make_safe_import',
    'model_physics_fingerprint',
    'split_tail_expr',
    'timeout_guard',
    'validate_code',
    'wrap_module_proxy',
]
