"""Flat persistent workspace with parameterized helper serialization and LRU array storage."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import textwrap
import threading
from typing import Any, Callable, Mapping

import numpy as np

from .candidate import Candidate, unfreeze_for_json
from .kinematics_math import Pose, frame_to_world, rigid_carry, world_to_frame
from .sandbox import make_safe_builtins, validate_code, wrap_module_proxy

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

DEFAULT_MAX_ARRAY_BYTES = 128 * 1024 * 1024
PROTECTED_OFFER_PREFIX = 'research_offer/'
_SAFE_KEY_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$')
_SAFE_OFFER_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
_LAB_ONLY_TOKEN_RE = re.compile(r'\b(?:lab|files)\s*\.\s*(?:open|fork|submit|list_cases|read|write|list|read_npz|write_npz|attach_image)\b')
_SAFE_DEF_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,63}$')
_MISSING = object()
_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


@contextmanager
def _workspace_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    key = str(root.resolve())
    with _LOCKS_GUARD:
        tlock = _PATH_LOCKS.setdefault(key, threading.Lock())
    with tlock:
        if fcntl is None:
            yield
            return
        with open(root / '.lock', 'a+b') as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def _validate_key(key: Any) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f'Workspace key must be a non-empty string, got {key!r}')
    k = key.strip()
    if '..' in k or k.startswith('/') or '\\' in k or not _SAFE_KEY_RE.match(k):
        raise ValueError(f'Invalid flat workspace key: {key!r}')
    return k


def _validate_def_name(name: Any) -> str:
    if not isinstance(name, str) or not _SAFE_DEF_RE.match(name) or name.startswith('_'):
        raise ValueError(f'Invalid workspace helper name: {name!r}')
    return name


def _extract_fn_source(fn: Callable[..., Any], script_source: str | None) -> str:
    try:
        target = inspect.unwrap(fn)
    except Exception:
        target = fn
    fn_name = getattr(target, '__name__', None)
    is_type = isinstance(target, type)
    code_obj = None if is_type else getattr(target, '__code__', None)
    fn_lineno = int(code_obj.co_firstlineno) if code_obj is not None else None
    fn_filename = str(code_obj.co_filename) if code_obj is not None else None
    # Strict origin guard: C builtins / external callables without __code__ must NEVER steal a same-named inline def.
    _PY_TPFLAGS_HEAPTYPE = 1 << 9
    if is_type:
        try:
            src_file = inspect.getsourcefile(target)
        except (TypeError, OSError):
            src_file = None
        from_inline_script = (
            bool(getattr(target, '__flags__', 0) & _PY_TPFLAGS_HEAPTYPE)
            and not inspect.isbuiltin(target)
            and src_file is None
        )
        node_types: tuple[type[ast.AST], ...] = (ast.ClassDef,)
    else:
        from_inline_script = (code_obj is not None) and (fn_filename in ('<workbench>', '<string>', '<input>'))
        node_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    if script_source and fn_name and fn_name != '<lambda>' and from_inline_script:
        try:
            tree = ast.parse(script_source)
            lines = script_source.splitlines(keepends=True)
            matches = [
                node for node in ast.walk(tree)
                if isinstance(node, node_types) and node.name == fn_name
            ]
            chosen = None
            if fn_lineno is not None:
                def _node_first_lines(n: ast.AST) -> set[int]:
                    out_lines = {int(n.lineno)}
                    decs = getattr(n, 'decorator_list', ()) or ()
                    if decs:
                        out_lines.add(min(int(d.lineno) for d in decs if getattr(d, 'lineno', None)))
                    return out_lines

                exact = [n for n in matches if fn_lineno in _node_first_lines(n)]
                if exact:
                    chosen = exact[-1]
            if chosen is None and is_type and matches:
                top_ids = {id(n) for n in tree.body}
                top_matches = [n for n in matches if id(n) in top_ids]
                chosen = top_matches[-1] if top_matches else matches[-1]
            if chosen is not None:
                # Start at chosen.lineno (def/class header) so inline wrapper decorators do not leak NameError on load_fn.
                start_line = int(chosen.lineno)
                end_line = int(getattr(chosen, 'end_lineno', chosen.lineno))
                seg = textwrap.dedent(''.join(lines[start_line - 1:end_line]))
                if seg.strip():
                    return seg
        except Exception:
            pass
    try:
        return textwrap.dedent(inspect.getsource(target))
    except Exception as exc:
        raise ValueError(f'Could not extract Python source for {fn!r}; pass source string directly') from exc


def _check_json_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f'Workspace JSON value must be finite, got {obj!r}')
        return obj
    if isinstance(obj, np.generic):
        return _check_json_finite(obj.item())
    if isinstance(obj, dict):
        return {str(k): _check_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_check_json_finite(v) for v in obj]
    return obj


class _ReadOnlyDefNamespace:
    __slots__ = ('_name', '_symbols')

    def __init__(self, name: str, symbols: dict[str, Any]):
        object.__setattr__(self, '_name', name)
        object.__setattr__(self, '_symbols', dict(symbols))

    def __getattr__(self, item: str) -> Any:
        syms = object.__getattribute__(self, '_symbols')
        if item in syms:
            return syms[item]
        raise AttributeError(item)

    def __dir__(self) -> list[str]:
        return sorted(object.__getattribute__(self, '_symbols').keys())

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('Workspace helper namespace is read-only')


class FlatWorkspace:
    """Flat-key persistent workspace with parameterized helpers, AST-validated defs, and array LRU."""

    def __init__(
        self,
        root: Path | str,
        *,
        context_meta: Mapping[str, Any] | None = None,
        max_array_bytes: int = DEFAULT_MAX_ARRAY_BYTES,
        script_source: str | None = None,
        candidate_rehydrator: Callable[[dict[str, Any], dict[str, np.ndarray]], Any] | None = None,
        stdout_write: Callable[[str], Any] | None = None,
        exec_globals: Mapping[str, Any] | None = None,
    ):
        self._root = Path(root).resolve()
        self._arrays_dir = self._root / 'arrays'
        self._defs_dir = self._root / 'defs'
        self._index_path = self._root / 'INDEX.json'
        self._context_meta = dict(context_meta or {})
        self._max_array_bytes = max(1, int(max_array_bytes))
        self._script_source = script_source
        self._candidate_rehydrator = candidate_rehydrator
        self._stdout_write = stdout_write or (lambda _s: None)
        self._exec_globals: dict[str, Any] = {}
        if exec_globals is not None:
            self.bind_exec_globals(exec_globals)
        for d in (self._root, self._arrays_dir, self._defs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def set_script_source(self, source: str | None) -> str | None:
        """Bind active sandbox script source so ``save_fn(name, fn)`` can extract inline defs."""
        prev = self._script_source
        self._script_source = str(source) if source is not None else None
        return prev

    def bind_exec_globals(self, extra: Mapping[str, Any]) -> None:
        if not isinstance(extra, Mapping):
            raise TypeError(f'exec_globals must be a Mapping, got {type(extra).__name__}')
        for k, v in extra.items():
            ks = str(k)
            if ks and not ks.startswith('_'):
                self._exec_globals[ks] = v

    def _load_index(self) -> dict[str, Any]:
        if self._index_path.is_file():
            try:
                doc = json.loads(self._index_path.read_text(encoding='utf-8'))
                if isinstance(doc, dict) and isinstance(doc.get('entries'), dict):
                    doc.setdefault('seq', 0)
                    doc.setdefault('defs', {})
                    return doc
            except Exception:
                pass
        return dict(schema='trajectory.workbench_workspace.v1', seq=0, entries={}, defs={})

    def _save_index(self, doc: dict[str, Any]) -> None:
        _write_text_atomic(self._index_path, json.dumps(doc, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')

    def _evict_arrays_lru(self, doc: dict[str, Any], *, protect_key: str | None = None) -> None:
        entries = doc['entries']
        arr_items = [
            (k, e)
            for k, e in entries.items()
            if isinstance(e, dict)
            and e.get('kind') == 'ndarray'
            and not str(k).startswith(PROTECTED_OFFER_PREFIX)
            and not bool(e.get('read_only'))
        ]
        total = sum(int(e.get('byte_size', 0)) for _, e in arr_items)
        if total <= self._max_array_bytes:
            return
        arr_items.sort(key=lambda kv: (int(kv[1].get('access_seq', 0)), str(kv[0])))
        for k, e in arr_items:
            if total <= self._max_array_bytes:
                break
            if k == protect_key or str(k).startswith(PROTECTED_OFFER_PREFIX) or bool(e.get('read_only')):
                continue
            if e.get('file'):
                try:
                    (self._root / str(e['file'])).unlink(missing_ok=True)
                except OSError:
                    pass
            total -= int(e.get('byte_size', 0))
            entries.pop(k, None)

    def _public_meta(self, e: Mapping[str, Any]) -> dict[str, Any]:
        return dict(
            key=e['key'],
            kind=e['kind'],
            window_s=e.get('window_s'),
            checkpoint_id=e.get('checkpoint_id'),
            head_revision=e.get('head_revision'),
            start_state_digest=e.get('start_state_digest'),
            saved_at=e.get('saved_at'),
            last_used_at=e.get('last_used_at'),
            byte_size=int(e.get('byte_size', 0)),
            shape=e.get('shape'),
            dtype=e.get('dtype'),
            meta=dict(e.get('meta') or {}),
        )

    def put(self, key: str, value: Any, *, meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
        k = _validate_key(key)
        if k.startswith(PROTECTED_OFFER_PREFIX):
            raise PermissionError(
                f'Workspace key {k!r} is in the read-only {PROTECTED_OFFER_PREFIX!r} namespace; '
                f'copy to your own key or save_fn(...) to modify.'
            )
        user_meta = _check_json_finite(unfreeze_for_json(dict(meta or {})))
        now = _utc_now()

        with _workspace_lock(self._root):
            doc = self._load_index()
            old = doc['entries'].get(k)
            if isinstance(old, dict) and bool(old.get('read_only')):
                raise PermissionError(f'Workspace key {k!r} is read-only and cannot be overwritten.')
            if isinstance(old, dict) and old.get('file'):
                try:
                    (self._root / str(old['file'])).unlink(missing_ok=True)
                except OSError:
                    pass
            doc['seq'] = int(doc.get('seq', 0)) + 1
            cm = self._context_meta
            win = cm.get('window_s')
            entry: dict[str, Any] = dict(
                key=k,
                window_s=[float(win[0]), float(win[1])] if isinstance(win, (list, tuple)) and len(win) == 2 else None,
                checkpoint_id=cm.get('checkpoint_id'),
                head_revision=int(cm['head_revision']) if cm.get('head_revision') is not None else None,
                start_state_digest=cm.get('start_state_digest'),
                saved_at=now,
                last_used_at=now,
                access_seq=int(doc['seq']),
                meta=user_meta,
            )
            stem = re.sub(r'[^A-Za-z0-9._-]+', '_', k).strip('._')[:96] or 'entry'

            if isinstance(value, np.ndarray):
                arr = np.asarray(value)
                rel = f'arrays/{stem}.npz'
                fpath = self._root / rel
                tmp = fpath.with_name(f'.{fpath.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz')
                np.savez(tmp, data=arr)
                os.replace(tmp, fpath)
                entry.update(kind='ndarray', file=rel, shape=list(arr.shape), dtype=str(arr.dtype), byte_size=int(fpath.stat().st_size))
            elif isinstance(value, Candidate):
                rel = f'arrays/{stem}_cand.npz'
                fpath = self._root / rel
                arrs: dict[str, np.ndarray] = {}
                dense_meta: dict[str, Any] = {}
                for dk, dv in value.dense_commands.items():
                    if isinstance(dv, np.ndarray):
                        arrs[f'dense__{dk}'] = np.asarray(dv)
                    else:
                        dense_meta[str(dk)] = unfreeze_for_json(dv)
                tmp = fpath.with_name(f'.{fpath.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz')
                np.savez(tmp, **arrs)
                os.replace(tmp, fpath)
                entry.update(
                    kind='candidate',
                    file=rel,
                    byte_size=int(fpath.stat().st_size),
                    window_s=list(value.window_s),
                    start_state_digest=value.start_state_digest or entry.get('start_state_digest'),
                    cand_meta=_check_json_finite(dict(
                        base_cid=value.base_cid,
                        tail_mode=value.tail_mode,
                        cut_time_s=value.cut_time_s,
                        window_s=list(value.window_s),
                        start_state_digest=value.start_state_digest,
                        generator_id=value.generator_id,
                        representation=value.representation,
                        provenance=unfreeze_for_json(value.provenance) if value.provenance is not None else None,
                        is_fitted=value.is_fitted,
                        edits=unfreeze_for_json(value.edits),
                        dense_meta=dense_meta,
                    )),
                )
            else:
                clean = _check_json_finite(unfreeze_for_json(value))
                raw_b = json.dumps(clean, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
                entry.update(kind='json', value=clean, byte_size=len(raw_b))

            doc['entries'][k] = entry
            if entry['kind'] == 'ndarray':
                self._evict_arrays_lru(doc, protect_key=k)
            self._save_index(doc)
            return self._public_meta(entry)

    def get(self, key: str, default: Any = None) -> Any:
        k = _validate_key(key)
        with _workspace_lock(self._root):
            doc = self._load_index()
            e = doc['entries'].get(k)
            if not isinstance(e, dict):
                return default
            doc['seq'] = int(doc.get('seq', 0)) + 1
            e['last_used_at'] = _utc_now()
            e['access_seq'] = int(doc['seq'])
            self._save_index(doc)

            kind = e.get('kind')
            if kind == 'json':
                return e.get('value')
            fpath = self._root / str(e['file']) if e.get('file') else None
            if fpath is None or not fpath.is_file():
                return default
            if kind == 'ndarray':
                with np.load(fpath, allow_pickle=False) as npz:
                    return np.array(npz['data'], copy=True)
            if kind == 'candidate':
                with np.load(fpath, allow_pickle=False) as npz:
                    arrs = {f: np.array(npz[f], copy=True) for f in npz.files}
                cmeta = dict(e.get('cand_meta') or {})
                if self._candidate_rehydrator is not None:
                    return self._candidate_rehydrator(cmeta, arrs)
                dense = dict(cmeta.get('dense_meta') or {})
                dense.update({ak[7:]: av for ak, av in arrs.items() if ak.startswith('dense__')})
                return Candidate(
                    base_cid=cmeta.get('base_cid'),
                    tail_mode=cmeta.get('tail_mode', 'pass1_ref'),
                    cut_time_s=float(cmeta.get('cut_time_s', 0.0)),
                    window_s=tuple(cmeta.get('window_s') or (0.0, 0.0)),
                    start_state_digest=str(cmeta.get('start_state_digest', '')),
                    dense_commands=dense,
                    edits=cmeta.get('edits') or (),
                    runtime_hook=None,
                    generator_id=str(cmeta.get('generator_id') or 'dense_direct'),
                    representation=cmeta.get('representation'),
                    provenance=cmeta.get('provenance'),
                    is_fitted=bool(cmeta.get('is_fitted', True)),
                )
            return default

    @staticmethod
    def _select_def_export(dname: str, exported: dict[str, Any]) -> tuple[str, str | None, Any]:
        if dname in exported:
            return 'named', dname, exported[dname]
        if len(exported) == 1:
            only_name = next(iter(exported))
            return 'single', only_name, exported[only_name]
        return 'namespace', None, exported

    def _inspect_def_exports(self, dname: str, rec: dict[str, Any]) -> dict[str, Any]:
        rel = rec.get('file')
        if not rel:
            return {}
        defs_root = self._defs_dir.resolve()
        fpath = self._root / str(rel)
        try:
            if not (fpath.is_file() and not fpath.is_symlink() and fpath.resolve().is_relative_to(defs_root)):
                return {}
            src = fpath.read_text(encoding='utf-8')
            tree = ast.parse(src)
        except Exception:
            return {}

        public_exports: dict[str, str] = {}
        fn_signatures: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith('_'):
                    continue
                prefix = 'async def' if isinstance(node, ast.AsyncFunctionDef) else 'def'
                args_str = ast.unparse(node.args)
                ret_str = f' -> {ast.unparse(node.returns)}' if node.returns is not None else ''
                public_exports[node.name] = 'function'
                fn_signatures[node.name] = f'{prefix} {node.name}({args_str}){ret_str}'
            elif isinstance(node, ast.ClassDef):
                if not node.name.startswith('_'):
                    public_exports[node.name] = 'class'
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and not tgt.id.startswith('_'):
                        public_exports[tgt.id] = 'value'
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and not node.target.id.startswith('_'):
                    public_exports[node.target.id] = 'value'

        if not public_exports:
            return {}
        mode, sym_name, sym_kind = self._select_def_export(dname, public_exports)
        out: dict[str, Any] = {'exports': list(public_exports.keys())}
        if fn_signatures:
            out['signatures'] = dict(fn_signatures)
        if mode in ('named', 'single') and sym_name is not None:
            out['export_kind'] = sym_kind
            if sym_name in fn_signatures:
                out['signature'] = fn_signatures[sym_name]
        else:
            out['export_kind'] = 'namespace'
        return out

    def _public_def_meta(self, dname: str, rec: Mapping[str, Any]) -> dict[str, Any]:
        item = dict(rec)
        item['kind'] = 'def'
        item.setdefault('key', dname)
        item.setdefault('name', dname)
        rel = item.get('file')
        if not item.get('sha256') and rel:
            fpath = self._root / str(rel)
            try:
                if fpath.is_file() and not fpath.is_symlink() and fpath.resolve().is_relative_to(self._defs_dir.resolve()):
                    item['sha256'] = hashlib.sha256(fpath.read_bytes()).hexdigest()
            except OSError:
                pass
        item.update(self._inspect_def_exports(dname, item))
        return item

    def meta(self, key: str | None = None) -> dict[str, Any] | None:
        if key is None:
            with _workspace_lock(self._root):
                doc = self._load_index()
                entries = {
                    k: self._public_meta(e)
                    for k, e in sorted((doc.get('entries') or {}).items())
                    if isinstance(e, dict)
                }
                defs = {
                    name: self._public_def_meta(str(name), rec)
                    for name, rec in sorted((doc.get('defs') or {}).items())
                    if isinstance(rec, dict)
                }
                return dict(entries=entries, defs=defs)
        k = _validate_key(key)
        with _workspace_lock(self._root):
            doc = self._load_index()
            e = (doc.get('entries') or {}).get(k)
            if isinstance(e, dict):
                return self._public_meta(e)
            drec = (doc.get('defs') or {}).get(k)
            if isinstance(drec, dict):
                return self._public_def_meta(k, drec)
            return None

    def keys(self, prefix: str | None = None) -> list[str]:
        with _workspace_lock(self._root):
            all_keys = sorted(self._load_index()['entries'].keys())
            return all_keys if prefix is None else [k for k in all_keys if k.startswith(str(prefix))]

    def items(self) -> list[tuple[str, Any]]:
        return [(k, self.get(k)) for k in self.keys()]

    def delete(self, key: str) -> bool:
        k = _validate_key(key)
        if k.startswith(PROTECTED_OFFER_PREFIX):
            raise PermissionError(
                f'Workspace key {k!r} is in the read-only {PROTECTED_OFFER_PREFIX!r} namespace and cannot be deleted by solver code.'
            )
        with _workspace_lock(self._root):
            doc = self._load_index()
            existing = doc['entries'].get(k)
            if isinstance(existing, dict) and bool(existing.get('read_only')):
                raise PermissionError(f'Workspace key {k!r} is read-only and cannot be deleted.')
            e = doc['entries'].pop(k, None)
            if e is None:
                return False
            if isinstance(e, dict) and e.get('file'):
                try:
                    (self._root / str(e['file'])).unlink(missing_ok=True)
                except OSError:
                    pass
            self._save_index(doc)
            return True

    def define(self, name: str, fn_or_src: Callable[..., Any] | str, *, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        dname = _validate_def_name(name)
        src = fn_or_src if isinstance(fn_or_src, str) else _extract_fn_source(fn_or_src, self._script_source)
        validate_code(src, filename=f'<workspace_def:{dname}>')
        written_text = src.rstrip() + '\n'
        sha = hashlib.sha256(written_text.encode('utf-8')).hexdigest()
        clean_params = _check_json_finite(unfreeze_for_json(dict(params))) if isinstance(params, Mapping) else None
        with _workspace_lock(self._root):
            doc = self._load_index()
            rel = f'defs/{dname}.py'
            _write_text_atomic(self._root / rel, written_text)
            rec: dict[str, Any] = dict(name=dname, file=rel, saved_at=_utc_now(), chars=len(src), sha256=sha)
            if clean_params is not None:
                rec['params'] = clean_params
            doc.setdefault('defs', {})[dname] = rec
            self._save_index(doc)
            return self._public_def_meta(dname, rec)

    def save_fn(self, name: str, fn_or_src: Callable[..., Any] | str, *, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Persist a parameterized AST-validated helper function and its JSON parameter defaults."""
        return self.define(name, fn_or_src, params=params)

    def source(self, name: str, default: Any = _MISSING) -> str:
        dname = _validate_def_name(name)
        defs_root = self._defs_dir.resolve()
        with _workspace_lock(self._root):
            doc = self._load_index()
            rec = (doc.get('defs') or {}).get(dname)
            fpath = self._defs_dir / f'{dname}.py'
            valid_file = False
            try:
                if isinstance(rec, dict) and fpath.is_file() and not fpath.is_symlink() and fpath.resolve().is_relative_to(defs_root):
                    valid_file = True
            except OSError:
                valid_file = False
            if not valid_file:
                if default is not _MISSING:
                    return default
                raise KeyError(f'Unknown workspace helper: {dname!r}')
            return fpath.read_text(encoding='utf-8')

    def use(self, name: str) -> Any:
        dname = _validate_def_name(name)
        with _workspace_lock(self._root):
            fpath = self._defs_dir / f'{dname}.py'
            if not fpath.is_file():
                raise KeyError(f'Unknown workspace helper: {dname!r}')
            src = fpath.read_text(encoding='utf-8')
        tree = validate_code(src, filename=f'<workspace_def:{dname}>')
        import mujoco
        from scipy.spatial.transform import Rotation

        ns: dict[str, Any] = {
            'np': np,
            'math': math,
            'json': json,
            'mujoco': mujoco,
            'Rotation': Rotation,
            'Pose': Pose,
            'world_to_frame': world_to_frame,
            'frame_to_world': frame_to_world,
            'rigid_carry': rigid_carry,
        }
        for k, v in self._exec_globals.items():
            if isinstance(k, str) and k and not k.startswith('_'):
                ns[k] = v
        ns = {k: wrap_module_proxy(v) for k, v in ns.items()}
        preloaded = dict(ns)
        ns['__builtins__'] = make_safe_builtins(self._stdout_write, namespace_ref=ns)
        exec(compile(tree, f'<workspace_def:{dname}>', 'exec'), ns, ns)
        exported = {
            k: v for k, v in ns.items()
            if not k.startswith('_') and (k not in preloaded or v is not preloaded[k])
        }
        mode, _, selected = self._select_def_export(dname, exported)
        return selected if mode in ('named', 'single') else _ReadOnlyDefNamespace(dname, exported)

    def load_fn(self, name: str, **override_params: Any) -> Any:
        """Load a parameterized helper via ``use(name)`` with stored/overridden defaults bound."""
        dname = _validate_def_name(name)
        with _workspace_lock(self._root):
            doc = self._load_index()
            rec = (doc.get('defs') or {}).get(dname)
            if not isinstance(rec, dict):
                raise KeyError(f'Unknown workspace helper: {dname!r}')
            stored_params = dict(rec.get('params') or {})
        merged = dict(stored_params)
        merged.update(override_params)
        obj = self.use(dname)
        if not merged or not callable(obj):
            return obj
        sig = inspect.signature(obj)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if 'params' in sig.parameters and 'params' not in merged and not all(k in sig.parameters for k in merged):
            @functools.wraps(obj)
            def _bound_params_dict(*args: Any, **kwargs: Any) -> Any:
                call_params = dict(merged)
                if 'params' in kwargs and isinstance(kwargs['params'], Mapping):
                    call_params.update(kwargs.pop('params'))
                return obj(*args, params=call_params, **kwargs)
            return _bound_params_dict
        bind_kwargs = {k: v for k, v in merged.items() if has_varkw or k in sig.parameters}
        if not bind_kwargs:
            return obj

        @functools.wraps(obj)
        def _bound_fn(*args: Any, **kwargs: Any) -> Any:
            final_kw = dict(bind_kwargs)
            final_kw.update(kwargs)
            return obj(*args, **final_kw)

        setattr(_bound_fn, 'bound_params', dict(bind_kwargs))
        return _bound_fn

    @staticmethod
    def read_index_summary(root: Path | str) -> dict[str, Any] | None:
        index_path = Path(root) / 'INDEX.json'
        if not index_path.is_file():
            return None
        try:
            doc = json.loads(index_path.read_text(encoding='utf-8'))
        except Exception:
            return None
        if not isinstance(doc, dict):
            return None
        entries = doc.get('entries') if isinstance(doc.get('entries'), dict) else {}
        defs = doc.get('defs') if isinstance(doc.get('defs'), dict) else {}
        keys = [
            {'key': str(k), 'kind': str(e.get('kind') or 'unknown')}
            for k, e in sorted(entries.items())
            if isinstance(e, dict)
        ]
        def_names = sorted(str(d) for d in defs.keys())
        if not keys and not def_names:
            return None
        return dict(keys=keys, defs=def_names)

    def summary(self) -> dict[str, Any]:
        with _workspace_lock(self._root):
            doc = self._load_index()
            entries = doc['entries']
            arr_bytes = sum(int(e.get('byte_size', 0)) for e in entries.values() if isinstance(e, dict) and e.get('kind') == 'ndarray')
            return dict(
                keys=sorted(entries.keys()),
                count=len(entries),
                defs=sorted((doc.get('defs') or {}).keys()),
                total_array_bytes=arr_bytes,
                max_array_bytes=self._max_array_bytes,
                root=str(self._root),
            )

    def __repr__(self) -> str:
        s = self.summary()
        return f"FlatWorkspace(keys={s['count']}, defs={len(s['defs'])}, array_mb={s['total_array_bytes']/1048576:.2f}/{s['max_array_bytes']/1048576:.1f})"


def _detect_lab_only_script(rel_path: str, text: str) -> bool:
    if not str(rel_path).lower().endswith('.py'):
        return False
    if _LAB_ONLY_TOKEN_RE.search(text):
        return True
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ('lab', 'files') or alias.name.startswith(('harness.research',)):
                    return True
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or '')
            if mod in ('lab', 'files') or mod.startswith('harness.research'):
                return True
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in ('lab', 'files'):
                return True
    return False


def mount_research_offer(
    workspace_root: Path | str,
    snapshot_id: str,
    assets: Mapping[str, str],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Host-only: mount immutable read-only research offer copies under ``research_offer/<snapshot_id>/``.

    Never auto-executes delivered strings, never overwrites solver keys/defs, and marks any
    Python file depending on lab-private ``lab``/``files`` symbols as ``lab_only=True``.
    """
    sid = str(snapshot_id or '').strip()
    if not _SAFE_OFFER_ID_RE.match(sid) or '..' in sid:
        raise ValueError(f'Invalid snapshot_id for research offer: {snapshot_id!r}')
    ws = FlatWorkspace(workspace_root)
    now = _utc_now()
    mounted_keys: list[str] = []
    asset_records: list[dict[str, Any]] = []
    has_lab_only = False

    with _workspace_lock(ws._root):
        doc = ws._load_index()
        prefix = f'{PROTECTED_OFFER_PREFIX}{sid}/'
        # Replace only prior entries of the EXACT same snapshot_id (never touch solver keys or other snapshots)
        for old_k in [k for k in list(doc['entries'].keys()) if k.startswith(prefix)]:
            doc['entries'].pop(old_k, None)

        for raw_rel, raw_text in sorted(assets.items()):
            rel_clean = str(raw_rel or '').strip().lstrip('/')
            if not rel_clean or '..' in Path(rel_clean).parts:
                raise ValueError(f'Invalid asset relative path in research offer: {raw_rel!r}')
            text = str(raw_text)
            sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
            lab_only = _detect_lab_only_script(rel_clean, text)
            if lab_only:
                has_lab_only = True
            safe_rel = re.sub(r'[^A-Za-z0-9._/-]+', '_', rel_clean).strip('/')
            safe_rel = re.sub(r'\.{2,}', '_', safe_rel)
            if len(f'{prefix}assets/{safe_rel}') > 120:
                safe_rel = f'{safe_rel[:72]}_{sha[:12]}'
            wkey = _validate_key(f'{prefix}assets/{safe_rel}')
            doc['seq'] = int(doc.get('seq', 0)) + 1
            payload = {
                'schema': 'trajectory.workspace_research_offer_asset.v1',
                'snapshot_id': sid,
                'rel_path': rel_clean,
                'sha256': sha,
                'read_only': True,
                'lab_only': bool(lab_only),
                'production_compatible': not bool(lab_only),
                'content': text,
            }
            raw_b = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
            doc['entries'][wkey] = {
                'key': wkey,
                'kind': 'json',
                'read_only': True,
                'protected_namespace': PROTECTED_OFFER_PREFIX,
                'snapshot_id': sid,
                'value': payload,
                'byte_size': len(raw_b),
                'saved_at': now,
                'last_used_at': now,
                'access_seq': int(doc['seq']),
                'meta': {
                    'read_only': True,
                    'snapshot_id': sid,
                    'sha256': sha,
                    'lab_only': bool(lab_only),
                    'production_compatible': not bool(lab_only),
                },
            }
            mounted_keys.append(wkey)
            asset_records.append({
                'key': wkey,
                'rel_path': rel_clean,
                'sha256': sha,
                'bytes': len(text.encode('utf-8')),
                'lab_only': bool(lab_only),
                'production_compatible': not bool(lab_only),
            })

        manifest_key = _validate_key(f'{prefix}MANIFEST')
        manifest_val = _check_json_finite(unfreeze_for_json({
            'schema': 'trajectory.workspace_research_offer_manifest.v1',
            'snapshot_id': sid,
            'mounted_at': now,
            'read_only': True,
            'production_compatible': not has_lab_only,
            'has_lab_only_assets': bool(has_lab_only),
            'assets': asset_records,
            'metadata': dict(metadata or {}),
        }))
        doc['seq'] = int(doc.get('seq', 0)) + 1
        m_raw = json.dumps(manifest_val, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
        doc['entries'][manifest_key] = {
            'key': manifest_key,
            'kind': 'json',
            'read_only': True,
            'protected_namespace': PROTECTED_OFFER_PREFIX,
            'snapshot_id': sid,
            'value': manifest_val,
            'byte_size': len(m_raw),
            'saved_at': now,
            'last_used_at': now,
            'access_seq': int(doc['seq']),
            'meta': {'read_only': True, 'snapshot_id': sid, 'production_compatible': not has_lab_only},
        }
        ws._save_index(doc)
        return {
            'snapshot_id': sid,
            'manifest_key': manifest_key,
            'mounted_keys': mounted_keys,
            'production_compatible': not has_lab_only,
            'has_lab_only_assets': bool(has_lab_only),
            'assets': asset_records,
        }


def withdraw_research_offer(workspace_root: Path | str, snapshot_id: str) -> dict[str, Any]:
    """Host-only: cleanly withdraw a mounted read-only research offer without touching solver keys."""
    sid = str(snapshot_id or '').strip()
    if not _SAFE_OFFER_ID_RE.match(sid) or '..' in sid:
        raise ValueError(f'Invalid snapshot_id: {snapshot_id!r}')
    ws = FlatWorkspace(workspace_root)
    prefix = f'{PROTECTED_OFFER_PREFIX}{sid}/'
    with _workspace_lock(ws._root):
        doc = ws._load_index()
        removed = sorted(k for k in list(doc['entries'].keys()) if k.startswith(prefix))
        for k in removed:
            doc['entries'].pop(k, None)
        if removed:
            ws._save_index(doc)
        return {'snapshot_id': sid, 'removed_keys': removed, 'withdrawn': bool(removed)}


def list_research_offers(workspace_root: Path | str) -> list[dict[str, Any]]:
    """Host-only: list currently mounted read-only research offers."""
    ws = FlatWorkspace(workspace_root)
    with _workspace_lock(ws._root):
        doc = ws._load_index()
        out: list[dict[str, Any]] = []
        for k, e in sorted((doc.get('entries') or {}).items()):
            if k.startswith(PROTECTED_OFFER_PREFIX) and k.endswith('/MANIFEST') and isinstance(e, dict):
                val = e.get('value')
                if isinstance(val, dict):
                    out.append(dict(val))
        return out


__all__ = [
    'DEFAULT_MAX_ARRAY_BYTES',
    'FlatWorkspace',
    'PROTECTED_OFFER_PREFIX',
    'list_research_offers',
    'mount_research_offer',
    'withdraw_research_offer',
]
