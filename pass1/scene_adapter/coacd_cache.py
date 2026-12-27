"""Single-source-of-truth (SSOT) content-addressed CoACD cache & fidelity-escalation engine.

Shared identically by:
- Stage 3 ``pass1/scene_adapter/adapter.py::collision_parts``
- Stage F ``pass1/recon/scene_verifier.py`` and ``pass1/recon/scene_ops.py`` / ``blender_mesh_editor.py``

Guarantees 100% identical 64-hex cache keys, ``_fidelity_decisions/`` bloat-escalation records,
and convex-hull collision parts across Stage F and Stage 3 (zero divergence, zero duplicate CoACD runs).
"""
from __future__ import annotations

import ast
import contextlib
import copy
import errno
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Mapping


COLLISION_CACHE_DIR_ENV = 'SPLINE_COLLISION_CACHE_DIR'
_COACD_KEY_LOCKS_GUARD = threading.Lock()
_COACD_KEY_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_COACD_DEFAULTS_CACHE: dict[tuple[str, int, int], tuple[dict[str, Any], set[str] | None, bool]] = {}


class ConversionError(ValueError):
    pass


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise ConversionError(message)


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _dump(path: str | Path, value: Any) -> None:
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _ref(path: str | Path) -> dict[str, str]:
    p = Path(path).resolve()
    return {'path': str(p), 'sha256': _sha(p)}


def _sanitize_cache_entity_token(entity_id: Any) -> str:
    """Sanitize entity_id for safe single-segment cache subdirectory names (zero traversal, collision-resistant)."""
    raw = str(entity_id or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    if not cleaned or cleaned in (".", ".."):
        cleaned = "object"
    cleaned = cleaned[:64]
    if cleaned != raw:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned}_{digest}"
    return cleaned


def _assert_subdir_within(target: Path, parent: Path, *, label: str) -> Path:
    parent_res = parent.resolve()
    target_res = target.resolve()
    try:
        rel = target_res.relative_to(parent_res)
    except ValueError as exc:
        raise ConversionError(f"Unsafe {label} path {str(target)!r} escapes {str(parent_res)!r}") from exc
    if not rel.parts:
        raise ConversionError(f"Unsafe {label} path {str(target)!r} resolves to parent root {str(parent_res)!r}")
    return target_res


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _extract_official_coacd_signature(official_path: str | Path):
    """Extract literal defaults and accepted keyword names of `coacd_convex_decomp` via AST."""
    path = Path(official_path)
    if not path.is_file():
        return {}, None, False
    try:
        st = path.stat()
    except OSError:
        return {}, None, False
    cache_id = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _COACD_DEFAULTS_CACHE.get(cache_id)
    if cached is not None:
        return copy.deepcopy(cached)
    defaults: dict[str, Any] = {}
    accepted: set[str] | None = None
    has_var_kw = False
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == 'coacd_convex_decomp':
                pos_args = list(node.args.posonlyargs) + list(node.args.args)
                pos_defaults = list(node.args.defaults)
                offset = len(pos_args) - len(pos_defaults)
                for arg, default_node in zip(pos_args[offset:], pos_defaults, strict=True):
                    try:
                        defaults[arg.arg] = ast.literal_eval(default_node)
                    except (ValueError, SyntaxError):
                        continue
                for arg, default_node in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                    if default_node is not None:
                        try:
                            defaults[arg.arg] = ast.literal_eval(default_node)
                        except (ValueError, SyntaxError):
                            continue
                has_var_kw = node.args.kwarg is not None
                accepted = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
                break
    except (OSError, SyntaxError, ValueError):
        defaults = {}
        accepted = None
        has_var_kw = False
    result = (defaults, accepted, has_var_kw)
    _COACD_DEFAULTS_CACHE[cache_id] = copy.deepcopy(result)
    return result


def _extract_official_coacd_defaults(official_path: str | Path) -> dict[str, Any]:
    """Extract literal default arguments of `coacd_convex_decomp` via AST without importing CoACD."""
    defaults, _, _ = _extract_official_coacd_signature(official_path)
    return defaults


def _effective_coacd_parameters(module_root: str | Path, parameters: Mapping[str, Any] | None):
    official = Path(module_root) / 'retargeting/pipeline/decompose_mesh.py'
    defaults, accepted, has_var_kw = _extract_official_coacd_signature(official)
    effective = dict(defaults)
    raw_params = parameters or {}
    if accepted is not None and not has_var_kw:
        filtered = {k: v for k, v in raw_params.items() if k in accepted}
    else:
        filtered = dict(raw_params)
    effective.update(filtered)
    return effective, _canonical_json_sha256(effective)


def _read_dist_info_version(metadata_path: str | Path) -> str | None:
    try:
        for line in Path(metadata_path).read_text(encoding='utf-8', errors='replace').splitlines():
            if not line.strip():
                break
            if line.lower().startswith('version:'):
                version = line.split(':', 1)[1].strip()
                if version:
                    return version
    except OSError:
        return None
    return None


def _resolve_coacd_version(config: Mapping[str, Any] | None, base: str | Path | None = None) -> str | None:
    """Resolve installed `coacd` version for the worker interpreter without spawning a subprocess."""
    configured_python = (config or {}).get('python')
    if configured_python:
        py_path = Path(configured_python)
        if not py_path.is_absolute() and base is not None:
            py_path = Path(base) / py_path
        venv_root = py_path.parent.parent
        candidates = []
        for lib_name in ('lib', 'lib64'):
            lib_dir = venv_root / lib_name
            if not lib_dir.is_dir():
                continue
            for pattern in (
                'python*/site-packages/coacd-*.dist-info/METADATA',
                'python*/site-packages/coacd.dist-info/METADATA',
                'python*/dist-packages/coacd-*.dist-info/METADATA',
                'python*/dist-packages/coacd.dist-info/METADATA',
            ):
                candidates.extend(sorted(lib_dir.glob(pattern)))
        for metadata_path in candidates:
            version = _read_dist_info_version(metadata_path)
            if version:
                return version
        return None
    try:
        return importlib.metadata.version('coacd')
    except importlib.metadata.PackageNotFoundError:
        return None


def resolve_collision_cache_root(inputs: Any) -> Path | None:
    """Resolve persistent shared collision cache directory across runs."""
    env_dir = os.environ.get(COLLISION_CACHE_DIR_ENV)
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip()).expanduser().resolve()
    shared_root = (inputs.document or {}).get('collision_cache_root')
    if shared_root:
        return inputs.resolve(shared_root)
    run_root = Path(inputs.run_root).resolve()
    for ancestor in (run_root, *run_root.parents):
        if ancestor.name == 'runs' and ancestor.parent != ancestor:
            existing_legacy = ancestor.parent / '.coacd_cache'
            if existing_legacy.is_dir():
                return existing_legacy.resolve()
            return (ancestor.parent / '.collision_cache').resolve()
    return None


@contextlib.contextmanager
def _coacd_shared_entry_lock(entry: str | Path | None):
    """Coordinate concurrent threads and processes targeting the same shared cache key."""
    if entry is None:
        yield
        return
    entry_p = Path(entry).resolve()
    lock_key = (str(entry_p.parent), entry_p.name)
    with _COACD_KEY_LOCKS_GUARD:
        thread_lock = _COACD_KEY_LOCKS.setdefault(lock_key, threading.Lock())
    with thread_lock:
        locks_dir = entry_p.parent / '.locks'
        locks_dir.mkdir(parents=True, exist_ok=True)
        lock_file = locks_dir / (entry_p.name + '.lock')
        try:
            import fcntl
        except ImportError:
            fcntl = None
        with lock_file.open('a+') as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle, fcntl.LOCK_UN)


def _is_stale_degraded_seam_weld_receipt(receipt: Mapping[str, Any]) -> bool:
    """Detect pre-R7.9 cached receipts where exact_seam_weld may have degraded a mesh without the manifold guard."""
    if not receipt.get('exact_seam_weld'):
        return False
    if receipt.get('exact_seam_weld_rejected_degradation') is True:
        return False
    if 'exact_seam_weld_applied' in receipt:
        return False
    audit = receipt.get('source_manifold_audit')
    if not isinstance(audit, Mapping) or not audit.get('welded'):
        return False
    if audit.get('strict_watertight_manifold'):
        return False
    return True


def _validate_coacd_receipt_and_parts(
    receipt,
    base_folder,
    asset,
    module_root,
    parameters,
    schema,
    *,
    effective_parameters=None,
    official_source_sha256=None,
    coacd_version=None,
    relative_part_names=False,
    strict_fresh=False,
):
    _require(isinstance(receipt, dict), 'CoACD receipt must be a JSON object')
    _require(receipt.get('schema') == schema and receipt.get('status') == 'complete',
             'CoACD receipt is incomplete')
    if not strict_fresh:
        _require(
            not _is_stale_degraded_seam_weld_receipt(receipt),
            'Stale pre-R7.9 degraded exact_seam_weld cache entry',
        )
    input_mesh = receipt.get('input_mesh')
    _require(isinstance(input_mesh, dict) and input_mesh.get('sha256') == asset['sha256'],
             'CoACD receipt input/parameter binding mismatch')
    if strict_fresh:
        _require(receipt.get('module_root') == str(module_root) and receipt.get('parameters') == parameters,
                 'CoACD receipt input/parameter binding mismatch')
    else:
        official_rec = receipt.get('official_source')
        if official_source_sha256 is not None and isinstance(official_rec, dict) and official_rec.get('sha256') is not None:
            _require(official_rec.get('sha256') == official_source_sha256,
                     'Cached CoACD receipt official_source mismatch')
        else:
            _require(receipt.get('module_root') == str(module_root),
                     'Cached CoACD receipt input/parameter binding mismatch')
        rec_effective = receipt.get('effective_parameters')
        if effective_parameters is not None and isinstance(rec_effective, dict):
            _require(_canonical_json_sha256(rec_effective) == _canonical_json_sha256(effective_parameters),
                     'Cached CoACD receipt effective_parameters mismatch')
        else:
            _require(receipt.get('parameters') == parameters,
                     'Cached CoACD receipt input/parameter binding mismatch')
        if coacd_version is not None:
            rec_env = receipt.get('environment')
            _require(isinstance(rec_env, dict) and rec_env.get('coacd_version') == coacd_version,
                     'Cached CoACD receipt coacd_version mismatch')
    raw_parts = receipt.get('parts')
    _require(isinstance(raw_parts, list) and bool(raw_parts), 'Empty new CoACD decomposition')
    if 'part_count' in receipt:
        _require(receipt['part_count'] == len(raw_parts), 'CoACD receipt part_count mismatch')
    base_resolved = Path(base_folder).resolve()
    parts = []
    for item in raw_parts:
        _require(isinstance(item, dict) and isinstance(item.get('path'), str) and isinstance(item.get('sha256'), str),
                 'Malformed CoACD receipt part entry')
        name = item['path']
        if relative_part_names:
            part = (base_resolved / name).resolve()
            _require(Path(name).name == name and part.parent == base_resolved and part.suffix == '.obj'
                     and part.is_file() and part.stat().st_size > 0 and _sha(part) == item['sha256']
                     and part not in parts, 'Cached CoACD part path or checksum mismatch')
        else:
            part = Path(name).resolve()
            _require(part.is_relative_to(base_resolved) and part.is_file() and part.stat().st_size > 0,
                     'CoACD output part lies outside the new output or is empty')
            _require(part not in parts and _sha(part) == item['sha256'],
                     'CoACD output part hash mismatch or duplicate')
        parts.append(part)
    return parts


def _quarantine_corrupted_cache_entry(entry: str | Path) -> None:
    entry_p = Path(entry).resolve()
    if not entry_p.exists():
        return
    try:
        with tempfile.TemporaryDirectory(prefix='.coacd-corrupt-', dir=entry_p.parent) as work:
            target = Path(work) / 'discard'
            entry_p.rename(target)
    except OSError:
        shutil.rmtree(entry_p, ignore_errors=True)


def restore_cached_coacd(
    entry,
    folder,
    visual,
    asset,
    module_root,
    parameters,
    schema,
    *,
    effective_parameters=None,
    official_source_sha256=None,
    coacd_version=None,
):
    entry = Path(entry).resolve()
    folder = Path(folder).resolve()
    try:
        receipt = _read_json(entry / 'RECEIPT.json')
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ConversionError(f'Corrupted cached CoACD receipt at {entry}: {exc}') from exc
    parts = _validate_coacd_receipt_and_parts(
        receipt,
        entry,
        asset,
        module_root,
        parameters,
        schema,
        effective_parameters=effective_parameters,
        official_source_sha256=official_source_sha256,
        coacd_version=coacd_version,
        relative_part_names=True,
        strict_fresh=False,
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-', dir=folder.parent) as work:
        staging = Path(work) / 'entry'
        staging.mkdir()
        restored_receipt = copy.deepcopy(receipt)
        for part, item in zip(parts, restored_receipt['parts'], strict=True):
            target_stage = staging / part.name
            shutil.copyfile(part, target_stage)
            item['path'] = str(folder / part.name)
        restored_receipt['input_mesh'] = _ref(visual)
        restored_receipt['module_root'] = str(module_root)
        restored_receipt['parameters'] = copy.deepcopy(parameters)
        _dump(staging / 'RECEIPT.json', restored_receipt)
        staging.rename(folder)


def publish_cached_coacd(entry, receipt, paths, *, replace_corrupted: bool = False) -> None:
    entry = Path(entry).resolve()
    entry.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.coacd-', dir=entry.parent) as work:
        staging = Path(work) / 'entry'
        staging.mkdir()
        cache_receipt = copy.deepcopy(receipt)
        for path, item in zip(paths, cache_receipt['parts'], strict=True):
            shutil.copyfile(path, staging / path.name)
            item['path'] = path.name
        _dump(staging / 'RECEIPT.json', cache_receipt)
        if replace_corrupted and entry.exists():
            stale = Path(work) / 'stale'
            try:
                entry.rename(stale)
            except FileNotFoundError:
                pass
        try:
            staging.rename(entry)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not entry.is_dir():
                raise


def resolve_coacd_workers(max_workers=None) -> int:
    """Resolve bounded parallel CoACD worker count (default min(4, max(1, cpus // 2)))."""
    if max_workers is None:
        env_value = os.environ.get('TRAJECTORY_COACD_WORKERS')
        if env_value is not None and env_value.strip():
            try:
                max_workers = int(env_value.strip())
            except ValueError as exc:
                raise ConversionError(
                    f'TRAJECTORY_COACD_WORKERS must be a positive integer, got {env_value!r}'
                ) from exc
        else:
            from .coacd_worker import _effective_cpu_count
            max_workers = min(4, max(1, _effective_cpu_count() // 2))
    _require(type(max_workers) is int and max_workers >= 1,
             f'CoACD worker count must be a positive integer, got {max_workers!r}')
    return max_workers


def resolve_coacd_omp_threads(active_workers: int = 1, *, cpu_count=None, max_threads_per_worker=None) -> int:
    """Compute per-worker OpenMP thread cap (`max(1, min(cap, cpus // active_workers))`)."""
    from . import coacd_worker
    cap = coacd_worker.DEFAULT_MAX_OMP_THREADS if max_threads_per_worker is None else max_threads_per_worker
    try:
        return coacd_worker.resolve_omp_num_threads(
            active_workers,
            cpu_count=cpu_count,
            max_threads_per_worker=cap,
        )
    except ValueError as exc:
        raise ConversionError(str(exc)) from exc


def coacd_cache_key(
    input_mesh_sha256,
    official_source_sha256,
    canonical_effective_parameters_sha256,
    coacd_version,
    *,
    schema=None,
    policy_tag=None,
) -> str:
    """Content-addressed CoACD cache key bound strictly to mesh, official source, effective params, and CoACD version."""
    from . import coacd_worker
    payload = dict(
        input_mesh_sha256=input_mesh_sha256,
        official_source_sha256=official_source_sha256,
        canonical_effective_parameters_sha256=canonical_effective_parameters_sha256,
        coacd_version=coacd_version,
        part_schema=coacd_worker.SCHEMA if schema is None else schema,
    )
    if policy_tag is not None:
        payload['policy_tag'] = policy_tag
    return _canonical_json_sha256(payload)


def _coacd_cache_key(config, asset, module_root, parameters, schema, exporter_file=None, *, base=None, policy_tag=None) -> str:
    del exporter_file
    official = Path(module_root) / 'retargeting/pipeline/decompose_mesh.py'
    official_sha = _sha(official) if official.is_file() else None
    _, effective_params_sha = _effective_coacd_parameters(module_root, parameters)
    coacd_version = _resolve_coacd_version(config, base=base)
    return coacd_cache_key(
        asset['sha256'],
        official_sha,
        effective_params_sha,
        coacd_version,
        schema=schema,
        policy_tag=policy_tag,
    )


def _obj_complexity_key(path: str | Path) -> tuple[int, int]:
    """Return (size_bytes, face_count) so larger/heavier OBJ meshes start first."""
    p = Path(path)
    raw = p.read_bytes()
    face_count = raw.count(b'\nf ') + (1 if raw.startswith(b'f ') else 0)
    return len(raw), face_count


def _try_reuse_local_coacd_cache(
    inputs,
    cache_path,
    asset,
    module_root,
    parameters,
    schema,
    *,
    effective_parameters,
    official_source_sha256,
    coacd_version,
):
    if not cache_path.is_file():
        return None
    try:
        pointer = _read_json(cache_path)
        receipt_path = inputs.artifact(pointer, generated=False)
        receipt = _read_json(receipt_path)
        folder = receipt_path.parent
        paths = _validate_coacd_receipt_and_parts(
            receipt,
            folder,
            asset,
            module_root,
            parameters,
            schema,
            effective_parameters=effective_parameters,
            official_source_sha256=official_source_sha256,
            coacd_version=coacd_version,
            relative_part_names=False,
            strict_fresh=False,
        )
        return folder, receipt_path, receipt, paths
    except (ConversionError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        try:
            cache_path.unlink()
        except OSError:
            pass
        return None


def _run_single_coacd_pass(
    inputs,
    config,
    visual,
    asset,
    folder,
    parameters,
    *,
    active_workers: int = 1,
    omp_num_threads=None,
    exact_seam_weld: bool = False,
    direct_coacd_preprocess_mode=None,
    direct_coacd_extra=None,
    policy_tag=None,
):
    from . import coacd_worker
    SCHEMA, decompose = coacd_worker.SCHEMA, coacd_worker.decompose
    module_root = inputs.resolve(config['module_root'])
    folder = Path(folder).resolve()
    _require(not folder.exists(), 'Collision output must be new')
    official = module_root / 'retargeting/pipeline/decompose_mesh.py'
    official_sha = _sha(official) if official.is_file() else None
    effective_parameters, effective_params_sha = _effective_coacd_parameters(module_root, parameters)
    coacd_version = _resolve_coacd_version(config, base=inputs.base)
    cache_key = coacd_cache_key(
        asset['sha256'],
        official_sha,
        effective_params_sha,
        coacd_version,
        schema=SCHEMA,
        policy_tag=policy_tag,
    )
    cache_path = inputs.run_root / '.coacd_cache' / (cache_key + '.json')
    shared_dir = resolve_collision_cache_root(inputs)
    entry = shared_dir / cache_key if shared_dir is not None else None

    local_hit = _try_reuse_local_coacd_cache(
        inputs,
        cache_path,
        asset,
        module_root,
        parameters,
        SCHEMA,
        effective_parameters=effective_parameters,
        official_source_sha256=official_sha,
        coacd_version=coacd_version,
    )
    reused = local_hit is not None
    from_shared = False
    if reused:
        folder, receipt_path, receipt, paths = local_hit
        _require(_sha(visual) == asset['sha256'], 'Final collision input changed during decomposition')
    else:
        with _coacd_shared_entry_lock(entry):
            corrupted_shared = False
            if entry is not None and entry.is_dir():
                try:
                    restore_cached_coacd(
                        entry,
                        folder,
                        visual,
                        asset,
                        module_root,
                        parameters,
                        SCHEMA,
                        effective_parameters=effective_parameters,
                        official_source_sha256=official_sha,
                        coacd_version=coacd_version,
                    )
                    from_shared = True
                except (ConversionError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    corrupted_shared = True
                    shutil.rmtree(folder, ignore_errors=True)
                    _quarantine_corrupted_cache_entry(entry)
            if not from_shared:
                if omp_num_threads is None:
                    resolved_omp = resolve_coacd_omp_threads(active_workers)
                else:
                    _require(type(omp_num_threads) is int and omp_num_threads >= 1,
                             f'omp_num_threads must be a positive integer, got {omp_num_threads!r}')
                    resolved_omp = omp_num_threads
                if config.get('python'):
                    python = Path(config['python'])
                    if not python.is_absolute():
                        python = inputs.base / python
                    argv = [
                        str(python), '-B', str(Path(__file__).with_name('coacd_worker.py')),
                        '--mesh', str(visual), '--mesh-sha256', asset['sha256'],
                        '--module-root', str(module_root), '--parameters-json', json.dumps(parameters),
                        '--output', str(folder),
                    ]
                    if exact_seam_weld:
                        argv.append('--exact-seam-weld')
                    if direct_coacd_preprocess_mode is not None:
                        argv.extend(['--direct-coacd-preprocess-mode', str(direct_coacd_preprocess_mode)])
                    if direct_coacd_extra:
                        argv.extend(['--direct-coacd-extra-json', json.dumps(direct_coacd_extra, sort_keys=True)])
                    log_path = folder.with_name(folder.name + '.log')
                    child_env, _ = coacd_worker.worker_subprocess_env(
                        os.environ,
                        omp_num_threads=resolved_omp,
                    )
                    with log_path.open('x') as log:
                        completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False, env=child_env)
                    _require(completed.returncode == 0, 'CoACD worker failed; inspect ' + str(log_path))
                else:
                    if exact_seam_weld or direct_coacd_preprocess_mode is not None or direct_coacd_extra is not None:
                        decompose(
                            visual,
                            asset['sha256'],
                            module_root,
                            parameters,
                            folder,
                            exact_seam_weld=exact_seam_weld,
                            direct_coacd_preprocess_mode=direct_coacd_preprocess_mode,
                            direct_coacd_extra=direct_coacd_extra,
                        )
                    else:
                        decompose(visual, asset['sha256'], module_root, parameters, folder)
            _require(_sha(visual) == asset['sha256'], 'Final collision input changed during decomposition')
            receipt_path = folder / 'RECEIPT.json'
            receipt = _read_json(receipt_path)
            paths = _validate_coacd_receipt_and_parts(
                receipt,
                folder,
                asset,
                module_root,
                parameters,
                SCHEMA,
                effective_parameters=effective_parameters,
                official_source_sha256=official_sha,
                coacd_version=coacd_version,
                relative_part_names=False,
                strict_fresh=not from_shared,
            )
            if entry is not None and not from_shared:
                publish_cached_coacd(entry, receipt, paths, replace_corrupted=corrupted_shared)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.binding-', dir=cache_path.parent) as work:
            temporary = Path(work) / 'receipt.json'
            _dump(temporary, _ref(receipt_path))
            temporary.replace(cache_path)
    meta = {
        'method': 'coacd_convex_decomp',
        'parameters': parameters,
        'source_visual': _ref(visual),
        'receipt': _ref(receipt_path),
        'reused': reused or from_shared,
        'part_count': len(paths),
        'input_bbox': receipt['input_bbox'],
        'output_bbox': receipt['output_bbox'],
        'environment': receipt.get('environment'),
        'official_source': receipt.get('official_source'),
        'cache_key': cache_key,
        'omp_num_threads': receipt.get('omp_num_threads'),
    }
    return paths, meta


def collision_parts(inputs, products, asset, folder, *, active_workers: int = 1, omp_num_threads=None):
    """Authoritative SSOT CoACD decomposition with content-addressed cache & fidelity escalation."""
    config = inputs.document['collision']
    visual = inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']})
    if config['method'] == 'provided':
        receipt = _read_json(inputs.artifact(config['receipt'], generated=False))
        _require(receipt['assets_manifest_sha256'] == _sha(products['assets_path']) and
                 receipt['source_video_sha256'] == _sha(products['video']), 'Collision/source binding')
        entry = receipt['entities'][asset['id']]
        _require(entry['visual_asset_sha256'] == asset['sha256'], 'Collision/visual asset binding')
        paths = [inputs.artifact(p, generated=False) for p in entry['parts']]
        _require(paths, 'Empty collision decomposition')
        return paths, {'method': 'provided_fresh_decomposition', 'receipt': config['receipt']}
    _require(config['method'] == 'coacd', 'Fresh CoACD decomposition required; no hull fallback')
    parameters = copy.deepcopy(config.get('parameters', {}))

    from .collision_fidelity import (
        load_obj_mesh,
        measure_convex_union_bloat,
        resolve_fidelity_escalation_policy,
    )
    policy = resolve_fidelity_escalation_policy(config, document=inputs.document)
    if policy is None:
        return _run_single_coacd_pass(
            inputs,
            config,
            visual,
            asset,
            folder,
            parameters,
            active_workers=active_workers,
            omp_num_threads=omp_num_threads,
        )

    folder = Path(folder).resolve()
    _require(not folder.exists(), 'Collision output must be new')
    module_root = inputs.resolve(config['module_root'])
    official = module_root / 'retargeting/pipeline/decompose_mesh.py'
    official_sha = _sha(official) if official.is_file() else None
    _, def_params_sha = _effective_coacd_parameters(module_root, parameters)
    coacd_ver = _resolve_coacd_version(config, base=inputs.base)
    decision_key = _canonical_json_sha256(dict(
        mesh_sha=asset['sha256'],
        official_sha=official_sha,
        default_params_sha=def_params_sha,
        coacd_version=coacd_ver,
        fidelity_policy_sha=policy['policy_sha256'],
    ))
    shared_dir = resolve_collision_cache_root(inputs)
    decision_cache_dir = (
        (shared_dir / '_fidelity_decisions')
        if shared_dir is not None
        else (inputs.run_root / '.coacd_cache' / '_fidelity_decisions')
    )
    decision_file = decision_cache_dir / f'{decision_key}.json'

    hifi_params = copy.deepcopy(policy['high_fidelity_parameters'])
    direct_params_bound = None
    if policy['use_exact_weld_off_when_strict_watertight']:
        off_defaults = _extract_official_coacd_defaults(official)
        direct_params_bound = dict(
            threshold=float(hifi_params.get('threshold', off_defaults.get('threshold', 0.05))),
            max_convex_hull=int(hifi_params.get('max_convex_hull', off_defaults.get('max_convex_hull', 48))),
            max_ch_vertex=int(hifi_params.get('max_ch_vertex', off_defaults.get('max_ch_vertex', 256))),
            preprocess_resolution=int(hifi_params.get('preprocess_resolution', off_defaults.get('preprocess_resolution', 150))),
        )
    hifi_tag = dict(
        fidelity_tier='high_fidelity',
        exact_seam_weld=bool(policy['exact_seam_weld']),
        direct_coacd_preprocess_mode='off' if policy['use_exact_weld_off_when_strict_watertight'] else None,
        direct_coacd_parameters=direct_params_bound,
        direct_coacd_extra=policy['direct_coacd_extra'] if policy['use_exact_weld_off_when_strict_watertight'] else None,
    )
    def_tag = dict(exact_seam_weld=True) if policy['exact_seam_weld'] else None

    prior_decision = None
    if decision_file.is_file():
        try:
            cand_dec = _read_json(decision_file)
            if cand_dec.get('decision_key') == decision_key and cand_dec.get('selected_tier') in ('default', 'high_fidelity'):
                sel_key = cand_dec.get('selected_cache_key')
                stale_dec = False
                if isinstance(sel_key, str) and sel_key:
                    cand_receipt_paths: list[Path] = []
                    if shared_dir is not None:
                        cand_receipt_paths.append(shared_dir / sel_key / 'RECEIPT.json')
                    local_ptr = inputs.run_root / '.coacd_cache' / f'{sel_key}.json'
                    if local_ptr.is_file():
                        try:
                            ptr_doc = _read_json(local_ptr)
                            if isinstance(ptr_doc, Mapping) and ptr_doc.get('path'):
                                cand_receipt_paths.append(Path(str(ptr_doc['path'])))
                        except (OSError, json.JSONDecodeError, ValueError):
                            pass
                    for rp in cand_receipt_paths:
                        if rp.is_file():
                            try:
                                if _is_stale_degraded_seam_weld_receipt(_read_json(rp)):
                                    stale_dec = True
                                    break
                            except (OSError, json.JSONDecodeError, ValueError):
                                pass
                if not stale_dec:
                    prior_decision = cand_dec
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            prior_decision = None

    if prior_decision is not None:
        if prior_decision['selected_tier'] == 'high_fidelity':
            paths, meta = _run_single_coacd_pass(
                inputs, config, visual, asset, folder, hifi_params,
                active_workers=active_workers, omp_num_threads=omp_num_threads,
                exact_seam_weld=bool(policy['exact_seam_weld']),
                direct_coacd_preprocess_mode='off' if policy['use_exact_weld_off_when_strict_watertight'] else None,
                direct_coacd_extra=policy['direct_coacd_extra'] if policy['use_exact_weld_off_when_strict_watertight'] else None,
                policy_tag=hifi_tag,
            )
        else:
            paths, meta = _run_single_coacd_pass(
                inputs, config, visual, asset, folder, parameters,
                active_workers=active_workers, omp_num_threads=omp_num_threads,
                exact_seam_weld=bool(policy['exact_seam_weld']),
                policy_tag=def_tag,
            )
        meta['fidelity_escalation'] = dict(prior_decision, decision_cache_hit=True)
        return paths, meta

    def_folder = folder.with_name(folder.name + '__default')
    def_paths, def_meta = _run_single_coacd_pass(
        inputs, config, visual, asset, def_folder, parameters,
        active_workers=active_workers, omp_num_threads=omp_num_threads,
        exact_seam_weld=bool(policy['exact_seam_weld']),
        policy_tag=def_tag,
    )
    raw_v, raw_f = load_obj_mesh(visual)
    def_bloat = measure_convex_union_bloat(raw_v, raw_f, def_paths)
    bloat_budget = float(policy['max_surface_bloat_m'])

    selected_tier = 'default'
    chosen_paths, chosen_meta, chosen_folder = def_paths, def_meta, def_folder
    hifi_bloat = None
    hifi_meta = None
    hifi_folder = None
    escalated_attempted = False

    if float(def_bloat['max_bloat_m']) > bloat_budget:
        escalated_attempted = True
        hifi_folder = folder.with_name(folder.name + '__hifi')
        hifi_paths, hifi_meta = _run_single_coacd_pass(
            inputs, config, visual, asset, hifi_folder, hifi_params,
            active_workers=active_workers, omp_num_threads=omp_num_threads,
            exact_seam_weld=bool(policy['exact_seam_weld']),
            direct_coacd_preprocess_mode='off' if policy['use_exact_weld_off_when_strict_watertight'] else None,
            direct_coacd_extra=policy['direct_coacd_extra'] if policy['use_exact_weld_off_when_strict_watertight'] else None,
            policy_tag=hifi_tag,
        )
        hifi_bloat = measure_convex_union_bloat(raw_v, raw_f, hifi_paths)
        if float(hifi_bloat['max_bloat_m']) < float(def_bloat['max_bloat_m']):
            selected_tier = 'high_fidelity'
            chosen_paths, chosen_meta, chosen_folder = hifi_paths, hifi_meta, hifi_folder

    for other_dir, other_meta in ((def_folder, def_meta), (hifi_folder, hifi_meta)):
        if other_dir is not None and other_dir != chosen_folder and other_dir.exists():
            shutil.rmtree(other_dir, ignore_errors=True)
            if isinstance(other_meta, dict) and other_meta.get('cache_key'):
                ptr = inputs.run_root / '.coacd_cache' / f"{other_meta['cache_key']}.json"
                if ptr.is_file():
                    try:
                        rec_ptr = _read_json(ptr)
                        rec_path = Path(rec_ptr.get('path', '')).resolve() if isinstance(rec_ptr, dict) and rec_ptr.get('path') else None
                        if rec_path is None or not rec_path.exists():
                            ptr.unlink(missing_ok=True)
                    except (OSError, json.JSONDecodeError, ValueError):
                        ptr.unlink(missing_ok=True)

    decision_record = {
        'schema': policy['schema'],
        'decision_key': decision_key,
        'selected_tier': selected_tier,
        'bloat_budget_m': bloat_budget,
        'bloat_budget_basis': policy['bloat_budget_basis'],
        'default_max_bloat_m': float(def_bloat['max_bloat_m']),
        'default_p99_bloat_m': float(def_bloat['p99_bloat_m']),
        'default_part_count': int(def_meta['part_count']),
        'escalated_attempted': escalated_attempted,
        'high_fidelity_max_bloat_m': None if hifi_bloat is None else float(hifi_bloat['max_bloat_m']),
        'high_fidelity_p99_bloat_m': None if hifi_bloat is None else float(hifi_bloat['p99_bloat_m']),
        'high_fidelity_part_count': None if hifi_meta is None else int(hifi_meta['part_count']),
        'selected_cache_key': chosen_meta['cache_key'],
        'decision_cache_hit': False,
    }
    try:
        decision_cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.fdec-', dir=decision_cache_dir) as work:
            tmp_f = Path(work) / 'decision.json'
            _dump(tmp_f, decision_record)
            tmp_f.replace(decision_file)
    except OSError:
        pass

    chosen_meta['fidelity_escalation'] = decision_record
    return chosen_paths, chosen_meta


class _StandaloneCoacdInputs:
    """Minimal read-only inputs adapter allowing Stage F & Blender ops to call exact Stage-3 ``collision_parts``."""

    def __init__(self, document: dict[str, Any], run_root: Path, base: Path) -> None:
        self.document = document
        self.run_root = Path(run_root).resolve()
        self.base = Path(base).resolve()

    def resolve(self, path: str | Path) -> Path:
        p = Path(path)
        return (p if p.is_absolute() else self.base / p).resolve()

    def artifact(self, value: Mapping[str, Any], generated: bool = True) -> Path:
        del generated
        p = self.resolve(value['path'])
        _require(p.is_file() and _sha(p) == value['sha256'], f'Artifact hash mismatch: {p}')
        return p


def decompose_mesh_with_ssot_cache(
    mesh_obj: str | Path,
    out_dir: str | Path,
    deployment: Mapping[str, Any] | None,
    *,
    entity_id: str = 'object',
    enable_fidelity_escalation: bool = True,
    cache_root: str | Path | None = None,
    active_workers: int = 1,
    omp_num_threads: int | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    """Run exact Stage-3 SSOT CoACD decomposition (including shared 64-hex cache & hifi escalation).

    If ``deployment`` provides a valid ``scene_adapter.collision`` with ``module_root``, calls the
    exact ``collision_parts`` engine shared with Stage 3 (100% cache hit downstream).
    Otherwise (e.g. lightweight offline unit tests without an external module_root), cleanly runs
    direct ``coacd`` or trimesh single-hull fallback inside ``out_dir``.
    """
    visual = Path(mesh_obj).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    mesh_sha = _sha(visual)

    dep = deployment if isinstance(deployment, Mapping) else {}
    backend = dep.get('backend') if isinstance(dep.get('backend'), Mapping) else dep
    sa = backend.get('scene_adapter') if isinstance(backend.get('scene_adapter'), Mapping) else {}
    col_raw = sa.get('collision') if isinstance(sa.get('collision'), Mapping) else {}
    recon_cfg = dep.get('recon') if isinstance(dep.get('recon'), Mapping) else {}
    module_root = col_raw.get('module_root')

    if module_root and Path(str(module_root)).is_dir():
        col_cfg = copy.deepcopy(dict(col_raw))
        col_cfg.setdefault('method', 'coacd')
        if not col_cfg.get('python') and recon_cfg.get('coacd_python'):
            col_cfg['python'] = str(recon_cfg['coacd_python'])
        if enable_fidelity_escalation:
            if col_cfg.get('fidelity_escalation') is None:
                col_cfg['fidelity_escalation'] = True
        else:
            col_cfg.pop('fidelity_escalation', None)

        doc: dict[str, Any] = {
            'collision': col_cfg,
            'reference_refinement': copy.deepcopy(dict(sa.get('reference_refinement') or {})),
            'reference_config': copy.deepcopy(dict(sa.get('reference_config') or {})),
            'initial_calibration': copy.deepcopy(dict(sa.get('initial_calibration') or {})),
        }
        state_dir_raw = (
            dep.get('compute_resources', {}).get('state_dir')
            if isinstance(dep.get('compute_resources'), Mapping)
            else None
        )
        state_cache_fallback = (
            str(Path(str(state_dir_raw)).expanduser().resolve().parent / '.coacd_cache')
            if state_dir_raw
            else None
        )
        eff_cache_root = (
            cache_root
            or sa.get('collision_cache_root')
            or recon_cfg.get('coacd_cache_dir')
            or state_cache_fallback
        )
        if eff_cache_root:
            doc['collision_cache_root'] = str(Path(str(eff_cache_root)).expanduser().resolve())

        safe_eid = _sanitize_cache_entity_token(entity_id)
        folder = _assert_subdir_within(
            out_p / f'decomp_{safe_eid}_{mesh_sha[:12]}',
            out_p,
            label='coacd_folder',
        )
        if folder.exists():
            shutil.rmtree(folder)
        for suf in ('__default', '__hifi'):
            sib = _assert_subdir_within(
                folder.with_name(folder.name + suf),
                out_p,
                label='coacd_sibling_folder',
            )
            if sib.exists():
                shutil.rmtree(sib)
        inputs = _StandaloneCoacdInputs(doc, run_root=out_p, base=out_p)
        asset = {'id': safe_eid, 'path': str(visual), 'sha256': mesh_sha}
        return collision_parts(
            inputs,
            {},
            asset,
            folder,
            active_workers=active_workers,
            omp_num_threads=omp_num_threads,
        )

    # Lightweight offline fallback (no external module_root configured, e.g. isolated unit tests)
    import numpy as np
    import trimesh

    loaded = trimesh.load(str(visual), force='mesh')
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            raise ConversionError(f'Empty scene mesh: {visual}')
        loaded = trimesh.util.concatenate(geoms)
    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int32)
    if len(verts) < 4 or len(faces) < 1 or not np.all(np.isfinite(verts)):
        raise ConversionError(f'Degenerate or invalid mesh for CoACD decomposition: {visual}')
    if float(np.min(np.ptp(verts, axis=0))) <= 1e-8:
        raise ConversionError(f'Degenerate coplanar/zero-volume mesh for CoACD decomposition: {visual}')
    try:
        from scipy.spatial import ConvexHull

        if float(ConvexHull(verts).volume) <= 1e-12:
            raise ConversionError(f'Degenerate zero-volume mesh for CoACD decomposition: {visual}')
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError(f'Degenerate mesh convex hull failed for CoACD decomposition: {visual}: {exc}') from exc

    safe_eid = _sanitize_cache_entity_token(entity_id)
    part_dir = _assert_subdir_within(
        out_p / f'decomp_offline_{safe_eid}_{mesh_sha[:12]}',
        out_p,
        label='coacd_offline_part_dir',
    )
    if part_dir.exists():
        shutil.rmtree(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    parts_out: list[Path] = []
    method_used = 'trimesh_convex_hull_offline'
    try:
        import coacd  # type: ignore[import-not-found]
        c_mesh = coacd.Mesh(verts, faces)
        raw_parts = coacd.run_coacd(c_mesh, threshold=0.05, max_convex_hull=32, preprocess_resolution=50)
        for pi, (pv, pf) in enumerate(raw_parts):
            pv_a = np.asarray(pv, dtype=np.float64)
            pf_a = np.asarray(pf, dtype=np.int32)
            if len(pv_a) < 4 or len(pf_a) < 1:
                continue
            hp = part_dir / f'part_{pi:03d}.obj'
            trimesh.Trimesh(vertices=pv_a, faces=pf_a, process=False).export(str(hp))
            parts_out.append(hp.resolve())
        if parts_out:
            method_used = 'direct_coacd_offline'
    except Exception:
        parts_out = []

    if not parts_out:
        hull = trimesh.Trimesh(vertices=verts, faces=faces, process=False).convex_hull
        hp = part_dir / 'part_000.obj'
        hull.export(str(hp))
        parts_out = [hp.resolve()]

    return parts_out, {
        'method': method_used,
        'source_visual': _ref(visual),
        'reused': False,
        'part_count': len(parts_out),
        'cache_key': mesh_sha,
    }


__all__ = [
    'COLLISION_CACHE_DIR_ENV',
    'ConversionError',
    '_canonical_json_sha256',
    '_coacd_cache_key',
    '_coacd_shared_entry_lock',
    '_effective_coacd_parameters',
    '_extract_official_coacd_defaults',
    '_extract_official_coacd_signature',
    '_obj_complexity_key',
    '_quarantine_corrupted_cache_entry',
    '_read_dist_info_version',
    '_resolve_coacd_version',
    '_run_single_coacd_pass',
    '_try_reuse_local_coacd_cache',
    '_validate_coacd_receipt_and_parts',
    'coacd_cache_key',
    'collision_parts',
    'decompose_mesh_with_ssot_cache',
    'publish_cached_coacd',
    'resolve_collision_cache_root',
    'resolve_coacd_omp_threads',
    'resolve_coacd_workers',
    'restore_cached_coacd',
]
