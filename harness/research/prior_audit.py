"""Conditional white-box audit & canonical recomputation gate for delivered numerical research assets.

Design invariants (V5.1, Red-Team hardened):
- **Strictly conditional, NEVER prescriptive**: Bundles containing only Python modules, markdown notes, or
  ``A1_CARD.json`` metadata cards (and no ``build_prior.py``) return ``status="not_applicable"`` and are
  NEVER forced to emit ``.npz`` files or ``build_prior.py``. ``.json`` files are NEVER mistaken for numerical priors.
- **White-box only**: Rejects opaque neural weights & pickle formats (``.pt``, ``.pth``, ``.ckpt``, ``.onnx``,
  ``.safetensors``, ``.pkl``, ``.pickle``, ``.joblib``, ``.h5``, ``.hdf5``, ``.bin``, ``.pb``) and ANY array with
  ``dtype == object`` or ``dtype.hasobject`` (blocking structured nested-object arrays).
- **Anti-smuggling & anti-compression-bomb**: Enforces explicit archive byte cap AND bounded streaming unpacked byte
  cap BEFORE loading into memory (both for delivered assets AND recomputed outputs), rejects non-finite arrays,
  rejects degenerate zero/constant padding matrices even when paired with non-zero scalar flags, and blocks smuggling
  Pass-2 trajectory control bundles or exact corpus control arrays under renamed keys.
- **Order-invariant canonical NPZ digest**: Compares delivered vs recomputed ``.npz``/``.npy`` arrays by sorted
  array keys, canonical little-endian dtypes, exact shapes, and normalized values — NEVER by raw zip archive SHA-256.
- **Tamper-proof isolated recomputation**: Copies ONLY audited Python scripts (``build_prior.py`` + audited siblings)
  into a fresh ``code_stage_dir`` (NEVER mounting ``bundle_dir`` so ``build_prior.py`` cannot self-copy ``prior.npz``!),
  runs under strict AST + runtime ``np.load(allow_pickle=False)`` + IO-boundary hooks + resource limits + Linux Landlock,
  and fails closed whenever numerical assets are delivered without ``corpus_dir``.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np

from workbench.sandbox import (
    FORBIDDEN_DUNDERS,
    FORBIDDEN_FRAME_ATTRS,
    FORBIDDEN_NAMES,
    SAFE_INTROSPECTION_DUNDERS,
    _FORBIDDEN_MODULE_ATTRS,
    is_allowed_scientific_submodule,
)

from .isolation import assert_path_within

# Explicit, auditable default policy limits (all overridable via caller config; zero hidden magic numbers)
DEFAULT_MAX_PRIOR_ARCHIVE_BYTES: int = 5 * 1024 * 1024
DEFAULT_MAX_PRIOR_UNPACKED_BYTES: int = 32 * 1024 * 1024
DEFAULT_RECOMPUTE_TIMEOUT_S: int = 60

ALLOWED_NUMERICAL_SUFFIXES: frozenset[str] = frozenset({".npz", ".npy"})
FORBIDDEN_OPAQUE_SUFFIXES: frozenset[str] = frozenset({
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".pkl",
    ".pickle",
    ".joblib",
    ".h5",
    ".hdf5",
    ".bin",
    ".pb",
})
_RAW_TRAJECTORY_CONTROL_KEYS: frozenset[str] = frozenset({
    "wrist_position_world_m",
    "wrist_quaternion_wxyz",
    "actuator_target",
    "actual_time_s",
    "reference_time_s",
})
_DEGENERATE_ARRAY_MIN_ELEMENTS: int = 16


def _has_object_dtype(arr: np.ndarray) -> bool:
    return bool(arr.dtype == object or getattr(arr.dtype, "hasobject", False))


def _canonical_le_dtype(dt: np.dtype) -> np.dtype:
    if dt.fields is not None:
        return dt
    return dt.newbyteorder("<") if dt.byteorder not in ("|", "<") else dt


def _canonical_array_bytes(arr: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
    """Return canonical little-endian dtype tag, shape, and contiguous bytes (normalizing -0.0 -> +0.0)."""
    a = np.asarray(arr)
    if _has_object_dtype(a):
        raise ValueError("Object dtype (including nested structured object dtype) is strictly forbidden")
    dt = _canonical_le_dtype(a.dtype)
    canon = np.ascontiguousarray(a, dtype=dt)
    if np.issubdtype(canon.dtype, np.floating):
        canon = canon.copy()
        canon[canon == 0.0] = 0.0
    elif np.issubdtype(canon.dtype, np.complexfloating):
        canon = canon.copy()
        re = canon.real.copy()
        im = canon.imag.copy()
        re[re == 0.0] = 0.0
        im[im == 0.0] = 0.0
        canon = (re + 1j * im).astype(dt, copy=False)
    return str(canon.dtype), tuple(int(x) for x in canon.shape), canon.tobytes()


def _precheck_archive_and_unpacked_bounds(
    p: Path,
    *,
    max_archive_bytes: int,
    max_unpacked_bytes: int,
) -> list[str]:
    """Check archive size and bounded streaming unpacked size BEFORE loading arrays into memory."""
    violations: list[str] = []
    if p.is_symlink():
        return [f"symlink_numerical_asset:{p.name}"]
    if not p.is_file():
        return [f"missing_numerical_asset:{p.name}"]
    suf = p.suffix.lower()
    if suf not in ALLOWED_NUMERICAL_SUFFIXES:
        return [f"forbidden_numerical_suffix:{p.name}:{suf}"]

    archive_bytes = int(p.stat().st_size)
    if max_archive_bytes > 0 and archive_bytes > int(max_archive_bytes):
        return [f"archive_exceeds_limit:{p.name}:{archive_bytes}>{int(max_archive_bytes)}"]

    if suf == ".npz":
        try:
            with zipfile.ZipFile(p, "r") as zf:
                declared_unpacked = sum(int(info.file_size) for info in zf.infolist())
                if max_unpacked_bytes > 0 and declared_unpacked > int(max_unpacked_bytes):
                    return [f"npz_unpacked_exceeds_limit:{p.name}:{declared_unpacked}>{int(max_unpacked_bytes)}"]
                if max_unpacked_bytes > 0:
                    actual_unpacked = 0
                    limit = int(max_unpacked_bytes)
                    for info in zf.infolist():
                        with zf.open(info, "r") as member:
                            while True:
                                chunk = member.read(65536)
                                if not chunk:
                                    break
                                actual_unpacked += len(chunk)
                                if actual_unpacked > limit:
                                    return [f"npz_inflated_exceeds_limit:{p.name}:{actual_unpacked}>{limit}"]
        except zipfile.BadZipFile as exc:
            return [f"corrupt_npz:{p.name}:{exc}"]
    elif suf == ".npy" and max_unpacked_bytes > 0:
        try:
            mm = np.load(p, mmap_mode="r", allow_pickle=False)
            if int(mm.nbytes) > int(max_unpacked_bytes):
                return [f"npy_unpacked_exceeds_limit:{p.name}:{int(mm.nbytes)}>{int(max_unpacked_bytes)}"]
        except Exception as exc:
            return [f"unsafe_or_unreadable_array:{p.name}:{type(exc).__name__}:{exc}"]
    return violations


def _load_safe_arrays(p: Path) -> dict[str, np.ndarray]:
    if p.is_symlink():
        raise PermissionError(f"Symlink forbidden for numerical asset: {p}")
    suf = p.suffix.lower()
    if suf not in ALLOWED_NUMERICAL_SUFFIXES:
        raise ValueError(f"Unsupported numerical asset suffix {suf!r}")
    if suf == ".npy":
        return {"__array__": np.array(np.load(p, allow_pickle=False), copy=True)}
    with np.load(p, allow_pickle=False) as z:
        return {str(k): np.array(z[k], copy=True) for k in sorted(z.files)}


def canonical_npz_content_digest(path: str | Path) -> tuple[str, dict[str, dict[str, Any]]]:
    """Compute an order-, endianness-, and zip-metadata-invariant SHA-256 over a ``.npz`` or ``.npy`` file."""
    p = Path(path)
    if p.is_symlink():
        raise PermissionError(f"Symlink forbidden for numerical asset: {p}")
    arrays = _load_safe_arrays(p)

    h = hashlib.sha256()
    summary: dict[str, dict[str, Any]] = {}
    for k in sorted(arrays.keys()):
        dt_str, shape, raw = _canonical_array_bytes(arrays[k])
        arr_sha = hashlib.sha256(raw).hexdigest()
        rec = json.dumps({"key": k, "dtype": dt_str, "shape": list(shape), "sha": arr_sha}, sort_keys=True)
        h.update((rec + "\n").encode("utf-8"))
        summary[k] = {
            "dtype": dt_str,
            "shape": list(shape),
            "nbytes": len(raw),
            "sha256": arr_sha,
        }
    return h.hexdigest(), summary


def compare_numerical_assets(
    expected_path: str | Path,
    rebuilt_path: str | Path,
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    max_archive_bytes: int = DEFAULT_MAX_PRIOR_ARCHIVE_BYTES,
    max_unpacked_bytes: int = DEFAULT_MAX_PRIOR_UNPACKED_BYTES,
) -> dict[str, Any]:
    """Compare two ``.npz``/``.npy`` files by sorted keys, canonical dtypes, shapes, and values (order-invariant)."""
    ep = Path(expected_path)
    rp = Path(rebuilt_path)
    if ep.is_symlink() or rp.is_symlink():
        return {"equal": False, "reason": "symlink_forbidden_in_compare"}
    if ep.suffix.lower() != rp.suffix.lower():
        return {"equal": False, "reason": f"suffix_mismatch:{ep.suffix}!={rp.suffix}"}

    for tag, target in (("expected", ep), ("rebuilt", rp)):
        b_v = _precheck_archive_and_unpacked_bounds(
            target,
            max_archive_bytes=max_archive_bytes,
            max_unpacked_bytes=max_unpacked_bytes,
        )
        if b_v:
            return {"equal": False, "reason": f"{tag}_hygiene_failed:{b_v[0]}"}

    ea = _load_safe_arrays(ep)
    ra = _load_safe_arrays(rp)
    if sorted(ea.keys()) != sorted(ra.keys()):
        return {
            "equal": False,
            "reason": f"key_set_mismatch:expected={sorted(ea.keys())},rebuilt={sorted(ra.keys())}",
        }
    for k in sorted(ea.keys()):
        a, b = ea[k], ra[k]
        if _has_object_dtype(a) or _has_object_dtype(b):
            return {"equal": False, "reason": f"object_dtype_forbidden:{k}"}
        if a.shape != b.shape:
            return {"equal": False, "reason": f"shape_mismatch:{k}:{a.shape}!={b.shape}"}
        da, db = _canonical_le_dtype(a.dtype), _canonical_le_dtype(b.dtype)
        if da != db:
            return {"equal": False, "reason": f"dtype_mismatch:{k}:{da}!={db}"}
        ac = np.ascontiguousarray(a, dtype=da)
        bc = np.ascontiguousarray(b, dtype=db)
        is_float_like = np.issubdtype(da, np.floating) or np.issubdtype(da, np.complexfloating)
        if not is_float_like or (rtol == 0.0 and atol == 0.0):
            if not np.array_equal(ac, bc):
                return {"equal": False, "reason": f"value_mismatch:{k}"}
        else:
            if not np.allclose(ac, bc, rtol=float(rtol), atol=float(atol), equal_nan=False):
                max_diff = float(np.max(np.abs(ac.astype(np.complex128 if np.issubdtype(da, np.complexfloating) else np.float64) - bc.astype(np.complex128 if np.issubdtype(da, np.complexfloating) else np.float64)))) if ac.size else 0.0
                return {"equal": False, "reason": f"tolerance_mismatch:{k}:max_abs_diff={max_diff:.6g}"}

    e_dig, e_meta = canonical_npz_content_digest(ep)
    r_dig, _ = canonical_npz_content_digest(rp)
    return {
        "equal": True,
        "exact_canonical_digest_match": e_dig == r_dig,
        "canonical_digest": e_dig,
        "arrays": e_meta,
    }


def inspect_numerical_asset_hygiene(
    path: str | Path,
    *,
    max_archive_bytes: int = DEFAULT_MAX_PRIOR_ARCHIVE_BYTES,
    max_unpacked_bytes: int = DEFAULT_MAX_PRIOR_UNPACKED_BYTES,
    forbidden_controls_digests: Sequence[str] = (),
    forbidden_array_digests: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit a single ``.npz`` or ``.npy`` file for zip bombs, object arrays, non-finite/degenerate data, and smuggling."""
    p = Path(path)
    pre_v = _precheck_archive_and_unpacked_bounds(
        p,
        max_archive_bytes=max_archive_bytes,
        max_unpacked_bytes=max_unpacked_bytes,
    )
    if pre_v:
        return {"ok": False, "violations": pre_v, "canonical_digest": None, "arrays": {}}

    archive_bytes = int(p.stat().st_size)
    violations: list[str] = []
    try:
        arrays = _load_safe_arrays(p)
        if p.suffix.lower() == ".npz" and not arrays:
            violations.append(f"empty_npz_archive:{p.name}")
    except Exception as exc:
        return {
            "ok": False,
            "violations": [f"unsafe_or_unreadable_array:{p.name}:{type(exc).__name__}:{exc}"],
            "canonical_digest": None,
            "arrays": {},
        }

    from ._deliverable_audit import audit_npz_or_npy_deliverable_file

    total_nbytes = 0
    non_degenerate_numeric_found = False
    forb_arr_set = set(str(x) for x in forbidden_array_digests if x)
    needs_ssot_content_audit = False
    for k, arr in sorted(arrays.items()):
        if _has_object_dtype(arr):
            violations.append(f"object_dtype_forbidden:{p.name}:{k}")
            continue
        if arr.dtype.kind == "V" or arr.dtype.fields is not None or arr.dtype.subdtype is not None:
            violations.append(f"structured_or_void_dtype_forbidden:{p.name}:{k}:{arr.dtype}")
            continue
        if arr.dtype.kind in ("U", "S"):
            needs_ssot_content_audit = True
        total_nbytes += int(arr.nbytes)
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
            if arr.size > 0 and not np.isfinite(arr).all():
                violations.append(f"non_finite_values:{p.name}:{k}")
        if arr.size > 0 and (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
            flat = arr.reshape(-1)
            if arr.size == 1:
                if bool(flat[0] != 0):
                    non_degenerate_numeric_found = True
            else:
                all_equal = bool(np.all(flat == flat[0]))
                if all_equal:
                    if arr.size >= _DEGENERATE_ARRAY_MIN_ELEMENTS:
                        violations.append(f"degenerate_zero_or_constant_array:{p.name}:{k}")
                else:
                    non_degenerate_numeric_found = True
        if forb_arr_set and arr.size >= _DEGENERATE_ARRAY_MIN_ELEMENTS:
            try:
                _dt, _sh, raw_b = _canonical_array_bytes(arr)
                arr_sha = hashlib.sha256(raw_b).hexdigest()
                if arr_sha in forb_arr_set:
                    violations.append(f"corpus_control_array_smuggled:{p.name}:{k}:{arr_sha[:12]}")
            except Exception:
                pass

    if needs_ssot_content_audit or arrays:
        for sv in audit_npz_or_npy_deliverable_file(p.name, p):
            if sv not in violations:
                violations.append(sv)

    if max_unpacked_bytes > 0 and total_nbytes > int(max_unpacked_bytes):
        violations.append(f"array_nbytes_exceeds_limit:{p.name}:{total_nbytes}>{int(max_unpacked_bytes)}")
    if arrays and not non_degenerate_numeric_found and not any("degenerate_zero_or_constant_array" in v for v in violations):
        violations.append(f"degenerate_zero_or_constant_array:{p.name}")

    # Anti-raw-trajectory-smuggling checks (blocks full 5-key AND partial >=3-key control bundles!)
    overlap_ctrl_keys = _RAW_TRAJECTORY_CONTROL_KEYS.intersection(set(arrays.keys()))
    if len(overlap_ctrl_keys) >= 3:
        violations.append(f"raw_trajectory_controls_smuggled:{p.name}:{sorted(overlap_ctrl_keys)}")
        if forbidden_controls_digests and _RAW_TRAJECTORY_CONTROL_KEYS.issubset(set(arrays.keys())):
            from workbench.research_ext import canonical_controls_digest

            c_dig = canonical_controls_digest(arrays)
            if c_dig and c_dig in set(forbidden_controls_digests):
                violations.append(f"corpus_controls_exact_copy_smuggled:{p.name}:{c_dig[:12]}")

    canonical_digest: str | None = None
    meta: dict[str, dict[str, Any]] = {}
    if not any("object_dtype_forbidden" in v for v in violations):
        try:
            canonical_digest, meta = canonical_npz_content_digest(p)
        except Exception as exc:
            violations.append(f"canonical_digest_error:{p.name}:{exc}")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "archive_bytes": archive_bytes,
        "unpacked_nbytes": total_nbytes,
        "canonical_digest": canonical_digest,
        "arrays": meta,
    }


_BUILD_PRIOR_ALLOWED_STDLIB: frozenset[str] = frozenset({
    "__future__",
    "argparse",
    "collections",
    "dataclasses",
    "functools",
    "hashlib",
    "itertools",
    "json",
    "math",
    "pathlib",
    "statistics",
    "typing",
})

_BUILD_PRIOR_FORBIDDEN_CALLS: frozenset[str] = (FORBIDDEN_NAMES | frozenset({
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "setattr",
    "vars",
})) - {"open"}  # Path/open IO is constrained at runtime to c_root (RO) & out_dir (RW)

_BUILD_PRIOR_FORBIDDEN_ATTRS: frozenset[str] = frozenset({
    "NpzFile",
    "Unpickler",
    "chmod",
    "chown",
    "eval_native",
    "fork",
    "format",
    "format_map",
    "fromfile",
    "hardlink_to",
    "lib",
    "memmap",
    "mj_forward",
    "mj_step",
    "mro",
    "npyio",
    "popen",
    "read_array",
    "rename",
    "replace",
    "rmdir",
    "spawn",
    "symlink_to",
    "system",
    "tofile",
    "unlink",
    "_scene",
}) | (_FORBIDDEN_MODULE_ATTRS - {"glob"}) | FORBIDDEN_FRAME_ATTRS


def _is_allowed_prior_import(mod_name: str, allowed_siblings: frozenset[str]) -> bool:
    if not isinstance(mod_name, str) or not mod_name:
        return False
    if mod_name in _BUILD_PRIOR_ALLOWED_STDLIB or mod_name in allowed_siblings:
        return True
    if mod_name in ("numpy", "scipy"):
        return True
    return is_allowed_scientific_submodule(mod_name)


def audit_build_prior_source(
    source_text: str,
    *,
    filename: str = "build_prior.py",
    allowed_sibling_modules: frozenset[str] = frozenset(),
) -> list[str]:
    """Strict white-box AST validator for standalone offline ``build_prior.py`` and its sibling ``.py`` helpers."""
    violations: list[str] = []
    try:
        tree = ast.parse(source_text, filename=filename)
    except SyntaxError as exc:
        return [f"syntax_error:{filename}:{exc.lineno}:{exc.msg}"]

    # Two-pass AST scan (eliminates ast.walk BFS ordering bypasses AND tracks variable aliases to load/NpzFile!)
    all_nodes = list(ast.walk(tree))
    load_aliases: set[str] = {"load", "NpzFile"}
    for node in all_nodes:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                sym = str(alias.name or "")
                if sym in ("load", "NpzFile"):
                    load_aliases.add(str(alias.asname or sym))
    # Propagate variable aliases (e.g. `f = np.load; g = f`) to fixed point
    changed = True
    while changed:
        changed = False
        for node in all_nodes:
            if isinstance(node, ast.Assign):
                rhs = node.value
                rhs_name = (
                    rhs.attr if isinstance(rhs, ast.Attribute)
                    else (rhs.id if isinstance(rhs, ast.Name) else "")
                )
                if rhs_name in load_aliases:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id not in load_aliases:
                            load_aliases.add(tgt.id)
                            changed = True

    for node in all_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = str(alias.name or "")
                if mod == "__future__" or not _is_allowed_prior_import(mod, allowed_sibling_modules):
                    violations.append(f"forbidden_import:{filename}:{node.lineno}:{mod}")
        elif isinstance(node, ast.ImportFrom):
            if int(node.level or 0) > 0:
                violations.append(f"relative_import_forbidden:{filename}:{node.lineno}")
                continue
            mod = str(node.module or "")
            if not _is_allowed_prior_import(mod, allowed_sibling_modules):
                violations.append(f"forbidden_import:{filename}:{node.lineno}:{mod}")
                continue
            for alias in node.names:
                sym = str(alias.name or "")
                if mod == "__future__" and sym != "annotations":
                    violations.append(f"forbidden_future_import:{filename}:{node.lineno}:{sym}")
                    continue
                if (
                    sym == "*"
                    or sym.startswith("_")
                    or sym in _FORBIDDEN_MODULE_ATTRS
                    or sym in FORBIDDEN_NAMES
                    or sym in FORBIDDEN_DUNDERS
                    or sym in _BUILD_PRIOR_FORBIDDEN_ATTRS
                    or (mod in ("numpy", "scipy") and sym in ("io", "ctypeslib", "f2py", "testing", "distutils", "lib"))
                ):
                    violations.append(f"forbidden_from_symbol:{filename}:{node.lineno}:{mod}.{sym}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in FORBIDDEN_DUNDERS:
                violations.append(f"forbidden_dunder_def:{filename}:{node.lineno}:{node.name}")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in SAFE_INTROSPECTION_DUNDERS:
                if not isinstance(node.ctx, ast.Load):
                    violations.append(f"readonly_attr_mutation:{filename}:{node.lineno}:{attr}")
            elif attr.startswith("_") or attr in FORBIDDEN_DUNDERS or attr in _BUILD_PRIOR_FORBIDDEN_ATTRS:
                violations.append(f"forbidden_attr:{filename}:{node.lineno}:{attr}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_DUNDERS or (node.id.startswith("__") and node.id.endswith("__") and node.id not in ("__name__", "__main__")):
                violations.append(f"forbidden_name:{filename}:{node.lineno}:{node.id}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id in _BUILD_PRIOR_FORBIDDEN_CALLS:
                    violations.append(f"forbidden_call:{filename}:{node.lineno}:{fn.id}")
                if fn.id == "type" and len(node.args) != 1:
                    violations.append(f"forbidden_dynamic_type_call:{filename}:{node.lineno}")
            callee_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            # Reject allow_pickle != False on ANY call (blocks `f = np.load; f(p, allow_pickle=True)` aliasing!)
            for kw in node.keywords:
                if kw.arg == "allow_pickle":
                    if not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                        violations.append(f"forbidden_allow_pickle_load:{filename}:{node.lineno}")
            if callee_name in load_aliases:
                # Reject positional arg >= 3 (allow_pickle) or **kwargs unpacking
                if len(node.args) >= 3:
                    violations.append(f"forbidden_positional_allow_pickle:{filename}:{node.lineno}")
                for kw in node.keywords:
                    if kw.arg is None:
                        violations.append(f"forbidden_kwargs_in_load:{filename}:{node.lineno}")
    # Enforce Red-Line #1 (SSOT) on build_prior.py and its sibling helpers directly inside audit_build_prior_source
    from .snapshot import _scan_hardware_anatomy_hardcodes

    violations.extend(_scan_hardware_anatomy_hardcodes(filename, source_text))
    return violations


def _collect_and_audit_prior_scripts(b_root: Path) -> tuple[list[Path], list[str]]:
    """Collect ``build_prior.py`` and top-level sibling ``.py`` modules and AST-audit ALL of them."""
    violations: list[str] = []
    builder = b_root / "build_prior.py"
    if builder.is_symlink() or not builder.is_file():
        return [], ["missing_build_prior_script:build_prior.py"]

    sibling_files: list[Path] = []
    sibling_names: set[str] = set()
    for p in sorted(b_root.iterdir()):
        if p.name == "__pycache__" or p.name.startswith("."):
            continue
        if p.is_symlink():
            violations.append(f"symlink_in_bundle:{p.name}")
            continue
        if p.is_file() and p.suffix == ".py" and not p.stem.startswith("_") and p.stem != "build_prior":
            sibling_files.append(p)
            sibling_names.add(p.stem)
    # Block sibling directory packages shadowing allowed_sibling_modules
    for p in sorted(b_root.iterdir()):
        if p.is_dir() and p.name in sibling_names:
            violations.append(f"forbidden_sibling_package_dir:{p.name}")

    allowed_sibs = frozenset(sibling_names)
    try:
        bp_txt = builder.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [], violations + [f"non_utf8_build_prior:{exc}"]
    violations.extend(
        f"build_prior_ast_violation:{v}"
        for v in audit_build_prior_source(bp_txt, filename="build_prior.py", allowed_sibling_modules=allowed_sibs)
    )
    for sp in sibling_files:
        try:
            stxt = sp.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            violations.append(f"non_utf8_sibling_script:{sp.name}:{exc}")
            continue
        violations.extend(
            f"sibling_ast_violation:{v}"
            for v in audit_build_prior_source(stxt, filename=sp.name, allowed_sibling_modules=allowed_sibs)
        )
    return [builder, *sibling_files], violations


def verify_prior_recomputation(
    bundle_dir: str | Path,
    *,
    corpus_dir: str | Path,
    numerical_rel_paths: Sequence[str],
    timeout_s: int = DEFAULT_RECOMPUTE_TIMEOUT_S,
    rtol: float = 0.0,
    atol: float = 0.0,
    max_archive_bytes: int = DEFAULT_MAX_PRIOR_ARCHIVE_BYTES,
    max_unpacked_bytes: int = DEFAULT_MAX_PRIOR_UNPACKED_BYTES,
    enforce_ast_audit: bool = True,
) -> dict[str, Any]:
    """Execute ``build_prior.py --corpus <ro> --out <tmp>`` in an isolated code-only stage & verify array equality."""
    b_raw = Path(bundle_dir)
    c_raw = Path(corpus_dir)
    if b_raw.is_symlink() or not b_raw.is_dir():
        return {"ok": False, "violations": [f"invalid_or_symlink_bundle_dir:{bundle_dir}"]}
    if c_raw.is_symlink() or not c_raw.is_dir():
        return {"ok": False, "violations": [f"invalid_or_symlink_corpus_dir:{corpus_dir}"]}
    b_root = b_raw.resolve()
    c_root = c_raw.resolve()

    scripts, script_violations = _collect_and_audit_prior_scripts(b_root)
    if not scripts:
        return {"ok": False, "violations": script_violations}
    if enforce_ast_audit and script_violations:
        return {"ok": False, "violations": script_violations}

    violations: list[str] = []
    comparisons: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="v5_prior_recompute_") as tmp_dir:
        tmp_p = Path(tmp_dir).resolve()
        # CRITICAL ANTI-CHEAT (P0-1): stage ONLY audited .py files in code_stage_dir — NEVER mount or expose b_root!
        code_stage_dir = tmp_p / "code_stage"
        out_dir = tmp_p / "rebuilt"
        code_stage_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        for sp in scripts:
            shutil.copy2(sp, code_stage_dir / sp.name)
        staged_builder = code_stage_dir / "build_prior.py"

        repo_root_p = Path(__file__).resolve().parents[2]
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": f"{code_stage_dir}{os.pathsep}{repo_root_p}",
        }
        # Runtime defense-in-depth (works on BOTH Linux Landlock AND macOS!):
        # 1) Scrub process env in-place + set CPU/fsize rlimits + Linux Landlock (RO corpus + code_stage, RW out_dir only)
        # 2) Permanently disable ALL pickle / _pickle deserializers + lock np.load, NpzFile, and format.read_array to allow_pickle=False
        # 3) Enforce strict IO-boundary hooks on open, os.open, os.mkdir/makedirs, os.scandir/listdir, os.rename/replace,
        #    and Path.{touch,mkdir,iterdir,glob,rglob,rename,replace,symlink_to,hardlink_to,unlink}
        boot_script = (
            "import builtins, io, os, pickle, runpy, sys\n"
            "import _pickle\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import numpy.lib.format as _np_fmt\n"
            "import numpy.lib.npyio as _np_npyio\n"
            "from harness.research.isolation import apply_linux_landlock, apply_resource_limits, preflight_isolation, scrub_current_process_env\n"
            "from harness.research.runner import _collect_python_ro_roots\n"
            "scrub_current_process_env()\n"
            f"apply_resource_limits(cpu_seconds={max(5, int(timeout_s))}, fsize_bytes={max(int(max_archive_bytes), 32 * 1024 * 1024)})\n"
            f"_c_root = Path({str(c_root)!r}).resolve()\n"
            f"_code_root = Path({str(code_stage_dir)!r}).resolve()\n"
            f"_out_root = Path({str(out_dir)!r}).resolve()\n"
            "_py_ro = [Path(r).resolve() for r in _collect_python_ro_roots() if Path(r).exists()]\n"
            "if preflight_isolation().get('landlock_available'):\n"
            "    apply_linux_landlock(ro_roots=[str(r) for r in _py_ro] + [str(_c_root), str(_code_root)], rw_roots=[str(_out_root)], include_system=True)\n"
            "def _block_pickle(*a, **kw):\n"
            "    raise PermissionError('Pickle deserialization is strictly forbidden in build_prior')\n"
            "class _BlockedUnpickler:\n"
            "    def __init__(self, *a, **kw):\n"
            "        raise PermissionError('Pickle Unpickler is strictly forbidden in build_prior')\n"
            "pickle.load = _block_pickle\n"
            "pickle.loads = _block_pickle\n"
            "pickle.Unpickler = _BlockedUnpickler\n"
            "_pickle.load = _block_pickle\n"
            "_pickle.loads = _block_pickle\n"
            "_pickle.Unpickler = _BlockedUnpickler\n"
            "_orig_np_load = np.load\n"
            "def _locked_np_load(file, mmap_mode=None, allow_pickle=False, fix_imports=True, encoding='ASCII', *, max_header_size=10000):\n"
            "    if allow_pickle:\n"
            "        raise PermissionError('allow_pickle=True is strictly forbidden during build_prior recomputation')\n"
            "    return _orig_np_load(file, mmap_mode=mmap_mode, allow_pickle=False, fix_imports=fix_imports, encoding=encoding, max_header_size=max_header_size)\n"
            "np.load = _locked_np_load\n"
            "_orig_read_array = _np_fmt.read_array\n"
            "def _locked_read_array(fp, allow_pickle=False, pickle_kwargs=None, *, max_header_size=10000):\n"
            "    if allow_pickle:\n"
            "        raise PermissionError('allow_pickle=True is strictly forbidden in read_array')\n"
            "    return _orig_read_array(fp, allow_pickle=False, pickle_kwargs=None, max_header_size=max_header_size)\n"
            "_np_fmt.read_array = _locked_read_array\n"
            "_orig_npz_init = _np_npyio.NpzFile.__init__\n"
            "def _locked_npz_init(self, fid, own_fid=False, allow_pickle=False, pickle_kwargs=None, *, max_header_size=10000):\n"
            "    if allow_pickle:\n"
            "        raise PermissionError('allow_pickle=True is strictly forbidden in NpzFile')\n"
            "    return _orig_npz_init(self, fid, own_fid=own_fid, allow_pickle=False, pickle_kwargs=None, max_header_size=max_header_size)\n"
            "_np_npyio.NpzFile.__init__ = _locked_npz_init\n"
            "_ro_allowed = [_c_root, _code_root, _out_root, *_py_ro]\n"
            "def _within(p_res, roots):\n"
            "    for r in roots:\n"
            "        try:\n"
            "            p_res.relative_to(r)\n"
            "            return True\n"
            "        except ValueError:\n"
            "            pass\n"
            "    return False\n"
            "def _check_rw_path(raw_file, is_write):\n"
            "    if isinstance(raw_file, int):\n"
            "        raise PermissionError('Raw file descriptor access is forbidden in build_prior')\n"
            "    raw_p = Path(os.fspath(raw_file))\n"
            "    if raw_p.is_symlink():\n"
            "        raise PermissionError(f'Symlink path forbidden in build_prior: {raw_p}')\n"
            "    res_p = raw_p.resolve()\n"
            "    if is_write:\n"
            "        if not _within(res_p, [_out_root]):\n"
            "            raise PermissionError(f'Write outside --out forbidden in build_prior: {res_p}')\n"
            "    else:\n"
            "        if not _within(res_p, _ro_allowed):\n"
            "            raise PermissionError(f'Read outside --corpus forbidden in build_prior: {res_p}')\n"
            "    return res_p\n"
            "_orig_open = builtins.open\n"
            "def _guarded_open(file, mode='r', *a, **kw):\n"
            "    _check_rw_path(file, any(ch in str(mode) for ch in ('w', 'a', 'x', '+')))\n"
            "    return _orig_open(file, mode, *a, **kw)\n"
            "builtins.open = _guarded_open\n"
            "io.open = _guarded_open\n"
            "_orig_os_open = os.open\n"
            "_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC\n"
            "def _guarded_os_open(path, flags, *a, **kw):\n"
            "    _check_rw_path(path, bool(int(flags) & _WRITE_FLAGS))\n"
            "    return _orig_os_open(path, flags, *a, **kw)\n"
            "os.open = _guarded_os_open\n"
            "_orig_os_mkdir = os.mkdir\n"
            "def _guarded_os_mkdir(path, *a, **kw):\n"
            "    _check_rw_path(path, True)\n"
            "    return _orig_os_mkdir(path, *a, **kw)\n"
            "os.mkdir = _guarded_os_mkdir\n"
            "_orig_os_makedirs = os.makedirs\n"
            "def _guarded_os_makedirs(name, *a, **kw):\n"
            "    _check_rw_path(name, True)\n"
            "    return _orig_os_makedirs(name, *a, **kw)\n"
            "os.makedirs = _guarded_os_makedirs\n"
            "_orig_os_scandir = os.scandir\n"
            "def _guarded_os_scandir(path='.'):\n"
            "    _check_rw_path(path, False)\n"
            "    return _orig_os_scandir(path)\n"
            "os.scandir = _guarded_os_scandir\n"
            "_orig_os_listdir = os.listdir\n"
            "def _guarded_os_listdir(path='.'):\n"
            "    _check_rw_path(path, False)\n"
            "    return _orig_os_listdir(path)\n"
            "os.listdir = _guarded_os_listdir\n"
            "_orig_path_touch = Path.touch\n"
            "def _guarded_path_touch(self, *a, **kw):\n"
            "    _check_rw_path(self, True)\n"
            "    return _orig_path_touch(self, *a, **kw)\n"
            "Path.touch = _guarded_path_touch\n"
            "_orig_path_mkdir = Path.mkdir\n"
            "def _guarded_path_mkdir(self, *a, **kw):\n"
            "    _check_rw_path(self, True)\n"
            "    return _orig_path_mkdir(self, *a, **kw)\n"
            "Path.mkdir = _guarded_path_mkdir\n"
            "_orig_path_iterdir = Path.iterdir\n"
            "def _guarded_path_iterdir(self):\n"
            "    _check_rw_path(self, False)\n"
            "    return _orig_path_iterdir(self)\n"
            "Path.iterdir = _guarded_path_iterdir\n"
            "_orig_path_glob = Path.glob\n"
            "def _guarded_path_glob(self, pattern, *a, **kw):\n"
            "    _check_rw_path(self, False)\n"
            "    return _orig_path_glob(self, pattern, *a, **kw)\n"
            "Path.glob = _guarded_path_glob\n"
            "_orig_path_rglob = Path.rglob\n"
            "def _guarded_path_rglob(self, pattern, *a, **kw):\n"
            "    _check_rw_path(self, False)\n"
            "    return _orig_path_rglob(self, pattern, *a, **kw)\n"
            "Path.rglob = _guarded_path_rglob\n"
            "_orig_os_rename = os.rename\n"
            "def _guarded_os_rename(src, dst, *a, **kw):\n"
            "    _check_rw_path(src, True)\n"
            "    _check_rw_path(dst, True)\n"
            "    return _orig_os_rename(src, dst, *a, **kw)\n"
            "os.rename = _guarded_os_rename\n"
            "_orig_os_replace = os.replace\n"
            "def _guarded_os_replace(src, dst, *a, **kw):\n"
            "    _check_rw_path(src, True)\n"
            "    _check_rw_path(dst, True)\n"
            "    return _orig_os_replace(src, dst, *a, **kw)\n"
            "os.replace = _guarded_os_replace\n"
            "def _guarded_path_rename(self, target):\n"
            "    _check_rw_path(self, True)\n"
            "    _check_rw_path(target, True)\n"
            "    return _orig_os_rename(self, target)\n"
            "def _guarded_path_replace(self, target):\n"
            "    _check_rw_path(self, True)\n"
            "    _check_rw_path(target, True)\n"
            "    return _orig_os_replace(self, target)\n"
            "Path.rename = _guarded_path_rename\n"
            "Path.replace = _guarded_path_replace\n"
            "def _block_mut(*a, **kw):\n"
            "    raise PermissionError('Filesystem link/delete/exec operation forbidden in build_prior')\n"
            "for _fn in ('symlink', 'link', 'remove', 'unlink', 'rmdir', 'system', 'popen', 'fork'):\n"
            "    if hasattr(os, _fn): setattr(os, _fn, _block_mut)\n"
            "Path.symlink_to = _block_mut\n"
            "Path.hardlink_to = _block_mut\n"
            "Path.unlink = _block_mut\n"
            f"sys.argv = [{str(staged_builder)!r}, '--corpus', {str(c_root)!r}, '--out', {str(out_dir)!r}]\n"
            f"runpy.run_path({str(staged_builder)!r}, run_name='__main__')\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-c", boot_script],
                cwd=str(out_dir),
                env=clean_env,
                text=True,
                capture_output=True,
                timeout=max(5, int(timeout_s)),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "violations": [f"build_prior_timeout:{int(timeout_s)}s"]}
        except Exception as exc:
            return {"ok": False, "violations": [f"build_prior_exec_error:{type(exc).__name__}:{exc}"]}

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-320:]
            return {
                "ok": False,
                "violations": [f"build_prior_nonzero_exit:rc={proc.returncode}:{err_tail}"],
            }

        # Reject ANY symlink created inside out_dir (including parent dir symlinks!)
        for out_item in sorted(out_dir.rglob("*")):
            if out_item.is_symlink():
                violations.append(f"build_prior_output_symlink:{out_item.relative_to(out_dir).as_posix()}")

        for rel in sorted(numerical_rel_paths):
            try:
                exp_p = assert_path_within(b_root, rel)
                reb_p = assert_path_within(out_dir, rel)
            except PermissionError as exc:
                violations.append(f"build_prior_output_path_escape:{rel}:{exc}")
                continue
            if not reb_p.is_file() or reb_p.is_symlink():
                violations.append(f"build_prior_missing_output:{rel}")
                continue
            # Pre-audit rebuilt output against zip-bomb / archive cap BEFORE reading into host RAM (P0-6!)
            reb_hyg = inspect_numerical_asset_hygiene(
                reb_p,
                max_archive_bytes=max_archive_bytes,
                max_unpacked_bytes=max_unpacked_bytes,
            )
            if not reb_hyg.get("ok"):
                violations.extend(f"build_prior_rebuilt_hygiene:{rel}:{v}" for v in reb_hyg["violations"])
                continue
            cmp_res = compare_numerical_assets(
                exp_p,
                reb_p,
                rtol=rtol,
                atol=atol,
                max_archive_bytes=max_archive_bytes,
                max_unpacked_bytes=max_unpacked_bytes,
            )
            comparisons[rel] = cmp_res
            if not cmp_res.get("equal"):
                violations.append(f"build_prior_mismatch:{rel}:{cmp_res.get('reason')}")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "comparisons": comparisons,
    }


def audit_delivered_numerical_assets(
    bundle_dir: str | Path,
    *,
    corpus_dir: str | Path | None = None,
    max_archive_bytes: int = DEFAULT_MAX_PRIOR_ARCHIVE_BYTES,
    max_unpacked_bytes: int = DEFAULT_MAX_PRIOR_UNPACKED_BYTES,
    recompute_timeout_s: int = DEFAULT_RECOMPUTE_TIMEOUT_S,
    rtol: float = 0.0,
    atol: float = 0.0,
    forbidden_controls_digests: Sequence[str] = (),
    forbidden_array_digests: Sequence[str] = (),
    require_recomputation: bool = True,
) -> dict[str, Any]:
    """Conditional gate run ONLY when a frozen A1 bundle contains numerical/binary assets OR ``build_prior.py``.

    - Bundles with ZERO numerical/binary data assets AND no ``build_prior.py`` (e.g. pure ``.py``, ``.md``,
      ``A1_CARD.json``) return ``{"status": "not_applicable", "ok": True, "violations": []}``.
    - Any forbidden opaque/neural/pickle suffix or symlink fails immediately.
    - If ``build_prior.py`` is present (even without ``.npz``), it and its siblings are ALWAYS AST-audited.
    - Any delivered ``.npz``/``.npy`` MUST pass hygiene + anti-smuggling + AST audit + isolated deterministic
      recomputation from ``corpus_dir`` (fail-closed when ``corpus_dir is None`` and ``require_recomputation=True``).
    """
    b_raw = Path(bundle_dir)
    if b_raw.is_symlink():
        return {
            "status": "audited",
            "ok": False,
            "violations": [f"symlink_bundle_dir:{bundle_dir}"],
            "numerical_files": [],
            "forbidden_files": [],
            "hygiene": {},
            "recomputation": None,
        }
    if not b_raw.is_dir():
        return {"status": "not_applicable", "ok": True, "violations": [], "numerical_files": []}
    b_root = b_raw.resolve()

    forbidden_found: list[str] = []
    numerical_rels: list[str] = []
    symlink_violations: list[str] = []
    has_build_prior = (b_root / "build_prior.py").exists() or (b_root / "build_prior.py").is_symlink()
    for p in sorted(b_root.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.is_symlink():
            symlink_violations.append(f"symlink_in_bundle:{p.relative_to(b_root).as_posix()}")
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(b_root).as_posix()
        suf = p.suffix.lower()
        if suf in FORBIDDEN_OPAQUE_SUFFIXES:
            forbidden_found.append(rel)
        elif suf in ALLOWED_NUMERICAL_SUFFIXES:
            numerical_rels.append(rel)

    if not forbidden_found and not numerical_rels and not symlink_violations and not has_build_prior:
        return {
            "status": "not_applicable",
            "ok": True,
            "violations": [],
            "numerical_files": [],
            "hygiene": {},
            "recomputation": None,
        }

    violations: list[str] = list(symlink_violations) + [f"forbidden_opaque_asset:{rel}" for rel in forbidden_found]
    hygiene_map: dict[str, Any] = {}
    for rel in numerical_rels:
        try:
            hp = assert_path_within(b_root, rel)
        except PermissionError as exc:
            violations.append(f"numerical_path_escape:{rel}:{exc}")
            continue
        hres = inspect_numerical_asset_hygiene(
            hp,
            max_archive_bytes=max_archive_bytes,
            max_unpacked_bytes=max_unpacked_bytes,
            forbidden_controls_digests=forbidden_controls_digests,
            forbidden_array_digests=forbidden_array_digests,
        )
        hygiene_map[rel] = hres
        violations.extend(hres["violations"])

    recomp_res: dict[str, Any] | None = None
    if has_build_prior or numerical_rels:
        scripts, script_v = _collect_and_audit_prior_scripts(b_root)
        violations.extend(script_v)
        if numerical_rels and scripts and not script_v:
            if corpus_dir is None:
                if require_recomputation:
                    violations.append(
                        "missing_corpus_dir_for_prior_recomputation:delivered numerical assets require corpus_dir for deterministic recomputation"
                    )
            else:
                recomp_res = verify_prior_recomputation(
                    b_root,
                    corpus_dir=corpus_dir,
                    numerical_rel_paths=numerical_rels,
                    timeout_s=recompute_timeout_s,
                    rtol=rtol,
                    atol=atol,
                    max_archive_bytes=max_archive_bytes,
                    max_unpacked_bytes=max_unpacked_bytes,
                    enforce_ast_audit=False,
                )
                violations.extend(recomp_res["violations"])

    return {
        "status": "audited",
        "ok": len(violations) == 0,
        "violations": violations,
        "numerical_files": numerical_rels,
        "forbidden_files": forbidden_found,
        "hygiene": hygiene_map,
        "recomputation": recomp_res,
    }


__all__ = [
    "ALLOWED_NUMERICAL_SUFFIXES",
    "DEFAULT_MAX_PRIOR_ARCHIVE_BYTES",
    "DEFAULT_MAX_PRIOR_UNPACKED_BYTES",
    "DEFAULT_RECOMPUTE_TIMEOUT_S",
    "FORBIDDEN_OPAQUE_SUFFIXES",
    "audit_build_prior_source",
    "audit_delivered_numerical_assets",
    "canonical_npz_content_digest",
    "compare_numerical_assets",
    "inspect_numerical_asset_hygiene",
    "verify_prior_recomputation",
]
