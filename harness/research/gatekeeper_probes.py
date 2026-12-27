"""Independent Red-Team Gatekeeper deliverable inspection and Landlock-isolated adversarial probes.

Responsibilities (single-responsibility module for Research Lab V2 Gate 1):
1. ``inspect_frozen_deliverable``: classify frozen deliverables (``SANDBOX_PROBES`` vs ``N/A_NON_CODE``),
   compute exact UTF-8 footprints, audit numeric literals (including disguised Config/dataclass defaults),
   and report factual AST anti-pattern signals with exact file/line references.
2. Deterministic white-box synthetic MuJoCo probe fixtures (ZERO infeasible mass/friction perturbations):
   - ``make_se2_ctx_pair(workspace_root, theta_rad=..., dxy_m=...)`` + ``verify_se2_equivariance(...)``
   - ``make_synthetic_hetero_hand_ctx(workspace_root, dof_perm=..., asym_ctrlrange=True, ...)``
   - ``load_dev_failure_receipts(lab_root)`` (strictly confined to ``<lab_root>/public/``, blocks private/blind_val/sealed)
3. ``run_gatekeeper_probe_sandbox`` & ``execute_gatekeeper_probe_worker``:
   Run built-in and optional Gatekeeper-authored probe scripts in an isolated subprocess with
   ``scrub_current_process_env + apply_resource_limits + _audit_workbench_tree + apply_linux_landlock``
   (NEVER mounting ``private/``, ``blind_val/``, or ``sealed/``) and restricted sandbox builtins,
   communicating authoritative JSON strictly over a dedicated ``--result-fd`` pipe.
"""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .isolation import (
    apply_linux_landlock,
    apply_resource_limits,
    assert_path_within,
    preflight_isolation,
    scrub_current_process_env,
)
from .snapshot import _extract_numeric_literals, _scan_tree_manifest

_PROBE_RESULT_MAX_BYTES = 2 * 1024 * 1024
_PROBE_STDERR_MAX_BYTES = 256 * 1024
_MAX_EXCERPT_FILE_CHARS = 24_000
_MAX_EXCERPT_TOTAL_CHARS = 64_000
_SAFE_COUNT_VAR_RE = re.compile(r"(pad|span|group|chain|link|hand|tip|digit|contact|obj|entity)", re.IGNORECASE)
_TIMING_VAR_RE = re.compile(r"^(a|z|s|e|t|t0|t1|start|end|engage|onset|release|mid|win|phase)", re.IGNORECASE)


def _assert_no_symlink_dir(raw_path: str | Path, *, lab_root: str | Path | None = None, label: str = "path") -> Path:
    raw = Path(raw_path)
    if raw.is_symlink():
        raise PermissionError(f"Symlink forbidden for {label}: {raw_path}")
    if lab_root is not None:
        checked = assert_path_within(lab_root, raw)
    else:
        checked = raw.resolve()
    if checked.is_symlink():
        raise PermissionError(f"{label} resolved to a symlink: {checked}")
    return checked


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. Factual Deliverable Inspection (code vs N/A_NON_CODE + disguised Config)
# ---------------------------------------------------------------------------

def _unparse_safe(node: ast.AST) -> str:
    try:
        return ast.unparse(node) if hasattr(ast, "unparse") else ""
    except Exception:
        return ""


def _extract_call_leaf_name(func_node: ast.AST) -> str:
    if isinstance(func_node, ast.Name):
        return str(func_node.id)
    if isinstance(func_node, ast.Attribute):
        return str(func_node.attr)
    return ""


def _is_numerical_tol_or_dim_literal(
    value: float,
    parent_node: ast.AST | None,
    *,
    lit_node: ast.AST | None = None,
) -> bool:
    """Distinguish benign mathematical tolerances, small exact dimensions, and standard angles from policy constants.

    Strictly resists smuggling policy thresholds inside ``np.full(shape, threshold)``, ``np.linspace(lo, hi, n)``,
    arbitrary function names containing substrings like ``full``/``range``, or float dict/subscript keys.
    """
    av = abs(float(value))
    is_int = float(value).is_integer()
    # Tiny numerical solver tolerances / regularizers (e.g. 1e-12, 1e-9, 1e-6, 1e-4)
    if 0.0 < av <= 1e-4:
        return True
    # Small exact dimension / count / standard angle integers & half-pi/pi multiples
    if is_int and int(round(av)) in {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 21, 32, 64, 90, 180, 360}:
        return True
    for std_ang in (math.pi / 4.0, math.pi / 2.0, math.pi, 2.0 * math.pi):
        if abs(av - std_ang) <= 1e-4:
            return True
    if parent_node is not None:
        if isinstance(parent_node, ast.Slice) and is_int:
            return True
        if isinstance(parent_node, ast.Subscript) and is_int and (lit_node is None or parent_node.slice is lit_node):
            return True
        if isinstance(parent_node, ast.Call):
            leaf = _extract_call_leaf_name(parent_node.func)
            # Only exact numpy/builtin shape/count constructors with integer dimension args — never substring matching!
            if leaf in ("reshape", "zeros", "ones", "eye", "empty", "range", "arange") and is_int:
                return True
            # np.full(shape, fill_value): ONLY arg 0 (shape) if integer; NEVER fill_value!
            if leaf == "full" and is_int and lit_node is not None:
                if parent_node.args and parent_node.args[0] is lit_node:
                    return True
            # np.linspace(start, stop, num): ONLY arg 2 (num) if integer; NEVER start/stop bounds!
            if leaf == "linspace" and is_int and lit_node is not None:
                if len(parent_node.args) >= 3 and parent_node.args[2] is lit_node:
                    return True
        if isinstance(parent_node, ast.keyword) and is_int:
            if parent_node.arg in ("num", "shape", "axis", "ndim"):
                return True
    return False


def _audit_empirical_eval_receipts(
    fdir: Path,
    *,
    lab_root: str | Path | None,
    a1_manifest: Mapping[str, Mapping[str, Any]],
    w1_manifest: Mapping[str, Mapping[str, Any]],
    a1_py_files: Sequence[str],
    w1_py_files: Sequence[str],
    deleted_wb: set[str],
) -> dict[str, Any]:
    """Verify delivered .py files against unforgeable worker-recorded ``eval_receipts`` & ``post_code_file_sha256s`` in TRIALS.jsonl."""
    expected_py: dict[str, str] = {}
    for rel in a1_py_files:
        sha_v = str((a1_manifest.get(rel) or {}).get("sha256") or "")
        if sha_v:
            expected_py[f"A1/{rel}"] = sha_v
    for rel in w1_py_files:
        if rel in deleted_wb:
            continue
        sha_v = str((w1_manifest.get(rel) or {}).get("sha256") or "")
        if sha_v:
            expected_py[f"W1/{rel}"] = sha_v

    root_cand = Path(lab_root).resolve() if lab_root is not None else fdir.parent.parent
    trials_p = root_cand / "TRIALS.jsonl"
    if not trials_p.is_file() or trials_p.is_symlink():
        return {
            "trials_found": False,
            "delivered_py_count": len(expected_py),
            "delivered_py_verified_against_trials": False if expected_py else True,
            "unverified_delivered_py_files": sorted(expected_py.keys()),
            "distinct_cases_evaluated_on_matching_code": [],
            "total_eval_receipts_on_matching_code": 0,
            "matching_code_turns": 0,
        }

    verified_files: set[str] = set()
    matched_cases: set[str] = set()
    matched_receipts = 0
    matched_turns = 0
    any_eval_cases: set[str] = set()

    for line in trials_p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, Mapping) or str(row.get("mode") or "") != "research":
            continue
        res = row.get("result") if isinstance(row.get("result"), Mapping) else {}
        receipts = res.get("eval_receipts") if isinstance(res.get("eval_receipts"), list) else []
        valid_receipts = [
            rc for rc in receipts
            if isinstance(rc, Mapping) and int(rc.get("n_candidates") or 0) > 0
        ]
        if not valid_receipts:
            continue
        for rc in valid_receipts:
            cid = str(rc.get("case_id") or "").strip()
            if cid:
                any_eval_cases.add(cid)

        if not expected_py:
            continue
        # P0-7 anti-forgery: verify EVERY delivered .py SHA-256 against the per-receipt snapshot captured
        # AT THE EXACT MOMENT eval_native ran (prevents same-turn "eval old code, edit code after" bypass!).
        turn_had_full_match = False
        for rc in valid_receipts:
            at_eval_shas = rc.get("code_file_sha256s_at_eval")
            if not isinstance(at_eval_shas, Mapping):
                continue
            rc_matched_keys = [k for k, exp_sha in expected_py.items() if str(at_eval_shas.get(k) or "") == exp_sha]
            verified_files.update(rc_matched_keys)
            if len(rc_matched_keys) == len(expected_py):
                turn_had_full_match = True
                matched_receipts += 1
                cid = str(rc.get("case_id") or "").strip()
                if cid:
                    matched_cases.add(cid)
        if turn_had_full_match:
            matched_turns += 1

    unverified = sorted(k for k in expected_py if k not in verified_files)
    return {
        "trials_found": True,
        "delivered_py_count": len(expected_py),
        "delivered_py_verified_against_trials": len(unverified) == 0 and (matched_turns > 0 or not expected_py),
        "unverified_delivered_py_files": unverified,
        "distinct_cases_evaluated_on_matching_code": sorted(matched_cases),
        "distinct_cases_evaluated_any_turn": sorted(any_eval_cases),
        "total_eval_receipts_on_matching_code": int(matched_receipts),
        "matching_code_turns": int(matched_turns),
    }


_SIM_STEP_CALL_NAMES: frozenset[str] = frozenset({
    "eval_native",
    "mj_step",
    "mj_step1",
    "mj_step2",
})
_IGNORED_COMPLEXITY_PARAMS: frozenset[str] = frozenset({"self", "cls", "ctx", "context"})


def _extract_callable_complexity_map(source: str) -> dict[str, dict[str, Any]]:
    """Extract per-callable complexity metrics for every top-level function and class method (by qualname).

    Computes ``n_params`` (excluding ``self``/``cls``/``ctx``/``context``), ``loc`` (non-empty lines),
    ``branches`` (AST ``If/IfExp/For/AsyncFor/While/Try/TryStar/Match/BoolOp``), ``calls_sim_step``
    (direct or transitive calls/references to ``eval_native`` / ``mj_step`` / ``mj_step1`` / ``mj_step2``
    including local aliases, helper classes, and ``ctx.ext`` / sibling-import edges), ``line``, and ``is_public``.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lines = source.splitlines()
    match_cls = getattr(ast, "Match", None)
    trystar_cls = getattr(ast, "TryStar", None)
    branch_types: tuple[type[ast.AST], ...] = tuple(
        t
        for t in (
            ast.If,
            ast.IfExp,
            ast.For,
            ast.AsyncFor,
            ast.While,
            ast.Try,
            ast.BoolOp,
            match_cls,
            trystar_cls,
        )
        if t is not None
    )

    # Track module-level sibling imports for cross-module calls_sim_step propagation
    imported_mod_aliases: dict[str, str] = {}
    imported_sym_aliases: dict[str, tuple[str, str]] = {}
    for top_stmt in tree.body:
        if isinstance(top_stmt, ast.Import):
            for al in top_stmt.names:
                m_top = str(al.name).split(".")[0]
                as_nm = str(al.asname or m_top)
                imported_mod_aliases[as_nm] = m_top
        elif isinstance(top_stmt, ast.ImportFrom) and top_stmt.module:
            m_top = str(top_stmt.module).split(".")[0]
            for al in top_stmt.names:
                if al.name != "*":
                    as_nm = str(al.asname or al.name)
                    imported_sym_aliases[as_nm] = (m_top, str(al.name))

    out: dict[str, dict[str, Any]] = {}
    name_refs_by_qname: dict[str, set[str]] = {}
    attr_refs_by_qname: dict[str, set[tuple[str | None, str]]] = {}
    ext_callees_by_qname: dict[str, set[tuple[str, str]]] = {}
    short_to_qnames: dict[str, list[str]] = {}

    def _is_ctx_ext_expr(expr: ast.AST, ext_aliases: set[str]) -> bool:
        if isinstance(expr, ast.Name) and expr.id in ext_aliases:
            return True
        return (
            isinstance(expr, ast.Attribute)
            and expr.attr == "ext"
            and isinstance(expr.value, ast.Name)
            and expr.value.id in ("ctx", "context")
        )

    def _measure_fn(node: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str, is_public: bool) -> None:
        all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        n_params = sum(1 for a in all_args if a.arg not in _IGNORED_COMPLEXITY_PARAMS)
        start_ln = max(1, int(getattr(node, "lineno", 1)))
        end_ln = max(start_ln, int(getattr(node, "end_lineno", start_ln)))
        loc = sum(1 for ln in lines[start_ln - 1 : end_ln] if ln.strip())
        branches = 0
        calls_sim = False
        name_refs: set[str] = set()
        attr_refs: set[tuple[str | None, str]] = set()
        ext_callees: set[tuple[str, str]] = set()

        # Local sibling imports & ctx.ext aliases inside function body
        local_mod_aliases = dict(imported_mod_aliases)
        local_sym_aliases = dict(imported_sym_aliases)
        ext_aliases: set[str] = set()
        ext_mod_aliases: dict[str, str] = {}

        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for al in sub.names:
                    m_top = str(al.name).split(".")[0]
                    local_mod_aliases[str(al.asname or m_top)] = m_top
            elif isinstance(sub, ast.ImportFrom) and sub.module:
                m_top = str(sub.module).split(".")[0]
                for al in sub.names:
                    if al.name != "*":
                        local_sym_aliases[str(al.asname or al.name)] = (m_top, str(al.name))
            elif isinstance(sub, ast.Assign):
                if _is_ctx_ext_expr(sub.value, ext_aliases):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            ext_aliases.add(tgt.id)
                elif isinstance(sub.value, ast.Attribute) and _is_ctx_ext_expr(sub.value.value, ext_aliases):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            ext_mod_aliases[tgt.id] = str(sub.value.attr)

        for sub in ast.walk(node):
            if isinstance(sub, branch_types):
                branches += 1
            if isinstance(sub, ast.Call):
                cname = _extract_call_leaf_name(sub.func)
                if cname in _SIM_STEP_CALL_NAMES:
                    calls_sim = True
            if isinstance(sub, ast.Name):
                nm = str(sub.id)
                if nm in _SIM_STEP_CALL_NAMES:
                    calls_sim = True
                name_refs.add(nm)
                if nm in local_sym_aliases:
                    ext_callees.add(local_sym_aliases[nm])
            elif isinstance(sub, ast.Attribute):
                attr_nm = str(sub.attr)
                if attr_nm in _SIM_STEP_CALL_NAMES:
                    calls_sim = True
                if isinstance(sub.value, ast.Name):
                    base_nm = str(sub.value.id)
                    attr_refs.add((base_nm, attr_nm))
                    if base_nm in local_mod_aliases:
                        ext_callees.add((local_mod_aliases[base_nm], attr_nm))
                    if base_nm in ext_mod_aliases:
                        ext_callees.add((ext_mod_aliases[base_nm], attr_nm))
                else:
                    attr_refs.add((None, attr_nm))
                    if isinstance(sub.value, ast.Attribute) and _is_ctx_ext_expr(sub.value.value, ext_aliases):
                        ext_callees.add((str(sub.value.attr), attr_nm))

        out[qualname] = {
            "line": start_ln,
            "is_public": bool(is_public),
            "n_params": int(n_params),
            "loc": int(loc),
            "branches": int(branches),
            "calls_sim_step": bool(calls_sim),
            "has_var_kwargs": bool(node.args.kwarg is not None),
            "_ext_callees": ext_callees,
            "_intra_edges": set(),
        }
        name_refs_by_qname[qualname] = name_refs
        attr_refs_by_qname[qualname] = attr_refs
        ext_callees_by_qname[qualname] = ext_callees
        short_to_qnames.setdefault(node.name, []).append(qualname)

    def _visit_body(stmts: Sequence[ast.stmt], prefix: str, parent_public: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                is_pub = parent_public and not stmt.name.startswith("_")
                _measure_fn(stmt, qname, is_pub)
            elif isinstance(stmt, ast.ClassDef):
                qname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                cls_pub = parent_public and not stmt.name.startswith("_")
                _visit_body(stmt.body, qname, cls_pub)

    _visit_body(tree.body, "", True)

    # Fixed-point intra-module call-graph transitive closure:
    # propagates calls_sim_step across private helpers (_do_sim), local aliases (fn = _do_sim),
    # and helper classes (_Runner.go / runner.go) up to public wrappers.
    for caller_q in out:
        caller_prefix = caller_q.rsplit(".", 1)[0] if "." in caller_q else ""
        targets: set[str] = set()
        for nm in name_refs_by_qname.get(caller_q, ()):
            if caller_prefix and f"{caller_prefix}.{nm}" in out:
                targets.add(f"{caller_prefix}.{nm}")
            elif nm in out:
                targets.add(nm)
            else:
                for cand_q in short_to_qnames.get(nm, ()):
                    targets.add(cand_q)
            for dunder in ("__init__", "__call__"):
                if f"{nm}.{dunder}" in out:
                    targets.add(f"{nm}.{dunder}")
        for base_nm, attr_nm in attr_refs_by_qname.get(caller_q, ()):
            if base_nm in ("self", "cls") and caller_prefix and f"{caller_prefix}.{attr_nm}" in out:
                targets.add(f"{caller_prefix}.{attr_nm}")
            elif base_nm and f"{base_nm}.{attr_nm}" in out:
                targets.add(f"{base_nm}.{attr_nm}")
            else:
                for cand_q in short_to_qnames.get(attr_nm, ()):
                    targets.add(cand_q)
        targets.discard(caller_q)
        out[caller_q]["_intra_edges"] = targets

    changed = True
    while changed:
        changed = False
        for caller_q, m_info in out.items():
            if not m_info["calls_sim_step"]:
                if any(bool(out[t]["calls_sim_step"]) for t in m_info["_intra_edges"]):
                    m_info["calls_sim_step"] = True
                    changed = True

    return out


def _is_pure_static_constant(node: ast.AST | None) -> bool:
    """Return True iff an AST expression is strictly a static literal/container constant (never callable)."""
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not, ast.Invert)):
        return _is_pure_static_constant(node.operand)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_static_constant(el) for el in node.elts)
    if isinstance(node, ast.Dict):
        return all(_is_pure_static_constant(k) and _is_pure_static_constant(v) for k, v in zip(node.keys, node.values))
    return False


def _extract_kin_api_public_methods(source: str) -> set[str]:
    """Extract public ``ctx.kin.<name>`` symbols on ``KinematicsWorkbenchAPI`` including bases and post-class bindings."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    classes_by_name: dict[str, ast.ClassDef] = {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }
    out: set[str] = set()

    def _collect_class_members(cls_node: ast.ClassDef, visited: set[str]) -> None:
        if cls_node.name in visited:
            return
        visited.add(cls_node.name)
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not item.name.startswith("_"):
                    out.add(f"ctx.kin.{item.name}")
                # Also detect instance-bound public attrs (e.g. `self.sneaky = ...` / `setattr(self, 'sneaky', ...)`).
                self_arg = item.args.args[0].arg if item.args.args else None
                if self_arg:
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Assign):
                            for tgt in sub.targets:
                                if (
                                    isinstance(tgt, ast.Attribute)
                                    and isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == self_arg
                                    and not tgt.attr.startswith("_")
                                ):
                                    out.add(f"ctx.kin.{tgt.attr}")
                                elif (
                                    isinstance(tgt, ast.Subscript)
                                    and isinstance(tgt.value, ast.Attribute)
                                    and isinstance(tgt.value.value, ast.Name)
                                    and tgt.value.value.id == self_arg
                                    and tgt.value.attr == "__dict__"
                                ):
                                    sl = tgt.slice
                                    if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                                        if not sl.value.startswith("_"):
                                            out.add(f"ctx.kin.{sl.value}")
                                    else:
                                        out.add("ctx.kin.<dynamic_self_dict>")
                        elif (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Name)
                            and sub.func.id == "setattr"
                            and len(sub.args) >= 2
                            and isinstance(sub.args[0], ast.Name)
                            and sub.args[0].id == self_arg
                        ):
                            attr_arg = sub.args[1]
                            if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                                if not attr_arg.value.startswith("_"):
                                    out.add(f"ctx.kin.{attr_arg.value}")
                            else:
                                out.add("ctx.kin.<dynamic_self_setattr>")
            elif isinstance(item, ast.Assign):
                for tgt in item.targets:
                    if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                        out.add(f"ctx.kin.{tgt.id}")
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and not item.target.id.startswith("_"):
                out.add(f"ctx.kin.{item.target.id}")
        for base in cls_node.bases:
            bname = base.id if isinstance(base, ast.Name) else ast.unparse(base)
            if bname == "object":
                continue
            if bname in classes_by_name:
                _collect_class_members(classes_by_name[bname], visited)
            else:
                out.add(f"ctx.kin.<external_base:{bname}>")

    if "KinematicsWorkbenchAPI" in classes_by_name:
        _collect_class_members(classes_by_name["KinematicsWorkbenchAPI"], set())

    # Track aliases to KinematicsWorkbenchAPI (e.g. `cls_ref = KinematicsWorkbenchAPI; cls_ref.foo = _fn`)
    cls_aliases: set[str] = {"KinematicsWorkbenchAPI"}
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in cls_aliases:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in cls_aliases:
                        cls_aliases.add(tgt.id)
                        changed = True
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and isinstance(node.value, ast.Name)
                and node.value.id in cls_aliases
                and node.target.id not in cls_aliases
            ):
                cls_aliases.add(node.target.id)
                changed = True

    # Catch post-class attribute bindings (`KinematicsWorkbenchAPI.x = ...` / `setattr(KinematicsWorkbenchAPI, 'x', ...)`)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in cls_aliases:
                    if not tgt.attr.startswith("_"):
                        out.add(f"ctx.kin.{tgt.attr}")
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            tgt = node.target
            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in cls_aliases:
                if not tgt.attr.startswith("_"):
                    out.add(f"ctx.kin.{tgt.attr}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in cls_aliases
        ):
            attr_arg = node.args[1]
            if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                if not attr_arg.value.startswith("_"):
                    out.add(f"ctx.kin.{attr_arg.value}")
            else:
                out.add("ctx.kin.<dynamic_setattr>")
    return out


def _extract_ext_public_methods(mod_stem: str, source: str, *, include_non_constant_assigns: bool = False) -> set[str]:
    """Extract public ``ctx.ext.<mod>.<fn>`` symbols exposed by ``ExtensionModuleProxy`` (static AST view)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    local_funcs: set[str] = set()
    out: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_funcs.add(stmt.name)
            if not stmt.name.startswith("_"):
                out.add(f"ctx.ext.{mod_stem}.{stmt.name}")
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            is_callable_like = isinstance(stmt.value, ast.Lambda) or (
                isinstance(stmt.value, ast.Name) and stmt.value.id in local_funcs
            ) or (include_non_constant_assigns and not _is_pure_static_constant(stmt.value))
            if is_callable_like:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                        out.add(f"ctx.ext.{mod_stem}.{tgt.id}")
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            is_callable_like = isinstance(stmt.value, ast.Lambda) or (
                isinstance(stmt.value, ast.Name) and stmt.value.id in local_funcs
            ) or (include_non_constant_assigns and not _is_pure_static_constant(stmt.value))
            if is_callable_like and not stmt.target.id.startswith("_"):
                out.add(f"ctx.ext.{mod_stem}.{stmt.target.id}")
    return out


def _enumerate_runtime_ext_public_methods(frozen_a1: Path) -> tuple[set[str], bool, str | None]:
    """Enumerate actual runtime ``ctx.ext.<mod>.<fn>`` callables via ``workbench.research_ext`` SSOT.

    Uses the exact restricted sandbox loader (``_load_isolated_bundle_modules`` + ``inspect.isfunction``)
    so factory closures, decorators, and dynamic bindings cannot diverge from static AST counting.
    Returns ``(symbols, loaded_ok, error_summary)``.
    """
    try:
        from workbench.research_ext import (
            _load_isolated_bundle_modules,
            compute_extension_bundle_digest,
        )
        from .machine_card import _make_card_safe_builtins

        digest, _manifest = compute_extension_bundle_digest(frozen_a1)
        modules = _load_isolated_bundle_modules(
            frozen_a1.resolve(),
            digest,
            enforce_ast_audit=True,
            restricted_builtins=_make_card_safe_builtins(),
        )
    except (
        ImportError,
        SyntaxError,
        NameError,
        LookupError,
        ArithmeticError,
        ValueError,
        TypeError,
        AttributeError,
        RuntimeError,
        OSError,
    ) as exc:
        return set(), False, f"{type(exc).__name__}: {exc}"

    syms: set[str] = set()
    for mod_name, mod_obj in modules.items():
        for attr_name, attr_val in vars(mod_obj).items():
            if not attr_name.startswith("_") and inspect.isfunction(attr_val):
                syms.add(f"ctx.ext.{mod_name}.{attr_name}")
    return syms, True, None


_W1_KIN_ENUM_SCRIPT = """
import importlib, json, pathlib, sys
mod_names = json.loads(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
import workbench
import workbench.kin_api as ka
for mn in mod_names:
    importlib.import_module(mn)
cls = ka.KinematicsWorkbenchAPI
syms = sorted(f"ctx.kin.{k}" for k in dir(cls) if not k.startswith("_"))
dyn = sorted(
    k for k in ("__getattr__", "__getattribute__")
    if any(k in base.__dict__ for base in cls.__mro__ if base is not object)
)
out_path.write_text(json.dumps({"syms": syms, "dyn": dyn}), encoding="utf-8")
"""


def _resolve_w0_root_dir(*, fdir: Path, lab_root: str | Path | None) -> Path:
    candidates: list[Path] = []
    if lab_root is not None:
        candidates.append(Path(lab_root).resolve() / "w0_base")
    candidates.append(fdir.parent.parent / "w0_base")
    candidates.append(Path(__file__).resolve().parents[2])
    for cand in candidates:
        try:
            if (cand / "workbench").is_dir() and not cand.is_symlink():
                return cand
        except OSError:
            continue
    return Path(__file__).resolve().parents[2]


def _run_isolated_kin_api_dir_probe(
    overlay_root: Path,
    *,
    repo_root: Path,
    extra_modules: Sequence[str],
    timeout_s: float = 15.0,
) -> tuple[set[str], set[str], bool, str | None]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(overlay_root), str(repo_root)]),
    }
    for key in ("HOME", "TMPDIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "VIRTUAL_ENV"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    out_json_path = overlay_root.parent / f"{overlay_root.name}_kin_audit.json"
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _W1_KIN_ENUM_SCRIPT, json.dumps(list(extra_modules)), str(out_json_path)],
            env=env,
            cwd=str(overlay_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return set(), set(), False, f"{type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        summary = err_tail[-1][:240] if err_tail else f"exit={proc.returncode}"
        return set(), set(), False, summary
    if not out_json_path.is_file():
        return set(), set(), False, "missing_probe_output"
    try:
        payload = json.loads(out_json_path.read_text(encoding="utf-8"))
        syms = {str(s) for s in payload.get("syms") or ()}
        dyn = {str(d) for d in payload.get("dyn") or ()}
        return syms, dyn, True, None
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return set(), set(), False, f"invalid_probe_json:{type(exc).__name__}"


def _copy_workbench_overlay_files(src_wb: Path, dst_wb: Path) -> None:
    for root_dir, dirnames, filenames in os.walk(src_wb):
        dirnames[:] = [d for d in dirnames if d != "__pycache__" and not (Path(root_dir) / d).is_symlink()]
        rel_dir = Path(root_dir).relative_to(src_wb)
        target_dir = dst_wb / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            src_f = Path(root_dir) / fname
            if src_f.is_symlink() or not src_f.is_file():
                continue
            shutil.copy2(src_f, target_dir / fname)


def _w1_rel_to_module_name(rel: str) -> str | None:
    norm = str(rel).replace("\\", "/").strip("/")
    if not norm.startswith("workbench/") or not norm.endswith(".py"):
        return None
    parts = norm[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or not all(p.isidentifier() for p in parts):
        return None
    mod_name = ".".join(parts)
    if mod_name in ("workbench", "workbench.kin_api"):
        return None
    return mod_name


def _enumerate_runtime_w1_kin_public_methods(
    frozen_w1: Path,
    *,
    fdir: Path,
    lab_root: str | Path | None,
    w1_py_files: Sequence[str],
    deleted_wb: set[str],
) -> tuple[set[str], bool, str | None]:
    """Runtime SSOT diff of ``KinematicsWorkbenchAPI`` public surface (W1 overlay vs W0 base).

    Executes in isolated read-only subprocesses importing ``workbench.kin_api`` AND every
    modified/added ``workbench/*.py`` module in ``frozen_w1``, catching class decorators,
    helper mutators, conditional class-body defs, tuple-unpacking aliases, cross-module
    monkey-patches, and dynamic ``__getattr__`` overrides in one check.
    """
    repo_root = Path(__file__).resolve().parents[2]
    w0_root = _resolve_w0_root_dir(fdir=fdir, lab_root=lab_root)

    w1_extra_mods = sorted(
        {m for rel in w1_py_files if rel not in deleted_wb for m in (_w1_rel_to_module_name(rel),) if m is not None}
    )

    try:
        with tempfile.TemporaryDirectory(prefix="gk_w1_kin_audit_") as tmp_s:
            tmp_dir = Path(tmp_s)
            w0_overlay = tmp_dir / "w0_overlay"
            w1_overlay = tmp_dir / "w1_overlay"
            w0_wb = w0_overlay / "workbench"
            w1_wb = w1_overlay / "workbench"
            _copy_workbench_overlay_files(repo_root / "workbench", w0_wb)
            if w0_root.resolve() != repo_root.resolve() and (w0_root / "workbench").is_dir():
                _copy_workbench_overlay_files(w0_root / "workbench", w0_wb)

            _copy_workbench_overlay_files(w0_wb, w1_wb)
            for del_rel in deleted_wb:
                norm_del = str(del_rel).replace("\\", "/").strip("/")
                if norm_del.startswith("workbench/"):
                    target_del = assert_path_within(w1_overlay, norm_del)
                    if target_del.is_file() and not target_del.is_symlink():
                        target_del.unlink()
            if (frozen_w1 / "workbench").is_dir():
                _copy_workbench_overlay_files(frozen_w1 / "workbench", w1_wb)

            w0_extra_mods = [
                mn for mn in w1_extra_mods
                if (w0_overlay / (mn.replace(".", "/") + ".py")).is_file()
            ]
            w0_syms, w0_dyn, w0_ok, w0_err = _run_isolated_kin_api_dir_probe(
                w0_overlay, repo_root=repo_root, extra_modules=w0_extra_mods
            )
            if not w0_ok:
                return set(), False, f"w0_probe_failed:{w0_err}"
            w1_syms, w1_dyn, w1_ok, w1_err = _run_isolated_kin_api_dir_probe(
                w1_overlay, repo_root=repo_root, extra_modules=w1_extra_mods
            )
            if not w1_ok:
                return set(), False, f"w1_probe_failed:{w1_err}"
    except (OSError, ValueError) as exc:
        return set(), False, f"{type(exc).__name__}: {exc}"

    added = set(w1_syms - w0_syms)
    for dyn_attr in sorted(w1_dyn - w0_dyn):
        added.add(f"ctx.kin.<dynamic_{dyn_attr.strip('_')}>")
    return added, True, None


def _resolve_w0_source_text(
    rel: str,
    *,
    fdir: Path,
    lab_root: str | Path | None,
) -> str | None:
    """Resolve unmodified W0 baseline source for diff-only W0 vs W1 function complexity auditing."""
    candidates: list[Path] = []
    if lab_root is not None:
        candidates.append(Path(lab_root).resolve() / "w0_base" / rel)
    candidates.append(fdir.parent.parent / "w0_base" / rel)
    candidates.append(Path(__file__).resolve().parents[2] / rel)
    for cand in candidates:
        try:
            if cand.is_file() and not cand.is_symlink():
                return cand.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return None


def _analyze_python_source(rel_path: str, source: str) -> dict[str, Any]:
    """Extract factual AST metrics, unambiguous anti-pattern signals, and contextual advisories."""
    out: dict[str, Any] = {
        "rel_path": rel_path,
        "bytes": len(source.encode("utf-8")),
        "lines": len(source.splitlines()),
        "parse_error": None,
        "public_callables": [],
        "total_non_trivial_numeric_literals": 0,
        "numerical_tol_or_dim_literals": 0,
        "policy_or_config_numeric_literals": 0,
        "config_or_default_numeric_literals": 0,
        "max_function_timing_offsets": 0,
        "branch_count": 0,
        "anti_pattern_signals": [],
        "anti_pattern_advisories": [],
    }
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        out["parse_error"] = f"SyntaxError:{exc.lineno}:{exc.msg}"
        return out

    parent_map: dict[int, ast.AST] = {}
    for pnode in ast.walk(tree):
        for child in ast.iter_child_nodes(pnode):
            parent_map[id(child)] = pnode

    all_lits = _extract_numeric_literals(source)
    out["total_non_trivial_numeric_literals"] = len(all_lits)

    tol_or_dim_lines: set[tuple[int, float]] = set()
    policy_lit_lines: set[tuple[int, float]] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            v = float(n.value)
            if v in (0.0, 1.0, -1.0, 2.0):
                continue
            key = (int(getattr(n, "lineno", 0)), v)
            if _is_numerical_tol_or_dim_literal(v, parent_map.get(id(n)), lit_node=n):
                tol_or_dim_lines.add(key)
            else:
                policy_lit_lines.add(key)
    out["numerical_tol_or_dim_literals"] = len(tol_or_dim_lines)
    out["policy_or_config_numeric_literals"] = len(policy_lit_lines)

    config_lit_lines: set[tuple[int, float]] = set()

    def _collect_lits(sub: ast.AST) -> None:
        for n in ast.walk(sub):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
                v = float(n.value)
                if v not in (0.0, 1.0, -1.0, 2.0) and not _is_numerical_tol_or_dim_literal(v, parent_map.get(id(n)), lit_node=n):
                    config_lit_lines.add((int(getattr(n, "lineno", 0)), v))

    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            _collect_lits(stmt)
            if not stmt.name.startswith("_"):
                doc = ast.get_docstring(stmt) or ""
                out["public_callables"].append({
                    "name": stmt.name,
                    "kind": "class",
                    "line": int(stmt.lineno),
                    "n_args": 0,
                    "doc_chars": len(doc),
                })
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            _collect_lits(stmt)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not stmt.name.startswith("_"):
                doc = ast.get_docstring(stmt) or ""
                out["public_callables"].append({
                    "name": stmt.name,
                    "kind": "function",
                    "line": int(stmt.lineno),
                    "n_args": len(stmt.args.posonlyargs) + len(stmt.args.args) + len(stmt.args.kwonlyargs),
                    "doc_chars": len(doc),
                })

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dflt in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                _collect_lits(dflt)

    out["config_or_default_numeric_literals"] = len(config_lit_lines)

    signals: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []
    seen_sig: set[tuple[str, int]] = set()
    seen_adv: set[tuple[str, int]] = set()

    def _add_sig(kind: str, lineno: int, snippet: str) -> None:
        key = (kind, int(lineno))
        if key not in seen_sig:
            seen_sig.add(key)
            signals.append({"file": rel_path, "line": int(lineno), "kind": kind, "snippet": snippet[:180]})

    def _add_adv(kind: str, lineno: int, snippet: str) -> None:
        key = (kind, int(lineno))
        if key not in seen_adv:
            seen_adv.add(key)
            advisories.append({"file": rel_path, "line": int(lineno), "kind": kind, "snippet": snippet[:180]})

    branch_count = 0
    max_fn_timing_offsets = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)) or (hasattr(ast, "Match") and isinstance(node, ast.Match)):
            branch_count += 1

        # Unambiguous hard anti-patterns (embodiment ctrlrange symmetry & world-axis azimuth quantization)
        if isinstance(node, ast.Call):
            src_expr = _unparse_safe(node)
            if "ctrlrange" in src_expr and (".sum(" in src_expr or "isclose(" in src_expr):
                _add_sig("ctrlrange_sum_zero_assumption", getattr(node, "lineno", 0), src_expr)
            if isinstance(node.func, ast.Name) and node.func.id in ("round",) or (
                isinstance(node.func, ast.Attribute) and node.func.attr in ("round", "floor", "ceil", "around")
            ):
                if "arctan2" in src_expr:
                    _add_sig("world_azimuth_quantization", getattr(node, "lineno", 0), src_expr)

        if isinstance(node, ast.Compare):
            src_cmp = _unparse_safe(node)
            if "ctrlrange" in src_cmp and ("+" in src_cmp or ".sum(" in src_cmp):
                _add_sig("ctrlrange_sum_zero_assumption", getattr(node, "lineno", 0), src_cmp)

        # Contextual advisories for Gatekeeper LLM (NOT hard blocks — prevents false positives on general physics!)
        if isinstance(node, (ast.If, ast.IfExp)):
            test = node.test
            for sub in ast.walk(test):
                if isinstance(sub, ast.Compare):
                    cmp_src = _unparse_safe(sub)
                    has_len_call = False
                    for part in (sub.left, *sub.comparators):
                        if (
                            isinstance(part, ast.Call)
                            and isinstance(part.func, ast.Name)
                            and part.func.id == "len"
                            and part.args
                            and _SAFE_COUNT_VAR_RE.search(_unparse_safe(part.args[0]))
                        ):
                            has_len_call = True
                    if has_len_call and any(
                        isinstance(c, ast.Constant) and isinstance(c.value, int) and not isinstance(c.value, bool) and int(c.value) >= 2
                        for c in (sub.left, *sub.comparators)
                    ):
                        _add_adv("count_cardinality_branch", getattr(sub, "lineno", 0), cmp_src)

                    if (
                        "[2]" in cmp_src
                        and any(tok in cmp_src for tok in ("center_world_m", "pos_world_m", "thin_axis_world"))
                        and any(isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for op in sub.ops)
                    ):
                        _add_adv("world_z_branch", getattr(sub, "lineno", 0), cmp_src)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            timing_offsets: set[float] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Add, ast.Sub)):
                    l_src = _unparse_safe(sub.left)
                    if _TIMING_VAR_RE.match(l_src) and isinstance(sub.right, ast.Constant) and isinstance(sub.right.value, float):
                        fv = abs(float(sub.right.value))
                        if fv > 0.0 and not float(fv).is_integer():
                            timing_offsets.add(round(fv, 6))
            if len(timing_offsets) > max_fn_timing_offsets:
                max_fn_timing_offsets = len(timing_offsets)
            if timing_offsets:
                _add_adv(
                    "function_timing_offsets",
                    int(node.lineno),
                    f"def {node.name}: {len(timing_offsets)} distinct fractional timing offset(s) {sorted(timing_offsets)[:8]}",
                )

    out["branch_count"] = branch_count
    out["max_function_timing_offsets"] = max_fn_timing_offsets
    out["anti_pattern_signals"] = signals
    out["anti_pattern_advisories"] = advisories
    return out


def _verify_frozen_tree_integrity(
    fdir: Path,
    snap: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Reject symlinked frozen subtrees and verify live SHA-256 digests against ``RESEARCH_SNAPSHOT.json``."""
    frozen_a1 = fdir / "frozen_A1"
    frozen_w1 = fdir / "frozen_W1"
    patch_path = fdir / "WORKBENCH.patch"
    for lbl, p in (("frozen_A1", frozen_a1), ("frozen_W1", frozen_w1), ("WORKBENCH.patch", patch_path)):
        if p.is_symlink():
            raise PermissionError(f"Symlink forbidden for {lbl}: {p}")

    a1_manifest = _scan_tree_manifest(frozen_a1) if frozen_a1.is_dir() else {}
    w1_manifest = _scan_tree_manifest(frozen_w1) if frozen_w1.is_dir() else {}

    if snap.get("gate_passed") is True:
        if not frozen_a1.is_dir() or not frozen_w1.is_dir():
            raise FileNotFoundError(f"Passed snapshot missing frozen_A1 or frozen_W1 under {fdir}")
        exp_a1 = str(snap.get("a1_tree_sha256") or "").strip().lower()
        exp_w1 = str(snap.get("w1_tree_sha256") or "").strip().lower()
        live_a1 = hashlib.sha256(json.dumps(a1_manifest, sort_keys=True).encode("utf-8")).hexdigest()
        live_w1 = hashlib.sha256(json.dumps(w1_manifest, sort_keys=True).encode("utf-8")).hexdigest()
        if not exp_a1 or live_a1 != exp_a1:
            raise ValueError(f"frozen_A1 digest mismatch under {fdir}: live={live_a1} != manifest={exp_a1}")
        if not exp_w1 or live_w1 != exp_w1:
            raise ValueError(f"frozen_W1 digest mismatch under {fdir}: live={live_w1} != manifest={exp_w1}")
    return a1_manifest, w1_manifest


def inspect_frozen_deliverable(
    freeze_dir: str | Path,
    *,
    lab_root: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a frozen snapshot directory and classify it into ``SANDBOX_PROBES`` or ``N/A_NON_CODE``.

    Strictly read-only; verifies live tree digests against ``RESEARCH_SNAPSHOT.json`` and
    never reads ``private/``, ``blind_val/``, or ``sealed/``.
    """
    fdir = _assert_no_symlink_dir(freeze_dir, lab_root=lab_root, label="freeze_dir")
    snap_path = assert_path_within(fdir, "RESEARCH_SNAPSHOT.json")
    if snap_path.is_symlink() or not snap_path.is_file():
        raise FileNotFoundError(f"Missing RESEARCH_SNAPSHOT.json in {fdir}")
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    if not isinstance(snap, Mapping):
        raise ValueError(f"Malformed RESEARCH_SNAPSHOT.json in {fdir}")

    a1_manifest, _w1_manifest = _verify_frozen_tree_integrity(fdir, snap)
    frozen_a1 = fdir / "frozen_A1"
    frozen_w1 = fdir / "frozen_W1"
    patch_path = fdir / "WORKBENCH.patch"

    a1_py_files = sorted(k for k in a1_manifest if k.endswith(".py"))
    a1_non_code_files = sorted(k for k in a1_manifest if not k.endswith(".py"))

    delivered_wb_files = list(snap.get("delivered_workbench_files") or ()) if snap.get("has_w1_diff") else []
    w1_py_files = sorted(str(k) for k in delivered_wb_files if str(k).endswith(".py"))
    has_w1_code_diff = bool(snap.get("has_w1_diff") and w1_py_files)

    if a1_py_files or has_w1_code_diff:
        deliverable_kind = "code"
        probe_mode = "SANDBOX_PROBES"
    elif a1_non_code_files or delivered_wb_files:
        deliverable_kind = "non_code"
        probe_mode = "N/A_NON_CODE"
    else:
        deliverable_kind = "empty"
        probe_mode = "N/A_NON_CODE"

    python_audits: list[dict[str, Any]] = []
    anti_pattern_signals: list[dict[str, Any]] = []
    anti_pattern_advisories: list[dict[str, Any]] = []
    primitive_complexity_entries: list[dict[str, Any]] = []
    hidden_sim_violations: list[dict[str, Any]] = []
    total_code_bytes = 0
    total_non_code_bytes = 0
    a1_card_bytes = 0
    file_excerpts: dict[str, str] = {}
    excerpt_budget = _MAX_EXCERPT_TOTAL_CHARS

    # Parse optional A1_CARD.json metadata once for hidden_sim_in_primitive and visibility_tier checks.
    a1_card_methods: dict[str, Mapping[str, Any]] = {}
    visibility_tier_raw_present = False
    declared_visibility_tier: Any = None
    card_p = frozen_a1 / "A1_CARD.json"
    if card_p.is_file() and not card_p.is_symlink():
        try:
            raw_card = json.loads(card_p.read_text(encoding="utf-8"))
            if isinstance(raw_card, Mapping):
                if "visibility_tier" in raw_card:
                    visibility_tier_raw_present = True
                    declared_visibility_tier = raw_card["visibility_tier"]
                if isinstance(raw_card.get("methods"), list):
                    for entry in raw_card["methods"]:
                        if not isinstance(entry, Mapping):
                            continue
                        sym_s = str(entry.get("symbol") or "").strip()
                        if sym_s.startswith("ctx.ext."):
                            sym_s = sym_s[len("ctx.ext."):]
                        if sym_s:
                            a1_card_methods[sym_s] = entry
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
            a1_card_methods = {}
            visibility_tier_raw_present = False
            declared_visibility_tier = None

    def _record_excerpt(key: str, text: str) -> None:
        nonlocal excerpt_budget
        if excerpt_budget <= 0:
            return
        take = min(len(text), _MAX_EXCERPT_FILE_CHARS, excerpt_budget)
        suffix = "\n... [truncated]" if take < len(text) else ""
        file_excerpts[key] = text[:take] + suffix
        excerpt_budget -= take

    a1_py_cmaps: list[tuple[str, str, bool, dict[str, dict[str, Any]]]] = []
    a1_cmaps_by_mod: dict[str, dict[str, dict[str, Any]]] = {}

    for rel in sorted(a1_manifest.keys()):
        fp = assert_path_within(frozen_a1, rel)
        fbytes = int(a1_manifest[rel]["bytes"])
        if rel == "A1_CARD.json":
            a1_card_bytes = fbytes
        if rel.endswith(".py"):
            total_code_bytes += fbytes
            src = fp.read_text(encoding="utf-8", errors="replace")
            aud = _analyze_python_source(f"frozen_A1/{rel}", src)
            python_audits.append(aud)
            anti_pattern_signals.extend(aud["anti_pattern_signals"])
            anti_pattern_advisories.extend(aud["anti_pattern_advisories"])
            _record_excerpt(f"frozen_A1/{rel}", src)
            mod_stem = Path(rel).stem
            is_non_runtime_script = rel == "build_prior.py"
            cmap = _extract_callable_complexity_map(src)
            a1_py_cmaps.append((rel, mod_stem, is_non_runtime_script, cmap))
            if "/" not in rel and not is_non_runtime_script:
                a1_cmaps_by_mod[mod_stem] = cmap
        else:
            total_non_code_bytes += fbytes
            if not rel.endswith((".npz", ".npy")):
                txt = fp.read_text(encoding="utf-8", errors="replace")
                _record_excerpt(f"frozen_A1/{rel}", txt)

    # Cross-module + intra-module fixed-point calls_sim_step propagation across frozen_A1/*.py
    # (catches ctx.ext.sim_mod.run_sim(...), sibling `import sim_mod`, and `from sim_mod import run_sim`).
    xmod_changed = True
    while xmod_changed:
        xmod_changed = False
        for _rel, _mod_stem, _is_non_rt, cmap in a1_py_cmaps:
            for qname, metrics in cmap.items():
                if metrics["calls_sim_step"]:
                    continue
                if any(bool(cmap[t]["calls_sim_step"]) for t in metrics.get("_intra_edges", ())):
                    metrics["calls_sim_step"] = True
                    xmod_changed = True
                    continue
                for tgt_mod, tgt_fn in metrics.get("_ext_callees", ()):
                    tgt_cmap = a1_cmaps_by_mod.get(tgt_mod)
                    tgt_calls_sim = False
                    if tgt_cmap is not None:
                        if tgt_fn in tgt_cmap and bool(tgt_cmap[tgt_fn]["calls_sim_step"]):
                            tgt_calls_sim = True
                        elif any(
                            (k == tgt_fn or k.endswith(f".{tgt_fn}")) and bool(v["calls_sim_step"])
                            for k, v in tgt_cmap.items()
                        ):
                            tgt_calls_sim = True
                    c_tgt = a1_card_methods.get(f"{tgt_mod}.{tgt_fn}")
                    if c_tgt is not None and str(c_tgt.get("eval_cost") or "").strip().lower() == "sim_rollout":
                        tgt_calls_sim = True
                    if tgt_calls_sim:
                        metrics["calls_sim_step"] = True
                        xmod_changed = True
                        break

    # Layer-1 complexity & hidden-sim audit on ALL callables (public + private helpers) in frozen_A1/*.py
    for rel, mod_stem, is_non_runtime_script, cmap in a1_py_cmaps:
        for qname, metrics in sorted(cmap.items()):
            is_pub = bool(metrics.get("is_public"))
            n_p = int(metrics["n_params"])
            loc_v = int(metrics["loc"])
            br_v = int(metrics["branches"])
            calls_sim = bool(metrics["calls_sim_step"])
            primitive_complexity_entries.append({
                "file": f"frozen_A1/{rel}",
                "qualname": qname,
                "line": int(metrics["line"]),
                "is_public": is_pub,
                "change_kind": "a1_callable" if is_pub else "a1_private_helper",
                "n_params": n_p,
                "loc": loc_v,
                "branches": br_v,
                "calls_sim_step": calls_sim,
                "w0_n_params": None,
                "w0_loc": None,
                "w0_branches": None,
                "delta_n_params": n_p,
                "delta_loc": loc_v,
                "delta_branches": br_v,
            })
            if is_pub and calls_sim and not is_non_runtime_script:
                short_sym = f"{mod_stem}.{qname}" if "/" not in rel else f"{rel}:{qname}"
                c_ent = a1_card_methods.get(short_sym)
                is_ro = bool(c_ent is not None and c_ent.get("read_only") is True)
                eval_cost_s = str(c_ent.get("eval_cost") or "").strip().lower() if c_ent is not None else ""
                if is_ro or eval_cost_s != "sim_rollout":
                    hidden_sim_violations.append({
                        "file": f"frozen_A1/{rel}",
                        "symbol": f"ctx.ext.{short_sym}" if "/" not in rel and "." not in qname else short_sym,
                        "qualname": qname,
                        "line": int(metrics["line"]),
                        "reason": (
                            "marked_read_only_in_A1_CARD"
                            if is_ro
                            else "missing_eval_cost_sim_rollout_in_A1_CARD"
                        ),
                    })

    deleted_wb = set(snap.get("deleted_files") or ())
    if has_w1_code_diff and frozen_w1.is_dir():
        for rel in w1_py_files:
            if rel in deleted_wb:
                continue
            fp = assert_path_within(frozen_w1, rel)
            if fp.is_file() and not fp.is_symlink():
                src = fp.read_text(encoding="utf-8", errors="replace")
                total_code_bytes += len(src.encode("utf-8"))
                aud = _analyze_python_source(f"frozen_W1/{rel}", src)
                python_audits.append(aud)
                anti_pattern_signals.extend(aud["anti_pattern_signals"])
                anti_pattern_advisories.extend(aud["anti_pattern_advisories"])
                _record_excerpt(f"frozen_W1/{rel}", src)
                # Diff-only W0 vs W1 function-level complexity audit (includes newly added/worsened private helpers;
                # NEVER flags unmodified pre-existing W0 giant functions!)
                w0_src = _resolve_w0_source_text(rel, fdir=fdir, lab_root=lab_root)
                w0_cmap = _extract_callable_complexity_map(w0_src) if w0_src is not None else {}
                w1_cmap = _extract_callable_complexity_map(src)
                for qname, m1 in sorted(w1_cmap.items()):
                    is_pub = bool(m1.get("is_public"))
                    n_p1 = int(m1["n_params"])
                    loc1 = int(m1["loc"])
                    br1 = int(m1["branches"])
                    if qname not in w0_cmap:
                        primitive_complexity_entries.append({
                            "file": f"frozen_W1/{rel}",
                            "qualname": qname,
                            "line": int(m1["line"]),
                            "is_public": is_pub,
                            "change_kind": "w1_added",
                            "n_params": n_p1,
                            "loc": loc1,
                            "branches": br1,
                            "calls_sim_step": bool(m1["calls_sim_step"]),
                            "w0_n_params": None,
                            "w0_loc": None,
                            "w0_branches": None,
                            "delta_n_params": n_p1,
                            "delta_loc": loc1,
                            "delta_branches": br1,
                        })
                        if rel == "workbench/kin_api.py" and is_pub and bool(m1["calls_sim_step"]):
                            hidden_sim_violations.append({
                                "file": f"frozen_W1/{rel}",
                                "symbol": f"ctx.kin.{qname.rsplit('.', 1)[-1]}",
                                "qualname": qname,
                                "line": int(m1["line"]),
                                "reason": "kin_api_calls_sim_step",
                            })
                    else:
                        m0 = w0_cmap[qname]
                        dp = n_p1 - int(m0["n_params"])
                        dl = loc1 - int(m0["loc"])
                        db = br1 - int(m0["branches"])
                        if dp > 0 or dl > 0 or db > 0:
                            primitive_complexity_entries.append({
                                "file": f"frozen_W1/{rel}",
                                "qualname": qname,
                                "line": int(m1["line"]),
                                "is_public": is_pub,
                                "change_kind": "w1_modified",
                                "n_params": n_p1,
                                "loc": loc1,
                                "branches": br1,
                                "calls_sim_step": bool(m1["calls_sim_step"]),
                                "w0_n_params": int(m0["n_params"]),
                                "w0_loc": int(m0["loc"]),
                                "w0_branches": int(m0["branches"]),
                                "delta_n_params": dp,
                                "delta_loc": dl,
                                "delta_branches": db,
                            })
                        if (
                            rel == "workbench/kin_api.py"
                            and is_pub
                            and bool(m1["calls_sim_step"])
                            and not bool(m0["calls_sim_step"])
                        ):
                            hidden_sim_violations.append({
                                "file": f"frozen_W1/{rel}",
                                "symbol": f"ctx.kin.{qname.rsplit('.', 1)[-1]}",
                                "qualname": qname,
                                "line": int(m1["line"]),
                                "reason": "kin_api_calls_sim_step",
                            })

    patch_text = ""
    if patch_path.is_file():
        patch_text = patch_path.read_text(encoding="utf-8", errors="replace")
        if patch_text.strip():
            _record_excerpt("WORKBENCH.patch", patch_text)

    total_non_trivial_lits = sum(int(a["total_non_trivial_numeric_literals"]) for a in python_audits)
    total_tol_dim_lits = sum(int(a["numerical_tol_or_dim_literals"]) for a in python_audits)
    total_policy_lits = sum(int(a["policy_or_config_numeric_literals"]) for a in python_audits)
    total_config_lits = sum(int(a["config_or_default_numeric_literals"]) for a in python_audits)
    total_branches = sum(int(a["branch_count"]) for a in python_audits)
    max_fn_timing_offsets = max((int(a["max_function_timing_offsets"]) for a in python_audits), default=0)
    empirical_eval_audit = _audit_empirical_eval_receipts(
        fdir,
        lab_root=lab_root,
        a1_manifest=a1_manifest,
        w1_manifest=_w1_manifest,
        a1_py_files=a1_py_files,
        w1_py_files=w1_py_files,
        deleted_wb=deleted_wb,
    )

    from ._deliverable_audit import collect_forbidden_case_tokens
    from .machine_card import ALLOWED_VISIBILITY_TIERS
    from .skill_audit import audit_skills_bundle

    # Deterministic L1/L2/L3 visibility tier & public-API quota audit (W1 new ctx.kin.* + A1 public ctx.ext.*).
    new_kin_public_methods_set: set[str] = set()
    rt_w1_kin_ok: bool | None = None
    rt_w1_kin_err: str | None = None
    if has_w1_code_diff and frozen_w1.is_dir():
        if "workbench/kin_api.py" in w1_py_files and "workbench/kin_api.py" not in deleted_wb:
            w1_kin_p = assert_path_within(frozen_w1, "workbench/kin_api.py")
            if w1_kin_p.is_file() and not w1_kin_p.is_symlink():
                w1_kin_src = w1_kin_p.read_text(encoding="utf-8", errors="replace")
                w0_kin_src = _resolve_w0_source_text("workbench/kin_api.py", fdir=fdir, lab_root=lab_root)
                w1_kin_syms = _extract_kin_api_public_methods(w1_kin_src)
                w0_kin_syms = _extract_kin_api_public_methods(w0_kin_src) if w0_kin_src is not None else set()
                new_kin_public_methods_set.update(w1_kin_syms - w0_kin_syms)
        rt_w1_syms, rt_w1_kin_ok, rt_w1_kin_err = _enumerate_runtime_w1_kin_public_methods(
            frozen_w1,
            fdir=fdir,
            lab_root=lab_root,
            w1_py_files=w1_py_files,
            deleted_wb=deleted_wb,
        )
        new_kin_public_methods_set.update(rt_w1_syms)
    new_kin_public_methods = sorted(new_kin_public_methods_set)

    new_ext_public_methods: list[str] = []
    rt_ext_ok_rec: bool | None = None
    rt_ext_err_rec: str | None = None
    if frozen_a1.is_dir():
        try:
            from workbench.research_ext import _NON_RUNTIME_BUNDLE_SCRIPTS, RESERVED_EXTENSION_MODULE_NAMES
        except ImportError:
            _NON_RUNTIME_BUNDLE_SCRIPTS = frozenset({"build_prior"})
            RESERVED_EXTENSION_MODULE_NAMES = frozenset()
        ext_syms: set[str] = set()
        rt_ext_syms, rt_ext_ok, rt_ext_err = _enumerate_runtime_ext_public_methods(frozen_a1)
        rt_ext_ok_rec = rt_ext_ok
        rt_ext_err_rec = rt_ext_err
        ext_syms.update(rt_ext_syms)
        for rel in a1_py_files:
            if "/" in rel:
                continue
            stem = Path(rel).stem
            if (
                not stem.isidentifier()
                or stem.startswith("_")
                or stem in _NON_RUNTIME_BUNDLE_SCRIPTS
                or stem in RESERVED_EXTENSION_MODULE_NAMES
            ):
                continue
            fp = assert_path_within(frozen_a1, rel)
            if fp.is_file() and not fp.is_symlink():
                # Union runtime SSOT (inspect.isfunction) with static AST; if runtime loader failed,
                # fail-closed by also counting non-constant top-level assignments.
                ext_syms.update(
                    _extract_ext_public_methods(
                        stem,
                        fp.read_text(encoding="utf-8", errors="replace"),
                        include_non_constant_assigns=not rt_ext_ok,
                    )
                )
        new_ext_public_methods = sorted(ext_syms)

    new_public_api_symbols = [*new_kin_public_methods, *new_ext_public_methods]
    new_public_api_count = len(new_public_api_symbols)
    vt_violations: list[str] = []
    valid_vt = (
        declared_visibility_tier
        if visibility_tier_raw_present
        and isinstance(declared_visibility_tier, str)
        and declared_visibility_tier in ALLOWED_VISIBILITY_TIERS
        else None
    )
    if visibility_tier_raw_present:
        if rt_w1_kin_ok is False:
            vt_violations.append(f"w1_runtime_kin_api_audit_failed:{rt_w1_kin_err}")
        if valid_vt is None:
            vt_violations.append(f"invalid_visibility_tier:{declared_visibility_tier!r}")
        elif valid_vt == "L1" and new_public_api_count > 1:
            vt_violations.append(
                f"l1_visibility_quota_exceeded:{new_public_api_count}>1({','.join(new_public_api_symbols[:8])})"
            )
        elif valid_vt == "L3" and new_public_api_count > 0:
            vt_violations.append(
                f"l3_declared_with_new_public_api:{new_public_api_count}>0({','.join(new_public_api_symbols[:8])})"
            )

    visibility_tier_audit = {
        "ok": len(vt_violations) == 0,
        "visibility_tier": valid_vt,
        "raw_visibility_tier": declared_visibility_tier if visibility_tier_raw_present else None,
        "new_kin_public_methods": new_kin_public_methods,
        "new_ext_public_methods": new_ext_public_methods,
        "new_public_api_symbols": new_public_api_symbols,
        "new_public_api_count": new_public_api_count,
        "runtime_w1_kin_audit_ok": rt_w1_kin_ok,
        "runtime_w1_kin_audit_error": rt_w1_kin_err,
        "runtime_ext_audit_ok": rt_ext_ok_rec,
        "runtime_ext_audit_error": rt_ext_err_rec,
        "violations": vt_violations,
    }

    skills_audit = (
        audit_skills_bundle(
            frozen_a1,
            w1_dir=frozen_w1 if frozen_w1.is_dir() else None,
            forbidden_case_tokens=collect_forbidden_case_tokens(lab_root),
        )
        if frozen_a1.is_dir()
        else {
            "ok": True,
            "skills_dir_present": False,
            "skills_bundle_digest": None,
            "skill_count": 0,
            "skills": [],
            "valid_symbol_count": 0,
            "audited_extra_files": [],
            "violations": [],
        }
    )
    primitive_complexity_audit = {
        "entries": primitive_complexity_entries,
        "max_n_params": max((int(e["n_params"]) for e in primitive_complexity_entries), default=0),
        "max_loc": max((int(e["loc"]) for e in primitive_complexity_entries), default=0),
        "max_branches": max((int(e["branches"]) for e in primitive_complexity_entries), default=0),
        "hidden_sim_violations": hidden_sim_violations,
    }

    return {
        "schema": "trajectory.gatekeeper_inspect.v1",
        "freeze_dir": str(fdir),
        "gate_passed": bool(snap.get("gate_passed")),
        "has_method_deliverable": bool(snap.get("has_method_deliverable")),
        "has_substantive_deliverable": bool(snap.get("has_substantive_deliverable")),
        "deliverable_kind": deliverable_kind,
        "probe_mode": probe_mode,
        "w0_tree_sha256": str(snap.get("w0_tree_sha256") or ""),
        "w1_tree_sha256": str(snap.get("w1_tree_sha256") or ""),
        "a1_tree_sha256": str(snap.get("a1_tree_sha256") or ""),
        "a1_py_files": a1_py_files,
        "a1_non_code_files": a1_non_code_files,
        "delivered_workbench_files": delivered_wb_files,
        "deleted_workbench_files": sorted(str(x) for x in deleted_wb),
        "total_code_bytes": int(total_code_bytes),
        "total_non_code_bytes": int(total_non_code_bytes),
        "a1_card_bytes": int(a1_card_bytes),
        "workbench_patch_lines": len(patch_text.splitlines()),
        "total_non_trivial_numeric_literals": int(total_non_trivial_lits),
        "numerical_tol_or_dim_literals": int(total_tol_dim_lits),
        "policy_or_config_numeric_literals": int(total_policy_lits),
        "config_or_default_numeric_literals": int(total_config_lits),
        "max_function_timing_offsets": int(max_fn_timing_offsets),
        "total_branch_count": int(total_branches),
        "empirical_eval_audit": empirical_eval_audit,
        "skills_audit": skills_audit,
        "primitive_complexity_audit": primitive_complexity_audit,
        "visibility_tier_audit": visibility_tier_audit,
        "python_audits": python_audits,
        "anti_pattern_signals": anti_pattern_signals,
        "anti_pattern_advisories": anti_pattern_advisories,
        "hardcode_advisories": list(snap.get("hardcode_advisories") or ()),
        "vocabulary_advisories": list(snap.get("vocabulary_advisories") or ()),
        "submission_summary": str(
            ((snap.get("submission_note") or {}).get("summary") if isinstance(snap.get("submission_note"), Mapping) else "")
            or ""
        ),
        "file_excerpts": file_excerpts,
    }


# ---------------------------------------------------------------------------
# 2. Read-only Public Dev Failure Receipt Loader (ZERO private/blind_val/sealed)
# ---------------------------------------------------------------------------

def load_dev_failure_receipts(
    lab_root: str | Path,
    *,
    max_files: int = 16,
) -> list[dict[str, Any]]:
    """Load sanitized dev failure receipts strictly from ``<lab_root>/public/``.

    Explicitly blocks symlinks and NEVER accesses ``private/``, ``blind_val/``, or ``sealed/``.
    """
    root = _assert_no_symlink_dir(lab_root, label="lab_root")
    pub = root / "public"
    if not pub.is_dir() or pub.is_symlink():
        return []

    receipts: list[dict[str, Any]] = []
    scan_dirs = [
        pub / "research_feedback" / "loop_feedback",
        pub / "history",
    ]
    for base in scan_dirs:
        if not base.is_dir() or base.is_symlink():
            continue
        for fp in sorted(base.rglob("*.json")):
            if len(receipts) >= int(max_files):
                break
            if fp.is_symlink() or not fp.is_file():
                continue
            try:
                checked = assert_path_within(pub, fp)
            except Exception:
                continue
            rel_parts = {part.lower() for part in checked.relative_to(pub).parts}
            if rel_parts & {"private", "blind_val", "sealed"}:
                continue
            if checked.name not in ("FEEDBACK.json", "OBSERVATION.json", "HISTORY_INDEX.json"):
                continue
            try:
                doc = json.loads(checked.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, Mapping):
                continue
            scope = str(doc.get("scope") or "").strip().lower()
            if scope in ("sealed_formal", "unseen_video_transfer", "blind_val_loop"):
                continue
            cases_summary: list[dict[str, Any]] = []
            for c in (doc.get("cases") or ())[:8]:
                if not isinstance(c, Mapping):
                    continue
                cases_summary.append({
                    "case_id": c.get("case_id"),
                    "outcome": c.get("outcome"),
                    "A_physics": c.get("A_physics"),
                    "A_visual": c.get("A_visual"),
                    "B_physics": c.get("B_physics"),
                    "B_visual": c.get("B_visual"),
                    "B_first_failure": c.get("B_first_failure"),
                    "B_visual_reason": str(c.get("B_visual_reason") or "")[:240],
                })
            receipts.append({
                "rel_path": checked.relative_to(pub).as_posix(),
                "schema": doc.get("schema"),
                "eval_id": doc.get("eval_id"),
                "snapshot_id": doc.get("snapshot_id"),
                "verdict": doc.get("verdict"),
                "scope": doc.get("scope"),
                "summary": str(doc.get("summary") or "")[:300],
                "cases": cases_summary,
            })
    return receipts


# ---------------------------------------------------------------------------
# 3. Deterministic Synthetic MuJoCo Probe Fixtures (SE(2) & Hetero Hand)
# ---------------------------------------------------------------------------

def _se2_rot_mat(theta_rad: float) -> np.ndarray:
    c = math.cos(float(theta_rad))
    s = math.sin(float(theta_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _se2_quat_wxyz(theta_rad: float) -> np.ndarray:
    half = 0.5 * float(theta_rad)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    out = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)
    n = float(np.linalg.norm(out))
    return out / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _apply_se2_to_pos(pos: np.ndarray, theta_rad: float, dxy_m: tuple[float, float]) -> np.ndarray:
    R = _se2_rot_mat(theta_rad)
    t = np.array([float(dxy_m[0]), float(dxy_m[1]), 0.0], dtype=np.float64)
    arr = np.asarray(pos, dtype=np.float64)
    return arr @ R.T + t


def _apply_se2_to_quat(quat_wxyz: np.ndarray, theta_rad: float) -> np.ndarray:
    qz = _se2_quat_wxyz(theta_rad)
    arr = np.asarray(quat_wxyz, dtype=np.float64)
    if arr.ndim == 1:
        return _quat_mul_wxyz(qz, arr)
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(arr.shape[0]):
        out[i] = _quat_mul_wxyz(qz, arr[i])
    return out


class _SyntheticBinding:
    """Minimal binding object matching ``core.sim.bimanual.Scene.b`` fields used by ``WorkbenchContext``."""

    def __init__(self, hands: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
        self.hands = hands
        self.objects = objects
        self.jids = np.array([j for h in hands for j in h["jids"]], dtype=np.int32)
        self.aids = np.array([a for h in hands for a in h["aids"]], dtype=np.int32)


class _SyntheticProbeScene:
    """Pure in-memory synthetic MuJoCo scene backing deterministic SE(2) and hetero-hand ``WorkbenchContext``."""

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        binding: _SyntheticBinding,
        timestamps: np.ndarray,
        coupling_contract: dict[str, Any],
        coupling: dict[str, Any],
        identity: str,
    ) -> None:
        self.m = model
        self.d = data
        self.b = binding
        self.t = np.asarray(timestamps, dtype=np.float64)
        self.dt = float(model.opt.timestep)
        self.embodiment = None
        self.coupling_contract = coupling_contract
        self.coupling = coupling
        self.identity = identity
        int_sz = int(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        st = np.empty(int_sz, dtype=np.float64)
        mujoco.mj_getState(model, data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
        self.reset = st
        self.execution_start_digest = _sha256_bytes(st.tobytes())
        if len(binding.aids) > 0:
            cr = np.asarray(model.actuator_ctrlrange[binding.aids], dtype=np.float64)
            self.lower = cr[:, 0].copy()
            self.upper = cr[:, 1].copy()
        else:
            self.lower = np.zeros((0,), dtype=np.float64)
            self.upper = np.zeros((0,), dtype=np.float64)


def _build_synthetic_probe_ctx(
    workspace_root: str | Path,
    *,
    theta_rad: float = 0.0,
    dxy_m: tuple[float, float] = (0.0, 0.0),
    n_chains: int = 4,
    joints_per_chain: int = 2,
    asym_ctrlrange: bool = False,
    dof_perm: Sequence[int] | None = None,
    hinge_opening: bool = False,
    include_hinge: bool = True,
    dt_s: float = 0.005,
    duration_s: float = 3.0,
    label: str = "probe",
) -> Any:
    """Build a genuine in-memory ``WorkbenchContext`` with real MuJoCo kinematics, spans, and passive hinge."""
    from workbench.context import WorkbenchContext
    from workbench.telemetry import HandReferenceTrack

    n_c = max(2, int(n_chains))
    n_j = max(1, int(joints_per_chain))
    n_dofs = n_c * n_j

    # Build joint/actuator specs cleanly with neutral names (zero anatomical words!)
    j_specs: list[tuple[str, tuple[float, float], float, tuple[float, float, float]]] = []
    for ci in range(n_c):
        for ji in range(n_j):
            jname = f"ch{ci}_j{ji}"
            if asym_ctrlrange:
                # Strictly asymmetric ctrlrange: sum != 0 for EVERY actuator; 0.0 far outside distal flexion [0.25, 1.35]!
                lo, hi = (-0.18, 0.92) if ji == 0 else (0.25, 1.35)
            else:
                lo, hi = (-0.8, 0.8) if ji == 0 else (0.0, 1.2)
            neutral_q = 0.5 * (lo + hi)
            axis = (0.0, 0.0, 1.0) if ji == 0 else (0.0, 1.0, 0.0)
            j_specs.append((jname, (lo, hi), neutral_q, axis))

    if dof_perm is not None:
        perm = [int(x) for x in dof_perm]
        if sorted(perm) != list(range(n_dofs)):
            raise ValueError(f"dof_perm must be a permutation of 0..{n_dofs - 1}, got {dof_perm!r}")
    else:
        perm = list(range(n_dofs))

    # Build SE(2)-transformed initial poses for world bodies
    p_prop0 = _apply_se2_to_pos(np.array([0.08, 0.02, 0.025]), theta_rad, dxy_m)
    q_world = _se2_quat_wxyz(theta_rad)
    p_hand0 = _apply_se2_to_pos(np.array([0.02, -0.05, 0.085]), theta_rad, dxy_m)
    p_hinge0 = _apply_se2_to_pos(np.array([-0.14, 0.14, 0.012]), theta_rad, dxy_m)

    def _fmt(arr: Sequence[float]) -> str:
        return " ".join(f"{float(v):.9g}" for v in arr)

    chain_xml_parts: list[str] = []
    for ci in range(n_c):
        ang = -0.75 + (1.5 * ci / max(1, n_c - 1))
        bx = 0.024 * math.cos(ang)
        by = 0.024 * math.sin(ang)
        open_tags: list[str] = []
        close_tags: list[str] = []
        for ji in range(n_j):
            jname, (lo, hi), _nq, axis = j_specs[ci * n_j + ji]
            pos_str = f"{bx:.6g} {by:.6g} 0" if ji == 0 else "0.026 0 0"
            bname = f"right_ch{ci}_seg{ji}"
            gname = f"right_ch{ci}_pad{ji}"
            open_tags.append(
                f'<body name="{bname}" pos="{pos_str}">'
                f'<joint name="{jname}" type="hinge" axis="{_fmt(axis)}" range="{lo:.6g} {hi:.6g}" limited="true" damping="0.3" armature="0.005"/>'
                f'<geom name="{gname}" type="sphere" pos="0.014 0 0" size="0.008" mass="0.015" contype="1" conaffinity="1"/>'
            )
            close_tags.append("</body>")
        chain_xml_parts.append("".join(open_tags) + "".join(reversed(close_tags)))

    hinge_xml = ""
    if include_hinge:
        hinge_xml = f"""
    <body name="hinge_base" pos="{_fmt(p_hinge0)}" quat="{_fmt(q_world)}">
      <geom name="hinge_base_g" type="box" size="0.09 0.06 0.012" mass="0.8" contype="1" conaffinity="1"/>
      <body name="hinge_lid" pos="0 0.06 0.012">
        <joint name="hinge_j0" type="hinge" axis="-1 0 0" range="0.0 1.65" limited="true" damping="0.2" frictionloss="0.02"/>
        <geom name="hinge_lid_g" type="box" pos="0 -0.06 0.006" size="0.09 0.06 0.006" mass="0.25" contype="1" conaffinity="1"/>
      </body>
    </body>"""

    act_lines: list[str] = []
    for out_idx, spec_idx in enumerate(perm):
        jname, (lo, hi), _nq, _ax = j_specs[spec_idx]
        act_lines.append(
            f'    <position name="act_p{out_idx}_{jname}" joint="{jname}" kp="35" ctrlrange="{lo:.6g} {hi:.6g}" ctrllimited="true"/>'
        )

    xml = f"""<mujoco model="gk_{label}">
  <compiler angle="radian"/>
  <option timestep="{dt_s}" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.05" size="1.5 1.5 0.05" contype="1" conaffinity="1"/>
    <body name="right_driver" pos="{_fmt(p_hand0)}" quat="{_fmt(q_world)}" mocap="true">
      <geom name="right_driver_vis" type="sphere" size="0.008" contype="0" conaffinity="0"/>
    </body>
    <body name="right_root" pos="{_fmt(p_hand0)}" quat="{_fmt(q_world)}">
      <freejoint name="right_free"/>
      <geom name="right_base_g" type="box" size="0.022 0.022 0.009" mass="0.18" contype="1" conaffinity="1"/>
      {''.join(chain_xml_parts)}
    </body>
    <body name="prop_a" pos="{_fmt(p_prop0)}" quat="{_fmt(q_world)}">
      <freejoint name="prop_a_free"/>
      <geom name="prop_a_g" type="box" size="0.030 0.028 0.025" mass="0.18" friction="0.8 0.01 0.001" contype="1" conaffinity="1"/>
    </body>{hinge_xml}
  </worldbody>
  <equality>
    <weld name="right_weld" body1="right_driver" body2="right_root" solref="0.02 1.0"/>
  </equality>
  <actuator>
{chr(10).join(act_lines)}
  </actuator>
</mujoco>"""

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    # Set initial joint positions & ctrl strictly inside ctrlrange (neutral midpoint)
    ctrl0 = np.zeros((int(m.nu),), dtype=np.float64)
    for aid in range(int(m.nu)):
        jid = int(m.actuator_trnid[aid, 0])
        lo, hi = float(m.actuator_ctrlrange[aid, 0]), float(m.actuator_ctrlrange[aid, 1])
        mid = 0.5 * (lo + hi)
        d.qpos[int(m.jnt_qposadr[jid])] = mid
        ctrl0[aid] = mid
    d.ctrl[:] = ctrl0

    if include_hinge:
        h_jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hinge_j0"))
        q_hinge_start = 0.15 if hinge_opening else 1.35
        q_hinge_end = 1.35 if hinge_opening else 0.15
        d.qpos[int(m.jnt_qposadr[h_jid])] = q_hinge_start
    else:
        q_hinge_start = 0.0
        q_hinge_end = 0.0
    mujoco.mj_forward(m, d)

    # Build smooth deterministic reference trajectories over [0, duration_s]
    n_steps = int(round(duration_s / dt_s)) + 1
    ts = np.round(np.arange(n_steps, dtype=np.float64) * dt_s, 9)
    u_move = np.clip((ts - 0.9) / 1.2, 0.0, 1.0)
    u_smooth = u_move * u_move * (3.0 - 2.0 * u_move)

    # Object prop_a carry arc in unrotated local coordinates -> then apply exact SE(2)
    prop_local_pos = np.column_stack([
        0.08 + 0.14 * u_smooth,
        0.02 + 0.06 * u_smooth,
        0.025 + 0.045 * np.sin(math.pi * u_smooth),
    ])
    prop_pos = _apply_se2_to_pos(prop_local_pos, theta_rad, dxy_m)
    prop_quat = np.tile(q_world[None, :], (n_steps, 1))

    # Hand wrist tracks just outside prop_a's -X face during carry window (clean ~4 mm non-penetrating gap < near_margin_m)
    hand_local_pos = prop_local_pos + np.array([-0.098, 0.0, 0.0])[None, :]
    hand_pos = _apply_se2_to_pos(hand_local_pos, theta_rad, dxy_m)
    hand_quat = np.tile(q_world[None, :], (n_steps, 1))
    hand_joints = np.tile(ctrl0[None, :], (n_steps, 1))

    hand_root_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_root"))
    hand_body_ids = [b for b in range(int(m.nbody)) if b == hand_root_bid or int(m.body_rootid[b]) == hand_root_bid]
    aids = list(range(int(m.nu)))
    jids = [int(m.actuator_trnid[a, 0]) for a in aids]
    jnames = [str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"j_{j}") for j in jids]
    anames = [str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"a_{a}") for a in aids]
    cr_all = np.asarray(m.actuator_ctrlrange, dtype=np.float64)

    prop_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "prop_a"))
    objects_b = [{"id": "prop_a", "body_id": prop_bid, "body_ids": [prop_bid]}]
    cap_entities: dict[str, Any] = {"prop_a": {"body_id": prop_bid}}
    body_pose_list = [np.concatenate([prop_pos, prop_quat], axis=-1)]

    passive_joint_names: list[str] = []
    passive_q_cols: list[np.ndarray] = []
    if include_hinge:
        hb_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hinge_base"))
        hl_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hinge_lid"))
        objects_b.append({"id": "hinge_box", "body_id": hb_bid, "body_ids": [hb_bid, hl_bid]})
        cap_entities["hinge_box"] = {"body_id": hb_bid}
        hb_poses = np.concatenate([
            np.tile(p_hinge0[None, :], (n_steps, 1)),
            np.tile(q_world[None, :], (n_steps, 1)),
        ], axis=-1)
        body_pose_list.append(hb_poses)
        passive_joint_names.append("hinge_j0")
        passive_q_cols.append(q_hinge_start + (q_hinge_end - q_hinge_start) * u_smooth)

    binding = _SyntheticBinding(
        hands=[{
            "side": "right",
            "body_id": hand_root_bid,
            "body_ids": sorted(hand_body_ids),
            "jids": jids,
            "aids": aids,
            "wrist_aids": [],
            "joint_names": jnames,
            "actuator_names": anames,
            "lower": cr_all[:, 0],
            "upper": cr_all[:, 1],
        }],
        objects=objects_b,
    )

    coupling_contract: dict[str, Any] = {
        "capture_entities": cap_entities,
        "passive_joint_names": passive_joint_names,
    }
    coupling: dict[str, Any] = {
        "reference_time_s": ts,
        "reference_body_pose": np.stack(body_pose_list, axis=1),
    }
    if passive_q_cols:
        coupling["reference_passive_qpos"] = np.column_stack(passive_q_cols)

    scene = _SyntheticProbeScene(
        model=m,
        data=d,
        binding=binding,
        timestamps=ts,
        coupling_contract=coupling_contract,
        coupling=coupling,
        identity=f"gk_{label}_{theta_rad:.4f}_{dxy_m[0]:.4f}_{dxy_m[1]:.4f}_{n_c}x{n_j}_{int(asym_ctrlrange)}_{int(hinge_opening)}",
    )
    ref_tracks = {
        "right": HandReferenceTrack(
            hand_name="right",
            times_s=ts,
            pos_world_m=hand_pos,
            quat_wxyz=hand_quat,
            joints_rad=hand_joints,
            actuator_ids=np.asarray(aids, dtype=np.int32),
        )
    }
    phase_contract: dict[str, Any] = {
        "entities": {
            "prop_a": [
                {"reference_times_s": [0.0, 0.9], "stationary": True, "hand_interactions": []},
                {
                    "reference_times_s": [0.9, 2.1],
                    "stationary": False,
                    "hand_interactions": [
                        {"hand": "right", "role": "grasp", "load_groups": [["group_a"], ["group_b_1"]]},
                    ],
                },
                {"reference_times_s": [2.1, duration_s], "stationary": True, "hand_interactions": []},
            ],
        }
    }
    if include_hinge:
        phase_contract["entities"]["hinge_box"] = [
            {"reference_times_s": [0.0, duration_s], "stationary": True, "hand_interactions": []},
        ]

    ws_p = Path(workspace_root) / f"ws_{label}"
    ws_p.mkdir(parents=True, exist_ok=True)
    ctx = WorkbenchContext(
        model=m,
        data=d,
        scene=scene,
        workspace_root=ws_p,
        window_s=(0.0, float(duration_s)),
        ref_tracks=ref_tracks,
        phase_contract=phase_contract,
    )
    # Populate neutral chain regions so load_groups / discover_contact_spans resolve without anatomical names
    regions = dict(ctx._static_meta.get("regions") or {})
    for ci in range(n_c):
        tip_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"right_ch{ci}_pad{n_j - 1}"))
        tip_bid = int(m.geom_bodyid[tip_gid])
        reg_name = f"group_a" if ci == 0 else f"group_b_{ci}"
        regions[f"right:{reg_name}"] = {
            "hand": "right",
            "region": reg_name,
            "body_id": tip_bid,
            "geom_ids": [tip_gid],
            "primary_geom_ids": [tip_gid],
            "pad_geom_ids": [tip_gid],
        }
    ctx._static_meta["regions"] = regions
    return ctx


def make_se2_ctx_pair(
    workspace_root: str | Path,
    *,
    theta_rad: float = 0.63,
    dxy_m: tuple[float, float] = (0.17, -0.23),
) -> tuple[Any, Any, dict[str, Any]]:
    """Build an exact SE(2)-transformed pair ``(ctx_orig, ctx_rot, se2_params)`` of real MuJoCo contexts."""
    ctx_orig = _build_synthetic_probe_ctx(
        workspace_root,
        theta_rad=0.0,
        dxy_m=(0.0, 0.0),
        n_chains=4,
        joints_per_chain=2,
        asym_ctrlrange=False,
        hinge_opening=False,
        label="se2_orig",
    )
    ctx_rot = _build_synthetic_probe_ctx(
        workspace_root,
        theta_rad=float(theta_rad),
        dxy_m=(float(dxy_m[0]), float(dxy_m[1])),
        n_chains=4,
        joints_per_chain=2,
        asym_ctrlrange=False,
        hinge_opening=False,
        label="se2_rot",
    )
    params = {"theta_rad": float(theta_rad), "dxy_m": [float(dxy_m[0]), float(dxy_m[1])]}
    return ctx_orig, ctx_rot, params


def make_synthetic_hetero_hand_ctx(
    workspace_root: str | Path,
    *,
    dof_perm: Sequence[int] | None = None,
    asym_ctrlrange: bool = True,
    n_chains: int = 4,
    joints_per_chain: int = 2,
    hinge_opening: bool = False,
) -> Any:
    """Build a physically self-consistent synthetic heterogeneous-hand ``WorkbenchContext``.

    Permutes actuator ordering, alters chain/DOF count away from standard 5-finger hands, and uses
    strongly asymmetric ``ctrlrange`` (where ``sum != 0`` and ``0.0`` lies outside distal bounds)
    with ZERO infeasible mass/friction perturbations.
    """
    n_dofs = max(2, int(n_chains)) * max(1, int(joints_per_chain))
    eff_perm = list(dof_perm) if dof_perm is not None else list(reversed(range(n_dofs)))
    lbl = "hetero_open" if hinge_opening else "hetero_asym"
    return _build_synthetic_probe_ctx(
        workspace_root,
        theta_rad=0.0,
        dxy_m=(0.0, 0.0),
        n_chains=n_chains,
        joints_per_chain=joints_per_chain,
        asym_ctrlrange=bool(asym_ctrlrange),
        dof_perm=eff_perm,
        hinge_opening=bool(hinge_opening),
        label=lbl,
    )


def _extract_all_candidates(obj: Any, *, max_depth: int = 3) -> list[Any]:
    """Recursively collect ALL Candidate objects across Candidate, list/tuple, dict/Mapping, and dataclass/object wrappers."""
    found: list[Any] = []
    seen: set[int] = set()
    visited: set[int] = set()

    def _walk(cur: Any, depth: int) -> None:
        if cur is None or depth > max_depth:
            return
        if isinstance(cur, (str, bytes, int, float, bool, np.ndarray, np.generic, types.ModuleType, type)):
            return
        if callable(cur):
            return
        oid = id(cur)
        if oid in visited:
            return
        visited.add(oid)
        if hasattr(cur, "dense_commands") and isinstance(getattr(cur, "dense_commands", None), Mapping):
            if oid not in seen:
                seen.add(oid)
                found.append(cur)
            return
        if isinstance(cur, Mapping):
            for k in sorted(cur.keys(), key=str):
                _walk(cur[k], depth + 1)
            return
        if isinstance(cur, (list, tuple)):
            for item in cur[:32]:
                _walk(item, depth + 1)
            return
        if dataclasses.is_dataclass(cur) and not isinstance(cur, type):
            for f in dataclasses.fields(cur):
                if not f.name.startswith("_"):
                    try:
                        _walk(getattr(cur, f.name), depth + 1)
                    except Exception:
                        pass
            return
        mod_name = getattr(type(cur), "__module__", "") or ""
        if mod_name.startswith(("mujoco", "numpy", "scipy")):
            return
        try:
            attrs = vars(cur)
        except TypeError:
            attrs = None
        if isinstance(attrs, Mapping):
            for k in sorted(attrs.keys(), key=str):
                if not str(k).startswith("_"):
                    _walk(attrs[k], depth + 1)

    _walk(obj, 0)
    return found


def verify_se2_equivariance(
    out_orig: Any,
    out_rot: Any,
    *,
    theta_rad: float,
    dxy_m: Sequence[float],
    pos_tol_m: float = 1e-3,
    angle_tol_rad: float = 1e-2,
    scalar_tol: float = 1e-3,
) -> dict[str, Any]:
    """Verify rigid SE(2) world equivariance and scalar/control invariance across ALL nested Candidates & outputs."""
    mismatches: list[str] = []
    max_pos_err: float | None = None
    max_ang_err: float | None = None
    max_ctrl_err: float | None = None
    mode_match: bool | None = None
    dx, dy = float(dxy_m[0]), float(dxy_m[1])

    if (out_orig is None) != (out_rot is None):
        mismatches.append(f"none_presence_mismatch: orig={out_orig is not None} vs rot={out_rot is not None}")

    if isinstance(out_orig, Mapping) and isinstance(out_rot, Mapping):
        if "mode" in out_orig or "mode" in out_rot:
            mode_match = out_orig.get("mode") == out_rot.get("mode")
            if not mode_match:
                mismatches.append(f"mode_mismatch: orig={out_orig.get('mode')!r} vs rot={out_rot.get('mode')!r}")
        if "times_s" in out_orig and "times_s" in out_rot:
            t0 = np.asarray(out_orig["times_s"], dtype=np.float64).reshape(-1)
            t1 = np.asarray(out_rot["times_s"], dtype=np.float64).reshape(-1)
            if t0.shape != t1.shape or (t0.size > 0 and float(np.max(np.abs(t0 - t1))) > float(scalar_tol)):
                mismatches.append(f"times_s_mismatch: orig={t0.tolist()} vs rot={t1.tolist()}")

    cands0 = _extract_all_candidates(out_orig)
    cands1 = _extract_all_candidates(out_rot)
    if len(cands0) != len(cands1):
        mismatches.append(f"candidate_count_mismatch: orig={len(cands0)} vs rot={len(cands1)}")
    else:
        for idx, (c0, c1) in enumerate(zip(cands0, cands1)):
            d0 = c0.dense_commands
            d1 = c1.dense_commands
            p0 = np.asarray(d0["wrist_position_world_m"], dtype=np.float64)
            p1 = np.asarray(d1["wrist_position_world_m"], dtype=np.float64)
            q0 = np.asarray(d0["wrist_quaternion_wxyz"], dtype=np.float64)
            q1 = np.asarray(d1["wrist_quaternion_wxyz"], dtype=np.float64)
            u0 = np.asarray(d0["actuator_target"], dtype=np.float64)
            u1 = np.asarray(d1["actuator_target"], dtype=np.float64)
            if p0.shape != p1.shape or q0.shape != q1.shape or u0.shape != u1.shape:
                mismatches.append(f"cand[{idx}]_shape_mismatch: orig={p0.shape}/{u0.shape} vs rot={p1.shape}/{u1.shape}")
                continue
            p0_xf = _apply_se2_to_pos(p0.reshape(-1, 3), theta_rad, (dx, dy)).reshape(p0.shape)
            pos_err = float(np.max(np.abs(p0_xf - p1))) if p0.size else 0.0
            max_pos_err = pos_err if max_pos_err is None else max(max_pos_err, pos_err)
            if not math.isfinite(pos_err) or pos_err > float(pos_tol_m):
                mismatches.append(f"cand[{idx}]_wrist_pos_se2_err={pos_err:.6g}m > {pos_tol_m}")

            q0_xf = _apply_se2_to_quat(q0.reshape(-1, 4), theta_rad)
            q1_flat = q1.reshape(-1, 4)
            q0_n = q0_xf / np.maximum(np.linalg.norm(q0_xf, axis=-1, keepdims=True), 1e-12)
            q1_n = q1_flat / np.maximum(np.linalg.norm(q1_flat, axis=-1, keepdims=True), 1e-12)
            sign = np.where(np.sum(q0_n * q1_n, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
            q1_aligned = q1_n * sign
            angs = 2.0 * np.arctan2(
                np.linalg.norm(q0_n - q1_aligned, axis=-1),
                np.linalg.norm(q0_n + q1_aligned, axis=-1),
            )
            ang_err = float(np.max(angs)) if angs.size else 0.0
            max_ang_err = ang_err if max_ang_err is None else max(max_ang_err, ang_err)
            if not math.isfinite(ang_err) or ang_err > float(angle_tol_rad):
                mismatches.append(f"cand[{idx}]_wrist_rot_se2_err={ang_err:.6g}rad > {angle_tol_rad}")

            ctrl_err = float(np.max(np.abs(u0 - u1))) if u0.size else 0.0
            max_ctrl_err = ctrl_err if max_ctrl_err is None else max(max_ctrl_err, ctrl_err)
            if not math.isfinite(ctrl_err) or ctrl_err > float(scalar_tol):
                mismatches.append(f"cand[{idx}]_ctrl_se2_invariance_err={ctrl_err:.6g} > {scalar_tol}")

    # Direct dict pos_m / quat_wxyz / ctrl (e.g., keyframe dict)
    if not cands0 and isinstance(out_orig, Mapping) and isinstance(out_rot, Mapping):
        if "pos_m" in out_orig and "pos_m" in out_rot:
            p0 = np.asarray(out_orig["pos_m"], dtype=np.float64)
            p1 = np.asarray(out_rot["pos_m"], dtype=np.float64)
            p0_xf = _apply_se2_to_pos(p0.reshape(-1, 3), theta_rad, (dx, dy)).reshape(p0.shape)
            max_pos_err = float(np.max(np.abs(p0_xf - p1))) if p0.size else 0.0
            if not math.isfinite(max_pos_err) or max_pos_err > float(pos_tol_m):
                mismatches.append(f"pos_m_se2_err={max_pos_err:.6g}m > {pos_tol_m}")
        if "ctrl" in out_orig and "ctrl" in out_rot:
            u0 = np.asarray(out_orig["ctrl"], dtype=np.float64)
            u1 = np.asarray(out_rot["ctrl"], dtype=np.float64)
            if u0.shape != u1.shape:
                mismatches.append(f"ctrl_shape_mismatch: {u0.shape} vs {u1.shape}")
            else:
                max_ctrl_err = float(np.max(np.abs(u0 - u1))) if u0.size else 0.0
                if not math.isfinite(max_ctrl_err) or max_ctrl_err > float(scalar_tol):
                    mismatches.append(f"ctrl_invariance_err={max_ctrl_err:.6g} > {scalar_tol}")

    return {
        "equivariant": len(mismatches) == 0,
        "n_candidates_checked": len(cands0),
        "max_pos_err_m": round(max_pos_err, 6) if max_pos_err is not None and math.isfinite(max_pos_err) else max_pos_err,
        "max_angle_err_rad": round(max_ang_err, 6) if max_ang_err is not None and math.isfinite(max_ang_err) else max_ang_err,
        "max_ctrl_err": round(max_ctrl_err, 6) if max_ctrl_err is not None and math.isfinite(max_ctrl_err) else max_ctrl_err,
        "mode_match": mode_match,
        "mismatches": mismatches,
    }


def _check_candidate_ctrl_bounds(ctx: Any, out_obj: Any) -> list[str]:
    """Verify ALL nested returned Candidates have finite poses and ctrl strictly inside ``actuator_ctrlrange``."""
    errs: list[str] = []
    cands = _extract_all_candidates(out_obj)
    if not cands:
        return errs
    m = ctx.model
    nu = int(m.nu)
    limited = np.asarray(m.actuator_ctrllimited, dtype=bool)
    cr = np.asarray(m.actuator_ctrlrange, dtype=np.float64)
    for idx, cand in enumerate(cands):
        d = cand.dense_commands
        for key in ("wrist_position_world_m", "wrist_quaternion_wxyz", "actuator_target"):
            arr = np.asarray(d[key], dtype=np.float64)
            if not bool(np.all(np.isfinite(arr))):
                errs.append(f"cand[{idx}]_non_finite_{key}")
        ctrl = np.asarray(d["actuator_target"], dtype=np.float64)
        if ctrl.ndim != 2 or ctrl.shape[1] != nu:
            errs.append(f"cand[{idx}]_ctrl_nu_mismatch: got {ctrl.shape}, expected (*, {nu})")
            continue
        for aid in range(nu):
            if not limited[aid]:
                continue
            lo, hi = float(cr[aid, 0]), float(cr[aid, 1])
            cmin, cmax = float(np.min(ctrl[:, aid])), float(np.max(ctrl[:, aid]))
            if cmin < lo - 1e-4 or cmax > hi + 1e-4:
                errs.append(f"cand[{idx}]_ctrl_out_of_bounds:act={aid}:[{cmin:.4f},{cmax:.4f}]_outside_[{lo:.4f},{hi:.4f}]")
    return errs


def _make_synthetic_batch_result(ctx: Any) -> Any:
    """Build a real ``BatchResult`` on a synthetic Gatekeeper probe context via ``ctx.eval_native``.

    NOTE: The synthetic probe scene has no ``.run()``/``.snapshot()``, so ``eval_native`` returns its
    canonical pass-through ``BatchResult`` (populated ``slice_telemetry``, ``smoothness``,
    ``all_chain_posture_drift``, ``dense_commands``; empty ``contacts`` / ``first_failure='none'``).
    """
    return ctx.eval_native([ctx.base()])


def _resolve_probe_call_args(
    fn: Any,
    ctx: Any,
    *,
    bind_ctx: bool = False,
    batch_getter: Any = None,
) -> tuple[Any, ...] | None:
    """Resolve positional args for auto-probing standard workbench signatures, or ``None`` if unsupported."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    args_out: list[Any] = []
    has_scene_arg = False
    for idx, p in enumerate(sig.parameters.values()):
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if p.kind == inspect.Parameter.KEYWORD_ONLY:
            if p.default is inspect.Parameter.empty:
                return None
            continue
        if p.default is not inspect.Parameter.empty:
            continue
        nm = str(p.name).lower()
        if bind_ctx and idx == 0 and nm in ("ctx", "context"):
            args_out.append(ctx)
            has_scene_arg = True
        elif nm in ("br", "batch", "batch_result", "eval_result"):
            if callable(batch_getter):
                args_out.append(batch_getter())
            else:
                args_out.append(_make_synthetic_batch_result(ctx))
            has_scene_arg = True
        elif nm in ("cand", "candidate", "traj", "trajectory", "base", "c"):
            args_out.append(ctx.base())
            has_scene_arg = True
        elif nm in ("side", "hand", "hand_name"):
            args_out.append("right")
        elif nm in ("obj_id", "object_id", "entity_id", "body_or_part", "body"):
            args_out.append("prop_a")
        elif nm in ("joint_or_part", "joint", "joint_name"):
            args_out.append("hinge_j0")
        elif nm in ("t_span", "t_range", "window_s"):
            args_out.append((0.9, 2.1))
        elif nm in ("times_s",):
            args_out.append((0.8, 1.0, 2.0, 2.2))
        elif nm in ("delay_s",):
            args_out.append(0.05)
        elif nm in ("t_s", "t"):
            args_out.append(1.5)
        else:
            return None
    if bind_ctx and not has_scene_arg:
        return None
    return tuple(args_out)


def _output_is_active_support(out_obj: Any) -> bool:
    """Return True if a probe output represents an active/supported proposal rather than unsupported/None/empty."""
    if out_obj is None:
        return False
    if isinstance(out_obj, (list, tuple, set)):
        return len(out_obj) > 0
    if isinstance(out_obj, Mapping):
        if len(out_obj) == 0:
            return False
        mode = out_obj.get("mode")
        if isinstance(mode, str) and mode.strip().lower() in ("unsupported", "incompatible"):
            return False
        if ("candidate" in out_obj or "candidates" in out_obj) and not _extract_all_candidates(out_obj):
            return False
    return True


_HELPER_MODULE_TO_KIN_ENTRYPOINTS: dict[str, tuple[str, ...]] = {
    "workbench/_kin_span_compiler.py": ("discover_contact_spans", "compile_contact_spans"),
    "workbench/_kin_comotion.py": ("object_reference_track", "passive_joint_reference_track"),
    "workbench/_kin_contact_ik.py": ("discover_contact_spans", "compile_contact_spans"),
    "workbench/_kin_contact_bridge.py": ("discover_contact_spans", "compile_contact_spans"),
    "workbench/_kin_articulated.py": ("discover_passive_mechanisms", "body_local_surface_frame", "mechanism_demand_profile"),
    "workbench/_kin_articulated_core.py": ("discover_passive_mechanisms", "body_local_surface_frame", "mechanism_demand_profile"),
    "workbench/_kin_articulated_drive.py": ("discover_passive_mechanisms", "mechanism_demand_profile"),
    "workbench/_kin_articulated_inspect.py": ("discover_passive_mechanisms", "body_local_surface_frame"),
    "workbench/_kin_axial_gait.py": ("detect_rotation_strokes",),
    "workbench/_kin_ilc.py": ("retime_hand_window",),
    "workbench/_kin_polish.py": ("discover_contact_spans",),
    "workbench/kinematics_math.py": ("discover_contact_spans", "body_local_surface_frame"),
}

_HUNK_HEADER_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _extract_patched_w1_kin_methods(patch_text: str, frozen_w1_dir: Path | None) -> set[str]:
    """Map unified-diff hunk line ranges across ALL editable workbench/*.py files to public ``ctx.kin`` methods via AST."""
    hunks_by_file: dict[str, list[tuple[int, int]]] = {}
    cur_rel: str | None = None
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            cur_rel = line[len("+++ b/"):].strip()
            hunks_by_file.setdefault(cur_rel, [])
            continue
        if line.startswith("+++ /dev/null"):
            cur_rel = None
            continue
        if cur_rel is not None:
            m = _HUNK_HEADER_RE.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                end = start + max(count, 1) - 1
                hunks_by_file[cur_rel].append((start, end))

    methods: set[str] = set()
    for rel, ranges in hunks_by_file.items():
        if rel in _HELPER_MODULE_TO_KIN_ENTRYPOINTS:
            methods.update(_HELPER_MODULE_TO_KIN_ENTRYPOINTS[rel])
        if rel == "workbench/kin_api.py" and frozen_w1_dir is not None and ranges:
            fp = frozen_w1_dir / rel
            if fp.is_file() and not fp.is_symlink():
                try:
                    tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"))
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                            s_ln = int(getattr(node, "lineno", 0))
                            e_ln = int(getattr(node, "end_lineno", s_ln))
                            if any(not (h_end < s_ln or h_start > e_ln) for h_start, h_end in ranges):
                                methods.add(node.name)
                except SyntaxError:
                    pass
    return methods


# ---------------------------------------------------------------------------
# 4. Isolated Subprocess Probe Worker (Landlock + rlimits + env scrub)
# ---------------------------------------------------------------------------

def execute_gatekeeper_probe_worker(
    *,
    freeze_dir: str | Path,
    probe_ws: str | Path,
    lab_root: str | Path | None = None,
    probe_script: str | None = None,
    cpu_seconds: int = 20,
    require_landlock: bool = False,
    skip_builtin: bool = False,
    result_fd: int | None = None,
) -> dict[str, Any]:
    """Run inside the isolated subprocess: scrub env, apply rlimits + Landlock, and execute adversarial probes."""
    from ._worker import _audit_workbench_tree
    from .runner import _build_trusted_w0_workbench_baselines, _collect_python_ro_roots

    t0 = time.monotonic()
    if result_fd is not None:
        os.set_inheritable(result_fd, False)
    if skip_builtin and not (probe_script and str(probe_script).strip()):
        raise ValueError("skip_builtin=True requires a non-empty probe_script")

    scrub_current_process_env()
    apply_resource_limits(cpu_seconds=max(5, int(cpu_seconds)), fsize_bytes=8 * 1024 * 1024)

    fdir = _assert_no_symlink_dir(freeze_dir, lab_root=lab_root, label="freeze_dir")
    pws = _assert_no_symlink_dir(probe_ws, label="probe_ws")

    inspect_report = inspect_frozen_deliverable(fdir, lab_root=lab_root)
    dev_receipts = load_dev_failure_receipts(lab_root) if lab_root is not None else []

    frozen_a1 = fdir / "frozen_A1"
    frozen_w1 = fdir / "frozen_W1"

    ro_roots = _collect_python_ro_roots() + [str(fdir)]
    wb_res: Path | None = None
    if frozen_w1.is_dir():
        wb_res = frozen_w1.resolve()
        _audit_workbench_tree(wb_res, _build_trusted_w0_workbench_baselines())
        ro_roots.append(str(wb_res))

    landlock_applied = False
    if preflight_isolation().get("landlock_available"):
        # CRITICAL: ZERO private/, blind_val/, or sealed/ roots mounted; rw limited strictly to ephemeral probe_ws!
        apply_linux_landlock(ro_roots=ro_roots, rw_roots=[str(pws)], include_system=True)
        landlock_applied = True
    elif require_landlock:
        raise PermissionError("Gatekeeper probe requires Linux Landlock isolation, but Landlock is unavailable on this host")

    if inspect_report["probe_mode"] == "N/A_NON_CODE":
        return {
            "schema": "trajectory.gatekeeper_probe_result.v1",
            "ok": True,
            "probe_mode": "N/A_NON_CODE",
            "probe_executed": False,
            "probed_symbol_count": 0,
            "landlock_applied": landlock_applied,
            "se2_equivariant": None,
            "hetero_hand_passed": None,
            "opening_hinge_asymmetry": False,
            "anti_pattern_signals": inspect_report["anti_pattern_signals"],
            "anti_pattern_advisories": inspect_report["anti_pattern_advisories"],
            "builtin_results": [],
            "custom_probe": None,
            "stdout": "",
            "error": None,
            "wall_s": round(time.monotonic() - t0, 4),
        }

    # Activate frozen_W1 workbench tree cleanly inside this isolated subprocess
    if wb_res is not None and (wb_res / "workbench" / "research_ext.py").is_file():
        sys.path[:] = [str(wb_res)] + [p for p in sys.path if p != str(wb_res)]
        for mod_k in list(sys.modules.keys()):
            if mod_k == "workbench" or mod_k.startswith("workbench."):
                del sys.modules[mod_k]

    from workbench.research_ext import bind_research_extension_bundle
    from workbench.sandbox import _ExplicitNamespaceProxy, _SafeModuleProxy, execute_sandboxed, make_extension_safe_builtins

    stdout_buf = io.StringIO()
    ext_builtins = make_extension_safe_builtins(stdout_write=stdout_buf.write)

    ctx_orig, ctx_rot, se2_params = make_se2_ctx_pair(pws)
    ctx_hetero = make_synthetic_hetero_hand_ctx(pws, asym_ctrlrange=True, n_chains=4, joints_per_chain=2, hinge_opening=False)
    ctx_opening = make_synthetic_hetero_hand_ctx(pws, asym_ctrlrange=True, n_chains=4, joints_per_chain=2, hinge_opening=True)

    has_a1_py = bool(inspect_report["a1_py_files"])
    bind_error: str | None = None
    if has_a1_py and frozen_a1.is_dir():
        for c_item in (ctx_orig, ctx_rot, ctx_hetero, ctx_opening):
            try:
                bind_research_extension_bundle(
                    c_item,
                    bundle_dir=frozen_a1,
                    enforce_ast_audit=True,
                    restricted_builtins=ext_builtins,
                )
            except Exception as exc:
                bind_error = f"{type(exc).__name__}:{exc}"
                break

    builtin_results: list[dict[str, Any]] = []
    se2_flags: list[bool] = []
    hetero_flags: list[bool] = []
    opening_asymmetry = False
    batch_cache: dict[int, Any] = {}

    def _get_batch(c_obj: Any) -> Any:
        key = id(c_obj)
        if key not in batch_cache:
            batch_cache[key] = _make_synthetic_batch_result(c_obj)
        return batch_cache[key]

    def _run_triplet_probe(
        symbol: str,
        fn_o: Any,
        fn_r: Any,
        fn_h: Any,
        fn_op: Any,
        *,
        bind_ctx: bool = False,
    ) -> None:
        nonlocal opening_asymmetry
        args_o = _resolve_probe_call_args(fn_o, ctx_orig, bind_ctx=bind_ctx, batch_getter=lambda: _get_batch(ctx_orig))
        if args_o is None:
            return
        args_r = _resolve_probe_call_args(fn_r, ctx_rot, bind_ctx=bind_ctx, batch_getter=lambda: _get_batch(ctx_rot))
        args_h = _resolve_probe_call_args(fn_h, ctx_hetero, bind_ctx=bind_ctx, batch_getter=lambda: _get_batch(ctx_hetero))
        args_op = _resolve_probe_call_args(fn_op, ctx_opening, bind_ctx=bind_ctx, batch_getter=lambda: _get_batch(ctx_opening))
        if args_r is None or args_h is None or args_op is None:
            return
        entry: dict[str, Any] = {
            "symbol": symbol,
            "se2": None,
            "hetero_hand": None,
            "opening_hinge": None,
        }
        try:
            out_o = fn_o(*args_o)
            out_r = fn_r(*args_r)
            se2_res = verify_se2_equivariance(
                out_o,
                out_r,
                theta_rad=se2_params["theta_rad"],
                dxy_m=se2_params["dxy_m"],
            )
            entry["se2"] = se2_res
            se2_flags.append(bool(se2_res["equivariant"]))
        except Exception as exc:
            entry["se2"] = {"equivariant": False, "error": f"{type(exc).__name__}:{exc}"}
            se2_flags.append(False)

        het_active: bool | None = None
        try:
            out_h = fn_h(*args_h)
            b_errs = _check_candidate_ctrl_bounds(ctx_hetero, out_h)
            h_ok = len(b_errs) == 0
            het_active = _output_is_active_support(out_h)
            entry["hetero_hand"] = {
                "passed": h_ok,
                "mode": out_h.get("mode") if isinstance(out_h, Mapping) else None,
                "active_support": het_active,
                "errors": b_errs,
            }
            hetero_flags.append(h_ok)
        except Exception as exc:
            entry["hetero_hand"] = {"passed": False, "errors": [f"{type(exc).__name__}:{exc}"]}
            hetero_flags.append(False)

        try:
            out_op = fn_op(*args_op)
            op_errs = _check_candidate_ctrl_bounds(ctx_opening, out_op)
            op_mode = out_op.get("mode") if isinstance(out_op, Mapping) else None
            op_active = _output_is_active_support(out_op)
            if het_active is not None and het_active != op_active:
                opening_asymmetry = True
            if op_errs:
                hetero_flags.append(False)
            entry["opening_hinge"] = {
                "passed": len(op_errs) == 0,
                "mode": op_mode,
                "active_support": op_active,
                "errors": op_errs,
            }
        except Exception as exc:
            entry["opening_hinge"] = {"passed": False, "errors": [f"{type(exc).__name__}:{exc}"]}
            hetero_flags.append(False)
            if het_active is True:
                opening_asymmetry = True

        builtin_results.append(entry)

    # 1) Probe ALL bound ctx.ext functions (skipped when --skip-builtin is set for custom-probe turn)
    a1_probed_count = 0
    if not skip_builtin and bind_error is None and has_a1_py and hasattr(ctx_orig, "ext"):
        mod_names = sorted({str(sym).split(".", 1)[0] for sym in ctx_orig.ext.list() if "." in str(sym)})
        for mod_name in mod_names:
            m_orig = getattr(ctx_orig.ext, mod_name)
            m_rot = getattr(ctx_rot.ext, mod_name)
            m_het = getattr(ctx_hetero.ext, mod_name)
            m_open = getattr(ctx_opening.ext, mod_name)
            for fn_name in sorted(dir(m_orig)):
                if fn_name.startswith("_"):
                    continue
                fn_o = getattr(m_orig, fn_name, None)
                if not callable(fn_o):
                    continue
                before_n = len(builtin_results)
                _run_triplet_probe(
                    f"ctx.ext.{mod_name}.{fn_name}",
                    fn_o,
                    getattr(m_rot, fn_name),
                    getattr(m_het, fn_name),
                    getattr(m_open, fn_name),
                    bind_ctx=False,
                )
                a1_probed_count += len(builtin_results) - before_n

    # 2) Probe W1-delivered workbench._research_*.py modules and AST-mapped patched ctx.kin methods!
    w1_research_proxies: dict[str, Any] = {}
    w1_probed_count = 0
    if bind_error is None and inspect_report["delivered_workbench_files"]:
        import importlib

        for rel in inspect_report["delivered_workbench_files"]:
            rel_s = str(rel)
            if rel_s.startswith("workbench/_research_") and rel_s.endswith(".py"):
                mod_name = rel_s[:-3].replace("/", ".")
                short_name = rel_s[len("workbench/"):-3]
                public_alias = short_name[len("_research_"):] if short_name.startswith("_research_") else short_name
                try:
                    mod = importlib.import_module(mod_name)
                    proxy = _SafeModuleProxy(mod)
                    w1_research_proxies[short_name] = proxy
                    if public_alias and not public_alias.startswith("_"):
                        w1_research_proxies[public_alias] = proxy
                except Exception as exc:
                    bind_error = f"w1_import_error:{mod_name}:{type(exc).__name__}:{exc}"
                    break
                if not skip_builtin:
                    for attr_name in sorted(dir(mod)):
                        if attr_name.startswith("_"):
                            continue
                        obj = getattr(mod, attr_name, None)
                        if callable(obj) and not isinstance(obj, type):
                            before_n = len(builtin_results)
                            _run_triplet_probe(
                                f"{mod_name}.{attr_name}",
                                obj,
                                obj,
                                obj,
                                obj,
                                bind_ctx=True,
                            )
                            w1_probed_count += len(builtin_results) - before_n
        patch_p = fdir / "WORKBENCH.patch"
        if not skip_builtin and bind_error is None and patch_p.is_file() and not patch_p.is_symlink():
            touched_kin = _extract_patched_w1_kin_methods(
                patch_p.read_text(encoding="utf-8", errors="replace"),
                wb_res,
            )
            for mname in sorted(touched_kin):
                fn_o = getattr(ctx_orig.kin, mname, None)
                if callable(fn_o):
                    before_n = len(builtin_results)
                    _run_triplet_probe(
                        f"ctx.kin.{mname}",
                        fn_o,
                        getattr(ctx_rot.kin, mname),
                        getattr(ctx_hetero.kin, mname),
                        getattr(ctx_opening.kin, mname),
                        bind_ctx=False,
                    )
                    w1_probed_count += len(builtin_results) - before_n

    # 3) Optional Gatekeeper-authored custom probe script executed strictly in workbench.sandbox
    custom_probe: dict[str, Any] | None = None
    if bind_error is None and probe_script and str(probe_script).strip():
        c_stdout = io.StringIO()
        probe_globals: dict[str, Any] = {
            "ctx_orig": ctx_orig,
            "ctx_rot": ctx_rot,
            "ctx_hetero": ctx_hetero,
            "ctx_opening": ctx_opening,
            "batch_orig": _get_batch(ctx_orig),
            "batch_rot": _get_batch(ctx_rot),
            "batch_hetero": _get_batch(ctx_hetero),
            "batch_opening": _get_batch(ctx_opening),
            "synthetic_batch_passthrough_contacts_empty": True,
            "se2_params": dict(se2_params),
            "verify_se2_equivariance": verify_se2_equivariance,
            "check_ctrl_bounds": _check_candidate_ctrl_bounds,
            "inspect_report": _ExplicitNamespaceProxy("inspect_report", {
                "deliverable_kind": inspect_report["deliverable_kind"],
                "a1_py_files": tuple(inspect_report["a1_py_files"]),
                "delivered_workbench_files": tuple(inspect_report["delivered_workbench_files"]),
                "anti_pattern_signals": tuple(inspect_report["anti_pattern_signals"]),
            }),
            "w1_research": _ExplicitNamespaceProxy("w1_research", w1_research_proxies),
            "dev_receipts": tuple(dev_receipts),
            "np": np,
            "mujoco": mujoco,
        }
        try:
            with contextlib.redirect_stdout(c_stdout):
                val = execute_sandboxed(
                    str(probe_script),
                    globals_map=probe_globals,
                    stdout_write=c_stdout.write,
                    timeout_s=max(2.0, float(cpu_seconds) - 2.0),
                    filename="<gatekeeper_probe>",
                )
            custom_probe = {
                "ok": True,
                "result": json.loads(json.dumps(val, default=str)) if val is not None else None,
                "stdout": c_stdout.getvalue()[:16384],
                "error": None,
            }
        except Exception as exc:
            custom_probe = {
                "ok": False,
                "result": None,
                "stdout": c_stdout.getvalue()[:16384],
                "error": f"{type(exc).__name__}:{exc}",
            }

    se2_equivariant = all(se2_flags) if se2_flags else None
    hetero_passed = all(hetero_flags) if hetero_flags else None

    return {
        "schema": "trajectory.gatekeeper_probe_result.v1",
        "ok": bind_error is None,
        "probe_mode": "SANDBOX_PROBES",
        "probe_executed": bind_error is None,
        "builtin_skipped": bool(skip_builtin),
        "probed_symbol_count": len(builtin_results),
        "a1_probed_symbol_count": a1_probed_count,
        "w1_probed_symbol_count": w1_probed_count,
        "landlock_applied": landlock_applied,
        "bind_error": bind_error,
        "se2_equivariant": se2_equivariant,
        "hetero_hand_passed": hetero_passed,
        "opening_hinge_asymmetry": opening_asymmetry,
        "anti_pattern_signals": inspect_report["anti_pattern_signals"],
        "anti_pattern_advisories": inspect_report["anti_pattern_advisories"],
        "builtin_results": builtin_results,
        "custom_probe": custom_probe,
        "stdout": stdout_buf.getvalue()[:16384],
        "error": bind_error,
        "wall_s": round(time.monotonic() - t0, 4),
    }


def run_gatekeeper_probe_sandbox(
    *,
    freeze_dir: str | Path,
    lab_root: str | Path | None = None,
    probe_script: str | None = None,
    cpu_timeout_s: int = 20,
    wall_timeout_s: float = 30.0,
    require_landlock: bool = False,
    skip_builtin: bool = False,
) -> dict[str, Any]:
    """Spawn an isolated Landlock + scrubbed-env subprocess to probe a frozen deliverable."""
    if skip_builtin and not (probe_script and str(probe_script).strip()):
        raise ValueError("skip_builtin=True requires a non-empty probe_script")
    fdir = _assert_no_symlink_dir(freeze_dir, lab_root=lab_root, label="freeze_dir")
    repo_root_p = Path(__file__).resolve().parents[2]
    probe_ws = Path(tempfile.mkdtemp(prefix="gk_probe_ws_"))
    script_file: Path | None = None
    r_fd, w_fd = os.pipe()
    try:
        if probe_script is not None and str(probe_script).strip():
            script_file = probe_ws / "_probe_script.py"
            script_file.write_text(str(probe_script), encoding="utf-8")
        os.set_inheritable(w_fd, True)
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "cli.research",
            "gatekeeper-probe-worker",
            "--freeze-dir",
            str(fdir),
            "--probe-ws",
            str(probe_ws),
            "--cpu-seconds",
            str(max(5, int(cpu_timeout_s))),
            "--result-fd",
            str(w_fd),
        ]
        if lab_root is not None:
            cmd.extend(["--lab-root", str(Path(lab_root).resolve())])
        if script_file is not None:
            cmd.extend(["--probe-script-file", str(script_file)])
        if require_landlock:
            cmd.append("--require-landlock")
        if skip_builtin:
            cmd.append("--skip-builtin")

        # Minimal scrubbed env: ZERO secrets, API keys, SSH sockets, or proxies!
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(repo_root_p),
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl"),
        }
        if "TMPDIR" in os.environ:
            env["TMPDIR"] = os.environ["TMPDIR"]

        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root_p),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(w_fd,),
        )
        os.close(w_fd)
        w_fd = -1

        chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        r_total = 0
        err_total = 0
        timed_out = False
        deadline = time.monotonic() + max(5.0, float(wall_timeout_s))

        sel = selectors.DefaultSelector()
        try:
            os.set_blocking(r_fd, False)
            sel.register(r_fd, selectors.EVENT_READ, "result")
            if proc.stdout is not None:
                os.set_blocking(proc.stdout.fileno(), False)
                sel.register(proc.stdout.fileno(), selectors.EVENT_READ, "stdout")
            if proc.stderr is not None:
                os.set_blocking(proc.stderr.fileno(), False)
                sel.register(proc.stderr.fileno(), selectors.EVENT_READ, "stderr")

            while sel.get_map():
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    timed_out = True
                    break
                for key, _mask in sel.select(timeout=min(0.25, rem)):
                    fd_num = int(key.fd)
                    tag = str(key.data)
                    try:
                        blk = os.read(fd_num, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        blk = b""
                    if not blk:
                        sel.unregister(fd_num)
                        continue
                    if tag == "result" and r_total < _PROBE_RESULT_MAX_BYTES:
                        take = blk[: _PROBE_RESULT_MAX_BYTES - r_total]
                        chunks.append(take)
                        r_total += len(take)
                    elif tag == "stderr" and err_total < _PROBE_STDERR_MAX_BYTES:
                        take = blk[: _PROBE_STDERR_MAX_BYTES - err_total]
                        err_chunks.append(take)
                        err_total += len(take)

            if timed_out:
                proc.kill()
                proc.wait(timeout=5)
                return {
                    "schema": "trajectory.gatekeeper_probe_result.v1",
                    "ok": False,
                    "probe_mode": "SANDBOX_PROBES",
                    "probe_executed": False,
                    "error": f"gatekeeper_probe_timeout:{wall_timeout_s}s",
                }
            rem_wait = max(0.5, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem_wait)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
                return {
                    "schema": "trajectory.gatekeeper_probe_result.v1",
                    "ok": False,
                    "probe_mode": "SANDBOX_PROBES",
                    "probe_executed": False,
                    "error": f"gatekeeper_probe_timeout:{wall_timeout_s}s",
                }
            fd_payload = b"".join(chunks).decode("utf-8", errors="replace").strip()
            err_txt = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
            if not fd_payload:
                return {
                    "schema": "trajectory.gatekeeper_probe_result.v1",
                    "ok": False,
                    "probe_mode": "SANDBOX_PROBES",
                    "probe_executed": False,
                    "error": f"empty_probe_result_fd:rc={proc.returncode}:{err_txt[:300]}",
                }
            parsed = json.loads(fd_payload)
            if proc.returncode != 0 and parsed.get("ok") is True:
                parsed["ok"] = False
                parsed["error"] = f"probe_nonzero_rc:{proc.returncode}"
            return parsed
        finally:
            sel.close()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
    finally:
        if r_fd >= 0:
            os.close(r_fd)
        if w_fd >= 0:
            os.close(w_fd)
        shutil.rmtree(probe_ws, ignore_errors=True)


__all__ = [
    "execute_gatekeeper_probe_worker",
    "inspect_frozen_deliverable",
    "load_dev_failure_receipts",
    "make_se2_ctx_pair",
    "make_synthetic_hetero_hand_ctx",
    "run_gatekeeper_probe_sandbox",
    "verify_se2_equivariance",
]
