"""Editable W0 worktree provisioning, deterministic freezing, and automated 5-red-line gates."""
from __future__ import annotations

import ast
from collections import Counter
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Mapping

from harness.verifier import _FORBIDDEN_BLIND_FINGER_COUNT_RE, _FORBIDDEN_BLIND_WORDS_RE
from workbench.sandbox import (
    _FORBIDDEN_ATTR_CALLS,
    _FORBIDDEN_MODULE_ATTRS,
    ALLOWED_EXTENSION_WORKBENCH_IMPORTS as _SANDBOX_ALLOWED_EXT_WB_IMPORTS,
    ALLOWED_IMPORTS as _SANDBOX_ALLOWED_IMPORTS,
    ALLOWED_WORKBENCH_SUBMODULE_NAMES as _SANDBOX_ALLOWED_WB_SUBMODS,
    FORBIDDEN_DUNDERS,
    FORBIDDEN_FRAME_ATTRS,
    FORBIDDEN_FROM_IMPORT_NAMES,
    FORBIDDEN_IO_ATTRS,
    SAFE_INTROSPECTION_DUNDERS,
    is_allowed_scientific_submodule,
)

from .isolation import assert_path_within

# Editable workbench whitelist (kinematics + pure read-only analysis modules + arbitrary _research_*.py).
# Mixed-duty/metering/judge files (context.py, candidate.py, native_eval.py, sandbox.py, telemetry.py, renderer.py) stay read-only.
ALLOWED_WORKBENCH_FILES: frozenset[str] = frozenset({
    "workbench/_kin_comotion.py",
    "workbench/_kin_contact_ik.py",
    "workbench/_kin_contact_bridge.py",
    "workbench/_kin_span_compiler.py",
    "workbench/_kin_articulated.py",
    "workbench/_kin_articulated_core.py",
    "workbench/_kin_articulated_drive.py",
    "workbench/_kin_articulated_inspect.py",
    "workbench/_kin_axial_gait.py",
    "workbench/_kin_polish.py",
    "workbench/_kin_posture_free.py",
    "workbench/_kin_surface_seed.py",
    "workbench/_kin_ilc.py",
    "workbench/kin_api.py",
    "workbench/kinematics_math.py",
    "workbench/_stability_diag.py",
    "workbench/_meta_cards.py",
    "workbench/contact_diff.py",
})
ALLOWED_NEW_WORKBENCH_PREFIX = "workbench/_research_"
# Explicit whitelist of same-package relative imports allowed inside editable workbench/*.py modules (SSOT from workbench.sandbox).
_ALLOWED_WB_REL_MODULES: frozenset[str] = frozenset({""} | set(_SANDBOX_ALLOWED_WB_SUBMODS))
_BLOCKED_WB_REL_SYMBOLS: frozenset[str] = frozenset({
    "native_eval",
    "sandbox",
    "context",
    "renderer",
    "workspace",
    "telemetry",
    "timing",
    "prefix_state_cache",
    "eval_native_batch",
})
# Strict default-deny allowlist of vetted pure-kinematics internal workbench helpers permitted
# inside editable `workbench/*.py` modules (replaces blanket blocking of benign helpers like
# `Candidate._command_times` / `_copy_mutable_dense` while keeping `random._os`, `ctx._scene`,
# `ctx._resolve_data_for_ref`, and all other private attributes 100% default-denied).
_ALLOWED_WORKBENCH_PRIVATE_HELPERS: frozenset[str] = frozenset({
    "_command_times",
    "_copy_mutable_dense",
    "_default_hand_names",
    "_load_observed_rollout_states",
    "_resolve_mocap_slot",
    "_window_ramp_weights",
    "_as_iterable",
    "_first_nonempty",
})
# Strict import whitelist for audited workbench & desk Python modules (bare 'workbench' and 'types' excluded; SSOT from workbench.sandbox).
ALLOWED_RESEARCH_IMPORTS: frozenset[str] = frozenset(
    set(_SANDBOX_ALLOWED_IMPORTS)
    | {"__future__"}
    | set(_SANDBOX_ALLOWED_EXT_WB_IMPORTS)
)
_INPLACE_MUTATION_METHODS: frozenset[str] = frozenset({
    "fill",
    "put",
    "itemset",
    "setfield",
    "resize",
    "sort",
    "partition",
    "byteswap",
})
# Strictly read-only MuJoCo query functions permitted to receive ctx.data (or an alias).
# Every other mujoco.mj_* function (mj_resetData*, mj_setState, mj_forward, ...) mutates its
# MjData argument in-place and is flagged when passed ctx.data directly.
_READONLY_MUJOCO_DATA_FUNCS: frozenset[str] = frozenset({
    "mj_stateSize",
    "mj_getState",
    "mj_contactForce",
    "mj_geomDistance",
    "mj_jac",
    "mj_jacBody",
    "mj_jacBodyCom",
    "mj_jacGeom",
    "mj_jacSite",
    "mj_jacSubtreeCom",
    "mj_jacPointAxis",
    "mj_name2id",
    "mj_id2name",
    "mj_version",
})
_INPLACE_NUMPY_FUNCS: frozenset[str] = frozenset({
    "copyto",
    "place",
    "put",
    "putmask",
    "put_along_axis",
    "fill_diagonal",
})
FORBIDDEN_RESEARCH_SYMBOLS: frozenset[str] = frozenset({
    "mj_step",
    "mj_step1",
    "mj_step2",
    "eval_native",
    "eval_native_batch",
    "_eval_native",
    "_eval_native_impl",
    "_worker_eval_fn",
    "_scene_factory",
    "_scene",
    "apply_compiled",
    "evaluate_native_scene",
    "native_pool_branch",
    "forecast",
    "rollout",
    "_rollout",
    "get_type_hints",
    "ForwardRef",
    "evaluate_forward_ref",
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
    "system",
    "popen",
})
# Tiered desk script policy (V2 §5.2 item 6): private/delivered desk/*.py scripts may call metered
# ctx.eval_native(...) and private MjData mj_step(...) (under worker CPU/wall rlimits), while still
# blocking OS/exec/dunder escapes and unmetered internal stepping (_scene.run / _worker_eval_fn).
FORBIDDEN_DESK_SYMBOLS: frozenset[str] = FORBIDDEN_RESEARCH_SYMBOLS - frozenset({
    "eval_native",
    "mj_step",
    "mj_step1",
    "mj_step2",
})
# Reserved module stems that desk/*.py MUST NEVER shadow or hijack in sys.modules (P0-3).
_RESERVED_DESK_MODULE_NAMES: frozenset[str] = frozenset(
    set(getattr(sys, "stdlib_module_names", ()))
    | {m.split(".", 1)[0] for m in ALLOWED_RESEARCH_IMPORTS}
    | set(_FORBIDDEN_MODULE_ATTRS)
    | set(FORBIDDEN_RESEARCH_SYMBOLS)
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
        "motor_memory",
        "trajectory_protocol",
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
        "mujoco_warp",
    }
)
FORBIDDEN_BINARY_SUFFIXES: frozenset[str] = frozenset({
    ".pkl",
    ".pickle",
    ".joblib",
    ".pt",
    ".pth",
    ".ckpt",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".whl",
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_editable_workbench_rel(rel_posix: str) -> bool:
    if rel_posix in ALLOWED_WORKBENCH_FILES:
        return True
    if rel_posix.startswith(ALLOWED_NEW_WORKBENCH_PREFIX) and rel_posix.endswith(".py") and "/" not in rel_posix[len("workbench/"):]:
        return True
    return False


def _scan_tree_manifest(root: Path) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    if not root.exists():
        return manifest
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.is_symlink():
            raise PermissionError(f"Symlink forbidden in research output: {p}")
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        manifest[rel] = {
            "sha256": _sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
    return manifest


def _extract_numeric_literals(py_source: str) -> list[dict[str, Any]]:
    tree = ast.parse(py_source)
    out: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if val not in (0.0, 1.0, -1.0, 2.0):
                out.append({"line": int(getattr(node, "lineno", 0)), "value": node.value})
    return out


def _is_allowed_research_import(module_name: str, *, allow_relative: bool = False) -> bool:
    if not module_name:
        return allow_relative
    parts = [p for p in str(module_name).split(".") if p]
    if any(p in _FORBIDDEN_MODULE_ATTRS for p in parts):
        return False
    if module_name in ALLOWED_RESEARCH_IMPORTS:
        return True
    if module_name.startswith("workbench._research_"):
        return True
    if is_allowed_scientific_submodule(module_name):
        return True
    return False


def _collect_ast_violation_items(
    rel_posix: str,
    tree: ast.AST,
    *,
    allow_relative_imports: bool = False,
    forbidden_symbols: frozenset[str] = FORBIDDEN_RESEARCH_SYMBOLS,
    block_private_attrs: bool = False,
    tier: str = "workbench",
    allowed_desk_modules: frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    """Collect ``(canonical_key, human_violation)`` pairs for AST red-line checks.

    ``canonical_key`` omits line numbers while preserving normalized AST expressions so benign
    line-shifting edits to trusted W0 files subtract cleanly via ``Counter`` without letting an
    attacker swap a benign W0 construct for a different/malicious one.
    """
    items: list[tuple[str, str]] = []
    parent_map: dict[ast.AST, ast.AST] = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }

    def _is_data_root_expr(expr_src: str) -> bool:
        # Catch ctx.data, c.data, self._ctx.data, and any <var>.data.<field> (P1-7)!
        return expr_src.endswith(".data") or ".data." in expr_src

    def _unparse(n: ast.AST) -> str:
        return ast.unparse(n) if hasattr(ast, "unparse") else ""

    # Simple fixed-point alias propagation for obvious footguns (`d = ctx.data; d2 = d; q = d2.qpos`);
    # architectural isolation itself is guaranteed by WorkbenchContext's double-buffered `_data` / `_public_data`.
    ctx_data_aliases: set[str] = set()
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            val_src = _unparse(node.value)
            is_ctx_data_ref = (
                _is_data_root_expr(val_src)
                or any(val_src == al or val_src.startswith(f"{al}.") or val_src.startswith(f"{al}[") for al in ctx_data_aliases)
            )
            if is_ctx_data_ref:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in ctx_data_aliases:
                        ctx_data_aliases.add(tgt.id)
                        changed = True

    def _targets_ctx_data(expr_src: str) -> bool:
        if _is_data_root_expr(expr_src):
            return True
        return any(expr_src == al or expr_src.startswith(f"{al}.") or expr_src.startswith(f"{al}[") for al in ctx_data_aliases)

    # Detect any local rebinding of `lab` inside desk scripts so `lab.open(...)` exemption cannot be abused via aliasing.
    lab_rebound = False
    if tier == "desk":
        _match_as_cls = getattr(ast, "MatchAs", ())
        _match_star_cls = getattr(ast, "MatchStar", ())
        _match_map_cls = getattr(ast, "MatchMapping", ())
        for n_chk in ast.walk(tree):
            if isinstance(n_chk, ast.Name) and n_chk.id == "lab" and isinstance(n_chk.ctx, (ast.Store, ast.Del)):
                lab_rebound = True
                break
            if isinstance(n_chk, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n_chk.name == "lab":
                lab_rebound = True
                break
            if isinstance(n_chk, ast.ExceptHandler) and n_chk.name == "lab":
                lab_rebound = True
                break
            if _match_as_cls and isinstance(n_chk, _match_as_cls) and getattr(n_chk, "name", None) == "lab":
                lab_rebound = True
                break
            if _match_star_cls and isinstance(n_chk, _match_star_cls) and getattr(n_chk, "name", None) == "lab":
                lab_rebound = True
                break
            if _match_map_cls and isinstance(n_chk, _match_map_cls) and getattr(n_chk, "rest", None) == "lab":
                lab_rebound = True
                break
            if isinstance(n_chk, (ast.Import, ast.ImportFrom)):
                if any((a.asname or a.name.split(".", 1)[0]) == "lab" for a in n_chk.names):
                    lab_rebound = True
                    break

    def _is_allowed_mod_in_tier(mod_name: str) -> bool:
        if _is_allowed_research_import(mod_name):
            return True
        if tier == "desk" and mod_name in allowed_desk_modules:
            return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = str(alias.name or "")
                if not _is_allowed_mod_in_tier(mod):
                    items.append((f"forbidden_import|{mod}", f"forbidden_import:{rel_posix}:{node.lineno}:{mod}"))
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            if node.level > 0:
                if (
                    not allow_relative_imports
                    or node.level != 1
                    or (mod not in _ALLOWED_WB_REL_MODULES and not mod.startswith("_research_"))
                ):
                    items.append((
                        f"forbidden_relative_import|level={node.level}|{mod}|{_unparse(node)}",
                        f"forbidden_relative_import:{rel_posix}:{node.lineno}:level={node.level}:{mod}",
                    ))
            elif not _is_allowed_mod_in_tier(mod):
                items.append((f"forbidden_import|{mod}", f"forbidden_import:{rel_posix}:{node.lineno}:{mod}"))
            for alias in node.names:
                aname = str(alias.name or "")
                if (
                    aname == "*"
                    or (mod == "mujoco" and aname == "rollout")
                    or aname in forbidden_symbols
                    or aname in _FORBIDDEN_MODULE_ATTRS
                    or aname in FORBIDDEN_IO_ATTRS
                    or (node.level > 0 and aname in _BLOCKED_WB_REL_SYMBOLS)
                    or (
                        aname.startswith("_")
                        and not aname.startswith("_research_")
                        and not (node.level > 0 and mod == "" and aname in _ALLOWED_WB_REL_MODULES)
                        and not (tier == "workbench" and aname in _ALLOWED_WORKBENCH_PRIVATE_HELPERS)
                    )
                ):
                    items.append((
                        f"forbidden_import_symbol|{mod}|{aname}",
                        f"forbidden_import_symbol:{rel_posix}:{node.lineno}:{aname}",
                    ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in FORBIDDEN_DUNDERS:
                items.append((
                    f"forbidden_dunder_def|{node.name}",
                    f"forbidden_dunder_def:{rel_posix}:{node.lineno}:{node.name}",
                ))
        elif isinstance(node, ast.Attribute):
            attr = str(node.attr or "")
            is_unsafe_dunder = attr.startswith("__") and attr.endswith("__") and attr not in SAFE_INTROSPECTION_DUNDERS
            is_mutated_safe_dunder = attr in SAFE_INTROSPECTION_DUNDERS and not isinstance(node.ctx, ast.Load)
            is_blocked_private = (
                block_private_attrs
                and attr.startswith("_")
                and not attr.startswith("__")
                and not (tier == "workbench" and attr in _ALLOWED_WORKBENCH_PRIVATE_HELPERS)
            )
            is_allowed_lab_open = (
                tier == "desk"
                and not lab_rebound
                and attr == "open"
                and isinstance(node.value, ast.Name)
                and node.value.id == "lab"
            )
            if (
                is_unsafe_dunder
                or is_mutated_safe_dunder
                or is_blocked_private
                or (attr in forbidden_symbols and not is_allowed_lab_open)
                or attr in _FORBIDDEN_MODULE_ATTRS
                or attr in _FORBIDDEN_ATTR_CALLS
                or attr in FORBIDDEN_DUNDERS
                or attr in FORBIDDEN_FRAME_ATTRS
                or attr in FORBIDDEN_IO_ATTRS
            ):
                parent = parent_map.get(node)
                expr_sig = _unparse(parent) if isinstance(parent, ast.Call) and parent.func is node else _unparse(node)
                items.append((
                    f"forbidden_attr|{attr}|{expr_sig}",
                    f"forbidden_attr:{rel_posix}:{node.lineno}:{attr}",
                ))
        elif isinstance(node, ast.Name):
            nid = str(node.id or "")
            if nid in forbidden_symbols or nid in FORBIDDEN_DUNDERS:
                parent = parent_map.get(node)
                expr_sig = _unparse(parent) if isinstance(parent, ast.Call) and parent.func is node else nid
                items.append((
                    f"forbidden_name|{nid}|{expr_sig}",
                    f"forbidden_name:{rel_posix}:{node.lineno}:{nid}",
                ))
        elif isinstance(node, ast.Call):
            fn_name = (
                str(node.func.attr) if isinstance(node.func, ast.Attribute)
                else (str(node.func.id) if isinstance(node.func, ast.Name) else "")
            )
            if isinstance(node.func, ast.Attribute) and fn_name in _INPLACE_MUTATION_METHODS:
                recv_src = _unparse(node.func.value)
                if _targets_ctx_data(recv_src):
                    items.append((
                        f"mutates_ctx_data_method|{recv_src}.{fn_name}|{_unparse(node)}",
                        f"mutates_ctx_data_method:{rel_posix}:{node.lineno}:{recv_src}.{fn_name}",
                    ))
            arg_srcs = [_unparse(a) for a in node.args] + [_unparse(kw.value) for kw in node.keywords]
            hits_data = [s for s in arg_srcs if _targets_ctx_data(s)]
            if hits_data:
                if fn_name.startswith("mj_") and fn_name not in _READONLY_MUJOCO_DATA_FUNCS:
                    items.append((
                        f"mutates_ctx_data_call|{fn_name}|{hits_data[0]}|{_unparse(node)}",
                        f"mutates_ctx_data_call:{rel_posix}:{node.lineno}:{fn_name}({hits_data[0]})",
                    ))
                elif fn_name in _INPLACE_NUMPY_FUNCS:
                    items.append((
                        f"mutates_ctx_data_call|{fn_name}|{hits_data[0]}|{_unparse(node)}",
                        f"mutates_ctx_data_call:{rel_posix}:{node.lineno}:{fn_name}({hits_data[0]})",
                    ))
                else:
                    for kw in node.keywords:
                        if kw.arg == "out" and _targets_ctx_data(_unparse(kw.value)):
                            items.append((
                                f"mutates_ctx_data_out|{fn_name}|{_unparse(kw.value)}|{_unparse(node)}",
                                f"mutates_ctx_data_out:{rel_posix}:{node.lineno}:{fn_name}(out={_unparse(kw.value)})",
                            ))
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for tgt in targets:
                src_seg = _unparse(tgt)
                if _is_data_root_expr(src_seg):
                    items.append((
                        f"mutates_ctx_data|{src_seg}|{_unparse(node)}",
                        f"mutates_ctx_data:{rel_posix}:{node.lineno}:{src_seg}",
                    ))
                elif any(src_seg.startswith(f"{al}.") or src_seg.startswith(f"{al}[") for al in ctx_data_aliases):
                    items.append((
                        f"mutates_ctx_data_alias|{src_seg}|{_unparse(node)}",
                        f"mutates_ctx_data_alias:{rel_posix}:{node.lineno}:{src_seg}",
                    ))
    return items


def _audit_python_ast_and_vocab(
    rel_posix: str,
    source_text: str,
    *,
    base_text: str = "",
    allow_relative_imports: bool = False,
    check_full_vocab: bool = False,
    tier: str = "workbench",
    allowed_desk_modules: frozenset[str] = frozenset(),
    check_redline_hardcodes: bool = True,
) -> dict[str, Any]:
    """Tiered static AST & risk-advisory audit for ``worktree/workbench/`` (strict white-box) vs ``desk/*.py``."""
    violations: list[str] = []
    advisories: list[str] = []
    try:
        tree = ast.parse(source_text)
    except SyntaxError as exc:
        violations.append(f"syntax_error:{rel_posix}:{exc.lineno}:{exc.msg}")
        return {"ok": False, "violations": violations, "advisories": advisories, "new_numeric_constants": []}

    forbidden_syms = FORBIDDEN_DESK_SYMBOLS if tier == "desk" else FORBIDDEN_RESEARCH_SYMBOLS
    block_priv = bool(tier == "desk" or not base_text.strip())
    src_items = _collect_ast_violation_items(
        rel_posix,
        tree,
        allow_relative_imports=allow_relative_imports,
        forbidden_symbols=forbidden_syms,
        block_private_attrs=block_priv,
        tier=tier,
        allowed_desk_modules=allowed_desk_modules,
    )
    if base_text.strip():
        try:
            base_tree = ast.parse(base_text)
            base_counts = Counter(
                k
                for k, _ in _collect_ast_violation_items(
                    rel_posix,
                    base_tree,
                    allow_relative_imports=allow_relative_imports,
                    forbidden_symbols=forbidden_syms,
                    block_private_attrs=False,
                    tier=tier,
                    allowed_desk_modules=allowed_desk_modules,
                )
            )
        except SyntaxError:
            base_counts = Counter()
        for key, msg in src_items:
            if base_counts[key] > 0:
                base_counts[key] -= 1
            else:
                violations.append(msg)
    else:
        violations.extend(msg for _, msg in src_items)

    # Blind-review vocabulary checks are advisory on workbench code (blind bundle enforcement lives in
    # harness.verifier::validate_blind_bundle) and disabled on desk/*.py so grasp analysis is never blocked!
    if tier != "desk":
        if check_full_vocab or not base_text:
            lines_to_scan = source_text.splitlines()
        else:
            diff_lines = list(
                difflib.unified_diff(
                    base_text.splitlines(),
                    source_text.splitlines(),
                    fromfile=f"a/{rel_posix}",
                    tofile=f"b/{rel_posix}",
                    lineterm="",
                )
            )
            lines_to_scan = [ln[1:] for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")]
        for text_line in lines_to_scan:
            m = _FORBIDDEN_BLIND_WORDS_RE.search(text_line) or _FORBIDDEN_BLIND_FINGER_COUNT_RE.search(text_line)
            if m:
                advisories.append(f"vocabulary_advisory:{rel_posix}:{m.group(0)!r}")

    base_vals = {float(x["value"]) for x in _extract_numeric_literals(base_text)} if base_text.strip() else set()
    new_nums = [x for x in _extract_numeric_literals(source_text) if float(x["value"]) not in base_vals]

    if check_redline_hardcodes:
        hw_hits = _scan_hardware_anatomy_hardcodes(rel_posix, source_text)
        if hw_hits:
            base_hw_tokens = (
                {h.split(":", 3)[-1] for h in _scan_hardware_anatomy_hardcodes(rel_posix, base_text)}
                if base_text.strip()
                else set()
            )
            for hw_hit in hw_hits:
                if hw_hit.split(":", 3)[-1] not in base_hw_tokens:
                    # Red-line #1 enforced symmetrically as a hard violation on BOTH workbench/ and delivered desk/*.py!
                    violations.append(hw_hit)

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "advisories": advisories,
        "new_numeric_constants": new_nums[:64],
    }


def audit_workbench_source_file(rel_posix: str, source_text: str, *, base_text: str = "") -> dict[str, Any]:
    """Run static red-line checks on a single edited/added workbench Python file."""
    if not _is_editable_workbench_rel(rel_posix):
        return {
            "ok": False,
            "violations": [f"unauthorized_path:{rel_posix}"],
            "advisories": [],
            "new_numeric_constants": [],
            "requires_human_review": True,
        }
    return _audit_python_ast_and_vocab(
        rel_posix,
        source_text,
        base_text=base_text,
        allow_relative_imports=True,
        check_full_vocab=False,
        tier="workbench",
    )


def audit_desk_python_file(
    rel_posix: str,
    source_text: str,
    *,
    allowed_desk_modules: frozenset[str] = frozenset(),
    check_redline_hardcodes: bool = True,
) -> dict[str, Any]:
    """Run desk-tier security AST audit (allows metered eval_native & private mj_step; blocks OS/escape).

    ``check_redline_hardcodes=True`` (default) enforces Red-Line #1 hardware/anatomy hardcode blocking
    for all research/freeze/delivered modules; ephemeral solver-authored scratch modules in ``solve``
    mode pass ``check_redline_hardcodes=False`` while keeping 100% of security/escape AST checks active.
    """
    return _audit_python_ast_and_vocab(
        rel_posix,
        source_text,
        base_text="",
        allow_relative_imports=False,
        check_full_vocab=False,
        tier="desk",
        allowed_desk_modules=allowed_desk_modules,
        check_redline_hardcodes=check_redline_hardcodes,
    )


def create_editable_worktree(repo_root: str | Path, dest_dir: str | Path) -> dict[str, Any]:
    """Create a clean, credential-free W0 copy of ``workbench/`` for isolated research editing."""
    src_repo = Path(repo_root).resolve()
    dst = Path(dest_dir).resolve()
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    wb_src = src_repo / "workbench"
    if not wb_src.is_dir():
        raise FileNotFoundError(f"Expected workbench/ under {src_repo}")
    wb_dst = dst / "workbench"
    shutil.copytree(
        wb_src,
        wb_dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        symlinks=False,
    )
    manifest = _scan_tree_manifest(dst)
    tree_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "worktree_dir": str(dst),
        "file_count": len(manifest),
        "tree_sha256": tree_sha,
        "files": manifest,
    }


_HARDCODE_INDEX_RE = re.compile(
    r"(?:\b(?:xpos|xmat|xquat|geom_bodyid|actuator_gainprm|qpos|qvel|ctrl)\s*\[\s*(?:[:,]\s*)?\d{2,}"
    r"|\bbatch_\d+_\d+\b"
    r"|\bcand_\d+_[0-9a-f]{6,}\b"
    r"|\b[A-Z]\d{2}_\d{4}_\d{5}\b"
    r"|\b[A-Z]\d{5}\b)"
)
# Red-line #1 hardware/anatomy hardcoding detector: catches robot-specific actuator/phalanx tokens,
# robot-hand brand strings, and hardcoded multi-digit / multi-phalanx anatomical collections via AST
# (case-insensitive, folds string concat / f-strings / str.join / %-format / local const bindings,
# zero false positives on generic physics tokens like `force_dip`, `z_dip`, `data_pip`).
_HARDCODE_ACTUATOR_TOKEN_RE = re.compile(
    r"(?:(?:^|[^a-z0-9])(?:cmc[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|mcp[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|pip[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|dip[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|ip[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|(?:thumb|index|middle|ring|pinky|little)[_-](?:cmc|mcp|pip|dip|ip)"
    r"|(?:distal|prox|proximal|medial|inter|phalanx|finger)[_-](?:dip|pip|mcp|cmc)"
    r"|sharpa|allegro|shadow[_-]?hand|inspire[_-]?hand|leap[_-]?hand|xhand"
    r"|ability[_-]?hand|dex[_-]?hand|barrett[_-]?hand|schunk[_-]?svh|qb[_-]?hand)(?:[^a-z0-9]|$)"
    r"|^(?:dip|pip|cmc|mcp|cmc_aa|cmc_fe|mcp_aa|mcp_fe|ip_fe)$)",
    re.IGNORECASE,
)
_HARDCODE_ACTUATOR_IDENT_RE = re.compile(
    r"(?:(?:^|[^a-z0-9])(?:cmc[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|mcp[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|pip[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|dip[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|ip[_-](?:aa|fe|flex|abd|joint|j\d+)"
    r"|(?:thumb|index|middle|ring|pinky|little)[_-](?:cmc|mcp|pip|dip|ip)"
    r"|(?:distal|prox|proximal|medial|inter|phalanx|finger)[_-](?:dip|pip|mcp|cmc)"
    r"|sharpa|allegro|shadow[_-]?hand|inspire[_-]?hand|leap[_-]?hand|xhand"
    r"|ability[_-]?hand|dex[_-]?hand|barrett[_-]?hand|schunk[_-]?svh|qb[_-]?hand)(?:[^a-z0-9]|$)"
    r"|^(?:cmc_aa|cmc_fe|mcp_aa|mcp_fe|ip_fe)$)",
    re.IGNORECASE,
)
_ANATOMY_DIGIT_NAMES: frozenset[str] = frozenset({"thumb", "index", "middle", "ring", "pinky"})
_ANATOMY_STRICT_DIGITS: frozenset[str] = frozenset({"thumb", "pinky"})
_ANATOMY_PHALANX_NAMES: frozenset[str] = frozenset({"cmc", "mcp", "pip", "dip", "ip"})
_ANATOMY_STRICT_PHALANGES: frozenset[str] = frozenset({"cmc", "mcp"})
_JOINT_AXIS_SUFFIX_TOKENS: frozenset[str] = frozenset({
    "aa", "fe", "pip", "dip", "mcp", "cmc", "ip",
    "_aa", "_fe", "-aa", "-fe", "_pip", "_dip", "_mcp", "_cmc", "_ip",
    "-pip", "-dip", "-mcp", "-cmc", "-ip",
})
_JOINT_AXIS_SUFFIX_UPPER_EXACT: frozenset[str] = frozenset({
    "AA", "FE", "PIP", "DIP", "MCP", "CMC", "IP",
    "_AA", "_FE", "-AA", "-FE", "_PIP", "_DIP", "_MCP", "_CMC", "_IP",
    "-PIP", "-DIP", "-MCP", "-CMC", "-IP",
})
_JOINT_AXIS_SUFFIX_LOWER_PREFIXED: frozenset[str] = frozenset({
    "pip", "dip", "mcp", "cmc",
    "_aa", "_fe", "-aa", "-fe", "_pip", "_dip", "_mcp", "_cmc", "_ip",
    "-pip", "-dip", "-mcp", "-cmc", "-ip",
})
_ANATOMY_QUALIFIER_TOKENS: frozenset[str] = frozenset({
    "thumb", "index", "middle", "ring", "pinky", "little",
    "finger", "digit", "phalanx", "knuckle",
    "distal", "prox", "proximal", "medial", "inter",
    "cmc", "mcp", "pip", "dip", "ip",
    "tip", "pad", "joint", "fe", "aa", "flex", "abd",
    "hand", "left", "right", "lh", "rh",
})
_PROSE_STOPWORDS: frozenset[str] = frozenset({"the", "and", "for", "with", "from", "that", "this", "into", "onto", "of", "is", "are", "to", "in"})
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _fold_const_int_expr(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _fold_const_int_expr(node.operand)
        if val is None:
            return None
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _fold_const_str_expr(node: ast.AST, const_env: Mapping[str, str] | None = None) -> str | None:
    """Fold constant str/bytes literals, ``+`` concat, ``f-strings``, ``sep.join([...])``, ``%`` format, slices, and local const names."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, (bytes, bytearray)):
            try:
                return bytes(node.value).decode("utf-8", errors="ignore")
            except Exception:
                return None
    if isinstance(node, ast.Name) and const_env is not None and node.id in const_env:
        return const_env[node.id]
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        base_s = _fold_const_str_expr(node.value, const_env)
        if base_s is not None:
            lo = _fold_const_int_expr(node.slice.lower)
            hi = _fold_const_int_expr(node.slice.upper)
            st = _fold_const_int_expr(node.slice.step)
            if (node.slice.lower is None or lo is not None) and (node.slice.upper is None or hi is not None) and (node.slice.step is None or st is not None):
                if st != 0:
                    try:
                        return base_s[lo:hi:st]
                    except Exception:
                        return None
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_const_str_expr(node.left, const_env)
        right = _fold_const_str_expr(node.right, const_env)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        fmt = _fold_const_str_expr(node.left, const_env)
        if fmt is None:
            return None
        if isinstance(node.right, ast.Tuple):
            vals = [_fold_const_str_expr(e, const_env) for e in node.right.elts]
            if all(v is not None for v in vals):
                try:
                    return fmt % tuple(vals)
                except Exception:
                    return None
        else:
            rv = _fold_const_str_expr(node.right, const_env)
            if rv is not None:
                try:
                    return fmt % rv
                except Exception:
                    return None
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                fv = _fold_const_str_expr(v.value, const_env)
                parts.append(fv if fv is not None else "_")
            else:
                parts.append("_")
        return "".join(parts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        fmt_s = _fold_const_str_expr(node.func.value, const_env)
        if fmt_s is not None:
            f_args = [_fold_const_str_expr(a, const_env) for a in node.args]
            f_kw: dict[str, str] = {}
            kw_ok = True
            for kw in node.keywords:
                if kw.arg is None:
                    kw_ok = False
                    break
                kv = _fold_const_str_expr(kw.value, const_env)
                if kv is None:
                    kw_ok = False
                    break
                f_kw[kw.arg] = kv
            if kw_ok and all(a is not None for a in f_args):
                try:
                    return fmt_s.format(*f_args, **f_kw)
                except Exception:
                    return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
    ):
        sep = _fold_const_str_expr(node.func.value, const_env)
        if sep is not None:
            arg0 = node.args[0]
            if isinstance(arg0, (ast.List, ast.Tuple)):
                items_s = [_fold_const_str_expr(e, const_env) for e in arg0.elts]
                if items_s and all(s is not None for s in items_s):
                    return sep.join(s for s in items_s if s is not None)
            elif (
                isinstance(arg0, ast.Call)
                and isinstance(arg0.func, ast.Name)
                and arg0.func.id == "reversed"
                and len(arg0.args) == 1
            ):
                rev_arg = arg0.args[0]
                if isinstance(rev_arg, (ast.List, ast.Tuple)):
                    items_s = [_fold_const_str_expr(e, const_env) for e in reversed(rev_arg.elts)]
                    if items_s and all(s is not None for s in items_s):
                        return sep.join(s for s in items_s if s is not None)
                else:
                    rev_s = _fold_const_str_expr(rev_arg, const_env)
                    if rev_s is not None:
                        return sep.join(reversed(rev_s))
    return None


def _extract_token_set(strings: Sequence[str]) -> set[str]:
    toks: set[str] = set()
    for s in strings:
        for tok in _TOKEN_SPLIT_RE.split(s.lower()):
            if tok:
                toks.add(tok)
    return toks


def _extract_anatomical_collection_tokens(strings: Sequence[str]) -> tuple[set[str], set[str], set[str]]:
    """Return ``(digit_hits, qualified_digit_hits, phalanx_hits)`` suppressing benign physics/CS compounds.

    Examples:
      - ``{'force_dip': 0.1, 'data_pip': 0.2}`` -> ``(set(), set(), set())``
      - ``{'middle_index': 3, 'ring_buffer': 16}`` -> ``(set(), set(), set())``
      - ``['index', 'middle']`` -> ``({'index', 'middle'}, set(), set())`` (below 3-digit threshold)
      - ``('index_distal', 'middle_distal')`` -> ``({'index', 'middle'}, {'index', 'middle'}, set())`` (caught!)
      - ``('pip', 'dip')`` -> ``(set(), set(), {'pip', 'dip'})`` (caught!)
    """
    digit_hits: set[str] = set()
    qualified_digit_hits: set[str] = set()
    phalanx_hits: set[str] = set()
    for raw_s in strings:
        toks = [t for t in _TOKEN_SPLIT_RE.split(raw_s.lower()) if t]
        if not toks:
            continue
        tok_set = set(toks)
        is_single = len(toks) == 1
        # Phalanx classification: bare exact token or cmc/mcp or compound with anatomical qualifier
        for ph in tok_set & _ANATOMY_PHALANX_NAMES:
            other_toks = tok_set - {ph}
            if is_single or ph in _ANATOMY_STRICT_PHALANGES or bool(other_toks & _ANATOMY_QUALIFIER_TOKENS):
                phalanx_hits.add(ph)
        # Digit classification: strict digits (thumb/pinky), bare single token, or compound with anatomical qualifier
        for dg in tok_set & _ANATOMY_DIGIT_NAMES:
            other_toks = tok_set - {dg}
            other_qual = other_toks - _ANATOMY_DIGIT_NAMES
            if dg in _ANATOMY_STRICT_DIGITS:
                digit_hits.add(dg)
                if not is_single and bool(other_qual & _ANATOMY_QUALIFIER_TOKENS):
                    qualified_digit_hits.add(dg)
            elif is_single:
                digit_hits.add(dg)
            elif bool(other_qual & _ANATOMY_QUALIFIER_TOKENS):
                digit_hits.add(dg)
                qualified_digit_hits.add(dg)
    return digit_hits, qualified_digit_hits, phalanx_hits


def _scan_hardware_anatomy_hardcodes(rel_path: str, source_text: str) -> list[str]:
    """Scan Python AST for hardware-specific actuator names, brand tokens, or hardcoded anatomical collections."""
    hits: list[str] = []
    seen: set[str] = set()
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return hits

    # Collect docstring Constant nodes to avoid flagging English prose in docstrings.
    docstring_nodes: set[int] = set()
    for n_doc in ast.walk(tree):
        if isinstance(n_doc, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if n_doc.body and isinstance(n_doc.body[0], ast.Expr) and isinstance(n_doc.body[0].value, ast.Constant) and isinstance(n_doc.body[0].value.value, str):
                docstring_nodes.add(id(n_doc.body[0].value))

    # Statement-order local constant string & string-sequence binding tables (handles Assign, AnnAssign, `s += '_mcp'`, `SUFS = ('AA', 'FE')`).
    const_env: dict[str, str] = {}
    const_env_lines: dict[str, int] = {}
    const_seq_env: dict[str, tuple[str, ...]] = {}

    def _extract_const_str_seq(expr: ast.AST) -> list[str] | None:
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            items: list[str] = []
            for el in expr.elts:
                fv = _fold_const_str_expr(el, const_env)
                if fv is not None:
                    items.append(fv)
            return items
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id in ("tuple", "list", "set", "frozenset")
            and len(expr.args) == 1
        ):
            return _extract_const_str_seq(expr.args[0])
        if isinstance(expr, ast.Name) and expr.id in const_seq_env:
            return list(const_seq_env[expr.id])
        return None

    def _collect_consts_stmt_order(node: ast.AST) -> None:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt0 = node.targets[0]
            if isinstance(tgt0, ast.Name):
                fv = _fold_const_str_expr(node.value, const_env)
                if fv is not None:
                    const_env[tgt0.id] = fv
                    const_env_lines[tgt0.id] = int(getattr(node, "lineno", 1))
                else:
                    seq_v = _extract_const_str_seq(node.value)
                    if seq_v:
                        const_seq_env[tgt0.id] = tuple(seq_v)
            elif (
                isinstance(tgt0, (ast.Tuple, ast.List))
                and isinstance(node.value, (ast.Tuple, ast.List))
                and len(tgt0.elts) == len(node.value.elts)
            ):
                for lhs_e, rhs_e in zip(tgt0.elts, node.value.elts):
                    if isinstance(lhs_e, ast.Name):
                        fv = _fold_const_str_expr(rhs_e, const_env)
                        if fv is not None:
                            const_env[lhs_e.id] = fv
                            const_env_lines[lhs_e.id] = int(getattr(node, "lineno", 1))
        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
            fv = _fold_const_str_expr(node.value, const_env)
            if fv is not None:
                const_env[node.target.id] = fv
                const_env_lines[node.target.id] = int(getattr(node, "lineno", 1))
            else:
                seq_v = _extract_const_str_seq(node.value)
                if seq_v:
                    const_seq_env[node.target.id] = tuple(seq_v)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name):
            if node.target.id in const_env:
                fv = _fold_const_str_expr(node.value, const_env)
                if fv is not None:
                    const_env[node.target.id] = const_env[node.target.id] + fv
                    const_env_lines[node.target.id] = int(getattr(node, "lineno", 1))
        for ch in ast.iter_child_nodes(node):
            _collect_consts_stmt_order(ch)

    _collect_consts_stmt_order(tree)

    def _add(lineno: int, tok: str) -> bool:
        key = f"{rel_path}:{tok}"
        if key not in seen:
            seen.add(key)
            hits.append(f"hardware_anatomy_hardcode:{rel_path}:L{lineno}:{tok}")
        return len(hits) >= 12

    def _check_collection_strings(lineno: int, raw_strings: Sequence[str], *, strict_min_digits: int = 3) -> bool:
        if len(raw_strings) < 2:
            return False
        digit_hits, qualified_digit_hits, phalanx_hits = _extract_anatomical_collection_tokens(raw_strings)
        matched_digits = sorted(digit_hits)
        if (
            len(matched_digits) >= strict_min_digits
            or len(qualified_digit_hits) >= 2
            or (len(matched_digits) >= 2 and bool(digit_hits & _ANATOMY_STRICT_DIGITS))
        ):
            if _add(lineno, f"digits({','.join(matched_digits)})"):
                return True
        matched_ph = sorted(phalanx_hits)
        if len(matched_ph) >= 2:
            if _add(lineno, f"phalanges({','.join(matched_ph)})"):
                return True
        # Catch collections of >=2 joint-axis suffix tokens (e.g. ('AA', 'FE'), {'_AA', '_FE'}, ('PIP', 'DIP'))
        norm_sufs: set[str] = set()
        for rs in raw_strings:
            st_s = rs.strip()
            low_s = st_s.lower()
            if st_s in _JOINT_AXIS_SUFFIX_UPPER_EXACT or low_s in _JOINT_AXIS_SUFFIX_LOWER_PREFIXED:
                norm_sufs.add(low_s.lstrip("_-"))
        if len(norm_sufs) >= 2:
            if _add(lineno, f"joint_suffixes({','.join(sorted(norm_sufs))})"):
                return True
        return False

    def _check_single_string_multi_anatomy(lineno: int, text: str) -> bool:
        has_ws = any(ch.isspace() for ch in text)
        all_toks = [t for t in _TOKEN_SPLIT_RE.split(text.lower()) if t]
        if not all_toks or len(all_toks) > 12:
            return False
        tok_set = set(all_toks)
        # Apply English prose stopword exemption ONLY to genuine multi-word prose containing whitespace
        # (never to identifier-like tokens such as 'is_thumb' or 'the_thumb').
        if has_ws and (tok_set & _PROSE_STOPWORDS):
            return False
        # Catch standalone strict anatomical digit identifiers (e.g. 'thumb', 'pinky', 'is_thumb', 'r_hand_distal_pad_thumb')
        strict_single = sorted(tok_set & _ANATOMY_STRICT_DIGITS)
        if strict_single and ((not has_ws) or len(all_toks) <= 4):
            if _add(lineno, f"strict_digit({','.join(strict_single)})"):
                return True
        if len(all_toks) < 2:
            return False
        matched_digits = sorted(tok_set & _ANATOMY_DIGIT_NAMES)
        if len(matched_digits) >= 3 or (
            len(matched_digits) >= 2 and bool(tok_set & _ANATOMY_STRICT_DIGITS) and len(all_toks) <= 8
        ):
            if _add(lineno, f"digits({','.join(matched_digits)})"):
                return True
        matched_ph = sorted(tok_set & _ANATOMY_PHALANX_NAMES)
        if len(matched_ph) >= 2 and len(all_toks) <= 8:
            if _add(lineno, f"phalanges({','.join(matched_ph)})"):
                return True
        return False

    # Check folded local constant bindings (e.g. `s = 'thumb'; s += '_mcp'` even if never referenced later).
    for _cname, cval in const_env.items():
        v_cs = cval.strip()
        if v_cs:
            c_ln = const_env_lines.get(_cname, 1)
            if _HARDCODE_ACTUATOR_TOKEN_RE.search(v_cs):
                if _add(c_ln, repr(v_cs[:64])):
                    return hits
            if _check_single_string_multi_anatomy(c_ln, v_cs):
                return hits

    # Accumulate constant string subscript keys per container variable (catches `d['thumb']=0; d['index']=1; d['middle']=2`).
    sub_keys_by_var: dict[str, list[tuple[int, str]]] = {}

    for node in ast.walk(tree):
        lineno = int(getattr(node, "lineno", 1))
        if isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call, ast.Subscript)):
            if id(node) in docstring_nodes:
                continue
            val = _fold_const_str_expr(node, const_env)
            if val is not None:
                v_s = val.strip()
                if v_s:
                    if _HARDCODE_ACTUATOR_TOKEN_RE.search(v_s):
                        if _add(lineno, repr(v_s[:64])):
                            return hits
                    if _check_single_string_multi_anatomy(lineno, v_s):
                        return hits
        if isinstance(node, ast.Name):
            if _HARDCODE_ACTUATOR_IDENT_RE.search(node.id):
                if _add(lineno, f"ident({node.id[:64]})"):
                    return hits
        elif isinstance(node, ast.arg):
            if _HARDCODE_ACTUATOR_IDENT_RE.search(node.arg):
                if _add(lineno, f"ident({node.arg[:64]})"):
                    return hits
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _HARDCODE_ACTUATOR_IDENT_RE.search(node.name):
                if _add(lineno, f"ident({node.name[:64]})"):
                    return hits
        elif isinstance(node, ast.Attribute):
            if _HARDCODE_ACTUATOR_IDENT_RE.search(node.attr):
                if _add(lineno, f"ident({node.attr[:64]})"):
                    return hits
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            str_elems = [s for e in node.elts if (s := _fold_const_str_expr(e, const_env)) is not None]
            if _check_collection_strings(lineno, str_elems):
                return hits
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("endswith", "startswith")
            and len(node.args) >= 1
        ):
            # Catch joint-axis naming suffix/prefix filters like `.endswith('AA')`, `str.endswith(n, 'AA')`,
            # `.endswith(SUFS)`, `.endswith(tuple(['AA', 'FE']))`, `.endswith(('PIP','DIP'))`
            is_unbound_str = isinstance(node.func.value, ast.Name) and node.func.value.id == "str" and len(node.args) >= 2
            arg_suf = node.args[1] if is_unbound_str else node.args[0]
            cand_sufs: list[str] = []
            seq_sufs = _extract_const_str_seq(arg_suf)
            if seq_sufs is not None:
                cand_sufs.extend(s.strip().lower() for s in seq_sufs)
            else:
                fv = _fold_const_str_expr(arg_suf, const_env)
                if fv is not None:
                    cand_sufs.append(fv.strip().lower())
            bad_sufs = sorted({s for s in cand_sufs if s in _JOINT_AXIS_SUFFIX_TOKENS})
            if bad_sufs:
                if _add(lineno, f"joint_suffix({','.join(bad_sufs)})"):
                    return hits
        elif isinstance(node, ast.Compare):
            # Catch `n[-2:] == 'AA'`, `'FE' == n[-2:]`, `'CMC' in n`, `n.split('_')[-1] in SUFS`
            for op, cmp_node in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                    for side_expr in (node.left, cmp_node):
                        fv = _fold_const_str_expr(side_expr, const_env)
                        if fv is not None:
                            st_v = fv.strip()
                            if st_v in _JOINT_AXIS_SUFFIX_UPPER_EXACT or st_v.lower() in _JOINT_AXIS_SUFFIX_LOWER_PREFIXED:
                                if _add(lineno, f"joint_suffix_cmp({st_v})"):
                                    return hits
                        seq_v = _extract_const_str_seq(side_expr)
                        if seq_v is not None and _check_collection_strings(lineno, seq_v):
                            return hits
        elif isinstance(node, ast.Dict):
            key_strs = [s for k in node.keys if k is not None and (s := _fold_const_str_expr(k, const_env)) is not None]
            if _check_collection_strings(lineno, key_strs):
                return hits
            val_strs = [s for v in node.values if v is not None and (s := _fold_const_str_expr(v, const_env)) is not None]
            if _check_collection_strings(lineno, val_strs):
                return hits
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            kw_names = [str(kw.arg) for kw in node.keywords if kw.arg]
            for kwn in kw_names:
                if _check_single_string_multi_anatomy(lineno, kwn):
                    return hits
            if _check_collection_strings(lineno, kw_names):
                return hits
            kw_vals = [s for kw in node.keywords if (s := _fold_const_str_expr(kw.value, const_env)) is not None]
            if _check_collection_strings(lineno, kw_vals):
                return hits
            if len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
                pair_keys: list[str] = []
                pair_vals: list[str] = []
                for item_e in node.args[0].elts:
                    if isinstance(item_e, (ast.Tuple, ast.List)) and len(item_e.elts) == 2:
                        ks = _fold_const_str_expr(item_e.elts[0], const_env)
                        vs = _fold_const_str_expr(item_e.elts[1], const_env)
                        if ks is not None:
                            pair_keys.append(ks)
                        if vs is not None:
                            pair_vals.append(vs)
                if _check_collection_strings(lineno, pair_keys) or _check_collection_strings(lineno, pair_vals):
                    return hits
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_names = [a.arg for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)]
            if _check_collection_strings(lineno, arg_names, strict_min_digits=3):
                return hits
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            sk = _fold_const_str_expr(node.slice, const_env)
            if sk is not None:
                sub_keys_by_var.setdefault(node.value.id, []).append((lineno, sk))

    for _var, pairs in sub_keys_by_var.items():
        if len(pairs) >= 2:
            if _check_collection_strings(pairs[0][0], [s for _, s in pairs]):
                return hits
    return hits


def _scan_hardcode_advisories(rel_path: str, source_text: str) -> list[str]:
    """Non-blocking static advisory flagging likely single-clip indices, entity IDs, or hardware/anatomy hardcodes."""
    hits: list[str] = []
    seen: set[str] = set()
    for lineno, line in enumerate(source_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for m in _HARDCODE_INDEX_RE.finditer(line):
            tok = m.group(0).strip()
            key = f"{rel_path}:{tok}"
            if key not in seen:
                seen.add(key)
                hits.append(f"hardcode_advisory:{rel_path}:L{lineno}:{tok}")
                if len(hits) >= 12:
                    return hits
    for item in _scan_hardware_anatomy_hardcodes(rel_path, source_text):
        if len(hits) >= 16:
            break
        hits.append(item)
    return hits


def _is_empty_file_bytes(raw: bytes) -> bool:
    if len(raw) == 0:
        return True
    try:
        return len(raw.decode("utf-8").strip()) == 0
    except UnicodeDecodeError:
        return False


def _resolve_explicit_deliverable_spec(
    submission_note: dict[str, Any] | None,
    desk_manifest: dict[str, dict[str, Any]],
    has_worktree_diff: bool,
) -> tuple[bool, list[str], bool, list[str], list[str]]:
    """Resolve explicit deliverable selection from ``submission_note`` without leaking unsubmitted private desk files.

    Supports both v3 orthogonal ``method_deliverable`` notes and legacy v1/v2 flat notes.
    ``include_workbench`` MUST be explicitly ``True`` to bundle worktree diffs (omitted defaults to ``False``).
    """
    if not isinstance(submission_note, dict):
        return False, [], False, [], []

    method_blk = submission_note.get("method_deliverable")
    if isinstance(method_blk, Mapping):
        if method_blk.get("deliver") is not True or method_blk.get("withdrawn") is True:
            return False, [], False, [], []
        include_raw = method_blk.get("include")
        inc_wb = method_blk.get("include_workbench")
        selected_assets = method_blk.get("selected_assets")
    else:
        if submission_note.get("deliver") is False or str(submission_note.get("track") or "").lower() == "negative_finding":
            return False, [], False, [], []
        ref_obj = submission_note.get("ref")
        include_raw = submission_note.get("include")
        if include_raw is None and isinstance(ref_obj, dict):
            include_raw = ref_obj.get("include")
        inc_wb = submission_note.get("include_workbench")
        if inc_wb is None and isinstance(ref_obj, dict):
            inc_wb = ref_obj.get("include_workbench")
        selected_assets = None

    errors: list[str] = []
    advisories: list[str] = []
    selected_desk: list[str] = []
    if include_raw is not None:
        if include_raw in ("*", ".") or include_raw == ["*"] or include_raw == ["."]:
            selected_desk = sorted(desk_manifest.keys())
        elif isinstance(include_raw, (list, tuple)):
            picked: set[str] = set()
            for item in include_raw:
                rel = str(item or "").strip().lstrip("/")
                if rel.startswith("desk/"):
                    rel = rel[len("desk/"):]
                if not rel or ".." in Path(rel).parts:
                    errors.append(f"invalid_include_path:{item!r}")
                    continue
                if rel in ("*", "."):
                    picked.update(desk_manifest.keys())
                elif rel in desk_manifest:
                    picked.add(rel)
                else:
                    prefix = rel.rstrip("/") + "/"
                    matches = [k for k in desk_manifest if k.startswith(prefix)]
                    if matches:
                        picked.update(matches)
                    else:
                        errors.append(f"missing_included_asset:desk/{rel}")
            selected_desk = sorted(picked)
        else:
            errors.append(f"invalid_include_type:{type(include_raw).__name__}")

    # Re-verify submitted selected_assets set & SHA-256 digests when recorded at lab.submit time (P1-3)
    if isinstance(selected_assets, list) and include_raw is not None:
        recorded_map: dict[str, str] = {}
        for rec in selected_assets:
            if not isinstance(rec, Mapping):
                continue
            rel = str(rec.get("rel_path") or "").strip().lstrip("/")
            exp_sha = str(rec.get("sha256") or "").strip()
            if rel and exp_sha:
                recorded_map[rel] = exp_sha
        selected_set = set(selected_desk)
        recorded_set = set(recorded_map.keys())
        for added_rel in sorted(selected_set - recorded_set):
            errors.append(f"selected_asset_added_since_submit:desk/{added_rel}")
        for deleted_rel in sorted(recorded_set - selected_set):
            errors.append(f"selected_asset_deleted_since_submit:desk/{deleted_rel}")
        for rel in sorted(selected_set & recorded_set):
            cur_sha = str((desk_manifest.get(rel) or {}).get("sha256") or "")
            if cur_sha and cur_sha != recorded_map[rel]:
                errors.append(f"selected_asset_modified_since_submit:desk/{rel}")

    # Explicit opt-in ONLY: omitted include_workbench defaults to False (never silently pulls stale worktree diffs!)
    include_workbench = bool(inc_wb is True)
    if not include_workbench and has_worktree_diff and selected_desk:
        advisories.append("unselected_worktree_diff_present_but_excluded")
    has_deliverable = bool(selected_desk or (include_workbench and has_worktree_diff))
    return has_deliverable, selected_desk, include_workbench, errors, advisories


def freeze_research_output(
    *,
    base_w0_dir: str | Path,
    worktree_dir: str | Path,
    desk_dir: str | Path,
    out_dir: str | Path,
    parent_commit: str = "",
    submission_note: dict[str, Any] | None = None,
    lab_root: str | Path | None = None,
    scratch_dir: str | Path | None = None,
    corpus_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate, diff, audit, archive private research, and freeze explicitly selected ``A1`` and ``W1``."""
    base_p = Path(base_w0_dir).resolve()
    wt_p = Path(worktree_dir).resolve()
    desk_p = Path(desk_dir).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    base_manifest = _scan_tree_manifest(base_p)
    wt_manifest = _scan_tree_manifest(wt_p)
    desk_manifest = _scan_tree_manifest(desk_p)

    # Always archive full private desk + patch so negative results and unsubmitted work are never lost
    archive_desk = out_p / "research_archive" / "desk"
    if archive_desk.exists():
        shutil.rmtree(archive_desk)
    if desk_p.exists():
        shutil.copytree(desk_p, archive_desk, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), symlinks=False)

    violations: list[str] = []
    advisories: list[str] = []
    new_numeric_constants: dict[str, list[dict[str, Any]]] = {}
    requires_human_review = False

    changed_files: list[str] = []
    added_files: list[str] = []
    deleted_files: list[str] = []
    patch_chunks: list[str] = []

    all_rels = sorted(set(base_manifest.keys()) | set(wt_manifest.keys()))
    for rel in all_rels:
        in_base = rel in base_manifest
        in_wt = rel in wt_manifest
        if in_base and not in_wt:
            deleted_files.append(rel)
            base_txt = (base_p / rel).read_text(encoding="utf-8", errors="replace")
            patch_chunks.append(
                "".join(
                    difflib.unified_diff(
                        base_txt.splitlines(keepends=True),
                        [],
                        fromfile=f"a/{rel}",
                        tofile="/dev/null",
                    )
                )
            )
            continue

        if in_wt and (not in_base or base_manifest[rel]["sha256"] != wt_manifest[rel]["sha256"]):
            if in_base:
                changed_files.append(rel)
            else:
                added_files.append(rel)
            wt_file = assert_path_within(wt_p, rel)
            base_txt = (base_p / rel).read_text(encoding="utf-8", errors="replace") if in_base else ""
            try:
                wt_txt = wt_file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                wt_txt = ""
            patch_chunks.append(
                "".join(
                    difflib.unified_diff(
                        base_txt.splitlines(keepends=True),
                        wt_txt.splitlines(keepends=True),
                        fromfile=f"a/{rel}" if in_base else "/dev/null",
                        tofile=f"b/{rel}",
                    )
                )
            )

    patch_text = "".join(patch_chunks)
    patch_path = out_p / "WORKBENCH.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    raw_has_wt_diff = bool(changed_files or added_files or deleted_files)
    has_explicit_deliverable, selected_desk_files, include_workbench, sel_errors, sel_advisories = _resolve_explicit_deliverable_spec(
        submission_note, desk_manifest, raw_has_wt_diff
    )
    violations.extend(sel_errors)
    advisories.extend(sel_advisories)
    hardcode_advisories: list[str] = []
    empty_delivered_assets: list[str] = []

    # Audit ONLY explicitly delivered worktree changes (when include_workbench is True)
    if include_workbench and raw_has_wt_diff:
        for rel in deleted_files:
            if not (rel.startswith(ALLOWED_NEW_WORKBENCH_PREFIX) and rel.endswith(".py")):
                violations.append(f"unauthorized_delete:{rel}")
                requires_human_review = True
        for rel in (*changed_files, *added_files):
            wt_file = assert_path_within(wt_p, rel)
            if wt_file.suffix.lower() in FORBIDDEN_BINARY_SUFFIXES:
                violations.append(f"forbidden_binary_payload:worktree/{rel}")
                continue
            try:
                wt_txt = wt_file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                violations.append(f"non_utf8_workbench_file:{rel}")
                continue
            base_txt = (base_p / rel).read_text(encoding="utf-8") if rel in base_manifest else ""
            audit = audit_workbench_source_file(rel, wt_txt, base_text=base_txt)
            violations.extend(audit["violations"])
            advisories.extend(audit.get("advisories") or ())
            hardcode_advisories.extend(_scan_hardcode_advisories(rel, wt_txt))
            if audit.get("requires_human_review"):
                requires_human_review = True
            if audit["new_numeric_constants"]:
                new_numeric_constants[rel] = audit["new_numeric_constants"]

    # Audit ONLY explicitly selected A1 desk files (using desk tier: allows metered eval_native & private mj_step!)
    from workbench.research_ext import _NON_RUNTIME_BUNDLE_SCRIPTS
    from ._deliverable_audit import (
        audit_non_code_deliverable_file,
        audit_npz_or_npy_deliverable_file,
        collect_forbidden_case_tokens,
    )
    from .prior_audit import audit_build_prior_source

    forbidden_case_tokens = collect_forbidden_case_tokens(lab_root)
    selected_desk_py_mods = frozenset(
        Path(rel).stem
        for rel in selected_desk_files
        if "/" not in rel
        and rel.endswith(".py")
        and Path(rel).stem.isidentifier()
        and not Path(rel).stem.startswith("_")
        and Path(rel).stem not in _RESERVED_DESK_MODULE_NAMES
        and Path(rel).stem not in _NON_RUNTIME_BUNDLE_SCRIPTS
    )
    delivered_a1_manifest: dict[str, dict[str, Any]] = {}
    for rel in selected_desk_files:
        p = assert_path_within(desk_p, rel)
        if p.suffix.lower() in FORBIDDEN_BINARY_SUFFIXES:
            violations.append(f"forbidden_binary_payload:desk/{rel}")
            continue
        raw_bytes = p.read_bytes()
        if _is_empty_file_bytes(raw_bytes):
            empty_delivered_assets.append(rel)
            advisories.append(f"empty_delivered_asset:desk/{rel}")
        if p.suffix.lower() == ".py":
            if "/" not in rel and not p.stem.startswith("_") and p.stem in _RESERVED_DESK_MODULE_NAMES:
                violations.append(f"reserved_desk_module_name:desk/{rel}:{p.stem}")
                continue
            try:
                py_txt = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                violations.append(f"non_utf8_desk_python:desk/{rel}")
                continue
            if rel != "build_prior.py":
                desk_audit = audit_desk_python_file(
                    f"desk/{rel}",
                    py_txt,
                    allowed_desk_modules=selected_desk_py_mods,
                )
                violations.extend(desk_audit["violations"])
                hardcode_advisories.extend(_scan_hardcode_advisories(f"desk/{rel}", py_txt))
                if desk_audit["new_numeric_constants"]:
                    new_numeric_constants[f"desk/{rel}"] = desk_audit["new_numeric_constants"]
            else:
                # Always AST-audit build_prior.py even when no .npz is present (blocks P0-4 audit vacuum!)
                bp_v = audit_build_prior_source(
                    py_txt,
                    filename="build_prior.py",
                    allowed_sibling_modules=selected_desk_py_mods,
                )
                violations.extend(f"build_prior_ast_violation:{v}" for v in bp_v)
        elif p.suffix.lower() in (".npz", ".npy"):
            violations.extend(
                audit_npz_or_npy_deliverable_file(
                    f"desk/{rel}",
                    p,
                    forbidden_case_tokens=forbidden_case_tokens,
                )
            )
        else:
            # Default-deny: EVERY other non-.py delivered file (including extensionless README, .rst, .markdown,
            # .json, .md, .txt, etc.) MUST decode cleanly as UTF-8 and pass Red-Line #1 / anti-injection auditing!
            try:
                txt_body = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                violations.append(f"non_utf8_deliverable_text:desk/{rel}")
                continue
            nc_aud = audit_non_code_deliverable_file(
                f"desk/{rel}",
                txt_body,
                forbidden_case_tokens=forbidden_case_tokens,
            )
            violations.extend(nc_aud["violations"])
        delivered_a1_manifest[rel] = desk_manifest[rel]

    has_w1_diff = bool(include_workbench and raw_has_wt_diff)
    has_a1_files = bool(delivered_a1_manifest)
    gate_passed = len(violations) == 0

    frozen_a1_dir = out_p / "frozen_A1"
    frozen_w1_dir = out_p / "frozen_W1"
    for d in (frozen_a1_dir, frozen_w1_dir):
        if d.exists():
            shutil.rmtree(d)
    if gate_passed:
        frozen_a1_dir.mkdir(parents=True, exist_ok=True)
        for rel in selected_desk_files:
            src_f = assert_path_within(desk_p, rel)
            dst_f = assert_path_within(frozen_a1_dir, rel)
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
        shutil.copytree(
            wt_p if has_w1_diff else base_p,
            frozen_w1_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            symlinks=False,
        )

    # V5.1: Subprocess-isolated zero-LLM L0 smoke validation using dedicated --result-fd pipe & scrubbed env (P0-1)
    ext_l0_smoke_res: dict[str, Any] | None = None
    if gate_passed and frozen_a1_dir.is_dir():
        has_py_smoke_targets = any(
            p.is_file() and not p.is_symlink()
            and p.suffix == ".py" and not p.stem.startswith("_") and p.stem not in _NON_RUNTIME_BUNDLE_SCRIPTS
            for p in frozen_a1_dir.iterdir()
        )
        has_card_smoke_target = (frozen_a1_dir / "A1_CARD.json").is_file() and not (frozen_a1_dir / "A1_CARD.json").is_symlink()
        has_smoke_targets = has_py_smoke_targets or has_card_smoke_target
        if has_smoke_targets:
            repo_root_p = Path(__file__).resolve().parents[2]
            r_fd, w_fd = os.pipe()
            try:
                os.set_inheritable(w_fd, True)
                smoke_cmd = [
                    sys.executable,
                    "-B",
                    "-m",
                    "cli.research",
                    "l0-ext-smoke",
                    "--bundle-dir",
                    str(frozen_a1_dir),
                    "--result-fd",
                    str(w_fd),
                ]
                if has_py_smoke_targets or frozen_w1_dir.is_dir():
                    smoke_cmd.extend(["--workbench-root", str(frozen_w1_dir)])
                if lab_root is not None:
                    smoke_cmd.extend(["--lab-root", str(lab_root)])
                # Scrubbed minimal env: ZERO host secrets or API keys exposed to untrusted module import!
                smoke_env = {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "PYTHONPATH": str(repo_root_p),
                    "PYTHONHASHSEED": "0",
                    "MUJOCO_GL": os.environ.get("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl"),
                }
                import selectors
                import time

                proc = subprocess.Popen(
                    smoke_cmd,
                    cwd=str(repo_root_p),
                    env=smoke_env,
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
                max_r_bytes = 2 * 1024 * 1024
                max_err_bytes = 256 * 1024
                timed_out = False
                deadline = time.monotonic() + 30.0

                sel = selectors.DefaultSelector()
                streams: dict[int, tuple[str, Any]] = {}
                try:
                    os.set_blocking(r_fd, False)
                    sel.register(r_fd, selectors.EVENT_READ, "result")
                    streams[r_fd] = ("result", None)
                    if proc.stdout is not None:
                        os.set_blocking(proc.stdout.fileno(), False)
                        sel.register(proc.stdout.fileno(), selectors.EVENT_READ, "stdout")
                        streams[proc.stdout.fileno()] = ("stdout", proc.stdout)
                    if proc.stderr is not None:
                        os.set_blocking(proc.stderr.fileno(), False)
                        sel.register(proc.stderr.fileno(), selectors.EVENT_READ, "stderr")
                        streams[proc.stderr.fileno()] = ("stderr", proc.stderr)

                    while sel.get_map():
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            timed_out = True
                            break
                        events = sel.select(timeout=min(0.25, rem))
                        for key, _mask in events:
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
                            if tag == "result":
                                if r_total < max_r_bytes:
                                    take = blk[: max_r_bytes - r_total]
                                    chunks.append(take)
                                    r_total += len(take)
                            elif tag == "stderr":
                                if err_total < max_err_bytes:
                                    take = blk[: max_err_bytes - err_total]
                                    err_chunks.append(take)
                                    err_total += len(take)
                    if timed_out:
                        proc.kill()
                        proc.wait(timeout=5)
                        ext_l0_smoke_res = {"passed": False, "violations": ["l0_smoke_timeout:30s"]}
                    else:
                        rem_wait = max(0.5, deadline - time.monotonic())
                        try:
                            proc.wait(timeout=rem_wait)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=5)
                            ext_l0_smoke_res = {"passed": False, "violations": ["l0_smoke_timeout:30s"]}
                        else:
                            err_b = b"".join(err_chunks)
                            fd_payload = b"".join(chunks).decode("utf-8", errors="replace").strip()
                            if not fd_payload:
                                ext_l0_smoke_res = {
                                    "passed": False,
                                    "violations": [
                                        f"empty_l0_smoke_result_fd:rc={proc.returncode}:{err_b.decode('utf-8', errors='replace').strip()[:240]}"
                                    ],
                                }
                            else:
                                ext_l0_smoke_res = json.loads(fd_payload)
                                if proc.returncode != 0 and ext_l0_smoke_res.get("passed") is True:
                                    ext_l0_smoke_res["passed"] = False
                                    ext_l0_smoke_res.setdefault("violations", []).append(
                                        f"l0_smoke_nonzero_rc:{proc.returncode}"
                                    )
                finally:
                    sel.close()
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()
            except Exception as exc:
                ext_l0_smoke_res = {
                    "passed": False,
                    "violations": [f"l0_smoke_subprocess_error:{type(exc).__name__}:{exc}"],
                }
            finally:
                if r_fd >= 0:
                    os.close(r_fd)
                if w_fd >= 0:
                    os.close(w_fd)
            if not ext_l0_smoke_res.get("passed"):
                for v in ext_l0_smoke_res.get("violations") or ("l0_smoke_failed",):
                    violations.append(f"ext_l0_smoke:{v}")

    # V5 Batch 2: Conditional white-box audit & deterministic recomputation for delivered numerical assets (.npz/.npy)
    prior_audit_res: dict[str, Any] | None = None
    if gate_passed and frozen_a1_dir.is_dir():
        from .corpus_export import collect_corpus_control_array_digests, collect_corpus_controls_digests
        from .prior_audit import audit_delivered_numerical_assets

        forb_digs = collect_corpus_controls_digests(corpus_dir) if corpus_dir is not None else []
        forb_arr_digs = collect_corpus_control_array_digests(corpus_dir) if corpus_dir is not None else []
        prior_audit_res = audit_delivered_numerical_assets(
            frozen_a1_dir,
            corpus_dir=corpus_dir,
            forbidden_controls_digests=forb_digs,
            forbidden_array_digests=forb_arr_digs,
            require_recomputation=True,
        )
        if not prior_audit_res.get("ok"):
            for v in prior_audit_res.get("violations") or ("prior_audit_failed",):
                violations.append(f"prior_audit:{v}")

    # V3.2: Unconditional fail-closed semantic-free physical-fingerprint skills & smuggling audit
    skills_audit_res: dict[str, Any] | None = None
    if frozen_a1_dir.is_dir():
        from .skill_audit import audit_skills_bundle

        skills_audit_res = audit_skills_bundle(
            frozen_a1_dir,
            w1_dir=frozen_w1_dir if frozen_w1_dir.is_dir() else None,
            forbidden_case_tokens=forbidden_case_tokens,
        )
        if not skills_audit_res.get("ok"):
            for v in skills_audit_res.get("violations") or ("skills_audit_failed",):
                violations.append(f"skills_audit:{v}")

    # Track 1: Isolate dev_candidate controls completely from frozen_A1 / WORKBENCH.patch and verify independently on W0!
    # Security (R12 P0-1): NEVER trust paths or case_ids from untrusted scratch/RESEARCH_SUBMISSION.json!
    dev_cand_records: list[dict[str, Any]] = []
    dev_cand_dir = out_p / "dev_candidates"
    if dev_cand_dir.exists():
        shutil.rmtree(dev_cand_dir)
    raw_dev_cands = submission_note.get("dev_candidates") if isinstance(submission_note, dict) else None
    if isinstance(raw_dev_cands, list) and raw_dev_cands:
        allowed_dev_ids: set[str] | None = None
        if lab_root is not None:
            bind_p = Path(lab_root).resolve() / "private" / "PREFLIGHT_BINDING.json"
            if bind_p.is_file():
                try:
                    bind_doc = json.loads(bind_p.read_text(encoding="utf-8"))
                    allowed_dev_ids = set((bind_doc.get("dev_cases") or {}).keys())
                except Exception:
                    allowed_dev_ids = set()
            else:
                allowed_dev_ids = set()
        scratch_root_p = Path(scratch_dir).resolve() if scratch_dir is not None else None
        if scratch_root_p is None and lab_root is not None:
            cand_scr = (Path(lab_root).resolve() / "research_session" / "scratch").resolve()
            if cand_scr.is_dir():
                scratch_root_p = cand_scr

        dev_cand_dir.mkdir(parents=True, exist_ok=True)
        for idx_dc, dc in enumerate(raw_dev_cands):
            if not isinstance(dc, dict):
                violations.append(f"invalid_dev_candidate_entry:{idx_dc}")
                continue
            dc_cid = str(dc.get("case_id") or "").strip()
            if (
                not dc_cid
                or "/" in dc_cid
                or "\\" in dc_cid
                or ".." in dc_cid
                or Path(dc_cid).is_absolute()
                or not all(ch.isalnum() or ch in "._-" for ch in dc_cid)
            ):
                violations.append(f"unauthorized_dev_candidate_case_id:{dc_cid!r}")
                continue
            if allowed_dev_ids is not None and dc_cid not in allowed_dev_ids:
                violations.append(f"unauthorized_dev_candidate_case:{dc_cid!r}")
                continue
            src_npz_s = str(dc.get("controls_npz") or "").strip()
            if not src_npz_s:
                violations.append(f"missing_dev_candidate_controls_path:{dc_cid}")
                continue
            if scratch_root_p is None:
                violations.append(f"missing_trusted_scratch_dir_for_dev_candidate:{dc_cid}")
                continue
            try:
                src_npz = assert_path_within(scratch_root_p, src_npz_s)
            except Exception:
                violations.append(f"unauthorized_dev_candidate_path:{dc_cid}:{src_npz_s!r}")
                continue
            if src_npz.suffix.lower() != ".npz" or src_npz.is_symlink() or not src_npz.is_file():
                violations.append(f"invalid_dev_candidate_controls_file:{dc_cid}")
                continue

            dst_npz = assert_path_within(dev_cand_dir, f"{idx_dc:02d}_{dc_cid}_CONTROLS.npz")
            shutil.copy2(src_npz, dst_npz)
            c_sha = _sha256_file(dst_npz)
            rec_dc: dict[str, Any] = {
                "case_id": dc_cid,
                "controls_npz": str(dst_npz.resolve()),
                "controls_sha256": c_sha,
                "start_state_sha256": dc.get("start_state_sha256"),
                "native_step": dc.get("native_step"),
                "actual_window_s": dc.get("actual_window_s"),
                "reference_window_s": dc.get("reference_window_s"),
                "n_control_steps": dc.get("n_control_steps"),
                "scope": "local_branch_window",
                "full_clip_proven": False,
                "summary": str(dc.get("summary") or ""),
                "independent_replay": None,
            }
            if lab_root is not None:
                priv_cases_root = Path(lab_root).resolve() / "private" / "cases"
                priv_case_p = assert_path_within(priv_cases_root, f"{dc_cid}/CASE_PRIVATE.json")
                replay_out_dir = assert_path_within(dev_cand_dir, f"replay_{idx_dc:02d}_{dc_cid}")
                if priv_case_p.is_file():
                    from .judge import evaluate_submission_w0

                    rep_dc = evaluate_submission_w0(
                        private_case_json=priv_case_p,
                        controls_npz=dst_npz,
                        out_dir=replay_out_dir,
                        group="DEV_CAND",
                        skip_visual=True,
                    )
                    rec_dc["independent_replay"] = {
                        "physics_qualified": bool(rep_dc.get("physics_qualified")),
                        "horizon_complete": bool(rep_dc.get("horizon_complete")),
                        "max_valid_time_s": rep_dc.get("max_valid_time_s"),
                        "end_state_sha256": rep_dc.get("end_state_sha256"),
                        "validation_error": rep_dc.get("validation_error"),
                        "first_failure": rep_dc.get("first_failure"),
                        "replay_id": rep_dc.get("replay_id"),
                    }
            dev_cand_records.append(rec_dc)

    # Recompute gate_passed AFTER dev_candidate security audit; remove frozen dirs if a security violation fired!
    gate_passed = len(violations) == 0
    if not gate_passed:
        for d in (frozen_a1_dir, frozen_w1_dir):
            if d.exists():
                shutil.rmtree(d)

    # Track 3: Preserve ALL negative findings as first-class archived records (orthogonal to method_deliverable!)
    neg_dir = out_p / "negative_findings"
    if neg_dir.exists():
        shutil.rmtree(neg_dir)
    neg_finding_path: str | None = None
    neg_entries: list[dict[str, Any]] = []
    if isinstance(submission_note, dict):
        raw_nfs = submission_note.get("negative_findings")
        if isinstance(raw_nfs, list):
            # v3 orthogonal schema: authoritative negative_findings list (empty list = 0 negative findings; NEVER fall back to deliver=False!)
            for item in raw_nfs:
                if isinstance(item, Mapping):
                    neg_entries.append({
                        "summary": str(item.get("summary") or ""),
                        "findings": [str(f) for f in (item.get("findings") or ())],
                    })
        else:
            sub_track = str(submission_note.get("track") or "").lower()
            if submission_note.get("deliver") is False or sub_track == "negative_finding":
                m_blk = submission_note.get("method_deliverable")
                is_pure_withdrawal = isinstance(m_blk, Mapping) and m_blk.get("withdrawn") is True and sub_track == "method_workbench"
                if not is_pure_withdrawal:
                    neg_entries.append({
                        "summary": str(submission_note.get("summary") or ""),
                        "findings": [str(f) for f in (submission_note.get("findings") or ())],
                    })
    if neg_entries:
        neg_dir.mkdir(parents=True, exist_ok=True)
        nf_p = neg_dir / "NEGATIVE_FINDING.json"
        nf_p.write_text(
            json.dumps(
                {
                    "schema": "trajectory.research_negative_finding.v2",
                    "summary": neg_entries[-1]["summary"],
                    "findings": neg_entries[-1]["findings"],
                    "entries": neg_entries,
                    "private_desk_files": sorted(desk_manifest.keys()),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        neg_finding_path = str(nf_p.resolve())

    w0_sha = hashlib.sha256(json.dumps(base_manifest, sort_keys=True).encode("utf-8")).hexdigest()
    w1_sha = hashlib.sha256(
        json.dumps(wt_manifest if (gate_passed and has_w1_diff) else base_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()
    a1_sha = hashlib.sha256(json.dumps(delivered_a1_manifest, sort_keys=True).encode("utf-8")).hexdigest()
    non_empty_a1 = [rel for rel in delivered_a1_manifest if rel not in empty_delivered_assets]
    has_substantive_deliverable = bool(gate_passed and has_explicit_deliverable and (has_w1_diff or bool(non_empty_a1)))

    snap_doc = {
        "schema": "trajectory.research_snapshot.v2",
        "parent_commit": str(parent_commit),
        "parent_w0_tree_sha256": w0_sha,
        "gate_passed": gate_passed,
        "gate_violations": violations,
        "vocabulary_advisories": advisories,
        "hardcode_advisories": hardcode_advisories,
        "empty_delivered_assets": empty_delivered_assets,
        "requires_human_review": requires_human_review,
        "has_explicit_deliverable": bool(has_explicit_deliverable and gate_passed),
        "has_method_deliverable": bool(has_explicit_deliverable and gate_passed),
        "has_substantive_deliverable": has_substantive_deliverable,
        "has_dev_candidates": bool(dev_cand_records),
        "dev_candidates": dev_cand_records,
        "dev_candidates_dir": str(dev_cand_dir.resolve()) if dev_cand_records else None,
        "has_negative_findings": bool(neg_entries),
        "negative_findings_count": len(neg_entries),
        "negative_finding_path": neg_finding_path,
        "has_w1_diff": has_w1_diff,
        "has_a1_files": has_a1_files,
        "raw_worktree_has_diff": raw_has_wt_diff,
        "w0_tree_sha256": w0_sha,
        "w1_tree_sha256": w1_sha,
        "a1_tree_sha256": a1_sha,
        "changed_files": changed_files,
        "added_files": added_files,
        "deleted_files": deleted_files,
        "delivered_workbench_files": sorted((*changed_files, *added_files, *deleted_files)) if has_w1_diff else [],
        "new_numeric_constants": new_numeric_constants,
        "patch_path": str(patch_path),
        "patch_sha256": hashlib.sha256(patch_text.encode("utf-8")).hexdigest(),
        "frozen_a1_dir": str(frozen_a1_dir) if gate_passed else None,
        "frozen_w1_dir": str(frozen_w1_dir) if gate_passed else None,
        "a1_files": delivered_a1_manifest,
        "ext_l0_smoke": ext_l0_smoke_res,
        "prior_audit": prior_audit_res,
        "skills_audit": skills_audit_res,
        "private_desk_files": sorted(desk_manifest.keys()),
        "research_archive_dir": str(out_p / "research_archive"),
        "submission_note": submission_note,
    }
    snap_path = out_p / "RESEARCH_SNAPSHOT.json"
    snap_path.write_text(json.dumps(snap_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return snap_doc


__all__ = [
    "ALLOWED_NEW_WORKBENCH_PREFIX",
    "ALLOWED_WORKBENCH_FILES",
    "FORBIDDEN_DESK_SYMBOLS",
    "FORBIDDEN_RESEARCH_SYMBOLS",
    "audit_desk_python_file",
    "audit_workbench_source_file",
    "create_editable_worktree",
    "freeze_research_output",
]
