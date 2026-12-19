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
    ALLOWED_IMPORTS as _SANDBOX_ALLOWED_IMPORTS,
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
    "workbench/kin_api.py",
    "workbench/kinematics_math.py",
    "workbench/_stability_diag.py",
    "workbench/_meta_cards.py",
    "workbench/contact_diff.py",
})
ALLOWED_NEW_WORKBENCH_PREFIX = "workbench/_research_"
# Explicit whitelist of same-package relative imports allowed inside editable workbench/*.py modules.
_ALLOWED_WB_REL_MODULES: frozenset[str] = frozenset({
    "",
    "candidate",
    "kinematics_math",
    "kin_api",
    "_kin_comotion",
    "_kin_hand_geom",
    "_stability_diag",
    "_meta_cards",
    "contact_diff",
})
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
    "_resolve_mocap_slot",
    "_window_ramp_weights",
    "_as_iterable",
    "_first_nonempty",
})
# Strict import whitelist for audited workbench & desk Python modules (bare 'workbench' and 'types' excluded!).
ALLOWED_RESEARCH_IMPORTS: frozenset[str] = frozenset(
    set(_SANDBOX_ALLOWED_IMPORTS)
    | {
        "__future__",
        "workbench.candidate",
        "workbench.kinematics_math",
        "workbench.kin_api",
        "workbench._kin_comotion",
        "workbench._kin_hand_geom",
        "workbench._stability_diag",
        "workbench._meta_cards",
        "workbench.contact_diff",
        "hardware.arm_hand_kinematics",
    }
)
_INPLACE_MUTATION_METHODS: frozenset[str] = frozenset({
    "fill",
    "put",
    "itemset",
    "resize",
    "sort",
    "partition",
    "byteswap",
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

    # Fixed-point alias propagation for any <var>.data (catches d = c.data; d2 = d; q = d2.qpos; ...)
    ctx_data_aliases: set[str] = set()
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            val_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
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

    def _unparse(n: ast.AST) -> str:
        return ast.unparse(n) if hasattr(ast, "unparse") else ""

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
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _INPLACE_MUTATION_METHODS:
                recv_src = _unparse(node.func.value)
                if _targets_ctx_data(recv_src):
                    items.append((
                        f"mutates_ctx_data_method|{recv_src}.{node.func.attr}|{_unparse(node)}",
                        f"mutates_ctx_data_method:{rel_posix}:{node.lineno}:{recv_src}.{node.func.attr}",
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
) -> dict[str, Any]:
    """Run desk-tier security AST audit (allows metered eval_native & private mj_step; blocks OS/escape)."""
    return _audit_python_ast_and_vocab(
        rel_posix,
        source_text,
        base_text="",
        allow_relative_imports=False,
        check_full_vocab=False,
        tier="desk",
        allowed_desk_modules=allowed_desk_modules,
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


def _scan_hardcode_advisories(rel_path: str, source_text: str) -> list[str]:
    """Non-blocking static advisory flagging likely single-clip hardcoded indices or batch/entity IDs."""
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
    from .prior_audit import audit_build_prior_source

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
        has_smoke_targets = any(
            p.is_file() and not p.is_symlink() and (
                (p.suffix == ".py" and not p.stem.startswith("_") and p.stem not in _NON_RUNTIME_BUNDLE_SCRIPTS)
                or p.name == "A1_CARD.json"
            )
            for p in frozen_a1_dir.iterdir()
        )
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
                    "--workbench-root",
                    str(frozen_w1_dir),
                    "--result-fd",
                    str(w_fd),
                ]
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
