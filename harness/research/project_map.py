"""Dynamic ``PROJECT.md`` generator and clean read-only ``source/`` exporter for autonomous research."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import shutil
from typing import Any

# Public read-only source directories exported into ``source/``.
# Security invariant: NEVER export anti-cheat/audit/judge/loop code (harness/research/, verifier/, cli/, pi/),
# nor .git, .runs, dist, credentials, or private tests — researchers must not read gate regexes or judge rubrics.
PUBLIC_SOURCE_SUBDIRS: tuple[str, ...] = (
    "workbench",
    "hardware",
    "core",
    "harness",
)
_EXCLUDED_SUBPATHS: frozenset[str] = frozenset({
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".git",
    "tests",
})
_EXCLUDED_RELATIVE_PREFIXES: tuple[str, ...] = (
    "harness/research/",
    "harness/verifier.py",
)


def _compact_ast_args(args: ast.arguments) -> str:
    """Format AST function arguments concisely (drop leading self/cls and verbose type annotations)."""
    def _strip(arg: ast.arg) -> ast.arg:
        return ast.arg(arg=arg.arg, annotation=None, type_comment=None)

    posonly = [_strip(a) for a in args.posonlyargs]
    pos = [_strip(a) for a in args.args]
    if posonly and posonly[0].arg in ("self", "cls"):
        posonly = posonly[1:]
    elif not posonly and pos and pos[0].arg in ("self", "cls"):
        pos = pos[1:]
    stripped = ast.arguments(
        posonlyargs=posonly,
        args=pos,
        vararg=_strip(args.vararg) if args.vararg else None,
        kwonlyargs=[_strip(a) for a in args.kwonlyargs],
        kw_defaults=list(args.kw_defaults),
        kwarg=_strip(args.kwarg) if args.kwarg else None,
        defaults=list(args.defaults),
    )
    return ast.unparse(stripped)


def _public_method_signatures(cls: type) -> list[str]:
    out: list[str] = []
    for name, member in inspect.getmembers(cls):
        if name.startswith("_"):
            continue
        if inspect.isfunction(member) or inspect.ismethod(member):
            try:
                raw_sig = inspect.signature(member)
                params = [
                    p.replace(annotation=inspect.Parameter.empty)
                    for i, p in enumerate(raw_sig.parameters.values())
                    if not (i == 0 and p.name in ("self", "cls"))
                ]
                sig = str(inspect.Signature(parameters=params))
            except (TypeError, ValueError):
                sig = "(...)"
            out.append(f"`{name}{sig}`")
    return sorted(out)


def _list_package_files(repo_root: Path, subdirs: tuple[str, ...]) -> list[str]:
    rels: list[str] = []
    for sub in subdirs:
        base = repo_root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if any(part in _EXCLUDED_SUBPATHS for part in p.parts):
                continue
            if p.is_symlink() or not p.is_file():
                continue
            if p.suffix.lower() not in (".py", ".mjs", ".js", ".json", ".md"):
                continue
            rel = p.relative_to(repo_root).as_posix()
            if any(rel.startswith(pref) for pref in _EXCLUDED_RELATIVE_PREFIXES):
                continue
            rels.append(rel)
    return rels


def _metered_eval_native_signature() -> str:
    """Return the exact metered ``ctx.eval_native`` signature enforced by ``harness.research._worker``."""
    return "`eval_native(X, window_s=None, stop_on_failure=True, *, max_workers=None, ids=None, label=None, top_k_materialize=8)`"


def _is_property_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Name):
        return dec.id in ("property", "cached_property")
    if isinstance(dec, ast.Attribute):
        return dec.attr in ("property", "cached_property")
    return False


def _ast_class_method_signatures(py_path: Path, class_name: str) -> list[str] | None:
    """Safely extract public callable method signatures for ``class_name`` via AST (skipping @property)."""
    if not py_path.is_file():
        return None
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            sigs: list[str] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                    if any(_is_property_decorator(d) for d in item.decorator_list):
                        continue
                    arg_str = _compact_ast_args(item.args)
                    sigs.append(f"`{item.name}({arg_str})`")
            return sorted(sigs)
    return None


def generate_project_map(
    repo_root: str | Path,
    *,
    commit_id: str = "",
    workbench_root: str | Path | None = None,
) -> str:
    """Build a concise, live, unbiased ``PROJECT.md`` matching the actual loaded workbench version."""
    root = Path(repo_root).resolve()
    wb_override = Path(workbench_root).resolve() if workbench_root is not None else None
    from harness.research.machine_card import (
        ALLOWED_CARD_TOP_KEYS,
        ALLOWED_METHOD_KEYS,
        DEFAULT_MAX_INJECTED_CARD_BYTES,
        MACHINE_CARD_SCHEMA,
    )
    from workbench.candidate import Candidate
    from workbench.context import WorkbenchContext
    from workbench.kin_api import KinematicsWorkbenchAPI

    ctx_methods_raw = (
        _ast_class_method_signatures(wb_override / "workbench" / "context.py", "WorkbenchContext")
        if wb_override is not None
        else None
    ) or _public_method_signatures(WorkbenchContext)
    ctx_methods = [
        (_metered_eval_native_signature() if m.startswith("`eval_native(") else m)
        for m in ctx_methods_raw
    ]
    kin_methods = (
        _ast_class_method_signatures(wb_override / "workbench" / "kin_api.py", "KinematicsWorkbenchAPI")
        if wb_override is not None
        else None
    ) or _public_method_signatures(KinematicsWorkbenchAPI)
    cand_methods = (
        _ast_class_method_signatures(wb_override / "workbench" / "candidate.py", "Candidate")
        if wb_override is not None
        else None
    ) or _public_method_signatures(Candidate)
    files_list = _list_package_files(root, PUBLIC_SOURCE_SUBDIRS)
    if wb_override is not None and (wb_override / "workbench").is_dir():
        non_wb = [f for f in files_list if not f.startswith("workbench/")]
        wb_override_files = _list_package_files(wb_override, ("workbench",))
        files_list = sorted(set(non_wb) | set(wb_override_files))

    wb_files = [f for f in files_list if f.startswith("workbench/")]
    hw_files = [f for f in files_list if f.startswith("hardware/")]
    core_files = [f for f in files_list if f.startswith("core/")]
    harness_files = [f for f in files_list if f.startswith("harness/")]

    kin_method_names = [f"`{sig[1:].split('(', 1)[0]}`" for sig in kin_methods]
    lines = [
        "# Project Map (`spline-rpc-clean`)",
        "",
        f"- **Source revision**: `{commit_id or 'working-tree'}`",
        f"- **Exported public files**: `{len(files_list)}` (read-only under `source/`)",
        "",
        "## Quick Start & Unified Help Entry",
        "",
        "- **Unified on-demand API & troubleshooting lookup**: after `ctx = lab.fork(cid)`, call `print(ctx.help())`, `print(ctx.help('kin/'))`, `print(ctx.help('core/row'))`, or `print(ctx.help(search='candidate_id'))`.",
        "- **`KinematicsWorkbenchAPI` (`ctx.kin`)**: " + ", ".join(kin_method_names) + " (full signatures below or via `ctx.help('kin/<name>')`).",
        "",
        "## Minimal Runnable Example",
        "",
        "```python",
        "print('budget:', lab.budget_status())",
        "cid = lab.list_cases()[0]",
        "info = lab.open(cid)",
        "ctx = lab.fork(cid)",
        "c0 = ctx.from_dense(**info['draft_controls'])",
        "br = ctx.eval_native(c0, stop_on_failure=False)",
        "r0 = br.rows[0]",
        "print(cid, r0.cid, r0.qualified, r0.max_valid_time_s, r0.first_failure)",
        "# Native-resolution RGB vs Stage3 vs Sim close-up (auto-delivered to your turn):",
        "ctx.show(r0, times_s='fail', compare=('rgb', 'staged', 'sim'), scale='contact_closeup')",
        "```",
        "",
        "## Architecture Flow",
        "",
        "```text",
        "Human RGB / Mocap",
        "  -> Pass 1: scene, hand & object reference tracks, camera, interaction contract, formal_reset",
        "  -> Pass 2: host Pi runs Solver; compute side runs MuJoCo physics & authoritative ledger",
        "       python -> ctx observe / program / synthesize candidates / eval_native / inspect feedback",
        "       commit / rewind / finish",
        "  -> Independent unassisted replay from formal_reset",
        "  -> Frozen physics final review + independent demonstration-fidelity visual review",
        "",
        "Authorized dev materials (this lab)",
        "  -> Read source/ & history/ -> optionally materialize dynamic dev branches from verified checkpoints",
        "  -> Fork isolated dev branches -> edit worktree/ or desk/ -> run metered experiments",
        "  -> Explicitly submit dev candidates, method/workbench edits, or negative findings via lab.submit(...)",
        "```",
        "",
        "## Mounted Workspace Roots (`files.*`)",
        "",
        "- `source/` (read-only): exported public source tree and this `PROJECT.md`.",
        "- `history/` (read-only): authorized development trajectories, logs (`HISTORY_INDEX.json`, `SOLVER_EVENTS.jsonl`, `BRANCHES.json`, `BATCHES_INDEX.jsonl`, `checkpoints/*.npz`, `key_controls/*.npz`), and (when exported) cross-task physical trajectories under `history/physical_corpus/PHYSICAL_PANORAMA.json` and `history/physical_corpus/CORPUS_INDEX.json`.",
        "- `worktree/` (read/write in research mode): isolated copy of `workbench/` loaded by fresh subprocess turns.",
        "- `desk/` (read/write private persistent): your notes, analysis scripts, arrays (`.npz`), and reusable helper modules.",
        "  Private files stay private unless explicitly selected via `lab.submit(include=[...], ...)`.",
        "- `scratch/` (read/write per-turn temp): fork outputs, rendered sheets, plots (attach via `lab.attach_image`).",
        "",
        "## Key Code Navigation",
        "",
        f"- **Workbench (`workbench/`, {len(wb_files)} files)**: " + ", ".join(f"`{f}`" for f in wb_files),
        f"- **Embodiment & Hardware (`hardware/`, {len(hw_files)} files)**: " + ", ".join(f"`{f}`" for f in hw_files[:12]),
        f"- **Simulation & Frozen Contracts (`core/`, {len(core_files)} files)**: `core/sim/bimanual.py`, `core/sim/command_plan.py`, `core/sim/bimanual_replay.py`, `core/frozen/{{export_original_reset,phase_interactions,final_review}}.py`",
        f"- **Runtime Execution Harness (`harness/`, {len(harness_files)} files)**: `harness/native_contract_eval.py`, `harness/service.py`",
        "",
        "## Live Public Signatures (Research Sandbox)",
        "",
        "- **`lab` sandbox API**: `lab.list_cases()`, `lab.open(case_id)`, `lab.fork(case_id)`, `lab.budget_status()`, `lab.submit(ref=None, *, include=None, include_workbench=None, deliver=True, track=None, case_id=None, summary='', findings=())`, `lab.attach_image(rel_path, *, caption='')`",
        "- **`files` sandbox API**: `list`, `read`, `read_lines`, `write`, `exists`, `stat`, `search(rel_path, pattern, *, max_hits=50, limit=None, regex=False)`, `read_npz`, `write_npz`, `write_image(rel_path, array)` (write custom PNG/JPEG visualizations under `desk/` or `scratch/` and inspect them via `lab.attach_image`).",
        "- **Visual inspection primitives on `ctx` (use native close-ups before diagnosing contact/posture from scalar drift alone)**:",
        "  - `ctx.show(ref=None, times_s=..., compare=('rgb', 'staged', 'sim'), focus='auto'|'left'|'right', scale='contact_closeup'|'manipulation'|'wide')`: **fastest 1-line native-resolution RGB vs staged vs sim close-up**; rendered comparison sheets are **automatically attached to your turn output** (no manual image assembly or `attach_image` needed).",
        "  - `ctx.read_rgb(t_s)`: returns native-resolution demonstration RGB `uint8 (H,W,3)` plus exact per-frame `K` (`3x3`), `T_world_camera` (`4x4`, OpenCV RDF), `T_camera_world`, `source_pts_s`, `frame_index` (for custom quantitative vision/overlay scripts).",
        "  - `ctx.render_sim(ref=None, t_s=0.0, *, lookat=None, distance=None, azimuth=None, elevation=None, fovy=None, cam_pose=None, K=None, width=640, height=480, collision=False, headlight_gain=None, brightness_gain=None, staged=False)`: free-viewpoint offscreen render on an isolated MuJoCo copy (never mutates `ctx` physics state); save custom plots via `files.write_image` + `lab.attach_image`.",
        "- **Dual-reference wrist telemetry**: `eval_native` telemetry reports both `wrist_drift_vs_pass1` (`reference_source='stage3_retarget'`) and `wrist_drift_vs_video` (`reference_source='raw_video'`) with peak timestamps.",
        "- **`WorkbenchContext` (metered inside lab)**: " + ", ".join(ctx_methods),
        "- **`KinematicsWorkbenchAPI` (`ctx.kin`) full signatures**: " + ", ".join(kin_methods),
        "- **Note on metered `ctx.eval_native`**: Omit `max_workers` by default so the host applies its configured worker pool (positive integers are accepted and capped by the host `native_workers` budget). Before each MuJoCo call, `[meter]` prints exact planned vs remaining simulation steps.",
        "- **`Candidate`**: " + ", ".join(cand_methods),
        "",
        "## Cross-Turn Code Reuse & Sandbox Rules",
        "",
        "- Every Python turn runs in a fresh isolated process. In-memory variables do NOT persist across turns.",
        "- **Legal cross-turn reuse**: save reusable helper code to `desk/<module_name>.py` (no leading underscore) using `files.write('desk/my_helper.py', ...)` and `import my_helper` in later turns (automatically AST-audited). Or edit whitelisted `worktree/workbench/{kin_api.py,_kin_comotion.py,_kin_contact_ik.py,_kin_contact_bridge.py,_kin_axial_gait.py,_kin_polish.py,_kin_ilc.py,kinematics_math.py,_stability_diag.py,_meta_cards.py,contact_diff.py,_research_*.py}`.",
        "- **Blocked by sandbox**: `open()`, `exec()`, `eval()`, `compile()`, `globals()`, `locals()`, `os`, `sys`, `subprocess`, private `_` attribute access, and direct unmetered `mj_step` on `ctx`.",
        "- **Dynamic dev branching**: to fork from any verified checkpoint, historical branch, or intermediate step (or re-integrate after editing upstream controls), use the host action `{\"action\": \"materialize_case\", \"base_case_id\": \"...\", \"branch_ref\": \"base|checkpoint:<id>|execution:<id>|batch:<batch>/<cand>\", \"start_step\": ..., \"end_reference_time_s\": ...}` (optional `upstream_controls_rel` / `draft_controls_rel` under `desk/` or `scratch/`).",
        "- **Three-track submission (`lab.submit`)**:",
        "  1. `track='dev_candidate'` (pass `ref=<Candidate|RolloutResult|dense_dict>`, `case_id=...`): saves a replayable local-window control for this dev video without leaking into `frozen_A1`/`WORKBENCH.patch`.",
        "  2. `track='method_workbench'` (pass `include=[...]`, `include_workbench=True`): freezes generalizable desk assets and workbench edits for independent cold-start evaluation.",
        f"     - Optional `desk/A1_CARD.json` (`<= {int(DEFAULT_MAX_INJECTED_CARD_BYTES)}` B): if included, MUST use `schema={MACHINE_CARD_SCHEMA!r}`, top-level keys subset of `{sorted(ALLOWED_CARD_TOP_KEYS)}`, and `methods[i]` keys subset of `{sorted(ALLOWED_METHOD_KEYS)}` (omit `A1_CARD.json` to auto-generate signatures).",
        "  3. `track='negative_finding'` (`deliver=False`, `summary=...`, `findings=[...]`): archives evidenced negative results.",
        "",
        "## Units, Coordinates & Dual Clocks",
        "",
        "- Positions in world meters (`<f4` in `CONTROLS.npz`); rotations as unit quaternions `wxyz` (`atol=2e-7`); actuator targets in model joint/tendon units (`<f4`).",
        "- Strict `T` control rows (`actuator_target`, `wrist_position_world_m`, `wrist_quaternion_wxyz`) paired with `T + 1` `<f8` clocks (`actual_time_s` strictly increasing, `reference_time_s` non-decreasing).",
        "- Read embodiment details (hand count, joint names, ranges, kinematic chains) dynamically from `ctx.meta` and `ctx.model`; never hardcode one robot morphology.",
        "",
    ]
    return "\n".join(lines)


def export_readonly_source_view(
    repo_root: str | Path,
    dest_dir: str | Path,
    *,
    commit_id: str = "",
    workbench_root: str | Path | None = None,
) -> dict[str, Any]:
    """Export a clean, credential-free read-only ``source/`` directory whose ``workbench/`` & ``PROJECT.md`` match ``workbench_root``."""
    src_root = Path(repo_root).resolve()
    wb_override = Path(workbench_root).resolve() if workbench_root is not None else None
    dst = Path(dest_dir).resolve()
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    rels = _list_package_files(src_root, PUBLIC_SOURCE_SUBDIRS)
    manifest: dict[str, str] = {}
    for rel in rels:
        if wb_override is not None and rel.startswith("workbench/"):
            continue
        src_f = src_root / rel
        dst_f = dst / rel
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)
        manifest[rel] = hashlib.sha256(dst_f.read_bytes()).hexdigest()

    if wb_override is not None and (wb_override / "workbench").is_dir():
        for rel in _list_package_files(wb_override, ("workbench",)):
            src_f = wb_override / rel
            dst_f = dst / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            manifest[rel] = hashlib.sha256(dst_f.read_bytes()).hexdigest()

    proj_md = generate_project_map(src_root, commit_id=commit_id, workbench_root=wb_override)
    proj_path = dst / "PROJECT.md"
    proj_path.write_text(proj_md, encoding="utf-8")
    manifest["PROJECT.md"] = hashlib.sha256(proj_path.read_bytes()).hexdigest()

    tree_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
    meta = {
        "schema": "trajectory.research_source_view.v1",
        "commit_id": commit_id or "working-tree",
        "file_count": len(manifest),
        "tree_sha256": tree_sha,
        "project_map_path": str(proj_path),
    }
    (dst / "SOURCE_MANIFEST.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


__all__ = ["export_readonly_source_view", "generate_project_map"]
