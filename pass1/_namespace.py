"""Federated Pass 1 namespace router (keeps pass1/_internal isolated from Pass 2)."""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys
import types

import core._namespace  # ensure Core federated finder is installed first

_PASS1_DIR = Path(__file__).resolve().parent
_INTERNAL_DIR = _PASS1_DIR / "_internal"
_REPO_ROOT = _PASS1_DIR.parent

_PASS1_PACKAGES: frozenset[str] = frozenset({
    "scene_adapter",
    "authoring_adapter",
    "geometry",
    "retarget",
    "intake",
    "recon",
    "frontend",
    "evaluation_adapter",
    "tools",
})

_STAGE3_REPAIR_MODULES: frozenset[str] = frozenset({
    "stage3_local",
    "stage3_execution",
    "stage3_fast_forward",
})

_EXCLUDED_TOP_MODULES: frozenset[str] = frozenset({"__init__", "_namespace"}) | _STAGE3_REPAIR_MODULES


def _discover_pass1_top_modules() -> frozenset[str]:
    return frozenset(
        py_path.stem
        for py_path in _PASS1_DIR.glob("*.py")
        if py_path.stem not in _EXCLUDED_TOP_MODULES and not py_path.stem.startswith("test_")
    )


_PASS1_TOP_MODULES: frozenset[str] = _discover_pass1_top_modules()

_PASS1_LIBRARY_MAP: dict[str, Path] = {
    "library.contact_retarget_28dof": _INTERNAL_DIR / "retarget_pass1_min.py",
    "library.hand_ik_solver": _INTERNAL_DIR / "hand_ik_min.py",
    "library.readonly_probe": _INTERNAL_DIR / "readonly_probe_min.py",
    "library.risk_lookahead": _INTERNAL_DIR / "risk_lookahead_min.py",
    "library.coupling_modes": _INTERNAL_DIR / "coupling_triage_min.py",
    "library.physical_probe_base": _INTERNAL_DIR / "physical_probe_base.py",
    "library.window_hand_ik": _INTERNAL_DIR / "window_hand_ik.py",
    "library.candidate_catalog": _INTERNAL_DIR / "candidate_catalog.py",
    "library.project_backend": _INTERNAL_DIR / "project_backend.py",
    "library.workflow": _INTERNAL_DIR / "workflow.py",
    "library.prepare": _INTERNAL_DIR / "prepare.py",
    "library.retarget": _INTERNAL_DIR / "retarget.py",
    "library.simulation": _INTERNAL_DIR / "simulation.py",
    "library.adapters.mano_fk": _INTERNAL_DIR / "mano_compat.py",
    "library.reused.mapping": _INTERNAL_DIR / "mocap_mapping.py",
    "library.reused.egodex": _INTERNAL_DIR / "reused" / "egodex.py",
    "library.reused.geometry": _INTERNAL_DIR / "reused" / "geometry.py",
    "library.reused.scaling": _INTERNAL_DIR / "reused" / "scaling.py",
}

_PASS1_OTHER_MAP: dict[str, Path] = {
    "evaluation_adapter.bind_reference": _INTERNAL_DIR / "bind_reference_min.py",
    "pipeline": _INTERNAL_DIR / "pipeline_budget_min.py",
    "trajectory_protocol.adoption": _INTERNAL_DIR / "adoption_min.py",
    "trajectory_protocol.tool_policy": _INTERNAL_DIR / "tool_policy_min.py",
    "trajectory_harness.repair.shadow_task_evaluator": _INTERNAL_DIR / "task_criteria_min.py",
    "trajectory_harness.repair.stage3_local": _PASS1_DIR / "stage3_local.py",
    "trajectory_harness.repair.stage3_execution": _PASS1_DIR / "stage3_execution.py",
    "trajectory_harness.repair.stage3_fast_forward": _PASS1_DIR / "stage3_fast_forward.py",
    "trajectory_harness.repair.diagnostic_primitives": _INTERNAL_DIR / "isolated_start_helpers.py",
    "trajectory_harness.repair.verified_commit": _INTERNAL_DIR / "isolated_start_helpers.py",
    "trajectory_harness.repair.admission": _INTERNAL_DIR / "isolated_start_helpers.py",
    "trajectory_harness.repair.release": _INTERNAL_DIR / "isolated_start_helpers.py",
    "trajectory_harness.pi_tools.service": _INTERNAL_DIR / "isolated_start_helpers.py",
    "trajectory_harness.pi_tools.wb_native_eval": _INTERNAL_DIR / "isolated_start_helpers.py",
    "trajectory_harness.pi_tools.wb_compile": _INTERNAL_DIR / "isolated_start_helpers.py",
    "trajectory_harness.pi_tools.window_workbench": _INTERNAL_DIR / "isolated_start_helpers.py",
    "_internal.wrist_constraints": _INTERNAL_DIR / "wrist_constraints.py",
    "_internal.retarget_pass1_min": _INTERNAL_DIR / "retarget_pass1_min.py",
}


class _EmptyPkgLoader(importlib.abc.Loader):
    def __init__(self, paths: list[str]):
        self._paths = paths

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__package__ = spec.name
        m.__path__ = list(self._paths)
        return m

    def exec_module(self, module):
        return None


class _AliasToPass1Loader(importlib.abc.Loader):
    """Route legacy top-level Pass 1 names to the exact `pass1.*` module object."""

    def __init__(self, target_name: str):
        self._target_name = target_name
        self._orig_spec = None

    def create_module(self, spec):
        mod = importlib.import_module(self._target_name)
        self._orig_spec = getattr(mod, "__spec__", None)
        if hasattr(mod, "__path__") and spec.submodule_search_locations is None:
            spec.submodule_search_locations = list(mod.__path__)
        return mod

    def exec_module(self, module):
        if self._orig_spec is not None:
            module.__spec__ = self._orig_spec
        return None


def _spec_for_file(fullname: str, file_path: Path):
    loader = importlib.machinery.SourceFileLoader(fullname, str(file_path))
    return importlib.util.spec_from_file_location(fullname, str(file_path), loader=loader)


def _pass1_target_exists(target_fullname: str) -> tuple[bool, bool]:
    """Return ``(exists, is_package)`` for a ``pass1.*`` dotted module/package name."""
    rel_parts = target_fullname.split(".")[1:]
    rel = _PASS1_DIR.joinpath(*rel_parts)
    if rel.is_dir():
        return True, True
    if rel.with_suffix(".py").is_file():
        return True, False
    return False, False


class _Pass1Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        if fullname in _PASS1_LIBRARY_MAP:
            return _spec_for_file(fullname, _PASS1_LIBRARY_MAP[fullname])
        if fullname == "library.adapters":
            return importlib.util.spec_from_loader(fullname, _EmptyPkgLoader([str(_INTERNAL_DIR)]), is_package=True)
        if fullname == "library.reused":
            return importlib.util.spec_from_loader(fullname, _EmptyPkgLoader([str(_INTERNAL_DIR / "reused")]), is_package=True)
        if fullname == "trajectory_harness.pi_tools":
            return importlib.util.spec_from_loader(fullname, _EmptyPkgLoader([str(_INTERNAL_DIR)]), is_package=True)
        if fullname == "_internal":
            return importlib.util.spec_from_loader(fullname, _EmptyPkgLoader([str(_INTERNAL_DIR)]), is_package=True)
        if fullname in _PASS1_OTHER_MAP:
            return _spec_for_file(fullname, _PASS1_OTHER_MAP[fullname])
        if fullname in _STAGE3_REPAIR_MODULES:
            return importlib.util.spec_from_loader(
                fullname,
                _AliasToPass1Loader(f"trajectory_harness.repair.{fullname}"),
                is_package=False,
            )

        # Unify bare Pass 1 names (scene_adapter.*, authoring_adapter.*, etc.) with pass1.<name> singletons.
        top = fullname.split(".", 1)[0]
        if top in _PASS1_PACKAGES or fullname in _PASS1_TOP_MODULES:
            target_name = f"pass1.{fullname}"
            exists, is_pkg = _pass1_target_exists(target_name)
            if exists:
                loader = _AliasToPass1Loader(target_name)
                if is_pkg:
                    sub_dir = _PASS1_DIR.joinpath(*fullname.split("."))
                    spec = importlib.util.spec_from_loader(fullname, loader, is_package=True)
                    spec.submodule_search_locations = [str(sub_dir)]
                    return spec
                return importlib.util.spec_from_loader(fullname, loader, is_package=False)

        # Share measurement_adapter.* submodules (except frozen export_original_reset) with pass1.measurement_adapter.*
        if fullname.startswith("measurement_adapter.") and fullname != "measurement_adapter.export_original_reset":
            target_name = f"pass1.{fullname}"
            exists, is_pkg = _pass1_target_exists(target_name)
            if exists:
                return importlib.util.spec_from_loader(fullname, _AliasToPass1Loader(target_name), is_package=is_pkg)

        return None


_PASS1_FINDER = _Pass1Finder()


def _purge_core_shim_shadows() -> None:
    """Remove any fallback Core shims loaded before `pass1` was imported."""
    shim_prefixes = ("scene_adapter", "contact_surfaces", "library.coupling_modes", "core.sim.coupling_modes")
    for mod_name in list(sys.modules):
        if not (mod_name in shim_prefixes or mod_name.startswith("scene_adapter.")):
            continue
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = str(getattr(mod, "__file__", "")).replace("\\", "/")
        if getattr(mod, "_IS_CORE_SHIM", False) or "core/shims/" in mod_file:
            sys.modules.pop(mod_name, None)


def build_pass1_pythonpath(
    primary_root: str | Path | None = None,
    existing_pythonpath: str | None = None,
) -> str:
    """Build a deduplicated PYTHONPATH pairing a Pass 1 root with its owning repo root.

    Pass 1 subprocesses (for example `python -B -m pass1.retarget.sharpa`) run with
    `primary_root` set to `<release>/pass1`, while `scene_adapter.adapter` also
    imports top-level packages from `<release>` (such as `hardware.profile_loader`).
    The owning parent directory is paired ONLY when `primary_root` is a Pass 1
    tree (`scene_adapter/` or `retarget/` present) whose parent owns `hardware/`
    or `core/`, preserving strict release isolation across checkouts.
    """
    entries: list[str] = []
    seen_keys: set[str] = set()

    def _add(raw: str | Path | None) -> None:
        if raw is None:
            return
        text = str(raw).strip()
        if not text:
            return
        norm = os.path.normpath(text)
        p = Path(norm)
        dedup_key = str(p.resolve()) if p.exists() else norm
        if dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        entries.append(norm)

    if primary_root is not None:
        if isinstance(primary_root, str):
            raw_items: list[str | Path] = [
                part.strip() for part in primary_root.split(os.pathsep) if part.strip()
            ]
        else:
            raw_items = [primary_root] if str(primary_root).strip() else []
        for item in raw_items:
            raw_primary = Path(item)
            resolved = raw_primary.resolve()
            # Always emit absolute path for relative inputs (never leak "." across cwd changes).
            _add(raw_primary if raw_primary.is_absolute() else resolved)
            is_pass1_tree = (resolved / "scene_adapter").is_dir() or (resolved / "retarget").is_dir()
            parent = resolved.parent
            if is_pass1_tree and ((parent / "hardware").is_dir() or (parent / "core").is_dir()):
                _add(parent)
    else:
        _add(_PASS1_DIR)
        _add(_REPO_ROOT)

    if existing_pythonpath:
        for part in str(existing_pythonpath).split(os.pathsep):
            _add(part)

    return os.pathsep.join(entries)


def install_pass1_namespace() -> None:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    # Do NOT insert _PASS1_DIR into sys.path; route bare Pass 1 names to pass1.* singletons via _PASS1_FINDER.
    if _PASS1_FINDER in sys.meta_path:
        sys.meta_path.remove(_PASS1_FINDER)
    sys.meta_path.insert(0, _PASS1_FINDER)
    _purge_core_shim_shadows()
    # Attach LOOP_POLICY to trajectory_protocol.schemas when pass1 loads.
    import trajectory_protocol.schemas as _tps
    if not hasattr(_tps, "LOOP_POLICY"):
        from pass1._internal.isolated_start_helpers import LOOP_POLICY
        _tps.LOOP_POLICY = LOOP_POLICY


install_pass1_namespace()
