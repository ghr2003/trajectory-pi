"""Federated namespace router for Core frozen modules, sim kernel, and shims.

Guarantees:
1. Zero modification to byte-frozen files.
2. Zero reverse imports from workbench/, harness/service, or pass1/.
3. Fallback scene_adapter/contact_surfaces shims activate ONLY when pass1/ is absent.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
import types

_CORE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CORE_DIR.parent
_FROZEN_DIR = _CORE_DIR / "frozen"
_SIM_DIR = _CORE_DIR / "sim"
_REVIEW_DIR = _CORE_DIR / "review"
_SHIMS_DIR = _CORE_DIR / "shims"
_PASS1_DIR = _REPO_ROOT / "pass1"

_SIM_MODULES = frozenset({
    "bimanual", "bimanual_replay", "bimanual_clock", "command_plan", "common",
    "geometry_oracle", "model", "observations", "wrist_wrench", "contact_tracking",
    "object_contacts", "collision_pairs", "work_part_review", "model_meta",
})
_LIBRARY_SHIMS = frozenset({"coupling_modes", "reference_tracking", "contact_surfaces"})
_REPAIR_SHIMS = frozenset({"service", "protocol", "files", "common", "timing", "scheduler", "events"})
_PROTOCOL_SHIMS = frozenset({
    "errors", "bindings", "validation", "intervals", "generators",
    "commands", "metrics", "schemas", "scene_identity",
})


def _pass1_active() -> bool:
    if "pass1" in sys.modules or "pass1.scene_adapter" in sys.modules:
        return True
    try:
        p1 = _PASS1_DIR.resolve()
        for entry in sys.path:
            if entry and Path(entry).resolve() == p1:
                return True
    except OSError:
        pass
    return False


class _VirtualPackageLoader(importlib.abc.Loader):
    def __init__(self, search_paths: list[str], *, is_shim: bool = False):
        self._search_paths = search_paths
        self._is_shim = is_shim

    def create_module(self, spec):
        mod = types.ModuleType(spec.name)
        mod.__package__ = spec.name
        mod.__path__ = list(self._search_paths)
        if self._is_shim:
            mod._IS_CORE_SHIM = True
        return mod

    def exec_module(self, module):
        return None


def _file_spec(fullname: str, file_path: Path, *, is_package: bool = False):
    loader = importlib.machinery.SourceFileLoader(fullname, str(file_path))
    sub_locs = [str(file_path.parent)] if is_package else None
    return importlib.util.spec_from_file_location(
        fullname, str(file_path), loader=loader, submodule_search_locations=sub_locs
    )


def _pkg_spec(fullname: str, search_paths: list[str], *, is_shim: bool = False):
    return importlib.util.spec_from_loader(
        fullname, _VirtualPackageLoader(search_paths, is_shim=is_shim), is_package=True
    )


class _CoreFederatedFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        # 1. trajectory_harness.repair.* & trajectory_harness.common
        if fullname == "trajectory_harness":
            return _pkg_spec(fullname, [str(_SHIMS_DIR / "repair_min")])
        if fullname == "trajectory_harness.common":
            return _file_spec(fullname, _SHIMS_DIR / "repair_min" / "common.py")
        if fullname == "trajectory_harness.repair":
            return _pkg_spec(fullname, [str(_FROZEN_DIR), str(_SHIMS_DIR / "repair_min")])
        if fullname == "trajectory_harness.repair.final_review":
            return _file_spec(fullname, _FROZEN_DIR / "final_review.py")
        if fullname.startswith("trajectory_harness.repair."):
            sub = fullname.removeprefix("trajectory_harness.repair.")
            if sub in _REPAIR_SHIMS:
                return _file_spec(fullname, _SHIMS_DIR / "repair_min" / f"{sub}.py")

        # 2. library.*
        if fullname == "library":
            return _pkg_spec(fullname, [str(_FROZEN_DIR), str(_SIM_DIR), str(_REVIEW_DIR), str(_SHIMS_DIR / "library_min")])
        if fullname == "library.phase_interactions":
            return _file_spec(fullname, _FROZEN_DIR / "phase_interactions.py")
        if fullname == "library.review_triptych":
            return _file_spec(fullname, _REVIEW_DIR / "review_triptych.py")
        if fullname.startswith("library."):
            sub = fullname.removeprefix("library.")
            if sub in _SIM_MODULES:
                return _file_spec(fullname, _SIM_DIR / f"{sub}.py")
            if sub in _LIBRARY_SHIMS:
                return _file_spec(fullname, _SHIMS_DIR / "library_min" / f"{sub}.py")

        # 2b. Support direct `core.sim.*` & `core.frozen.*` imports whose modules use relative `.` imports
        if fullname == "core.sim.phase_interactions":
            return _file_spec(fullname, _FROZEN_DIR / "phase_interactions.py")
        if fullname == "core.sim.review_triptych":
            return _file_spec(fullname, _REVIEW_DIR / "review_triptych.py")
        if fullname.startswith("core.sim."):
            sub = fullname.removeprefix("core.sim.")
            if sub in _LIBRARY_SHIMS:
                return _file_spec(fullname, _SHIMS_DIR / "library_min" / f"{sub}.py")
        if fullname.startswith("core.frozen."):
            sub = fullname.removeprefix("core.frozen.")
            if sub in _REPAIR_SHIMS:
                return _file_spec(fullname, _SHIMS_DIR / "repair_min" / f"{sub}.py")

        # 3. measurement_adapter.export_original_reset (frozen)
        if fullname == "measurement_adapter":
            paths = [str(_FROZEN_DIR)]
            if _pass1_active() and (_PASS1_DIR / "measurement_adapter").is_dir():
                paths.insert(0, str(_PASS1_DIR / "measurement_adapter"))
            return _pkg_spec(fullname, paths)
        if fullname == "measurement_adapter.export_original_reset":
            return _file_spec(fullname, _FROZEN_DIR / "export_original_reset.py")
        if fullname.startswith("measurement_adapter.") and _pass1_active():
            sub = fullname.removeprefix("measurement_adapter.")
            cand = _PASS1_DIR / "measurement_adapter" / f"{sub}.py"
            if cand.is_file():
                return _file_spec(fullname, cand)

        # 4. trajectory_protocol.*
        if fullname == "trajectory_protocol":
            return _file_spec(fullname, _SHIMS_DIR / "protocol" / "__init__.py", is_package=True)
        if fullname.startswith("trajectory_protocol."):
            sub = fullname.removeprefix("trajectory_protocol.")
            if sub in _PROTOCOL_SHIMS:
                return _file_spec(fullname, _SHIMS_DIR / "protocol" / f"{sub}.py")

        # 5. compute_resources
        if fullname == "compute_resources":
            return _file_spec(fullname, _SHIMS_DIR / "compute_resources.py")

        # 6. repair.*
        if fullname == "repair":
            return _file_spec(fullname, _SHIMS_DIR / "repair_min" / "__init__.py", is_package=True)
        if fullname.startswith("repair."):
            sub = fullname.removeprefix("repair.")
            if sub in _REPAIR_SHIMS:
                return _file_spec(fullname, _SHIMS_DIR / "repair_min" / f"{sub}.py")

        # 7. Fallback scene_adapter & contact_surfaces ONLY when pass1/ is NOT loaded
        if not _pass1_active():
            if fullname == "scene_adapter":
                return _pkg_spec(fullname, [str(_SHIMS_DIR)], is_shim=True)
            if fullname in ("scene_adapter.embodiment", "scene_adapter.mechanism_review"):
                return _file_spec(fullname, _SHIMS_DIR / "scene_adapter_min.py")
            if fullname == "contact_surfaces":
                return _file_spec(fullname, _SHIMS_DIR / "library_min" / "contact_surfaces.py")

        return None


_FINDER = _CoreFederatedFinder()


def install_namespace() -> None:
    """Install the Core federated meta-path finder idempotently."""
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)


install_namespace()
