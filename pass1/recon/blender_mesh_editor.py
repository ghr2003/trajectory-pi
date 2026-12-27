"""Pluggable sandboxed headless Blender 4.5+ mesh editor & splitter for Pass-1 non-CAD assets.

Security & geometric hard locks:
  1. CAD & Track-1 Mocap hard lock: caller must never invoke this module on supplied CAD meshes or mocap assets.
  2. Strict Python AST audit before launching Blender:
       - Only imports of ``bpy``, ``bmesh``, ``math``, ``mathutils``, ``numpy`` are allowed.
       - Blocks ``os``, ``sys``, ``subprocess``, ``shutil``, ``pathlib``, ``socket``, ``urllib``,
         ``http``, ``io``, ``ctypes``, ``importlib``, ``builtins``, and all dunder/reflection builtins
         (``open``, ``exec``, ``eval``, ``compile``, ``__import__``, ``getattr``, ``setattr``,
         ``delattr``, ``vars``, ``globals``, ``locals``, ``type``, ``dir``, ``breakpoint``).
       - Blocks Blender escape surfaces (``bpy.ops.wm``, ``bpy.ops.script``, ``bpy.utils``,
         ``bpy.path``, ``bpy.app``, ``bpy.data.texts``, ``bpy.data.libraries``, ``bpy.context.preferences``)
         and ALL ``numpy`` file I/O (``load``, ``save``, ``savez``, ``savez_compressed``, ``fromfile``,
         ``tofile``, ``loadtxt``, ``savetxt``, ``genfromtxt``, ``memmap``).
  3. Process & environment isolation:
       - Runs ``blender --background --factory-startup --python-exit-code 1`` inside a fresh
         ``tempfile.TemporaryDirectory`` with a scrubbed environment (zero API keys, zero proxy vars)
         and a hard timeout (``policy.scene_ops_blender_timeout_s``).
  4. Exact identity-axis I/O contract owned strictly by the host wrapper:
       - Clears default ``--factory-startup`` scene objects (Cube/Camera/Light) before importing.
       - Imports OBJ with ``bpy.ops.wm.obj_import(filepath=..., forward_axis='Y', up_axis='Z')``.
       - User script must define ``edit_mesh(obj)`` (mode='edit') or ``split_mesh(obj) -> (base_obj, moving_obj)`` (mode='split').
       - Evaluates modifiers and world transform cleanly without destroying closed-manifold topology
         (removes wire edges and loose vertices, attempts boundary-only seam weld only when open
         boundaries exist and topology strictly improves, triangulates only when non-triangles exist,
         recalculates outward face normals), and writes lossless IEEE-754 shared-vertex OBJ directly
         (``%.9g`` precision, pure ``f v1 v2 v3`` topology — avoiding ``bpy.ops.wm.obj_export``'s
         ``%.6f`` quantization self-intersections and normal-split vertex duplication).
  5. Output geometric hygiene + SSOT ``coacd_cache.py`` validation:
       - Rejects empty, non-finite, zero-extent, non-positive-volume, over-face-budget, or collapsed/exploded
         bounding-box outputs (relative to input bounds ``policy.scene_ops_blender_bbox_ratio_bounds``).
       - Runs ``exact_weld_and_validate_manifold`` for watertight diagnostics + ``coacd_cache.py`` decomposition.
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import trimesh

from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.scene_adapter.coacd_cache import decompose_mesh_with_ssot_cache
from pass1.scene_adapter.collision_fidelity import exact_weld_and_validate_manifold

SPLINE_BLENDER_BIN_ENV = "SPLINE_BLENDER_BIN"

ALLOWED_IMPORTS: frozenset[str] = frozenset({"bpy", "bmesh", "math", "mathutils", "numpy"})

ALLOWED_IMPORT_MODULES: frozenset[str] = frozenset(
    {
        "bpy",
        "bmesh",
        "bmesh.ops",
        "bmesh.types",
        "bmesh.geometry",
        "math",
        "mathutils",
        "mathutils.geometry",
        "mathutils.bvhtree",
        "mathutils.kdtree",
        "numpy",
        "numpy.linalg",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "type",
        "dir",
        "breakpoint",
        "input",
        "memoryview",
        "object",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "urllib",
        "http",
        "io",
        "ctypes",
        "importlib",
        "builtins",
        "__builtins__",
    }
)

ALLOWED_BPY_OPS_SUBMODS: frozenset[str] = frozenset({"object", "mesh", "transform", "ed"})

# Single source of truth for forbidden Blender operator name substrings inside allowed bpy.ops sub-namespaces
# (blocks real Blender 4.5 I/O ops such as object.volume_import, object.multires_external_save,
# object.geometry_node_bake_pack_single, ed.lib_id_load_custom_preview).
FORBIDDEN_BPY_OP_SUBSTRINGS: tuple[str, ...] = (
    "save",
    "open",
    "load",
    "export",
    "import",
    "file",
    "script",
    "pack",
    "unpack",
    "render",
    "wm",
)

FORBIDDEN_ATTR_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("bpy", "ops", "wm"),
    ("bpy", "ops", "script"),
    ("bpy", "ops", "render"),
    ("bpy", "ops", "file"),
    ("bpy", "ops", "export_scene"),
    ("bpy", "ops", "import_scene"),
    ("bpy", "ops", "export_mesh"),
    ("bpy", "ops", "import_mesh"),
    ("bpy", "ops", "export_anim"),
    ("bpy", "ops", "import_anim"),
    ("bpy", "utils"),
    ("bpy", "path"),
    ("bpy", "app"),
    ("bpy", "data", "texts"),
    ("bpy", "data", "libraries"),
    ("bpy", "data", "images"),
    ("bpy", "context", "preferences"),
)

# Unconditionally blocked attribute names on ANY receiver (defeats aliasing, subscripting, numpy submodule leaks, and frame/coroutine RCE).
# Keep 'object' and 'type' in FORBIDDEN_NAMES (top-level builtins) ONLY so legitimate Blender APIs
# (`bpy.ops.object.*`, `mod.object = cutter`, `obj.type == 'MESH'`) work cleanly.
FORBIDDEN_ATTR_NAMES: frozenset[str] = (
    (FORBIDDEN_NAMES - {"object", "type"})
    | frozenset(
        {
            # Frame / generator / coroutine / traceback / reflection / format escapes
            "gi_frame",
            "gi_code",
            "gi_yieldfrom",
            "gi_running",
            "cr_frame",
            "cr_code",
            "cr_await",
            "cr_origin",
            "ag_frame",
            "ag_code",
            "ag_await",
            "tb_frame",
            "tb_next",
            "f_builtins",
            "f_globals",
            "f_locals",
            "f_back",
            "f_code",
            "func_globals",
            "func_code",
            "inspect",
            "warnings",
            "pickle",
            "dump",
            "dumps",
            "format",
            "format_map",
            # Blender I/O, scripting, app, and external asset surfaces (regardless of aliasing)
            "wm",
            "script",
            "utils",
            "path",
            "app",
            "texts",
            "libraries",
            "images",
            "sounds",
            "movieclips",
            "fonts",
            "cache_files",
            "volumes",
            "preferences",
            "export_scene",
            "import_scene",
            "export_mesh",
            "import_mesh",
            "export_anim",
            "import_anim",
            "render",
            "filepath",
            "filepath_raw",
            "save_render",
            "save_as_mainfile",
            "open_mainfile",
            "read_factory_settings",
            "exec_script",
            "pack",
            "unpack",
            "volume_import",
            "multires_external_save",
            "multires_external_pack",
            "geometry_node_bake_pack_single",
            "geometry_node_bake_unpack_single",
            "lib_id_load_custom_preview",
            # NumPy / array / generic file I/O & internal module traversal surfaces
            "load",
            "save",
            "savez",
            "savez_compressed",
            "fromfile",
            "tofile",
            "loadtxt",
            "savetxt",
            "genfromtxt",
            "memmap",
            "fromregex",
            "DataSource",
            "ctypeslib",
            "f2py",
            "ma",
            "char",
            "rec",
            "core",
            "lib",
            "testing",
            "distutils",
            "overrides",
            "show_config",
            "show_runtime",
            "info",
            "test",
            "modules",
            "popen",
            "system",
        }
    )
)

# Single source of truth for allowed pure-numeric numpy symbols (shared by AST audit & runtime proxy).
SAFE_NUMPY_ATTRS: frozenset[str] = frozenset(
    {
        # Array creation & manipulation
        "array", "asarray", "ascontiguousarray", "zeros", "zeros_like", "ones", "ones_like",
        "empty", "empty_like", "full", "full_like", "eye", "identity", "arange", "linspace",
        "meshgrid", "stack", "vstack", "hstack", "column_stack", "concatenate", "split", "tile", "repeat",
        "reshape", "ravel", "transpose", "swapaxes", "squeeze", "expand_dims", "copy", "pad",
        # Math & trig
        "abs", "fabs", "sqrt", "square", "cbrt", "exp", "log", "log2", "log10", "power", "sign",
        "sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2", "degrees", "radians", "hypot",
        "floor", "ceil", "round", "around", "clip", "maximum", "minimum", "fmax", "fmin", "mod",
        # Reductions & statistics
        "sum", "prod", "mean", "median", "std", "var", "min", "max", "amin", "amax", "ptp",
        "argmin", "argmax", "argsort", "sort", "percentile", "quantile", "cumsum", "diff", "gradient",
        "all", "any", "nonzero", "flatnonzero", "where", "argwhere", "unique", "isin", "searchsorted",
        "isfinite", "isnan", "isinf", "allclose", "isclose", "array_equal",
        # Linear algebra
        "dot", "matmul", "inner", "outer", "cross", "einsum", "trace", "diag", "diagonal",
        # Constants & dtypes
        "pi", "e", "inf", "nan", "newaxis",
        "float32", "float64", "int32", "int64", "uint8", "bool_", "ndarray",
    }
)

FORBIDDEN_NUMPY_IO_ATTRS: frozenset[str] = frozenset(
    {
        "load",
        "save",
        "savez",
        "savez_compressed",
        "fromfile",
        "tofile",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "memmap",
        "fromregex",
        "DataSource",
    }
)


class BlenderScriptSecurityError(ValueError):
    """Raised when a user/agent Blender script violates the AST sandbox."""


class BlenderMeshEditError(RuntimeError):
    """Raised when Blender execution or output geometric hygiene fails."""


def resolve_blender_bin(
    *,
    blender_bin: str | Path | None = None,
    deployment: Mapping[str, Any] | None = None,
) -> Path | None:
    """Resolve headless Blender binary with deterministic priority:
    explicit arg -> deployment['recon']['blender_bin'] -> $SPLINE_BLENDER_BIN -> PATH.
    """
    candidates: list[str] = []
    if blender_bin:
        candidates.append(str(blender_bin))
    if isinstance(deployment, Mapping):
        recon = deployment.get("recon")
        if isinstance(recon, Mapping) and recon.get("blender_bin"):
            candidates.append(str(recon["blender_bin"]))
    env_bin = os.environ.get(SPLINE_BLENDER_BIN_ENV)
    if env_bin and env_bin.strip():
        candidates.append(env_bin.strip())
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(which_bin)

    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(str(p), os.X_OK):
            return p.resolve()
    return None


def _attr_chain(node: ast.AST) -> tuple[str, ...]:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return tuple(reversed(parts))
    return ()


def audit_blender_script_ast(script_source: str, *, mode: str) -> None:
    """Strictly audit a Blender Python script AST before execution.

    Ensures:
      - Valid Python syntax and required top-level entry function (`edit_mesh` or `split_mesh`).
      - Only whitelisted imports (`bpy`, `bmesh`, `math`, `mathutils`, `numpy`).
      - Zero forbidden names, dunder attribute traversals, Blender I/O/script surfaces, or numpy file I/O.
    """
    if mode not in ("edit", "split"):
        raise BlenderScriptSecurityError(f"Unsupported Blender mode: {mode!r}")
    if not isinstance(script_source, str) or not script_source.strip():
        raise BlenderScriptSecurityError("Blender script source must be a non-empty string")
    try:
        tree = ast.parse(script_source)
    except SyntaxError as exc:
        raise BlenderScriptSecurityError(f"Blender script syntax error: {exc}") from exc

    required_fn = "edit_mesh" if mode == "edit" else "split_mesh"
    top_level_funcs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    if required_fn not in top_level_funcs:
        raise BlenderScriptSecurityError(
            f"Blender script in mode={mode!r} must define top-level function `{required_fn}(obj)`"
        )

    # Track aliases pointing to allowed root modules (e.g. `import numpy as np`, `import bpy as b`)
    alias_to_root: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_name = str(alias.name or "").strip()
                if mod_name not in ALLOWED_IMPORT_MODULES:
                    raise BlenderScriptSecurityError(f"Forbidden import in Blender script: {mod_name!r}")
                root = mod_name.split(".")[0]
                local_name = alias.asname or root
                alias_to_root[local_name] = mod_name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise BlenderScriptSecurityError("Relative imports are forbidden in Blender scripts")
            mod = str(node.module or "").strip()
            if mod not in ALLOWED_IMPORT_MODULES:
                raise BlenderScriptSecurityError(f"Forbidden from-import module: {mod!r}")
            mod_parts = tuple(mod.split("."))
            root = mod_parts[0]
            for alias in node.names:
                if alias.name == "*":
                    raise BlenderScriptSecurityError("Wildcard imports are forbidden in Blender scripts")
                if alias.name.startswith("_"):
                    raise BlenderScriptSecurityError(f"Forbidden private/dunder import: {alias.name!r}")
                if alias.name in FORBIDDEN_NAMES or alias.name in FORBIDDEN_ATTR_NAMES:
                    raise BlenderScriptSecurityError(f"Forbidden symbol import: {alias.name!r}")
                if root == "numpy":
                    if mod == "numpy" and alias.name not in SAFE_NUMPY_ATTRS and alias.name != "linalg":
                        raise BlenderScriptSecurityError(f"Forbidden numpy import: {alias.name!r}")
                    if alias.name in FORBIDDEN_NUMPY_IO_ATTRS:
                        raise BlenderScriptSecurityError(f"Forbidden numpy file I/O import: {alias.name!r}")
                full_name = f"{mod}.{alias.name}"
                full_parts = (*mod_parts, alias.name)
                for pref in FORBIDDEN_ATTR_PREFIXES:
                    if full_parts[: len(pref)] == pref:
                        raise BlenderScriptSecurityError(f"Forbidden Blender import: {full_name!r}")
                local_name = alias.asname or alias.name
                alias_to_root[local_name] = full_name

    _forbidden_syntax_nodes: tuple[type[ast.AST], ...] = (
        ast.Yield,
        ast.YieldFrom,
        ast.GeneratorExp,
        ast.AsyncFunctionDef,
        ast.Await,
        ast.AsyncFor,
        ast.AsyncWith,
    )
    if hasattr(ast, "Match"):
        _forbidden_syntax_nodes = (*_forbidden_syntax_nodes, ast.Match)
    if hasattr(ast, "MatchClass"):
        _forbidden_syntax_nodes = (*_forbidden_syntax_nodes, ast.MatchClass)

    for node in ast.walk(tree):
        if isinstance(node, _forbidden_syntax_nodes):
            raise BlenderScriptSecurityError(
                f"Generators, coroutines, and structural pattern matching ({type(node).__name__}) are forbidden in Blender mesh scripts"
            )
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise BlenderScriptSecurityError(f"Forbidden identifier in Blender script: {node.id!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise BlenderScriptSecurityError(f"Forbidden private/dunder attribute access: {node.attr!r}")
            if node.attr in FORBIDDEN_ATTR_NAMES:
                raise BlenderScriptSecurityError(f"Forbidden attribute access in Blender script: {node.attr!r}")
            chain = _attr_chain(node)
            if chain:
                head_mapped = alias_to_root.get(chain[0], chain[0])
                expanded = (*tuple(head_mapped.split(".")), *chain[1:])
                for pref in FORBIDDEN_ATTR_PREFIXES:
                    if expanded[: len(pref)] == pref:
                        raise BlenderScriptSecurityError(
                            f"Forbidden Blender API access: {'.'.join(expanded)!r}"
                        )
                if len(expanded) >= 3 and expanded[0] == "bpy" and expanded[1] == "ops":
                    submod = expanded[2]
                    if submod not in ALLOWED_BPY_OPS_SUBMODS:
                        raise BlenderScriptSecurityError(
                            f"Forbidden Blender bpy.ops namespace: {'.'.join(expanded)!r}"
                        )
                    if len(expanded) >= 4 and any(tok in expanded[3].lower() for tok in FORBIDDEN_BPY_OP_SUBSTRINGS):
                        raise BlenderScriptSecurityError(
                            f"Forbidden Blender I/O/render operator: {'.'.join(expanded)!r}"
                        )
                if expanded[0] == "numpy" and any(part in FORBIDDEN_NUMPY_IO_ATTRS for part in expanded[1:]):
                    raise BlenderScriptSecurityError(
                        f"Forbidden numpy file I/O access: {'.'.join(expanded)!r}"
                    )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
                raise BlenderScriptSecurityError(f"Forbidden call in Blender script: {node.func.id!r}")


def _scrubbed_blender_env(work_dir: Path) -> dict[str, str]:
    """Build a minimal scrubbed environment for headless Blender (zero keys, zero proxy env vars)."""
    env: dict[str, str] = {
        "HOME": str(work_dir),
        "TMPDIR": str(work_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OMP_NUM_THREADS": "2",
    }
    for key in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "XDG_RUNTIME_DIR"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def _build_host_driver_script(
    *,
    mode: str,
    in_obj: Path | None,
    out_paths: tuple[Path, ...],
    user_script_path: Path,
) -> str:
    """Generate the trusted host driver executed inside Blender --background --factory-startup."""
    out_repr = repr([str(p) for p in out_paths])
    if in_obj is not None:
        setup_target_code = f"""bpy.ops.wm.obj_import(
    filepath={str(in_obj)!r},
    forward_axis='Y',
    up_axis='Z',
)
imported = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if len(imported) != 1:
    raise RuntimeError(f"Expected exactly 1 imported mesh object, got {{len(imported)}}")
target_obj = imported[0]
bpy.context.view_layer.objects.active = target_obj"""
    else:
        setup_target_code = """_empty_mesh = bpy.data.meshes.new("parametric_target_mesh")
target_obj = bpy.data.objects.new("parametric_target", _empty_mesh)
bpy.context.collection.objects.link(target_obj)
bpy.context.view_layer.objects.active = target_obj"""
    return f"""
import bpy
import bmesh
import math
import mathutils
import numpy as np

def _clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for item in list(coll):
            if item.users == 0:
                coll.remove(item)

def _topo_counts(bm_check):
    bnd = sum(1 for e in bm_check.edges if e.is_boundary)
    nm_e = sum(1 for e in bm_check.edges if not e.is_manifold and not e.is_boundary)
    nm_v = sum(1 for v in bm_check.verts if not v.is_manifold)
    return bnd, nm_e, nm_v

def _export_single(obj, out_path):
    if obj is None or obj.type != 'MESH':
        raise RuntimeError(f"Expected MESH object, got {{type(obj).__name__}}")
    if obj.name not in bpy.context.scene.objects:
        bpy.context.collection.objects.link(obj)
    obj.data.update()
    bpy.context.view_layer.update()
    mat_w = obj.matrix_world.copy()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh_eval = bpy.data.meshes.new_from_object(eval_obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_eval)
        bm.transform(mat_w)
        for e in [e for e in bm.edges if not e.link_faces]:
            bm.edges.remove(e)
        loose_verts = [v for v in bm.verts if not v.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
        # Never run unconditional remove_doubles on an already-closed manifold (pinches close vertices
        # into non-manifold/self-intersecting triangles). Only weld open boundary seams if strictly improving.
        bnd, nm_e, nm_v = _topo_counts(bm)
        if bnd > 0:
            bm_try = bm.copy()
            bnd_verts = [v for v in bm_try.verts if any(e.is_boundary for e in v.link_edges)]
            if bnd_verts:
                bmesh.ops.remove_doubles(bm_try, verts=bnd_verts, dist=1e-6)
            b2, nme2, nmv2 = _topo_counts(bm_try)
            if b2 < bnd and nme2 <= nm_e and nmv2 <= nm_v and len(bm_try.faces) >= min(4, len(bm.faces)):
                bm.free()
                bm = bm_try
            else:
                bm_try.free()
        if any(len(f.verts) > 3 for f in bm.faces):
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        # Write lossless IEEE-754 float32 shared-vertex OBJ directly (%.9g, pure f v1 v2 v3):
        # avoids bpy.ops.wm.obj_export's %.6f quantization self-intersections and normal-split seam breaks.
        lines = [f"v {{float(v.co.x):.9g}} {{float(v.co.y):.9g}} {{float(v.co.z):.9g}}" for v in bm.verts]
        for f in bm.faces:
            vs = f.verts
            if len(vs) >= 3:
                lines.append(f"f {{vs[0].index + 1}} {{vs[1].index + 1}} {{vs[2].index + 1}}")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("\\n".join(lines) + "\\n")
    finally:
        bm.free()
        if mesh_eval is not None and mesh_eval.users == 0:
            bpy.data.meshes.remove(mesh_eval)

_clear_scene()
{setup_target_code}

# Runtime defense-in-depth: strict whitelist builtins + closure-sealed __slots__=() proxies
# (ZERO instance __dict__, ZERO raw ModuleType exposed to user code; immune to ._mod / ._target bypass!).
import types as _types


def _make_sealed_proxy(target, allowed_attrs, *, nested=None, label="sandbox_proxy"):
    _allowed = frozenset(allowed_attrs)
    _nested = dict(nested or {{}})

    class _SealedProxy:
        __slots__ = ()

        def __getattribute__(self, name):
            if name.startswith("_"):
                raise PermissionError(f"Blocked private/dunder attribute in Blender sandbox: {{name!r}}")
            if name in _nested:
                return _nested[name]
            if name not in _allowed:
                raise PermissionError(f"Blocked attribute access in Blender sandbox: {{name!r}}")
            val = getattr(target, name)
            if isinstance(val, _types.ModuleType):
                raise PermissionError(f"Raw module exposure blocked in Blender sandbox: {{name!r}}")
            return val

        def __setattr__(self, name, value):
            raise PermissionError(f"Read-only sandbox proxy refuses attribute write: {{name!r}}")

        def __delattr__(self, name):
            raise PermissionError(f"Read-only sandbox proxy refuses attribute delete: {{name!r}}")

        def __dir__(self):
            return sorted(_allowed | set(_nested.keys()))

        def __repr__(self):
            return f"<{{label}}>"

    return _SealedProxy()


_SAFE_NP_LINALG = _make_sealed_proxy(
    np.linalg,
    ("norm", "inv", "pinv", "det", "eig", "eigh", "svd", "solve", "lstsq", "qr", "cholesky", "cross", "outer", "matrix_rank"),
    label="numpy.linalg",
)

_SAFE_NUMPY_ATTRS = frozenset({sorted(SAFE_NUMPY_ATTRS)!r})

_safe_np = _make_sealed_proxy(np, _SAFE_NUMPY_ATTRS, nested={{"linalg": _SAFE_NP_LINALG}}, label="numpy")

_safe_math = _make_sealed_proxy(
    math,
    tuple(k for k in dir(math) if not k.startswith("_")),
    label="math",
)

def _wrap_mod_non_modules(mod, extra_nested=None, label="mod"):
    attrs = tuple(k for k in dir(mod) if not k.startswith("_") and not isinstance(getattr(mod, k, None), _types.ModuleType))
    return _make_sealed_proxy(mod, attrs, nested=extra_nested, label=label)

_safe_bmesh_nested = {{}}
for _sub in ("ops", "types", "geometry"):
    if hasattr(bmesh, _sub):
        _safe_bmesh_nested[_sub] = _wrap_mod_non_modules(getattr(bmesh, _sub), label=f"bmesh.{{_sub}}")
_safe_bmesh = _wrap_mod_non_modules(bmesh, extra_nested=_safe_bmesh_nested, label="bmesh")

_safe_mathutils_nested = {{}}
for _sub in ("geometry", "bvhtree", "kdtree"):
    if hasattr(mathutils, _sub):
        _safe_mathutils_nested[_sub] = _wrap_mod_non_modules(getattr(mathutils, _sub), label=f"mathutils.{{_sub}}")
_safe_mathutils = _wrap_mod_non_modules(mathutils, extra_nested=_safe_mathutils_nested, label="mathutils")

_FORBIDDEN_BPY_OP_SUBSTRINGS = {FORBIDDEN_BPY_OP_SUBSTRINGS!r}


def _wrap_bpy_ops_submod(sub_mod, label):
    attrs = tuple(
        k
        for k in dir(sub_mod)
        if not k.startswith("_")
        and not isinstance(getattr(sub_mod, k, None), _types.ModuleType)
        and not any(tok in k.lower() for tok in _FORBIDDEN_BPY_OP_SUBSTRINGS)
    )
    return _make_sealed_proxy(sub_mod, attrs, label=label)


_safe_bpy_ops_nested = {{}}
for _sub in {tuple(sorted(ALLOWED_BPY_OPS_SUBMODS))!r}:
    if hasattr(bpy.ops, _sub):
        _safe_bpy_ops_nested[_sub] = _wrap_bpy_ops_submod(getattr(bpy.ops, _sub), label=f"bpy.ops.{{_sub}}")
_safe_bpy_ops = _make_sealed_proxy(None, (), nested=_safe_bpy_ops_nested, label="bpy.ops")
_safe_bpy_data = _make_sealed_proxy(bpy.data, ("objects", "meshes", "collections"), label="bpy.data")
_safe_bpy_context = _make_sealed_proxy(
    bpy.context,
    ("scene", "view_layer", "collection", "object", "selected_objects", "active_object", "evaluated_depsgraph_get"),
    label="bpy.context",
)
_safe_bpy = _make_sealed_proxy(
    None,
    (),
    nested={{"ops": _safe_bpy_ops, "data": _safe_bpy_data, "context": _safe_bpy_context}},
    label="bpy",
)

def _make_np_dispatch_proxy(raw_mod, label):
    _blocked_names = frozenset({{"_dump", "_dumps"}})
    _fns = {{
        k: v
        for k, v in vars(raw_mod).items()
        if callable(v) and not k.startswith("__") and k not in _blocked_names and not isinstance(v, _types.ModuleType)
    }}

    class _NpDispatchProxy:
        __slots__ = ()

        def __getattribute__(self, name):
            if name in _fns:
                return _fns[name]
            raise PermissionError(f"Blocked attribute access on {{label}}: {{name!r}}")

        def __setattr__(self, name, value):
            raise PermissionError(f"Read-only sandbox proxy refuses attribute write: {{name!r}}")

        def __delattr__(self, name):
            raise PermissionError(f"Read-only sandbox proxy refuses attribute delete: {{name!r}}")

    return _NpDispatchProxy()


_INTERNAL_NP_DISPATCH_MODS = {{}}
for _np_internal in ("numpy.core._methods", "numpy._core._methods"):
    try:
        _raw_np_m = __import__(_np_internal, fromlist=["_"])
        _INTERNAL_NP_DISPATCH_MODS[_np_internal] = _make_np_dispatch_proxy(_raw_np_m, _np_internal)
    except ImportError:
        pass

_ALLOWED_MODS = {{
    "bpy": _safe_bpy,
    "bmesh": _safe_bmesh,
    "math": _safe_math,
    "mathutils": _safe_mathutils,
    "numpy": _safe_np,
}}
_ALLOWED_SUBMODS = {{
    "numpy.linalg": _SAFE_NP_LINALG,
    **{{f"bmesh.{{k}}": v for k, v in _safe_bmesh_nested.items()}},
    **{{f"mathutils.{{k}}": v for k, v in _safe_mathutils_nested.items()}},
}}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are forbidden in Blender sandbox")
    mod_name = str(name or "")
    root = mod_name.split(".")[0]
    if mod_name in _ALLOWED_MODS:
        return _ALLOWED_MODS[mod_name]
    if mod_name in _ALLOWED_SUBMODS:
        # Honor Python's __import__ protocol: `import a.b` (empty fromlist) returns top-level `a`
        # so bytecode resolves `a.b`; `from a.b import c` (non-empty fromlist) returns leaf `a.b`.
        return _ALLOWED_SUBMODS[mod_name] if fromlist else _ALLOWED_MODS[root]
    if mod_name in _INTERNAL_NP_DISPATCH_MODS:
        # Internal C-API lazy dispatch triggered by ndarray.min/max/mean/std; user AST still blocks `import numpy.core`.
        return _INTERNAL_NP_DISPATCH_MODS[mod_name]
    raise ImportError(f"Forbidden import in Blender sandbox: {{mod_name!r}}")


_safe_builtins = {{
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
}}

# Execute audited user script inside a clean namespace with restricted builtins & closure-sealed proxies
_user_ns = {{
    "__builtins__": _safe_builtins,
    "bpy": _safe_bpy,
    "bmesh": _safe_bmesh,
    "math": _safe_math,
    "mathutils": _safe_mathutils,
    "numpy": _safe_np,
    "np": _safe_np,
}}
with open({str(user_script_path)!r}, "r", encoding="utf-8") as _fh:
    _code = _fh.read()
exec(compile(_code, {str(user_script_path)!r}, "exec"), _user_ns)

_out_paths = {out_repr}
if {mode!r} == "edit":
    _res = _user_ns["edit_mesh"](target_obj)
    _final_obj = _res if (_res is not None and getattr(_res, "type", None) == "MESH") else target_obj
    _export_single(_final_obj, _out_paths[0])
elif {mode!r} == "split":
    _res = _user_ns["split_mesh"](target_obj)
    if not isinstance(_res, (tuple, list)) or len(_res) != 2:
        raise RuntimeError("split_mesh(obj) must return a 2-tuple (base_obj, moving_obj)")
    _base_obj, _moving_obj = _res[0], _res[1]
    if _base_obj is _moving_obj:
        raise RuntimeError("split_mesh(obj) returned the same object for base and moving parts")
    _export_single(_base_obj, _out_paths[0])
    _export_single(_moving_obj, _out_paths[1])
else:
    raise RuntimeError("Unsupported mode")
"""


def _validate_mesh_hygiene(
    mesh_path: Path,
    *,
    ref_extents: np.ndarray,
    policy: ReconPolicyConfig,
    is_split_part: bool = False,
) -> dict[str, Any]:
    """Validate geometric hygiene of a Blender-exported OBJ."""
    if not mesh_path.is_file() or mesh_path.stat().st_size == 0:
        raise BlenderMeshEditError(f"Blender output mesh is missing or empty: {mesh_path}")
    loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            raise BlenderMeshEditError(f"Blender output scene contains no meshes: {mesh_path}")
        loaded = trimesh.util.concatenate(geoms)
    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4:
        raise BlenderMeshEditError(f"Blender output has too few vertices ({len(verts)}): {mesh_path}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4:
        raise BlenderMeshEditError(f"Blender output has too few faces ({len(faces)}): {mesh_path}")
    if not np.all(np.isfinite(verts)):
        raise BlenderMeshEditError(f"Blender output contains non-finite vertices: {mesh_path}")
    if len(faces) > int(policy.scene_ops_blender_max_faces):
        raise BlenderMeshEditError(
            f"Blender output exceeds face budget: {len(faces)} > {int(policy.scene_ops_blender_max_faces)}"
        )

    extents = verts.max(axis=0) - verts.min(axis=0)
    diag = float(np.linalg.norm(extents))
    ref_diag = float(np.linalg.norm(ref_extents))
    if diag <= 1e-4 or float(np.max(extents)) <= 1e-4:
        raise BlenderMeshEditError(f"Blender output mesh collapsed to zero extent (diag={diag:.6f}m)")

    lo_ratio, hi_ratio = float(policy.scene_ops_blender_bbox_ratio_bounds[0]), float(
        policy.scene_ops_blender_bbox_ratio_bounds[1]
    )
    diag_ratio = diag / max(ref_diag, 1e-6)
    if not is_split_part:
        if diag_ratio < lo_ratio or diag_ratio > hi_ratio:
            raise BlenderMeshEditError(
                f"Blender edited mesh bbox diagonal ratio {diag_ratio:.3f} outside "
                f"policy bounds [{lo_ratio:.2f}, {hi_ratio:.2f}]"
            )
    else:
        if diag_ratio > hi_ratio:
            raise BlenderMeshEditError(
                f"Blender split part bbox diagonal ratio {diag_ratio:.3f} exceeds upper bound {hi_ratio:.2f}"
            )

    signed_vol = float(loaded.volume)
    hull_vol = float(loaded.convex_hull.volume)
    if not np.isfinite(hull_vol) or hull_vol <= 1e-10:
        raise BlenderMeshEditError(f"Blender output mesh has degenerate convex hull volume ({hull_vol})")

    _, _, manifold_audit = exact_weld_and_validate_manifold(verts, faces)
    is_strict_watertight = bool(manifold_audit.get("strict_watertight_manifold"))
    if is_strict_watertight and signed_vol <= 0.0:
        # Inverted winding on closed manifold -> repair normals deterministically once
        loaded.fix_normals()
        signed_vol = float(loaded.volume)
        if signed_vol <= 0.0:
            raise BlenderMeshEditError(f"Blender watertight output has non-positive signed volume ({signed_vol})")
        loaded.export(str(mesh_path))

    return {
        "vertex_count": int(len(verts)),
        "face_count": int(len(faces)),
        "extents_m": [round(float(x), 6) for x in extents.tolist()],
        "diag_ratio_vs_input": round(float(diag_ratio), 4),
        "signed_volume_m3": round(float(signed_vol), 9),
        "hull_volume_m3": round(float(hull_vol), 9),
        "is_strict_watertight_manifold": is_strict_watertight,
        "boundary_edges": int(manifold_audit.get("boundary_edges", -1)),
        "non_manifold_edges": int(manifold_audit.get("non_manifold_edges", -1)),
    }


def _invoke_sandboxed_blender(
    *,
    blender_bin: Path,
    mode: str,
    in_obj: Path | None,
    out_paths: tuple[Path, ...],
    bpy_script: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Execute Blender headless in an isolated temporary directory with scrubbed env & timeout."""
    with tempfile.TemporaryDirectory(prefix="spline_blender_") as tmp_s:
        work = Path(tmp_s)
        staged_in: Path | None = None
        if in_obj is not None:
            staged_in = work / "input.obj"
            shutil.copyfile(in_obj, staged_in)
        user_py = work / "user_op.py"
        user_py.write_text(bpy_script, encoding="utf-8")
        staged_outs = tuple(work / f"output_{i}.obj" for i in range(len(out_paths)))
        driver_py = work / "host_driver.py"
        driver_py.write_text(
            _build_host_driver_script(
                mode=mode,
                in_obj=staged_in,
                out_paths=staged_outs,
                user_script_path=user_py,
            ),
            encoding="utf-8",
        )
        cmd = [
            str(blender_bin),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(driver_py),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(work),
                env=_scrubbed_blender_env(work),
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
            )
        except subprocess.TimeoutExpired as exc:
            raise BlenderMeshEditError(
                f"Blender timed out after {timeout_s:.1f}s in mode={mode!r}"
            ) from exc

        if proc.returncode != 0:
            raise BlenderMeshEditError(
                f"Blender failed (exit {proc.returncode}) in mode={mode!r}:\n"
                f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
            )
        for src_p, dst_p in zip(staged_outs, out_paths, strict=True):
            if not src_p.is_file() or src_p.stat().st_size == 0:
                raise BlenderMeshEditError(f"Blender exited 0 but did not produce expected mesh {src_p.name}")
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_p, dst_p)
        return {
            "returncode": 0,
            "blender_bin": str(blender_bin),
            "stdout_tail": proc.stdout[-400:],
        }


def _sanitize_entity_token(entity_id: Any) -> str:
    raw = str(entity_id or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    if not cleaned or cleaned in (".", ".."):
        cleaned = "object"
    cleaned = cleaned[:64]
    if cleaned != raw:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned}_{digest}"
    return cleaned


def _parse_reference_extents_m(raw: Any) -> np.ndarray:
    """Strictly parse a 3-axis positive finite metric extent vector (rejects str/bytes/bool/nested/non-positive)."""
    if isinstance(raw, (str, bytes, bytearray)):
        raise BlenderMeshEditError(f"Invalid reference_extents_m (string/bytes not allowed): {raw!r}")
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.shape != (3,) or raw.dtype == np.bool_:
            raise BlenderMeshEditError(f"Invalid reference_extents_m array shape/dtype: {raw!r}")
        items: list[Any] = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        if len(raw) != 3:
            raise BlenderMeshEditError(f"Invalid reference_extents_m length (expected 3): {raw!r}")
        items = list(raw)
    else:
        raise BlenderMeshEditError(f"Invalid reference_extents_m type: {type(raw).__name__}")

    vals: list[float] = []
    for x in items:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
            raise BlenderMeshEditError(f"Invalid reference_extents_m element (must be finite positive number): {raw!r}")
        fv = float(x)
        if not np.isfinite(fv) or fv <= 1e-4:
            raise BlenderMeshEditError(f"Invalid reference_extents_m element (must be finite > 1e-4m): {raw!r}")
        vals.append(fv)
    return np.asarray(vals, dtype=np.float64)


def _atomic_commit_file(staged_src: Path, dst: Path) -> None:
    """Atomically install staged_src onto dst (same-parent tmp + os.replace so dst is never half-written)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if staged_src.parent.resolve() == dst.parent.resolve():
        os.replace(staged_src, dst)
        return
    tmp_dst = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        shutil.copyfile(staged_src, tmp_dst)
        os.replace(tmp_dst, dst)
    except Exception:
        try:
            if tmp_dst.exists():
                tmp_dst.unlink()
        except OSError:
            pass
        raise


def run_blender_mesh_edit(
    in_obj: str | Path | None,
    out_obj: str | Path,
    bpy_script: str,
    *,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    mesh_source: str = "generated",
    track: str = "monocular_rgb",
    coacd_out_dir: str | Path | None = None,
    entity_id: str = "object",
    reference_extents_m: Sequence[float] | None = None,
    enable_fidelity_escalation: bool | None = None,
    skip_coacd: bool = False,
) -> dict[str, Any]:
    """Create (``in_obj=None``) or edit a single non-CAD OBJ mesh using sandboxed Blender 4.5+ and validate hygiene."""
    if str(mesh_source) == "supplied_cad_mesh" or str(track) == "mocap":
        raise BlenderMeshEditError(
            f"CAD/Mocap hard lock: Blender editing is forbidden for mesh_source={mesh_source!r}, track={track!r}"
        )
    audit_blender_script_ast(bpy_script, mode="edit")
    resolved_bin = resolve_blender_bin(blender_bin=blender_bin, deployment=deployment)
    if resolved_bin is None:
        raise BlenderMeshEditError("blender_unavailable: no executable Blender binary found")

    dst = Path(out_obj).resolve()
    src: Path | None = None
    if in_obj is not None:
        src = Path(in_obj).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Input OBJ not found: {src}")
    if reference_extents_m is not None:
        ref_extents = _parse_reference_extents_m(reference_extents_m)
    elif src is not None:
        in_mesh = trimesh.load(str(src), force="mesh", process=False)
        if isinstance(in_mesh, trimesh.Scene):
            in_mesh = trimesh.util.concatenate(list(in_mesh.geometry.values()))
        ref_extents = np.ptp(np.asarray(in_mesh.vertices, dtype=np.float64), axis=0)
    else:
        raise BlenderMeshEditError(
            "reference_extents_m is required when creating a parametric mesh from scratch (in_obj=None)"
        )

    safe_eid = _sanitize_entity_token(entity_id)
    eff_escalate = (
        bool(policy.stage_f_coacd_escalation_enabled)
        if enable_fidelity_escalation is None
        else bool(enable_fidelity_escalation)
    )
    coacd_dir = Path(coacd_out_dir).resolve() if coacd_out_dir else (dst.parent / f"coacd_{dst.stem}")

    # Stage Blender output inside an isolated temp dir; NEVER touch live `dst` until hygiene (& optional CoACD) succeed!
    with tempfile.TemporaryDirectory(prefix=f"spline_edit_stage_{safe_eid}_") as stage_s:
        staged_dst = Path(stage_s) / dst.name
        run_info = _invoke_sandboxed_blender(
            blender_bin=resolved_bin,
            mode="edit",
            in_obj=src,
            out_paths=(staged_dst,),
            bpy_script=bpy_script,
            timeout_s=float(policy.scene_ops_blender_timeout_s),
        )
        hygiene = _validate_mesh_hygiene(staged_dst, ref_extents=ref_extents, policy=policy, is_split_part=False)

        hull_paths: list[Path] = []
        coacd_meta: dict[str, Any] | None = None
        if not bool(skip_coacd):
            hull_paths, coacd_meta = decompose_mesh_with_ssot_cache(
                staged_dst,
                coacd_dir,
                deployment,
                entity_id=safe_eid,
                enable_fidelity_escalation=eff_escalate,
            )
            if not hull_paths:
                raise BlenderMeshEditError(f"SSOT CoACD produced 0 valid convex hulls for Blender-edited mesh {dst}")

        _atomic_commit_file(staged_dst, dst)
        if isinstance(coacd_meta, dict) and isinstance(coacd_meta.get("source_visual"), dict):
            coacd_meta["source_visual"]["path"] = str(dst)

    advisories: list[str] = []
    if not hygiene["is_strict_watertight_manifold"]:
        advisories.append(
            f"blender_non_watertight_mesh_advisory:{safe_eid}:"
            f"boundary={hygiene['boundary_edges']}:non_manifold={hygiene['non_manifold_edges']}"
        )

    return {
        "status": "ok",
        "mode": "create" if src is None else "edit",
        "out_obj": str(dst),
        "coacd_hull_paths": [str(p.resolve()) for p in hull_paths],
        "coacd_meta": coacd_meta,
        "hygiene": hygiene,
        "advisories": advisories,
        "blender_run": run_info,
    }


def run_blender_mesh_split(
    in_obj: str | Path,
    base_out_obj: str | Path,
    moving_out_obj: str | Path,
    bpy_script: str,
    *,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    mesh_source: str = "generated",
    track: str = "monocular_rgb",
    coacd_out_dir: str | Path | None = None,
    entity_id: str = "object",
) -> dict[str, Any]:
    """Split a single non-CAD OBJ mesh into ``(base_out_obj, moving_out_obj)`` via sandboxed Blender 4.5+ atomically."""
    if str(mesh_source) == "supplied_cad_mesh" or str(track) == "mocap":
        raise BlenderMeshEditError(
            f"CAD/Mocap hard lock: Blender splitting is forbidden for mesh_source={mesh_source!r}, track={track!r}"
        )
    audit_blender_script_ast(bpy_script, mode="split")
    resolved_bin = resolve_blender_bin(blender_bin=blender_bin, deployment=deployment)
    if resolved_bin is None:
        raise BlenderMeshEditError("blender_unavailable: no executable Blender binary found")

    src = Path(in_obj).resolve()
    base_dst = Path(base_out_obj).resolve()
    moving_dst = Path(moving_out_obj).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input OBJ not found: {src}")
    in_mesh = trimesh.load(str(src), force="mesh", process=False)
    if isinstance(in_mesh, trimesh.Scene):
        in_mesh = trimesh.util.concatenate(list(in_mesh.geometry.values()))
    ref_extents = np.ptp(np.asarray(in_mesh.vertices, dtype=np.float64), axis=0)

    safe_eid = _sanitize_entity_token(entity_id)
    coacd_root = Path(coacd_out_dir).resolve() if coacd_out_dir else (base_dst.parent / f"coacd_{safe_eid}_split")

    with tempfile.TemporaryDirectory(prefix=f"spline_split_stage_{safe_eid}_") as stage_s:
        staged_base = Path(stage_s) / "base.obj"
        staged_moving = Path(stage_s) / "moving.obj"
        run_info = _invoke_sandboxed_blender(
            blender_bin=resolved_bin,
            mode="split",
            in_obj=src,
            out_paths=(staged_base, staged_moving),
            bpy_script=bpy_script,
            timeout_s=float(policy.scene_ops_blender_timeout_s),
        )
        base_hygiene = _validate_mesh_hygiene(staged_base, ref_extents=ref_extents, policy=policy, is_split_part=True)
        moving_hygiene = _validate_mesh_hygiene(staged_moving, ref_extents=ref_extents, policy=policy, is_split_part=True)

        # Combined union bounding box ratio guard against collapse/explosion
        vb = np.asarray(trimesh.load(str(staged_base), force="mesh", process=False).vertices, dtype=np.float64)
        vm = np.asarray(trimesh.load(str(staged_moving), force="mesh", process=False).vertices, dtype=np.float64)
        comb_ext = np.ptp(np.concatenate([vb, vm], axis=0), axis=0)
        comb_ratio = float(np.linalg.norm(comb_ext)) / max(float(np.linalg.norm(ref_extents)), 1e-6)
        lo_ratio, hi_ratio = float(policy.scene_ops_blender_bbox_ratio_bounds[0]), float(
            policy.scene_ops_blender_bbox_ratio_bounds[1]
        )
        if comb_ratio < lo_ratio or comb_ratio > hi_ratio:
            raise BlenderMeshEditError(
                f"Blender split combined bbox ratio {comb_ratio:.3f} outside [{lo_ratio:.2f}, {hi_ratio:.2f}]"
            )

        from concurrent.futures import ThreadPoolExecutor

        def _decomp_part(mesh_p: Path, sub_dir: Path, eid_label: str):
            return decompose_mesh_with_ssot_cache(
                mesh_p,
                sub_dir,
                deployment,
                entity_id=eid_label,
                enable_fidelity_escalation=bool(policy.stage_f_coacd_escalation_enabled),
                active_workers=2,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_base = pool.submit(_decomp_part, staged_base, coacd_root / "base", f"{safe_eid}_base")
            f_moving = pool.submit(_decomp_part, staged_moving, coacd_root / "moving", f"{safe_eid}_moving")
            base_hulls, base_meta = f_base.result()
            moving_hulls, moving_meta = f_moving.result()
        if not base_hulls or not moving_hulls:
            raise BlenderMeshEditError("SSOT CoACD produced 0 convex hulls for split base/moving mesh")

        _atomic_commit_file(staged_base, base_dst)
        _atomic_commit_file(staged_moving, moving_dst)
        if isinstance(base_meta, dict) and isinstance(base_meta.get("source_visual"), dict):
            base_meta["source_visual"]["path"] = str(base_dst)
        if isinstance(moving_meta, dict) and isinstance(moving_meta.get("source_visual"), dict):
            moving_meta["source_visual"]["path"] = str(moving_dst)

    advisories: list[str] = []
    if not base_hygiene["is_strict_watertight_manifold"]:
        advisories.append(f"blender_split_base_non_watertight:{safe_eid}")
    if not moving_hygiene["is_strict_watertight_manifold"]:
        advisories.append(f"blender_split_moving_non_watertight:{safe_eid}")

    return {
        "status": "ok",
        "mode": "split",
        "base_out_obj": str(base_dst),
        "moving_out_obj": str(moving_dst),
        "base_coacd_hull_paths": [str(p.resolve()) for p in base_hulls],
        "moving_coacd_hull_paths": [str(p.resolve()) for p in moving_hulls],
        "base_coacd_meta": base_meta,
        "moving_coacd_meta": moving_meta,
        "base_hygiene": base_hygiene,
        "moving_hygiene": moving_hygiene,
        "combined_diag_ratio_vs_input": round(comb_ratio, 4),
        "advisories": advisories,
        "blender_run": run_info,
    }


__all__ = [
    "ALLOWED_IMPORTS",
    "BlenderMeshEditError",
    "BlenderScriptSecurityError",
    "SPLINE_BLENDER_BIN_ENV",
    "audit_blender_script_ast",
    "resolve_blender_bin",
    "run_blender_mesh_edit",
    "run_blender_mesh_split",
]
